# SPDX-License-Identifier: Apache-2.0
"""Model load and metadata derivation for MetalModelRunner."""

from __future__ import annotations

import gc
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import mlx.nn as nn
import torch
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model as mlx_lm_load_model
from mlx_vlm.utils import load_model as mlx_vlm_load_model
from vllm.logger import init_logger

from vllm_metal.attention.impls.mla import MLA_DEFAULT_QK_ROPE_HEAD_DIM
from vllm_metal.attention.patching import find_num_loops
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.families.gdn import GDN_STATE_KIND
from vllm_metal.compat import (
    apply_compat_patches,
    ensure_lfm2_vl_torch_outputs,
    headless_load_scope,
)
from vllm_metal.compiled_mlp import CompiledMLPBlocks
from vllm_metal.config import get_config, moe_expert_cache_bytes
from vllm_metal.gguf.source import GGUFLoadSource
from vllm_metal.hub import HubCache
from vllm_metal.moe_offload import offload_experts
from vllm_metal.multimodal.gemma4 import Gemma4VisionSidecar
from vllm_metal.quant.awq_loader import AWQQuantLoader
from vllm_metal.safetensors_offload import find_expert_stacks
from vllm_metal.tensor_bridge import TORCH_TO_MLX_DTYPE
from vllm_metal.utils import get_model_download_path, resolve_mlx_lm_model_path
from vllm_metal.v1.cache_policy import uses_metal_offloading
from vllm_metal.v1.mlx_lm_paths import (
    mlx_lm_compatible_model_path as _mlx_lm_compatible_model_path,
)
from vllm_metal.v1.mm import EncoderCache
from vllm_metal.v1.model_adapter import MLX_VLM_TEXT_ONLY_MODEL_TYPES, ModelAdapter
from vllm_metal.v1.pooling.backends.decoder.factory import (
    build_decoder_pooling_backend,
)
from vllm_metal.v1.pooling.backends.decoder.models.d3 import D3_ARCH
from vllm_metal.v1.pooling.backends.decoder.runtime import (
    is_embed_pooling_architecture,
)
from vllm_metal.v1.pooling.backends.encoder.factory import (
    load_encoder_pooling_backend,
    supports_encoder_pooling_backend,
)
from vllm_metal.v1.pooling.contract import LoadedEncoderBackend
from vllm_metal.v1.spec_decode.gemma4_mtp import Gemma4MTPAssistantLoader

# Engine-core subprocesses don't always re-invoke `vllm_metal._register()`,
# so the compat patches applied there may be missing here. Reapply on import
# (idempotent via the `_APPLIED` guard in compat.py) to ensure mlx_lm sanitize
# patches are in place before any model load.
apply_compat_patches()

if TYPE_CHECKING:
    from vllm_metal.v1.model_runner import MetalModelRunner

logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class GenerationLoadRequest:
    """Immutable load-time view of the runner config."""

    model_name: str
    model_config: Any
    hf_config: Any
    is_vlm: bool
    target_dtype: Any
    gguf_source: GGUFLoadSource | None
    lazy_weights: bool
    backbone_mode: str = "native"
    sidecar_checkpoint: Path | None = None
    """Directory the vision sidecar loads from; set for ``text_sidecar`` only."""

    @classmethod
    def from_runner(
        cls,
        runner: MetalModelRunner,
        model_adapter: ModelAdapter,
    ) -> GenerationLoadRequest:
        model_config = runner.model_config
        # vLLM model_config shape varies across backends.
        hf_config = getattr(model_config, "hf_config", None)
        is_vlm = bool(getattr(model_config, "is_multimodal_model", False))
        backbone_mode = model_adapter.multimodal_backbone_mode(
            model_config,
            speculative_config=runner.vllm_config.speculative_config,
        )
        if (
            getattr(model_config, "multimodal_config", None) is not None
            and backbone_mode == "text_only"
        ):
            raise RuntimeError(
                "Metal: backbone mode drifted between the API process "
                "(multimodal_config kept) and EngineCore (text-only decided); "
                "the checkpoint directory or VLLM_METAL_MULTIMODAL_MODE changed "
                "between the two — restart with a stable configuration"
            )
        if backbone_mode == "text_only":
            is_vlm = False
        if is_vlm and model_config.quantization == "gguf":
            raise NotImplementedError(
                "Multimodal GGUF checkpoints are not supported by vllm-metal."
            )
        sidecar_checkpoint = None
        if backbone_mode == "text_sidecar" and is_vlm:
            # ``model_name`` stays a repo id for a cached Hugging Face snapshot:
            # mlx_lm resolves that itself, the sidecar's mlx-vlm loader does
            # not, so hand it the directory mode selection accepted.
            sidecar_checkpoint = model_adapter.sidecar_checkpoint_dir(model_config)
            if sidecar_checkpoint is None:
                raise RuntimeError(
                    "Metal: the Gemma 4 vision sidecar was selected, but "
                    f"{model_config.model!r} no longer resolves to a local "
                    "checkpoint directory or a fully cached Hugging Face repo"
                )
        gguf_source = (
            None
            if is_vlm
            else GGUFLoadSource.from_model_config(
                model_config,
                runner.vllm_config.load_config,
            )
        )

        # A pipeline-parallel stage prunes its non-owned layers right after load, so
        # the generic MLX loaders stay lazy until the stage-owned weights are known.
        # The custom GGUF and AWQ loaders cannot honor this contract.
        pp = runner.pp
        lazy_weights = pp is not None and pp.size > 1

        return cls(
            model_name=(
                gguf_source.weights_path
                if gguf_source is not None
                else get_model_download_path(
                    model_config.model, revision=model_config.revision
                )
            ),
            model_config=model_config,
            hf_config=hf_config,
            is_vlm=is_vlm,
            target_dtype=TORCH_TO_MLX_DTYPE[model_config.dtype],
            gguf_source=gguf_source,
            lazy_weights=lazy_weights,
            backbone_mode=backbone_mode,
            sidecar_checkpoint=sidecar_checkpoint,
        )


@dataclass(frozen=True, slots=True)
class LoadedGenerationModel:
    """Loaded generation model plus metadata needed to wire the runner."""

    model: Any
    model_args: dict[str, Any]
    sidecar: Any | None = None


class ModelLifecycle:
    def __init__(
        self,
        runner: MetalModelRunner,
        model_adapter: ModelAdapter,
    ) -> None:
        self._runner = runner
        self._model_adapter = model_adapter
        # The checkpoint directory the loader read. Several loaders set this
        # now (mlx_lm, mlx_vlm, AWQ), so it is not a sleep-level-2 signal.
        self._resolved_model_path: Path | None = None
        # The checkpoint directory ``reload_weights`` can reload with the
        # mlx_lm loader. Only ``_load_mlx_lm_text_model`` sets this, which
        # keeps AWQ and mlx-vlm loads out of sleep level 2.
        self._sleep_reload_path: Path | None = None
        # checkpoint key -> (owning module/container, attribute/index).
        # Recorded after the bare mlx_lm model is loaded and pipeline-split,
        # before the decode wrappers replace modules. The original module
        # objects stay valid inside the wrappers' ``_inner``/``inner``.
        self._weight_owners: dict[str, tuple[Any, Any]] = {}
        # checkpoint key -> (id, shape, dtype) of the array served now.
        self._weight_specs: dict[str, tuple[int, tuple[int, ...], Any]] = {}

    @property
    def resolved_model_path(self) -> Path | None:
        return self._resolved_model_path

    @property
    def sleep_reload_path(self) -> Path | None:
        """Checkpoint path ``reload_weights`` can reload through mlx_lm."""
        return self._sleep_reload_path

    @property
    def has_weight_owners(self) -> bool:
        return bool(self._weight_owners)

    def record_weight_owners(self) -> None:
        """Record where every checkpoint parameter lives in the bare model.

        Runs before ``install_decode_dispatch`` so the attention wrappers'
        hidden ``_inner`` modules and the compiled-MLP ``inner`` modules are
        still ordinary, addressable children of the model tree.
        """
        owners: dict[str, tuple[Any, Any]] = {}
        if self._sleep_reload_path is not None and not self._runner._is_pooling:
            self._collect_weight_owners(self._runner._forward_model, "", owners)
        self._weight_owners = owners
        self._weight_specs = {
            key: (id(array), array.shape, array.dtype)
            for key, array in self._current_weights().items()
        }
        if owners:
            logger.info("Recorded %d weight owners for sleep level 2.", len(owners))

    def _collect_weight_owners(
        self,
        node: Any,
        prefix: str,
        owners: dict[str, tuple[Any, Any]],
    ) -> None:
        if isinstance(node, nn.Module):
            for name, value in node.items():
                key = f"{prefix}.{name}" if prefix else name
                self._collect_weight_leaf(value, key, node, name, owners)
        elif isinstance(node, Mapping):
            for name, value in node.items():
                key = f"{prefix}.{name}"
                self._collect_weight_leaf(value, key, node, name, owners)
        elif isinstance(node, (list, tuple)):
            for name, value in enumerate(node):
                key = f"{prefix}.{name}"
                self._collect_weight_leaf(value, key, node, name, owners)

    def _collect_weight_leaf(
        self,
        value: Any,
        key: str,
        owner: Any,
        attr: Any,
        owners: dict[str, tuple[Any, Any]],
    ) -> None:
        if isinstance(value, mx.array):
            # MLX treats leading-underscore arrays as private state, not
            # parameters; they are not in the checkpoint and are rebuilt from
            # config (e.g. MiniCPM3's rope._freqs). Keep them resident.
            if str(attr).startswith("_"):
                return
            owners[key] = (owner, attr)
        elif isinstance(value, nn.Module) or isinstance(value, (Mapping, list, tuple)):
            self._collect_weight_owners(value, key, owners)

    @staticmethod
    def _set_weight(owner: Any, attr: Any, value: Any) -> None:
        if isinstance(owner, nn.Module):
            setattr(owner, attr, value)
        elif isinstance(owner, Mapping):
            owner[attr] = value
        elif isinstance(owner, list):
            owner[int(attr)] = value
        else:
            raise TypeError(f"Cannot set weight on {type(owner).__name__}")

    @staticmethod
    def _iter_modules(module: Any):
        """Yield registered children and hidden ``_inner`` wrappers."""
        if not isinstance(module, nn.Module):
            return
        yield module
        for _, value in module.items():
            if isinstance(value, nn.Module):
                yield from ModelLifecycle._iter_modules(value)
            elif isinstance(value, Mapping):
                for child in value.values():
                    yield from ModelLifecycle._iter_modules(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    yield from ModelLifecycle._iter_modules(child)
        inner = getattr(module, "_inner", None)
        if isinstance(inner, nn.Module):
            yield from ModelLifecycle._iter_modules(inner)

    @staticmethod
    def _get_weight(owner: Any, attr: Any) -> Any:
        # A released module parameter is a plain ``None`` attribute: MLX drops
        # non-array values from the module's parameter dict.
        if isinstance(owner, nn.Module):
            return getattr(owner, attr, None)
        if isinstance(owner, Mapping):
            return owner.get(attr)
        return owner[int(attr)]

    def _current_weights(self) -> dict[str, Any]:
        return {
            key: self._get_weight(owner, attr)
            for key, (owner, attr) in self._weight_owners.items()
        }

    def weights_match_checkpoint(self) -> bool:
        """False if a parameter was replaced after load.

        A replaced parameter means an install step derived new weights from
        the loaded ones, which a checkpoint reload would silently undo.
        Released (``None``) parameters still match.
        """
        return all(
            value is None or id(value) == self._weight_specs[key][0]
            for key, value in self._current_weights().items()
        )

    def release_weights(self) -> None:
        """Drop every parameter array; module objects and shapes stay."""
        if not self._weight_owners:
            raise NotImplementedError(
                "Sleep level 2 is not supported for this model: no weight "
                "ownership map was recorded."
            )
        model = self._runner._forward_model
        CompiledMLPBlocks.drop_traces(model)
        for owner, attr in self._weight_owners.values():
            self._set_weight(owner, attr, None)
        # Cached derived arrays hold references to the released parameters.
        for module in self._iter_modules(model):
            for name in list(vars(module)):
                if name.startswith("_vllm_metal_"):
                    object.__delattr__(module, name)

    def reload_weights(
        self,
        weights_iterator: Any = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload the checkpoint into the existing module tree."""
        if weights_iterator is not None:
            raise NotImplementedError(
                "Metal sleep level 2 reloads the checkpoint path only; "
                "weight iterators are not supported yet."
            )
        if weights_path is not None or not is_checkpoint_format:
            raise NotImplementedError(
                "Metal sleep level 2 reloads the recorded checkpoint path only."
            )
        path = self._sleep_reload_path
        if path is None or not self._weight_owners:
            raise NotImplementedError(
                "Sleep level 2 is not supported for this model: no checkpoint "
                "path or weight ownership map was recorded."
            )
        with _mlx_lm_compatible_model_path(path) as compatible_path:
            fresh, _ = mlx_lm_load_model(compatible_path, lazy=False)
        fresh_weights = dict(tree_flatten(fresh.parameters()))
        missing = sorted(set(self._weight_owners) - set(fresh_weights))
        if missing:
            preview = ", ".join(missing[:5])
            raise RuntimeError(
                f"Reload checkpoint is missing {len(missing)} recorded "
                f"parameters (e.g. {preview})."
            )
        for key, (_, shape, dtype) in self._weight_specs.items():
            array = fresh_weights[key]
            if array.shape != shape or array.dtype != dtype:
                raise RuntimeError(
                    f"Reloaded parameter {key!r} is {array.shape} {array.dtype}, "
                    f"expected {shape} {dtype}; the checkpoint changed on disk."
                )
        for key, (owner, attr) in self._weight_owners.items():
            array = fresh_weights[key]
            self._set_weight(owner, attr, array)
            _, shape, dtype = self._weight_specs[key]
            self._weight_specs[key] = (id(array), shape, dtype)
        del fresh
        gc.collect()
        mx.eval(self._runner._forward_model.parameters())
        mx.clear_cache()
        # Metal releases the buffers when a later command completes.
        mx.eval(mx.array([1.0]))
        CompiledMLPBlocks.rebuild_traces(self._runner._forward_model)

    def load(self) -> None:
        """Load the configured model and install runner runtime state."""

        loaded_encoder_model = self._load_encoder_pooling()
        if loaded_encoder_model is not None:
            self._install_encoder_pooling_model(loaded_encoder_model)
            return

        request = GenerationLoadRequest.from_runner(self._runner, self._model_adapter)
        # Poolers that score hidden states never read lm_head: embeddings, and
        # d3's code readout, whose larger checkpoints ship no head tensor at
        # all. Pooling classify (Qwen3 reranker) reads lm_head logits, and
        # generation needs the head, so those loads keep failing strict load on
        # a headless checkpoint instead of the first forward pass.
        architectures = getattr(request.hf_config, "architectures", None) or ()
        with headless_load_scope(
            enabled=self._runner._is_pooling
            and (
                is_embed_pooling_architecture(architectures) or D3_ARCH in architectures
            )
        ):
            loaded_model = self._load_generation(request)

        # The uni executor loads the weights before constructing its disk tiers.
        # A Hub GGUF selector has resolved to the exact file used by the loader.
        config = self._runner.vllm_config
        if uses_metal_offloading(config):
            assert config.kv_transfer_config is not None
            extra = config.kv_transfer_config.kv_connector_extra_config
            checkpoint_dir = self._resolved_model_path
            for tier in extra.get("secondary_tiers") or ():
                tier["gguf_weights_path"] = (
                    request.gguf_source.weights_path if request.gguf_source else None
                )
                tier["checkpoint_dir"] = str(checkpoint_dir) if checkpoint_dir else None
                tier["longrope_short"] = bool(
                    self._model_adapter.longrope_overrides(request.model_config)
                )

        self._install_generation_model(loaded_model, request)

        # Runtime extensions may depend on dimensions derived from model_args.
        self.resolve_model_dims()
        self._install_runtime_extensions(
            loaded_model.model_args,
            request,
        )

    def install_pooling_backend(self) -> None:
        """Install the pooling backend after load-time model mutation."""
        runner = self._runner
        runner._pooling_backend = build_decoder_pooling_backend(
            runner._forward_model,
            runner.model_config,
            checkpoint_dir=self._resolved_model_path,
        )

    def install_decode_dispatch(self) -> None:
        """Install the compiled-MLP decode dispatch."""
        if self._runner._is_pooling:
            # Pooling runners never decode; their backends may also wrap the
            # model in non-nn.Module shims the installer must not walk.
            return
        if getattr(self._runner.vllm_config, "lora_config", None) is not None:
            # LoRA setup rebinds projection modules inside the blocks after
            # install and swaps adapter state per batch; a compiled trace
            # would freeze that state at first call. LoRA serves stay eager.
            return
        CompiledMLPBlocks.install(self._runner._forward_model)

    def resolve_model_dims(self) -> None:
        """Resolve loaded model args into runner attention/cache dimensions."""
        args = self._runner.model_args
        num_loops = find_num_loops(self._runner.model)
        default_head_dim = self._install_runner_attention_dims(args, num_loops)
        self._install_yoco_cache_mapping(args)
        self._install_per_layer_attention_metadata(args, default_head_dim)
        self._reject_unsupported_looped_configs(num_loops)
        self._reject_pipeline_parallel_with_per_layer_metadata()
        self._install_hybrid_state_plan(args)

    def _load_encoder_pooling(self) -> LoadedEncoderBackend | None:
        runner = self._runner
        if not runner._is_pooling or not supports_encoder_pooling_backend(
            runner.model_config
        ):
            return None

        if runner.pp is not None and runner.pp.size > 1:
            raise NotImplementedError(
                "Metal encoder pooling does not support pipeline parallelism yet."
            )
        if runner.vllm_config.lora_config is not None:
            raise NotImplementedError(
                "Metal encoder pooling does not support LoRA yet."
            )

        return load_encoder_pooling_backend(
            runner.model_config, HubCache.from_config(runner.vllm_config)
        )

    def _load_generation(
        self,
        request: GenerationLoadRequest,
    ) -> LoadedGenerationModel:
        if request.backbone_mode == "text_sidecar" and request.is_vlm:
            return self._load_text_sidecar(request)
        model = self._load_generation_model(
            request.model_name,
            request.is_vlm,
            model_config=request.model_config,
            target_dtype=request.target_dtype,
            gguf_source=request.gguf_source,
            lazy_weights=request.lazy_weights,
        )
        return LoadedGenerationModel(
            model=model,
            model_args=self._extract_model_args(model, request.is_vlm),
        )

    def _load_text_sidecar(
        self, request: GenerationLoadRequest
    ) -> LoadedGenerationModel:
        """Gemma 4: mlx_lm text model as today, plus the mlx-vlm vision sidecar.

        Everything here is fatal on failure: the frontend already accepts
        images for this model, so a silent text-only fallback would leave
        the engine to die on the first image request.
        """
        if self._runner.vllm_config.speculative_config is not None:
            raise RuntimeError(
                "Gemma 4 vision sidecar cannot run with speculative decoding; "
                "disable the drafter or set VLLM_METAL_MULTIMODAL_MODE=text-only."
            )
        if get_config().turboquant:
            raise RuntimeError(
                "Gemma 4 vision sidecar needs an unquantized KV cache (bidirectional "
                "image attention reads it back); drop turboquant from "
                "--additional-config or run text-only"
            )
        text_config = (
            getattr(request.hf_config, "text_config", None) or request.hf_config
        )
        if getattr(text_config, "attn_logit_softcapping", None):
            raise RuntimeError(
                "Gemma 4 vision sidecar: bidirectional image attention does not "
                "support logit softcap or attention sinks"
            )
        model = self._load_generation_model(
            request.model_name,
            False,
            model_config=request.model_config,
            target_dtype=request.target_dtype,
            gguf_source=None,
            lazy_weights=request.lazy_weights,
        )
        backbone = getattr(getattr(model, "language_model", None), "model", None)
        for layer in getattr(backbone, "layers", None) or []:
            if getattr(getattr(layer, "self_attn", None), "sinks", None) is not None:
                raise RuntimeError(
                    "Gemma 4 vision sidecar: bidirectional image attention does not "
                    "support logit softcap or attention sinks"
                )
        assert request.sidecar_checkpoint is not None  # set by from_runner
        sidecar = Gemma4VisionSidecar.load(request.sidecar_checkpoint)
        return LoadedGenerationModel(
            model=model,
            model_args=self._extract_model_args(model, False),
            sidecar=sidecar,
        )

    def _install_encoder_pooling_model(
        self,
        loaded_model: LoadedEncoderBackend,
    ) -> None:
        runner = self._runner
        runner.model = loaded_model.model
        runner._is_vlm = False
        runner._multimodal_adapter = None
        runner.encoder_cache = None
        runner.model_args = loaded_model.model_args
        runner._vocab_size = int(loaded_model.model_args["vocab_size"])
        runner._pooling_backend = loaded_model.pooling_backend
        logger.debug("Model args: %s", loaded_model.model_args)

    def _load_generation_model(
        self,
        model_name: str,
        is_vlm: bool,
        *,
        model_config: Any | None = None,
        target_dtype: Any | None = None,
        gguf_source: GGUFLoadSource | None = None,
        lazy_weights: bool = False,
    ) -> Any:
        """Load a text or VLM generation model."""

        model_config = (
            self._runner.model_config if model_config is None else model_config
        )
        provider = self._model_adapter.generation_model_provider(
            getattr(model_config, "hf_config", None), is_multimodal=is_vlm
        )
        use_mlx_vlm = provider == "mlx-vlm"
        if not is_vlm and target_dtype is None:
            target_dtype = TORCH_TO_MLX_DTYPE[model_config.dtype]

        start_time = time.time()
        if gguf_source is None and not is_vlm:
            gguf_source = GGUFLoadSource.from_model_config(
                model_config,
                self._runner.vllm_config.load_config,
            )
        is_gguf = gguf_source is not None
        revision = model_config.revision
        hub = HubCache.from_config(self._runner.vllm_config)
        awq_loader = (
            None
            if is_gguf or use_mlx_vlm
            else AWQQuantLoader.for_model(
                model_name,
                revision=revision,
                token=hub.token,
                cache_dir=hub.cache_dir,
            )
        )

        expert_cache_bytes = moe_expert_cache_bytes(
            self._runner.vllm_config.additional_config
        )
        if expert_cache_bytes and (use_mlx_vlm or awq_loader is not None):
            raise NotImplementedError(
                "MoE expert offloading supports mlx-lm text models and their GGUF "
                "files only, not AWQ models or models that load through MLX-VLM."
            )

        # Only the mlx_lm text loader below may set the sleep-reload path.
        # Clearing it here keeps AWQ, GGUF, and mlx-vlm loads out of sleep
        # level 2 even when they set ``_resolved_model_path`` for other uses.
        self._sleep_reload_path = None

        # Load lazily and keep the language model, so the encoders' weights are
        # never read.
        vlm_text_only = (
            not is_vlm
            and getattr(model_config.hf_config, "model_type", None)
            in MLX_VLM_TEXT_ONLY_MODEL_TYPES
        )
        config_overrides = self._model_adapter.longrope_overrides(model_config)
        if is_gguf:
            load_label = "GGUF model"
            model = self._load_gguf_text_model(
                gguf_source,
                target_dtype,
                expert_cache_bytes,
                use_mlx_vlm=use_mlx_vlm,
            )
            if vlm_text_only:
                model = model.language_model

        elif use_mlx_vlm:
            load_label = "MLX-VLM model"
            model_path = hub.snapshot(
                model_name,
                revision=revision,
                # Match the asset types accepted by mlx_vlm.utils.get_model_path.
                allow_patterns=[
                    "*.json",
                    "*.jsonl",
                    "*.safetensors",
                    "*.py",
                    "*.model",
                    "*.tiktoken",
                    "*.txt",
                    "*.jinja",
                ],
            )
            self._resolved_model_path = model_path
            model = mlx_vlm_load_model(model_path, lazy=lazy_weights or vlm_text_only)
            if vlm_text_only:
                model = model.language_model
                if not lazy_weights:
                    # Bound checkpoint conversion work per Metal command buffer.
                    for layer in model.model.layers:
                        mx.eval(layer.parameters())
                    mx.eval(model.parameters())
            ensure_lfm2_vl_torch_outputs(
                getattr(model_config.hf_config, "model_type", None)
            )

        elif awq_loader is not None:
            load_label = "AWQ model"
            model = self._load_awq_text_model(
                model_name,
                awq_loader,
                revision=revision,
                token=hub.token,
                cache_dir=hub.cache_dir,
                config_overrides=config_overrides,
            )

        else:
            load_label = "MLX-LM model"
            model = self._load_mlx_lm_text_model(
                model_name,
                lazy=lazy_weights or bool(expert_cache_bytes),
                token=hub.token,
                cache_dir=hub.cache_dir,
                revision=revision,
                config_overrides=config_overrides,
            )
            if expert_cache_bytes:
                model_dir = self._resolved_model_path
                assert model_dir is not None  # set by _load_mlx_lm_text_model
                store = offload_experts(
                    model, find_expert_stacks(model, model_dir), expert_cache_bytes
                )
                try:
                    # Loaded lazily so the experts were never read; load the rest.
                    mx.eval(model.parameters())
                except BaseException:
                    store.close()
                    raise
                self._runner._expert_store = store

        loaded_from = (
            gguf_source.weights_path if gguf_source is not None else model_name
        )
        logger.info(
            "%s loaded in %.2fs: %s",
            load_label,
            time.time() - start_time,
            loaded_from,
        )
        return model

    def _load_gguf_text_model(
        self,
        source: GGUFLoadSource,
        target_dtype: Any,
        expert_cache_bytes: int,
        *,
        use_mlx_vlm: bool,
    ) -> Any:
        """Load a GGUF checkpoint through the optional GGUF owner."""
        from vllm_metal.gguf.loader import GGUFModelLoader

        loader = GGUFModelLoader(
            source.weights_path,
            config_dir=source.config_dir,
            target_dtype=target_dtype,
            expert_cache_bytes=expert_cache_bytes,
            use_mlx_vlm=use_mlx_vlm,
        )
        model = loader.load()
        if loader.expert_store is not None:
            self._runner._expert_store = loader.expert_store
        return model

    def _load_awq_text_model(
        self,
        model_name: str,
        awq_loader: AWQQuantLoader,
        *,
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | None = None,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> Any:
        model_path = resolve_mlx_lm_model_path(
            model_name, revision=revision, token=token, cache_dir=cache_dir
        )
        self._resolved_model_path = model_path
        with _mlx_lm_compatible_model_path(model_path) as compatible_model_name:
            return awq_loader.load(
                str(compatible_model_name),
                revision=revision,
                token=token,
                cache_dir=cache_dir,
                config_overrides=config_overrides,
            )

    def _load_mlx_lm_text_model(
        self,
        model_name: str,
        *,
        lazy: bool = False,
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | None = None,
        config_overrides: Mapping[str, Any] | None = None,
    ) -> Any:
        model_path = resolve_mlx_lm_model_path(
            model_name, revision=revision, token=token, cache_dir=cache_dir
        )
        # Pooling backends read checkpoint files next to the weights
        # (d3's readout), so remember the directory the loader actually used:
        # re-resolving it from the config string needs the Hub and rejects any
        # snapshot that is missing a file the loader never asked for.
        self._resolved_model_path = model_path
        # Sleep level 2 reloads through this same mlx_lm loader. AWQ and
        # mlx-vlm paths also set ``_resolved_model_path`` but must not set this.
        self._sleep_reload_path = model_path
        with _mlx_lm_compatible_model_path(model_path) as compatible_model_name:
            model, _ = mlx_lm_load_model(
                compatible_model_name, lazy=lazy, model_config=config_overrides
            )
        return model

    def _install_generation_model(
        self,
        loaded_model: LoadedGenerationModel,
        request: GenerationLoadRequest,
    ) -> None:
        """Install loaded generation state used by runner execution paths."""

        runner = self._runner
        runner.model = loaded_model.model
        runner._is_vlm = request.is_vlm

        # Adapter state follows the effective VLM mode, not the raw config flag.
        multimodal_adapter = (
            self._model_adapter.build_multimodal_adapter(
                loaded_model.model, request.hf_config, sidecar=loaded_model.sidecar
            )
            if request.is_vlm
            else None
        )
        runner._multimodal_adapter = multimodal_adapter
        runner.encoder_cache = (
            EncoderCache() if multimodal_adapter is not None else None
        )

        # Dimension resolution reads model_args immediately after this phase.
        runner.model_args = loaded_model.model_args
        if runner.model_args.get("model_type") == "inkling2_loop_text":
            from vllm_metal.attention.runtime.inkling2 import Inkling2Plan

            config = runner.vllm_config
            spec = config.speculative_config
            if (
                (
                    spec is not None
                    and getattr(spec, "method", None) not in ("dflash", "dspark")
                )
                or config.lora_config is not None
                or config.parallel_config.pipeline_parallel_size != 1
                or config.kv_transfer_config is not None
                or get_config().turboquant
            ):
                raise NotImplementedError(
                    "Inkling Mini currently requires single-GPU text generation "
                    "without LoRA, KV transfer, TurboQuant, or unsupported "
                    "speculative methods (only dflash and dspark are supported)."
                )
            runner.inkling2_plan = Inkling2Plan.from_config(runner.model.config)
            runner.model_args["vocab_size"] = runner.model.config.unpadded_vocab_size
        runner._vocab_size = int(loaded_model.model_args["vocab_size"])
        logger.debug("Model args: %s", loaded_model.model_args)

    def _install_runner_attention_dims(
        self, args: dict[str, Any], num_loops: int = 1
    ) -> int | None:
        """Install runner-wide attention dims and return the default head_dim."""
        base_num_layers = args.get("num_hidden_layers") or args.get("n_layers")
        num_layers = int(base_num_layers) * num_loops if base_num_layers else None
        num_attention_heads = args.get("num_attention_heads")
        num_kv_heads = (
            args.get("num_key_value_heads")
            or args.get("n_kv_heads")
            or num_attention_heads
        )
        hidden_size = args.get("hidden_size")
        default_head_dim = args.get("head_dim") or (
            hidden_size // num_attention_heads
            if hidden_size and num_attention_heads
            else None
        )
        head_dim = self._model_adapter.resolve_max_head_dim(args, default_head_dim)

        if not num_layers or not num_kv_heads or not head_dim:
            raise ValueError(
                "Cannot resolve model dimensions from model_args: "
                f"num_layers={num_layers!r}, num_kv_heads={num_kv_heads!r}, "
                f"head_dim={head_dim!r}. "
                f"Available keys: {sorted(args.keys())}"
            )

        runner = self._runner
        runner.num_layers = int(num_layers)
        runner.num_kv_heads = int(num_kv_heads)
        runner.head_dim = int(head_dim)

        if runner.is_mla:
            runner.num_kv_heads = 1
            runner.head_dim = int(args["kv_lora_rank"]) + int(
                args.get("qk_rope_head_dim", MLA_DEFAULT_QK_ROPE_HEAD_DIM)
            )
        return int(default_head_dim) if default_head_dim is not None else None

    def _reject_unsupported_looped_configs(self, num_loops: int) -> None:
        if num_loops <= 1:
            return
        runner = self._runner
        if runner.pp is not None and runner.pp.size > 1:
            raise NotImplementedError(
                "Pipeline parallelism does not support weight-tied looped models "
                f"(num_loops={num_loops})."
            )
        if (
            runner._yoco_cache_mapping is not None
            or runner.is_hybrid
            or runner.is_mla
            or runner.kv_heads_per_layer is not None
            or runner.head_dim_per_layer is not None
        ):
            raise NotImplementedError(
                "Weight-tied looped models (num_loops > 1) are supported only "
                "for uniform SDPA attention."
            )

    def _install_yoco_cache_mapping(self, args: dict[str, Any]) -> None:
        """Install YOCO layer-to-cache mapping when the model uses shared KV."""
        yoco = self._model_adapter.build_yoco_cache_mapping(args)
        self._runner._yoco_cache_mapping = yoco
        self._runner.num_kv_cache_layers = (
            yoco[0] if yoco is not None else self._runner.num_layers
        )

    def _install_per_layer_attention_metadata(
        self,
        args: dict[str, Any],
        default_head_dim: int | None,
    ) -> None:
        """Install per-layer KV and sliding-window metadata."""
        # Use the default head_dim before any global-attention widening so
        # sliding-attention layers keep their true cache shape.
        if default_head_dim is not None:
            per_layer = self._model_adapter.build_per_layer_kv_shapes(
                args,
                num_layers=self._runner.num_layers,
                num_kv_heads=self._runner.num_kv_heads,
                head_dim=default_head_dim,
            )
        else:
            per_layer = None
        if per_layer is not None:
            self._runner.kv_heads_per_layer, self._runner.head_dim_per_layer = per_layer
        else:
            self._runner.kv_heads_per_layer = None
            self._runner.head_dim_per_layer = None

        self._runner.sliding_window_per_layer = (
            self._model_adapter.build_sliding_window_per_layer(
                args, self._runner.num_layers, model=self._runner.model
            )
        )

    def _reject_pipeline_parallel_with_per_layer_metadata(self) -> None:
        """Reject PP until per-layer metadata is stage-sliced."""
        # PP layer indices are stage-local; these metadata lists are still global.
        if (
            self._runner.pp is not None
            and self._runner.pp.size > 1
            and (
                self._runner.sliding_window_per_layer is not None
                or self._runner.kv_heads_per_layer is not None
                or self._runner.head_dim_per_layer is not None
            )
        ):
            raise NotImplementedError(
                "Pipeline parallelism is not supported for models with non-uniform "
                "per-layer KV (interleaved sliding-window / per-layer KV heads or "
                "head dims, e.g. Gemma4)."
            )

    def _install_hybrid_state_plan(self, args: dict[str, Any]) -> None:
        """Resolve the state family that owns this model's hybrid layers."""
        if self._runner.is_hybrid:
            model_config = self._runner.model_config
            model_cls, _ = model_config.registry.resolve_model_cls(
                model_config.architecture, model_config=model_config
            )
            plan = build_hybrid_runtime_plan(
                args,
                self._runner.num_layers,
                model_cls.get_mamba_state_dtype_from_config(self._runner.vllm_config),
            )
            gdn_state = plan.state_kind(GDN_STATE_KIND)
            if gdn_state is not None:
                conv, ssm = gdn_state.state_dtypes
                if ssm != torch.float32 and not (model_config.dtype == conv == ssm):
                    raise ValueError(
                        "GDN requires matching model/cache dtypes or "
                        "--mamba-ssm-cache-dtype float32."
                    )
                # Verify scans round state only at the span end; low-precision
                # decode rounds after every token, producing a different state.
                if (
                    self._runner.vllm_config.speculative_config is not None
                    and ssm != torch.float32
                ):
                    raise NotImplementedError(
                        "Speculative decoding on hybrid GDN targets requires "
                        "float32 recurrent state; pass "
                        "--mamba-ssm-cache-dtype float32."
                    )
            self._runner.hybrid_runtime_plan = plan

    def _install_runtime_extensions(
        self,
        model_args: Mapping[str, Any],
        request: GenerationLoadRequest,
    ) -> None:
        """Install optional runtime extensions after model dimensions resolve."""

        runner = self._runner

        # Clear stale extension state before loading replacement extensions.
        runner._gemma4_mtp_assistant = None
        gemma4_mtp_assistant = Gemma4MTPAssistantLoader().load_if_needed(
            speculative_config=runner.vllm_config.speculative_config,
            target_model_args=model_args,
            hub=HubCache.from_config(runner.vllm_config, draft=True),
        )
        runner.kv_cache_dtype = request.target_dtype
        runner._gemma4_mtp_assistant = gemma4_mtp_assistant

    def _extract_model_args(self, model: Any, is_vlm: bool) -> dict[str, Any]:
        # Both the .args (mlx-lm) and .config (HF) paths may expose a nested
        # ``text_config`` (e.g. Gemma4 via mlx-lm); the merge below flattens
        # its keys onto the top level so every key sits in one flat dict.
        model_args = getattr(model, "args", None)
        if model_args is not None:
            model_values = self._config_to_mapping(model_args)
        else:
            config = getattr(model, "config", None)
            if config is None:
                raise ValueError(
                    "Cannot extract model config: model has neither .args nor "
                    ".config attribute."
                )

            config_values = self._config_to_mapping(config)
            if is_vlm and "text_config" in config_values:
                model_values = self._config_to_mapping(config_values["text_config"])
            elif is_vlm and getattr(config, "lm_config", None) is not None:
                model_values = self._config_to_mapping(config.lm_config)
            else:
                model_values = config_values

        text_config = model_values.get("text_config")
        if text_config is None:
            return model_values

        merged_values = dict(model_values)
        text_values = self._config_to_mapping(text_config)
        # mlx-lm builds the text sub-model from this raw dict and resolves the
        # omitted keys on its args, so read those off the built module.
        language_model = getattr(model, "language_model", None)
        resolved_text_args = getattr(language_model, "args", None)
        if resolved_text_args is not None:
            for key, value in self._config_to_mapping(resolved_text_args).items():
                text_values.setdefault(key, value)
        for key, value in text_values.items():
            merged_values.setdefault(key, value)
        return merged_values

    def _config_to_mapping(self, config: Any) -> dict[str, Any]:
        if isinstance(config, Mapping):
            return dict(config)
        return dict(vars(config))
