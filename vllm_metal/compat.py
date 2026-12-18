# SPDX-License-Identifier: Apache-2.0
"""Compatibility patches for vLLM + transformers version mismatches.

Most patches run at platform registration; model-registry compatibility uses
the later general-plugin hook. Unexpected runtime errors remain visible.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_APPLIED = False
_HEADLESS_LOAD_SCOPE: ContextVar[bool] = ContextVar(
    "vllm_metal_headless_load_scope", default=False
)
_QWEN35_FP8_BLOCK_SIZE = 128
_QWEN3_BACKBONE_ROOTS = frozenset({"embed_tokens", "layers", "norm", "lm_head"})
_EXAONE4_LAYER_TYPE = {"L": "sliding_attention", "G": "full_attention"}


def register_model_compat() -> None:
    """Register Metal's LFM3 overrides and missing HF config metadata.

    MLX executes the model, while vLLM still queries registered model classes
    and HF configs for hybrid capabilities, state-cache metadata and multimodal
    processing. The general-plugin hook runs before ModelConfig inspection,
    after vllm.config is importable; registering in apply_compat_patches would
    create an import cycle.
    """
    if os.environ.get("VLLM_METAL_BACKEND", "mlx") != "mlx":
        return
    from vllm.platforms import current_platform

    from vllm_metal.platform import MetalPlatform

    if not isinstance(current_platform, MetalPlatform):
        return

    # The platform plugin loads during vLLM import, before vllm.sampling_params
    # is initialized; the general-plugin hook runs once vLLM is fully imported.
    _patch_vllm_generation_config_stop_tokens()

    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        Qwen4ExpForConditionalGenerationConfig,
        register_model_config,
    )

    from vllm_metal.patches.nanbeige_config import NanbeigeConfig
    from vllm_metal.patches.prism_hadamard_config import PrismHadamardQwen35Config

    # vLLM supplies the Inkling configs, but its model implementations import
    # NVIDIA-only operators. Keep text-serving and draft metadata for the MLX
    # runner.
    ModelRegistry.register_model(
        "Inkling2LoopForConditionalGeneration",
        "vllm_metal.patches.inkling2_registry:Inkling2LoopForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Inkling2DSparkModel",
        "vllm_metal.patches.inkling2_registry:Inkling2DSparkModel",
    )

    # SCAFFOLDING: remove once the pinned Transformers registers nanbeige.
    # Without it, Nanbeige 4.2 checkpoints load only with --trust-remote-code.
    if "nanbeige" not in CONFIG_MAPPING:
        AutoConfig.register("nanbeige", NanbeigeConfig)

    # SCAFFOLDING: remove once the pinned Transformers registers qwen4_moe.
    _register_qwen4_moe_config()

    # SCAFFOLDING: remove when the vLLM pin includes vllm#71659, which maps
    # qwen4_moe checkpoints onto vLLM's own Qwen4Exp model and config hook.
    if "Qwen4MoeForConditionalGeneration" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "Qwen4MoeForConditionalGeneration",
            "vllm.models.qwen4_exp:Qwen4ExpForConditionalGeneration",
        )
        register_model_config(
            "Qwen4MoeForConditionalGeneration", Qwen4ExpForConditionalGenerationConfig
        )

    # SCAFFOLDING: remove once Transformers registers prism_hadamard_qwen35 and
    # the packs declare architectures.
    if "prism_hadamard_qwen35" not in CONFIG_MAPPING:
        AutoConfig.register("prism_hadamard_qwen35", PrismHadamardQwen35Config)

    # SCAFFOLDING: remove when the MLX LFM3 adapters accept the placeholders and
    # processor outputs of vLLM's native LFM3-VL and LFM3-Audio classes; until
    # then these replace vLLM's registrations. LFM3 text runs on vLLM's own.
    ModelRegistry.register_model(
        "Lfm3VlForConditionalGeneration",
        "vllm_metal.patches.lfm3_registry:Lfm3VlForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "Lfm3AudioForConditionalGeneration",
        "vllm_metal.patches.lfm3_audio_registry:Lfm3AudioForConditionalGeneration",
    )


def _register_qwen4_moe_config() -> None:
    """Load qwen4_moe configs, and so their tokenizers, without remote code."""
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from vllm_metal.patches.qwen4_moe_config import Qwen4MoeConfig

    if "qwen4_moe" not in CONFIG_MAPPING:
        AutoConfig.register("qwen4_moe", Qwen4MoeConfig)


def apply_compat_patches() -> None:
    """Apply all known compatibility patches (idempotent)."""
    global _APPLIED  # noqa: PLW0603
    if _APPLIED:
        return
    _APPLIED = True
    _patch_torch_mps_empty_host_cache()
    _apply_bytelevel_patch_during_registration()
    _patch_mlx_lm_qwen35_fp8_sanitize()
    _patch_mlx_lm_qwen3_flat_weight_prefix()
    _patch_mlx_lm_d3_weight_layout()
    _patch_mlx_lm_minicpm4_model_type()
    _patch_mlx_lm_qwen35_text_model_type()
    _patch_mlx_lm_muse_glimmer_vision_keys()
    _patch_transformers_exaone4_config()
    _patch_vllm_generation_config_stop_tokens()


def _patch_torch_mps_empty_host_cache() -> None:
    """Avoid PyTorch's unsupported MPS host-cache cleanup during vLLM exit."""
    import torch

    original = getattr(torch.accelerator, "empty_host_cache", None)
    if original is None or getattr(original, "_metal_mps_guard", False):
        return

    @wraps(original)
    def empty_host_cache() -> None:
        accelerator = torch.accelerator.current_accelerator()
        # MLX owns model memory, and MPS has no pinned-host caching allocator.
        # Calling PyTorch's native emptyHostCache on MPS can segfault.
        if accelerator is not None and accelerator.type == "mps":
            return
        original()

    empty_host_cache._metal_mps_guard = True  # type: ignore[attr-defined]
    torch.accelerator.empty_host_cache = empty_host_cache


def _apply_bytelevel_patch_during_registration() -> None:
    """Best-effort install while vLLM may still be partially imported."""
    try:
        ensure_vllm_bytelevel_tokenizer_patch()
    except ImportError as exc:
        logger.debug("Deferring vLLM ByteLevel tokenizer patch: %s", exc)


def _exaone4_layer_types_from_pattern(
    pattern: str, num_hidden_layers: int
) -> list[str]:
    """Expand mlx-lm's repeating EXAONE ``L`` / ``G`` attention pattern.

    mlx-lm selects representative local and global caches with ``index()``, so
    both layer kinds are required whenever a pattern is present.
    """
    if not pattern or set(pattern) != set(_EXAONE4_LAYER_TYPE):
        raise ValueError(
            "EXAONE 4.0 sliding_window_pattern must be a non-empty "
            "string containing both 'L' and 'G' and no other characters."
        )
    return [
        _EXAONE4_LAYER_TYPE[pattern[i % len(pattern)]] for i in range(num_hidden_layers)
    ]


def _patch_transformers_exaone4_config() -> None:
    """Guard ``Exaone4Config`` against invalid layer-type derivation.

    transformers' ``Exaone4Config.__post_init__`` sets
    ``sliding_window_pattern = 0`` when ``sliding_window is None`` (EXAONE 4.0
    checkpoints without a sliding window, e.g. ``EXAONE-4.0-1.2B``), then derives
    ``layer_types`` via ``(i + 1) % sliding_window_pattern`` — a
    ``ZeroDivisionError``. It also applies the same modulo to string patterns
    such as ``mlx-community/EXAONE-4.0-32B-4bit``'s ``"LLLG"``, raising
    ``TypeError`` when ``layer_types`` is absent. vLLM's ``AutoConfig`` step then
    fails before vllm-metal can invoke mlx-lm or run a forward pass.

    Pre-populate ``layer_types`` as all ``"full_attention"`` (the real layout of
    a no-sliding-window model), or expand an ``L`` / ``G`` string pattern to the
    corresponding sliding / full attention sequence. Integer patterns and
    explicit ``layer_types`` keep transformers' own behavior.

    TODO: remove once the supported transformers release handles zero and string
    ``sliding_window_pattern`` values (tracked upstream in transformers).
    """
    try:
        from transformers.models.exaone4 import configuration_exaone4
    except ImportError as exc:
        logger.debug("Skipping Exaone4 config compatibility patch: %s", exc)
        return

    config_cls = getattr(configuration_exaone4, "Exaone4Config", None)
    if config_cls is None or getattr(config_cls, "_vllm_metal_exaone4_patched", False):
        return

    original_post_init = config_cls.__post_init__

    def _patched_post_init(self: Any, **kwargs: Any) -> Any:
        if self.layer_types is None and self.sliding_window is None:
            self.layer_types = ["full_attention"] * self.num_hidden_layers
        elif self.layer_types is None and isinstance(self.sliding_window_pattern, str):
            self.layer_types = _exaone4_layer_types_from_pattern(
                self.sliding_window_pattern, self.num_hidden_layers
            )
        return original_post_init(self, **kwargs)

    config_cls.__post_init__ = _patched_post_init
    config_cls._vllm_metal_exaone4_patched = True
    logger.debug("Installed Exaone4 config compatibility patch")


def _metal_ray_local_gpu_ids(
    node_id: str,
    assigned: Mapping[str, float] | None,
    key: str,
) -> tuple[str, list[int]]:
    """Resolve a Metal Ray worker's ``(node_id, local_gpu_ids)`` from its resources.

    The Apple GPU is advertised as a custom Ray resource (``key``, e.g. "mlx")
    that never appears in ``get_accelerator_ids()`` — only in the worker's
    assigned resources. One Apple GPU per node means the local index list is
    ``[0]``. Fails loud if the worker was not scheduled onto a ``key`` resource:
    that is the only way the override is reachable in a correct setup, so a miss
    means a misconfigured ``ray start`` rather than a recoverable state.

    Kept module-level (rather than nested in the override) so the resolution
    logic is unit-testable without a live Ray cluster.
    """
    count = int((assigned or {}).get(key, 0))
    if count < 1:
        raise RuntimeError(
            f"Metal Ray worker on node {node_id} was not assigned a {key!r} "
            f"resource (assigned={assigned}). Start each node with "
            f"ray start --resources='{{\"{key}\": 1}}'"
        )
    return node_id, list(range(count))


# The Ray worker actor method the Metal override tracks. vLLM renamed it from
# ``get_node_and_gpu_ids`` (<=0.23) to ``get_node_and_physical_gpu_ids`` (0.24.0,
# #463). The override is permanent (Apple GPUs never become a Ray accelerator
# family), so only this NAME is version-coupled; ``_install_metal_override``
# fails loud when it is absent so the next rename surfaces at startup.
_RAY_WORKER_GPU_IDS_METHOD = "get_node_and_physical_gpu_ids"


def _install_metal_override(cls: Any) -> None:
    """Replace ``cls``'s physical-GPU-ids Ray actor method with the Metal override.

    Apple GPUs are not a Ray-recognized accelerator family, so a custom Ray
    resource ("mlx") never appears in
    ``ray.get_runtime_context().get_accelerator_ids()`` — only in
    ``get_assigned_resources()``.  The stock method indexes
    ``get_accelerator_ids()[ray_device_key]`` and would ``KeyError``.  We read
    the assigned custom resource instead (one Apple GPU per node -> local index
    ``[0]``), failing loud if a worker was not scheduled onto an "mlx" resource.

    Kept module-level and taking ``cls`` (like ``_metal_ray_local_gpu_ids``) so
    the install and its fail-fast are unit-testable without a live Ray cluster.
    """
    if getattr(cls, "_metal_patched", False):
        return
    if not hasattr(cls, _RAY_WORKER_GPU_IDS_METHOD):
        raise RuntimeError(
            f"Ray worker actor {cls.__name__} has no {_RAY_WORKER_GPU_IDS_METHOD!r} "
            "method; vllm-metal's Metal Ray override tracks that upstream name and "
            "vLLM appears to have renamed it. Update vllm_metal.compat for the "
            "installed vLLM version."
        )

    def get_node_and_physical_gpu_ids(self) -> tuple[str, list[int]]:  # noqa: ANN001
        import ray as _ray
        from vllm.platforms import current_platform

        rc = _ray.get_runtime_context()
        return _metal_ray_local_gpu_ids(
            rc.get_node_id(),
            rc.get_assigned_resources(),
            current_platform.ray_device_key,
        )

    setattr(cls, _RAY_WORKER_GPU_IDS_METHOD, get_node_and_physical_gpu_ids)
    cls._metal_patched = True
    logger.info(
        "vllm_metal: patched Ray V2 worker %s on %s (Apple-GPU custom Ray resource)",
        _RAY_WORKER_GPU_IDS_METHOD,
        cls.__name__,
    )


def _patch_ray_distributed() -> None:
    """Install the Metal Ray worker override on the default Ray V2 executor.

    vllm-metal supports only the default Ray V2 executor, whose worker actor is
    ``RayWorkerProc``. Installed in each Ray worker via the
    ``worker_process_setup_hook`` wired in ``MetalPlatform.check_and_update_config``
    — it runs at worker startup, before the first actor call. This is the only
    mechanism that works for real Ray: the driver never calls the method locally,
    actors re-import the class fresh in their own processes, and the lazy
    plugin-load path inside a worker runs too late (it would fire *inside* the
    unpatched method's first call).
    """
    from vllm.v1.executor.ray_executor_v2 import RayWorkerProc

    _install_metal_override(RayWorkerProc)


def _decoder_tree_contains_type(value: Any, decoder_type: str) -> bool:
    if isinstance(value, dict):
        if value.get("type") == decoder_type:
            return True
        return any(
            _decoder_tree_contains_type(child, decoder_type) for child in value.values()
        )
    if isinstance(value, list):
        return any(_decoder_tree_contains_type(child, decoder_type) for child in value)
    return False


def _tokenizer_json_decoder_uses_bytelevel(tokenizer_json: Path) -> bool:
    try:
        with tokenizer_json.open("r", encoding="utf-8") as handle:
            tokenizer_data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return False
    return _decoder_tree_contains_type(tokenizer_data.get("decoder"), "ByteLevel")


def _loaded_tokenizer_decoder_uses_bytelevel(tokenizer: Any) -> bool:
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
    decoder = getattr(backend_tokenizer, "decoder", None)
    return "ByteLevel" in repr(decoder)


def _candidate_tokenizer_json_paths(
    tokenizer: Any,
    path_or_repo_id: str | Path,
) -> list[Path]:
    paths: list[Path] = []

    init_kwargs = getattr(tokenizer, "init_kwargs", {}) or {}
    tokenizer_file = init_kwargs.get("tokenizer_file")
    if tokenizer_file:
        paths.append(Path(tokenizer_file))

    path = Path(path_or_repo_id)
    if path.is_dir():
        paths.append(path / "tokenizer.json")

    name_or_path = getattr(tokenizer, "name_or_path", None)
    if name_or_path:
        name_path = Path(name_or_path)
        if name_path.is_dir():
            paths.append(name_path / "tokenizer.json")

    deduped: list[Path] = []
    seen: set[Path] = set()
    for candidate in paths:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            deduped.append(candidate)
    return deduped


def _cached_tokenizer_json_path(
    path_or_repo_id: str | Path,
    from_pretrained_kwargs: Mapping[str, Any],
) -> Path | None:
    try:
        from transformers.utils import cached_file
    except ImportError:
        return None

    cached_kwargs: dict[str, Any] = {
        "_raise_exceptions_for_connection_errors": False,
        "_raise_exceptions_for_gated_repo": False,
        "_raise_exceptions_for_missing_entries": False,
    }
    for key in (
        "cache_dir",
        "force_download",
        "proxies",
        "token",
        "revision",
        "local_files_only",
        "subfolder",
        "repo_type",
        "user_agent",
        "_commit_hash",
    ):
        value = from_pretrained_kwargs.get(key)
        if value is not None:
            cached_kwargs[key] = value
    if "cache_dir" not in cached_kwargs:
        download_dir = from_pretrained_kwargs.get("download_dir")
        if download_dir is not None:
            cached_kwargs["cache_dir"] = download_dir
    if "token" not in cached_kwargs:
        token = from_pretrained_kwargs.get("use_auth_token")
        if token is not None:
            cached_kwargs["token"] = token

    try:
        cached = cached_file(path_or_repo_id, "tokenizer.json", **cached_kwargs)
    except Exception:
        return None

    if not cached:
        return None
    path = Path(cached)
    return path if path.is_file() else None


def _find_bytelevel_tokenizer_json(
    tokenizer: Any,
    path_or_repo_id: str | Path,
    from_pretrained_kwargs: Mapping[str, Any],
) -> Path | None:
    for tokenizer_json in _candidate_tokenizer_json_paths(tokenizer, path_or_repo_id):
        if _tokenizer_json_decoder_uses_bytelevel(tokenizer_json):
            return tokenizer_json

    tokenizer_json = _cached_tokenizer_json_path(
        path_or_repo_id,
        from_pretrained_kwargs,
    )
    if tokenizer_json is None:
        return None
    if not _tokenizer_json_decoder_uses_bytelevel(tokenizer_json):
        return None
    return tokenizer_json


def _tokenizers_backend_kwargs(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    backend_kwargs = dict(kwargs)
    download_dir = backend_kwargs.pop("download_dir", None)
    if download_dir is not None and "cache_dir" not in backend_kwargs:
        backend_kwargs["cache_dir"] = download_dir
    return backend_kwargs


def _load_bytelevel_tokenizers_backend(
    path_or_repo_id: str | Path,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Any:
    from transformers.tokenization_utils_tokenizers import TokenizersBackend
    from vllm.tokenizers.hf import get_cached_tokenizer

    tokenizer = TokenizersBackend.from_pretrained(
        path_or_repo_id,
        *args,
        **_tokenizers_backend_kwargs(kwargs),
    )
    return get_cached_tokenizer(tokenizer)


def _maybe_load_bytelevel_tokenizers_backend(
    tokenizer: Any,
    path_or_repo_id: str | Path,
    args: tuple[Any, ...],
    from_pretrained_kwargs: Mapping[str, Any],
) -> Any:
    if _loaded_tokenizer_decoder_uses_bytelevel(tokenizer):
        return tokenizer

    tokenizer_json = _find_bytelevel_tokenizer_json(
        tokenizer,
        path_or_repo_id,
        from_pretrained_kwargs,
    )
    if tokenizer_json is None:
        return tokenizer

    tokenizer = _load_bytelevel_tokenizers_backend(
        path_or_repo_id,
        args,
        from_pretrained_kwargs,
    )
    logger.info(
        "Loaded TokenizersBackend from ByteLevel tokenizer.json after the "
        "serving tokenizer path loaded a non-ByteLevel decoder: %s",
        tokenizer_json,
    )
    return tokenizer


def ensure_vllm_bytelevel_tokenizer_patch() -> None:
    """Use TokenizersBackend at vLLM's serving tokenizer boundary when needed.

    Some MLX-community Qwen/DeepSeek redistributions ship a ByteLevel
    `tokenizer.json` but a `tokenizer_config.json` that can make newer
    transformers versions instantiate a Llama/SentencePiece-style decoder.
    That decoder leaves ByteLevel token pieces such as "\u0120" and "\u010a"
    in served text.

    Idempotent and safe to call repeatedly. Plugin activation may run while vLLM
    is partially initialized, so ``apply_compat_patches`` defers import failure
    and ``MetalPlatform.check_and_update_config`` retries after vLLM imports.
    """
    import sys

    import vllm.tokenizers.registry as tokenizer_registry
    from vllm.tokenizers.protocol import TokenizerLike

    sentinel = "_vllm_metal_bytelevel_decoder_patch"
    if getattr(tokenizer_registry, sentinel, False):
        return

    original_get_tokenizer = tokenizer_registry.get_tokenizer
    original_cached_get_tokenizer = tokenizer_registry.cached_get_tokenizer

    def _patched_get_tokenizer(
        tokenizer_name,
        *args,
        tokenizer_cls=TokenizerLike,
        trust_remote_code=False,
        revision=None,
        download_dir=None,
        **kwargs,
    ):
        tokenizer_mode, resolved_name, resolved_args, resolved_kwargs = (
            tokenizer_registry.cached_resolve_tokenizer_args(
                tokenizer_name,
                *args,
                trust_remote_code=trust_remote_code,
                revision=revision,
                download_dir=download_dir,
                **kwargs,
            )
        )
        tokenizer = original_get_tokenizer(
            tokenizer_name,
            *args,
            tokenizer_cls=tokenizer_cls,
            trust_remote_code=trust_remote_code,
            revision=revision,
            download_dir=download_dir,
            **kwargs,
        )

        if tokenizer_cls is not TokenizerLike or tokenizer_mode != "hf":
            return tokenizer

        # TODO(#337, transformers#45739): remove this local compatibility path
        # once vllm-metal's supported Transformers version handles ByteLevel
        # tokenizer.json + incorrect tokenizer_class mismatches upstream.
        return _maybe_load_bytelevel_tokenizers_backend(
            tokenizer,
            resolved_name,
            resolved_args,
            resolved_kwargs,
        )

    tokenizer_registry.get_tokenizer = _patched_get_tokenizer
    tokenizer_registry.cached_get_tokenizer = lru_cache(_patched_get_tokenizer)
    _rebind_tokenizer_aliases(
        sys.modules,
        {
            original_get_tokenizer: tokenizer_registry.get_tokenizer,
            original_cached_get_tokenizer: tokenizer_registry.cached_get_tokenizer,
        },
    )
    setattr(tokenizer_registry, sentinel, True)


def _rebind_tokenizer_aliases(modules, replacements) -> None:
    """Point every imported alias of the originals at the patched callables."""
    for module in list(modules.values()):
        name = getattr(module, "__name__", "")
        if module is None or not (name == "vllm" or name.startswith("vllm.")):
            continue
        for attr, value in list(getattr(module, "__dict__", {}).items()):
            for original, patched in replacements.items():
                if value is original:
                    setattr(module, attr, patched)


def _ceildiv(value: int, divisor: int) -> int:
    return -(-value // divisor)


def _shape_tuple(value: Any) -> tuple[int, ...]:
    return tuple(int(dim) for dim in getattr(value, "shape", ()))


def _validate_qwen35_fp8_block_scale_shape(
    weight: Any,
    scale_inv: Any,
    *,
    block_size: int = _QWEN35_FP8_BLOCK_SIZE,
) -> None:
    """Validate the FP8 scale shape before applying the fixed block layout."""
    weight_shape = _shape_tuple(weight)
    if len(weight_shape) < 2:
        return

    scale_shape = _shape_tuple(scale_inv)
    leading_shape = weight_shape[:-2]
    rows, cols = weight_shape[-2:]
    expected_scale_shape = (
        *leading_shape,
        _ceildiv(rows, block_size),
        _ceildiv(cols, block_size),
    )
    if scale_shape == expected_scale_shape:
        return

    raise ValueError(
        "Unsupported Qwen3.5/Qwen3.6 FP8 block scale shape: "
        f"weight shape={weight_shape}, weight_scale_inv shape={scale_shape}, "
        f"expected {expected_scale_shape} for {block_size}x{block_size} FP8 "
        "blocks."
    )


def _dequantize_qwen35_fp8_weight(
    weight: Any,
    scale_inv: Any,
    mx: Any,
    *,
    block_size: int = _QWEN35_FP8_BLOCK_SIZE,
) -> Any:
    _validate_qwen35_fp8_block_scale_shape(
        weight,
        scale_inv,
        block_size=block_size,
    )

    weight = mx.from_fp8(weight, dtype=mx.bfloat16)
    if weight.ndim < 2:
        return weight.astype(mx.bfloat16)

    leading_shape = weight.shape[:-2]
    rows, cols = weight.shape[-2:]
    pad_rows = (-rows) % block_size
    pad_cols = (-cols) % block_size
    pad_width = [(0, 0)] * len(leading_shape)
    pad_width.extend(((0, pad_rows), (0, pad_cols)))
    weight = mx.pad(weight, pad_width)
    block_rows = (rows + pad_rows) // block_size
    block_cols = (cols + pad_cols) // block_size
    weight = weight.reshape(
        (*leading_shape, block_rows, block_size, block_cols, block_size)
    )
    weight = (weight * scale_inv[..., :, None, :, None]).reshape(
        *leading_shape,
        rows + pad_rows,
        cols + pad_cols,
    )
    return weight[..., :rows, :cols].astype(mx.bfloat16)


def _dequantize_qwen35_fp8_weights(
    weights: Mapping[str, Any], mx: Any
) -> Mapping[str, Any]:
    if not any("weight_scale_inv" in key for key in weights):
        return weights

    new_weights: dict[str, Any] = {}
    for key, value in weights.items():
        if "weight_scale_inv" in key:
            weight_key = key.replace("_scale_inv", "")
            if weight_key not in weights:
                raise ValueError(
                    "Qwen3.5/Qwen3.6 FP8 checkpoint has "
                    f"{key!r} but is missing matching weight {weight_key!r}."
                )
            weight = weights[weight_key]
            new_weights[weight_key] = _dequantize_qwen35_fp8_weight(
                weight,
                value,
                mx,
            )
        elif "activation_scale" in key:
            continue
        elif key not in new_weights:
            new_weights[key] = value
    return new_weights


def _stack_qwen36_moe_per_expert_weights(
    weights: Mapping[str, Any], mx: Any
) -> Mapping[str, Any]:
    """Combine per-expert MoE tensors into the stacked layout mlx_lm expects.

    ``Qwen/Qwen3.6-35B-A3B-FP8`` ships expert MLPs as one tensor per expert
    per projection: ``...mlp.experts.{E}.{gate,up,down}_proj.weight``. The
    bf16 master ``Qwen/Qwen3.6-35B-A3B`` is already pre-stacked and falls
    through to the existing combined-format branch in
    ``mlx_lm.qwen3_5_moe.sanitize`` unchanged. ``mlx_lm.qwen3_5_moe``'s
    ``sanitize`` expects experts concatenated as
    ``...mlp.experts.gate_up_proj`` (gate then up along the intermediate axis)
    and ``...mlp.experts.down_proj``, both stacked along axis 0 over experts.

    Mirrors the (scan -> validate -> walk) structure of upstream
    ml-explore/mlx-lm#1224. Removable once vllm-metal's mlx-lm pin bumps
    past that merge.

    No-op when no per-expert keys are present (dense Qwen3.5/3.6 or already-
    stacked MoE checkpoints).
    """
    experts_marker = ".mlp.experts."
    proj_suffixes = (".gate_proj.weight", ".up_proj.weight", ".down_proj.weight")
    # Scan: discover per-layer experts prefixes and per-projection index sets
    # for all three projection families, so a checkpoint missing one family
    # (or with a mismatched index set across families) fails validation
    # cleanly instead of leaking a KeyError during the walk.
    layer_proj_indices: dict[str, dict[str, set[int]]] = {}
    for key in weights:
        marker_pos = key.find(experts_marker)
        if marker_pos == -1:
            continue
        suffix = next((s for s in proj_suffixes if key.endswith(s)), None)
        if suffix is None:
            continue
        index_start = marker_pos + len(experts_marker)
        index_end = len(key) - len(suffix)
        tail = key[index_start:index_end]
        if not tail.isdigit():
            continue
        prefix = key[: marker_pos + len(".mlp.experts")]
        proj = suffix[1 : -len(".weight")]  # ".gate_proj.weight" -> "gate_proj"
        layer_proj_indices.setdefault(prefix, {}).setdefault(proj, set()).add(int(tail))

    if not layer_proj_indices:
        return weights

    logger.debug(
        "Stacking per-expert MoE tensors at %d prefixes",
        len(layer_proj_indices),
    )
    required_projs = ("gate_proj", "up_proj", "down_proj")
    new_weights = dict(weights)
    for prefix, proj_to_indices in layer_proj_indices.items():
        # Validate: every prefix must have all three projection families, and
        # all three must share the same contiguous {0..N-1} index set.
        missing_projs = [p for p in required_projs if p not in proj_to_indices]
        if missing_projs:
            raise ValueError(
                f"Per-expert MoE weights at {prefix!r} are missing "
                f"projection families: {missing_projs}."
            )
        gate_indices = proj_to_indices["gate_proj"]
        expected = set(range(len(gate_indices)))
        if gate_indices != expected:
            missing = sorted(expected - gate_indices)
            extra = sorted(gate_indices - expected)
            raise ValueError(
                f"Per-expert MoE weights at {prefix!r} have "
                f"non-contiguous gate_proj indices: missing={missing}, "
                f"unexpected={extra}."
            )
        for proj in ("up_proj", "down_proj"):
            if proj_to_indices[proj] != gate_indices:
                missing = sorted(gate_indices - proj_to_indices[proj])
                extra = sorted(proj_to_indices[proj] - gate_indices)
                raise ValueError(
                    f"Per-expert MoE weights at {prefix!r} have "
                    f"mismatched {proj} indices vs gate_proj: "
                    f"missing={missing}, unexpected={extra}."
                )
        # Walk: pop per-expert tensors in order, stack, and emit the combined
        # form upstream sanitize already handles.
        gates, ups, downs = [], [], []
        for e in range(len(gate_indices)):
            gates.append(new_weights.pop(f"{prefix}.{e}.gate_proj.weight"))
            ups.append(new_weights.pop(f"{prefix}.{e}.up_proj.weight"))
            downs.append(new_weights.pop(f"{prefix}.{e}.down_proj.weight"))
        new_weights[f"{prefix}.gate_up_proj"] = mx.concatenate(
            [mx.stack(gates), mx.stack(ups)], axis=-2
        )
        new_weights[f"{prefix}.down_proj"] = mx.stack(downs)
    return new_weights


def _patch_mlx_lm_qwen35_fp8_sanitize() -> None:
    """Teach mlx_lm's Qwen3.5 loaders to consume local FP8 ``weight_scale_inv``.

    Some Qwen3.5/Qwen3.6 local checkpoints store FP8 weights plus
    ``*_weight_scale_inv`` tensors in HuggingFace-style shards. The installed
    mlx_lm ``qwen3_5`` loaders do not currently dequantize those tensors during
    ``sanitize()``, so ``model.load_weights()`` aborts with hundreds of
    unexpected ``weight_scale_inv`` parameters.

    Patch the top-level model ``sanitize()`` methods to dequantize those FP8
    tensors before the upstream remapping logic runs. This keeps the workaround
    narrow to the affected architectures and leaves upstream control flow intact.
    """
    from importlib import import_module
    from importlib.util import find_spec

    try:
        import mlx.core as mx
    except ImportError as exc:
        logger.warning(
            "Could not install mlx_lm Qwen3.5/Qwen3.6 FP8 sanitize "
            "compatibility patch because mlx.core is unavailable: %s",
            exc,
        )
        return

    model_modules = []
    for module_name in ("mlx_lm.models.qwen3_5", "mlx_lm.models.qwen3_5_moe"):
        if find_spec(module_name) is None:
            continue
        try:
            model_modules.append(import_module(module_name))
        except ImportError as exc:
            logger.warning(
                "Could not import %s while installing mlx_lm Qwen3.5/Qwen3.6 "
                "FP8 sanitize compatibility patch: %s",
                module_name,
                exc,
            )
    if not model_modules:
        logger.warning(
            "Could not install mlx_lm Qwen3.5/Qwen3.6 FP8 sanitize "
            "compatibility patch: no qwen3_5 model modules found."
        )
        return

    # qwen3_5 (dense) checkpoints only need FP8 dequant — they have no expert
    # tensors to stack. Keep the dense patch narrow.
    def _transform_dense(_self, weights):
        return _dequantize_qwen35_fp8_weights(weights, mx)

    # qwen3_5_moe (Qwen-org Qwen3.6-MoE FP8) needs FP8 dequant followed by
    # per-expert stacking. The stacking step is the temporary downstream
    # complement to ml-explore/mlx-lm#1224 and short-circuits when no
    # per-expert keys are present.
    def _transform_moe(_self, weights):
        weights = _dequantize_qwen35_fp8_weights(weights, mx)
        weights = _stack_qwen36_moe_per_expert_weights(weights, mx)
        return weights

    transforms_by_module: dict[str, Any] = {
        "mlx_lm.models.qwen3_5": _transform_dense,
        "mlx_lm.models.qwen3_5_moe": _transform_moe,
    }

    patched_modules = []
    unpatchable_modules = []
    for module in model_modules:
        short_name = module.__name__.rsplit(".", maxsplit=1)[-1]
        model_cls = getattr(module, "Model", None)
        if model_cls is None:
            unpatchable_modules.append(short_name)
            continue
        transform = transforms_by_module.get(module.__name__)
        if transform is None:
            unpatchable_modules.append(short_name)
            continue
        if _wrap_model_sanitize(
            model_cls,
            "_vllm_metal_qwen35_fp8_patch",
            transform,
        ):
            patched_modules.append(short_name)
    if patched_modules:
        logger.debug(
            "Patched mlx_lm %s FP8 sanitize compatibility",
            ", ".join(sorted(patched_modules)),
        )
    elif unpatchable_modules:
        logger.warning(
            "Could not install mlx_lm Qwen3.5/Qwen3.6 FP8 sanitize "
            "compatibility patch for modules without Model classes: %s",
            ", ".join(sorted(unpatchable_modules)),
        )


def _wrap_model_sanitize(
    model_cls: Any,
    sentinel_attr: str,
    transform: Callable[[Any, Mapping[str, Any]], Mapping[str, Any]],
) -> bool:
    """Wrap an existing ``model_cls.sanitize`` with a pre-step ``transform``.

    Trusts upstream's ``Model.sanitize`` contract: if the class does not
    already define ``sanitize``, returns False instead of synthesizing a
    new method. All current targets (qwen3_5, qwen3_5_moe, gemma4_text)
    define ``sanitize`` upstream, so synthesizing one would be a
    speculative API rather than a real compatibility shim.

    Idempotent via ``sentinel_attr``. Returns True on first patch, False
    if there is no ``sanitize`` to wrap or the sentinel says we already
    patched this class.
    """
    sanitize = getattr(model_cls, "sanitize", None)
    if sanitize is None:
        return False
    if getattr(sanitize, sentinel_attr, False):
        return False

    original_sanitize = sanitize

    def _patched_sanitize(self, weights):
        return original_sanitize(self, transform(self, weights))

    setattr(_patched_sanitize, sentinel_attr, True)
    _patched_sanitize._vllm_metal_original_sanitize = original_sanitize
    model_cls.sanitize = _patched_sanitize
    return True


def ensure_lfm2_vl_torch_outputs(model_type: str | None) -> None:
    """Make transformers' LFM2-VL processor honor ``return_tensors="pt"`` again.

    Importing ``mlx_vlm.models.lfm2_vl`` rebinds transformers'
    ``Lfm2VlProcessor.__init__`` and ``.__call__`` so every instance swaps in
    mlx-vlm's ``Lfm2VlNumpyImageProcessor``, which returns ``numpy.ndarray``.
    vLLM's ``NestedTensors`` contract is ``torch.Tensor``, and
    ``MultiModalFieldConfig.flat_from_sizes`` always builds tuple slices, so
    ``MultiModalFlatField.build_elems`` asserts "torch.Tensor is required for
    multiple slices" while the scheduler profiles the encoder budget — the engine
    dies before serving a request.

    Only ``"pt"`` requests are converted. mlx-vlm asks its own processor for
    ``"mlx"``, so its forward path keeps the NumPy image processor it needs.
    """
    if model_type not in ("lfm2-vl", "lfm2_vl"):
        return

    try:
        from transformers.models.lfm2_vl.processing_lfm2_vl import Lfm2VlProcessor
    except ImportError as exc:
        logger.debug("Skipping the LFM2-VL processor conversion: %s", exc)
        return

    original = Lfm2VlProcessor.__call__
    if getattr(original, "_metal_torch_outputs", False):
        return

    @wraps(original)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        output = original(self, *args, **kwargs)
        if kwargs.get("return_tensors") == "pt":
            output.convert_to_tensors("pt")
        return output

    call._metal_torch_outputs = True
    Lfm2VlProcessor.__call__ = call
    logger.debug("LFM2-VL processor output will be converted to torch tensors")


def ensure_mlx_lm_gemma3_config_only_sanitize() -> None:
    """Let mlx-lm build a Gemma 3 multimodal model from its config alone.

    The GGUF loader builds a weightless skeleton, so ``load_model`` calls
    ``sanitize({})``. mlx-lm's ``gemma3.Model.sanitize`` turns that into a list
    via ``tree_unflatten`` and fails on ``.pop("vision_tower", None)``. With no
    weights there is nothing to strip, so only the text model's sanitize runs;
    it still drops ``lm_head`` to tie the head.

    TODO: remove when the pinned mlx_lm's ``gemma3.Model.sanitize`` accepts
    empty weights.
    """
    from mlx_lm.models import gemma3

    original = gemma3.Model.sanitize
    if getattr(original, "_metal_config_only", False):
        return

    @wraps(original)
    def sanitize(self: Any, weights: dict[str, Any]) -> dict[str, Any]:
        if weights:
            return original(self, weights)
        return self.language_model.sanitize(weights)

    sanitize._metal_config_only = True
    gemma3.Model.sanitize = sanitize


@contextmanager
def headless_load_scope(*, enabled: bool = True) -> Iterator[None]:
    """Mark the wrapped model load as never reading the LM head.

    Pooling that scores hidden states — embeddings, and d3's readout — leaves
    mlx_lm's ``lm_head`` unused, and some checkpoints ship no tensor for it.
    Inside this scope a compat shim may drop the module so strict load stops
    demanding a tensor the checkpoint never wrote. Classify rerankers read
    ``lm_head`` logits and generation needs the head, so outside the scope the
    module stays and strict load fails with the honest missing-tensor error.
    """
    if not enabled:
        yield
        return
    token = _HEADLESS_LOAD_SCOPE.set(True)
    try:
        yield
    finally:
        _HEADLESS_LOAD_SCOPE.reset(token)


def _qwen3_flat_weight_prefix(
    model: Any, weights: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Re-key flat official Qwen3 checkpoints to mlx_lm's ``model.*`` layout.

    Official Qwen3-Embedding checkpoints (0.6B/4B/8B) store backbone tensors
    without the ``model.`` prefix that mlx_lm's wrapper ``Model`` expects, so
    ``load_weights(strict=True)`` rejects every tensor. Only remap when every
    top-level key is a Qwen3 backbone root; anything already in the
    ``model.*`` layout (every mlx-community repo) passes through untouched.

    ``lm_head.weight`` keeps its top-level name: upstream ``sanitize`` drops it
    for tied embeddings, and untied checkpoints own it there. When an untied
    checkpoint ships no head tensor at all (the official 8B embedding) and the
    load runs inside ``headless_load_scope()``, drop the module mlx_lm
    constructed: embed pooling reads body hidden states and never this
    module, and mlx ``nn.Module.__delattr__`` removes it from
    ``parameters()``, so strict load stops demanding a tensor Qwen never
    wrote.
    """
    keys = [str(key) for key in weights]
    if any(key.startswith("model.") for key in keys):
        return weights
    roots = {key.split(".", 1)[0] for key in keys}
    if not roots or not roots <= _QWEN3_BACKBONE_ROOTS:
        return weights
    if (
        "lm_head.weight" not in weights
        and not model.args.tie_word_embeddings
        and getattr(model, "lm_head", None) is not None
        and _HEADLESS_LOAD_SCOPE.get()
    ):
        delattr(model, "lm_head")
    return {
        key if key.startswith("lm_head.") else f"model.{key}": value
        for key, value in weights.items()
    }


def _patch_mlx_lm_d3_weight_layout() -> bool:
    """Teach mlx_lm's Qwen3.5 wrapper to load a d3 decision checkpoint.

    d3 checkpoints (``vllm-sr/d3-*``) keep the Qwen3.5 backbone as
    ``language_model.layers.*`` next to a ``visual.*`` tower. mlx_lm's
    ``qwen3_5`` wrapper expects ``language_model.model.*`` and, on a text-only
    load, rejects the vision tensors that come with the tower. Re-key the
    backbone and drop the tower before upstream ``sanitize`` runs.

    This is a checkpoint-layout shim, not permanent vllm-metal behavior.
    """
    from importlib import import_module
    from importlib.util import find_spec

    if find_spec("mlx_lm.models.qwen3_5") is None:
        return False
    try:
        qwen3_5 = import_module("mlx_lm.models.qwen3_5")
    except ImportError as exc:
        logger.warning(
            "Could not import mlx_lm.models.qwen3_5 while installing the d3 "
            "weight layout compatibility patch: %s",
            exc,
        )
        return False
    model_cls = getattr(qwen3_5, "Model", None)
    if model_cls is None:
        logger.warning(
            "Could not install the d3 weight layout compatibility patch: "
            "mlx_lm.models.qwen3_5 has no Model class."
        )
        return False
    patched = _wrap_model_sanitize(
        model_cls,
        "_vllm_metal_d3_weight_layout_patch",
        _d3_weight_layout,
    )
    if patched:
        logger.debug("Patched mlx_lm d3 weight layout compatibility")
    return patched


_D3_BACKBONE_PREFIXES = (
    "language_model.layers.",
    "language_model.embed_tokens.",
    "language_model.norm.",
)


def _d3_weight_layout(model: Any, weights: Mapping[str, Any]) -> Mapping[str, Any]:
    """Drop d3's vision tower and re-key its flat backbone for mlx_lm.

    Keys already in the wrapper layout (``language_model.model.*``, every
    mlx-community conversion) pass through untouched.
    """
    keys = [str(key) for key in weights]
    if not any(key.startswith(_D3_BACKBONE_PREFIXES) for key in keys):
        return weights
    language_model = getattr(model, "language_model", None)
    if (
        "language_model.lm_head.weight" not in weights
        and not getattr(
            getattr(language_model, "args", None), "tie_word_embeddings", True
        )
        and getattr(language_model, "lm_head", None) is not None
        and _HEADLESS_LOAD_SCOPE.get()
    ):
        # d3 scores codes with the readout, never the vocabulary head; the
        # larger checkpoints ship no tensor for it and strict load would fail.
        delattr(language_model, "lm_head")
    remapped = {}
    dropped = 0
    for key, value in weights.items():
        if key.startswith("visual.") or key.startswith("vision_tower"):
            dropped += 1
            continue
        if key.startswith(_D3_BACKBONE_PREFIXES):
            key = "language_model.model." + key[len("language_model.") :]
        remapped[key] = value
    if dropped:
        logger.info(
            "Dropped %d vision tensor(s) for a text-only qwen3_5 load; "
            "multimodal inputs are not served on this path.",
            dropped,
        )
    return remapped


def _patch_mlx_lm_minicpm4_model_type() -> None:
    """Load MiniCPM4 checkpoints that declare ``model_type: minicpm4``.

    openbmb's MLX conversions of MiniCPM4 declare ``minicpm4``, but mlx_lm
    runs MiniCPM4 on its ``minicpm`` module (ml-explore/mlx-lm#212) and has no
    module by that name, so loading fails before any weight is read. openbmb's
    own config class declares ``minicpm``, and the checkpoint's tensors match
    that module name for name.

    TODO: remove when the pinned mlx_lm maps ``minicpm4`` (#1084).
    """
    try:
        from mlx_lm.utils import MODEL_REMAPPING
    except ImportError as exc:
        logger.warning("Could not install the MiniCPM4 model type mapping: %s", exc)
        return

    MODEL_REMAPPING.setdefault("minicpm4", "minicpm")


def _patch_mlx_lm_muse_glimmer_vision_keys() -> bool:
    """Let mlx_lm load Meta's composite Muse Glimmer checkpoints text-only.

    Meta's exports (``meta-models/Muse-Glimmer-30B`` and
    ``Muse-Glimmer-1.5-30B``) keep the text tower under
    ``model.language_model.*`` beside ``model.vision_tower.*``,
    ``model.vision_adapter.*``, ``model.vision_projection.*`` and
    ``model.perception_emb_norm.*``. mlx_lm's text-only ``muse_glimmer`` port
    drops the unprefixed vision tensors its own conversions write, but not the
    ``model.``-prefixed ones, so strict loading rejects the official layout.
    Drop the vision tensors before upstream ``sanitize`` remaps the backbone.

    TODO: remove when the pinned mlx_lm's ``muse_glimmer.Model.sanitize``
    drops the prefixed vision tensors too.
    """
    from importlib import import_module
    from importlib.util import find_spec

    if find_spec("mlx_lm.models.muse_glimmer") is None:
        return False
    try:
        muse_glimmer = import_module("mlx_lm.models.muse_glimmer")
    except ImportError as exc:
        logger.warning(
            "Could not import mlx_lm.models.muse_glimmer while installing the "
            "Muse Glimmer compatibility patch: %s",
            exc,
        )
        return False
    model_cls = getattr(muse_glimmer, "Model", None)
    if model_cls is None:
        logger.warning(
            "Could not install the Muse Glimmer compatibility patch: "
            "mlx_lm.models.muse_glimmer has no Model class."
        )
        return False
    patched = _wrap_model_sanitize(
        model_cls,
        "_vllm_metal_muse_glimmer_vision_patch",
        _drop_muse_glimmer_vision_tensors,
    )
    if patched:
        logger.debug("Patched mlx_lm Muse Glimmer composite checkpoint loading")
    return patched


_MUSE_GLIMMER_VISION_PREFIXES = (
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.perception_emb_norm.",
)


def _drop_muse_glimmer_vision_tensors(
    model: Any, weights: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Drop the vision bundle from Meta's composite Muse Glimmer layout."""
    if not any(key.startswith(_MUSE_GLIMMER_VISION_PREFIXES) for key in weights):
        return weights
    return {
        key: value
        for key, value in weights.items()
        if not key.startswith(_MUSE_GLIMMER_VISION_PREFIXES)
    }


def _patch_vllm_generation_config_stop_tokens() -> bool:
    """Refresh ``SamplingParams.stop_token_ids_set`` after generation-config EOS.

    ``update_from_generation_config`` adds extra ``eos_token_id`` values from a
    checkpoint's ``generation_config.json`` to ``stop_token_ids``, but the
    cached ``_stop_token_ids_set`` that the scheduler's stop check reads is
    built once in ``SamplingParams.__post_init__`` and never refreshed. Muse
    Glimmer 1.5 ends turns with ``<|eot|>`` (200008) from its generation config
    while the tokenizer EOS is 200001, so without the refresh generation runs
    to ``max_tokens``.

    TODO: remove when the pinned vLLM refreshes the set.
    """
    try:
        from vllm.sampling_params import SamplingParams
    except ImportError as exc:
        logger.debug("Skipping vLLM generation-config stop token patch: %s", exc)
        return False
    original = getattr(SamplingParams, "update_from_generation_config", None)
    if original is None:
        return False
    if getattr(original, "_metal_generation_config_stop_patch", False):
        return False

    @wraps(original)
    def update_from_generation_config(
        self: Any, generation_config: dict[str, Any], eos_token_id: int | None = None
    ) -> None:
        original(self, generation_config, eos_token_id)
        self._stop_token_ids_set = frozenset(self.stop_token_ids or ())

    update_from_generation_config._metal_generation_config_stop_patch = True  # type: ignore[attr-defined]
    SamplingParams.update_from_generation_config = update_from_generation_config
    logger.debug("Patched vLLM generation-config stop token set")
    return True


def _patch_mlx_lm_qwen35_text_model_type() -> None:
    """Load text-only Qwen3.5 checkpoints that declare ``*_text`` model types.

    HF's ``*_text`` split names the language-only members of the Qwen3.5
    family ``qwen3_5_text`` and ``qwen3_5_moe_text``, but mlx_lm runs both on
    the shared ``qwen3_5`` / ``qwen3_5_moe`` modules and ships no ``*_text``
    modules, so loading fails before any weight is read.

    TODO: remove when the pinned mlx_lm maps them (ml-explore/mlx-lm#1963).
    """
    try:
        from mlx_lm.utils import MODEL_REMAPPING
    except ImportError as exc:
        logger.warning("Could not install the Qwen3.5 text model type mapping: %s", exc)
        return

    MODEL_REMAPPING.setdefault("qwen3_5_text", "qwen3_5")
    MODEL_REMAPPING.setdefault("qwen3_5_moe_text", "qwen3_5_moe")


def _patch_mlx_lm_qwen3_flat_weight_prefix() -> bool:
    """Teach mlx_lm's Qwen3 loader to accept flat official Qwen3 checkpoints.

    Qwen ships the Qwen3-Embedding checkpoints (0.6B/4B/8B) with backbone keys
    such as ``layers.0....`` while mlx_lm's ``qwen3`` wrapper expects
    ``model.layers.0....``; upstream ``sanitize`` never remaps, so
    ``load_weights(strict=True)`` rejects all tensors. Mirrors the Qwen3.5 FP8
    patch: narrow to the affected model module, upstream control flow intact.

    This is an upstream key-layout shim, not permanent vllm-metal behavior.

    TODO: remove when the pinned mlx_lm remaps flat official
    checkpoints in ``mlx_lm.models.qwen3.Model.sanitize``. No upstream
    mlx-lm issue or PR tracks this layout as of 0.32.0; vllm-metal
    issue #730 carries the report.
    """
    from importlib import import_module
    from importlib.util import find_spec

    if find_spec("mlx_lm.models.qwen3") is None:
        return False
    try:
        qwen3 = import_module("mlx_lm.models.qwen3")
    except ImportError as exc:
        logger.warning(
            "Could not import mlx_lm.models.qwen3 while installing the flat "
            "Qwen3 weight prefix compatibility patch: %s",
            exc,
        )
        return False
    model_cls = getattr(qwen3, "Model", None)
    if model_cls is None:
        logger.warning(
            "Could not install the flat Qwen3 weight prefix compatibility "
            "patch: mlx_lm.models.qwen3 has no Model class."
        )
        return False
    patched = _wrap_model_sanitize(
        model_cls,
        "_vllm_metal_qwen3_flat_prefix_patch",
        _qwen3_flat_weight_prefix,
    )
    if patched:
        logger.debug("Patched mlx_lm Qwen3 flat weight prefix compatibility")
    return patched
