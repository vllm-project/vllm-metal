# SPDX-License-Identifier: Apache-2.0
"""Unified committed-feature lifecycle and proposer for parallel block drafting."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlx.core as mx
import mlx.nn as nn
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.outputs import DraftTokenIds

from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.config import (
    DSPARK_DRAFT_QUANTIZATION_KEY,
    DSPARK_DRAFT_QUANTIZATION_Q4,
    DSPARK_Q4_GROUP_SIZE,
)
from vllm_metal.hub import HubCache
from vllm_metal.metal.constants import KERNEL_BLOCK_SIZES
from vllm_metal.patches.aux_hidden_states import TargetAuxCapture
from vllm_metal.tensor_bridge import MLX_TO_TORCH_DTYPE
from vllm_metal.utils import get_model_download_path
from vllm_metal.v1.sampling_batch import GREEDY_TEMPERATURE_EPS
from vllm_metal.v1.spec_decode import PagedDecodeSegment, SpeculativeDecodeController
from vllm_metal.v1.spec_decode.block_draft_paged import (
    BlockDraftPagedCache,
    BlockDraftSpec,
)
from vllm_metal.v1.spec_decode.dflash import dflash_spec, load_dflash
from vllm_metal.v1.spec_decode.dflash2 import (
    dflash2_spec,
    is_dflash2_checkpoint,
    load_dflash2,
)
from vllm_metal.v1.spec_decode.draft_checkpoint import validate_num_draft_tokens
from vllm_metal.v1.spec_decode.dspark import DSparkModel, dspark_spec, load_dspark
from vllm_metal.v1.spec_decode.inkling2_dspark import (
    inkling2_dspark_spec,
    load_inkling2_dspark,
)
from vllm_metal.v1.spec_decode.proposer import ProposeContext, SparseDraftProbs

if TYPE_CHECKING:
    from vllm.config.speculative import SpeculativeConfig

    from vllm_metal.v1.model_runner import MetalModelRunner, RequestState

logger = init_logger(__name__)

DraftForward = Callable[..., Any]


@dataclass(slots=True)
class _SampledDraftRecord:
    """One sampled request's proposal and the distribution used to draw it."""

    tokens: tuple[int, ...]
    candidate_ids: mx.array
    candidate_probs: mx.array
    temperature: float


class BlockDraftProposer:
    """Commit target features, then draft one parallel anchor/mask block.

    Accepted draft tokens still need their target features projected next step:
    temporary block KV is never equivalent to committed context KV. Prefix
    coverage comes from the scheduler's common hit across all cache groups;
    every active request commits features, including target-only fallbacks.
    """

    def __init__(
        self,
        spec: BlockDraftSpec,
        *,
        num_draft_tokens: int,
        controller: SpeculativeDecodeController,
        enable_prefix_caching: bool = False,
        speculative_config: SpeculativeConfig | None = None,
        next_engine_rng_key: Callable[[], mx.array] | None = None,
    ) -> None:
        cfg = spec.geometry
        validate_num_draft_tokens(
            num_draft_tokens,
            cfg.block_size,
            extra_slots=spec.head.extra_slots,
            name=cfg.name,
        )
        if cfg.activation_dtype not in (mx.float16, mx.bfloat16):
            raise ValueError(f"{cfg.name} serving requires an FP16 or BF16 checkpoint")
        self.spec = spec
        self.name = cfg.name
        self.extra_slots = spec.head.extra_slots
        self.max_model_len = cfg.max_position_embeddings
        self.num_draft_tokens = num_draft_tokens
        self.controller = controller
        self.enable_prefix_caching = enable_prefix_caching
        self.speculative_config = speculative_config
        self._next_engine_rng_key = next_engine_rng_key
        self._sample_drafts = (
            speculative_config is not None
            and getattr(speculative_config, "draft_sample_method", "greedy")
            == "probabilistic"
        )
        if self._sample_drafts and not getattr(spec.head, "supports_sampling", False):
            raise NotImplementedError(
                f"{cfg.name} on Metal does not support probabilistic drafting"
            )
        self.layer_names = tuple(
            f"{cfg.name.lower()}_layers.{i}.self_attn"
            for i in range(cfg.num_hidden_layers)
        )
        self.cache: BlockDraftPagedCache | None = None
        self._drafts: dict[int, DraftForward] = {}
        self._group_indices: tuple[int, ...] = (0,)
        self._valid_ends: dict[str, int] = {}
        self._sampled_records: dict[str, _SampledDraftRecord] = {}

    @classmethod
    def _checkpoint_path(
        cls, runner: MetalModelRunner, *, allow_patterns: list[str] | None = None
    ) -> str:
        config = runner.vllm_config
        spec = config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        name = "DFlash" if getattr(spec, "method", None) == "dflash" else "DSpark"
        if (
            runner.is_hybrid
            or runner.is_mla
            or runner._is_vlm
            or runner._is_pooling
            or config.lora_config is not None
            or config.parallel_config.tensor_parallel_size != 1
            or config.parallel_config.pipeline_parallel_size != 1
        ):
            raise NotImplementedError(
                f"{name} on Metal requires a single-device text target without LoRA"
            )
        from vllm_metal.config import get_config

        if get_config().turboquant:
            raise NotImplementedError(f"{name} on Metal does not support TurboQuant")
        if config.cache_config.block_size not in KERNEL_BLOCK_SIZES:
            raise NotImplementedError(
                f"{name} on Metal requires a native attention block size"
            )
        path = get_model_download_path(
            spec.draft_model_config.model, revision=spec.draft_model_config.revision
        )
        return str(
            HubCache.from_config(config, draft=True).snapshot(
                path,
                revision=spec.draft_model_config.revision,
                allow_patterns=allow_patterns
                or [
                    "config.json",
                    "*.safetensors",
                    "*.safetensors.index.json",
                ],
            )
        )

    @classmethod
    def _from_spec(
        cls, runner: MetalModelRunner, draft_spec: BlockDraftSpec
    ) -> BlockDraftProposer:
        spec = runner.vllm_config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        dtype = draft_spec.geometry.activation_dtype
        name = draft_spec.geometry.name
        if dtype != runner.kv_cache_dtype:
            raise NotImplementedError(
                f"{name} on Metal requires matching target and draft activation precision"
            )
        proposer = cls(
            draft_spec,
            num_draft_tokens=spec.num_speculative_tokens,
            controller=runner._spec_decode_controller,
            enable_prefix_caching=runner.vllm_config.cache_config.enable_prefix_caching,
            speculative_config=spec,
            next_engine_rng_key=getattr(runner, "_next_native_sample_key", None),
        )
        proposer.max_model_len = min(
            proposer.max_model_len, spec.draft_model_config.max_model_len
        )
        return proposer

    @classmethod
    def build(cls, runner: MetalModelRunner) -> BlockDraftProposer:
        spec = runner.vllm_config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        method = getattr(spec, "method", None)
        if method == "dflash":
            return cls._build_dflash(runner)
        if method == "dspark":
            return cls._build_dspark(runner)
        raise NotImplementedError(f"Unsupported block draft method {method!r}")

    @classmethod
    def _validate_sampling_options(
        cls,
        runner: MetalModelRunner,
        *,
        name: str,
        allow_probabilistic: bool = False,
    ) -> None:
        spec = runner.vllm_config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        allowed = spec.draft_sample_method == "greedy" or (
            allow_probabilistic and spec.draft_sample_method == "probabilistic"
        )
        if (
            spec.enable_adaptive_verification
            or not allowed
            or spec.rejection_sample_method != "standard"
        ):
            raise NotImplementedError(
                f"{name} on Metal requires "
                + (
                    "greedy or probabilistic drafting"
                    if allow_probabilistic
                    else "greedy drafting"
                )
                + " and standard verification without adaptive verification"
            )

    @classmethod
    def _validate_checkpoint_options(
        cls, runner: MetalModelRunner, *, name: str, bundled: bool = False
    ) -> None:
        spec = runner.vllm_config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        # The MLX loader reads draft weights as stored. A draft bundled in the
        # target checkpoint inherits the target's method, which only describes
        # that checkpoint; any other method would be silently ignored.
        stored = runner.model_config.quantization if bundled else None
        if spec.quantization not in (None, stored) or (
            spec.draft_model_config.quantization not in (None, stored)
        ):
            raise NotImplementedError(
                f"{name} on Metal requires an unquantized draft checkpoint"
            )
        if spec.kv_cache_dtype not in (None, "auto"):
            requested_dtype = {
                "float16": mx.float16,
                "bfloat16": mx.bfloat16,
            }.get(spec.kv_cache_dtype)
            if requested_dtype is None or requested_dtype != runner.kv_cache_dtype:
                raise NotImplementedError(
                    f"{name} on Metal requires draft KV in the target activation precision"
                )
        if bundled:
            # vLLM builds the bundled draft config without the target revision.
            target_revision = runner.model_config.revision
            if spec.draft_model_config.revision != target_revision:
                raise ValueError(
                    f"{name} loads its draft from the target checkpoint; "
                    f'pass "revision": "{target_revision}" in --speculative-config '
                    "so the draft comes from the same revision"
                )

    @classmethod
    def _is_dflash2(cls, runner: MetalModelRunner, checkpoint_path: str) -> bool:
        spec = runner.vllm_config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        hf_config = spec.draft_model_config.hf_config
        if getattr(hf_config, "architectures", None) == ["DFlash2DraftModel"]:
            return True
        config_file = Path(checkpoint_path) / "config.json"
        if not config_file.is_file():
            return False
        raw = json.loads(config_file.read_text(encoding="utf-8"))
        return isinstance(raw, dict) and is_dflash2_checkpoint(raw)

    @classmethod
    def _build_dflash(cls, runner: MetalModelRunner) -> BlockDraftProposer:
        cls._validate_checkpoint_options(runner, name="DFlash")
        path = cls._checkpoint_path(runner)
        target_cfg = runner.model_config.hf_config.to_dict()
        is_dflash2 = cls._is_dflash2(runner, path)
        cls._validate_sampling_options(
            runner, name="DFlash", allow_probabilistic=is_dflash2
        )
        if is_dflash2:
            dflash2_model = load_dflash2(path, target_config=target_cfg)
            return cls._from_spec(
                runner,
                dflash2_spec(dflash2_model, target_model=runner._forward_model),
            )
        if getattr(runner, "inkling2_plan", None) is not None:
            raise NotImplementedError(
                "Inkling 2 targets support only DFlash2 checkpoints for method='dflash'"
            )
        model = load_dflash(path, target_config=target_cfg)
        target = runner._forward_model
        project = (
            target.model.embed_tokens.as_linear
            if target.args.tie_word_embeddings
            else target.lm_head
        )
        return cls._from_spec(
            runner,
            dflash_spec(model, embed=runner._target_input_embeddings, project=project),
        )

    @classmethod
    def _build_dspark(cls, runner: MetalModelRunner) -> BlockDraftProposer:
        spec = runner.vllm_config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        cls._validate_sampling_options(runner, name="DSpark")
        hf_config = spec.draft_model_config.hf_config
        draft_topk = spec.dspark_draft_topk
        if draft_topk is None:
            draft_topk = getattr(hf_config, "dspark_draft_topk", None)
        is_inkling2 = getattr(runner, "inkling2_plan", None) is not None
        additional = getattr(runner.vllm_config, "additional_config", None)
        draft_quantization = (
            additional.get(DSPARK_DRAFT_QUANTIZATION_KEY)
            if isinstance(additional, dict)
            else None
        )
        if not is_inkling2 and draft_topk is not None:
            DSparkModel.validate_draft_topk(draft_topk, hf_config.vocab_size)
        if is_inkling2 and (draft_topk is not None or draft_quantization is not None):
            raise NotImplementedError(
                "Inkling 2 DSpark does not support dspark_draft_topk or "
                "dspark_draft_quantization"
            )
        bundled = spec.draft_model_config.model == runner.model_config.model
        cls._validate_checkpoint_options(runner, name="DSpark", bundled=bundled)
        if is_inkling2:
            # The Markov head folds the target's vocabulary projection weights.
            target = getattr(
                runner._forward_model, "language_model", runner._forward_model
            )
            if not isinstance(
                getattr(target, "lm_head", None), (nn.Linear, nn.QuantizedLinear)
            ):
                raise NotImplementedError(
                    "Inkling 2 DSpark folds the target's lm_head into its Markov "
                    "head, which needs a dense or MLX-quantized lm_head"
                )
        path = cls._checkpoint_path(
            runner,
            allow_patterns=["config.json", "mtp.safetensors"]
            if bundled and is_inkling2
            else None,
        )
        if is_inkling2:
            # Check the draft against the target as mlx-vlm loaded it: vLLM's
            # Inkling config renormalizes fields such as vocab_size.
            inkling_model = load_inkling2_dspark(path, target_config=runner.model_args)
            return cls._from_spec(
                runner,
                inkling2_dspark_spec(inkling_model, target_model=runner._forward_model),
            )
        model = load_dspark(
            path,
            target_config=runner.model_config.hf_config.to_dict(),
            draft_quantization=draft_quantization,
        )
        if draft_quantization == DSPARK_DRAFT_QUANTIZATION_Q4:
            logger.info(
                "DSpark draft linears use affine Q4 (group_size=%d); "
                "activations and KV remain %s",
                DSPARK_Q4_GROUP_SIZE,
                model.embed_tokens.weight.dtype,
            )
        return cls._from_spec(runner, dspark_spec(model, draft_topk=draft_topk))

    def target_capture(self, target: nn.Module) -> TargetAuxCapture:
        return self.spec.capture_factory(target)

    def kv_specs(self, block_size: int) -> dict[str, KVCacheSpec]:
        cfg = self.spec.geometry
        return {
            name: AttentionSpec(
                block_size=block_size,
                num_kv_heads=cfg.num_key_value_heads,
                head_size=cfg.head_dim,
                dtype=MLX_TO_TORCH_DTYPE[cfg.activation_dtype],
            )
            for name in self.layer_names
        }

    def bind_cache(
        self,
        storage: KVCacheStorage,
        *,
        group_index: int | Sequence[int],
        max_model_len: int,
    ) -> None:
        self.cache = BlockDraftPagedCache(
            self.spec,
            storage,
            self.layer_names,
            max_model_len=min(max_model_len, self.max_model_len),
        )
        groups = (group_index,) if isinstance(group_index, int) else tuple(group_index)
        if len(groups) != len(self.cache.group_indices):
            raise ValueError(
                "Block draft group_index count must match resolved storage groups"
            )
        self._group_indices = groups
        self._drafts.clear()
        self._valid_ends.clear()

    def needs_target_hidden_states(
        self, decode_segments: Sequence[PagedDecodeSegment], *, has_final_prefill: bool
    ) -> bool:
        return False

    def draft_probs_for(
        self, segment: PagedDecodeSegment, *, temperature: float
    ) -> SparseDraftProbs | None:
        record = self._sampled_records.get(segment.req_id)
        if record is None:
            return None
        width = len(segment.draft_token_ids)
        if record.temperature != temperature:
            raise ValueError(
                f"{self.name} draft probabilities were sampled at temperature "
                f"{record.temperature}, not {temperature}"
            )
        if width > len(record.tokens) or record.tokens[:width] != tuple(
            segment.draft_token_ids
        ):
            raise ValueError(
                f"{self.name} draft probabilities do not match the scheduled "
                f"tokens for {segment.req_id!r}"
            )
        return SparseDraftProbs(
            token_ids=record.candidate_ids[:width],
            probs=record.candidate_probs[:width],
        )

    def release_requests(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            self._valid_ends.pop(req_id, None)
            self._sampled_records.pop(req_id, None)

    def profile_warmup(self, runner: MetalModelRunner, tokens: mx.array) -> None:
        """Run the target capture forward and profile the drafter's buffers."""
        captured = runner._target_forward(
            tokens, logits_indices=runner._profile_logits_indices(tokens)
        )
        mx.eval(captured.logits, *captured.aux_hidden_states)
        self.profile(captured.aux_hidden_states, runner.scheduler_config.max_num_seqs)

    def profile(self, features: Sequence[mx.array], max_num_seqs: int) -> None:
        """Profile context projection, block layers, and proposal decoding."""
        cfg = self.spec.geometry
        head = self.spec.head
        contexts = self.spec.mixer.mix_contexts(features)
        mx.eval(*contexts)
        offsets = mx.zeros((features[0].shape[0],), dtype=mx.int32)
        for i, ctx in enumerate(contexts):
            mx.eval(*self.spec.layers.project_context_kv(i, ctx, offsets))
        # Prefix storage is accounted for by KV specs. Profile the fixed
        # block's activations and prediction heads.
        anchors = mx.zeros((max_num_seqs,), dtype=mx.int32)
        width = head.block_width(self.num_draft_tokens)
        state = self.spec.layers.init_block_state(
            head.embed_block(anchors, self.num_draft_tokens)
        )
        block_offsets = mx.zeros((max_num_seqs,), dtype=mx.int32)
        attn_zeros = mx.zeros(
            (max_num_seqs, width, cfg.num_attention_heads * cfg.head_dim),
            dtype=cfg.activation_dtype,
        )
        for i in range(cfg.num_hidden_layers):
            q, bk, bv, saved = self.spec.layers.begin_block_layer(
                i, state, block_offsets
            )
            mx.eval(q, bk, bv)
            state = self.spec.layers.end_block_layer(i, saved, attn_zeros)
        if head.needs_anchor_features:
            anchor_features = tuple(
                mx.zeros((max_num_seqs, cfg.hidden_size), dtype=cfg.activation_dtype)
                for _ in cfg.target_layer_ids
            )
            decoded = head.decode(
                state,
                anchors,
                num_draft_tokens=self.num_draft_tokens,
                anchor_features=anchor_features,
                **head.tokens_kwargs,
            )
        else:
            decoded = head.decode(
                state,
                anchors,
                num_draft_tokens=self.num_draft_tokens,
                **head.tokens_kwargs,
            )
        mx.eval(head.extract_tokens(decoded))

    def _compile_draft(self, width: int) -> DraftForward:
        assert self.cache is not None
        if self._sample_drafts:
            return self.cache.compile_sampled_tokens(num_draft_tokens=width)
        return self.cache.compile_tokens(num_draft_tokens=width)

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        cache = self.cache
        if cache is None:
            raise RuntimeError(f"{self.name} must bind scheduler KV before proposing")
        width = ctx.num_speculative_tokens
        if type(width) is not int or not 0 <= width <= self.num_draft_tokens:
            raise ValueError(
                f"{self.name} draft width exceeds the configured token budget"
            )
        features = ctx.target_aux_hidden_states
        if not features or any(f.shape[0] != ctx.cu_seqlens[-1] for f in features):
            raise RuntimeError(
                f"{self.name} requires target features for every packed input row"
            )
        for req_id in ctx.finished_req_ids:
            self._sampled_records.pop(req_id, None)
        for req_id, _ in ctx.decode_reqs:
            self._sampled_records.pop(req_id, None)
        spans: list[tuple[tuple[Sequence[int], ...], int, int]] = []
        slices: list[slice] = []
        updates: dict[str, int] = {}
        last_rows: dict[str, int] = {}
        group_indices = self._group_indices

        def select_blocks(
            groups: Sequence[Sequence[int]],
        ) -> tuple[Sequence[int], ...]:
            return tuple(groups[g] for g in group_indices)

        def ingest(
            req_id: str,
            groups: Sequence[Sequence[int]],
            start: int,
            count: int,
            row: int,
            *,
            is_prefill: bool = False,
        ) -> None:
            end = min(start + count, cache.max_model_len)
            if start >= end:
                return
            # New/resumed prefills start at the scheduler's reconciled cache
            # hit, which covers draft layers too. Only this first span may
            # adopt existing coverage; later gaps must still fail. Cleanup
            # discards request metadata, not scheduler-owned cached pages.
            initial_end = start if is_prefill and self.enable_prefix_caching else 0
            if start != self._valid_ends.get(req_id, initial_end):
                raise RuntimeError(
                    f"{self.name} committed context is discontinuous for {req_id!r}"
                )
            committed_count = end - start
            spans.append((select_blocks(groups), start, committed_count))
            slices.append(slice(row, row + committed_count))
            updates[req_id] = end
            last_rows[req_id] = row + committed_count - 1

        for segment, tokens in zip(
            ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            # The anchor plus accepted drafts have committed target features;
            # the last sampled token becomes the NEXT block's anchor.
            ingest(
                segment.req_id,
                segment.block_ids,
                segment.cache_start_pos,
                len(tokens),
                segment.start_row,
            )
        for i, prefill in enumerate(ctx.prefill_reqs):
            ingest(
                prefill.req_id,
                prefill.block_ids,
                prefill.start_pos,
                len(prefill.token_ids),
                ctx.cu_seqlens[ctx.num_decode_segments + i],
                is_prefill=True,
            )
        if spans:
            # The committed slices are ordered and do not overlap.
            committed_row_count = sum(row_count for _, _, row_count in spans)
            committed_features: Sequence[mx.array] = features

            if committed_row_count != features[0].shape[0]:
                committed_features = [
                    mx.concatenate([feature[row_slice] for row_slice in slices], axis=0)
                    for feature in features
                ]

            cache.write_context(committed_features, spans)
            self._valid_ends.update(updates)

        eligible = self.controller.draft_eligible_requests(
            ctx.decode_reqs,
            ctx.decode_token_ids,
            ctx.prefill_reqs,
            ctx.prefill_token_ids,
            ctx.prefill_result_modes,
            ctx.request_states,
            speculative_config=(
                self.speculative_config if self._sample_drafts else None
            ),
        )
        req_ids: list[str] = []
        anchors: list[int] = []
        rows: list[tuple[tuple[Sequence[int], ...], int]] = []
        limits: list[int] = []
        anchor_row_ids: list[int] = []
        temperatures: list[float] = []
        sampled_rows: list[tuple[int, str, RequestState, float]] = []
        if width:
            # The batch runs at its widest limit, so every row must fit that block.
            required = self.spec.head.block_width(width)
            for req_id, state in eligible:
                # This stage does not qualify scheduler-invalid grammar drafts.
                # Keep constrained requests on the target's grammar sampler.
                if state.sampling_params.structured_outputs is not None:
                    continue
                limit = width
                max_tokens = state.sampling_params.max_tokens
                if max_tokens is not None:
                    # Verification also emits a correction or bonus token.
                    limit = min(limit, max_tokens - state.generated_tokens - 1)
                if limit < 1:
                    continue
                # A fresh hit may already be beyond the draft's context
                # limit and have no local coverage entry. It remains a
                # target-only request without reading unwritten draft KV.
                end = len(state.token_ids) - 1
                if end + required > cache.max_model_len:
                    continue
                if end != self._valid_ends.get(req_id, 0):
                    raise RuntimeError(
                        f"{self.name} anchor does not follow committed target features"
                    )
                row_index = len(req_ids)
                req_ids.append(req_id)
                anchors.append(state.token_ids[-1])
                rows.append((select_blocks(state.block_ids), end))
                limits.append(limit)
                temperature = state.sampling_params.temperature
                sampled = self._sample_drafts and temperature >= GREEDY_TEMPERATURE_EPS
                temperatures.append(temperature if sampled else 0.0)
                if sampled:
                    sampled_rows.append((row_index, req_id, state, float(temperature)))
                if self.spec.head.needs_anchor_features:
                    anchor_row_ids.append(last_rows[req_id])
        if not rows:
            if spans:
                mx.async_eval(*cache.storage.buffers)
            return None
        # Keep one rectangular draft batch, bounded by its largest remaining
        # budget. Shorter requests return only the prefix they can verify.
        width = max(limits)
        if width not in self._drafts:
            self._drafts[width] = self._compile_draft(width)
        anchor_array = mx.array(anchors, dtype=mx.int32)
        anchor_features = None
        if self.spec.head.needs_anchor_features:
            indices = mx.array(anchor_row_ids, dtype=mx.int32)
            anchor_features = tuple(mx.take(f, indices, axis=0) for f in features)
        if self._sample_drafts:
            temperature_array = mx.array(temperatures, dtype=mx.float32)
            keys = [mx.zeros((2,), dtype=mx.uint32) for _ in req_ids]
            if sampled_rows:
                draft_keys = self.controller.draft_sampling_keys(
                    [(req_id, state) for _, req_id, state, _ in sampled_rows],
                    self._next_engine_rng_key,
                )
                for (row_index, _, _, _), key in zip(
                    sampled_rows, draft_keys, strict=True
                ):
                    keys[row_index] = key
            seed_array = mx.stack(keys).view(mx.int64).reshape(-1)
            if anchor_features is None:
                output = self._drafts[width](
                    anchor_array, rows, temperature_array, seed_array
                )
            else:
                output = self._drafts[width](
                    anchor_array,
                    rows,
                    anchor_features,
                    temperature_array,
                    seed_array,
                )
            tokens = self.spec.head.extract_tokens(output)
            extract_sampling = getattr(self.spec.head, "extract_sampling", None)
            if extract_sampling is None:
                raise TypeError(
                    f"{self.name} sampling head does not expose draft probabilities"
                )
            candidate_ids, candidate_probs = extract_sampling(output)
            mx.eval(tokens, candidate_ids, candidate_probs, *cache.storage.buffers)
            tokens_by_request = tokens.tolist()
            for row_index, req_id, _, temperature in sampled_rows:
                limit = limits[row_index]
                self._sampled_records[req_id] = _SampledDraftRecord(
                    tokens=tuple(tokens_by_request[row_index][:limit]),
                    candidate_ids=candidate_ids[row_index, :limit],
                    candidate_probs=candidate_probs[row_index, :limit],
                    temperature=temperature,
                )
        elif anchor_features is not None:
            tokens = self._drafts[width](anchor_array, rows, anchor_features)
            mx.eval(tokens, *cache.storage.buffers)
            tokens_by_request = tokens.tolist()
        else:
            tokens = self._drafts[width](anchor_array, rows)
            mx.eval(tokens, *cache.storage.buffers)
            tokens_by_request = tokens.tolist()
        return DraftTokenIds(
            req_ids=req_ids,
            draft_token_ids=[
                ids[:limit]
                for ids, limit in zip(tokens_by_request, limits, strict=True)
            ],
        )
