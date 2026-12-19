# SPDX-License-Identifier: Apache-2.0
"""Native MTP drafting for Qwen3.5-family hybrid GDN targets (``method="mtp"``).

The drafter is the checkpoint's own MTP layer, loaded through mlx-vlm's
``Qwen3_5MTPDraftModel`` and bound to the target's embedding and LM head. Its
source is ``speculative_config.model``: the target checkpoint by default, or a
split ``qwen3_5_mtp`` repo for MLX conversions that dropped the ``mtp.*``
tensors.

The MTP layer's attention KV is a scheduler-owned layer (``mtp_layers.*``) in
the target's paged allocation, so the scheduler budgets, prefix-caches,
preempts and releases it with the target's own blocks. The entry at position
``p`` pairs token ``t[p + 1]`` with the target's hidden state at ``p``; vLLM's
one-token hash lookahead for MTP makes a prefix-cache hit restore those
entries along with the target's KV.

Each step runs two batched paged forwards of the MTP layer:

- ingest: every request writes the entries its target rows committed this
  step -- a prompt chunk (whose lookahead token is the next prompt token or
  the sampled one) or a verified span (accepted drafts plus bonus);
- draft: each drafting request's last ingested row seeds ``k`` greedy drafts;
  steps ``2..k`` write speculative entries past the committed length, which
  the next ingest overwrites.

Verification, GDN state staging and rollback are the shared hybrid path
(``gdn_spec``); drafts respect ``ProposeContext.draft_caps`` so align-mode
prefix-cache checkpoints stay exact.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import mlx.core as mx
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec
from vllm.v1.outputs import DraftTokenIds

from vllm_metal.attention.context import OffsetCache, clear_context, prepare_unified
from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime
from vllm_metal.hub import HubCache
from vllm_metal.tensor_bridge import MLX_TO_TORCH_DTYPE
from vllm_metal.utils import get_model_download_path
from vllm_metal.v1.spec_decode.proposer import ProposeContext

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.model_runner import MetalModelRunner, RequestState
    from vllm_metal.v1.spec_decode import (
        PagedDecodeSegment,
        SpeculativeDecodeController,
    )

logger = init_logger(__name__)

QWEN_MTP_DRAFT_MODEL_TYPE = "qwen3_5_mtp"


def is_qwen_mtp(speculative_config: SpeculativeConfig | None) -> bool:
    """Whether the config asks for the Qwen3.5-family native MTP drafter."""
    if speculative_config is None or speculative_config.method != "mtp":
        return False
    draft_model_config = speculative_config.draft_model_config
    if draft_model_config is None:
        return False
    model_type = getattr(draft_model_config.hf_config, "model_type", None)
    return model_type == QWEN_MTP_DRAFT_MODEL_TYPE


class QwenMTPProposer:
    """:class:`vllm_metal.v1.spec_decode.proposer.MetalProposer` backed by
    Qwen's MTP layer over scheduler-owned paged KV."""

    def __init__(
        self,
        *,
        drafter: Any,
        runner: MetalModelRunner,
        controller: SpeculativeDecodeController,
    ) -> None:
        self._drafter = drafter
        self._runner = runner
        self._controller = controller
        text_config = drafter.config.text_config
        self._num_kv_heads = int(text_config.num_key_value_heads)
        self._head_dim = int(text_config.head_dim)
        self._layer_names = tuple(
            f"mtp_layers.{i}.self_attn" for i in range(len(drafter.layers))
        )
        # RoPE/mask shims only: offsets come from the paged context.
        self._offset_caches = [OffsetCache(0) for _ in drafter.layers]
        # Position of the MTP layers' scheduler group within the runner's
        # RequestState.block_ids, and its page size; set by bind_cache().
        self._block_ids_index: int | None = None
        self._block_size = 0
        self._max_model_len = 0
        self._storage: KVCacheStorage | None = None

    @classmethod
    def build(cls, runner: MetalModelRunner) -> QwenMTPProposer:
        """Load the MTP layer before memory profiling, so its weights count
        against the same budget as the target's; the KV binds after planning."""
        from mlx_vlm.speculative.drafters import (
            load_drafter,
            validate_drafter_compatibility,
        )

        from vllm_metal.config import get_config

        config = runner.vllm_config
        spec = config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        if (
            config.parallel_config.tensor_parallel_size != 1
            or config.parallel_config.pipeline_parallel_size != 1
        ):
            raise NotImplementedError("Qwen MTP on Metal requires a single device")
        if get_config().turboquant:
            raise NotImplementedError("Qwen MTP on Metal does not support TurboQuant")

        draft = spec.draft_model_config
        path = HubCache.from_config(config, draft=True).snapshot(
            get_model_download_path(draft.model, revision=draft.revision),
            revision=draft.revision,
            allow_patterns=["*.json", "*.safetensors"],
        )
        drafter, kind = load_drafter(str(path), kind="mtp")
        validate_drafter_compatibility(runner.model, drafter, kind)
        drafter.bind(runner.model)
        logger.info(
            "Qwen MTP drafter loaded from %s (%d layer(s))",
            draft.model,
            len(drafter.layers),
        )
        return cls(
            drafter=drafter,
            runner=runner,
            controller=runner._spec_decode_controller,
        )

    # -- cache binding ---------------------------------------------------------

    def kv_specs(self, block_size: int) -> dict[str, KVCacheSpec]:
        dtype = self._runner.kv_cache_dtype
        if dtype is None:
            raise RuntimeError("KV cache dtype not initialized; load_model() first")
        return {
            name: AttentionSpec(
                block_size=block_size,
                num_kv_heads=self._num_kv_heads,
                head_size=self._head_dim,
                dtype=MLX_TO_TORCH_DTYPE[dtype],
            )
            for name in self._layer_names
        }

    def bind_cache(
        self,
        storage: KVCacheStorage,
        *,
        group_index: Sequence[int],
        max_model_len: int,
    ) -> None:
        """Patch the MTP layers' attention onto their scheduler-owned pages."""
        if len(group_index) != 1:
            raise NotImplementedError(
                "Qwen MTP requires its layers to share one scheduler KV group"
            )
        runner_groups = self._runner._paged_scheduler_group_indices
        if group_index[0] not in runner_groups:
            raise NotImplementedError(
                "Qwen MTP requires its layers in a scheduler KV group of the "
                f"target's attention (got group {group_index[0]}, target "
                f"groups {runner_groups})"
            )
        dtype = self._runner.kv_cache_dtype
        assert dtype is not None
        runtime = SDPAPagedAttentionRuntime(
            block_size=self._runner.cache_config.block_size, dtype=dtype
        )
        runtime.initialize_from_config(
            storage.config, self._layer_names, storage=storage
        )
        runtime.patch_model(self._drafter)
        self._block_ids_index = runner_groups.index(group_index[0])
        self._block_size = runtime.kv_group_block_sizes()[0]
        self._max_model_len = max_model_len
        self._storage = storage
        logger.info(
            "Qwen MTP KV bound to scheduler group %d (block_size=%d)",
            group_index[0],
            self._block_size,
        )

    def profile_warmup(self, runner: MetalModelRunner, tokens: mx.array) -> None:
        """Realize the ingest of a full step and one batched draft step."""
        # The attention is not paged yet: bind_cache() runs after profiling,
        # and the scheduler-owned KV is budgeted through kv_specs().
        embed = self._embed(tokens)
        num_rows, hidden_size = embed.shape[1], embed.shape[2]
        hidden = mx.zeros((1, num_rows, hidden_size), dtype=embed.dtype)
        positions = mx.arange(num_rows, dtype=mx.int32)[None]
        mx.eval(self._drafter._forward_hidden(embed, hidden, None, positions))
        rows = mx.zeros(
            (runner.scheduler_config.max_num_seqs, hidden_size), dtype=embed.dtype
        )
        mx.eval(self._greedy(rows))

    # -- MetalProposer protocol --------------------------------------------------

    def needs_target_hidden_states(
        self,
        decode_segments: Sequence[PagedDecodeSegment],
        *,
        has_final_prefill: bool,
    ) -> bool:
        # Every committed row, intermediate prompt chunks included, writes an
        # MTP entry.
        return True

    def release_requests(self, req_ids: set[str]) -> None:
        # Entries live in scheduler-owned blocks; nothing is request-local.
        del req_ids

    def propose(self, ctx: ProposeContext) -> DraftTokenIds | None:
        if self._block_ids_index is None or self._storage is None:
            raise RuntimeError(
                "QwenMTPProposer.propose() called before bind_cache() -- "
                "initialize_kv_cache() must bind the MTP KV first"
            )
        hidden = ctx.target_hidden_states
        if hidden is None:
            raise RuntimeError("Qwen MTP requires the target's hidden states")
        hidden = hidden.reshape(-1, hidden.shape[-1])

        tokens: list[int] = []
        rows: list[int] = []
        decode_specs: list[tuple[list[int], int, int]] = []
        prefill_specs: list[tuple[list[int], int, int]] = []
        # req_id -> (packed row of its newest entry, that entry's position,
        # its block table)
        seeds: dict[str, tuple[int, int, list[int]]] = {}

        for segment, sampled in zip(
            ctx.decode_segments, ctx.decode_token_ids, strict=True
        ):
            if not sampled:
                continue
            accepted = len(sampled) - 1
            blocks = list(segment.block_ids[self._block_ids_index])
            tokens += [*segment.draft_token_ids[:accepted], int(sampled[-1])]
            rows += range(segment.start_row, segment.start_row + accepted + 1)
            decode_specs.append((blocks, segment.cache_start_pos, accepted + 1))
            seeds[segment.req_id] = (
                len(tokens) - 1,
                segment.cache_start_pos + accepted,
                blocks,
            )

        num_decode = ctx.num_decode_segments
        for i, (prefill, mode) in enumerate(
            zip(ctx.prefill_reqs, ctx.prefill_result_modes, strict=True)
        ):
            count = len(prefill.token_ids)
            if count == 0:
                continue
            end = prefill.start_pos + count
            if mode == "intermediate":
                # The scheduler never ends a chunk within the MTP prefill
                # lookahead, so the prompt holds the token after the chunk.
                lookahead = ctx.request_states[prefill.req_id].token_ids[end]
            else:
                lookahead = ctx.prefill_token_ids[i]
            blocks = list(prefill.block_ids[self._block_ids_index])
            tokens += [*prefill.token_ids[1:], int(lookahead)]
            first_row = ctx.cu_seqlens[num_decode + i]
            rows += range(first_row, first_row + count)
            prefill_specs.append((blocks, count, prefill.start_pos))
            if mode != "intermediate":
                seeds[prefill.req_id] = (len(tokens) - 1, end - 1, blocks)

        if not tokens:
            return None
        ingested = self._forward(
            tokens,
            mx.take(hidden, mx.array(rows, dtype=mx.int32), axis=0),
            decode_specs,
            prefill_specs,
        )

        drafts = self._draft(ingested, seeds, ctx)
        # Materialize the MTP entries written into the shared pages.
        buffers = self._storage.buffers
        if not drafts:
            mx.async_eval(*buffers)
            return None
        req_ids = list(drafts)
        mx.eval(*drafts.values(), *buffers)
        return DraftTokenIds(
            req_ids=req_ids,
            draft_token_ids=[drafts[req_id].tolist() for req_id in req_ids],
        )

    # -- forwards ----------------------------------------------------------------

    def _embed(self, tokens: mx.array) -> mx.array:
        drafter = self._drafter
        return drafter._input_embed(tokens) * drafter._input_embed_scale

    def _greedy(self, hidden: mx.array) -> mx.array:
        return mx.argmax(self._drafter._lm_head_fn(hidden), axis=-1).astype(mx.int32)

    def _forward(
        self,
        tokens: Sequence[int] | mx.array,
        hidden: mx.array,
        decode_specs: list[tuple[list[int], int, int]],
        prefill_specs: list[tuple[list[int], int, int]],
    ) -> mx.array:
        """Run the MTP layer over packed rows, writing their paged entries.

        Rows are packed as ``prepare_unified`` lays them out: decode spans
        first, then prefill chunks. Returns the post-norm outputs ``[N, H]``.
        """
        ids = (
            tokens if isinstance(tokens, mx.array) else mx.array(tokens, mx.int32)
        ).reshape(1, -1)
        prepare_unified(
            decode_specs,
            prefill_specs,
            self._block_size,
            merge_verify_windows=self._runner.merge_verify_windows,
        )
        try:
            out = self._drafter._forward_hidden(
                self._embed(ids), hidden[None], self._offset_caches, None
            )
        finally:
            clear_context()
        return out[0]

    def _draft(
        self,
        ingested: mx.array,
        seeds: dict[str, tuple[int, int, list[int]]],
        ctx: ProposeContext,
    ) -> dict[str, mx.array]:
        if ctx.num_speculative_tokens <= 0 or not seeds:
            return {}
        eligible = self._controller.draft_eligible_requests(
            ctx.decode_reqs,
            ctx.decode_token_ids,
            ctx.prefill_reqs,
            ctx.prefill_token_ids,
            ctx.prefill_result_modes,
            ctx.request_states,
        )
        plans: list[tuple[str, int, int, list[int], int]] = []
        for req_id, state in eligible:
            seed = seeds.get(req_id)
            # Grammar-constrained requests stay on the target's sampler.
            if seed is None or state.sampling_params.structured_outputs is not None:
                continue
            row, position, blocks = seed
            k = self._draft_length(req_id, state, position, len(blocks), ctx)
            if k > 0:
                plans.append((req_id, row, position, blocks, k))
        if not plans:
            return {}

        # Step 1 projects every seed row through the LM head at once; steps
        # 2..k run the MTP layer and the head batched over requests still
        # drafting.
        hidden = mx.take(
            ingested, mx.array([row for _, row, _, _, _ in plans], mx.int32), axis=0
        )
        active = list(range(len(plans)))
        step_tokens = self._greedy(hidden)
        # (plan indices, their tokens) per draft step.
        columns: list[tuple[list[int], mx.array]] = [(active, step_tokens)]
        for step in range(1, max(k for *_, k in plans)):
            keep = [j for j, i in enumerate(active) if plans[i][4] > step]
            if not keep:
                break
            if len(keep) != len(active):
                index = mx.array(keep, mx.int32)
                step_tokens = mx.take(step_tokens, index, axis=0)
                hidden = mx.take(hidden, index, axis=0)
                active = [active[j] for j in keep]
            # Let the GPU run this step while the next one's metadata is built.
            mx.async_eval(step_tokens)
            hidden = self._forward(
                step_tokens,
                hidden,
                [(plans[i][3], plans[i][2] + step, 1) for i in active],
                [],
            )
            step_tokens = self._greedy(hidden)
            columns.append((active, step_tokens))

        drafts: dict[str, list[mx.array]] = {plan[0]: [] for plan in plans}
        for plan_indices, column in columns:
            for j, i in enumerate(plan_indices):
                drafts[plans[i][0]].append(column[j : j + 1])
        return {req_id: mx.concatenate(parts) for req_id, parts in drafts.items()}

    def _draft_length(
        self,
        req_id: str,
        state: RequestState,
        position: int,
        num_blocks: int,
        ctx: ProposeContext,
    ) -> int:
        """Drafts for a request whose newest entry sits at ``position``.

        Draft step ``j`` writes the entry at ``position + j``; the scheduler
        reserves ``num_lookahead_tokens`` slots past the verify span for them,
        unless it withheld the lookahead (e.g. for an async KV load).
        """
        k = ctx.num_speculative_tokens
        cap = ctx.draft_caps.get(req_id) if ctx.draft_caps is not None else None
        if cap is not None:
            k = min(k, cap)
        max_tokens = state.sampling_params.max_tokens
        if max_tokens is not None:
            # Verification also emits a correction or bonus token (#1078).
            k = min(k, max_tokens - state.generated_tokens - 1)
        # The next verify span ends at position + 1 + k.
        k = min(k, self._max_model_len - position - 2)
        writable = num_blocks * self._block_size - position
        return max(0, min(k, writable))
