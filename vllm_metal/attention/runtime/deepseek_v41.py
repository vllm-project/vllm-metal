# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 serving with per-request mlx-vlm caches (milestone A).

DeepSeek-V4.1's attention reads a 128-token sliding window plus compressed
latents chosen by a learned indexer, and two layers add hashed n-gram (Engram)
lookups over the token history. None of that maps onto the paged KV kernels
yet, so this runtime keeps mlx-vlm's own ``DeepseekV41Cache`` per request and
runs each request of a packed step through the model on its own.

The scheduler still sees one small attention layer, ``TOKEN_LAYER``, so it
counts tokens and admits requests as usual; its blocks hold no data. The real
per-request state is small (about 0.13 GiB at 32k tokens) and lives outside
the paged pool. Prefix caching is not supported: a request's state cannot be
rebuilt from shared blocks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig

from vllm_metal.attention.context import get_context
from vllm_metal.attention.runtime.base import PagedAttentionRuntimeBase

TOKEN_LAYER = "deepseek_v41.tokens"
# Width of the placeholder per-token KV row. The scheduler budget is set from
# this, so a 4-wide bf16 row costs 16 bytes per token (K and V).
_TOKEN_ROW_DIM = 4


@dataclass(frozen=True)
class DeepseekV41Plan:
    """Scheduler view of a DeepSeek-V4.1 model served by this runtime."""

    max_num_seqs: int
    max_model_len: int

    def cache_layer_configs(
        self, block_size: int, dtype: torch.dtype
    ) -> dict[str, KVCacheLayerConfig]:
        return {
            TOKEN_LAYER: KVCacheLayerConfig(
                FullAttentionManager.config(),
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=_TOKEN_ROW_DIM,
                    dtype=dtype,
                ),
            )
        }

    def pool_bytes(self, block_size: int, dtype_bytes: int) -> int:
        """Placeholder pool for every admitted token, plus one spare block each."""
        blocks_per_seq = -(-self.max_model_len // block_size) + 1
        page = 2 * block_size * _TOKEN_ROW_DIM * dtype_bytes
        return self.max_num_seqs * blocks_per_seq * page


@dataclass
class _Pool:
    num_blocks: int
    block_size: int


def compile_decode_moe(language_model: nn.Module) -> int:
    """Run every MoE block's one-token call as one compiled graph.

    A decode step is launch-bound: each MoE block is ~40 small kernels (gate,
    top-k, three expert gathers, SwiGLU, FP8 fake-quant, shared expert), and
    ``mx.compile`` fuses its elementwise chains. Only the ``(batch, 1, hidden)``
    shape is compiled, so prefill chunks of every length stay eager instead of
    compiling a graph per length. Returns how many blocks were wrapped.
    """
    wrapped = 0
    for layer in language_model.layers:
        moe = getattr(layer, "ffn", None)
        if moe is None or isinstance(moe, _DecodeCompiledMoE):
            continue
        moe.__class__ = _make_decode_compiled(type(moe))
        wrapped += 1
    return wrapped


class _DecodeCompiledMoE:
    """Marker base for MoE blocks whose decode call is compiled."""


_COMPILED_CLASSES: dict[type, type] = {}


def _make_decode_compiled(base: type) -> type:
    cls = _COMPILED_CLASSES.get(base)
    if cls is not None:
        return cls

    def call(self, x: mx.array, image_mask: mx.array | None = None) -> mx.array:
        if x.ndim != 3 or x.shape[1] != 1:
            return base.__call__(self, x, image_mask)
        fn = self.__dict__.get("_decode_fn")
        if fn is None:
            fn = mx.compile(lambda x, m: base.__call__(self, x, m))
            object.__setattr__(self, "_decode_fn", fn)
        if image_mask is None:
            image_mask = mx.zeros(x.shape[:2], dtype=mx.bool_)
        return fn(x, image_mask)

    cls = type(
        f"DecodeCompiled{base.__name__}",
        (_DecodeCompiledMoE, base),
        {"__call__": call},
    )
    _COMPILED_CLASSES[base] = cls
    return cls


# One decode query against the sliding window plus the indexer's Top-K pooled
# latents, as mlx-vlm's ``_sparse_pooled_attention`` computes it for one token
# (FP32 scores, a per-head sink in the softmax denominator, masked keys
# weighted zero), fused into one kernel: one 256-thread threadgroup per head.
# The eager graph is ~15 small kernels per layer.
_SPARSE_DECODE_SOURCE = """
    // One pass, online softmax: each of the 8 simdgroups folds every 8th key
    // into its own running max / sum / output (lane holds dims lane + 32*i),
    // then the threadgroup merges the 8 partial states with the sink.
    constexpr uint D = 512;
    uint h = threadgroup_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint lane = t & 31u;
    uint sg = t >> 5;
    uint n_window = uint(window_shape[1]);
    uint n_topk = uint(topk_shape[0]);
    uint n = n_window + n_topk;
    threadgroup float part_out[8 * D];
    threadgroup float part_m[8];
    threadgroup float part_l[8];

    float qv[16];
    float acc[16];
    for (uint i = 0; i < 16; ++i) {
        qv[i] = q[h * D + i * 32u + lane] * scale[0];
        acc[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    for (uint j = sg; j < n; j += 8u) {
        device const T* kp;
        bool valid;
        if (j < n_window) {
            valid = window_valid[j] != 0;
            kp = window + (size_t)j * D;
        } else {
            int r = topk[j - n_window];
            valid = r >= 0;
            kp = pooled + (size_t)(valid ? r : 0) * D;
        }
        if (!valid) continue;  // uniform across the simdgroup
        float kv[16];
        float dot = 0.0f;
        for (uint i = 0; i < 16; ++i) {
            kv[i] = float(kp[i * 32u + lane]);
            dot += qv[i] * kv[i];
        }
        dot = simd_sum(dot);
        float m_new = max(m, dot);
        float corr = exp(m - m_new);
        float p = exp(dot - m_new);
        l = l * corr + p;
        for (uint i = 0; i < 16; ++i) acc[i] = acc[i] * corr + p * kv[i];
        m = m_new;
    }
    for (uint i = 0; i < 16; ++i) part_out[sg * D + i * 32u + lane] = acc[i];
    if (lane == 0) {
        part_m[sg] = m;
        part_l[sg] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sink = sinks[h];
    float big = sink;
    for (uint s = 0; s < 8; ++s) big = max(big, part_m[s]);
    float w[8];
    float total = exp(sink - big);
    for (uint s = 0; s < 8; ++s) {
        w[s] = part_l[s] > 0.0f ? exp(part_m[s] - big) : 0.0f;
        total += w[s] * part_l[s];
    }
    for (uint d = t; d < D; d += 256u) {
        float o = 0.0f;
        for (uint s = 0; s < 8; ++s) o += w[s] * part_out[s * D + d];
        out[h * D + d] = o / total;
    }
"""
_SPARSE_DECODE_MAX_KEYS = 1024


@lru_cache(maxsize=1)
def _sparse_decode_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="deepseek_v41_sparse_decode_attention",
        input_names=["q", "window", "window_valid", "pooled", "topk", "sinks", "scale"],
        output_names=["out"],
        source=_SPARSE_DECODE_SOURCE,
    )


def sparse_decode_attention(
    q: mx.array,
    window: mx.array,
    pool: mx.array,
    indices: mx.array,
    window_mask: mx.array,
    scale: float,
    sinks: mx.array,
) -> mx.array | None:
    """Fused one-token sparse attention, or None when the shapes don't fit it.

    ``q`` is ``(1, heads, 1, 512)``, ``window`` ``(1, W, 512)``, ``pool``
    ``(1, P, 512)``, ``indices`` ``(1, 1, K)`` (-1 = no key) and
    ``window_mask`` broadcasts to ``(1, 1, 1, W)``. Returns float32
    ``(1, heads, 1, 512)``.
    """
    batch, heads, length, dim = q.shape
    if (
        batch != 1
        or length != 1
        or dim != 512
        or window.shape[0] != 1
        or pool.shape[0] != 1
        or indices.shape[:2] != (1, 1)
        or window.shape[1] + indices.shape[2] > _SPARSE_DECODE_MAX_KEYS
        or window.dtype != pool.dtype
        or window_mask.size != window.shape[1]
    ):
        return None
    (out,) = _sparse_decode_kernel()(
        inputs=[
            q.astype(mx.float32).reshape(heads, dim),
            window,
            window_mask.reshape(-1).astype(mx.uint8),
            pool,
            indices.reshape(-1).astype(mx.int32),
            sinks.astype(mx.float32),
            mx.array([scale], dtype=mx.float32),
        ],
        template=[("T", window.dtype)],
        output_shapes=[(heads, dim)],
        output_dtypes=[mx.float32],
        grid=(heads * 256, 1, 1),
        threadgroup=(256, 1, 1),
    )
    return out.reshape(1, heads, 1, dim)


def fuse_decode_sparse_attention(language_model: nn.Module) -> int:
    """Route each attention layer's one-token sparse attention to the fused kernel."""
    wrapped = 0
    for layer in language_model.layers:
        attn = getattr(layer, "attn", None)
        if attn is None or isinstance(attn, _FusedSparseAttention):
            continue
        attn.__class__ = _make_fused_attention(type(attn))
        wrapped += 1
    return wrapped


class _FusedSparseAttention:
    """Marker base for attention layers using the fused decode kernel."""


_FUSED_CLASSES: dict[type, type] = {}


def _make_fused_attention(base: type) -> type:
    cls = _FUSED_CLASSES.get(base)
    if cls is not None:
        return cls

    def _sparse_attention(self, q, window, pool, indices, window_mask):
        out = sparse_decode_attention(
            q, window, pool, indices, window_mask, self.scale, self.attn_sink
        )
        if out is None:
            return base._sparse_attention(self, q, window, pool, indices, window_mask)
        return out.astype(q.dtype)

    cls = type(
        f"FusedSparse{base.__name__}",
        (_FusedSparseAttention, base),
        {"_sparse_attention": _sparse_attention},
    )
    _FUSED_CLASSES[base] = cls
    return cls


class DeepseekV41TextModel(nn.Module):
    """The text model the runner calls; routes packed steps through the runtime."""

    def __init__(self, language_model: nn.Module) -> None:
        super().__init__()
        self.language_model = language_model
        compile_decode_moe(language_model)
        fuse_decode_sparse_attention(language_model)
        object.__setattr__(self, "_runtime", None)

    @property
    def config(self) -> Any:
        return self.language_model.config

    @property
    def layers(self) -> list[nn.Module]:
        return self.language_model.layers

    def __call__(
        self,
        input_ids: mx.array,
        cache: Any = None,
        collect_hidden_states: bool = False,
        logits_indices: mx.array | None = None,
        **kwargs: Any,
    ) -> Any:
        del cache
        if collect_hidden_states or logits_indices is not None or kwargs:
            raise NotImplementedError(
                "DeepSeek-V4.1 serving returns full logits only "
                f"(got collect_hidden_states={collect_hidden_states}, "
                f"logits_indices={logits_indices is not None}, {sorted(kwargs)})"
            )
        runtime = self._runtime
        if runtime is None or get_context() is None:
            # Profiling and warm-up: one sequence on a throwaway cache.
            lm = self.language_model
            return lm(input_ids, cache=lm.make_cache())
        return runtime.forward(self.language_model, input_ids)


class DeepseekV41Runtime(PagedAttentionRuntimeBase):
    """Per-request mlx-vlm caches behind the paged-runtime interface."""

    def __init__(self, plan: DeepseekV41Plan) -> None:
        self.plan = plan
        self._caches: dict[str, Any] = {}
        self._step_req_ids: list[str] | None = None
        self._touched: list[Any] = []

    def initialize_from_config(self, config: Any) -> None:
        groups = config.kv_cache_groups
        if len(groups) != 1 or list(groups[0].layer_names) != [TOKEN_LAYER]:
            raise RuntimeError(
                f"DeepSeek-V4.1 expects one KV group for {TOKEN_LAYER!r}; got "
                f"{[list(g.layer_names) for g in groups]}"
            )
        block_size = groups[0].block_size
        self._cache = _Pool(num_blocks=config.num_blocks, block_size=block_size)

    def patch_model(self, model: Any) -> int:
        if not isinstance(model, DeepseekV41TextModel):
            raise TypeError(f"expected DeepseekV41TextModel, got {type(model)}")
        object.__setattr__(model, "_runtime", self)
        return len(model.layers)

    def needs_step_context(self) -> bool:
        return True

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: Any,
        state_block_ids: Any = None,
        step_positions: Any = None,
    ) -> None:
        del ctx, state_block_ids, step_positions
        self._step_req_ids = list(req_ids)

    def forward(self, lm: nn.Module, input_ids: mx.array) -> Any:
        from mlx_vlm.models.base import LanguageModelOutput

        ctx = get_context()
        req_ids = self._step_req_ids
        bounds = None if ctx is None else ctx.cu_seqlens
        if (
            ctx is None
            or req_ids is None
            or bounds is None
            or len(bounds) != len(req_ids) + 1
        ):
            raise RuntimeError("DeepSeek-V4.1 step context is missing or stale")
        if input_ids.shape[0] != 1 or input_ids.shape[1] != bounds[-1]:
            raise RuntimeError(
                f"expected one packed row of {bounds[-1]} tokens, "
                f"got {tuple(input_ids.shape)}"
            )
        logits = []
        self._touched = []
        for i, req_id in enumerate(req_ids):
            start = ctx.offsets[i]
            cache = self._caches.get(req_id)
            if cache is None or cache[0].offset != start:
                if start != 0:
                    raise RuntimeError(
                        f"request {req_id} resumes at {start} but its cache holds "
                        f"{None if cache is None else cache[0].offset} tokens; "
                        "DeepSeek-V4.1 state cannot be rebuilt from blocks "
                        "(prefix caching must stay off)"
                    )
                cache = lm.make_cache()
                self._caches[req_id] = cache
            self._touched.append(cache)
            segment = input_ids[:, bounds[i] : bounds[i + 1]]
            logits.append(lm(segment, cache=cache).logits)
        self._step_req_ids = None
        out = logits[0] if len(logits) == 1 else mx.concatenate(logits, axis=1)
        return LanguageModelOutput(logits=out)

    def kv_scheduler_group_indices(self) -> tuple[int, ...]:
        self._require_initialized("kv_scheduler_group_indices")
        return (0,)

    def copy_blocks(self, block_copies: Sequence[tuple[int, int]]) -> None:
        if block_copies:
            raise NotImplementedError("DeepSeek-V4.1 blocks hold no data to copy")

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        # Evaluating the logits does not force every cache write a later step
        # reads (window ring, compressor carry), so force this step's caches.
        for cache in self._touched:
            outputs.extend(_cache_arrays(cache))
        self._touched = []

    def release_requests(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            self._caches.pop(req_id, None)

    def release_kv_memory(self) -> None:
        self._caches.clear()

    def restore_kv_memory(self) -> None:
        pass


def _cache_arrays(cache: Any) -> list[mx.array]:
    arrays: list[mx.array] = []

    def visit(value: Any) -> None:
        if isinstance(value, mx.array):
            arrays.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif hasattr(value, "__dict__"):
            for item in vars(value).values():
                visit(item)

    visit(cache)
    return arrays
