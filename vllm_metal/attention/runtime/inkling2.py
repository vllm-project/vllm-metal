# SPDX-License-Identifier: Apache-2.0
"""Scheduler-owned KV and short-convolution histories for Inkling 2 visits."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig

from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.context import get_context
from vllm_metal.attention.impls.sdpa import (
    _kernel_metadata,
    _whole_batch_decode_routing_kwargs,
)
from vllm_metal.attention.runtime.base import PagedAttentionRuntimeBase
from vllm_metal.metal import get_ops
from vllm_metal.metal.constants import KERNEL_BLOCK_SIZES


@dataclass(frozen=True)
class Inkling2Plan:
    """Physical weights may repeat; every execution visit owns its history."""

    layer_indices: tuple[int, ...]
    windows: tuple[int, ...]
    q_heads: tuple[int, ...]
    kv_heads: tuple[int, ...]
    head_dims: tuple[int, ...]
    hidden_size: int
    conv_kernel_size: int

    @classmethod
    def from_config(cls, config: Any) -> Inkling2Plan:
        indices = config.layer_indices
        sliding = tuple(config.layer_is_sliding(i) for i in indices)
        return cls(
            indices,
            tuple(config.sliding_window_size if local else -1 for local in sliding),
            tuple(
                config.swa_num_attention_heads if local else config.num_attention_heads
                for local in sliding
            ),
            tuple(
                config.swa_num_key_value_heads if local else config.num_key_value_heads
                for local in sliding
            ),
            tuple(
                config.swa_head_dim if local else config.head_dim for local in sliding
            ),
            config.hidden_size,
            config.sconv_kernel_size,
        )

    @staticmethod
    def attention_name(visit: int) -> str:
        return f"visits.{visit}.self_attn"

    @staticmethod
    def conv_name(visit: int, stream: int) -> str:
        return f"visits.{visit}.conv.{stream}"

    def cache_layer_configs(
        self, block_size: int, dtype: torch.dtype
    ) -> dict[str, KVCacheLayerConfig]:
        if block_size not in KERNEL_BLOCK_SIZES:
            # Splitting a padded scheduler page with reshape can copy the pool.
            raise ValueError(
                f"Inkling requires a native kernel block size {KERNEL_BLOCK_SIZES}; "
                f"got {block_size}"
            )
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"Inkling requires float16 or bfloat16 KV cache; got {dtype}"
            )
        specs = {}
        for visit, window in enumerate(self.windows):
            q_h = self.q_heads[visit]
            kv_h = self.kv_heads[visit]
            hd = self.head_dims[visit]
            compiled_gqa = (hd == 128 and block_size in (8, 16, 32)) or (
                hd == 256 and block_size in (16, 32)
            )
            if (
                kv_h <= 0
                or q_h < kv_h
                or q_h % kv_h != 0
                or q_h // kv_h > 32
                or not compiled_gqa
            ):
                raise ValueError(
                    f"Unsupported Inkling GQA geometry at visit {visit}: "
                    f"q_heads={q_h}, kv_heads={kv_h}, head_dim={hd}, "
                    f"block_size={block_size}"
                )
            attention = {
                "block_size": block_size,
                "num_kv_heads": self.kv_heads[visit],
                "head_size": self.head_dims[visit],
                "dtype": dtype,
            }
            specs[self.attention_name(visit)] = KVCacheLayerConfig(
                SlidingWindowManager.config(sliding_window=window)
                if window > 0
                else FullAttentionManager.config(),
                AttentionSpec(**attention),
            )
            kv_width = self.kv_heads[visit] * self.head_dims[visit]
            for stream, width in enumerate(
                (kv_width, kv_width, self.hidden_size, self.hidden_size)
            ):
                # Keep the input history, so every cached token is a valid
                # convolution restart point, including shared prefix blocks.
                # Inputs arrive in the model dtype and upstream widens them to
                # FP32 exactly, so a wider history dtype would only add bytes.
                specs[self.conv_name(visit, stream)] = KVCacheLayerConfig(
                    SlidingWindowManager.config(sliding_window=self.conv_kernel_size),
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=width,
                        head_size_v=0,
                        dtype=dtype,
                    ),
                )
        return specs


@dataclass(frozen=True)
class _ConvContext:
    visit: int

    def advance(self, count: int) -> None:
        # Absolute positions come from the scheduler, once per forward.
        pass


# Match the upstream FP32 dot and rounding without constructing a Q-by-K mask.
_relative_bias_kernel: Any = mx.fast.metal_kernel(
    name="inkling_distance_bias",
    input_names=["rel", "proj"],
    output_names=["out"],
    source="""
        const uint distance = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        if (distance >= EXTENT || row >= rel_shape[0] * rel_shape[1]) return;
        float acc = 0.0f;
        for (uint d = 0; d < D_REL; ++d)
            acc += float(rel[row * D_REL + d]) * float(proj[d * EXTENT + distance]);
        out[row * EXTENT + distance] = T(acc);
    """,
)


def _relative_bias(rel: mx.array, proj: mx.array) -> mx.array:
    rows, heads, width = rel.shape
    extent = proj.shape[1]
    return _relative_bias_kernel(
        inputs=[rel, proj],
        template=[("T", rel.dtype), ("D_REL", width), ("EXTENT", extent)],
        grid=(extent, rows * heads, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(rows, heads, extent)],
        output_dtypes=[rel.dtype],
    )[0]


@mx.compile
def _gated_output(out: mx.array, gate: mx.array) -> mx.array:
    return (out.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))).astype(
        out.dtype
    )


@lru_cache(maxsize=8)
def _compiled_message_controller_fn(eps: float):
    from mlx_vlm.models.inkling2.language import MessageController

    @mx.compile
    def _run(
        x: mx.array,
        message: mx.array,
        down_weight: mx.array,
        forget_weight: mx.array,
        gain_weight: mx.array,
    ) -> mx.array:
        proxy = SimpleNamespace(
            eps=eps,
            down_weight=down_weight,
            forget_weight=forget_weight,
            gain_weight=gain_weight,
        )
        return MessageController.__call__(proxy, x, message)

    return _run


class _CompiledMessageController(nn.Module):
    """Compiled MessageController keeping row-major GEMV layout with zero weight copies."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        object.__setattr__(
            self, "_fn", _compiled_message_controller_fn(float(inner.eps))
        )

    def __call__(self, x: mx.array, message: mx.array) -> mx.array:
        inner = self.inner
        return self._fn(
            x, message, inner.down_weight, inner.forget_weight, inner.gain_weight
        )


class _Attention(nn.Module):
    def __init__(self, inner, runtime):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "runtime", runtime)

    def __call__(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
        ctx = get_context()
        if ctx is None:
            return self.inner(x, key_input, value_input, cache, conv_mask)
        runtime, attn = self.runtime, self.inner
        cfg = attn.config
        visit, conv = cache[1].visit, cache[1]
        length = x.shape[1]
        key_input = x if key_input is None else key_input
        value_input = x if value_input is None else value_input
        k, v = attn.k_proj(key_input), attn.v_proj(value_input)
        if attn.is_sliding:
            k, v = attn.k_sconv(k, conv), attn.v_sconv(v, conv)
        else:
            k = attn.k_sconv(k, key_input, conv)
            v = attn.v_sconv(v, value_input, conv)
        q, k, v, r = attn._prepare_heads(x, k, v)
        q, k, v, r = q[0], k[0], v[0], r[0]
        tau = (
            None
            if attn.is_sliding or cfg.log_scaling_n_floor is None
            else runtime.log_scale(cfg.log_scaling_n_floor, cfg.log_scaling_alpha)
        )
        if tau is not None:
            q = (q.astype(mx.float32) * tau[:, None, None]).astype(x.dtype)
            r = (r.astype(mx.float32) * tau[:, None, None]).astype(x.dtype)
        group_index = runtime._attn_groups[visit]
        group = ctx.kv_groups[group_index]
        meta = _kernel_metadata(
            ctx, group_index, group.slot_mapping, group.block_tables, group.block_size
        )
        kv = runtime.kv_cache
        ops = runtime._ops
        kv_dtype = kv.dtype
        k_in = k if k.dtype == kv_dtype else k.astype(kv_dtype)
        v_in = v if v.dtype == kv_dtype else v.astype(kv_dtype)
        q_in = q if q.dtype == kv_dtype else q.astype(kv_dtype)
        keys, values = ops.reshape_and_cache(
            mx.contiguous(k_in),
            mx.contiguous(v_in),
            kv.key_caches[visit],
            kv.value_caches[visit],
            meta.slot_mapping,
        )
        kv.key_caches[visit], kv.value_caches[visit] = keys, values
        rel_proj = (
            attn.rel_proj
            if attn.rel_proj.dtype == x.dtype
            else attn.rel_proj.astype(x.dtype)
        )
        rel_bias = _relative_bias(r, rel_proj)
        if rel_bias.dtype != kv_dtype:
            rel_bias = rel_bias.astype(kv_dtype)
        out = ops.paged_attention_primitive(
            mx.contiguous(q_in),
            keys,
            values,
            attn.n_kv,
            attn.head_dim**-0.5,
            0.0,
            meta.block_tables,
            meta.seq_lens,
            meta.cu_seqlens_q,
            meta.block_size,
            meta.max_seq_len,
            runtime.plan.windows[visit],
            window_seqlen_q=ctx.verify_window_q,
            **_whole_batch_decode_routing_kwargs(ctx, length, ops),
            sinks=attn.sink_proj(x)[0].astype(mx.float32),
            relative_bias=rel_bias,
        )
        if out.dtype != x.dtype:
            out = out.astype(x.dtype)
        out = _gated_output(out.reshape(1, length, -1), attn.gate_proj(x))
        return attn.o_proj(out)


class _ConvolutionBase(nn.Module):
    def __init__(self, inner, runtime, divisor: float):
        super().__init__()
        self.inner = inner
        self.divisor = divisor
        object.__setattr__(self, "runtime", runtime)
        object.__setattr__(self, "_conv_idx", int(inner.conv_idx))

    def _paged_conv(
        self,
        x: mx.array,
        visit: int,
        weight: mx.array,
        *,
        dynamic_weight: mx.array | None = None,
        residual: mx.array | None = None,
        output_dtype: mx.Dtype | None = None,
        num_heads: int = 0,
    ) -> mx.array:
        runtime = self.runtime
        index = visit * 4 + self._conv_idx
        views = runtime.conv_views
        cu_seqlens, history_slots, write_ids = runtime.conv_plan_for_group(
            runtime._conv_groups[index]
        )
        target_dtype = x.dtype if output_dtype is None else output_dtype
        if target_dtype not in (x.dtype, mx.float32):
            raise ValueError(
                f"Unsupported Inkling convolution output_dtype {target_dtype}"
            )
        out, views[index] = runtime._ops.inkling_short_conv(
            x[0],
            views[index],
            weight,
            cu_seqlens,
            history_slots,
            write_ids,
            self.divisor,
            dynamic_weight=dynamic_weight,
            residual=None if residual is None else residual[0],
            output_f32=target_dtype == mx.float32,
            num_heads=num_heads,
        )
        return out[None]


class _StaticConvolution(_ConvolutionBase):
    def __init__(self, inner, runtime):
        super().__init__(inner, runtime, math.sqrt(inner.kernel_size + 1))

    def __call__(self, x, cache=None, mask=None, residual=None, output_dtype=None):
        if get_context() is None:
            return self.inner(
                x, cache=cache, mask=mask, residual=residual, output_dtype=output_dtype
            )
        return self._paged_conv(
            x,
            cache.visit,
            self.inner.conv.weight,
            residual=residual,
            output_dtype=output_dtype,
        )


class _DynamicConvolution(_ConvolutionBase):
    def __init__(self, inner, runtime):
        super().__init__(inner, runtime, math.sqrt(2 * inner.kernel_size + 1))

    def __call__(self, x, dynamic_input, cache=None, mask=None):
        if get_context() is None:
            return self.inner(x, dynamic_input, cache=cache, mask=mask)
        return self._paged_conv(
            x,
            cache.visit,
            self.inner.static_weight,
            dynamic_weight=self.inner.weight_proj(dynamic_input)[0],
            num_heads=self.inner.num_heads,
        )


class _TokenRowsMoE(nn.Module):
    """Keep packed experts together only when MLX-VLM can group their weights."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self._groupable = self._supports_grouped_verify(inner)

    @staticmethod
    def _supports_grouped_verify(moe) -> bool:
        from mlx_vlm.models.inkling2.grouped_experts import _supports_projection
        from mlx_vlm.models.switch_layers import SwitchGLU

        # Check the installed projections once. Trying the grouped path and
        # missing it can run a full masked projection per verification token.
        mlp = moe.switch_mlp
        if type(mlp) is not SwitchGLU or moe.top_k >= 64:
            return False
        hidden = moe.gate_weight.shape[-1]
        intermediate = getattr(mlp.up_proj, "output_dims", None)
        return (
            intermediate is not None
            and _supports_projection(mlp.up_proj, mlp.num_experts, hidden, intermediate)
            and _supports_projection(
                mlp.gate_proj, mlp.num_experts, hidden, intermediate
            )
            and _supports_projection(
                mlp.down_proj, mlp.num_experts, intermediate, hidden
            )
        )

    def __call__(self, x, *args, **kwargs):
        if get_context() is None or (
            kwargs.get("speculative_verify")
            and self._groupable
            and x.dtype == mx.bfloat16
        ):
            return self.inner(x, *args, **kwargs)
        out = self.inner(x.reshape(-1, 1, x.shape[-1]), *args, **kwargs)
        return out.reshape(x.shape)


class _Backbone(nn.Module):
    def __init__(self, inner, plan):
        super().__init__()
        self.inner = inner
        object.__setattr__(
            self,
            "_visit_caches",
            tuple(
                (None, _ConvContext(visit)) for visit in range(len(plan.layer_indices))
            ),
        )

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "inner" not in self:
                raise
            return getattr(self["inner"], name)

    def __call__(self, *args, cache=None, **kwargs):
        ctx = get_context()
        if ctx is not None:
            cache = self._visit_caches
            # Only a pure decode step can have a multi-token verify window.
            kwargs["speculative_verify"] = ctx.verify_window_q > 1
        return self.inner(*args, cache=cache, **kwargs)


class Inkling2Runtime(PagedAttentionRuntimeBase):
    """Keep upstream loop/math and adapt temporal operators to packed requests."""

    def __init__(self, plan: Inkling2Plan, dtype: mx.Dtype):
        self.plan, self.dtype = plan, dtype
        self._memo_context: Any = None
        self._memo: dict[Any, Any] = {}

    def initialize_from_config(self, config):
        self.storage = KVCacheStorage(config)
        self._ops = get_ops()
        names = tuple(
            self.plan.attention_name(i) for i in range(len(self.plan.windows))
        )
        self._cache = MetalPagedKVCache.from_upstream(
            self.storage, names, dtype=self.dtype
        )
        self._groups = {
            name: i
            for i, group in enumerate(config.kv_cache_groups)
            for name in group.layer_names
        }
        self._attn_groups = tuple(self._groups[name] for name in names)
        conv_names = tuple(
            self.plan.conv_name(visit, stream)
            for visit in range(len(names))
            for stream in range(4)
        )
        self.conv_indices = {name: i for i, name in enumerate(conv_names)}
        self._conv_groups = tuple(self._groups[name] for name in conv_names)
        self.conv_views = self.storage.views(
            [self.storage.tensors[name][:, 0] for name in conv_names]
        )

    @property
    def context(self):
        ctx = get_context()
        if ctx is None or ctx.kv_groups is None:
            raise RuntimeError(
                "Inkling paged execution requires grouped cache metadata"
            )
        return ctx

    @property
    def kv_cache(self):
        return self._require_initialized("kv_cache")

    def segments(self):
        lengths = self.context.cu_seqlens
        return zip(lengths[:-1], lengths[1:], strict=True)

    def _per_forward(self, key, build):
        """Build a value from this forward's metadata once, for every layer."""
        ctx = self.context  # A new context per forward, so entries never go stale.
        if self._memo_context is not ctx:
            self._memo_context, self._memo = ctx, {}
        if key not in self._memo:
            self._memo[key] = build()
        return self._memo[key]

    def log_scale(self, n_floor: int, alpha: float) -> mx.array | None:
        """Per-token attention query/relative log scale, or None up to n_floor."""
        return self._per_forward(
            ("log_scale", n_floor, alpha),
            lambda: self._build_log_scale(n_floor, alpha),
        )

    def _build_log_scale(self, n_floor: int, alpha: float) -> mx.array | None:
        segments = [
            (offset, hi - lo)
            for offset, (lo, hi) in zip(
                self.context.offsets, self.segments(), strict=True
            )
        ]
        if all(offset + length <= n_floor for offset, length in segments):
            return None
        positions = mx.concatenate(
            [
                mx.arange(offset + 1, offset + 1 + length, dtype=mx.int32)
                for offset, length in segments
            ]
        )
        return 1 + alpha * mx.log(mx.maximum(positions / n_floor, 1))

    def conv_plan(self, name: str):
        """Per-forward segment bounds, paged history slots, and write slots."""
        return self.conv_plan_for_group(self._groups[name])

    def conv_plan_for_group(self, group: int):
        """Per-forward conv plan keyed directly by KV-cache group index."""
        return self._per_forward(("conv", group), lambda: self._build_conv_plan(group))

    def _conv_spans_and_cu_seqlens(self):
        return self._per_forward(
            "conv_spans",
            lambda: self._build_conv_spans(),
        )

    def _build_conv_spans(self):
        ctx = self.context
        spans = ctx.request_spans or tuple(
            (i, ctx.offsets[i], lo, hi) for i, (lo, hi) in enumerate(self.segments())
        )
        cu_seqlens = mx.array([0, *(hi for _, _, _, hi in spans)], dtype=mx.int32)
        return spans, cu_seqlens

    def _build_conv_plan(self, group_index: int):
        ctx = self.context
        group = ctx.kv_groups[group_index]
        block_size = group.block_size
        tail = self.plan.conv_kernel_size - 1
        spans, cu_seqlens = self._conv_spans_and_cu_seqlens()
        num_reqs = len(spans)

        # Verification can split one request into multiple attention segments.
        # Read its pre-step history once and take all in-step lags from x.
        history_slots = []
        for seg_idx, offset, _, _ in spans:
            table = group.block_tables[seg_idx]
            for position in range(offset - tail, offset):
                if position < 0:
                    history_slots.append(-1)
                else:
                    block = table[position // block_size]
                    history_slots.append(block * block_size + position % block_size)

        return (
            cu_seqlens,
            mx.array(history_slots, dtype=mx.int32).reshape(num_reqs, tail),
            mx.array(group.slot_mapping, dtype=mx.int32),
        )

    def patch_model(self, model):
        text = getattr(model, "language_model", model)
        for layer in text.model.layers:
            attn = layer.self_attn
            kv_conv = _StaticConvolution if attn.is_sliding else _DynamicConvolution
            attn.k_sconv = kv_conv(attn.k_sconv, self)
            attn.v_sconv = kv_conv(attn.v_sconv, self)
            layer.self_attn = _Attention(attn, self)
            layer.attn_sconv = _StaticConvolution(layer.attn_sconv, self)
            layer.mlp_sconv = _StaticConvolution(layer.mlp_sconv, self)
            layer.mlp = _TokenRowsMoE(layer.mlp)
            controllers = getattr(layer, "controllers", None)
            if controllers:
                for name, ctrl in list(controllers.items()):
                    controllers[name] = _CompiledMessageController(ctrl)
        text.model = _Backbone(text.model, self.plan)
        return len(self.plan.layer_indices)

    def kv_scheduler_group_indices(self):
        return tuple(range(len(self.storage.config.kv_cache_groups)))

    def kv_group_block_sizes(self):
        return tuple(g.block_size for g in self.storage.config.kv_cache_groups)

    def extend_forward_eval_outputs(self, outputs):
        self.storage.depend(outputs)
        outputs.extend(self.storage.buffers)

    def release_kv_memory(self):
        self.storage.release()

    def restore_kv_memory(self):
        self.storage.reallocate()
