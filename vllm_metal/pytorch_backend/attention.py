# SPDX-License-Identifier: Apache-2.0
"""vLLM attention backend for the experimental PyTorch MPS runner."""

import weakref
from dataclasses import dataclass

import torch
from torch.nn.functional import scaled_dot_product_attention
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
)

from vllm_metal.metal.constants import KERNEL_HEAD_SIZES
from vllm_metal.pytorch_backend.mps_ops import _load_mps_module, get_mps_ops


@dataclass
class MPSAttentionMetadata(AttentionMetadata):
    slot_mapping: torch.Tensor
    block_tables: torch.Tensor
    seq_lens: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seq_len: int
    window_seqlen_q: int = 1
    nax_batch: object | None = None


class MPSAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [8, 16, 32]

    @staticmethod
    def get_supported_head_sizes():
        return list(KERNEL_HEAD_SIZES)

    @classmethod
    def supports_sliding_window(cls):
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type in (AttentionType.DECODER, AttentionType.ENCODER_DECODER)

    @staticmethod
    def get_impl_cls():
        return MPSAttentionImpl

    @staticmethod
    def get_builder_cls():
        return MPSAttentionMetadataBuilder


class MPSAttentionMetadataBuilder(AttentionMetadataBuilder[MPSAttentionMetadata]):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len,
        common_attn_metadata,
        fast_build: bool = False,
        **kwargs,
    ):
        del fast_build, kwargs
        m = common_attn_metadata
        # MRv2 supplies these flags on CPU. As on MLX, any true prefill keeps
        # the batch on the prefill route; only decode/verification uses windows.
        window_seqlen_q = 1
        block_tables = m.block_table_tensor
        seq_lens = m.seq_lens
        cu_seqlens = m.query_start_loc
        if m.causal is False:
            if m.max_query_len > 1:
                # Causal kernels place q_len queries at the tail of seq_len keys,
                # so splitting multi-token cross-attention queries into q_len=1
                # rows makes every query attend to all encoder keys.
                q_lens = m.query_start_loc_cpu[1:] - m.query_start_loc_cpu[:-1]
                row_to_seq = torch.repeat_interleave(
                    torch.arange(m.num_reqs, dtype=torch.long), q_lens
                ).to(self.device)
                block_tables = block_tables.index_select(0, row_to_seq)
                seq_lens = seq_lens.index_select(0, row_to_seq)
                cu_seqlens = torch.arange(
                    row_to_seq.numel() + 1,
                    dtype=cu_seqlens.dtype,
                    device=self.device,
                )
        elif (
            m.max_query_len > 1
            and m.is_prefilling is not None
            and not m.is_prefilling.any()
        ):
            window_seqlen_q = m.max_query_len
        nax_batch = None
        if (
            m.causal is not False
            and m.num_reqs > 1
            and m.max_query_len > 1
            and window_seqlen_q == 1
            and m.seq_lens_cpu_upper_bound is not None
            and m.seq_lens_cpu_upper_bound.device.type == "cpu"
            and m.query_start_loc_cpu.device.type == "cpu"
        ):
            nax_batch = _load_mps_module().NaxBatch(
                m.query_start_loc_cpu.tolist(), m.seq_lens_cpu_upper_bound.tolist()
            )
        return MPSAttentionMetadata(
            m.slot_mapping,
            block_tables,
            seq_lens,
            cu_seqlens,
            m.max_seq_len,
            window_seqlen_q,
            nax_batch,
        )


class MPSAttentionImpl(AttentionImpl[MPSAttentionMetadata]):
    def __init__(
        self,
        num_heads,
        head_size,
        scale,
        num_kv_heads=None,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        logits_soft_cap=None,
        attn_type=AttentionType.DECODER,
        kv_sharing_target_layer_name=None,
        **kwargs,
    ):
        if (
            head_size not in MPSAttentionBackend.get_supported_head_sizes()
            or alibi_slopes is not None
            or attn_type not in (AttentionType.DECODER, AttentionType.ENCODER_DECODER)
            or kv_sharing_target_layer_name is not None
        ):
            raise NotImplementedError(
                "MPS requires decoder or encoder-decoder attention with a "
                "supported head size, without ALiBi or cross-layer KV sharing"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads or num_heads
        self.scale = scale
        self.sliding_window = sliding_window if sliding_window is not None else -1
        self.logits_soft_cap = logits_soft_cap or 0.0
        self.kv_cache_dtype = kv_cache_dtype
        self.ops = get_mps_ops()

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("MPS output quantization is unsupported")
        m = attn_metadata
        if m is None:
            return output.zero_()
        # Upstream's LBNHC cache is [block, head, token, K+V].
        kv_cache = kv_cache.transpose(1, 2)
        self.ops.forward(
            query.contiguous(),
            key,
            value,
            kv_cache[..., : self.head_size],
            kv_cache[..., self.head_size :],
            m.slot_mapping,
            m.block_tables,
            m.seq_lens,
            m.cu_seqlens,
            output,
            m.max_seq_len,
            self.scale,
            self.sliding_window,
            self.logits_soft_cap,
            m.window_seqlen_q,
            m.nax_batch,
        )
        return output


@dataclass(frozen=True)
class _WindowPlan:
    lens: tuple[int, ...]
    total_len: int
    nonzero_lens: tuple[int, ...]
    # None: single or uniform windows. (): all distinct lengths.
    # Otherwise (win_len, count, start_offset_or_gather_idx) per unique length.
    groups: tuple[tuple[int, int, int | torch.Tensor], ...] | None
    restore: torch.Tensor | None


_CU_SEQLENS_CACHE: (
    tuple[
        weakref.ReferenceType[torch.Tensor],
        int | None,
        int,
        torch.Size,
        torch.device,
        _WindowPlan,
    ]
    | None
) = None


def _build_window_plan(cu_seqlens: torch.Tensor, device: torch.device) -> _WindowPlan:
    with gpu_sync_allowed():
        lens = tuple((cu_seqlens[1:] - cu_seqlens[:-1]).tolist())
    if not lens or min(lens) < 0:
        return _WindowPlan(lens, -1, (), None, None)
    nonzero = tuple(length for length in lens if length > 0)
    total = sum(nonzero)
    if len(nonzero) <= 1 or len(set(nonzero)) == 1:
        return _WindowPlan(lens, total, nonzero, None, None)
    by_len: dict[int, list[int]] = {}
    offset = 0
    for length in nonzero:
        by_len.setdefault(length, []).append(offset)
        offset += length
    if all(len(offsets) == 1 for offsets in by_len.values()):
        return _WindowPlan(lens, total, nonzero, (), None)
    groups: list[tuple[int, int, int | torch.Tensor]] = []
    in_order = True
    expected_offset = 0
    for length, offsets in by_len.items():
        count = len(offsets)
        first = offsets[0]
        is_contiguous = all(offsets[i] == first + i * length for i in range(count))
        if not is_contiguous or first != expected_offset:
            in_order = False
        expected_offset += count * length
        if is_contiguous:
            groups.append((length, count, first))
        else:
            starts = torch.tensor(offsets, dtype=torch.int32, device=device)[:, None]
            idx = (
                starts + torch.arange(length, dtype=torch.int32, device=device)
            ).reshape(-1)
            groups.append((length, count, idx))
    restore: torch.Tensor | None = None
    if not in_order:
        gather_parts = [
            src
            if isinstance(src, torch.Tensor)
            else torch.arange(
                src, src + count * length, dtype=torch.int32, device=device
            )
            for length, count, src in groups
        ]
        all_gather = torch.cat(gather_parts)
        restore = torch.empty(total, dtype=torch.int32, device=device)
        restore[all_gather] = torch.arange(total, dtype=torch.int32, device=device)
    return _WindowPlan(lens, total, nonzero, tuple(groups), restore)


def _get_window_plan(cu_seqlens: torch.Tensor, device: torch.device) -> _WindowPlan:
    global _CU_SEQLENS_CACHE
    # Inference tensors do not track _version.
    version = None if cu_seqlens.is_inference() else cu_seqlens._version
    ptr = cu_seqlens.data_ptr()
    shape = cu_seqlens.shape
    entry = _CU_SEQLENS_CACHE
    if (
        entry is not None
        and entry[0]() is cu_seqlens
        and entry[1] == version
        and entry[2] == ptr
        and entry[3] == shape
        and entry[4] == device
    ):
        return entry[5]
    plan = _build_window_plan(cu_seqlens, device)

    def _evict(dead_ref: weakref.ReferenceType[torch.Tensor]) -> None:
        global _CU_SEQLENS_CACHE
        if _CU_SEQLENS_CACHE is not None and _CU_SEQLENS_CACHE[0] is dead_ref:
            _CU_SEQLENS_CACHE = None

    _CU_SEQLENS_CACHE = (
        weakref.ref(cu_seqlens, _evict),
        version,
        ptr,
        shape,
        device,
        plan,
    )
    return plan


def _sdpa_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None,
    enable_gqa: bool,
) -> torch.Tensor:
    return scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        dropout_p=0.0,
        scale=scale,
        enable_gqa=enable_gqa,
    ).transpose(1, 2)


def mps_torch_sdpa_wrapper(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """MPS dispatch for vllm::torch_sdpa_wrapper with batched windows."""
    if cu_seqlens is None:
        return _sdpa_bshd(q, k, v, scale, enable_gqa).contiguous()

    bsz, seq_len, num_heads, _ = q.shape
    v_dim = v.size(3)
    plan = _get_window_plan(cu_seqlens, q.device)
    if (
        plan.total_len < 0
        or plan.total_len != seq_len
        or k.size(1) != seq_len
        or v.size(1) != seq_len
    ):
        raise RuntimeError(
            f"Invalid cu_seqlens {plan.lens} for q/k/v lengths "
            f"({seq_len}, {k.size(1)}, {v.size(1)})"
        )
    nonzero = plan.nonzero_lens
    if not nonzero:
        return torch.empty((bsz, 0, num_heads, v_dim), dtype=q.dtype, device=q.device)
    if len(nonzero) == 1:
        return _sdpa_bshd(q, k, v, scale, enable_gqa).contiguous()
    if plan.groups is None:
        num_windows, win_len = len(nonzero), nonzero[0]
        qb = q.unflatten(1, (num_windows, win_len)).flatten(0, 1)
        kb = k.unflatten(1, (num_windows, win_len)).flatten(0, 1)
        vb = v.unflatten(1, (num_windows, win_len)).flatten(0, 1)
        return (
            _sdpa_bshd(qb, kb, vb, scale, enable_gqa)
            .reshape(bsz, seq_len, num_heads, v_dim)
            .contiguous()
        )
    if not plan.groups:
        outputs = [
            _sdpa_bshd(qi, ki, vi, scale, enable_gqa)
            for qi, ki, vi in zip(
                q.split(nonzero, dim=1),
                k.split(nonzero, dim=1),
                v.split(nonzero, dim=1),
                strict=True,
            )
        ]
        return torch.cat(outputs, dim=1)

    if any(isinstance(src, torch.Tensor) for _, _, src in plan.groups):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
    parts = []
    for win_len, count, src in plan.groups:
        if isinstance(src, int):
            span = count * win_len
            qg = q[:, src : src + span]
            kg = k[:, src : src + span]
            vg = v[:, src : src + span]
        else:
            qg = q.index_select(1, src)
            kg = k.index_select(1, src)
            vg = v.index_select(1, src)
        if count > 1:
            qg = qg.unflatten(1, (count, win_len)).flatten(0, 1)
            kg = kg.unflatten(1, (count, win_len)).flatten(0, 1)
            vg = vg.unflatten(1, (count, win_len)).flatten(0, 1)
        out_g = _sdpa_bshd(qg, kg, vg, scale, enable_gqa)
        if count > 1:
            out_g = out_g.reshape(bsz, count * win_len, num_heads, v_dim)
        parts.append(out_g)
    merged = torch.cat(parts, dim=1)
    return merged if plan.restore is None else merged.index_select(1, plan.restore)
