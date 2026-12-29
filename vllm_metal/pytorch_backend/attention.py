# SPDX-License-Identifier: Apache-2.0
"""vLLM attention backend for the experimental PyTorch MPS runner."""

from dataclasses import dataclass

import torch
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
