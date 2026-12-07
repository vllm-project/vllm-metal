# SPDX-License-Identifier: Apache-2.0
"""vLLM attention backend for the experimental PyTorch MPS runner."""

from dataclasses import dataclass, field

import torch
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
)

from vllm_metal.pytorch_backend.mps_ops import get_mps_ops


@dataclass
class MPSAttentionMetadata(AttentionMetadata):
    slot_mapping: torch.Tensor
    block_tables: torch.Tensor
    seq_lens: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seq_len: int
    window_seqlen_q: int = 1
    cu_seqlens_cpu: torch.Tensor | None = None
    seq_lens_cpu: torch.Tensor | None = None
    _cross_write_indices: (
        tuple[
            torch.Tensor,
            int,
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor,
        ]
        | None
    ) = field(default=None, init=False, repr=False)

    def cross_write_indices(
        self, block_size: int
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Cache filtered cross-attention write coordinates once per step."""
        cached = self._cross_write_indices
        if (
            cached is not None
            and cached[0] is self.slot_mapping
            and cached[1] == block_size
        ):
            return cached[2], cached[3], cached[4]
        slots = self.slot_mapping
        valid = slots >= 0
        valid_idx: torch.Tensor | None = None
        if not valid.all():
            valid_idx = valid.nonzero(as_tuple=False).squeeze(-1)
            slots = slots.index_select(0, valid_idx)
        block_ids = slots // block_size
        block_offsets = slots % block_size
        self._cross_write_indices = (
            self.slot_mapping,
            block_size,
            valid_idx,
            block_ids,
            block_offsets,
        )
        return valid_idx, block_ids, block_offsets


class MPSAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name():
        return "CUSTOM"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [8, 16, 32]

    @staticmethod
    def get_supported_head_sizes():
        return [64, 96, 128, 256, 512]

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
        if (
            m.max_query_len > 1
            and m.is_prefilling is not None
            and not m.is_prefilling.any()
        ):
            window_seqlen_q = m.max_query_len
        return MPSAttentionMetadata(
            m.slot_mapping,
            m.block_table_tensor,
            m.seq_lens,
            m.query_start_loc,
            m.max_seq_len,
            window_seqlen_q,
            cu_seqlens_cpu=m.query_start_loc_cpu,
            seq_lens_cpu=m.seq_lens_cpu_upper_bound if m.causal is False else None,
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
        if attn_type == AttentionType.ENCODER_DECODER and (
            sliding_window is not None or logits_soft_cap
        ):
            raise NotImplementedError(
                "MPS cross-attention does not support sliding window or logits soft cap"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads or num_heads
        self.scale = scale
        self.sliding_window = sliding_window if sliding_window is not None else -1
        self.logits_soft_cap = logits_soft_cap or 0.0
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        self.ops = get_mps_ops() if attn_type == AttentionType.DECODER else None

    def _forward_cross_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor,
        m: MPSAttentionMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        # Upstream's LBNHC cache is [block, head, token, K+V].
        cache = kv_cache.transpose(1, 2)
        block_size = cache.shape[1]

        if key is not None and value is not None and m.slot_mapping.numel() > 0:
            if (
                key.shape[0] != m.slot_mapping.numel()
                or value.shape[0] != m.slot_mapping.numel()
            ):
                raise ValueError(
                    "Cross-attention K/V token count must match slot_mapping "
                    f"(got key={key.shape[0]}, value={value.shape[0]}, "
                    f"slots={m.slot_mapping.numel()})"
                )
            valid_idx, block_ids, block_offsets = m.cross_write_indices(block_size)
            if block_ids.numel() > 0:
                if valid_idx is not None:
                    key = key.index_select(0, valid_idx)
                    value = value.index_select(0, valid_idx)
                cache[block_ids, block_offsets, :, : self.head_size] = key
                cache[block_ids, block_offsets, :, self.head_size :] = value

        num_seqs = m.seq_lens.numel()
        if num_seqs == 0:
            return output

        cu_cpu = (
            m.cu_seqlens_cpu[: num_seqs + 1].tolist()
            if m.cu_seqlens_cpu is not None
            else m.cu_seqlens[: num_seqs + 1].cpu().tolist()
        )
        seq_lens_cpu = (
            m.seq_lens_cpu[:num_seqs].tolist()
            if m.seq_lens_cpu is not None
            else m.seq_lens.cpu().tolist()
        )

        # Group sequences sharing (q_len, kv_len) so uniform decode/prefill
        # batches run in one SDPA launch without host-device syncs.
        groups: dict[tuple[int, int], list[int]] = {}
        for i, kv_len in enumerate(seq_lens_cpu):
            q_start, q_end = cu_cpu[i], cu_cpu[i + 1]
            q_len = q_end - q_start
            if q_len <= 0:
                continue
            if kv_len <= 0:
                output[q_start:q_end].zero_()
                continue
            groups.setdefault((q_len, kv_len), []).append(i)

        enable_gqa = self.num_heads != self.num_kv_heads
        for (q_len, kv_len), req_indices in groups.items():
            batch_size = len(req_indices)
            n_blk = (kv_len + block_size - 1) // block_size
            first, last = req_indices[0], req_indices[-1]
            is_contiguous_span = last - first + 1 == batch_size
            if is_contiguous_span:
                blks = m.block_tables[first : last + 1, :n_blk].long()
                q_slice = query[cu_cpu[first] : cu_cpu[last + 1]]
            else:
                req_idx_t = torch.tensor(
                    req_indices, dtype=torch.long, device=query.device
                )
                blks = m.block_tables.index_select(0, req_idx_t)[:, :n_blk].long()
                q_slice = torch.cat(
                    [query[cu_cpu[i] : cu_cpu[i + 1]] for i in req_indices], dim=0
                )

            kv = cache.index_select(0, blks.reshape(-1)).reshape(
                batch_size, n_blk * block_size, self.num_kv_heads, 2 * self.head_size
            )[:, :kv_len]
            k = kv[..., : self.head_size].transpose(1, 2)
            v = kv[..., self.head_size :].transpose(1, 2)
            q = q_slice.reshape(
                batch_size, q_len, self.num_heads, self.head_size
            ).transpose(1, 2)
            attn_out = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                is_causal=False,
                scale=self.scale,
                enable_gqa=enable_gqa,
            )
            attn_flat = attn_out.transpose(1, 2).reshape(
                batch_size * q_len, self.num_heads, self.head_size
            )
            if is_contiguous_span:
                output[cu_cpu[first] : cu_cpu[last + 1]].copy_(attn_flat)
            else:
                for j, req_i in enumerate(req_indices):
                    output[cu_cpu[req_i] : cu_cpu[req_i + 1]].copy_(
                        attn_flat[j * q_len : (j + 1) * q_len]
                    )

        return output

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
        if self.attn_type == AttentionType.ENCODER_DECODER:
            return self._forward_cross_attention(query, key, value, kv_cache, m, output)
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
        )
        return output
