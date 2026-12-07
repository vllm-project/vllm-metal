# SPDX-License-Identifier: Apache-2.0
"""MPS-stream dispatch parity, including KV layout, split decode and verification."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Requires Apple Silicon MPS"
)


def test_mps_prebuilt_loading_without_mlx_or_compiler():
    # Exercise VM fallback in a fresh process without MLX or a compiler.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["mlx"] = None
sys.modules["_paged_ops"] = None
sys.modules["torch.utils.cpp_extension"] = None
from vllm_metal.pytorch_backend.mps_ops import _load_mps_module, get_mps_ops
module = _load_mps_module()
module._override_detected_gpu_core_count_for_test(0)
assert module.detected_gpu_core_count() == 0
get_mps_ops()
assert module.gpu_core_count() == module.gpu_core_count() == 14
assert sys.modules["mlx"] is None
assert sys.modules["_paged_ops"] is None
""",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stderr.count("GPU core count is unknown") == 1


@pytest.mark.parametrize("nax", [False, True], ids=["tiled", "nax"])
def test_mps_prefill_binds_every_kernel_argument(nax):
    # Metal API validation logs each kernel argument a dispatch leaves unbound.
    metal_dir = Path(__file__).resolve().parents[1] / "vllm_metal" / "metal"
    metallib = metal_dir / "paged_attention_v2_kern.metallib"
    nax_metallib = ""
    if nax:
        from vllm_metal.metal.build import NAX_METALLIB_NAME
        from vllm_metal.pytorch_backend.mps_ops import _load_mps_module

        nax_metallib = metal_dir / f"{NAX_METALLIB_NAME}.metallib"
        if not _load_mps_module().nax_supported() or not nax_metallib.exists():
            pytest.skip("Requires NAX hardware and the NAX metallib")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import torch
from vllm_metal.pytorch_backend.mps_ops import get_mps_ops
# argv[2]: "" -> tiled prefill; NAX metallib path -> NAX prefill.
ops = type(get_mps_ops())(sys.argv[1], sys.argv[2], 20)
q = torch.randn(40, 16, 128, dtype=torch.bfloat16, device="mps")
k, v = torch.randn(2, 40, 8, 128, dtype=torch.bfloat16, device="mps")
cache = torch.zeros(4, 16, 8, 256, dtype=torch.bfloat16, device="mps")
ops.forward(
    q, k, v, cache[..., :128], cache[..., 128:],
    torch.arange(16, 56, device="mps"),
    torch.tensor([[1, 2, 3]], dtype=torch.int32, device="mps"),
    torch.tensor([40], dtype=torch.int32, device="mps"),
    torch.tensor([0, 40], dtype=torch.int32, device="mps"),
    torch.empty_like(q), 40, 128**-0.5, -1, 0.0, 1,
)
torch.mps.synchronize()
""",
            str(metallib),
            str(nax_metallib),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "MTL_DEBUG_LAYER": "1",
            "MTL_DEBUG_LAYER_ERROR_MODE": "nslog",
        },
    )
    assert "Metal API Validation Enabled" in result.stderr
    assert "Cannot load NAX metallib" not in result.stderr
    assert "Compute Function(paged_attention" not in result.stderr


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "head_size,block_size,window,softcap",
    [
        (64, 8, None, None),
        (96, 16, 33, 2.0),
        (128, 32, None, 0.0),
        (256, 16, 33, None),
        (512, 8, None, 2.0),
    ],
)
@pytest.mark.parametrize(
    "force_tiled,counts,starts,prefilling",
    [
        (False, [39, 1], [17, 700], [True, False]),
        (True, [39, 1], [17, 700], [True, False]),
        (False, [1, 1], [17, 700], None),
        (False, [1, 1], [17, 40], [False, False]),
        (False, [3, 4], [511, 700], [False, False]),
        (False, [5, 1], [17, 700], [False, False]),
        (False, [2, 2], [17, 40], [False, False]),
        (False, [2, 2], [17, 40], [True, False]),
    ],
)
def test_mps_paged_attention(
    dtype,
    head_size,
    block_size,
    window,
    softcap,
    force_tiled,
    counts,
    starts,
    prefilling,
):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    from vllm_metal.pytorch_backend.attention import (
        MPSAttentionImpl,
        MPSAttentionMetadataBuilder,
    )

    torch.manual_seed(8)
    total = sum(counts)
    # Deliberately strided K/V inputs like vLLM's packed QKV projection.
    qkv = torch.randn(total, 32, head_size, dtype=dtype) * 0.25
    q, k, v = qkv.split([16, 8, 8], dim=1)
    blocks_per_seq = (max(starts) + max(counts) + block_size - 1) // block_size
    table = [
        list(range(1 + i * blocks_per_seq, 1 + (i + 1) * blocks_per_seq))
        for i in range(len(counts))
    ]
    cache = (
        torch.randn(
            1 + blocks_per_seq * len(counts), block_size, 8, 2 * head_size, dtype=dtype
        )
        * 0.25
    )
    expected_cache = cache.clone()
    reference = []
    offset = 0
    for blocks, start, count in zip(table, starts, counts, strict=True):
        for j in range(count):
            p = start + j
            expected_cache[blocks[p // block_size], p % block_size, :, :head_size] = k[
                offset + j
            ]
            expected_cache[blocks[p // block_size], p % block_size, :, head_size:] = v[
                offset + j
            ]
        history = expected_cache[blocks].flatten(0, 1)[: start + count]
        mask = (
            torch.arange(start + count)[None, :]
            <= torch.arange(start, start + count)[:, None]
        )
        if window is not None:
            mask &= torch.arange(start + count)[None, :] >= (
                torch.arange(start, start + count)[:, None] + 1 - window
            )
        q_ref = q[offset : offset + count].transpose(0, 1).float()
        k_ref = (
            history[..., :head_size].repeat_interleave(2, dim=1).transpose(0, 1).float()
        )
        v_ref = (
            history[..., head_size:].repeat_interleave(2, dim=1).transpose(0, 1).float()
        )
        scores = (q_ref @ k_ref.transpose(-1, -2)) * head_size**-0.5
        if softcap:
            scores = softcap * (scores / softcap).tanh()
        ref = scores.masked_fill(~mask, -torch.inf).softmax(-1) @ v_ref
        reference.append(ref.transpose(0, 1))
        offset += count
    cu = [0]
    slots = []
    for blocks, start, count in zip(table, starts, counts, strict=True):
        cu.append(cu[-1] + count)
        slots.extend(
            blocks[p // block_size] * block_size + p % block_size
            for p in range(start, start + count)
        )
    common = CommonAttentionMetadata(
        query_start_loc=torch.tensor(cu, dtype=torch.int32, device="mps"),
        query_start_loc_cpu=torch.tensor(cu, dtype=torch.int32),
        num_reqs=len(counts),
        num_actual_tokens=total,
        max_query_len=max(counts),
        seq_lens=torch.tensor(
            [s + c for s, c in zip(starts, counts, strict=True)],
            dtype=torch.int32,
            device="mps",
        ),
        max_seq_len=max(s + c for s, c in zip(starts, counts, strict=True)),
        block_table_tensor=torch.tensor(table, dtype=torch.int32, device="mps"),
        slot_mapping=torch.tensor(slots, dtype=torch.int64, device="mps"),
        is_prefilling=torch.tensor(prefilling) if prefilling is not None else None,
    )
    metadata = MPSAttentionMetadataBuilder(None, [], None, torch.device("mps")).build(
        0, common
    )
    assert metadata.window_seqlen_q == (
        max(counts) if prefilling == [False, False] else 1
    )
    gpu_qkv = qkv.to("mps")
    gpu_q, gpu_k, gpu_v = gpu_qkv.split([16, 8, 8], dim=1)
    gpu_cache = cache.to("mps")
    out = torch.empty_like(gpu_q, memory_format=torch.contiguous_format)
    impl = MPSAttentionImpl(
        16,
        head_size,
        head_size**-0.5,
        num_kv_heads=8,
        sliding_window=window,
        logits_soft_cap=softcap,
    )
    if force_tiled:
        metal = Path(__file__).resolve().parents[1] / "vllm_metal" / "metal"
        impl.ops = type(impl.ops)(
            str(metal / "paged_attention_v2_kern.metallib"), "", 20
        )
    impl.forward(
        None,
        gpu_q,
        gpu_k,
        gpu_v,
        gpu_cache.transpose(1, 2),  # vLLM layout; forward adapts it for Metal.
        metadata,
        out,
    )
    torch.testing.assert_close(
        out.cpu().float(), torch.cat(reference), atol=0.003, rtol=0.03
    )
    torch.testing.assert_close(gpu_cache.cpu(), expected_cache, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("num_heads", "num_kv_heads", "head_size", "block_size"),
    [
        (6, 6, 64, 16),
        (16, 8, 128, 8),
    ],
    ids=["whisper-mha", "gqa"],
)
@pytest.mark.parametrize(
    ("q_lens", "enc_lens", "decode_step"),
    [
        ([4, 4], [25, 25], True),
        ([4, 1, 3, 1], [25, 19, 0, 19], False),
    ],
    ids=["uniform-prefill-then-decode", "mixed-ragged-with-empty"],
)
def test_mps_cross_attention(
    dtype,
    num_heads,
    num_kv_heads,
    head_size,
    block_size,
    q_lens,
    enc_lens,
    decode_step,
):
    from vllm.v1.attention.backend import AttentionType, CommonAttentionMetadata
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    from vllm_metal.pytorch_backend.attention import (
        MPSAttentionBackend,
        MPSAttentionImpl,
        MPSAttentionMetadataBuilder,
    )

    assert MPSAttentionBackend.supports_attn_type(AttentionType.ENCODER_DECODER)
    torch.manual_seed(17)
    num_reqs = len(q_lens)
    total_q = sum(q_lens)
    # Add trailing padded rows to ensure cross-attention only updates actual rows.
    pad_q = 2
    q_full = torch.randn(total_q + pad_q, num_heads, head_size, dtype=dtype) * 0.25
    max_enc = max(enc_lens)
    blocks_per_seq = max(1, (max_enc + block_size - 1) // block_size)
    table = [
        list(range(1 + i * blocks_per_seq, 1 + (i + 1) * blocks_per_seq))
        for i in range(num_reqs)
    ]
    num_blocks = 1 + blocks_per_seq * num_reqs
    cache = (
        torch.randn(num_blocks, block_size, num_kv_heads, 2 * head_size, dtype=dtype)
        * 0.25
    )
    expected_cache = cache.clone()

    # Pack encoder K/V with a leading PAD_SLOT_ID row and strided views.
    total_enc = sum(enc_lens)
    kv_packed = (
        torch.randn(total_enc + 1, 2 * num_kv_heads, head_size, dtype=dtype) * 0.25
    )
    k_enc, v_enc = kv_packed.split([num_kv_heads, num_kv_heads], dim=1)
    slots = [PAD_SLOT_ID]
    enc_off = 1
    for blocks, enc_len in zip(table, enc_lens, strict=True):
        for p in range(enc_len):
            blk = blocks[p // block_size]
            pos = p % block_size
            slots.append(blk * block_size + pos)
            expected_cache[blk, pos, :, :head_size] = k_enc[enc_off + p]
            expected_cache[blk, pos, :, head_size:] = v_enc[enc_off + p]
        enc_off += enc_len

    def ref_cross_attn(queries: torch.Tensor, req_q_lens: list[int]) -> torch.Tensor:
        repeats = num_heads // num_kv_heads
        refs = []
        off = 0
        for blocks, q_len, enc_len in zip(table, req_q_lens, enc_lens, strict=True):
            if enc_len == 0:
                refs.append(torch.zeros(q_len, num_heads, head_size))
            else:
                history = expected_cache[blocks].flatten(0, 1)[:enc_len]
                q_r = queries[off : off + q_len].transpose(0, 1).float()
                k_r = (
                    history[..., :head_size]
                    .repeat_interleave(repeats, dim=1)
                    .transpose(0, 1)
                    .float()
                )
                v_r = (
                    history[..., head_size:]
                    .repeat_interleave(repeats, dim=1)
                    .transpose(0, 1)
                    .float()
                )
                scores = (q_r @ k_r.transpose(-1, -2)) * head_size**-0.5
                refs.append((scores.softmax(-1) @ v_r).transpose(0, 1))
            off += q_len
        return torch.cat(refs, dim=0)

    cu = [0]
    for q_len in q_lens:
        cu.append(cu[-1] + q_len)
    common = CommonAttentionMetadata(
        query_start_loc=torch.tensor(cu, dtype=torch.int32, device="mps"),
        query_start_loc_cpu=torch.tensor(cu, dtype=torch.int32),
        num_reqs=num_reqs,
        num_actual_tokens=total_q,
        max_query_len=max(q_lens),
        seq_lens=torch.tensor(enc_lens, dtype=torch.int32, device="mps"),
        seq_lens_cpu_upper_bound=torch.tensor(enc_lens, dtype=torch.int32),
        max_seq_len=max_enc,
        block_table_tensor=torch.tensor(table, dtype=torch.int32, device="mps"),
        slot_mapping=torch.tensor(slots, dtype=torch.int64, device="mps"),
        causal=False,
    )
    builder = MPSAttentionMetadataBuilder(None, [], None, torch.device("mps"))
    # Upstream CrossAttentionBuilder calls build() with positional fast_build.
    metadata = builder.build(0, common, True)
    gpu_cache = cache.to("mps")
    gpu_kv = kv_packed.to("mps")
    gpu_k, gpu_v = gpu_kv.split([num_kv_heads, num_kv_heads], dim=1)
    gpu_q = q_full.to("mps")
    sentinel = torch.full((pad_q, num_heads, head_size), 7.5, dtype=dtype)
    out = torch.empty_like(gpu_q)
    out[total_q:].copy_(sentinel.to("mps"))

    impl = MPSAttentionImpl(
        num_heads,
        head_size,
        head_size**-0.5,
        num_kv_heads=num_kv_heads,
        attn_type=AttentionType.ENCODER_DECODER,
    )
    impl.forward(
        None,
        gpu_q,
        gpu_k,
        gpu_v,
        gpu_cache.transpose(1, 2),
        metadata,
        out,
    )
    torch.testing.assert_close(
        out[:total_q].cpu().float(),
        ref_cross_attn(q_full[:total_q], q_lens),
        atol=0.003,
        rtol=0.03,
    )
    torch.testing.assert_close(out[total_q:].cpu(), sentinel, atol=0, rtol=0)
    torch.testing.assert_close(gpu_cache.cpu(), expected_cache, atol=0, rtol=0)

    if decode_step:
        decode_q = torch.randn(num_reqs, num_heads, head_size, dtype=dtype) * 0.25
        dec_cu = list(range(num_reqs + 1))
        dec_common = CommonAttentionMetadata(
            query_start_loc=torch.tensor(dec_cu, dtype=torch.int32, device="mps"),
            query_start_loc_cpu=torch.tensor(dec_cu, dtype=torch.int32),
            num_reqs=num_reqs,
            num_actual_tokens=num_reqs,
            max_query_len=1,
            seq_lens=torch.tensor(enc_lens, dtype=torch.int32, device="mps"),
            seq_lens_cpu_upper_bound=torch.tensor(enc_lens, dtype=torch.int32),
            max_seq_len=max_enc,
            block_table_tensor=torch.tensor(table, dtype=torch.int32, device="mps"),
            slot_mapping=torch.empty(0, dtype=torch.int64, device="mps"),
            causal=False,
        )
        dec_meta = builder.build(0, dec_common, False)
        dec_out = torch.empty_like(decode_q, device="mps")
        impl.forward(
            None,
            decode_q.to("mps"),
            None,
            None,
            gpu_cache.transpose(1, 2),
            dec_meta,
            dec_out,
        )
        torch.testing.assert_close(
            dec_out.cpu().float(),
            ref_cross_attn(decode_q, [1] * num_reqs),
            atol=0.003,
            rtol=0.03,
        )
        torch.testing.assert_close(gpu_cache.cpu(), expected_cache, atol=0, rtol=0)


@pytest.mark.parametrize(
    "kwargs",
    [{"sliding_window": 32}, {"logits_soft_cap": 2.0}],
    ids=["sliding-window", "logits-soft-cap"],
)
def test_mps_cross_attention_rejects_unsupported_options(kwargs):
    from vllm.v1.attention.backend import AttentionType

    from vllm_metal.pytorch_backend.attention import MPSAttentionImpl

    with pytest.raises(NotImplementedError, match="cross-attention"):
        MPSAttentionImpl(
            6,
            64,
            64**-0.5,
            num_kv_heads=6,
            attn_type=AttentionType.ENCODER_DECODER,
            **kwargs,
        )


def test_mps_cross_attention_mixed_prefill_and_decode_batch():
    import numpy as np
    from vllm.model_executor.layers.attention.cross_attention import (
        create_cross_attention_backend,
    )
    from vllm.v1.attention.backend import AttentionType, CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import CrossAttentionSpec, get_kv_quant_mode

    from vllm_metal.pytorch_backend.attention import MPSAttentionBackend

    torch.manual_seed(29)
    dtype = torch.float16
    num_heads, num_kv_heads, head_size, block_size = 6, 6, 64, 16
    # Request 0 is an ongoing decode (6 computed decoder tokens, cached enc_len=25);
    # request 1 is a new prefill (0 computed decoder tokens, fresh enc_len=19).
    q_lens = [1, 4]
    enc_lens = [25, 19]
    decoder_seq_lens = [7, 4]
    table = [[1, 2], [3, 4]]
    num_blocks = 5

    backend = create_cross_attention_backend(MPSAttentionBackend)
    kv_cache_spec = CrossAttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=dtype,
        kv_quant_mode=get_kv_quant_mode("auto"),
    )
    builder = backend.get_builder_cls()(kv_cache_spec, [], None, torch.device("mps"))
    impl = backend.get_impl_cls()(
        num_heads,
        head_size,
        head_size**-0.5,
        num_kv_heads=num_kv_heads,
        attn_type=AttentionType.ENCODER_DECODER,
    )

    cu = [0, 1, 5]
    common = CommonAttentionMetadata(
        query_start_loc=torch.tensor(cu, dtype=torch.int32, device="mps"),
        query_start_loc_cpu=torch.tensor(cu, dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=sum(q_lens),
        max_query_len=max(q_lens),
        seq_lens=torch.tensor(decoder_seq_lens, dtype=torch.int32, device="mps"),
        seq_lens_cpu_upper_bound=torch.tensor(decoder_seq_lens, dtype=torch.int32),
        max_seq_len=max(decoder_seq_lens),
        block_table_tensor=torch.tensor(table, dtype=torch.int32, device="mps"),
        slot_mapping=torch.empty(0, dtype=torch.int64, device="mps"),
        encoder_seq_lens=torch.tensor(enc_lens, dtype=torch.int32, device="mps"),
        encoder_seq_lens_cpu=np.array(enc_lens, dtype=np.int32),
        causal=True,
    )
    metadata = builder.build(0, common, False)
    assert metadata.slot_mapping.numel() == enc_lens[1]
    assert metadata.seq_lens_cpu is not None
    assert metadata.seq_lens_cpu.tolist() == enc_lens

    # Run two layers sharing the same step metadata to also exercise cached write indices.
    cached_indices = None
    for _layer_idx in range(2):
        cache = (
            torch.randn(
                num_blocks, block_size, num_kv_heads, 2 * head_size, dtype=dtype
            )
            * 0.25
        )
        expected_cache = cache.clone()
        k_new = torch.randn(enc_lens[1], num_kv_heads, head_size, dtype=dtype) * 0.25
        v_new = torch.randn(enc_lens[1], num_kv_heads, head_size, dtype=dtype) * 0.25
        for p in range(enc_lens[1]):
            blk = table[1][p // block_size]
            pos = p % block_size
            expected_cache[blk, pos, :, :head_size] = k_new[p]
            expected_cache[blk, pos, :, head_size:] = v_new[p]

        q = torch.randn(sum(q_lens), num_heads, head_size, dtype=dtype) * 0.25
        gpu_cache = cache.to("mps")
        out = torch.empty(sum(q_lens), num_heads, head_size, dtype=dtype, device="mps")
        impl.forward(
            None,
            q.to("mps"),
            k_new.to("mps"),
            v_new.to("mps"),
            gpu_cache.transpose(1, 2),
            metadata,
            out,
        )

        if cached_indices is None:
            cached_indices = metadata._cross_write_indices
            assert cached_indices is not None
        else:
            assert metadata._cross_write_indices is cached_indices

        refs = []
        off = 0
        for blocks, q_len, enc_len in zip(table, q_lens, enc_lens, strict=True):
            history = expected_cache[blocks].flatten(0, 1)[:enc_len]
            q_r = q[off : off + q_len].transpose(0, 1).float()
            k_r = history[..., :head_size].transpose(0, 1).float()
            v_r = history[..., head_size:].transpose(0, 1).float()
            scores = (q_r @ k_r.transpose(-1, -2)) * head_size**-0.5
            refs.append((scores.softmax(-1) @ v_r).transpose(0, 1))
            off += q_len
        torch.testing.assert_close(
            out.cpu().float(), torch.cat(refs, dim=0), atol=0.003, rtol=0.03
        )
        torch.testing.assert_close(gpu_cache.cpu(), expected_cache, atol=0, rtol=0)


def test_mps_metadata_builder_handles_tensor_causal():
    from vllm.v1.attention.backend import CommonAttentionMetadata

    from vllm_metal.pytorch_backend.attention import MPSAttentionMetadataBuilder

    cu = [0, 2, 4]
    common = CommonAttentionMetadata(
        query_start_loc=torch.tensor(cu, dtype=torch.int32, device="mps"),
        query_start_loc_cpu=torch.tensor(cu, dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=4,
        max_query_len=2,
        seq_lens=torch.tensor([2, 2], dtype=torch.int32, device="mps"),
        seq_lens_cpu_upper_bound=torch.tensor([2, 2], dtype=torch.int32),
        max_seq_len=2,
        block_table_tensor=torch.tensor([[1], [2]], dtype=torch.int32, device="mps"),
        slot_mapping=torch.tensor([16, 17, 32, 33], dtype=torch.int64, device="mps"),
        causal=torch.tensor([True, False]),
    )
    builder = MPSAttentionMetadataBuilder(None, [], None, torch.device("mps"))
    metadata = builder.build(0, common)
    assert metadata.seq_lens_cpu is None
