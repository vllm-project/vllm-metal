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
        (80, 16, None, None),
        (96, 16, 33, 2.0),
        (112, 16, None, 2.0),
        (128, 32, None, 0.0),
        (192, 16, 33, None),
        (256, 16, 33, None),
        (512, 8, None, 2.0),
    ],
)
@pytest.mark.parametrize(
    "force_tiled,counts,starts,prefilling",
    [
        (False, [39, 1], [17, 700], [True, False]),
        (False, [33, 7, 65], [0, 1024, 0], [True, True, True]),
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
        seq_lens_cpu_upper_bound=torch.tensor(
            [s + c for s, c in zip(starts, counts, strict=True)], dtype=torch.int32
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


def test_mps_cross_attention_through_upstream_builder():
    """Upstream's CrossAttentionBuilder drives the MPS backend for two steps.

    Step 1 mixes a cached decode with a new 4-token prompt whose queries must
    all see every encoder key, and writes only the new encoder K/V. Step 2 is
    decode-only: Whisper passes no K/V and the cache stays untouched.
    """
    from itertools import accumulate

    import numpy as np
    from vllm.model_executor.layers.attention.cross_attention import (
        create_cross_attention_backend,
    )
    from vllm.v1.attention.backend import AttentionType, CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    from vllm_metal.pytorch_backend.attention import MPSAttentionBackend

    torch.manual_seed(29)
    dtype = torch.float16
    num_heads, head_size, block_size = 6, 64, 16
    # Request 0 decodes against a cached 25-frame encoder; request 1 is new.
    enc_lens = [25, 19]
    table = [[1, 2], [3, 4]]

    backend = create_cross_attention_backend(MPSAttentionBackend)
    kv_cache_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_heads,
        head_size=head_size,
        dtype=dtype,
        kv_quant_mode=get_kv_quant_mode("auto"),
    )
    builder = backend.get_builder_cls()(kv_cache_spec, [], None, torch.device("mps"))
    impl = backend.get_impl_cls()(
        num_heads,
        head_size,
        head_size**-0.5,
        attn_type=AttentionType.ENCODER_DECODER,
    )

    cache = torch.randn(5, block_size, num_heads, 2 * head_size, dtype=dtype) * 0.25
    gpu_cache = cache.to("mps")
    k_new = torch.randn(enc_lens[1], num_heads, head_size, dtype=dtype) * 0.25
    v_new = torch.randn(enc_lens[1], num_heads, head_size, dtype=dtype) * 0.25
    for p in range(enc_lens[1]):
        blk, pos = table[1][p // block_size], p % block_size
        cache[blk, pos, :, :head_size] = k_new[p]
        cache[blk, pos, :, head_size:] = v_new[p]

    def step(q_lens, decoder_seq_lens, k, v):
        cu = [0, *accumulate(q_lens)]
        common = CommonAttentionMetadata(
            query_start_loc=torch.tensor(cu, dtype=torch.int32, device="mps"),
            query_start_loc_cpu=torch.tensor(cu, dtype=torch.int32),
            num_reqs=len(q_lens),
            num_actual_tokens=cu[-1],
            max_query_len=max(q_lens),
            seq_lens=torch.tensor(decoder_seq_lens, dtype=torch.int32, device="mps"),
            seq_lens_cpu_upper_bound=torch.tensor(decoder_seq_lens, dtype=torch.int32),
            max_seq_len=max(decoder_seq_lens),
            block_table_tensor=torch.tensor(table, dtype=torch.int32, device="mps"),
            slot_mapping=torch.empty(0, dtype=torch.int64, device="mps"),
            encoder_seq_lens=torch.tensor(enc_lens, dtype=torch.int32, device="mps"),
            encoder_seq_lens_cpu=np.array(enc_lens, dtype=np.int32),
        )
        metadata = builder.build(0, common, False)
        q = torch.randn(cu[-1], num_heads, head_size, dtype=dtype) * 0.25
        out = torch.empty(cu[-1], num_heads, head_size, dtype=dtype, device="mps")
        impl.forward(None, q.to("mps"), k, v, gpu_cache.transpose(1, 2), metadata, out)

        refs = []
        for blocks, enc_len, start, end in zip(
            table, enc_lens, cu[:-1], cu[1:], strict=True
        ):
            history = cache[blocks].flatten(0, 1)[:enc_len].transpose(0, 1).float()
            k_ref, v_ref = history[..., :head_size], history[..., head_size:]
            q_ref = q[start:end].transpose(0, 1).float()
            probs = (q_ref @ k_ref.transpose(-1, -2) * head_size**-0.5).softmax(-1)
            refs.append((probs @ v_ref).transpose(0, 1))
        torch.testing.assert_close(
            out.cpu().float(), torch.cat(refs), atol=0.003, rtol=0.03
        )
        torch.testing.assert_close(gpu_cache.cpu(), cache, atol=0, rtol=0)

    step([1, 4], [7, 4], k_new.to("mps"), v_new.to("mps"))
    step([1, 1], [8, 5], None, None)


def test_mps_block_pooling_attention_through_upstream_builder():
    """Upstream's WhisperCausalAttentionWithBlockPoolingBuilder drives MPS.

    A 4x-pooled causal encoder negotiates block_size=8 (32 physical states per
    block), skips PAD slots (-1), and matches FP32 causal sliding-window
    attention across mixed prefill/decode and uniform 1-token (4-frame) decode.
    """
    from itertools import accumulate
    from types import SimpleNamespace

    from vllm.model_executor.models import whisper_causal
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    from vllm_metal.pytorch_backend.attention import MPSAttentionBackend
    from vllm_metal.pytorch_backend.bindings import install

    install()
    torch.manual_seed(37)
    dtype = torch.bfloat16
    pool, block_size, window = 4, 8, 20
    phys_block = block_size * pool
    num_heads, head_size = 8, 64
    table = [[1, 2], [3, 4]]

    backend = whisper_causal.create_whisper_attention_backend_with_block_pooling(
        MPSAttentionBackend, pool
    )
    assert backend.get_supported_kernel_block_sizes() == [2, 4, 8]
    assert not backend.supports_block_size(16)
    assert backend.supports_block_size(8)

    vllm_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16)
    )
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_heads,
        head_size=head_size,
        dtype=dtype,
        kv_quant_mode=get_kv_quant_mode("auto"),
    )
    builder = backend.get_builder_cls()(spec, [], vllm_cfg, torch.device("mps"))
    impl = backend.get_impl_cls()(
        num_heads, head_size, head_size**-0.5, sliding_window=window
    )
    layer = SimpleNamespace(kv_sharing_target_layer_name=None)

    cache = torch.randn(5, phys_block, num_heads, 2 * head_size, dtype=dtype) * 0.25
    gpu_cache = cache.to("mps")

    def step(starts, counts, prefilling, pad_tokens=0):
        cu = [0, *accumulate(counts)]
        seq_lens = [s + c for s, c in zip(starts, counts, strict=True)]
        slots = [
            blocks[p // block_size] * block_size + p % block_size
            for blocks, s, c in zip(table, starts, counts, strict=True)
            for p in range(s, s + c)
        ] + [-1] * pad_tokens
        common = CommonAttentionMetadata(
            query_start_loc=torch.tensor(cu, dtype=torch.int32, device="mps"),
            query_start_loc_cpu=torch.tensor(cu, dtype=torch.int32),
            num_reqs=len(counts),
            num_actual_tokens=cu[-1],
            max_query_len=max(counts),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device="mps"),
            seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
            max_seq_len=max(seq_lens),
            block_table_tensor=torch.tensor(table, dtype=torch.int32, device="mps"),
            slot_mapping=torch.tensor(slots, dtype=torch.int64, device="mps"),
            is_prefilling=torch.tensor(prefilling),
        )
        metadata = builder.build(0, common, False)
        assert metadata.window_seqlen_q == (
            max(counts) * pool if not any(prefilling) else 1
        )
        live_frames = cu[-1] * pool
        total_frames = (cu[-1] + pad_tokens) * pool
        q = torch.randn(live_frames, num_heads, head_size, dtype=dtype) * 0.25
        k = torch.randn(total_frames, num_heads, head_size, dtype=dtype) * 0.25
        v = torch.randn(total_frames, num_heads, head_size, dtype=dtype) * 0.25
        out = torch.empty_like(q, device="mps")
        impl.forward(
            layer,
            q.to("mps"),
            k.to("mps"),
            v.to("mps"),
            gpu_cache.transpose(1, 2),
            metadata,
            out,
        )

        refs = []
        offset = 0
        for blocks, s, c in zip(table, starts, counts, strict=True):
            f_start, f_count = s * pool, c * pool
            for j in range(f_count):
                p = f_start + j
                blk, pos = blocks[p // phys_block], p % phys_block
                cache[blk, pos, :, :head_size] = k[offset + j]
                cache[blk, pos, :, head_size:] = v[offset + j]
            f_end = f_start + f_count
            history = cache[blocks].flatten(0, 1)[:f_end]
            q_pos = torch.arange(f_start, f_end)[:, None]
            k_pos = torch.arange(f_end)[None, :]
            mask = (k_pos <= q_pos) & (k_pos >= q_pos + 1 - window)
            q_ref = q[offset : offset + f_count].transpose(0, 1).float()
            k_ref = history[..., :head_size].transpose(0, 1).float()
            v_ref = history[..., head_size:].transpose(0, 1).float()
            scores = (q_ref @ k_ref.transpose(-1, -2)) * head_size**-0.5
            probs = scores.masked_fill(~mask, -torch.inf).softmax(-1)
            refs.append((probs @ v_ref).transpose(0, 1))
            offset += f_count

        torch.testing.assert_close(
            out.cpu().float(), torch.cat(refs), atol=0.003, rtol=0.03
        )
        torch.testing.assert_close(gpu_cache.cpu(), cache, atol=0, rtol=0)

    step([5, 0], [1, 4], [False, True])
    step([6, 4], [1, 1], [False, False], pad_tokens=1)
