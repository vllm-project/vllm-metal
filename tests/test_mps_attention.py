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


def _make_cu_seqlens(lens: list[int], device: str = "mps") -> torch.Tensor:
    cu = [0]
    for length in lens:
        cu.append(cu[-1] + length)
    return torch.tensor(cu, dtype=torch.int32, device=device)


@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16, torch.float16, torch.float32],
    ids=["bf16", "fp16", "fp32"],
)
@pytest.mark.parametrize(
    "lens",
    [
        None,
        [91],
        [91] * 4,
        [104, 91] * 8,
        [104, 104, 104, 78],
        [104, 52, 104, 17, 52],
        [104, 0, 91, 0, 104, 91],
        [0, 0],
    ],
    ids=[
        "none",
        "single",
        "uniform",
        "alternating",
        "contig_prefix",
        "irregular",
        "zero_segments",
        "all_zero",
    ],
)
def test_mps_torch_sdpa_wrapper_parity(dtype, lens):
    """Dispatched MPS SDPA matches upstream exactly across window layouts."""
    from vllm.v1.attention.ops import vit_attn_wrappers

    from vllm_metal.pytorch_backend.bindings import install

    install()
    torch.manual_seed(0)
    num_heads, head_dim = 14, 64
    seq_len = 91 if lens is None else sum(lens)
    # Match Qwen3OmniMoeAudioAttention's strided Q/K/V views from packed QKV.
    qkv = torch.randn(seq_len, 3 * num_heads * head_dim, dtype=dtype, device="mps")
    q, k, v = (x.view(1, seq_len, num_heads, head_dim) for x in qkv.chunk(3, dim=-1))
    cu_seqlens = None if lens is None else _make_cu_seqlens(lens)
    scale = head_dim**-0.5

    expected = vit_attn_wrappers.torch_sdpa_wrapper(
        q, k, v, scale=scale, cu_seqlens=cu_seqlens
    )
    actual = vit_attn_wrappers.vit_torch_sdpa_wrapper(
        q, k, v, scale=scale, cu_seqlens=cu_seqlens
    )
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("lens", [[32, 32], [32, 19, 32, 19]], ids=["uniform", "mixed"])
def test_mps_torch_sdpa_wrapper_batch_and_gqa_parity(lens):
    """Batched windows preserve bsz > 1, custom scale, and enable_gqa parity."""
    from vllm.v1.attention.ops import vit_attn_wrappers

    from vllm_metal.pytorch_backend.bindings import install

    install()
    torch.manual_seed(3)
    bsz, seq_len, num_q_heads, num_kv_heads, head_dim = 2, sum(lens), 8, 2, 64
    q = torch.randn(
        bsz, seq_len, num_q_heads, head_dim, dtype=torch.bfloat16, device="mps"
    )
    k = torch.randn(
        bsz, seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device="mps"
    )
    v = torch.randn(
        bsz, seq_len, num_kv_heads, head_dim, dtype=torch.bfloat16, device="mps"
    )
    cu_seqlens = _make_cu_seqlens(lens)
    scale = 0.1

    expected = vit_attn_wrappers.torch_sdpa_wrapper(
        q, k, v, scale=scale, cu_seqlens=cu_seqlens, enable_gqa=True
    )
    actual = vit_attn_wrappers.vit_torch_sdpa_wrapper(
        q, k, v, scale=scale, cu_seqlens=cu_seqlens, enable_gqa=True
    )
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_mps_torch_sdpa_wrapper_cu_seqlens_cache(monkeypatch):
    """Plan cache reuses per pass, works in inference_mode, invalidates, and frees."""
    import gc
    import weakref

    from vllm.v1.attention.ops import vit_attn_wrappers

    from vllm_metal.pytorch_backend import attention
    from vllm_metal.pytorch_backend.bindings import install

    install()
    monkeypatch.setattr(attention, "_CU_SEQLENS_CACHE", None)
    build_calls = 0
    real_build = attention._build_window_plan

    def spy_build(cu_seqlens, device):
        nonlocal build_calls
        build_calls += 1
        return real_build(cu_seqlens, device)

    monkeypatch.setattr(attention, "_build_window_plan", spy_build)
    torch.manual_seed(7)
    num_heads, head_dim = 4, 64
    q = torch.randn(1, 208, num_heads, head_dim, dtype=torch.bfloat16, device="mps")
    k = torch.randn(1, 208, num_heads, head_dim, dtype=torch.bfloat16, device="mps")
    v = torch.randn(1, 208, num_heads, head_dim, dtype=torch.bfloat16, device="mps")
    cu_seqlens = _make_cu_seqlens([104, 104])
    cu_ref = weakref.ref(cu_seqlens)

    for _ in range(3):
        vit_attn_wrappers.vit_torch_sdpa_wrapper(q, k, v, cu_seqlens=cu_seqlens)
    assert build_calls == 1

    # In-place mutation bumps _version and must rebuild the cached plan.
    cu_seqlens[1] = 52
    actual = vit_attn_wrappers.vit_torch_sdpa_wrapper(q, k, v, cu_seqlens=cu_seqlens)
    expected = vit_attn_wrappers.torch_sdpa_wrapper(q, k, v, cu_seqlens=cu_seqlens)
    assert build_calls == 2
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Inference tensors do not track _version; cache must still hit without error.
    with torch.inference_mode():
        cu_inf = _make_cu_seqlens([104, 52, 52])
        cu_inf_ref = weakref.ref(cu_inf)
        for _ in range(2):
            actual_inf = vit_attn_wrappers.vit_torch_sdpa_wrapper(
                q, k, v, cu_seqlens=cu_inf
            )
        expected_inf = vit_attn_wrappers.torch_sdpa_wrapper(q, k, v, cu_seqlens=cu_inf)
    assert build_calls == 3
    torch.testing.assert_close(actual_inf, expected_inf, atol=0, rtol=0)

    # A freshly allocated cu_seqlens invalidates the prior entry.
    cu_new = _make_cu_seqlens([104, 104])
    vit_attn_wrappers.vit_torch_sdpa_wrapper(q, k, v, cu_seqlens=cu_new)
    assert build_calls == 4

    del cu_seqlens, cu_inf, cu_new
    gc.collect()
    assert cu_ref() is None
    assert cu_inf_ref() is None
    assert attention._CU_SEQLENS_CACHE is None
