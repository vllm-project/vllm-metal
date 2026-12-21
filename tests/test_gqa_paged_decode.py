# SPDX-License-Identifier: Apache-2.0
"""Numerical and cache-layout coverage for the private GQA kernels.

Tests force each specialization without GPU core detection. Production
selection and fallback are covered separately in test_gqa_decode_routing.py.
"""

from __future__ import annotations

import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest

from tests.gqa_test_utils import (
    GQA_PARTITION_SIZE,
    _assert_close,
    _dispatch_family,
    _grouped_paged_reference,
    _interleaved_table,
    _run_primitive,
)
from tools.attention_bench_utils import ref_paged_attn
from vllm_metal.metal import get_ops

# The native dispatcher owns the supported domain. Parametrize the positive
# matrices from that table, while routing tests keep independent boundary and
# rejection expectations. A missing table must fail rather than skip coverage.
GQA_CONFIG = get_ops()._gqa_decode_config_for_test()
GQA_GEOMETRIES = (
    (32, 8, 128, 16),
    (24, 8, 128, 16),
    (24, 4, 256, 16),
    (24, 4, 256, 32),
    (16, 2, 128, 16),
    (16, 2, 256, 16),
    (16, 2, 256, 32),
    (8, 4, 256, 16),
    (8, 2, 256, 16),
    (16, 8, 256, 16),
    (32, 16, 128, 16),
)
UNIVERSAL_GQA_GEOMETRIES = (
    (16, 4, 64, 8),
    (16, 4, 80, 16),
    (16, 4, 96, 16),
    (16, 4, 112, 16),
    (16, 4, 192, 16),
    (8, 2, 512, 16),
    (16, 16, 128, 16),
    (64, 1, 128, 16),
)
GQA_SIMD_GROUPS_PER_CORE = GQA_CONFIG["simd_groups_per_core"]
assert tuple(GQA_CONFIG["head_sizes"]) == (64, 80, 96, 112, 128, 192, 256, 512)
assert tuple(GQA_CONFIG["block_sizes"]) == (8, 16, 32)

NUM_QUERY_HEADS = 32
NUM_KV_HEADS = 8
HEAD_SIZE = 128
BLOCK_SIZE = 16


@pytest.fixture(scope="module", autouse=True)
def _enable_dispatch_diagnostics():
    ops = get_ops()
    previous = ops._set_paged_dispatch_diagnostics(True)
    try:
        yield
    finally:
        mx.synchronize()
        ops._set_paged_dispatch_diagnostics(previous)


@pytest.mark.parametrize("query_heads", [3, 12])
@pytest.mark.parametrize(
    "sliding_window,soft_cap", [(None, 0.0), (7, 0.0), (None, 2.0), (7, 2.0)]
)
def test_grouped_reference_matches_expanded_reference(
    query_heads, sliding_window, soft_cap
):
    """Cross-check grouping, causal rows, page gathering and feature masks."""
    mx.random.seed(39)
    query = mx.random.normal((4, query_heads, 16))
    # Cache axes are (pages, block_size, KV heads, head dimension).
    keys = mx.random.normal((12, 8, 3, 16))
    values = mx.random.normal((12, 8, 3, 16))
    kwargs = {
        "query": query,
        "key_cache": keys,
        "value_cache": values,
        "query_lens": [1, 3],
        "kv_lens": [19, 23],
        "block_tables": np.array([[7, 2, 9], [1, 8, 4]], dtype=np.int32),
        "scale": 16**-0.5,
        "sliding_window": sliding_window,
        "soft_cap": soft_cap,
    }
    grouped = _grouped_paged_reference(**kwargs)
    with mx.stream(mx.cpu):
        expanded = ref_paged_attn(**kwargs)
    mx.eval(grouped, expanded)
    np.testing.assert_allclose(
        np.array(grouped), np.array(expanded), atol=2e-6, rtol=2e-5
    )


def test_dispatch_diagnostics_are_disabled_in_a_fresh_process() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from vllm_metal.metal import get_ops; "
            "ops = get_ops(); "
            "assert ops._set_paged_dispatch_diagnostics(False) is False; "
            "assert ops.last_paged_dispatch() == ''; "
            "assert ops.last_gqa_partition_size() == 0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("force_gqa", [False, True])
def test_dispatch_diagnostics_require_opt_in(force_gqa) -> None:
    ops = get_ops()
    mx.synchronize()
    previous = ops._set_paged_dispatch_diagnostics(False)
    kwargs = {
        "kv_lens": [513],
        "dtype": mx.bfloat16,
        "interleaved": True,
        "seed": 715,
        "force_gqa": force_gqa,
    }
    try:
        unrecorded, reference = _run_primitive(**kwargs)
        assert ops.last_paged_dispatch() == ""
        assert ops.last_gqa_partition_size() == 0
        assert ops._set_paged_dispatch_diagnostics(True) is False
        recorded, _ = _run_primitive(**kwargs)
        if force_gqa:
            assert ops.last_paged_dispatch() == "gqa_decode"
            assert ops.last_gqa_partition_size() == GQA_PARTITION_SIZE
        else:
            assert ops.last_paged_dispatch() == "gqa_decode"
            assert ops.last_gqa_partition_size() == 128
        _assert_close(unrecorded, reference, mx.bfloat16)
        np.testing.assert_array_equal(
            np.array(unrecorded.astype(mx.float32)),
            np.array(recorded.astype(mx.float32)),
        )
        assert ops._set_paged_dispatch_diagnostics(False) is True
        assert ops.last_paged_dispatch() == ""
        assert ops.last_gqa_partition_size() == 0
        _run_primitive(**kwargs)
        assert ops.last_paged_dispatch() == ""
        assert ops.last_gqa_partition_size() == 0
    finally:
        mx.synchronize()
        ops._set_paged_dispatch_diagnostics(previous)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("length", [GQA_PARTITION_SIZE, 2 * GQA_PARTITION_SIZE + 17])
@pytest.mark.parametrize("q,kv,head,block", GQA_GEOMETRIES)
def test_gqa_kernel_numerics_without_core_detection(dtype, length, q, kv, head, block):
    """CI executes every specialization, including single and partial partitions."""
    out, ref = _run_primitive(
        [length],
        dtype,
        interleaved=True,
        seed=42,
        num_query_heads=q,
        num_kv_heads=kv,
        head_size=head,
        block_size=block,
        force_gqa=True,
    )
    assert _dispatch_family() == "gqa_decode"
    assert get_ops().last_gqa_partition_size() == GQA_PARTITION_SIZE
    assert get_ops().last_gqa_num_partitions() == (
        1 if length == GQA_PARTITION_SIZE else 3
    )
    _assert_close(out, ref, dtype)


@pytest.mark.parametrize("partition_size", [64, 128, 512])
@pytest.mark.parametrize("sliding_window", [-1, 384])
def test_gqa_runtime_partition_sizes_match_reference(
    partition_size: int, sliding_window: int
) -> None:
    ops = get_ops()
    lengths = [193, 641]
    plan = ops.gqa_decode_length_plan(lengths)
    max_len = max(lengths)
    blocks = (max_len + 15) // 16
    mx.random.seed(51)
    q = mx.random.normal((2, 32, 128)).astype(mx.bfloat16)
    k = mx.random.normal((2 * blocks, 16, 8, 128)).astype(mx.bfloat16)
    v = mx.random.normal((2 * blocks, 16, 8, 128)).astype(mx.bfloat16)
    tables = mx.arange(2 * blocks, dtype=mx.int32).reshape(2, blocks)
    seq_lens = mx.array(lengths, dtype=mx.int32)
    out = ops._gqa_paged_attention_for_test(
        q,
        k,
        v,
        128**-0.5,
        tables,
        seq_lens,
        16,
        max_len,
        gqa_length_plan=plan,
        sliding_window=sliding_window,
        partition_size=partition_size,
    )
    ref = _grouped_paged_reference(
        query=q,
        key_cache=k,
        value_cache=v,
        query_lens=[1, 1],
        kv_lens=lengths,
        block_tables=np.array(tables),
        scale=128**-0.5,
        sliding_window=None if sliding_window < 0 else sliding_window,
    )
    mx.eval(out, ref)
    assert ops.last_gqa_partition_size() == partition_size
    vis = min(max_len, sliding_window) if sliding_window > 0 else max_len
    assert ops.last_gqa_num_partitions() == (vis + partition_size - 1) // partition_size
    _assert_close(out, ref, mx.bfloat16)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("n_tok", [1, 5, 6, 7, 13, 15])
@pytest.mark.parametrize("q,kv,head,block", GQA_GEOMETRIES)
def test_gqa_partial_page_tails(dtype, n_tok, q, kv, head, block):
    """Partition remainder pages, including n_tok % 4 != 0."""
    # One full partition plus a last page of n_tok tokens; the tail falls
    # through the 4-way groups into the per-token loop.
    extra = block if block > 16 else 0
    out, ref = _run_primitive(
        [GQA_PARTITION_SIZE + extra + n_tok],
        dtype,
        interleaved=True,
        seed=64 + n_tok,
        num_query_heads=q,
        num_kv_heads=kv,
        head_size=head,
        block_size=block,
        force_gqa=True,
    )
    assert _dispatch_family() == "gqa_decode"
    assert get_ops().last_gqa_partition_size() == GQA_PARTITION_SIZE
    _assert_close(out, ref, dtype)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "lengths,window",
    [
        pytest.param((2, 37), (1, 5), id="window-not-block-aligned"),
        pytest.param((1, 17), (4, 0), id="window-covers-context"),
        pytest.param((3, 9), (0, 7), id="window-inside-one-block"),
        pytest.param(((3, 41), (0, 33), (1, 1), (2, 0)), (1, 23), id="ragged-batch"),
    ],
)
@pytest.mark.parametrize("q,kv,head,block", GQA_GEOMETRIES)
def test_windowed_gqa_matches_full_softmax_reference(
    dtype, lengths, window, q, kv, head, block
):
    """Keys left of the window never contribute, wherever the window starts."""
    rows = lengths if isinstance(lengths[0], tuple) else (lengths,)
    out, ref = _run_primitive(
        [n * GQA_PARTITION_SIZE + extra for n, extra in rows],
        dtype,
        interleaved=True,
        seed=1272,
        num_query_heads=q,
        num_kv_heads=kv,
        head_size=head,
        block_size=block,
        sliding_window=window[0] * GQA_PARTITION_SIZE + window[1],
        force_gqa=True,
    )
    assert _dispatch_family() == "gqa_decode"
    assert get_ops().last_gqa_partition_size() == GQA_PARTITION_SIZE
    _assert_close(out, ref, dtype)


def test_private_gqa_entry_rejects_invalid_window():
    with pytest.raises(ValueError, match="sliding_window"):
        _run_primitive(
            [65],
            mx.float16,
            interleaved=False,
            seed=0,
            sliding_window=-2,
            force_gqa=True,
        )


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("q,kv,head,block", UNIVERSAL_GQA_GEOMETRIES)
def test_universal_gqa_geometries_softcap_and_zero_window(
    dtype, q, kv, head, block
) -> None:
    out, ref = _run_primitive(
        [195],
        dtype,
        interleaved=True,
        seed=901,
        num_query_heads=q,
        num_kv_heads=kv,
        head_size=head,
        block_size=block,
        softcap=2.0,
    )
    assert _dispatch_family() == "gqa_decode"
    _assert_close(out, ref, dtype)

    zero_out, _ = _run_primitive(
        [65],
        dtype,
        interleaved=False,
        seed=902,
        num_query_heads=q,
        num_kv_heads=kv,
        head_size=head,
        block_size=block,
        sliding_window=0,
    )
    assert _dispatch_family() == "gqa_decode"
    assert np.all(np.array(zero_out.astype(mx.float32)) == 0.0)


@pytest.mark.parametrize("cache", ["key", "value"])
@pytest.mark.parametrize(
    "query_dtype,cache_dtype",
    [(mx.float16, mx.bfloat16), (mx.bfloat16, mx.float16), (mx.float16, mx.float32)],
)
def test_private_gqa_entry_rejects_mismatched_cache_dtype(
    cache, query_dtype, cache_dtype
):
    query = mx.zeros((1, 32, 128), dtype=query_dtype)
    key = mx.zeros((2, 16, 8, 128), dtype=query_dtype)
    value = mx.zeros(key.shape, dtype=query_dtype)
    if cache == "key":
        key = key.astype(cache_dtype)
    else:
        value = value.astype(cache_dtype)
    # Rejection must happen before a lazy kernel can reinterpret either cache.
    with pytest.raises(ValueError, match="requires supported one-token decode rows"):
        get_ops()._gqa_paged_attention_for_test(
            query,
            key,
            value,
            128**-0.5,
            mx.array([[0, 1]], dtype=mx.int32),
            mx.array([17], dtype=mx.int32),
            16,
            17,
        )


def test_force_gqa_is_local_to_lazy_primitive():
    """Building another node must not change a pending node or production routing."""
    ops = get_ops()
    q = mx.ones((1, 32, 128), dtype=mx.float16)
    k = mx.ones((40, 16, 8, 128), dtype=mx.float16)
    v = mx.full(k.shape, 2, dtype=mx.float16)
    tables = mx.arange(40, dtype=mx.int32)[None]
    lengths = mx.array([513], dtype=mx.int32)
    outputs = [
        ops._gqa_paged_attention_for_test(q, k, v, 128**-0.5, tables, lengths, 16, 513),
        ops.paged_attention_primitive(
            q,
            k,
            v,
            8,
            128**-0.5,
            0.0,
            tables,
            lengths,
            mx.array([0, 1], dtype=mx.int32),
            16,
            513,
            -1,
            num_decode_requests=1,
            num_decode_tokens=1,
            max_decode_context_len=513,
        ),
    ]
    original = ops.detected_gpu_core_count()
    ops._override_detected_gpu_core_count_for_test(40)
    try:
        for part, out in zip([256, 128], outputs, strict=True):
            mx.eval(out)
            assert ops.last_gqa_partition_size() == part
            assert np.allclose(np.array(out), 2, atol=2e-3)
    finally:
        ops._override_detected_gpu_core_count_for_test(-1)
        assert ops.detected_gpu_core_count() == original


def test_forced_gqa_rejects_oversized_reducer():
    """A small cache can represent a long logical history without a huge allocation."""
    ops = get_ops()
    n = 1048577
    query = mx.ones((1, 16, 128), mx.float16)
    key = mx.ones((1, 16, 2, 128), mx.float16)
    value = mx.full(key.shape, 2, mx.float16)
    table = mx.zeros((1, (n + 15) // 16), mx.int32)
    lengths = mx.array([n], mx.int32)
    with pytest.raises(ValueError, match="threadgroup memory limit"):
        ops._gqa_paged_attention_for_test(
            query, key, value, 128**-0.5, table, lengths, 16, n
        )


def test_windowed_partitions_cover_only_the_window():
    """A window bounds the partition count, so the reducer fits any history."""
    ops = get_ops()
    n = 1048577
    query = mx.ones((1, 16, 128), mx.float16)
    key = mx.ones((1, 16, 2, 128), mx.float16)
    value = mx.full(key.shape, 2, mx.float16)
    table = mx.zeros((1, (n + 15) // 16), mx.int32)
    lengths = mx.array([n], mx.int32)
    # The same history overflows the P256 reducer without a window.
    out = ops._gqa_paged_attention_for_test(
        query, key, value, 128**-0.5, table, lengths, 16, n, sliding_window=1000
    )
    mx.eval(out)
    assert ops.last_gqa_partition_size() == 256
    np.testing.assert_allclose(np.array(out), 2, atol=2e-3)


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    "q_heads,kv_heads,head,block_size",
    GQA_GEOMETRIES
    + tuple(
        (q, kv, head, {16: 784, 32: 1056}[block])
        for q, kv, head, block in GQA_GEOMETRIES
    )
    + ((24, 4, 256, 800),),
)
def test_gqa_reads_upstream_views_after_writes_and_block_copy(
    dtype, q_heads, kv_heads, head, block_size
):
    """Exercise every shipped GQA specialization on shared K/V storage.

    A non-contiguous page table survives copy-on-write and a new decode write.
    No eval separates cache updates from attention: their graph dependencies
    must make both writes visible through the strided K/V aliases.
    """
    import torch
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        KVCacheTensor,
        ManagerConfig,
    )

    from vllm_metal.attention.block_tables import build_block_tables
    from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
    from vllm_metal.attention.caches.storage import KVCacheStorage

    n = 2 * max(block_size, GQA_PARTITION_SIZE) + 1
    pages = _interleaved_table((n + 1 + block_size - 1) // block_size)
    num_blocks = max(pages) + 2
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=kv_heads,
        head_size=head,
        dtype=torch.float16 if dtype == mx.float16 else torch.bfloat16,
    )
    page_bytes = spec.page_size_bytes
    storage = KVCacheStorage(
        KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_groups=[
                KVCacheGroup(
                    kv_cache_specs=dict.fromkeys(["attn"], spec),
                    manager_config=ManagerConfig(
                        FullAttentionManager, FullAttentionManager.Params()
                    ),
                    block_size=spec.block_size,
                )
            ],
            kv_cache_tensors=[
                KVCacheTensor(
                    size=num_blocks * page_bytes,
                    layers=["attn"],
                    layer_stride=num_blocks * page_bytes,
                    block_stride=page_bytes,
                )
            ],
            kv_cache_layout="LBNHC",
        )
    )
    cache = MetalPagedKVCache.from_upstream(storage, ["attn"])
    # K/V occupy different offsets of the same physical region, not dense arrays.
    key_desc, value_desc = (
        cache.key_caches.descriptors[0],
        cache.value_caches.descriptors[0],
    )
    assert key_desc[0] == value_desc[0]
    assert key_desc[2] == value_desc[2]
    assert key_desc[2][-2:] == (2 * head, 1)
    assert value_desc[3] - key_desc[3] == head

    mx.random.seed(719)
    keys = mx.random.normal((n + 1, kv_heads, head)).astype(dtype)
    values = mx.random.normal(keys.shape).astype(dtype)
    # These rows dominate softmax, so losing either the copied page or the
    # appended write cannot hide inside long-context numerical tolerances.
    keys[0], keys[n] = 4, 4
    values[0], values[n] = 1, 3
    slots = [pages[i // block_size] * block_size + i % block_size for i in range(n)]
    ops = get_ops()
    written = ops.reshape_and_cache(
        keys[:n],
        values[:n],
        cache.key_caches[0],
        cache.value_caches[0],
        mx.array(slots, dtype=mx.int64),
    )
    cache.replace_layer_cache(0, *written)
    for length in (n, n + 1):
        if length == n + 1:
            # Move a cached prefix page, then append into the partial final page.
            storage.copy_blocks([(pages[0], num_blocks - 1)])
            storage.zero_blocks([pages[0]])
            pages[0] = num_blocks - 1
            slot = pages[n // block_size] * block_size + n % block_size
            written = ops.reshape_and_cache(
                keys[n:],
                values[n:],
                cache.key_caches[0],
                cache.value_caches[0],
                mx.array([slot], dtype=mx.int64),
            )
            cache.replace_layer_cache(0, *written)
        query = mx.ones((1, q_heads, head), dtype=dtype)
        kernel_tables, kernel_block_size = build_block_tables([pages], block_size)
        if block_size in (800, 1056):
            assert kernel_block_size == 32
        # Production keeps dense K/V in scheduler-page views. Translated
        # block IDs must use the kernel-token stride without reshaping them.
        kernel_keys = cache.key_caches[0]
        kernel_values = cache.value_caches[0]
        out = ops._gqa_paged_attention_for_test(
            query,
            kernel_keys,
            kernel_values,
            head**-0.5,
            kernel_tables,
            mx.array([length], dtype=mx.int32),
            kernel_block_size,
            length,
        )
        mx.eval(out)
        assert _dispatch_family() == "gqa_decode"
        assert ops.last_gqa_partition_size() == GQA_PARTITION_SIZE
        # Independent logical history; never gather the cache under test.
        ref = _grouped_paged_reference(
            query=query,
            key_cache=keys[None],
            value_cache=values[None],
            query_lens=[1],
            kv_lens=[length],
            block_tables=np.array([[0]]),
            scale=head**-0.5,
        )
        _assert_close(out, ref, dtype)


@pytest.mark.parametrize("q,kv,head,block_size", GQA_GEOMETRIES)
@pytest.mark.parametrize("n", [131071, 131072, 131073, 196608, 262144, 262145])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.slow
def test_each_geometry_at_long_context(q, kv, head, block_size, n, dtype):
    """Opt-in long-context matrix; regular CI covers every specialization above."""
    out, ref = _run_primitive(
        [n],
        dtype,
        interleaved=True,
        seed=716,
        num_query_heads=q,
        num_kv_heads=kv,
        head_size=head,
        block_size=block_size,
        force_gqa=True,
    )
    assert _dispatch_family() == "gqa_decode"
    assert get_ops().last_gqa_partition_size() == GQA_PARTITION_SIZE
    _assert_close(out, ref, dtype)
