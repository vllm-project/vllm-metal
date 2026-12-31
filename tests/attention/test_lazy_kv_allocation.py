# SPDX-License-Identifier: Apache-2.0
"""Lazy KV backing must preserve vLLM's layout and initial state.

Uniform attention masks unwritten slots, even if they contain NaN.
Caches with ``needs_kv_cache_zeroing`` must read as zero at startup and
on wake, including when the allocator recycles dirty memory.

Deterministic, no model load.
"""

from __future__ import annotations

import ctypes
import errno
import mmap
from unittest.mock import patch

import mlx.core as mx
import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayout,
    KVCacheTensor,
    MambaSpec,
    ManagerConfig,
)
from vllm.v1.worker.utils import allocate_kv_cache

from vllm_metal.attention.caches import storage as storage_module
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.metal import get_ops

BLOCK_SIZE = 16


def _attention_config(num_blocks: int = 4, layer_names=("k0", "k1")) -> KVCacheConfig:
    """A uniform-precision (attention-only) config: zeroing is not required."""
    attention = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=2,
        head_size=32,
        dtype=torch.float16,
    )
    page = attention.page_size_bytes
    group = KVCacheGroup(
        kv_cache_specs=dict.fromkeys(list(layer_names), attention),
        manager_config=ManagerConfig(
            FullAttentionManager, FullAttentionManager.Params()
        ),
        block_size=attention.block_size,
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_groups=[group],
        kv_cache_tensors=[
            KVCacheTensor(
                size=len(layer_names) * num_blocks * page,
                layers=list(layer_names),
                layer_stride=num_blocks * page,
                block_stride=page,
            )
        ],
        kv_cache_layout="LBNHC",
    )


def _hybrid_config(num_blocks: int = 4) -> KVCacheConfig:
    """The Mamba-bearing config from test_shared_cache_storage: zeroing required."""
    attention = AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=32, dtype=torch.float16
    )
    state = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((2, 4), (1, 4, 32)),
        dtypes=(torch.float16, torch.float32),
        page_size_padded=attention.page_size_bytes,
    )
    page = attention.page_size_bytes
    groups = [
        KVCacheGroup(
            kv_cache_specs=dict.fromkeys(["a0", "a1"], attention),
            manager_config=ManagerConfig(
                FullAttentionManager, FullAttentionManager.Params()
            ),
            block_size=attention.block_size,
        ),
        KVCacheGroup(
            kv_cache_specs=dict.fromkeys(["s0", "s1"], state),
            manager_config=ManagerConfig(
                MambaManager, MambaManager.Params(enable_prefix_caching=True)
            ),
            block_size=state.block_size,
        ),
    ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_groups=groups,
        kv_cache_tensors=[
            KVCacheTensor(
                size=2 * num_blocks * page,
                layers=group.layer_names,
                layer_stride=num_blocks * page,
                block_stride=page,
            )
            for group in groups
        ],
        kv_cache_layout="LBNHC",
    )


def test_attention_only_config_is_allocated_uninitialized():
    """Uniform attention can use uninitialized storage."""
    config = _attention_config()
    assert not config.needs_kv_cache_zeroing
    storage = KVCacheStorage(config)
    assert (
        storage.nbytes
        == next(iter(storage.tensors.values())).untyped_storage().nbytes()
    )


def test_caches_skip_vllms_zero_filling_allocator(monkeypatch):
    """Both layouts must avoid the eager torch.zeros allocation."""
    allocators: list[object] = []
    original = storage_module.allocate_kv_cache

    def spy(config, *args, **kwargs):
        allocators.append(kwargs.get("allocate"))
        return original(config, *args, **kwargs)

    monkeypatch.setattr(storage_module, "allocate_kv_cache", spy)

    KVCacheStorage(_attention_config())
    assert len(allocators) == 1
    assert allocators[0] is not None

    KVCacheStorage(_hybrid_config())
    assert len(allocators) == 2
    assert allocators[1] is not None


def test_hybrid_leaves_full_pages_to_darwin_on_startup_and_wake(monkeypatch):
    """Both bindings should zero whole pages without eagerly faulting them in."""
    advised = []

    def accept(address, size, advice):
        assert advice == storage_module._MADV_ZERO
        advised.append((address, size))
        return 0

    def check_span(storage):
        # The buffer can move on wake. Check both ends against this binding.
        start = storage.tensors["s0"].untyped_storage().data_ptr()
        ((address, size),) = advised
        assert address % mmap.PAGESIZE == size % mmap.PAGESIZE == 0
        assert 0 <= address - start < mmap.PAGESIZE
        assert 0 <= start + storage.nbytes - (address + size) < mmap.PAGESIZE
        advised.clear()

    monkeypatch.setattr(storage_module, "_madvise", accept)
    KVCacheStorage(_attention_config(num_blocks=64))
    assert not advised

    storage = KVCacheStorage(_hybrid_config(num_blocks=64))
    check_span(storage)
    storage.release()
    storage.reallocate()
    check_span(storage)


@pytest.fixture
def native_advice_results(monkeypatch):
    """A zero buffer alone cannot distinguish MADV_ZERO from the eager fallback."""
    native = storage_module._madvise
    if native is None:
        pytest.skip("Darwin madvise is unavailable")
    results = []

    def observe(address, size, advice):
        assert advice == 11  # Darwin MADV_ZERO in <sys/mman.h>.
        rc = native(address, size, advice)
        results.append(rc)
        return rc

    monkeypatch.setattr(storage_module, "_madvise", observe)
    return results


def test_hybrid_zeroes_dirty_backing_on_wake(native_advice_results):
    storage = KVCacheStorage(_hybrid_config(num_blocks=64))
    assert native_advice_results == [0]
    storage._raw.fill_(7)

    storage.release()
    storage.reallocate()
    assert native_advice_results == [0, 0]
    assert not storage._raw.any()


@pytest.mark.parametrize("error", [None, OSError], ids=["missing_symbol", "load_error"])
def test_madvise_lookup_failure_is_nonfatal(error):
    with patch.object(storage_module, "ctypes") as ffi:
        ffi.CDLL.side_effect = error
        ffi.CDLL.return_value = object()  # Library without a madvise symbol.
        assert storage_module._load_madvise() is None


def _check_zero_recycled_bytes(size):
    # Start one byte into a page. Even a page-sized view has no whole page.
    raw = torch.full((size + 2 * mmap.PAGESIZE,), 7, dtype=torch.int8)
    start = (-raw.data_ptr()) % mmap.PAGESIZE + 1
    end = start + size
    storage_module._zero_kv_backing(raw[start:end])
    assert not raw[start:end].any()
    assert (raw[:start] == 7).all()
    assert (raw[end:] == 7).all()


@pytest.mark.parametrize(
    "size, expected", [(37, []), (mmap.PAGESIZE, []), (4 * mmap.PAGESIZE, [0])]
)
def test_native_zero_recycled_bytes_preserves_neighbours(
    native_advice_results, size, expected
):
    _check_zero_recycled_bytes(size)
    assert native_advice_results == expected


@pytest.mark.parametrize(
    "size, expected_warnings", [(37, 0), (mmap.PAGESIZE, 0), (4 * mmap.PAGESIZE, 1)]
)
@pytest.mark.parametrize(
    "advice", [None, lambda *_: -1], ids=["unavailable", "rejected"]
)
def test_eager_zero_fallback_preserves_neighbours(
    monkeypatch, advice, size, expected_warnings
):
    monkeypatch.setattr(storage_module, "_madvise", advice)
    with patch.object(storage_module.logger, "warning_once") as warning:
        _check_zero_recycled_bytes(size)
    assert warning.call_count == expected_warnings


def test_rejected_madvise_reports_native_errno(monkeypatch):
    if storage_module._madvise is None:
        pytest.skip("Darwin madvise is unavailable")
    # Force a real EINVAL to exercise errno capture across the ctypes boundary.
    monkeypatch.setattr(storage_module, "_MADV_ZERO", -1)
    previous = ctypes.set_errno(0)
    try:
        with patch.object(storage_module.logger, "warning_once") as warning:
            _check_zero_recycled_bytes(4 * mmap.PAGESIZE)
        message, *args = warning.call_args.args
        assert f"errno={errno.EINVAL}" in message % tuple(args)
    finally:
        ctypes.set_errno(previous)


def test_no_eager_fill_after_successful_advice(monkeypatch):
    """Leave advised bytes dirty so a redundant memset would be visible."""
    raw = torch.full((4 * mmap.PAGESIZE,), 7, dtype=torch.int8)
    monkeypatch.setattr(storage_module, "_madvise", lambda *_: 0)
    storage_module._zero_kv_backing(raw)
    assert raw[mmap.PAGESIZE] == 7


def test_uninitialized_backing_matches_upstream_layout():
    """Byte-for-byte the layout ``allocate_kv_cache`` would have produced."""
    config = _attention_config(num_blocks=6)
    storage = KVCacheStorage(config)
    reference = allocate_kv_cache(
        config,
        torch.device("cpu"),
        KVCacheLayout[config.kv_cache_layout],
    )
    assert set(storage.tensors) == set(reference)
    assert storage.nbytes == next(iter(reference.values())).untyped_storage().nbytes()
    base = min(tensor.storage_offset() for tensor in reference.values())
    for name, expected in reference.items():
        actual = storage.tensors[name]
        assert actual.shape == expected.shape
        assert actual.stride() == expected.stride()
        assert actual.dtype == expected.dtype
        # Same placement inside the shared backing, which is what makes a
        # block id address the same bytes on both allocations.
        assert actual.storage_offset() - base == expected.storage_offset() - base


def test_mamba_config_starts_with_zero_state():
    """State is read before it is written, so that path still gets zeros."""
    config = _hybrid_config(num_blocks=64)
    assert config.needs_kv_cache_zeroing
    storage = KVCacheStorage(config)
    assert not storage.tensors["s0"].any()
    assert not storage.tensors["s1"].any()


def _run_decode(ctx: int, tail_is_nan: bool) -> mx.array:
    """One paged-attention decode row with the block tail filled how we ask."""
    num_q_heads, num_kv_heads, head_size = 8, 2, 128
    blocks = (ctx + BLOCK_SIZE - 1) // BLOCK_SIZE
    mx.random.seed(0)
    key_cache = mx.random.normal(
        shape=(blocks, BLOCK_SIZE, num_kv_heads, head_size), dtype=mx.float32
    )
    value_cache = mx.random.normal(
        shape=(blocks, BLOCK_SIZE, num_kv_heads, head_size), dtype=mx.float32
    )
    query = mx.random.normal(shape=(1, num_q_heads, head_size), dtype=mx.float32)
    if tail_is_nan:
        # Slots [ctx, blocks * BLOCK_SIZE) are never written by the runtime.
        # MLX hands back a *new* array from reshape, so an in-place write to the
        # flattened view stays in that temporary and never reaches the buffers
        # the kernel reads: carry it back explicitly, then assert the premise so
        # this arm cannot silently stop testing anything.
        filled = []
        for cache in (key_cache, value_cache):
            flat = cache.reshape(blocks * BLOCK_SIZE, num_kv_heads, head_size)
            flat[ctx:] = float("nan")
            filled.append(flat.reshape(cache.shape))
        key_cache, value_cache = filled
    mx.eval(key_cache, value_cache, query)
    if tail_is_nan:
        for name, cache in (("key", key_cache), ("value", value_cache)):
            flat = cache.reshape(blocks * BLOCK_SIZE, num_kv_heads, head_size)
            assert bool(mx.all(mx.isnan(flat[ctx:]))), f"{name} NaN tail missing"
            assert bool(mx.all(mx.isfinite(flat[:ctx]))), f"{name} written rows changed"

    out = get_ops().paged_attention_primitive(
        query,
        key_cache,
        value_cache,
        num_kv_heads,
        head_size**-0.5,
        0.0,
        mx.array([list(range(blocks))], dtype=mx.int32),
        mx.array([ctx], dtype=mx.int32),
        mx.array([0, 1], dtype=mx.int32),
        BLOCK_SIZE,
        ctx,
        -1,
    )
    mx.eval(out)
    return out.reshape(num_q_heads, head_size)


@pytest.mark.parametrize("ctx", [20, 33, 17])
def test_unwritten_slots_never_reach_the_output(ctx: int):
    """A NaN-filled block tail must not change a decode result.

    ``ctx`` is deliberately never a multiple of ``BLOCK_SIZE``, so the last
    block is only partially written — the case the pool-level zero fill used to
    cover.
    """
    zeroed = _run_decode(ctx, tail_is_nan=False)
    nan_filled = _run_decode(ctx, tail_is_nan=True)
    assert bool(mx.all(mx.isfinite(nan_filled)))
    assert bool(mx.array_equal(zeroed, nan_filled))
