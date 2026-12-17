# SPDX-License-Identifier: Apache-2.0
"""TurboQuant kernels must honor each cache view's own token stride.

The compressed-KV kernels used to reconstruct the token stride as
``num_kv_heads * head_stride`` (and the auxiliary caches shared the key
scale cache's strides).  That is exact only for layouts where a token's
rows are tightly packed; a cache view whose token row is padded makes the
encode kernel write the wrong rows and the decode kernel read the wrong
ones.  These tests place identical logical data in a dense cache (the
control) and in caches padded after each token row, and require the
padded views to produce the dense result.
"""

import mlx.core as mx
import numpy as np

from vllm_metal.attention.caches.turboquant import get_v_centroids
from vllm_metal.metal import get_ops

ops = get_ops()

HEAD_DIM = 64
BLOCK_SIZE = 16
V_BITS = 3
NUM_KV_HEADS = 2
NUM_HEADS = 4
PAD = 64
CENTROIDS = get_v_centroids(V_BITS)
K_QUANT = "q8_0"


def _padded_view(src: mx.array, pad: int = PAD) -> mx.array:
    """Copy ``[pages, block, nkv, dim]`` into a view padded after each token."""
    pages, block, nkv, dim = (int(s) for s in src.shape)
    token_stride = nkv * dim + pad
    backing = mx.zeros((pages * block * token_stride,), dtype=src.dtype)
    flat = np.asarray(src).reshape(pages, block, nkv, dim)
    padded = np.zeros((pages, block, token_stride), dtype=flat.dtype)
    padded[:, :, : nkv * dim] = flat.reshape(pages, block, nkv * dim)
    backing[:] = mx.array(padded.reshape(-1))
    view = ops.as_strided(
        backing,
        (pages, block, nkv, dim),
        (block * token_stride, token_stride, dim, 1),
        0,
    )
    mx.eval(view)
    return view


def _blank_padded_cache(shape: tuple[int, ...], dtype: mx.Dtype, pad: int = PAD):
    """A zero-filled row-padded destination view plus its flat backing."""
    pages, block, nkv, dim = shape
    token_stride = nkv * dim + pad
    backing = mx.zeros((pages * block * token_stride,), dtype=dtype)
    view = ops.as_strided(
        backing, shape, (block * token_stride, token_stride, dim, 1), 0
    )
    return view, backing


def _logical_content(backing: mx.array, shape: tuple[int, ...], pad: int = PAD) -> np.ndarray:
    """Dense ``[pages, block, nkv, dim]`` content of a row-padded backing."""
    pages, block, nkv, dim = shape
    token_stride = nkv * dim + pad
    flat = np.asarray(backing).reshape(pages, block, token_stride)
    return flat[:, :, : nkv * dim].reshape(pages, block, nkv, dim)


def _dense_caches(dtype: mx.Dtype):
    """Zero-filled dense TurboQuant caches of one block."""
    k_cache = mx.zeros((1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM), dtype)
    v_cache = mx.zeros(
        (1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM * V_BITS // 8), mx.uint8
    )
    ks = mx.zeros((1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM // 32), mx.float16)
    vs = mx.zeros((1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM // 32), mx.float16)
    kz = mx.zeros((1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM // 32), mx.float16)
    return k_cache, v_cache, ks, vs, kz


def _decode(query: mx.array, cache: tuple, ctx: int = 2) -> mx.array:
    k_cache, v_cache, k_scale, v_scale, k_zero = cache
    return ops.turboquant_paged_attention_primitive(
        query,
        k_cache,
        v_cache,
        NUM_KV_HEADS,
        HEAD_DIM**-0.5,
        0.0,
        mx.array([[0]], mx.int32),
        mx.array([ctx], mx.int32),
        mx.array([0, 1], mx.int32),
        BLOCK_SIZE,
        ctx,
        -1,
        k_scale,
        v_scale,
        k_zero,
        CENTROIDS,
        K_QUANT,
        v_bits=V_BITS,
    )


def _encode_inputs():
    slots = mx.array([0, 1], mx.int64)
    keys = mx.ones((2, NUM_KV_HEADS, HEAD_DIM), dtype=mx.float16)
    vals = mx.array(
        np.stack(
            [np.full((NUM_KV_HEADS, HEAD_DIM), 1.0), np.full((NUM_KV_HEADS, HEAD_DIM), 3.0)]
        ).astype(np.float16)
    )
    return keys, vals, slots


def _encode_dense_reference():
    keys, vals, slots = _encode_inputs()
    k_cache, v_cache, ks, vs, kz = _dense_caches(mx.int8)
    dense = ops.tq_encode(
        keys, vals, k_cache, v_cache, ks, vs, kz,
        slots, CENTROIDS, V_BITS, 8, False,
    )
    mx.eval(*dense)
    return keys, vals, slots, dense


def test_turboquant_decode_reads_padded_token_stride() -> None:
    """Row-padded K/V caches must decode to the dense-cache result."""
    _, _, _, dense = _encode_dense_reference()
    query = mx.zeros((1, NUM_HEADS, HEAD_DIM), dtype=mx.float16)
    reference = np.asarray(_decode(query, dense), dtype=np.float32)

    padded = (_padded_view(dense[0]), _padded_view(dense[1])) + tuple(dense[2:])
    out = np.asarray(_decode(query, padded), dtype=np.float32)
    assert np.allclose(out, reference, atol=1e-3), (
        f"row-padded K/V caches diverge from the dense control: "
        f"first {out.reshape(-1)[0]:.4f} vs {reference.reshape(-1)[0]:.4f}"
    )


def test_turboquant_decode_reads_padded_scale_caches() -> None:
    """Row-padded key/value scale and key-zero caches must match the control."""
    _, _, _, dense = _encode_dense_reference()
    # Non-zero query so the key scale and zero point reach the scores.
    query = mx.ones((1, NUM_HEADS, HEAD_DIM), dtype=mx.float16)
    reference = np.asarray(_decode(query, dense), dtype=np.float32)

    for idx, name in ((2, "key_scale"), (3, "value_scale"), (4, "key_zero")):
        padded = list(dense)
        padded[idx] = _padded_view(dense[idx])
        out = np.asarray(_decode(query, tuple(padded)), dtype=np.float32)
        assert np.allclose(out, reference, atol=1e-3), (
            f"row-padded {name} cache diverges from the dense control: "
            f"first {out.reshape(-1)[0]:.4f} vs {reference.reshape(-1)[0]:.4f}"
        )


def test_turboquant_encode_writes_padded_token_stride() -> None:
    """Encoding into row-padded caches must match the dense encoding."""
    keys, vals, slots, dense = _encode_dense_reference()

    k_shape = (1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM)
    v_shape = (1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM * V_BITS // 8)
    s_shape = (1, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM // 32)
    k_view, k_back = _blank_padded_cache(k_shape, mx.int8)
    v_view, v_back = _blank_padded_cache(v_shape, mx.uint8)
    ks_view, ks_back = _blank_padded_cache(s_shape, mx.float16)
    vs_view, vs_back = _blank_padded_cache(s_shape, mx.float16)
    z_view, z_back = _blank_padded_cache(s_shape, mx.float16)
    padded = ops.tq_encode(
        keys, vals, k_view, v_view, ks_view, vs_view, z_view,
        slots, CENTROIDS, V_BITS, 8, False,
    )
    mx.eval(*padded, k_back, v_back, ks_back, vs_back, z_back)

    logical = (
        _logical_content(k_back, k_shape),
        _logical_content(v_back, v_shape),
        _logical_content(ks_back, s_shape),
        _logical_content(vs_back, s_shape),
        _logical_content(z_back, s_shape),
    )
    for got, want, name in zip(logical, dense, ("K", "V", "k_scale", "v_scale", "k_zero")):
        assert np.array_equal(got, np.asarray(want)), (
            f"row-padded {name} cache content differs from the dense encoding"
        )
