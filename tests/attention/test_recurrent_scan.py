# SPDX-License-Identifier: Apache-2.0
"""GDN's recurrent scan on paged state, against mlx_lm one request at a time."""

from __future__ import annotations

from itertools import pairwise

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.gated_delta import gated_delta_ops

from tests.stub_runner import make_state_cache
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.impls.recurrent_scan import recurrent_scan
from vllm_metal.metal import get_ops

_NUM_SLOTS = 4
_PAGE_OFFSET, _PAGE_GAP = 5, 8
_PACKED_ROWS = (2, 6, 128, 24)
_TOLERANCE = {mx.float32: 1e-4, mx.float16: 2e-3, mx.bfloat16: 2e-2}


def _make_cache(
    layout: tuple[int, int, int, int], state_dtype: mx.Dtype
) -> tuple[PagedStateCache, mx.array]:
    """Return a cache on padded pages, as vLLM carves them, and its allocation."""
    _, value_heads, key_dim, value_dim = layout
    cache = make_state_cache(
        num_layers=1,
        max_seqs=_NUM_SLOTS,
        conv_kernel_dim=2,
        conv_dim=1,
        num_v_heads=value_heads,
        value_head_dim=value_dim,
        key_head_dim=key_dim,
        recurrent_dtype=state_dtype,
    )
    row = value_heads * value_dim * key_dim
    page = row + _PAGE_GAP
    backing = (mx.random.normal((_NUM_SLOTS * page,)) * 0.1).astype(state_dtype)
    cache.recurrent_states[0] = get_ops().as_strided(
        backing,
        (_NUM_SLOTS, value_heads, value_dim, key_dim),
        (page, row // value_heads, key_dim, 1),
        _PAGE_OFFSET,
    )
    return cache, backing


def _make_inputs(
    layout: tuple[int, int, int, int], num_tokens: int, dtype: mx.Dtype
) -> dict[str, mx.array]:
    key_heads, value_heads, key_dim, value_dim = layout
    keys = (num_tokens, key_heads, key_dim)
    return {
        "q": (mx.random.normal(keys) / key_dim**0.5).astype(dtype),
        "k": (mx.random.normal(keys) / key_dim**0.5).astype(dtype),
        "v": mx.random.normal((num_tokens, value_heads, value_dim)).astype(dtype),
        "g": mx.random.uniform(0.5, 1.0, (num_tokens, value_heads)),
        "beta": mx.random.uniform(0.0, 1.0, (num_tokens, value_heads)),
    }


def _to_numpy(array: mx.array) -> np.ndarray:
    return np.array(array.astype(mx.float32))


@pytest.mark.parametrize(
    ("layout", "dtype", "state_dtype", "verify"),
    [
        ((1, 2, 128, 7), mx.float32, mx.float32, False),
        ((2, 2, 256, 8), mx.float32, mx.float32, False),
        (_PACKED_ROWS, mx.float32, mx.float32, False),
        (_PACKED_ROWS, mx.float32, mx.float32, True),
        (_PACKED_ROWS, mx.float16, mx.float32, False),
        (_PACKED_ROWS, mx.float16, mx.float16, False),
        (_PACKED_ROWS, mx.bfloat16, mx.float32, False),
        (_PACKED_ROWS, mx.bfloat16, mx.bfloat16, False),
    ],
    ids=[
        "odd-rows",
        "wide-keys",
        "packed-rows",
        "verify",
        "fp16",
        "fp16-state",
        "bf16",
        "bf16-state",
    ],
)
def test_steps_match_mlx_lm_and_touch_only_their_slots(
    layout: tuple[int, int, int, int],
    dtype: mx.Dtype,
    state_dtype: mx.Dtype,
    verify: bool,
) -> None:
    mx.random.seed(0)
    cache, backing = _make_cache(layout, state_dtype)
    before = _to_numpy(backing)
    states = {slot: cache.recurrent_states[0][slot : slot + 1] for slot in (3, 0, 2)}
    in_place = not verify
    steps = [
        ([0, 1, 6, 8], [3, 0, 2], in_place),  # one-token request next to two prompts
        ([0, 3, 5], [0, 3], in_place),
        ([0, 1, 2], [2, 3], True),  # decode only
    ]
    inputs = [_make_inputs(layout, cu_seqlens[-1], dtype) for cu_seqlens, *_ in steps]
    expected = []
    for step, (cu_seqlens, slots, _) in zip(inputs, steps, strict=True):
        for slot, (start, end) in zip(slots, pairwise(cu_seqlens), strict=True):
            y, state = gated_delta_ops(
                *(x[None, start:end].astype(mx.float32) for x in step.values()),
                states[slot].astype(mx.float32),
            )
            expected.append(y[0])
            states[slot] = state.astype(state_dtype)
    mx.eval(expected, states)

    # Every step reads the state of the one before it, and nothing is evaluated
    # in between.
    outputs = [
        recurrent_scan(
            cache, 0, slots, cu_seqlens, **step, read_back=True, in_place=in_place
        )
        for step, (cu_seqlens, slots, in_place) in zip(inputs, steps, strict=True)
    ]
    mx.eval(outputs, cache.recurrent_states[0])

    assert not cache.has_pending_recurrent_state(0)
    np.testing.assert_allclose(
        _to_numpy(mx.concatenate(outputs)),
        _to_numpy(mx.concatenate(expected)),
        rtol=_TOLERANCE[dtype],
        atol=_TOLERANCE[dtype],
    )
    for slot, state in states.items():
        np.testing.assert_allclose(
            _to_numpy(cache.recurrent_states[0][slot]),
            _to_numpy(state[0]),
            rtol=_TOLERANCE[state_dtype],
            atol=_TOLERANCE[state_dtype],
        )
    row = cache.recurrent_states[0][0].size
    untouched = np.ones(before.shape, dtype=bool)
    for slot in states:
        start = _PAGE_OFFSET + slot * (row + _PAGE_GAP)
        untouched[start : start + row] = False
    np.testing.assert_array_equal(_to_numpy(backing)[untouched], before[untouched])


def test_out_of_place_step_leaves_the_pool_untouched() -> None:
    mx.random.seed(0)
    cache, backing = _make_cache(_PACKED_ROWS, mx.float32)
    before = _to_numpy(backing)
    inputs = _make_inputs(_PACKED_ROWS, 5, mx.float32)

    output = recurrent_scan(
        cache, 0, [3, 0], [0, 3, 5], **inputs, read_back=True, in_place=False
    )
    mx.eval(output, cache.updated_state_arrays())

    np.testing.assert_array_equal(_to_numpy(backing), before)


@pytest.mark.parametrize("state_dtype", [mx.float32, mx.bfloat16])
def test_bf16_model_keeps_a_decay_that_bf16_rounds_to_one(
    state_dtype: mx.Dtype,
) -> None:
    layout, num_tokens, decay = (1, 1, 32, 4), 256, 0.9999
    cache, _ = _make_cache(layout, state_dtype)
    cache.recurrent_states[0] = mx.ones_like(cache.recurrent_states[0])
    inputs = {
        name: mx.zeros_like(x)
        for name, x in _make_inputs(layout, num_tokens, mx.bfloat16).items()
    }
    inputs["g"] = mx.full((num_tokens, 1), decay)

    recurrent_scan(cache, 0, [2], [0, num_tokens], **inputs, read_back=True)

    np.testing.assert_allclose(
        _to_numpy(cache.recurrent_states[0][2]),
        decay**num_tokens,
        rtol=1e-5 if state_dtype == mx.float32 else 2e-3,
    )
