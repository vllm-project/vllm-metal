# SPDX-License-Identifier: Apache-2.0
"""ShortConvPagedWrapper math vs the unmodified mlx_lm LFM2 module.

The wrapper must reproduce ``mlx_lm.models.lfm2.ShortConv`` exactly: packed
multi-request forwards through the paged state pool have to match running
each request sequentially against mlx_lm's own ``ArraysCache``.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.lfm2 import ModelArgs, ShortConv

from tests.stub_runner import make_state_cache
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls.packed_conv import packed_conv, packed_conv_kernel
from vllm_metal.attention.impls.shortconv import ShortConvPagedWrapper

HIDDEN = 32
L_CACHE = 3
MAX_SEQS = 8

ATOL = 1e-5
RTOL = 1e-5


@pytest.fixture(autouse=True)
def _cpu_device_and_clean_context():
    # Pin the math-equivalence comparison to the CPU stream: the GPU fp32
    # matmul kernels choose different precision paths by row count (M=1 gemv
    # is exact, M>=2 tiles accumulate at reduced precision on M5), so packed
    # vs sequential shapes would differ by kernel choice, not by wrapper math.
    default_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(default_device)
    clear_context()


def _make_module(*, width: int = L_CACHE, bias: bool = True) -> ShortConv:
    args = ModelArgs(
        model_type="lfm2",
        vocab_size=64,
        hidden_size=HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        norm_eps=1e-5,
        conv_bias=bias,
        conv_L_cache=width,
        block_dim=HIDDEN,
        block_ff_dim=64,
        block_multiple_of=8,
        block_ffn_dim_multiplier=1.0,
        block_auto_adjust_ff_dim=False,
        layer_types=["conv", "full_attention"],
    )
    return ShortConv(args, layer_idx=0)


def _make_wrapper(
    module: ShortConv,
    state_dtype: mx.Dtype = mx.float32,
) -> tuple[ShortConvPagedWrapper, PagedStateCache]:
    state_cache = make_state_cache(
        num_layers=1,
        max_seqs=MAX_SEQS,
        conv_kernel_dim=module.L_cache,
        conv_dim=HIDDEN,
        dtype=state_dtype,
    )
    wrapper = ShortConvPagedWrapper(
        module, layer_idx=0, cache_idx=0, state_cache=state_cache
    )
    return wrapper, state_cache


def _set_packed_context(
    seg_lens: list[int], slot_ids: list[int], grouped: bool
) -> None:
    cu_seqlens = [0]
    for seg_len in seg_lens:
        cu_seqlens.append(cu_seqlens[-1] + seg_len)
    # Mirror prepare_grouped: decode requests (single-token segments) are
    # packed first, so a leading run of 1-token segments is the decode set.
    # This drives the wrapper's batched pure-decode fast path on all-decode
    # steps, exactly like the real runner.
    num_decode = 0
    for seg_len in seg_lens:
        if seg_len != 1:
            break
        num_decode += 1
    set_context(
        PagedAttentionContext(
            slot_mapping=[],
            cu_seqlens=cu_seqlens,
            state_slot_mapping=None if grouped else list(slot_ids),
            state_group_slot_mappings=(list(slot_ids),) if grouped else None,
            num_decode_requests=num_decode,
        )
    )


def _run_wrapper_step(
    wrapper: ShortConvPagedWrapper,
    chunks: list[mx.array],
    slot_ids: list[int],
    grouped: bool,
) -> list[mx.array]:
    """Run one packed forward and split the output back per request."""
    seg_lens = [chunk.shape[1] for chunk in chunks]
    _set_packed_context(seg_lens, slot_ids, grouped)
    packed = mx.concatenate(chunks, axis=1)
    out = wrapper(packed)
    clear_context()
    outputs = []
    start = 0
    for seg_len in seg_lens:
        outputs.append(out[:, start : start + seg_len, :])
        start += seg_len
    return outputs


def _assert_close(actual: mx.array, expected: mx.array) -> None:
    np.testing.assert_allclose(
        np.array(actual.astype(mx.float32), copy=False),
        np.array(expected.astype(mx.float32), copy=False),
        atol=ATOL,
        rtol=RTOL,
    )


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
def test_packed_conv_reads_sliced_slots_and_strided_history() -> None:
    mx.set_default_device(mx.gpu)
    slots = mx.arange(3)[::2]
    state = mx.arange(24, dtype=mx.float32).reshape(3, 2, 4)[:, :, ::2]
    out, updates = packed_conv(
        packed_conv_kernel(),
        mx.ones((1, 2, 6)),
        state,
        mx.ones((2, 3)),
        [0, 1, 2],
        slots,
        gated=True,
    )

    # Unit gates and weights leave the sum of both history rows and one new input.
    history = state[::2]
    _assert_close(out[0], history.sum(axis=1) + 1)
    _assert_close(updates[:, 0], history[:, 1])
    _assert_close(updates[:, 1], mx.ones((2, 2)))


def test_packed_conv_rejects_empty_history() -> None:
    with pytest.raises(ValueError, match="kernel size"):
        packed_conv(
            packed_conv_kernel(),
            mx.ones((1, 1, 3)),
            mx.zeros((1, 0, 1)),
            mx.ones((1, 1)),
            [0, 1],
            mx.array([0]),
            gated=True,
        )


class TestGdnSink:
    """mlx_vlm's LFM2 tower passes ``gdn_sink`` on every ShortConv call."""

    def test_none_gdn_sink_is_accepted_on_the_paged_path(self) -> None:
        # The VL text tower passes the keyword even when nothing is captured;
        # rejecting it broke LFM2-VL warm-up before the forward ever ran.
        module = _make_module()
        wrapper, _ = _make_wrapper(module)
        _set_packed_context([1], [0], grouped=False)
        out = wrapper(mx.zeros((1, 1, HIDDEN)), cache=None, gdn_sink=None)
        assert out.shape == (1, 1, HIDDEN)

    def test_capture_is_rejected_on_the_paged_path(self) -> None:
        # Paged conv state is committed in place, so there is nothing to roll
        # back to; fail loudly rather than silently dropping the capture.
        module = _make_module()
        wrapper, _ = _make_wrapper(module)
        _set_packed_context([1], [0], grouped=False)
        with pytest.raises(RuntimeError, match=r"cannot be\s+rolled back"):
            wrapper(mx.zeros((1, 1, HIDDEN)), cache=None, gdn_sink=[])

    def test_eager_fallback_does_not_pass_the_keyword_when_unused(self) -> None:
        # mlx_lm's ShortConv has no gdn_sink parameter, so forwarding it
        # unconditionally would break the text path.
        calls: list[dict] = []

        class _Inner:
            L_cache = L_CACHE

            def __call__(self, x, mask=None, cache=None):
                calls.append({"mask": mask, "cache": cache})
                return x

        wrapper = ShortConvPagedWrapper(
            _Inner(),
            layer_idx=0,
            cache_idx=0,
            state_cache=make_state_cache(
                num_layers=1,
                max_seqs=MAX_SEQS,
                conv_kernel_dim=L_CACHE,
                conv_dim=HIDDEN,
                dtype=mx.float32,
            ),
        )
        clear_context()
        out = wrapper(mx.zeros((1, 1, HIDDEN)), cache=None, gdn_sink=None)
        assert out.shape == (1, 1, HIDDEN)
        assert len(calls) == 1


class TestShortConvPagedWrapper:
    @pytest.mark.parametrize("input_dtype", [mx.float32, mx.bfloat16])
    @pytest.mark.parametrize("state_dtype", [mx.float32, mx.bfloat16, mx.float16])
    @pytest.mark.parametrize(
        "grouped", [False, True], ids=["request-slots", "block-slots"]
    )
    def test_packed_multi_request_matches_sequential_reference(
        self, grouped, input_dtype, state_dtype
    ) -> None:
        """Three requests packed per step vs mlx_lm cache-by-cache reference.

        Runs a prefill step and two decode steps; both the per-step outputs
        and the final conv states must match the reference to fp tolerance.
        """
        mx.random.seed(0)
        module = _make_module()
        module.set_dtype(input_dtype)
        wrapper, state_cache = _make_wrapper(module, state_dtype)

        slot_ids = [2, 0, 5]
        # Per request: prefill chunk then two single-token decode chunks.
        request_chunks = [
            [mx.random.normal((1, t, HIDDEN)).astype(input_dtype) for t in lengths]
            for lengths in ((5, 1, 1), (3, 1, 1), (7, 1, 1))
        ]

        # Reference: each request sequentially with mlx_lm's own cache.
        ref_outputs: list[list[mx.array]] = []
        ref_caches: list[ArraysCache] = []
        for chunks in request_chunks:
            cache = ArraysCache(size=1)
            cache[0] = mx.zeros((1, L_CACHE - 1, HIDDEN), dtype=state_dtype)
            outputs = []
            for chunk in chunks:
                outputs.append(module(chunk, mask=None, cache=cache))
                cache[0] = cache[0].astype(state_dtype)
            ref_outputs.append(outputs)
            ref_caches.append(cache)

        # Wrapper: the three requests packed together, one step at a time.
        for step in range(3):
            chunks = [request_chunks[req][step] for req in range(3)]
            outputs = _run_wrapper_step(wrapper, chunks, slot_ids, grouped)
            for req in range(3):
                assert outputs[req].dtype == input_dtype
                _assert_close(outputs[req], ref_outputs[req][step].astype(input_dtype))

        # Final per-request conv state must match the mlx_lm cache tail.
        assert state_cache.conv_states[0].dtype == state_dtype
        for req, slot in enumerate(slot_ids):
            _assert_close(
                state_cache.conv_states[0][slot : slot + 1],
                ref_caches[req][0],
            )

    @pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
    @pytest.mark.parametrize("width, dtype", [(3, mx.bfloat16), (7, mx.float16)])
    def test_mixed_chunks_preserve_gated_tail_on_metal(self, width, dtype) -> None:
        # Use identical projected values for packed and individual convolutions.
        mx.set_default_device(mx.gpu)
        mx.random.seed(17)
        module = _make_module(width=width, bias=False)
        module.in_proj = nn.Identity()
        module.out_proj = nn.Identity()
        module.set_dtype(dtype)
        wrapper, state = _make_wrapper(module, dtype)
        slots = [5, 1, 3]
        caches = [ArraysCache(size=1) for _ in slots]
        for lengths in ((4, 3, 8), (1, 2, 9), (1, 1, 1)):
            chunks = [
                mx.random.normal((1, n, 3 * HIDDEN)).astype(dtype) for n in lengths
            ]
            actual = _run_wrapper_step(wrapper, chunks, slots, grouped=True)
            for slot, chunk, out, cache in zip(
                slots, chunks, actual, caches, strict=True
            ):
                expected = module(chunk, cache=cache)
                _assert_close(out, expected)
                _assert_close(state.conv_states[0][slot : slot + 1], cache[0])
