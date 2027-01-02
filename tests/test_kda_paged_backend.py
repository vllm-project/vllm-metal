# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import itertools

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.bailing_moe_v3 import BailingKDA, ModelArgs
from mlx_lm.models.cache import ArraysCache

from tests.stub_runner import make_state_cache
from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls.kda import KDAPagedAttentionWrapper


@pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")
@pytest.mark.parametrize("head_dim", [32, 128])  # one and eight rows per SIMD-group
def test_kda_paged_state_matches_mlx_lm_with_reordering_and_mixed_steps(
    head_dim: int,
) -> None:
    mx.random.seed(17)
    args = ModelArgs(
        hidden_size=16,
        num_attention_heads=2,
        head_dim=head_dim,
        short_conv_kernel_size=3,
    )
    inner = BailingKDA(args)
    projection_size = args.num_attention_heads * args.head_dim
    state_cache = make_state_cache(
        num_layers=1,
        max_seqs=3,
        conv_kernel_dim=args.short_conv_kernel_size,
        conv_dim=3 * projection_size,
        num_v_heads=args.num_attention_heads,
        value_head_dim=args.head_dim,
        key_head_dim=args.head_dim,
        dtype=mx.float32,
        recurrent_dtype=mx.float32,
    )
    wrapper = KDAPagedAttentionWrapper(inner, 0, 0, state_cache)
    references = [ArraysCache(size=4) for _ in range(3)]

    for request_order, lengths, grouped_slots, num_decode in (
        ((0, 1), (3, 2), False, 0),
        ((1, 0), (1, 2), True, 1),
        ((0, 1), (1, 1), False, 2),
        ((1, 0, 2), (1, 1, 3), False, 2),
    ):
        cu_seqlens = [0, *itertools.accumulate(lengths)]
        slots = list(request_order)
        x = mx.random.normal((1, cu_seqlens[-1], args.hidden_size)).astype(mx.float32)
        expected = mx.concatenate(
            [
                inner(x[:, start:end], cache=references[request_idx])
                for start, end, request_idx in zip(
                    cu_seqlens[:-1], cu_seqlens[1:], request_order, strict=True
                )
            ],
            axis=1,
        )

        set_context(
            PagedAttentionContext(
                slot_mapping=[],
                cu_seqlens=cu_seqlens,
                state_slot_mapping=None if grouped_slots else slots,
                state_group_slot_mappings=(slots,) if grouped_slots else None,
                num_decode_requests=num_decode,
            )
        )
        try:
            actual = wrapper(x)
        finally:
            clear_context()

        mx.eval(actual, expected)
        np.testing.assert_allclose(
            np.array(actual), np.array(expected), rtol=1e-5, atol=1e-5
        )

    state_cache.apply_pending_states()
    expected_conv = mx.concatenate(
        [mx.concatenate(reference.cache[:3], axis=-1) for reference in references]
    )
    expected_recurrent = mx.concatenate([reference[3] for reference in references])
    np.testing.assert_allclose(
        np.array(state_cache.conv_states[0]),
        np.array(expected_conv),
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array(state_cache.recurrent_states[0]),
        np.array(expected_recurrent),
        rtol=1e-6,
        atol=1e-6,
    )
