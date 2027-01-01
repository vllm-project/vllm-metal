# SPDX-License-Identifier: Apache-2.0
"""Mamba-2 wrapper contract: packed steps against the mlx_lm mixer."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.nemotron_h import ModelArgs, NemotronHMamba2Mixer
from vllm.lora.layers import LoRAMapping

from tests.stub_runner import NEMOTRON_H_TINY_ARGS, make_state_cache
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls.mamba2 import Mamba2PagedStateWrapper
from vllm_metal.attention.state import AlignStateManager
from vllm_metal.v1.lora.layers import MLXLinearWithLoRA
from vllm_metal.v1.lora.punica_wrapper import PunicaWrapperMLX

_HIDDEN = 32


@pytest.fixture(autouse=True)
def _no_context() -> Iterator[None]:
    clear_context()
    yield
    clear_context()


def _make_mixer(**overrides: object) -> NemotronHMamba2Mixer:
    mx.random.seed(0)
    mixer = NemotronHMamba2Mixer(ModelArgs(**{**NEMOTRON_H_TINY_ARGS, **overrides}))
    # mlx_lm starts these as ones and zeros, which hides a wrong term or head.
    mixer.D = 4 * mx.random.normal(mixer.D.shape)
    if "bias" in mixer.conv1d:
        mixer.conv1d.bias = mx.random.normal(mixer.conv1d.bias.shape)
    mx.eval(mixer.parameters())
    return mixer


def _make_cache(
    mixer: NemotronHMamba2Mixer,
    dtype: mx.Dtype,
    num_layers: int = 1,
    state_dtype: mx.Dtype = mx.float32,
) -> PagedStateCache:
    return make_state_cache(
        num_layers=num_layers,
        max_seqs=3,
        conv_kernel_dim=mixer.conv_kernel_size,
        conv_dim=mixer.conv_dim,
        num_v_heads=mixer.num_heads,
        value_head_dim=mixer.head_dim,
        key_head_dim=mixer.ssm_state_size,
        dtype=dtype,
        recurrent_dtype=state_dtype,
    )


def _reference(
    mixer: NemotronHMamba2Mixer, x: mx.array, cache: ArraysCache | None = None
) -> tuple[mx.array, ArraysCache]:
    cache = ArraysCache(size=2) if cache is None else cache
    out = mixer(x, mask=None, cache=cache)
    mx.eval(out, cache[0], cache[1])
    return out, cache


def _assert_close(actual: mx.array, expected: mx.array, tol: float) -> None:
    np.testing.assert_allclose(
        np.array(actual.astype(mx.float32)),
        np.array(expected.astype(mx.float32)),
        rtol=tol,
        atol=tol,
    )


def _tokens(num_tokens: int, dtype: mx.Dtype = mx.float32) -> mx.array:
    return mx.random.normal((1, num_tokens, _HIDDEN)).astype(dtype)


def _set_step(cu_seqlens: list[int], slots: list[int]) -> None:
    set_context(
        PagedAttentionContext(
            slot_mapping=[0] * cu_seqlens[-1],
            cu_seqlens=cu_seqlens,
            state_group_slot_mappings=(slots,),
        )
    )


def _pool_rows(
    cache: PagedStateCache, slot: int, cache_idx: int = 0
) -> tuple[mx.array, mx.array]:
    return cache.conv_states[cache_idx][slot], cache.recurrent_states[cache_idx][slot]


class TestMamba2PagedStateWrapper:
    @pytest.mark.parametrize(
        ("state_size", "dtype", "state_dtype", "use_conv_bias"),
        [
            (32, mx.float32, mx.float32, True),
            (32, mx.float32, mx.float32, False),
            (128, mx.float32, mx.float32, True),
            (128, mx.bfloat16, mx.float32, True),
            (128, mx.bfloat16, mx.bfloat16, True),
        ],
        ids=["generic", "no_conv_bias", "packed", "packed_bf16", "packed_bf16_state"],
    )
    def test_packed_steps_match_one_request_at_a_time(
        self,
        state_size: int,
        dtype: mx.Dtype,
        state_dtype: mx.Dtype,
        use_conv_bias: bool,
    ) -> None:
        mixer = _make_mixer(ssm_state_size=state_size, use_conv_bias=use_conv_bias)
        mixer.set_dtype(dtype)
        cache = _make_cache(mixer, dtype, state_dtype=state_dtype)
        wrapper = Mamba2PagedStateWrapper(mixer, 0, 0, cache)
        references = {slot: ArraysCache(size=2) for slot in range(3)}
        steps = [
            ([0, 5, 12], [2, 0]),  # two prompts
            ([0, 1, 5, 7], [2, 0, 1]),  # decode, second chunk, new prompt
            ([0, 1, 2, 3], [1, 2, 0]),  # decode only
        ]
        inputs, expected, outputs = [], [], []
        for cu_seqlens, slots in steps:
            x = _tokens(cu_seqlens[-1], dtype)
            inputs.append(x)
            for slot, (start, end) in zip(slots, pairwise(cu_seqlens), strict=True):
                expected.append(_reference(mixer, x[:, start:end], references[slot])[0])

        for x, step in zip(inputs, steps, strict=True):
            _set_step(*step)
            outputs.append(wrapper(x))
            mx.eval(outputs, cache.updated_state_arrays())

        tol = 1e-5 if dtype == mx.float32 else 2e-2
        _assert_close(
            mx.concatenate(outputs, axis=1), mx.concatenate(expected, axis=1), tol
        )
        for slot, reference in references.items():
            conv, ssm = _pool_rows(cache, slot)
            _assert_close(conv, reference[0][0], tol)
            _assert_close(ssm, reference[1][0], tol)

    def test_requests_continue_from_a_shared_checkpoint(self) -> None:
        mixer = _make_mixer()
        cache = _make_cache(mixer, mx.float32)
        wrapper = Mamba2PagedStateWrapper(mixer, 0, 0, cache)
        manager = AlignStateManager((cache,), block_size=4)
        prefix, first, second = _tokens(4), _tokens(2), _tokens(3)
        expected = [
            _reference(mixer, mx.concatenate([prefix, suffix], axis=1))[0][:, 4:]
            for suffix in (first, second)
        ]
        outputs = []

        # Block 0 keeps the state after the prefix; each request moves to its own.
        for x, blocks, start in (
            (prefix, [0], 0),
            (first, [0, 1], 4),
            (second, [0, 2], 4),
        ):
            num_tokens = x.shape[1]
            ctx = PagedAttentionContext(
                slot_mapping=[0] * num_tokens, cu_seqlens=[0, num_tokens]
            )
            manager.populate_step_context(
                req_ids=["request"],
                ctx=ctx,
                state_block_ids=[[blocks]],
                step_positions=[(start, num_tokens)],
            )
            set_context(ctx)
            outputs.append(wrapper(x))
            mx.eval(outputs, cache.updated_state_arrays())

        _assert_close(
            mx.concatenate(outputs[1:], axis=1), mx.concatenate(expected, axis=1), 1e-5
        )

    def test_bf16_model_keeps_decay_in_float32(self) -> None:
        mixer = _make_mixer(ssm_state_size=128)
        # A time step near 1e-3 gives a decay that bf16 rounds to one.
        mixer.dt_bias = mx.full(mixer.dt_bias.shape, -7.0)
        mixer.set_dtype(mx.bfloat16)
        cache = _make_cache(mixer, mx.bfloat16)
        wrapper = Mamba2PagedStateWrapper(mixer, 0, 0, cache)
        prompt = _tokens(256, mx.bfloat16)
        _, reference = _reference(mixer, prompt)
        _set_step([0, 256], [0])

        mx.eval(wrapper(prompt), cache.updated_state_arrays())

        _, ssm = _pool_rows(cache, 0)
        _assert_close(ssm, reference[1][0], 2e-2)

    def test_lora_projections_follow_each_request(self) -> None:
        mixer, base, adapted = _make_mixer(), _make_mixer(), _make_mixer()
        routing = PunicaWrapperMLX(max_loras=1)
        for name in ("in_proj", "out_proj"):
            layer = MLXLinearWithLoRA(
                getattr(mixer, name), max_loras=1, max_lora_rank=2, dtype=mx.float32
            )
            lora_a = mx.random.normal((2, layer.input_size))
            lora_b = 0.1 * mx.random.normal((layer.output_size, 2))
            layer.set_lora(0, lora_a, lora_b)
            layer.set_mapping(routing)
            setattr(mixer, name, layer)
            merged = getattr(adapted, name)
            merged.weight = merged.weight + lora_b @ lora_a
        routing.update_metadata(
            LoRAMapping(index_mapping=(1,) * 5 + (0,) * 7, prompt_mapping=(1, 0)),
            lora_index_to_id=[1],
        )
        wrapper = Mamba2PagedStateWrapper(mixer, 0, 0, _make_cache(mixer, mx.float32))
        first, second = _tokens(5), _tokens(7)
        expected = [_reference(adapted, first)[0], _reference(base, second)[0]]
        _set_step([0, 5, 12], [2, 0])

        out = wrapper(mx.concatenate([first, second], axis=1))

        _assert_close(out, mx.concatenate(expected, axis=1), 1e-5)

    def test_no_context_delegates_to_the_mixer_unchanged(self) -> None:
        mixer = _make_mixer()
        cache = _make_cache(mixer, mx.float32)
        wrapper = Mamba2PagedStateWrapper(mixer, 0, 0, cache)
        prompt = _tokens(6)
        ref_out, _ = _reference(mixer, prompt)

        out = wrapper(prompt, cache=ArraysCache(size=2))
        mx.eval(out)

        assert mx.array_equal(out, ref_out)
        assert not np.any(np.array(cache.conv_states[0]))
        assert not np.any(np.array(cache.recurrent_states[0]))

    def test_rebind_state_cache_repoints_the_pool_and_ordinal(self) -> None:
        mixer = _make_mixer()
        old_cache = _make_cache(mixer, mx.float32)
        new_cache = _make_cache(mixer, mx.float32, num_layers=2)
        wrapper = Mamba2PagedStateWrapper(mixer, 0, 0, old_cache)
        prompt = _tokens(3)
        _, ref_cache = _reference(mixer, prompt)
        _set_step([0, 3], [1])

        wrapper.rebind_state_cache(new_cache, cache_idx=1)
        mx.eval(wrapper(prompt), new_cache.updated_state_arrays())

        conv, ssm = _pool_rows(new_cache, 1, cache_idx=1)
        _assert_close(conv, ref_cache[0][0], 1e-5)
        _assert_close(ssm, ref_cache[1][0], 1e-5)
        assert not np.any(np.array(new_cache.recurrent_states[0]))
        assert not np.any(np.array(old_cache.recurrent_states[0]))

    @pytest.mark.parametrize("state_size", [48, 288])
    def test_rejects_ssm_state_size_the_recurrent_scan_cannot_run(
        self, state_size: int
    ) -> None:
        mixer = _make_mixer(ssm_state_size=state_size)
        cache = _make_cache(mixer, mx.float32)

        with pytest.raises(NotImplementedError, match=f"ssm_state_size {state_size}"):
            Mamba2PagedStateWrapper(mixer, 0, 0, cache)

    def test_rejects_state_pool_dtype_that_differs_from_the_mixer(self) -> None:
        mixer = _make_mixer()
        cache = _make_cache(mixer, mx.bfloat16)

        with pytest.raises(ValueError, match="state pool dtype"):
            Mamba2PagedStateWrapper(mixer, 0, 0, cache)
