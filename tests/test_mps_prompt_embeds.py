# SPDX-License-Identifier: Apache-2.0
"""Prompt embedding overlays on PyTorch MPS."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.prompt_embeds import PromptEmbedsState

from vllm_metal.pytorch_backend.bindings import install
from vllm_metal.pytorch_backend.input_ops import apply_prompt_embeds
from vllm_metal.pytorch_backend.runtime import copy_to_device

HIDDEN = 16
DEVICE = torch.device("mps")
_ints = partial(torch.tensor, dtype=torch.int32, device=DEVICE)


def _request(name, embeds, mask=None, offset=0):
    req = SimpleNamespace(req_id=name, prompt_embeds=embeds)
    req.prompt_is_token_ids, req.prompt_embeds_offset = mask, offset
    return req


def _state(*requests, dtype=torch.float32, free=False):
    install()
    state = PromptEmbedsState(8, HIDDEN, dtype, DEVICE, free)
    for slot, req in enumerate(requests):
        state.add_request(slot, _request(*req))
    state.apply_staged_writes()
    return state


def _batch(ids, counts, slots=None, computed=0):
    """All CPU fields are in batch order, including the computed counts."""
    slots = range(len(ids)) if slots is None else slots
    batch = SimpleNamespace(req_ids=ids, num_reqs=len(ids), num_tokens=sum(counts))
    batch.idx_mapping_np = np.asarray(slots, dtype=np.intp)
    batch.query_start_loc_np = np.cumsum([0, *counts], dtype=np.int32)
    batch.num_computed_tokens_np = np.full(len(ids), computed, dtype=np.int32)
    batch.idx_mapping = copy_to_device(batch.idx_mapping_np, device=DEVICE)
    batch.query_start_loc = copy_to_device(batch.query_start_loc_np, device=DEVICE)
    batch.num_tokens_after_padding = batch.num_tokens
    return batch


def _check(state, batch, *overlays, inputs=None):
    """Overlays are (destination row, rows). Device counts are indexed by slot."""
    if inputs is None:
        inputs = torch.randn(batch.num_tokens, HIDDEN, dtype=state.dtype, device=DEVICE)
    expected = inputs.clone()
    for start, rows in overlays:
        expected[start : start + len(rows)] = rows.to(DEVICE)
    counts = np.zeros_like(state.embeds_lens.np)
    valid = batch.idx_mapping_np >= 0
    counts[batch.idx_mapping_np[valid]] = batch.num_computed_tokens_np[valid]
    state.apply(batch, _ints(counts), inputs)
    assert torch.equal(inputs, expected)
    return inputs


class _TinyDecoder(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.embed = nn.Embedding(32, HIDDEN, dtype=dtype)
        self.norm = nn.LayerNorm(HIDDEN, dtype=dtype)
        self.proj = nn.Linear(HIDDEN, HIDDEN, bias=False, dtype=dtype)
        self.head = nn.Linear(HIDDEN, 32, bias=False, dtype=dtype)

    def embed_input_ids(self, ids):
        return self.embed(ids.long())

    def forward(self, embeds):
        return self.head(torch.relu(self.proj(self.norm(embeds))))

    def make_state(self):
        scheduler = SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16)
        config = SimpleNamespace(scheduler_config=scheduler, kv_transfer_config=None)
        config.model_config = SimpleNamespace(
            get_inputs_embeds_size=lambda: HIDDEN,
            dtype=self.embed.weight.dtype,
            enable_prompt_embeds=True,
            uses_mrope=False,
            supports_multimodal_inputs=False,
            max_model_len=32,
        )
        return DefaultModelState(config, self, None, DEVICE)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS required")
class TestPromptEmbeds:
    def test_binding_and_empty_batches(self):
        state = _state(dtype=torch.bfloat16)
        assert PromptEmbedsState.apply is apply_prompt_embeds
        inputs = _check(state, _batch(["empty"], [4]))
        embeds = torch.randn(2, HIDDEN, dtype=torch.bfloat16)
        state = _state(("live", embeds), ("zero", embeds[:0]), dtype=embeds.dtype)
        _check(state, _batch([], []), inputs=inputs)
        assert _check(state, _batch(["live"], [0])).shape == (0, HIDDEN)
        _check(state, _batch(["live", "zero"], [0, 2]))
        assert "live" in state.tensors

    @pytest.mark.parametrize("name, slot", [("other", 1), ("live", 0)])
    def test_no_device_metadata_readback(self, name, slot):
        embeds = torch.randn(2, HIDDEN)
        state = _state(("live", embeds), ("other", None))
        batch = _batch([name], [2], [slot])
        inputs = torch.zeros_like(embeds, device=DEVICE)
        # Meta tensors have no storage, so a device-to-host read would fail.
        batch.idx_mapping = batch.idx_mapping.to("meta")
        batch.query_start_loc = batch.query_start_loc.to("meta")
        counts = torch.empty(2, device="meta", dtype=torch.int32)
        state.apply(batch, counts, inputs)
        expected = embeds if slot == 0 else torch.zeros_like(embeds)
        assert torch.equal(inputs.cpu(), expected)

    def test_mixed_prefill_and_decode_on_strided_views(self):
        raw = torch.randn(12, HIDDEN, dtype=torch.bfloat16)
        embeds_a = raw[::2]
        b, d = torch.randn(9, HIDDEN, dtype=raw.dtype).split([5, 4])
        state = _state(("b", b), ("c", None), ("a", embeds_a), ("d", d), dtype=b.dtype)
        # add_request normally makes the stored rows contiguous.
        state.tensors["a"] = (raw.to(DEVICE)[::2], None)
        backing = torch.randn(11, HIDDEN + 4, dtype=raw.dtype, device=DEVICE)
        inputs = backing[:, :HIDDEN]
        guard = backing[:, HIDDEN:].clone()
        batch = _batch(list("abcd"), [4, 1, 3, 3], [2, 0, 1, 3], [2, 7, 1, 2])
        _check(state, batch, (0, embeds_a[2:]), (8, d[2:]), inputs=inputs)
        assert torch.equal(backing[:, HIDDEN:], guard)

    def test_chunked_token_masks(self):
        mix, all_tok, no_tok = torch.randn(11, HIDDEN).split([5, 3, 3])
        state = _state(
            ("mix", mix, [True, False, False, True, False]),
            ("all_tok", all_tok, [True] * 3),
            ("no_tok", no_tok, [False] * 3),
        )
        batch = _batch(["mix", "all_tok", "no_tok"], [2, 3, 3])
        _check(state, batch, (1, mix[1:2]), (5, no_tok))
        _check(state, _batch(["mix"], [3], computed=[2]), (0, mix[2:3]), (2, mix[4:]))

    @pytest.mark.parametrize("free_after_prefill", [True, False])
    def test_prompt_embeds_offset(self, free_after_prefill):
        embeds = torch.randn(7, HIDDEN)
        a = ("a", embeds[3:], [False, True, False, False], 3)
        state = _state(a, ("b", embeds[7:], None, 7), free=free_after_prefill)
        _check(state, _batch(["a", "b"], [2, 1], computed=[3, 7]), (0, embeds[3:4]))
        _check(state, _batch(["a"], [3], computed=[5]), (0, embeds[5:7]))
        assert ("a" in state.tensors) != free_after_prefill

    @pytest.mark.parametrize("free_after_prefill", [True, False])
    def test_prefill_eviction(self, free_after_prefill):
        a, other = torch.randn(6, HIDDEN), torch.randn(8, HIDDEN)
        state = _state(("a", a), ("other", other), free=free_after_prefill)
        ids = ["a", "other"]
        _check(state, _batch(ids, [4, 2]), (0, a[:4]), (4, other[:2]))
        assert "a" in state.tensors
        _check(state, _batch(ids, [2, 2], computed=[4, 2]), (0, a[4:]), (2, other[2:4]))
        assert ("a" in state.tensors) != free_after_prefill
        assert state.embeds_lens.np[0] == (0 if free_after_prefill else 6)
        assert "other" in state.tensors
        _check(state, _batch(ids, [1, 6], computed=[6, 4]), (1, other[4:]))
        assert ("other" in state.tensors) != free_after_prefill
        assert state.embeds_lens.np[1] == (0 if free_after_prefill else 8)

    def test_slot_reuse_and_negative_sentinel(self):
        other = torch.randn(2, HIDDEN)
        state = _state(("a", torch.randn(4, HIDDEN)), ("other", other))
        state.remove_request("a")
        state.add_request(0, _request("b", None))
        state.add_request(7, _request("masked", torch.ones(1, HIDDEN)))
        state.apply_staged_writes()
        batch = _batch(["b", "masked", "other"], [2, 1, 2], [0, -1, 1])
        _check(state, batch, (3, other))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_device_and_dtype_casts(self, dtype):
        embeds = torch.randn(3, HIDDEN, dtype=torch.float32)
        state = _state(("a", embeds), dtype=dtype)
        stored, _ = state.tensors["a"]
        assert stored.device.type == "mps" and stored.dtype == dtype
        _check(state, _batch(["a"], [3]), (0, embeds.to(dtype)))

        cpu, mps = embeds[:2], torch.randn_like(embeds[:2], device=DEVICE)
        mask = torch.tensor([1, 0], dtype=torch.uint8)
        state.tensors = {"cpu": (cpu, mask), "mps": (mps, None)}
        state.embeds_lens.np[:2] = 2
        batch = _batch(["cpu", "mps"], [2, 2])
        _check(state, batch, (1, cpu[1:].to(dtype)), (2, mps.to(dtype)))

    def test_invalid_overlay(self):
        state = _state(("a", torch.randn(2, 1)))
        with pytest.raises(ValueError, match="hidden size 1 does not match"):
            _check(state, _batch(["a"], [2]))

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_decoder_matches_token_ids(self, dtype):
        install()
        torch.manual_seed(7)
        model = _TinyDecoder(dtype).to(DEVICE)
        state = model.make_state()
        ids = _ints([3, 7, 1, 12, 5, 9])
        embeds = model.embed_input_ids(ids)
        logits = model(embeds)
        for slot, mode in enumerate(("full", "chunked", "mixed")):
            mask = [True, False] * 3 if mode == "mixed" else None
            tokens = _ints([3, 0, 1, 0, 5, 0]) if mask else torch.zeros_like(ids)
            state.add_request(slot, _request(mode, embeds.cpu(), mask))
            state.apply_staged_writes()
            size = 3 if mode == "chunked" else 6
            chunks = []
            for i, chunk in enumerate(tokens.split(size)):
                batch = _batch([mode], [size], [slot], [i * size])
                batch.input_ids = chunk
                computed = SimpleNamespace(gpu=_ints([0] * slot + [i * size]))
                reqs = SimpleNamespace(num_computed_tokens=computed)
                chunks.append(state.prepare_inputs_embeds({}, batch, reqs).clone())
            actual = torch.cat(chunks)
            assert torch.equal(actual, embeds), mode
            assert torch.equal(model(actual), logits), mode
