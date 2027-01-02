# SPDX-License-Identifier: Apache-2.0
"""Tests for paged forward multimodal splice + per-segment positions."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import mlx.core as mx
import pytest
import torch
from vllm.sampling_params import SamplingParams

from tests.stub_runner import admit_prefill_request, make_stub_runner
from vllm_metal.attention.context import get_context
from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime
from vllm_metal.multimodal import MultiModalFeatureSpec, PlaceholderRange
from vllm_metal.multimodal.qwen3_vl import Qwen3VLVisionEncodeResult
from vllm_metal.v1.decode_pipeline import (
    PENDING_TOKEN_PLACEHOLDER,
    PipelineGateDecision,
)
from vllm_metal.v1.mm import EncoderCache
from vllm_metal.v1.model_runner import (
    PrefillRequest,
    RequestState,
    _ExecutionBatch,
    _PendingPrefillEntry,
)
from vllm_metal.v1.spec_decode import PagedDecodeSegment, SpeculativeDecodeController


def _feature(identifier: str, *, offset: int, length: int) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def _boi_eoi_feature(
    identifier: str, *, offset: int, num_embeds: int
) -> MultiModalFeatureSpec:
    """Gemma 4 style placeholder: boi + image tokens + eoi, embeds only inside."""
    return MultiModalFeatureSpec(
        data=None,
        modality="image",
        identifier=identifier,
        mm_position=PlaceholderRange(
            offset=offset,
            length=num_embeds + 2,
            is_embed=torch.tensor([False] + [True] * num_embeds + [False]),
        ),
    )


class _MmAdapter:
    """Fake adapter that records call_lm + supplies stable positions."""

    forward_ready = True
    requires_explicit_positions = False

    def __init__(self, *, hidden_size: int = 4, vocab_size: int = 8) -> None:
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.call_lm_calls: list[dict[str, Any]] = []
        self.encode_calls: list[list[MultiModalFeatureSpec]] = []
        self._encode_outputs: dict[str, Qwen3VLVisionEncodeResult] = {}

    def queue_encode_output(
        self, identifier: str, result: Qwen3VLVisionEncodeResult
    ) -> None:
        """Map a feature identifier to a fake vision-tower result."""
        self._encode_outputs[identifier] = result

    def encode_multimodal(
        self, features: list[MultiModalFeatureSpec]
    ) -> list[Qwen3VLVisionEncodeResult]:
        self.encode_calls.append(list(features))
        outputs: list[Qwen3VLVisionEncodeResult] = []
        for feature in features:
            queued = self._encode_outputs.get(feature.identifier)
            if queued is not None:
                outputs.append(queued)
                continue
            length = feature.mm_position.length
            outputs.append(
                Qwen3VLVisionEncodeResult(
                    hidden_states=mx.zeros((length, self.hidden_size)),
                    deepstack_visual_embeds=None,
                )
            )
        return outputs

    def text_model(self) -> Any:
        return MagicMock(
            return_value=MagicMock(
                logits=mx.zeros((1, 1, self.vocab_size), dtype=mx.float32)
            )
        )

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        batch, seq_len = input_ids.shape
        return mx.zeros((batch, seq_len, self.hidden_size), dtype=mx.float32)

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[mx.array, int]:
        # Deterministic positions: sequential arange tiled across 3 sections.
        # The delta is -2 to mirror the typical Qwen3-VL image squeeze.
        seq_len = len(input_tokens)
        positions = mx.arange(seq_len, dtype=mx.int32)
        positions = mx.broadcast_to(positions[None, None, :], (3, 1, seq_len))
        return positions, -2

    def call_lm(
        self,
        input_ids: mx.array,
        inputs_embeds: mx.array,
        cache: list[Any],
        position_ids: mx.array,
        *,
        visual_pos_masks: Any | None = None,
        deepstack_visual_embeds: Any | None = None,
    ) -> Any:
        self.call_lm_calls.append(
            {
                "input_ids": input_ids,
                "inputs_embeds": inputs_embeds,
                "cache": cache,
                "position_ids": position_ids,
                "visual_pos_masks": visual_pos_masks,
                "deepstack_visual_embeds": deepstack_visual_embeds,
            }
        )
        batch, seq_len = input_ids.shape
        return MagicMock(
            logits=mx.zeros((batch, seq_len, self.vocab_size), dtype=mx.float32)
        )


def _runner(adapter: _MmAdapter, *, num_layers: int = 1):
    runner = make_stub_runner(
        encoder_cache=EncoderCache(),
        _is_vlm=True,
        _paged_attention_runtime=SDPAPagedAttentionRuntime(
            block_size=16, dtype=mx.float32
        ),
        block_size=16,
        num_layers=num_layers,
        model_args={"vocab_size": adapter.vocab_size},
    )
    runner._multimodal_adapter = adapter
    runner._spec_decode_controller = MagicMock()
    # Each test sets build_decode_segments return per-need.
    return runner


def _scheduler_output() -> MagicMock:
    out = MagicMock()
    out.scheduled_spec_decode_tokens = {}
    # Real SchedulerOutput defaults this to None; a bare MagicMock attribute
    # would be truthy and send the runner down the block-copy path.
    out.kv_cache_block_copies = None
    return out


def _put_encode(
    runner,
    identifier: str,
    *,
    hidden_states: mx.array,
    deepstack: Any | None = None,
) -> None:
    runner.encoder_cache.encoder_outputs[identifier] = Qwen3VLVisionEncodeResult(
        hidden_states=hidden_states,
        deepstack_visual_embeds=deepstack,
    )


def _mm_prefill(
    req_id: str,
    *,
    token_ids: list[int],
    prompt_len: int | None,
    start_pos: int = 0,
    full_prompt: list[int] | None = None,
) -> PrefillRequest:
    return PrefillRequest(
        req_id=req_id,
        token_ids=token_ids,
        block_ids=[[0]],
        prompt_len=prompt_len,
        start_pos=start_pos,
        full_prompt_token_ids=full_prompt,
    )


class TestSingleMmPrefillNoChunking:
    def test_routes_through_call_lm_with_splice_and_positions(self) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        features = [_feature("img-0", offset=1, length=2)]
        runner.encoder_cache.add_request("req-0", features)
        _put_encode(runner, "img-0", hidden_states=mx.ones((2, adapter.hidden_size)))
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        prefill = _mm_prefill(
            "req-0",
            token_ids=[10, 99, 99, 11],
            prompt_len=4,
            start_pos=0,
            full_prompt=[10, 99, 99, 11],
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        assert len(adapter.call_lm_calls) == 1
        call = adapter.call_lm_calls[0]
        # input_ids shape (1, total=4); position_ids (3, 1, 4).
        assert call["input_ids"].shape == (1, 4)
        assert call["position_ids"].shape == (3, 1, 4)
        # Visual mask covers placeholder tokens at offsets 1 and 2.
        assert call["visual_pos_masks"].tolist() == [[False, True, True, False]]
        # No deepstack supplied → adapter sees None.
        assert call["deepstack_visual_embeds"] is None
        # Spliced rows at placeholder positions equal the encoder hidden_states (1.0).
        embeds = call["inputs_embeds"]
        assert mx.allclose(
            embeds[0, 1], mx.ones(adapter.hidden_size, dtype=mx.float32)
        ).item()
        assert mx.allclose(
            embeds[0, 2], mx.ones(adapter.hidden_size, dtype=mx.float32)
        ).item()


class TestMmPrefillChunkedFeatureSlicing:
    def test_cross_chunk_feature_slices_hidden_states_and_mask(self) -> None:
        # Feature spans global positions 2..7 (length=6).  Chunk 2 covers
        # global positions 4..7 (start_pos=4, len=4), so the chunk-local
        # mask should be positions 0..3 and the encoder hidden_states
        # rows 2..5 should be the ones that land in this chunk.
        adapter = _MmAdapter()
        runner = _runner(adapter)
        features = [_feature("img-0", offset=2, length=6)]
        runner.encoder_cache.add_request("req-0", features)
        # 6 placeholder rows in the encoder output; rows i carry value
        # ``float(i + 10)`` so we can spot which subset is spliced.
        hidden = mx.array([[float(i + 10)] * adapter.hidden_size for i in range(6)])
        _put_encode(runner, "img-0", hidden_states=hidden)
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        prefill = _mm_prefill(
            "req-0",
            token_ids=[99] * 4,
            prompt_len=8,
            start_pos=4,
            full_prompt=[1, 1, 99, 99, 99, 99, 99, 99],
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        call = adapter.call_lm_calls[0]
        # All 4 chunk tokens are placeholders.
        assert call["visual_pos_masks"].tolist() == [[True, True, True, True]]
        # The spliced rows should carry feature-local indices 2..5 (values 12..15).
        embeds = call["inputs_embeds"]
        for chunk_local, feature_local in enumerate(range(2, 6)):
            value = float(feature_local + 10)
            assert mx.allclose(
                embeds[0, chunk_local],
                mx.full((adapter.hidden_size,), value, dtype=mx.float32),
            ).item()


class TestIsEmbedSplice:
    def test_single_chunk_splices_only_masked_rows(self) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        # tokens: text, boi, img, img, eoi, text
        tokens = [10, 5, 99, 99, 6, 11]
        runner.encoder_cache.add_request(
            "req-0", [_boi_eoi_feature("img-0", offset=1, num_embeds=2)]
        )
        _put_encode(runner, "img-0", hidden_states=mx.ones((2, adapter.hidden_size)))
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[
                _mm_prefill("req-0", token_ids=tokens, prompt_len=6, full_prompt=tokens)
            ],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        call = adapter.call_lm_calls[0]
        assert call["visual_pos_masks"].tolist() == [
            [False, False, True, True, False, False]
        ]
        embeds = call["inputs_embeds"]
        ones = mx.ones(adapter.hidden_size, dtype=mx.float32)
        zeros = mx.zeros(adapter.hidden_size, dtype=mx.float32)
        assert mx.allclose(embeds[0, 2], ones).item()
        assert mx.allclose(embeds[0, 3], ones).item()
        assert mx.allclose(embeds[0, 1], zeros).item()  # boi keeps its text embedding
        assert mx.allclose(embeds[0, 4], zeros).item()  # eoi keeps its text embedding

    def test_two_is_embed_features_in_one_chunk_splice_independently(self) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        # text, boi, img, img, eoi, boi, img, img, eoi, text
        tokens = [10, 5, 99, 99, 6, 5, 99, 99, 6, 11]
        runner.encoder_cache.add_request(
            "req-0",
            [
                _boi_eoi_feature("img-0", offset=1, num_embeds=2),
                _boi_eoi_feature("img-1", offset=5, num_embeds=2),
            ],
        )
        _put_encode(
            runner, "img-0", hidden_states=mx.full((2, adapter.hidden_size), 1.0)
        )
        _put_encode(
            runner, "img-1", hidden_states=mx.full((2, adapter.hidden_size), 2.0)
        )
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[
                _mm_prefill(
                    "req-0", token_ids=tokens, prompt_len=10, full_prompt=tokens
                )
            ],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        call = adapter.call_lm_calls[0]
        assert call["visual_pos_masks"].tolist() == [
            [False, False, True, True, False, False, True, True, False, False]
        ]
        embeds = call["inputs_embeds"]
        ones = mx.full((adapter.hidden_size,), 1.0, dtype=mx.float32)
        twos = mx.full((adapter.hidden_size,), 2.0, dtype=mx.float32)
        assert mx.allclose(embeds[0, 2], ones).item()
        assert mx.allclose(embeds[0, 3], ones).item()
        assert mx.allclose(embeds[0, 6], twos).item()
        assert mx.allclose(embeds[0, 7], twos).item()

    def test_chunk_with_only_boi_skips_the_feature(self) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        tokens = [10, 5, 99, 99, 6, 11]
        runner.encoder_cache.add_request(
            "req-0", [_boi_eoi_feature("img-0", offset=1, num_embeds=2)]
        )
        _put_encode(runner, "img-0", hidden_states=mx.ones((2, adapter.hidden_size)))
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        # First chunk: [text, boi] -- the feature overlaps but carries no embeds.
        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[
                _mm_prefill(
                    "req-0",
                    token_ids=tokens[:2],
                    prompt_len=None,
                    start_pos=0,
                    full_prompt=tokens,
                )
            ],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )
        call = adapter.call_lm_calls[-1]
        assert call["visual_pos_masks"].tolist() == [[False, False]]
        assert mx.allclose(
            call["inputs_embeds"], mx.zeros((1, 2, adapter.hidden_size))
        ).item()

    def test_second_chunk_takes_remaining_rows_and_eoi_stays_text(self) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        tokens = [10, 5, 99, 99, 6, 11]
        runner.encoder_cache.add_request(
            "req-0", [_boi_eoi_feature("img-0", offset=1, num_embeds=2)]
        )
        rows = mx.array([[1.0] * adapter.hidden_size, [2.0] * adapter.hidden_size])
        _put_encode(runner, "img-0", hidden_states=rows)
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        # Second chunk: [img, img, eoi, text] starting at position 2.
        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[
                _mm_prefill(
                    "req-0",
                    token_ids=tokens[2:],
                    prompt_len=6,
                    start_pos=2,
                    full_prompt=tokens,
                )
            ],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )
        call = adapter.call_lm_calls[-1]
        assert call["visual_pos_masks"].tolist() == [[True, True, False, False]]
        embeds = call["inputs_embeds"]
        assert mx.allclose(embeds[0, 0], rows[0]).item()
        assert mx.allclose(embeds[0, 1], rows[1]).item()
        assert mx.allclose(
            embeds[0, 2], mx.zeros(adapter.hidden_size, dtype=mx.float32)
        ).item()


class TestTextOnlyRoutingForExplicitPositionsAdapter:
    """``requires_explicit_positions`` adapters (PaddleOCR-VL) route
    text-only batches through the mm forward so the LM always receives
    runner-built position_ids instead of re-deriving them from the
    zero-offset paged caches."""

    def test_text_only_prefill_routes_through_call_lm_with_positions(self) -> None:
        adapter = _MmAdapter()
        adapter.requires_explicit_positions = True
        runner = _runner(adapter)
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )
        prefill = _mm_prefill(
            "req-text",
            token_ids=[7, 8, 9],
            prompt_len=3,
            start_pos=0,
            full_prompt=[7, 8, 9],
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        assert len(adapter.call_lm_calls) == 1
        call = adapter.call_lm_calls[0]
        # Explicit absolute arange — not model-derived positions.
        assert call["position_ids"].tolist() == [[[0, 1, 2]]] * 3
        assert call["visual_pos_masks"].tolist() == [[False, False, False]]
        assert call["deepstack_visual_embeds"] is None

    def test_text_only_decode_positions_use_cache_start_pos(self) -> None:
        adapter = _MmAdapter()
        adapter.requires_explicit_positions = True
        runner = _runner(adapter)
        # Text-only request: no mrope delta stashed.
        state = RequestState(
            token_ids=[1, 2, 3, 4, 5, 6],
            prompt_len=5,
            sampling_params=SamplingParams(),
            mrope_position_delta=None,
        )
        runner._request_states["req-text"] = state
        segment = PagedDecodeSegment(
            req_id="req-text",
            input_token_ids=(6,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=5,
            block_ids=((0,),),
        )
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=(segment,)
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[],
            decode_reqs=[("req-text", state)],
            scheduler_output=_scheduler_output(),
        )

        call = adapter.call_lm_calls[0]
        # Decode position = absolute cache_start_pos — exactly what the
        # model-level re-derivation would have gotten wrong (position 0).
        assert call["position_ids"].tolist() == [[[5]]] * 3

    def test_text_only_batch_stays_on_text_path_without_flag(self) -> None:
        adapter = _MmAdapter()  # requires_explicit_positions = False
        runner = _runner(adapter)
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )
        runner._target_forward = MagicMock(
            return_value=MagicMock(
                logits=mx.zeros((1, 3, adapter.vocab_size), dtype=mx.float32),
                hidden_states=None,
            )
        )
        prefill = _mm_prefill(
            "req-text",
            token_ids=[7, 8, 9],
            prompt_len=3,
            start_pos=0,
            full_prompt=[7, 8, 9],
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        assert adapter.call_lm_calls == []
        runner._target_forward.assert_called_once()


class TestMmDecodeSegmentPositions:
    def test_decode_positions_use_cache_start_pos_plus_delta(self) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        # State carries delta = -3; cache_start_pos = 5, n=1 →
        # M-RoPE position = [5 + -3] = [2], tiled across 3 sections.
        state = RequestState(
            token_ids=[1, 2, 3, 4, 5, 6],
            prompt_len=5,
            sampling_params=SamplingParams(),
            mrope_position_delta=-3,
        )
        runner._request_states["req-mm"] = state

        segment = PagedDecodeSegment(
            req_id="req-mm",
            input_token_ids=(6,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=5,
            block_ids=((0,),),
        )
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=(segment,)
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[],
            decode_reqs=[("req-mm", state)],
            scheduler_output=_scheduler_output(),
        )

        call = adapter.call_lm_calls[0]
        assert call["position_ids"].shape == (3, 1, 1)
        assert call["position_ids"].tolist() == [[[2]], [[2]], [[2]]]
        # No visual mask positions on a decode token.
        assert call["visual_pos_masks"].tolist() == [[False]]

    def test_deferred_token_reaches_the_mm_forward(self) -> None:
        # Step k+1 is built while step k's token is still a placeholder on the
        # host. The mm forward must read the lazy token, at the next position.
        adapter = _MmAdapter()
        runner = _runner(adapter)
        state = RequestState(
            token_ids=[1, 2, 3, 4, 5, 6],
            prompt_len=5,
            sampling_params=SamplingParams(temperature=0.0),
            generated_tokens=1,
            mrope_position_delta=-3,
        )
        runner._request_states["req-mm"] = state

        for cache_start_pos in (5, 6):
            runner._decode_pipeline.begin_step(
                PipelineGateDecision(eligible=True, reason="eligible")
            )
            segment = PagedDecodeSegment(
                req_id="req-mm",
                input_token_ids=(state.token_ids[-1],),
                start_row=0,
                num_query_tokens=1,
                draft_token_ids=(),
                cache_start_pos=cache_start_pos,
                block_ids=((0,),),
            )
            runner._spec_decode_controller.build_decode_segments = MagicMock(
                return_value=(segment,)
            )
            runner._start_paged_forward(
                batch=_ExecutionBatch(),
                prefill_reqs=[],
                decode_reqs=[("req-mm", state)],
                scheduler_output=_scheduler_output(),
            )
            if cache_start_pos == 5:
                runner._submit_deferred_decode_sample()

        assert state.token_ids[-1] == PENDING_TOKEN_PLACEHOLDER
        deferred_call = adapter.call_lm_calls[1]
        # The fake adapter returns zero logits, so argmax is token 0.
        assert deferred_call["input_ids"].tolist() == [[0]]
        assert deferred_call["position_ids"].tolist() == [[[3]], [[3]], [[3]]]

    @pytest.mark.parametrize("drafted", ["mm", "text", "forced"])
    def test_mm_step_neither_verifies_nor_proposes_drafts(self, drafted: str) -> None:
        """The mm forward cannot verify a window, whoever owns the drafts."""
        adapter = _MmAdapter()
        adapter.requires_explicit_positions = drafted == "forced"
        runner = _runner(adapter)
        runner._spec_decode_controller = SpeculativeDecodeController()
        runner._drafter = MagicMock()
        state = RequestState(
            token_ids=[1, 2, 3, 4, 5, 6],
            prompt_len=5,
            sampling_params=SamplingParams(temperature=0.0),
            mrope_position_delta=-3 if drafted == "mm" else None,
            block_ids=[[0]],
        )
        runner._request_states["req"] = state
        prefill_reqs = []
        if drafted == "text":
            runner.encoder_cache.add_request(
                "req-mm", [_feature("img-0", offset=0, length=2)]
            )
            _put_encode(
                runner, "img-0", hidden_states=mx.ones((2, adapter.hidden_size))
            )
            prefill_reqs = [
                _mm_prefill(
                    "req-mm", token_ids=[99, 99], prompt_len=2, full_prompt=[99, 99]
                )
            ]
        scheduler_output = _scheduler_output()
        scheduler_output.scheduled_spec_decode_tokens = {"req": [100, 101, 102]}
        scheduler_output.num_scheduled_tokens = {"req": 4}
        scheduler_output.num_spec_tokens_to_schedule = 3
        scheduler_output.has_structured_output_requests = False
        batch = _ExecutionBatch()
        batch.paged_decode_reqs = [("req", state)]
        for prefill in prefill_reqs:
            admit_prefill_request(runner, prefill)
            batch.paged_prefill_entries.append(
                _PendingPrefillEntry(
                    output_idx=batch.add_output(prefill.req_id, []),
                    prefill=prefill,
                    result_mode="final",
                )
            )

        runner._start_paged_forward(
            batch=batch,
            prefill_reqs=prefill_reqs,
            decode_reqs=[("req", state)],
            scheduler_output=scheduler_output,
        )

        (segment,) = runner._execute_model_state.decode_segments
        assert segment.draft_token_ids == ()
        prompt = [99, 99] if prefill_reqs else []
        assert adapter.call_lm_calls[0]["input_ids"].tolist() == [[6, *prompt]]

        runner._sample_paged_batch()

        assert len(state.token_ids) == 7
        assert runner._drafter.propose.call_args.args[0].num_speculative_tokens == 0


class TestMixedMmAndText:
    def test_text_prefill_alongside_mm_prefill_gets_none_segment_positions(
        self,
    ) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        features = [_feature("img-0", offset=0, length=2)]
        runner.encoder_cache.add_request("req-mm", features)
        _put_encode(runner, "img-0", hidden_states=mx.ones((2, adapter.hidden_size)))
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        captured_ctx: dict[str, Any] = {}

        original_call_lm = adapter.call_lm

        def capturing_call_lm(*args, **kwargs):
            ctx = get_context()
            captured_ctx["segment_positions"] = list(ctx.segment_positions)
            captured_ctx["cu_seqlens"] = list(ctx.cu_seqlens)
            return original_call_lm(*args, **kwargs)

        adapter.call_lm = capturing_call_lm  # type: ignore[method-assign]

        mm_prefill = _mm_prefill(
            "req-mm",
            token_ids=[99, 99],
            prompt_len=2,
            start_pos=0,
            full_prompt=[99, 99],
        )
        text_prefill = PrefillRequest(
            req_id="req-text",
            token_ids=[1, 2, 3],
            block_ids=[[1]],
            prompt_len=3,
            start_pos=0,
            full_prompt_token_ids=None,
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[mm_prefill, text_prefill],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        seg_positions = captured_ctx["segment_positions"]
        cu_seqlens = captured_ctx["cu_seqlens"]
        # Two prefill segments: mm first, then text.
        assert len(seg_positions) == 2
        # ``apply_packed_rope`` iterates ``range(len(cu_seqlens) - 1)`` and
        # indexes ``segment_positions[i]``; these two must stay in lockstep
        # or M-RoPE positions slip onto the wrong segment.
        assert len(seg_positions) == len(cu_seqlens) - 1
        # mm segment: caller-supplied positions (shape (3, 1, 2)).
        assert seg_positions[0] is not None
        assert seg_positions[0].shape == (3, 1, 2)
        # text segment: None so attention falls back to int-offset arange.
        assert seg_positions[1] is None


class TestDeepstackPerChunkSlice:
    def test_deepstack_concat_across_features_uses_chunk_slice(self) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        # Two features, both spanning length 2 within a single chunk.
        # Feature A at offset 1, feature B at offset 5.  Each carries one
        # deepstack layer with distinct values so we can verify the
        # per-feature concat order and slicing.
        features = [
            _feature("img-A", offset=1, length=2),
            _feature("img-B", offset=5, length=2),
        ]
        runner.encoder_cache.add_request("req-0", features)
        _put_encode(
            runner,
            "img-A",
            hidden_states=mx.zeros((2, adapter.hidden_size)),
            deepstack=[mx.array([[1.0, 1.0], [2.0, 2.0]])],
        )
        _put_encode(
            runner,
            "img-B",
            hidden_states=mx.zeros((2, adapter.hidden_size)),
            deepstack=[mx.array([[3.0, 3.0], [4.0, 4.0]])],
        )
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        prefill = _mm_prefill(
            "req-0",
            token_ids=[0, 99, 99, 0, 0, 99, 99, 0],
            prompt_len=8,
            start_pos=0,
            full_prompt=[0, 99, 99, 0, 0, 99, 99, 0],
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        call = adapter.call_lm_calls[0]
        ds = call["deepstack_visual_embeds"]
        assert ds is not None
        assert len(ds) == 1
        # Layer 0: A's two rows then B's two rows in offset order.
        assert mx.allclose(
            ds[0],
            mx.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]),
        ).item()


class TestMmPrefillDeltaRoundTrip:
    """``_start_paged_forward`` → ``_sample_paged_batch`` round-trip.

    The mm prefill's ``mrope_position_delta`` must land on the admitted
    ``RequestState`` so the next paged round routes through the mm
    decode path; otherwise the next round would treat the request as
    text-only and produce wrong M-RoPE positions.
    """

    def _patch_sampling(self, monkeypatch, prefill_tokens, decode_tokens):
        import vllm_metal.v1.model_runner as mr
        from vllm_metal.v1.sampling_batch import _SamplingResult

        monkeypatch.setattr(
            mr,
            "sample_prefill_tokens",
            lambda *a, **kw: _SamplingResult(prefill_tokens, None),
        )
        monkeypatch.setattr(
            mr,
            "sample_decode_tokens",
            lambda *a, **kw: _SamplingResult(decode_tokens, None),
        )

    @pytest.mark.parametrize("start_pos", [0, 1], ids=["first_chunk", "continuation"])
    def test_mm_prefill_writes_delta_to_request_state(
        self, monkeypatch, start_pos
    ) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        features = [_feature("img-0", offset=0, length=1)]
        runner.encoder_cache.add_request("req-0", features)
        _put_encode(runner, "img-0", hidden_states=mx.ones((1, adapter.hidden_size)))
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        prompt = [99, 11]
        prefill = _mm_prefill(
            "req-0",
            token_ids=prompt[start_pos:],
            prompt_len=len(prompt),
            start_pos=start_pos,
            full_prompt=prompt,
        )

        # Use the runner's real ExecutionBatch path so the postprocess
        # iterates ``paged_prefill_entries``.
        from vllm_metal.v1.model_runner import (
            _ExecutionBatch,
            _PendingPrefillEntry,
        )

        batch = _ExecutionBatch()
        entry = _PendingPrefillEntry(
            output_idx=batch.add_output("req-0", []),
            prefill=prefill,
            result_mode="final",
        )
        batch.paged_prefill_entries.append(entry)

        admit_prefill_request(runner, prefill)

        runner._start_paged_forward(
            batch=batch,
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        # mm_prefill_deltas stashed on _PagedForwardState.
        state = runner._execute_model_state
        assert state is not None
        assert state.mm_prefill_deltas == {"req-0": -2}

        # Run _sample_paged_batch to drive postprocess; patch sampling
        # to bypass the real sampler stack.
        self._patch_sampling(monkeypatch, prefill_tokens=[42], decode_tokens=[])
        runner._sample_paged_batch()

        new_state = runner._request_states["req-0"]
        assert new_state.mrope_position_delta == -2
        # Sanity: token_ids = full_prompt + [next_token]
        assert new_state.token_ids == [99, 11, 42]


class TestEncoderSuppliedPositions:
    def test_encoder_positions_replace_the_placeholder_and_the_delta(self) -> None:
        """A pruned video's encode result carries its own positions: they
        follow the token before the placeholder, and the delta is recomputed."""
        adapter = _MmAdapter()
        runner = _runner(adapter)
        features = [_feature("vid-0", offset=1, length=3)]
        runner.encoder_cache.add_request("req-0", features)
        runner.encoder_cache.encoder_outputs["vid-0"] = Qwen3VLVisionEncodeResult(
            hidden_states=mx.ones((3, adapter.hidden_size)),
            deepstack_visual_embeds=None,
            mrope_positions=mx.array([[0, 0, 4], [0, 1, 4], [0, 1, 4]]),
        )
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )
        prompt = [10, 99, 99, 99, 11]
        prefill = _mm_prefill(
            "req-0", token_ids=prompt, prompt_len=len(prompt), full_prompt=prompt
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        (call,) = adapter.call_lm_calls
        assert call["position_ids"][:, 0, :].tolist() == [
            [0, 1, 1, 5, 4],
            [0, 1, 2, 5, 4],
            [0, 1, 2, 5, 4],
        ]
        state = runner._execute_model_state
        assert state is not None
        assert state.mm_prefill_deltas == {"req-0": 6 - len(prompt)}

    def test_a_pruned_video_split_across_two_chunks_keeps_its_positions(
        self,
    ) -> None:
        """Chunked prefill: each chunk takes its slice of the placed positions
        and of the kept rows, and both chunks report the same delta."""
        adapter = _MmAdapter()
        runner = _runner(adapter)
        features = [_feature("vid-0", offset=1, length=4)]
        runner.encoder_cache.add_request("req-0", features)
        hidden = mx.array([[float(i + 10)] * adapter.hidden_size for i in range(4)])
        runner.encoder_cache.encoder_outputs["vid-0"] = Qwen3VLVisionEncodeResult(
            hidden_states=hidden,
            deepstack_visual_embeds=None,
            mrope_positions=mx.array([[0, 0, 4, 4], [0, 1, 0, 1], [0, 0, 1, 1]]),
        )
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )
        prompt = [10, 99, 99, 99, 99, 11, 12]
        # The token before the video sits at 0, so the video counts from 1;
        # the text after it keeps the prompt layout (5, 6).
        expected = [
            [0, 1, 1, 5, 5, 5, 6],
            [0, 1, 2, 1, 2, 5, 6],
            [0, 1, 1, 2, 2, 5, 6],
        ]
        expected_delta = 6 + 1 - len(prompt)

        chunks = [(0, 3), (3, 4)]
        deltas = []
        for start, length in chunks:
            runner._start_paged_forward(
                batch=MagicMock(),
                prefill_reqs=[
                    _mm_prefill(
                        "req-0",
                        token_ids=prompt[start : start + length],
                        prompt_len=len(prompt),
                        start_pos=start,
                        full_prompt=prompt,
                    )
                ],
                decode_reqs=[],
                scheduler_output=_scheduler_output(),
            )
            state = runner._execute_model_state
            assert state is not None
            deltas.append(state.mm_prefill_deltas["req-0"])

        first, second = adapter.call_lm_calls
        assert first["position_ids"][:, 0, :].tolist() == [row[:3] for row in expected]
        assert second["position_ids"][:, 0, :].tolist() == [row[3:] for row in expected]
        # Kept rows 0-1 land in the first chunk, rows 2-3 in the second.
        assert first["visual_pos_masks"].tolist() == [[False, True, True]]
        assert second["visual_pos_masks"].tolist() == [[True, True, False, False]]
        for call, chunk_rows, feature_rows in (
            (first, (1, 2), (0, 1)),
            (second, (0, 1), (2, 3)),
        ):
            for chunk_row, feature_row in zip(chunk_rows, feature_rows, strict=True):
                assert mx.allclose(
                    call["inputs_embeds"][0, chunk_row],
                    mx.full(
                        (adapter.hidden_size,),
                        float(feature_row + 10),
                        dtype=mx.float32,
                    ),
                ).item()
        assert deltas == [expected_delta, expected_delta]


class TestMmPrefillFullPromptRequired:
    def test_raises_when_full_prompt_missing(self) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        features = [_feature("img-0", offset=0, length=1)]
        runner.encoder_cache.add_request("req-0", features)
        _put_encode(runner, "img-0", hidden_states=mx.ones((1, adapter.hidden_size)))
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        prefill = _mm_prefill(
            "req-0",
            token_ids=[99],
            prompt_len=1,
            start_pos=0,
            full_prompt=None,  # missing!
        )

        with pytest.raises(RuntimeError, match="full_prompt_token_ids"):
            runner._start_paged_forward(
                batch=MagicMock(),
                prefill_reqs=[prefill],
                decode_reqs=[],
                scheduler_output=_scheduler_output(),
            )


class TestMmIdentifierFlowsEncoderToCallLm:
    """Prove the encoder→cache→paged-forward chain uses the same identifier.

    Avoids stubbing ``_start_paged_forward`` or pre-seeding the encoder
    cache: ``_run_vision_encoders`` populates ``encoder_outputs`` via the
    adapter's real ``encode_multimodal`` keyed by ``feature.identifier``,
    and the immediately-following paged forward looks the result back up
    by the same identifier and splices its ``hidden_states`` into the
    ``inputs_embeds`` payload passed to ``adapter.call_lm``.
    """

    def test_paged_forward_consumes_encoder_output_by_identifier(self) -> None:
        adapter = _MmAdapter()
        runner = _runner(adapter)
        features = [_feature("img-0", offset=1, length=2)]
        runner.encoder_cache.add_request("req-0", features)
        sentinel = mx.array(
            [[float(11)] * adapter.hidden_size, [float(22)] * adapter.hidden_size],
            dtype=mx.float32,
        )
        adapter.queue_encode_output(
            "img-0",
            Qwen3VLVisionEncodeResult(
                hidden_states=sentinel,
                deepstack_visual_embeds=None,
            ),
        )
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        # Step 1: encoder dispatch populates encoder_outputs by identifier.
        runner._run_vision_encoders({"req-0": [0]})

        assert adapter.encode_calls == [features]
        stored = runner.encoder_cache.encoder_outputs["img-0"]
        assert mx.allclose(stored.hidden_states, sentinel).item()

        # Step 2: paged forward picks the same identifier out of the cache
        # and splices its hidden_states into the call_lm inputs_embeds.
        prefill = _mm_prefill(
            "req-0",
            token_ids=[10, 99, 99, 11],
            prompt_len=4,
            start_pos=0,
            full_prompt=[10, 99, 99, 11],
        )
        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        assert len(adapter.call_lm_calls) == 1
        embeds = adapter.call_lm_calls[0]["inputs_embeds"]
        # Placeholder rows at offsets 1, 2 carry the encoder output rows.
        assert mx.allclose(embeds[0, 1], sentinel[0]).item()
        assert mx.allclose(embeds[0, 2], sentinel[1]).item()


class _SequentialPositionsAdapter(_MmAdapter):
    """Adapter whose language model derives RoPE from ``ctx.offsets``."""

    supplies_segment_positions = False


class TestSegmentPositionsOptOut:
    def _captured_segment_positions(self, adapter: _MmAdapter) -> Any:
        runner = _runner(adapter)
        runner.encoder_cache.add_request(
            "req-0", [_feature("img-0", offset=1, length=2)]
        )
        _put_encode(runner, "img-0", hidden_states=mx.ones((2, adapter.hidden_size)))
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )
        captured: dict[str, Any] = {}
        original_call_lm = adapter.call_lm

        def _call_lm(*args: Any, **kwargs: Any) -> Any:
            ctx = get_context()
            captured["segment_positions"] = (
                None if ctx is None else ctx.segment_positions
            )
            return original_call_lm(*args, **kwargs)

        adapter.call_lm = _call_lm  # type: ignore[method-assign]
        prefill = _mm_prefill(
            "req-0",
            token_ids=[10, 99, 99, 11],
            prompt_len=4,
            full_prompt=[10, 99, 99, 11],
        )
        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )
        assert "segment_positions" in captured
        return captured["segment_positions"]

    def test_opt_out_leaves_context_positions_none(self) -> None:
        assert self._captured_segment_positions(_SequentialPositionsAdapter()) is None

    def test_default_adapter_still_supplies_positions(self) -> None:
        positions = self._captured_segment_positions(_MmAdapter())
        assert isinstance(positions, list)
        assert len(positions) == 1
        assert positions[0].shape == (3, 1, 4)


class _HiddenStatesAdapter(_MmAdapter):
    """Adapter whose LM can stop before the head; row ``r`` holds ``r``."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden_calls: list[mx.array] = []

    def text_model(self) -> Any:
        return SimpleNamespace(
            compute_logits=lambda h: h[..., :1] * mx.ones((self.vocab_size,))
        )

    def call_lm_hidden_states(
        self, input_ids: mx.array, *args: Any, **kwargs: Any
    ) -> mx.array:
        self.hidden_calls.append(input_ids)
        seq_len = input_ids.shape[1]
        rows = mx.arange(seq_len, dtype=mx.float32)[None, :, None]
        return mx.broadcast_to(rows, (1, seq_len, self.hidden_size))


class TestMmSelectiveLogits:
    @pytest.mark.parametrize(
        ("selective", "adapter_cls", "prompt_logprobs", "selects"),
        [
            (True, _HiddenStatesAdapter, False, True),
            (False, _HiddenStatesAdapter, False, False),
            (True, _MmAdapter, False, False),
            (True, _HiddenStatesAdapter, True, False),
        ],
        ids=["selects", "selection_unsupported", "no_hidden_states", "prompt_logprobs"],
    )
    def test_mm_prefill_projects_only_the_sampled_row_when_allowed(
        self,
        selective: bool,
        adapter_cls: type[_MmAdapter],
        prompt_logprobs: bool,
        selects: bool,
    ) -> None:
        adapter = adapter_cls()
        runner = _runner(adapter)
        runner._selective_logits_supported = selective
        if prompt_logprobs:
            runner._prompt_logprobs_tracker.register("req-0", 1)
        runner.encoder_cache.add_request(
            "req-0", [_feature("img-0", offset=1, length=2)]
        )
        _put_encode(runner, "img-0", hidden_states=mx.ones((2, adapter.hidden_size)))
        runner._spec_decode_controller.build_decode_segments = MagicMock(
            return_value=()
        )

        runner._start_paged_forward(
            batch=MagicMock(),
            prefill_reqs=[
                _mm_prefill(
                    "req-0",
                    token_ids=[10, 99, 99, 11],
                    prompt_len=4,
                    full_prompt=[10, 99, 99, 11],
                )
            ],
            decode_reqs=[],
            scheduler_output=_scheduler_output(),
        )

        state = runner._execute_model_state
        assert len(getattr(adapter, "hidden_calls", [])) == int(selects)
        assert len(adapter.call_lm_calls) == int(not selects)
        if selects:
            assert state.logits_cu_seqlens == [0, 1]
            assert state.logits[0, :, 0].tolist() == [3.0]
        else:
            assert state.logits_cu_seqlens == [0, 4]
            assert state.logits.shape == (1, 4, adapter.vocab_size)
