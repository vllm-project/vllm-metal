# SPDX-License-Identifier: Apache-2.0
"""Tests for YOCO fast-prefill indexing helpers."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from vllm_metal.attention.yoco import (
    build_yoco_reduced_context_from_full_metadata,
    try_enable_gemma4_yoco_fast_prefill,
)

_FAKE_GEMMA4_MODEL_ARGS = {
    "model_type": "gemma4_text",
    "num_hidden_layers": 4,
    "num_kv_shared_layers": 2,
}


def _logged_call_text(log_method: Mock) -> str:
    rendered = []
    for call in log_method.call_args_list:
        if not call.args:
            continue
        fmt = str(call.args[0])
        rendered.append(fmt % call.args[1:] if len(call.args) > 1 else fmt)
    return "\n".join(rendered)


@pytest.mark.parametrize(
    "model_args",
    [
        {"model_type": "qwen3", "num_hidden_layers": 32, "num_kv_shared_layers": 8},
        {
            "model_type": "gemma4",
            "num_hidden_layers": 42,
            "num_kv_shared_layers": 0,
        },
        {"model_type": "gemma4", "num_hidden_layers": 42},
        {
            "model_type": "gemma4",
            "num_hidden_layers": 18,
            "num_kv_shared_layers": 18,
        },
        {
            "model_type": "gemma4",
            "num_hidden_layers": "bad",
            "num_kv_shared_layers": 1,
        },
        {"num_hidden_layers": 42, "num_kv_shared_layers": 18},
    ],
)
def test_try_enable_skips_ineligible_gemma4_yoco_shape(
    model_args,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    debug = Mock()
    monkeypatch.setattr("vllm_metal.attention.yoco.logger.debug", debug)

    assert not try_enable_gemma4_yoco_fast_prefill(
        object(),
        model_args,
    )
    assert "Gemma4 YOCO fast prefill skipped" in _logged_call_text(debug)


def test_try_enable_logs_skip_at_debug(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    debug = Mock()
    monkeypatch.setattr("vllm_metal.attention.yoco.logger.debug", debug)

    assert not try_enable_gemma4_yoco_fast_prefill(
        object(),
        {
            "model_type": "qwen3",
            "num_hidden_layers": 32,
            "num_kv_shared_layers": 8,
        },
    )
    debug.assert_called_once()
    assert "model_type='qwen3' is not Gemma4" in _logged_call_text(debug)


def test_try_enable_logs_missing_num_hidden_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    debug = Mock()
    monkeypatch.setattr("vllm_metal.attention.yoco.logger.debug", debug)

    assert not try_enable_gemma4_yoco_fast_prefill(
        object(),
        {
            "model_type": "gemma4",
            "num_kv_shared_layers": 18,
        },
    )
    assert "num_hidden_layers is missing or not an int" in _logged_call_text(debug)


def test_try_enable_logs_when_not_all_layers_are_paged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    debug = Mock()
    monkeypatch.setattr("vllm_metal.attention.yoco.logger.debug", debug)

    assert not try_enable_gemma4_yoco_fast_prefill(
        object(),
        {
            "model_type": "gemma4",
            "num_hidden_layers": 4,
            "num_kv_shared_layers": 2,
        },
        num_paged_layers=3,
    )
    assert "only 3/4 layers use paged attention" in _logged_call_text(debug)


def test_reduced_context_from_full_paged_metadata() -> None:
    meta = build_yoco_reduced_context_from_full_metadata(
        slot_mapping=[
            2 * 4 + 2,
            3 * 4 + 1,
            4 * 4 + 0,
            4 * 4 + 1,
            4 * 4 + 2,
            4 * 4 + 3,
            5 * 4 + 0,
            7 * 4 + 1,
            7 * 4 + 2,
            7 * 4 + 3,
        ],
        block_tables=[
            [1, 2],
            [3],
            [4, 5],
            [6, 7, 8],
        ],
        context_lens=[7, 2, 5, 8],
        offsets=[6, 1, 0, 5],
        cu_seqlens=[0, 1, 2, 7, 10],
    )

    assert meta.selected_query_indices == [0, 1, 6, 9]
    assert meta.slot_mapping == [2 * 4 + 2, 3 * 4 + 1, 5 * 4 + 0, 7 * 4 + 3]
    assert meta.block_tables == [[1, 2], [3], [4, 5], [6, 7, 8]]
    assert meta.context_lens == [7, 2, 5, 8]
    assert meta.offsets == [6, 1, 4, 7]
    assert meta.cu_seqlens == [0, 1, 2, 3, 4]


def test_reduced_context_selects_every_row_of_verify_window() -> None:
    # A merged spec-verify window (one 3-token decode segment) must select ALL
    # of its rows for the cross-decoder — each row's logits verify one draft —
    # with the same per-row context/offset the per-token expansion produced,
    # while a plain decode and a prefill segment keep last-row selection.
    meta = build_yoco_reduced_context_from_full_metadata(
        slot_mapping=[27, 28, 29, 40, 44, 45, 46, 47, 48],
        block_tables=[[5, 6, 7], [9, 10], [11, 12]],
        context_lens=[10, 5, 5],
        offsets=[7, 4, 0],
        cu_seqlens=[0, 3, 4, 9],
        num_decode_segments=2,
    )

    assert meta.selected_query_indices == [0, 1, 2, 3, 8]
    assert meta.slot_mapping == [27, 28, 29, 40, 48]
    assert meta.block_tables == [
        [5, 6, 7],
        [5, 6, 7],
        [5, 6, 7],
        [9, 10],
        [11, 12],
    ]
    assert meta.context_lens == [8, 9, 10, 5, 5]
    assert meta.offsets == [7, 8, 9, 4, 4]
    assert meta.cu_seqlens == [0, 1, 2, 3, 4, 5]


def test_mlx_slice_assignment_writes_in_place() -> None:
    import mlx.core as mx

    h = mx.zeros((1, 5, 2), dtype=mx.float32)
    selected = mx.array([1, 3], dtype=mx.int32)
    cross_h = mx.array([[[7.0, 8.0], [9.0, 10.0]]], dtype=mx.float32)

    h[:, selected, :] = cross_h
    mx.eval(h)

    assert h[0, 0, 0].item() == 0.0
    assert h[0, 1, 0].item() == 7.0
    assert h[0, 3, 0].item() == 9.0


def test_reduced_context_from_empty_full_paged_metadata() -> None:
    meta = build_yoco_reduced_context_from_full_metadata(
        slot_mapping=[],
        block_tables=[],
        context_lens=[],
        offsets=[],
        cu_seqlens=[0],
    )

    assert meta.selected_query_indices == []
    assert meta.slot_mapping == []
    assert meta.block_tables == []
    assert meta.context_lens == []
    assert meta.offsets == []
    assert meta.cu_seqlens == [0]


def _fake_gemma4_text_model():
    """A Gemma4 text-model stand-in whose layers record what they receive."""
    from vllm_metal.attention.context import get_context

    class _Config:
        num_hidden_layers = 4
        num_kv_shared_layers = 2

    class _Layer:
        def __init__(self, layer_idx: int) -> None:
            self.layer_idx = layer_idx
            self.calls = []

        def __call__(
            self,
            h,
            mask,
            cache,
            *,
            per_layer_input=None,
            shared_kv=None,
            offset=None,
        ):
            ctx = get_context()
            self.calls.append(
                {
                    "tokens": h.shape[1],
                    "cu_seqlens": tuple(ctx.cu_seqlens),
                    "offsets": tuple(ctx.offsets),
                    "state_slot_mapping": ctx.state_slot_mapping,
                    "decode_marking": (
                        ctx.num_decode_requests,
                        ctx.num_decode_tokens,
                        ctx.max_decode_context_len,
                    ),
                    "kv_groups": (
                        tuple(
                            (
                                tuple(group.slot_mapping),
                                tuple(tuple(row) for row in group.block_tables),
                                group.block_size,
                            )
                            for group in ctx.kv_groups
                        )
                        if ctx.kv_groups is not None
                        else None
                    ),
                }
            )
            return h + (self.layer_idx + 1), (f"k{self.layer_idx}", "v"), offset

    class _TextModel:
        config = _Config()
        embed_scale = 1
        hidden_size_per_layer_input = 0

        def __init__(self) -> None:
            self.layers = [_Layer(i) for i in range(4)]
            self.previous_kvs = [0, 1, 0, 1]
            self.embed_tokens = lambda inputs: inputs
            self.norm = lambda h: h

        def _get_per_layer_inputs(self, input_ids, input_embeddings=None):
            raise AssertionError("per-layer input lookup should not run")

        def _project_per_layer_inputs(self, input_embeddings, per_layer_inputs=None):
            raise AssertionError("per-layer input projection should not run")

        def _make_masks(self, h, cache):
            return [None] * len(self.layers)

        def __call__(
            self,
            inputs=None,
            cache=None,
            input_embeddings=None,
            per_layer_inputs=None,
        ):
            return input_embeddings + 100

    return _TextModel()


def test_try_enable_gemma4_yoco_fast_prefill_reduces_shared_layer_queries() -> None:
    import mlx.core as mx

    from vllm_metal.attention.context import (
        PagedAttentionContext,
        PagedKVGroupContext,
        clear_context,
        get_context,
        set_context,
    )

    text_model = _fake_gemma4_text_model()
    top_model = type("_TopModel", (), {"model": text_model})()

    assert try_enable_gemma4_yoco_fast_prefill(
        top_model,
        _FAKE_GEMMA4_MODEL_ARGS,
        num_paged_layers=4,
    )

    inputs = mx.zeros((1, 5, 2), dtype=mx.float32)
    fallback = text_model(input_embeddings=inputs)
    mx.eval(fallback)
    assert fallback[0, 0, 0].item() == 100

    ctx = PagedAttentionContext(
        slot_mapping=[0, 1, 2, 3, 4],
        block_tables=[[0, 1]],
        context_lens=[5],
        offsets=[0],
        cu_seqlens=[0, 5],
        state_slot_mapping=[17],
        kv_groups=(
            PagedKVGroupContext(
                slot_mapping=[0, 1, 2, 3, 4],
                block_tables=[[0, 1]],
                block_size=4,
            ),
            PagedKVGroupContext(
                slot_mapping=[10, 11, 12, 13, 14],
                block_tables=[[8, 9]],
                block_size=16,
            ),
        ),
    )
    set_context(ctx)
    try:
        out = text_model(input_embeddings=inputs, cache=[object()] * 4)
        assert get_context() is ctx
    finally:
        clear_context()

    mx.eval(out)
    assert [layer.calls[0]["tokens"] for layer in text_model.layers] == [5, 5, 1, 1]
    assert text_model.layers[2].calls[0]["cu_seqlens"] == (0, 1)
    assert text_model.layers[2].calls[0]["offsets"] == (4,)
    assert text_model.layers[2].calls[0]["kv_groups"] == (
        ((4,), ((0, 1),), 4),
        ((14,), ((8, 9),), 16),
    )
    assert text_model.layers[0].calls[0]["state_slot_mapping"] == [17]
    assert text_model.layers[2].calls[0]["state_slot_mapping"] is None
    assert text_model.layers[3].calls[0]["state_slot_mapping"] is None
    assert out[0, 0, 0].item() == 3
    assert out[0, 4, 0].item() == 10


def test_yoco_fast_prefill_runs_full_forward_when_all_rows_are_consumed() -> None:
    import mlx.core as mx

    from vllm_metal.attention.context import clear_context, prepare_grouped

    text_model = _fake_gemma4_text_model()
    top_model = type("_TopModel", (), {"model": text_model})()
    inputs = mx.zeros((1, 5, 2), dtype=mx.float32)

    enabled = try_enable_gemma4_yoco_fast_prefill(
        top_model,
        _FAKE_GEMMA4_MODEL_ARGS,
        num_paged_layers=4,
    )
    prepare_grouped([], [([[0, 1]], 5, 0)], (4,), all_rows_consumed=True)
    try:
        out = text_model(input_embeddings=inputs, cache=[object()] * 4)
    finally:
        clear_context()
    mx.eval(out)

    assert enabled
    assert [layer.calls for layer in text_model.layers] == [[], [], [], []]
    assert out[0, :, 0].tolist() == [100.0] * 5


@pytest.mark.parametrize(
    ("decode_requests", "rows", "shared_marking"),
    [
        # Ordinary decode rows stay marked, so shared layers can route them
        # to the GQA decode producer like the self-decoder layers.
        ([([[0, 1]], 9), ([[2, 3]], 20)], 5, (2, 2, 21)),
        # An expanded verify window is not ordinary decode; it stays unmarked.
        ([([[0, 1]], 9, 3)], 6, (0, 0, 0)),
    ],
)
def test_yoco_shared_layers_keep_ordinary_decode_marking(
    decode_requests, rows, shared_marking
) -> None:
    import mlx.core as mx

    from vllm_metal.attention.context import (
        clear_context,
        get_context,
        prepare_grouped,
    )

    text_model = _fake_gemma4_text_model()
    top_model = type("_TopModel", (), {"model": text_model})()
    assert try_enable_gemma4_yoco_fast_prefill(
        top_model,
        _FAKE_GEMMA4_MODEL_ARGS,
        num_paged_layers=4,
    )
    prepare_grouped(decode_requests, [([[4, 5]], 3, 0)], (16,))
    try:
        full_marking = (
            get_context().num_decode_requests,
            get_context().num_decode_tokens,
            get_context().max_decode_context_len,
        )
        inputs = mx.zeros((1, rows, 2), dtype=mx.float32)
        mx.eval(text_model(input_embeddings=inputs, cache=[object()] * 4))
    finally:
        clear_context()

    assert text_model.layers[0].calls[0]["decode_marking"] == full_marking
    assert text_model.layers[2].calls[0]["decode_marking"] == shared_marking
    assert text_model.layers[3].calls[0]["decode_marking"] == shared_marking


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "slot_mapping": [],
                "block_tables": [],
                "context_lens": [],
                "offsets": [],
                "cu_seqlens": [],
            },
            "cu_seqlens must start with 0",
        ),
        (
            {
                "slot_mapping": [],
                "block_tables": [],
                "context_lens": [],
                "offsets": [],
                "cu_seqlens": [1],
            },
            "cu_seqlens must start with 0",
        ),
        (
            {
                "slot_mapping": [1],
                "block_tables": [[1]],
                "context_lens": [1],
                "offsets": [],
                "cu_seqlens": [0, 1],
            },
            "block_tables, context_lens, and offsets must match",
        ),
        (
            {
                "slot_mapping": [1, 2],
                "block_tables": [[1]],
                "context_lens": [1],
                "offsets": [0],
                "cu_seqlens": [0, 1],
            },
            "slot_mapping length must match final cu_seqlens",
        ),
        (
            {
                "slot_mapping": [],
                "block_tables": [[1]],
                "context_lens": [1],
                "offsets": [0],
                "cu_seqlens": [0, 1],
            },
            "slot_mapping shorter than cu_seqlens",
        ),
        (
            {
                "slot_mapping": [1],
                "block_tables": [[1]],
                "context_lens": [1],
                "offsets": [0],
                "cu_seqlens": [0, 0],
            },
            "cu_seqlens segments must be positive and increasing",
        ),
    ],
)
def test_reduced_context_from_full_metadata_validates_inputs(
    kwargs,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_yoco_reduced_context_from_full_metadata(**kwargs)
