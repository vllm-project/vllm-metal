# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the sleep-level-2 weight ownership map."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten

from vllm_metal.v1.model_lifecycle import ModelLifecycle


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 4)


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.block = _Block()
        # Private derived state, like MiniCPM3's rope._freqs.
        self._freqs = mx.ones((4,))


def _model_with(value: float) -> _TinyModel:
    model = _TinyModel()
    for module in (model.linear, model.block.a, model.block.b):
        module.weight = mx.full((4, 4), value)
        module.bias = mx.full((4,), value)
    mx.eval(model.parameters())
    return model


def _lifecycle(model: nn.Module) -> ModelLifecycle:
    runner = SimpleNamespace(_is_pooling=False, _forward_model=model)
    lifecycle = ModelLifecycle(runner, None)  # type: ignore[arg-type]
    lifecycle._resolved_model_path = Path("/tmp/fake-checkpoint")
    lifecycle._sleep_reload_path = Path("/tmp/fake-checkpoint")
    return lifecycle


def test_resolved_path_without_sleep_reload_path_rejects_level_2() -> None:
    lifecycle = _lifecycle(_model_with(1.0))
    # AWQ and mlx-vlm loaders can set the resolved path without providing an
    # mlx_lm-reloadable checkpoint, so that path alone must not enable level 2.
    lifecycle._sleep_reload_path = None

    lifecycle.record_weight_owners()

    assert lifecycle.resolved_model_path is not None
    assert lifecycle.sleep_reload_path is None
    assert lifecycle.has_weight_owners is False
    with pytest.raises(NotImplementedError, match="ownership map"):
        lifecycle.release_weights()
    with pytest.raises(NotImplementedError, match="checkpoint path"):
        lifecycle.reload_weights()


def test_record_release_reload(monkeypatch) -> None:
    model = _model_with(1.0)
    lifecycle = _lifecycle(model)

    lifecycle.record_weight_owners()
    assert set(lifecycle._weight_owners) == {
        "linear.weight",
        "linear.bias",
        "block.a.weight",
        "block.a.bias",
        "block.b.weight",
        "block.b.bias",
    }
    assert "_freqs" not in lifecycle._weight_owners

    lifecycle.release_weights()
    assert tree_flatten(model.parameters()) == []
    assert model._freqs is not None

    fresh = _model_with(2.0)
    monkeypatch.setattr(
        "vllm_metal.v1.model_lifecycle.mlx_lm_load_model",
        lambda path, lazy=False: (fresh, {}),
    )
    monkeypatch.setattr(
        "vllm_metal.v1.model_lifecycle._mlx_lm_compatible_model_path",
        lambda path: nullcontext(path),
    )

    lifecycle.reload_weights()

    restored = dict(tree_flatten(model.parameters()))
    assert set(restored) == set(lifecycle._weight_owners)
    for value in restored.values():
        np.testing.assert_array_equal(np.array(value), np.full(value.shape, 2.0))


class _InnerWrapper(nn.Module):
    """Mirror the vLLM attention/MLA wrappers' hidden ``_inner`` child."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)


def test_release_and_reload_through_hidden_inner(monkeypatch) -> None:
    model = _model_with(1.0)
    lifecycle = _lifecycle(model)
    lifecycle.record_weight_owners()
    original = model.linear
    model.linear = _InnerWrapper(original)

    lifecycle.release_weights()
    assert tree_flatten(model.parameters()) == []

    fresh = _model_with(2.0)
    monkeypatch.setattr(
        "vllm_metal.v1.model_lifecycle.mlx_lm_load_model",
        lambda path, lazy=False: (fresh, {}),
    )
    monkeypatch.setattr(
        "vllm_metal.v1.model_lifecycle._mlx_lm_compatible_model_path",
        lambda path: nullcontext(path),
    )

    lifecycle.reload_weights()
    np.testing.assert_array_equal(
        np.array(model.linear._inner.weight), np.full((4, 4), 2.0)
    )


def _support_runner(
    *,
    method: str | None = None,
    drafter: bool = False,
    lora: bool = False,
    vlm: bool = False,
    mapped: bool = True,
):
    from vllm_metal.v1.model_runner import MetalModelRunner

    runner = MetalModelRunner.__new__(MetalModelRunner)
    runner._is_pooling = False
    runner._is_vlm = vlm
    runner.pp = None
    runner._diffusion = None
    runner._drafter = object() if drafter else None
    runner._expert_store = None
    runner._lora = SimpleNamespace(enabled=lora)
    runner._model_lifecycle = SimpleNamespace(
        resolved_model_path=Path("/tmp/fake-checkpoint") if mapped else None,
        sleep_reload_path=Path("/tmp/fake-checkpoint") if mapped else None,
        has_weight_owners=mapped,
        weights_match_checkpoint=lambda: True,
    )
    runner.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(method=method) if method else None
    )
    return runner


def test_sleep_level_2_support_gate() -> None:
    assert _support_runner().supports_sleep_level_2() is True
    assert (
        _support_runner(method="ngram", drafter=True).supports_sleep_level_2() is True
    )
    assert (
        _support_runner(method="draft_model", drafter=True).supports_sleep_level_2()
        is False
    )
    assert _support_runner(lora=True).supports_sleep_level_2() is False
    assert _support_runner(vlm=True).supports_sleep_level_2() is False
    assert _support_runner(mapped=False).supports_sleep_level_2() is False
    # AWQ and MLX-VLM loads also resolve a checkpoint path; only the mlx_lm
    # loader records a sleep-reload path, so the gate must key on that one.
    resolved_only = _support_runner()
    resolved_only._model_lifecycle.sleep_reload_path = None
    assert resolved_only.supports_sleep_level_2() is False


def test_release_without_a_map_fails() -> None:
    lifecycle = _lifecycle(_model_with(1.0))
    try:
        lifecycle.release_weights()
    except NotImplementedError:
        pass
    else:
        raise AssertionError("release_weights must reject a missing map")


def _fake_load(monkeypatch, fresh: nn.Module) -> None:
    monkeypatch.setattr(
        "vllm_metal.v1.model_lifecycle.mlx_lm_load_model",
        lambda path, lazy=False: (fresh, {}),
    )
    monkeypatch.setattr(
        "vllm_metal.v1.model_lifecycle._mlx_lm_compatible_model_path",
        lambda path: nullcontext(path),
    )


def _loader_lifecycle() -> ModelLifecycle:
    """A fresh lifecycle: no checkpoint paths recorded yet."""
    runner = SimpleNamespace(_is_pooling=False, _forward_model=None)
    return ModelLifecycle(runner, None)  # type: ignore[arg-type]


def test_mlx_lm_loader_sets_sleep_reload_path(monkeypatch) -> None:
    lifecycle = _loader_lifecycle()
    path = Path("/tmp/fake-checkpoint")
    monkeypatch.setattr(
        "vllm_metal.v1.model_lifecycle.resolve_mlx_lm_model_path",
        lambda *args, **kwargs: path,
    )
    _fake_load(monkeypatch, _model_with(2.0))

    lifecycle._load_mlx_lm_text_model("fake-model")

    assert lifecycle.resolved_model_path == path
    assert lifecycle.sleep_reload_path == path


def test_awq_loader_does_not_set_sleep_reload_path(monkeypatch) -> None:
    lifecycle = _loader_lifecycle()
    path = Path("/tmp/fake-checkpoint")
    monkeypatch.setattr(
        "vllm_metal.v1.model_lifecycle.resolve_mlx_lm_model_path",
        lambda *args, **kwargs: path,
    )
    monkeypatch.setattr(
        "vllm_metal.v1.model_lifecycle._mlx_lm_compatible_model_path",
        lambda path: nullcontext(path),
    )
    loader = SimpleNamespace(load=lambda *args, **kwargs: _model_with(2.0))

    lifecycle._load_awq_text_model("fake-model", loader)

    assert lifecycle.resolved_model_path == path
    assert lifecycle.sleep_reload_path is None


def test_reload_rejects_a_changed_checkpoint_before_writing(monkeypatch) -> None:
    lifecycle = _lifecycle(_model_with(1.0))
    lifecycle.record_weight_owners()
    lifecycle.release_weights()
    fresh = _model_with(2.0)
    fresh.block.b.weight = mx.zeros((4, 5))
    _fake_load(monkeypatch, fresh)

    with pytest.raises(RuntimeError, match="block.b.weight"):
        lifecycle.reload_weights()

    # Nothing was written back, so a retry after fixing the files can work.
    assert all(v is None for v in lifecycle._current_weights().values())


def test_parameter_replaced_after_load_blocks_level_2(monkeypatch) -> None:
    model = _model_with(1.0)
    lifecycle = _lifecycle(model)
    lifecycle.record_weight_owners()
    assert lifecycle.weights_match_checkpoint()

    model.linear.weight = model.linear.weight * 2

    assert not lifecycle.weights_match_checkpoint()


def test_released_and_reloaded_weights_still_match(monkeypatch) -> None:
    lifecycle = _lifecycle(_model_with(1.0))
    lifecycle.record_weight_owners()
    lifecycle.release_weights()
    assert lifecycle.weights_match_checkpoint()

    _fake_load(monkeypatch, _model_with(2.0))
    lifecycle.reload_weights()

    assert lifecycle.weights_match_checkpoint()
