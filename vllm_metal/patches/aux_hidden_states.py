# SPDX-License-Identifier: Apache-2.0
"""Auxiliary hidden-state capture for MLX backbones with native capture hooks.

Keep this bridge until the MLX model libraries expose their own auxiliary
hidden-state outputs. It observes known decoder return contracts and mlx-vlm's
``hidden_sink`` protocol while the model retains its own embedding, mask and
cache flow. Layer 0 is the first decoder's input; layer i > 0 is decoder i-1's
output before the backbone's final norm. Captures are returned as graph outputs,
never retained on the model between calls.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

import mlx.core as mx
import mlx.nn as nn

from vllm_metal.attention.patching import find_layers
from vllm_metal.v1.model_adapter import text_model_of

_Output = TypeVar("_Output")


class TargetAuxCapture(Protocol):
    """Uniform call-scoped auxiliary hidden-state capture contract."""

    layer_ids: tuple[int, ...]

    def run(
        self, forward: Callable[..., _Output], *args: Any, **kwargs: Any
    ) -> tuple[_Output, tuple[mx.array, ...]]: ...


def _tensor_output(output: mx.array) -> mx.array:
    return output


def _gemma_output(output: tuple[mx.array, Any, Any]) -> mx.array:
    # Gemma4's decoder returns (completed hidden state, shared KV, offset).
    hidden, _, _ = output
    return hidden


class _CaptureLayer(nn.Module):
    def __init__(self, inner: nn.Module, observe: Callable) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_observe", observe)
        object.__setattr__(self, "_stamp", None)
        self.sync()

    def sync(self) -> None:
        inner = self._inner
        stamp = tuple((k, id(v)) for k, v in dict.items(inner))
        if stamp != self._stamp:
            # Mirror the original entries without introducing an "inner." prefix
            # or copying weights. Refresh only if post-init patching mutated inner.
            dict.clear(self)
            dict.update(self, inner)
            object.__setattr__(self, "_stamp", stamp)
        self._no_grad = inner._no_grad
        self._training = inner.training

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, x: mx.array, *args: Any, **kwargs: Any) -> Any:
        output = self._inner(x, *args, **kwargs)
        self._observe(x, output)
        return output


class AuxHiddenStateCapture:
    """Observe selected layers of one model instance through its native forward.

    IDs follow hidden-state tuple indexing: 0 is the first decoder input
    (including embedding scaling); i > 0 is decoder i-1's output before the
    backbone's final norm. Requested order and duplicates are preserved.

    Construct after loading and transforming the model. Calls on that model
    must be serialized while this call-scoped bridge replaces selected layers.
    Compile ``run`` together with the forward, returning both logits and
    captures as graph outputs; wrapping an already-compiled forward is unsafe.
    """

    def __init__(self, model: nn.Module, layer_ids: tuple[int, ...]) -> None:
        from mlx_lm.models.gemma4_text import DecoderLayer as GemmaLayer
        from mlx_lm.models.llama import TransformerBlock as LlamaLayer
        from mlx_lm.models.qwen3 import TransformerBlock as QwenLayer

        contracts = {
            LlamaLayer: _tensor_output,
            QwenLayer: _tensor_output,
            GemmaLayer: _gemma_output,
        }
        layers = find_layers(model)
        if (
            not layers
            or not layer_ids
            or any(type(i) is not int or i < 0 or i > len(layers) for i in layer_ids)
        ):
            raise ValueError(f"Invalid auxiliary layer IDs: {layer_ids}")
        self.layer_ids = layer_ids
        self._layers = layers
        self._extractors = {}
        self._captured: dict[int, mx.array] | None = None
        self._wrappers: dict[tuple[int, int], _CaptureLayer] = {}
        for index in sorted({max(i - 1, 0) for i in layer_ids}):
            layer_type = type(layers[index])
            if layer_type not in contracts:
                raise NotImplementedError(
                    f"Auxiliary capture is not implemented for {layer_type.__module__}."
                    f"{layer_type.__name__}"
                )
            self._extractors[index] = contracts[layer_type]

    def _wrapper_for(
        self, index: int, inner: nn.Module, extract: Callable
    ) -> _CaptureLayer:
        key = (index, id(inner))
        wrapper = self._wrappers.get(key)
        if wrapper is None:

            def observe(x: mx.array, output: Any) -> None:
                captured = self._captured
                if captured is None:
                    return
                if index == 0 and 0 in self.layer_ids:
                    captured[0] = x
                if index + 1 in self.layer_ids:
                    captured[index + 1] = extract(output)

            wrapper = _CaptureLayer(inner, observe)
            self._wrappers[key] = wrapper
        else:
            wrapper.sync()
        return wrapper

    def run(
        self, forward: Callable[..., _Output], *args: Any, **kwargs: Any
    ) -> tuple[_Output, tuple[mx.array, ...]]:
        # This entire entry point may be compiled: the returned auxiliary
        # arrays then belong to the compiled outputs and remain fresh on replay.
        captured: dict[int, mx.array] = {}
        originals = {i: self._layers[i] for i in self._extractors}
        self._captured = captured
        try:
            for index, extract in self._extractors.items():
                self._layers[index] = self._wrapper_for(
                    index, originals[index], extract
                )
            output = forward(*args, **kwargs)
        finally:
            self._captured = None
            for index, original in originals.items():
                self._layers[index] = original
        if any(i not in captured for i in self.layer_ids):
            raise RuntimeError(
                "Native forward bypassed auxiliary capture; compile the capture "
                "entry point rather than an already-compiled target"
            )
        return output, tuple(captured[i] for i in self.layer_ids)


_CaptureRecord = Callable[[tuple[mx.array, ...]], None]


class _CaptureBackbone(nn.Module):
    def __init__(self, inner: nn.Module, record: _CaptureRecord) -> None:
        super().__init__()
        dict.update(self, inner)
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_record", record)
        self._no_grad = inner._no_grad
        self._training = inner.training

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _ReturnedCaptureBackbone(_CaptureBackbone):
    def __init__(
        self, inner: nn.Module, layer_ids: tuple[int, ...], record: _CaptureRecord
    ) -> None:
        super().__init__(inner, record)
        object.__setattr__(self, "_layer_ids", layer_ids)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        kwargs["capture_layer_ids"] = self._layer_ids
        result, captured = self._inner(*args, **kwargs)
        self._record(tuple(captured))
        return result


class _HiddenSinkCaptureBackbone(_CaptureBackbone):
    def __init__(
        self, inner: nn.Module, layer_ids: tuple[int, ...], record: _CaptureRecord
    ) -> None:
        super().__init__(inner, record)
        object.__setattr__(self, "_layer_ids", layer_ids)
        # Tap i is decoder i-1's output, which the backbone appends to the sink
        # in layer order.
        object.__setattr__(
            self, "_decoder_ids", tuple(sorted(i - 1 for i in layer_ids))
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        sink: list[mx.array] = []
        kwargs["capture_layer_ids"] = self._decoder_ids
        kwargs["hidden_sink"] = sink
        result = self._inner(*args, **kwargs)
        by_layer = dict(zip(self._decoder_ids, sink, strict=True))
        self._record(tuple(by_layer[i - 1] for i in self._layer_ids))
        return result


class _CaptureStrategy(Protocol):
    def tap_range(self, max_tap: int) -> tuple[int, int]: ...

    def wrap(
        self, inner: nn.Module, layer_ids: tuple[int, ...], record: _CaptureRecord
    ) -> _CaptureBackbone: ...


class _ReturnedCapture:
    """Backbones whose forward returns the captures with the model output."""

    def tap_range(self, max_tap: int) -> tuple[int, int]:
        return 0, max_tap

    def wrap(
        self, inner: nn.Module, layer_ids: tuple[int, ...], record: _CaptureRecord
    ) -> _CaptureBackbone:
        return _ReturnedCaptureBackbone(inner, layer_ids, record)


class _HiddenSinkCapture:
    """Backbones that append decoder outputs to a caller's ``hidden_sink``."""

    def tap_range(self, max_tap: int) -> tuple[int, int]:
        return 1, max_tap - 1

    def wrap(
        self, inner: nn.Module, layer_ids: tuple[int, ...], record: _CaptureRecord
    ) -> _CaptureBackbone:
        return _HiddenSinkCaptureBackbone(inner, layer_ids, record)


@dataclass(frozen=True)
class _NativeCaptureSurface:
    owner: nn.Module
    strategy: _CaptureStrategy
    max_tap: int


def _resolve_native_capture_surface(
    model: nn.Module,
) -> _NativeCaptureSurface | None:
    owner = text_model_of(model)
    if not isinstance(owner, nn.Module):
        return None
    backbone = getattr(owner, "model", None)
    if backbone is None:
        return None
    target = getattr(backbone, "inner", backbone)
    try:
        params = inspect.signature(target.__call__).parameters
    except (TypeError, ValueError):
        return None
    if "capture_layer_ids" not in params:
        return None
    visit_indices = getattr(target, "layer_indices", None)
    max_tap = (
        len(visit_indices)
        if visit_indices is not None
        else len(getattr(target, "layers", ()))
    )
    strategy = _HiddenSinkCapture() if "hidden_sink" in params else _ReturnedCapture()
    return _NativeCaptureSurface(owner=owner, strategy=strategy, max_tap=max_tap)


def supports_native_capture(model: nn.Module) -> bool:
    """Whether ``model`` exposes a backbone with native capture hooks."""
    return _resolve_native_capture_surface(model) is not None


class NativeBackboneCapture:
    """Capture tap outputs through a backbone's native ``capture_layer_ids`` arg.

    Looped models such as Inkling 2 tap execution visits rather than physical
    layer modules, and their ``TextModel.__call__`` returns the captures. The
    other mlx-vlm text models append decoder outputs to a caller's
    ``hidden_sink`` instead, so they cannot tap the embeddings (ID 0) or the
    normed final output (ID = layer count). Intercepting at ``owner.model``
    covers both full-model forwards and selective-logits backbone forwards
    without duplicating final norms.
    """

    def __init__(self, model: nn.Module, layer_ids: tuple[int, ...]) -> None:
        surface = _resolve_native_capture_surface(model)
        if surface is None:
            raise NotImplementedError(
                f"{type(model).__name__} backbone does not accept capture_layer_ids"
            )
        min_tap, top_tap = surface.strategy.tap_range(surface.max_tap)
        if (
            not layer_ids
            or surface.max_tap <= 0
            or len(set(layer_ids)) != len(layer_ids)
            or any(type(i) is not int or i < min_tap or i > top_tap for i in layer_ids)
        ):
            raise ValueError(f"Invalid auxiliary layer IDs: {layer_ids}")
        self.layer_ids = layer_ids
        self._owner = surface.owner
        self._strategy = surface.strategy

    def run(
        self, forward: Callable[..., _Output], *args: Any, **kwargs: Any
    ) -> tuple[_Output, tuple[mx.array, ...]]:
        captured: tuple[mx.array, ...] | None = None
        original = self._owner.model

        def record(values: tuple[mx.array, ...]) -> None:
            nonlocal captured
            captured = values

        try:
            self._owner.model = self._strategy.wrap(original, self.layer_ids, record)
            output = forward(*args, **kwargs)
        finally:
            self._owner.model = original
        if captured is None or len(captured) != len(self.layer_ids):
            raise RuntimeError(
                "Native forward bypassed auxiliary capture; compile the capture "
                "entry point rather than an already-compiled target"
            )
        return output, captured
