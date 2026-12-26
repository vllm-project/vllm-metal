# SPDX-License-Identifier: Apache-2.0
"""Prism Hadamard-folded GGUF weights (``prism.hadamard.*`` metadata).

A folded weight stores ``W_f = W * T`` on its input axis, where ``T`` is a
block normalized Sylvester-Walsh-Hadamard rotation and optional +/-1 signs.
Applying the inverse transform to the activation restores ``W * x`` without
unfolding the packed weight. Only version 1 manifests are supported; version
2's tied latent output and inverse-lookup tables are refused.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from vllm_metal.gguf.adapter import GGUFLoadError
from vllm_metal.gguf.tensor import GGUFTensor

_HADAMARD = "prism.hadamard."
_VERSION = f"{_HADAMARD}version"
_TIED_OUTPUT = f"{_HADAMARD}tied_output"
_BLOCK_SIZE = f"{_HADAMARD}block_size"
_TRANSFORM = f"{_HADAMARD}transform"
_AXIS = f"{_HADAMARD}axis"
_SIGN_MODE = f"{_HADAMARD}sign_mode"
_SIGN_WIDTHS = f"{_HADAMARD}sign_widths"
_SIGN_VALUES = f"{_HADAMARD}sign_values"
_WEIGHT_NAMES = f"{_HADAMARD}weight_names"
_INVERSE_WEIGHT_NAMES = f"{_HADAMARD}inverse_weight_names"
_GDN_V_GROUPED = f"{_HADAMARD}gdn_v_grouped"
_ALL_KEYS = (
    _VERSION,
    _TIED_OUTPUT,
    _BLOCK_SIZE,
    _TRANSFORM,
    _AXIS,
    _SIGN_MODE,
    _SIGN_WIDTHS,
    _SIGN_VALUES,
    _WEIGHT_NAMES,
    _INVERSE_WEIGHT_NAMES,
    _GDN_V_GROUPED,
)

_TRANSFORM_NAME = "normalized-sylvester-walsh-hadamard"
_AXIS_NAME = "input-last-dimension"
_SIGN_MODES = ("identity", "explicit", "explicit-post")


@dataclass(frozen=True)
class GGUFHadamardTransform:
    """Blockwise normalized Hadamard rotation with optional +/-1 signs.

    ``signs_after`` selects the sign order: ``False`` multiplies before the
    rotation (``H(D x)``), ``True`` after it (``D(H x)``, the explicit-post
    manifest convention ``W_f = W H D``).
    """

    block_size: int
    signs: mx.array | None
    signs_after: bool

    def __post_init__(self) -> None:
        if self.block_size <= 0 or self.block_size & (self.block_size - 1):
            raise ValueError(f"invalid Hadamard block size: {self.block_size}")
        if self.signs is not None and (
            self.signs.ndim != 1 or self.signs.dtype != mx.float32
        ):
            raise ValueError("Hadamard signs must be a 1-D float32 array")

    def apply(self, x: mx.array) -> mx.array:
        """Return the concatenated block Hadamard/sign transform of ``x``."""
        width = x.shape[-1]
        if width % self.block_size:
            raise ValueError(
                f"Hadamard block size {self.block_size} does not divide input "
                f"width {width}"
            )
        if self.signs is not None and width != self.signs.shape[0]:
            raise ValueError(
                f"Hadamard signs length {self.signs.shape[0]} does not match "
                f"input width {width}"
            )
        shape, dtype = x.shape, x.dtype
        # The packs are calibrated against a float32 rotation.
        y = x.astype(mx.float32)
        if self.signs is not None and not self.signs_after:
            y = y * self.signs
        y = mx.hadamard_transform(
            y.reshape(-1, self.block_size), scale=1.0 / math.sqrt(self.block_size)
        ).reshape(shape)
        if self.signs is not None and self.signs_after:
            y = y * self.signs
        return y.astype(dtype)

    def eval_arrays(self) -> None:
        """Materialize the sign vector backing this transform."""
        if self.signs is not None:
            mx.eval(self.signs)


@dataclass(frozen=True)
class GGUFHadamardSpec:
    """Validated ``prism.hadamard`` metadata for one GGUF file."""

    block_size: int
    sign_mode: str
    weight_names: frozenset[str]
    signs_by_width: Mapping[int, mx.array] = field(default_factory=dict)
    gdn_v_grouped: bool = False

    @property
    def signs_after(self) -> bool:
        return self.sign_mode == "explicit-post"

    def transform_for(self, width: int) -> GGUFHadamardTransform:
        """The activation transform for a folded weight of input ``width``."""
        if width <= 0 or width % self.block_size:
            raise GGUFLoadError(
                f"prism.hadamard block size {self.block_size} does not divide "
                f"input width {width}"
            )
        signs = None
        if self.sign_mode != "identity":
            signs = self.signs_by_width.get(width)
            if signs is None:
                raise GGUFLoadError(
                    f"prism.hadamard has no sign vector for width {width}"
                )
        return GGUFHadamardTransform(self.block_size, signs, self.signs_after)

    @classmethod
    def from_reader(cls, reader: Any) -> GGUFHadamardSpec | None:
        """Parse and validate the metadata, or ``None`` when it is absent."""

        def value(key: str) -> Any:
            field = reader.get_field(key)
            return None if field is None else field.contents()

        version = value(_VERSION)
        if version is None:
            if any(reader.get_field(key) is not None for key in _ALL_KEYS):
                raise GGUFLoadError(
                    "GGUF file has prism.hadamard metadata without "
                    "prism.hadamard.version"
                )
            return None
        if version != 1:
            raise GGUFLoadError(
                f"Unsupported prism.hadamard.version {version!r}; only version 1 "
                "is supported"
            )
        if value(_TIED_OUTPUT):
            raise GGUFLoadError(
                "prism.hadamard.tied_output is not supported (version 2 manifests)"
            )
        inverse_names = value(_INVERSE_WEIGHT_NAMES)
        if inverse_names:
            raise GGUFLoadError(
                "prism.hadamard inverse-lookup tables are not supported"
            )

        block_size = value(_BLOCK_SIZE)
        if (
            not isinstance(block_size, int)
            or block_size <= 0
            or block_size & (block_size - 1)
        ):
            raise GGUFLoadError(f"invalid prism.hadamard block size: {block_size!r}")
        transform = value(_TRANSFORM)
        if transform != _TRANSFORM_NAME:
            raise GGUFLoadError(f"unsupported prism.hadamard transform: {transform!r}")
        axis = value(_AXIS)
        if axis != _AXIS_NAME:
            raise GGUFLoadError(f"unsupported prism.hadamard axis: {axis!r}")
        sign_mode = value(_SIGN_MODE)
        if sign_mode not in _SIGN_MODES:
            raise GGUFLoadError(f"unsupported prism.hadamard sign mode: {sign_mode!r}")

        raw_names = value(_WEIGHT_NAMES)
        if not isinstance(raw_names, (list, tuple)) or not raw_names:
            raise GGUFLoadError(
                "missing prism.hadamard.weight_names or empty weight list"
            )
        weight_names: set[str] = set()
        for name in raw_names:
            if not isinstance(name, str) or not name:
                raise GGUFLoadError("invalid prism.hadamard weight name")
            if name in weight_names:
                raise GGUFLoadError(f"duplicate prism.hadamard weight name: {name!r}")
            weight_names.add(name)

        signs_by_width: dict[int, mx.array] = {}
        if sign_mode != "identity":
            widths = value(_SIGN_WIDTHS)
            values = value(_SIGN_VALUES)
            if not isinstance(widths, (list, tuple)) or not widths:
                raise GGUFLoadError("prism.hadamard sign_widths is missing or empty")
            if not isinstance(values, (list, tuple)):
                raise GGUFLoadError("prism.hadamard sign_values is missing")
            offset = 0
            for width in widths:
                if not isinstance(width, int) or width <= 0 or width % block_size:
                    raise GGUFLoadError(
                        f"invalid prism.hadamard sign width {width!r}: must be "
                        f"positive and a multiple of block size {block_size}"
                    )
                if width in signs_by_width:
                    raise GGUFLoadError(f"duplicate prism.hadamard sign width: {width}")
                if offset + width > len(values):
                    raise GGUFLoadError("prism.hadamard sign_values length mismatch")
                chunk = values[offset : offset + width]
                if any(v not in (-1, 1) for v in chunk):
                    raise GGUFLoadError("prism.hadamard sign values must be +/-1")
                signs_by_width[width] = mx.array(
                    [float(v) for v in chunk], dtype=mx.float32
                )
                offset += width
            if offset != len(values):
                raise GGUFLoadError("prism.hadamard sign_values length mismatch")

        return cls(
            block_size=block_size,
            sign_mode=sign_mode,
            weight_names=frozenset(weight_names),
            signs_by_width=signs_by_width,
            gdn_v_grouped=bool(value(_GDN_V_GROUPED) or False),
        )


@dataclass(frozen=True, eq=False)
class GGUFHadamardTensor:
    """A folded GGUF weight that transforms its activations before matmul.

    ``tensor``'s logical weight is ``W_f``; :meth:`matmul` applies the
    inverse rotation to ``x`` and multiplies by ``W_f``.
    """

    tensor: GGUFTensor
    transform: GGUFHadamardTransform

    @property
    def out_features(self) -> int:
        return self.tensor.out_features

    @property
    def in_features(self) -> int:
        return self.tensor.in_features

    def matmul(self, x: mx.array) -> mx.array:
        return self.tensor.matmul(self.transform.apply(x))

    def gather_matmul(
        self,
        x: mx.array,
        indices: mx.array,
        *,
        num_experts: int,
        sorted_indices: bool = False,
    ) -> mx.array:
        return self.tensor.gather_matmul(
            self.transform.apply(x),
            indices,
            num_experts=num_experts,
            sorted_indices=sorted_indices,
        )

    def embedding(self, ids: mx.array, output_dtype: mx.Dtype) -> mx.array:
        raise NotImplementedError("Hadamard-folded embedding tables are not supported")

    def eval_arrays(self) -> None:
        self.tensor.eval_arrays()
        self.transform.eval_arrays()
