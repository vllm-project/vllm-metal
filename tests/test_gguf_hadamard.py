# SPDX-License-Identifier: Apache-2.0
"""Tests for Prism Hadamard-folded GGUF metadata and activation transforms."""

from __future__ import annotations

import math

import gguf
import mlx.core as mx
import numpy as np
import pytest

from vllm_metal.gguf.adapter import GGUFLoadError
from vllm_metal.gguf.hadamard import (
    GGUFHadamardSpec,
    GGUFHadamardTensor,
    GGUFHadamardTransform,
)

_TRANSFORM = "normalized-sylvester-walsh-hadamard"


def _write_meta_gguf(tmp_path, **overrides) -> str:
    fields = {
        "version": 1,
        "block_size": 16,
        "transform": _TRANSFORM,
        "axis": "input-last-dimension",
        "sign_mode": "explicit-post",
        "weight_names": ["blk.0.attn_q.weight"],
        "sign_widths": [16],
        "sign_values": [1, -1] * 8,
        "gdn_v_grouped": False,
    }
    fields.update(overrides)
    path = tmp_path / "meta.gguf"
    writer = gguf.GGUFWriter(str(path), "qwen35")
    for key, value in fields.items():
        if value is None:
            continue
        full_key = f"prism.hadamard.{key}"
        if key in ("version", "block_size"):
            writer.add_key_value(full_key, int(value), gguf.GGUFValueType.UINT32)
        elif key in ("transform", "axis", "sign_mode"):
            writer.add_key_value(full_key, str(value), gguf.GGUFValueType.STRING)
        elif key in (
            "weight_names",
            "sign_widths",
            "sign_values",
            "inverse_weight_names",
        ):
            writer.add_array(full_key, value)
        elif key in ("gdn_v_grouped", "tied_output"):
            writer.add_key_value(full_key, bool(value), gguf.GGUFValueType.BOOL)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return str(path)


def _read_spec(path: str) -> GGUFHadamardSpec | None:
    return GGUFHadamardSpec.from_reader(gguf.GGUFReader(path))


def _hadamard_matrix(block: int) -> np.ndarray:
    rows = np.arange(block)[:, None]
    cols = np.arange(block)[None, :]
    parity = rows & cols
    sign = np.where((np.bitwise_count(parity) & 1) == 1, -1.0, 1.0)
    return sign / math.sqrt(block)


def _rotate(
    x: np.ndarray, block: int, signs: np.ndarray | None, after: bool
) -> np.ndarray:
    shape = x.shape
    y = x.astype(np.float32).copy()
    if signs is not None and not after:
        y = y * signs
    h = _hadamard_matrix(block)
    y = (y.reshape(-1, block) @ h).reshape(shape)
    if signs is not None and after:
        y = y * signs
    return y


def test_from_reader_returns_none_without_metadata(tmp_path):
    path = tmp_path / "plain.gguf"
    writer = gguf.GGUFWriter(str(path), "qwen35")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    assert _read_spec(str(path)) is None


def test_from_reader_reads_explicit_post_spec(tmp_path):
    spec = _read_spec(
        _write_meta_gguf(
            tmp_path,
            weight_names=["blk.0.ffn_down.weight", "blk.1.attn_q.weight"],
            sign_widths=[16, 32],
            sign_values=[1, -1] * 8 + [1] * 32,
            gdn_v_grouped=True,
        )
    )

    assert spec is not None
    assert spec.block_size == 16
    assert spec.sign_mode == "explicit-post"
    assert spec.signs_after is True
    assert spec.weight_names == frozenset(
        {"blk.0.ffn_down.weight", "blk.1.attn_q.weight"}
    )
    assert spec.gdn_v_grouped is True
    assert set(spec.signs_by_width) == {16, 32}
    assert np.array_equal(
        np.array(spec.signs_by_width[16]), np.array([1, -1] * 8, dtype=np.float32)
    )


def test_from_reader_identity_needs_no_sign_table(tmp_path):
    spec = _read_spec(
        _write_meta_gguf(
            tmp_path,
            sign_mode="identity",
            sign_widths=None,
            sign_values=None,
        )
    )

    assert spec is not None
    assert spec.signs_after is False
    transform = spec.transform_for(32)
    assert transform.signs is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"version": None}, "without prism.hadamard.version"),
        ({"version": 2}, "version"),
        ({"block_size": 12}, "block size"),
        ({"transform": "other"}, "transform"),
        ({"axis": "other"}, "axis"),
        ({"sign_mode": "other"}, "sign mode"),
        ({"weight_names": None}, "weight_names"),
        ({"sign_widths": [24]}, "sign width"),
        ({"sign_values": [1] * 15}, "length mismatch"),
        ({"sign_values": [0] * 16}, "sign values"),
        ({"weight_names": ["a", "a"]}, "duplicate"),
        ({"tied_output": True}, "tied_output"),
        ({"inverse_weight_names": ["token_embd.weight"]}, "inverse"),
    ],
)
def test_from_reader_rejects_unsupported_metadata(tmp_path, overrides, message):
    with pytest.raises(GGUFLoadError, match=message):
        _read_spec(_write_meta_gguf(tmp_path, **overrides))


def test_transform_for_rejects_unknown_or_unaligned_width(tmp_path):
    spec = _read_spec(_write_meta_gguf(tmp_path))
    assert spec is not None

    with pytest.raises(GGUFLoadError, match="does not divide"):
        spec.transform_for(24)
    with pytest.raises(GGUFLoadError, match="no sign vector for width 32"):
        spec.transform_for(32)


@pytest.mark.parametrize(
    ("sign_mode", "signs_after", "signs"),
    [
        ("identity", False, None),
        ("explicit", False, True),
        ("explicit-post", True, True),
    ],
)
def test_transform_matches_numpy_rotation(sign_mode, signs_after, signs):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 32)).astype(np.float32)
    sign_values = (
        None if signs is None else rng.choice([-1.0, 1.0], 32).astype(np.float32)
    )
    transform = GGUFHadamardTransform(
        block_size=16,
        signs=None if sign_values is None else mx.array(sign_values),
        signs_after=signs_after,
    )

    out = transform.apply(mx.array(x))
    mx.eval(out)
    expected = _rotate(x, 16, sign_values, signs_after)

    np.testing.assert_allclose(np.array(out), expected, rtol=0, atol=1e-5)


def test_explicit_post_differs_from_explicit(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 32)).astype(np.float32)
    signs = rng.choice([-1.0, 1.0], 32).astype(np.float32)
    signs_mx = mx.array(signs)

    before = GGUFHadamardTransform(16, signs_mx, signs_after=False).apply(mx.array(x))
    after = GGUFHadamardTransform(16, signs_mx, signs_after=True).apply(mx.array(x))
    mx.eval(before, after)

    assert not np.allclose(np.array(before), np.array(after))


def test_transform_preserves_activation_dtype():
    x = mx.random.normal((2, 32)).astype(mx.float16)
    signs = mx.ones((32,), dtype=mx.float32)
    out = GGUFHadamardTransform(16, signs, signs_after=True).apply(x)

    assert out.dtype == mx.float16
    assert out.shape == x.shape


class _DenseTensor:
    def __init__(self, weight: np.ndarray) -> None:
        self.weight = mx.array(weight)

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    def matmul(self, x: mx.array) -> mx.array:
        return x @ self.weight.T

    def gather_matmul(self, x, indices, *, num_experts, sorted_indices=False):
        raise AssertionError("not used")

    def embedding(self, ids, output_dtype):
        raise AssertionError("not used")

    def eval_arrays(self) -> None:
        pass


def test_hadamard_tensor_folds_activation_for_matmul():
    rng = np.random.default_rng(2)
    weight = rng.standard_normal((8, 32)).astype(np.float32)
    x = rng.standard_normal((3, 32)).astype(np.float32)
    signs = rng.choice([-1.0, 1.0], 32).astype(np.float32)
    folded = _rotate(weight, 16, signs, after=True)
    transform = GGUFHadamardTransform(16, mx.array(signs), signs_after=True)
    tensor = GGUFHadamardTensor(_DenseTensor(folded), transform)

    out = tensor.matmul(mx.array(x))
    expected = mx.array(x @ weight.T)
    mx.eval(out, expected)

    np.testing.assert_allclose(np.array(out), np.array(expected), rtol=0, atol=1e-4)
