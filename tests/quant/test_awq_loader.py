# SPDX-License-Identifier: Apache-2.0
"""Offline tests for AWQ checkpoint detection and loading."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import mlx.core as mx
import mlx.nn as nn
import pytest
from huggingface_hub.utils import HFValidationError
from mlx.utils import tree_flatten
from mlx_lm.models import qwen3

from tests.tiny_configs import TINY_QWEN3_CONFIG
from vllm_metal.quant.awq_config import UnsupportedQuantizationConfigError
from vllm_metal.quant.awq_loader import AWQQuantLoader

_AWQ_INNER = {
    "quant_method": "awq",
    "bits": 4,
    "group_size": 128,
    "zero_point": True,
    "version": "gemm",
}


def _write_config(tmp_path: Path, config: dict) -> Path:
    """Drop a config.json into ``tmp_path`` and return the directory."""
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def test_load_preserves_awq_scales_and_zero_points(tmp_path: Path) -> None:
    """Probe one input per group through a real AWQ output projection."""
    group_size = _AWQ_INNER["group_size"]
    config = dict(
        TINY_QWEN3_CONFIG,
        hidden_size=2 * group_size,
        num_hidden_layers=1,
        vocab_size=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        quantization_config=_AWQ_INNER,
    )
    _write_config(tmp_path, config)
    args = qwen3.ModelArgs.from_dict(config)
    weights = dict(tree_flatten(qwen3.Model(args).parameters()))
    del weights["lm_head.weight"]
    # Each word packs weights 0..7 in AWQ order (0, 2, 4, 6, 1, 3, 5, 7).
    # The two groups use zero points 1 and 2 across all eight outputs.
    weights["lm_head.qweight"] = mx.full((args.hidden_size, 1), 0x75316420, mx.int32)
    weights["lm_head.qzeros"] = mx.array([[0x11111111], [0x22222222]])
    weights["lm_head.scales"] = mx.array([[0.5] * 8, [2.0] * 8], mx.float16)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)

    loader = AWQQuantLoader.for_model(str(tmp_path))
    assert loader is not None
    model = loader.load(str(tmp_path))
    inputs = mx.eye(args.hidden_size, dtype=mx.float16)[::group_size]
    assert model.lm_head(inputs).tolist() == [
        [-0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3],
        [-4, -2, 0, 2, 4, 6, 8, 10],
    ]


class TestConfigDetection:
    """``AWQQuantLoader.for_model``: detection, accept, decline, reject."""

    @pytest.mark.parametrize("revision", [None, "release-tag", "a" * 40])
    def test_revision_reaches_config_and_weight_loaders(
        self, monkeypatch, tmp_path, revision
    ):
        config_dir = _write_config(tmp_path, {"quantization_config": _AWQ_INNER})
        download = Mock(return_value=str(config_dir / "config.json"))
        load = Mock(return_value=(nn.Module(), None))
        monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
        resolve = Mock(return_value=config_dir)
        monkeypatch.setattr(
            "vllm_metal.quant.awq_loader.resolve_mlx_lm_model_path", resolve
        )
        monkeypatch.setattr("vllm_metal.quant.awq_loader.mlx_lm_load_model", load)

        hub = {"token": "test-token", "cache_dir": str(tmp_path)}
        loader = AWQQuantLoader.for_model("org/model", revision=revision, **hub)
        assert loader is not None
        loader.load("org/model", revision=revision, **hub)

        download.assert_called_once_with(
            repo_id="org/model", filename="config.json", revision=revision, **hub
        )
        load.assert_called_once()
        resolve.assert_called_once_with("org/model", revision=revision, **hub)
        assert load.call_args.args == (config_dir,)
        assert load.call_args.kwargs["model_config"] == {
            "quantization_config": _AWQ_INNER
        }

    def test_returns_none_for_non_awq(self, tmp_path):
        """Non-AWQ checkpoints get None back, no exception."""
        model_dir = _write_config(
            tmp_path,
            {
                "model_type": "qwen2",
                "quantization_config": {"quant_method": "fp8", "bits": 8},
            },
        )
        assert AWQQuantLoader.for_model(str(model_dir)) is None

    def test_returns_none_for_no_quant_config(self, tmp_path):
        model_dir = _write_config(tmp_path, {"model_type": "qwen2"})
        assert AWQQuantLoader.for_model(str(model_dir)) is None

    def test_propagates_hub_fetch_errors(self):
        """A malformed repo id / unreachable model_name surfaces the
        underlying Hub error to the caller rather than silently demoting
        to the generic loader path. Silent fall-through on a transient
        Hub failure would let an AWQ checkpoint bypass the preflight.

        ``Path("/nonexistent/path/zzz").is_dir()`` is False so we fall
        through to ``hf_hub_download``, which raises
        ``HFValidationError`` on a path with multiple slashes (no
        network call needed). A legitimate local snapshot without a
        ``config.json`` is handled by the directory branch and still
        returns ``None`` silently.
        """
        with pytest.raises(HFValidationError):
            AWQQuantLoader.for_model("/nonexistent/path/zzz")

    def test_picks_up_nested_text_config(self, tmp_path):
        """Multimodal wrapper configs nest the quant config under
        ``text_config``. ``mlx_lm.utils.load_model`` falls back to it;
        the AWQ owner mirrors that fallback so the alias normalization /
        reject logic still runs against the nested config.
        """
        model_dir = _write_config(
            tmp_path,
            {
                "model_type": "wrapper_vlm",
                "text_config": {
                    "model_type": "qwen2",
                    "quantization_config": _AWQ_INNER,
                },
            },
        )
        assert AWQQuantLoader.for_model(str(model_dir)) is not None

    def test_top_level_quant_config_wins_over_text_config(self, tmp_path):
        """If both are present, top-level takes precedence (matches
        mlx-lm). Pinned by giving ``text_config`` an invalid config
        (``bits=8``); if the owner picked text_config instead of
        top-level, ``normalize_quant_config`` would raise on the
        invalid bits.
        """
        nested = {**_AWQ_INNER, "bits": 8}
        model_dir = _write_config(
            tmp_path,
            {
                "model_type": "wrapper",
                "quantization_config": _AWQ_INNER,
                "text_config": {"quantization_config": nested},
            },
        )
        assert AWQQuantLoader.for_model(str(model_dir)) is not None

    def test_raises_for_gptq(self, tmp_path):
        """GPTQ is rejected loudly at the loader entry point: the loader
        must not silently take ownership of a quant_method it has not
        yet validated.
        """
        model_dir = _write_config(
            tmp_path,
            {
                "model_type": "qwen2",
                "quantization_config": {
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": 128,
                    "zero_point": True,
                    "version": "gemm",
                },
            },
        )
        with pytest.raises(UnsupportedQuantizationConfigError) as excinfo:
            AWQQuantLoader.for_model(str(model_dir))
        assert "GPTQ" in str(excinfo.value)

    def test_propagates_reject_via_text_config(self, tmp_path):
        """The text_config fallback must surface reject errors too;
        nesting must not be a hole that lets unsupported configs
        through.
        """
        model_dir = _write_config(
            tmp_path,
            {
                "model_type": "wrapper",
                "text_config": {
                    "quantization_config": {
                        "quant_method": "awq",
                        "bits": 8,  # reject
                        "group_size": 128,
                    },
                },
            },
        )
        with pytest.raises(UnsupportedQuantizationConfigError):
            AWQQuantLoader.for_model(str(model_dir))

    def test_accepts_aliased_config(self, tmp_path):
        """``for_model`` runs ``normalize_quant_config`` on detection,
        so an AutoAWQ-style aliased config (``w_bit``, ``q_group_size``,
        uppercase ``GEMM``) yields a valid loader rather than raising.
        """
        aliased = {
            "quant_method": "awq",
            "w_bit": 4,
            "q_group_size": 128,
            "zero_point": True,
            "version": "GEMM",
        }
        model_dir = _write_config(
            tmp_path,
            {"model_type": "qwen2", "quantization_config": aliased},
        )
        assert AWQQuantLoader.for_model(str(model_dir)) is not None
