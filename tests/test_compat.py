# SPDX-License-Identifier: Apache-2.0
"""Tests for runtime compatibility patches."""

from __future__ import annotations

import builtins
import importlib.util
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import vllm_metal.compat as compat


@pytest.mark.parametrize("device", ["mps", "cuda", None])
def test_host_cache_cleanup_only_skips_mps(monkeypatch, device) -> None:
    import torch

    calls = []
    monkeypatch.setattr(
        torch.accelerator, "empty_host_cache", lambda: calls.append(True)
    )
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        lambda: None if device is None else torch.device(device),
    )
    compat._patch_torch_mps_empty_host_cache()
    first = torch.accelerator.empty_host_cache
    compat._patch_torch_mps_empty_host_cache()
    assert torch.accelerator.empty_host_cache is first
    first()
    assert calls == ([] if device == "mps" else [True])


def _write_bytelevel_tokenizer_json(path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer

    tokenizer = Tokenizer(
        WordLevel(
            {
                "\u0120Hello": 0,
                "\u010a": 1,
                "<unk>": 2,
            },
            unk_token="<unk>",
        )
    )
    tokenizer.pre_tokenizer = ByteLevelPreTokenizer(
        add_prefix_space=False,
        use_regex=False,
    )
    tokenizer.decoder = ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.save(str(path / "tokenizer.json"))


def _write_mismatched_bytelevel_tokenizer_repo(path) -> None:
    _write_bytelevel_tokenizer_json(path)
    tokenizer_config = {
        "tokenizer_class": "LlamaTokenizer",
        "model_max_length": 128,
        "chat_template": "{{ messages[0]['content'] }}",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "</s>",
    }
    special_tokens_map = {
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "</s>",
    }
    (path / "tokenizer_config.json").write_text(
        json.dumps(tokenizer_config),
        encoding="utf-8",
    )
    (path / "special_tokens_map.json").write_text(
        json.dumps(special_tokens_map),
        encoding="utf-8",
    )


class _ByteLevelBackend:
    decoder = "ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)"


class _FakeTokenizer:
    def __init__(self, path, backend) -> None:
        self.backend_tokenizer = backend
        self.init_kwargs = {
            "clean_up_tokenization_spaces": False,
            "model_max_length": 128,
        }
        self.name_or_path = str(path)
        self.bos_token = None
        self.eos_token = "<unk>"
        self.unk_token = "<unk>"
        self.pad_token = None
        self.sep_token = None
        self.cls_token = None
        self.mask_token = None
        self.additional_special_tokens = []
        self.chat_template = None
        self.model_max_length = 128
        self.clean_up_tokenization_spaces = False


class TestByteLevelTokenizerCompatPatch:
    def test_serving_tokenizer_boundary_uses_tokenizers_backend_for_bytelevel_mismatch(
        self, tmp_path
    ) -> None:
        import vllm.tokenizers.registry as tokenizer_registry
        from transformers.tokenization_utils_tokenizers import TokenizersBackend

        _write_mismatched_bytelevel_tokenizer_repo(tmp_path)
        compat.ensure_vllm_bytelevel_tokenizer_patch()

        tokenizer = tokenizer_registry.get_tokenizer(tmp_path, tokenizer_mode="hf")
        decoded = tokenizer.decode([0, 1])

        assert isinstance(tokenizer, TokenizersBackend)
        assert "\u0120" not in decoded
        assert "\u010a" not in decoded
        assert "Hello" in decoded
        assert "\n" in decoded
        assert tokenizer.chat_template == "{{ messages[0]['content'] }}"
        assert tokenizer.bos_token == "<s>"
        assert tokenizer.eos_token == "</s>"
        assert tokenizer.pad_token == "</s>"
        assert tokenizer.model_max_length == 128
        assert tokenizer.max_chars_per_token >= len("\u0120Hello")
        assert compat._loaded_tokenizer_decoder_uses_bytelevel(tokenizer)

    def test_patch_reaches_modules_that_imported_the_registry_names(self) -> None:
        import types

        import vllm.tokenizers as tokenizers_pkg
        import vllm.tokenizers.registry as tokenizer_registry

        original_get_tokenizer = tokenizer_registry.get_tokenizer
        caller = types.ModuleType("vllm.fake_tokenizer_caller")
        caller.get_tokenizer = tokenizer_registry.get_tokenizer
        caller.cached_get_tokenizer = tokenizer_registry.cached_get_tokenizer
        caller.renamed = tokenizer_registry.get_tokenizer
        outsider = types.ModuleType("vllm_other.fake_tokenizer_caller")
        outsider.get_tokenizer = tokenizer_registry.get_tokenizer
        sys.modules[caller.__name__] = caller
        sys.modules[outsider.__name__] = outsider
        try:
            compat.ensure_vllm_bytelevel_tokenizer_patch()

            assert tokenizers_pkg.get_tokenizer is tokenizer_registry.get_tokenizer
            assert (
                tokenizers_pkg.cached_get_tokenizer
                is tokenizer_registry.cached_get_tokenizer
            )
            assert caller.get_tokenizer is tokenizer_registry.get_tokenizer
            assert (
                caller.cached_get_tokenizer is tokenizer_registry.cached_get_tokenizer
            )
            assert caller.renamed is tokenizer_registry.get_tokenizer
            assert outsider.get_tokenizer is original_get_tokenizer
        finally:
            del sys.modules[caller.__name__]
            del sys.modules[outsider.__name__]

    def test_keeps_loaded_tokenizer_when_decoder_is_already_bytelevel(
        self, tmp_path
    ) -> None:
        _write_bytelevel_tokenizer_json(tmp_path)
        tokenizer = _FakeTokenizer(tmp_path, _ByteLevelBackend())

        fixed = compat._maybe_load_bytelevel_tokenizers_backend(
            tokenizer,
            tmp_path,
            (),
            {},
        )

        assert fixed is tokenizer

    def test_cached_lookup_forwards_tokenizer_location_kwargs(
        self, monkeypatch, tmp_path
    ) -> None:
        tokenizer_json = tmp_path / "tokenizer.json"
        tokenizer_json.write_text("{}", encoding="utf-8")
        captured_kwargs = {}

        def _fake_cached_file(path_or_repo_id, filename, **kwargs):
            captured_kwargs.update(kwargs)
            assert path_or_repo_id == "org/repo"
            assert filename == "tokenizer.json"
            return str(tokenizer_json)

        monkeypatch.setattr("transformers.utils.cached_file", _fake_cached_file)

        path = compat._cached_tokenizer_json_path(
            "org/repo",
            {
                "cache_dir": "/tmp/hf-cache",
                "force_download": True,
                "proxies": {"https": "proxy"},
                "revision": "refs/pr/1",
                "local_files_only": True,
                "subfolder": "tokenizer",
                "download_dir": "/tmp/download-cache",
                "repo_type": "model",
                "user_agent": {"vllm-metal": "test"},
                "use_auth_token": "secret",
                "_commit_hash": "abc123",
            },
        )

        assert path == tokenizer_json
        assert captured_kwargs["cache_dir"] == "/tmp/hf-cache"
        assert captured_kwargs["force_download"] is True
        assert captured_kwargs["proxies"] == {"https": "proxy"}
        assert captured_kwargs["revision"] == "refs/pr/1"
        assert captured_kwargs["local_files_only"] is True
        assert captured_kwargs["subfolder"] == "tokenizer"
        assert captured_kwargs["repo_type"] == "model"
        assert captured_kwargs["user_agent"] == {"vllm-metal": "test"}
        assert captured_kwargs["token"] == "secret"
        assert captured_kwargs["_commit_hash"] == "abc123"


class TestApplyCompatPatches:
    def test_registration_time_failures_do_not_stop_other_patches(
        self,
        monkeypatch,
    ) -> None:
        calls: list[str] = []

        monkeypatch.setattr(compat, "_APPLIED", False)

        def _raise_bytelevel_import_error() -> None:
            calls.append("bytelevel")
            raise ImportError("partial vLLM import")

        monkeypatch.setattr(
            compat,
            "ensure_vllm_bytelevel_tokenizer_patch",
            _raise_bytelevel_import_error,
        )
        monkeypatch.setattr(
            compat,
            "_patch_mlx_lm_qwen35_fp8_sanitize",
            lambda: calls.append("qwen35_fp8"),
        )
        monkeypatch.setattr(
            compat,
            "_patch_mlx_lm_qwen3_flat_weight_prefix",
            lambda: calls.append("qwen3_flat_prefix"),
        )
        monkeypatch.setattr(
            compat,
            "_patch_mlx_lm_minicpm4_model_type",
            lambda: calls.append("minicpm4_model_type"),
        )

        compat.apply_compat_patches()

        assert calls == [
            "bytelevel",
            "qwen35_fp8",
            "qwen3_flat_prefix",
            "minicpm4_model_type",
        ]


# vLLM's own LFM3 registrations (vllm/model_executor/models/registry.py).
_VLLM_LFM3 = {
    "Lfm3ForCausalLM": "vllm.model_executor.models.lfm3:Lfm3ForCausalLM",
    "Lfm3VlForConditionalGeneration": (
        "vllm.model_executor.models.lfm3_vl:Lfm3VlForConditionalGeneration"
    ),
    "Lfm3AudioForConditionalGeneration": (
        "vllm.model_executor.models.lfm3_audio:Lfm3AudioForConditionalGeneration"
    ),
}


@pytest.fixture
def metal_mlx_platform(monkeypatch):
    import vllm.platforms as platforms

    from vllm_metal.platform import MetalPlatform

    monkeypatch.delenv("VLLM_METAL_BACKEND", raising=False)
    monkeypatch.setattr(platforms, "current_platform", MetalPlatform())


@pytest.mark.usefixtures("metal_mlx_platform")
class TestModelMetadataCompat:
    def test_inkling_config_uses_upstream_loop_validation(self, tmp_path):
        from vllm.models.inkling2.configs import Inkling2LoopMMConfig
        from vllm.transformers_utils.config import get_config

        config = {
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 4,
                "loop_config": {
                    "core_start": 1,
                    "core_end": 3,
                    "num_passes": 2,
                    "gate_rank": 4,
                    "is_varloop": False,
                },
            },
        }
        (tmp_path / "config.json").write_text(json.dumps(config))
        compat.register_model_compat()
        loaded = get_config(str(tmp_path), trust_remote_code=False)
        assert isinstance(loaded, Inkling2LoopMMConfig)
        assert loaded.get_text_config().num_loop_passes == 2

    @pytest.fixture
    def registry(self, monkeypatch):
        """vLLM's model registry with its own LFM3 entries, restored after the test.

        Any earlier test that loads vLLM's general plugins has already run
        ``register_model_compat`` on the shared registry.
        """
        from vllm.model_executor.models import ModelRegistry

        monkeypatch.setattr(ModelRegistry, "models", dict(ModelRegistry.models))
        for architecture, model_cls in _VLLM_LFM3.items():
            ModelRegistry.register_model(architecture, model_cls)
        return ModelRegistry

    @pytest.mark.parametrize(
        ("architecture", "expected"),
        [
            ("Lfm3ForCausalLM", _VLLM_LFM3["Lfm3ForCausalLM"]),
            (
                "Lfm3VlForConditionalGeneration",
                "vllm_metal.patches.lfm3_registry:Lfm3VlForConditionalGeneration",
            ),
            (
                "Lfm3AudioForConditionalGeneration",
                "vllm_metal.patches.lfm3_audio_registry:"
                "Lfm3AudioForConditionalGeneration",
            ),
        ],
        ids=["text-stays-native", "vl", "audio"],
    )
    def test_mlx_overrides_only_lfm3_vl_and_audio(
        self, registry, architecture, expected
    ) -> None:
        compat.register_model_compat()
        compat.register_model_compat()

        registered = registry.models[architecture]
        assert f"{registered.module_name}:{registered.class_name}" == expected

    @pytest.mark.parametrize(
        ("is_metal", "backend"),
        [(False, "mlx"), (True, "mps")],
    )
    def test_other_platforms_and_backends_keep_vllms_native_lfm3(
        self, registry, monkeypatch, is_metal, backend
    ) -> None:
        import vllm.platforms as platforms
        from vllm.platforms.cpu import CpuPlatform

        monkeypatch.setenv("VLLM_METAL_BACKEND", backend)
        if not is_metal:
            monkeypatch.setattr(platforms, "current_platform", CpuPlatform())

        compat.register_model_compat()

        registered = {
            architecture: f"{entry.module_name}:{entry.class_name}"
            for architecture, entry in registry.models.items()
            if architecture in _VLLM_LFM3
        }
        assert registered == _VLLM_LFM3


def _hide_config_registration(monkeypatch, model_type: str) -> None:
    """Hide any Transformers config registration for ``model_type``."""
    from transformers.models.auto import configuration_auto

    config_mapping = configuration_auto.CONFIG_MAPPING
    monkeypatch.setattr(config_mapping, "_mapping", dict(config_mapping._mapping))
    monkeypatch.setattr(
        config_mapping, "_extra_content", dict(config_mapping._extra_content)
    )
    config_mapping._mapping.pop(model_type, None)
    config_mapping._extra_content.pop(model_type, None)


@pytest.mark.parametrize(
    "model_type", ["nanbeige", "qwen4_moe", "prism_hadamard_qwen35"]
)
def test_existing_config_registration_is_kept(
    metal_mlx_platform, monkeypatch, model_type: str
) -> None:
    """Once Transformers knows a shimmed model type, the hook leaves it alone."""
    from transformers import AutoConfig
    from transformers.models.auto import configuration_auto

    _hide_config_registration(monkeypatch, model_type)
    existing = type("ExistingConfig", (), {"model_type": model_type})
    AutoConfig.register(model_type, existing, exist_ok=True)

    compat.register_model_compat()

    assert configuration_auto.CONFIG_MAPPING[model_type] is existing


def _write_nanbeige_config(path) -> None:
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["NanbeigeForCausalLM"],
                "model_type": "nanbeige",
                "hidden_size": 3072,
                "num_hidden_layers": 22,
                "num_attention_heads": 48,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "num_loops": 2,
            }
        ),
        encoding="utf-8",
    )


class TestNanbeigeCompat:
    @pytest.fixture(autouse=True)
    def without_nanbeige(self, metal_mlx_platform, monkeypatch):
        _hide_config_registration(monkeypatch, "nanbeige")

    def test_checkpoint_config_loads_and_pickles(self, tmp_path) -> None:
        """vllm.LLM sends the config to spawned EngineCore workers by pickle."""
        import pickle

        from transformers import AutoConfig

        _write_nanbeige_config(tmp_path)
        compat.register_model_compat()
        config = pickle.loads(pickle.dumps(AutoConfig.from_pretrained(tmp_path)))

        assert config.model_type == "nanbeige"
        assert config.num_hidden_layers == 22
        assert config.num_loops == 2


def _write_qwen4_moe_config(path, vision_config: dict | None) -> None:
    text_config = {
        "eos_token_id": 7,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["indexed_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "indexer_budget": 16,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 16,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 2,
        "ple_layer_ids": [2],
    }
    (path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {"model_type": "qwen4_moe_text", **text_config},
                "vision_config": vision_config,
            }
        ),
        encoding="utf-8",
    )


class TestQwen4MoeCompat:
    @pytest.fixture(autouse=True)
    def without_qwen4_moe(self, metal_mlx_platform, monkeypatch):
        _hide_config_registration(monkeypatch, "qwen4_moe")

    @pytest.mark.parametrize(
        "vision_config",
        [{"model_type": "qwen4_moe_vision", "depth": 1}, None],
        ids=["vision", "null-vision"],
    )
    def test_checkpoint_config_loads_as_qwen4_exp_and_pickles(
        self, tmp_path, vision_config
    ) -> None:
        """vllm.LLM sends the config to spawned EngineCore workers by pickle."""
        import pickle

        from transformers import AutoConfig

        _write_qwen4_moe_config(tmp_path, vision_config)
        compat.register_model_compat()
        config = pickle.loads(pickle.dumps(AutoConfig.from_pretrained(tmp_path)))

        assert type(config).__name__ == "Qwen4ExpConfig"
        assert config.model_type == "qwen4_exp"
        assert config.text_config.model_type == "qwen4_exp_text"
        assert config.text_config.ple_layer_ids == [2]


@pytest.mark.parametrize(
    ("model_type", "architecture"),
    [("qwen3_5_text", "Qwen3_5MTP"), ("qwen3_5_moe_text", "Qwen3_5MoeMTP")],
)
def test_split_drafter_resolves_to_vllm_mtp_config(
    tmp_path, metal_mlx_platform, monkeypatch, model_type, architecture
) -> None:
    from transformers import AutoConfig
    from vllm.config import SpeculativeConfig

    _hide_config_registration(monkeypatch, "qwen3_5_mtp")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_mtp",
                "text_config": {"model_type": model_type, "mtp_num_hidden_layers": 1},
            }
        )
    )
    compat.register_model_compat()
    draft = SpeculativeConfig.hf_config_override(AutoConfig.from_pretrained(tmp_path))
    assert draft.model_type == "qwen3_5_mtp"
    assert draft.architectures == [architecture]
    assert draft.n_predict == 1


def _write_prism_hadamard_config(
    path,
    *,
    with_vision: bool = True,
    architectures: list[str] | None = None,
) -> None:
    payload: dict[str, object] = {
        "schema_version": 2 if with_vision else 1,
        "model_type": "prism_hadamard_qwen35",
        "text_config": {"model_type": "qwen3_5_text"},
    }
    if with_vision:
        payload["vision_config"] = {"model_type": "qwen3_5"}
    if architectures is not None:
        payload["architectures"] = architectures
    (path / "config.json").write_text(json.dumps(payload), encoding="utf-8")


class TestPrismHadamardQwen35Compat:
    @pytest.fixture(autouse=True)
    def without_prism_hadamard(self, metal_mlx_platform, monkeypatch):
        _hide_config_registration(monkeypatch, "prism_hadamard_qwen35")

    def test_vlm_config_loads_defaults_and_pickles(self, tmp_path) -> None:
        """vllm.LLM sends the config to spawned EngineCore workers by pickle."""
        import pickle

        from transformers import AutoConfig

        _write_prism_hadamard_config(tmp_path, with_vision=True)
        compat.register_model_compat()
        config = pickle.loads(pickle.dumps(AutoConfig.from_pretrained(tmp_path)))

        assert config.model_type == "prism_hadamard_qwen35"
        assert config.architectures == ["Qwen3_5ForConditionalGeneration"]
        assert config.text_config.model_type == "qwen3_5_text"

    def test_text_only_config_defaults_to_causal_lm(self, tmp_path) -> None:
        from transformers import AutoConfig

        _write_prism_hadamard_config(tmp_path, with_vision=False)
        compat.register_model_compat()

        assert AutoConfig.from_pretrained(tmp_path).architectures == [
            "Qwen3_5ForCausalLM"
        ]

    def test_explicit_architectures_are_preserved(self, tmp_path) -> None:
        from transformers import AutoConfig

        _write_prism_hadamard_config(tmp_path, architectures=["CustomQwen3_5Arch"])
        compat.register_model_compat()

        assert AutoConfig.from_pretrained(tmp_path).architectures == [
            "CustomQwen3_5Arch"
        ]


def _install_fake_qwen35_modules(monkeypatch, *, include_moe: bool):
    mlx_pkg = ModuleType("mlx")
    mlx_core = ModuleType("mlx.core")
    mlx_core.bfloat16 = np.float32
    mlx_core.from_fp8 = lambda weight, dtype=None: np.asarray(weight, dtype=np.float32)
    mlx_core.pad = lambda weight, pad_width: np.pad(weight, pad_width)
    mlx_core.stack = lambda arrays, axis=0: np.stack(arrays, axis=axis)
    mlx_pkg.core = mlx_core
    monkeypatch.setitem(sys.modules, "mlx", mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)

    mlx_lm_pkg = ModuleType("mlx_lm")
    mlx_lm_models = ModuleType("mlx_lm.models")
    mlx_lm_pkg.models = mlx_lm_models
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm_pkg)
    monkeypatch.setitem(sys.modules, "mlx_lm.models", mlx_lm_models)

    dense_module = ModuleType("mlx_lm.models.qwen3_5")

    class DenseModel:
        def sanitize(self, weights):
            return dict(weights)

    dense_module.Model = DenseModel
    monkeypatch.setitem(sys.modules, "mlx_lm.models.qwen3_5", dense_module)
    mlx_lm_models.qwen3_5 = dense_module

    moe_module = None
    if include_moe:
        moe_module = ModuleType("mlx_lm.models.qwen3_5_moe")

        class MoeModel:
            def sanitize(self, weights):
                return dict(weights)

        moe_module.Model = MoeModel
        monkeypatch.setitem(sys.modules, "mlx_lm.models.qwen3_5_moe", moe_module)
        mlx_lm_models.qwen3_5_moe = moe_module

    def _fake_find_spec(name: str):
        if name == "mlx_lm.models.qwen3_5":
            return object()
        if name == "mlx_lm.models.qwen3_5_moe":
            return object() if include_moe else None
        return None

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    return dense_module, moe_module


class TestMiniCPM4ModelTypeCompatPatch:
    def test_minicpm4_resolves_to_the_minicpm_module(self, monkeypatch) -> None:
        from mlx_lm import utils as mlx_lm_utils

        remapping = dict(mlx_lm_utils.MODEL_REMAPPING)
        remapping.pop("minicpm4", None)
        monkeypatch.setattr(mlx_lm_utils, "MODEL_REMAPPING", remapping)
        config = {"model_type": "minicpm4", "architectures": ["MiniCPMForCausalLM"]}
        with pytest.raises(ValueError, match="minicpm4"):
            mlx_lm_utils._get_classes(config)

        compat._patch_mlx_lm_minicpm4_model_type()

        model_cls, _ = mlx_lm_utils._get_classes(config)
        assert model_cls.__module__ == "mlx_lm.models.minicpm"


class TestQwen35TextModelTypeCompatPatch:
    def test_text_types_resolve_to_the_shared_qwen35_modules(self, monkeypatch) -> None:
        from mlx_lm import utils as mlx_lm_utils

        remapping = dict(mlx_lm_utils.MODEL_REMAPPING)
        remapping.pop("qwen3_5_text", None)
        remapping.pop("qwen3_5_moe_text", None)
        monkeypatch.setattr(mlx_lm_utils, "MODEL_REMAPPING", remapping)
        dense = {"model_type": "qwen3_5_text", "architectures": ["Qwen3_5ForCausalLM"]}
        moe = {
            "model_type": "qwen3_5_moe_text",
            "architectures": ["Qwen3_5MoeForCausalLM"],
        }
        with pytest.raises(ValueError, match="qwen3_5_text"):
            mlx_lm_utils._get_classes(dense)
        with pytest.raises(ValueError, match="qwen3_5_moe_text"):
            mlx_lm_utils._get_classes(moe)

        compat._patch_mlx_lm_qwen35_text_model_type()

        model_cls, _ = mlx_lm_utils._get_classes(dense)
        assert model_cls.__module__ == "mlx_lm.models.qwen3_5"
        model_cls, _ = mlx_lm_utils._get_classes(moe)
        assert model_cls.__module__ == "mlx_lm.models.qwen3_5_moe"


_LLAMA3_SCALING = {
    "rope_type": "llama3",
    "factor": 32.0,
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 128,
}
_LINEAR_SCALING = {"rope_type": "linear", "factor": 8.0}
_YARN_SCALING = {
    "rope_type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 128,
}


class TestRopeParametersCompatPatch:
    """Transformers 5 saves the RoPE settings only under ``rope_parameters``."""

    @pytest.fixture(autouse=True)
    def _patched(self, monkeypatch) -> None:
        from mlx_lm.models.base import BaseModelArgs

        monkeypatch.setattr(
            BaseModelArgs, "from_dict", BaseModelArgs.__dict__["from_dict"]
        )
        compat._patch_mlx_lm_rope_parameters()

    @pytest.mark.parametrize(
        ("extra", "top_level", "rope_parameters"),
        [
            pytest.param(
                {"model_type": "llama"},
                {"rope_theta": 5e5, "rope_scaling": _LLAMA3_SCALING},
                {"rope_theta": 5e5, **_LLAMA3_SCALING},
                id="scaling",
            ),
            pytest.param(
                {"model_type": "llama"},
                {"rope_theta": 5e5, "rope_scaling": {**_YARN_SCALING, "mscale": 0.0}},
                {"rope_theta": 5e5, **_YARN_SCALING, "attention_factor": 1.0},
                id="yarn-attention-factor",
            ),
            pytest.param(
                {"model_type": "glm4", "attention_bias": False, "head_dim": 64},
                {"rope_theta": 2e4, "partial_rotary_factor": 0.5},
                {
                    "rope_type": "default",
                    "rope_theta": 2e4,
                    "partial_rotary_factor": 0.5,
                },
                id="partial-rotary",
            ),
            pytest.param(
                {"model_type": "gemma3_text", "head_dim": 64, "sliding_window": 16}
                | {"sliding_window_pattern": 2},
                {"rope_theta": 5e5, "rope_scaling": _LINEAR_SCALING}
                | {"rope_local_base_freq": 2e4},
                {
                    "full_attention": {"rope_theta": 5e5, **_LINEAR_SCALING},
                    "sliding_attention": {"rope_type": "default", "rope_theta": 2e4},
                },
                id="per-layer-type",
            ),
        ],
    )
    def test_matches_the_model_built_from_top_level_keys(
        self, extra, top_level, rope_parameters
    ) -> None:
        import mlx.core as mx
        from mlx.utils import tree_map
        from mlx_lm.utils import _get_classes

        config = {
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "vocab_size": 32,
            "max_position_embeddings": 1024,
            **extra,
        }
        model_cls, args_cls = _get_classes(config)
        expected = model_cls(args_cls.from_dict(config | top_level))
        actual = model_cls(
            args_cls.from_dict(config | {"rope_parameters": rope_parameters})
        )
        weights = tree_map(lambda p: mx.random.normal(p.shape), expected.parameters())
        expected.update(weights)
        actual.update(weights)

        tokens = mx.arange(24)[None]
        assert mx.array_equal(actual(tokens), expected(tokens))


class TestQwen35Fp8CompatPatch:
    def test_logs_when_mlx_core_is_unavailable(self, monkeypatch) -> None:
        original_import = builtins.__import__
        warnings = []

        def _fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "mlx.core":
                raise ImportError("missing mlx.core")
            return original_import(name, globals, locals, fromlist, level)

        def _record_warning(message, *args, **_kwargs):
            warnings.append(message % args)

        monkeypatch.setattr(builtins, "__import__", _fake_import)
        monkeypatch.setattr(compat.logger, "warning", _record_warning)

        compat._patch_mlx_lm_qwen35_fp8_sanitize()

        assert any("mlx.core is unavailable" in warning for warning in warnings)

    def test_patches_dense_qwen35_even_when_moe_module_is_missing(
        self, monkeypatch
    ) -> None:
        dense_module, _ = _install_fake_qwen35_modules(monkeypatch, include_moe=False)

        compat._patch_mlx_lm_qwen35_fp8_sanitize()

        sanitized = dense_module.Model().sanitize(
            {
                "language_model.layers.0.linear.weight": np.ones((128, 128)),
                "language_model.layers.0.linear.weight_scale_inv": np.ones((1, 1)),
            }
        )

        assert "language_model.layers.0.linear.weight_scale_inv" not in sanitized
        assert sanitized["language_model.layers.0.linear.weight"].shape == (128, 128)

    def test_dequant_applies_scale_values_by_fp8_block(self, monkeypatch) -> None:
        _install_fake_qwen35_modules(monkeypatch, include_moe=False)

        weight = np.arange(129 * 130, dtype=np.float32).reshape(129, 130)
        scale_inv = np.array(
            [[2.0, 3.0], [5.0, 7.0]],
            dtype=np.float32,
        )
        dequantized = compat._dequantize_qwen35_fp8_weight(
            weight,
            scale_inv,
            sys.modules["mlx.core"],
        )

        expected = weight.copy()
        expected[:128, :128] *= 2.0
        expected[:128, 128:] *= 3.0
        expected[128:, :128] *= 5.0
        expected[128:, 128:] *= 7.0
        assert dequantized.shape == (129, 130)
        np.testing.assert_allclose(dequantized, expected)

    def test_dequantizes_real_fp8_values_with_block_scale(self) -> None:
        import mlx.core as mx

        weight = mx.to_fp8(mx.array([[1.0, -2.0], [0.5, 4.0]]))
        scale_inv = mx.array([[2.0]])

        dequantized = compat._dequantize_qwen35_fp8_weight(weight, scale_inv, mx)

        np.testing.assert_allclose(
            np.array(dequantized.astype(mx.float32)),
            [[2.0, -4.0], [1.0, 8.0]],
        )

    def test_rejects_unexpected_fp8_block_scale_shape(self, monkeypatch) -> None:
        dense_module, _ = _install_fake_qwen35_modules(monkeypatch, include_moe=False)

        compat._patch_mlx_lm_qwen35_fp8_sanitize()

        with pytest.raises(ValueError, match="128x128 FP8 blocks"):
            dense_module.Model().sanitize(
                {
                    "language_model.layers.0.linear.weight": np.ones((128, 128)),
                    "language_model.layers.0.linear.weight_scale_inv": np.ones((2, 1)),
                }
            )

    def test_patches_higher_rank_weights_for_moe(self, monkeypatch) -> None:
        _, moe_module = _install_fake_qwen35_modules(monkeypatch, include_moe=True)
        gate_up_proj_prefix = "language_model.layers.0.mlp.experts.gate_up_proj"

        compat._patch_mlx_lm_qwen35_fp8_sanitize()

        sanitized = moe_module.Model().sanitize(
            {
                f"{gate_up_proj_prefix}.weight": np.ones((2, 256, 128)),
                f"{gate_up_proj_prefix}.weight_scale_inv": np.ones((2, 2, 1)),
                f"{gate_up_proj_prefix}.activation_scale": np.ones((2, 2, 1)),
            }
        )

        assert f"{gate_up_proj_prefix}.weight_scale_inv" not in sanitized
        assert f"{gate_up_proj_prefix}.activation_scale" not in sanitized
        assert sanitized[f"{gate_up_proj_prefix}.weight"].shape == (2, 256, 128)

    @pytest.mark.parametrize("with_combined", [False, True])
    def test_per_expert_moe_weights_load_in_expert_order(
        self, with_combined: bool
    ) -> None:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from mlx_lm.models.qwen3_5_moe import Model, ModelArgs

        args = ModelArgs.from_dict(
            {
                "model_type": "qwen3_5_moe",
                "hidden_size": 16,
                "num_hidden_layers": 1,
                "full_attention_interval": 1,
                "num_attention_heads": 1,
                "num_key_value_heads": 1,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 8,
                "shared_expert_intermediate_size": 8,
                "vocab_size": 32,
            }
        )
        model = Model(args)
        weights = dict(tree_flatten(model.parameters()))
        prefix = "model.language_model.layers.0.mlp.experts"
        expected = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            key = f"language_model.model.layers.0.mlp.switch_mlp.{proj}.weight"
            expected[key] = weights.pop(key)
            for i in (1, 0):
                weights[f"{prefix}.{i}.{proj}.weight"] = expected[key][i]
        if with_combined:
            weights[f"{prefix}.gate_up_proj"] = mx.zeros((2, 16, 16))
            weights[f"{prefix}.down_proj"] = mx.zeros((2, 16, 8))

        stacked = compat._stack_qwen36_moe_per_expert_weights(weights, mx)
        sanitized = model.sanitize(stacked)
        model.load_weights(list(sanitized.items()), strict=True)
        for key, value in expected.items():
            assert mx.array_equal(sanitized[key], value).item()

    def test_pre_stacked_moe_is_noop_for_per_expert_helper(self, monkeypatch) -> None:
        # Pre-stacked checkpoints (mlx-community redistributions, Qwen3.6 bf16
        # master) ship `experts.gate_up_proj` / `experts.down_proj` already
        # combined. The per-expert helper must short-circuit and pass them
        # through unchanged, leaving the combined-format branch in upstream
        # sanitize free to do its split.
        _, moe_module = _install_fake_qwen35_modules(monkeypatch, include_moe=True)
        prefix = "model.language_model.layers.0.mlp.experts"

        compat._patch_mlx_lm_qwen35_fp8_sanitize()

        gate_up = np.arange(2 * 12 * 4, dtype=np.float32).reshape(2, 12, 4)
        down = np.arange(2 * 4 * 6, dtype=np.float32).reshape(2, 4, 6)
        weights = {
            f"{prefix}.gate_up_proj": gate_up,
            f"{prefix}.down_proj": down,
        }
        sanitized = moe_module.Model().sanitize(weights)

        # Helper is a no-op: combined keys present unchanged, no per-expert
        # keys appear.
        np.testing.assert_array_equal(sanitized[f"{prefix}.gate_up_proj"], gate_up)
        np.testing.assert_array_equal(sanitized[f"{prefix}.down_proj"], down)
        assert not any(f"{prefix}.0." in k for k in sanitized)

    def test_non_contiguous_per_expert_indices_raise(self, monkeypatch) -> None:
        # Defensive: a malformed checkpoint shipping experts {0, 1, 3} (skipping
        # 2) would silently drop expert 3 if the stacker walked indices in
        # order. Helper must raise loudly so the user diagnoses the missing
        # tensor instead of getting subtly wrong output.
        _, moe_module = _install_fake_qwen35_modules(monkeypatch, include_moe=True)
        prefix = "model.language_model.layers.0.mlp.experts"

        compat._patch_mlx_lm_qwen35_fp8_sanitize()

        gapped = {
            f"{prefix}.0.gate_proj.weight": np.zeros((6, 4)),
            f"{prefix}.0.up_proj.weight": np.zeros((6, 4)),
            f"{prefix}.0.down_proj.weight": np.zeros((4, 6)),
            f"{prefix}.1.gate_proj.weight": np.zeros((6, 4)),
            f"{prefix}.1.up_proj.weight": np.zeros((6, 4)),
            f"{prefix}.1.down_proj.weight": np.zeros((4, 6)),
            f"{prefix}.3.gate_proj.weight": np.zeros((6, 4)),
            f"{prefix}.3.up_proj.weight": np.zeros((6, 4)),
            f"{prefix}.3.down_proj.weight": np.zeros((4, 6)),
        }

        with pytest.raises(ValueError, match="non-contiguous"):
            moe_module.Model().sanitize(gapped)

    def test_missing_projection_family_raises(self, monkeypatch) -> None:
        # Defensive: a malformed checkpoint missing one entire projection
        # family (e.g., no down_proj at all) must surface as a clear
        # ValueError naming the missing family, rather than a raw KeyError
        # leaking from the walk step. The same path also covers the case
        # where only some experts have a given projection (mismatched index
        # sets across families).
        _, moe_module = _install_fake_qwen35_modules(monkeypatch, include_moe=True)
        prefix = "model.language_model.layers.0.mlp.experts"

        compat._patch_mlx_lm_qwen35_fp8_sanitize()

        # 1) Entire down_proj family absent.
        no_down = {
            f"{prefix}.0.gate_proj.weight": np.zeros((6, 4)),
            f"{prefix}.0.up_proj.weight": np.zeros((6, 4)),
            f"{prefix}.1.gate_proj.weight": np.zeros((6, 4)),
            f"{prefix}.1.up_proj.weight": np.zeros((6, 4)),
        }
        with pytest.raises(ValueError, match="missing projection families"):
            moe_module.Model().sanitize(no_down)

        # 2) down_proj missing for one expert (mismatched index sets).
        partial_down = {
            f"{prefix}.0.gate_proj.weight": np.zeros((6, 4)),
            f"{prefix}.0.up_proj.weight": np.zeros((6, 4)),
            f"{prefix}.0.down_proj.weight": np.zeros((4, 6)),
            f"{prefix}.1.gate_proj.weight": np.zeros((6, 4)),
            f"{prefix}.1.up_proj.weight": np.zeros((6, 4)),
            # missing f"{prefix}.1.down_proj.weight"
        }
        with pytest.raises(ValueError, match="mismatched down_proj"):
            moe_module.Model().sanitize(partial_down)

    def test_per_expert_helper_does_not_run_on_dense_qwen35(self, monkeypatch) -> None:
        # The dense qwen3_5 patch wraps sanitize with FP8 dequant only — the
        # per-expert stacking helper must NOT run on dense Qwen3.5/3.6
        # checkpoints (no expert tensors exist in dense models, so even an
        # accidental call would be a no-op, but the patch architecture
        # makes the MoE-only nature explicit).
        dense_module, _ = _install_fake_qwen35_modules(monkeypatch, include_moe=True)

        compat._patch_mlx_lm_qwen35_fp8_sanitize()

        # Dense weights with FP8 quant; no expert tensors anywhere.
        sanitized = dense_module.Model().sanitize(
            {
                "model.language_model.layers.0.self_attn.q_proj.weight": np.ones(
                    (128, 128)
                ),
                "model.language_model.layers.0.self_attn.q_proj.weight_scale_inv": np.ones(
                    (1, 1)
                ),
            }
        )
        assert (
            "model.language_model.layers.0.self_attn.q_proj.weight_scale_inv"
            not in sanitized
        )
        assert sanitized[
            "model.language_model.layers.0.self_attn.q_proj.weight"
        ].shape == (128, 128)


class TestExaone4ConfigCompatPatch:
    def test_no_sliding_window_config_loads_all_full_attention(self) -> None:
        from transformers.models.exaone4.configuration_exaone4 import Exaone4Config

        compat._patch_transformers_exaone4_config()
        config = Exaone4Config(num_hidden_layers=4, sliding_window=None)

        assert config.layer_types == ["full_attention"] * 4

    def test_sliding_window_config_keeps_transformers_derivation(self) -> None:
        from transformers.models.exaone4.configuration_exaone4 import Exaone4Config

        compat._patch_transformers_exaone4_config()
        config = Exaone4Config(
            num_hidden_layers=4, sliding_window=4096, sliding_window_pattern=4
        )

        # Shim stays inert: transformers derives its own sliding/full mix.
        assert "sliding_attention" in config.layer_types

    def test_string_sliding_window_pattern_derives_layer_types(self) -> None:
        from transformers.models.exaone4.configuration_exaone4 import Exaone4Config

        compat._patch_transformers_exaone4_config()
        config = Exaone4Config(
            num_hidden_layers=8,
            sliding_window=4096,
            sliding_window_pattern="LLLG",
        )

        expected_period = [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ]
        assert config.layer_types == expected_period * 2

    @pytest.mark.parametrize("pattern", ["", "LLXG", "LLLL", "GGGG"])
    def test_malformed_string_sliding_window_pattern_is_rejected(
        self, pattern: str
    ) -> None:
        from transformers.models.exaone4.configuration_exaone4 import Exaone4Config

        compat._patch_transformers_exaone4_config()

        with pytest.raises(ValueError, match="both 'L' and 'G'"):
            Exaone4Config(
                num_hidden_layers=4,
                sliding_window=4096,
                sliding_window_pattern=pattern,
            )

    def test_explicit_layer_types_are_preserved(self) -> None:
        from transformers.models.exaone4.configuration_exaone4 import Exaone4Config

        compat._patch_transformers_exaone4_config()
        explicit = ["full_attention", "sliding_attention"]
        config = Exaone4Config(
            num_hidden_layers=2, sliding_window=None, layer_types=list(explicit)
        )

        assert config.layer_types == explicit

    def test_patch_is_idempotent(self) -> None:
        from transformers.models.exaone4.configuration_exaone4 import Exaone4Config

        compat._patch_transformers_exaone4_config()
        once = Exaone4Config.__post_init__
        compat._patch_transformers_exaone4_config()
        twice = Exaone4Config.__post_init__

        assert once is twice
        assert Exaone4Config._vllm_metal_exaone4_patched is True


class TestWrapModelSanitize:
    def test_returns_false_when_class_has_no_sanitize(self) -> None:
        class ModelWithoutSanitize:
            pass

        applied = compat._wrap_model_sanitize(
            ModelWithoutSanitize,
            "_vllm_metal_test_patch",
            lambda _self, weights: weights,
        )

        assert applied is False
        assert not hasattr(ModelWithoutSanitize, "sanitize")


class TestMetalRayLocalGpuIds:
    """Pure-logic coverage for the Ray V2 worker resource resolver.

    Exercises the decision the ``get_node_and_physical_gpu_ids`` override
    delegates to — no Ray, no cluster — so it runs in CI on the validated
    single-node path.
    """

    def test_single_mlx_resource_maps_to_local_index_zero(self) -> None:
        assert compat._metal_ray_local_gpu_ids("node-1", {"mlx": 1}, "mlx") == (
            "node-1",
            [0],
        )

    def test_multiple_units_enumerate_local_indices(self) -> None:
        assert compat._metal_ray_local_gpu_ids("node-1", {"mlx": 2}, "mlx") == (
            "node-1",
            [0, 1],
        )

    def test_missing_resource_fails_loud(self) -> None:
        with pytest.raises(RuntimeError, match="was not assigned"):
            compat._metal_ray_local_gpu_ids("node-1", {"CPU": 1.0}, "mlx")

    def test_empty_assignment_fails_loud(self) -> None:
        with pytest.raises(RuntimeError, match="was not assigned"):
            compat._metal_ray_local_gpu_ids("node-1", {}, "mlx")

    def test_none_assignment_fails_loud(self) -> None:
        with pytest.raises(RuntimeError, match="was not assigned"):
            compat._metal_ray_local_gpu_ids("node-1", None, "mlx")


class _StubWorkerWithMethod:
    """Stands in for RayWorkerProc: exposes the upstream method name so the
    override has something to replace."""

    def get_node_and_physical_gpu_ids(self) -> tuple[str, list[int]]:
        return ("stock", [])


class _StubWorkerMissingMethod:
    """A worker actor without the tracked method — the shape a future upstream
    rename would produce."""


class TestInstallMetalOverride:
    """Coverage for installing the Metal Ray worker override on a worker class.

    Pins that the override lands on the method vLLM actually calls
    (``get_node_and_physical_gpu_ids``, renamed from ``get_node_and_gpu_ids`` at
    vLLM 0.24.0); the old code bound the pre-0.24 name and silently left the
    stock method — which KeyErrors on the "mlx" custom resource — in place.
    """

    def test_override_replaces_the_upstream_method_and_resolves_mlx(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ray = pytest.importorskip("ray")

        class _FakeRuntimeContext:
            def get_node_id(self) -> str:
                return "node-x"

            def get_assigned_resources(self) -> dict[str, float]:
                return {"mlx": 1.0}

        monkeypatch.setattr(ray, "get_runtime_context", lambda: _FakeRuntimeContext())

        compat._install_metal_override(_StubWorkerWithMethod)

        assert _StubWorkerWithMethod._metal_patched is True
        # The override lands on the method upstream calls, NOT the pre-0.24 name.
        assert not hasattr(_StubWorkerWithMethod, "get_node_and_gpu_ids")
        resolved = _StubWorkerWithMethod().get_node_and_physical_gpu_ids()
        assert resolved == ("node-x", [0])

    def test_missing_method_fails_loud(self) -> None:
        with pytest.raises(RuntimeError) as excinfo:
            compat._install_metal_override(_StubWorkerMissingMethod)
        assert str(excinfo.value) == (
            "Ray worker actor _StubWorkerMissingMethod has no "
            "'get_node_and_physical_gpu_ids' method; vllm-metal's Metal Ray "
            "override tracks that upstream name and vLLM appears to have renamed "
            "it. Update vllm_metal.compat for the installed vLLM version."
        )

    def test_second_install_is_a_noop(self) -> None:
        class _Stub:
            def get_node_and_physical_gpu_ids(self) -> tuple[str, list[int]]:
                return ("stock", [])

        compat._install_metal_override(_Stub)
        first = _Stub.get_node_and_physical_gpu_ids
        compat._install_metal_override(_Stub)
        assert _Stub.get_node_and_physical_gpu_ids is first

    def test_patch_ray_distributed_targets_real_worker(self) -> None:
        pytest.importorskip("ray")
        from vllm.v1.executor.ray_executor_v2 import RayWorkerProc

        original = RayWorkerProc.__dict__.get("get_node_and_physical_gpu_ids")
        had_sentinel = "_metal_patched" in RayWorkerProc.__dict__
        try:
            compat._patch_ray_distributed()
            assert RayWorkerProc._metal_patched is True
            assert (
                RayWorkerProc.__dict__["get_node_and_physical_gpu_ids"] is not original
            )
        finally:
            if original is not None:
                RayWorkerProc.get_node_and_physical_gpu_ids = original
            elif "get_node_and_physical_gpu_ids" in RayWorkerProc.__dict__:
                # Upstream defined it on a base class; drop our install so the
                # inherited method is visible again.
                delattr(RayWorkerProc, "get_node_and_physical_gpu_ids")
            if not had_sentinel and "_metal_patched" in RayWorkerProc.__dict__:
                delattr(RayWorkerProc, "_metal_patched")


def _unwrap_qwen3_sanitize(model_cls) -> bool:
    """Restore upstream sanitize if this session already wrapped it."""
    original = getattr(model_cls.sanitize, "_vllm_metal_original_sanitize", None)
    if original is None:
        return False
    model_cls.sanitize = original
    return True


def _tiny_qwen3_args(tie_word_embeddings: bool):
    from mlx_lm.models.qwen3 import ModelArgs

    return ModelArgs(
        model_type="qwen3",
        hidden_size=16,
        num_hidden_layers=1,
        intermediate_size=32,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=32,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rope_theta=10000.0,
        head_dim=8,
        tie_word_embeddings=tie_word_embeddings,
    )


def _official_flat_weights(model) -> dict[str, object]:
    """Backbone tensors in the official flat layout: no ``model.`` prefix."""
    from mlx.nn.utils import tree_flatten

    flat = dict(tree_flatten(model.parameters()))
    return {
        key.removeprefix("model."): value
        for key, value in flat.items()
        if key.startswith("model.")
    }


def _flat_official_qwen3_weights() -> dict[str, object]:
    """Backbone keys exactly as the official Qwen3-Embedding repo stores them."""
    return {
        "embed_tokens.weight": "W-embed",
        "layers.0.input_layernorm.weight": "W-ln",
        "layers.0.self_attn.q_proj.weight": "W-q",
        "norm.weight": "W-norm",
    }


def _qwen3_self(tie_word_embeddings: bool):
    return SimpleNamespace(
        args=SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
    )


class _HeadfulQwen3Self:
    """Duck-typed mlx_lm Qwen3 model: owns an lm_head module when untied."""

    def __init__(self, tie_word_embeddings: bool) -> None:
        self.args = SimpleNamespace(tie_word_embeddings=tie_word_embeddings)
        if not tie_word_embeddings:
            self.lm_head = SimpleNamespace(weight="W-head-module")


class TestQwen3FlatWeightPrefixTransform:
    """Unit tests for the remap applied before mlx_lm's Qwen3 sanitize."""

    def test_flat_backbone_keys_get_model_prefix(self) -> None:
        out = compat._qwen3_flat_weight_prefix(
            _qwen3_self(tie_word_embeddings=True), _flat_official_qwen3_weights()
        )

        assert set(out) == {
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "model.norm.weight",
        }
        assert out["model.embed_tokens.weight"] == "W-embed"

    def test_untied_lm_head_stays_at_top_level(self) -> None:
        # The 8B checkpoint ships tie_word_embeddings=false; mlx_lm's Model
        # expects a top-level lm_head.weight there, not model.lm_head.weight.
        weights = {**_flat_official_qwen3_weights(), "lm_head.weight": "W-head"}

        out = compat._qwen3_flat_weight_prefix(
            _qwen3_self(tie_word_embeddings=False), weights
        )

        assert out["lm_head.weight"] == "W-head"
        assert "model.lm_head.weight" not in out

    def test_tied_lm_head_stays_flat_for_upstream_to_drop(self) -> None:
        weights = {**_flat_official_qwen3_weights(), "lm_head.weight": "W-head"}

        out = compat._qwen3_flat_weight_prefix(
            _qwen3_self(tie_word_embeddings=True), weights
        )

        assert out["lm_head.weight"] == "W-head"

    def test_already_prefixed_checkpoint_passes_through(self) -> None:
        weights = {"model.embed_tokens.weight": "W-embed", "lm_head.weight": "W-head"}

        out = compat._qwen3_flat_weight_prefix(
            _qwen3_self(tie_word_embeddings=True), weights
        )

        assert out == weights

    def test_unrelated_flat_layout_passes_through(self) -> None:
        weights = {"decoder.layers.0.weight": "W", "embed.tbl.weight": "W"}

        out = compat._qwen3_flat_weight_prefix(
            _qwen3_self(tie_word_embeddings=False), weights
        )

        assert out == weights

    def test_untied_headless_checkpoint_drops_lm_head_module_in_pooling_scope(
        self,
    ) -> None:
        # The official 8B embedding checkpoint ships tie_word_embeddings=false
        # but no lm_head tensor at all; a pooling load must not demand one.
        fake_self = _HeadfulQwen3Self(tie_word_embeddings=False)
        assert fake_self.lm_head is not None

        with compat.headless_load_scope():
            out = compat._qwen3_flat_weight_prefix(
                fake_self, _flat_official_qwen3_weights()
            )

        assert "model.norm.weight" in out
        assert not hasattr(fake_self, "lm_head")

    def test_untied_headless_checkpoint_keeps_lm_head_module_outside_pooling(
        self,
    ) -> None:
        # Generation and classify need the head. Outside the embedding scope
        # the module stays, so strict load fails with the missing-tensor error.
        fake_self = _HeadfulQwen3Self(tie_word_embeddings=False)
        assert fake_self.lm_head is not None

        out = compat._qwen3_flat_weight_prefix(
            fake_self, _flat_official_qwen3_weights()
        )

        assert "model.norm.weight" in out
        assert fake_self.lm_head is not None

    def test_headful_checkpoint_keeps_lm_head_module(self) -> None:
        fake_self = _HeadfulQwen3Self(tie_word_embeddings=False)
        weights = {**_flat_official_qwen3_weights(), "lm_head.weight": "W-head"}

        out = compat._qwen3_flat_weight_prefix(fake_self, weights)

        assert out["lm_head.weight"] == "W-head"
        assert fake_self.lm_head is not None

    def test_tied_headless_checkpoint_keeps_lm_head_module(self) -> None:
        # Tied models never construct the module; upstream sanitize owns the
        # flat key, and the transform has nothing to drop.
        fake_self = _HeadfulQwen3Self(tie_word_embeddings=True)

        out = compat._qwen3_flat_weight_prefix(
            fake_self, _flat_official_qwen3_weights()
        )

        assert "model.norm.weight" in out
        assert not hasattr(fake_self, "lm_head")


class TestQwen3FlatPrefixRealStrictLoad:
    """Prove the #730 failure path on the real mlx_lm qwen3.Model.

    ``mlx_lm.load`` calls ``model.sanitize(weights)`` and then
    ``model.load_weights(..., strict=True)``, so the tests below exercise the
    same sequence with the real class instead of a local stand-in.
    """

    @pytest.fixture()
    def real_qwen3_cls(self):
        pytest.importorskip("mlx.core")
        qwen3 = pytest.importorskip("mlx_lm.models.qwen3")
        pre_test_sanitize = qwen3.Model.__dict__.get("sanitize")
        yield qwen3.Model
        if pre_test_sanitize is None:
            delattr(qwen3.Model, "sanitize")
        else:
            qwen3.Model.sanitize = pre_test_sanitize

    @staticmethod
    def _load_like_mlx_lm(model, flat) -> None:
        """Mirror ``mlx_lm.load``: sanitize first, then strict load."""
        weights = model.sanitize(dict(flat))
        model.load_weights(list(weights.items()), strict=True)

    def test_flat_tied_checkpoint_strict_loads_after_patch(
        self, real_qwen3_cls
    ) -> None:
        import mlx.core as mx

        model_cls = real_qwen3_cls
        _unwrap_qwen3_sanitize(model_cls)
        try:
            # The #730 failure: official flat keys, upstream sanitize, strict load.
            flat = _official_flat_weights(
                model_cls(_tiny_qwen3_args(tie_word_embeddings=True))
            )
            flat["norm.weight"] = mx.full((16,), 7.0)
            with pytest.raises(ValueError, match="embed_tokens.weight"):
                self._load_like_mlx_lm(
                    model_cls(_tiny_qwen3_args(tie_word_embeddings=True)), flat
                )

            assert compat._patch_mlx_lm_qwen3_flat_weight_prefix() is True
            # A second install must not stack a second remap.
            assert compat._patch_mlx_lm_qwen3_flat_weight_prefix() is False

            loaded = model_cls(_tiny_qwen3_args(tie_word_embeddings=True))
            self._load_like_mlx_lm(loaded, flat)
            assert float(loaded.model.norm.weight[0]) == 7.0
        finally:
            _unwrap_qwen3_sanitize(model_cls)

    def test_headless_untied_checkpoint_loads_only_under_pooling_scope(
        self, real_qwen3_cls
    ) -> None:
        model_cls = real_qwen3_cls
        _unwrap_qwen3_sanitize(model_cls)
        try:
            # The official 8B shape: untied config, but no lm_head tensor.
            flat = _official_flat_weights(
                model_cls(_tiny_qwen3_args(tie_word_embeddings=False))
            )
            assert "lm_head.weight" not in flat
            with pytest.raises(ValueError, match="embed_tokens.weight"):
                self._load_like_mlx_lm(
                    model_cls(_tiny_qwen3_args(tie_word_embeddings=False)), flat
                )

            assert compat._patch_mlx_lm_qwen3_flat_weight_prefix() is True

            # Generation keeps the module: strict load fails with the honest
            # missing-tensor error instead of a failure at first logits.
            generation = model_cls(_tiny_qwen3_args(tie_word_embeddings=False))
            with pytest.raises(ValueError, match="Missing 1 parameters"):
                self._load_like_mlx_lm(generation, flat)
            assert generation.lm_head is not None

            # Embedding pooling never calls logits: the module is dropped, the
            # strict load passes.
            with compat.headless_load_scope():
                pooling = model_cls(_tiny_qwen3_args(tie_word_embeddings=False))
                self._load_like_mlx_lm(pooling, flat)
            assert not hasattr(pooling, "lm_head")
        finally:
            _unwrap_qwen3_sanitize(model_cls)


class TestD3WeightLayoutTransform:
    """Unit tests for the remap applied before mlx_lm's Qwen3.5 sanitize."""

    def test_flat_d3_backbone_gets_wrapper_prefix(self) -> None:
        weights = {
            "language_model.embed_tokens.weight": "W-embed",
            "language_model.layers.0.self_attn.q_proj.weight": "W-q",
            "language_model.norm.weight": "W-norm",
            "visual.patch_embed.proj.weight": "W-patch",
            "visual.blocks.0.attn.qkv.weight": "W-visual",
        }

        out = compat._d3_weight_layout(None, weights)

        assert set(out) == {
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.0.self_attn.q_proj.weight",
            "language_model.model.norm.weight",
        }
        assert out["language_model.model.embed_tokens.weight"] == "W-embed"

    def test_headless_scope_drops_the_unused_vocabulary_head(self) -> None:
        class _FakeLanguageModel:
            def __init__(self) -> None:
                self.args = SimpleNamespace(tie_word_embeddings=False)
                self.lm_head = object()

        model = SimpleNamespace(language_model=_FakeLanguageModel())
        weights = {
            "language_model.embed_tokens.weight": "W-embed",
            "language_model.layers.0.self_attn.q_proj.weight": "W-q",
        }

        compat._d3_weight_layout(model, weights)
        assert model.language_model.lm_head is not None

        with compat.headless_load_scope():
            out = compat._d3_weight_layout(model, weights)

        assert not hasattr(model.language_model, "lm_head")
        assert "language_model.model.layers.0.self_attn.q_proj.weight" in out

    def test_tied_checkpoint_keeps_its_tied_head(self) -> None:
        class _FakeLanguageModel:
            def __init__(self) -> None:
                self.args = SimpleNamespace(tie_word_embeddings=True)
                self.lm_head = object()

        model = SimpleNamespace(language_model=_FakeLanguageModel())
        weights = {"language_model.embed_tokens.weight": "W-embed"}

        with compat.headless_load_scope():
            compat._d3_weight_layout(model, weights)

        assert model.language_model.lm_head is not None

    def test_wrapper_layout_passes_through(self) -> None:
        weights = {
            "language_model.model.layers.0.self_attn.q_proj.weight": "W-q",
        }

        assert compat._d3_weight_layout(None, weights) == weights

    def test_other_layouts_pass_through(self) -> None:
        weights = {"model.embed_tokens.weight": "W-embed", "lm_head.weight": "W-head"}

        assert compat._d3_weight_layout(None, weights) == weights
