# SPDX-License-Identifier: Apache-2.0
"""Tests for Metal platform."""

import importlib
import json
import os
import platform
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from vllm.config import (
    AuxOutputConfig,
    CacheConfig,
    LoadConfig,
    LoRAConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    WatermarkConfig,
)
from vllm.config.multimodal import MultiModalConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.exceptions import VLLMValidationError
from vllm.pooling_params import LateInteractionParams, PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import AttentionSelectorConfig
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    get_kv_cache_configs,
)
from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheSpec,
)
from vllm.v1.worker.gpu.spec_decode import speculator_config
from vllm.v1.worker.gpu.spec_decode.ngram.config import NgramSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

import vllm_metal.compat as compat
import vllm_metal.config as vm_config
import vllm_metal.platform as platform_module
from tests.stub_runner import make_gemma4_mixed_attention_runner
from tests.tiny_configs import TINY_QWEN3_CONFIG
from vllm_metal.config import reset_config
from vllm_metal.feature_support import Mode, refuse_unserved
from vllm_metal.platform import MetalPlatform
from vllm_metal.v1.cache_policy import WorkerCachePlanner
from vllm_metal.v1.model_adapter import DefaultModelAdapter

_TINY_NEMOTRON_H_CONFIG = {
    "architectures": ["NemotronHForCausalLM"],
    "model_type": "nemotron_h",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "hybrid_override_pattern": "M*",
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "mamba_num_heads": 4,
    "mamba_head_dim": 8,
    "ssm_state_size": 16,
    "n_groups": 1,
    "vocab_size": 256,
    "max_position_embeddings": 4096,
}
_TINY_QWEN3_5_TEXT_CONFIG = {
    "architectures": ["Qwen3_5ForCausalLM"],
    "model_type": "qwen3_5_text",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 256,
    "max_position_embeddings": 4096,
    "linear_num_value_heads": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 16,
    "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4,
    "full_attention_interval": 4,
}


# A shrunken qwen4_moe checkpoint config: vllm-metal's shim maps it onto
# vLLM's Qwen4Exp model, as vllm#71659 does upstream.
_TINY_QWEN4_MOE_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "tie_word_embeddings": False,
    "text_config": {
        "model_type": "qwen4_moe_text",
        "eos_token_id": 7,
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention"] * 3 + ["indexed_attention"],
        "full_attention_interval": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
        "max_position_embeddings": 4096,
        "mamba_ssm_dtype": "float32",
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "hc_count": 4,
        "hc_lowrank": 16,
        "indexer_budget": 16,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 16,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 2,
        "ple_layer_ids": [2],
        "ple_embed_dim": 64,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 101,
        "split_ngram_parts": 2,
        "make_ngram_vocab_size_divisible_by": 8,
    },
    "vision_config": {
        "model_type": "qwen4_moe_vision",
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": 64,
        "num_position_embeddings": 16,
    },
}


@pytest.fixture(autouse=True)
def _isolate_mb_buffer_default(monkeypatch):
    """``check_and_update_config`` installs an env default when the machine
    qualifies; snapshot/restore it so unrelated tests cannot leak it into
    the session, and reset the plugin-ownership marker."""
    saved = os.environ.get("MLX_MAX_MB_PER_BUFFER")
    monkeypatch.setattr(MetalPlatform, "_mb_default_installed", None)
    yield
    if saved is None:
        os.environ.pop("MLX_MAX_MB_PER_BUFFER", None)
    else:
        os.environ["MLX_MAX_MB_PER_BUFFER"] = saved


class _PluginSpeculatorConfig(SpeculatorConfig):
    """A plugin's own speculator, registered the way a vLLM general plugin does."""

    speculator_class = "vllm.v1.worker.gpu.spec_decode.speculator.BaseSpeculator"


class _PluginNgramSpeculatorConfig(NgramSpeculatorConfig):
    """A plugin speculator that builds on vLLM's ngram setup."""

    speculator_class = "vllm.v1.worker.gpu.spec_decode.speculator.BaseSpeculator"


class TestMetalPlatform:
    """Tests for MetalPlatform class."""

    def _platform_config(
        self,
        model_config: object | None = None,
        cache_config: CacheConfig | SimpleNamespace | None = None,
        parallel_config: ParallelConfig | SimpleNamespace | None = None,
        scheduler_config: SchedulerConfig | SimpleNamespace | None = None,
        speculative_config: object | None = None,
        lora_config: object | None = None,
    ) -> VllmConfig:
        """Build the upstream DTOs without re-entering the platform hook."""
        model_fields = vars(model_config) if model_config is not None else {}
        model_fields.setdefault("revision", None)
        model_fields.setdefault("runner_type", "generate")
        max_model_len = int(model_fields.get("max_model_len", 2048))
        cache = (
            cache_config
            if isinstance(cache_config, CacheConfig)
            else CacheConfig(**vars(cache_config))
            if cache_config
            else CacheConfig()
        )
        if isinstance(parallel_config, ParallelConfig):
            parallel = parallel_config
        else:
            parallel = ParallelConfig()
            if parallel_config is not None:
                for field, value in vars(parallel_config).items():
                    setattr(parallel, field, value)
        scheduler = (
            scheduler_config
            if isinstance(scheduler_config, SchedulerConfig)
            else SchedulerConfig(
                max_model_len=max_model_len,
                is_encoder_decoder=False,
                **(vars(scheduler_config) if scheduler_config else {}),
            )
        )

        # VllmConfig.__post_init__ calls the active platform hook. Bypass it
        # because these tests invoke that hook explicitly below.
        config = object.__new__(VllmConfig)
        config.model_config = model_config  # type: ignore[assignment]
        config.load_config = LoadConfig()
        config.cache_config = cache
        config.parallel_config = parallel
        config.scheduler_config = scheduler
        config.speculative_config = speculative_config  # type: ignore[assignment]
        config.lora_config = lora_config  # type: ignore[assignment]
        config.aux_output_config = AuxOutputConfig()
        config.additional_config = {}
        return config

    def _patch_stt_resolution(
        self,
        monkeypatch: pytest.MonkeyPatch,
        is_stt: bool,
        expected_revision: str | None = None,
    ) -> None:
        def resolve(model, *, revision):
            assert revision == expected_revision
            return model

        def detect(_model, *, revision, hub):
            assert revision == expected_revision
            return is_stt

        monkeypatch.setattr(
            "vllm_metal.utils.get_model_download_path",
            resolve,
        )
        monkeypatch.setattr("vllm_metal.stt.detection.is_stt_model", detect)

    def _detection_platform_config(
        self,
        *,
        model: str = "openai/whisper-tiny",
        tokenizer: str | None = None,
        model_type: str = "whisper",
    ) -> VllmConfig:
        return self._platform_config(
            speculative_config=None,
            parallel_config=SimpleNamespace(
                worker_cls="auto",
                distributed_executor_backend="auto",
                pipeline_parallel_size=1,
                tensor_parallel_size=1,
                disable_custom_all_reduce=False,
            ),
            cache_config=SimpleNamespace(
                kv_cache_dtype_skip_layers=[],
                block_size=None,
            ),
            model_config=SimpleNamespace(
                enable_sleep_mode=False,
                model=model,
                disable_cascade_attn=False,
                tokenizer=tokenizer,
                multimodal_config=None,
                hf_config=SimpleNamespace(model_type=model_type),
                is_hybrid=False,
            ),
            scheduler_config=SimpleNamespace(
                async_scheduling=True,
                enable_chunked_prefill=False,
            ),
        )

    def test_moe_offload_budget_is_scoped_to_its_engine(self, monkeypatch) -> None:
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        first, second = (
            self._detection_platform_config(model="llama", model_type="llama")
            for _ in range(2)
        )
        first.model_config.runner_type = second.model_config.runner_type = "generate"
        second.model_config.quantization = None
        first.additional_config = {"moe_expert_offload": {"cache_gb": 0.125}}
        second.lora_config = LoRAConfig()
        MetalPlatform.check_and_update_config(first)
        MetalPlatform.check_and_update_config(second)

    @pytest.mark.parametrize(
        ("is_hybrid", "chunked_prefill", "option"),
        [
            (False, True, "--enable-chunked-prefill"),
            (True, False, "--enable-prefix-caching"),
        ],
    )
    def test_step_pooling_refuses_options_that_split_a_prompt(
        self, monkeypatch, is_hybrid, chunked_prefill, option
    ) -> None:
        """vLLM honors either flag when set, and the scheduler then hands the
        STEP pooler part of a prompt, which stops the engine."""
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        config = self._detection_platform_config(model="llama", model_type="llama")
        config.model_config.runner_type = "pooling"
        config.model_config.pooler_config = SimpleNamespace(tok_pooling_type="STEP")
        config.model_config.is_hybrid = is_hybrid
        config.scheduler_config.enable_chunked_prefill = chunked_prefill
        config.cache_config.enable_prefix_caching = True

        with pytest.raises(NotImplementedError, match=option):
            MetalPlatform.check_and_update_config(config)

    def test_step_pooling_keeps_prefix_caching_without_hybrid_state(
        self, monkeypatch
    ) -> None:
        """Only a hybrid model's prefix caching splits prompts."""
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        config = self._detection_platform_config(model="llama", model_type="llama")
        config.model_config.runner_type = "pooling"
        config.model_config.pooler_config = SimpleNamespace(tok_pooling_type="STEP")
        config.model_config.is_hybrid = False
        config.scheduler_config.enable_chunked_prefill = False
        config.cache_config.enable_prefix_caching = True

        MetalPlatform.check_and_update_config(config)

        assert config.cache_config.enable_prefix_caching is True

    def test_moe_offload_is_accepted_on_the_draft_runner(self, monkeypatch) -> None:
        """Metal runs the draft runner on the generate path."""
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        config = self._detection_platform_config(model="llama", model_type="llama")
        config.model_config.runner_type = "draft"
        config.additional_config = {"moe_expert_offload": {"cache_gb": 0.125}}
        MetalPlatform.check_and_update_config(config)

    def test_turboquant_is_scoped_to_its_engine(self, monkeypatch) -> None:
        """An earlier engine's TurboQuant does not refuse a speech-to-text one."""
        first = self._detection_platform_config(model="llama", model_type="llama")
        first.additional_config = {"turboquant": True}
        second = self._detection_platform_config()
        second.additional_config = {"turboquant": False}
        reset_config()
        try:
            self._patch_stt_resolution(monkeypatch, is_stt=False)
            MetalPlatform.check_and_update_config(first)
            self._patch_stt_resolution(monkeypatch, is_stt=True)
            MetalPlatform.check_and_update_config(second)
        finally:
            reset_config()

    def test_refused_config_keeps_diffusion_request_validation(
        self, monkeypatch
    ) -> None:
        """A refused engine does not change how the served one checks requests."""
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        monkeypatch.setattr(MetalPlatform, "_serves_diffusion", True)
        refused = self._detection_platform_config(model="llama", model_type="llama")
        refused.lora_config = LoRAConfig()
        refused.additional_config = {"moe_expert_offload": {"cache_gb": 0.125}}
        with pytest.raises(NotImplementedError, match="does not support LoRA"):
            MetalPlatform.check_and_update_config(refused)

        with pytest.raises(VLLMValidationError, match="top_p"):
            MetalPlatform.validate_request({}, SamplingParams(top_p=0.9))

    @pytest.mark.parametrize(
        "additional_config,message",
        [
            ({"turboquant": "false"}, "turboquant must be true or false"),
            ({"k_quant": "q4_0"}, "turboquant must be true to set k_quant"),
            ({"turboquant": True, "v_quant": []}, "Invalid v_quant"),
        ],
    )
    def test_startup_rejects_invalid_turboquant_config(
        self, monkeypatch, additional_config: dict[str, object], message: str
    ) -> None:
        config = self._platform_config()
        config.additional_config = additional_config
        monkeypatch.setattr(
            vm_config, "_config", vm_config.MetalConfig(mlx_device="gpu")
        )

        with pytest.raises(ValueError, match=message):
            MetalPlatform.check_and_update_config(config)

        assert vm_config.get_config() == vm_config.MetalConfig(mlx_device="gpu")

    def test_device_name(self) -> None:
        """Test device name retrieval."""
        name = MetalPlatform.get_device_name()
        assert "Apple Silicon" in name

    @pytest.mark.parametrize("value", [None, True, 4, "q8", {"bits": 4}])
    def test_dspark_quantization_rejects_invalid_mode(self, value):
        config = self._platform_config(
            speculative_config=SimpleNamespace(method="dspark")
        )
        config.additional_config = {"dspark_draft_quantization": value}
        with pytest.raises(ValueError, match="dspark_draft_quantization must be 'q4'"):
            MetalPlatform.check_and_update_config(config)

    @pytest.mark.parametrize("method", [None, "dflash", "draft_model", "ngram"])
    def test_dspark_quantization_rejects_other_serving_methods(self, method):
        config = self._platform_config(
            speculative_config=SimpleNamespace(method=method) if method else None
        )
        config.additional_config = {"dspark_draft_quantization": "q4"}
        with pytest.raises(ValueError, match="requires method='dspark'"):
            MetalPlatform.check_and_update_config(config)

    @pytest.mark.parametrize("quantization", [None, "q4"])
    def test_dspark_quantization_accepts_supported_configuration(self, quantization):
        config = self._platform_config(
            speculative_config=SimpleNamespace(
                method="dspark",
                custom_method=None,
                num_speculative_tokens=7,
            ),
        )
        additional = (
            {"dspark_draft_quantization": quantization}
            if quantization is not None
            else {}
        )
        config.additional_config = additional.copy()
        MetalPlatform.check_and_update_config(config)
        assert config.additional_config == additional
        assert config.speculative_config.method == "dspark"

    def test_set_device_valid(self) -> None:
        """Test setting valid device."""
        MetalPlatform.set_device(0)  # Should not raise

    def test_set_device_invalid(self) -> None:
        """Test setting invalid device."""
        with pytest.raises(ValueError, match="only supports device 0"):
            MetalPlatform.set_device(1)

    def test_set_device_accepts_torch_device(self) -> None:
        """Ray's compiled-DAG path passes a torch.device, not an int."""
        MetalPlatform.set_device(torch.device("cpu"))  # index None -> ok
        MetalPlatform.set_device(torch.device("cpu", 0))  # index 0 -> ok
        with pytest.raises(ValueError, match="only supports device 0"):
            MetalPlatform.set_device(torch.device("cpu", 1))

    @pytest.mark.parametrize(
        "sampling_params",
        [
            SamplingParams(logit_bias={1: 2.0}),
            SamplingParams(min_tokens=2),
        ],
        ids=["logit-bias", "min-tokens"],
    )
    def test_validate_request_accepts_logits_processor_controls(
        self, sampling_params: SamplingParams
    ) -> None:
        MetalPlatform.validate_request({}, sampling_params)

    @pytest.mark.parametrize(
        ("sampling_params", "control"),
        [
            (SamplingParams(temperature=0.0, logit_bias={1: 2.0}), "logit_bias"),
            (SamplingParams(temperature=0.0, min_tokens=2), "min_tokens"),
        ],
        ids=["logit-bias", "min-tokens"],
    )
    def test_validate_request_rejects_logits_processor_controls_on_mps(
        self,
        monkeypatch: pytest.MonkeyPatch,
        sampling_params: SamplingParams,
        control: str,
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_BACKEND", "mps")
        with pytest.raises(VLLMValidationError, match=control) as exc_info:
            MetalPlatform.validate_request({}, sampling_params)
        assert exc_info.value.parameter == control

    @pytest.mark.parametrize(
        ("sampling_params", "control"),
        [
            (
                SamplingParams(thinking_token_budget=64),
                "thinking_token_budget",
            ),
            (
                SamplingParams(thinking_token_budget=0),
                "thinking_token_budget",
            ),
        ],
        ids=["thinking-budget", "thinking-budget-zero"],
    )
    def test_validate_request_rejects_thinking_token_budget(
        self,
        sampling_params: SamplingParams,
        control: str,
    ) -> None:
        with pytest.raises(VLLMValidationError, match=control) as exc_info:
            MetalPlatform.validate_request({}, sampling_params)
        assert exc_info.value.parameter == control

    @pytest.mark.parametrize(
        ("backend", "diffusion"),
        [
            ("mlx", False),
            ("mlx", True),
            ("mps", False),
        ],
    )
    def test_validate_request_rejects_prompt_logprob_token_ids(
        self,
        monkeypatch: pytest.MonkeyPatch,
        backend: str,
        diffusion: bool,
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_BACKEND", backend)
        monkeypatch.setattr(MetalPlatform, "_serves_diffusion", diffusion)

        with pytest.raises(
            VLLMValidationError, match="prompt_logprob_token_ids"
        ) as exc_info:
            MetalPlatform.validate_request(
                {}, SamplingParams(temperature=0, prompt_logprob_token_ids=[1])
            )
        assert exc_info.value.parameter == "prompt_logprob_token_ids"

    @pytest.mark.parametrize("diffusion", [False, True])
    def test_validate_request_rejects_prompt_logprob_start_on_mlx(
        self, monkeypatch: pytest.MonkeyPatch, diffusion: bool
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_BACKEND", "mlx")
        monkeypatch.setattr(MetalPlatform, "_serves_diffusion", diffusion)
        params = SamplingParams(
            temperature=0, prompt_logprobs=1, prompt_logprob_start=2
        )

        with pytest.raises(
            VLLMValidationError,
            match=re.escape(
                "prompt_logprob_start is not supported on the MLX backend."
            ),
        ) as exc_info:
            MetalPlatform.validate_request({}, params)
        assert exc_info.value.parameter == "prompt_logprob_start"

    @pytest.mark.parametrize(
        ("backend", "start"), [("mlx", 0), ("mps", 2)], ids=["mlx-first-row", "mps"]
    )
    def test_validate_request_allows_prompt_logprob_start_zero_on_mlx_and_any_on_mps(
        self, monkeypatch: pytest.MonkeyPatch, backend: str, start: int
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_BACKEND", backend)

        MetalPlatform.validate_request(
            {},
            SamplingParams(
                temperature=0, prompt_logprobs=1, prompt_logprob_start=start
            ),
        )

    @pytest.mark.parametrize("backend", ["mlx", "mps"])
    def test_validate_request_allows_full_vocab_logprobs_for_generation(
        self, monkeypatch: pytest.MonkeyPatch, backend: str
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_BACKEND", backend)
        monkeypatch.setattr(MetalPlatform, "_serves_diffusion", False)

        MetalPlatform.validate_request({}, SamplingParams(temperature=0, logprobs=-1))

    @pytest.mark.parametrize(
        ("pooling_params", "parameter", "message"),
        [
            (
                PoolingParams(
                    task="embed",
                    late_interaction_params=LateInteractionParams(
                        mode="cache_query", query_key="query-0"
                    ),
                ),
                "late_interaction_params",
                "late-interaction",
            ),
            (
                PoolingParams(task="embed", requires_token_ids=True),
                "requires_token_ids",
                "token-level ALL",
            ),
            (PoolingParams(task="embed", step_tag_id=1), "step_tag_id", "STEP"),
            (
                PoolingParams(task="embed", returned_token_ids=[1]),
                "returned_token_ids",
                "returned_token_ids",
            ),
            (
                PoolingParams(task="embed", extra_kwargs={"foo": True}),
                "extra_kwargs",
                "extra pooling kwargs",
            ),
            (
                PoolingParams(task="embed", use_activation=False),
                "use_activation",
                "use_activation=False",
            ),
        ],
        ids=[
            "late-interaction",
            "token-ids",
            "step-tag",
            "returned-token-ids",
            "extra-kwargs",
            "embed-no-activation",
        ],
    )
    def test_validate_request_rejects_unsupported_pooling_options(
        self,
        pooling_params: PoolingParams,
        parameter: str,
        message: str,
    ) -> None:
        """The engine treats runner exceptions as fatal, so reject up front."""
        with pytest.raises(VLLMValidationError, match=message) as exc_info:
            MetalPlatform.validate_request({}, pooling_params)
        assert exc_info.value.parameter == parameter

    @pytest.mark.parametrize(
        "pooling_params",
        [
            PoolingParams(task="embed", use_activation=True),
            PoolingParams(task="classify", use_activation=False),
        ],
        ids=["embed", "classify-no-activation"],
    )
    def test_validate_request_accepts_supported_pooling_options(
        self, pooling_params: PoolingParams
    ) -> None:
        MetalPlatform.validate_request({}, pooling_params)

    @pytest.mark.parametrize("speculative", [False, True])
    def test_mps_sampling_requires_greedy_only_for_speculation(
        self, monkeypatch, speculative
    ):
        monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mps")
        monkeypatch.setattr(MetalPlatform, "_mps_speculative", speculative)
        params = SamplingParams(temperature=0.8, top_k=25, top_p=0.85)
        if speculative:
            with pytest.raises(VLLMValidationError, match="temperature"):
                MetalPlatform.validate_request({}, params)
        else:
            MetalPlatform.validate_request({}, params)

    def test_sleep_mode_is_available(self) -> None:
        assert MetalPlatform.is_sleep_mode_available()

    def test_check_and_update_config_rejects_sleep_mode_with_mtp_drafting(
        self,
    ) -> None:
        vllm_config = self._platform_config(
            model_config=SimpleNamespace(enable_sleep_mode=True),
            speculative_config=SimpleNamespace(method="mtp", custom_method=None),
        )
        with pytest.raises(NotImplementedError, match="Sleep mode.*method='mtp'"):
            MetalPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize("method", ["ngram", "draft_model", "dflash", "dspark"])
    def test_sleep_mode_accepts_drafters_without_private_kv(self, method) -> None:
        """Their KV, if any, is a view of the storage that sleep re-creates."""
        vllm_config = self._platform_config(
            speculative_config=SimpleNamespace(method=method)
        )
        MetalPlatform._check_sleep_mode_config(vllm_config)

    @pytest.mark.parametrize(
        ("requested", "expected"), [(None, 16), (64, 64)], ids=["default", "explicit"]
    )
    def test_unset_block_size_defaults_to_16_and_an_explicit_one_stays(
        self, requested: int | None, expected: int
    ) -> None:
        vllm_config = self._platform_config(
            cache_config=CacheConfig(block_size=requested)
        )

        MetalPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.block_size == expected

    def test_check_and_update_config_accepts_mps_config_without_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mps")
        MetalPlatform.check_and_update_config(self._platform_config())

    def test_validate_request_accepts_min_p(self) -> None:
        MetalPlatform.validate_request({}, SamplingParams(min_p=0.2))

    @pytest.mark.parametrize("omni", [False, True])
    def test_mps_repetition_penalty_requires_omni(self, monkeypatch, omni):
        monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mps")
        monkeypatch.setattr(MetalPlatform, "_serves_omni", omni)
        params = SamplingParams(temperature=0, repetition_penalty=1.05)
        if omni:
            MetalPlatform.validate_request({}, params)
        else:
            with pytest.raises(VLLMValidationError, match="repetition_penalty"):
                MetalPlatform.validate_request({}, params)

    def test_mps_accepts_prompt_logprobs(self, monkeypatch):
        monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mps")
        MetalPlatform.validate_request(
            {}, SamplingParams(temperature=0, prompt_logprobs=5)
        )

    def test_check_and_update_config_rejects_pipeline_with_tensor_parallel(
        self,
    ) -> None:
        """PP is allowed, but combining PP>1 with TP>1 is rejected at config time."""
        vllm_config = self._platform_config(
            speculative_config=None,
            cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=[]),
            parallel_config=SimpleNamespace(
                worker_cls="auto",
                # "mp", not "uni": uni+PP>1 short-circuits to the uni-executor
                # guard; "mp" reaches the PP+TP check this test targets.
                distributed_executor_backend="mp",
                pipeline_parallel_size=2,
                tensor_parallel_size=2,
                disable_custom_all_reduce=False,
            ),
            model_config=None,
        )
        with pytest.raises(
            NotImplementedError, match="alone or combined with pipeline"
        ):
            MetalPlatform.check_and_update_config(vllm_config)

    def test_check_and_update_config_validates_the_environment_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A bad ``VLLM_METAL_*`` value fails the config hook before the PP+TP
        check that this config would otherwise trip."""
        monkeypatch.setenv("VLLM_METAL_SPEC_INGEST_CHUNK", "1k")
        vllm_config = self._platform_config(
            speculative_config=None,
            cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=[]),
            parallel_config=SimpleNamespace(
                worker_cls="auto",
                distributed_executor_backend="mp",
                pipeline_parallel_size=2,
                tensor_parallel_size=2,
                disable_custom_all_reduce=False,
            ),
            model_config=None,
        )
        with pytest.raises(
            ValueError, match="VLLM_METAL_SPEC_INGEST_CHUNK must be an integer"
        ):
            MetalPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        ("quantization", "multimodal_config", "rejects_pp"),
        [
            (None, None, False),
            ("auto_awq", None, True),
            ("gguf", None, True),
            ("auto_awq", MultiModalConfig(), False),
        ],
        ids=["safetensors", "text-awq", "text-gguf", "multimodal-awq"],
    )
    def test_check_and_update_config_handles_pipeline_loader_routes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        quantization: str | None,
        multimodal_config: MultiModalConfig | None,
        rejects_pp: bool,
    ) -> None:
        """PP admits lazy loaders and rejects proven eager text loaders."""
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        reset_config()
        try:
            vllm_config = self._platform_config(
                parallel_config=SimpleNamespace(
                    worker_cls="auto",
                    distributed_executor_backend="auto",
                    pipeline_parallel_size=2,
                    tensor_parallel_size=1,
                    disable_custom_all_reduce=False,
                ),
                cache_config=SimpleNamespace(
                    kv_cache_dtype_skip_layers=[],
                    block_size=None,
                ),
                model_config=SimpleNamespace(
                    enable_sleep_mode=False,
                    model="test-model",
                    disable_cascade_attn=False,
                    tokenizer=None,
                    max_model_len=32768,
                    multimodal_config=multimodal_config,
                    hf_config=(
                        SimpleNamespace(
                            model_type="qwen3_vl",
                            architectures=["Qwen3VLForConditionalGeneration"],
                        )
                        if multimodal_config is not None
                        else SimpleNamespace(model_type="qwen3")
                    ),
                    is_hybrid=False,
                    quantization=quantization,
                    # AWQ checkpoints carry a quantization config; GGUF has none.
                    is_quantized=quantization == "auto_awq",
                ),
                scheduler_config=SimpleNamespace(
                    async_scheduling=False,
                    enable_chunked_prefill=True,
                    max_num_batched_tokens=2048,
                    max_num_scheduled_tokens=None,
                ),
                speculative_config=None,
                lora_config=None,
            )

            if rejects_pp:
                with pytest.raises(
                    NotImplementedError, match=r"AWQ or GGUF.*pipeline_parallel_size=1"
                ):
                    MetalPlatform.check_and_update_config(vllm_config)
                return

            MetalPlatform.check_and_update_config(vllm_config)

            assert vllm_config.parallel_config.distributed_executor_backend == "mp"
            assert (
                vllm_config.parallel_config.worker_cls
                == "vllm_metal.v1.worker.MetalWorker"
            )
        finally:
            reset_config()

    def test_check_and_update_config_fails_if_bytelevel_retry_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _raise_import_error() -> None:
            raise ImportError("tokenizer registry unavailable")

        monkeypatch.setattr(
            compat,
            "ensure_vllm_bytelevel_tokenizer_patch",
            _raise_import_error,
        )

        with pytest.raises(ImportError, match="tokenizer registry unavailable"):
            MetalPlatform.check_and_update_config(self._platform_config())

    def test_check_and_update_config_rejects_pipeline_ring_port_overflow(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_RING_BASE_PORT", "65535")
        vllm_config = self._platform_config(
            speculative_config=None,
            cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=[]),
            parallel_config=SimpleNamespace(
                worker_cls="auto",
                distributed_executor_backend="auto",
                pipeline_parallel_size=2,
                tensor_parallel_size=1,
                disable_custom_all_reduce=False,
            ),
            model_config=None,
        )
        with pytest.raises(ValueError, match="too high for pipeline_parallel_size"):
            MetalPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        ("modes", "match"),
        [
            ({"spec", "pooling"}, "speculative decoding with pooling"),
            ({"sleep", "mps"}, "sleep mode with the PyTorch MPS"),
            ({"moe_offload", "pp"}, "MoE expert offloading with pipeline"),
            ({"turboquant", "diffusion"}, "TurboQuant with diffusion"),
        ],
        ids=lambda value: "+".join(sorted(value)) if isinstance(value, set) else None,
    )
    def test_check_and_update_config_rejects_feature_on_unlisted_path(
        self, monkeypatch: pytest.MonkeyPatch, modes, match
    ) -> None:
        """One case per feature and path the hook must recognise in a config;
        the table itself is not restated. LoRA, data parallelism, speech-to-text
        and KV offloading need other setup and have their own tests."""
        vllm_config = self._platform_config(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=2 if "pp" in modes else 1
            ),
            model_config=SimpleNamespace(
                enable_sleep_mode="sleep" in modes,
                is_diffusion="diffusion" in modes,
                runner_type="pooling" if "pooling" in modes else "generate",
            ),
            speculative_config=(
                SimpleNamespace(
                    method="ngram", custom_method=None, num_speculative_tokens=3
                )
                if "spec" in modes
                else None
            ),
        )
        if "turboquant" in modes:
            vllm_config.additional_config = {"turboquant": True}
        if "moe_offload" in modes:
            vllm_config.additional_config = {"moe_expert_offload": {"cache_gb": 1}}
        if "mps" in modes:
            monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mps")
        reset_config()
        try:
            with pytest.raises(NotImplementedError, match=match):
                MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

    @pytest.mark.parametrize("revision", [None, "release-tag", "a" * 40])
    def test_check_and_update_config_rejects_pipeline_with_stt(
        self, monkeypatch: pytest.MonkeyPatch, revision: str | None
    ) -> None:
        """PP>1 with an STT model is rejected at config time.

        STT checkpoints use a dedicated runner with no pipeline-split path, so
        reject before any worker spawns rather than fail after startup.
        """
        self._patch_stt_resolution(monkeypatch, is_stt=True, expected_revision=revision)
        vllm_config = self._platform_config(
            cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=[]),
            parallel_config=SimpleNamespace(
                worker_cls="auto",
                distributed_executor_backend="auto",
                pipeline_parallel_size=2,
                tensor_parallel_size=1,
                disable_custom_all_reduce=False,
            ),
            model_config=SimpleNamespace(
                enable_sleep_mode=False,
                model="openai/whisper-tiny",
                revision=revision,
                disable_cascade_attn=False,
                tokenizer=None,
                multimodal_config=None,
                hf_config=SimpleNamespace(model_type="whisper"),
                is_hybrid=False,
            ),
            scheduler_config=SimpleNamespace(
                async_scheduling=False,
                enable_chunked_prefill=False,
            ),
            speculative_config=None,
            lora_config=None,
        )
        with pytest.raises(NotImplementedError, match="speech-to-text"):
            MetalPlatform.check_and_update_config(vllm_config)

    def test_check_and_update_config_rejects_uni_executor_with_pipeline_parallel(
        self,
    ) -> None:
        """The single-process 'uni' executor cannot host PP's per-stage workers.

        vLLM's UniProcExecutor builds only rank 0, so without this guard the lone
        worker hangs in gloo/ring rendezvous waiting for a stage that never
        spawns. Reject the explicit combination rather than flip it silently.
        """
        vllm_config = self._platform_config(
            speculative_config=None,
            cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=[]),
            parallel_config=SimpleNamespace(
                worker_cls="auto",
                distributed_executor_backend="uni",
                pipeline_parallel_size=2,
                tensor_parallel_size=1,
                disable_custom_all_reduce=False,
            ),
            model_config=None,
        )
        with pytest.raises(NotImplementedError, match="single process"):
            MetalPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize("async_scheduling", [None, True, False])
    def test_pipeline_parallelism_requires_synchronous_scheduling(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        async_scheduling: bool | None,
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_BACKEND", "mlx")

        config = VllmConfig(
            parallel_config=ParallelConfig(
                pipeline_parallel_size=2,
                distributed_executor_backend="mp",
            ),
            scheduler_config=SchedulerConfig(
                max_model_len=2048,
                is_encoder_decoder=False,
                async_scheduling=async_scheduling,
            ),
        )

        assert config.scheduler_config.async_scheduling is False
        assert ("Metal requires synchronous scheduling" in caplog.text) == (
            async_scheduling is not False
        )

    @pytest.mark.parametrize("backend", ["mlx", "mps"])
    @pytest.mark.parametrize(
        "flag", ["enable_trace_replay", "return_sampling_mask", "enable_prompt_embeds"]
    )
    def test_metal_rejects_unsupported_replay(
        self, monkeypatch: pytest.MonkeyPatch, backend: str, flag: str
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_BACKEND", backend)
        config = self._platform_config(model_config=SimpleNamespace(**{flag: True}))

        with pytest.raises(NotImplementedError, match=f"Metal does not support {flag}"):
            MetalPlatform.check_and_update_config(config)

    @pytest.mark.parametrize("backend", ["mlx", "mps"])
    def test_metal_rejects_watermarking(
        self, monkeypatch: pytest.MonkeyPatch, backend: str
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_BACKEND", backend)

        with pytest.raises(
            NotImplementedError, match="watermark_config is not supported on Metal"
        ):
            VllmConfig(watermark_config=WatermarkConfig(key=0))

    def test_mlx_rejects_masked_token_ids(self, monkeypatch) -> None:
        monkeypatch.setenv("VLLM_METAL_BACKEND", "mlx")
        config = self._platform_config(
            model_config=SimpleNamespace(masked_token_ids=[0])
        )
        with pytest.raises(NotImplementedError, match="masked_token_ids"):
            MetalPlatform.check_and_update_config(config)

    @pytest.mark.parametrize("quantization", ["fp8", "fp8_per_tensor", "mxfp4"])
    def test_mlx_rejects_online_quantization(self, monkeypatch, quantization):
        """Online quantization of an unquantized checkpoint is never applied."""
        monkeypatch.setenv("VLLM_METAL_BACKEND", "mlx")
        config = self._platform_config(
            model_config=SimpleNamespace(quantization=quantization, is_quantized=False)
        )
        with pytest.raises(NotImplementedError, match="online quantization"):
            MetalPlatform.check_and_update_config(config)

    @pytest.mark.parametrize("depth", [3, 4])
    def test_mlx_rejects_excess_async_scheduling_depth(self, monkeypatch, depth):
        monkeypatch.setenv("VLLM_METAL_BACKEND", "mlx")
        config = self._platform_config()
        config.scheduler_config.async_scheduling_depth = depth
        config.scheduler_config.async_scheduling = True
        with pytest.raises(NotImplementedError, match="async_scheduling_depth"):
            MetalPlatform.check_and_update_config(config)

    def test_mlx_ignores_async_scheduling_depth_without_async(self, monkeypatch):
        monkeypatch.setenv("VLLM_METAL_BACKEND", "mlx")
        config = self._platform_config()
        config.scheduler_config.async_scheduling_depth = 3
        config.scheduler_config.async_scheduling = False

        MetalPlatform.check_and_update_config(config)

        assert config.scheduler_config.async_scheduling_depth == 3

    @pytest.mark.parametrize("backend", ["mlx", "mps"])
    def test_metal_rejects_prefill_context_parallelism(
        self, monkeypatch: pytest.MonkeyPatch, backend: str
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_BACKEND", backend)

        with pytest.raises(
            NotImplementedError,
            match=r"prefill_context_parallel_size > 1.*not supported on Metal",
        ):
            VllmConfig(
                parallel_config=ParallelConfig(
                    prefill_context_parallel_size=2,
                    distributed_executor_backend="mp",
                )
            )

    def test_check_and_update_config_rejects_routed_experts(self) -> None:
        """vLLM leaves AuxOutput validation to out-of-tree platforms."""
        vllm_config = self._platform_config()
        vllm_config.aux_output_config = AuxOutputConfig(
            enable_return_routed_experts=True
        )

        with pytest.raises(
            NotImplementedError,
            match=re.escape(
                "--enable-return-routed-experts is not supported on Metal: "
                "MetalModelRunner does not return routed experts."
            ),
        ):
            MetalPlatform.check_and_update_config(vllm_config)

    def test_check_and_update_config_rejects_tensor_parallel(self) -> None:
        """Tensor parallelism is unsupported on Metal yet; reject it at config time."""
        vllm_config = self._platform_config(
            speculative_config=None,
            cache_config=SimpleNamespace(kv_cache_dtype_skip_layers=[]),
            parallel_config=SimpleNamespace(
                worker_cls="auto",
                distributed_executor_backend="uni",
                pipeline_parallel_size=1,
                tensor_parallel_size=2,
                disable_custom_all_reduce=False,
            ),
            model_config=None,
        )
        with pytest.raises(NotImplementedError, match="tensor parallelism"):
            MetalPlatform.check_and_update_config(vllm_config)

    def _dp_parallel_config(
        self, overrides: dict[str, object] | None = None
    ) -> ParallelConfig:
        """A valid dense data-parallel-over-Ray parallel_config, with overrides.

        Defaults to the one supported shape (dense + ray backend + local==1 +
        internal LB); reject tests override the field they exercise. Executor
        backend defaults to ``mp`` so the executor branch falls through without
        importing Ray; the ALLOW test overrides it to ``ray``.
        """
        base: dict[str, object] = {
            "worker_cls": "auto",
            "distributed_executor_backend": "mp",
            "pipeline_parallel_size": 1,
            "tensor_parallel_size": 1,
            "disable_custom_all_reduce": False,
            "data_parallel_size": 2,
            "data_parallel_backend": "ray",
            "data_parallel_size_local": 1,
            "data_parallel_external_lb": False,
            "data_parallel_hybrid_lb": False,
        }
        if overrides is not None:
            base.update(overrides)
        parallel = ParallelConfig()
        for field, value in base.items():
            setattr(parallel, field, value)
        return parallel

    def _dp_vllm_config(
        self,
        parallel: dict[str, object] | None = None,
        parallel_config: object = None,
        model: dict | None = None,
        speculative_config: object = None,
        lora_config: object = None,
    ) -> VllmConfig:
        """A complete vllm_config for a dense-DP run, with field overrides.

        Reject tests override only the field under test on top of the full scaffold
        so a guard fires for the right reason (not a missing attribute). Pass
        ``parallel_config`` to inject a prebuilt (e.g. real ``ParallelConfig``)
        object instead of the SimpleNamespace stand-in.
        """
        model_fields: dict[str, object] = {
            "model": "test-model",
            "quantization": None,
            "is_moe": False,
            "multimodal_config": None,
            "disable_cascade_attn": False,
            "tokenizer": None,
            "max_model_len": 32768,
            "hf_config": SimpleNamespace(
                model_type="qwen3", architectures=["Qwen3ForCausalLM"]
            ),
            "is_hybrid": False,
            "dtype": torch.float16,
            "enable_sleep_mode": False,
        }
        model_fields.update(model or {})
        return self._platform_config(
            parallel_config=(
                parallel_config
                if parallel_config is not None
                else self._dp_parallel_config(parallel)
            ),
            cache_config=SimpleNamespace(
                kv_cache_dtype_skip_layers=[],
                block_size=None,
            ),
            model_config=SimpleNamespace(**model_fields),
            scheduler_config=SimpleNamespace(
                long_prefill_token_threshold=0,
                async_scheduling=False,
                enable_chunked_prefill=True,
                max_num_batched_tokens=2048,
                max_num_scheduled_tokens=None,
            ),
            speculative_config=speculative_config,
            lora_config=lora_config,
        )

    def _stub_ray(self, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
        """Stub ray.init / is_initialized and reset the DP-hook flag so a unit test
        exercising the DP admission never contacts a real cluster. Returns the list
        that captures ray.init kwargs."""
        ray = pytest.importorskip("ray")
        monkeypatch.setattr(MetalPlatform, "_dp_ray_hook_registered", False)
        init_calls: list[dict] = []
        monkeypatch.setattr(ray, "is_initialized", lambda: False)
        monkeypatch.setattr(ray, "init", lambda **kwargs: init_calls.append(kwargs))
        return init_calls

    def test_check_and_update_config_allows_dense_data_parallel_ray(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dense DP over the Ray backend (one replica/node, internal LB) is allowed.

        Also pins the job-level hook registration: DP registers the
        worker_process_setup_hook via ray.init (Ray does not honor it from the
        per-actor runtime_env the DP engine manager uses), and the registered hook
        string resolves to a real callable. ray.init is stubbed (no real cluster).
        """
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        init_calls = self._stub_ray(monkeypatch)
        reset_config()
        try:
            vllm_config = self._dp_vllm_config(
                parallel={
                    "distributed_executor_backend": "ray",
                    "ray_runtime_env": None,
                }
            )
            MetalPlatform.check_and_update_config(vllm_config)
            assert vllm_config.parallel_config.distributed_executor_backend == "ray"
            assert init_calls, "DP must register the worker hook via ray.init"
            # Pin the full cluster-connect contract: the documented RAY_ADDRESS=auto
            # launch only works if we connect to the existing cluster, not a private
            # local Ray, so address must be "auto".
            assert init_calls[0]["address"] == "auto"
            hook = init_calls[0]["runtime_env"]["worker_process_setup_hook"]
            assert hook == MetalPlatform._RAY_WORKER_SETUP_HOOK
            # The registered hook string must resolve to a real callable so a
            # rename of compat._patch_ray_distributed breaks this unit test, not
            # only a live cluster run.
            module_path, _, attr = hook.rpartition(".")
            resolved = getattr(importlib.import_module(module_path), attr)
            assert callable(resolved)
        finally:
            reset_config()

    def test_check_and_update_config_allows_dp_for_text_only_backbone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A model whose multimodal_config is cleared by normalize (served on the
        text-only backbone) is NOT rejected under DP — the DP multimodal guard runs
        AFTER normalize_model_config, not before."""
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        self._stub_ray(monkeypatch)
        # normalize clears multimodal_config (text-only backbone).
        monkeypatch.setattr(
            "vllm_metal.v1.model_adapter.DefaultModelAdapter.normalize_model_config",
            lambda _self, mc, **_kwargs: setattr(mc, "multimodal_config", None),
        )
        reset_config()
        try:
            vllm_config = self._dp_vllm_config(
                parallel={
                    "distributed_executor_backend": "ray",
                    "ray_runtime_env": None,
                },
                model={"multimodal_config": SimpleNamespace()},
            )
            # Does not raise: multimodal_config is None after normalize.
            MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

    def test_check_and_update_config_rejects_dp_moe(self) -> None:
        """MoE data parallelism (expert-parallel all-to-all) is unsupported."""
        with pytest.raises(NotImplementedError, match="dense models only"):
            MetalPlatform.check_and_update_config(
                self._dp_vllm_config(model={"is_moe": True})
            )

    def test_check_and_update_config_rejects_dp_mp_backend(self) -> None:
        """DP across Macs requires the Ray DP backend; mp cannot span nodes."""
        with pytest.raises(NotImplementedError, match="Ray DP backend"):
            MetalPlatform.check_and_update_config(
                self._dp_vllm_config(parallel={"data_parallel_backend": "mp"})
            )

    def test_check_and_update_config_rejects_dp_size_local(self) -> None:
        """One Apple GPU per node: exactly one DP replica per node (reject > 1)."""
        with pytest.raises(
            NotImplementedError, match="exactly one data-parallel replica"
        ):
            MetalPlatform.check_and_update_config(
                self._dp_vllm_config(parallel={"data_parallel_size_local": 2})
            )

    def test_check_and_update_config_rejects_dp_size_local_external_sentinel(
        self,
    ) -> None:
        """data_parallel_size_local==0 is upstream's externally-specified-DP
        sentinel (headless / front-end-only). Metal never validated that topology,
        so the guard must reject 0 too, not only > 1."""
        with pytest.raises(
            NotImplementedError, match="exactly one data-parallel replica"
        ):
            MetalPlatform.check_and_update_config(
                self._dp_vllm_config(parallel={"data_parallel_size_local": 0})
            )

    def test_check_and_update_config_rejects_dp_external_lb(self) -> None:
        """Only the default internal LB is supported under DP."""
        with pytest.raises(NotImplementedError, match="internal load balancer"):
            MetalPlatform.check_and_update_config(
                self._dp_vllm_config(parallel={"data_parallel_external_lb": True})
            )

    def test_check_and_update_config_rejects_dp_hybrid_lb(self) -> None:
        """The hybrid load balancer is also rejected under DP."""
        with pytest.raises(NotImplementedError, match="internal load balancer"):
            MetalPlatform.check_and_update_config(
                self._dp_vllm_config(parallel={"data_parallel_hybrid_lb": True})
            )

    def test_check_and_update_config_rejects_dp_lora(self) -> None:
        """DP with LoRA is unvalidated; reject at config time."""
        with pytest.raises(NotImplementedError, match="LoRA.*data parallelism"):
            MetalPlatform.check_and_update_config(
                self._dp_vllm_config(lora_config=SimpleNamespace(max_loras=1))
            )

    def test_check_and_update_config_rejects_heterogeneous_kv_cache_dtypes(
        self,
    ) -> None:
        """Skip-layer KV dtypes are unsupported; reject at config time.

        Upstream would otherwise resize the block pool behind Metal's own
        TurboQuant sizing, from inside a spawned worker.
        """
        vllm_config = self._dp_vllm_config()
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.cache_config.kv_cache_dtype_skip_layers = ["0", "31"]

        with pytest.raises(NotImplementedError, match="heterogeneous KV cache dtypes"):
            MetalPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        "cache_dtype", ["fp8", "fp8_e4m3", "fp8_e5m2", "int8_per_token_head", "nvfp4"]
    )
    def test_check_and_update_config_rejects_resolved_quantized_kv_cache_dtype(
        self, cache_dtype: str
    ) -> None:
        """Quantized KV dtypes are rejected rather than silently ignored.

        vLLM logs the quantized dtype as in use, but Metal stores the paged KV
        cache in the model dtype, so the memory saving would never happen.
        """
        vllm_config = self._dp_vllm_config()
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.cache_config.cache_dtype = cache_dtype

        with pytest.raises(NotImplementedError) as exc_info:
            MetalPlatform.check_and_update_config(vllm_config)
        message = str(exc_info.value)
        assert f"--kv-cache-dtype {cache_dtype}" in message
        assert "--kv-cache-dtype float16" in message
        assert "--kv-cache-dtype auto" not in message

    @pytest.mark.parametrize(
        ("model_dtype", "cache_dtype"),
        [(torch.float16, "bfloat16"), (torch.bfloat16, "float16")],
        ids=["fp16-model-bf16-cache", "bf16-model-fp16-cache"],
    )
    def test_check_and_update_config_rejects_dense_kv_cache_dtype_mismatch(
        self, model_dtype: torch.dtype, cache_dtype: str
    ) -> None:
        vllm_config = self._dp_vllm_config(model={"dtype": model_dtype})
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.cache_config.cache_dtype = cache_dtype

        with pytest.raises(NotImplementedError, match="stored in the model dtype"):
            MetalPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        ("model_dtype", "cache_dtype"),
        [(torch.float16, "float16"), (torch.bfloat16, "bfloat16")],
        ids=["fp16", "bf16"],
    )
    def test_check_and_update_config_accepts_matching_dense_kv_cache_dtype(
        self, model_dtype: torch.dtype, cache_dtype: str
    ) -> None:
        vllm_config = self._dp_vllm_config(model={"dtype": model_dtype})
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.cache_config.cache_dtype = cache_dtype

        MetalPlatform.check_and_update_config(vllm_config)

    @pytest.mark.parametrize(
        "config_cls",
        [_PluginSpeculatorConfig, _PluginNgramSpeculatorConfig],
        ids=["own-speculator", "on-ngram"],
    )
    def test_check_and_update_config_rejects_custom_speculative_methods(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, config_cls
    ) -> None:
        # Registered for this test only, the way upstream's own tests do it.
        monkeypatch.setattr(speculator_config, "_CUSTOM_CONFIGS", {})
        speculator_config.register_speculative_method("metal_test_plugin", config_cls)
        (tmp_path / "config.json").write_text(json.dumps(TINY_QWEN3_CONFIG))
        engine_args = EngineArgs(
            model=str(tmp_path),
            max_model_len=128,
            skip_tokenizer_init=True,
            speculative_config={
                "method": "metal_test_plugin",
                "num_speculative_tokens": 3,
            },
        )

        reset_config()
        try:
            with pytest.raises(
                NotImplementedError,
                match=re.escape(
                    "vllm-metal does not support custom speculative method "
                    "'metal_test_plugin': the MLX backend runs only its own "
                    "drafters, never a plugin's speculator. Use a built-in method "
                    "such as ngram or draft_model."
                ),
            ):
                engine_args.create_engine_config()
        finally:
            reset_config()

    def test_check_and_update_config_does_not_refuse_custom_speculative_methods_on_mps(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("vllm_metal.envs.VLLM_METAL_BACKEND", "mps")
        vllm_config = self._platform_config(
            speculative_config=SimpleNamespace(
                method="eagle3", custom_method="my_plugin"
            )
        )

        MetalPlatform.check_and_update_config(vllm_config)

    def test_check_and_update_config_rejects_clipped_spec_decode_padding(
        self,
    ) -> None:
        """A long-prefill threshold below the speculative width is unsupported.

        The scheduler clips a padded decode request to the threshold while still
        attaching the full placeholder draft list, so the handoff's token
        accounting no longer balances.
        """
        vllm_config = self._dp_vllm_config(
            speculative_config=SimpleNamespace(
                method="ngram",
                custom_method=None,
                num_speculative_tokens=5,
            )
        )
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.scheduler_config.long_prefill_token_threshold = 3

        with pytest.raises(NotImplementedError, match="long-prefill-token-threshold"):
            MetalPlatform.check_and_update_config(vllm_config)

    def test_check_and_update_config_rejects_dp_multimodal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A genuine multimodal model (multimodal_config survives normalize) is
        rejected under DP — the tensor-IPC path is DP=1 only."""
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        init_calls = self._stub_ray(monkeypatch)
        # normalize leaves multimodal_config in place (genuine multimodal model).
        monkeypatch.setattr(
            "vllm_metal.v1.model_adapter.DefaultModelAdapter.normalize_model_config",
            lambda _self, _mc, **_kwargs: None,
        )
        reset_config()
        try:
            vllm_config = self._dp_vllm_config(
                parallel={
                    "distributed_executor_backend": "ray",
                    "ray_runtime_env": None,
                },
                model={"multimodal_config": MultiModalConfig()},
            )
            with pytest.raises(NotImplementedError, match="multimodal models"):
                MetalPlatform.check_and_update_config(vllm_config)
            # Fail fast before any ray.init side effect.
            assert init_calls == []
        finally:
            reset_config()

    def test_check_and_update_config_rejects_dp_stt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """STT models use a dedicated runner with no DP path; reject DP."""
        self._patch_stt_resolution(monkeypatch, is_stt=True)
        init_calls = self._stub_ray(monkeypatch)
        reset_config()
        try:
            vllm_config = self._dp_vllm_config(
                parallel={
                    "distributed_executor_backend": "ray",
                    "ray_runtime_env": None,
                }
            )
            with pytest.raises(NotImplementedError, match="speech-to-text"):
                MetalPlatform.check_and_update_config(vllm_config)
            # Fail fast before any ray.init side effect.
            assert init_calls == []
        finally:
            reset_config()

    def test_feature_is_refused_on_any_path_its_row_omits(self) -> None:
        """A feature runs outside the generate runner only on the paths it lists."""
        refuse_unserved({Mode.LORA, Mode.POOLING})
        with pytest.raises(NotImplementedError, match="LoRA with pipeline parallelism"):
            refuse_unserved({Mode.LORA, Mode.POOLING, Mode.PIPELINE_PARALLEL})

    def test_register_dp_hook_is_idempotent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With our hook already registered and the Ray session still live,
        re-registering is a no-op."""
        ray = pytest.importorskip("ray")
        monkeypatch.setattr(MetalPlatform, "_dp_ray_hook_registered", True)
        monkeypatch.setattr(ray, "is_initialized", lambda: True)
        init_calls: list[dict] = []
        monkeypatch.setattr(ray, "init", lambda **kwargs: init_calls.append(kwargs))
        MetalPlatform._register_dp_ray_worker_setup_hook()
        assert init_calls == []

    def test_register_dp_hook_reregisters_after_ray_shutdown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A registered flag left True after ray.shutdown() is stale: if our Ray
        session is gone, re-init with the hook so a second in-process DP engine still
        gets the Metal worker patch — otherwise the DP manager rebuilds Ray with a
        hook-less ray.init and the workers KeyError on the mlx resource."""
        ray = pytest.importorskip("ray")
        monkeypatch.setattr(MetalPlatform, "_dp_ray_hook_registered", True)
        monkeypatch.setattr(ray, "is_initialized", lambda: False)
        init_calls: list[dict] = []
        monkeypatch.setattr(ray, "init", lambda **kwargs: init_calls.append(kwargs))
        MetalPlatform._register_dp_ray_worker_setup_hook()
        assert init_calls, "stale flag + shut-down Ray must trigger a re-init"
        assert (
            init_calls[0]["runtime_env"]["worker_process_setup_hook"]
            == MetalPlatform._RAY_WORKER_SETUP_HOOK
        )
        assert MetalPlatform._dp_ray_hook_registered is True

    def test_register_dp_hook_rejects_foreign_ray_init(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If Ray was already initialized by something else (no setup hook), the
        DP workers would miss the patch — fail loud instead of silently proceeding."""
        ray = pytest.importorskip("ray")
        monkeypatch.setattr(MetalPlatform, "_dp_ray_hook_registered", False)
        monkeypatch.setattr(ray, "is_initialized", lambda: True)
        monkeypatch.setattr(ray, "init", lambda **kwargs: None)
        with pytest.raises(RuntimeError, match="already initialized"):
            MetalPlatform._register_dp_ray_worker_setup_hook()

    def test_register_dp_hook_rejects_foreign_worker_hook(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A foreign worker_process_setup_hook in ray_runtime_env is rejected
        (chaining unsupported), matching the single-stage Ray path — the DP job-level
        registration must not silently replace a user-set hook."""
        ray = pytest.importorskip("ray")
        monkeypatch.setattr(MetalPlatform, "_dp_ray_hook_registered", False)
        monkeypatch.setattr(ray, "is_initialized", lambda: False)
        init_calls: list[dict] = []
        monkeypatch.setattr(ray, "init", lambda **kwargs: init_calls.append(kwargs))
        with pytest.raises(ValueError, match="chaining is not supported"):
            MetalPlatform._register_dp_ray_worker_setup_hook(
                {"worker_process_setup_hook": "some.other.hook"}
            )
        # Rejected before any ray.init side effect.
        assert init_calls == []

    def test_dp_hook_registration_preserves_user_ray_runtime_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A user-provided ray_runtime_env (env_vars / working_dir / py_modules the
        remote Macs need) is merged with the worker hook, not replaced by a
        hook-only env: the DP manager reuses this job session without re-applying
        ray_runtime_env, so dropping the user's keys would start remote actors
        without the requested environment."""
        pytest.importorskip("ray")
        from ray.runtime_env import RuntimeEnv

        self._patch_stt_resolution(monkeypatch, is_stt=False)
        init_calls = self._stub_ray(monkeypatch)
        reset_config()
        try:
            vllm_config = self._dp_vllm_config(
                parallel={
                    "distributed_executor_backend": "ray",
                    "ray_runtime_env": RuntimeEnv(env_vars={"VLLM_METAL_DP": "1"}),
                }
            )
            MetalPlatform.check_and_update_config(vllm_config)
            assert init_calls, "DP must register the worker hook via ray.init"
            runtime_env = init_calls[0]["runtime_env"]
            # Both the user's env and our worker hook reach the Ray job.
            assert runtime_env["env_vars"] == {"VLLM_METAL_DP": "1"}
            assert (
                runtime_env["worker_process_setup_hook"]
                == MetalPlatform._RAY_WORKER_SETUP_HOOK
            )
        finally:
            reset_config()

    def test_check_and_update_config_dp_binds_real_parallel_config_fields(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The DP admission reads real ``vllm.config.ParallelConfig`` fields, not
        only SimpleNamespace stand-ins: a real DP-over-Ray config in the supported
        shape is admitted (and registers the job-level hook), while a real config
        with the external LB flag is rejected. Pins the field-name contract so an
        upstream rename of the ``data_parallel_*`` fields fails this unit test, not
        only a live cluster run."""
        pytest.importorskip("ray")
        # Reject path: a real config with external LB must fail fast at the guard.
        reject_pc = ParallelConfig(
            data_parallel_size=2,
            data_parallel_backend="ray",
            data_parallel_size_local=1,
            data_parallel_external_lb=True,
        )
        with pytest.raises(NotImplementedError, match="internal load balancer"):
            MetalPlatform.check_and_update_config(
                self._dp_vllm_config(parallel_config=reject_pc)
            )

        # Admit path: the supported shape on a real config is accepted and
        # registers the job-level Ray worker hook.
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        init_calls = self._stub_ray(monkeypatch)
        admit_pc = ParallelConfig(
            data_parallel_size=2,
            data_parallel_backend="ray",
            data_parallel_size_local=1,
        )
        reset_config()
        try:
            MetalPlatform.check_and_update_config(
                self._dp_vllm_config(parallel_config=admit_pc)
            )
            assert init_calls, "DP must register the worker hook via ray.init"
        finally:
            reset_config()

    def test_get_attn_backend_cls_returns_cpu_backend(self) -> None:
        """Metal platform should return a concrete backend path."""
        cfg = AttentionSelectorConfig(
            head_size=128,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            block_size=16,
        )
        backend = MetalPlatform.get_attn_backend_cls(AttentionBackendEnum.CPU_ATTN, cfg)
        assert backend == AttentionBackendEnum.CPU_ATTN.get_path()

    def test_get_attn_backend_cls_accepts_mla(self) -> None:
        """MLA is handled by the vllm-metal model runner; CPU_ATTN is returned."""
        cfg = AttentionSelectorConfig(
            head_size=128,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            block_size=16,
            use_mla=True,
        )
        backend = MetalPlatform.get_attn_backend_cls(AttentionBackendEnum.CPU_ATTN, cfg)
        assert backend == AttentionBackendEnum.CPU_ATTN.get_path()

    def test_get_attn_backend_cls_rejects_sparse(self) -> None:
        """Sparse attention is not supported on Metal/MLX."""
        cfg = AttentionSelectorConfig(
            head_size=128,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            block_size=16,
            use_sparse=True,
        )
        with pytest.raises(
            NotImplementedError, match="Sparse Attention is not supported"
        ):
            MetalPlatform.get_attn_backend_cls(AttentionBackendEnum.CPU_ATTN, cfg)

    def test_memory_info(self) -> None:
        """Test memory information."""
        total = MetalPlatform.get_device_total_memory()
        available = MetalPlatform.get_device_available_memory()

        assert total > 0
        assert available > 0
        assert available <= total

    @pytest.mark.skipif(
        platform.machine() != "arm64" or platform.system() != "Darwin",
        reason="Only runs on Apple Silicon",
    )
    def test_is_available(self) -> None:
        """Test platform availability on Apple Silicon."""
        assert MetalPlatform.is_available() is True

    def test_is_available_does_not_mutate_default_device(self) -> None:
        """Availability check should not change the MLX default device."""
        mx = pytest.importorskip("mlx.core")

        before = mx.default_device()
        MetalPlatform.is_available()
        after = mx.default_device()

        assert before == after

    def test_is_available_propagates_unexpected_mlx_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unexpected MLX errors should surface instead of looking unavailable."""
        monkeypatch.setattr("vllm_metal.platform.py_platform.machine", lambda: "arm64")
        monkeypatch.setattr("vllm_metal.platform.py_platform.system", lambda: "Darwin")

        mlx_module = ModuleType("mlx")
        mlx_core = ModuleType("mlx.core")

        class _BrokenMetal:
            @staticmethod
            def is_available() -> bool:
                raise ValueError("unexpected mlx regression")

        mlx_core.metal = _BrokenMetal()
        mlx_module.core = mlx_core
        monkeypatch.setitem(sys.modules, "mlx", mlx_module)
        monkeypatch.setitem(sys.modules, "mlx.core", mlx_core)

        with pytest.raises(ValueError, match="unexpected mlx regression"):
            MetalPlatform.is_available()

    def test_torch_device(self) -> None:
        """Test PyTorch device retrieval."""

        device = MetalPlatform.get_torch_device()
        assert device.type in ("mps", "cpu")

    def test_check_and_update_config_keeps_chunked_prefill_for_paged_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Paged path should keep chunked prefill enabled.

        The unified varlen Metal kernel handles mixed prefill + decode,
        so chunked prefill works correctly on the paged path.
        """
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        reset_config()
        try:
            vllm_config = self._platform_config(
                speculative_config=None,
                parallel_config=SimpleNamespace(
                    worker_cls="auto",
                    distributed_executor_backend="auto",
                    pipeline_parallel_size=1,
                    tensor_parallel_size=1,
                    disable_custom_all_reduce=False,
                ),
                cache_config=SimpleNamespace(
                    kv_cache_dtype_skip_layers=[],
                    block_size=None,
                    enable_prefix_caching=False,
                ),
                model_config=SimpleNamespace(
                    enable_sleep_mode=False,
                    model="test-model",
                    disable_cascade_attn=False,
                    tokenizer=None,
                    max_model_len=32768,
                    multimodal_config=None,
                    hf_config=SimpleNamespace(model_type="qwen3"),
                    is_hybrid=False,
                ),
                scheduler_config=SimpleNamespace(
                    async_scheduling=True,
                    enable_chunked_prefill=True,
                    max_num_batched_tokens=2048,
                    max_num_scheduled_tokens=None,
                ),
            )

            MetalPlatform.check_and_update_config(vllm_config)

            assert vllm_config.scheduler_config.enable_chunked_prefill is True
            # max_num_batched_tokens should NOT be bumped (chunked prefill handles it)
            assert vllm_config.scheduler_config.max_num_batched_tokens == 2048
        finally:
            reset_config()

    def _hybrid_vllm_config(
        self,
        cache_config: SimpleNamespace,
        speculative_config: SimpleNamespace | None = None,
        model_type: str = "qwen3_5",
        text_model_type: str | None = None,
    ) -> VllmConfig:
        return self._platform_config(
            speculative_config=speculative_config,
            lora_config=None,
            parallel_config=SimpleNamespace(
                worker_cls="auto",
                distributed_executor_backend="auto",
                pipeline_parallel_size=1,
                tensor_parallel_size=1,
                disable_custom_all_reduce=False,
            ),
            cache_config=cache_config,
            model_config=SimpleNamespace(
                model="test-model",
                disable_cascade_attn=False,
                tokenizer=None,
                max_model_len=32768,
                multimodal_config=None,
                hf_config=SimpleNamespace(model_type=model_type),
                hf_text_config=SimpleNamespace(
                    model_type=text_model_type or model_type
                ),
                is_hybrid=True,
                enable_sleep_mode=False,
            ),
            scheduler_config=SimpleNamespace(
                async_scheduling=True,
                enable_chunked_prefill=True,
                max_num_batched_tokens=2048,
                max_num_scheduled_tokens=None,
                long_prefill_token_threshold=0,
            ),
        )

    def test_check_and_update_config_disables_async_scheduling_for_spec_decode(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Metal speculative decoding requires synchronous scheduling.

        vLLM 0.28.0 auto-enables async scheduling for draft-model SD
        (vllm#48341) before the platform hook runs; Metal proposers hand
        drafts back synchronously via take_draft_token_ids().
        """
        vllm_config = self._platform_config(
            speculative_config=SimpleNamespace(
                method="draft_model",
                custom_method=None,
                num_speculative_tokens=3,
            ),
            scheduler_config=SimpleNamespace(async_scheduling=True),
        )

        MetalPlatform.check_and_update_config(vllm_config)

        assert vllm_config.scheduler_config.async_scheduling is False

    def test_check_and_update_config_rejects_non_ngram_hybrid_speculation(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Hybrid targets reject non-ngram speculators at config time.

        Verify-span staging and acceptance rollback exist only for the ngram
        method on GDN-family targets; any other pairing must fail fast here
        rather than at the first verify forward. Rejecting (not downgrading)
        is safe: no hybrid+speculative configuration ran before.
        """
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        reset_config()
        try:
            vllm_config = self._hybrid_vllm_config(
                SimpleNamespace(
                    block_size=16,
                    kv_cache_dtype_skip_layers=[],
                    enable_prefix_caching=True,
                    mamba_ssm_cache_dtype="float32",
                ),
                speculative_config=SimpleNamespace(
                    method="draft_model",
                    custom_method=None,
                    num_speculative_tokens=2,
                ),
            )
            vllm_config.cache_config.mamba_block_size = 16
            with pytest.raises(
                NotImplementedError,
                match="ngram method on GDN-family targets only",
            ):
                MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

    def test_check_and_update_config_rejects_ngram_for_non_gdn_hybrid(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """ngram on a non-GDN hybrid family is rejected at config time.

        mamba2/KDA/shortconv wrappers flush span-final state in place with no
        rollback, so a partial accept would silently corrupt recurrent state.
        """
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        reset_config()
        try:
            vllm_config = self._hybrid_vllm_config(
                SimpleNamespace(
                    block_size=16,
                    kv_cache_dtype_skip_layers=[],
                    enable_prefix_caching=False,
                    mamba_ssm_cache_dtype="float32",
                ),
                speculative_config=SimpleNamespace(
                    method="ngram",
                    custom_method=None,
                    num_speculative_tokens=3,
                ),
                model_type="nemotron_h",
            )
            with pytest.raises(
                NotImplementedError,
                match="ngram method on GDN-family targets only",
            ):
                MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

    def test_check_and_update_config_accepts_hybrid_ngram_align_prefix_caching(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """ngram on a GDN hybrid keeps align-mode prefix caching enabled.

        Verification stages GDN state per verify span and caps drafts at the
        state-block boundary (gdn_spec), keeping align checkpoints exact.
        """
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        reset_config()
        try:
            vllm_config = self._hybrid_vllm_config(
                SimpleNamespace(
                    block_size=16,
                    kv_cache_dtype_skip_layers=[],
                    enable_prefix_caching=True,
                    mamba_ssm_cache_dtype="float32",
                ),
                speculative_config=SimpleNamespace(
                    method="ngram",
                    custom_method=None,
                    num_speculative_tokens=3,
                ),
            )
            vllm_config.cache_config.mamba_block_size = 16
            MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

        cache_config = vllm_config.cache_config
        assert cache_config.enable_prefix_caching is True
        assert cache_config.enable_prefix_caching is True
        assert cache_config.mamba_block_size == 16

    @pytest.mark.parametrize(("block_size", "mamba_block_size"), [(16, 64), (32, 16)])
    def test_hybrid_prefix_caching_downgrade_rejects_user_mamba_block_size(
        self, monkeypatch: pytest.MonkeyPatch, block_size: int, mamba_block_size: int
    ) -> None:
        """An explicit --mamba-block-size fails fast when APC must be downgraded.

        The remaining APC downgrade is for state families without align-mode
        support (e.g. slot-keyed nemotron_h). vLLM fills an unset
        mamba_block_size with block_size before the hook, so any other value
        is the user's, which needs prefix caching.
        """
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        reset_config()
        try:
            vllm_config = self._hybrid_vllm_config(
                SimpleNamespace(
                    block_size=block_size,
                    kv_cache_dtype_skip_layers=[],
                    enable_prefix_caching=True,
                    mamba_block_size=mamba_block_size,
                    mamba_ssm_cache_dtype="float32",
                ),
                model_type="nemotron_h",
            )
            with pytest.raises(NotImplementedError, match="mamba-block-size"):
                MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

    def test_hybrid_prefix_caching_downgrade_when_mamba_block_size_is_omitted(
        self, tmp_path
    ) -> None:
        """vLLM fills an omitted mamba_block_size before the platform hook, so a
        default Nemotron-H launch downgrades instead of reading it as the user's."""
        (tmp_path / "config.json").write_text(json.dumps(_TINY_NEMOTRON_H_CONFIG))
        reset_config()
        try:
            vllm_config = EngineArgs(
                model=str(tmp_path), max_model_len=4096
            ).create_engine_config()
        finally:
            reset_config()

        cache_config = vllm_config.cache_config
        assert (
            cache_config.enable_prefix_caching,
            cache_config.mamba_block_size,
        ) == (False, 4096)

    def test_handshake_rerun_keeps_the_block_size_the_kv_cache_was_sized_with(
        self, tmp_path
    ) -> None:
        """EngineCoreProc reruns VllmConfig.__post_init__ after the KV cache is sized,
        and the scheduler reads the block size on every step."""
        allocated_block_size = 544  # A hybrid's mamba-aligned attention block size.
        (tmp_path / "config.json").write_text(json.dumps(_TINY_NEMOTRON_H_CONFIG))
        reset_config()
        try:
            vllm_config = EngineArgs(
                model=str(tmp_path), max_model_len=4096
            ).create_engine_config()
            vllm_config.cache_config.block_size = allocated_block_size
            vllm_config.cache_config.num_gpu_blocks = 100

            vllm_config.__post_init__()
        finally:
            reset_config()

        assert vllm_config.cache_config.block_size == allocated_block_size

    def test_handshake_rerun_keeps_an_aligned_mamba_block_size(self, tmp_path) -> None:
        """In align mode vLLM keeps mamba_block_size equal to block_size."""
        allocated_block_size = 544  # A hybrid's mamba-aligned attention block size.
        (tmp_path / "config.json").write_text(json.dumps(_TINY_QWEN3_5_TEXT_CONFIG))
        reset_config()
        try:
            vllm_config = EngineArgs(
                model=str(tmp_path), max_model_len=4096, enable_prefix_caching=True
            ).create_engine_config()
            cache_config = vllm_config.cache_config
            cache_config.block_size = allocated_block_size
            cache_config.mamba_block_size = allocated_block_size
            cache_config.num_gpu_blocks = 100

            vllm_config.__post_init__()
        finally:
            reset_config()

        assert cache_config.enable_prefix_caching is True
        assert (cache_config.block_size, cache_config.mamba_block_size) == (
            allocated_block_size,
            allocated_block_size,
        )

    def test_prefix_caching_off_keeps_a_mamba_block_size_equal_to_vllms_default(
        self, tmp_path
    ) -> None:
        """With prefix caching off, vLLM fills mamba_block_size from max_model_len,
        which can equal its own block size default without coming from it."""
        (tmp_path / "config.json").write_text(json.dumps(_TINY_NEMOTRON_H_CONFIG))
        reset_config()
        try:
            vllm_config = EngineArgs(
                model=str(tmp_path),
                max_model_len=CacheConfig.DEFAULT_BLOCK_SIZE,
                enable_prefix_caching=False,
            ).create_engine_config()
        finally:
            reset_config()

        cache_config = vllm_config.cache_config
        assert (
            cache_config.block_size,
            cache_config.mamba_block_size,
        ) == (16, CacheConfig.DEFAULT_BLOCK_SIZE)

    @pytest.mark.parametrize("model_type", ["nemotron_h", "granitemoehybrid"])
    def test_check_and_update_config_downgrades_prefix_caching_for_slot_keyed_families(
        self, monkeypatch: pytest.MonkeyPatch, model_type: str
    ) -> None:
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        reset_config()
        try:
            vllm_config = self._hybrid_vllm_config(
                SimpleNamespace(
                    block_size=16,
                    kv_cache_dtype_skip_layers=[],
                    enable_prefix_caching=True,
                    mamba_ssm_cache_dtype="float32",
                ),
                model_type=model_type,
            )
            vllm_config.cache_config.mamba_block_size = 16
            MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

        cache_config = vllm_config.cache_config
        assert cache_config.enable_prefix_caching is False
        assert cache_config.enable_prefix_caching is False
        assert cache_config.mamba_block_size == 32768

    def test_hybrid_family_lookup_uses_the_text_model_type(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        reset_config()
        try:
            vllm_config = self._hybrid_vllm_config(
                SimpleNamespace(
                    block_size=16,
                    kv_cache_dtype_skip_layers=[],
                    enable_prefix_caching=True,
                    mamba_ssm_cache_dtype="float32",
                ),
                model_type="falcon_h1",
                text_model_type="nemotron_h",
            )
            vllm_config.cache_config.mamba_block_size = 16
            MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

        assert vllm_config.cache_config.enable_prefix_caching is False
        assert vllm_config.cache_config.enable_prefix_caching is False

    def test_check_and_update_config_rejects_paged_hybrid_without_a_family(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        reset_config()
        try:
            vllm_config = self._hybrid_vllm_config(
                SimpleNamespace(
                    block_size=16,
                    kv_cache_dtype_skip_layers=[],
                    enable_prefix_caching=True,
                    mamba_ssm_cache_dtype="float32",
                ),
                model_type="falcon_h1",
            )
            with pytest.raises(NotImplementedError, match="model_type='falcon_h1'"):
                MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

    def test_check_and_update_config_accepts_hybrid_align_prefix_caching(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Paged hybrid + prefix caching (align mode) passes config checks."""
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        reset_config()
        try:
            vllm_config = self._hybrid_vllm_config(
                SimpleNamespace(
                    block_size=None,
                    kv_cache_dtype_skip_layers=[],
                    enable_prefix_caching=True,
                    mamba_ssm_cache_dtype="float32",
                ),
            )
            MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

        cache_config = vllm_config.cache_config
        assert cache_config.enable_prefix_caching is True
        assert cache_config.enable_prefix_caching is True

    @pytest.mark.parametrize("dtype", ["auto", "float16", "bfloat16", "float32"])
    def test_check_and_update_config_preserves_upstream_state_dtype(
        self, dtype: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cache_config = CacheConfig(
            enable_prefix_caching=False, mamba_ssm_cache_dtype=dtype
        )
        vllm_config = self._hybrid_vllm_config(cache_config)

        self._patch_stt_resolution(monkeypatch, is_stt=False)
        MetalPlatform.check_and_update_config(vllm_config)
        assert cache_config.mamba_ssm_cache_dtype == dtype

    def test_check_and_update_config_applies_stt_scheduler_policy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """STT models should get tokenizer fallback and async scheduling disabled."""
        self._patch_stt_resolution(monkeypatch, is_stt=True)
        vllm_config = self._detection_platform_config()

        MetalPlatform.check_and_update_config(vllm_config)

        assert vllm_config.model_config.tokenizer == "openai/whisper-tiny"
        assert vllm_config.scheduler_config.async_scheduling is False

    @pytest.mark.parametrize("mode", ["auto", "multimodal-native", "text-only"])
    def test_check_and_update_config_keeps_audio_for_stt(
        self, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        """STT models keep their audio in every multimodal mode; the STT
        runner, not a multimodal adapter, consumes it."""
        self._patch_stt_resolution(monkeypatch, is_stt=True)
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", mode)
        multimodal_config = MultiModalConfig(limit_per_prompt={"audio": 1})
        model_config = SimpleNamespace(
            quantization=None,
            enable_sleep_mode=False,
            model="openai/whisper-tiny",
            tokenizer=None,
            max_model_len=128,
            multimodal_config=multimodal_config,
            hf_config=SimpleNamespace(
                model_type="whisper",
                architectures=["WhisperForConditionalGeneration"],
            ),
            is_hybrid=False,
        )
        reset_config()
        try:
            vllm_config = self._platform_config(
                model_config=model_config,
                cache_config=SimpleNamespace(enable_prefix_caching=False),
            )

            MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

        assert model_config.multimodal_config is multimodal_config
        assert multimodal_config.get_limit_per_prompt("audio") == 1

    def test_check_and_update_config_preserves_existing_tokenizer_for_stt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """STT policy should not overwrite an explicitly configured tokenizer."""
        self._patch_stt_resolution(monkeypatch, is_stt=True)
        vllm_config = self._detection_platform_config(tokenizer="custom-tokenizer")

        MetalPlatform.check_and_update_config(vllm_config)

        assert vllm_config.model_config.tokenizer == "custom-tokenizer"
        assert vllm_config.scheduler_config.async_scheduling is False

    @pytest.mark.parametrize(
        ("model", "model_type", "is_stt", "prefix_caching"),
        [
            ("Qwen/Qwen3-ASR-0.6B", "qwen3_asr", True, False),
            ("Qwen/Qwen3-0.6B", "qwen3", False, True),
        ],
        ids=["stt", "text"],
    )
    def test_check_and_update_config_disables_prefix_caching_for_stt(
        self,
        monkeypatch: pytest.MonkeyPatch,
        model: str,
        model_type: str,
        is_stt: bool,
        prefix_caching: bool,
    ) -> None:
        """The one-shot STT runner keeps no KV cache for a prefix-cache hit to
        reuse, and vLLM strips the audio features of any request whose audio
        placeholder the hit covers, so a repeated request would reach the
        runner without its audio."""
        self._patch_stt_resolution(monkeypatch, is_stt=is_stt)
        vllm_config = self._detection_platform_config(
            model=model, model_type=model_type
        )
        assert vllm_config.cache_config.enable_prefix_caching is True

        MetalPlatform.check_and_update_config(vllm_config)

        assert vllm_config.cache_config.enable_prefix_caching is prefix_caching

    @pytest.mark.parametrize(
        ("mode", "quantization", "hf_fields", "should_clear"),
        [
            (None, None, {"model_type": "gemma4"}, True),
            (
                None,
                None,
                {
                    "model_type": "qwen3_5",
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "quantization_config": {"quant_method": "fp8"},
                },
                True,
            ),
            (
                None,
                None,
                {
                    "model_type": "qwen3_vl",
                    "architectures": ["Qwen3VLForConditionalGeneration"],
                },
                False,
            ),
            (
                "multimodal-native",
                None,
                {
                    "model_type": "qwen3_5",
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "quantization_config": {"quant_method": "fp8"},
                },
                False,
            ),
            (
                None,
                "gguf",
                {
                    "model_type": "qwen3_5",
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                },
                True,
            ),
            (
                "multimodal-native",
                "gguf",
                {
                    "model_type": "qwen3_5",
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                },
                False,
            ),
        ],
    )
    def test_check_and_update_config_applies_multimodal_policy(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mode: str | None,
        quantization: str | None,
        hf_fields: dict[str, object],
        should_clear: bool,
    ) -> None:
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        if mode is not None:
            monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", mode)
        reset_config()
        try:
            multimodal_config = MultiModalConfig()
            model_config = SimpleNamespace(
                quantization=quantization,
                enable_sleep_mode=False,
                model="test-model",
                disable_cascade_attn=False,
                tokenizer=None,
                max_model_len=128,
                multimodal_config=multimodal_config,
                hf_config=SimpleNamespace(**hf_fields),
                is_hybrid=False,
            )
            vllm_config = self._platform_config(
                model_config=model_config,
                cache_config=SimpleNamespace(enable_prefix_caching=False),
            )

            MetalPlatform.check_and_update_config(vllm_config)

            expected = None if should_clear else multimodal_config
            assert model_config.multimodal_config is expected
        finally:
            reset_config()

    @pytest.mark.parametrize(
        ("language_model_only", "metal_mode"), [(True, "auto"), (False, "text-only")]
    )
    def test_mps_text_only_preserves_multimodal_config(
        self, tmp_path, monkeypatch, language_model_only, metal_mode
    ) -> None:
        from transformers import Lfm2VlConfig

        Lfm2VlConfig(
            architectures=["Lfm2VlForConditionalGeneration"],
            text_config={"hidden_size": 2048, "full_attn_idxs": [1]},
        ).save_pretrained(tmp_path)
        monkeypatch.setitem(vars(platform_module.envs), "VLLM_METAL_BACKEND", "mps")
        monkeypatch.setattr(vm_config.get_config(), "multimodal_mode", metal_mode)
        config = EngineArgs(
            model=str(tmp_path),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            language_model_only=language_model_only,
            max_model_len=128,
        ).create_engine_config()
        mm_config = config.model_config.get_multimodal_config()
        assert mm_config.get_limit_per_prompt("image") == 0

    @pytest.mark.parametrize(
        "exported",
        [
            {},
            {"PYTORCH_MPS_LOW_WATERMARK_RATIO": "1.2"},
            {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0"},
        ],
        ids=["unset", "low-exported", "high-exported"],
    )
    @pytest.mark.parametrize("budget", [0.5, None], ids=["budget-set", "budget-unset"])
    def test_mps_worker_reclaims_cached_heaps_at_its_own_budget(
        self, tmp_path, monkeypatch, exported, budget
    ) -> None:
        from transformers import Qwen3Config

        from vllm_metal.pytorch_backend import worker as worker_module

        Qwen3Config(
            architectures=["Qwen3ForCausalLM"], hidden_size=64, head_dim=64
        ).save_pretrained(tmp_path)
        environ = {k: v for k, v in os.environ.items() if "WATERMARK" not in k}
        monkeypatch.setattr(os, "environ", environ | exported)
        monkeypatch.setitem(vars(platform_module.envs), "VLLM_METAL_BACKEND", "mps")
        config = EngineArgs(
            model=str(tmp_path),
            dtype="bfloat16",
            skip_tokenizer_init=True,
            max_model_len=128,
            gpu_memory_utilization=budget,
        ).create_engine_config()
        resolved = str(config.cache_config.resolved_gpu_memory_utilization)

        def watermarks():
            return {k: v for k, v in os.environ.items() if "WATERMARK" in k}

        # Workers inherit the frontend's environment, so a budget exported here
        # would reach every colocated Omni stage.
        assert watermarks() == exported

        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        monkeypatch.setattr(
            worker_module, "init_worker_distributed_environment", lambda *_: None
        )
        monkeypatch.setattr(worker_module, "set_random_seed", lambda _: None)
        worker_module.MPSWorker.init_device(
            SimpleNamespace(
                vllm_config=config,
                cache_config=config.cache_config,
                model_config=config.model_config,
                is_omni=False,
                rank=0,
                local_rank=0,
                distributed_init_method="unused",
                model_runner_cls=lambda _: None,
            )
        )
        # An exported watermark always wins.
        assert watermarks() == (
            exported or {"PYTORCH_MPS_LOW_WATERMARK_RATIO": resolved}
        )

    def test_kept_multimodal_config_normalizes_pixels_on_the_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """MLX vision towers take the processor's normalized pixels."""
        self._patch_stt_resolution(monkeypatch, is_stt=False)
        multimodal_config = MultiModalConfig(mm_device_do_normalize=True)
        model_config = SimpleNamespace(
            quantization=None,
            enable_sleep_mode=False,
            model="test-model",
            tokenizer=None,
            max_model_len=128,
            multimodal_config=multimodal_config,
            hf_config=SimpleNamespace(
                model_type="qwen3_vl",
                architectures=["Qwen3VLForConditionalGeneration"],
            ),
            is_hybrid=False,
        )
        reset_config()
        try:
            vllm_config = self._platform_config(
                model_config=model_config,
                cache_config=SimpleNamespace(enable_prefix_caching=False),
            )

            MetalPlatform.check_and_update_config(vllm_config)
        finally:
            reset_config()

        assert multimodal_config.merge_mm_processor_kwargs({}) == {}

    def test_synchronize_runs_mlx_barrier(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Platform synchronize should use the pinned MLX barrier."""
        mx = pytest.importorskip("mlx.core")

        called = False

        def fake_sync() -> None:
            nonlocal called
            called = True

        monkeypatch.setattr(mx, "synchronize", fake_sync)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

        MetalPlatform.synchronize()
        assert called is True

    def test_check_and_update_config_installs_mb_default_after_resolution(
        self, monkeypatch
    ) -> None:
        """Threading + ordering pin: the public hook installs the MB default,
        and the allowlist sees the RESOLVED executor backend (the config
        enters with the unset default and resolves to "uni" in the same
        call)."""
        monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
        vm_config.reset_config()
        monkeypatch.setattr(
            platform_module.psutil,
            "virtual_memory",
            lambda: SimpleNamespace(total=128 * (1 << 30), available=100 * (1 << 30)),
        )
        vllm_config = self._platform_config(
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=2048, max_num_seqs=8
            ),
        )

        MetalPlatform.check_and_update_config(vllm_config)

        assert vllm_config.parallel_config.distributed_executor_backend == "uni"
        assert os.environ["MLX_MAX_MB_PER_BUFFER"] == "2000"
        vm_config.reset_config()

    def test_check_and_update_config_skips_mb_default_off_allowlist(
        self, monkeypatch
    ) -> None:
        monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
        vm_config.reset_config()
        monkeypatch.setattr(
            platform_module.psutil,
            "virtual_memory",
            lambda: SimpleNamespace(total=128 * (1 << 30), available=100 * (1 << 30)),
        )
        vllm_config = self._platform_config(
            parallel_config=SimpleNamespace(
                distributed_executor_backend="external_launcher"
            ),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=2048, max_num_seqs=8
            ),
        )

        MetalPlatform.check_and_update_config(vllm_config)

        assert "MLX_MAX_MB_PER_BUFFER" not in os.environ
        vm_config.reset_config()

    def test_check_and_update_config_keeps_manual_mb_export(self, monkeypatch) -> None:
        monkeypatch.setenv("MLX_MAX_MB_PER_BUFFER", "64")
        vm_config.reset_config()
        monkeypatch.setattr(
            platform_module.psutil,
            "virtual_memory",
            lambda: SimpleNamespace(total=128 * (1 << 30), available=100 * (1 << 30)),
        )
        vllm_config = self._platform_config(
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=2048, max_num_seqs=8
            ),
        )

        MetalPlatform.check_and_update_config(vllm_config)

        assert os.environ["MLX_MAX_MB_PER_BUFFER"] == "64"
        vm_config.reset_config()

    def test_check_and_update_config_large_batch_clears_plugin_default(
        self, monkeypatch
    ) -> None:
        """#585 shape: a later engine above the batched-token bound removes
        the plugin's own earlier default instead of inheriting it."""
        monkeypatch.delenv("MLX_MAX_MB_PER_BUFFER", raising=False)
        vm_config.reset_config()
        monkeypatch.setattr(
            platform_module.psutil,
            "virtual_memory",
            lambda: SimpleNamespace(total=128 * (1 << 30), available=100 * (1 << 30)),
        )

        MetalPlatform.check_and_update_config(
            self._platform_config(
                scheduler_config=SimpleNamespace(
                    max_num_batched_tokens=2048, max_num_seqs=8
                ),
            )
        )
        installed = os.environ.get("MLX_MAX_MB_PER_BUFFER")
        MetalPlatform.check_and_update_config(
            self._platform_config(
                scheduler_config=SimpleNamespace(
                    max_num_batched_tokens=8192, max_num_seqs=8
                ),
            )
        )

        assert installed == "2000"
        assert "MLX_MAX_MB_PER_BUFFER" not in os.environ
        vm_config.reset_config()

    def _sidecar_config(
        self,
        monkeypatch,
        *,
        max_num_batched_tokens: int,
        mm_processor_kwargs=None,
        hybrid_prefix_caching: bool = False,
        is_mm_prefix_lm: bool = True,
    ):
        monkeypatch.setattr(
            DefaultModelAdapter,
            "multimodal_backbone_mode",
            lambda self, mc, speculative_config=None: "text_sidecar",
        )
        monkeypatch.setattr(
            DefaultModelAdapter,
            "normalize_model_config",
            lambda self, mc, speculative_config=None: None,
        )
        self._patch_stt_resolution(monkeypatch, False)
        model_config = SimpleNamespace(
            enable_sleep_mode=False,
            model="test-model",
            disable_cascade_attn=False,
            tokenizer=None,
            max_model_len=32768,
            multimodal_config=None,
            hf_config=SimpleNamespace(model_type="qwen3"),
            is_hybrid=False,
            quantization=None,
            is_mm_prefix_lm=is_mm_prefix_lm,
        )
        model_config.hf_config = SimpleNamespace(
            model_type="gemma4",
            text_config=SimpleNamespace(model_type="gemma4_text"),
            vision_config=SimpleNamespace(default_output_length=280),
        )
        model_config.multimodal_config = MultiModalConfig()
        model_config.mm_processor_kwargs = mm_processor_kwargs
        return self._platform_config(
            model_config=model_config,
            cache_config=SimpleNamespace(
                kv_cache_dtype_skip_layers=[],
                enable_prefix_caching=hybrid_prefix_caching,
            ),
            scheduler_config=SimpleNamespace(
                async_scheduling=False,
                long_prefill_token_threshold=0,
                max_num_batched_tokens=max_num_batched_tokens,
            ),
        )

    @pytest.mark.parametrize("prefix_caching", [False, True])
    def test_sidecar_mode_disables_chunked_mm_input(
        self, monkeypatch, prefix_caching
    ) -> None:
        vllm_config = self._sidecar_config(monkeypatch, max_num_batched_tokens=1024)
        vllm_config.cache_config.enable_prefix_caching = prefix_caching
        MetalPlatform.check_and_update_config(vllm_config)
        assert vllm_config.scheduler_config.disable_chunked_mm_input is True

    def test_sidecar_mode_leaves_align_mode_alone(self, monkeypatch) -> None:
        vllm_config = self._sidecar_config(
            monkeypatch, max_num_batched_tokens=1024, hybrid_prefix_caching=True
        )
        from vllm_metal.platform import _apply_vision_sidecar_scheduler_policy

        vllm_config.model_config.is_hybrid = True
        _apply_vision_sidecar_scheduler_policy(vllm_config, vllm_config.model_config)
        assert vllm_config.scheduler_config.disable_chunked_mm_input is False

    def test_sidecar_mode_without_prefix_lm_leaves_the_flag_alone(
        self, monkeypatch
    ) -> None:
        """No bidirectional vision attention -> upstream's gate says don't force
        the flag, but the sidecar still needs a whole image block in one step."""
        vllm_config = self._sidecar_config(
            monkeypatch, max_num_batched_tokens=1024, is_mm_prefix_lm=False
        )
        MetalPlatform.check_and_update_config(vllm_config)
        assert vllm_config.scheduler_config.disable_chunked_mm_input is False

        too_small = self._sidecar_config(
            monkeypatch, max_num_batched_tokens=281, is_mm_prefix_lm=False
        )
        with pytest.raises(RuntimeError, match=">= 282"):
            MetalPlatform.check_and_update_config(too_small)

    @pytest.mark.parametrize(
        "kwargs, needed",
        [
            (None, 282),
            ({"max_soft_tokens": 1120}, 1122),
            ({"images_kwargs": {"max_soft_tokens": 1120}}, 1122),
            ({"max_soft_tokens": 999}, 282),  # invalid value: default geometry
        ],
    )
    def test_sidecar_mode_checks_the_batch_budget(
        self, monkeypatch, kwargs, needed
    ) -> None:
        vllm_config = self._sidecar_config(
            monkeypatch, max_num_batched_tokens=needed - 1, mm_processor_kwargs=kwargs
        )
        with pytest.raises(RuntimeError, match=f">= {needed}"):
            MetalPlatform.check_and_update_config(vllm_config)
        ok = self._sidecar_config(
            monkeypatch, max_num_batched_tokens=needed, mm_processor_kwargs=kwargs
        )
        MetalPlatform.check_and_update_config(ok)

    def test_text_only_mode_does_not_touch_the_scheduler(self, monkeypatch) -> None:
        # 128, not the brief's 64: SchedulerConfig now validates
        # max_num_batched_tokens >= max_num_seqs (default 128). Still well
        # under the sidecar budget floor (282) this mode must not enforce.
        vllm_config = self._sidecar_config(monkeypatch, max_num_batched_tokens=128)
        monkeypatch.setattr(
            DefaultModelAdapter,
            "multimodal_backbone_mode",
            lambda self, mc, speculative_config=None: "text_only",
        )
        MetalPlatform.check_and_update_config(vllm_config)
        assert vllm_config.scheduler_config.disable_chunked_mm_input is False


class TestQwen4HybridHook:
    @pytest.mark.parametrize(("max_model_len", "shown"), [(None, 4096), (20, 20)])
    def test_context_above_the_qwen4_cap_rejects(
        self, tmp_path, max_model_len, shown
    ) -> None:
        (tmp_path / "config.json").write_text(json.dumps(_TINY_QWEN4_MOE_CONFIG))
        engine_args = EngineArgs(
            model=str(tmp_path), skip_tokenizer_init=True, max_model_len=max_model_len
        )
        reset_config()
        try:
            with pytest.raises(NotImplementedError) as excinfo:
                engine_args.create_engine_config()
        finally:
            reset_config()

        assert str(excinfo.value) == (
            f"vllm-metal does not support max_model_len={shown} for the 'qwen4' "
            "hybrid family: it serves at most 19 tokens per request. Pass "
            "--max-model-len 19 or less."
        )

    def test_qwen4_without_indexer_settings_rejects(self, tmp_path) -> None:
        text_config = {
            key: value
            for key, value in _TINY_QWEN4_MOE_CONFIG["text_config"].items()
            if not key.startswith("indexer_")
        }
        config = {**_TINY_QWEN4_MOE_CONFIG, "text_config": text_config}
        (tmp_path / "config.json").write_text(json.dumps(config))
        engine_args = EngineArgs(
            model=str(tmp_path), skip_tokenizer_init=True, max_model_len=19
        )
        reset_config()
        try:
            with pytest.raises(NotImplementedError) as excinfo:
                engine_args.create_engine_config()
        finally:
            reset_config()

        assert str(excinfo.value) == (
            "Qwen4 hybrid requires indexer_budget and indexer_compress_ratio to cap "
            "the context length, got indexer_budget=None."
        )

    def test_qwen4_moe_resolves_to_qwen4_exp_with_float32_state(self, tmp_path) -> None:
        (tmp_path / "config.json").write_text(json.dumps(_TINY_QWEN4_MOE_CONFIG))
        reset_config()
        try:
            vllm_config = EngineArgs(
                model=str(tmp_path), skip_tokenizer_init=True, max_model_len=19
            ).create_engine_config()
        finally:
            reset_config()

        model_config = vllm_config.model_config
        assert model_config.architecture == "Qwen4MoeForConditionalGeneration"
        assert model_config.hf_text_config.model_type == "qwen4_exp_text"
        assert vllm_config.cache_config.mamba_ssm_cache_dtype == "float32"
        assert vllm_config.cache_config.enable_prefix_caching is False


class TestKvBudgetBytes:
    """Tests for paged-attention base KV budget calculation.

    Numbers mirror a real M2 Max with GLM-4.7-Flash-4bit loaded:
      metal_limit = 22.9 GB (max_recommended_working_set_size)
      model_memory = 16.85 GB (mx.get_active_memory() after load)
    """

    _METAL_LIMIT = int(22.9e9)
    _MODEL_MEM = int(16.85e9)
    # Simulated measured overhead (matches what profile_run would return).
    _OVERHEAD = 200 * 1024 * 1024  # 200 MB

    def test_normal_case(self) -> None:
        budget = WorkerCachePlanner.base_kv_budget_bytes(
            self._METAL_LIMIT,
            self._MODEL_MEM,
            fraction=0.9,
            overhead=self._OVERHEAD,
        )

        assert budget == int(self._METAL_LIMIT * 0.9) - self._MODEL_MEM - self._OVERHEAD
        assert budget > 0

    def test_fraction_too_low_yields_negative_budget(self) -> None:
        # fraction=0.3 → usable=6.9 GB < model(16.85 GB) → negative
        budget = WorkerCachePlanner.base_kv_budget_bytes(
            self._METAL_LIMIT,
            self._MODEL_MEM,
            fraction=0.3,
            overhead=self._OVERHEAD,
        )

        assert budget < 0

    def test_boundary_zero(self) -> None:
        # Craft inputs so budget lands exactly at zero.
        limit = self._MODEL_MEM + self._OVERHEAD

        budget = WorkerCachePlanner.base_kv_budget_bytes(
            limit, self._MODEL_MEM, fraction=1.0, overhead=self._OVERHEAD
        )

        assert budget == 0

    def test_custom_overhead(self) -> None:
        budget_zero_overhead = WorkerCachePlanner.base_kv_budget_bytes(
            self._METAL_LIMIT, self._MODEL_MEM, fraction=0.9, overhead=0
        )
        budget_with_overhead = WorkerCachePlanner.base_kv_budget_bytes(
            self._METAL_LIMIT,
            self._MODEL_MEM,
            fraction=0.9,
            overhead=self._OVERHEAD,
        )

        assert budget_zero_overhead - budget_with_overhead == self._OVERHEAD

    def test_large_model_has_positive_budget_at_default_fraction(self) -> None:
        # GLM-4.7-Flash-4bit at fraction=0.9 must yield > 1 GB for KV cache.
        budget = WorkerCachePlanner.base_kv_budget_bytes(
            self._METAL_LIMIT,
            self._MODEL_MEM,
            fraction=0.9,
            overhead=self._OVERHEAD,
        )

        assert budget > 1e9


class TestAutoFitMaxModelLenChain:
    """The -1 sentinel drives the null-block auto-fit contract on Metal shapes.

    Builds the gemma-4-31B mixed-attention KV shape and runs vLLM's
    ``get_kv_cache_configs`` against fixed synthetic memory budgets: the
    fitted length leaves the null block free, a too-small pool fails, and
    the mixed layout keeps its budget shape (issue #505).
    """

    _NUM_LAYERS = 60
    _MAX_BATCH_TOKENS = 2048

    # 16 tokens x (50 x 16 x 256 + 10 x 4 x 512) heads*dims x K/V x bf16 —
    # equals the packed per-block bytes the Metal pool reports.
    _PACKED_BLOCK_BYTES = 14_417_920
    _DERIVED_MAX_LEN = 262_144
    _FULL_CONTEXT_BUDGET_BYTES = int(22.5 * 1024**3)

    def gemma4_config_and_specs(
        self, *, original_max_model_len: int | None
    ) -> tuple[VllmConfig, dict[str, KVCacheSpec]]:
        runner = make_gemma4_mixed_attention_runner(
            num_layers=self._NUM_LAYERS,
            sliding_kv_heads=16,
            full_kv_heads=4,
            max_model_len=self._DERIVED_MAX_LEN,
            original_max_model_len=original_max_model_len,
            max_in_flight_tokens=self._MAX_BATCH_TOKENS,
        )
        return runner.vllm_config, runner.get_kv_cache_layer_configs()

    def test_reduced_length_reserves_the_null_block(self) -> None:
        """The fitted length must never need the whole pool: BlockPool keeps
        block 0 as the null placeholder, so a request at the fitted length
        would otherwise starve in the scheduler forever."""
        num_pool_blocks = 1500
        available = num_pool_blocks * self._PACKED_BLOCK_BYTES
        vllm_config, specs = self.gemma4_config_and_specs(original_max_model_len=-1)

        config = get_kv_cache_configs(
            vllm_config,
            [specs],
            [available],
            get_global_kv_cache_groups(vllm_config, [specs]),
        )[0]

        capacity, _ = get_kv_cache_capacity(vllm_config, config)
        assert vllm_config.model_config.max_model_len < self._DERIVED_MAX_LEN
        assert capacity > vllm_config.model_config.max_model_len

    def test_mixed_layout_keeps_full_context_under_sufficient_budget(self) -> None:
        available = self._FULL_CONTEXT_BUDGET_BYTES
        vllm_config, specs = self.gemma4_config_and_specs(
            original_max_model_len=self._DERIVED_MAX_LEN
        )

        config = get_kv_cache_configs(
            vllm_config,
            [specs],
            [available],
            get_global_kv_cache_groups(vllm_config, [specs]),
        )[0]

        full_groups = [
            group
            for group in config.kv_cache_groups
            if group.manager_cls is FullAttentionManager
        ]
        sliding_groups = [
            group
            for group in config.kv_cache_groups
            if group.manager_cls is SlidingWindowManager
        ]
        assert len(sliding_groups) == 5
        assert len(full_groups) == 1
        assert sum(len(group.layer_names) for group in sliding_groups) == 50
        assert sum(len(group.layer_names) for group in full_groups) == 10
        # One tensor per cache group, all describing the same backing allocation.
        assert len(config.kv_cache_tensors) == 6
        assert len({tensor.size for tensor in config.kv_cache_tensors}) == 1
        capacity, _ = get_kv_cache_capacity(vllm_config, config)
        assert vllm_config.model_config.max_model_len == self._DERIVED_MAX_LEN
        assert capacity >= self._DERIVED_MAX_LEN
        assert config.kv_cache_tensors[0].size <= available

    def test_insufficient_memory_for_one_block_raises(self) -> None:
        available = self._PACKED_BLOCK_BYTES - 1
        vllm_config, specs = self.gemma4_config_and_specs(original_max_model_len=-1)

        groups = get_global_kv_cache_groups(vllm_config, [specs])

        with pytest.raises(ValueError, match="Cannot auto-fit max_model_len"):
            get_kv_cache_configs(vllm_config, [specs], [available], groups)
