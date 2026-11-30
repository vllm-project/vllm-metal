# SPDX-License-Identifier: Apache-2.0
"""Tests for model adapter behavior."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import pytest
from mlx_lm.models import cohere2, gemma3_text
from mlx_lm.models.cache import KVCache, RotatingKVCache
from vllm.config.multimodal import (
    AudioDummyOptions,
    ImageDummyOptions,
    MultiModalConfig,
    VideoDummyOptions,
)

import vllm_metal.envs as envs
import vllm_metal.v1.model_adapter as model_adapter_module
from vllm_metal.config import reset_config
from vllm_metal.multimodal.lfm2_vl import Lfm2VlMultimodalAdapter
from vllm_metal.multimodal.lfm3_audio import Lfm3AudioMultimodalAdapter
from vllm_metal.multimodal.lfm3_vl import Lfm3VlMultimodalAdapter
from vllm_metal.multimodal.paddleocr_vl import PaddleOCRVLMultimodalAdapter
from vllm_metal.multimodal.qwen3_vl import Qwen3VLMultimodalAdapter
from vllm_metal.v1.model_adapter import (
    DefaultModelAdapter,
    IntermediateForwardOutput,
    TargetModelForwardOutput,
)


@pytest.fixture(autouse=True)
def _reset_env(monkeypatch: pytest.MonkeyPatch):
    for var in envs.environment_variables:
        monkeypatch.delenv(var, raising=False)
    reset_config()
    yield
    reset_config()


class TestShouldForceTextBackbone:
    """Tests for should_force_text_backbone()."""

    def test_gemma4_model_type_is_overridden(self) -> None:
        hf_config = SimpleNamespace(model_type="gemma4")
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is True

    @pytest.mark.parametrize(
        ("model_type", "architecture"),
        [
            ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
            ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
        ],
    )
    def test_qwen35_fp8_conditional_generation_uses_auto_override(
        self, model_type: str, architecture: str
    ) -> None:
        hf_config = SimpleNamespace(
            model_type=model_type,
            architectures=[architecture],
            quantization_config={"quant_method": "fp8"},
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is True

    def test_qwen36_fp8_conditional_generation_uses_auto_override(self) -> None:
        hf_config = SimpleNamespace(
            model_type="qwen3_6",
            architectures=["Qwen3_6ForConditionalGeneration"],
            quantization_config={"quant_method": "fp8"},
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is True

    @pytest.mark.parametrize("bits", [4, 8])
    @pytest.mark.parametrize(
        ("model_type", "architecture"),
        [
            ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
            ("qwen3_5_moe", "Qwen3_5MoeForConditionalGeneration"),
        ],
    )
    def test_mlx_quant_conditional_generation_keeps_native_path(
        self, model_type: str, architecture: str, bits: int
    ) -> None:
        # mlx-vlm >=0.6.8 drives these wrappers with correct mRoPE state, so
        # the auto-mode override no longer routes them to the text backbone.
        hf_config = SimpleNamespace(
            model_type=model_type,
            architectures=[architecture],
            quantization={"group_size": 64, "bits": bits, "mode": "affine"},
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is False

    @pytest.mark.parametrize(
        ("model_type", "architecture"),
        [
            ("qwen3_6", "Qwen3_6ForConditionalGeneration"),
            ("qwen3_6_moe", "Qwen3_6MoeForConditionalGeneration"),
        ],
    )
    def test_mlx_quant_wrapper_without_adapter_keeps_text_backbone(
        self, model_type: str, architecture: str
    ) -> None:
        # `build_multimodal_adapter` has no adapter for these, so mlx_lm
        # serves their text.
        hf_config = SimpleNamespace(
            model_type=model_type,
            architectures=[architecture],
            quantization={"group_size": 64, "bits": 4, "mode": "affine"},
        )
        adapter = DefaultModelAdapter()
        assert adapter.should_force_text_backbone(hf_config) is True
        assert adapter.build_multimodal_adapter(object(), hf_config) is None

    def test_d3_decision_checkpoint_keeps_text_backbone(self) -> None:
        # The checkpoint ships a vision tower but the pooling runner scores
        # text only, so the multimodal load path has nothing to serve.
        hf_config = SimpleNamespace(
            model_type="qwen3_5",
            architectures=["D3ForSequenceClassification"],
            vision_config={"depth": 24},
        )
        assert DefaultModelAdapter().should_force_text_backbone(hf_config) is True

    def test_unquantized_muse_glimmer_keeps_text_backbone(self) -> None:
        # No multimodal adapter, so mlx_lm serves the text whatever the
        # quantization.
        hf_config = SimpleNamespace(
            model_type="muse_glimmer",
            architectures=["MuseGlimmerForConditionalGeneration"],
        )
        adapter = DefaultModelAdapter()
        assert adapter.should_force_text_backbone(hf_config) is True
        assert adapter.build_multimodal_adapter(object(), hf_config) is None

    @pytest.mark.parametrize(
        ("text_type", "expected"),
        [
            # mlx_lm loads these text models, and there is no mistral3 adapter.
            ("mistral", True),
            ("ministral3", True),
            # Mistral 4 text is MLA, which mlx_lm's mistral3 wrapper can't load.
            ("mistral4", False),
        ],
    )
    def test_mistral3_uses_text_backbone_for_mlx_lm_text_models(
        self, text_type: str, expected: bool
    ) -> None:
        hf_config = SimpleNamespace(
            model_type="mistral3",
            architectures=["Mistral3ForConditionalGeneration"],
            quantization={"group_size": 64, "bits": 4, "mode": "affine"},
            text_config=SimpleNamespace(model_type=text_type),
        )
        adapter = DefaultModelAdapter()
        assert adapter.should_force_text_backbone(hf_config) is expected
        assert adapter.build_multimodal_adapter(object(), hf_config) is None

    def test_mistral3_without_text_config_keeps_native_path(self) -> None:
        hf_config = SimpleNamespace(
            model_type="mistral3", architectures=["Mistral3ForConditionalGeneration"]
        )
        assert DefaultModelAdapter().should_force_text_backbone(hf_config) is False

    def test_multimodal_native_mode_keeps_mistral3_native(self, monkeypatch) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "multimodal-native")
        reset_config()

        hf_config = SimpleNamespace(
            model_type="mistral3",
            architectures=["Mistral3ForConditionalGeneration"],
            text_config=SimpleNamespace(model_type="mistral"),
        )
        assert DefaultModelAdapter().should_force_text_backbone(hf_config) is False

    @pytest.mark.parametrize(
        ("model_type", "architecture", "vision_config"),
        [
            # The flagship native-multimodal checkpoint family
            # (mlx-community Qwen3-VL MLX conversions carry the same
            # top-level quantization dict) must keep the native path.
            (
                "qwen3_vl",
                "Qwen3VLForConditionalGeneration",
                SimpleNamespace(spatial_merge_size=2),
            ),
            # An arbitrary non-allowlisted multimodal model.
            ("llava", "LlavaForConditionalGeneration", None),
        ],
    )
    def test_mlx_quant_natively_adapted_arch_skips_auto_override(
        self, model_type: str, architecture: str, vision_config: object | None
    ) -> None:
        hf_config = SimpleNamespace(
            model_type=model_type,
            architectures=[architecture],
            quantization={"group_size": 64, "bits": 4, "mode": "affine"},
            vision_config=vision_config,
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is False

    def test_mlx_quant_qwen35_wrapper_keeps_native_path_with_vision_config(
        self,
    ) -> None:
        hf_config = SimpleNamespace(
            model_type="qwen3_5",
            architectures=["Qwen3_5ForConditionalGeneration"],
            quantization={"group_size": 64, "bits": 4, "mode": "affine"},
            vision_config=SimpleNamespace(spatial_merge_size=2),
            text_config=SimpleNamespace(model_type="qwen3_5_text"),
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is False

    def test_multimodal_native_mode_disables_mlx_quant_override(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "multimodal-native")
        reset_config()

        hf_config = SimpleNamespace(
            model_type="qwen3_6",
            architectures=["Qwen3_6MoeForConditionalGeneration"],
            quantization={"group_size": 64, "bits": 4, "mode": "affine"},
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is False

    def test_omitted_quantization_key_skips_auto_override(self) -> None:
        # The common dense-checkpoint case: no `quantization` key at all.
        hf_config = SimpleNamespace(
            model_type="qwen3_6",
            architectures=["Qwen3_6ForConditionalGeneration"],
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is False

    def test_non_dict_quantization_value_skips_auto_override(self) -> None:
        hf_config = SimpleNamespace(
            model_type="qwen3_6",
            architectures=["Qwen3_6ForConditionalGeneration"],
            quantization="int4",
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is False

    def test_quantization_dict_without_bits_skips_auto_override(self) -> None:
        hf_config = SimpleNamespace(
            model_type="qwen3_6",
            architectures=["Qwen3_6ForConditionalGeneration"],
            quantization={"group_size": 64},
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is False

    def test_qwen35_non_fp8_conditional_generation_skips_auto_override(self) -> None:
        hf_config = SimpleNamespace(
            model_type="qwen3_5",
            architectures=["Qwen3_5ForConditionalGeneration"],
            quantization_config={"quant_method": "mxfp4"},
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is False

    def test_non_overridden_model_type_is_not_forced_in_auto_mode(self) -> None:
        hf_config = SimpleNamespace(model_type="qwen3_5", architectures=[])
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is False

    def test_multimodal_native_mode_disables_auto_override(self, monkeypatch) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "multimodal-native")
        reset_config()

        hf_config = SimpleNamespace(
            model_type="qwen3_5",
            architectures=["Qwen3_5ForConditionalGeneration"],
            quantization_config={"quant_method": "fp8"},
        )
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(hf_config)
        assert result is False

    def test_none_hf_config_is_not_forced_in_auto_mode(self) -> None:
        adapter = DefaultModelAdapter()
        result = adapter.should_force_text_backbone(None)
        assert result is False


class TestTargetForward:
    def test_plain_forward_extracts_logits_without_hidden_states(self) -> None:
        class Model:
            def __call__(self, input_ids, *, cache=None):
                del input_ids, cache
                return mx.array([[[1.0, 2.0]]])

        output = DefaultModelAdapter().target_forward(
            Model(),
            mx.array([[1]]),
            cache=[],
            collect_hidden_states=False,
        )

        assert isinstance(output, TargetModelForwardOutput)
        assert output.logits.tolist() == [[[1.0, 2.0]]]
        assert output.hidden_states is None

    def test_collects_hidden_states_and_recomputes_logits(self) -> None:
        class Backbone:
            def __call__(self, input_ids, *, cache=None):
                del input_ids, cache
                return mx.array([[[-2.0, 0.0, 2.0]]])

        class Head:
            def __call__(self, hidden_states):
                return hidden_states * 3.0

        model = SimpleNamespace(
            model=Backbone(),
            lm_head=Head(),
            final_logit_softcapping=2.0,
        )

        output = DefaultModelAdapter().target_forward(
            model,
            mx.array([[1]]),
            cache=[],
            collect_hidden_states=True,
        )

        expected_logits = mx.tanh(mx.array([[[-2.0, 0.0, 2.0]]]) * 3.0 / 2.0) * 2.0
        mx.eval(output.logits, expected_logits)
        assert output.hidden_states.tolist() == [[-2.0, 0.0, 2.0]]
        assert mx.allclose(output.logits, expected_logits).item()

    def test_collects_hidden_states_with_model_owned_compute_logits(self) -> None:
        class Backbone:
            def __call__(self, input_ids, *, cache=None):
                del input_ids, cache
                return mx.array([[[1.0, 2.0]]])

        class Model:
            def __init__(self) -> None:
                self.model = Backbone()
                self.final_logit_softcapping = 2.0

            def compute_logits(self, hidden_states):
                return hidden_states * 3.0

        output = DefaultModelAdapter().target_forward(
            Model(),
            mx.array([[1]]),
            cache=[],
            collect_hidden_states=True,
        )

        assert output.hidden_states.tolist() == [[1.0, 2.0]]
        assert output.logits.tolist() == [[[3.0, 6.0]]]

    def test_collects_hidden_states_with_gemma4_tied_embedding_logits(self) -> None:
        class Embedding:
            def as_linear(self, hidden_states):
                return hidden_states + 5.0

        class Backbone:
            def __init__(self) -> None:
                self.embed_tokens = Embedding()

            def __call__(self, input_ids, *, cache=None):
                del input_ids, cache
                return mx.array([[[1.0, 2.0]]])

        model = SimpleNamespace(model=Backbone(), final_logit_softcapping=2.0)

        output = DefaultModelAdapter().target_forward(
            model,
            mx.array([[1]]),
            cache=[],
            collect_hidden_states=True,
        )

        expected_logits = mx.tanh((mx.array([[[1.0, 2.0]]]) + 5.0) / 2.0) * 2.0
        mx.eval(output.logits, expected_logits)
        assert output.hidden_states.tolist() == [[1.0, 2.0]]
        assert mx.allclose(output.logits, expected_logits).item()

    def test_collects_hidden_states_from_language_model_wrapper(self) -> None:
        class Embedding:
            def as_linear(self, hidden_states):
                return hidden_states + 4.0

        class Backbone:
            def __init__(self) -> None:
                self.embed_tokens = Embedding()

            def __call__(self, input_ids, *, cache=None):
                del input_ids, cache
                return mx.array([[[2.0, 3.0]]])

        language_model = SimpleNamespace(
            model=Backbone(),
            tie_word_embeddings=True,
            final_logit_softcapping=None,
        )
        model = SimpleNamespace(language_model=language_model)

        output = DefaultModelAdapter().target_forward(
            model,
            mx.array([[1]]),
            cache=[],
            collect_hidden_states=True,
        )

        assert output.hidden_states.tolist() == [[2.0, 3.0]]
        assert output.logits.tolist() == [[[6.0, 7.0]]]

    def test_selective_logits_match_the_full_projection_rows(self) -> None:
        # The head must see only the requested rows, and the result must equal
        # those rows of the full projection.
        class Backbone:
            def __call__(self, input_ids, *, cache=None):
                del input_ids, cache
                return mx.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]])

        class Head:
            def __init__(self) -> None:
                self.seen_rows: int | None = None

            def __call__(self, hidden_states):
                self.seen_rows = hidden_states.shape[-2]
                return hidden_states * 3.0

        head = Head()
        model = SimpleNamespace(
            model=Backbone(), lm_head=head, final_logit_softcapping=None
        )
        adapter = DefaultModelAdapter()

        full = adapter.target_forward(
            model, mx.array([[1, 2, 3, 4]]), cache=[], collect_hidden_states=True
        )
        selected = adapter.target_forward(
            model,
            mx.array([[1, 2, 3, 4]]),
            cache=[],
            logits_indices=mx.array([1, 3], dtype=mx.int32),
        )

        assert head.seen_rows == 2
        assert selected.logits.tolist() == [
            [full.logits[0, 1].tolist(), full.logits[0, 3].tolist()]
        ]

    def test_selective_logits_keep_full_hidden_states_for_mtp(self) -> None:
        # Gemma4 MTP seeds index target_hidden_row in the packed layout, so the
        # hidden states must stay row-major over every input row.
        class Backbone:
            def __call__(self, input_ids, *, cache=None):
                del input_ids, cache
                return mx.array([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])

        model = SimpleNamespace(
            model=Backbone(),
            lm_head=lambda hidden_states: hidden_states,
            final_logit_softcapping=None,
        )

        output = DefaultModelAdapter().target_forward(
            model,
            mx.array([[1, 2, 3]]),
            cache=[],
            collect_hidden_states=True,
            logits_indices=mx.array([2], dtype=mx.int32),
        )

        assert output.hidden_states.shape == (3, 2)
        assert output.logits.shape == (1, 1, 2)

    def test_selective_logits_apply_softcapping_to_selected_rows(self) -> None:
        # Post-projection scaling must not be skipped by the selective path.
        class Backbone:
            def __call__(self, input_ids, *, cache=None):
                del input_ids, cache
                return mx.array([[[-2.0, 0.0], [2.0, 4.0]]])

        model = SimpleNamespace(
            model=Backbone(),
            lm_head=lambda hidden_states: hidden_states,
            final_logit_softcapping=2.0,
        )

        output = DefaultModelAdapter().target_forward(
            model,
            mx.array([[1, 2]]),
            cache=[],
            logits_indices=mx.array([1], dtype=mx.int32),
        )

        expected = mx.tanh(mx.array([[[2.0, 4.0]]]) / 2.0) * 2.0
        mx.eval(output.logits, expected)
        assert mx.allclose(output.logits, expected).item()


class TestSupportsSelectiveLogits:
    """The load-time probe that decides whether the split backbone/head path
    reproduces a model's own output head.

    A wrapper may scale inside its own ``__call__``, which the split path would
    not reproduce, so the probe compares a one-row forward both ways and only
    accepts an exact match."""

    @pytest.mark.parametrize("head_scale", [1.0, 0.5])
    def test_cache_required_wrappers_use_independent_probe_state(
        self, head_scale: float
    ) -> None:
        class Backbone:
            def __call__(self, input_ids, *, cache):
                # Reusing the reference cache changes the split output.
                offset = cache[0].offset
                values = mx.ones((1, 1, input_ids.size, 2))
                cache[0].update_and_fetch(values, values)
                return mx.full((*input_ids.shape, 2), offset + 1.0)

        class TextModel:
            def __init__(self):
                self.model = Backbone()

            def make_cache(self):
                return [KVCache()]

            def compute_logits(self, hidden_states):
                return hidden_states * 3.0

            def __call__(self, input_ids, cache=None):
                return (
                    self.compute_logits(self.model(input_ids, cache=cache)) * head_scale
                )

        class Wrapper:
            def __init__(self):
                self.language_model = TextModel()

            def __call__(self, input_ids, cache=None):
                return self.language_model(input_ids, cache=cache)

        adapter = DefaultModelAdapter()
        model = Wrapper()
        assert adapter.supports_selective_logits(model) is (head_scale == 1.0)
        assert adapter.supports_selective_logits(model) is (head_scale == 1.0)

    @pytest.mark.parametrize("tied", [False, True], ids=["linear", "tied-embedding"])
    def test_qwen35_quantized_head_supports_selective_logits(self, tied: bool) -> None:
        """The real hybrid backbone needs a cache even for the load-time probe."""
        import mlx.nn as nn
        from mlx_vlm.models.qwen3_5.config import ModelConfig, TextConfig, VisionConfig
        from mlx_vlm.models.qwen3_5.language import LanguageModel

        mx.random.seed(7)
        config = TextConfig(
            model_type="qwen3_5",
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_value_heads=2,
            linear_num_key_heads=2,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            rms_norm_eps=1e-6,
            vocab_size=128,
            max_position_embeddings=128,
            tie_word_embeddings=tied,
            rope_parameters={
                "type": "default",
                "mrope_section": [2, 2, 4],
                "rope_theta": 100000,
                "partial_rotary_factor": 1.0,
            },
        )
        model = LanguageModel(
            config,
            ModelConfig(config, VisionConfig(), model_type="qwen3_5"),
        )
        model.eval()
        nn.quantize(
            model,
            group_size=64,
            bits=4,
            class_predicate=lambda path, _: path in {"model.embed_tokens", "lm_head"},
        )
        adapter = DefaultModelAdapter()
        assert adapter.supports_selective_logits(model)

        # Startup profiling selects rows without a serving cache installed.
        tokens = mx.array([[3, 4, 5]], dtype=mx.int32)
        full = model(tokens).logits
        selected = adapter.target_forward(
            model, tokens, logits_indices=mx.array([1, 2], dtype=mx.int32)
        ).logits
        mx.eval(full, selected)
        assert mx.allclose(selected, full[:, [1, 2]], atol=1e-6, rtol=1e-6).item()

        full_cache, split_cache = model.make_cache(), model.make_cache()
        prefix = mx.array([[1, 2]], dtype=mx.int32)
        mx.eval(model(prefix, cache=full_cache).logits)
        mx.eval(model(prefix, cache=split_cache).logits)
        full = model(tokens, cache=full_cache).logits
        selected = adapter.target_forward(
            model,
            tokens,
            cache=split_cache,
            logits_indices=mx.array([1, 2], dtype=mx.int32),
        ).logits
        mx.eval(full, selected)
        assert mx.allclose(selected, full[:, [1, 2]], atol=1e-6, rtol=1e-6).item()

    def test_accepts_a_head_reproduced_by_the_split_path(self) -> None:
        class Model:
            def __init__(self) -> None:
                self.model = lambda input_ids, cache=None: mx.array([[[1.0, 2.0]]])
                self.final_logit_softcapping = None

            def __call__(self, input_ids, cache=None):
                return self.compute_logits(self.model(input_ids, cache=cache))

            def compute_logits(self, hidden_states):
                return hidden_states * 3.0

        assert DefaultModelAdapter().supports_selective_logits(Model()) is True

    def test_rejects_a_head_with_scaling_hidden_in_the_forward(self) -> None:
        # The wrapper multiplies after the head, the way Cohere's logit_scale or
        # Granite's logits_scaling do.  The split path cannot see that, so the
        # probe must decline rather than return wrong logits.
        class Model:
            def __init__(self) -> None:
                self.model = lambda input_ids, cache=None: mx.array([[[1.0, 2.0]]])
                self.final_logit_softcapping = None

            def __call__(self, input_ids, cache=None):
                return self.compute_logits(self.model(input_ids, cache=cache)) * 0.5

            def compute_logits(self, hidden_states):
                return hidden_states * 3.0

        assert DefaultModelAdapter().supports_selective_logits(Model()) is False

    def test_rejects_a_model_the_split_path_cannot_drive(self) -> None:
        # No `.model` backbone: the split path raises, so the probe declines
        # instead of propagating out of load_model.
        class Model:
            def __call__(self, input_ids, cache=None):
                del input_ids, cache
                return mx.array([[[1.0, 2.0]]])

        assert DefaultModelAdapter().supports_selective_logits(Model()) is False


class TestTargetForwardEmbeddings:
    def test_target_input_embeddings_use_target_embed_scale(self) -> None:
        class Embedding:
            def __call__(self, input_ids):
                return mx.ones((*input_ids.shape, 2))

        model = SimpleNamespace(
            model=SimpleNamespace(
                embed_tokens=Embedding(),
                embed_scale=3.0,
            )
        )

        embeddings = DefaultModelAdapter().target_input_embeddings(
            model,
            mx.array([[1, 2]], dtype=mx.int32),
        )

        assert embeddings.tolist() == [[[3.0, 3.0], [3.0, 3.0]]]

    def test_target_input_embeddings_use_language_model_wrapper(self) -> None:
        class Embedding:
            def __call__(self, input_ids):
                return mx.ones((*input_ids.shape, 2))

        language_model = SimpleNamespace(
            model=SimpleNamespace(
                embed_tokens=Embedding(),
                embed_scale=4.0,
            )
        )
        model = SimpleNamespace(language_model=language_model)

        embeddings = DefaultModelAdapter().target_input_embeddings(
            model,
            mx.array([[1, 2]], dtype=mx.int32),
        )

        assert embeddings.tolist() == [[[4.0, 4.0], [4.0, 4.0]]]

    def test_rejects_batched_target_hidden_states(self) -> None:
        class Backbone:
            def __call__(self, input_ids, *, cache=None):
                del input_ids, cache
                return mx.zeros((2, 1, 4))

        class Head:
            def __call__(self, hidden_states):
                return hidden_states

        model = SimpleNamespace(model=Backbone(), lm_head=Head())

        with pytest.raises(ValueError, match="row-major"):
            DefaultModelAdapter().target_forward(
                model,
                mx.array([[1]]),
                cache=[],
                collect_hidden_states=True,
            )


class TestNormalizeModelConfig:
    """Tests for normalize_model_config()."""

    def test_clears_multimodal_config_for_gemma4(self) -> None:
        """A gemma4 checkpoint whose ``model`` is not a local path fails the
        sidecar's local-checkpoint-directory check, so normalize falls back
        to clearing ``multimodal_config`` same as any other text-only model."""
        model_config = _gemma4_model_config(Path("/nonexistent"))

        DefaultModelAdapter().normalize_model_config(model_config)

        assert model_config.multimodal_config is None

    def test_clears_multimodal_config_for_qwen35_fp8_in_auto_mode(self) -> None:
        model_config = SimpleNamespace(
            quantization=None,
            multimodal_config=SimpleNamespace(language_model_only=False),
            hf_config=SimpleNamespace(
                model_type="qwen3_5",
                architectures=["Qwen3_5ForConditionalGeneration"],
                quantization_config={"quant_method": "fp8"},
            ),
        )

        DefaultModelAdapter().normalize_model_config(model_config)

        assert model_config.multimodal_config is None

    def test_clears_multimodal_config_for_mistral3_in_auto_mode(self) -> None:
        # The frontend then rejects image input with a 400.
        model_config = SimpleNamespace(
            quantization=None,
            multimodal_config=SimpleNamespace(language_model_only=False),
            hf_config=SimpleNamespace(
                model_type="mistral3",
                architectures=["Mistral3ForConditionalGeneration"],
                text_config=SimpleNamespace(model_type="mistral"),
            ),
        )

        DefaultModelAdapter().normalize_model_config(model_config)

        assert model_config.multimodal_config is None

    @pytest.mark.parametrize(
        ("model_type", "architecture"),
        [
            ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
        ],
    )
    def test_preserves_multimodal_config_for_mlx_quant_wrapper_in_auto_mode(
        self, model_type: str, architecture: str
    ) -> None:
        # These wrappers serve correctly on the multimodal path with the
        # pinned mlx-vlm floor, so auto mode must leave their config alone.
        sentinel = SimpleNamespace(language_model_only=False)
        model_config = SimpleNamespace(
            quantization=None,
            multimodal_config=sentinel,
            hf_config=SimpleNamespace(
                model_type=model_type,
                architectures=[architecture],
                quantization={"group_size": 64, "bits": 4, "mode": "affine"},
            ),
        )

        DefaultModelAdapter().normalize_model_config(model_config)

        assert model_config.multimodal_config is sentinel

    def test_preserves_multimodal_config_for_other_models(self) -> None:
        sentinel = SimpleNamespace(language_model_only=False)
        model_config = SimpleNamespace(
            quantization=None,
            multimodal_config=sentinel,
            hf_config=SimpleNamespace(model_type="qwen3_vl", architectures=[]),
        )

        DefaultModelAdapter().normalize_model_config(model_config)

        assert model_config.multimodal_config is sentinel

    def test_multimodal_native_mode_preserves_qwen35_fp8_multimodal_config(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "multimodal-native")
        reset_config()

        sentinel = SimpleNamespace(language_model_only=False)
        model_config = SimpleNamespace(
            multimodal_config=sentinel,
            hf_config=SimpleNamespace(
                model_type="qwen3_5",
                architectures=["Qwen3_5ForConditionalGeneration"],
                quantization_config={"quant_method": "fp8"},
            ),
        )

        DefaultModelAdapter().normalize_model_config(model_config)

        assert model_config.multimodal_config is sentinel

    def test_noop_when_multimodal_config_already_none(self) -> None:
        model_config = SimpleNamespace(
            multimodal_config=None,
            hf_config=SimpleNamespace(model_type="gemma4"),
        )

        DefaultModelAdapter().normalize_model_config(model_config)

        assert model_config.multimodal_config is None

    @pytest.mark.parametrize("enable_mm_embeds", [False, True])
    @pytest.mark.parametrize(
        ("multimodal_mode", "model_type", "architecture"),
        [
            ("auto", "gemma3", "Gemma3ForConditionalGeneration"),
            ("auto", "idefics3", "Idefics3ForConditionalGeneration"),
            # d1 checkpoints share LFM3-VL's model_type but have no adapter.
            ("auto", "lfm3_vl", "D1Model"),
            ("multimodal-native", "gemma4", "Gemma4ForConditionalGeneration"),
        ],
    )
    def test_vlm_without_native_adapter_keeps_config_and_refuses_media(
        self,
        monkeypatch: pytest.MonkeyPatch,
        multimodal_mode: str,
        model_type: str,
        architecture: str,
        enable_mm_embeds: bool,
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", multimodal_mode)
        reset_config()
        multimodal_config = MultiModalConfig(
            limit_per_prompt={"image": 4}, enable_mm_embeds=enable_mm_embeds
        )
        model_config = SimpleNamespace(
            quantization=None,
            multimodal_config=multimodal_config,
            hf_config=SimpleNamespace(
                model_type=model_type, architectures=[architecture]
            ),
        )

        DefaultModelAdapter().normalize_model_config(model_config)

        assert model_config.multimodal_config is multimodal_config
        assert [
            multimodal_config.get_limit_per_prompt(modality)
            for modality in ("image", "video", "audio", "vision_chunk")
        ] == [0, 0, 0, 0]
        assert multimodal_config.enable_mm_embeds is False

    @pytest.mark.parametrize(
        ("model_type", "architecture"),
        [
            ("qwen3_vl", "Qwen3VLForConditionalGeneration"),
            ("paddleocr_vl", "PaddleOCRVLForConditionalGeneration"),
            ("lfm2_vl", "Lfm2VlForConditionalGeneration"),
            ("lfm3_vl", "Lfm3VlForConditionalGeneration"),
            ("lfm3_audio", "Lfm3AudioForConditionalGeneration"),
        ],
    )
    def test_native_adapter_family_keeps_media_limits(
        self, model_type: str, architecture: str
    ) -> None:
        multimodal_config = MultiModalConfig(limit_per_prompt={"image": 4})
        model_config = SimpleNamespace(
            quantization=None,
            multimodal_config=multimodal_config,
            hf_config=SimpleNamespace(
                model_type=model_type, architectures=[architecture]
            ),
        )

        DefaultModelAdapter().normalize_model_config(model_config)

        assert model_config.multimodal_config is multimodal_config
        assert multimodal_config.limit_per_prompt == {
            "image": ImageDummyOptions(count=4)
        }

    @pytest.mark.parametrize("enable_mm_embeds", [False, True])
    @pytest.mark.parametrize("multimodal_mode", ["auto", "multimodal-native"])
    @pytest.mark.parametrize(
        ("model_type", "architecture"),
        [
            ("qwen3_vl", "Qwen3VLForConditionalGeneration"),
            ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
            ("lfm2_vl", "Lfm2VlForConditionalGeneration"),
            ("lfm3_vl", "Lfm3VlForConditionalGeneration"),
            ("lfm3_audio", "Lfm3AudioForConditionalGeneration"),
        ],
    )
    def test_native_adapter_with_spec_decode_keeps_config_and_refuses_media(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        multimodal_mode: str,
        model_type: str,
        architecture: str,
        enable_mm_embeds: bool,
    ) -> None:
        """Issue #1364: native VLMs with speculative decoding must refuse media
        at the frontend (HTTP 400) so text requests stay on the plain text path
        instead of crashing the engine on the first multimodal verification."""
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", multimodal_mode)
        reset_config()
        multimodal_config = MultiModalConfig(
            limit_per_prompt={"image": 4}, enable_mm_embeds=enable_mm_embeds
        )
        model_config = SimpleNamespace(
            quantization=None,
            multimodal_config=multimodal_config,
            hf_config=SimpleNamespace(
                model_type=model_type, architectures=[architecture]
            ),
        )
        spec_config = SimpleNamespace(method="ngram", num_speculative_tokens=4)

        with caplog.at_level("WARNING"):
            DefaultModelAdapter().normalize_model_config(
                model_config, speculative_config=spec_config
            )
            DefaultModelAdapter().normalize_model_config(
                model_config, speculative_config=spec_config
            )

        assert model_config.multimodal_config is multimodal_config
        assert [
            multimodal_config.get_limit_per_prompt(modality)
            for modality in ("image", "video", "audio", "vision_chunk")
        ] == [0, 0, 0, 0]
        assert multimodal_config.enable_mm_embeds is False
        assert caplog.text.count("overriding --limit-mm-per-prompt image=4") == 1
        assert "speculative decoding is configured" in caplog.text

    def test_explicit_position_native_adapter_rejects_spec_decode(self) -> None:
        """PaddleOCR-VL routes text batches through the multimodal forward
        (``requires_explicit_positions = True``), so speculative decoding must
        fail fast at config time rather than on the first text request."""
        multimodal_config = MultiModalConfig(limit_per_prompt={"image": 1})
        model_config = SimpleNamespace(
            quantization=None,
            multimodal_config=multimodal_config,
            hf_config=SimpleNamespace(
                model_type="paddleocr_vl",
                architectures=["PaddleOCRVLForConditionalGeneration"],
            ),
        )

        with pytest.raises(
            NotImplementedError, match="routes text batches through the multimodal"
        ):
            DefaultModelAdapter().normalize_model_config(
                model_config,
                speculative_config=SimpleNamespace(
                    method="ngram", num_speculative_tokens=4
                ),
            )

    def test_explicit_position_families_match_adapter_classes(self) -> None:
        """Keep ``_EXPLICIT_POSITION_MM_FAMILIES`` in sync with adapter classes."""
        adapters_by_family: dict[str, type[Any]] = {
            "qwen3_vl": Qwen3VLMultimodalAdapter,
            "paddleocr_vl": PaddleOCRVLMultimodalAdapter,
            "lfm2_vl": Lfm2VlMultimodalAdapter,
            "lfm3_vl": Lfm3VlMultimodalAdapter,
            "lfm3_audio": Lfm3AudioMultimodalAdapter,
        }
        assert set(adapters_by_family) == set(model_adapter_module._NATIVE_MM_RULES)
        expected = {
            family
            for family, adapter_cls in adapters_by_family.items()
            if adapter_cls.requires_explicit_positions
        }
        assert model_adapter_module._EXPLICIT_POSITION_MM_FAMILIES == expected


class TestTextModel:
    def test_returns_language_model_when_present(self) -> None:
        language_model = object()
        vlm = SimpleNamespace(language_model=language_model)
        adapter = DefaultModelAdapter()
        assert adapter.text_model(vlm) is language_model

    def test_returns_model_when_no_language_model(self) -> None:
        model = object()
        adapter = DefaultModelAdapter()
        assert adapter.text_model(model) is model


def _body_stub(input_ids, cache=None):
    return mx.array([[7.0]])


class TestIntermediateForward:
    """Adapter-owned projection-free forward for intermediate chunks."""

    def test_supports_text_model_body(self) -> None:
        adapter = DefaultModelAdapter()
        assert adapter.supports_intermediate_forward(SimpleNamespace(model=_body_stub))

    def test_supports_wrapped_language_model_body(self) -> None:
        adapter = DefaultModelAdapter()
        model = SimpleNamespace(language_model=SimpleNamespace(model=_body_stub))
        assert adapter.supports_intermediate_forward(model)

    def test_unresolvable_structure_is_unsupported(self) -> None:
        adapter = DefaultModelAdapter()
        assert not adapter.supports_intermediate_forward(SimpleNamespace())

    def test_runs_body_and_returns_typed_hidden_states(self) -> None:
        # Arrange
        captured: dict[str, object] = {}
        hidden = mx.zeros((1, 2, 8))
        sentinel_cache = object()

        def body(input_ids, cache=None):
            captured["input_ids"] = input_ids.tolist()
            captured["cache"] = cache
            return hidden

        adapter = DefaultModelAdapter()
        model = SimpleNamespace(model=body)

        # Act
        output = adapter.intermediate_forward(
            model, mx.array([[5, 6]]), cache=sentinel_cache
        )

        # Assert
        assert isinstance(output, IntermediateForwardOutput)
        assert output.hidden_states is hidden
        assert captured["input_ids"] == [[5, 6]]
        assert captured["cache"] is sentinel_cache

    def test_unsupported_model_raises(self) -> None:
        adapter = DefaultModelAdapter()
        with pytest.raises(ValueError, match="supports_intermediate_forward"):
            adapter.intermediate_forward(SimpleNamespace(), mx.array([[5]]))


class _Qwen35BackboneStub:
    """Headless ``language_model.model`` callable — the adapter binds it at load."""

    def __init__(self) -> None:
        self.embed_tokens = lambda input_ids: input_ids

    def __call__(
        self,
        inputs: object,
        inputs_embeds: object | None = None,
        cache: object | None = None,
        position_ids: object | None = None,
    ) -> None:
        return None


class _Qwen35LanguageModelStub:
    """Mirrors mlx_vlm 0.4.x ``LanguageModel.__call__`` so signature sniffing works.

    Also exposes ``self.model.embed_tokens`` to mirror the bottom-level
    embedding callable the real LM holds — ``from_loaded_model`` resolves
    it at load time.
    """

    def __init__(self) -> None:
        self.model = _Qwen35BackboneStub()

    def __call__(
        self,
        inputs: object,
        inputs_embeds: object | None = None,
        cache: object | None = None,
        position_ids: object | None = None,
        mask: object | None = None,
    ) -> None:
        return None


class _Lfm2VlBackboneStub:
    """Callable ``language_model.model``: the adapter rejects a non-callable one."""

    def __init__(self) -> None:
        self.embed_tokens = lambda input_ids: input_ids

    def __call__(self, inputs: Any, **kwargs: Any) -> Any:
        return inputs


class _Lfm2VlLanguageModelStub:
    """Minimal mlx_vlm LFM2-VL language tower for dispatch tests."""

    def __init__(self) -> None:
        self.model = _Lfm2VlBackboneStub()


class _PaddleOCRLanguageModelStub:
    def __init__(self) -> None:
        self.model = _Qwen35BackboneStub()

    def __call__(
        self,
        inputs: object,
        inputs_embeds: object | None = None,
        cache: object | None = None,
        position_ids: object | None = None,
        mask: object | None = None,
    ) -> None:
        return None


# Every Qwen3-VL family hf_config carries the video frame token ids.
_QWEN3_VL_FRAME_TOKEN_IDS = {
    "video_token_id": 248057,
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
}


class TestBuildMultimodalAdapter:
    @pytest.mark.parametrize("model_type", ["qwen3_5", "qwen3_5_moe"])
    def test_builds_qwen35_adapter_from_loaded_vlm(self, model_type: str) -> None:
        vision_tower = object()
        language_model = _Qwen35LanguageModelStub()
        model = SimpleNamespace(
            config=SimpleNamespace(
                vision_config=SimpleNamespace(spatial_merge_size=2),
            ),
            vision_tower=vision_tower,
            language_model=language_model,
        )
        hf_config = SimpleNamespace(model_type=model_type, **_QWEN3_VL_FRAME_TOKEN_IDS)

        adapter = DefaultModelAdapter().build_multimodal_adapter(model, hf_config)

        assert isinstance(adapter, Qwen3VLMultimodalAdapter)
        assert adapter.text_model() is language_model

    def test_builds_qwen3_vl_adapter_from_architecture(self) -> None:
        model = SimpleNamespace(
            config=SimpleNamespace(
                vision_config=SimpleNamespace(spatial_merge_size=2),
            ),
            vision_tower=object(),
            language_model=_Qwen35LanguageModelStub(),
        )
        hf_config = SimpleNamespace(
            model_type="custom",
            architectures=["Qwen3VLForConditionalGeneration"],
            **_QWEN3_VL_FRAME_TOKEN_IDS,
        )

        adapter = DefaultModelAdapter().build_multimodal_adapter(model, hf_config)

        assert isinstance(adapter, Qwen3VLMultimodalAdapter)

    def test_builds_paddleocr_vl_adapter_from_model_type(self) -> None:
        language_model = _PaddleOCRLanguageModelStub()
        model = SimpleNamespace(
            config=SimpleNamespace(
                vision_config=SimpleNamespace(spatial_merge_size=2),
            ),
            visual=object(),
            language_model=language_model,
        )
        hf_config = SimpleNamespace(model_type="paddleocr_vl")

        adapter = DefaultModelAdapter().build_multimodal_adapter(model, hf_config)

        assert isinstance(adapter, PaddleOCRVLMultimodalAdapter)
        assert adapter.text_model() is language_model

    def test_builds_paddleocr_vl_adapter_from_architecture(self) -> None:
        model = SimpleNamespace(
            config=SimpleNamespace(
                vision_config=SimpleNamespace(spatial_merge_size=2),
            ),
            visual=object(),
            language_model=_PaddleOCRLanguageModelStub(),
        )
        hf_config = SimpleNamespace(
            model_type="custom",
            architectures=["PaddleOCRVLForConditionalGeneration"],
        )

        adapter = DefaultModelAdapter().build_multimodal_adapter(model, hf_config)

        assert isinstance(adapter, PaddleOCRVLMultimodalAdapter)

    @pytest.mark.parametrize("model_type", ["lfm2_vl", "lfm2-vl"])
    def test_builds_lfm2_vl_adapter_from_model_type(self, model_type: str) -> None:
        # Both spellings ship: Transformers and the 3B/1.6B checkpoints use
        # "lfm2_vl", the 450M MLX conversions use "lfm2-vl".
        language_model = _Lfm2VlLanguageModelStub()
        model = SimpleNamespace(
            language_model=language_model,
            encode_images=lambda *a, **k: [],
        )
        hf_config = SimpleNamespace(model_type=model_type)

        adapter = DefaultModelAdapter().build_multimodal_adapter(model, hf_config)

        assert isinstance(adapter, Lfm2VlMultimodalAdapter)
        assert adapter.text_model() is language_model

    def test_builds_lfm2_vl_adapter_from_architecture(self) -> None:
        model = SimpleNamespace(
            language_model=_Lfm2VlLanguageModelStub(),
            encode_images=lambda *a, **k: [],
        )
        hf_config = SimpleNamespace(
            model_type="custom",
            architectures=["Lfm2VlForConditionalGeneration"],
        )

        adapter = DefaultModelAdapter().build_multimodal_adapter(model, hf_config)

        assert isinstance(adapter, Lfm2VlMultimodalAdapter)

    def test_builds_lfm3_audio_adapter_from_architecture(self) -> None:
        language_model = _Lfm2VlLanguageModelStub()
        language_model._placeholder_ids = [4, 5]
        model = SimpleNamespace(
            language_model=language_model,
            config=SimpleNamespace(audio_start_token_id=2, mixed_start_token_id=3),
        )
        hf_config = SimpleNamespace(
            model_type="custom",
            architectures=["Lfm3AudioForConditionalGeneration"],
        )

        adapter = DefaultModelAdapter().build_multimodal_adapter(model, hf_config)

        assert isinstance(adapter, Lfm3AudioMultimodalAdapter)

    @pytest.mark.parametrize(
        ("architecture", "expected"),
        [
            ("Lfm3VlForConditionalGeneration", Lfm3VlMultimodalAdapter),
            ("D1Model", None),
        ],
    )
    def test_lfm3_vl_adapter_skips_d1_decision_models(
        self, architecture: str, expected: type | None
    ) -> None:
        # d1 checkpoints reuse model_type "lfm3_vl" but add decision heads.
        model = SimpleNamespace(
            language_model=_Lfm2VlLanguageModelStub(),
            encode_images=lambda *a, **k: [],
        )
        hf_config = SimpleNamespace(model_type="lfm3_vl", architectures=[architecture])

        adapter = DefaultModelAdapter().build_multimodal_adapter(model, hf_config)

        if expected is None:
            assert adapter is None
        else:
            assert type(adapter) is expected

    def test_generic_vlm_has_no_model_owned_adapter(self) -> None:
        model = SimpleNamespace()
        hf_config = SimpleNamespace(model_type="phi3_v")

        adapter = DefaultModelAdapter().build_multimodal_adapter(model, hf_config)

        assert adapter is None


class TestResolveMaxHeadDim:
    """Tests for resolve_max_head_dim()."""

    def test_returns_global_when_larger(self) -> None:
        args = {"global_head_dim": 512}
        head_dim = 256
        adapter = DefaultModelAdapter()
        result = adapter.resolve_max_head_dim(args, head_dim)
        assert result == 512

    def test_returns_head_dim_when_larger(self) -> None:
        args = {"global_head_dim": 128}
        head_dim = 256
        adapter = DefaultModelAdapter()
        result = adapter.resolve_max_head_dim(args, head_dim)
        assert result == 256

    def test_returns_head_dim_when_global_missing(self) -> None:
        args = {}
        head_dim = 128
        adapter = DefaultModelAdapter()
        result = adapter.resolve_max_head_dim(args, head_dim)
        assert result == 128

    def test_returns_none_when_head_dim_none(self) -> None:
        args = {"global_head_dim": 512}
        head_dim = None
        adapter = DefaultModelAdapter()
        result = adapter.resolve_max_head_dim(args, head_dim)
        assert result is None


class TestYocoCacheIntegration:
    """Integration tests for YOCO KV cache sharing.

    Verifies reduced cache-byte accounting, backend wiring, and
    shared layers reusing the remapped cache slot.
    """

    # Gemma4-like config: 8 layers, 3 shared, alternating types
    _LAYER_TYPES = [
        "sliding",
        "sliding",
        "full",
        "sliding",
        "full",
        "sliding",
        "full",
        "sliding",
    ]
    _NUM_HIDDEN = len(_LAYER_TYPES)
    _NUM_SHARED = 3
    _NUM_UNIQUE = _NUM_HIDDEN - _NUM_SHARED
    _NUM_KV_HEADS = 2
    _HEAD_DIM = 4
    _BLOCK_SIZE = 16
    _VOCAB_SIZE = 100

    def _gemma4_args(self) -> dict:
        return {
            "vocab_size": self._VOCAB_SIZE,
            "num_hidden_layers": self._NUM_HIDDEN,
            "num_kv_shared_layers": self._NUM_SHARED,
            "layer_types": list(self._LAYER_TYPES),
            "num_key_value_heads": self._NUM_KV_HEADS,
            "num_attention_heads": self._NUM_KV_HEADS,
            "head_dim": self._HEAD_DIM,
        }

    def test_num_kv_cache_layers_reduced(self) -> None:
        """Runner's num_kv_cache_layers uses unique count, not total."""
        from tests.stub_runner import make_stub_runner

        args = self._gemma4_args()
        runner = make_stub_runner(model_args=args)
        runner.num_layers = self._NUM_HIDDEN
        runner._model_adapter = DefaultModelAdapter()

        yoco = runner._model_adapter.build_yoco_cache_mapping(args)
        assert yoco is not None
        num_unique, _ = yoco
        assert num_unique == self._NUM_UNIQUE

    def test_cache_block_bytes_uses_unique_layers(self) -> None:
        """get_cache_block_size_bytes should use num_kv_cache_layers, not num_layers."""
        import mlx.core as mx

        from tests.stub_runner import make_stub_runner

        args = self._gemma4_args()
        runner = make_stub_runner(model_args=args)
        runner.num_layers = self._NUM_HIDDEN
        runner.num_kv_cache_layers = self._NUM_UNIQUE
        runner._yoco_cache_mapping = DefaultModelAdapter().build_yoco_cache_mapping(
            args
        )
        runner.num_kv_heads = self._NUM_KV_HEADS
        runner.head_dim = self._HEAD_DIM
        runner.kv_cache_dtype = mx.float16
        runner.cache_config = SimpleNamespace(block_size=self._BLOCK_SIZE)

        block_bytes = runner.get_cache_block_size_bytes()

        # 2 (K+V) * num_unique * block_size * kv_heads * head_dim * dtype
        dtype_size = mx.float16.size
        expected = (
            2
            * self._NUM_UNIQUE
            * self._BLOCK_SIZE
            * self._NUM_KV_HEADS
            * self._HEAD_DIM
            * dtype_size
        )
        assert block_bytes == expected

    def test_backend_uses_compact_layer_count(self) -> None:
        """Runner backend factory should create the SDPA backend with reduced num_layers."""
        import mlx.core as mx

        from tests.stub_runner import make_stub_runner

        adapter = DefaultModelAdapter()
        args = self._gemma4_args()
        yoco = adapter.build_yoco_cache_mapping(args)

        runner = make_stub_runner(
            model_args=args,
            num_layers=self._NUM_HIDDEN,
            num_kv_heads=self._NUM_KV_HEADS,
            head_dim=self._HEAD_DIM,
            kv_cache_dtype=mx.float16,
            _model_adapter=adapter,
            _yoco_cache_mapping=yoco,
            num_kv_cache_layers=yoco[0],
        )

        backend = runner._cache_policy._build_sdpa_backend(block_size=self._BLOCK_SIZE)

        assert runner._cache_policy._attention_layer_names() == tuple(
            f"layers.{i}.self_attn" for i in range(self._NUM_UNIQUE)
        )
        assert backend._cache_idx_map is not None
        # Shared layers map to a unique layer of same type
        for i in range(self._NUM_UNIQUE, self._NUM_HIDDEN):
            ref = backend._cache_idx_map[i]
            assert ref < self._NUM_UNIQUE
            assert self._LAYER_TYPES[ref] == self._LAYER_TYPES[i]

    def test_shared_layer_reuses_cache_slot(self) -> None:
        """Shared layers should get same cache_idx as their reference layer."""
        adapter = DefaultModelAdapter()
        args = self._gemma4_args()
        result = adapter.build_yoco_cache_mapping(args)
        assert result is not None
        _, mapping = result

        # Layer 5 (sliding, shared) should map to the same cache_idx as
        # the last unique sliding layer in 0..4
        shared_sliding = 5
        ref = mapping[shared_sliding]
        assert self._LAYER_TYPES[ref] == "sliding"
        assert ref < self._NUM_UNIQUE

        # Layer 6 (full, shared) → same cache_idx as last unique full layer
        shared_full = 6
        ref_full = mapping[shared_full]
        assert self._LAYER_TYPES[ref_full] == "full"
        assert ref_full < self._NUM_UNIQUE


class TestRequireUniformKvHeads:
    """Tests for require_uniform_kv_heads().

    The method still raises on mismatched KV head counts under the uniform
    cache path.  For models whose adapter populates ``kv_heads_per_layer``
    via :meth:`build_per_layer_kv_shapes` (Gemma4 26B/31B), the uniform
    guard is gated out at the call-site in ``ModelCachePolicy`` — see
    :class:`tests.test_model_lifecycle.TestResolveModelDims` for that path.
    """

    def test_allows_uniform_heads(self) -> None:
        args = {"num_global_key_value_heads": 8}
        num_kv_heads = 8
        adapter = DefaultModelAdapter()
        adapter.require_uniform_kv_heads(args, num_kv_heads)

    def test_allows_missing_global(self) -> None:
        args: dict[str, int] = {}
        num_kv_heads = 8
        adapter = DefaultModelAdapter()
        adapter.require_uniform_kv_heads(args, num_kv_heads)

    def test_rejects_gemma4_31b_config(self) -> None:
        args = {"num_global_key_value_heads": 4}
        num_kv_heads = 16
        adapter = DefaultModelAdapter()
        with pytest.raises(ValueError, match="variable KV head count"):
            adapter.require_uniform_kv_heads(args, num_kv_heads)

    def test_rejects_gemma4_26b_config(self) -> None:
        args = {"num_global_key_value_heads": 2}
        num_kv_heads = 8
        adapter = DefaultModelAdapter()
        with pytest.raises(ValueError, match="without per-layer shape support"):
            adapter.require_uniform_kv_heads(args, num_kv_heads)


class TestBuildPerLayerKVShapes:
    """Tests for :meth:`DefaultModelAdapter.build_per_layer_kv_shapes`."""

    def test_returns_none_for_uniform_model(self) -> None:
        adapter = DefaultModelAdapter()
        result = adapter.build_per_layer_kv_shapes(
            args={},
            num_layers=4,
            num_kv_heads=8,
            head_dim=128,
        )
        assert result is None

    def test_returns_none_when_layer_types_length_mismatches(self) -> None:
        adapter = DefaultModelAdapter()
        args = {
            "layer_types": ["sliding_attention", "full_attention"],
            "global_head_dim": 512,
            "num_global_key_value_heads": 4,
        }
        result = adapter.build_per_layer_kv_shapes(
            args=args,
            num_layers=4,
            num_kv_heads=16,
            head_dim=256,
        )
        assert result is None

    def test_returns_none_without_global_head_dim(self) -> None:
        """No ``global_head_dim`` → uniform path, even with layer_types present."""
        adapter = DefaultModelAdapter()
        args = {"layer_types": ["full_attention", "full_attention"]}
        result = adapter.build_per_layer_kv_shapes(
            args=args,
            num_layers=2,
            num_kv_heads=8,
            head_dim=128,
        )
        assert result is None

    def test_gemma4_31b_style_full_override(self) -> None:
        """31B-style configs with distinct full-attention KV heads and head_dim."""
        adapter = DefaultModelAdapter()
        args = {
            "layer_types": [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
            "global_head_dim": 512,
            "num_global_key_value_heads": 4,
        }
        result = adapter.build_per_layer_kv_shapes(
            args=args,
            num_layers=4,
            num_kv_heads=16,
            head_dim=256,
        )

        assert result == ([16, 4, 16, 4], [256, 512, 256, 512])

    def test_gemma4_e2b_style_head_dim_only_override(self) -> None:
        """E2B-style configs omit ``num_global_key_value_heads`` entirely.

        Full-attention layers must fall back to the sliding-layer KV-head
        count instead of collapsing to a uniform shape, which would cause
        full-attention writes to overflow the allocated cache head_dim.
        """
        adapter = DefaultModelAdapter()
        args = {
            "layer_types": [
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
            "global_head_dim": 512,
        }
        result = adapter.build_per_layer_kv_shapes(
            args=args,
            num_layers=4,
            num_kv_heads=1,
            head_dim=256,
        )

        assert result == ([1, 1, 1, 1], [256, 512, 256, 512])

    def test_unknown_layer_type_raises(self) -> None:
        """Unknown layer_type surfaces as a ValueError pinpointing the index
        rather than silently collapsing to full-attention shapes."""
        adapter = DefaultModelAdapter()
        args = {
            "layer_types": ["sliding_attention", "linear_attention"],
            "global_head_dim": 512,
            "num_global_key_value_heads": 4,
        }
        with pytest.raises(
            ValueError,
            match=r"Unsupported Gemma4 layer_type at index 1: 'linear_attention'",
        ):
            adapter.build_per_layer_kv_shapes(
                args=args,
                num_layers=2,
                num_kv_heads=16,
                head_dim=256,
            )


class TestBuildSlidingWindowPerLayer:
    """Tests for build_sliding_window_per_layer()."""

    def test_returns_none_for_model_without_layer_types(self) -> None:
        adapter = DefaultModelAdapter()
        result = adapter.build_sliding_window_per_layer({}, num_layers=4)
        assert result is None

    def test_returns_none_without_sliding_window_config(self) -> None:
        args = {"layer_types": ["sliding_attention", "full_attention"]}
        adapter = DefaultModelAdapter()
        result = adapter.build_sliding_window_per_layer(args, num_layers=2)
        assert result is None

    def test_gemma4_sliding_layers_get_window_full_layers_disabled(self) -> None:
        args = {
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
            ],
            "sliding_window": 1024,
        }
        adapter = DefaultModelAdapter()
        result = adapter.build_sliding_window_per_layer(args, num_layers=4)
        assert result == [1024, 1024, -1, 1024]

    def test_length_mismatch_returns_none(self) -> None:
        args = {
            "layer_types": ["sliding_attention"],
            "sliding_window": 1024,
        }
        adapter = DefaultModelAdapter()
        result = adapter.build_sliding_window_per_layer(args, num_layers=4)
        assert result is None

    @pytest.mark.parametrize(
        ("build", "expected"),
        [
            (
                lambda: cohere2.Model(
                    cohere2.ModelArgs(
                        model_type="cohere2",
                        hidden_size=8,
                        head_dim=4,
                        num_hidden_layers=8,
                        intermediate_size=16,
                        num_attention_heads=2,
                        num_key_value_heads=1,
                        vocab_size=32,
                        sliding_window=4096,
                        sliding_window_pattern=4,
                    )
                ),
                [4096, 4096, 4096, -1] * 2,
            ),
            (
                lambda: gemma3_text.Model(
                    gemma3_text.ModelArgs(
                        model_type="gemma3_text",
                        hidden_size=8,
                        num_hidden_layers=12,
                        intermediate_size=16,
                        num_attention_heads=2,
                        num_key_value_heads=1,
                        head_dim=4,
                        rms_norm_eps=1e-6,
                        vocab_size=32,
                        sliding_window=512,
                        sliding_window_pattern=6,
                    )
                ),
                [512] * 5 + [-1] + [512] * 5 + [-1],
            ),
        ],
        ids=["cohere2", "gemma3"],
    )
    def test_model_cache_factory_drives_windows(self, build, expected) -> None:
        """Models that keep only a pattern get their layout from ``make_cache``."""
        model = build()
        args = vars(model.args)
        assert "layer_types" not in args

        result = DefaultModelAdapter().build_sliding_window_per_layer(
            args, num_layers=model.args.num_hidden_layers, model=model
        )

        assert result == expected

    def test_mlx_vlm_cache_factory_drives_windows(self) -> None:
        """mlx-vlm builds its own cache classes, not subclasses of mlx-lm's."""
        from mlx_vlm.models import cache as vlm_cache
        from mlx_vlm.models.gemma3 import language
        from mlx_vlm.models.gemma3.config import TextConfig

        config = TextConfig(
            model_type="gemma3_text",
            hidden_size=8,
            num_hidden_layers=12,
            intermediate_size=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            vocab_size=32,
            sliding_window=512,
            sliding_window_pattern=6,
        )
        # The VLM wrapper's text sub-model owns the cache factory.
        model = SimpleNamespace(language_model=language.LanguageModel(config))
        caches = model.language_model.make_cache()
        assert {type(c) for c in caches} == {
            vlm_cache.RotatingKVCache,
            vlm_cache.KVCache,
        }
        assert not isinstance(caches[0], RotatingKVCache)

        result = DefaultModelAdapter().build_sliding_window_per_layer(
            {"sliding_window": 512, "sliding_window_pattern": 6},
            num_layers=12,
            model=model,
        )

        assert result == [512] * 5 + [-1] + [512] * 5 + [-1]

    @pytest.mark.parametrize(
        "caches",
        [
            [RotatingKVCache(max_size=1024), KVCache()],
            [RotatingKVCache(max_size=1024, keep=4)] * 4,
        ],
        ids=["kv_sharing_owners_only", "sink_cache"],
    )
    def test_unusable_cache_factory_falls_back_to_layer_types(self, caches) -> None:
        model = SimpleNamespace(make_cache=lambda: caches)
        args = {
            "layer_types": ["sliding_attention", "full_attention"] * 2,
            "sliding_window": 1024,
        }

        result = DefaultModelAdapter().build_sliding_window_per_layer(
            args, num_layers=4, model=model
        )

        assert result == [1024, -1, 1024, -1]


def _gemma4_model_config(
    tmp_path: Path,
    *,
    per_layer_inputs: int = 0,
    quantization_config: dict | None = None,
    model: str | None = None,
    limit_per_prompt: dict | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        model=str(tmp_path) if model is None else model,
        revision=None,
        trust_remote_code=False,
        mm_processor_kwargs=None,
        quantization=None,
        multimodal_config=SimpleNamespace(
            language_model_only=False,
            limit_per_prompt={} if limit_per_prompt is None else limit_per_prompt,
        ),
        hf_config=SimpleNamespace(
            model_type="gemma4",
            architectures=["Gemma4ForConditionalGeneration"],
            quantization_config=quantization_config,
            text_config=SimpleNamespace(hidden_size_per_layer_input=per_layer_inputs),
        ),
    )


@pytest.fixture(autouse=True)
def _reset_mode_cache():
    model_adapter_module.reset_backbone_mode_cache()
    yield
    model_adapter_module.reset_backbone_mode_cache()


@pytest.fixture
def _sidecar_ready(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(model_adapter_module, "_has_vision_weights", lambda _: True)
    monkeypatch.setattr(model_adapter_module, "_probe_processor", lambda _: None)


class TestMultimodalBackboneMode:
    @pytest.mark.parametrize("per_layer_inputs", [0, 256])
    @pytest.mark.parametrize("model_type", ["gemma4", "gemma4_unified"])
    def test_gemma4_with_everything_present_is_text_sidecar(
        self, tmp_path: Path, _sidecar_ready, model_type: str, per_layer_inputs: int
    ) -> None:
        config = _gemma4_model_config(tmp_path, per_layer_inputs=per_layer_inputs)
        config.hf_config.model_type = model_type
        mode = DefaultModelAdapter().multimodal_backbone_mode(config)
        assert mode == "text_sidecar"

    def test_gguf_skips_a_ready_vision_sidecar(
        self, tmp_path: Path, _sidecar_ready
    ) -> None:
        # A .gguf never holds the vision tower, so the sidecar must not load.
        config = _gemma4_model_config(tmp_path)
        config.quantization = "gguf"
        mode = DefaultModelAdapter().multimodal_backbone_mode(config)
        assert mode == "text_only"

    def test_language_model_only_wins_over_native_mode(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "multimodal-native")
        reset_config()
        config = _gemma4_model_config(tmp_path)
        config.multimodal_config.language_model_only = True

        adapter = DefaultModelAdapter()
        assert adapter.multimodal_backbone_mode(config) == "text_only"
        adapter.normalize_model_config(config)
        assert config.multimodal_config is None

    def test_text_only_env_forces_text_only(
        self, tmp_path: Path, _sidecar_ready, monkeypatch
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "text-only")
        reset_config()
        assert (
            DefaultModelAdapter().multimodal_backbone_mode(
                _gemma4_model_config(tmp_path)
            )
            == "text_only"
        )

    def test_native_env_keeps_native(
        self, tmp_path: Path, _sidecar_ready, monkeypatch
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "multimodal-native")
        reset_config()
        assert (
            DefaultModelAdapter().multimodal_backbone_mode(
                _gemma4_model_config(tmp_path)
            )
            == "native"
        )

    def test_text_only_env_forces_non_gemma4_models_text_only(
        self, monkeypatch
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "text-only")
        reset_config()
        sentinel = SimpleNamespace(language_model_only=False, limit_per_prompt={})
        config = SimpleNamespace(
            model="mlx-community/Qwen3-VL-4B-Instruct-4bit",
            revision=None,
            trust_remote_code=False,
            mm_processor_kwargs=None,
            quantization=None,
            multimodal_config=sentinel,
            hf_config=SimpleNamespace(
                model_type="qwen3_vl",
                architectures=["Qwen3VLForConditionalGeneration"],
                quantization={"group_size": 64, "bits": 4, "mode": "affine"},
            ),
        )

        assert DefaultModelAdapter().multimodal_backbone_mode(config) == "text_only"
        DefaultModelAdapter().normalize_model_config(config)
        assert config.multimodal_config is None

    @pytest.mark.parametrize(
        ("kwargs", "speculative", "reason"),
        [
            ({}, object(), "speculative decoding"),
            ({"quantization_config": {"quant_method": "awq"}}, None, "safetensors"),
            ({"model": "mlx-community/not-local"}, None, "local checkpoint directory"),
        ],
    )
    def test_fallback_reasons(
        self, tmp_path: Path, _sidecar_ready, caplog, kwargs, speculative, reason
    ) -> None:
        config = _gemma4_model_config(tmp_path, **kwargs)
        with caplog.at_level("WARNING"):
            mode = DefaultModelAdapter().multimodal_backbone_mode(
                config, speculative_config=speculative
            )
        assert mode == "text_only"
        assert reason in caplog.text

    def test_missing_vision_weights_falls_back(
        self, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        monkeypatch.setattr(
            model_adapter_module, "_has_vision_weights", lambda _: False
        )
        monkeypatch.setattr(model_adapter_module, "_probe_processor", lambda _: None)
        with caplog.at_level("WARNING"):
            mode = DefaultModelAdapter().multimodal_backbone_mode(
                _gemma4_model_config(tmp_path)
            )
        assert mode == "text_only"
        assert "no vision weights" in caplog.text

    def test_vision_weight_probe_failure_falls_back(
        self, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        def _boom(_path: Path) -> bool:
            raise ValueError("bad index")

        monkeypatch.setattr(model_adapter_module, "_has_vision_weights", _boom)
        monkeypatch.setattr(model_adapter_module, "_probe_processor", lambda _: None)
        with caplog.at_level("WARNING"):
            mode = DefaultModelAdapter().multimodal_backbone_mode(
                _gemma4_model_config(tmp_path)
            )
        assert mode == "text_only"
        assert "could not inspect the checkpoint for vision weights: bad index" in (
            caplog.text
        )

    def test_processor_failure_falls_back(
        self, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        monkeypatch.setattr(model_adapter_module, "_has_vision_weights", lambda _: True)

        def _boom(_):
            raise OSError("Can't load video processor")

        monkeypatch.setattr(model_adapter_module, "_probe_processor", _boom)
        with caplog.at_level("WARNING"):
            mode = DefaultModelAdapter().multimodal_backbone_mode(
                _gemma4_model_config(tmp_path)
            )
        assert mode == "text_only"
        assert "Can't load video processor" in caplog.text

    def test_result_is_cached_per_key(self, tmp_path: Path, monkeypatch) -> None:
        calls: list[int] = []
        monkeypatch.setattr(model_adapter_module, "_has_vision_weights", lambda _: True)
        monkeypatch.setattr(
            model_adapter_module, "_probe_processor", lambda _: calls.append(1)
        )
        adapter = DefaultModelAdapter()
        assert (
            adapter.multimodal_backbone_mode(_gemma4_model_config(tmp_path))
            == "text_sidecar"
        )
        assert (
            adapter.multimodal_backbone_mode(_gemma4_model_config(tmp_path))
            == "text_sidecar"
        )
        assert len(calls) == 1
        # A drafter changes the key, so the mode is recomputed.
        assert (
            adapter.multimodal_backbone_mode(
                _gemma4_model_config(tmp_path), speculative_config=object()
            )
            == "text_only"
        )

    def test_cache_keeps_only_the_most_recent_keys(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        probed: list[str] = []
        monkeypatch.setattr(model_adapter_module, "_has_vision_weights", lambda _: True)
        monkeypatch.setattr(
            model_adapter_module,
            "_probe_processor",
            lambda config: probed.append(Path(config.model).name),
        )
        monkeypatch.setattr(model_adapter_module, "_BACKBONE_MODE_CACHE_SIZE", 2)
        adapter = DefaultModelAdapter()

        def resolve(name: str) -> None:
            checkpoint = tmp_path / name
            checkpoint.mkdir(exist_ok=True)
            adapter.multimodal_backbone_mode(
                _gemma4_model_config(tmp_path, model=str(checkpoint))
            )

        for name in ["a", "b", "a", "c", "a", "b"]:
            resolve(name)

        # "a" stays cached because every hit refreshes it; "c" evicts "b",
        # the least recently used, so "b" is probed again.
        assert probed == ["a", "b", "c", "b"]

    def test_non_gemma4_follows_should_force_text_backbone(self) -> None:
        config = SimpleNamespace(
            model="x",
            revision=None,
            trust_remote_code=False,
            mm_processor_kwargs=None,
            quantization=None,
            multimodal_config=SimpleNamespace(
                language_model_only=False, limit_per_prompt={}
            ),
            hf_config=SimpleNamespace(
                model_type="qwen3_5",
                architectures=["Qwen3_5ForConditionalGeneration"],
                quantization_config={"quant_method": "fp8"},
            ),
        )
        assert DefaultModelAdapter().multimodal_backbone_mode(config) == "text_only"

    def test_should_force_text_backbone_still_true_for_gemma4(self) -> None:
        assert (
            DefaultModelAdapter().should_force_text_backbone(
                SimpleNamespace(model_type="gemma4")
            )
            is True
        )

    def test_repo_id_activates_sidecar_via_cached_snapshot(
        self, tmp_path: Path, _sidecar_ready, monkeypatch
    ) -> None:
        # A Hugging Face repo id is not a local directory, so
        # `get_model_download_path` returns it unchanged; the mode must still
        # resolve to text_sidecar when a fully cached snapshot exists.
        monkeypatch.setattr(
            model_adapter_module, "_resolve_cached_snapshot", lambda _: tmp_path
        )
        config = _gemma4_model_config(tmp_path, model="mlx-community/gemma-4-repo")

        mode = DefaultModelAdapter().multimodal_backbone_mode(config)

        assert mode == "text_sidecar"

    def test_repo_id_without_a_cached_snapshot_falls_back(
        self, tmp_path: Path, monkeypatch, caplog
    ) -> None:
        monkeypatch.setattr(
            model_adapter_module, "_resolve_cached_snapshot", lambda _: None
        )
        config = _gemma4_model_config(tmp_path, model="mlx-community/not-cached")

        with caplog.at_level("WARNING"):
            mode = DefaultModelAdapter().multimodal_backbone_mode(config)

        assert mode == "text_only"
        assert "fully cached Hugging Face repo" in caplog.text


class TestNormalizeModelConfigSidecar:
    def test_text_sidecar_keeps_config_and_restricts_modalities(
        self, tmp_path: Path, _sidecar_ready
    ) -> None:
        config = _gemma4_model_config(
            tmp_path, limit_per_prompt={"image": ImageDummyOptions(count=4)}
        )
        sentinel = config.multimodal_config

        DefaultModelAdapter().normalize_model_config(config)

        assert config.multimodal_config is sentinel
        limits = config.multimodal_config.limit_per_prompt
        assert limits["image"].count == 4
        assert "video" not in limits
        assert (
            isinstance(limits["audio"], AudioDummyOptions)
            and limits["audio"].count == 0
        )

    def test_prefix_lm_checkpoint_refuses_video(
        self, tmp_path: Path, _sidecar_ready
    ) -> None:
        config = _gemma4_model_config(tmp_path)
        config.is_mm_prefix_lm = True

        DefaultModelAdapter().normalize_model_config(config)

        limits = config.multimodal_config.limit_per_prompt
        assert (
            isinstance(limits["video"], VideoDummyOptions)
            and limits["video"].count == 0
        )

    def test_audio_stays_enabled_with_an_audio_encoder(
        self, tmp_path: Path, _sidecar_ready
    ) -> None:
        config = _gemma4_model_config(tmp_path)
        config.hf_config.audio_config = SimpleNamespace(hidden_size=1024)

        DefaultModelAdapter().normalize_model_config(config)

        limits = config.multimodal_config.limit_per_prompt
        assert "audio" not in limits
        assert "video" not in limits

    def test_restriction_is_idempotent_and_warns_on_override(
        self, tmp_path: Path, _sidecar_ready, caplog
    ) -> None:
        config = _gemma4_model_config(
            tmp_path, limit_per_prompt={"audio": AudioDummyOptions(count=2)}
        )
        with caplog.at_level("WARNING"):
            DefaultModelAdapter().normalize_model_config(config)
            DefaultModelAdapter().normalize_model_config(config)
        assert config.multimodal_config.limit_per_prompt["audio"].count == 0
        assert caplog.text.count("overriding") == 1

    def test_text_only_clears_config(self, tmp_path: Path, _sidecar_ready) -> None:
        config = _gemma4_model_config(tmp_path)
        DefaultModelAdapter().normalize_model_config(
            config, speculative_config=object()
        )

        assert config.multimodal_config is None


class TestBuildMultimodalAdapterPassesBidirectionalFlag:
    def test_flag_comes_from_text_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import vllm_metal.multimodal.gemma4 as gemma4_pkg

        captured: dict[str, object] = {}

        def _from_loaded(text_model, sidecar, *, bidirectional_attention):
            captured["flag"] = bidirectional_attention
            return SimpleNamespace(text_model=lambda: text_model)

        monkeypatch.setattr(
            gemma4_pkg.Gemma4MultimodalAdapter,
            "from_loaded",
            staticmethod(_from_loaded),
        )
        hf_config = SimpleNamespace(
            model_type="gemma4",
            text_config=SimpleNamespace(use_bidirectional_attention="vision"),
        )
        DefaultModelAdapter().build_multimodal_adapter(
            object(), hf_config, sidecar=object()
        )
        assert captured["flag"] == "vision"

    def test_flag_falls_back_to_top_level_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import vllm_metal.multimodal.gemma4 as gemma4_pkg

        captured: dict[str, object] = {}

        def _from_loaded(text_model, sidecar, *, bidirectional_attention):
            captured["flag"] = bidirectional_attention
            return SimpleNamespace()

        monkeypatch.setattr(
            gemma4_pkg.Gemma4MultimodalAdapter,
            "from_loaded",
            staticmethod(_from_loaded),
        )
        hf_config = SimpleNamespace(model_type="gemma4_text")
        DefaultModelAdapter().build_multimodal_adapter(
            object(), hf_config, sidecar=object()
        )
        assert captured["flag"] is None
