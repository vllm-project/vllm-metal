# SPDX-License-Identifier: Apache-2.0
"""Contract tests for MLX text pooling."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from torch.nn.functional import normalize
from transformers import RobertaConfig as TorchRobertaConfig
from transformers import RobertaForMaskedLM as TorchRobertaForMaskedLM
from transformers import RobertaModel as TorchRobertaModel
from transformers import XLMRobertaConfig as TorchXLMRobertaConfig
from transformers import XLMRobertaForMaskedLM as TorchXLMRobertaForMaskedLM
from transformers import XLMRobertaModel as TorchXLMRobertaModel

pytest.importorskip("vllm", reason="vllm not installed")

from vllm.config import ModelConfig  # noqa: E402
from vllm.multimodal.inputs import (  # noqa: E402
    MultiModalFieldConfig,
    MultiModalKwargsItem,
)
from vllm.pooling_params import LateInteractionParams, PoolingParams  # noqa: E402
from vllm.v1.core.sched.output import NewRequestData  # noqa: E402
from vllm.v1.kv_cache_interface import KVCacheConfig  # noqa: E402

from tests.stub_runner import make_stub_runner  # noqa: E402
from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime  # noqa: E402
from vllm_metal.compat import register_model_compat  # noqa: E402
from vllm_metal.multimodal import MultiModalFeatureSpec, PlaceholderRange  # noqa: E402
from vllm_metal.tensor_bridge import mlx_to_torch  # noqa: E402
from vllm_metal.v1 import model_runner as mr  # noqa: E402
from vllm_metal.v1.model_lifecycle import (  # noqa: E402
    LoadedGenerationModel,
    ModelLifecycle,
)
from vllm_metal.v1.pooling.backends.decoder.factory import (  # noqa: E402
    build_decoder_pooling_backend,
)
from vllm_metal.v1.pooling.backends.decoder.models.d3 import (  # noqa: E402
    D3ReadoutPooler,
)
from vllm_metal.v1.pooling.backends.decoder.models.qwen3 import (  # noqa: E402
    Qwen3RerankerPooler,
)
from vllm_metal.v1.pooling.backends.decoder.runtime import (  # noqa: E402
    DecoderModelView,
    MetalDecoderPoolingBackend,
    StepTokenClassifyPooler,
    is_embed_pooling_architecture,
)
from vllm_metal.v1.pooling.backends.encoder.factory import (  # noqa: E402
    load_encoder_pooling_backend,
    supports_encoder_pooling_backend,
)
from vllm_metal.v1.pooling.backends.encoder.models import loading  # noqa: E402
from vllm_metal.v1.pooling.backends.encoder.models.embedding_gemma2 import (  # noqa: E402
    load_embedding_gemma2_backend,
)
from vllm_metal.v1.pooling.backends.encoder.models.xlm_roberta import (  # noqa: E402
    load_xlm_roberta_backend,
)
from vllm_metal.v1.pooling.backends.encoder.runtime import (  # noqa: E402
    MetalEncoderPoolingBackend,
)
from vllm_metal.v1.pooling.contract import (  # noqa: E402
    DecoderPoolingSpan,
    LoadedEncoderBackend,
    PoolingCapabilities,
)
from vllm_metal.v1.pooling.validation import PoolingConfigView  # noqa: E402


class _SequenceModel:
    def __init__(self, *, bad_shape: bool = False) -> None:
        self.bad_shape = bad_shape

    def __call__(self, input_ids, cache=None):
        if self.bad_shape:
            return mx.array([[1.0, 2.0]], dtype=mx.float32)

        token_ids = np.array(input_ids).reshape(-1).tolist()
        rows = [[float(tok), float(tok + 1), 1.0] for tok in token_ids]
        return mx.array([rows], dtype=mx.float32)


class _TiedEmbedding:
    def as_linear(self, vector):
        logits = mx.zeros((8,), dtype=mx.float32)
        return mx.concatenate(
            [
                mx.stack([vector[0], vector[0] * 2.0]),
                logits[2:],
            ]
        )


class _UntiedLmHead:
    def __call__(self, vector):
        logits = mx.zeros((8,), dtype=mx.float32)
        return mx.concatenate(
            [
                mx.stack([vector[0] * 0.0, vector[0] + 10.0]),
                logits[2:],
            ]
        )


class _BadTiedEmbedding:
    def as_linear(self, vector):
        return mx.zeros((2, 2), dtype=mx.float32)


class _ClassifierSequenceModel(_SequenceModel):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = _TiedEmbedding()


class _BadClassifierSequenceModel(_SequenceModel):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = _BadTiedEmbedding()


class _RecordingSequenceModel(_SequenceModel):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def __call__(self, input_ids, cache=None):
        self.calls += 1
        return super().__call__(input_ids, cache=cache)


class _NonArraySequenceModel:
    def __call__(self, input_ids, cache=None):
        del input_ids, cache
        return object()


class _EncoderModel:
    def __call__(self, input_ids, attention_mask):
        del attention_mask
        rows = []
        for row in np.array(input_ids).tolist():
            rows.append([[float(tok), float(tok + 1), 1.0] for tok in row])
        return mx.array(rows, dtype=mx.float32)


class _PoolingModel:
    def __init__(self, sequence_model: object | None = None) -> None:
        self.model = sequence_model or _SequenceModel()


class _UntiedClassifierModel(_PoolingModel):
    def __init__(self) -> None:
        super().__init__(_ClassifierSequenceModel())
        self.args = SimpleNamespace(tie_word_embeddings=False)
        self.lm_head = _UntiedLmHead()


class _ClassifierTokenizer:
    def convert_tokens_to_ids(self, token: str) -> int | None:
        return {"no": 0, "yes": 1}.get(token)

    def encode(self, token: str, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        token_id = self.convert_tokens_to_ids(token)
        return [] if token_id is None else [token_id]


class _HFConfig(SimpleNamespace):
    def to_dict(self):
        return vars(self).copy()


def _hf_config(**overrides):
    values = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
    }
    values.update(overrides)
    return _HFConfig(**values)


def _qwen3_reranker_hf_config(**overrides):
    values = {
        "architectures": ["Qwen3ForSequenceClassification"],
        "classifier_from_token": ["no", "yes"],
        "is_original_qwen3_reranker": True,
        "num_labels": 1,
        "tie_word_embeddings": True,
    }
    values.update(overrides)
    return _hf_config(**values)


def _pooler_config(**overrides):
    values = {
        "task": None,
        "pooling_type": None,
        "seq_pooling_type": "LAST",
        "tok_pooling_type": "ALL",
        "enable_chunked_processing": False,
        "logit_mean": None,
        "logit_sigma": None,
        "use_activation": None,
        "dimensions": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _pooling_model_config(**overrides):
    values = {
        "runner_type": "pooling",
        "multimodal_config": None,
        "served_model_name": "stub-pooling-model",
        "model": "stub-pooling-model",
        "dtype": torch.float16,
        "hf_config": _hf_config(),
        "is_multimodal_model": False,
        "pooler_config": _pooler_config(),
        "quantization": None,
        "trust_remote_code": False,
        "revision": None,
        "tokenizer": "stub-pooling-model",
        "tokenizer_revision": None,
        "tokenizer_mode": "auto",
        "get_head_size": lambda: 128,
        "is_hybrid": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _classification_model_config(**overrides):
    values = {
        "hf_config": _qwen3_reranker_hf_config(),
        "pooler_config": _pooler_config(),
    }
    values.update(overrides)
    return _pooling_model_config(**values)


def _encoder_model_config(**overrides):
    values = {
        "hf_config": _hf_config(
            architectures=["XLMRobertaModel"],
            model_type="xlm-roberta",
        ),
        "pooler_config": _pooler_config(seq_pooling_type="CLS"),
    }
    values.update(overrides)
    return _pooling_model_config(**values)


def _bge_m3_model_config(**overrides):
    values = {
        "hf_config": _hf_config(
            architectures=["BgeM3EmbeddingModel"],
            model_type="xlm-roberta",
        ),
        "pooler_config": _pooler_config(seq_pooling_type="CLS"),
    }
    values.update(overrides)
    return _pooling_model_config(**values)


def _tiny_encoder_config(model_type="xlm-roberta"):
    config_cls = (
        TorchRobertaConfig if model_type == "roberta" else TorchXLMRobertaConfig
    )
    return config_cls(
        vocab_size=17,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=16,
        type_vocab_size=1,
        layer_norm_eps=1e-5,
        pad_token_id=1,
        hidden_act="gelu",
    )


def _save_tiny_encoder_checkpoint(
    tmp_path,
    architecture: str | None = None,
    *,
    model_type="xlm-roberta",
    pytorch_weights=False,
):
    torch_config = _tiny_encoder_config(model_type)
    model_cls = TorchRobertaModel if model_type == "roberta" else TorchXLMRobertaModel
    transformers_model = model_cls(torch_config).eval()
    if pytorch_weights:
        torch.save(transformers_model.state_dict(), tmp_path / "pytorch_model.bin")
    else:
        transformers_model.save_pretrained(tmp_path, safe_serialization=True)
    if architecture is not None:
        torch_config.architectures = [architecture]
    return torch_config, transformers_model


def _save_bge_m3_sparse_head(tmp_path, hidden_size: int) -> torch.nn.Linear:
    sparse_linear = torch.nn.Linear(hidden_size, 1)
    torch.save(sparse_linear.state_dict(), tmp_path / "sparse_linear.pt")
    return sparse_linear


def _make_runner(
    *,
    paged: bool = True,
    model: object | None = None,
    model_config: object | None = None,
    tokenizer: object | None = None,
):
    return make_stub_runner(
        model=model or _PoolingModel(),
        model_config=model_config or _pooling_model_config(),
        tokenizer=tokenizer,
        _paged_attention_runtime=(
            SDPAPagedAttentionRuntime(block_size=4, dtype=mx.float32) if paged else None
        ),
        block_size=4,
        num_layers=1,
    )


def _pooling_params(task: str | None = None, **overrides) -> PoolingParams:
    return PoolingParams(task=task, **overrides)


def _new_req(
    req_id: str,
    token_ids: list[int],
    *,
    task: str | None = None,
    num_computed_tokens: int = 0,
    block_ids: list[int] | None = None,
    pooling_params: PoolingParams | None = None,
) -> NewRequestData:
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=token_ids,
        prefill_token_ids=token_ids,
        mm_features=[],
        sampling_params=None,
        pooling_params=pooling_params or _pooling_params(task),
        block_ids=(block_ids or [0, 1],),
        num_computed_tokens=num_computed_tokens,
        lora_request=None,
        prompt_embeds=None,
    )


def _cached_req_data(req_ids: list[str], num_computed_tokens: list[int]):
    return SimpleNamespace(
        req_ids=req_ids,
        new_token_ids=[],
        new_block_ids=[None] * len(req_ids),
        num_computed_tokens=num_computed_tokens,
        num_output_tokens=[0] * len(req_ids),
    )


def _scheduler_output(
    *,
    new_reqs: list[NewRequestData] | None = None,
    cached_req_ids: list[str] | None = None,
    cached_num_computed_tokens: list[int] | None = None,
    num_scheduled_tokens: dict[str, int] | None = None,
):
    new_reqs = new_reqs or []
    cached_req_ids = cached_req_ids or []
    if num_scheduled_tokens is None:
        num_scheduled_tokens = {
            req.req_id: len(req.prompt_token_ids or []) - req.num_computed_tokens
            for req in new_reqs
        }
        num_scheduled_tokens.update(dict.fromkeys(cached_req_ids, 1))

    return SimpleNamespace(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=_cached_req_data(
            cached_req_ids,
            cached_num_computed_tokens or [0] * len(cached_req_ids),
        ),
        num_scheduled_tokens=num_scheduled_tokens,
        total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
        scheduled_spec_decode_tokens={},
        kv_cache_block_copies=None,
        new_block_ids_to_zero=None,
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        preempted_req_ids=set(),
        has_structured_output_requests=False,
    )


def _expected_embedding(token_id: int, dimensions: int | None = None) -> torch.Tensor:
    vector = torch.tensor([float(token_id), float(token_id + 1), 1.0])[:dimensions]
    return vector / vector.norm()


def _assert_embedding(
    tensor: torch.Tensor | None, token_id: int, dimensions: int | None = None
) -> None:
    assert tensor is not None
    assert tensor.device.type == "cpu"
    assert tensor.shape == (3 if dimensions is None else dimensions,)
    assert torch.allclose(tensor, _expected_embedding(token_id, dimensions), atol=1e-6)


def _expected_score(token_id: int, *, activated: bool = True) -> torch.Tensor:
    raw = torch.tensor([float(token_id)])
    return torch.sigmoid(raw) if activated else raw


def _assert_score(
    tensor: torch.Tensor | None,
    token_id: int,
    *,
    activated: bool = True,
) -> None:
    assert tensor is not None
    assert tensor.device.type == "cpu"
    assert tensor.shape == (1,)
    assert torch.allclose(tensor, _expected_score(token_id, activated=activated))


def _execute_pooling(runner, sched):
    out = runner.execute_model(sched)
    assert out is not None
    return out


class TestEmbedPoolingArchitecture:
    def test_accepts_embedding_architectures(self) -> None:
        assert is_embed_pooling_architecture(["Qwen3ForCausalLM"]) is True
        assert is_embed_pooling_architecture(["Qwen3EmbeddingModel"]) is True

    def test_rejects_pooling_classify_architectures(self) -> None:
        # Qwen3 reranker classify reads lm_head; it is not an embedding arch.
        assert (
            is_embed_pooling_architecture(["Qwen3ForSequenceClassification"]) is False
        )

    def test_rejects_empty_architectures(self) -> None:
        assert is_embed_pooling_architecture([]) is False


class TestMetalPoolingCapabilities:
    def test_supported_worker_tasks_for_last_text_embedding_model(self) -> None:
        runner = _make_runner()

        assert runner.supported_worker_tasks() == ("embed",)

    @pytest.mark.parametrize("classify", [False, True])
    def test_only_reranking_loads_the_configured_tokenizer(self, classify) -> None:
        config = (_classification_model_config if classify else _pooling_model_config)(
            tokenizer="custom-tokenizer",
            tokenizer_revision="tokenizer-revision",
            trust_remote_code=True,
        )
        with patch(
            "vllm_metal.v1.pooling.backends.decoder.models.qwen3.cached_get_tokenizer",
            return_value=_ClassifierTokenizer(),
        ) as load_tokenizer:
            runner = _make_runner(
                model=_PoolingModel(_ClassifierSequenceModel()), model_config=config
            )
        assert runner.supported_worker_tasks() == (
            ("classify",) if classify else ("embed",)
        )
        if classify:
            load_tokenizer.assert_called_once_with(
                "custom-tokenizer",
                runner_type="pooling",
                tokenizer_mode="auto",
                revision="tokenizer-revision",
                trust_remote_code=True,
            )
        else:
            load_tokenizer.assert_not_called()

    def test_supported_worker_tasks_rejects_incompatible_pooling_model(self) -> None:
        runner = make_stub_runner(
            model=object(),
            model_config=_pooling_model_config(),
        )

        assert runner.supported_worker_tasks() == ()

    def test_supported_worker_tasks_for_qwen3_reranker_classify_model(self) -> None:
        runner = _make_runner(
            model=_PoolingModel(_ClassifierSequenceModel()),
            model_config=_classification_model_config(),
            tokenizer=_ClassifierTokenizer(),
        )

        assert runner.supported_worker_tasks() == ("classify",)

    def test_supported_worker_tasks_for_encoder_embedding_model_without_paged_attention(
        self,
    ) -> None:
        runner = _make_runner(
            paged=False,
            model_config=_encoder_model_config(),
        )
        runner._pooling_backend = MetalEncoderPoolingBackend(
            PoolingConfigView(runner.model_config),
            _EncoderModel(),
        )

        assert runner.supported_worker_tasks() == ("embed",)

    def test_supported_worker_tasks_for_untied_qwen3_reranker_model(self) -> None:
        runner = _make_runner(
            model=_UntiedClassifierModel(),
            model_config=_classification_model_config(
                hf_config=_qwen3_reranker_hf_config(tie_word_embeddings=False)
            ),
            tokenizer=_ClassifierTokenizer(),
        )

        assert runner.supported_worker_tasks() == ("classify",)

    @pytest.mark.parametrize(
        ("model", "model_config", "tokenizer"),
        [
            (
                _PoolingModel(_ClassifierSequenceModel()),
                _classification_model_config(
                    hf_config=_qwen3_reranker_hf_config(
                        classifier_from_token=["no", "maybe"],
                    )
                ),
                _ClassifierTokenizer(),
            ),
            (
                _PoolingModel(_ClassifierSequenceModel()),
                _classification_model_config(
                    hf_config=_qwen3_reranker_hf_config(
                        is_original_qwen3_reranker=False,
                    )
                ),
                _ClassifierTokenizer(),
            ),
            (
                _PoolingModel(_ClassifierSequenceModel()),
                _classification_model_config(
                    hf_config=_qwen3_reranker_hf_config(tie_word_embeddings=False)
                ),
                _ClassifierTokenizer(),
            ),
            (
                _PoolingModel(_ClassifierSequenceModel()),
                _classification_model_config(
                    hf_config=_qwen3_reranker_hf_config(tie_word_embeddings=None)
                ),
                _ClassifierTokenizer(),
            ),
            (
                SimpleNamespace(
                    model=_ClassifierSequenceModel(),
                    lm_head=_UntiedLmHead(),
                ),
                _classification_model_config(
                    hf_config=_qwen3_reranker_hf_config(tie_word_embeddings=None)
                ),
                _ClassifierTokenizer(),
            ),
            (
                _PoolingModel(_SequenceModel()),
                _classification_model_config(),
                _ClassifierTokenizer(),
            ),
            (
                _PoolingModel(_ClassifierSequenceModel()),
                _classification_model_config(),
                object(),
            ),
        ],
    )
    def test_supported_worker_tasks_rejects_incomplete_qwen3_reranker_contract(
        self,
        model: object,
        model_config: object,
        tokenizer: object,
    ) -> None:
        runner = _make_runner(
            model=model,
            model_config=model_config,
            tokenizer=tokenizer,
        )

        assert runner.supported_worker_tasks() == ()

    def test_supported_worker_tasks_requires_initialized_pooling_runtime(self) -> None:
        runner = _make_runner(paged=False)

        assert runner.supported_worker_tasks() == ()

    def test_supported_worker_tasks_uses_backend_paged_capability(self) -> None:
        class _NoPagedBackend:
            capabilities = PoolingCapabilities(
                execution_kind="encoder",
                requires_paged_attention=False,
                uses_kv_cache=False,
                supports_chunked_requests=False,
            )

            def supported_tasks(self):
                return ("embed",)

            def validate_params(self, pooling_params):
                del pooling_params

            def profile_forward(self, input_ids):
                return input_ids

        runner = _make_runner(paged=False)
        runner._pooling_backend = _NoPagedBackend()

        assert runner.supported_worker_tasks() == ("embed",)

    def test_supported_worker_tasks_preserves_generation(self) -> None:
        gen_runner = make_stub_runner(
            model_config=SimpleNamespace(runner_type="generate")
        )

        assert gen_runner.supported_worker_tasks() == ("generate",)

    def test_encoder_pooling_reports_empty_kv_spec(self) -> None:
        runner = _make_runner(
            paged=False,
            model_config=_encoder_model_config(),
        )
        runner._pooling_backend = MetalEncoderPoolingBackend(
            PoolingConfigView(runner.model_config),
            _EncoderModel(),
        )

        assert runner.scheduler_memory_reporting_mode() == ("pooling_no_kv")
        assert runner.get_kv_cache_layer_configs() == {}
        runner.initialize_kv_cache(
            KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[])
        )

    def test_load_model_installs_pooling_backend_after_lora_setup(self) -> None:
        events: list[str] = []
        runner = _make_runner()
        runner._pooling_backend = None
        lifecycle = ModelLifecycle(runner, runner._model_adapter)
        runner._model_lifecycle = lifecycle
        runner.metal_config = SimpleNamespace()
        runner.scheduler_config = SimpleNamespace(
            max_num_seqs=1,
            max_num_batched_tokens=1,
        )
        runner.kv_cache_dtype = None
        loaded = LoadedGenerationModel(
            model=runner.model,
            model_args={},
        )

        def setup_lora(**kwargs) -> None:
            del kwargs
            events.append("lora")
            assert runner._pooling_backend is None

        with (
            patch.object(lifecycle, "_load_generation", return_value=loaded),
            patch.object(lifecycle, "_install_generation_model"),
            patch.object(lifecycle, "resolve_model_dims"),
            patch.object(lifecycle, "_install_runtime_extensions"),
        ):
            runner._lora = SimpleNamespace(enabled=False, setup=setup_lora)
            runner.load_model()

        assert events == ["lora"]
        assert runner._pooling_backend is not None
        assert runner._pooling_backend.supported_tasks() == ("embed",)

    def test_load_model_installs_encoder_backend_without_generation_extensions(
        self,
    ) -> None:
        runner = _make_runner(
            paged=False,
            model_config=_encoder_model_config(),
        )
        runner._pooling_backend = None
        pooling_backend = MetalEncoderPoolingBackend(
            PoolingConfigView(runner.model_config),
            _EncoderModel(),
        )
        lifecycle = ModelLifecycle(runner, runner._model_adapter)
        runner._model_lifecycle = lifecycle
        loaded = LoadedEncoderBackend(
            model=SimpleNamespace(config=SimpleNamespace(vocab_size=16)),
            model_args={"vocab_size": 16},
            pooling_backend=pooling_backend,
        )

        with (
            patch.object(lifecycle, "_load_encoder_pooling", return_value=loaded),
            patch.object(lifecycle, "resolve_model_dims") as resolve_dims,
            patch.object(lifecycle, "_install_runtime_extensions") as extensions,
        ):
            runner.load_model()

        assert runner._pooling_backend is pooling_backend
        resolve_dims.assert_not_called()
        extensions.assert_not_called()

    def test_duplicate_supported_pooler_tasks_fail_at_backend_construction(
        self,
    ) -> None:
        class _SupportedEmbedPooler:
            task = "embed"

            def is_supported(self) -> bool:
                return True

            def pool_one(self, hidden_states, span):
                del hidden_states, span
                return torch.zeros((1,), dtype=torch.float32)

        config = PoolingConfigView(_pooling_model_config())
        model_view = DecoderModelView(_PoolingModel())

        with pytest.raises(RuntimeError, match="multiple supported poolers"):
            MetalDecoderPoolingBackend(
                config,
                model_view,
                (_SupportedEmbedPooler(), _SupportedEmbedPooler()),
            )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("length", [7, 515])
    def test_embedding_gemma2_checkpoint_preserves_projected_mean_embeddings(
        self, tmp_path, dtype, length
    ) -> None:
        """Load only text from a full checkpoint and match HF pooled embeddings."""
        hf = pytest.importorskip("transformers.models.embedding_gemma2")
        torch.manual_seed(0)
        text_config = hf.EmbeddingGemma2TextConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=4,
            global_head_dim=8,
            num_global_key_value_heads=1,
            hidden_size_per_layer_input=8,
            embedding_dim=12,
        )
        config = hf.EmbeddingGemma2Config(
            text_config=text_config,
            vision_config={
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 4,
                "patch_size": 2,
                "position_embedding_size": 16,
            },
            audio_config={
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "subsampling_conv_channels": [4, 2],
                "output_proj_dims": 8,
            },
        )
        reference = hf.EmbeddingGemma2Model(config).to(dtype).eval()
        reference.save_pretrained(tmp_path)
        assert reference.vision_tower is not None
        assert reference.audio_tower is not None
        model_config = _encoder_model_config(
            model=str(tmp_path),
            hf_config=config,
            dtype=dtype,
            pooler_config=_pooler_config(seq_pooling_type="MEAN"),
            is_matryoshka=True,
            matryoshka_dimensions=None,
            embedding_size=text_config.embedding_dim,
        )
        backend = load_encoder_pooling_backend(model_config)
        assert supports_encoder_pooling_backend(model_config)
        assert backend.model.model.vision_tower is None
        assert backend.model.model.audio_tower is None
        assert backend.model_args["vocab_size"] == text_config.vocab_size

        ids = torch.randint(3, text_config.vocab_size, (2, length))
        ids[1, -3:] = 0
        mask = (ids != 0).long()
        with torch.no_grad():
            expected = reference(input_ids=ids, attention_mask=mask).last_hidden_state
        actual = backend.pooling_backend.forward_padded(
            mx.array(ids.numpy()), mx.array(mask.numpy())
        )
        # BF16 CPU and Metal kernels can differ by a few rounding steps.
        tolerance = 1e-5 if dtype == torch.float32 else 1e-2
        torch.testing.assert_close(
            mlx_to_torch(actual.astype(mx.float32), device="cpu"),
            expected.float(),
            atol=tolerance,
            rtol=tolerance,
        )
        for dimensions in (None, 6):
            params = _pooling_params(task="embed", dimensions=dimensions)
            params.verify(model_config)
            requests = [
                _new_req(str(i), row[valid.bool()].tolist(), pooling_params=params)
                for i, (row, valid) in enumerate(zip(ids, mask, strict=True))
            ]
            outputs = backend.pooling_backend.pool_scheduler_output(
                _scheduler_output(new_reqs=requests), model_config
            )
            assert [output.req_id for output in outputs] == ["0", "1"]
            for i, output in enumerate(outputs):
                vector = expected[i, mask[i].bool(), :dimensions].float().mean(0)
                torch.testing.assert_close(
                    output.pooler_output,
                    normalize(vector, dim=0),
                    atol=1e-5 if dtype == torch.float32 else 1e-2,
                    rtol=1e-5 if dtype == torch.float32 else 1e-2,
                )
                assert (
                    torch.nn.functional.cosine_similarity(
                        output.pooler_output, vector, dim=0
                    )
                    > 0.9998
                )

    @pytest.mark.parametrize("modality", ["image", "audio", "video"])
    def test_embedding_gemma2_multimodal_matches_hf_and_reuses_cached_features(
        self, tmp_path, modality
    ) -> None:
        hf = pytest.importorskip("transformers.models.embedding_gemma2")
        torch.manual_seed(1)
        config = hf.EmbeddingGemma2Config(
            image_token_id=28,
            audio_token_id=29,
            video_token_id=30,
            text_config=hf.EmbeddingGemma2TextConfig(
                vocab_size=32,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=4,
                global_head_dim=8,
                num_global_key_value_heads=1,
                hidden_size_per_layer_input=8,
                embedding_dim=12,
            ),
            vision_config={
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 4,
                "patch_size": 2,
                "position_embedding_size": 16,
            },
            audio_config={
                "hidden_size": 8,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "subsampling_conv_channels": [128, 2],
                "output_proj_dims": 8,
            },
        )
        reference = hf.EmbeddingGemma2Model(config).eval()
        reference.save_pretrained(tmp_path)
        model_config = _encoder_model_config(
            model=str(tmp_path),
            hf_config=config,
            dtype=torch.float32,
            multimodal_config=SimpleNamespace(),
            pooler_config=_pooler_config(seq_pooling_type="MEAN"),
        )
        backend = load_encoder_pooling_backend(model_config).pooling_backend
        assert backend.supported_tasks() == ("embed",)

        positions = torch.tensor([[x, y] for y in range(3) for x in range(3)])
        pixels = torch.randn(2, 9, 12)
        if modality == "image":
            fields = {
                "pixel_values": pixels[0],
                "pixel_position_ids": positions,
            }
            inputs = {
                "pixel_values": pixels[:1],
                "image_position_ids": positions[None],
            }
            count, token = 1, config.image_token_id
        elif modality == "video":
            fields = {
                "pixel_values_videos": pixels,
                "pixel_position_ids_videos": positions.repeat(2, 1, 1),
            }
            inputs = {
                "pixel_values_videos": pixels,
                "video_position_ids": positions.repeat(2, 1, 1),
                "num_frames_per_video": torch.tensor([2]),
            }
            count, token = 2, config.video_token_id
        else:
            audio = torch.randn(32, 128)
            audio_mask = torch.ones(32, dtype=torch.bool)
            audio_mask[-8:] = False
            fields = {
                "input_features_padded": audio,
                "input_features_mask": audio_mask,
            }
            inputs = {
                "input_features": audio[None],
                "input_features_mask": audio_mask[None],
            }
            with torch.no_grad():
                count = int(reference.get_audio_features(**inputs).attention_mask.sum())
            token = config.audio_token_id

        field = MultiModalFieldConfig.batched(modality)
        data = MultiModalKwargsItem(
            {
                key: field.build_elems(key, value[None])[0]
                for key, value in fields.items()
            }
        )
        feature = MultiModalFeatureSpec(
            modality=modality,
            data=data,
            identifier="media",
            mm_position=PlaceholderRange(
                offset=1,
                length=count + 2,
                is_embed=torch.tensor([False] + [True] * count + [False]),
            ),
        )
        ids = [1, 2] + [token] * count + [3, 4]
        request = _new_req("first", ids)
        request.mm_features = [feature]
        scheduled = _scheduler_output(new_reqs=[request])
        scheduled.scheduled_encoder_inputs = {"first": [0]}
        with torch.no_grad():
            hidden = reference(
                input_ids=torch.tensor([ids]), **inputs
            ).last_hidden_state
            expected = normalize(hidden[0].mean(dim=0), dim=0)
        first = backend.pool_scheduler_output(scheduled, model_config)[0].pooler_output
        torch.testing.assert_close(first, expected, atol=2e-4, rtol=2e-4)

        cached_request = _new_req("second", ids)
        cached_request.mm_features = [
            MultiModalFeatureSpec(
                modality=modality,
                data=None,
                identifier="media",
                mm_position=feature.mm_position,
            )
        ]
        second = backend.pool_scheduler_output(
            _scheduler_output(new_reqs=[cached_request]), model_config
        )[0].pooler_output
        torch.testing.assert_close(second, first)
        evicted = _scheduler_output(new_reqs=[cached_request])
        evicted.free_encoder_mm_hashes = ["media"]
        with pytest.raises(RuntimeError, match="Encoder cache missing"):
            backend.pool_scheduler_output(evicted, model_config)

        backend.pool_scheduler_output(scheduled, model_config)
        runner = _make_runner(paged=False, model_config=model_config)
        runner._pooling_backend = backend
        runner.reset_encoder_cache()
        with pytest.raises(RuntimeError, match="Encoder cache missing"):
            backend.pool_scheduler_output(
                _scheduler_output(new_reqs=[cached_request]), model_config
            )
        reencoded = backend.pool_scheduler_output(scheduled, model_config)[0]
        torch.testing.assert_close(reencoded.pooler_output, first)

    @pytest.mark.parametrize("quantization", ["mlx", None])
    def test_embedding_gemma2_rejects_quantization_before_loading(self, quantization):
        config = _encoder_model_config(
            hf_config=_hf_config(
                model_type="embedding_gemma2",
                quantization_config={} if quantization else {"bits": 4},
            ),
            quantization=quantization,
        )
        with pytest.raises(NotImplementedError, match="does not support quantization"):
            load_embedding_gemma2_backend(config)

    def test_encoder_loads_only_shards_named_in_the_index(self, tmp_path):
        shards = {"query": "model-part.safetensors", "key": "layers-part.safetensors"}
        for name, filename in shards.items():
            mx.save_safetensors(str(tmp_path / filename), {name: mx.ones((1,))})
        mx.save_safetensors(
            str(tmp_path / "model-extra.safetensors"), {"extra": mx.zeros((1,))}
        )
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": shards})
        )

        assert set(loading.load_encoder_weights(tmp_path)) == set(shards)

    def test_encoder_download_uses_requested_cache_and_pins_weights_to_config_commit(
        self, tmp_path
    ):
        download_dir = str(tmp_path)
        snapshot = tmp_path / ("a" * 40)
        snapshot.mkdir()
        hf_config, _ = _save_tiny_encoder_checkpoint(snapshot, pytorch_weights=True)
        config = _encoder_model_config(
            model="org/encoder", revision="main", hf_config=hf_config
        )
        runner = _make_runner(paged=False, model_config=config)
        runner.vllm_config.load_config.download_dir = download_dir

        with (
            patch(
                "huggingface_hub.snapshot_download", return_value=str(snapshot)
            ) as metadata,
            patch(
                "vllm.model_executor.model_loader.weight_utils.download_weights_from_hf",
                return_value=str(snapshot),
            ) as download,
        ):
            backend = ModelLifecycle(
                runner, runner._model_adapter
            )._load_encoder_pooling()

        metadata.assert_called_once_with(
            repo_id="org/encoder",
            revision="main",
            cache_dir=download_dir,
            token=None,
            local_files_only=False,
            ignore_patterns=None,
            allow_patterns=["config.json", "sparse_linear.pt"],
        )
        download.assert_called_once_with(
            "org/encoder",
            cache_dir=download_dir,
            revision=snapshot.name,
            allow_patterns=["*.safetensors", "pytorch_model*.bin"],
        )
        assert backend is not None

    @pytest.mark.parametrize("model_type", ["xlm-roberta", "roberta"])
    @pytest.mark.parametrize("pooling_type", ["CLS", "LAST", "MEAN"])
    @pytest.mark.parametrize("dimensions", [None, 4])
    def test_encoder_checkpoint_preserves_loading_and_pooling_contract(
        self,
        tmp_path,
        dimensions,
        pooling_type,
        model_type,
    ) -> None:
        torch.manual_seed(0)
        torch_config, transformers_model = _save_tiny_encoder_checkpoint(
            tmp_path, model_type=model_type
        )

        model_config = _encoder_model_config(
            model=str(tmp_path),
            trust_remote_code=True,
            tokenizer="custom-tokenizer",
            tokenizer_revision="tokenizer-revision",
            hf_config=torch_config,
            dtype=torch.float32,
            pooler_config=_pooler_config(
                seq_pooling_type=pooling_type, dimensions=dimensions
            ),
            is_matryoshka=True,
            matryoshka_dimensions=None,
            embedding_size=torch_config.hidden_size,
        )

        with patch("transformers.AutoTokenizer.from_pretrained") as load_tokenizer:
            loaded_backend = load_xlm_roberta_backend(model_config)

        input_ids = torch.tensor(
            [
                [0, 5, 6, 2, 1],
                [0, 7, 2, 1, 1],
            ],
            dtype=torch.long,
        )
        attention_mask = (input_ids != torch_config.pad_token_id).to(torch.long)
        with torch.no_grad():
            expected_hidden = transformers_model(
                input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state

        actual_hidden = loaded_backend.pooling_backend.forward_padded(
            mx.array(input_ids.numpy(), dtype=mx.int32),
            mx.array(attention_mask.numpy(), dtype=mx.int32),
        )
        actual_hidden_torch = mlx_to_torch(
            actual_hidden.astype(mx.float32),
            device="cpu",
        )

        assert loaded_backend.model_args["hidden_size"] == torch_config.hidden_size
        assert torch.allclose(
            actual_hidden_torch,
            expected_hidden,
            atol=1e-5,
            rtol=1e-5,
        )

        pooling_params = _pooling_params(task="embed")
        pooling_params.verify(model_config)
        request = _new_req("req-0", [0, 5, 6, 2], pooling_params=pooling_params)
        outputs = loaded_backend.pooling_backend.pool_scheduler_output(
            _scheduler_output(new_reqs=[request]),
            model_config,
        )
        expected_tokens = expected_hidden[0, :4, :dimensions].float()
        expected_pooled = (
            expected_tokens.mean(dim=0)
            if pooling_type == "MEAN"
            else expected_tokens[-1 if pooling_type == "LAST" else 0]
        )
        expected_embedding = normalize(expected_pooled, dim=0)

        assert len(outputs) == 1
        assert torch.allclose(
            outputs[0].pooler_output,
            expected_embedding,
            atol=1e-5,
            rtol=1e-5,
        )
        load_tokenizer.assert_not_called()

    @pytest.mark.parametrize("model_type", ["xlm-roberta", "roberta"])
    @pytest.mark.parametrize(
        "torch_dtype,mlx_dtype,atol",
        [
            (torch.float32, mx.float32, 1e-5),
            (torch.float16, mx.float16, 1e-3),
            (torch.bfloat16, mx.bfloat16, 1e-2),
        ],
    )
    def test_encoder_pytorch_checkpoint_preserves_dtype_and_padding(
        self,
        tmp_path,
        model_type,
        torch_dtype,
        mlx_dtype,
        atol,
    ) -> None:
        """The loader/adapter must return hidden states, preserving masked tokens."""
        torch.manual_seed(0)
        config, reference = _save_tiny_encoder_checkpoint(
            tmp_path,
            model_type=model_type,
            pytorch_weights=True,
        )
        model_config = _encoder_model_config(
            model=str(tmp_path),
            hf_config=config,
            dtype=torch_dtype,
        )
        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=object(),
        ):
            backend = load_encoder_pooling_backend(model_config).pooling_backend
        ids = torch.tensor([[0, 5, 6, 2, 1, 1], [1, 1, 0, 7, 8, 2]])
        mask = ids != config.pad_token_id
        with torch.no_grad():
            expected = reference(ids, attention_mask=mask).last_hidden_state
        actual = backend.forward_padded(mx.array(ids.numpy()), mx.array(mask.numpy()))
        assert actual.dtype == mlx_dtype
        actual_numpy = np.array(actual.astype(mx.float32))
        np.testing.assert_allclose(actual_numpy, expected.numpy(), atol=atol, rtol=atol)
        for row in range(2):
            unpadded = mx.array(ids[row, mask[row]].numpy()[None])
            hidden = backend.profile_forward(unpadded)
            np.testing.assert_allclose(
                actual_numpy[row, mask[row].numpy()],
                np.array(hidden[0].astype(mx.float32)),
                atol=atol,
                rtol=atol,
            )

    @pytest.mark.parametrize(
        "invalid_weights,error",
        [
            ("missing", "Missing .* parameters"),
            ("unexpected", "parameters not in model"),
        ],
    )
    def test_encoder_loader_rejects_incomplete_or_extra_weights(
        self,
        tmp_path,
        invalid_weights,
        error,
    ) -> None:
        config, reference = _save_tiny_encoder_checkpoint(
            tmp_path, pytorch_weights=True
        )
        weights = reference.state_dict()
        if invalid_weights == "missing":
            del weights["embeddings.word_embeddings.weight"]
        else:
            weights["unexpected.weight"] = torch.ones(1)
        torch.save(weights, tmp_path / "pytorch_model.bin")
        model_config = _encoder_model_config(model=str(tmp_path), hf_config=config)
        with pytest.raises(ValueError, match=error):
            load_xlm_roberta_backend(model_config)

    def test_xlm_roberta_loader_rejects_quantization_before_download(self) -> None:
        model_config = _encoder_model_config(
            model="missing-xlm-roberta-model",
            hf_config=TorchXLMRobertaConfig(),
            quantization="awq",
        )

        with pytest.raises(NotImplementedError, match="quantization"):
            load_xlm_roberta_backend(model_config)

    @pytest.mark.parametrize(
        "model_cls", [TorchRobertaForMaskedLM, TorchXLMRobertaForMaskedLM]
    )
    def test_masked_lm_checkpoint_embeds_like_hf(self, tmp_path, model_cls) -> None:
        register_model_compat()
        torch.manual_seed(0)
        config = _tiny_encoder_config(model_cls.config_class.model_type)
        reference = model_cls(config).eval()
        reference.save_pretrained(tmp_path)
        (tmp_path / "tokenizer_config.json").write_text('{"model_max_length": 14}')

        model_config = ModelConfig(
            model=str(tmp_path), runner="pooling", dtype="float32"
        )
        backend = load_encoder_pooling_backend(model_config).pooling_backend

        # RoBERTa reserves two of the config's 16 positions.
        assert model_config.max_model_len == 14
        token_ids = [0, *range(4, 16), 2]
        request = _new_req("req-0", token_ids, pooling_params=_pooling_params("embed"))
        outputs = backend.pool_scheduler_output(
            _scheduler_output(new_reqs=[request]), model_config
        )
        with torch.no_grad():
            hidden = reference.roberta(torch.tensor([token_ids])).last_hidden_state
        expected = normalize(hidden[0, 0], dim=0)
        torch.testing.assert_close(
            outputs[0].pooler_output, expected, atol=1e-5, rtol=1e-5
        )

    def test_encoder_torch_weight_loader_accepts_bfloat16(self, tmp_path) -> None:
        weight_path = tmp_path / "pytorch_model.bin"
        torch.save(
            {"encoder.layer.weight": torch.ones((2, 2), dtype=torch.bfloat16)},
            weight_path,
        )

        weights = loading.load_encoder_weight_file(weight_path)

        assert weights["encoder.layer.weight"].dtype == mx.bfloat16
        assert weights["encoder.layer.weight"].shape == (2, 2)

    def test_bge_m3_dense_pooling_uses_encoder_backbone(self, tmp_path) -> None:
        torch.manual_seed(0)
        torch_config, transformers_model = _save_tiny_encoder_checkpoint(
            tmp_path,
            "BgeM3EmbeddingModel",
        )
        _save_bge_m3_sparse_head(tmp_path, torch_config.hidden_size)
        model_config = _bge_m3_model_config(
            model=str(tmp_path),
            tokenizer=str(tmp_path),
            hf_config=torch_config,
            dtype=torch.float32,
        )

        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=object(),
        ):
            loaded_backend = load_encoder_pooling_backend(model_config)

        input_ids = torch.tensor([[0, 5, 6, 2]], dtype=torch.long)
        attention_mask = (input_ids != torch_config.pad_token_id).to(torch.long)
        with torch.no_grad():
            expected_hidden = transformers_model(
                input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state
        request = _new_req("req-0", input_ids[0].tolist(), task="embed")

        outputs = loaded_backend.pooling_backend.pool_scheduler_output(
            _scheduler_output(new_reqs=[request]),
            model_config,
        )

        assert len(outputs) == 1
        assert torch.allclose(
            outputs[0].pooler_output,
            normalize(expected_hidden[0, 0].float(), dim=0),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_bge_m3_loader_rejects_missing_sparse_head(self, tmp_path) -> None:
        config, _ = _save_tiny_encoder_checkpoint(tmp_path, "BgeM3EmbeddingModel")
        model_config = _bge_m3_model_config(model=str(tmp_path), hf_config=config)

        with (
            patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=object(),
            ),
            pytest.raises(FileNotFoundError, match="Missing BGE-M3 sparse head"),
        ):
            load_encoder_pooling_backend(model_config)

    @pytest.mark.parametrize("use_activation", [True, False])
    @pytest.mark.parametrize(
        "token_ids,kept_indices",
        [([0, 5, 6, 2], [1, 2]), ([5, 6], [0, 1]), ([0, 2], [])],
    )
    def test_bge_m3_token_classify_uses_sparse_head(
        self,
        tmp_path,
        use_activation,
        token_ids,
        kept_indices,
    ) -> None:
        torch.manual_seed(0)
        torch_config, transformers_model = _save_tiny_encoder_checkpoint(
            tmp_path,
            "BgeM3EmbeddingModel",
        )
        sparse_linear = _save_bge_m3_sparse_head(tmp_path, torch_config.hidden_size)
        if not use_activation:
            # Negative scores make an unwanted ReLU observable.
            with torch.no_grad():
                sparse_linear.bias.fill_(-2.0)
            torch.save(sparse_linear.state_dict(), tmp_path / "sparse_linear.pt")
        model_config = _bge_m3_model_config(
            model=str(tmp_path),
            tokenizer=str(tmp_path),
            hf_config=torch_config,
            dtype=torch.float32,
        )

        with patch(
            "transformers.AutoTokenizer.from_pretrained",
            return_value=object(),
        ):
            loaded_backend = load_encoder_pooling_backend(model_config)

        input_ids = torch.tensor([token_ids], dtype=torch.long)
        attention_mask = (input_ids != torch_config.pad_token_id).to(torch.long)
        with torch.no_grad():
            hidden_states = transformers_model(
                input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state
            expected_scores = sparse_linear(hidden_states[0])
            if use_activation:
                expected_scores = torch.relu(expected_scores)

        request = _new_req(
            "req-0",
            input_ids[0].tolist(),
            pooling_params=_pooling_params(
                task="token_classify",
                requires_token_ids=True,
                use_activation=use_activation,
            ),
        )
        outputs = loaded_backend.pooling_backend.pool_scheduler_output(
            _scheduler_output(new_reqs=[request]),
            model_config,
        )

        assert len(outputs) == 1
        assert outputs[0].pooler_output.device.type == "cpu"
        assert torch.allclose(
            outputs[0].pooler_output,
            expected_scores.squeeze(-1)[kept_indices],
            atol=1e-5,
            rtol=1e-5,
        )


class TestMetalPoolingRunnerOutput:
    @pytest.mark.parametrize("dimensions", [None, 2])
    def test_paged_embed_preserves_request_order(self, dimensions) -> None:
        runner = _make_runner()
        req_b = _new_req(
            "req-b", [4, 5], pooling_params=_pooling_params(dimensions=dimensions)
        )
        req_a = _new_req("req-a", [7, 8, 9])
        sched = _scheduler_output(new_reqs=[req_b, req_a])

        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
        ):
            out = _execute_pooling(runner, sched)

        assert out.req_ids == ["req-b", "req-a"]
        assert out.sampled_token_ids == [[], []]
        assert out.pooler_output is not None
        _assert_embedding(out.pooler_output[0], 5, dimensions)
        _assert_embedding(out.pooler_output[1], 9)

    @pytest.mark.parametrize(
        ("pooling_type", "expected_tokens"),
        [("CLS", (4, 7)), ("MEAN", (5, 8))],
    )
    @pytest.mark.parametrize("dimensions", [None, 2])
    def test_encoder_embed_preserves_request_order_without_paged_attention(
        self,
        dimensions,
        pooling_type,
        expected_tokens,
    ) -> None:
        runner = _make_runner(
            paged=False,
            model_config=_encoder_model_config(
                pooler_config=_pooler_config(seq_pooling_type=pooling_type)
            ),
        )
        runner._pooling_backend = MetalEncoderPoolingBackend(
            PoolingConfigView(runner.model_config),
            _EncoderModel(),
        )
        req_b = _new_req(
            "req-b", [4, 6], pooling_params=_pooling_params(dimensions=dimensions)
        )
        req_a = _new_req("req-a", [7, 8, 9])

        with patch("vllm_metal.v1.model_runner.prepare_grouped") as prepare:
            out = _execute_pooling(runner, _scheduler_output(new_reqs=[req_b, req_a]))

        prepare.assert_not_called()
        assert out.req_ids == ["req-b", "req-a"]
        assert out.sampled_token_ids == [[], []]
        assert out.pooler_output is not None
        _assert_embedding(out.pooler_output[0], expected_tokens[0], dimensions)
        _assert_embedding(out.pooler_output[1], expected_tokens[1])

    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
    def test_encoder_mean_accumulates_in_float32(self, dtype) -> None:
        model_config = _encoder_model_config(
            pooler_config=_pooler_config(seq_pooling_type="MEAN")
        )
        hidden_states = mx.array(
            [[[1.0, 1.0, 1.0], [0.0, 0.125, 1.0], [0.0, 0.0, 0.0]]],
            dtype=dtype,
        )
        backend = MetalEncoderPoolingBackend(
            PoolingConfigView(model_config),
            lambda input_ids, attention_mask: hidden_states,
        )
        outputs = backend.pool_scheduler_output(
            _scheduler_output(new_reqs=[_new_req("req-0", [0, 5, 2])]),
            model_config,
        )
        expected = normalize(torch.tensor([1.0, 1.125, 2.0]), dim=0)

        torch.testing.assert_close(
            outputs[0].pooler_output, expected, atol=1e-6, rtol=1e-6
        )

    @pytest.mark.parametrize("dimensions", [None, 2])
    def test_chunked_prefill_returns_pooler_output_only_on_final_chunk(
        self, dimensions
    ) -> None:
        runner = _make_runner()
        req = _new_req(
            "req-0", [1, 2, 3, 4], pooling_params=_pooling_params(dimensions=dimensions)
        )
        first = _scheduler_output(
            new_reqs=[req],
            num_scheduled_tokens={"req-0": 2},
        )

        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
        ):
            partial = _execute_pooling(runner, first)

        assert partial.sampled_token_ids == [[]]
        assert partial.pooler_output == [None]
        assert runner._request_states["req-0"].pooling_params is not None

        second = _scheduler_output(
            cached_req_ids=["req-0"],
            cached_num_computed_tokens=[2],
            num_scheduled_tokens={"req-0": 2},
        )
        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
        ):
            final = _execute_pooling(runner, second)

        assert final.sampled_token_ids == [[]]
        assert final.pooler_output is not None
        _assert_embedding(final.pooler_output[0], 4, dimensions)

    def test_paged_classify_returns_qwen3_reranker_scores(self) -> None:
        runner = _make_runner(
            model=_PoolingModel(_ClassifierSequenceModel()),
            model_config=_classification_model_config(),
            tokenizer=_ClassifierTokenizer(),
        )
        req_b = _new_req("req-b", [4, 5], task="classify")
        req_a = _new_req("req-a", [7, 8, 9], task="classify")
        sched = _scheduler_output(new_reqs=[req_b, req_a])

        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
        ):
            out = _execute_pooling(runner, sched)

        assert out.req_ids == ["req-b", "req-a"]
        assert out.sampled_token_ids == [[], []]
        assert out.pooler_output is not None
        _assert_score(out.pooler_output[0], 5)
        _assert_score(out.pooler_output[1], 9)

    def test_paged_classify_can_return_raw_qwen3_reranker_scores(self) -> None:
        runner = _make_runner(
            model=_PoolingModel(_ClassifierSequenceModel()),
            model_config=_classification_model_config(),
            tokenizer=_ClassifierTokenizer(),
        )
        req = _new_req(
            "req-0",
            [2, 3],
            pooling_params=_pooling_params(task="classify", use_activation=False),
        )
        sched = _scheduler_output(new_reqs=[req])

        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
        ):
            out = _execute_pooling(runner, sched)

        assert out.pooler_output is not None
        _assert_score(out.pooler_output[0], 3, activated=False)

    def test_paged_classify_uses_lm_head_for_untied_qwen3_reranker(self) -> None:
        runner = _make_runner(
            model=_UntiedClassifierModel(),
            model_config=_classification_model_config(
                hf_config=_qwen3_reranker_hf_config(tie_word_embeddings=False)
            ),
            tokenizer=_ClassifierTokenizer(),
        )
        req = _new_req(
            "req-0",
            [2, 3],
            pooling_params=_pooling_params(task="classify", use_activation=False),
        )
        sched = _scheduler_output(new_reqs=[req])

        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
        ):
            out = _execute_pooling(runner, sched)

        assert out.pooler_output is not None
        assert torch.allclose(out.pooler_output[0], torch.tensor([13.0]))

    def test_paged_classify_applies_logit_calibration(self) -> None:
        runner = _make_runner(
            model=_PoolingModel(_ClassifierSequenceModel()),
            model_config=_classification_model_config(
                pooler_config=_pooler_config(logit_mean=1.0, logit_sigma=2.0)
            ),
            tokenizer=_ClassifierTokenizer(),
        )
        req = _new_req("req-0", [2, 3], task="classify")
        sched = _scheduler_output(new_reqs=[req])

        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
        ):
            out = _execute_pooling(runner, sched)

        assert out.pooler_output is not None
        assert torch.allclose(
            out.pooler_output[0],
            torch.sigmoid(torch.tensor([(3.0 - 1.0) / 2.0])),
        )


class TestMetalPoolingFailFast:
    @pytest.mark.parametrize(
        ("model_type", "architecture"),
        [
            ("xlm-roberta", "BgeM3EmbeddingModel"),
            ("xlm-roberta", "XLMRobertaModel"),
            ("roberta", "RobertaModel"),
        ],
    )
    @pytest.mark.parametrize("entrypoint", ["factory", "lifecycle"])
    def test_encoder_pooling_rejects_multimodal_config_before_loading(
        self, model_type, architecture, entrypoint
    ) -> None:
        runner = _make_runner(
            paged=False,
            model_config=_encoder_model_config(
                hf_config=_hf_config(
                    model_type=model_type, architectures=[architecture]
                ),
                multimodal_config=SimpleNamespace(language_model_only=False),
            ),
        )
        lifecycle = ModelLifecycle(runner, MagicMock())
        with (
            patch.object(lifecycle, "_load_generation") as load_generation,
            pytest.raises(NotImplementedError, match="--language-model-only"),
        ):
            if entrypoint == "factory":
                load_encoder_pooling_backend(runner.model_config)
            else:
                lifecycle.load()
        load_generation.assert_not_called()

    def test_non_decoder_pooling_models_fail_fast_on_execute(
        self,
    ) -> None:
        runner = _make_runner(
            model_config=_pooling_model_config(
                hf_config=_hf_config(architectures=["Qwen3ForSequenceClassification"])
            )
        )
        req = _new_req("req-0", [1, 2], task="embed")

        with pytest.raises(NotImplementedError, match="task='embed'"):
            runner.execute_model(_scheduler_output(new_reqs=[req]))

    def test_encoder_pooling_rejects_chunked_requests(self) -> None:
        runner = _make_runner(
            paged=False,
            model_config=_encoder_model_config(),
        )
        runner._pooling_backend = MetalEncoderPoolingBackend(
            PoolingConfigView(runner.model_config),
            _EncoderModel(),
        )
        req = _new_req("req-0", [1, 2, 3], num_computed_tokens=1)

        with pytest.raises(NotImplementedError, match="full-prompt"):
            runner.execute_model(
                _scheduler_output(
                    new_reqs=[req],
                    num_scheduled_tokens={"req-0": 2},
                )
            )

    @pytest.mark.parametrize(
        "task",
        ["token_embed", "token_classify", "plugin"],
    )
    def test_unsupported_pooling_tasks_fail_fast(self, task: str) -> None:
        runner = _make_runner()
        req = _new_req("req-0", [1, 2], task=task)

        with pytest.raises(NotImplementedError, match="task"):
            runner.execute_model(_scheduler_output(new_reqs=[req]))

    def test_incomplete_classify_contract_fails_before_forward(self) -> None:
        runner = _make_runner(
            model=_PoolingModel(_SequenceModel()),
            model_config=_classification_model_config(),
            tokenizer=_ClassifierTokenizer(),
        )
        req = _new_req("req-0", [1, 2], task="classify")

        assert runner._pooling_backend is not None
        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped") as prepare,
            patch.object(runner._pooling_backend, "forward_packed") as forward,
            pytest.raises(NotImplementedError, match="task='classify'"),
        ):
            runner.execute_model(_scheduler_output(new_reqs=[req]))

        prepare.assert_not_called()
        forward.assert_not_called()

    def test_body_output_contract_fails_fast(self) -> None:
        runner = _make_runner(model=_PoolingModel(_NonArraySequenceModel()))
        req = _new_req("req-0", [1, 2])

        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
            pytest.raises(ValueError, match="expected MLX hidden states"),
        ):
            runner.execute_model(_scheduler_output(new_reqs=[req]))

    def test_classify_hidden_state_shape_fails_fast(self) -> None:
        model = _PoolingModel(_ClassifierSequenceModel())
        span = DecoderPoolingSpan(
            start_row=0,
            num_tokens=1,
            is_complete=True,
            pooling_params=_pooling_params(task="classify"),
        )
        with pytest.raises(ValueError, match="hidden states with shape"):
            Qwen3RerankerPooler(
                model,
                model.model,
                _classification_model_config(),
                _ClassifierTokenizer(),
            ).pool_one(
                mx.array([[1.0, 2.0]], dtype=mx.float32),
                span,
            )

    def test_classify_logits_shape_fails_fast(self) -> None:
        model = _PoolingModel(_BadClassifierSequenceModel())
        span = DecoderPoolingSpan(
            start_row=0,
            num_tokens=1,
            is_complete=True,
            pooling_params=_pooling_params(task="classify"),
        )
        with pytest.raises(ValueError, match="classifier logits with shape"):
            Qwen3RerankerPooler(
                model,
                model.model,
                _classification_model_config(),
                _ClassifierTokenizer(),
            ).pool_one(
                mx.array([[[1.0, 2.0, 3.0]]], dtype=mx.float32),
                span,
            )

    @pytest.mark.parametrize(
        ("attr", "pooling_type"),
        [
            ("seq_pooling_type", "MEAN"),
            ("pooling_type", "CLS"),
        ],
    )
    def test_unsupported_pooling_strategies_fail_fast(
        self,
        attr: str,
        pooling_type: str,
    ) -> None:
        runner = _make_runner(
            model_config=_pooling_model_config(
                pooler_config=_pooler_config(**{attr: pooling_type}),
            )
        )
        req = _new_req("req-0", [1, 2])

        with pytest.raises(NotImplementedError, match="LAST"):
            runner.execute_model(_scheduler_output(new_reqs=[req]))

    def test_multimodal_pooling_fails_fast(self) -> None:
        runner = _make_runner()
        req = _new_req("req-0", [1, 2])
        req.mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="image-0",
                mm_position=PlaceholderRange(offset=0, length=1),
            )
        ]

        assert runner._pooling_backend is not None
        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped") as prepare,
            patch.object(runner._pooling_backend, "forward_packed") as forward,
            pytest.raises(NotImplementedError, match="Multimodal pooling"),
        ):
            runner.execute_model(_scheduler_output(new_reqs=[req]))

        prepare.assert_not_called()
        forward.assert_not_called()
        assert "req-0" not in runner._request_states

    def test_prompt_embeds_pooling_fails_fast_before_forward(self) -> None:
        runner = _make_runner()
        req = _new_req("req-0", [1, 2])
        req.prompt_embeds = torch.zeros((1, 2, 3), dtype=torch.float32)

        assert runner._pooling_backend is not None
        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped") as prepare,
            patch.object(runner._pooling_backend, "forward_packed") as forward,
            pytest.raises(NotImplementedError, match="Prompt-embedding pooling"),
        ):
            runner.execute_model(_scheduler_output(new_reqs=[req]))

        prepare.assert_not_called()
        forward.assert_not_called()
        assert "req-0" not in runner._request_states

    @pytest.mark.parametrize(
        ("pooling_params", "message"),
        [
            (
                _pooling_params(
                    late_interaction_params=LateInteractionParams(
                        mode="cache_query",
                        query_key="query-0",
                    )
                ),
                "late-interaction",
            ),
            (_pooling_params(requires_token_ids=True), "token-level ALL"),
            (_pooling_params(step_tag_id=1), "STEP"),
            (_pooling_params(returned_token_ids=[1]), "returned_token_ids"),
            (_pooling_params(extra_kwargs={"foo": True}), "extra pooling kwargs"),
            (_pooling_params(use_activation=False), "use_activation=False"),
            (
                _pooling_params(requires_token_ids=True, dimensions=2),
                "token-level ALL",
            ),
        ],
    )
    def test_unsupported_pooling_options_fail_fast(
        self,
        pooling_params: PoolingParams,
        message: str,
    ) -> None:
        runner = _make_runner()
        req = _new_req("req-0", [1, 2], pooling_params=pooling_params)

        with pytest.raises(NotImplementedError, match=message):
            runner.execute_model(_scheduler_output(new_reqs=[req]))

    def test_unknown_hidden_state_shape_fails_fast(self) -> None:
        runner = _make_runner(model=_PoolingModel(_SequenceModel(bad_shape=True)))
        req = _new_req("req-0", [1, 2])
        sched = _scheduler_output(new_reqs=[req])

        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
            pytest.raises(ValueError, match="hidden states"),
        ):
            runner.execute_model(sched)


class TestMetalPoolingProfileWarmup:
    def test_profile_run_uses_pooling_forward_without_logits(self) -> None:
        sequence_model = _RecordingSequenceModel()
        runner = _make_runner(model=_PoolingModel(sequence_model))
        runner.scheduler_config = SimpleNamespace(max_num_batched_tokens=3)
        runner._extract_logits = MagicMock(side_effect=AssertionError("logits path"))

        with (
            patch.object(mr.mx, "clear_cache"),
            patch.object(mr.mx, "get_cache_memory", side_effect=[100, 180]),
            patch.object(mr.mx, "set_cache_limit") as set_cache_limit,
        ):
            overhead = runner.profile_run()

        assert overhead == 80
        assert sequence_model.calls == 1
        runner._extract_logits.assert_not_called()
        set_cache_limit.assert_called_once_with(80)


class TestD3ReadoutPooler:
    def _model_config(self, readout_dir, **overrides):
        readout = mx.array(
            [[1.0, 0.0], [0.0, 2.0], [0.5, 0.5]],
            dtype=mx.float32,
        )
        mx.save_safetensors(
            str(readout_dir / "readout.safetensors"), {"weight": readout}
        )
        hf_config = _hf_config(
            architectures=["D3ForSequenceClassification"],
            decision_config={
                "codes": ["A", "B", "C"],
                "attention_mode": "noncausal_full_attention",
            },
        )
        values = {
            "model": str(readout_dir),
            "hf_config": hf_config,
            "pooler_config": _pooler_config(task="classify", use_activation=False),
        }
        values.update(overrides)
        return _pooling_model_config(**values)

    def test_scores_last_token_against_the_readout(self, tmp_path) -> None:
        pooler = D3ReadoutPooler(self._model_config(tmp_path))
        span = DecoderPoolingSpan(
            start_row=0,
            num_tokens=2,
            is_complete=True,
            pooling_params=_pooling_params(task="classify", use_activation=False),
        )

        assert pooler.is_supported()
        logits = pooler.pool_one(
            mx.array([[[9.0, 9.0], [1.0, 2.0]]], dtype=mx.float32),
            span,
        )

        assert logits.tolist() == pytest.approx([1.0, 4.0, 1.5])

    @pytest.mark.parametrize("use_activation", [False, True])
    def test_use_activation_follows_upstream_classify(
        self, tmp_path, use_activation
    ) -> None:
        """/v1/systemone sends False and softmaxes over one question's codes;
        True is upstream PoolerClassify over the whole code space."""
        config = self._model_config(tmp_path)
        config.pooler_config.logit_mean = 1.0
        config.pooler_config.logit_sigma = 2.0
        pooler = D3ReadoutPooler(config)
        span = DecoderPoolingSpan(
            start_row=0,
            num_tokens=2,
            is_complete=True,
            pooling_params=_pooling_params(
                task="classify", use_activation=use_activation
            ),
        )

        logits = pooler.pool_one(
            mx.array([[[9.0, 9.0], [1.0, 2.0]]], dtype=mx.float32),
            span,
        )

        if use_activation:
            assert logits.tolist() == pytest.approx(
                mx.softmax(mx.array([0.0, 1.5, 0.25])).tolist()
            )
            assert float(logits.sum()) == pytest.approx(1.0, abs=1e-6)
        else:
            assert logits.tolist() == pytest.approx([0.0, 1.5, 0.25])

    def test_pooler_config_activation_applies_when_params_are_silent(
        self, tmp_path
    ) -> None:
        config = self._model_config(
            tmp_path, pooler_config=_pooler_config(task="classify", use_activation=True)
        )
        span = DecoderPoolingSpan(
            start_row=0,
            num_tokens=2,
            is_complete=True,
            pooling_params=_pooling_params(task="classify"),
        )

        logits = D3ReadoutPooler(config).pool_one(
            mx.array([[[9.0, 9.0], [1.0, 2.0]]], dtype=mx.float32),
            span,
        )

        assert float(logits.sum()) == pytest.approx(1.0, abs=1e-6)

    def test_checkpoint_dir_skips_hub_resolution(self, tmp_path, monkeypatch) -> None:
        """The loader already resolved the dir; the pooler must not ask the Hub."""
        config = self._model_config(tmp_path, model="vllm-sr/d3-nano")

        def _refuse(*args, **kwargs):
            raise AssertionError("checkpoint_dir must skip Hub resolution")

        monkeypatch.setattr(
            "vllm_metal.v1.model_adapter._local_checkpoint_dir", _refuse
        )

        assert D3ReadoutPooler(config, checkpoint_dir=tmp_path).is_supported()

    def test_unresolvable_checkpoint_dir_is_unsupported(
        self, tmp_path, monkeypatch
    ) -> None:
        config = self._model_config(tmp_path, model="vllm-sr/d3-nano")
        monkeypatch.setattr(
            "vllm_metal.v1.model_adapter._local_checkpoint_dir", lambda *a, **k: None
        )

        assert not D3ReadoutPooler(config).is_supported()

    def test_missing_readout_is_unsupported(self, tmp_path) -> None:
        config = self._model_config(tmp_path)
        (tmp_path / "readout.safetensors").unlink()

        assert not D3ReadoutPooler(config).is_supported()

    def test_factory_refuses_a_d3_checkpoint_without_its_readout(
        self, tmp_path
    ) -> None:
        """A server that starts without the readout answers 501 on every
        decision request; the load must fail instead."""
        config = self._model_config(tmp_path)
        (tmp_path / "readout.safetensors").unlink()

        with pytest.raises(ValueError, match="readout.safetensors"):
            build_decoder_pooling_backend(_PoolingModel(), config)

    def test_other_architectures_leave_d3_disabled(self, tmp_path) -> None:
        config = self._model_config(
            tmp_path,
            hf_config=_hf_config(architectures=["Qwen3ForCausalLM"]),
        )

        assert not D3ReadoutPooler(config).is_supported()

    def test_non_d3_pooling_never_reads_the_readout(self, tmp_path, monkeypatch):
        """A Qwen3 pooling load must not touch the readout: the d3 file reader
        only runs once the checkpoint declares the d3 contract."""

        def _refuse(*args, **kwargs):
            raise AssertionError("readout read for a non-d3 checkpoint")

        config = _pooling_model_config(
            model=str(tmp_path),
            hf_config=_hf_config(architectures=["Qwen3ForCausalLM"]),
        )
        monkeypatch.setattr(D3ReadoutPooler, "_readout", _refuse)

        backend = build_decoder_pooling_backend(_PoolingModel(), config)

        assert backend.supported_tasks() == ("embed",)


class TestStepTokenClassifyPooler:
    """STEP token_classify: one row of classifier-token logits per step tag."""

    STEP_TAG = 9

    @staticmethod
    def _model_config(**pooler_overrides):
        return _pooling_model_config(
            hf_config=_hf_config(
                classifier_from_token=["p", "t"],
                method="no_post_processing",
            ),
            pooler_config=_pooler_config(
                task="token_classify",
                pooling_type="STEP",
                tok_pooling_type="STEP",
                **pooler_overrides,
            ),
        )

    def _params(self, **overrides) -> PoolingParams:
        return _pooling_params("token_classify", step_tag_id=self.STEP_TAG, **overrides)

    @pytest.mark.parametrize("use_activation", [False, True])
    def test_paged_step_rows_keep_request_order(self, use_activation) -> None:
        class _PositionSequenceModel(_SequenceModel):
            """Each packed row is [position, token, 1]."""

            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(2, 3)
                # Classifier tokens "p" -> 0 and "t" -> 1 read position and token.
                self.embed_tokens.weight = mx.array([[1.0, 0, 0], [0, 1.0, 0]])

            def __call__(self, input_ids, cache=None):
                token_ids = np.array(input_ids).reshape(-1).tolist()
                rows = [[float(i), float(t), 1.0] for i, t in enumerate(token_ids)]
                return mx.array([rows], dtype=mx.float32)

        model = _PoolingModel(_PositionSequenceModel())
        model.args = SimpleNamespace(tie_word_embeddings=True)
        tokenizer = SimpleNamespace(convert_tokens_to_ids={"p": 0, "t": 1}.get)
        runner = _make_runner(
            model=model, model_config=self._model_config(), tokenizer=tokenizer
        )
        params = self._params(use_activation=use_activation)
        req_b = _new_req("req-b", [4, 9, 5, 9], pooling_params=params)
        req_a = _new_req("req-a", [9, 3], pooling_params=params)

        assert runner.supported_worker_tasks() == ("token_classify",)
        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
        ):
            out = _execute_pooling(runner, _scheduler_output(new_reqs=[req_b, req_a]))

        expected = [
            torch.tensor([[1.0, 9.0], [3.0, 9.0]]),
            torch.tensor([[4.0, 9.0]]),
        ]
        if use_activation:
            expected = [torch.softmax(rows, dim=-1) for rows in expected]
        assert out.req_ids == ["req-b", "req-a"]
        for got, want in zip(out.pooler_output, expected, strict=True):
            assert torch.allclose(got, want)

    @pytest.mark.parametrize("head", ["tied", "dense", "quantized"])
    def test_step_logits_match_lm_head_logits(self, head) -> None:
        """The score rows are the head the MLX logits use, as upstream's
        no_post_processing loader takes LM-head rows."""
        mx.random.seed(0)
        embed = nn.Embedding(16, 64)
        lm_head = nn.Linear(64, 16, bias=False)
        if head == "quantized":
            lm_head = nn.QuantizedLinear.from_linear(lm_head)
        body = _SequenceModel()
        body.embed_tokens = embed
        text_model = SimpleNamespace(
            args=SimpleNamespace(tie_word_embeddings=head == "tied"), lm_head=lm_head
        )
        model = SimpleNamespace(model=body, language_model=text_model)
        tokenizer = SimpleNamespace(convert_tokens_to_ids={"p": 3, "t": 11}.get)
        config = PoolingConfigView(self._model_config())
        pooler = StepTokenClassifyPooler(
            model, DecoderModelView(model), config, tokenizer
        )
        hidden = mx.random.normal((1, 4, 64))
        span = DecoderPoolingSpan(
            start_row=0,
            num_tokens=4,
            is_complete=True,
            pooling_params=self._params(use_activation=False),
            token_ids=(9, 2, 9, 3),
        )

        got = pooler.pool_one(hidden, span)

        step_rows = hidden[0, mx.array([0, 2])]
        head_fn = embed.as_linear if head == "tied" else lm_head
        want = mlx_to_torch(head_fn(step_rows)[:, mx.array([3, 11])], device="cpu")
        assert got.shape == (2, 2)
        assert torch.allclose(got, want, rtol=1e-4, atol=1e-4)

    def test_prompt_split_across_steps_fails_fast(self) -> None:
        """The runner gives each span its prompt position, so a prompt that
        arrives in two steps is refused instead of scored in part."""
        model = _PoolingModel(_ClassifierSequenceModel())
        model.model.embed_tokens = nn.Embedding(2, 3)
        model.args = SimpleNamespace(tie_word_embeddings=True)
        tokenizer = SimpleNamespace(convert_tokens_to_ids={"p": 0, "t": 1}.get)
        runner = _make_runner(
            model=model, model_config=self._model_config(), tokenizer=tokenizer
        )
        req = _new_req("req-0", [4, 9, 5, 9], pooling_params=self._params())
        first = _scheduler_output(new_reqs=[req], num_scheduled_tokens={"req-0": 2})
        second = _scheduler_output(
            cached_req_ids=["req-0"],
            cached_num_computed_tokens=[2],
            num_scheduled_tokens={"req-0": 2},
        )

        with (
            patch("vllm_metal.v1.model_runner.prepare_grouped"),
            patch("vllm_metal.v1.model_runner.clear_context"),
        ):
            assert _execute_pooling(runner, first).pooler_output == [None]
            with pytest.raises(RuntimeError, match="prompt position 2"):
                _execute_pooling(runner, second)

    def test_head_without_tied_embeddings_or_lm_head_weight_is_refused(self) -> None:
        """Gemma-style models tie the head without a flag and have no lm_head."""
        model = _PoolingModel(_ClassifierSequenceModel())
        tokenizer = SimpleNamespace(convert_tokens_to_ids={"p": 0, "t": 1}.get)
        config = PoolingConfigView(self._model_config())

        with pytest.raises(NotImplementedError, match="found neither"):
            StepTokenClassifyPooler(model, DecoderModelView(model), config, tokenizer)
