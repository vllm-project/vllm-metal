# SPDX-License-Identifier: Apache-2.0
"""Gemma4 MTP assistant loading, validation, and draft recurrence."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from json import JSONDecodeError, loads
from numbers import Integral
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar, cast

import mlx.core as mx
from vllm.logger import init_logger

from vllm_metal.attention.context import clear_context, prepare_grouped
from vllm_metal.hub import DEFAULT_HUB_CACHE, HubCache
from vllm_metal.v1.mlx_lm_paths import mlx_lm_compatible_model_path

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.config import ModelConfig, SpeculativeConfig

    from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache

GEMMA4_MTP_DEFAULT_NUM_CENTROIDS = 2048
GEMMA4_MTP_DEFAULT_CENTROID_TOP_K = 32
GEMMA4_MTP_DRAFT_MODEL_TYPES = frozenset({"gemma4_assistant", "gemma4_mtp"})
GEMMA4_MTP_DRAFT_ARCHITECTURES = frozenset(
    {"Gemma4AssistantForCausalLM", "Gemma4MTPModel"}
)
GEMMA4_TARGET_MODEL_TYPES = frozenset({"gemma4", "gemma4_text"})
GEMMA4_MTP_TEXT_MODEL_TYPE = "gemma4_text"
GEMMA4_MTP_VALID_LAYER_TYPES = frozenset({"sliding_attention", "full_attention"})

_ASSISTANT_DOWNLOAD_ALLOW_PATTERNS = [
    "config.json",
    "generation_config.json",
    "model*.safetensors.index.json",
    "*.safetensors",
]


_RequestDraftLogits = list[tuple[mx.array, mx.array | None]]


@dataclass(slots=True)
class _SampledDraftRow:
    """One request's sampled tokens and scores in draft order."""

    index: int
    temperature: float
    sampling_key: mx.array
    step_logits: _RequestDraftLogits = field(default_factory=list)
    token_ids: tuple[int, ...] = ()


@dataclass(slots=True)
class Gemma4MTPDraftBatch:
    """Runner-local draft records and sampling inputs for the current round."""

    rows: dict[str, _SampledDraftRow] = field(default_factory=dict)
    active_rows: list[_SampledDraftRow] = field(default_factory=list)
    seeds: mx.array = field(init=False, repr=False)
    temperatures: mx.array = field(init=False, repr=False)


@dataclass(frozen=True, slots=True)
class Gemma4MTPAssistantRuntime:
    """Loaded assistant runtime owned by the model lifecycle.

    The process-wide loader cache owns the raw model.  Per-runner target KV
    sharing lives in ``kv_sharing`` on copied runtime values, so draft forward
    state never mutates the cached model.
    """

    model_name: str
    model: Any
    metadata: Gemma4MTPAssistantMetadata
    kv_sharing: Gemma4MTPKVSharingBinding | None = None
    _draft_batch: Gemma4MTPDraftBatch = field(
        default_factory=Gemma4MTPDraftBatch, init=False, repr=False, compare=False
    )

    @property
    def forward_ready(self) -> bool:
        return self.kv_sharing is not None

    @property
    def kv_sharing_plan(self) -> Gemma4MTPKVSharingPlan | None:
        return self.kv_sharing.plan if self.kv_sharing is not None else None

    def with_target_kv_sharing(
        self,
        *,
        target_metadata: Gemma4MTPTargetMetadata,
        target_kv_cache: MetalPagedKVCache,
        block_size: int,
        group_block_sizes: Sequence[int] | None = None,
    ) -> Gemma4MTPAssistantRuntime:
        """Return a runner-local runtime binding for target paged KV.

        The loaded assistant model is cached process-wide by the loader.  Keep
        that cached model unpatched here; the per-runner target KV cache lives
        only in the returned immutable binding.
        """
        plan = Gemma4MTPKVSharingPlan.from_metadata(
            assistant=self.metadata,
            target=target_metadata,
        )
        return replace(
            self,
            kv_sharing=Gemma4MTPKVSharingBinding.from_plan(
                plan,
                target_kv_cache=target_kv_cache,
                block_size=block_size,
                group_block_sizes=group_block_sizes,
            ),
        )

    def draft_logits(
        self, req_id: str, token_ids: tuple[int, ...], *, temperature: float
    ) -> tuple[mx.array, mx.array | None] | None:
        """Return scores and optional candidate vocabulary IDs for a draft prefix."""
        row = self._draft_batch.rows.get(req_id)
        if row is None or not token_ids:
            return None
        width = len(token_ids)
        if row.token_ids[:width] != token_ids or row.temperature != temperature:
            raise ValueError(f"Gemma4 MTP draft mismatch for {req_id!r}")
        steps = row.step_logits[:width]
        logits = mx.stack([scores for scores, _ in steps])
        ids = [indices for _, indices in steps if indices is not None]
        return logits, mx.stack(ids) if ids else None

    def release_requests(self, req_ids: set[str]) -> None:
        for req_id in req_ids:
            self._draft_batch.rows.pop(req_id, None)

    def _prepare_draft_batch(
        self, seeds: Sequence[Gemma4MTPDraftSeed]
    ) -> Gemma4MTPDraftBatch | None:
        """Keep unscheduled requests available for verification across rounds."""
        batch = self._draft_batch
        batch.active_rows = [
            _SampledDraftRow(i, seed.temperature, seed.sampling_key)
            for i, seed in enumerate(seeds)
            if seed.sampling_key is not None
        ]
        if not batch.active_rows:
            return None

        keys = [mx.zeros((2,), dtype=mx.uint32)] * len(seeds)
        temperatures = [0.0] * len(seeds)
        for row in batch.active_rows:
            keys[row.index] = row.sampling_key
            temperatures[row.index] = row.temperature
        batch.seeds = mx.stack(keys).view(mx.int64).reshape(-1)
        batch.temperatures = mx.array(temperatures)
        return batch

    def propose_draft_token_ids(
        self,
        *,
        seeds: Sequence[Gemma4MTPDraftSeed],
        target_hidden_states: mx.array,
        embed_target_tokens: Callable[[mx.array], mx.array],
        num_speculative_tokens: int,
    ) -> list[list[int]]:
        """Draft ``num_speculative_tokens`` tokens per seed, recurrently.

        The assistant is one module, so depth comes from re-running it on its
        own output: step *i* consumes the token drafted at step *i-1* -- hence
        ``embed_target_tokens``, since only the target owns a backbone-width
        embedding table -- plus that step's ``backbone_hidden_states``.

        The assistant reads the target's paged K/V read-only, so a drafted
        token never gets a cache entry and every step queries the same
        position.  That is why one ``prepare_grouped`` outside the loop serves
        the whole recurrence; keep it that way when editing the loop.
        """
        if not seeds:
            return []
        if self.kv_sharing is None:
            raise RuntimeError("Gemma4 MTP assistant requires target KV sharing")

        row_indices = mx.array(
            [seed.target_hidden_row for seed in seeds],
            dtype=mx.int32,
        )
        hidden_rows = mx.take(target_hidden_states, row_indices, axis=0)[None, :, :]
        input_ids = mx.array([[seed.token_id for seed in seeds]], dtype=mx.int32)

        draft_batch = self._prepare_draft_batch(seeds)
        prepare_grouped(
            [(seed.block_ids, seed.target_position, 1) for seed in seeds],
            [],
            self.kv_sharing.group_block_sizes,
        )
        try:
            step_token_ids: list[mx.array] = []
            for depth in range(num_speculative_tokens):
                draft_token_ids, hidden_rows = self.model.draft_step(
                    target_hidden_states=hidden_rows,
                    target_input_embeddings=embed_target_tokens(input_ids),
                    target_kv_cache=self.kv_sharing.target_kv_cache,
                    target_cache_indices=(
                        self.kv_sharing.plan.assistant_layer_to_target_cache_idx
                    ),
                    draft_batch=draft_batch,
                    depth=depth,
                )
                step_token_ids.append(draft_token_ids)
                input_ids = draft_token_ids[None, :]
            drafts = mx.stack(step_token_ids, axis=-1)
        finally:
            clear_context()

        # [num_seeds, num_speculative_tokens]; tolist() resolves the whole
        # lazy recurrence in one evaluation.
        token_ids = cast(list[list[int]], drafts.tolist())
        if draft_batch is not None:
            for row in draft_batch.active_rows:
                row.token_ids = tuple(token_ids[row.index])
                draft_batch.rows[seeds[row.index].req_id] = row
            draft_batch.active_rows.clear()
        return token_ids


@dataclass(frozen=True, slots=True)
class Gemma4MTPDraftSeed:
    """Target row metadata that seeds one Gemma4 MTP draft token."""

    req_id: str
    token_id: int
    target_hidden_row: int
    target_position: int
    block_ids: tuple[tuple[int, ...], ...]
    temperature: float = 0.0
    sampling_key: mx.array | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class Gemma4MTPKVSharingBinding:
    """Runner-local target KV binding for a cached assistant runtime."""

    plan: Gemma4MTPKVSharingPlan
    target_kv_cache: MetalPagedKVCache
    block_size: int
    group_block_sizes: tuple[int, ...]

    @classmethod
    def from_plan(
        cls,
        plan: Gemma4MTPKVSharingPlan,
        *,
        target_kv_cache: MetalPagedKVCache,
        block_size: int,
        group_block_sizes: Sequence[int] | None = None,
    ) -> Gemma4MTPKVSharingBinding:
        if block_size <= 0:
            raise ValueError(
                f"Gemma4 MTP KV sharing block_size must be positive, got {block_size}"
            )
        group_sizes = (
            tuple(group_block_sizes) if group_block_sizes is not None else (block_size,)
        )
        plan.validate_target_cache(target_kv_cache)
        return cls(
            plan=plan,
            target_kv_cache=target_kv_cache,
            block_size=block_size,
            group_block_sizes=group_sizes,
        )


@dataclass(frozen=True, slots=True)
class Gemma4MTPKVSharingPlan:
    """Assistant layer to target paged-KV cache mapping."""

    assistant_layer_to_target_cache_idx: tuple[int, ...]
    layer_types: tuple[str, ...]

    @classmethod
    def from_metadata(
        cls,
        *,
        assistant: Gemma4MTPAssistantMetadata,
        target: Gemma4MTPTargetMetadata,
    ) -> Gemma4MTPKVSharingPlan:
        assistant.validate_compatible_with(target)
        type_to_target_idx: dict[str, int] = {}
        for target_idx, layer_type in enumerate(target.non_shared_layer_types):
            # Match upstream Gemma4Proposer: use the last non-shared target
            # layer of the same attention type as the sharing source.
            type_to_target_idx[layer_type] = target_idx

        mapping = tuple(
            type_to_target_idx[layer_type] for layer_type in assistant.layer_types
        )
        return cls(
            assistant_layer_to_target_cache_idx=mapping,
            layer_types=assistant.layer_types,
        )

    def validate_target_cache(self, target_kv_cache: MetalPagedKVCache) -> None:
        """Validate that the target paged cache has every mapped layer slot."""
        for layer_idx, cache_idx in enumerate(self.assistant_layer_to_target_cache_idx):
            if cache_idx < 0 or cache_idx >= target_kv_cache.num_layers:
                raise ValueError(
                    "Gemma4 MTP assistant KV sharing target is outside target "
                    f"cache: assistant_layer={layer_idx}, cache_idx={cache_idx}, "
                    f"num_cache_layers={target_kv_cache.num_layers}"
                )


class Gemma4MTPAssistantLoader:
    """Loads and validates a Gemma4 MTP assistant runtime."""

    _CACHE: ClassVar[
        dict[tuple[str, str | None, HubCache], Gemma4MTPAssistantRuntime]
    ] = {}
    _CACHE_LOCK: ClassVar[Lock] = Lock()

    def __init__(
        self,
        *,
        load_model_fn: Callable[..., tuple[Any, dict[str, Any]]] | None = None,
        download_fn: Callable[[str, str | None], Path] | None = None,
        model_path_resolver: Callable[[str], str] | None = None,
    ) -> None:
        self._load_model = load_model_fn
        self._download = download_fn
        self._model_path_resolver = model_path_resolver

    def load_if_needed(
        self,
        *,
        speculative_config: SpeculativeConfig | None,
        target_model_args: Mapping[str, Any],
        hub: HubCache = DEFAULT_HUB_CACHE,
    ) -> Gemma4MTPAssistantRuntime | None:
        """Load the Gemma4 MTP assistant configured for this target model."""
        if not Gemma4MTPAssistantSource.is_gemma4_mtp(speculative_config):
            return None

        source = Gemma4MTPAssistantSource.from_speculative_config(
            speculative_config, hub
        )
        if self._model_path_resolver is not None:
            source = source.resolve(self._model_path_resolver)
        target_metadata = Gemma4MTPTargetMetadata.from_model_args(target_model_args)

        cached = self._cached_runtime(source)
        if cached is not None:
            cached.metadata.validate_compatible_with(target_metadata)
            logger.info("Gemma4 MTP assistant loaded from cache: %s", source.model_name)
            return cached

        return self._load_uncached(source, target_metadata)

    def _load_uncached(
        self,
        source: Gemma4MTPAssistantSource,
        target_metadata: Gemma4MTPTargetMetadata,
    ) -> Gemma4MTPAssistantRuntime:
        logger.info("Loading Gemma4 MTP assistant: %s", source.model_name)
        start_time = time.time()
        model_path = self._download_model(source)
        self._preflight_config(model_path, target_metadata)
        model, assistant_config = self._load_assistant_model(model_path)
        metadata = self._metadata_from_config(assistant_config, target_metadata)
        runtime = Gemma4MTPAssistantRuntime(
            model_name=source.model_name,
            model=model,
            metadata=metadata,
        )
        with self._CACHE_LOCK:
            self._CACHE[source.cache_key] = runtime
        logger.info(
            "Gemma4 MTP assistant loaded in %.2fs: %s",
            time.time() - start_time,
            source.model_name,
        )
        return runtime

    def _cached_runtime(
        self,
        source: Gemma4MTPAssistantSource,
    ) -> Gemma4MTPAssistantRuntime | None:
        with self._CACHE_LOCK:
            return self._CACHE.get(source.cache_key)

    @classmethod
    def clear_cache(cls) -> None:
        """Clear the process-level Gemma4 MTP assistant cache."""
        with cls._CACHE_LOCK:
            cls._CACHE.clear()

    def _preflight_config(
        self,
        model_path: Path,
        target_metadata: Gemma4MTPTargetMetadata,
    ) -> None:
        assistant_config = self._read_config_file(model_path)
        if assistant_config is None and self._load_model is None:
            raise ValueError(
                "Gemma4 MTP assistant model path must contain config.json: "
                f"{model_path}"
            )
        if assistant_config is not None:
            self._metadata_from_config(assistant_config, target_metadata)

    def _metadata_from_config(
        self,
        assistant_config: Mapping[str, Any],
        target_metadata: Gemma4MTPTargetMetadata,
    ) -> Gemma4MTPAssistantMetadata:
        self._reject_custom_model_file(assistant_config)
        metadata = Gemma4MTPAssistantMetadata.from_config(assistant_config)
        metadata.validate_compatible_with(target_metadata)
        return metadata

    def _load_assistant_model(
        self,
        model_path: Path,
    ) -> tuple[Any, dict[str, Any]]:
        if self._load_model is None:
            from mlx_lm.utils import load_model as load_model_fn
        else:
            load_model_fn = self._load_model

        with mlx_lm_compatible_model_path(model_path) as compatible_model_path:
            return load_model_fn(
                compatible_model_path,
                lazy=False,
                strict=True,
                get_model_classes=self._get_model_classes,
            )

    def _download_model(self, source: Gemma4MTPAssistantSource) -> Path:
        if self._download is not None:
            return Path(self._download(source.model_name, source.revision))

        return source.hub.snapshot(
            source.model_name,
            revision=source.revision,
            allow_patterns=_ASSISTANT_DOWNLOAD_ALLOW_PATTERNS,
        )

    @staticmethod
    def _read_config_file(model_path: Path) -> dict[str, Any] | None:
        config_path = model_path / "config.json"
        if not config_path.exists():
            return None
        try:
            config = loads(config_path.read_text(encoding="utf-8"))
        except JSONDecodeError as exc:
            raise ValueError(
                f"Gemma4 MTP assistant config.json is not valid JSON: {config_path}"
            ) from exc
        if not isinstance(config, dict):
            raise ValueError("Gemma4 MTP assistant config.json must contain an object")
        return config

    @staticmethod
    def _reject_custom_model_file(config: Mapping[str, Any]) -> None:
        if "model_file" in config:
            model_file = config["model_file"]
            raise ValueError(
                "Gemma4 MTP assistant loader uses built-in Metal model classes and "
                f"does not support custom model_file={model_file!r}"
            )

    @staticmethod
    def _get_model_classes(
        config: dict[str, Any],
    ) -> tuple[type[Any], type[Any]]:
        if config.get("model_type") not in GEMMA4_MTP_DRAFT_MODEL_TYPES:
            model_type = config.get("model_type")
            architectures = config.get("architectures")
            raise ValueError(
                "Gemma4 MTP assistant loader only supports gemma4_assistant/"
                f"gemma4_mtp configs, got model_type={model_type!r}, "
                f"architectures={architectures!r}"
            )
        # Keep MLX model imports lazy so config detection and spec-decode
        # metadata tests do not construct Metal-backed modules just by
        # importing this owner.
        from vllm_metal.v1.spec_decode.gemma4.model import (
            Gemma4MTPAssistantModel,
            Gemma4MTPAssistantModelArgs,
        )

        return Gemma4MTPAssistantModel, Gemma4MTPAssistantModelArgs


@dataclass(frozen=True, slots=True)
class Gemma4MTPAssistantSource:
    """Resolved draft assistant source from vLLM speculative config."""

    model_name: str
    revision: str | None
    hub: HubCache = DEFAULT_HUB_CACHE

    @classmethod
    def is_gemma4_mtp(cls, speculative_config: SpeculativeConfig | None) -> bool:
        if speculative_config is None or speculative_config.method != "mtp":
            return False

        draft_model_config: ModelConfig | None = speculative_config.draft_model_config
        if draft_model_config is None:
            return False

        return Gemma4MTPAssistantMetadata.is_assistant_config(
            draft_model_config.hf_config
        )

    @classmethod
    def from_speculative_config(
        cls,
        speculative_config: SpeculativeConfig,
        hub: HubCache = DEFAULT_HUB_CACHE,
    ) -> Gemma4MTPAssistantSource:
        draft_model_config: ModelConfig = speculative_config.draft_model_config
        model_name = draft_model_config.model
        if not model_name:
            raise ValueError("Gemma4 MTP speculative config is missing the draft model")

        revision = draft_model_config.revision
        return cls(
            model_name=str(model_name),
            revision=str(revision) if revision else None,
            hub=hub,
        )

    def resolve(
        self,
        model_path_resolver: Callable[[str], str],
    ) -> Gemma4MTPAssistantSource:
        return replace(self, model_name=model_path_resolver(self.model_name))

    @property
    def cache_key(self) -> tuple[str, str | None, HubCache]:
        return (self.model_name, self.revision, self.hub)


@dataclass(frozen=True, slots=True)
class Gemma4MTPTargetMetadata:
    """Target model metadata needed by Gemma4 MTP."""

    vocab_size: int
    hidden_size: int
    non_shared_layer_types: tuple[str, ...]

    @classmethod
    def from_model_args(
        cls,
        target_model_args: Mapping[str, Any],
    ) -> Gemma4MTPTargetMetadata:
        model_type = target_model_args.get("model_type")
        if model_type not in GEMMA4_TARGET_MODEL_TYPES:
            raise ValueError(
                "Gemma4 MTP assistant requires a Gemma4 target model, "
                f"got model_type={model_type!r}"
            )
        layer_types = target_model_args["layer_types"]
        num_kv_shared_layers = target_model_args.get("num_kv_shared_layers", 0)
        if not 0 <= num_kv_shared_layers < len(layer_types):
            raise ValueError(
                "Gemma4 target num_kv_shared_layers must leave at least one "
                "non-shared KV layer"
            )
        num_non_shared = len(layer_types) - num_kv_shared_layers
        return cls(
            vocab_size=target_model_args["vocab_size"],
            hidden_size=target_model_args["hidden_size"],
            non_shared_layer_types=tuple(layer_types[:num_non_shared]),
        )


@dataclass(frozen=True, slots=True)
class Gemma4MTPAssistantMetadata:
    """Validated Gemma4 MTP assistant shape."""

    model_type: str
    architectures: tuple[str, ...]
    vocab_size: int
    hidden_size: int
    backbone_hidden_size: int
    tie_word_embeddings: bool
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    use_ordered_embeddings: bool

    @classmethod
    def is_assistant_config(cls, config: Any | None) -> bool:
        """Accept raw assistant configs and upstream vLLM's wrapper config."""
        if config is None:
            return False
        model_type = _config_value(config, "model_type")
        if model_type in GEMMA4_MTP_DRAFT_MODEL_TYPES:
            return True
        return any(
            arch in GEMMA4_MTP_DRAFT_ARCHITECTURES
            for arch in cls._architectures(config, strict=False)
        )

    @classmethod
    def from_config(cls, config: Any) -> Gemma4MTPAssistantMetadata:
        model_type = _config_value(config, "model_type")
        if model_type not in GEMMA4_MTP_DRAFT_MODEL_TYPES:
            raise ValueError(
                "Gemma4 MTP assistant requires a gemma4_assistant or gemma4_mtp "
                f"config, got model_type={model_type!r}"
            )

        text_config = _text_config(config)
        text_model_type = _config_value(text_config, "model_type")
        if text_model_type != GEMMA4_MTP_TEXT_MODEL_TYPE:
            raise ValueError(
                "Gemma4 MTP assistant text_config.model_type must be "
                f"{GEMMA4_MTP_TEXT_MODEL_TYPE!r}, got {text_model_type!r}"
            )

        vocab_size = cls._required_positive_int(
            text_config,
            "vocab_size",
            context="assistant",
        )
        top_level_vocab_size = cls._optional_int(
            config,
            "vocab_size",
            context="assistant",
        )
        if top_level_vocab_size is not None and top_level_vocab_size <= 0:
            raise ValueError(
                f"assistant vocab_size must be positive, got {top_level_vocab_size}"
            )
        if top_level_vocab_size is not None and top_level_vocab_size != vocab_size:
            raise ValueError(
                "Gemma4 MTP assistant vocab_size metadata mismatch: "
                f"top-level={top_level_vocab_size}, text_config={vocab_size}"
            )

        hidden_size = cls._required_positive_int(
            text_config,
            "hidden_size",
            context="assistant",
        )
        backbone_hidden_size = cls._required_positive_int(
            config,
            "backbone_hidden_size",
            context="assistant",
        )
        num_hidden_layers = cls._required_positive_int(
            text_config,
            "num_hidden_layers",
            context="assistant",
        )
        layer_types = cls._required_layer_types(text_config, num_hidden_layers)
        architectures = cls._architectures(config, strict=True)
        if not any(arch in GEMMA4_MTP_DRAFT_ARCHITECTURES for arch in architectures):
            raise ValueError(
                "Gemma4 MTP assistant requires a Gemma4 MTP architecture, got "
                f"architectures={architectures!r}"
            )

        tie_word_embeddings = cls._optional_bool(
            config,
            "tie_word_embeddings",
            context="assistant",
            default=True,
        )
        use_ordered_embeddings = cls._optional_bool(
            config,
            "use_ordered_embeddings",
            context="assistant",
            default=False,
        )
        cls._validate_ordered_embedding_config(
            config,
            vocab_size=vocab_size,
            use_ordered_embeddings=use_ordered_embeddings,
        )

        return cls(
            model_type=str(model_type),
            architectures=architectures,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            backbone_hidden_size=backbone_hidden_size,
            tie_word_embeddings=tie_word_embeddings,
            num_hidden_layers=num_hidden_layers,
            layer_types=layer_types,
            use_ordered_embeddings=use_ordered_embeddings,
        )

    def validate_compatible_with(self, target: Gemma4MTPTargetMetadata) -> None:
        if self.vocab_size != target.vocab_size:
            raise ValueError(
                "Gemma4 MTP assistant vocab size must match target vocab size: "
                f"assistant={self.vocab_size}, target={target.vocab_size}"
            )
        if self.backbone_hidden_size != target.hidden_size:
            raise ValueError(
                "Gemma4 MTP assistant backbone hidden size must match target "
                f"hidden size: assistant={self.backbone_hidden_size}, "
                f"target={target.hidden_size}"
            )

        if len(self.layer_types) > len(target.non_shared_layer_types):
            raise ValueError(
                "Gemma4 MTP assistant has more layers than target non-shared "
                f"KV layers: assistant_layer_types={self.layer_types}, "
                f"target_non_shared_layer_types={target.non_shared_layer_types}"
            )

        target_tail = target.non_shared_layer_types[-len(self.layer_types) :]
        if self.layer_types != target_tail:
            raise ValueError(
                "Gemma4 MTP assistant layer types must tail-match target "
                "non-shared KV layer types: "
                f"assistant_layer_types={self.layer_types}, "
                f"target_tail_layer_types={target_tail}"
            )

    @classmethod
    def _validate_ordered_embedding_config(
        cls,
        config: Any,
        *,
        vocab_size: int,
        use_ordered_embeddings: bool,
    ) -> None:
        if not use_ordered_embeddings:
            return

        num_centroids = cls._optional_int(
            config,
            "num_centroids",
            context="assistant",
        )
        centroid_intermediate_top_k = cls._optional_int(
            config,
            "centroid_intermediate_top_k",
            context="assistant",
        )
        num_centroids = (
            GEMMA4_MTP_DEFAULT_NUM_CENTROIDS if num_centroids is None else num_centroids
        )
        centroid_intermediate_top_k = (
            GEMMA4_MTP_DEFAULT_CENTROID_TOP_K
            if centroid_intermediate_top_k is None
            else centroid_intermediate_top_k
        )
        if num_centroids <= 0:
            raise ValueError(
                f"assistant num_centroids must be positive, got {num_centroids}"
            )
        if centroid_intermediate_top_k <= 0:
            raise ValueError(
                "assistant centroid_intermediate_top_k must be positive, "
                f"got {centroid_intermediate_top_k}"
            )
        if vocab_size % num_centroids != 0:
            raise ValueError(
                "Gemma4 MTP assistant vocab_size must be divisible by "
                f"num_centroids: vocab_size={vocab_size}, "
                f"num_centroids={num_centroids}"
            )
        if centroid_intermediate_top_k > num_centroids:
            raise ValueError(
                "Gemma4 MTP assistant centroid_intermediate_top_k must be <= "
                f"num_centroids: centroid_intermediate_top_k="
                f"{centroid_intermediate_top_k}, num_centroids={num_centroids}"
            )

    @classmethod
    def _required_layer_types(
        cls, config: Any, num_hidden_layers: int
    ) -> tuple[str, ...]:
        layer_types = cls._sequence_field(
            config,
            "layer_types",
        )
        if len(layer_types) != num_hidden_layers:
            raise ValueError(
                "Gemma4 MTP assistant layer_types must match num_hidden_layers: "
                f"len(layer_types)={len(layer_types)}, "
                f"num_hidden_layers={num_hidden_layers}"
            )
        unknown = sorted(set(layer_types) - GEMMA4_MTP_VALID_LAYER_TYPES)
        if unknown:
            raise ValueError(f"Unsupported Gemma4 MTP assistant layer types: {unknown}")
        return layer_types

    @classmethod
    def _required_int(cls, config: Any, key: str, *, context: str) -> int:
        value = _config_value(config, key)
        if value is None:
            raise ValueError(f"Missing {context} {key}")
        return cls._coerce_int(
            value,
            key=key,
            context=context,
        )

    @classmethod
    def _optional_int(cls, config: Any, key: str, *, context: str) -> int | None:
        value = _config_value(config, key)
        if value is None:
            return None
        return cls._coerce_int(
            value,
            key=key,
            context=context,
        )

    @classmethod
    def _optional_bool(
        cls, config: Any, key: str, *, context: str, default: bool
    ) -> bool:
        value = _config_value(config, key, default)
        if not isinstance(value, bool):
            raise ValueError(f"{context} {key} must be a boolean, got {value!r}")
        return value

    @classmethod
    def _coerce_int(cls, value: Any, *, key: str, context: str) -> int:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{context} {key} must be an integer, got {value!r}")
        return int(value)

    @classmethod
    def _required_positive_int(cls, config: Any, key: str, *, context: str) -> int:
        value = cls._required_int(
            config,
            key,
            context=context,
        )
        if value <= 0:
            raise ValueError(f"{context} {key} must be positive, got {value}")
        return value

    @classmethod
    def _architectures(cls, config: Any, *, strict: bool) -> tuple[str, ...]:
        architectures = _config_value(config, "architectures", ()) or ()
        if isinstance(architectures, str):
            if strict:
                raise ValueError(
                    "assistant architectures must be a non-string sequence"
                )
            return (architectures,)
        if not isinstance(architectures, Sequence):
            if strict:
                raise ValueError("assistant architectures must be a sequence")
            return ()
        names: list[str] = []
        for arch in architectures:
            if not isinstance(arch, str):
                if strict:
                    raise ValueError("assistant architectures entries must be strings")
                continue
            names.append(arch)
        return tuple(names)

    @classmethod
    def _sequence_field(cls, config: Any, key: str) -> tuple[str, ...]:
        value = _config_value(config, key, ()) or ()
        if isinstance(value, str):
            raise ValueError(f"{key} must be a non-string sequence")
        if not isinstance(value, Sequence):
            raise ValueError(f"{key} must be a sequence")
        if any(not isinstance(item, str) for item in value):
            raise ValueError(f"{key} entries must be strings")
        return tuple(value)


def _text_config(config: Any | None) -> Any | None:
    if config is None:
        return None
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        return get_text_config()
    return _config_value(config, "text_config", config)


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)
