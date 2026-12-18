# SPDX-License-Identifier: Apache-2.0
"""Composable paged block-draft engine over scheduler-owned draft KV.

All parallel block speculators (DFlash, Qwen3 DSpark, Inkling 2 DSpark, and
Speculators variants) share this two-phase paged execution engine:

1. ``write_context`` mixes target tap features via :class:`FeatureMixer`,
   projects per-layer context K/V via :class:`BlockLayerRunner`, and scatters
   persistent context KV into scheduler-owned pages.
2. ``compile_block`` / ``compile_draft`` embeds the anchor/mask block, writes
   temporary block K/V slots, runs ``paged_attention_tiled`` (including
   block-anchored sliding windows), and decodes proposals via
   :class:`ProposalHead`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

import mlx.core as mx
import mlx.nn as nn

from vllm_metal.attention.block_tables import build_block_tables
from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.metal import get_ops
from vllm_metal.v1.spec_decode.draft_checkpoint import (
    validate_anchor_metadata,
    validate_num_draft_tokens,
)
from vllm_metal.v1.spec_decode.proposer import validate_scheduler_blocks

if TYPE_CHECKING:
    from vllm_metal.patches.aux_hidden_states import TargetAuxCapture

_Result = TypeVar("_Result")


@dataclass(frozen=True)
class BlockDraftGeometry:
    """Draft transformer and KV-cache geometry shared across block speculators."""

    name: str
    hidden_size: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    block_size: int
    target_layer_ids: tuple[int, ...]
    context_windows: tuple[int | None, ...]
    causal_blocks: bool
    activation_dtype: mx.Dtype
    block_anchored_window: bool = True


class FeatureMixer(Protocol):
    """Axis 1: project or fuse captured target tap features per draft layer."""

    def mix_contexts(self, features: Sequence[mx.array]) -> tuple[mx.array, ...]:
        """Return one ``[T, hidden_size]`` context tensor per draft layer."""
        ...


class BlockLayerRunner(Protocol):
    """Axis 2: context K/V projection and per-layer block Q/K/V + MLP steps."""

    def project_context_kv(
        self, layer_idx: int, context: mx.array, offsets: mx.array
    ) -> tuple[mx.array, mx.array]:
        """Project ``context`` ``[T, H]`` to ``(k, v)`` ``[T, H_kv, D]``."""
        ...

    def init_block_state(self, embeddings: mx.array) -> Any:
        """Initialize the per-layer recurrence state from ``[B, W, H]`` embeddings."""
        ...

    def begin_block_layer(
        self, layer_idx: int, state: Any, offsets: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, Any]:
        """Return dense ``(q, bk, bv, saved_state)`` with ``[B*W, heads, D]``."""
        ...

    def end_block_layer(
        self, layer_idx: int, saved_state: Any, attn_out: mx.array
    ) -> Any:
        """Apply output projection, residual, and MLP to ``[B, W, H_q*D]``."""
        ...


class ProposalHead(Protocol):
    """Axis 3: block embedding construction and token proposal head."""

    # DFlash predicts after its anchor; DSpark predicts from its anchor.
    extra_slots: int
    needs_anchor_features: bool
    tokens_kwargs: Mapping[str, Any]

    def block_width(self, num_draft_tokens: int) -> int:
        """Number of temporary block slots run through draft attention."""
        ...

    def validate_options(self, **kwargs: Any) -> None:
        """Eagerly validate head-specific compile options before tracing."""
        ...

    def embed_block(
        self, anchors: mx.array, num_draft_tokens: int, **kwargs: Any
    ) -> mx.array:
        """Embed one anchor and its mask slots to ``[B, block_width, H]``."""
        ...

    def decode(
        self,
        state: Any,
        anchors: mx.array,
        *,
        num_draft_tokens: int,
        **kwargs: Any,
    ) -> Any:
        """Decode final block layer state into draft outputs."""
        ...

    def extract_tokens(self, output: Any) -> mx.array:
        """Extract greedy ``[B, num_draft_tokens]`` token IDs from ``decode``."""
        ...


@dataclass(frozen=True)
class BlockDraftSpec:
    """Complete pluggable specification for one block-draft checkpoint family."""

    geometry: BlockDraftGeometry
    mixer: FeatureMixer
    layers: BlockLayerRunner
    head: ProposalHead
    capture_factory: Callable[[nn.Module], TargetAuxCapture]


class ConcatLinearMixer:
    """Shared ``hidden_norm(fc(concat(features)))`` mixer (Qwen3 DFlash/DSpark)."""

    def __init__(
        self, fc: nn.Module, hidden_norm: nn.Module, *, num_layers: int
    ) -> None:
        self._fc = fc
        self._hidden_norm = hidden_norm
        self._num_layers = num_layers

    def mix_contexts(self, features: Sequence[mx.array]) -> tuple[mx.array, ...]:
        context = self._hidden_norm(self._fc(mx.concatenate(list(features), axis=-1)))
        return (context,) * self._num_layers


class BlockDraftPagedCache:
    """Bind the draft's views of the same allocation used by the target.

    The scheduler owns every physical page, including the temporary block.
    Only target-feature projections are committed context. Draft block K/V
    must be overwritten after verification, even when its tokens were accepted.
    """

    def __init__(
        self,
        spec: BlockDraftSpec,
        storage: KVCacheStorage,
        layer_names: tuple[str, ...],
        *,
        max_model_len: int,
    ) -> None:
        self.spec = spec
        self.storage = storage
        cfg = spec.geometry
        if (
            len(layer_names) != cfg.num_hidden_layers
            or len(set(layer_names)) != len(layer_names)
            or any(
                name not in storage.specs
                or storage.specs[name].num_kv_heads != cfg.num_key_value_heads
                or storage.specs[name].head_size != cfg.head_dim
                or storage.specs[name].head_size_v != cfg.head_dim
                for name in layer_names
            )
        ):
            raise ValueError(
                "Block draft cache layers must be distinct and match the checkpoint geometry"
            )
        layer_to_group: dict[str, int] = {}
        for group_idx, group in enumerate(storage.config.kv_cache_groups):
            for name in group.layer_names:
                if name in layer_names:
                    layer_to_group[name] = group_idx
        # Different groups own different block IDs and may overlay the same
        # physical cache bytes, so every forward takes one table per group.
        if len(layer_to_group) != len(layer_names):
            raise ValueError("Block draft layers must belong to scheduler cache groups")
        self.group_indices = tuple(
            dict.fromkeys(layer_to_group[name] for name in layer_names)
        )
        layer_group_slot = tuple(
            self.group_indices.index(layer_to_group[name]) for name in layer_names
        )
        layouts = {
            (storage.specs[name].block_size, storage.specs[name].dtype)
            for name in layer_names
        }
        if len(layouts) != 1:
            raise ValueError(
                "Block draft layers must share KV block size and precision"
            )
        self.cache = MetalPagedKVCache.from_upstream(storage, layer_names)
        self.block_size = self.cache.block_size
        self.max_model_len = min(max_model_len, cfg.max_position_embeddings)
        if self.cache.dtype not in (mx.float16, mx.bfloat16):
            raise ValueError("Paged block drafting requires FP16 or BF16 draft KV")
        if self.cache.head_dim not in (64, 96, 128, 256, 512):
            raise ValueError(
                "Paged block drafting requires a tiled-attention head size"
            )
        if self.cache.dtype != cfg.activation_dtype:
            raise ValueError("Block draft KV must preserve the checkpoint precision")

        def project_and_scatter(features, keys, values, offsets, slot_mappings):
            contexts = spec.mixer.mix_contexts(features)
            updated_keys, updated_values = [], []
            for i in range(cfg.num_hidden_layers):
                k, v = spec.layers.project_context_kv(i, contexts[i], offsets)
                k, v = get_ops().reshape_and_cache(
                    k,
                    v,
                    keys[i],
                    values[i],
                    slot_mappings[layer_group_slot[i]],
                )
                updated_keys.append(k)
                updated_values.append(v)
            return tuple(updated_keys), tuple(updated_values)

        self._layer_group_slot = layer_group_slot
        self._write_context = mx.compile(project_and_scatter)

    def _slots(self, blocks: Sequence[int], start: int, count: int) -> list[int]:
        validate_scheduler_blocks(
            "Block draft", blocks, self.block_size, total_positions=start + count
        )
        used = (start + count + self.block_size - 1) // self.block_size
        if any(block < 0 or block >= self.cache.num_blocks for block in blocks[:used]):
            raise ValueError(
                "Block draft scheduler block is outside the shared allocation"
            )
        return [
            blocks[p // self.block_size] * self.block_size + p % self.block_size
            for p in range(start, start + count)
        ]

    def _validate_group_blocks(
        self, group_blocks: Sequence[Sequence[int]]
    ) -> Sequence[Sequence[int]]:
        if len(group_blocks) != len(self.group_indices) or any(
            isinstance(entry, (int, str, bytes)) for entry in group_blocks
        ):
            raise ValueError(
                "Block draft requires one block table per draft scheduler cache group"
            )
        return group_blocks

    def write_context(
        self,
        features: Sequence[mx.array],
        spans: Sequence[tuple[Sequence[Sequence[int]], int, int]],
    ) -> None:
        """Write packed committed feature rows at their absolute positions.

        Each span is (scheduler block IDs, first position, row count). Features
        contain exactly those rows, in span order, without rejected target rows.
        """
        positions: list[int] = []
        slots_by_group: list[list[int]] = [[] for _ in self.group_indices]
        for group_blocks, start, count in spans:
            if start < 0 or count < 1 or start + count > self.max_model_len:
                raise ValueError("Block draft committed span exceeds the context limit")
            validated = self._validate_group_blocks(group_blocks)
            for group_slot, blocks in enumerate(validated):
                slots_by_group[group_slot].extend(self._slots(blocks, start, count))
            positions.extend(range(start, start + count))
        if not positions:
            return
        cfg = self.spec.geometry
        if len(features) != len(cfg.target_layer_ids) or any(
            f.shape != (len(positions), cfg.hidden_size)
            or f.dtype != cfg.activation_dtype
            for f in features
        ):
            raise ValueError(
                "Block draft features must match the committed rows and checkpoint precision"
            )
        offsets = mx.array(positions, dtype=mx.int32)
        slot_mappings = tuple(
            mx.array(slots, dtype=mx.int64) for slots in slots_by_group
        )
        keys, values = self._write_context(
            tuple(features),
            tuple(self.cache.key_caches),
            tuple(self.cache.value_caches),
            offsets,
            slot_mappings,
        )
        for i, (k, v) in enumerate(zip(keys, values, strict=True)):
            self.cache.replace_layer_cache(i, k, v)

    def compile_block(
        self,
        *,
        width: int,
        embed: Callable[[mx.array], mx.array],
        finish: Callable[..., _Result],
        takes_anchor_features: bool = False,
        takes_extra: bool = False,
    ) -> Callable[..., _Result]:
        """Compile checkpoint-specific embeddings/heads around shared attention.

        ``width`` is the actual write span: K+1 for DFlash, K for DSpark, and
        the trained block size for Inkling 2 DSpark. ``finish`` receives
        unnormalized block states and the anchor IDs (plus the anchors' target
        features with ``takes_anchor_features``), so each checkpoint keeps its
        own prediction alignment and normalization. Fixed-size block tables
        and device offsets allow replay as context grows. Scatter outputs
        remain explicit dependencies of the shared storage.
        """
        spec = self.spec
        cfg = spec.geometry
        if type(width) is not int or not 1 <= width <= cfg.block_size:
            raise ValueError("Block draft width must fit the trained block_size")
        table_width = (self.max_model_len + self.block_size - 1) // self.block_size
        scale = cfg.head_dim**-0.5
        layer_group_slot = self._layer_group_slot

        def run_layers(anchors, keys, values, tables, offsets, slots, ranges):
            embeddings = embed(anchors)
            if (
                embeddings.ndim != 3
                or embeddings.shape[:2] != (anchors.shape[0], width)
                or embeddings.shape[2] != cfg.hidden_size
                or embeddings.dtype != self.cache.dtype
            ):
                raise ValueError(
                    "Block draft embeddings must match the write span and KV precision"
                )
            batch = anchors.shape[0]
            boundaries = mx.arange(batch + 1, dtype=mx.int32) * width
            lengths = offsets + width
            state = spec.layers.init_block_state(embeddings)
            updated_keys, updated_values = [], []
            for i in range(cfg.num_hidden_layers):
                group_slot = layer_group_slot[i]
                q, bk, bv, saved = spec.layers.begin_block_layer(i, state, offsets)
                k, v = get_ops().reshape_and_cache(
                    bk,
                    bv,
                    keys[i],
                    values[i],
                    slots[group_slot],
                )
                # DFlash v1 and DSpark anchor prefix windows at the block start;
                # DFlash2 applies per-query sliding windows.
                window = cfg.context_windows[i]
                bidi_block = width > 1 and not (
                    window is not None and cfg.causal_blocks
                )
                out = get_ops().paged_attention_primitive(
                    q,
                    k,
                    v,
                    cfg.num_key_value_heads,
                    scale,
                    0.0,
                    tables[group_slot],
                    lengths,
                    boundaries,
                    self.block_size,
                    self.max_model_len,
                    -1 if window is None else window,
                    # A one-position block has no future block rows.
                    mm_prefix_ranges=ranges if bidi_block else None,
                    block_anchored_window=(
                        window is not None and cfg.block_anchored_window
                    ),
                )
                state = spec.layers.end_block_layer(
                    i, saved, out.reshape(batch, width, -1)
                )
                updated_keys.append(k)
                updated_values.append(v)
            return state, tuple(updated_keys), tuple(updated_values)

        if takes_anchor_features:
            if takes_extra:

                def forward_with_features(
                    anchors,
                    keys,
                    values,
                    tables,
                    offsets,
                    slots,
                    ranges,
                    anchor_features,
                    extra,
                ):
                    state, updated_keys, updated_values = run_layers(
                        anchors, keys, values, tables, offsets, slots, ranges
                    )
                    return (
                        finish(state, anchors, anchor_features, *extra),
                        updated_keys,
                        updated_values,
                    )

                compiled = mx.compile(forward_with_features)
            else:

                def forward_with_features(
                    anchors,
                    keys,
                    values,
                    tables,
                    offsets,
                    slots,
                    ranges,
                    anchor_features,
                ):
                    state, updated_keys, updated_values = run_layers(
                        anchors, keys, values, tables, offsets, slots, ranges
                    )
                    return (
                        finish(state, anchors, anchor_features),
                        updated_keys,
                        updated_values,
                    )

                compiled = mx.compile(forward_with_features)
        else:
            if takes_extra:

                def forward_plain_extra(
                    anchors, keys, values, tables, offsets, slots, ranges, extra
                ):
                    state, updated_keys, updated_values = run_layers(
                        anchors, keys, values, tables, offsets, slots, ranges
                    )
                    return (
                        finish(state, anchors, *extra),
                        updated_keys,
                        updated_values,
                    )

                compiled = mx.compile(forward_plain_extra)
            else:

                def forward_plain(
                    anchors, keys, values, tables, offsets, slots, ranges
                ):
                    state, updated_keys, updated_values = run_layers(
                        anchors, keys, values, tables, offsets, slots, ranges
                    )
                    return finish(state, anchors), updated_keys, updated_values

                compiled = mx.compile(forward_plain)

        def draft(
            anchors: mx.array,
            rows: Sequence[tuple[Sequence[Sequence[int]], int]],
            anchor_features: Sequence[mx.array] | None = None,
            extra: Sequence[mx.array] | None = None,
        ) -> _Result:
            validate_anchor_metadata(anchors, name=cfg.name)
            if len(rows) != anchors.shape[0]:
                raise ValueError("Block draft needs one block table per anchor")
            tables_by_group: list[list[list[int]]] = [[] for _ in self.group_indices]
            slots_by_group: list[list[int]] = [[] for _ in self.group_indices]
            offsets, ranges = [], []
            for group_blocks, length in rows:
                if length < 1 or length + width > self.max_model_len:
                    raise ValueError("Block draft block exceeds the context limit")
                validated = self._validate_group_blocks(group_blocks)
                used = (length + width + self.block_size - 1) // self.block_size
                for group_slot, blocks in enumerate(validated):
                    slots_by_group[group_slot].extend(
                        self._slots(blocks, length, width)
                    )
                    table = list(blocks[:used])
                    tables_by_group[group_slot].append(
                        table + [0] * (table_width - len(table))
                    )
                offsets.append(length)
                ranges.extend([(length, length + width - 1)] * width)
            built_tables = []
            for group_tables in tables_by_group:
                block_tables, kernel_block_size = build_block_tables(
                    group_tables, self.block_size
                )
                if kernel_block_size != self.block_size:
                    raise ValueError(
                        "Block draft currently requires a native cache block size"
                    )
                built_tables.append(block_tables)
            args: list[Any] = [
                anchors,
                tuple(self.cache.key_caches),
                tuple(self.cache.value_caches),
                tuple(built_tables),
                mx.array(offsets, dtype=mx.int32),
                tuple(mx.array(slots, dtype=mx.int64) for slots in slots_by_group),
                mx.array(ranges, dtype=mx.int32),
            ]
            if takes_anchor_features:
                if anchor_features is None:
                    raise ValueError(
                        "Block draft proposal head requires anchor_features"
                    )
                args.append(tuple(anchor_features))
            if takes_extra:
                if extra is None:
                    raise ValueError("Block draft sampling inputs are required")
                args.append(tuple(extra))
            result, keys, values = compiled(*args)
            for i, (k, v) in enumerate(zip(keys, values, strict=True)):
                self.cache.replace_layer_cache(i, k, v)
            return result

        return draft

    def compile_draft(
        self, *, num_draft_tokens: int, **kwargs: Any
    ) -> Callable[..., Any]:
        """Compile paged block attention + checkpoint proposal head.

        Validate external anchor values with the model's ``validate_anchors``
        before the repeated forward. Metadata validation remains in the graph.
        """
        cfg = self.spec.geometry
        head = self.spec.head
        validate_num_draft_tokens(
            num_draft_tokens,
            cfg.block_size,
            extra_slots=head.extra_slots,
            name=cfg.name,
        )
        head.validate_options(**kwargs)
        embed_override = kwargs.pop("embed", None)
        embed_kwargs = {} if embed_override is None else {"embed": embed_override}
        width = head.block_width(num_draft_tokens)
        if head.needs_anchor_features:
            return self.compile_block(
                width=width,
                embed=lambda anchors: head.embed_block(
                    anchors, num_draft_tokens, **embed_kwargs
                ),
                finish=lambda state, anchors, anchor_features: head.decode(
                    state,
                    anchors,
                    num_draft_tokens=num_draft_tokens,
                    anchor_features=anchor_features,
                    **kwargs,
                ),
                takes_anchor_features=True,
            )
        return self.compile_block(
            width=width,
            embed=lambda anchors: head.embed_block(
                anchors, num_draft_tokens, **embed_kwargs
            ),
            finish=lambda state, anchors: head.decode(
                state,
                anchors,
                num_draft_tokens=num_draft_tokens,
                **kwargs,
            ),
        )

    def compile_tokens(self, *, num_draft_tokens: int) -> Callable[..., mx.array]:
        """Compile greedy token-ID proposal for ``BlockDraftProposer``."""
        head = self.spec.head
        draft = self.compile_draft(
            num_draft_tokens=num_draft_tokens, **head.tokens_kwargs
        )
        if head.needs_anchor_features:
            return lambda anchors, rows, anchor_features: head.extract_tokens(
                draft(anchors, rows, anchor_features)
            )
        return lambda anchors, rows: head.extract_tokens(draft(anchors, rows))

    def compile_sampled_tokens(self, *, num_draft_tokens: int) -> Callable[..., Any]:
        """Compile a proposal that samples tokens and returns its support.

        The callable takes ``(anchors, rows, [anchor_features,] temperatures,
        seeds)`` and returns the sampling head's proposal output unchanged.
        ``temperatures`` is FP32 and ``seeds`` is INT64, one per request row.
        """
        head = self.spec.head
        if not getattr(head, "supports_sampling", False):
            raise NotImplementedError(
                f"{self.spec.geometry.name} does not support sampled drafting"
            )
        cfg = self.spec.geometry
        validate_num_draft_tokens(
            num_draft_tokens,
            cfg.block_size,
            extra_slots=head.extra_slots,
            name=cfg.name,
        )
        kwargs = head.tokens_kwargs
        head.validate_options(**kwargs)
        if head.needs_anchor_features:

            def finish(state, anchors, anchor_features, temperatures, seeds):
                return head.decode(
                    state,
                    anchors,
                    num_draft_tokens=num_draft_tokens,
                    anchor_features=anchor_features,
                    temperatures=temperatures,
                    seeds=seeds,
                    **kwargs,
                )
        else:

            def finish(state, anchors, temperatures, seeds):
                return head.decode(
                    state,
                    anchors,
                    num_draft_tokens=num_draft_tokens,
                    temperatures=temperatures,
                    seeds=seeds,
                    **kwargs,
                )

        draft = self.compile_block(
            width=head.block_width(num_draft_tokens),
            embed=lambda anchors: head.embed_block(anchors, num_draft_tokens),
            finish=finish,
            takes_anchor_features=head.needs_anchor_features,
            takes_extra=True,
        )
        if head.needs_anchor_features:
            return lambda anchors, rows, anchor_features, temperatures, seeds: draft(
                anchors,
                rows,
                anchor_features,
                extra=(temperatures, seeds),
            )
        return lambda anchors, rows, temperatures, seeds: draft(
            anchors, rows, extra=(temperatures, seeds)
        )
