# SPDX-License-Identifier: Apache-2.0
"""QSA indexer keys kept in each attention page after its K/V rows.

Page ``b`` of a QSA layer holds block ``b``'s K/V rows, then one compressed key
per group of ``compress_ratio`` tokens in the block, then the raw keys of the
block's open group. The scheduler's block table and ``KVCacheStorage`` own
those rows exactly as they own K/V.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
import torch
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_metal.attention.caches.storage import CacheViews


@dataclass(frozen=True, kw_only=True)
class QSAAttentionSpec(AttentionSpec):
    """AttentionSpec whose pages also hold a QSA indexer's group keys.

    A page is a whole number of index rows: the K/V bytes rounded up to a row,
    then the compressed rows, then the open-group rows.
    """

    compress_ratio: int
    index_head_dim: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.page_size_padded is None:
            rows = self.open_row_start + self.compress_ratio
            object.__setattr__(self, "page_size_padded", rows * self.index_row_bytes)

    @property
    def index_row_bytes(self) -> int:
        return self.index_head_dim * get_dtype_size(self.dtype)

    @property
    def compressed_row_start(self) -> int:
        """Return the first index row after the page's K/V bytes."""
        return -(-self.unpadded_page_size_bytes // self.index_row_bytes)

    @property
    def open_row_start(self) -> int:
        """Return the first open-group row, after one row per complete group."""
        return self.compressed_row_start + self.block_size // self.compress_ratio


class QSAIndexerCache:
    """Per-layer compressed and open-group index keys in the attention pages.

    Each layer's pages are viewed as one ``[num_blocks * page_rows, head_dim]``
    array, whose size spans the whole pool so gathers use 64-bit offsets.
    """

    @classmethod
    def from_upstream(cls, storage, names):
        """Bind each layer's pages as flat index rows."""
        spec = storage.specs[names[0]]
        width = spec.index_head_dim
        page_rows = spec.page_size_bytes // spec.index_row_bytes
        views = []
        for name in names:
            pages = storage.tensors[name]
            views.append(
                torch.as_strided(
                    pages,
                    (pages.shape[0] * page_rows, width),
                    (width, 1),
                    pages.storage_offset(),
                )
            )
        return cls(storage.views(views), spec)

    def __init__(self, rows: CacheViews, spec: QSAAttentionSpec) -> None:
        self.rows = rows
        self._page_rows = spec.page_size_bytes // spec.index_row_bytes
        self._compressed_start = spec.compressed_row_start
        self._open_start = spec.open_row_start

    def gather_compressed(
        self, layer_idx: int, block_ids: mx.array, rows: mx.array
    ) -> mx.array:
        """Read the compressed keys at ``rows`` of pages ``block_ids``."""
        return self.rows[layer_idx][self._flat(block_ids, self._compressed_start, rows)]

    def gather_open(
        self, layer_idx: int, block_ids: mx.array, rows: mx.array
    ) -> mx.array:
        """Read the open-group raw keys at ``rows`` of pages ``block_ids``."""
        return self.rows[layer_idx][self._flat(block_ids, self._open_start, rows)]

    def write_compressed(
        self, layer_idx: int, keys: mx.array, block_ids: mx.array, rows: mx.array
    ) -> None:
        """Write compressed keys to ``rows`` of pages ``block_ids``."""
        self._write(
            layer_idx, keys, self._flat(block_ids, self._compressed_start, rows)
        )

    def write_open(
        self,
        layer_idx: int,
        keys: mx.array,
        block_ids: mx.array,
        rows: mx.array,
        *,
        after: Sequence[mx.array] = (),
    ) -> None:
        """Write open-group raw keys to ``rows`` of pages ``block_ids``.

        The write lands after ``after``, the open rows the step read, since a
        new open group reuses its page's rows.
        """
        self.rows.storage.depend(after)
        self._write(layer_idx, keys, self._flat(block_ids, self._open_start, rows))

    def _flat(self, block_ids: mx.array, start: int, rows: mx.array) -> mx.array:
        return block_ids * self._page_rows + start + rows

    def _write(self, layer_idx: int, keys: mx.array, flat_rows: mx.array) -> None:
        from vllm_metal.metal import get_ops

        # An index-assign on a page view would never reach the shared backing.
        self.rows[layer_idx] = get_ops().gdn_state_scatter(
            self.rows[layer_idx],
            keys.astype(self.rows[layer_idx].dtype),
            flat_rows.astype(mx.int32),
        )
