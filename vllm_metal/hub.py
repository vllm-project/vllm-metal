# SPDX-License-Identifier: Apache-2.0
"""Resolve Metal model assets using the engine's Hugging Face cache."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@dataclass(frozen=True, slots=True)
class HubCache:
    cache_dir: str | None = None
    token: str | bool | None = field(default=None, repr=False)

    @classmethod
    def from_config(cls, config: VllmConfig, *, draft: bool = False) -> HubCache:
        cache_dir = config.load_config.download_dir
        token = getattr(config.model_config, "hf_token", None)
        if draft and (spec := config.speculative_config) is not None:
            if (
                spec.draft_load_config
                and spec.draft_load_config.download_dir is not None
            ):
                cache_dir = spec.draft_load_config.download_dir
            if spec.draft_model_config and spec.draft_model_config.hf_token is not None:
                token = spec.draft_model_config.hf_token
        return cls(cache_dir, token)

    def snapshot(
        self,
        model: str | Path,
        *,
        revision: str | None = None,
        allow_patterns: list[str] | None = None,
        ignore_patterns: list[str] | str | None = None,
        local_files_only: bool = False,
        repo_only: bool = False,
    ) -> Path:
        # A GGUF repo:quant reference always identifies remote weights.
        path = Path(model)
        if not repo_only and path.exists():
            return path

        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                repo_id=str(model),
                revision=revision,
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
                cache_dir=self.cache_dir,
                token=self.token,
                local_files_only=local_files_only,
            )
        )

    def weights(self, model: str, *, revision: str, allow_patterns: list[str]) -> Path:
        """Use vLLM's indexed shard selection and weight format preference."""
        from vllm.model_executor.model_loader.weight_utils import (
            download_weights_from_hf,
        )

        return Path(
            download_weights_from_hf(
                model,
                cache_dir=self.cache_dir,
                revision=revision,
                allow_patterns=allow_patterns,
            )
        )

    def file(self, model: str, filename: str, *, revision: str | None = None) -> Path:
        if Path(model).is_dir():
            return Path(model) / filename

        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo_id=model,
                filename=filename,
                revision=revision,
                cache_dir=self.cache_dir,
                token=self.token,
            )
        )


DEFAULT_HUB_CACHE = HubCache()
