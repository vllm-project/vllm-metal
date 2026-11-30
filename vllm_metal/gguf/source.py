# SPDX-License-Identifier: Apache-2.0
"""Resolved GGUF load identity carried from vLLM config to the loader."""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from huggingface_hub import HfApi, get_cached_repo_tree, snapshot_download
from huggingface_hub import constants as hf_constants
from huggingface_hub.errors import IncompleteSnapshotError
from huggingface_hub.utils import filter_repo_objects

from vllm_metal.gguf.adapter import GGUFLoadError, GGUFModelAdapter

_GGUF_SUFFIX = ".gguf"
_REMOTE_REF_RE = re.compile(
    r"^[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*:[A-Za-z0-9_+-]+$"
)
_QUANT_TAG_RE = re.compile(
    r"(?:^|-)(?:I?Q\d[A-Za-z0-9_]*|F16|F32|BF16|MXFP\d[A-Za-z0-9_]*)$",
    re.IGNORECASE,
)
_REMOTE_PREFIXES = ("*.", "*-")
_REMOTE_SUFFIXES = ("-*", "")
_SHARD_NAME_RE = re.compile(r"-\d+-of-(\d+)\.gguf$")
# Multimodal projector files carry quant tags too, e.g. mmproj-BF16.gguf.
_PROJECTOR_MARKER = "mmproj"
# So do speculative drafts that lead with their method, e.g. mtp-Qwen3.8-27B-Q8_0.gguf.
_DRAFT_PREFIXES = ("mtp-", "dflash-")
_SUPPORTED_REMOTE_TAGS = frozenset(
    {
        "Q8_0",
        "Q4_0",
        "Q4_1",
        "Q5_0",
        "Q5_1",
        "Q2_K",
        "Q2_K_S",
        "Q2_K_M",
        "Q2_K_L",
        "Q3_K",
        "Q3_K_S",
        "Q3_K_M",
        "Q3_K_L",
        "Q4_K_S",
        "Q4_K_M",
        "Q4_K_L",
        "Q5_K_S",
        "Q5_K_M",
        "Q5_K_L",
        "Q6_K",
        "Q6_K_L",
        "IQ4_NL",
        "IQ4_XS",
        "IQ3_S",
        "IQ3_M",
        "IQ3_XS",
        "IQ3_XXS",
        "IQ2_M",
        "IQ2_S",
        "IQ2_XS",
        "IQ2_XXS",
        "F16",
        "F32",
        "BF16",
    }
)
_CONFIG_ALLOW_PATTERNS = ("config.json", "generation_config.json")


@dataclass(frozen=True, slots=True)
class RemoteGGUFReference:
    """Hugging Face ``repo_id:quant`` GGUF weight reference."""

    repo_id: str
    quant_type: str

    @classmethod
    def parse(cls, value: str) -> Self | None:
        if not _REMOTE_REF_RE.fullmatch(value):
            return None
        repo_id, quant_type = value.rsplit(":", 1)
        if _QUANT_TAG_RE.search(quant_type) is None:
            return None
        return cls(repo_id=repo_id, quant_type=quant_type)

    @property
    def value(self) -> str:
        return f"{self.repo_id}:{self.quant_type}"

    @property
    def allow_patterns(self) -> tuple[str, ...]:
        return tuple(
            f"{prefix}{normalized_quant}{suffix}{_GGUF_SUFFIX}"
            for normalized_quant in (self.quant_type.upper(), self.quant_type.lower())
            for prefix, suffix in itertools.product(_REMOTE_PREFIXES, _REMOTE_SUFFIXES)
        )

    def validate_tag(self) -> None:
        if self.quant_type.upper() not in _SUPPORTED_REMOTE_TAGS:
            supported = ", ".join(sorted(_SUPPORTED_REMOTE_TAGS))
            raise ValueError(
                f"Remote GGUF tag {self.quant_type!r} is not supported by "
                f"vllm-metal; supported tags: {supported}."
            )

    def resolve(
        self,
        *,
        cache_dir: str | None,
        revision: str | None,
        ignore_patterns: list[str] | str | None,
        token: bool | str | None,
    ) -> str:
        # vLLM pins the engine revision to the config repo's commit; resolving
        # it here re-resolves the requested revision for this weights repo.
        revision = HfApi().resolve_revision(
            self.repo_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=hf_constants.HF_HUB_OFFLINE,
            token=token,
        )
        snapshot_dir = None
        if hf_constants.HF_HUB_OFFLINE:
            try:
                snapshot_dir = Path(
                    snapshot_download(
                        repo_id=self.repo_id,
                        cache_dir=cache_dir,
                        allow_patterns=list(self.allow_patterns),
                        ignore_patterns=ignore_patterns,
                        revision=revision,
                        token=token,
                        local_files_only=True,
                    )
                )
            except IncompleteSnapshotError:
                # Raised only with a cached repo listing; select from it like online.
                repo_files = [
                    file.path
                    for file in get_cached_repo_tree(
                        self.repo_id, revision=revision, cache_dir=cache_dir
                    )
                ]
            else:
                repo_files = [
                    path.relative_to(snapshot_dir).as_posix()
                    for path in snapshot_dir.rglob("*")
                    if path.is_file()
                ]
        else:
            repo_files = HfApi().list_repo_files(
                repo_id=self.repo_id,
                revision=revision,
                token=token,
            )
        filename = self._select_single_filename(
            sorted(
                filter_repo_objects(
                    repo_files,
                    allow_patterns=list(self.allow_patterns),
                    ignore_patterns=ignore_patterns,
                )
            )
        )
        if snapshot_dir is None:
            snapshot_dir = Path(
                snapshot_download(
                    repo_id=self.repo_id,
                    cache_dir=cache_dir,
                    allow_patterns=[filename],
                    revision=revision,
                    token=token,
                    local_files_only=hf_constants.HF_HUB_OFFLINE,
                )
            )
        return str(snapshot_dir / filename)

    def _select_single_filename(self, filenames: list[str]) -> str:
        filenames = [
            filename
            for filename in filenames
            if _PROJECTOR_MARKER not in (basename := Path(filename).name.lower())
            and not basename.startswith(_DRAFT_PREFIXES)
        ]
        if not filenames:
            raise ValueError(
                f"No {self.quant_type!r} GGUF file found in remote repository "
                f"{self.repo_id!r}."
            )
        # A shard set next to its merged <stem>.gguf counts as that one file.
        merged_names = sorted(
            {_SHARD_NAME_RE.sub(_GGUF_SUFFIX, filename) for filename in filenames}
        )
        if any(name not in filenames for name in merged_names):
            raise ValueError(
                f"Remote sharded GGUF files are not supported yet: {self.value!r}."
            )
        if len(merged_names) != 1:
            names = ", ".join(merged_names)
            raise ValueError(
                f"Remote GGUF reference {self.value!r} matched multiple files: {names}."
            )
        return merged_names[0]


@dataclass(frozen=True, slots=True)
class GGUFLoadSource:
    """Local GGUF weights and companion model config."""

    weights_path: str
    config_dir: str

    @classmethod
    def from_model_config(
        cls,
        model_config: Any,
        load_config: Any | None = None,
    ) -> GGUFLoadSource | None:
        if model_config.quantization != "gguf":
            return None

        weights_ref = model_config.model_weights
        cache_dir = None if load_config is None else load_config.download_dir
        ignore_patterns = None if load_config is None else load_config.ignore_patterns
        token = model_config.hf_token
        remote_ref = RemoteGGUFReference.parse(weights_ref)
        if remote_ref is not None:
            remote_ref.validate_tag()
        elif not cls.is_weights_path(weights_ref):
            raise ValueError(
                "GGUF model_config must carry a local .gguf path or remote "
                f"repo_id:quant reference in model_weights; got {weights_ref!r}."
            )

        config_dir = cls._resolve_companion_source(
            model_config.model,
            cache_dir=cache_dir,
            revision=model_config.revision,
            token=token,
            allow_patterns=_CONFIG_ALLOW_PATTERNS,
        )
        if remote_ref is None:
            weights_path = weights_ref
        else:
            # The loader rejects the same families, but only after the download.
            GGUFModelAdapter.validate_config_model_type(
                cls._read_config_model_type(config_dir)
            )
            weights_path = remote_ref.resolve(
                cache_dir=cache_dir,
                revision=model_config.revision,
                ignore_patterns=ignore_patterns,
                token=token,
            )
        return cls(
            weights_path=weights_path,
            config_dir=config_dir,
        )

    @classmethod
    def vocab_overrides(
        cls,
        weights_ref: str,
        config_source: str,
        *,
        cache_dir: str | None,
        revision: str | None,
        token: bool | str | None,
    ) -> dict[str, Any]:
        """``hf_overrides`` that give vLLM the vocab a local .gguf holds.

        A trimmed-vocab family's file has fewer embedding rows than its config's
        ``vocab_size``; without these, vLLM accepts token ids the model cannot
        index. Only a trimmed-vocab config opens the file. A remote reference is
        not downloaded yet, so it gets none, as in vllm-gguf-plugin.
        """
        if not cls.is_weights_path(weights_ref) or not Path(weights_ref).is_file():
            return {}
        config_dir = cls._resolve_companion_source(
            config_source,
            cache_dir=cache_dir,
            revision=revision,
            token=token,
            allow_patterns=_CONFIG_ALLOW_PATTERNS,
        )
        config = cls._read_config(config_dir)
        model_type = str(config.get("model_type", ""))
        if GGUFModelAdapter.trimmed_vocab_arch(model_type) is None:
            return {}
        from vllm_metal.gguf.loader import GGUFModelLoader

        gguf_arch, embedding_rows = GGUFModelLoader.read_vocab_header(weights_ref)
        arch = GGUFModelAdapter.resolve_arch(
            gguf_arch=gguf_arch, config_model_type=model_type
        )
        return GGUFModelAdapter.vocab_overrides(
            config, arch=arch, embedding_rows=embedding_rows
        )

    @staticmethod
    def is_weights_path(value: str) -> bool:
        return value.endswith(_GGUF_SUFFIX)

    @staticmethod
    def is_sharded_weights_path(value: str) -> bool:
        # A -00001-of-00001.gguf set is one complete file and loads as such.
        match = _SHARD_NAME_RE.search(value)
        return match is not None and int(match.group(1)) > 1

    @staticmethod
    def _resolve_companion_source(
        source: str,
        *,
        cache_dir: str | None,
        revision: str | None,
        token: bool | str | None,
        allow_patterns: tuple[str, ...],
    ) -> str:
        source_path = Path(source)
        if source_path.exists() or source_path.is_absolute():
            return source
        return snapshot_download(
            repo_id=source,
            cache_dir=cache_dir,
            allow_patterns=list(allow_patterns),
            revision=revision,
            token=token,
        )

    @staticmethod
    def _read_config(config_dir: str) -> dict[str, Any]:
        config_file = Path(config_dir) / "config.json"
        if not config_file.is_file():
            raise GGUFLoadError(f"No config.json in config_dir {config_dir!r}")
        return json.loads(config_file.read_text())

    @classmethod
    def _read_config_model_type(cls, config_dir: str) -> str:
        return str(cls._read_config(config_dir).get("model_type", ""))
