# SPDX-License-Identifier: Apache-2.0
"""Load the target config so vLLM can apply its MTP override to split drafters."""

from __future__ import annotations

import copy
from typing import Any

from transformers import PretrainedConfig


class Qwen35MTPDrafterConfig(PretrainedConfig):
    """Rewrite a split ``qwen3_5_mtp`` config into its target's config."""

    model_type = "qwen3_5_mtp"

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any) -> Any:
        from transformers import Qwen3_5Config, Qwen3_5MoeConfig

        config_dict = copy.deepcopy(config_dict)
        text_config = config_dict.get("text_config") or {}
        is_moe = text_config.get("model_type") == "qwen3_5_moe_text"
        config_dict["model_type"] = "qwen3_5_moe" if is_moe else "qwen3_5"
        # Split drafters declare no architecture; vLLM's MTP override reads
        # the target's.
        config_dict.setdefault(
            "architectures",
            [
                "Qwen3_5MoeForConditionalGeneration"
                if is_moe
                else "Qwen3_5ForConditionalGeneration"
            ],
        )
        target_cls = Qwen3_5MoeConfig if is_moe else Qwen3_5Config
        return target_cls.from_dict(config_dict, **kwargs)
