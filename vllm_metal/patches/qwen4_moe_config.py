# SPDX-License-Identifier: Apache-2.0
"""Load qwen4_moe configs as Transformers' Qwen4ExpConfig, as vllm#71659 does.

The model-compat hook imports this in every vLLM process, so it imports only
Transformers. mlx-vlm runs the model.
"""

from __future__ import annotations

import copy
from typing import Any

from transformers import PretrainedConfig


class Qwen4MoeConfig(PretrainedConfig):
    """Rewrite a ``qwen4_moe`` config into the ``qwen4_exp`` config vLLM serves."""

    model_type = "qwen4_moe"

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs: Any) -> Any:
        from transformers import Qwen4ExpConfig

        config_dict = copy.deepcopy(config_dict)
        for section in ("text", "vision"):
            sub_config = config_dict.get(f"{section}_config")
            if sub_config is not None:
                sub_config["model_type"] = f"qwen4_exp_{section}"
        config_dict["model_type"] = "qwen4_exp"
        return Qwen4ExpConfig.from_dict(config_dict, **kwargs)
