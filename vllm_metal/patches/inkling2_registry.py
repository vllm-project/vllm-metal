# SPDX-License-Identifier: Apache-2.0
"""Text-serving and DSpark metadata for Inkling Mini on vLLM before 0.35."""

from vllm.model_executor.models.llama import LlamaForCausalLM
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig


class Inkling2LoopForConditionalGeneration(LlamaForCausalLM):
    """Expose the text generation interface; MLX-VLM executes the model."""

    def __init__(self, *, vllm_config, prefix=""):
        raise NotImplementedError("Inkling Mini requires the Metal MLX model runner")


class Inkling2DSparkModel(LlamaForCausalLM):
    """Expose Inkling 2 DSpark draft metadata to vLLM's speculator config."""

    speculator_config_class = DSparkSpeculatorConfig

    def __init__(self, *, vllm_config, prefix=""):
        raise NotImplementedError(
            "Inkling 2 DSpark requires the Metal MLX model runner"
        )
