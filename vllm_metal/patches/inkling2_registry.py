# SPDX-License-Identifier: Apache-2.0
"""Text-serving and DSpark metadata without importing Inkling's NVIDIA-only models."""

from vllm.model_executor.models.llama import LlamaForCausalLM
from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig


class Inkling2LoopForConditionalGeneration(LlamaForCausalLM):
    """Expose the text generation interface; MLX-VLM executes the model."""

    def __init__(self, *, vllm_config, prefix=""):
        raise NotImplementedError("Inkling Mini requires the Metal MLX model runner")


class MetalInkling2DSparkSpeculatorConfig(Inkling2DSparkSpeculatorConfig):
    """Reserve the whole trained block for the MLX drafter.

    vLLM's drafter requires ``num_speculative_tokens == draft_block_size - 1``.
    The MLX drafter accepts fewer tokens but still writes every slot of the
    trained block, so the scheduler must reserve all of them.
    """

    @property
    def num_lookahead_tokens(self) -> int:
        if not self.num_scheduled_spec_tokens:
            return 0
        return int(self.spec_config.draft_model_config.hf_config.draft_block_size)


class Inkling2DSparkModel(LlamaForCausalLM):
    """Expose Inkling 2 DSpark draft metadata to vLLM's speculator config."""

    speculator_config_class = MetalInkling2DSparkSpeculatorConfig

    def __init__(self, *, vllm_config, prefix=""):
        raise NotImplementedError(
            "Inkling 2 DSpark requires the Metal MLX model runner"
        )
