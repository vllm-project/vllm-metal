# SPDX-License-Identifier: Apache-2.0
"""Where each opt-in Metal feature is served.

The features below are implemented in the single-process MLX generate runner.
Every other way to serve a model is a path with its own runner or process
layout, and a feature works there only once someone wires it in. So a feature
is refused on a path unless its row lists that path: a new feature or a new
path starts out refused everywhere else, with no rejection to write.

To support a combination, add the path to the feature's row with a test.
"""

from __future__ import annotations

from collections.abc import Collection
from enum import Enum
from typing import TYPE_CHECKING

from vllm_metal.config import moe_expert_cache_bytes

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class Mode(Enum):
    """A feature or a path. The value is its name in refusal messages."""

    LORA = "LoRA"
    SPEC_DECODE = "speculative decoding"
    SLEEP = "sleep mode"
    MOE_OFFLOAD = "MoE expert offloading"
    TURBOQUANT = "TurboQuant"
    KV_OFFLOAD = "KV offloading"
    MASKED_TOKEN_IDS = "masked token ids"
    VIDEO_PRUNING = "video token pruning"
    # Both a feature of the generate runner and a path for the features above.
    PIPELINE_PARALLEL = "pipeline parallelism"
    DATA_PARALLEL = "data parallelism"
    DIFFUSION = "diffusion models"
    POOLING = "pooling models"
    MPS = "the PyTorch MPS backend"


_PATHS = (
    Mode.PIPELINE_PARALLEL,
    Mode.DATA_PARALLEL,
    Mode.DIFFUSION,
    Mode.POOLING,
    Mode.MPS,
)

SERVED_ON: dict[Mode, frozenset[Mode]] = {
    # Non-last pipeline stages rebuild request state without lora_id, so their
    # layers would run without the adapter. Diffusion and MPS runners have no
    # LoRA interface.
    Mode.LORA: frozenset({Mode.POOLING}),
    # The pipeline forward produces no target hidden states, and drafts would
    # run only on the last stage. Pooling never samples. MPS serves greedy
    # EAGLE3 (see configure_mps).
    Mode.SPEC_DECODE: frozenset({Mode.MPS}),
    # Sleep re-creates the MLX runner's paged KV storage in place. The MPS
    # runner has no such storage.
    Mode.SLEEP: frozenset(
        {
            Mode.DIFFUSION,
            Mode.POOLING,
            Mode.PIPELINE_PARALLEL,
            Mode.DATA_PARALLEL,
        }
    ),
    # Experts stream into the SwitchGLU and SwitchMLP layers of one in-process
    # mlx-lm generation model. Pipeline stages split that model, data
    # parallelism serves dense models only, and the diffusion model loads
    # through MLX-VLM.
    Mode.MOE_OFFLOAD: frozenset(),
    # The diffusion decoder's bidirectional canvas needs the mm_prefix kernel
    # or the recompute, and neither reads a TurboQuant cache.
    Mode.TURBOQUANT: frozenset(
        {Mode.POOLING, Mode.PIPELINE_PARALLEL, Mode.DATA_PARALLEL}
    ),
    # The host pool lives in one process, and each data-parallel engine would
    # cap the same disk root and evict the others' files. The connector takes
    # one full-attention KV group; diffusion models add a sliding-window one.
    Mode.KV_OFFLOAD: frozenset(),
    # The diffusion sampler does not apply the mask, and pipeline parallelism
    # is untested with it.
    Mode.MASKED_TOKEN_IDS: frozenset({Mode.MPS, Mode.DATA_PARALLEL}),
    # Only the generate runner's native multimodal path places the pruned
    # videos' embeddings and M-RoPE positions; the model family is checked
    # once the backbone mode is known.
    Mode.VIDEO_PRUNING: frozenset(),
    # Stages slice the generate runner's layers; no other runner has a split
    # path. Under data parallelism each replica would need its own ring
    # bootstrap and ports.
    Mode.PIPELINE_PARALLEL: frozenset(),
    # Each replica is an independent engine.
    Mode.DATA_PARALLEL: frozenset({Mode.DIFFUSION, Mode.POOLING}),
}


def active_modes(
    vllm_config: VllmConfig,
    *,
    backend: str,
    turboquant: bool,
    serves_diffusion: bool,
) -> set[Mode]:
    """The features and paths a config turns on."""
    # Imports vLLM modules that are not loadable while the platform loads.
    from vllm_metal.v1.kv_offload.config import kv_offloading_requested

    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    is_on = {
        Mode.LORA: vllm_config.lora_config is not None,
        Mode.SPEC_DECODE: vllm_config.speculative_config is not None,
        Mode.SLEEP: model_config is not None and model_config.enable_sleep_mode,
        Mode.MOE_OFFLOAD: bool(moe_expert_cache_bytes(vllm_config.additional_config)),
        Mode.TURBOQUANT: turboquant,
        Mode.KV_OFFLOAD: kv_offloading_requested(vllm_config),
        Mode.MASKED_TOKEN_IDS: bool(getattr(model_config, "masked_token_ids", None)),
        Mode.VIDEO_PRUNING: _video_pruning_requested(model_config),
        Mode.PIPELINE_PARALLEL: parallel_config.pipeline_parallel_size > 1,
        Mode.DATA_PARALLEL: parallel_config.data_parallel_size > 1,
        Mode.DIFFUSION: serves_diffusion,
        Mode.POOLING: (
            model_config is not None and model_config.runner_type == "pooling"
        ),
        Mode.MPS: backend == "mps",
    }
    return {mode for mode, on in is_on.items() if on}


def _video_pruning_requested(model_config: object | None) -> bool:
    multimodal_config = getattr(model_config, "multimodal_config", None)
    return multimodal_config is not None and bool(
        multimodal_config.is_multimodal_pruning_enabled()
    )


def refuse_unserved(active: Collection[Mode]) -> None:
    """Raise when an active feature meets an active path its row omits."""
    for feature, served_on in SERVED_ON.items():
        if feature not in active:
            continue
        for path in _PATHS:
            if path in active and path is not feature and path not in served_on:
                raise NotImplementedError(
                    f"Metal does not support {feature.value} with {path.value}."
                )
