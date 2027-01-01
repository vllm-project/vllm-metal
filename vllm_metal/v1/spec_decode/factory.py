# SPDX-License-Identifier: Apache-2.0
"""Construct the proposer and any target feature capture before KV planning."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm_metal.hub import HubCache
from vllm_metal.v1.spec_decode.draft_model_proposer import DraftModelProposer
from vllm_metal.v1.spec_decode.mtp.gemma4.assistant import Gemma4MTPAssistantSource
from vllm_metal.v1.spec_decode.mtp.gemma4.proposer import Gemma4MTPProposer
from vllm_metal.v1.spec_decode.mtp.qwen import build_qwen_mtp_proposer, is_qwen_mtp
from vllm_metal.v1.spec_decode.proposer import MetalProposer

if TYPE_CHECKING:
    from vllm_metal.patches.aux_hidden_states import TargetAuxCapture
    from vllm_metal.v1.model_runner import MetalModelRunner


def build_proposer(
    runner: MetalModelRunner,
) -> tuple[MetalProposer | None, TargetAuxCapture | None]:
    config = runner.vllm_config
    spec = config.speculative_config
    if spec is None:
        return None, None
    if is_qwen_mtp(spec):
        return build_qwen_mtp_proposer(runner), None
    if Gemma4MTPAssistantSource.is_gemma4_mtp(spec):
        return Gemma4MTPProposer(runner), None
    if spec.method in ("dflash", "dspark"):
        from vllm_metal.v1.spec_decode.block.proposer import BlockDraftProposer

        block = BlockDraftProposer.build(runner)
        return block, block.target_capture(runner._forward_model)
    if spec.method == "draft_model":
        draft = DraftModelProposer.build(
            hub=HubCache.from_config(config, draft=True),
            speculative_config=spec,
            parallel_config=config.parallel_config,
            controller=runner._spec_decode_controller,
            model_adapter=runner._model_adapter,
            max_model_len=spec.draft_model_config.max_model_len,
            max_num_seqs=runner.scheduler_config.max_num_seqs,
            block_size=runner.cache_config.block_size,
            allow_deferred_zero_k_ingest=not config.cache_config.enable_prefix_caching,
        )
        return draft, None
    if spec.method == "ngram":
        from vllm_metal.v1.spec_decode.ngram_proposer import NgramProposer

        return NgramProposer(
            vllm_config=config, controller=runner._spec_decode_controller
        ), None
    raise NotImplementedError(
        f"Speculative method {spec.method!r} is not supported on Metal "
        "(supported: Gemma4 MTP, Qwen3.5 MTP, draft_model, ngram, dflash, dspark)."
    )
