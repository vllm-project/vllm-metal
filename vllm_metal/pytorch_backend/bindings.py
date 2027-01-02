# SPDX-License-Identifier: Apache-2.0

from functools import partial

import torch


def register_kernel_overrides():
    from vllm.triton_utils.dispatcher import register_kernels

    from vllm_metal.pytorch_backend import input_ops, sampling, speculative_ops

    module = "vllm.v1.worker.gpu.spec_decode.rejection_sampler"
    draft_module = "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator"
    sample_module = "vllm.v1.worker.gpu.sample"
    register_kernels(
        {
            f"{sample_module}.gumbel._temperature_kernel": sampling.temperature,
            f"{sample_module}.min_p._min_p_kernel": sampling.min_p,
            f"{sample_module}.logprob._ranks_kernel": sampling.ranks,
            "vllm.v1.worker.gpu.structured_outputs._apply_grammar_bitmask_kernel": (
                sampling.apply_grammar_bitmask
            ),
            f"{module}._gather_draft_sampled_kernel": speculative_ops.gather_draft_sampled,
            f"{module}._flatten_sampled_kernel": speculative_ops.flatten_sampled,
            f"{draft_module}._prepare_decode_inputs_kernel": (
                speculative_ops.prepare_decode_inputs
            ),
            f"{sample_module}.prompt_logprob._prompt_logprobs_token_ids_kernel": (
                input_ops.prompt_logprobs_token_ids
            ),
        }
    )


def _install_input_ops():
    from vllm.v1.worker.gpu import block_table, input_batch, model_runner
    from vllm.v1.worker.gpu.mm.rope import RopeState
    from vllm.v1.worker.gpu.model_states import mamba_hybrid
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
    from vllm.v1.worker.gpu.sample import sampler

    from vllm_metal.pytorch_backend import input_ops

    RopeState.prepare_positions = input_ops.prepare_rope_positions

    for name in (
        "prepare_prefill_inputs",
        "prepare_pos_seq_lens",
        "combine_sampled_and_draft_tokens",
        "expand_idx_mapping",
        "post_update",
        "post_update_num_computed_tokens",
    ):
        setattr(input_batch, name, getattr(input_ops, name))
        setattr(model_runner, name, getattr(input_ops, name))
    input_batch.get_num_sampled_and_rejected = input_ops.get_num_sampled_and_rejected
    sampler.get_num_sampled_and_rejected = input_ops.get_num_sampled_and_rejected
    block_table.BlockTables.gather_block_tables = input_ops.gather_block_tables
    block_table.BlockTables.apply_staged_writes = input_ops.apply_block_table_writes
    block_table.BlockTables.compute_slot_mappings = input_ops.compute_slot_mappings
    block_table.BlockTables._make_ptr_tensor = input_ops.make_block_pointer_tensor
    MambaHybridModelState.preprocess_state = input_ops.preprocess_state
    MambaHybridModelState.postprocess_state = input_ops.postprocess_state
    mamba_hybrid.MambaSpecDecodeGPUContext = input_ops.MPSMambaContext


def _install_speculative_ops():
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator

    from vllm_metal.pytorch_backend import input_ops, speculative_ops

    speculator.prepare_prefill_inputs = speculative_ops.prepare_prefill_inputs
    speculator.update_draft_inputs = speculative_ops.update_draft_inputs
    rejection_sampler.rejection_sample = speculative_ops.rejection_sample
    rejection_sampler.get_num_sampled_and_rejected = (
        input_ops.get_num_sampled_and_rejected
    )


def _install_whisper_block_pooling():
    from functools import cache

    from vllm.model_executor.models import whisper_causal
    from vllm.v1.attention.backend import subclass_attention_backend_with_overrides

    from vllm_metal.pytorch_backend.attention import MPSAttentionBackend

    original = whisper_causal.create_whisper_attention_backend_with_block_pooling

    @cache
    def create_pooled_backend(underlying_attn_backend, block_pool_size):
        if not issubclass(underlying_attn_backend, MPSAttentionBackend):
            return original(underlying_attn_backend, block_pool_size)
        pooled_sizes = [
            size // block_pool_size
            for size in underlying_attn_backend.get_supported_kernel_block_sizes()
            if isinstance(size, int)
            and size % block_pool_size == 0
            and size >= block_pool_size
        ]
        if not pooled_sizes:
            raise NotImplementedError(
                f"MPS attention does not support block_pool_size={block_pool_size}"
            )
        # SCAFFOLDING(vllm 0.35): upstream's allowlist omits out-of-tree backends
        # and does not scale fixed kernel block sizes into pooled token units.
        try:
            backend = original(underlying_attn_backend, block_pool_size)
        except NotImplementedError:
            saved = whisper_causal.CPUAttentionBackend
            whisper_causal.CPUAttentionBackend = MPSAttentionBackend
            try:
                backend = original(underlying_attn_backend, block_pool_size)
            finally:
                whisper_causal.CPUAttentionBackend = saved
        preferred = max(pooled_sizes)
        return subclass_attention_backend_with_overrides(
            name_prefix="",
            attention_backend_cls=backend,
            overrides={
                "get_supported_kernel_block_sizes": staticmethod(
                    lambda kv_cache_spec=None: list(pooled_sizes)
                ),
                "supports_block_size": classmethod(
                    lambda cls, block_size: (
                        block_size is None or block_size in pooled_sizes
                    )
                ),
                "get_preferred_block_size": classmethod(
                    lambda cls, default_block_size: (
                        default_block_size
                        if default_block_size in pooled_sizes
                        else preferred
                    )
                ),
            },
        )

    whisper_causal.create_whisper_attention_backend_with_block_pooling = (
        create_pooled_backend
    )


def install_omni():
    from vllm_metal.pytorch_backend.models.qwen3_code_predictor import (
        install as install_predictor,
    )

    install_predictor()


def install():
    from vllm.model_executor.layers.mamba.short_conv import ShortConv
    from vllm.v1.attention.ops import vit_attn_wrappers
    from vllm.v1.worker.gpu import attn_utils, buffer_utils, model_runner
    from vllm.v1.worker.gpu.sample import (
        logit_bias,
        logprob,
        penalties,
        prompt_logprob,
        sampler,
        states,
    )

    from vllm_metal.pytorch_backend import runtime, sampling
    from vllm_metal.pytorch_backend.kv_cache import allocate_kv_cache_split
    from vllm_metal.pytorch_backend.models.qwen3_5 import install as install_qwen3_5

    if getattr(buffer_utils, "_metal_installed", False):
        return

    @ShortConv.register_oot
    class MPSShortConv(ShortConv):
        # Reuse upstream Torch ops without its CPU/CUDA custom-op wrapper.
        forward = ShortConv.forward_native

        def get_cache_checkpoint_alignment(self) -> int | None:
            # forward_native saves no state inside a prompt chunk.
            # SCAFFOLDING: remove when the pinned vLLM includes vllm#69840.
            return None

    install_qwen3_5()

    # Vision encoders call this op. Upstream registers it for the platform's
    # CPU dispatch key only; its Torch body runs on MPS unchanged.
    torch.library.impl("vllm::torch_sdpa_wrapper", "MPS")(
        vit_attn_wrappers.torch_sdpa_wrapper
    )
    # Same for the MoE forward ops; importing moe registers the MPS experts.
    import vllm._custom_ops as custom_ops
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    from vllm_metal.pytorch_backend import fp8, moe, w4a16

    custom_ops.topk_softmax = moe.topk_softmax
    torch.library.impl("vllm::moe_forward", "MPS")(moe_runner._moe_forward)
    torch.library.impl("vllm::moe_forward_shared", "MPS")(
        moe_runner._moe_forward_shared
    )
    fp8.install()
    w4a16.install()

    # MRV2 uses these CUDA names even with an MPS device. Use native
    # PyTorch objects; partial avoids duplicate Dynamo handler registration.
    torch.cuda.Stream = torch.Stream
    torch.cuda.Event = partial(torch.Event, device="mps")
    torch.cuda.current_stream = partial(torch.accelerator.current_stream)
    torch.cuda.set_stream = partial(torch.accelerator.set_stream)
    # A torch.Stream is its own context manager.
    torch.cuda.stream = lambda stream: stream  # type: ignore[return-value]
    # Explicit vLLM bindings for the supported single-device path.
    buffer_utils.NonUvaBuffer = runtime.MPSStagingBuffer
    model_runner.async_tensor_h2d = runtime.copy_to_device
    buffer_utils.StagedWriteTensor.apply_write = runtime.staged_write
    buffer_utils.UvaBackedTensor.copy_to_uva = runtime.copy_changed_state

    # vLLM's allocator callback returns a single tensor. Remove this patch
    # once upstream supports multiple backing buffers.
    original = attn_utils.allocate_kv_cache

    def allocate_kv_cache(kv_cache_config, device, *args, **kwargs):
        allocator = allocate_kv_cache_split if device.type == "mps" else original
        return allocator(kv_cache_config, device, *args, **kwargs)

    attn_utils.allocate_kv_cache = allocate_kv_cache
    _install_input_ops()
    _install_speculative_ops()
    _install_whisper_block_pooling()
    sampler.gumbel_sample = sampling.gumbel_sample
    sampler.apply_top_k_top_p = sampling.apply_top_k_top_p
    states.apply_top_k_top_p = sampling.apply_top_k_top_p
    logit_bias.apply_logit_bias = sampling.apply_logit_bias
    penalties.bincount = sampling.bincount
    penalties.apply_penalties = sampling.apply_penalties
    logprob.compute_token_logprobs = sampling.compute_token_logprobs
    prompt_logprob.compute_token_logprobs = sampling.compute_token_logprobs
    # MPS topk over a chunk's logits peaks at about 6x their size: 3 GB for
    # upstream's 1024 rows of a 248k vocab.
    prompt_logprob.CHUNK_SIZE = 128
    buffer_utils._metal_installed = True
