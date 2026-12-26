# SPDX-License-Identifier: Apache-2.0
"""Opt-in vLLM worker for the MPS proof of concept."""

import os

import torch
from vllm.utils.math_utils import prev_power_of_2, round_down
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_metal.pytorch_backend.attention import MPSAttentionBackend
from vllm_metal.pytorch_backend.mps_ops import _load_mps_module
from vllm_metal.pytorch_backend.runner import MPSModelRunner
from vllm_metal.v1.worker import MetalWorker, init_worker_distributed_environment

# PyTorch's MPS allocator rounds large heaps up to this size (kRoundLarge).
_MPS_HEAP_ALIGNMENT = 2 << 20
_MPS_PROFILE_LOW_WATERMARK_RATIO = 0.01
_MPS_WATERMARK_ENVS = (
    "PYTORCH_MPS_LOW_WATERMARK_RATIO",
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
)
# It also rounds a buffer over 1 MiB up to a multiple of 1/32 of the largest
# power of two not above it, unless the result would reach maxBufferLength or
# cross a heap tier (10 or 512 MiB; rounding down there costs at most 6 MiB).
_MPS_BUCKETS_PER_POWER_OF_TWO = 32


def _round_down_for_mps_allocator(size, max_buffer_length):
    granule = max(
        prev_power_of_2(size) // _MPS_BUCKETS_PER_POWER_OF_TWO, _MPS_HEAP_ALIGNMENT
    )
    bucket = round_down(size, granule)
    if bucket + granule >= max_buffer_length:
        # The next bucket reaches maxBufferLength, so PyTorch skips bucketing
        # above `bucket`; only its heap rounds those sizes up to 2 MiB.
        return round_down(size, _MPS_HEAP_ALIGNMENT)
    return bucket


def configure_mps(config, *, omni=False):
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    if omni:
        from vllm.config import DeviceConfig

        config.device_config = DeviceConfig(device="mps")

    model = config.model_config
    state_layers = set(getattr(model.hf_text_config, "layer_types", None) or ())
    if (
        model.get_head_size() not in MPSAttentionBackend.get_supported_head_sizes()
        or model.is_diffusion
        # MPS attention is causal only; prefix LMs attend bidirectionally
        # over image tokens.
        or model.is_mm_prefix_lm
        or (
            model.has_inner_state
            and state_layers
            not in ({"conv", "full_attention"}, {"linear_attention", "full_attention"})
        )
        or (
            "linear_attention" in state_layers
            and config.cache_config.mamba_ssm_cache_dtype not in ("auto", "float32")
        )
        or model.use_mla
        or model.quantization is not None
        or (model.runner_type != "generate" and not omni)
        or model.dtype not in (torch.float16, torch.bfloat16)
        or config.parallel_config.world_size != 1
        or config.parallel_config.data_parallel_size != 1
        or config.lora_config is not None
        or config.kv_transfer_config is not None
        or config.additional_config.get("turboquant", False)
    ):
        raise NotImplementedError(
            "Experimental MPS requires an unquantized autoregressive "
            "decoder or encoder-decoder model with a supported attention head "
            "size, optional ShortConv or Gated DeltaNet state, fp16/bf16, "
            "one GPU, and no LoRA/KV transfer."
        )
    spec = config.speculative_config
    if spec is not None and (
        spec.method != "eagle3"
        or spec.draft_sample_method != "greedy"
        or spec.rejection_sample_method != "standard"
        or spec.enable_adaptive_verification
        or model.has_inner_state
        or model.is_encoder_decoder
        or config.watermark_config is not None
    ):
        raise NotImplementedError("MPS speculation currently supports greedy EAGLE3")
    block_size = config.cache_config.block_size
    # The engine core resets a hybrid model's block size to its smallest
    # group's, which is max_model_len for mamba groups.
    if not MPSAttentionBackend.supports_block_size(block_size) and not (
        model.is_hybrid and block_size == model.max_model_len
    ):
        raise ValueError("MPS requires a cache block size divisible by 8")
    if getattr(model, "use_fp64_gumbel", False):
        raise NotImplementedError("Experimental MPS does not support use_fp64_gumbel")
    if config.scheduler_config.async_scheduling is None:
        config.scheduler_config.async_scheduling = False
    config.compilation_config.mode = CompilationMode.NONE
    config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    model.enforce_eager = True


class MPSWorker(MetalWorker):
    model_runner_cls = MPSModelRunner
    is_omni = False

    def init_device(self):
        import vllm_metal.pytorch_backend.rotary  # noqa: F401

        if not torch.backends.mps.is_available():
            raise RuntimeError("The experimental backend requires PyTorch MPS")
        configure_mps(self.vllm_config, omni=self.is_omni)
        # Set this before the worker's allocator starts. Automatic sizing uses
        # request-sized heaps for profiling and serving: otherwise 1 GiB heap
        # rounding can make the profile reject requests that would fit.
        if not any(env in os.environ for env in _MPS_WATERMARK_ENVS):
            low_watermark = (
                _MPS_PROFILE_LOW_WATERMARK_RATIO
                if self.cache_config.kv_cache_memory_bytes is None
                else self.cache_config.resolved_gpu_memory_utilization
            )
            os.environ[_MPS_WATERMARK_ENVS[0]] = str(low_watermark)
        self.device = torch.device("mps:0")
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
        )
        set_random_seed(self.model_config.seed)
        # MoE layers take their scratch buffers from upstream's workspace manager.
        init_workspace_manager(self.device)
        self.model_runner = self.model_runner_cls(self.vllm_config)

    def determine_available_memory(self):
        torch.mps.synchronize()
        torch.mps.empty_cache()
        # Upstream backs all KV layers with one MPS buffer. PyTorch requires
        # size < maxBufferLength, after rounding up to the heap alignment.
        # TODO: total KV capacity should not be capped by one buffer; this is a
        # current limitation of the Apple Silicon MPS path.
        limit = _load_mps_module().max_buffer_length()
        max_buffer = (limit - 1) // _MPS_HEAP_ALIGNMENT * _MPS_HEAP_ALIGNMENT
        requested = self.cache_config.kv_cache_memory_bytes
        if requested is not None:
            if requested > max_buffer:
                raise ValueError(
                    f"--kv-cache-memory-bytes={requested} does not fit in one "
                    f"MPS buffer; use at most {max_buffer} bytes on this device."
                )
            return requested
        step = self.model_runner.profile_largest_step()
        torch.mps.synchronize()
        torch.mps.empty_cache()
        # Like the MLX backend, budget against the GPU working set, not RAM.
        budget = int(
            torch.mps.recommended_max_memory()
            * self.cache_config.resolved_gpu_memory_utilization
        )
        available = budget - torch.mps.driver_allocated_memory() - step
        if available <= 0:
            raise ValueError(
                "MPS model and activation allowance exceed the memory budget"
            )
        # vLLM allocates the KV cache as one buffer of at most this size, and
        # PyTorch rounds that buffer up to at most this size.
        return _round_down_for_mps_allocator(min(available, max_buffer), limit)

    def synchronize_device(self):
        torch.mps.synchronize()

    def check_health(self):
        torch.mps.synchronize()

    def get_supported_tasks(self):
        return self.model_runner.get_supported_tasks()

    def shutdown(self):
        torch.mps.synchronize()
        self.vllm_config.compilation_config.static_forward_context.clear()
        super().shutdown()
        torch.mps.empty_cache()
