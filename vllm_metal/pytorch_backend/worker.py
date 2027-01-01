# SPDX-License-Identifier: Apache-2.0
"""Opt-in vLLM worker for the MPS proof of concept."""

import os

import torch
from vllm.config.utils import getattr_iter
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.workspace import init_workspace_manager

from vllm_metal.pytorch_backend.attention import MPSAttentionBackend
from vllm_metal.pytorch_backend.mps_ops import _load_mps_module
from vllm_metal.pytorch_backend.runner import MPSModelRunner
from vllm_metal.v1.worker import MetalWorker, init_worker_distributed_environment

_MPS_WATERMARK_ENVS = (
    "PYTORCH_MPS_LOW_WATERMARK_RATIO",
    "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
)
_SUPPORTED_MPS_QUANTIZATIONS = frozenset(
    {
        "fp8",
        "fp8_per_tensor",
        "fp8_per_channel",
        "modelopt",
        "compressed-tensors",
    }
)


def _supports_quantization(model):
    if model.quantization is None:
        return True
    if not model.is_moe:
        return model.quantization in _SUPPORTED_MPS_QUANTIZATIONS
    if model.quantization != "compressed-tensors":
        return False
    # Only the packed expert method has a quantized MPS implementation.
    quant_config = model.model_arch_config.quantization_config or {}
    return quant_config.get("format") == "pack-quantized"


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
        or not _supports_quantization(model)
        or (model.runner_type != "generate" and not omni)
        or model.dtype not in (torch.float16, torch.bfloat16)
        or config.parallel_config.world_size != 1
        or config.parallel_config.data_parallel_size != 1
        or config.lora_config is not None
        or config.kv_transfer_config is not None
        or config.additional_config.get("turboquant", False)
    ):
        raise NotImplementedError(
            "Experimental MPS requires an unquantized, dense FP8 or W4A16 MoE autoregressive "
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
    _previous_watermark = None
    _auto_watermark = None

    def init_device(self):
        import vllm_metal.pytorch_backend.rotary  # noqa: F401

        if not torch.backends.mps.is_available():
            raise RuntimeError("The experimental backend requires PyTorch MPS")
        configure_mps(self.vllm_config, omni=self.is_omni)
        # PyTorch proactively reclaims cached heaps past its low watermark, 1.4x
        # the recommended working set by default. Metal runs out before that on
        # small Macs, so start reclaiming at the configured budget instead.
        # PyTorch reads the variable when this process's allocator starts. Set it
        # here, not in the frontend: workers inherit the frontend's environment,
        # so colocated Omni stages would all get the last stage's budget.
        if not any(env in os.environ for env in _MPS_WATERMARK_ENVS):
            self._auto_watermark = str(
                self.cache_config.resolved_gpu_memory_utilization
            )
            os.environ[_MPS_WATERMARK_ENVS[0]] = self._auto_watermark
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
        # The split KV cache allocator places layer regions in separate Metal
        # buffers, so the budget is bounded by the working set rather than by
        # one maxBufferLength allocation. A single layer region still has to
        # fit in one buffer; allocation checks that.
        requested = self.cache_config.kv_cache_memory_bytes
        if requested is not None:
            return requested
        hf = self.model_config.hf_text_config
        hidden_size = self.model_config.get_hidden_size()
        intermediate_size = getattr_iter(
            hf, ("intermediate_size", "ffn_dim", "n_inner", "decoder_ffn_dim")
        )
        if intermediate_size is None and hasattr(hf, "n_inner"):
            # Upstream GPT-2/GPT-J use 4 * hidden_size when n_inner is None.
            intermediate_size = 4 * hidden_size
        if intermediate_size is None:
            raise ValueError(
                "Cannot estimate MPS activation memory from this model config; "
                "set --kv-cache-memory-bytes explicitly."
            )
        # PoC estimate only; --kv-cache-memory-bytes bypasses this heuristic.
        # TODO: measure execution overhead at the configured prefill/concurrency
        # limits instead of estimating it from model dimensions.
        reserve = self.scheduler_config.max_num_batched_tokens * (
            intermediate_size * 2 + hidden_size * 8
        ) * 4 + (512 << 20)
        # Like the MLX backend, budget against the GPU working set, not RAM.
        budget = int(
            torch.mps.recommended_max_memory()
            * self.cache_config.resolved_gpu_memory_utilization
        )
        available = budget - torch.mps.driver_allocated_memory() - reserve
        if available <= 0:
            raise ValueError(
                "MPS model and activation allowance exceed the memory budget"
            )
        return available

    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        if (
            self._auto_watermark is not None
            and self.cache_config.kv_cache_memory_bytes is None
            and kv_cache_config.kv_cache_tensors
        ):
            # Whole blocks and heap rounding change the actual KV footprint.
            # Start reclaiming here, before prefill opens another 1 GiB heap.
            ratio = (
                torch.mps.driver_allocated_memory() / torch.mps.recommended_max_memory()
            )
            previous = _load_mps_module().exchange_low_watermark_ratio(
                min(ratio, self.cache_config.resolved_gpu_memory_utilization)
            )
            if self._previous_watermark is None:
                self._previous_watermark = previous

    def synchronize_device(self):
        torch.mps.synchronize()

    def check_health(self):
        torch.mps.synchronize()

    def get_supported_tasks(self):
        return self.model_runner.get_supported_tasks()

    def shutdown(self):
        torch.mps.synchronize()
        if self._previous_watermark is not None:
            _load_mps_module().exchange_low_watermark_ratio(self._previous_watermark)
            self._previous_watermark = None
        if self._auto_watermark is not None:
            if os.environ.get(_MPS_WATERMARK_ENVS[0]) == self._auto_watermark:
                del os.environ[_MPS_WATERMARK_ENVS[0]]
            self._auto_watermark = None
        self.vllm_config.compilation_config.static_forward_context.clear()
        super().shutdown()
        torch.mps.empty_cache()
