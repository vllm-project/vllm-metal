# SPDX-License-Identifier: Apache-2.0
"""Metal Worker for vLLM v1 engine."""

from __future__ import annotations

import gc
import time
from typing import TYPE_CHECKING, Any

import mlx.core as mx
from vllm.config import VllmConfig
from vllm.distributed import (
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.distributed.kv_transfer import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
)
from vllm.distributed.parallel_state import (
    checkpoint_prepare_distributed_state,
    checkpoint_restore_distributed_state,
    get_pp_group,
    get_tp_group,
)
from vllm.logger import init_logger
from vllm.lora.request import LoRARequest
from vllm.tasks import SupportedTask
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ModelRunnerOutput,
)
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from vllm_metal.attention.caches.placement import KV_CACHE_LAYOUT
from vllm_metal.config import get_config
from vllm_metal.distributed import PipelineGroup
from vllm_metal.hub import HubCache
from vllm_metal.platform import MetalPlatform
from vllm_metal.utils import set_wired_limit
from vllm_metal.v1.cache_policy import (
    ResidencySetSizePlan,
    WorkerCachePlanner,
    uses_metal_offloading,
)

if TYPE_CHECKING:
    from vllm_metal.profiler.wrapper import MetalProfilerWrapper
    from vllm_metal.v1.model_runner import MetalModelRunner

logger = init_logger(__name__)


def init_worker_distributed_environment(
    vllm_config: VllmConfig,
    rank: int,
    distributed_init_method: str,
    local_rank: int,
) -> None:
    """Initialize distributed environment for Metal worker."""
    parallel_config = vllm_config.parallel_config

    init_distributed_environment(
        parallel_config.world_size,
        rank,
        distributed_init_method,
        local_rank,
        backend="gloo",  # Use gloo for CPU-based distributed
    )

    ensure_model_parallel_initialized(
        parallel_config.tensor_parallel_size,
        parallel_config.pipeline_parallel_size,
    )


class MetalWorker(WorkerBase):
    """Worker implementation for Apple Silicon Metal/MLX.

    This worker handles model loading and inference on Apple Silicon
    using MLX as the primary compute backend.
    """

    # Override model_runner type from base class. Typed as MetalModelRunner
    # because its worker-facing method set is a superset of STTModelRunner's;
    # STT models are assigned an STTModelRunner at runtime (see init_device).
    model_runner: MetalModelRunner  # type: ignore[assignment]
    _kv_cache_released = False
    # Set by the cache planner for paged attention.
    rss_plan: ResidencySetSizePlan | None = None
    _weights_released = False

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
        **kwargs: Any,
    ):
        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        self.metal_config = get_config()

        # Spawned workers do not inherit the platform process's config singleton.
        self.metal_config.apply_turboquant(vllm_config.additional_config)

        # Disable custom all reduce (not supported on Metal)
        self.parallel_config.disable_custom_all_reduce = True

        # Metal frame-capture profiler — created lazily on the first
        # profile(is_start=True) call so we pay zero cost when unused.
        self._metal_profiler: MetalProfilerWrapper | None = None

        # Pipeline-parallel group over the mx.distributed data plane. Created in
        # init_device only when pipeline_parallel_size > 1; stays None on the
        # default single-stage path (no group object, no behavior change).
        self.pp: PipelineGroup | None = None

    def init_device(self) -> None:
        """Initialize the Metal device and distributed environment."""
        device_type = (
            mx.DeviceType.gpu
            if self.metal_config.mlx_device == "gpu"
            else mx.DeviceType.cpu
        )
        mx.set_default_device(mx.Device(device_type))
        logger.info(f"MLX device set to: {mx.default_device()}")
        set_wired_limit()

        # ``self.device`` is the upstream WorkerBase contract field for the
        # torch device. Torch sampling deliberately does not follow it: the
        # sampler is pinned to ``SamplingBatch.SAMPLER_DEVICE`` (CPU) because
        # MPS ``exponential_()`` can corrupt sampled tokens (#622).
        self.device = MetalPlatform.get_torch_device(0)
        logger.info(f"PyTorch device set to: {self.device}")

        # Initialize distributed environment (vLLM gloo control plane).
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
        )

        # Pipeline parallelism: bring up the mx.distributed ring (the activation
        # data plane, separate from gloo) and wrap it in a PipelineGroup. With
        # TP forced to 1, the global rank IS the pipeline stage index, so we use
        # self.rank directly. Gated on pipeline_parallel_size > 1 so the default
        # single-stage path creates no group and is byte-for-byte unchanged.
        pp_size = self.parallel_config.pipeline_parallel_size
        if pp_size > 1:
            # PP+STT is rejected at config time (platform.check_and_update_config,
            # with the other PP guards), so only generation models reach here.
            # Discover every stage's node IP over the gloo control plane (already
            # initialized above) so the MLX ring spans real hosts — the same path
            # works single- or multi-node. peer_ips[r] is the IP of global rank r;
            # with TP forced to 1 the global rank is the pipeline-stage index.
            import torch.distributed as dist
            from vllm.utils.network_utils import get_ip

            peer_ips: list[str] = [""] * self.parallel_config.world_size
            dist.all_gather_object(peer_ips, get_ip())
            self.pp = PipelineGroup.bootstrap_ring(self.rank, peer_ips)
            logger.info(
                "Pipeline stage %d/%d (is_first=%s, is_last=%s)",
                self.pp.rank,
                self.pp.size,
                self.pp.is_first,
                self.pp.is_last,
            )

        # Set random seed
        set_random_seed(self.model_config.seed)

        # STT checkpoints run a one-shot transcribe that shares none of the
        # generation runner's machinery, so they use a dedicated runner. Detect
        # here using the same predicate as the generation load path and pick the
        # runner before construction. Imports are local to avoid circular imports.
        from vllm_metal.stt.detection import is_stt_model
        from vllm_metal.utils import get_model_download_path

        revision = self.model_config.revision
        if is_stt_model(
            get_model_download_path(self.model_config.model, revision=revision),
            revision=revision,
            hub=HubCache.from_config(self.vllm_config),
        ):
            from vllm_metal.v1.stt_model_runner import STTModelRunner

            self.model_runner = STTModelRunner(
                vllm_config=self.vllm_config,
                device=self.device,
            )
        else:
            from vllm_metal.v1.model_runner import MetalModelRunner

            self.model_runner = MetalModelRunner(vllm_config=self.vllm_config)
            # Hand the pipeline group to the runner so its forward path can pipe
            # activations stage-to-stage. None on the default single-stage path.
            self.model_runner.pp = self.pp

    def load_model(self) -> None:
        """Load the model onto the Metal device."""
        self.model_runner.load_model()

    def determine_available_memory(self) -> int:
        """Determine available memory for KV cache.

        Paged attention: reports the actual MPS paged cache capacity.

        Returns:
            Available memory in bytes
        """
        planner = WorkerCachePlanner(self)
        available = planner.determine_available_memory()
        self.rss_plan = planner.rss_plan
        return available

    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        """Get each KV cache layer's layout and allocation policy.

        Returns:
            Dictionary mapping layer names to KV cache layer configs
        """
        return self.model_runner.get_kv_cache_layer_configs()

    def get_supported_kv_cache_layouts(self) -> list[str]:
        """Report Metal's own page order instead of the CPU backend's LBHNC."""
        return [KV_CACHE_LAYOUT]

    def synchronize_device(self) -> None:
        """Wait for in-flight MLX work; Metal is outside ``torch.accelerator``."""
        mx.synchronize()

    def probe_forward(self) -> str | None:
        try:
            self.model_runner.probe_forward()
            self.synchronize_device()
        except Exception as exc:
            # Return failures so all workers' RPC replies are consumed.
            logger.exception("Forward probe failed")
            return repr(exc)
        return None

    def next_kv_transfer_poll_time(self) -> float | None:
        if not has_kv_transfer_group():
            return None
        return self.model_runner._kv_connector().next_poll_time()

    def poll_kv_transfers(self) -> None:
        if has_kv_transfer_group():
            self.model_runner._kv_connector().poll()

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Initialize from KV cache configuration.

        Args:
            kv_cache_config: KV cache configuration for this worker
        """
        # Mirrors GPUWorker: workers spawned after resolution only see the
        # layout through the config.
        if kv_cache_config.kv_cache_layout is not None:
            record_kv_cache_layout(self.cache_config, kv_cache_config.kv_cache_layout)

        if self.rss_plan is not None and kv_cache_config.kv_cache_tensors:
            # Valid because size is same for all items in kv_cache_tensors
            kv_cache_size = kv_cache_config.kv_cache_tensors[0].size
            rs_size = self.rss_plan.calc_mlx_rs_size(kv_cache_size)
            # Lowering the limit drops arbitrary buffers from MLX's set; free the
            # buffer cache first so only live memory stays in it.
            mx.synchronize()
            mx.clear_cache()
            mx.set_wired_limit(rs_size)
            logger.info(
                "Set MLX wired limit to %.2fGB beside the KV cache residency set",
                rs_size / 1e9,
            )

        if not uses_metal_offloading(self.vllm_config):
            self.model_runner.initialize_kv_cache(kv_cache_config)
            return

        # Create the worker-side connector before the KV cache, as
        # GPUWorker.initialize_from_config does. It refuses unsupported models.
        ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)
        self.model_runner.initialize_kv_cache(kv_cache_config)
        if not hasattr(self.model_runner, "register_kv_connector_caches"):
            raise NotImplementedError(
                "KV offloading is not supported for STT models on Metal."
            )
        # initialize_kv_cache allocates the KVCacheStorage, so the connector
        # can only be handed it now.
        self.model_runner.register_kv_connector_caches()

    def get_kv_connector_handshake_metadata(
        self,
    ) -> dict[tuple[int, int], KVConnectorHandshakeMetadata] | None:
        """Return KV connector handshake metadata keyed by (pp_rank, tp_rank).

        Called by the engine core whenever a KV connector is configured.
        Follows ``GPUWorker``; the offloading connector returns ``None``.
        """
        if not has_kv_transfer_group():
            return None

        connector = get_kv_transfer_group()
        if (metadata := connector.get_handshake_metadata()) is None:
            return None

        pp_rank = get_pp_group().rank_in_group
        tp_rank = get_tp_group().rank_in_group
        return {(pp_rank, tp_rank): metadata}

    def compile_or_warm_up_model(self) -> CompilationTimes:
        """Warm up the model for inference."""
        # Reset seed for reproducibility
        set_random_seed(self.model_config.seed)
        start = time.perf_counter()
        self.model_runner.warm_up()
        return CompilationTimes(language_model=time.perf_counter() - start, encoder=0.0)

    def reset_mm_cache(self) -> None:
        """Reset profiling-time multimodal cache state."""
        self.model_runner.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        """Clear cached multimodal encoder outputs."""
        self.model_runner.reset_encoder_cache()

    def execute_model(
        self, scheduler_output: SchedulerOutput
    ) -> ModelRunnerOutput | None:
        """Execute model inference.

        Args:
            scheduler_output: Scheduler output with batch information

        Returns:
            Model runner output with generated tokens
        """
        if self._weights_released:
            raise RuntimeError(
                "Metal model weights are released after sleep level 2; call "
                "reload_weights() before executing a model step."
            )
        return self.model_runner.execute_model(scheduler_output)

    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | None:
        """Return sampled tokens for the previously executed batch."""
        if self._weights_released:
            raise RuntimeError(
                "Metal model weights are released after sleep level 2; call "
                "reload_weights() before sampling."
            )
        return self.model_runner.sample_tokens(grammar_output)

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        """Return draft tokens generated by the model runner."""
        return self.model_runner.take_draft_token_ids()

    def get_model(self) -> Any:
        """Get the underlying model.

        Returns:
            The loaded model
        """
        return self.model_runner.model

    def get_model_inspection(self) -> str:
        # vLLM's default walks torch's named_children(); MLX modules have
        # their own tree repr.
        return repr(self.get_model())

    def update_max_model_len(self, max_model_len: int) -> None:
        """Update max_model_len after engine auto-fits context to GPU memory."""
        self.model_config.max_model_len = max_model_len

    def get_cache_block_size_bytes(self) -> int:
        """Get the size of a single cache block in bytes.

        Returns:
            Block size in bytes
        """
        return self.model_runner.get_cache_block_size_bytes()

    def add_lora(self, lora_request: LoRARequest) -> bool:
        """Add a LoRA/QLoRA adapter."""
        return self.model_runner.add_lora(lora_request)

    def remove_lora(self, lora_id: int) -> bool:
        """Remove a LoRA adapter."""
        return self.model_runner.remove_lora(lora_id)

    def pin_lora(self, lora_id: int) -> bool:
        """Pin a LoRA adapter."""
        return self.model_runner.pin_lora(lora_id)

    def list_loras(self) -> set[int]:
        """List loaded LoRA adapter IDs."""
        return self.model_runner.list_loras()

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        """Get supported tasks for this worker.

        Returns:
            Tuple of supported task types
        """
        return self.model_runner.supported_worker_tasks()

    def get_draft_model_stats(self) -> dict[str, int] | None:
        """Read draft-model counters through the engine's collective RPC API."""
        return self.model_runner.get_draft_model_stats()

    def _supports_sleep_level_2(self) -> bool:
        check = getattr(self.model_runner, "supports_sleep_level_2", None)
        return bool(check()) if callable(check) else False

    def sleep(self, level: int = 1) -> None:
        """Free the KV cache (level 1) or KV + weights (level 2).

        Level 1 keeps the weights in unified memory instead of copying them to
        the CPU. Level 2 releases them and requires ``reload_weights()`` before
        the next model step.
        """
        if level == 1:
            self.discard(("kv_cache",))
            return
        if level == 2:
            # vLLM pauses the scheduler before it calls the worker, and a
            # refused sleep leaves it paused until wake_up(). Check support
            # before releasing anything so wake_up() always recovers.
            if not self._supports_sleep_level_2():
                raise NotImplementedError(
                    "Metal sleep level 2 is not supported for this model or "
                    "configuration. The engine is paused; call wake_up() "
                    "(POST /wake_up) to resume it."
                )
            self.discard(("kv_cache", "weights"))
            return
        raise NotImplementedError(
            f"Metal supports sleep levels 1 and 2 only, got {level}. The "
            "engine is paused; call wake_up() (POST /wake_up) to resume it."
        )

    def wake_up(self, tags: list[str] | None = None) -> None:
        # vLLM resumes the scheduler as soon as no tag is asleep, and requests
        # queued during sleep run at once. Reload released weights here, before
        # the KV cache, so no step runs on them; reload_weights() is then a
        # no-op. vLLM marks both tags as sleeping even when discard() raised,
        # so restore only what was actually released.
        if self._weights_released and (tags is None or "weights" in tags):
            self.reload_weights()
        if self._kv_cache_released and (tags is None or "kv_cache" in tags):
            self.model_runner.restore_kv_cache_memory()
            self._kv_cache_released = False

    def reload_weights(
        self,
        weights_iterator: Any = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload the checkpoint after a level-2 sleep."""
        if (
            not self._weights_released
            and weights_iterator is None
            and weights_path is None
        ):
            return  # wake_up() already reloaded the weights.
        self.model_runner.reload_weights(
            weights_iterator=weights_iterator,
            weights_path=weights_path,
            is_checkpoint_format=is_checkpoint_format,
        )
        self._weights_released = False

    def has_incomplete_weight_update(self) -> bool:
        """Whether sleep level 2 released weights that are not reloaded yet."""
        return self._weights_released

    def checkpoint_prepare(self) -> None:
        checkpoint_prepare_distributed_state()

    def checkpoint_restore(self) -> None:
        checkpoint_restore_distributed_state()

    def discard(self, tags: tuple[str, ...]) -> None:
        requested = set(tags)
        if not requested <= {"kv_cache", "weights"}:
            raise NotImplementedError(
                f"Metal can discard the KV cache and weights, got tags {tags}."
            )
        if "weights" in requested and not self._supports_sleep_level_2():
            raise NotImplementedError(
                "Metal sleep level 2 is not supported for this model or configuration."
            )
        if not hasattr(self.model_runner, "release_kv_cache_memory"):
            raise NotImplementedError(
                f"Sleep mode is not supported with {type(self.model_runner).__name__}."
            )
        before = mx.get_active_memory()
        if "kv_cache" in requested:
            self.model_runner.release_kv_cache_memory()
            self._kv_cache_released = True
        if "weights" in requested:
            self.model_runner.release_weights()
            self._weights_released = True
        gc.collect()
        mx.clear_cache()
        # Metal returns buffers only once a later command completes.
        mx.eval(mx.array([1.0]))
        logger.info(
            "Sleep mode freed %.2f GiB; %.2f GiB of Metal memory is still in use.",
            (before - mx.get_active_memory()) / (1 << 30),
            mx.get_active_memory() / (1 << 30),
        )

    def check_health(self) -> None:
        """Check worker health."""
        # Metal worker is healthy if MLX is available
        try:
            mx.eval(mx.array([1.0]))
        except Exception as e:
            raise RuntimeError(f"Metal worker health check failed: {e}") from e

    def profile(self, is_start: bool = True, profile_prefix: str | None = None) -> None:
        """Start or stop a Metal frame capture.

        Routed via the engine's ``collective_rpc("profile", ...)``, which is
        triggered by ``LLM.start_profile`` / ``LLM.stop_profile`` and by the
        ``POST /start_profile`` / ``POST /stop_profile`` HTTP endpoints. We
        get all of those for free — only this method needs to exist.
        """
        profiler_config = self.vllm_config.profiler_config
        if profiler_config is None:
            raise RuntimeError(
                "Profiling is not enabled. Pass --profiler-config to enable; "
                "e.g. --profiler-config.profiler=torch "
                "--profiler-config.torch_profiler_dir=/tmp/metal-trace"
            )

        if is_start:
            if self._metal_profiler is None:
                from vllm.distributed.utils import get_worker_rank_suffix

                from vllm_metal.profiler.wrapper import MetalProfilerWrapper

                rank_suffix = get_worker_rank_suffix(global_rank=self.rank)
                trace_name = (
                    f"{profile_prefix}_{rank_suffix}" if profile_prefix else rank_suffix
                )
                self._metal_profiler = MetalProfilerWrapper(profiler_config, trace_name)
            self._metal_profiler.start()
        else:
            if self._metal_profiler is None:
                logger.warning("Profiler was not started; nothing to stop.")
                return
            self._metal_profiler.stop()
            self._metal_profiler = None

    def shutdown(self) -> None:
        """Shutdown the worker and cleanup resources."""
        if has_kv_transfer_group():
            # Close any open connector step first. If execute_model opened one
            # and sample_tokens never ran, its exit path still needs the
            # transfer group that ensure_kv_transfer_shutdown drops.
            runner = getattr(self, "model_runner", None)
            finish_step = getattr(runner, "finish_kv_connector_step", None)
            if finish_step is not None:
                try:
                    finish_step()
                except Exception:
                    logger.exception("Closing the KV connector step failed; continuing")
            try:
                ensure_kv_transfer_shutdown()
            except Exception:
                # Never let connector teardown block profiler or model cleanup.
                logger.exception("KV transfer shutdown failed; continuing")

        if self._metal_profiler is not None:
            self._metal_profiler.shutdown()
            self._metal_profiler = None

        if hasattr(self, "model_runner") and self.model_runner is not None:
            expert_store = getattr(self.model_runner, "_expert_store", None)
            if expert_store is not None:
                expert_store.close()
            del self.model_runner
            self.model_runner = None

        gc.collect()
        logger.info("Metal worker shutdown complete")
