# SPDX-License-Identifier: Apache-2.0
"""Tests for v1 MetalWorker STT boundary delegation."""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import mlx.core as mx
import mlx.nn as nn
import pytest
import torch

pytest.importorskip("vllm", reason="vllm not installed")

import vllm.v1.worker.worker_base as worker_base  # noqa: E402
from vllm.config import AttentionConfig, CacheConfig, VllmConfig  # noqa: E402
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout  # noqa: E402
from vllm.v1.core.kv_cache_planning import (  # noqa: E402
    get_kv_cache_configs,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager  # noqa: E402
from vllm.v1.executor.abstract import UniProcExecutor  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayout,
    KVCacheTensor,
)

from tests.stub_runner import make_cache_config, make_stub_runner  # noqa: E402
from vllm_metal.attention.caches.placement import KV_CACHE_LAYOUT  # noqa: E402
from vllm_metal.attention.runtime.mla import MLAPagedAttentionRuntime
from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime
from vllm_metal.config import MetalConfig
from vllm_metal.hub import HubCache
from vllm_metal.stt.policy import STT_SCHED_AVAILABLE_BYTES  # noqa: E402
from vllm_metal.utils import CommitProbe  # noqa: E402
from vllm_metal.v1 import worker as worker_mod  # noqa: E402
from vllm_metal.v1.cache_policy import (  # noqa: E402
    KV_COMMIT_SAMPLE_BYTES,
    KV_COMMIT_SWAP_TOLERANCE_DIVISOR,
    KV_COMMIT_SWAP_TOLERANCE_FLOOR_BYTES,
    ResidencySetSizePlan,
    WorkerCachePlanner,
    kv_pool_bytes_after_probe,
    kv_swap_tolerance_bytes,
)
from vllm_metal.v1.kv_offload.connector import (  # noqa: E402
    MetalOffloadingConnector,
)
from vllm_metal.v1.spec_decode.draft_model_proposer import (  # noqa: E402
    DraftDims,
    DraftModelProposer,
)
from vllm_metal.v1.worker import MetalWorker  # noqa: E402


class TestKVCacheLayoutRpcs:
    """The engine core resolves one KV layout from every worker's list."""

    _MIXED_ATTENTION_SPECS = (
        AttentionSpec(
            block_size=32, num_kv_heads=4, head_size=512, dtype=torch.bfloat16
        ),
        AttentionSpec(
            block_size=16,
            num_kv_heads=16,
            head_size=256,
            dtype=torch.bfloat16,
        ),
    )

    def test_engine_resolves_metal_page_order_without_backend_probe(
        self, monkeypatch
    ) -> None:
        worker = _make_worker(SimpleNamespace())
        monkeypatch.setattr(
            worker_base, "get_current_attn_backends", _refuse_backend_probe
        )
        vllm_config = VllmConfig()

        layout = resolve_kv_cache_layout(
            vllm_config,
            [worker.get_supported_kv_cache_layouts()],
            [
                FullAttentionManager.layer_config(spec)
                for spec in self._MIXED_ATTENTION_SPECS
            ],
        )

        assert layout is KVCacheLayout.LBNHC
        assert vllm_config.cache_config.kv_cache_layout == KV_CACHE_LAYOUT

    def test_explicit_block_outermost_layout_fails_loud(self, monkeypatch) -> None:
        worker = _make_worker(SimpleNamespace())
        monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "BLHNC")

        with pytest.raises(
            ValueError,
            match=re.escape(
                "VLLM_KV_CACHE_LAYOUT=BLHNC does not satisfy every supported set; "
                "valid layouts: ['LBNHC']."
            ),
        ):
            resolve_kv_cache_layout(
                VllmConfig(),
                [worker.get_supported_kv_cache_layouts()],
                [
                    FullAttentionManager.layer_config(spec)
                    for spec in self._MIXED_ATTENTION_SPECS
                ],
            )

    def test_initialize_from_config_records_resolved_layout(self) -> None:
        runner = SimpleNamespace(initialize_kv_cache=MagicMock())
        worker = _make_worker(runner)
        worker.cache_config = CacheConfig()
        kv_cache_config = KVCacheConfig(
            num_blocks=1,
            kv_cache_tensors=[],
            kv_cache_groups=[],
            kv_cache_layout=KV_CACHE_LAYOUT,
        )

        worker.initialize_from_config(kv_cache_config)

        assert worker.cache_config.kv_cache_layout == KV_CACHE_LAYOUT
        runner.initialize_kv_cache.assert_called_once_with(kv_cache_config)


def _refuse_backend_probe(vllm_config: object) -> None:
    raise AssertionError("worker answered the layout RPC via the backend probe")


def _make_worker(model_runner: object) -> MetalWorker:
    worker = MetalWorker.__new__(MetalWorker)
    worker.model_runner = model_runner  # type: ignore[assignment]
    worker.metal_config = MetalConfig(mlx_device="gpu")
    worker.cache_config = CacheConfig(block_size=16)
    worker.vllm_config = SimpleNamespace(
        cache_config=worker.cache_config, kv_transfer_config=None
    )
    return worker


class TestWorkerRunnerBoundaryDelegation:
    """Worker should honor model runner memory-reporting modes."""

    @pytest.mark.parametrize("failure", [None, "forward", "synchronize"])
    def test_forward_probe_waits_and_returns_errors(self, monkeypatch, failure):
        events = []

        def forward():
            events.append("forward")
            if failure == "forward":
                raise RuntimeError("probe forward failed")

        def synchronize():
            events.append("synchronize")
            if failure == "synchronize":
                raise RuntimeError("probe synchronize failed")

        worker = _make_worker(SimpleNamespace(probe_forward=forward))
        monkeypatch.setattr(worker, "synchronize_device", synchronize)
        result = worker.probe_forward()
        assert events == (
            ["forward"] if failure == "forward" else ["forward", "synchronize"]
        )
        assert (
            result is None if failure is None else f"probe {failure} failed" in result
        )

    def test_model_inspection_renders_mlx_module_tree(self) -> None:
        model = nn.Sequential(nn.Linear(4, 8), nn.RMSNorm(8))
        worker = _make_worker(SimpleNamespace(model=model))

        inspection = MetalWorker.get_model_inspection(worker)

        assert inspection.splitlines()[0] == "Sequential("
        assert "Linear(input_dims=4, output_dims=8, bias=True)" in inspection
        assert "RMSNorm(8, eps=1e-05)" in inspection

    @pytest.mark.parametrize("revision", [None, "release-tag", "a" * 40])
    def test_init_device_preserves_stt_revision(self, monkeypatch, revision) -> None:
        from vllm_metal.v1 import worker as worker_module
        from vllm_metal.v1.stt_model_runner import STTModelRunner

        worker = _make_worker(None)
        worker.model_config = SimpleNamespace(
            model="org/model", revision=revision, seed=0
        )
        worker.vllm_config.load_config = SimpleNamespace(download_dir="/speech-cache")
        worker.vllm_config.model_config = worker.model_config
        worker.vllm_config.scheduler_config = SimpleNamespace()
        worker.parallel_config = SimpleNamespace(pipeline_parallel_size=1)
        worker.rank = worker.local_rank = 0
        worker.distributed_init_method = "unused"
        monkeypatch.setattr(worker_module, "set_wired_limit", lambda: None)
        monkeypatch.setattr(
            worker_module, "init_worker_distributed_environment", lambda *_: None
        )
        resolve = MagicMock(return_value="org/model")
        detect = MagicMock(return_value=True)
        monkeypatch.setattr("vllm_metal.utils.get_model_download_path", resolve)
        monkeypatch.setattr("vllm_metal.stt.detection.is_stt_model", detect)

        worker.init_device()

        assert isinstance(worker.model_runner, STTModelRunner)
        resolve.assert_called_once_with("org/model", revision=revision)
        detect.assert_called_once_with(
            "org/model", revision=revision, hub=HubCache("/speech-cache")
        )

    def test_determine_available_memory_stt_nominal_mode(self) -> None:
        model_runner = SimpleNamespace(
            scheduler_memory_reporting_mode=MagicMock(return_value="stt_nominal"),
        )
        worker = _make_worker(model_runner)

        available = MetalWorker.determine_available_memory(worker)

        assert available == STT_SCHED_AVAILABLE_BYTES
        model_runner.scheduler_memory_reporting_mode.assert_called_once_with()

    def _make_layout_budget_worker(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        gpu_memory_utilization: float,
        metal_limit: int = 10_000_000_000,
        model_memory: int = 2_000_000_000,
        overhead: int = 100_000_000,
    ) -> MetalWorker:
        model_runner = SimpleNamespace(
            scheduler_memory_reporting_mode=MagicMock(
                return_value="paged_attention_layout_budget"
            ),
            moe_expert_reserved_bytes=0,
            qsa_selection_workspace_bytes=0,
            profile_run=MagicMock(return_value=overhead),
        )
        worker = _make_worker(model_runner)
        worker.cache_config.gpu_memory_utilization = gpu_memory_utilization
        worker.get_cache_block_size_bytes = MagicMock(return_value=1)
        monkeypatch.setattr(
            WorkerCachePlanner, "_metal_limit_bytes", lambda self: metal_limit
        )
        monkeypatch.setattr(
            WorkerCachePlanner, "get_model_memory_usage", lambda self: model_memory
        )
        return worker

    @pytest.mark.parametrize(
        ("explicit", "utilization", "expected"),
        [
            pytest.param(None, 0.5, 2_900_000_000, id="automatic"),
            pytest.param(100_000_000, 0.5, 100_000_000, id="below-automatic"),
            pytest.param(4_000_000_000, 0.5, 4_000_000_000, id="above-automatic"),
            pytest.param(100_000_000, 0.1, 100_000_000, id="negative-automatic"),
        ],
    )
    def test_layout_budget_uses_explicit_bytes_or_automatic_sizing(
        self, monkeypatch: pytest.MonkeyPatch, explicit, utilization, expected
    ) -> None:
        worker = self._make_layout_budget_worker(
            monkeypatch, gpu_memory_utilization=utilization
        )
        worker.cache_config.kv_cache_memory_bytes = explicit

        available = MetalWorker.determine_available_memory(worker)

        assert available == expected
        worker.model_runner.profile_run.assert_called_once_with()
        # Without a plan, initialize_from_config skips the working-set check.
        assert worker.rss_plan == ResidencySetSizePlan(
            metal_limit=10_000_000_000,
            model_memory=2_000_000_000,
            overhead=100_000_000,
        )

    @pytest.mark.parametrize("explicit", [0, -1])
    def test_explicit_cache_bytes_must_be_positive(self, monkeypatch, explicit):
        worker = self._make_layout_budget_worker(
            monkeypatch, gpu_memory_utilization=0.5
        )
        worker.cache_config.kv_cache_memory_bytes = explicit
        with pytest.raises(ValueError, match="kv-cache-memory-bytes must be positive"):
            MetalWorker.determine_available_memory(worker)

    def test_layout_budget_oom_reports_breakdown_and_mitigations(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A budget that cannot fit fails on Metal's own diagnostics.

        The upstream-storage path used to hand a negative budget straight
        to vLLM, whose generic error names none of the terms below.
        """
        worker = self._make_layout_budget_worker(
            monkeypatch, gpu_memory_utilization=0.15
        )

        with pytest.raises(ValueError) as exc_info:
            MetalWorker.determine_available_memory(worker)

        message = str(exc_info.value)
        assert "not enough Metal memory for KV cache" in message
        assert "fraction=0.15" in message
        assert "model_memory=2.00GB" in message
        assert "overhead=0.10GB" in message
        assert "kv_budget=-0.60GB" in message
        assert "increase --gpu-memory-utilization (currently 0.15)" in message

    def test_layout_budget_skips_dense_block_floor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A small positive budget is reported, not rejected, on this path.

        The per-block size here is the dense estimate; vLLM chooses the real
        layout afterwards and a few dense blocks of budget can still yield a
        valid grouped layout (see the Gemma4 grouped-layout tests).
        """
        worker = self._make_layout_budget_worker(
            monkeypatch, gpu_memory_utilization=0.5
        )
        # 2.9 GB budget / 1 GB dense blocks = 2 blocks, under the 16-block
        # floor the capacity path enforces.
        worker.get_cache_block_size_bytes = MagicMock(return_value=1_000_000_000)

        assert MetalWorker.determine_available_memory(worker) == 2_900_000_000


class TestSleepMode:
    """Sleep frees the KV cache (level 1) or KV + weights (level 2)."""

    def _worker(self, supported: bool = True) -> tuple[MetalWorker, list[str]]:
        calls: list[str] = []

        def reload_weights(**kwargs) -> None:
            calls.append("reload_weights")

        runner = SimpleNamespace(
            release_kv_cache_memory=lambda: calls.append("release_kv"),
            restore_kv_cache_memory=lambda: calls.append("restore_kv"),
            release_weights=lambda: calls.append("release_weights"),
            reload_weights=reload_weights,
            supports_sleep_level_2=lambda: supported,
        )
        return _make_worker(runner), calls

    def test_level_one_releases_kv_and_wake_restores_it(self) -> None:
        worker, calls = self._worker()

        MetalWorker.sleep(worker, level=1)
        MetalWorker.wake_up(worker, tags=None)

        assert calls == ["release_kv", "restore_kv"]

    def test_waking_only_weights_keeps_the_kv_cache_released(self) -> None:
        worker, calls = self._worker()

        MetalWorker.sleep(worker, level=1)
        MetalWorker.wake_up(worker, tags=["weights"])

        assert calls == ["release_kv"]

    def test_level_two_releases_weights_and_reloads_them(self) -> None:
        worker, calls = self._worker()

        MetalWorker.sleep(worker, level=2)
        assert MetalWorker.has_incomplete_weight_update(worker) is True

        # Upstream level-2 order: weights tag, reload, then KV tag.
        MetalWorker.wake_up(worker, tags=["weights"])
        MetalWorker.reload_weights(worker)
        assert MetalWorker.has_incomplete_weight_update(worker) is False
        MetalWorker.wake_up(worker, tags=["kv_cache"])

        assert calls == [
            "release_kv",
            "release_weights",
            "reload_weights",
            "restore_kv",
        ]

    def test_plain_wake_up_reloads_weights_before_the_kv_cache(self) -> None:
        # vLLM resumes the scheduler once nothing is asleep, and requests
        # queued during sleep run at once: they must not reach released
        # weights.
        worker, calls = self._worker()
        worker.model_runner.execute_model = MagicMock(return_value="ok")

        MetalWorker.sleep(worker, level=2)
        MetalWorker.wake_up(worker, tags=None)

        assert calls == [
            "release_kv",
            "release_weights",
            "reload_weights",
            "restore_kv",
        ]
        assert MetalWorker.has_incomplete_weight_update(worker) is False
        assert MetalWorker.execute_model(worker, MagicMock()) == "ok"

    def test_reload_after_wake_is_a_no_op(self) -> None:
        worker, calls = self._worker()

        MetalWorker.sleep(worker, level=2)
        MetalWorker.wake_up(worker, tags=None)
        MetalWorker.reload_weights(worker)

        assert calls.count("reload_weights") == 1

    def test_waking_only_the_kv_cache_keeps_weights_released(self) -> None:
        worker, calls = self._worker()

        MetalWorker.sleep(worker, level=2)
        MetalWorker.wake_up(worker, tags=["kv_cache"])

        assert "reload_weights" not in calls
        assert MetalWorker.has_incomplete_weight_update(worker) is True

    def test_unsupported_level_two_is_rejected_before_releasing(self) -> None:
        # vLLM has already paused the scheduler when the worker refuses, so
        # the error must point at wake_up() and wake_up() must not fail.
        worker, calls = self._worker(supported=False)

        with pytest.raises(NotImplementedError, match=r"not supported.*wake_up"):
            MetalWorker.sleep(worker, level=2)
        MetalWorker.wake_up(worker, tags=None)

        assert calls == []

    def test_discarding_weights_uses_the_level_two_path(self) -> None:
        worker, calls = self._worker()

        MetalWorker.discard(worker, ("weights",))

        assert calls == ["release_weights"]

    def test_discarding_weights_is_rejected_when_unsupported(self) -> None:
        worker, calls = self._worker(supported=False)

        with pytest.raises(NotImplementedError, match="not supported"):
            MetalWorker.discard(worker, ("weights",))

        assert calls == []

    def test_execute_model_is_rejected_until_weights_reload(self) -> None:
        worker, calls = self._worker()
        worker.model_runner.execute_model = MagicMock(return_value="ok")

        MetalWorker.sleep(worker, level=2)
        with pytest.raises(RuntimeError, match="reload_weights"):
            MetalWorker.execute_model(worker, MagicMock())

        MetalWorker.reload_weights(worker)
        assert MetalWorker.execute_model(worker, MagicMock()) == "ok"

    def test_wake_after_a_failed_release_does_not_restore(self, monkeypatch) -> None:
        def release() -> None:
            raise NotImplementedError("unsupported KV cache")

        restores: list[str] = []
        worker = _make_worker(
            SimpleNamespace(
                release_kv_cache_memory=release,
                restore_kv_cache_memory=lambda: restores.append("restore"),
            )
        )
        executor = UniProcExecutor.__new__(UniProcExecutor)
        executor.sleeping_tags = set()

        def collective_rpc(
            method: str,
            timeout: float | None = None,
            args: tuple[object, ...] = (),
            kwargs: dict[str, object] | None = None,
            non_block: bool = False,
        ) -> list[object]:
            assert timeout is None
            assert not non_block
            return [getattr(worker, method)(*args, **(kwargs or {}))]

        monkeypatch.setattr(executor, "collective_rpc", collective_rpc)

        with pytest.raises(NotImplementedError, match="unsupported KV cache"):
            executor.discard(("kv_cache",))
        assert executor.sleeping_tags == {"kv_cache"}

        executor.wake_up(tags=["kv_cache"])

        assert executor.sleeping_tags == set()
        assert restores == []


class TestSleepReleasesHostPool:
    """Sleep frees the KV offloading host pool with the KV cache."""

    def _runner(self, monkeypatch, group, runtime=None):
        import vllm_metal.v1.model_runner as mr

        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: group is not None)
        monkeypatch.setattr(mr, "get_kv_transfer_group", lambda: group)
        return make_stub_runner(_paged_attention_runtime=runtime)

    def test_releases_and_restores_the_pool(self, monkeypatch) -> None:
        connector = MagicMock(spec=MetalOffloadingConnector)
        runner = self._runner(monkeypatch, connector)

        runner.release_kv_cache_memory()
        connector.release_host_pool.assert_called_once_with()
        connector.restore_host_pool.assert_not_called()

        runner.restore_kv_cache_memory()
        connector.restore_host_pool.assert_called_once_with()

    @pytest.mark.parametrize(
        ("runtime_kind", "error_type"),
        [("mock", NotImplementedError), ("mla", RuntimeError)],
    )
    def test_keeps_the_pool_if_the_kv_cache_cannot_be_freed(
        self, monkeypatch, runtime_kind, error_type
    ) -> None:
        connector = MagicMock(spec=MetalOffloadingConnector)
        if runtime_kind == "mla":
            # An unbound runtime cannot release storage.
            runtime = MLAPagedAttentionRuntime()
        else:
            runtime = MagicMock()
            runtime.release_kv_memory.side_effect = NotImplementedError
        runner = self._runner(monkeypatch, connector, runtime)

        with pytest.raises(error_type):
            runner.release_kv_cache_memory()
        connector.release_host_pool.assert_not_called()

    def test_wake_reuses_the_pool_before_the_kv_cache(self, monkeypatch) -> None:
        parent = MagicMock()
        parent.connector = MagicMock(spec=MetalOffloadingConnector)
        runner = self._runner(monkeypatch, parent.connector, parent.runtime)

        runner.restore_kv_cache_memory()

        assert [c[0] for c in parent.mock_calls] == [
            "connector.restore_host_pool",
            "runtime.restore_kv_memory",
        ]

    def test_skips_the_pool_without_metal_offloading(self, monkeypatch) -> None:
        other = MagicMock(spec=["release_host_pool", "restore_host_pool"])
        for group in (None, other):
            runner = self._runner(monkeypatch, group)
            runner.release_kv_cache_memory()
            runner.restore_kv_cache_memory()
        other.release_host_pool.assert_not_called()
        other.restore_host_pool.assert_not_called()


class TestPagedAttentionPlanDiagnostics:
    @pytest.mark.parametrize(
        "key_format,value_format,histories",
        [
            ("q8_0", "q3_0", 3),
            ("int8", "q3_0", 3),
            ("uint8", "q3_0", 1),
            ("q4_0", "q3_0", 1),
            ("q8_0", "q4_0", 1),
        ],
    )
    def test_tq_format_controls_startup_reservation(
        self, monkeypatch, key_format, value_format, histories
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL", "1")
        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL_MAX_MIB", "auto")
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: MetalConfig(
                mlx_device="gpu",
                turboquant=True,
                k_quant=key_format,
                v_quant=value_format,
            ),
        )
        runner = make_stub_runner(
            num_kv_heads=2,
            head_dim=128,
            kv_cache_dtype=mx.bfloat16,
            scheduler_config=SimpleNamespace(
                max_num_seqs=4, max_num_batched_tokens=193
            ),
        )
        runner.model_config.max_model_len = 8192
        runner.model_config.get_num_attention_heads = lambda _: 8
        # A 193-query step can hold three 64-token prefills or one 128-token
        # prefill. The startup cap must cover that many independent histories,
        # with metadata/routing overhead smaller than one additional history.
        history_bytes = 8192 * 2 * 128 * 4
        allowance = runner.tq_prefill_workspace_bytes
        assert histories * history_bytes < allowance < (histories + 1) * history_bytes

    @pytest.mark.parametrize("length,sequences", [(512, 1), (4096, 4), (131072, 1)])
    def test_tq_auto_reservation_covers_history_and_stays_fixed(
        self, monkeypatch, length, sequences
    ) -> None:
        from vllm_metal.attention.caches.turboquant import prefill_workspace_bytes

        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL", "1")
        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL_MAX_MIB", "auto")
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: MetalConfig(mlx_device="gpu", turboquant=True),
        )
        runner = make_stub_runner(
            num_kv_heads=2,
            head_dim=128,
            kv_cache_dtype=mx.bfloat16,
            scheduler_config=SimpleNamespace(
                max_num_seqs=sequences, max_num_batched_tokens=sequences * 128
            ),
        )
        # vLLM resolves the model limit before planning even for --max-model-len=-1.
        runner.model_config.original_max_model_len = -1
        runner.model_config.max_model_len = length
        runner.model_config.get_num_attention_heads = lambda _: 8
        allowance = runner.tq_prefill_workspace_bytes
        # All independent histories can be read by this step, even though its
        # new-token budget is far smaller than their combined context length.
        assert allowance >= sequences * length * 2 * 2 * 128 * 2
        assert allowance < prefill_workspace_bytes()

        planner = self._make_planner(runner, gpu_memory_utilization=0.5)
        monkeypatch.setattr(WorkerCachePlanner, "_metal_limit_bytes", lambda _: 10**10)
        monkeypatch.setattr(WorkerCachePlanner, "get_model_memory_usage", lambda _: 0)
        # A later auto-fit shrinks the config, not the already reserved workspace.
        runner.model_config.max_model_len = length // 2
        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL_MAX_MIB", "0")
        assert runner.tq_prefill_workspace_bytes == allowance
        plan = planner._paged_attention_plan(overhead=0)
        assert plan.overhead == allowance
        assert plan.kv_budget == 5 * 10**9 - allowance

    @pytest.mark.parametrize(
        "head_dim,kv_cache_dtype", [(96, mx.bfloat16), (128, mx.float32)]
    )
    def test_tq_cap_zero_when_dtype_or_head_dim_unsupported(
        self, monkeypatch, head_dim, kv_cache_dtype
    ) -> None:
        """Unsupported dtype/head_dim resolves cap=0 instead of an allowance."""
        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL", "1")
        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL_MAX_MIB", "auto")
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: MetalConfig(mlx_device="gpu", turboquant=True),
        )
        runner = make_stub_runner(
            num_kv_heads=2,
            head_dim=head_dim,
            kv_cache_dtype=kv_cache_dtype,
            scheduler_config=SimpleNamespace(
                max_num_seqs=4, max_num_batched_tokens=512
            ),
        )
        assert runner.tq_prefill_workspace_bytes == 0

    def test_tq_speculative_keeps_the_full_auto_allowance(self, monkeypatch) -> None:
        """cap stays None under speculation: the reservation is not bounded."""
        from vllm_metal.attention.caches.turboquant import prefill_workspace_bytes

        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL", "1")
        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL_MAX_MIB", "auto")
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: MetalConfig(mlx_device="gpu", turboquant=True),
        )
        runner = make_stub_runner(
            num_kv_heads=2,
            head_dim=128,
            kv_cache_dtype=mx.bfloat16,
            scheduler_config=SimpleNamespace(
                max_num_seqs=4, max_num_batched_tokens=512
            ),
        )
        runner.vllm_config.speculative_config = object()
        assert runner.tq_prefill_workspace_bytes == prefill_workspace_bytes()

    @pytest.mark.parametrize(
        "turboquant,mode,expected_mib",
        [(True, "1", 64), (True, "0", 0), (False, "1", 0)],
    )
    def test_tq_workspace_is_reserved_inside_memory_fraction(
        self, monkeypatch, turboquant, mode, expected_mib
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL", mode)
        monkeypatch.setenv("VLLM_METAL_TQ_PREFILL_MAX_MIB", "64")
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: MetalConfig(mlx_device="gpu", turboquant=turboquant),
        )
        runner = make_stub_runner(
            num_kv_heads=2,
            head_dim=128,
            kv_cache_dtype=mx.bfloat16,
            scheduler_config=SimpleNamespace(
                max_num_seqs=4, max_num_batched_tokens=2048
            ),
        )
        runner.model_config.get_num_attention_heads = lambda _: 8
        planner = self._make_planner(runner, gpu_memory_utilization=0.5)
        monkeypatch.setattr(
            WorkerCachePlanner, "_metal_limit_bytes", lambda self: 10_000_000_000
        )
        monkeypatch.setattr(
            WorkerCachePlanner, "get_model_memory_usage", lambda self: 2_000_000_000
        )
        plan = planner._paged_attention_plan(overhead=100_000_000)
        assert plan.kv_budget == 2_900_000_000 - expected_mib * 2**20
        assert plan.overhead == 100_000_000 + expected_mib * 2**20

    def _make_planner(
        self,
        model_runner: object,
        *,
        gpu_memory_utilization: float,
        block_size: int = 16,
        per_block_bytes: int = 1,
    ) -> WorkerCachePlanner:
        worker = _make_worker(model_runner)
        worker.cache_config.block_size = block_size
        worker.cache_config.gpu_memory_utilization = gpu_memory_utilization
        worker.get_cache_block_size_bytes = MagicMock(return_value=per_block_bytes)
        return WorkerCachePlanner(worker)

    @pytest.mark.parametrize(
        ("explicit", "mitigation"),
        # A too-small explicit --kv-cache-memory-bytes is caught by vLLM's own
        # admission check against the reported budget; the metal-side plan
        # validation guards the utilization-derived budget going negative.
        [
            (None, "increase --gpu-memory-utilization (currently 0.15)"),
        ],
    )
    def test_small_budget_error_names_active_setting(
        self, monkeypatch, explicit, mitigation
    ) -> None:
        runner = SimpleNamespace(
            is_hybrid=False,
            moe_expert_reserved_bytes=0,
            qsa_selection_workspace_bytes=0,
            scheduler_memory_reporting_mode=lambda: "paged_attention_layout_budget",
            profile_run=lambda: 100_000_000,
        )
        planner = self._make_planner(runner, gpu_memory_utilization=0.15)
        planner._worker.cache_config.kv_cache_memory_bytes = explicit
        monkeypatch.setattr(
            WorkerCachePlanner,
            "_metal_limit_bytes",
            lambda self: 10_000_000_000,
        )
        monkeypatch.setattr(
            WorkerCachePlanner,
            "get_model_memory_usage",
            lambda self: 2_000_000_000,
        )

        with pytest.raises(ValueError) as exc_info:
            planner.determine_available_memory()

        assert mitigation in str(exc_info.value)

    def test_non_hybrid_oom_error_omits_gdn_reservation(self, monkeypatch) -> None:
        runner = SimpleNamespace(
            is_hybrid=False,
            moe_expert_reserved_bytes=0,
            qsa_selection_workspace_bytes=0,
        )
        planner = self._make_planner(runner, gpu_memory_utilization=0.1)
        monkeypatch.setattr(
            WorkerCachePlanner,
            "_metal_limit_bytes",
            lambda self: 10_000_000_000,
        )
        monkeypatch.setattr(
            WorkerCachePlanner,
            "get_model_memory_usage",
            lambda self: 2_000_000_000,
        )

        plan = planner._paged_attention_plan(overhead=100_000_000)
        with pytest.raises(ValueError) as exc_info:
            planner._validate_paged_attention_plan(plan)

        message = str(exc_info.value)
        assert "hybrid_gdn_state" not in message
        assert "kv_budget_before_hybrid" not in message
        assert "--max-num-seqs" not in message
        assert "kv_budget=-1.10GB" in message

    @pytest.mark.parametrize(
        ("gpu_mem_util", "expected"),
        [
            pytest.param(None, 0.92, id="vllm_default"),
            pytest.param(0.5, 0.5, id="vllm_flag"),
        ],
    )
    def test_memory_fraction_follows_gpu_memory_utilization(
        self, gpu_mem_util: float | None, expected: float
    ) -> None:
        worker = _make_worker(SimpleNamespace(is_hybrid=False))
        worker.cache_config.gpu_memory_utilization = gpu_mem_util

        fraction = WorkerCachePlanner(worker)._memory_fraction()

        assert fraction == expected

    @pytest.mark.parametrize(
        ("override", "expected_blocks"),
        # vLLM owns override semantics on the layout path: the configured
        # count is used verbatim, decoupled from the profiled budget.
        [(None, 64), (7, 7), (64, 64), (65, 65)],
    )
    @pytest.mark.parametrize("explicit", [False, True])
    def test_draft_pool_override_through_engine_initialization(
        self, monkeypatch, override, expected_blocks, explicit
    ) -> None:
        runner = make_stub_runner(
            model=SimpleNamespace(),
            num_layers=1,
            num_kv_cache_layers=1,
            num_kv_heads=1,
            head_dim=64,
            kv_cache_dtype=mx.bfloat16,
            cache_config=make_cache_config(
                block_size=16,
                gpu_memory_utilization=0.1 if explicit else 0.5,
                num_gpu_blocks_override=override,
            ),
            profile_run=lambda: 0,
        )
        config = runner.vllm_config
        config.attention_config = AttentionConfig()
        config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
        config.model_config.is_deepseek_v4 = False
        config.model_config.max_model_len = 64
        config.model_config.original_max_model_len = 64
        config.max_in_flight_tokens = 0
        config.parallel_config = VllmConfig().parallel_config
        config.kv_transfer_config = None
        # Draft-model KV binds into the target's shared storage.
        config.speculative_config = SimpleNamespace(method="draft_model")
        runner._draft_dims = DraftDims(1, 1, 64)
        drafter = DraftModelProposer(
            model=SimpleNamespace(),
            block_size=16,
            max_model_len=runner.model_config.max_model_len,
            num_layers=1,
            controller=runner._spec_decode_controller,
            extract_logits=lambda output: output,
        )
        drafter._dims = runner._draft_dims
        runner._drafter = drafter

        # Only model patching and host observations are stubbed; both target and
        # draft pools allocate real arrays, and vLLM plans their scheduler groups.
        def patch_model(backend, model):
            model.backend = backend
            return 1

        monkeypatch.setattr(SDPAPagedAttentionRuntime, "patch_model", patch_model)
        worker = _make_worker(runner)
        worker.vllm_config = config
        worker.cache_config = config.cache_config
        per_block_bytes = worker.get_cache_block_size_bytes()
        if explicit:
            # Budget both physical pools, round down the partial block, and
            # ignore the smaller utilization-derived capacity.
            worker.cache_config.kv_cache_memory_bytes = 65 * per_block_bytes - 1
        monkeypatch.setenv("VLLM_METAL_KV_COMMIT_PROBE", "0")
        monkeypatch.setattr(
            WorkerCachePlanner, "_metal_limit_bytes", lambda self: 128 * per_block_bytes
        )
        monkeypatch.setattr(
            WorkerCachePlanner, "get_model_memory_usage", lambda self: 0
        )

        available_memory = worker.determine_available_memory()
        groups = get_kv_cache_groups(config, worker.get_kv_cache_layer_configs())
        kv_config = get_kv_cache_configs(
            config,
            [worker.get_kv_cache_layer_configs()],
            [available_memory],
            groups,
        )[0]
        kv_config.kv_cache_layout = config.cache_config.kv_cache_layout
        worker.initialize_from_config(kv_config)

        budget = 65 * per_block_bytes - 1 if explicit else 64 * per_block_bytes
        assert available_memory == budget
        assert kv_config.num_blocks == expected_blocks
        runtime = runner.paged_attention_runtime
        assert isinstance(runtime, SDPAPagedAttentionRuntime)
        assert runtime.num_blocks() == expected_blocks
        # The draft backend reads the same shared storage, not its own pool.
        draft_backend = drafter._model.backend
        assert draft_backend.num_blocks() == expected_blocks
        assert draft_backend.storage is runtime.storage
        draft_group = kv_config.kv_cache_groups[drafter._scheduler_group_index]
        assert "draft_layers.0.self_attn" in draft_group.layer_names


class TestHybridPlanGuard:
    def test_hybrid_sizing_without_plan_rejects(self) -> None:
        # The typed config says hybrid; the stub leaves the plan at None.
        runner = make_stub_runner(is_hybrid=True)

        with pytest.raises(RuntimeError, match="no resolved hybrid_runtime_plan"):
            runner._cache_policy._build_hybrid_backend()


class TestShutdownClosesConnectorStep:
    """The connector step must end before the transfer group is torn down."""

    def test_step_closes_before_kv_transfer_shutdown(self, monkeypatch) -> None:
        order: list[str] = []
        runner = SimpleNamespace(
            finish_kv_connector_step=lambda: order.append("close"),
        )
        worker = _make_worker(runner)
        worker._metal_profiler = None
        monkeypatch.setattr(
            worker_mod, "ensure_kv_transfer_shutdown", lambda: order.append("shutdown")
        )
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: True)

        MetalWorker.shutdown(worker)

        assert order == ["close", "shutdown"]

    def test_shutdown_survives_a_runner_without_the_hook(self, monkeypatch) -> None:
        """STT runners have no connector step; shutdown must not care."""
        calls: list[str] = []
        worker = _make_worker(SimpleNamespace())
        worker._metal_profiler = None
        monkeypatch.setattr(
            worker_mod, "ensure_kv_transfer_shutdown", lambda: calls.append("shutdown")
        )

        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: True)

        MetalWorker.shutdown(worker)

        assert calls == ["shutdown"]

    def test_shutdown_without_a_transfer_group_is_upstream(self, monkeypatch) -> None:
        """Without the offloading connector no connector teardown runs."""
        calls: list[str] = []
        runner = SimpleNamespace(
            finish_kv_connector_step=lambda: calls.append("close"),
        )
        worker = _make_worker(runner)
        worker._metal_profiler = None
        monkeypatch.setattr(
            worker_mod, "ensure_kv_transfer_shutdown", lambda: calls.append("shutdown")
        )
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: False)

        MetalWorker.shutdown(worker)

        assert calls == []


class TestKVConnectorLifecycle:
    """initialize_from_config wires the connector around KV cache creation.

    The connector exists before ``initialize_kv_cache``, as on GPUWorker. The
    ``KVCacheStorage`` is allocated inside ``initialize_kv_cache``, so it is
    registered only after it.
    """

    def _worker(
        self,
        monkeypatch,
        kv_transfer_config: object,
        *,
        has_group: bool,
        runner_has_hook: bool = True,
    ) -> tuple[MetalWorker, list[str]]:
        calls: list[str] = []
        monkeypatch.setattr(
            worker_mod,
            "ensure_kv_transfer_initialized",
            lambda *_: calls.append("connector"),
        )
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: has_group)
        runner = SimpleNamespace(initialize_kv_cache=lambda _cfg: calls.append("init"))
        if runner_has_hook:
            runner.register_kv_connector_caches = lambda: calls.append("register")
        worker = _make_worker(runner)
        worker.vllm_config.kv_transfer_config = kv_transfer_config
        return worker, calls

    def _kv_cache_config(self) -> SimpleNamespace:
        return SimpleNamespace(kv_cache_layout=None)

    def test_no_transfer_config_only_initializes_the_cache(self, monkeypatch) -> None:
        worker, calls = self._worker(monkeypatch, None, has_group=False)
        MetalWorker.initialize_from_config(worker, self._kv_cache_config())
        assert calls == ["init"]

    def test_inert_transfer_config_skips_the_guard(self, monkeypatch) -> None:
        inert = SimpleNamespace(kv_connector=None)
        worker, calls = self._worker(monkeypatch, inert, has_group=False)
        MetalWorker.initialize_from_config(worker, self._kv_cache_config())
        assert calls == ["init"]

    def test_other_connector_sees_upstream_worker(self, monkeypatch) -> None:
        """A non-offload connector gets none of the offload wiring."""
        nixl = SimpleNamespace(kv_connector="NixlConnector")
        worker, calls = self._worker(monkeypatch, nixl, has_group=False)
        MetalWorker.initialize_from_config(worker, self._kv_cache_config())
        assert calls == ["init"]

    def test_connector_registers_storage_after_allocation(self, monkeypatch) -> None:
        configured = SimpleNamespace(kv_connector="MetalOffloadingConnector")
        worker, calls = self._worker(monkeypatch, configured, has_group=True)
        MetalWorker.initialize_from_config(worker, self._kv_cache_config())
        assert calls == ["connector", "init", "register"]

    def test_unsupported_model_fails_before_the_kv_cache(self, monkeypatch) -> None:
        """The connector checks the KV cache groups at construction, so an
        unsupported model fails before the KV cache is allocated."""
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole

        configured = SimpleNamespace(
            kv_connector="MetalOffloadingConnector",
            kv_connector_module_path="vllm_metal.v1.kv_offload.connector",
            engine_id="test",
        )
        worker, calls = self._worker(monkeypatch, configured, has_group=True)
        worker.vllm_config.scheduler_config = SimpleNamespace(
            disable_hybrid_kv_cache_manager=False
        )
        monkeypatch.setattr(
            worker_mod,
            "ensure_kv_transfer_initialized",
            lambda vllm_config, kv_cache_config: KVConnectorFactory.create_connector(
                vllm_config, KVConnectorRole.WORKER, kv_cache_config
            ),
        )
        group = KVCacheGroup.from_layers(
            {
                "layer0": FullAttentionManager.layer_config(
                    AttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.float16,
                    )
                )
            }
        )
        kv_cache_config = SimpleNamespace(
            kv_cache_layout=None, kv_cache_groups=[group, group]
        )
        with pytest.raises(NotImplementedError, match="2 groups"):
            MetalWorker.initialize_from_config(worker, kv_cache_config)
        assert calls == []

    def test_stt_runner_rejects_offloading(self, monkeypatch) -> None:
        configured = SimpleNamespace(kv_connector="MetalOffloadingConnector")
        worker, _ = self._worker(
            monkeypatch, configured, has_group=True, runner_has_hook=False
        )
        with pytest.raises(NotImplementedError, match="STT"):
            MetalWorker.initialize_from_config(worker, self._kv_cache_config())

    def test_handshake_metadata_is_none_without_a_connector(self, monkeypatch) -> None:
        monkeypatch.setattr(worker_mod, "has_kv_transfer_group", lambda: False)
        worker = _make_worker(SimpleNamespace())
        assert worker.get_kv_connector_handshake_metadata() is None


# The planner's budget before the commit probe: 10 GB * 0.5 - 2 GB weights -
# 0.1 GB overhead. The reserve the probe holds back is max(1 GiB, 10 GB / 16).
_PLANNED_KV_BUDGET = 2_900_000_000
_PROBE_RESERVE = 1 << 30


class TestCommitProbeBudget:
    """The startup probe tells the machine's answer without capping the plan.

    The pool is allocated lazily, so without the probe a plan the machine
    cannot hold stays invisible until a request writes a block -- a swap storm
    or a jetsam kill mid-generation instead of an answer at load time.
    """

    def _plan(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        free_bytes: int,
        swap_out_bytes: int = 0,
        per_block_bytes: int = 1_000_000,
        turboquant_workspace: int = 0,
        qsa_workspace: int = 0,
        compressed_bytes: int = 0,
    ):
        worker = _make_worker(
            SimpleNamespace(
                is_hybrid=False,
                moe_expert_reserved_bytes=0,
                qsa_selection_workspace_bytes=qsa_workspace,
                tq_prefill_workspace_bytes=turboquant_workspace,
            )
        )
        worker.cache_config.gpu_memory_utilization = 0.5
        worker.get_cache_block_size_bytes = MagicMock(return_value=per_block_bytes)
        planner = WorkerCachePlanner(worker)
        monkeypatch.setattr(
            WorkerCachePlanner, "_metal_limit_bytes", lambda self: 10_000_000_000
        )
        monkeypatch.setattr(
            WorkerCachePlanner, "get_model_memory_usage", lambda self: 2_000_000_000
        )
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.get_config",
            lambda: MetalConfig(
                mlx_device="gpu", turboquant=bool(turboquant_workspace)
            ),
        )
        monkeypatch.setenv("VLLM_METAL_KV_COMMIT_PROBE", "1")

        def fake_probe(nbytes: int) -> CommitProbe:
            assert nbytes == min(_PLANNED_KV_BUDGET, KV_COMMIT_SAMPLE_BYTES)
            return CommitProbe(
                probed_bytes=nbytes,
                swap_out_before=1_000,
                swap_out_after=1_000 + swap_out_bytes,
                available_before=free_bytes,
                available_after=free_bytes,
                seconds=0.01,
                compressed_before=1_000,
                compressed_after=1_000 + compressed_bytes,
            )

        monkeypatch.setattr("vllm_metal.v1.cache_policy.probe_commit", fake_probe)
        return planner._paged_attention_plan(overhead=100_000_000)

    def test_pool_that_fits_free_memory_is_left_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        plan = self._plan(monkeypatch, free_bytes=8 << 30)

        assert plan.kv_budget == _PLANNED_KV_BUDGET
        assert "increase --gpu-memory-utilization" in plan.format_mitigations()

    def test_busy_machine_keeps_the_capacity_it_was_given(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Free memory below the plan is reported, not charged to capacity.

        The pool backs blocks as requests use them, so an idle pool never needs
        the blocks the plan allows; shrinking to today's free memory would hand
        back exactly the capacity the lazy allocation exists to keep.
        """
        caplog.set_level("WARNING", logger="vllm_metal.v1.cache_policy")

        plan = self._plan(monkeypatch, free_bytes=2 << 30)

        assert plan.kv_budget == _PLANNED_KV_BUDGET
        assert "larger than this machine's free memory" in caplog.text

    def test_a_machine_that_pages_is_charged_to_capacity(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Paging to back the sample is the machine saying it has no headroom."""
        caplog.set_level("WARNING", logger="vllm_metal.v1.cache_policy")
        over_tolerance = kv_swap_tolerance_bytes(KV_COMMIT_SAMPLE_BYTES) + 1

        plan = self._plan(
            monkeypatch,
            free_bytes=2 << 30,
            swap_out_bytes=over_tolerance,
        )

        # Free memory less the reserve, kept to the byte: vLLM picks its own
        # grouped layout from the budget it is handed.
        assert plan.kv_budget == (2 << 30) - _PROBE_RESERVE
        assert plan.per_block_bytes == 1_000_000
        assert plan.fraction == 0.5
        assert "sized down" in caplog.text

    def test_reclaimed_swap_does_not_hide_new_paging(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Occupancy can fall while the kernel is paging.

        A probe that measured swap *occupancy* would read flat here: the kernel
        swapped the sample out and reclaimed an equal amount elsewhere. The
        cumulative counter is what says the machine paged.
        """
        caplog.set_level("WARNING", logger="vllm_metal.v1.cache_policy")
        over_tolerance = kv_swap_tolerance_bytes(KV_COMMIT_SAMPLE_BYTES) + 1

        plan = self._plan(
            monkeypatch,
            free_bytes=2 << 30,
            swap_out_bytes=over_tolerance,
        )

        assert plan.kv_budget == (2 << 30) - _PROBE_RESERVE
        assert "sized down" in caplog.text

    def test_paged_machine_does_not_advise_raising_the_fraction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Once the probe sizes the pool to free memory, the fraction no longer
        bounds it, so the error must not tell the user to raise it."""
        over_tolerance = kv_swap_tolerance_bytes(KV_COMMIT_SAMPLE_BYTES) + 1

        plan = self._plan(
            monkeypatch,
            free_bytes=_PROBE_RESERVE // 2,
            swap_out_bytes=over_tolerance,
        )

        assert plan.kv_budget <= 0
        mitigations = plan.format_mitigations()
        assert "close other applications" in mitigations
        assert "increase --gpu-memory-utilization" not in mitigations

    def test_capacity_survives_a_fit_below_one_dense_block(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A positive fit under the dense estimate is still a budget.

        vLLM chooses the real (grouped) layout from the bytes it is handed, and
        the dense per-block estimate here is larger than the whole fit, so
        rounding to it would hand vLLM nothing at all.
        """
        plan = self._plan(
            monkeypatch,
            free_bytes=2 << 30,
            swap_out_bytes=kv_swap_tolerance_bytes(KV_COMMIT_SAMPLE_BYTES) + 1,
            per_block_bytes=2 << 30,
        )

        assert plan.kv_budget == (2 << 30) - _PROBE_RESERVE

    @pytest.mark.parametrize("kind", ["turboquant_workspace", "qsa_workspace"])
    def test_engine_workspace_is_carved_out_of_the_cap(
        self, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        """Retained workspace is not part of what is free for the pool.

        The TurboQuant prefill and QSA selection workspaces are reserved before
        sizing and kept for the life of the server, so a cap that spends all of
        free memory on KV would put the engine's own workspace back into swap.
        """
        workspace = 1 << 30

        plan = self._plan(
            monkeypatch,
            free_bytes=3 << 30,
            swap_out_bytes=kv_swap_tolerance_bytes(KV_COMMIT_SAMPLE_BYTES) + 1,
            **{kind: workspace},
        )

        # Without the carve-out the cap would be 2 GiB (free less the reserve),
        # which is above the 1.7 GiB plan; with it the pool gets 1 GiB.
        assert plan.kv_budget == (3 << 30) - _PROBE_RESERVE - workspace

    @pytest.mark.parametrize("kind", ["turboquant_workspace", "qsa_workspace"])
    def test_engine_workspace_is_reserved_before_kv_sizing(
        self, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        workspace = 512 << 20

        plan = self._plan(monkeypatch, free_bytes=8 << 30, **{kind: workspace})

        assert plan.kv_budget == _PLANNED_KV_BUDGET - workspace

    def test_background_paging_is_not_pressure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Other processes paging out a few MB must not cost the pool capacity."""
        plan = self._plan(monkeypatch, free_bytes=2 << 30, swap_out_bytes=8 << 20)

        assert plan.kv_budget == _PLANNED_KV_BUDGET

    def test_probe_can_be_switched_off(self, monkeypatch: pytest.MonkeyPatch) -> None:
        worker = _make_worker(
            SimpleNamespace(
                is_hybrid=False,
                moe_expert_reserved_bytes=0,
                qsa_selection_workspace_bytes=0,
            )
        )
        worker.cache_config.gpu_memory_utilization = 0.5
        worker.get_cache_block_size_bytes = MagicMock(return_value=1_000_000)
        planner = WorkerCachePlanner(worker)
        monkeypatch.setattr(
            WorkerCachePlanner, "_metal_limit_bytes", lambda self: 10_000_000_000
        )
        monkeypatch.setattr(
            WorkerCachePlanner, "get_model_memory_usage", lambda self: 2_000_000_000
        )
        monkeypatch.setenv("VLLM_METAL_KV_COMMIT_PROBE", "0")
        monkeypatch.setattr(
            "vllm_metal.v1.cache_policy.probe_commit",
            lambda nbytes: pytest.fail("probe ran while switched off"),
        )

        plan = planner._paged_attention_plan(overhead=100_000_000)

        assert plan.kv_budget == _PLANNED_KV_BUDGET


_GB = 10**9


class TestMlxRsSize:
    """The KV cache and MLX residency sets share Metal's working set.

    A command buffer needs both sets resident; past the working set it fails
    with a Metal out-of-memory error instead of paging.
    """

    @staticmethod
    def _worker(runner: object) -> MetalWorker:
        worker = _make_worker(runner)
        worker.rss_plan = ResidencySetSizePlan(
            metal_limit=10 * _GB, model_memory=_GB, overhead=_GB
        )
        return worker

    @staticmethod
    def _kv_cache_config(size: int) -> SimpleNamespace:
        tensor = KVCacheTensor(
            size=size, layers=["a", "b"], layer_stride=size // 2, block_stride=1
        )
        return SimpleNamespace(kv_cache_layout=None, kv_cache_tensors=[tensor])

    def test_mlx_gets_what_the_kv_cache_leaves(self, monkeypatch) -> None:
        limits: list[int] = []
        monkeypatch.setattr(worker_mod.mx, "set_wired_limit", limits.append)
        worker = self._worker(SimpleNamespace(initialize_kv_cache=lambda _cfg: None))

        MetalWorker.initialize_from_config(worker, self._kv_cache_config(8 * _GB))

        assert limits == [2 * _GB]

    def test_a_kv_cache_past_the_working_set_is_refused_before_allocating(
        self,
    ) -> None:
        allocated: list[object] = []
        worker = self._worker(SimpleNamespace(initialize_kv_cache=allocated.append))

        with pytest.raises(ValueError, match=r"at most 8\.00GB"):
            MetalWorker.initialize_from_config(worker, self._kv_cache_config(9 * _GB))
        assert allocated == []


class TestKvPoolBytesAfterProbe:
    """The probe's arithmetic, where a plan starts costing capacity."""

    _TOLERANCE = kv_swap_tolerance_bytes(512 << 20)

    @staticmethod
    def _probe(
        available_before: int,
        probed_bytes: int,
        swap_out_bytes: int,
        compressed_bytes: int = 0,
    ):
        return CommitProbe(
            probed_bytes=probed_bytes,
            swap_out_before=0,
            swap_out_after=swap_out_bytes,
            available_before=available_before,
            available_after=available_before,
            seconds=0.0,
            compressed_before=0,
            compressed_after=compressed_bytes,
        )

    def _fit(
        self, plan: int, probe: CommitProbe, *, future_reserved_bytes: int = 0
    ) -> int:
        return kv_pool_bytes_after_probe(
            plan,
            probe,
            reserve_bytes=1 << 30,
            future_reserved_bytes=future_reserved_bytes,
            swap_tolerance_bytes=self._TOLERANCE,
        )

    def test_free_memory_short_of_the_plan_is_not_a_reason_to_shrink(self) -> None:
        assert self._fit(6 << 30, self._probe(2 << 30, 512 << 20, 0)) == 6 << 30

    def test_paging_beyond_the_tolerance_caps_at_free_memory(self) -> None:
        probe = self._probe(3 << 30, 512 << 20, self._TOLERANCE + 1)

        assert self._fit(6 << 30, probe) == (3 << 30) - (1 << 30)

    def test_future_reservations_are_not_available_to_the_pool(self) -> None:
        probe = self._probe(4 << 30, 512 << 20, self._TOLERANCE + 1)

        assert self._fit(6 << 30, probe, future_reserved_bytes=2 << 30) == 1 << 30

    def test_paging_inside_the_tolerance_is_noise(self) -> None:
        probe = self._probe(2 << 30, 512 << 20, self._TOLERANCE)

        assert self._fit(6 << 30, probe) == 6 << 30

    def test_compression_beyond_the_tolerance_caps_at_free_memory(self) -> None:
        # The compressor absorbs the sample and the swap file never moves.
        probe = self._probe(3 << 30, 512 << 20, 0, compressed_bytes=self._TOLERANCE + 1)

        assert self._fit(6 << 30, probe) == (3 << 30) - (1 << 30)

    def test_compression_and_swap_add_up_to_one_signal(self) -> None:
        half = self._TOLERANCE // 2
        probe = self._probe(3 << 30, 512 << 20, half + 1, compressed_bytes=half)

        assert self._fit(6 << 30, probe) == (3 << 30) - (1 << 30)

    def test_compression_inside_the_tolerance_is_noise(self) -> None:
        probe = self._probe(2 << 30, 512 << 20, 0, compressed_bytes=self._TOLERANCE)

        assert self._fit(6 << 30, probe) == 6 << 30

    def test_a_cap_never_goes_negative(self) -> None:
        """Free memory below the reserve leaves no pool, not a negative one."""
        probe = self._probe(1 << 29, 512 << 20, self._TOLERANCE + 1)

        assert self._fit(6 << 30, probe, future_reserved_bytes=2 << 30) == 0


class TestSwapTolerance:
    """The tolerance floor, where a fraction of a small probe rounds to nothing."""

    def test_a_small_probe_still_tolerates_background_paging(self) -> None:
        assert kv_swap_tolerance_bytes(1 << 20) == KV_COMMIT_SWAP_TOLERANCE_FLOOR_BYTES

    def test_a_large_probe_scales_with_its_size(self) -> None:
        assert (
            kv_swap_tolerance_bytes(512 << 20)
            == (512 << 20) // KV_COMMIT_SWAP_TOLERANCE_DIVISOR
        )
