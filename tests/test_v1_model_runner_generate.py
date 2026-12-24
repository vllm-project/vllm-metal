# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import mlx.core as mx
import numpy as np
import pytest
import torch
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.token_buffer import TokenBuffer

import vllm_metal.envs as metal_envs
import vllm_metal.v1.model_runner as mr
from tests.stub_runner import (
    admit_prefill_request,
    initialize_hybrid_runtime,
    make_gdn_hybrid_plan,
    make_gdn_shortconv_hybrid_plan,
    make_nemotron_hybrid_plan,
    make_state_cache,
    make_stub_runner,
)
from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import (
    PagedAttentionContext,
    clear_context,
    get_context,
)
from vllm_metal.attention.runtime.families.gdn import GDN_FAMILY
from vllm_metal.attention.runtime.families.qwen4 import QWEN4_FAMILY
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime
from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime
from vllm_metal.distributed.pipeline import PipelineGroup
from vllm_metal.v1.sampling import Sampler
from vllm_metal.v1.spec_decode import PagedDecodeSegment
from vllm_metal.v1.spec_decode.draft_model_proposer import DraftModelProposer
from vllm_metal.v1.spec_decode.gemma4_mtp import Gemma4MTPDraftSeed
from vllm_metal.v1.spec_decode.proposer import Gemma4MTPProposer, PendingDraftTokens
from vllm_metal.v1.structured_output import MetalStructuredOutputApplier


class HybridRuntimeStub:
    """Runner-boundary double; block IDs stand in for the scheduler's allocations."""

    def __init__(self, state_cache):
        self.cache = state_cache
        self.request_slots = {}
        self._free = []
        self.needs_materialize = False
        self.state_manager = self

    @property
    def free_slots(self):
        return tuple(self._free)

    def assign_step_slots(self, req_ids):
        new = list(
            dict.fromkeys(req for req in req_ids if req not in self.request_slots)
        )
        if len(self.request_slots) + len(new) > self.cache.max_seqs:
            raise RuntimeError("more slots than max_num_seqs")
        for req in new:
            slot = self._free.pop() if self._free else len(self.request_slots)
            self.cache.apply_pending_states()
            self.cache.zero_slots([slot], list(range(self.cache.num_layers)))
            self.request_slots[req] = slot
        self.needs_materialize |= bool(new)
        return [self.request_slots[req] for req in req_ids]

    def needs_step_context(self):
        return True

    def populate_step_context(self, *, req_ids, ctx, **kwargs):
        ctx.state_slot_mapping = self.assign_step_slots(req_ids)

    def extend_forward_eval_outputs(self, outputs):
        outputs.extend(self.cache.updated_state_arrays())

    def release_requests(self, req_ids):
        for req in req_ids:
            if req in self.request_slots:
                self._free.append(self.request_slots.pop(req))
                self.cache.apply_pending_states()
                self.needs_materialize = True

    def materialize_pending_state(self):
        if self.needs_materialize:
            self.cache.apply_pending_states()
            mx.eval(*self.cache.updated_state_arrays())
            self.needs_materialize = False


class ForwardOutputRuntimeStub:
    def __init__(self, arrays: list[mx.array]) -> None:
        self._arrays = arrays

    def needs_step_context(self) -> bool:
        return False

    def populate_step_context(
        self, *, req_ids: list[str], ctx, state_block_ids=None, step_positions=None
    ) -> None:
        del req_ids, ctx, state_block_ids, step_positions

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        outputs.extend(self._arrays)

    def release_requests(self, req_ids: set[str]) -> None:
        del req_ids

    def materialize_pending_state(self) -> None:
        return None


class PoolingForwardBackendStub:
    def __init__(self, hidden_states: mx.array) -> None:
        self.hidden_states = hidden_states
        self.ctx = None

    def forward_packed(self, input_ids, offset_caches):
        del input_ids, offset_caches
        # The runner stages a fresh context per forward; keep the live one.
        self.ctx = get_context()
        return self.hidden_states


def test_gemma4_mtp_config_installs_gemma4_proposer() -> None:
    runner = make_stub_runner(tokenizer=object())
    runner.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="mtp",
            draft_model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="gemma4_mtp"),
            ),
        ),
    )

    runner.install_drafter()

    assert isinstance(runner._drafter, Gemma4MTPProposer)


def test_draft_model_loads_before_cache_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proposer = Mock(spec=DraftModelProposer)
    build = Mock(return_value=proposer)
    monkeypatch.setattr(
        "vllm_metal.v1.spec_decode.draft_model_proposer.DraftModelProposer.build", build
    )
    spec = SimpleNamespace(
        method="draft_model",
        draft_load_config=None,
        draft_model_config=SimpleNamespace(max_model_len=128, hf_token=None),
    )
    runner = make_stub_runner(
        model_config=SimpleNamespace(runner_type="generate", hf_config=None),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=8),
        _model_lifecycle=SimpleNamespace(
            load=Mock(),
            install_decode_dispatch=Mock(),
        ),
    )
    runner.vllm_config.speculative_config = spec
    runner.kv_cache_dtype = mx.float16

    runner.load_model()

    assert runner._drafter is proposer
    build.assert_called_once()
    proposer.bind_paged_cache.assert_not_called()

    # install_drafter leaves the draft bind to _initialize_upstream_storage,
    # which hands the proposer the target's shared KV storage.
    runner.install_drafter()
    proposer.bind_paged_cache.assert_not_called()


class TestDrafterReleaseOnLifecycle:
    def test_reconcile_releases_drafter_state_for_invalidated_requests(self) -> None:
        released: list[set[str]] = []

        class _RecordingDrafter:
            def needs_target_hidden_states(self, *args, **kwargs) -> bool:
                return False

            def propose(self, ctx) -> None:
                return None

            def release_requests(self, req_ids: set[str]) -> None:
                released.append(set(req_ids))

        runner = make_stub_runner(tokenizer=object())
        runner._drafter = _RecordingDrafter()

        # Eviction and preemption invalidate the drafter's per-request
        # state, mirroring the runtime recurrent-state release path.
        runner._reconcile_request_lifecycle(
            {"done"},
            preempted_req_ids={"paused"},
            materialize_runtime_state=False,
        )

        assert released == [{"done", "paused"}]


class TestV1MetalModelRunnerGenerate:
    def _make_runner(self) -> mr.MetalModelRunner:
        return make_stub_runner(tokenizer=object())

    @pytest.fixture
    def runner_config(self):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                logits_processors=None,
                runner_type="generate",
                logprobs_mode="raw_logprobs",
                supports_multimodal_inputs=False,
                seed=0,
                is_diffusion=False,
                masked_token_ids=None,
            ),
            cache_config=SimpleNamespace(),
            scheduler_config=SimpleNamespace(async_scheduling=False),
            speculative_config=None,
            num_speculative_tokens=0,
            load_config=SimpleNamespace(download_dir=None),
        )

    @pytest.mark.parametrize(
        ("configured_processors", "installed_processors"),
        [
            ([object], ()),
            (None, (object(),)),
        ],
        ids=["configured", "installed-plugin"],
    )
    def test_init_rejects_custom_logits_processors(
        self,
        monkeypatch: pytest.MonkeyPatch,
        configured_processors: list[type] | None,
        installed_processors: tuple[object, ...],
    ) -> None:
        monkeypatch.setattr(
            mr, "entry_points", lambda **_: installed_processors, raising=False
        )
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                logits_processors=configured_processors,
                runner_type="generate",
            ),
            cache_config=SimpleNamespace(),
            scheduler_config=SimpleNamespace(async_scheduling=False),
            speculative_config=None,
        )

        with pytest.raises(NotImplementedError, match="custom logits processors"):
            mr.MetalModelRunner(vllm_config)

    @pytest.mark.parametrize(
        "logprobs_mode",
        ["raw_logprobs", "raw_logits", "processed_logprobs", "processed_logits"],
    )
    def test_init_passes_logprobs_mode_to_sampler(
        self, monkeypatch: pytest.MonkeyPatch, runner_config, logprobs_mode: str
    ) -> None:
        # --logprobs-mode must reach the sample-logprobs path, not only prompt logprobs.
        monkeypatch.setattr(mr, "entry_points", lambda **_: (), raising=False)
        runner_config.model_config.logprobs_mode = logprobs_mode
        runner = mr.MetalModelRunner(runner_config)

        assert runner._sampler.logprobs_mode == logprobs_mode

    def test_init_reads_masked_token_ids(self, monkeypatch, runner_config) -> None:
        monkeypatch.setattr(mr, "entry_points", lambda **_: (), raising=False)
        runner_config.model_config.masked_token_ids = [3]
        runner = mr.MetalModelRunner(runner_config)

        assert runner._masked_token_ids.tolist() == [3]

    @pytest.mark.parametrize("enabled", [False, True])
    def test_native_rng_retains_only_an_integer_counter(
        self, monkeypatch: pytest.MonkeyPatch, runner_config, enabled: bool
    ) -> None:
        monkeypatch.setattr(mr, "entry_points", lambda **_: ())
        monkeypatch.setenv("VLLM_METAL_NATIVE_SAMPLING", str(int(enabled)))
        monkeypatch.setattr(
            mx.random, "split", Mock(side_effect=AssertionError("No lazy key chain"))
        )
        runner = mr.MetalModelRunner(runner_config)
        initial_state = vars(runner).copy()
        assert not hasattr(runner, "_native_sample_key")
        assert runner._native_sampling_enabled is enabled
        assert type(runner._native_sampling_step) is int
        assert runner._native_sampling_step == 0
        assert not any(isinstance(value, mx.array) for value in initial_state.values())

        if enabled:
            # Leave keys unevaluated while advancing: only the integer may change.
            keys = [runner._next_native_sample_key() for _ in range(4)]
            assert vars(runner) == {**initial_state, "_native_sampling_step": 4}
            mx.eval(*keys)
            assert len({tuple(key.tolist()) for key in keys}) == 4
        else:
            with pytest.raises(RuntimeError, match="native sampling is disabled"):
                runner._next_native_sample_key()
            assert vars(runner) == initial_state

    def test_warm_up_propagates_dummy_forward_failure(self) -> None:
        runner = self._make_runner()
        runner._dummy_forward_outputs = Mock(
            side_effect=RuntimeError("dummy forward failed")
        )

        with pytest.raises(RuntimeError, match="dummy forward failed"):
            runner.warm_up()

    def _warm_up(
        self,
        monkeypatch: pytest.MonkeyPatch,
        adapter,
        kv_dtype: mx.Dtype = mx.bfloat16,
    ) -> list[str]:
        """Warm up a stub runner; returns the runner's info log lines."""
        runner = self._make_runner()
        runner._dummy_forward_outputs = Mock(return_value=[])
        runner._paged_attention_runtime = Mock()
        runner._multimodal_adapter = adapter
        runner.kv_cache_dtype = kv_dtype
        info = Mock()
        monkeypatch.setattr(mr.logger, "info", info)
        runner.warm_up()
        runner._paged_attention_runtime.warm_up.assert_called_once_with()
        return [call.args[0] % call.args[1:] for call in info.call_args_list]

    def test_warm_up_rejects_a_bad_mm_prefix_path_for_image_blocks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_MM_PREFIX_PATH", "kernle")
        adapter = SimpleNamespace(bidirectional_layer_kinds=frozenset({"sliding"}))

        with pytest.raises(ValueError, match="VLLM_METAL_MM_PREFIX_PATH"):
            self._warm_up(monkeypatch, adapter)

    @pytest.mark.parametrize(
        "adapter",
        [None, SimpleNamespace(bidirectional_layer_kinds=frozenset())],
        ids=["text-only", "causal-image-tokens"],
    )
    def test_warm_up_leaves_the_mm_prefix_path_alone_without_image_blocks(
        self, monkeypatch: pytest.MonkeyPatch, adapter
    ) -> None:
        monkeypatch.setenv("VLLM_METAL_MM_PREFIX_PATH", "kernle")

        lines = self._warm_up(monkeypatch, adapter)

        assert not any("image blocks attend" in line for line in lines)

    @pytest.mark.parametrize(
        ("path", "kv_dtype", "expected"),
        [
            (
                None,
                mx.bfloat16,
                "tiled prefill kernel (VLLM_METAL_MM_PREFIX_PATH=kernel, "
                "bfloat16 KV cache)",
            ),
            (
                "recompute",
                mx.bfloat16,
                "MLX recompute (VLLM_METAL_MM_PREFIX_PATH=recompute, "
                "bfloat16 KV cache)",
            ),
            (
                None,
                mx.float32,
                "MLX recompute (VLLM_METAL_MM_PREFIX_PATH=kernel, float32 KV cache)",
            ),
        ],
        ids=["kernel", "recompute-chosen", "float32-cache"],
    )
    def test_warm_up_logs_the_path_image_blocks_take(
        self, monkeypatch: pytest.MonkeyPatch, path, kv_dtype, expected
    ) -> None:
        if path is None:
            monkeypatch.delenv("VLLM_METAL_MM_PREFIX_PATH", raising=False)
        else:
            monkeypatch.setenv("VLLM_METAL_MM_PREFIX_PATH", path)
        adapter = SimpleNamespace(bidirectional_layer_kinds=frozenset({"sliding"}))

        lines = self._warm_up(monkeypatch, adapter, kv_dtype)

        assert f"Metal: image blocks attend through the {expected}" in lines


class TestV1MetalModelRunnerSampleTokens:
    """Tests for `MetalModelRunner.sample_tokens`.

    vLLM v1 may call `sample_tokens()` even if `execute_model()` failed before
    producing output. In that case, `sample_tokens()` must return `None` so vLLM
    can surface the original `execute_model()` exception (instead of raising a
    misleading error from `sample_tokens()` itself).
    """

    def _make_runner(self) -> mr.MetalModelRunner:
        return make_stub_runner()

    def test_take_draft_token_ids_returns_and_clears_state(self) -> None:
        runner = self._make_runner()
        draft_token_ids = DraftTokenIds(["req-0"], [[123]])
        runner._draft_token_ids = draft_token_ids

        out = runner.take_draft_token_ids()

        assert out is draft_token_ids
        assert runner._draft_token_ids is None

    def test_take_pending_draft_notifies_proposer_at_handoff(self) -> None:
        runner = self._make_runner()
        record_writes = Mock()
        runner._draft_token_ids = PendingDraftTokens(
            ["req"], mx.array([[1, 2]]), on_ready=record_writes
        )
        record_writes.assert_not_called()

        assert runner.take_draft_token_ids() == DraftTokenIds(["req"], [[1, 2]])
        record_writes.assert_called_once_with([[1, 2]])

    def test_take_pending_draft_preserves_row_budgets_and_edits(self) -> None:
        runner = self._make_runner()
        tokens = mx.array([[1, 2], [3, 4]])
        pending = PendingDraftTokens(["short", "long"], tokens, limits=[1, 2])
        runner._draft_token_ids = pending
        # A rejection probe can replace a proposal before the scheduler takes it.
        pending.draft_token_ids[0][0] = 5

        assert runner.take_draft_token_ids() == DraftTokenIds(
            ["short", "long"], [[5], [3, 4]]
        )
        assert runner.take_draft_token_ids() is None

    def test_returns_none_when_no_pending_output(self) -> None:
        runner = self._make_runner()
        out = runner.sample_tokens(grammar_output=None)

        assert out is None


class TestPagedBlockIds:
    def test_copies_only_runtime_scheduler_groups(self) -> None:
        runner = make_stub_runner(block_size=4)

        block_ids = runner._copy_paged_block_ids(([1, 2], [9]))

        assert block_ids == [[1, 2]]

    def test_rejects_missing_runtime_scheduler_group(self) -> None:
        runner = make_stub_runner(block_size=4)
        runner._paged_scheduler_group_indices = (1,)

        with pytest.raises(ValueError, match="required cache groups"):
            runner._copy_paged_block_ids(([1, 2],))


class TestV1MetalModelRunnerSpecDecodeVerification:
    def _make_runner(self) -> mr.MetalModelRunner:
        return make_stub_runner(
            model_args={"vocab_size": 16},
            block_size=4,
        )

    def _make_state(
        self,
        token_ids: list[int],
        *,
        temperature: float = 0.0,
    ) -> mr.RequestState:
        return mr.RequestState(
            token_ids=token_ids,
            prompt_len=1,
            sampling_params=SamplingParams(temperature=temperature),
            generator=None,
            generated_tokens=len(token_ids) - 1,
        )

    def _make_logits(self, token_ids: list[int]) -> mx.array:
        rows = []
        for token_id in token_ids:
            row = [0.0] * 16
            row[token_id] = 10.0
            rows.append(row)
        return mx.array([rows])

    def _make_scheduler_output(
        self,
        num_scheduled_tokens: dict[str, int],
        scheduled_spec_decode_tokens: dict[str, list[int]],
        num_spec_tokens_to_schedule: int = 1,
    ) -> SchedulerOutput:
        return SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
        )

    def _make_gemma4_mtp_config(self) -> SimpleNamespace:
        return SimpleNamespace(
            parallel_config=SimpleNamespace(distributed_executor_backend=None),
            speculative_config=SimpleNamespace(
                method="mtp",
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(
                        model_type="gemma4_assistant",
                        architectures=["Gemma4AssistantForCausalLM"],
                    )
                ),
            ),
        )

    def _make_grammar_output(
        self,
        req_ids: list[str],
        allowed_token_id: int,
    ) -> SimpleNamespace:
        return self._make_grammar_rows(
            req_ids,
            [allowed_token_id for _ in req_ids],
        )

    def _make_grammar_rows(
        self,
        req_ids: list[str],
        allowed_token_ids: list[int],
    ) -> SimpleNamespace:
        bitmask = np.zeros((len(allowed_token_ids), 1), dtype=np.int32)
        for row, allowed_token_id in enumerate(allowed_token_ids):
            bitmask[row, 0] = 1 << allowed_token_id
        return SimpleNamespace(
            structured_output_request_ids=req_ids,
            grammar_bitmask=bitmask,
        )

    def _install_paged_state(
        self,
        runner: mr.MetalModelRunner,
        decode_reqs: list[tuple[str, mr.RequestState]],
        decode_segments: tuple[mr.PagedDecodeSegment, ...],
        logits: mx.array,
        scheduler_output: SimpleNamespace,
        target_hidden_states: mx.array | None = None,
    ) -> None:
        batch = mr._ExecutionBatch()
        batch.paged_decode_reqs = decode_reqs
        runner._execute_model_state = mr._PagedForwardState(
            batch=batch,
            prefill_reqs=[],
            decode_reqs=decode_reqs,
            scheduler_output=scheduler_output,
            logits=logits,
            target_hidden_states=target_hidden_states,
            cu_seqlens=[
                0,
                *[s.start_row + s.num_query_tokens for s in decode_segments],
            ],
            # Decode-only batches need every row, so the logits layout matches
            # the packed one whether or not selection is available.
            logits_cu_seqlens=[
                0,
                *[s.start_row + s.num_query_tokens for s in decode_segments],
            ],
            decode_segments=decode_segments,
            num_decode_tokens=sum(s.num_query_tokens for s in decode_segments),
            mm_prefill_deltas={},
        )

    def test_start_paged_forward_includes_scheduled_drafts(self, monkeypatch) -> None:
        # The captured kwarg pins the merge_verify_windows -> prepare_grouped chain.
        runner = self._make_runner()
        runner.vllm_config = self._make_gemma4_mtp_config()
        runner._drafter = Gemma4MTPProposer(runner)
        runner.num_layers = 0
        runner._paged_request_seq_lens["r0"] = 1

        captured: dict[str, object] = {}

        def capture_prepare_grouped(
            decode_info, prefill_info, block_sizes, *, merge_verify_windows, **_kwargs
        ):
            captured["decode_info"] = decode_info
            captured["prefill_info"] = prefill_info
            captured["block_size"] = block_sizes[0]
            captured["merge_verify_windows"] = merge_verify_windows

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache
            captured["logits_indices"] = (
                None if logits_indices is None else logits_indices.tolist()
            )
            captured["input_ids"] = input_ids.tolist()
            captured["collect_hidden_states"] = collect_hidden_states
            return mr.TargetModelForwardOutput(
                logits=mx.zeros((1, 3, 16)),
                hidden_states=mx.ones((3, 4)),
            )

        monkeypatch.setattr(mr, "prepare_grouped", capture_prepare_grouped)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        req_state = self._make_state([1, 6])
        req_state.block_ids = [[0, 1]]
        scheduler_output = self._make_scheduler_output(
            {"r0": 3},
            {"r0": [7, 8]},
        )

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", req_state)],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[6, 7, 8]]
        assert captured["collect_hidden_states"] is True
        assert captured["decode_info"] == [([[0, 1]], 1, 3)]
        assert captured["prefill_info"] == []
        assert captured["block_size"] == 4
        assert captured["merge_verify_windows"] is True
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.target_hidden_states is not None
        assert runner._execute_model_state.cu_seqlens == [0, 3]

    def test_start_paged_forward_drops_scheduler_padded_drafts(
        self, monkeypatch
    ) -> None:
        """vLLM 0.25 pads a newly admitted decode request with placeholder drafts.

        The runner must hand ``build_decode_segments`` the filtered map, so the
        request gets a single query row instead of splicing ``-1`` into the
        embedding lookup.
        """
        runner = self._make_runner()
        runner.vllm_config = self._make_gemma4_mtp_config()
        runner._drafter = Gemma4MTPProposer(runner)
        runner.num_layers = 0
        runner._paged_request_seq_lens["r0"] = 1

        captured: dict[str, object] = {}

        def capture_prepare_grouped(
            decode_info, prefill_info, block_sizes, *, merge_verify_windows, **_kwargs
        ):
            del prefill_info, block_sizes, merge_verify_windows
            captured["decode_info"] = decode_info

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache, collect_hidden_states, logits_indices
            captured["input_ids"] = input_ids.tolist()
            return mr.TargetModelForwardOutput(
                logits=mx.zeros((1, 1, 16)),
                hidden_states=mx.ones((1, 4)),
            )

        monkeypatch.setattr(mr, "prepare_grouped", capture_prepare_grouped)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        req_state = self._make_state([1, 6])
        req_state.block_ids = [[0, 1]]
        scheduler_output = self._make_scheduler_output(
            {"r0": 3},
            {"r0": [-1, -1]},
        )

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", req_state)],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[6]]
        assert captured["decode_info"] == [([[0, 1]], 1, 1)]
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.cu_seqlens == [0, 1]

    def test_start_paged_forward_skips_hidden_states_without_drafts(
        self, monkeypatch
    ) -> None:
        runner = self._make_runner()
        runner.num_layers = 0
        runner._paged_request_seq_lens["r0"] = 1

        captured: dict[str, object] = {}

        def capture_prepare_grouped(
            decode_info, prefill_info, block_sizes, *, merge_verify_windows, **_kwargs
        ):
            del merge_verify_windows
            captured["decode_info"] = decode_info
            captured["prefill_info"] = prefill_info
            captured["block_size"] = block_sizes[0]

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache
            captured["logits_indices"] = (
                None if logits_indices is None else logits_indices.tolist()
            )
            captured["input_ids"] = input_ids.tolist()
            captured["collect_hidden_states"] = collect_hidden_states
            return mr.TargetModelForwardOutput(logits=mx.zeros((1, 1, 16)))

        monkeypatch.setattr(mr, "prepare_grouped", capture_prepare_grouped)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        req_state = self._make_state([1, 6])
        req_state.block_ids = [[0, 1]]
        scheduler_output = self._make_scheduler_output({"r0": 1}, {})

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", req_state)],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[6]]
        assert captured["collect_hidden_states"] is False
        assert captured["decode_info"] == [([[0, 1]], 1, 1)]
        assert captured["prefill_info"] == []
        assert captured["block_size"] == 4
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.target_hidden_states is None
        assert runner._execute_model_state.cu_seqlens == [0, 1]

    def test_start_paged_forward_applies_cow_before_step_context(
        self, monkeypatch
    ) -> None:
        runtime = Mock()
        runtime.needs_step_context.return_value = True
        runner = self._make_runner()
        runner._paged_attention_runtime = runtime
        runner.num_layers = 0
        runner._paged_group_block_sizes = (4,)
        runner._paged_request_seq_lens["r0"] = 1
        monkeypatch.setattr(
            runner,
            "_target_forward",
            lambda *args, **kwargs: mr.TargetModelForwardOutput(
                logits=mx.zeros((1, 1, 16))
            ),
        )

        req_state = self._make_state([1, 6])
        req_state.block_ids = [[0, 1]]
        scheduler_output = self._make_scheduler_output({"r0": 1}, {})
        scheduler_output.kv_cache_block_copies = [(2, 6)]

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", req_state)],
            scheduler_output=scheduler_output,
        )

        runtime.copy_blocks.assert_called_once_with([(2, 6)])
        method_order = [call[0] for call in runtime.mock_calls]
        assert method_order.index("copy_blocks") < method_order.index(
            "populate_step_context"
        )

    def test_start_paged_forward_clears_context_on_gdn_slot_error(self) -> None:
        state_cache = make_state_cache(
            num_layers=1,
            max_seqs=1,
            conv_kernel_dim=2,
            conv_dim=4,
            num_v_heads=1,
            value_head_dim=4,
            key_head_dim=32,
            dtype=mx.float32,
        )
        backend = HybridRuntimeStub(state_cache)
        runner = make_stub_runner(
            tokenizer=object(),
            is_hybrid=True,
            _paged_attention_runtime=backend,
        )
        runner.num_layers = 0
        runner._paged_group_block_sizes = (4,)
        runner._paged_scheduler_group_indices = (0,)
        scheduler_output = self._make_scheduler_output({"p0": 1, "p1": 1}, {})
        prefill_reqs = [
            mr.PrefillRequest(
                req_id="p0",
                token_ids=[5],
                sampling_params=SamplingParams(),
                block_ids=[[0]],
                generator=None,
                prompt_len=1,
                start_pos=0,
                full_prompt_token_ids=None,
            ),
            mr.PrefillRequest(
                req_id="p1",
                token_ids=[6],
                sampling_params=SamplingParams(),
                block_ids=[[1]],
                generator=None,
                prompt_len=1,
                start_pos=0,
                full_prompt_token_ids=None,
            ),
        ]

        mr.clear_context()
        with pytest.raises(RuntimeError, match="more slots than max_num_seqs"):
            runner._start_paged_forward(
                mr._ExecutionBatch(),
                prefill_reqs=prefill_reqs,
                decode_reqs=[],
                scheduler_output=scheduler_output,
            )

        assert mr.get_context() is None
        assert backend.state_manager.request_slots == {}

    def test_start_paged_forward_collects_hidden_states_for_gemma4_mtp(
        self, monkeypatch
    ) -> None:
        runner = self._make_runner()
        runner.vllm_config = self._make_gemma4_mtp_config()
        runner._drafter = Gemma4MTPProposer(runner)
        runner.num_layers = 0
        runner._paged_request_seq_lens["r0"] = 1

        captured: dict[str, object] = {}

        def capture_prepare_grouped(
            decode_info, prefill_info, block_sizes, *, merge_verify_windows, **_kwargs
        ):
            del merge_verify_windows
            captured["decode_info"] = decode_info
            captured["prefill_info"] = prefill_info
            captured["block_size"] = block_sizes[0]

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache
            captured["logits_indices"] = (
                None if logits_indices is None else logits_indices.tolist()
            )
            captured["input_ids"] = input_ids.tolist()
            captured["collect_hidden_states"] = collect_hidden_states
            return mr.TargetModelForwardOutput(
                logits=mx.zeros((1, 1, 16)),
                hidden_states=mx.ones((1, 4)),
            )

        monkeypatch.setattr(mr, "prepare_grouped", capture_prepare_grouped)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        req_state = self._make_state([1, 6])
        req_state.block_ids = [[0, 1]]
        scheduler_output = self._make_scheduler_output({"r0": 1}, {})

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", req_state)],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[6]]
        assert captured["collect_hidden_states"] is True
        assert captured["decode_info"] == [([[0, 1]], 1, 1)]
        assert captured["prefill_info"] == []
        assert captured["block_size"] == 4
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.target_hidden_states is not None
        assert runner._execute_model_state.cu_seqlens == [0, 1]

    def test_start_paged_forward_collects_hidden_states_for_gemma4_mtp_prefill(
        self, monkeypatch
    ) -> None:
        runner = self._make_runner()
        runner.vllm_config = self._make_gemma4_mtp_config()
        runner._drafter = Gemma4MTPProposer(runner)
        runner.num_layers = 0

        captured: dict[str, object] = {}

        def capture_prepare_grouped(
            decode_info, prefill_info, block_sizes, *, merge_verify_windows, **_kwargs
        ):
            del merge_verify_windows
            captured["decode_info"] = decode_info
            captured["prefill_info"] = prefill_info
            captured["block_size"] = block_sizes[0]

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache
            captured["logits_indices"] = (
                None if logits_indices is None else logits_indices.tolist()
            )
            captured["input_ids"] = input_ids.tolist()
            captured["collect_hidden_states"] = collect_hidden_states
            return mr.TargetModelForwardOutput(
                logits=mx.zeros((1, 2, 16)),
                hidden_states=mx.ones((2, 4)),
            )

        monkeypatch.setattr(mr, "prepare_grouped", capture_prepare_grouped)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        scheduler_output = self._make_scheduler_output({"r0": 2}, {})

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[
                mr.PrefillRequest(
                    req_id="r0",
                    token_ids=[5, 6],
                    sampling_params=SamplingParams(),
                    block_ids=[[0]],
                    generator=None,
                    prompt_len=2,
                    start_pos=0,
                    full_prompt_token_ids=None,
                )
            ],
            decode_reqs=[],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[5, 6]]
        assert captured["collect_hidden_states"] is True
        assert captured["decode_info"] == []
        assert captured["prefill_info"] == [([[0]], 2, 0)]
        assert captured["block_size"] == 4
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.target_hidden_states is not None
        assert runner._execute_model_state.cu_seqlens == [0, 2]

    def test_start_paged_forward_skips_hidden_states_for_intermediate_prefill(
        self, monkeypatch
    ) -> None:
        runner = self._make_runner()
        runner.vllm_config = self._make_gemma4_mtp_config()
        runner._drafter = Gemma4MTPProposer(runner)
        runner.num_layers = 0

        captured: dict[str, object] = {}

        def capture_prepare_grouped(
            decode_info, prefill_info, block_sizes, *, merge_verify_windows, **_kwargs
        ):
            del merge_verify_windows
            captured["decode_info"] = decode_info
            captured["prefill_info"] = prefill_info
            captured["block_size"] = block_sizes[0]

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache
            captured["logits_indices"] = (
                None if logits_indices is None else logits_indices.tolist()
            )
            captured["input_ids"] = input_ids.tolist()
            captured["collect_hidden_states"] = collect_hidden_states
            return mr.TargetModelForwardOutput(logits=mx.zeros((1, 2, 16)))

        monkeypatch.setattr(mr, "prepare_grouped", capture_prepare_grouped)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        scheduler_output = self._make_scheduler_output({"r0": 2}, {})

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[
                mr.PrefillRequest(
                    req_id="r0",
                    token_ids=[5, 6],
                    sampling_params=SamplingParams(),
                    block_ids=[[0]],
                    generator=None,
                    prompt_len=None,
                    start_pos=0,
                    full_prompt_token_ids=None,
                )
            ],
            decode_reqs=[],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[5, 6]]
        assert captured["collect_hidden_states"] is False
        assert captured["decode_info"] == []
        assert captured["prefill_info"] == [([[0]], 2, 0)]
        assert captured["block_size"] == 4
        assert runner._execute_model_state is not None
        assert runner._execute_model_state.target_hidden_states is None
        assert runner._execute_model_state.cu_seqlens == [0, 2]

    def test_accepts_all_drafts_and_emits_bonus_token(self) -> None:
        runner = self._make_runner()
        req_state = self._make_state([1, 6])
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7, 8),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(7, 8),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 3},
            {"r0": [7, 8]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([7, 8, 9]),
            scheduler_output,
        )

        output = runner.sample_tokens(grammar_output=None)

        assert output is not None
        assert output.sampled_token_ids == [[7, 8, 9]]
        assert req_state.token_ids == [1, 6, 7, 8, 9]
        assert req_state.generated_tokens == 4
        assert runner._paged_request_seq_lens["r0"] == 4

    def test_sample_paged_batch_stashes_gemma4_decode_drafts(self) -> None:
        captured: dict[str, object] = {}

        class Assistant:
            forward_ready = True

            def propose_draft_token_ids(
                self,
                *,
                seeds,
                target_hidden_states,
                embed_target_tokens,
                num_speculative_tokens,
            ):
                captured["seeds"] = seeds
                captured["hidden_states"] = target_hidden_states.tolist()
                captured["num_speculative_tokens"] = num_speculative_tokens
                input_ids = mx.array(
                    [[seed.token_id for seed in seeds]], dtype=mx.int32
                )
                captured["embeddings"] = embed_target_tokens(input_ids).tolist()
                return mx.array([[42, 43, 44]])

        class Adapter:
            def target_input_embeddings(self, model, input_ids):
                del model
                captured["input_ids"] = input_ids.tolist()
                return mx.ones((*input_ids.shape, 4))

        runner = self._make_runner()
        runner._gemma4_mtp_assistant = Assistant()
        runner._model_adapter = Adapter()
        runner._drafter = Gemma4MTPProposer(runner)
        req_state = self._make_state([1, 6])
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(7,),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 2},
            {"r0": [7]},
            num_spec_tokens_to_schedule=3,
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([7, 9]),
            scheduler_output,
            target_hidden_states=mx.array([[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),
        )

        output = runner.sample_tokens(grammar_output=None)
        assert isinstance(runner._draft_token_ids, PendingDraftTokens)
        draft_token_ids = runner.take_draft_token_ids()

        assert output is not None
        assert output.sampled_token_ids == [[7, 9]]
        assert captured["input_ids"] == [[9]]
        assert captured["hidden_states"] == [
            [1.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
        ]
        assert captured["embeddings"] == [[[1.0, 1.0, 1.0, 1.0]]]
        seeds = captured["seeds"]
        assert len(seeds) == 1
        assert seeds[0] == Gemma4MTPDraftSeed(
            req_id="r0",
            token_id=9,
            target_hidden_row=1,
            target_position=2,
            block_ids=((0,),),
        )
        assert captured["num_speculative_tokens"] == 3
        assert draft_token_ids == DraftTokenIds(["r0"], [[42, 43, 44]])

    def test_gemma4_mtp_honors_scheduler_selected_zero_drafts(self) -> None:
        class Assistant:
            forward_ready = True

            def propose_draft_token_ids(
                self,
                *,
                seeds,
                target_hidden_states,
                embed_target_tokens,
                num_speculative_tokens,
            ):
                del seeds, target_hidden_states
                del embed_target_tokens, num_speculative_tokens
                raise AssertionError("assistant should not draft when K=0")

        class Adapter:
            def target_input_embeddings(self, model, input_ids):
                del model, input_ids
                raise AssertionError("draft embeddings should not be requested")

        runner = self._make_runner()
        runner._gemma4_mtp_assistant = Assistant()
        runner._model_adapter = Adapter()
        runner._drafter = Gemma4MTPProposer(runner)
        req_state = self._make_state([1, 6])
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 1},
            {},
            num_spec_tokens_to_schedule=0,
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([9]),
            scheduler_output,
            target_hidden_states=mx.array([[1.0, 0.0, 0.0, 0.0]]),
        )

        output = runner.sample_tokens(grammar_output=None)

        assert output is not None
        assert output.sampled_token_ids == [[9]]
        assert req_state.token_ids == [1, 6, 9]
        assert runner.take_draft_token_ids() is None

    def test_sample_paged_batch_stashes_gemma4_prefill_drafts(self) -> None:
        captured: dict[str, object] = {}

        class Assistant:
            forward_ready = True

            def propose_draft_token_ids(
                self,
                *,
                seeds,
                target_hidden_states,
                embed_target_tokens,
                num_speculative_tokens,
            ):
                del target_hidden_states, num_speculative_tokens
                embed_target_tokens(
                    mx.array([[seed.token_id for seed in seeds]], dtype=mx.int32)
                )
                captured["seeds"] = seeds
                return mx.array([[43]])

        class Adapter:
            def target_input_embeddings(self, model, input_ids):
                del model
                captured["input_ids"] = input_ids.tolist()
                return mx.ones((*input_ids.shape, 4))

        runner = self._make_runner()
        runner._gemma4_mtp_assistant = Assistant()
        runner._model_adapter = Adapter()
        runner._drafter = Gemma4MTPProposer(runner)
        prefill = mr.PrefillRequest(
            req_id="p0",
            token_ids=[5, 6],
            sampling_params=SamplingParams(temperature=0.0),
            block_ids=[[0]],
            generator=None,
            prompt_len=2,
            start_pos=0,
            full_prompt_token_ids=None,
        )
        batch = mr._ExecutionBatch()
        output_idx = batch.add_output("p0", [])
        batch.paged_prefill_entries = [
            mr._PendingPrefillEntry(output_idx, prefill, "final")
        ]
        admit_prefill_request(runner, prefill)
        runner._execute_model_state = mr._PagedForwardState(
            batch=batch,
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=self._make_scheduler_output({"p0": 2}, {}),
            logits=self._make_logits([0, 7]),
            target_hidden_states=mx.array([[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),
            cu_seqlens=[0, 2],
            logits_cu_seqlens=[0, 2],
            decode_segments=(),
            num_decode_tokens=0,
            mm_prefill_deltas={},
        )

        output = runner.sample_tokens(grammar_output=None)
        draft_token_ids = runner.take_draft_token_ids()

        assert output is not None
        assert output.sampled_token_ids == [[7]]
        assert captured["input_ids"] == [[7]]
        seeds = captured["seeds"]
        assert len(seeds) == 1
        assert seeds[0] == Gemma4MTPDraftSeed(
            req_id="p0",
            token_id=7,
            target_hidden_row=1,
            target_position=1,
            block_ids=((0,),),
        )
        assert draft_token_ids == DraftTokenIds(["p0"], [[43]])

    @pytest.mark.parametrize("masked", [False, True])
    def test_rejects_first_mismatched_draft_and_stops_before_bonus(
        self, masked: bool
    ) -> None:
        runner = self._make_runner()
        req_state = self._make_state([1, 6])
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7, 8),
            start_row=0,
            num_query_tokens=3,
            draft_token_ids=(7, 8),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 3},
            {"r0": [7, 8]},
        )
        logits = self._make_logits([7, 5, 9])
        if masked:
            # The target agrees with draft 8 until the mask bans it.
            logits[0, 1, 8] = 20.0
            runner._masked_token_ids = mx.array([8])
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            logits,
            scheduler_output,
        )

        output = runner.sample_tokens(grammar_output=None)

        assert output is not None
        assert output.sampled_token_ids == [[7, 5]]
        assert req_state.token_ids == [1, 6, 7, 5]
        assert req_state.generated_tokens == 3
        assert runner._paged_request_seq_lens["r0"] == 3

    def test_mixed_batch_keeps_plain_decode_request(self) -> None:
        runner = self._make_runner()
        draft_state = self._make_state([1, 6])
        plain_state = self._make_state([2, 3])
        decode_reqs = [("draft", draft_state), ("plain", plain_state)]
        segments = (
            mr.PagedDecodeSegment(
                req_id="draft",
                input_token_ids=(6, 7),
                start_row=0,
                num_query_tokens=2,
                draft_token_ids=(7,),
                cache_start_pos=1,
                block_ids=((0,),),
            ),
            mr.PagedDecodeSegment(
                req_id="plain",
                input_token_ids=(3,),
                start_row=2,
                num_query_tokens=1,
                draft_token_ids=(),
                cache_start_pos=1,
                block_ids=((1,),),
            ),
        )
        scheduler_output = self._make_scheduler_output(
            {"draft": 2, "plain": 1},
            {"draft": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            segments,
            self._make_logits([7, 9, 4]),
            scheduler_output,
        )

        output = runner.sample_tokens(grammar_output=None)

        assert output is not None
        assert output.req_ids == ["draft", "plain"]
        assert output.sampled_token_ids == [[7, 9], [4]]
        assert draft_state.token_ids == [1, 6, 7, 9]
        assert plain_state.token_ids == [2, 3, 4]

    @pytest.mark.parametrize("native_sampling", [False, True])
    def test_mixed_batch_routes_plain_request_through_sampler(
        self, monkeypatch, native_sampling: bool
    ) -> None:
        runner = self._make_runner()
        runner._native_sampling_enabled = native_sampling
        runner.vllm_config.speculative_config = SimpleNamespace(method="ngram")
        runner._drafter = Mock()
        runner._drafter.propose.return_value = None
        runner._sampler = Mock(spec=Sampler)
        runner._sampler.forward.side_effect = Sampler().forward
        draft_state = self._make_state([1, 6])
        plain_state = self._make_state([2, 3], temperature=0.7)
        plain_state.sampling_params.top_k = 1
        decode_reqs = [("draft", draft_state), ("plain", plain_state)]
        segments = (
            mr.PagedDecodeSegment(
                req_id="draft",
                input_token_ids=(6, 7),
                start_row=0,
                num_query_tokens=2,
                draft_token_ids=(7,),
                cache_start_pos=1,
                block_ids=((0,),),
            ),
            mr.PagedDecodeSegment(
                req_id="plain",
                input_token_ids=(3,),
                start_row=2,
                num_query_tokens=1,
                draft_token_ids=(),
                cache_start_pos=1,
                block_ids=((1,),),
            ),
        )
        scheduler_output = self._make_scheduler_output(
            {"draft": 2, "plain": 1},
            {"draft": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            segments,
            self._make_logits([7, 9, 4]),
            scheduler_output,
        )
        sample_from_logits = mr.sample_from_logits

        def sample_plain(logits, batch, sampler, *, next_native_rng_key=None):
            assert logits.tolist() == [[0.0] * 4 + [10.0] + [0.0] * 11]
            assert batch.sampling_params_list == [plain_state.sampling_params]
            return sample_from_logits(
                logits, batch, sampler, next_native_rng_key=next_native_rng_key
            )

        sample = Mock(side_effect=sample_plain)
        monkeypatch.setattr(mr, "sample_from_logits", sample)

        output = runner.sample_tokens(grammar_output=None)

        assert output is not None
        assert output.sampled_token_ids == [[7, 9], [4]]
        sample.assert_called_once()
        assert runner._sampler.forward.call_count == int(not native_sampling)
        assert runner._native_sampling_step == int(native_sampling)

    def test_prompt_logprobs_decode_stays_native(self, monkeypatch) -> None:
        monkeypatch.setenv("VLLM_METAL_DECODE_PIPELINE", "1")
        runner = self._make_runner()
        runner._native_sampling_enabled = True
        runner._paged_attention_runtime = object()
        state = self._make_state([1, 6])
        state.sampling_params = SamplingParams(temperature=0.7, prompt_logprobs=0)
        runner._request_states["r0"] = state
        scheduler_output = self._make_scheduler_output(
            {"r0": 1}, {}, num_spec_tokens_to_schedule=0
        )
        scheduler_output.scheduled_cached_reqs.req_ids = ["r0"]

        decision = runner._evaluate_pipeline_gate(scheduler_output)

        assert decision.eligible

    @pytest.mark.parametrize(
        "blocker",
        [
            "eligible",
            "eligible_mixed",
            "mixed_decode_fallback",
            "mixed_prefill_fallback",
            "speculative_mixed",
            "grammar_output",
            "structured_output",
        ],
    )
    def test_sync_native_sampling_respects_runner_exclusions(self, blocker) -> None:
        """Only native sub-batches consume a key, respecting runner exclusions."""
        runner = self._make_runner()
        runner._native_sampling_enabled = True
        expected_steps = 1
        runner._sampler = Mock(spec=Sampler)
        runner._sampler.forward.side_effect = Sampler().forward
        state = self._make_state([1, 6], temperature=0.7)
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 1}, {}, num_spec_tokens_to_schedule=0
        )
        scheduler_output.has_structured_output_requests = blocker == "structured_output"
        grammar_output = None
        if blocker == "speculative_mixed":
            runner.vllm_config.speculative_config = SimpleNamespace(method="ngram")
            runner._drafter = Mock()
            runner._drafter.propose.return_value = None
        elif blocker == "grammar_output":
            grammar_output = self._make_grammar_output(["r0"], 4)
        self._install_paged_state(
            runner,
            [("r0", state)],
            (segment,),
            self._make_logits([4]),
            scheduler_output,
        )
        mixed = blocker in (
            "eligible_mixed",
            "speculative_mixed",
            "mixed_decode_fallback",
            "mixed_prefill_fallback",
        )
        fully_native = blocker in ("eligible", "eligible_mixed", "speculative_mixed")
        if mixed:
            state.sampling_params.top_k = 1
            if blocker == "mixed_decode_fallback":
                state.sampling_params.presence_penalty = 0.5
            prefill = mr.PrefillRequest(
                req_id="p0",
                token_ids=[5],
                sampling_params=SamplingParams(
                    temperature=0.7,
                    top_k=1,
                    presence_penalty=(
                        0.5 if blocker == "mixed_prefill_fallback" else 0.0
                    ),
                ),
                block_ids=[[1]],
                generator=None,
                prompt_len=1,
                start_pos=0,
                full_prompt_token_ids=None,
            )
            scheduler_output.num_scheduled_tokens["p0"] = 1
            scheduler_output.total_num_scheduled_tokens += 1
            paged_state = runner._execute_model_state
            output_idx = paged_state.batch.add_output("p0", [])
            paged_state.batch.paged_prefill_entries = [
                mr._PendingPrefillEntry(output_idx, prefill, "final")
            ]
            admit_prefill_request(runner, prefill)
            runner._execute_model_state = paged_state._replace(
                prefill_reqs=[prefill],
                logits=self._make_logits([4, 7]),
                cu_seqlens=[0, 1, 2],
                logits_cu_seqlens=[0, 1, 2],
            )
            if fully_native:
                expected_steps = 2

        batch, _ = runner._sample_paged_batch(grammar_output)

        assert len(state.token_ids) == 3
        assert 0 <= state.token_ids[-1] < 16
        if fully_native:
            runner._sampler.forward.assert_not_called()
        else:
            runner._sampler.forward.assert_called_once()
        if blocker == "eligible" or mixed:
            assert runner._native_sampling_step == expected_steps
        else:
            assert runner._native_sampling_step == 0
        if mixed:
            output = batch.to_model_runner_output()
            assert output.req_ids == ["p0", "r0"]
            assert output.sampled_token_ids == [[7], [4]]
            assert state.token_ids == [1, 6, 4]
            assert runner._request_states["p0"].token_ids == [5, 7]
            if not fully_native:
                torch_logits = runner._sampler.forward.call_args.args[0]
                assert torch_logits.argmax(dim=-1).tolist() == [
                    4 if blocker == "mixed_decode_fallback" else 7
                ]

    def test_structured_output_plain_spec_decode_request_is_allowed(self) -> None:
        runner = self._make_runner()
        structured_state = self._make_state([1, 6])
        draft_state = self._make_state([2, 3])
        decode_reqs = [("structured", structured_state), ("draft", draft_state)]
        segments = (
            mr.PagedDecodeSegment(
                req_id="structured",
                input_token_ids=(6,),
                start_row=0,
                num_query_tokens=1,
                draft_token_ids=(),
                cache_start_pos=1,
                block_ids=((0,),),
            ),
            mr.PagedDecodeSegment(
                req_id="draft",
                input_token_ids=(3, 7),
                start_row=1,
                num_query_tokens=2,
                draft_token_ids=(7,),
                cache_start_pos=1,
                block_ids=((1,),),
            ),
        )
        scheduler_output = self._make_scheduler_output(
            {"structured": 1, "draft": 2},
            {"draft": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            segments,
            self._make_logits([0, 7, 9]),
            scheduler_output,
        )

        output = runner.sample_tokens(
            grammar_output=self._make_grammar_output(["structured"], 5),
        )

        assert output is not None
        assert output.req_ids == ["structured", "draft"]
        assert output.sampled_token_ids == [[5], [7, 9]]
        assert structured_state.token_ids == [1, 6, 5]
        assert draft_state.token_ids == [2, 3, 7, 9]

    def test_structured_output_after_spec_decode_uses_segment_start_row(self) -> None:
        runner = self._make_runner()
        draft_state = self._make_state([1, 6])
        structured_state = self._make_state([2, 3])
        decode_reqs = [("draft", draft_state), ("structured", structured_state)]
        segments = (
            mr.PagedDecodeSegment(
                req_id="draft",
                input_token_ids=(6, 7),
                start_row=0,
                num_query_tokens=2,
                draft_token_ids=(7,),
                cache_start_pos=1,
                block_ids=((0,),),
            ),
            mr.PagedDecodeSegment(
                req_id="structured",
                input_token_ids=(3,),
                start_row=2,
                num_query_tokens=1,
                draft_token_ids=(),
                cache_start_pos=1,
                block_ids=((1,),),
            ),
        )
        scheduler_output = self._make_scheduler_output(
            {"draft": 2, "structured": 1},
            {"draft": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            segments,
            self._make_logits([7, 9, 0]),
            scheduler_output,
        )

        output = runner.sample_tokens(
            grammar_output=self._make_grammar_output(["structured"], 5),
        )

        assert output is not None
        assert output.req_ids == ["draft", "structured"]
        assert output.sampled_token_ids == [[7, 9], [5]]
        assert draft_state.token_ids == [1, 6, 7, 9]
        assert structured_state.token_ids == [2, 3, 5]

    def test_structured_output_masks_same_request_spec_decode_rows(self) -> None:
        runner = self._make_runner()
        # One speculative token: each structured request owns two bitmask rows.
        runner._structured_output_applier = MetalStructuredOutputApplier(mask_stride=2)
        req_state = self._make_state([1, 6])
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(7,),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 2},
            {"r0": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([0, 0]),
            scheduler_output,
        )

        output = runner.sample_tokens(
            grammar_output=self._make_grammar_rows(["r0"], [7, 9]),
        )

        assert output is not None
        assert output.sampled_token_ids == [[7, 9]]
        assert req_state.token_ids == [1, 6, 7, 9]

    def test_rejects_non_greedy_spec_decode_verification(self) -> None:
        runner = self._make_runner()
        req_state = self._make_state([1, 6], temperature=0.7)
        decode_reqs = [("r0", req_state)]
        segment = mr.PagedDecodeSegment(
            req_id="r0",
            input_token_ids=(6, 7),
            start_row=0,
            num_query_tokens=2,
            draft_token_ids=(7,),
            cache_start_pos=1,
            block_ids=((0,),),
        )
        scheduler_output = self._make_scheduler_output(
            {"r0": 2},
            {"r0": [7]},
        )
        self._install_paged_state(
            runner,
            decode_reqs,
            (segment,),
            self._make_logits([7, 9]),
            scheduler_output,
        )

        with pytest.raises(NotImplementedError, match="greedy sampling"):
            runner.sample_tokens(grammar_output=None)

        assert req_state.token_ids == [1, 6]


class TestV1MetalModelRunnerExecuteModel:
    def _make_runner(self) -> mr.MetalModelRunner:
        return make_stub_runner()

    def _make_scheduler_output(
        self,
        cached_req_ids: list[str] | None = None,
        *,
        finished_req_ids: set[str] | None = None,
        scheduled_spec_decode_tokens: dict[str, list[int]] | None = None,
        scheduled_new_reqs: list[NewRequestData] | None = None,
    ) -> SchedulerOutput:
        req_ids = cached_req_ids or []
        return SchedulerOutput(
            scheduled_new_reqs=scheduled_new_reqs or [],
            scheduled_cached_reqs=CachedRequestData(
                req_ids=req_ids,
                new_token_ids=[],
                new_block_ids=[None] * len(req_ids),
                num_computed_tokens=[0] * len(req_ids),
                num_output_tokens=[0] * len(req_ids),
            ),
            num_scheduled_tokens=dict.fromkeys(req_ids, 1),
            total_num_scheduled_tokens=len(req_ids),
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens or {},
            scheduled_encoder_inputs={},
            finished_req_ids=finished_req_ids or set(),
            free_encoder_mm_hashes=[],
            preempted_req_ids=set(),
            has_structured_output_requests=False,
        )

    def _make_new_request(
        self,
        req_id: str = "new",
    ) -> NewRequestData:
        return NewRequestData(
            req_id=req_id,
            prompt_token_ids=[1],
            prefill_token_ids=[1],
            mm_features=[],
            sampling_params=SamplingParams(),
            pooling_params=None,
            block_ids=([0],),
            num_computed_tokens=0,
            lora_request=None,
        )

    def test_returns_empty_output_directly_for_empty_batch(self) -> None:
        runner = self._make_runner()

        out = runner.execute_model(self._make_scheduler_output())

        assert out is not None
        assert out.req_ids == []
        assert out.sampled_token_ids == []
        assert runner._execute_model_state is None

    def test_step_after_a_failed_sample_raises_the_sample_error(
        self, monkeypatch
    ) -> None:
        """Under async scheduling the engine dispatches the next
        ``execute_model`` before it reads the failed ``sample_tokens`` future.
        The failed step's requests never received their sampled tokens (a
        finished prefill still has ``generated_tokens == 0``), so running on
        that state builds an empty prefill segment and the engine dies with an
        unrelated attention error.  The next step must raise the sampling
        failure instead.
        """
        runner = self._make_runner()
        runner._execute_model_state = object()
        cause = RuntimeError("logprobs kernel failed to compile")

        def fail(grammar_output):
            raise cause

        monkeypatch.setattr(runner, "_sample_paged_batch", fail)
        with pytest.raises(RuntimeError, match="failed to compile"):
            runner.sample_tokens(None)
        # Diagnostic text only: the exception would keep the step's frames.
        assert (
            runner._sample_failure == "RuntimeError: logprobs kernel failed to compile"
        )

        monkeypatch.setattr(
            runner,
            "_start_paged_forward",
            lambda *args, **kwargs: pytest.fail("the next step must not run"),
        )
        with pytest.raises(
            RuntimeError,
            match=r"sample_tokens failed on the previous step "
            r"\(RuntimeError: logprobs kernel failed to compile\)",
        ):
            runner.execute_model(self._make_scheduler_output(["req-0"]))

    def test_paged_cached_request_without_state_raises(self) -> None:
        runner = self._make_runner()
        runner._paged_attention_runtime = SDPAPagedAttentionRuntime(
            block_size=4, dtype=mx.float32
        )

        with pytest.raises(RuntimeError, match="req-0"):
            runner.execute_model(self._make_scheduler_output(["req-0"]))

        assert runner._execute_model_state is None

    def test_missing_cached_request_fails_before_new_prefill(self, monkeypatch) -> None:
        runner = self._make_runner()
        monkeypatch.setattr(
            runner,
            "_start_paged_forward",
            lambda *args, **kwargs: pytest.fail("prefill should not run"),
        )
        new_req = self._make_new_request()

        with pytest.raises(RuntimeError, match="missing"):
            runner.execute_model(
                self._make_scheduler_output(
                    ["missing"],
                    scheduled_new_reqs=[new_req],
                )
            )

        assert "new" not in runner._request_states
        assert runner._execute_model_state is None

    def test_missing_cached_request_materializes_released_gdn_state(self) -> None:
        cache = make_state_cache(
            num_layers=1,
            max_seqs=2,
            conv_kernel_dim=2,
            conv_dim=4,
            num_v_heads=1,
            value_head_dim=4,
            key_head_dim=32,
            dtype=mx.float32,
        )
        runtime = HybridRuntimeStub(cache)
        runner = make_stub_runner(_paged_attention_runtime=runtime)
        runner._request_states["done"] = mr.RequestState(
            token_ids=[1],
            prompt_len=1,
            sampling_params=SamplingParams(),
            generator=None,
            generated_tokens=0,
        )
        slot = runtime.state_manager.assign_step_slots(["done"])[0]
        cache.set_pending_conv_state(0, [slot], mx.full((1, 1, 4), 7, dtype=mx.float32))
        cache.set_pending_recurrent_state(
            0,
            [slot],
            mx.full((1, 1, 4, 32), 9, dtype=mx.float32),
        )

        with pytest.raises(RuntimeError, match="missing"):
            runner.execute_model(
                self._make_scheduler_output(
                    ["missing"],
                    finished_req_ids={"done"},
                )
            )

        assert not cache.has_pending_conv_state(0)
        assert not cache.has_pending_recurrent_state(0)
        mx.eval(cache.conv_states[0], cache.recurrent_states[0])
        np.testing.assert_array_equal(np.array(cache.conv_states[0][slot]), 7)
        np.testing.assert_array_equal(np.array(cache.recurrent_states[0][slot]), 9)
        assert runtime.state_manager.needs_materialize is False

    def test_paged_spec_decode_failure_does_not_mutate_request_setup(self) -> None:
        runner = self._make_runner()
        runner._paged_attention_runtime = SDPAPagedAttentionRuntime(
            block_size=4, dtype=mx.float32
        )
        req_state = mr.RequestState(
            token_ids=[1, 6],
            prompt_len=1,
            sampling_params=SamplingParams(),
            generator=None,
            generated_tokens=1,
            block_ids=[[0]],
        )
        runner._request_states["r0"] = req_state
        scheduler_output = self._make_scheduler_output(
            ["r0"],
            scheduled_spec_decode_tokens={"r0": [-2]},
            scheduled_new_reqs=[self._make_new_request()],
        )
        scheduler_output.num_scheduled_tokens = {"r0": 2, "new": 1}
        scheduler_output.total_num_scheduled_tokens = 3
        scheduler_output.scheduled_cached_reqs.new_block_ids = [([99],)]

        with pytest.raises(NotImplementedError, match="invalid draft-token"):
            runner.execute_model(scheduler_output)

        assert req_state.block_ids == [[0]]
        assert "new" not in runner._request_states

    def test_gemma4_mtp_async_scheduling_fails_before_request_setup(self) -> None:
        runner = self._make_runner()
        runner.use_async_scheduling = True
        runner.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(distributed_executor_backend=None),
            speculative_config=SimpleNamespace(
                method="mtp",
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(
                        model_type="gemma4_assistant",
                        architectures=["Gemma4AssistantForCausalLM"],
                    )
                ),
            ),
        )
        scheduler_output = self._make_scheduler_output(
            scheduled_new_reqs=[self._make_new_request()]
        )

        with pytest.raises(NotImplementedError, match="no-async-scheduling"):
            runner.execute_model(scheduler_output)

        assert "new" not in runner._request_states


class TestV1MetalModelRunnerGDNSubmit:
    def make_gdn_cache(self) -> PagedStateCache:
        return make_state_cache(
            num_layers=1,
            max_seqs=2,
            conv_kernel_dim=2,
            conv_dim=4,
            num_v_heads=1,
            value_head_dim=4,
            key_head_dim=32,
            dtype=mx.float32,
        )

    def make_runtime_with_side_effects(self) -> ForwardOutputRuntimeStub:
        conv_states = [
            mx.array([1], dtype=mx.float32),
            mx.array([2], dtype=mx.float32),
        ]
        recurrent_states = [
            mx.array([3], dtype=mx.float32),
            mx.array([4], dtype=mx.float32),
        ]
        return ForwardOutputRuntimeStub([*conv_states, *recurrent_states])

    def test_prefill_hybrid_submits_pending_compact_gdn_states(
        self, monkeypatch
    ) -> None:
        submitted: list[tuple[object, ...]] = []
        cache = self.make_gdn_cache()
        pending_conv = mx.full((1, 1, 4), 7, dtype=mx.float32)
        pending_recurrent = mx.full((1, 1, 4, 32), 9, dtype=mx.float32)
        cache.set_pending_conv_state(0, [1], pending_conv)
        cache.set_pending_recurrent_state(0, [1], pending_recurrent)
        backend = HybridRuntimeStub(cache)
        runner = make_stub_runner(_paged_attention_runtime=backend)
        logits = mx.array([0], dtype=mx.float32)
        monkeypatch.setattr(mr.mx, "async_eval", lambda *args: submitted.append(args))

        runner._submit_paged_forward_outputs(logits)

        assert len(submitted) == 1
        # Pending compact updates ride the submission; stable pool arrays may
        # accompany them (shared pools carry sibling layers' state).
        assert any(a is pending_conv for a in submitted[0])
        assert any(a is pending_recurrent for a in submitted[0])
        assert cache.has_pending_conv_state(0)
        assert cache.has_pending_recurrent_state(0)

    def test_hybrid_submits_primary_outputs_before_gdn_states(
        self, monkeypatch
    ) -> None:
        submitted: list[tuple[object, ...]] = []
        runtime = self.make_runtime_with_side_effects()
        runner = make_stub_runner(_paged_attention_runtime=runtime)
        logits = mx.array([0], dtype=mx.float32)
        target_hidden_states = mx.array([5], dtype=mx.float32)
        monkeypatch.setattr(mr.mx, "async_eval", lambda *args: submitted.append(args))

        runner._submit_paged_forward_outputs(logits, target_hidden_states)

        assert len(submitted) == 1
        assert submitted[0][0] is logits
        assert submitted[0][1] is target_hidden_states
        for actual, expected in zip(submitted[0][2:], runtime._arrays, strict=True):
            assert actual is expected

    def test_pooling_forward_submits_runtime_outputs(self, monkeypatch) -> None:
        submitted: list[tuple[object, ...]] = []
        runtime = self.make_runtime_with_side_effects()
        pooling_hidden_states = mx.array([[[1.0]]], dtype=mx.float32)
        runner = make_stub_runner(
            _paged_attention_runtime=runtime,
            _is_pooling=True,
            _pooling_backend=PoolingForwardBackendStub(pooling_hidden_states),
            block_size=4,
            num_layers=0,
        )
        monkeypatch.setattr(mr.mx, "async_eval", lambda *args: submitted.append(args))

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[
                mr.PrefillRequest(
                    req_id="pool-0",
                    token_ids=[1],
                    sampling_params=SamplingParams(),
                    block_ids=[[0]],
                    generator=None,
                    prompt_len=1,
                    start_pos=0,
                    full_prompt_token_ids=[1],
                    pooling_params=PoolingParams(),
                )
            ],
            decode_reqs=[],
            scheduler_output=SchedulerOutput.make_empty(),
        )

        assert len(submitted) == 1
        assert submitted[0][0] is pooling_hidden_states
        for actual, expected in zip(submitted[0][1:], runtime._arrays, strict=True):
            assert actual is expected

    @pytest.mark.parametrize("is_causal", [True, False])
    def test_pooling_bidi_follows_the_checkpoint_attention_mode(
        self, monkeypatch, is_causal
    ) -> None:
        """d3 declares a non-causal model config; that flag, not a pooler
        attribute, decides whether prefill runs as bidirectional blocks."""
        backend = PoolingForwardBackendStub(mx.array([[[1.0]]], dtype=mx.float32))
        runner = make_stub_runner(
            _paged_attention_runtime=self.make_runtime_with_side_effects(),
            _is_pooling=True,
            _pooling_backend=backend,
            block_size=4,
            num_layers=0,
        )
        runner.model_config.hf_config = SimpleNamespace(is_causal=is_causal)
        monkeypatch.setattr(mr.mx, "async_eval", lambda *args: None)
        try:
            runner._start_paged_forward(
                mr._ExecutionBatch(),
                prefill_reqs=[
                    mr.PrefillRequest(
                        req_id="pool-0",
                        token_ids=[1, 2],
                        sampling_params=SamplingParams(),
                        block_ids=[[0]],
                        generator=None,
                        prompt_len=2,
                        start_pos=0,
                        full_prompt_token_ids=[1, 2],
                        pooling_params=PoolingParams(),
                    )
                ],
                decode_reqs=[],
                scheduler_output=SchedulerOutput.make_empty(),
            )
        finally:
            clear_context()

        ctx = backend.ctx
        assert ctx is not None
        if is_causal:
            assert ctx.segment_bidi_ranges is None
            assert ctx.bidi_layer_kinds == frozenset()
        else:
            assert ctx.segment_bidi_ranges == [[(0, 2)]]
            assert ctx.bidi_layer_kinds == frozenset({"full"})

    def test_non_last_pp_send_submits_runtime_outputs(self, monkeypatch) -> None:
        submitted: list[tuple[object, ...]] = []
        runtime = self.make_runtime_with_side_effects()
        runner = make_stub_runner(
            _paged_attention_runtime=runtime,
            block_size=4,
            num_layers=0,
        )
        runner.pp = SimpleNamespace(size=2, is_last=False)
        stage_output = mx.array([[[1.0]]], dtype=mx.float32)
        send_handle = mx.array([2.0], dtype=mx.float32)
        runner._pp_model = lambda input_ids, cache: stage_output
        monkeypatch.setattr(mr, "pipeline_send", lambda output, pp: send_handle)
        monkeypatch.setattr(mr.mx, "async_eval", lambda *args: submitted.append(args))

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[
                mr.PrefillRequest(
                    req_id="pp-0",
                    token_ids=[1],
                    sampling_params=SamplingParams(),
                    block_ids=[[0]],
                    generator=None,
                    prompt_len=1,
                    start_pos=0,
                    full_prompt_token_ids=[1],
                )
            ],
            decode_reqs=[],
            scheduler_output=SchedulerOutput.make_empty(),
        )

        assert len(submitted) == 1
        assert submitted[0][0] is send_handle
        for actual, expected in zip(submitted[0][1:], runtime._arrays, strict=True):
            assert actual is expected

    def test_prefill_non_hybrid_submits_logits_only(self, monkeypatch) -> None:
        submitted: list[tuple[object, ...]] = []
        runner = make_stub_runner(
            _paged_attention_runtime=SDPAPagedAttentionRuntime(
                block_size=4, dtype=mx.float32
            )
        )
        logits = mx.array([0], dtype=mx.float32)
        monkeypatch.setattr(mr.mx, "async_eval", lambda *args: submitted.append(args))

        runner._submit_paged_forward_outputs(logits)

        assert submitted == [(logits,)]

    def test_non_last_pp_sample_materializes_reused_slot_state(self) -> None:
        cache = self.make_gdn_cache()
        runtime = HybridRuntimeStub(cache)
        runner = make_stub_runner(_paged_attention_runtime=runtime)
        runner.pp = SimpleNamespace(size=2, is_last=False)
        runner._execute_model_state = object()
        runner._request_states["done"] = mr.RequestState(
            token_ids=[1],
            prompt_len=1,
            sampling_params=SamplingParams(),
            generator=None,
            generated_tokens=0,
        )
        runner._paged_request_seq_lens["done"] = 1

        released_slot = runtime.state_manager.assign_step_slots(["done"])[0]
        runner._reconcile_request_lifecycle({"done"}, materialize_runtime_state=False)
        reused_slot = runtime.state_manager.assign_step_slots(["next"])[0]
        assert reused_slot == released_slot

        cache.set_pending_conv_state(
            0, [reused_slot], mx.full((1, 1, 4), 7, dtype=mx.float32)
        )
        cache.set_pending_recurrent_state(
            0,
            [reused_slot],
            mx.full((1, 1, 4, 32), 9, dtype=mx.float32),
        )

        output = runner.sample_tokens(None)

        assert output is mr.EMPTY_MODEL_RUNNER_OUTPUT
        assert runner._execute_model_state is None
        assert not cache.has_pending_conv_state(0)
        assert not cache.has_pending_recurrent_state(0)
        mx.eval(cache.conv_states[0], cache.recurrent_states[0])
        np.testing.assert_array_equal(np.array(cache.conv_states[0][reused_slot]), 7)
        np.testing.assert_array_equal(
            np.array(cache.recurrent_states[0][reused_slot]),
            9,
        )
        assert runtime.state_manager.needs_materialize is False


class TestV1MetalModelRunnerGDNLifecycle:
    def _make_runner(
        self,
    ) -> tuple[mr.MetalModelRunner, HybridRuntimeStub, PagedStateCache]:
        cache = make_state_cache(
            num_layers=1,
            max_seqs=2,
            conv_kernel_dim=2,
            conv_dim=4,
            num_v_heads=1,
            value_head_dim=4,
            key_head_dim=32,
            dtype=mx.float32,
        )
        runtime = HybridRuntimeStub(cache)
        runner = make_stub_runner(_paged_attention_runtime=runtime)
        return runner, runtime, cache

    def _make_scheduler_output(
        self,
        *,
        preempted_req_ids: set[str] | None = None,
        scheduled_encoder_inputs: dict[str, list[int]] | None = None,
    ) -> SchedulerOutput:
        return SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={},
            total_num_scheduled_tokens=0,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs=scheduled_encoder_inputs or {},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            preempted_req_ids=preempted_req_ids or set(),
            has_structured_output_requests=False,
        )

    def test_preemption_releases_runtime_state_not_runner_metadata(self) -> None:
        req_id = "req-0"
        runner, runtime, cache = self._make_runner()
        state = mr.RequestState(
            token_ids=[1, 2],
            prompt_len=2,
            sampling_params=SamplingParams(),
            generator=None,
            generated_tokens=0,
        )
        runner._request_states[req_id] = state
        runner._paged_request_seq_lens[req_id] = 2
        slot = runtime.state_manager.assign_step_slots([req_id])[0]

        cache.set_pending_conv_state(
            0,
            [slot],
            mx.full((1, 1, 4), 7, dtype=mx.float32),
        )
        cache.set_pending_recurrent_state(
            0,
            [slot],
            mx.full((1, 1, 4, 32), 9, dtype=mx.float32),
        )
        scheduler_output = self._make_scheduler_output(
            scheduled_encoder_inputs={req_id: [0]},
            preempted_req_ids={req_id},
        )

        with pytest.raises(RuntimeError, match="Multimodal encoder dispatch"):
            runner.execute_model(scheduler_output)

        assert runner._request_states[req_id] is state
        assert runner._paged_request_seq_lens[req_id] == 2
        assert runtime.state_manager.request_slots == {}
        assert runtime.state_manager.free_slots == (slot,)
        assert runtime.state_manager.needs_materialize is False
        mx.eval(cache.conv_states[0], cache.recurrent_states[0])
        np.testing.assert_array_equal(np.array(cache.conv_states[0][slot]), 7)
        np.testing.assert_array_equal(np.array(cache.recurrent_states[0][slot]), 9)

    def test_start_paged_forward_assigns_hybrid_slots_in_batch_order(
        self, monkeypatch
    ) -> None:
        cache = make_state_cache(
            num_layers=1,
            max_seqs=4,
            conv_kernel_dim=2,
            conv_dim=4,
            num_v_heads=1,
            value_head_dim=4,
            key_head_dim=32,
            dtype=mx.float32,
        )
        runtime = HybridRuntimeStub(cache)
        runner = make_stub_runner(_paged_attention_runtime=runtime)
        runner.num_layers = 0
        runner._paged_group_block_sizes = (4,)
        runner._paged_scheduler_group_indices = (0,)
        runner._paged_request_seq_lens["decode-0"] = 1

        captured: dict[str, object] = {}

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache, collect_hidden_states, logits_indices
            ctx = mr.get_context()
            assert ctx is not None
            captured["input_ids"] = input_ids.tolist()
            captured["state_slot_mapping"] = list(ctx.state_slot_mapping or [])
            return mr.TargetModelForwardOutput(logits=mx.zeros((1, 2, 16)))

        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        decode_state = mr.RequestState(
            token_ids=[5, 6],
            prompt_len=1,
            sampling_params=SamplingParams(),
            generator=None,
            generated_tokens=1,
        )
        decode_state.block_ids = [[0]]
        prefill = mr.PrefillRequest(
            req_id="prefill-0",
            token_ids=[9],
            sampling_params=SamplingParams(),
            block_ids=[[1]],
            generator=None,
            prompt_len=1,
            start_pos=0,
            full_prompt_token_ids=[9],
        )
        scheduler_output = SchedulerOutput.make_empty()

        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[prefill],
            decode_reqs=[("decode-0", decode_state)],
            scheduler_output=scheduler_output,
        )

        assert captured["input_ids"] == [[6, 9]]
        assert captured["state_slot_mapping"] == [0, 1]
        assert runtime.state_manager.request_slots == {
            "decode-0": 0,
            "prefill-0": 1,
        }

    def test_sample_tokens_materializes_reused_slot_state(self, monkeypatch) -> None:
        cache = make_state_cache(
            num_layers=1,
            max_seqs=2,
            conv_kernel_dim=2,
            conv_dim=4,
            num_v_heads=1,
            value_head_dim=4,
            key_head_dim=32,
            dtype=mx.float32,
        )
        runtime = HybridRuntimeStub(cache)
        runner = make_stub_runner(_paged_attention_runtime=runtime)
        runner._execute_model_state = object()
        runner._request_states["done"] = mr.RequestState(
            token_ids=[1],
            prompt_len=1,
            sampling_params=SamplingParams(),
            generator=None,
            generated_tokens=0,
        )
        runner._paged_request_seq_lens["done"] = 1

        released_slot = runtime.state_manager.assign_step_slots(["done"])[0]
        runner._reconcile_request_lifecycle({"done"}, materialize_runtime_state=False)
        reused_slot = runtime.state_manager.assign_step_slots(["next"])[0]
        assert reused_slot == released_slot

        cache.set_pending_conv_state(
            0, [reused_slot], mx.full((1, 1, 4), 7, dtype=mx.float32)
        )
        cache.set_pending_recurrent_state(
            0,
            [reused_slot],
            mx.full((1, 1, 4, 32), 9, dtype=mx.float32),
        )

        batch = mr._ExecutionBatch()
        batch.add_output("done", [1])
        monkeypatch.setattr(
            runner,
            "_sample_paged_batch",
            lambda grammar_output: (batch, object()),
        )
        monkeypatch.setattr(runner, "_validate_scheduled_outputs", lambda *args: None)

        output = runner.sample_tokens(None)

        assert isinstance(output, ModelRunnerOutput)
        assert output.req_ids == ["done"]
        assert not cache.has_pending_conv_state(0)
        assert not cache.has_pending_recurrent_state(0)
        mx.eval(cache.conv_states[0], cache.recurrent_states[0])
        np.testing.assert_array_equal(np.array(cache.conv_states[0][reused_slot]), 7)
        np.testing.assert_array_equal(
            np.array(cache.recurrent_states[0][reused_slot]),
            9,
        )
        assert runtime.state_manager.needs_materialize is False


class TestRunnerMlaProperties:
    def _make_runner(self, args: dict) -> mr.MetalModelRunner:
        return make_stub_runner(model_args=args)

    def test_is_mla_true_when_kv_lora_rank_present(self) -> None:
        runner = self._make_runner({"kv_lora_rank": 512})
        assert runner.is_mla is True

    def test_is_mla_false_when_kv_lora_rank_is_none(self) -> None:
        runner = self._make_runner({"kv_lora_rank": None})
        assert runner.is_mla is False

    def test_is_mla_false_for_standard_attention(self) -> None:
        runner = self._make_runner(
            {"num_hidden_layers": 32, "num_attention_heads": 32, "hidden_size": 4096}
        )
        assert runner.is_mla is False


class TestPagedLogitsLayout:
    """Row selection for the paged target forward, and the boundaries it makes.

    The packed row order is ``[decode/spec rows][prefill 0 rows]...``. Every
    decode row is consumed, but prefill sampling only reads each segment's last
    row, so those are the only rows the projection has to produce."""

    def _make_runner(self, **attrs) -> mr.MetalModelRunner:
        return make_stub_runner(_selective_logits_supported=True, **attrs)

    def test_projects_every_row_when_selection_unsupported(self) -> None:
        runner = make_stub_runner(_selective_logits_supported=False)
        layout = runner._paged_logits_layout([0, 4], num_decode_segments=0)
        assert layout.indices is None
        assert layout.cu_seqlens == [0, 4]

    def test_projects_every_row_for_pure_decode(self) -> None:
        # Every row is sampled, so selecting would gather all of them and buy
        # nothing; the model's own __call__ is kept instead.
        runner = self._make_runner()
        layout = runner._paged_logits_layout([0, 1, 2], num_decode_segments=2)
        assert layout.indices is None
        assert layout.cu_seqlens == [0, 1, 2]

    def test_projects_every_row_when_prefills_are_single_token(self) -> None:
        # Two 1-token prefill chunks: the selection would be the identity, so
        # gathering would cost a copy and the split head for no rows saved.
        runner = self._make_runner()
        layout = runner._paged_logits_layout([0, 1, 2], num_decode_segments=0)
        assert layout.indices is None
        assert layout.cu_seqlens == [0, 1, 2]

    def test_selects_last_row_of_each_prefill(self) -> None:
        runner = self._make_runner()
        layout = runner._paged_logits_layout([0, 4, 6, 9], num_decode_segments=0)
        assert layout.indices is not None
        assert layout.indices.tolist() == [3, 5, 8]
        assert layout.indices.dtype == mx.int32
        assert layout.cu_seqlens == [0, 1, 2, 3]

    def test_keeps_decode_prefix_then_appends_prefill_rows(self) -> None:
        # 2 decode rows, then prefills of 3 and 2 rows. Decode rows stay in place
        # so start_row stays valid; the prefill ends are 1+3-1=4 and 4+2-1=6.
        runner = self._make_runner()
        layout = runner._paged_logits_layout([0, 1, 2, 5, 7], num_decode_segments=2)
        assert layout.indices is not None
        assert layout.indices.tolist() == [0, 1, 4, 6]
        assert layout.cu_seqlens == [0, 1, 2, 3, 4]

    def test_keeps_full_spec_verify_span_in_mixed_batch(self) -> None:
        # All three verify rows survive (argmax over the whole span decides
        # acceptance); only the prefill's final row 6 is added.
        runner = self._make_runner()
        layout = runner._paged_logits_layout([0, 3, 7], num_decode_segments=1)
        assert layout.indices is not None
        assert layout.indices.tolist() == [0, 1, 2, 6]
        # The spec span keeps its width; the prefill collapses to one row.
        assert layout.cu_seqlens == [0, 3, 4]


class TestStartPagedForwardSelectiveLogits:
    """``_start_paged_forward`` wiring: what it asks the adapter for, and the
    logits layout it records for the sampling half of the step."""

    def _make_runner(self, **attrs) -> mr.MetalModelRunner:
        return make_stub_runner(
            model_args={"vocab_size": 16},
            block_size=4,
            num_layers=0,
            **{"_selective_logits_supported": True, **attrs},
        )

    def _make_prefill(self, req_id: str, token_ids: list[int]) -> mr.PrefillRequest:
        return mr.PrefillRequest(
            req_id=req_id,
            token_ids=token_ids,
            sampling_params=SamplingParams(),
            block_ids=[[0]],
            generator=None,
            prompt_len=len(token_ids),
            start_pos=0,
            full_prompt_token_ids=None,
        )

    def _run(
        self,
        runner: mr.MetalModelRunner,
        monkeypatch,
        prefill_reqs: list[mr.PrefillRequest],
        *,
        num_logits_rows: int,
        head_width: int = 16,
        decode_reqs: list[tuple[str, mr.RequestState]] | None = None,
        spec_tokens: dict[str, list[int]] | None = None,
    ) -> dict[str, object]:
        captured: dict[str, object] = {}

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache, collect_hidden_states
            captured["logits_indices"] = (
                None if logits_indices is None else logits_indices.tolist()
            )
            return mr.TargetModelForwardOutput(
                logits=mx.broadcast_to(
                    mx.arange(head_width, dtype=mx.float32),
                    (1, num_logits_rows, head_width),
                ),
            )

        def capture_prepare_grouped(*_args, all_rows_consumed, **_kwargs):
            captured["all_rows_consumed"] = all_rows_consumed

        monkeypatch.setattr(mr, "prepare_grouped", capture_prepare_grouped)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        decode_reqs = decode_reqs or []
        spec_tokens = spec_tokens or {}
        num_scheduled = {
            req_id: 1 + len(spec_tokens.get(req_id, ())) for req_id, _ in decode_reqs
        }
        num_scheduled.update({pr.req_id: len(pr.token_ids) for pr in prefill_reqs})
        scheduler_output = self._make_scheduler_output(num_scheduled, spec_tokens)
        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=prefill_reqs,
            decode_reqs=decode_reqs,
            scheduler_output=scheduler_output,
        )
        return captured

    def _make_scheduler_output(
        self,
        num_scheduled_tokens: dict[str, int],
        spec_tokens: dict[str, list[int]] | None = None,
    ) -> SchedulerOutput:
        return SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
            scheduled_spec_decode_tokens=spec_tokens or {},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_spec_tokens_to_schedule=1,
        )

    def test_forward_excludes_padded_vocabulary_columns(self, monkeypatch) -> None:
        runner = self._make_runner()
        self._run(
            runner,
            monkeypatch,
            [self._make_prefill("r0", [1])],
            num_logits_rows=1,
            head_width=17,
        )
        state = runner._execute_model_state
        assert state is not None and state.logits is not None
        assert state.logits.tolist() == [[list(range(16))]]

    def test_requests_only_the_sampled_prefill_rows(self, monkeypatch) -> None:
        # Two prefills of 3 and 2 tokens pack 5 rows; only rows 2 and 4 sample.
        runner = self._make_runner()
        captured = self._run(
            runner,
            monkeypatch,
            [self._make_prefill("r0", [1, 2, 3]), self._make_prefill("r1", [4, 5])],
            num_logits_rows=2,
        )

        assert captured["logits_indices"] == [2, 4]
        state = runner._execute_model_state
        assert state is not None
        # The packed layout is kept for the hidden-state consumers...
        assert state.cu_seqlens == [0, 3, 5]
        # ...while the logits layout has one row per prefill.
        assert state.logits_cu_seqlens == [0, 1, 2]

    @pytest.mark.parametrize(
        ("prompt_logprobs", "num_logits_rows", "logits_indices"),
        [(True, 3, None), (False, 1, [2])],
        ids=["prompt_logprobs", "sampling_only"],
    )
    def test_keeps_every_row_only_for_prompt_logprob_steps(
        self,
        monkeypatch,
        prompt_logprobs: bool,
        num_logits_rows: int,
        logits_indices: list[int] | None,
    ) -> None:
        runner = self._make_runner()
        if prompt_logprobs:
            runner._prompt_logprobs_tracker.register("r0", 0)

        captured = self._run(
            runner,
            monkeypatch,
            [self._make_prefill("r0", [1, 2, 3])],
            num_logits_rows=num_logits_rows,
        )

        assert captured["all_rows_consumed"] is prompt_logprobs
        assert captured["logits_indices"] == logits_indices

    @pytest.mark.parametrize("lora_id", [7, None], ids=["adapter", "base_model"])
    def test_keeps_every_row_when_the_step_routes_an_adapter(
        self, monkeypatch, lora_id: int | None
    ) -> None:
        """Gemma 4 YOCO prunes prefill rows, but LoRA routes one index per row."""
        runner = self._make_runner()
        runner._lora._manager = SimpleNamespace(set_active_adapters=lambda *_: None)
        runner._lora._requests_by_id[7] = object()
        runner._lora.prepare_step([(lora_id, 3)])

        captured = self._run(
            runner,
            monkeypatch,
            [self._make_prefill("r0", [1, 2, 3])],
            num_logits_rows=1,
        )

        assert captured["all_rows_consumed"] is (lora_id is not None)

    def test_does_not_request_selection_when_unsupported(self, monkeypatch) -> None:
        runner = self._make_runner(_selective_logits_supported=False)
        captured = self._run(
            runner,
            monkeypatch,
            [self._make_prefill("r0", [1, 2, 3])],
            num_logits_rows=3,
        )

        assert captured["logits_indices"] is None
        state = runner._execute_model_state
        assert state is not None
        assert state.logits_cu_seqlens == state.cu_seqlens == [0, 3]

    def test_keeps_decode_prefix_rows_ahead_of_prefill_rows(self, monkeypatch) -> None:
        # 2 decode rows, then a 3-token prefill. The decode rows stay in place so
        # each segment's start_row is still valid; only the prefill's last row is
        # added, and the logits layout keeps the decode prefix verbatim.
        runner = self._make_runner()
        runner._paged_request_seq_lens["d0"] = 1
        runner._paged_request_seq_lens["d1"] = 1
        captured = self._run(
            runner,
            monkeypatch,
            [self._make_prefill("r0", [1, 2, 3])],
            num_logits_rows=3,
            decode_reqs=[
                ("d0", self._make_decode_state()),
                ("d1", self._make_decode_state()),
            ],
        )

        assert captured["logits_indices"] == [0, 1, 4]
        state = runner._execute_model_state
        assert state is not None
        assert state.cu_seqlens == [0, 1, 2, 5]
        assert state.logits_cu_seqlens == [0, 1, 2, 3]

    def test_keeps_whole_spec_verify_span(self, monkeypatch) -> None:
        # Spec verification reads the argmax over its whole span, so all 3 verify
        # rows survive and the span length carries into the logits layout.
        runner = self._make_runner()
        runner._paged_request_seq_lens["d0"] = 1
        captured = self._run(
            runner,
            monkeypatch,
            [self._make_prefill("r0", [1, 2, 3, 4])],
            num_logits_rows=4,
            decode_reqs=[("d0", self._make_decode_state([1, 6]))],
            spec_tokens={"d0": [7, 8]},
        )

        assert captured["logits_indices"] == [0, 1, 2, 6]
        state = runner._execute_model_state
        assert state is not None
        assert state.cu_seqlens == [0, 3, 7]
        assert state.logits_cu_seqlens == [0, 3, 4]

    def _make_decode_state(self, token_ids: list[int] | None = None) -> mr.RequestState:
        token_ids = [1] if token_ids is None else token_ids
        return mr.RequestState(
            token_ids=token_ids,
            prompt_len=1,
            sampling_params=SamplingParams(temperature=0.0),
            generator=None,
            generated_tokens=len(token_ids) - 1,
            block_ids=[[0, 1]],
        )


class TestMergeVerifyWindows:
    """merge_verify_windows derivation: the runtime decision behind which
    models keep spec-verify windows merged (window mode) vs expanded.
    Eligible uncompressed attention models merge verification windows by
    default; model-class and cache-layout exclusions keep the expanded
    per-token layout."""

    def test_true_by_default_for_plain_attention(self) -> None:
        assert make_stub_runner().merge_verify_windows is True

    def test_false_for_turboquant(self, monkeypatch) -> None:
        monkeypatch.setattr(mr.get_config(), "turboquant", True)
        assert make_stub_runner().merge_verify_windows is False

    def test_false_for_mla(self) -> None:
        runner = make_stub_runner(model_args={"kv_lora_rank": 512})
        assert runner.merge_verify_windows is False

    def test_false_for_hybrid_without_spec(self) -> None:
        runner = make_stub_runner(is_hybrid=True)
        assert runner.merge_verify_windows is False

    def test_false_past_window_head_bound(self) -> None:
        runner = make_stub_runner(
            model_config=SimpleNamespace(
                runner_type="generate", get_head_size=lambda: 512, is_hybrid=False
            )
        )
        assert runner.merge_verify_windows is False


class TestVerifyLayoutLog:
    """With speculative decoding on, warm-up names the verify layout the
    forward will use (``merge_verify_windows``) and why it stays expanded."""

    def _warm_up(self, monkeypatch, runner, *, speculative: bool = True) -> list[str]:
        runner.vllm_config.speculative_config = (
            SimpleNamespace(method="ngram") if speculative else None
        )
        runner._dummy_forward_outputs = Mock(return_value=[])
        runner._paged_attention_runtime = Mock()
        info = Mock()
        monkeypatch.setattr(mr.logger, "info", info)
        runner.warm_up()
        return [call.args[0] % call.args[1:] for call in info.call_args_list]

    def test_window_layout(self, monkeypatch) -> None:
        lines = self._warm_up(monkeypatch, make_stub_runner())

        assert "Metal: spec-decode verify uses the window layout" in lines

    @pytest.mark.parametrize(
        ("turboquant", "runner_kwargs", "reason"),
        [
            (True, {}, "window mode does not support TurboQuant KV caches"),
            (
                False,
                {"model_args": {"kv_lora_rank": 512}},
                "window mode does not support MLA models",
            ),
            (
                False,
                {
                    "model_config": SimpleNamespace(
                        runner_type="generate",
                        get_head_size=lambda: 512,
                        is_hybrid=False,
                    )
                },
                "head size 512 exceeds the window mode's 256",
            ),
        ],
        ids=["turboquant", "mla", "head-size"],
    )
    def test_expanded_layout_names_the_reason(
        self, monkeypatch, turboquant, runner_kwargs, reason
    ) -> None:
        monkeypatch.setattr(mr.get_config(), "turboquant", turboquant)

        lines = self._warm_up(monkeypatch, make_stub_runner(**runner_kwargs))

        assert (
            f"Metal: spec-decode verify uses the expanded per-token layout ({reason})"
            in lines
        )

    def test_hybrid_spec_forces_window_layout(self, monkeypatch) -> None:
        runner = make_stub_runner(
            is_hybrid=True,
            hybrid_runtime_plan=make_gdn_hybrid_plan(
                2,
                [1],
                conv_kernel_dim=4,
                conv_dim=64,
                num_v_heads=1,
                value_head_dim=64,
                key_head_dim=64,
            ),
        )
        lines = self._warm_up(monkeypatch, runner)
        assert "Metal: spec-decode verify uses the window layout" in lines

    def test_non_gdn_hybrid_spec_rejects_before_warm_up(self, monkeypatch) -> None:
        # The forced window layout is a GDN-family capability: other hybrid
        # state families have no span staging to recover per-request slots.
        runner = make_stub_runner(
            is_hybrid=True,
            hybrid_runtime_plan=make_nemotron_hybrid_plan("M*"),
        )
        with pytest.raises(
            NotImplementedError,
            match="window mode does not support non-GDN hybrid state families",
        ):
            self._warm_up(monkeypatch, runner)
        runner._dummy_forward_outputs.assert_not_called()
        runner._paged_attention_runtime.warm_up.assert_not_called()

    @pytest.mark.parametrize(
        ("config_head_size", "head_dims"),
        [(512, []), (128, [128, 512])],
        ids=["config-head-size", "per-layer-head-size"],
    )
    def test_hybrid_spec_rejects_unsupported_head_before_warm_up(
        self, monkeypatch, config_head_size, head_dims
    ) -> None:
        # Expanded rows lose the per-request state mapping; the head bound
        # must reject the configuration before any warm-up forward runs.
        runner = make_stub_runner(
            model_config=SimpleNamespace(
                runner_type="generate",
                get_head_size=lambda: config_head_size,
                is_hybrid=True,
            ),
            head_dim_per_layer=head_dims,
            hybrid_runtime_plan=make_gdn_hybrid_plan(
                2,
                [1],
                conv_kernel_dim=4,
                conv_dim=64,
                num_v_heads=1,
                value_head_dim=64,
                key_head_dim=64,
            ),
        )
        with pytest.raises(
            NotImplementedError, match="head size 512 exceeds the window mode's 256"
        ):
            self._warm_up(monkeypatch, runner)
        runner._dummy_forward_outputs.assert_not_called()
        runner._paged_attention_runtime.warm_up.assert_not_called()
        with pytest.raises(NotImplementedError, match="requires the GDN window layout"):
            _ = runner.merge_verify_windows

    @pytest.mark.parametrize("is_hybrid", [False, True])
    def test_no_line_without_speculative_decoding(self, monkeypatch, is_hybrid) -> None:
        runner = make_stub_runner(
            model_config=SimpleNamespace(
                runner_type="generate", get_head_size=lambda: 512, is_hybrid=is_hybrid
            ),
        )
        lines = self._warm_up(monkeypatch, runner, speculative=False)

        assert not any("spec-decode verify" in line for line in lines)
        runner._dummy_forward_outputs.assert_called_once()
        runner._paged_attention_runtime.warm_up.assert_called_once()


class TestHybridDraftCaps:
    """``_hybrid_draft_caps`` keeps every verify span inside the state block
    that starts it, so align-mode checkpoints stay exact by construction."""

    _STRIDE = 16

    def _runner(self, checkpoint_stride: int | None):
        runner = make_stub_runner()
        runtime = HybridPagedAttentionRuntime.__new__(HybridPagedAttentionRuntime)
        runtime._state_manager = SimpleNamespace(checkpoint_stride=checkpoint_stride)
        runner._paged_attention_runtime = runtime
        return runner

    @staticmethod
    def _segment(req_id: str, cache_start_pos: int) -> mr.PagedDecodeSegment:
        return mr.PagedDecodeSegment(
            req_id=req_id,
            input_token_ids=(0,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=cache_start_pos,
            block_ids=((0,),),
        )

    @staticmethod
    def _prefill(req_id: str, start_pos: int, num_tokens: int) -> mr.PrefillRequest:
        return mr.PrefillRequest(
            req_id=req_id,
            token_ids=[0] * num_tokens,
            sampling_params=SamplingParams(temperature=0.0),
            block_ids=[[0]],
            generator=None,
            prompt_len=start_pos + num_tokens,
            start_pos=start_pos,
            full_prompt_token_ids=None,
        )

    def test_decode_cap_anchors_at_next_span_start(self) -> None:
        runner = self._runner(self._STRIDE)
        caps = runner._hybrid_draft_caps(
            [
                self._segment("mid", 6),  # next span starts at 6 + 2 = 8
                self._segment("last-row", 14),  # next span starts at 15
                self._segment("block-start", 15),  # next span starts at 16
            ],
            [[1, 2], [1], [1]],
            [],
        )
        assert caps == {
            "mid": 7,  # rows 8..15 stay in block 0
            "last-row": 0,  # row 15 fills block 0; drafts would cross
            "block-start": 15,  # rows 16..30 fill block 1 exactly
        }

    def test_prefill_cap_anchors_one_past_the_prompt(self) -> None:
        # The first post-prefill verify span starts at start_pos + len(tokens)
        # (the sampled token's position), not at the prompt's last row.
        runner = self._runner(self._STRIDE)
        caps = runner._hybrid_draft_caps(
            [],
            [],
            [
                self._prefill("mid-block", 0, 29),  # span starts at 29
                self._prefill("aligned", 0, 32),  # span starts at 32
                self._prefill("block-end", 0, 31),  # span starts at 31
            ],
        )
        assert caps == {
            "mid-block": 2,  # rows 29..31 stay in block 1; 3 would cross
            "aligned": 15,  # rows 32..46 fill block 2 exactly
            "block-end": 0,  # row 31 fills block 1; drafts would cross
        }

    def test_mixed_decode_and_prefill_caps(self) -> None:
        runner = self._runner(self._STRIDE)
        caps = runner._hybrid_draft_caps(
            [self._segment("d0", 6)],
            [[1, 2]],
            [self._prefill("p0", 0, 29)],
        )
        assert caps == {"d0": 7, "p0": 2}

    def test_no_caps_without_align_checkpoints(self) -> None:
        # Per-request state mode has no checkpoints to protect.
        runner = self._runner(None)
        assert (
            runner._hybrid_draft_caps(
                [self._segment("d0", 6)], [[1, 2]], [self._prefill("p0", 0, 29)]
            )
            is None
        )

    def test_no_caps_for_non_hybrid_runtime(self) -> None:
        runner = make_stub_runner()
        runner._paged_attention_runtime = SimpleNamespace()
        assert runner._hybrid_draft_caps([self._segment("d0", 6)], [[1]], []) is None


class TestLoadModelPipelineSplitOrdering:
    def test_split_runs_before_lora_setup_on_pp_stage(self) -> None:
        # The pipeline split must run adjacent to the (lazy) load and before LoRA
        # setup, so the stage's non-owned layers are pruned before anything
        # materializes them. Pin the order so a future edit cannot move the split
        # back after LoRA and silently reintroduce the full-model peak.
        events: list[str] = []

        class _FakeGroup:
            def rank(self) -> int:
                return 0

            def size(self) -> int:
                return 2

        runner = make_stub_runner(
            pp=PipelineGroup(_FakeGroup()),
            model_config=SimpleNamespace(runner_type="generate", hf_config=None),
            metal_config=SimpleNamespace(),
            scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=1),
            kv_cache_dtype=None,
        )
        runner._model_lifecycle = SimpleNamespace(
            load=lambda: events.append("load"),
            install_decode_dispatch=lambda: events.append("install"),
        )
        runner.apply_pipeline_split = lambda pp: events.append("split")
        runner._lora = SimpleNamespace(setup=lambda **kwargs: events.append("lora"))

        runner.load_model()

        # Decode-dispatch installs wrap model modules in place, so they
        # come after the split prunes non-owned layers, and the split itself
        # stays adjacent to the (lazy) load before LoRA setup.
        assert events == ["load", "split", "install", "lora"]


class TestSelectiveLogitsGate:
    def _load(
        self, *, lora_enabled: bool, head_matches: bool = True, **attrs
    ) -> mr.MetalModelRunner:
        runner = make_stub_runner(
            model_config=SimpleNamespace(runner_type="generate", hf_config=None),
            metal_config=SimpleNamespace(),
            scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=1),
            kv_cache_dtype=None,
            **attrs,
        )
        runner._model_lifecycle = SimpleNamespace(
            load=lambda: None, install_decode_dispatch=lambda: None
        )
        runner._lora = SimpleNamespace(
            enabled=lora_enabled, setup=lambda **kwargs: None
        )
        runner._model_adapter = SimpleNamespace(
            supports_intermediate_forward=lambda model: False,
            supports_selective_logits=lambda model: head_matches,
            text_model=lambda model: model,
        )
        runner.load_model()
        return runner

    def test_selection_disabled_when_lora_is_active(self) -> None:
        # Punica routes one index per packed token, while selection hands the
        # head one row per sequence, so the two cannot share a step.
        assert self._load(lora_enabled=True)._selective_logits_supported is False

    def test_selection_still_enabled_without_lora(self) -> None:
        assert self._load(lora_enabled=False)._selective_logits_supported is True

    @pytest.mark.parametrize("head_matches", [True, False])
    def test_qwen4_selection_requires_mixed_step_and_matching_head(
        self, monkeypatch, head_matches
    ):
        monkeypatch.setenv("VLLM_METAL_DECODE_PIPELINE", "1")
        monkeypatch.setenv("VLLM_METAL_MIXED_DECODE_PIPELINE", "1")
        runner = self._load(
            lora_enabled=False,
            head_matches=head_matches,
            _is_vlm=True,
            _supports_mm_inputs=False,
            hybrid_runtime_plan=SimpleNamespace(family=QWEN4_FAMILY),
        )
        layout = runner._paged_logits_layout
        assert not runner._selective_logits_supported
        assert layout([0, 1, 4], num_decode_segments=1).indices is None
        runner._decode_pipeline.begin_step(mr.PipelineGateDecision(True, ""))
        assert layout([0, 4], num_decode_segments=0).indices is None
        selected = layout([0, 1, 4], num_decode_segments=1)
        if head_matches:
            assert selected.indices.tolist() == [0, 3]
            assert selected.cu_seqlens == [0, 1, 2]
        else:
            assert selected.indices is None


class _StageDummyRecorder:
    """Stands in for PipelinedModel: records the ids the dummy forward gets."""

    def __init__(self, output: object) -> None:
        self.output = output
        self.seen: object = None

    def dummy_forward(self, input_ids: object) -> object:
        self.seen = input_ids
        return self.output


class _FullPathMustNotRun:
    def __call__(self, input_ids: object) -> object:
        raise AssertionError("full-model dummy path must not run on a PP stage")


class TestProfileLogitsIndices:
    """``_profile_logits_indices`` names the rows a maximal step can sample."""

    def _runner(
        self,
        *,
        selective: bool = True,
        max_num_seqs: int = 8,
        num_speculative_tokens: int | None = None,
        multimodal_adapter: object | None = None,
        supports_mm_inputs: bool = True,
    ) -> mr.MetalModelRunner:
        speculative = (
            None
            if num_speculative_tokens is None
            else SimpleNamespace(num_speculative_tokens=num_speculative_tokens)
        )
        return make_stub_runner(
            _selective_logits_supported=selective,
            _multimodal_adapter=multimodal_adapter,
            _supports_mm_inputs=supports_mm_inputs,
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=8192, max_num_seqs=max_num_seqs
            ),
            vllm_config=SimpleNamespace(
                speculative_config=speculative,
                lora_config=None,
                load_config=SimpleNamespace(download_dir=None, ignore_patterns=[]),
                parallel_config=SimpleNamespace(distributed_executor_backend="uni"),
            ),
        )

    def _ids(self, rows: int) -> mx.array:
        return mx.zeros((1, rows), dtype=mx.int32)

    def test_no_selection_keeps_every_row(self) -> None:
        # Pipeline parallel and LoRA models cannot select rows, and neither can
        # a model whose adapter rejects it: all keep the full-head projection
        # the profile used before.
        runner = self._runner(selective=False)
        assert runner._profile_logits_indices(self._ids(64)) is None

    def test_forward_ready_multimodal_adapter_keeps_every_row(self) -> None:
        # An mm forward without call_lm_hidden_states projects logits for every
        # packed row, so a step with an image needs the full-row reserve even
        # when the text path selects.
        runner = self._runner(multimodal_adapter=SimpleNamespace(forward_ready=True))
        assert runner._profile_logits_indices(self._ids(64)) is None

    def test_mm_adapter_with_hidden_states_selects_like_the_text_path(self) -> None:
        runner = self._runner(
            multimodal_adapter=SimpleNamespace(
                forward_ready=True, call_lm_hidden_states=lambda *a, **k: None
            )
        )
        indices = runner._profile_logits_indices(self._ids(64))
        assert indices is not None
        assert indices.tolist() == [*range(64 - 8, 64)]

    def test_adapter_that_cannot_run_the_mm_forward_still_selects(self) -> None:
        runner = self._runner(multimodal_adapter=SimpleNamespace(forward_ready=False))
        indices = runner._profile_logits_indices(self._ids(64))
        assert indices is not None
        assert indices.tolist() == [*range(64 - 8, 64)]

    def test_mm_disabled_by_config_restores_the_selective_profile(self) -> None:
        runner = self._runner(
            multimodal_adapter=SimpleNamespace(
                forward_ready=True, requires_explicit_positions=False
            ),
            supports_mm_inputs=False,
        )
        indices = runner._profile_logits_indices(self._ids(64))
        assert indices is not None
        assert indices.tolist() == [*range(64 - 8, 64)]

    def test_explicit_positions_adapter_keeps_every_row_despite_mm_disabled(
        self,
    ) -> None:
        runner = self._runner(
            multimodal_adapter=SimpleNamespace(
                forward_ready=True, requires_explicit_positions=True
            ),
            supports_mm_inputs=False,
        )
        assert runner._profile_logits_indices(self._ids(64)) is None

    @pytest.mark.parametrize("rows", [1, 7, 8])
    def test_batch_no_larger_than_the_sampled_rows_keeps_every_row(
        self, rows: int
    ) -> None:
        # A step can sample at most ``max_num_seqs`` rows, so a batch that size
        # or smaller already is the selective set — no gather, no indices.
        runner = self._runner(max_num_seqs=8)
        assert runner._profile_logits_indices(self._ids(rows)) is None

    def test_selects_the_last_rows_a_step_can_sample(self) -> None:
        runner = self._runner(max_num_seqs=8)
        indices = runner._profile_logits_indices(self._ids(64))
        assert indices is not None
        assert indices.dtype == mx.int32
        assert indices.tolist() == [*range(64 - 8, 64)]

    def test_one_row_over_the_bound_selects_that_row(self) -> None:
        # The tight boundary: one request that samples a single row leaves
        # exactly the rows outside it.
        runner = self._runner(max_num_seqs=1)
        indices = runner._profile_logits_indices(self._ids(2))
        assert indices is not None
        assert indices.tolist() == [1]

    def test_speculative_tokens_widen_the_sampled_rows(self) -> None:
        # A verification window reads ``1 + num_speculative_tokens`` rows per
        # request, so the reserve has to cover that many.
        runner = self._runner(max_num_seqs=2, num_speculative_tokens=3)
        indices = runner._profile_logits_indices(self._ids(64))
        assert indices is not None
        assert indices.tolist() == [*range(64 - 8, 64)]

    def test_indices_stay_inside_the_batch(self) -> None:
        rows = 10
        runner = self._runner(max_num_seqs=3)
        indices = runner._profile_logits_indices(self._ids(rows))
        assert indices is not None
        assert len(indices) == 3
        assert int(mx.min(indices)) >= 0
        assert int(mx.max(indices)) < rows


class TestDummyForwardOutputsPPRouting:
    class _Group:
        def __init__(self, rank: int, size: int) -> None:
            self._rank, self._size = rank, size

        def rank(self) -> int:
            return self._rank

        def size(self) -> int:
            return self._size

    def _pp_runner(self, rank: int, stage: _StageDummyRecorder) -> mr.MetalModelRunner:
        return make_stub_runner(
            pp=PipelineGroup(self._Group(rank, 2)),
            _pp_model=stage,
            model=_FullPathMustNotRun(),
        )

    def test_non_last_stage_returns_hidden_unextracted(self) -> None:
        # A non-last stage's dummy output is the raw hidden state — exactly what
        # serving evals — so no logits extraction may touch it.
        sentinel = SimpleNamespace(logits="would-be-extracted")
        stage = _StageDummyRecorder(sentinel)
        runner = self._pp_runner(0, stage)
        ids = mx.zeros((1, 3), dtype=mx.int32)

        outs = runner._dummy_forward_outputs(ids)

        assert outs == [sentinel]  # passthrough: extraction did NOT run
        assert stage.seen is ids

    def test_last_stage_extracts_logits(self) -> None:
        stage = _StageDummyRecorder(SimpleNamespace(logits="stage-logits"))
        runner = self._pp_runner(1, stage)

        outs = runner._dummy_forward_outputs(mx.zeros((1, 3), dtype=mx.int32))

        assert outs == ["stage-logits"]  # extraction ran on the last stage

    def test_single_stage_keeps_full_model_path(self) -> None:
        class _RecordingModel:
            seen: object = None

            def __call__(self, input_ids: object) -> object:
                self.seen = input_ids
                return SimpleNamespace(logits="full-logits")

        model = _RecordingModel()
        runner = make_stub_runner(model=model)  # pp/_pp_model default to None
        ids = mx.zeros((1, 3), dtype=mx.int32)

        outs = runner._dummy_forward_outputs(ids)

        assert outs == ["full-logits"]
        assert model.seen is ids

    def test_profile_run_profiles_the_stage_shape(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Caller-level, mirroring TestMetalPoolingProfileWarmup: the mx cache
        # functions are patched so the test cannot clamp the process-wide
        # allocator, and what profile_run evals must be exactly the stage's
        # own hidden output — that is what makes the measured peak stage-shaped.
        hidden = mx.zeros((1, 4, 8), dtype=mx.float16)
        stage = _StageDummyRecorder(hidden)
        runner = make_stub_runner(
            pp=PipelineGroup(self._Group(0, 2)),
            _pp_model=stage,
            model=_FullPathMustNotRun(),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
        )
        evaled: list[object] = []
        real_eval = mx.eval
        cache_readings = iter([100, 180])
        limits: list[int] = []

        def eval_and_record(*arrays: object) -> None:
            evaled.extend(arrays)
            real_eval(*arrays)

        monkeypatch.setattr(mr.mx, "clear_cache", lambda: None)
        monkeypatch.setattr(mr.mx, "get_cache_memory", lambda: next(cache_readings))
        monkeypatch.setattr(mr.mx, "set_cache_limit", limits.append)
        monkeypatch.setattr(mr.mx, "eval", eval_and_record)

        overhead = runner.profile_run()

        assert isinstance(stage.seen, mx.array)
        assert stage.seen.shape == (1, 4)
        assert stage.seen.dtype == mx.int32
        assert evaled == [hidden]  # eval saw exactly the stage-shaped output
        assert overhead == 80
        assert limits == [80]


class TestProfileRunDrafterWarmup:
    @pytest.mark.parametrize(
        ("captures_target", "expected_retained"),
        [(False, True), (True, False)],
    )
    def test_profile_run_uses_drafter_target_output_lifetime(
        self,
        monkeypatch: pytest.MonkeyPatch,
        captures_target: bool,
        expected_retained: bool,
    ) -> None:
        class _Output:
            pass

        output_refs = []

        def target_outputs(_tokens):
            output = _Output()
            output_refs.append(ref(output))
            return [output]

        warmups = []

        def profile_warmup(warmed_runner, tokens) -> None:
            warmups.append((warmed_runner, tokens, output_refs[0]() is not None))

        runner = make_stub_runner(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4)
        )
        runner._dummy_forward_outputs = target_outputs
        runner._drafter = SimpleNamespace(profile_warmup=profile_warmup)
        runner._aux_capture = object() if captures_target else None
        cache_readings = iter([100, 180])
        monkeypatch.setattr(mr.mx, "eval", lambda *_: None)
        monkeypatch.setattr(mr.mx, "clear_cache", lambda: None)
        monkeypatch.setattr(mr.mx, "get_cache_memory", lambda: next(cache_readings))
        monkeypatch.setattr(mr.mx, "set_cache_limit", lambda _n: None)

        runner.profile_run()

        assert len(warmups) == 1
        warmed_runner, tokens, target_retained = warmups[0]
        assert warmed_runner is runner
        assert tokens.shape == (1, 4)
        assert tokens.dtype == mx.int32
        assert target_retained is expected_retained
        assert output_refs[0]() is None

    def test_skips_encoder_profiling_when_multimodal_cannot_run(self) -> None:
        # No mm inputs and no explicit-positions requirement: an mm step can
        # never run, so the encoder pass must not inflate the profiled peak.
        adapter = SimpleNamespace(
            forward_ready=True,
            requires_explicit_positions=False,
            profile_features=Mock(return_value=["feat"]),
            encode_multimodal=Mock(),
        )
        runner = make_stub_runner(
            _multimodal_adapter=adapter, _supports_mm_inputs=False
        )

        assert runner._dummy_encoder_outputs() == []
        adapter.encode_multimodal.assert_not_called()

    def test_keeps_encoder_profiling_for_explicit_positions_adapter(self) -> None:
        adapter = SimpleNamespace(
            forward_ready=True,
            requires_explicit_positions=True,
            profile_features=lambda: ["feat"],
            encode_multimodal=lambda _features: [
                SimpleNamespace(
                    hidden_states=mx.zeros((2, 4)), deepstack_visual_embeds=None
                )
            ],
        )
        runner = make_stub_runner(
            _multimodal_adapter=adapter, _supports_mm_inputs=False
        )

        assert len(runner._dummy_encoder_outputs()) == 1


class TestPipelineGateSpecDecodeDerivation:
    """Runner-side capability derivation for the decode pipeline."""

    @pytest.fixture(autouse=True)
    def _enable_pipeline(self, monkeypatch) -> None:
        # Set explicitly so gate derivation stays deterministic regardless
        # of the flag's default.
        monkeypatch.setenv("VLLM_METAL_DECODE_PIPELINE", "1")

    def test_pipeline_flag_defaults_on(self, monkeypatch) -> None:
        # The kill switch defaults to enabled; "0" is the opt-out.
        monkeypatch.delenv("VLLM_METAL_DECODE_PIPELINE", raising=False)
        assert metal_envs.VLLM_METAL_DECODE_PIPELINE is True

    def _runner(self, drafter: object | None = None) -> mr.MetalModelRunner:
        runner = make_stub_runner()
        runner._drafter = drafter
        runner._paged_attention_runtime = object()
        return runner

    def _scheduler_output(
        self, scheduled_spec_decode_tokens: dict[str, list[int]]
    ) -> SchedulerOutput:
        return SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={},
            total_num_scheduled_tokens=0,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_spec_tokens_to_schedule=0,
        )

    def _cached_decode_output(self, req_id: str) -> SchedulerOutput:
        cached = CachedRequestData(
            req_ids=[req_id],
            new_token_ids=[[7]],
            new_block_ids=[None],
            num_computed_tokens=[1],
            num_output_tokens=[1],
        )
        return SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=cached,
            num_scheduled_tokens={req_id: 1},
            total_num_scheduled_tokens=1,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_spec_tokens_to_schedule=0,
        )

    def _native_random_decode_setup(self, runner, *, seed=None) -> SchedulerOutput:
        runner._request_states = {
            "r0": mr.RequestState(
                token_ids=[1, 7],
                prompt_len=1,
                sampling_params=SamplingParams(
                    temperature=0.7, top_k=20, top_p=0.95, seed=seed
                ),
                generator=None,
                generated_tokens=1,
            )
        }
        return self._cached_decode_output("r0")

    @pytest.mark.parametrize("seed", [None, 7])
    def test_native_random_decode_step_eligible_when_enabled(self, seed) -> None:
        # Arrange — a plain temperature/top-k/top-p decode step with the
        # native sampling capability enabled must defer like a greedy step.
        runner = self._runner(drafter=None)
        runner._native_sampling_enabled = True
        scheduler_output = self._native_random_decode_setup(runner, seed=seed)

        # Act
        decision = runner._evaluate_pipeline_gate(scheduler_output)

        # Assert
        assert decision.eligible is True
        assert decision.reason == "eligible"

    @pytest.mark.parametrize("seed", [None, 7])
    def test_native_random_decode_step_blocked_when_disabled(self, seed) -> None:
        # Arrange — same step shape with native sampling disabled keeps the
        # synchronous torch path.
        runner = self._runner(drafter=None)
        runner._native_sampling_enabled = False
        scheduler_output = self._native_random_decode_setup(runner, seed=seed)

        # Act
        decision = runner._evaluate_pipeline_gate(scheduler_output)

        # Assert
        assert decision.eligible is False
        assert decision.reason == "non-native sampling"

    @pytest.mark.parametrize("temperature", [0.0, 0.7])
    @pytest.mark.parametrize(
        ("token_ids", "expected_eligible", "expected_reason"),
        [
            ([1, 7], False, "non-native sampling"),
            ([1, 7, 8], True, "eligible"),
        ],
        ids=["min-tokens-pending", "min-tokens-reached"],
    )
    def test_min_tokens_blocks_pipeline_only_until_reached(
        self,
        temperature: float,
        token_ids: list[int],
        expected_eligible: bool,
        expected_reason: str,
    ) -> None:
        # Stop tokens stay masked on the torch sampler until the request
        # has generated min_tokens outputs.
        runner = self._runner(drafter=None)
        runner._native_sampling_enabled = True
        runner._request_states = {
            "r0": mr.RequestState(
                token_ids=token_ids,
                prompt_len=1,
                sampling_params=SamplingParams(
                    temperature=temperature, seed=7, min_tokens=2
                ),
                generator=None,
                generated_tokens=len(token_ids) - 1,
            )
        }
        scheduler_output = self._cached_decode_output("r0")

        decision = runner._evaluate_pipeline_gate(scheduler_output)

        assert decision.eligible is expected_eligible
        assert decision.reason == expected_reason

    @pytest.mark.parametrize("temperature", [0.0, 0.7])
    def test_logit_bias_blocks_pipeline(self, temperature: float) -> None:
        runner = self._runner(drafter=None)
        runner._native_sampling_enabled = True
        runner._request_states = {
            "r0": mr.RequestState(
                token_ids=[1, 7],
                prompt_len=1,
                sampling_params=SamplingParams(
                    temperature=temperature, seed=7, logit_bias={1: 5.0}
                ),
                generator=None,
                generated_tokens=1,
            )
        }

        decision = runner._evaluate_pipeline_gate(self._cached_decode_output("r0"))

        assert decision.eligible is False
        assert decision.reason == "non-native sampling"

    def test_clean_decode_step_is_eligible(self) -> None:
        # Arrange
        runner = self._runner(drafter=None)
        scheduler_output = self._scheduler_output({})

        # Act
        decision = runner._evaluate_pipeline_gate(scheduler_output)

        # Assert
        assert decision.eligible is True
        assert decision.reason == "eligible"

    @pytest.mark.parametrize("backend", ["mp", "ray", "external_launcher", None])
    def test_non_uniproc_executor_backend_disables_pipeline(self, backend) -> None:
        # Arrange — the pipeline's pending state assumes the in-process
        # uniproc executor; anything else takes the synchronous path.
        runner = self._runner(drafter=None)
        runner.vllm_config = SimpleNamespace(
            speculative_config=None,
            parallel_config=SimpleNamespace(distributed_executor_backend=backend),
        )
        scheduler_output = self._scheduler_output({})

        # Act
        decision = runner._evaluate_pipeline_gate(scheduler_output)

        # Assert
        assert decision.eligible is False
        assert decision.reason == "non-uniproc executor"

    def test_installed_drafter_disables_pipeline_for_whole_serve(self) -> None:
        # A configured drafter turns the pipeline off even on steps that
        # schedule no draft tokens — the honest stated limit of the feature.
        # Arrange
        runner = self._runner(drafter=object())
        scheduler_output = self._scheduler_output({})

        # Act
        decision = runner._evaluate_pipeline_gate(scheduler_output)

        # Assert
        assert decision.eligible is False
        assert decision.reason == "speculative decode"

    def test_active_spec_tokens_disable_pipeline_without_drafter(self) -> None:
        # Arrange — scheduler-driven drafts (e.g. ngram) with no drafter
        runner = self._runner(drafter=None)
        scheduler_output = self._scheduler_output({"req-0": [7, 9]})

        # Act
        decision = runner._evaluate_pipeline_gate(scheduler_output)

        # Assert
        assert decision.eligible is False
        assert decision.reason == "speculative decode"

    def test_configured_spec_decode_disables_pipeline_without_drafter(self) -> None:
        # A speculative_config alone must disable the pipeline — the
        # whole-serve exclusion is structural, not dependent on a drafter
        # having been installed or drafts being scheduled this step.
        # Arrange
        runner = self._runner(drafter=None)
        runner.vllm_config = SimpleNamespace(
            speculative_config=SimpleNamespace(method="ngram"),
            parallel_config=SimpleNamespace(distributed_executor_backend=None),
        )
        scheduler_output = self._scheduler_output({})

        # Act
        decision = runner._evaluate_pipeline_gate(scheduler_output)

        # Assert
        assert decision.eligible is False
        assert decision.reason == "speculative decode"


def _default_threshold(runner, step):
    runner.scheduler_config.long_prefill_token_threshold = 0


def _prefix_caching(runner, step):
    runner.vllm_config.cache_config.enable_prefix_caching = True


def _turboquant(runner, step):
    runner._paged_attention_runtime.kv_cache.turboquant = True


def _unsupported_runtime(runner, step):
    runner._paged_attention_runtime = ForwardOutputRuntimeStub([])


def _unsupported_cache(runner, step):
    runner._paged_attention_runtime.kv_cache = object()


def _single_key(runner, step):
    runner._paged_attention_runtime.kv_cache.key_caches = [mx.array(0)]


def _restart_prefill(runner, step):
    step.scheduled_cached_reqs.num_computed_tokens[0] = 0
    prompt = runner._request_states["p0"]
    prompt.prompt_len = 2
    prompt.token_ids = [10, 11]


def _replay_prefill(runner, step):
    runner._request_states["p0"].prompt_len = 6


def _second_prefill(runner, step):
    prompt = runner._request_states["p0"]
    runner._request_states["p1"] = replace(
        prompt, token_ids=prompt.token_ids.copy(), block_ids=[[2]]
    )
    runner._paged_request_seq_lens["p1"] = 6
    cached = step.scheduled_cached_reqs
    cached.req_ids.append("p1")
    cached.new_block_ids.append(None)
    cached.num_computed_tokens.append(6)
    cached.num_output_tokens.append(0)
    step.num_scheduled_tokens["p1"] = 2
    step.total_num_scheduled_tokens += 2


def _vlm(runner, step):
    runner._is_vlm = True


def _enable_mm_inputs(runner, step):
    runner._supports_mm_inputs = True


def _attach_mm_adapter(runner, step):
    runner._multimodal_adapter = Mock(requires_explicit_positions=False)


def _other_vlm(runner, step):
    runner.hybrid_runtime_plan = replace(runner.hybrid_runtime_plan, family=GDN_FAMILY)


def _partial_prompt(runner, step):
    step.num_scheduled_tokens["fresh"] = 1
    step.total_num_scheduled_tokens -= 1


def _multiple_prompts(runner, step):
    fresh = step.scheduled_new_reqs[0]
    step.scheduled_new_reqs.append(replace(fresh, req_id="fresh2"))
    step.num_scheduled_tokens["fresh2"] = 2
    step.total_num_scheduled_tokens += 2


def _awaiting_readmission(runner, step):
    runner._awaiting_readmission.add("fresh")


def _active_request(runner, step):
    runner._request_states["fresh"] = replace(runner._request_states["r0"])


def _resumed_request(runner, step):
    step.scheduled_new_reqs[0].prefill_token_ids = [2, 3, 4]
    step.num_scheduled_tokens["fresh"] = 3
    step.total_num_scheduled_tokens += 1


class TestDeferredDecodeSampleThreading:
    """Runner-side threading for the deferred (pipelined) sample path."""

    def _decode_state(self, req_id: str) -> mr.RequestState:
        return mr.RequestState(
            token_ids=[3, 9],
            prompt_len=1,
            sampling_params=SamplingParams(temperature=0.0),
            generator=None,
            generated_tokens=1,
        )

    def _paged_state(
        self, runner: mr.MetalModelRunner, decode_reqs, *, prefill_reqs=()
    ) -> mr._PagedForwardState:
        batch = mr._ExecutionBatch()
        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens={rid: 1 for rid, _ in decode_reqs},
            total_num_scheduled_tokens=len(decode_reqs),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_spec_tokens_to_schedule=0,
        )
        return mr._PagedForwardState(
            batch=batch,
            prefill_reqs=list(prefill_reqs),
            decode_reqs=list(decode_reqs),
            scheduler_output=scheduler_output,
            logits=mx.array([[[0.0, 10.0, 0.0, 0.0]] * len(decode_reqs)]),
            target_hidden_states=None,
            pooling_hidden_states=None,
            cu_seqlens=list(range(len(decode_reqs) + 1)),
            # Decode-only batch: one row per request, so selection is a no-op.
            logits_cu_seqlens=list(range(len(decode_reqs) + 1)),
            decode_segments=[],
            num_decode_tokens=len(decode_reqs),
            mm_prefill_deltas={},
        )

    def _random_decode_state(self) -> mr.RequestState:
        return mr.RequestState(
            token_ids=[3, 9],
            prompt_len=1,
            sampling_params=SamplingParams(temperature=0.7, top_k=1, top_p=1.0),
            generator=None,
            generated_tokens=1,
        )

    def test_sync_and_deferred_native_sampling_share_counter(self) -> None:
        """Sync/deferred transitions preserve RNG consumption and token ownership."""
        runner = make_stub_runner(model_args={"vocab_size": 4})
        runner._native_sampling_enabled = True
        expected_steps = 0
        runner._sampler = Mock(spec=Sampler)
        runner._sampler.forward.side_effect = Sampler().forward

        # 1. Synchronous prefill advances the native sampling counter.
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=False, reason="prefill-phase requests")
        )
        prefill = mr.PrefillRequest(
            req_id="r0",
            token_ids=[3],
            sampling_params=SamplingParams(temperature=0.7, top_k=1),
            block_ids=[[1]],
            generator=None,
            prompt_len=1,
            start_pos=0,
            full_prompt_token_ids=None,
        )
        paged_state = self._paged_state(runner, [], prefill_reqs=[prefill])
        output_idx = paged_state.batch.add_output("r0", [])
        paged_state.batch.paged_prefill_entries = [
            mr._PendingPrefillEntry(output_idx, prefill, "final")
        ]
        admit_prefill_request(runner, prefill)
        paged_state.scheduler_output.num_scheduled_tokens["r0"] = 1
        paged_state.scheduler_output.total_num_scheduled_tokens = 1
        runner._execute_model_state = paged_state._replace(
            logits=mx.array([[[0.0, 0.0, 10.0, 0.0]]]),
            cu_seqlens=[0, 1],
            logits_cu_seqlens=[0, 1],
        )
        result = runner.sample_tokens(grammar_output=None)

        expected_steps += 1
        assert runner._native_sampling_step == expected_steps
        runner._sampler.forward.assert_not_called()
        assert result.req_ids == ["r0"]
        assert result.sampled_token_ids == [[2]]
        state = runner._request_states["r0"]
        assert state.token_ids == [3, 2]

        # 2. Leave the deferred output pending until the mixed step's barrier.
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )
        runner._execute_model_state = self._paged_state(runner, [("r0", state)])
        deferred_output = runner.sample_tokens(grammar_output=None)

        expected_steps += 1
        assert runner._native_sampling_step == expected_steps
        assert isinstance(deferred_output, mr.MetalAsyncModelRunnerOutput)
        assert state.token_ids == [3, 2, mr.PENDING_TOKEN_PLACEHOLDER]
        assert runner._decode_pipeline.has_pending
        runner._sampler.forward.assert_not_called()

        # 3. execute_model calls begin_step before building the mixed forward.
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=False, reason="prefill-phase requests")
        )
        assert not runner._decode_pipeline.has_pending
        assert state.token_ids == [3, 2, 1]
        assert runner._native_sampling_step == expected_steps

        prefill = prefill._replace(
            req_id="p0",
            sampling_params=SamplingParams(
                temperature=0.7, top_k=1, presence_penalty=0.5
            ),
        )
        decode_reqs = [("r0", state)]
        paged_state = self._paged_state(runner, decode_reqs, prefill_reqs=[prefill])
        paged_state.batch.paged_decode_reqs = decode_reqs
        output_idx = paged_state.batch.add_output("p0", [])
        paged_state.batch.paged_prefill_entries = [
            mr._PendingPrefillEntry(output_idx, prefill, "final")
        ]
        admit_prefill_request(runner, prefill)
        paged_state.scheduler_output.num_scheduled_tokens["p0"] = 1
        paged_state.scheduler_output.total_num_scheduled_tokens = 2
        runner._execute_model_state = paged_state._replace(
            logits=mx.array([[[0.0, 10.0, 0.0, 0.0], [0.0, 0.0, 10.0, 0.0]]]),
            cu_seqlens=[0, 1, 2],
            logits_cu_seqlens=[0, 1, 2],
            decode_segments=(
                mr.PagedDecodeSegment(
                    req_id="r0",
                    input_token_ids=(state.token_ids[-1],),
                    start_row=0,
                    num_query_tokens=1,
                    draft_token_ids=(),
                    cache_start_pos=len(state.token_ids) - 1,
                    block_ids=((1,),),
                ),
            ),
        )
        result = runner.sample_tokens(grammar_output=None)

        expected_steps += 1
        assert runner._native_sampling_step == expected_steps
        runner._sampler.forward.assert_called_once()
        assert result.req_ids == ["p0", "r0"]
        assert result.sampled_token_ids == [[2], [1]]
        assert runner._request_states["p0"].token_ids == [3, 2]
        assert state.token_ids == [3, 2, 1, 1]

        # Consume the cached result before the next deferred submission.
        result = deferred_output.get_output()
        assert result.req_ids == ["r0"]
        assert result.sampled_token_ids == [[1]]
        assert state.token_ids == [3, 2, 1, 1]
        assert runner._native_sampling_step == expected_steps

        # 4. Deferred decode continues the same counter after the mixed step.
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )
        runner._execute_model_state = self._paged_state(runner, [("r0", state)])
        output = runner.sample_tokens(grammar_output=None)

        expected_steps += 1
        assert runner._native_sampling_step == expected_steps
        assert isinstance(output, mr.MetalAsyncModelRunnerOutput)
        assert state.token_ids == [3, 2, 1, 1, mr.PENDING_TOKEN_PLACEHOLDER]
        result = output.get_output()
        assert result.req_ids == ["r0"]
        assert result.sampled_token_ids == [[1]]
        assert state.token_ids == [3, 2, 1, 1, 1]
        assert runner._native_sampling_step == expected_steps
        runner._sampler.forward.assert_called_once()

    def test_deferred_random_step_samples_natively_and_backfills(self) -> None:
        # Arrange — top_k=1 pins the categorical draw to the argmax row, so
        # the backfilled value is deterministic while still exercising the
        # native random graph.
        runner = make_stub_runner(model_args={"vocab_size": 4})
        runner._native_sampling_enabled = True
        state = self._random_decode_state()
        runner._paged_request_seq_lens = {"r0": 1}
        runner._execute_model_state = self._paged_state(runner, [("r0", state)])
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )

        # Act — through the public seam the engine calls.
        output = runner.sample_tokens(grammar_output=None)
        result = output.get_output()

        # Assert — the counter advanced exactly once, the async backfill
        # resolved the placeholder, and top_k=1 pins the sampled value.
        assert isinstance(output, mr.MetalAsyncModelRunnerOutput)
        assert runner._native_sampling_step == 1
        assert state.token_ids[-1] == 1
        assert result.sampled_token_ids == [[1]]

    @pytest.mark.parametrize(
        ("seeds", "steps_per_call"),
        [((None, None), 1), ((7, 42), 0), ((7, None), 1)],
        ids=["unseeded", "seeded", "mixed"],
    )
    def test_deferred_random_samples_match_synchronous_seed_and_step(
        self, seeds: tuple[int | None, ...], steps_per_call: int
    ) -> None:
        """Deferred draws preserve both per-row positions and the shared counter."""
        streams = []
        for deferred in (False, True):
            runner = make_stub_runner(
                model_args={"vocab_size": 512},
                _native_sampling_enabled=True,
                _native_sampling_step=11,
            )
            decode_reqs = []
            for row, seed in enumerate(seeds):
                state = self._random_decode_state()
                state.sampling_params = SamplingParams(temperature=0.8, seed=seed)
                # Different row positions catch reuse of a batch-wide count.
                state.token_ids.extend([9] * row)
                state.generated_tokens += row
                decode_reqs.append((f"r{row}", state))
            tokens = []
            pending_output = None
            for step in range(8):
                runner._decode_pipeline.begin_step(
                    mr.PipelineGateDecision(eligible=deferred, reason="test")
                )
                paged_state = self._paged_state(runner, decode_reqs)._replace(
                    logits=mx.zeros((1, len(decode_reqs), 512))
                )
                paged_state.batch.paged_decode_reqs = paged_state.decode_reqs
                runner._execute_model_state = paged_state
                output = runner.sample_tokens(grammar_output=None)
                expected_steps = 11 + (step + 1) * steps_per_call
                assert runner._native_sampling_step == expected_steps
                for row, (_, state) in enumerate(decode_reqs):
                    assert state.generated_tokens == row + step + 2
                    assert (
                        state.generated_tokens
                        == len(state.token_ids) - state.prompt_len
                    )
                if deferred:
                    # The engine submits the next step before reading the last.
                    pending_output, output = output, pending_output
                    if output is None:
                        continue
                    output = output.get_output()
                assert runner._native_sampling_step == expected_steps
                tokens.append([ids[0] for ids in output.sampled_token_ids])
            if pending_output is not None:
                output = pending_output.get_output()
                tokens.append([ids[0] for ids in output.sampled_token_ids])
            assert runner._native_sampling_step == 11 + 8 * steps_per_call
            for row, (_, state) in enumerate(decode_reqs):
                assert state.token_ids[-8:] == [sampled[row] for sampled in tokens]
            streams.append(tokens)

        assert streams[0] == streams[1]
        assert len({row[0] for row in streams[0]}) > 1

    def test_submit_advances_bookkeeping_and_returns_async_output(self) -> None:
        # Arrange
        runner = make_stub_runner()
        state = self._decode_state("r0")
        runner._paged_request_seq_lens = {"r0": 1}
        runner._execute_model_state = self._paged_state(runner, [("r0", state)])
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )

        # Act
        output = runner._submit_deferred_decode_sample()

        # Assert — placeholder appended, counts advanced BEFORE resolve,
        # and the async output wrapper is the upstream-facing return type.
        assert isinstance(output, mr.MetalAsyncModelRunnerOutput)
        assert state.token_ids[-1] == mr.PENDING_TOKEN_PLACEHOLDER
        assert state.generated_tokens == 2
        assert runner._paged_request_seq_lens["r0"] == 2

    @pytest.mark.parametrize(("masked", "expected"), [(None, 1), (mx.array([1]), 0)])
    def test_resolve_backfills_the_submitted_token(self, masked, expected) -> None:
        # Arrange
        runner = make_stub_runner(_masked_token_ids=masked)
        state = self._decode_state("r0")
        runner._paged_request_seq_lens = {"r0": 1}
        runner._execute_model_state = self._paged_state(runner, [("r0", state)])
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )
        output = runner._submit_deferred_decode_sample()

        # Act — the wrapper's own resolution path fills the placeholder.
        result = output.get_output()

        # Assert
        assert state.token_ids[-1] == expected  # argmax of the logits row
        assert result.sampled_token_ids == [[expected]]

    def test_assembled_pending_tokens_reach_the_forward_input(
        self, monkeypatch
    ) -> None:
        # Step k defers its sample; step k+1's forward must consume the lazy
        # sampled tokens as its decode input (device gather) while the host
        # token list still ends in the placeholder.
        # Arrange
        runner = make_stub_runner(model=SimpleNamespace())
        runner.num_layers = 0
        state = self._decode_state("r0")
        runner._paged_request_seq_lens = {"r0": 1}
        runner._execute_model_state = self._paged_state(runner, [("r0", state)])
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )
        runner._submit_deferred_decode_sample()
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )
        captured: dict[str, object] = {}

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache, collect_hidden_states, logits_indices
            captured["input_ids"] = input_ids.tolist()
            return mr.TargetModelForwardOutput(
                logits=mx.zeros((1, 1, 4)), hidden_states=None
            )

        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)
        scheduler_output = self._paged_state(runner, [("r0", state)]).scheduler_output

        # Act
        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[],
            decode_reqs=[("r0", state)],
            scheduler_output=scheduler_output,
        )

        # Assert — argmax of step k's logits row is 1; the forward saw that
        # deferred value while the host list still holds the placeholder.
        assert captured["input_ids"] == [[1]]
        assert state.token_ids[-1] == mr.PENDING_TOKEN_PLACEHOLDER

    def test_reentrant_cached_request_blocks_next_gate(self, monkeypatch) -> None:
        # A cached request that was absent from the deferred step re-enters
        # on the next one; it has no pending row, so the gate must route the
        # step through the synchronous path instead of crashing assembly.
        # Arrange
        monkeypatch.setenv("VLLM_METAL_DECODE_PIPELINE", "1")
        runner = make_stub_runner()
        runner._paged_attention_runtime = SimpleNamespace(
            materialize_pending_state=lambda: None
        )
        state0 = self._decode_state("r0")
        state1 = self._decode_state("r1")
        runner._request_states = {"r0": state0, "r1": state1}
        runner._paged_request_seq_lens = {"r0": 1}
        runner._execute_model_state = self._paged_state(runner, [("r0", state0)])
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )
        runner._submit_deferred_decode_sample()
        cached = CachedRequestData(
            req_ids=["r0", "r1"],
            new_token_ids=[[7], [7]],
            new_block_ids=[None, None],
            num_computed_tokens=[2, 2],
            num_output_tokens=[2, 2],
        )
        scheduler_output = SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=cached,
            num_scheduled_tokens={"r0": 1, "r1": 1},
            total_num_scheduled_tokens=2,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_spec_tokens_to_schedule=0,
        )

        # Act
        decision = runner._evaluate_pipeline_gate(scheduler_output)

        # Assert
        assert decision.eligible is False
        assert decision.reason == "cached request without a pending row"

    def test_sample_tokens_routes_eligible_step_to_deferred_submit(self) -> None:
        # The public engine seam: an eligible step's sample_tokens call must
        # return the deferred async output, not a synchronous one.
        # Arrange
        runner = make_stub_runner()
        state = self._decode_state("r0")
        runner._paged_request_seq_lens = {"r0": 1}
        runner._execute_model_state = self._paged_state(runner, [("r0", state)])
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )

        # Act
        output = runner.sample_tokens(None)

        # Assert
        assert isinstance(output, mr.MetalAsyncModelRunnerOutput)

    def test_sample_tokens_routes_ineligible_step_to_synchronous_path(
        self, monkeypatch
    ) -> None:
        # Arrange
        runner = make_stub_runner()
        state = self._decode_state("r0")
        runner._execute_model_state = self._paged_state(runner, [("r0", state)])
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=False, reason="prefill-phase requests")
        )
        calls: list[str] = []
        paged_state = runner._execute_model_state

        def fake_sample_paged_batch(grammar_output=None):
            calls.append("sync")
            return mr._ExecutionBatch(), paged_state.scheduler_output

        def unexpected_deferred_submit():
            raise AssertionError("ineligible step must not defer its sample")

        monkeypatch.setattr(runner, "_sample_paged_batch", fake_sample_paged_batch)
        monkeypatch.setattr(
            runner, "_submit_deferred_decode_sample", unexpected_deferred_submit
        )

        # Act
        output = runner.sample_tokens(None)

        # Assert
        assert calls == ["sync"]
        assert isinstance(output, ModelRunnerOutput)

    def test_sample_tokens_rejects_grammar_output_on_eligible_step(self) -> None:
        # Arrange — the gate blocks structured-output steps, so a grammar
        # bitmask arriving on an eligible step is a desync, not a fallback.
        runner = make_stub_runner()
        state = self._decode_state("r0")
        runner._paged_request_seq_lens = {"r0": 1}
        runner._execute_model_state = self._paged_state(runner, [("r0", state)])
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )
        grammar_output = GrammarOutput(
            structured_output_request_ids=[], grammar_bitmask=None
        )

        # Act / Assert
        with pytest.raises(RuntimeError, match="gate must block structured-output"):
            runner.sample_tokens(grammar_output)

    def test_execute_model_gates_pipeline_before_any_state_mutation(
        self, monkeypatch
    ) -> None:
        # begin_step must run before the first runner-owned mutation
        # (encoder-output free), so an ineligible step drains the pending
        # deferred sample before any state changes underneath it.
        # Arrange
        runner = make_stub_runner()
        events: list[str] = []
        monkeypatch.setattr(
            runner._decode_pipeline,
            "begin_step",
            lambda decision: events.append("begin_step"),
        )

        class _StopError(Exception):
            pass

        def record_free(mm_hashes):
            events.append("free_encoder_outputs")
            raise _StopError

        monkeypatch.setattr(runner, "_free_encoder_outputs", record_free)
        scheduler_output = self._paged_state(runner, []).scheduler_output

        # Act
        with pytest.raises(_StopError):
            runner.execute_model(scheduler_output)

        # Assert
        assert events == ["begin_step", "free_encoder_outputs"]

    def test_finished_request_between_steps_backfills_evicted_state(self) -> None:
        # A request that finishes (and is evicted) between submit and resolve
        # still receives its token through the direct state reference, the
        # next step's assembly gathers only the surviving row, and the
        # runner's dicts are not re-populated for the evicted request.
        # Arrange
        runner = make_stub_runner()
        state0 = self._decode_state("r0")
        state1 = self._decode_state("r1")
        runner._request_states = {"r0": state0, "r1": state1}
        runner._paged_request_seq_lens = {"r0": 1, "r1": 1}
        runner._execute_model_state = self._paged_state(
            runner, [("r0", state0), ("r1", state1)]
        )
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )
        output = runner._submit_deferred_decode_sample()
        del runner._request_states["r0"]
        del runner._paged_request_seq_lens["r0"]
        surviving_segment = PagedDecodeSegment(
            req_id="r1",
            input_token_ids=(mr.PENDING_TOKEN_PLACEHOLDER,),
            start_row=0,
            num_query_tokens=1,
            draft_token_ids=(),
            cache_start_pos=2,
            block_ids=((0,),),
        )
        runner._decode_pipeline.begin_step(
            mr.PipelineGateDecision(eligible=True, reason="eligible")
        )

        # Act
        input_ids = runner._decode_pipeline.assemble_decode_input_ids(
            [surviving_segment]
        )
        result = output.get_output()

        # Assert
        assert input_ids is not None
        assert input_ids.tolist() == [[1]]  # r1's row only (argmax of its logits)
        assert state0.token_ids[-1] == 1  # evicted state backfilled by reference
        assert state1.token_ids[-1] == 1
        assert result.sampled_token_ids == [[1], [1]]
        assert "r0" not in runner._request_states
        assert "r0" not in runner._paged_request_seq_lens

    def test_preemption_drains_pending_sample_before_readmission(self, monkeypatch):
        """A late token belongs to the old step, not the readmitted history."""
        runner = make_stub_runner(_paged_attention_runtime=ForwardOutputRuntimeStub([]))
        state = self._decode_state("r0")
        runner._request_states["r0"] = state
        runner._execute_model_state = self._paged_state(runner, [("r0", state)])
        runner._decode_pipeline.begin_step(mr.PipelineGateDecision(True, "eligible"))
        pending = runner._submit_deferred_decode_sample()
        assert state.token_ids[-1] == mr.PENDING_TOKEN_PLACEHOLDER

        preempt = self._paged_state(runner, []).scheduler_output
        preempt.preempted_req_ids = {"r0"}
        runner.execute_model(preempt)

        assert state.token_ids == [3, 9, 1]
        assert runner._request_states["r0"] is state
        forward = Mock()
        monkeypatch.setattr(runner, "_start_paged_forward", forward)
        readmit = self._paged_state(runner, []).scheduler_output
        readmit.scheduled_new_reqs = [
            NewRequestData(
                req_id="r0",
                prompt_token_ids=[3],
                prefill_token_ids=[3, 9],
                mm_features=[],
                sampling_params=state.sampling_params,
                pooling_params=None,
                block_ids=([1],),
                num_computed_tokens=0,
                lora_request=None,
            )
        ]
        readmit.num_scheduled_tokens = {"r0": 2}
        readmit.total_num_scheduled_tokens = 2
        runner.execute_model(readmit)

        assert forward.call_args.args[1][0].token_ids == [3, 9]
        assert pending.get_output().sampled_token_ids == [[1]]
        assert runner._request_states["r0"].token_ids == [3, 9]
        assert runner._request_states["r0"] is not state

    def _mixed_step(self, offset: int) -> SchedulerOutput:
        step = SchedulerOutput.make_empty()
        step.scheduled_cached_reqs = CachedRequestData(
            req_ids=["p0", "r0"],
            new_block_ids=[None, None],
            new_token_ids=[],
            num_computed_tokens=[offset, offset // 2],
            num_output_tokens=[0, offset // 2],
        )
        step.num_scheduled_tokens = {"p0": 2, "r0": 1}
        step.total_num_scheduled_tokens = 3
        return step

    @pytest.fixture
    def mixed_runner(self, monkeypatch):
        monkeypatch.setenv("VLLM_METAL_DECODE_PIPELINE", "1")
        monkeypatch.setenv("VLLM_METAL_MIXED_DECODE_PIPELINE", "1")
        decode = self._decode_state("r0")
        decode.block_ids = [[0]]
        prompt = mr.RequestState(
            token_ids=list(range(10, 18)),
            prompt_len=8,
            sampling_params=SamplingParams(temperature=0),
            block_ids=[[1]],
        )
        runtime = Mock(spec=SDPAPagedAttentionRuntime)
        runtime.needs_step_context.return_value = False
        runtime.kv_cache = Mock(
            spec=MetalPagedKVCache,
            turboquant=False,
            key_caches=[mx.array(i) for i in range(16)],
        )
        return make_stub_runner(
            model_args={"vocab_size": 4},
            scheduler_config=SimpleNamespace(long_prefill_token_threshold=2),
            _native_sampling_enabled=True,
            _paged_attention_runtime=runtime,
            _request_states={"p0": prompt, "r0": decode},
            _paged_request_seq_lens={"p0": 2, "r0": 1},
            num_layers=0,
        )

    @pytest.fixture
    def mixed_gdn_plan(self):
        return make_gdn_hybrid_plan(
            4,
            [1, 3],
            conv_kernel_dim=2,
            conv_dim=4,
            num_v_heads=1,
            value_head_dim=4,
            key_head_dim=32,
        )

    @pytest.fixture
    def mixed_gdn_runner(self, mixed_runner, mixed_gdn_plan):
        runner = mixed_runner
        runtime = HybridPagedAttentionRuntime(
            hybrid_plan=mixed_gdn_plan, dtype=mx.float32
        )
        initialize_hybrid_runtime(runtime, 8, block_size=8)
        runner.hybrid_runtime_plan = mixed_gdn_plan
        runner.install_paged_attention_runtime(runtime)
        runner._state_block_ids_by_req = {"p0": [[5]], "r0": [[4]]}
        return runner

    @pytest.fixture
    def qwen4_text_runner(self, mixed_runner, mixed_gdn_plan):
        mixed_runner._is_vlm = True
        mixed_runner._supports_mm_inputs = False
        mixed_runner.hybrid_runtime_plan = replace(mixed_gdn_plan, family=QWEN4_FAMILY)
        return mixed_runner

    @pytest.mark.parametrize(("offset", "bounded"), [(2, True), (6, False), (6, True)])
    def test_qsa_waits_only_when_a_bounded_prompt_completes(
        self, qwen4_text_runner, monkeypatch, offset, bounded
    ):
        runner = qwen4_text_runner
        runner.scheduler_config.long_prefill_token_threshold = 0
        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **k: None)
        chunk = SimpleNamespace(evaluate=bounded)
        group = SimpleNamespace(chunks=(chunk,))
        plan = SimpleNamespace(score_batches=(group,))
        monkeypatch.setattr(
            mr, "get_context", lambda: SimpleNamespace(qsa_step_plan=plan)
        )
        logits = mx.eye(4)[mx.array([1, 0, 3])][None, :, :]
        monkeypatch.setattr(
            runner,
            "_target_forward",
            lambda *a, **k: mr.TargetModelForwardOutput(logits=logits),
        )
        runner.execute_model(self._mixed_step(offset))
        # No previous submission to drain. Record only the wait before
        # get_output resolves the device tokens into the host output slots.
        wait = Mock(wraps=mx.eval)
        monkeypatch.setattr(mx, "eval", wait)
        pending = runner.sample_tokens(None)
        assert isinstance(pending, mr.MetalAsyncModelRunnerOutput)
        assert wait.called == (bounded and offset == 6)
        assert pending.get_output().sampled_token_ids == [
            [3] if offset == 6 else [],
            [1],
        ]

    @pytest.mark.parametrize(
        ("offset", "wait_index", "finish"),
        [(8, None, False), (10, 0, False), (68, 14, False), (70, None, True)],
    )
    def test_mixed_plan_at_wait_boundaries(
        self, mixed_runner, offset, wait_index, finish
    ):
        prompt = mixed_runner._request_states["p0"]
        prompt.prompt_len = 72
        prompt.token_ids = list(range(prompt.prompt_len))
        step = self._mixed_step(offset)
        decision = mixed_runner._evaluate_pipeline_gate(step)
        assert decision.eligible and decision.mixed_plan is not None
        assert decision.mixed_plan.wait_index == wait_index
        assert decision.mixed_plan.finish_prefill is finish

    def test_rejected_step_discards_mixed_plan(self, mixed_runner):
        step = self._mixed_step(2)
        assert mixed_runner._evaluate_pipeline_gate(step).mixed_plan is not None
        step.preempted_req_ids = {"other"}
        decision = mixed_runner._evaluate_pipeline_gate(step)
        assert not decision.eligible
        assert decision.mixed_plan is None

    def test_mixed_prefill_waits_progressively_and_keeps_sample_order(
        self, mixed_runner, monkeypatch
    ):
        runner = mixed_runner
        prompt = runner._request_states["p0"]
        # Start outside the progressive wait window, then enter it.
        prompt.prompt_len = 72
        prompt.token_ids = list(range(prompt.prompt_len))
        cache = runner._paged_attention_runtime.kv_cache
        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **kw: None)
        logits = mx.eye(4)[mx.array([1, 0, 3])][None, :, :]

        def forward(*args, **kwargs):
            # KV writes can replace every handle. Only a post-forward
            # lookup will wait on the new arrays recorded by observe().
            cache.key_caches = [mx.array(i) for i in range(len(cache.key_caches))]
            return mr.TargetModelForwardOutput(logits=logits)

        monkeypatch.setattr(runner, "_target_forward", forward)
        waited = []
        evaluate = mx.eval

        def observe(*arrays):
            for value in arrays:
                waited.extend(
                    i for i, key in enumerate(cache.key_caches) if value is key
                )
            return evaluate(*arrays)

        wait = Mock(side_effect=observe)
        monkeypatch.setattr(mx, "eval", wait)
        previous = None
        for offset in range(2, prompt.prompt_len, 2):
            runner.execute_model(self._mixed_step(offset))
            final = offset + 2 == prompt.prompt_len
            if final:
                # Isolate the wait on the completing sample from the
                # mandatory resolution of the preceding sample.
                assert previous.get_output().sampled_token_ids == [[], [1]]
                previous = None
                wait.reset_mock()
            current = runner.sample_tokens(None)
            assert isinstance(current, mr.MetalAsyncModelRunnerOutput)
            if offset == 2:
                assert not waited
            if previous is not None:
                assert previous.get_output().sampled_token_ids == [[], [1]]
            previous = current
        assert wait.called
        assert previous.get_output().sampled_token_ids == [[3], [1]]
        assert waited == sorted(waited)
        assert len(set(waited)) > 1

    def test_mixed_prefill_reports_lost_wait_layer(self, mixed_runner, monkeypatch):
        runner = mixed_runner
        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **kw: None)

        def forward(*args, **kwargs):
            runner._paged_attention_runtime.kv_cache.key_caches = []
            return mr.TargetModelForwardOutput(logits=mx.zeros((1, 3, 4)))

        monkeypatch.setattr(runner, "_target_forward", forward)
        with pytest.raises(RuntimeError, match="lost KV wait layer"):
            runner.execute_model(self._mixed_step(2))

    @pytest.mark.parametrize(
        ("configure", "expected"),
        [
            (_default_threshold, [[3], [1]]),
            (_prefix_caching, [[3], [1]]),
            (_turboquant, [[3], [1]]),
            (_unsupported_runtime, [[3], [1]]),
            (_unsupported_cache, [[3], [1]]),
            (_single_key, [[3], [1]]),
            (_restart_prefill, [[3], [1]]),
            (_replay_prefill, [[3], [1]]),
            (_second_prefill, [[3], [2], [1]]),
        ],
    )
    def test_mixed_prefill_without_progressive_sync_samples_synchronously(
        self, mixed_runner, monkeypatch, configure, expected
    ):
        runner = mixed_runner
        step = self._mixed_step(6)
        configure(runner, step)
        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **kw: None)
        monkeypatch.setattr(
            runner,
            "_target_forward",
            lambda *a, **kw: mr.TargetModelForwardOutput(
                logits=mx.eye(4)[
                    mx.array([1, 0, 3, 0, 2][: step.total_num_scheduled_tokens])
                ][None, :, :]
            ),
        )
        runner.execute_model(step)
        result = runner.sample_tokens(None)
        assert isinstance(result, ModelRunnerOutput)
        assert result.sampled_token_ids == expected

    def test_mixed_decode_preserves_rows_until_prompt_completion(
        self, mixed_runner, monkeypatch
    ):
        runner = mixed_runner
        inputs = []

        def forward(input_ids, **kwargs):
            inputs.append(input_ids)
            if len(inputs) == 4:
                return mr.TargetModelForwardOutput(
                    logits=mx.array([[[0.0, 0, 1, 0], [0, 1, 0, 0]]])
                )
            # A different decode winner on each step catches a stale backfill.
            decode_logits = [0.0] * 4
            decode_logits[len(inputs)] = 1.0
            return mr.TargetModelForwardOutput(
                logits=mx.array(
                    [[decode_logits, [0, 0, 0, 1], [0, 1, 0, 0]]], dtype=mx.float32
                )
            )

        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_target_forward", forward)
        pending = []
        for offset in (2, 4):
            runner.execute_model(self._mixed_step(offset))
            output = runner.sample_tokens(None)
            assert isinstance(output, mr.MetalAsyncModelRunnerOutput)
            pending.append(output)
            assert runner._paged_request_seq_lens["p0"] == offset + 2
            assert runner._request_states["p0"].generated_tokens == 0

        assert pending[0].get_output().sampled_token_ids == [[], [1]]
        runner.execute_model(self._mixed_step(6))
        final = runner.sample_tokens(None)
        assert isinstance(final, mr.MetalAsyncModelRunnerOutput)
        assert pending[1].get_output().sampled_token_ids == [[], [2]]
        assert runner._paged_request_seq_lens == {"p0": 8, "r0": 4}
        # The next decode swaps the packed order before the engine drains final.
        step = self._mixed_step(8)
        step.num_scheduled_tokens["p0"] = 1
        step.total_num_scheduled_tokens = 2
        runner.execute_model(step)
        assert runner._decode_pipeline.mixed_plan is None
        decode = runner.sample_tokens(None)
        assert isinstance(decode, mr.MetalAsyncModelRunnerOutput)
        result = final.get_output()
        assert result.req_ids == ["p0", "r0"]
        assert result.sampled_token_ids == [[1], [3]]
        assert decode.get_output().sampled_token_ids == [[2], [1]]
        assert [x.tolist()[0] for x in inputs] == [
            [9, 12, 13],
            [1, 14, 15],
            [2, 16, 17],
            [1, 3],
        ]
        assert runner._request_states["r0"].token_ids == [3, 9, 1, 2, 3, 1]
        assert runner._request_states["p0"].token_ids == [*range(10, 18), 1, 2]
        assert runner._paged_request_seq_lens == {"p0": 9, "r0": 5}

    @pytest.mark.parametrize(
        ("finished", "preempted", "history"),
        [
            pytest.param({"p0"}, set(), [7, 8], id="finished"),
            pytest.param(set(), {"p0"}, list(range(10, 18)), id="preempted"),
        ],
    )
    def test_mixed_completion_drains_before_request_reuse(
        self, mixed_runner, monkeypatch, finished, preempted, history
    ):
        runner = mixed_runner
        old = runner._request_states["p0"]
        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **kw: None)
        monkeypatch.setattr(
            runner,
            "_target_forward",
            lambda *a, **kw: mr.TargetModelForwardOutput(
                logits=mx.eye(4)[mx.array([1, 0, 3])][None, :, :]
            ),
        )
        runner.execute_model(self._mixed_step(6))
        pending = runner.sample_tokens(None)
        assert isinstance(pending, mr.MetalAsyncModelRunnerOutput)
        assert old.token_ids[-1] == mr.PENDING_TOKEN_PLACEHOLDER

        step = SchedulerOutput.make_empty()
        step.finished_req_ids = finished
        step.preempted_req_ids = preempted
        runner.execute_model(step)
        replacement = runner._admit_request(
            NewRequestData(
                req_id="p0",
                prompt_token_ids=history,
                prefill_token_ids=history,
                mm_features=[],
                sampling_params=old.sampling_params,
                pooling_params=None,
                block_ids=([2],),
                num_computed_tokens=0,
                lora_request=None,
            )
        )
        assert pending.get_output().sampled_token_ids == [[3], [1]]
        assert old.token_ids[-1] == 3
        assert replacement.token_ids == history
        assert replacement.generated_tokens == 0
        assert "p0" not in runner._paged_request_seq_lens

    @pytest.mark.parametrize("selective", [False, True])
    def test_synchronous_prefill_keeps_sparse_slots_and_replayed_history(
        self, mixed_runner, monkeypatch, selective
    ):
        runner = mixed_runner
        runner._masked_token_ids = mx.array([0])
        step = self._mixed_step(4)
        # p0 stays intermediate. The readmitted p1 replays two generated IDs.
        runner._request_states["p1"] = mr.RequestState(
            token_ids=[10, 11, 12, 13],
            prompt_len=2,
            sampling_params=SamplingParams(temperature=0),
            block_ids=[[2]],
        )
        runner._paged_request_seq_lens["p1"] = 2
        step.scheduled_cached_reqs = CachedRequestData(
            req_ids=["p0", "r0", "p1"],
            new_block_ids=[None] * 3,
            new_token_ids=[],
            num_computed_tokens=[4, 2, 2],
            num_output_tokens=[0, 2, 2],
        )
        step.num_scheduled_tokens["p1"] = 2
        step.total_num_scheduled_tokens = 5

        def forward(input_ids, *, logits_indices=None, **kwargs):
            if input_ids.shape[1] == 3:
                logits = mx.eye(4)[mx.array([2, 0, 0])]
            else:
                assert input_ids[0, 0].item() == 2
                logits = mx.eye(4)[mx.array([1, 0, 2, 0, 3])]
            logits[:, 0] = 2  # Both emitting rows must mask their top logit.
            if logits_indices is not None:
                logits = logits[logits_indices]
            return mr.TargetModelForwardOutput(logits=logits[None, :, :])

        monkeypatch.setattr(mr, "prepare_grouped", lambda *args, **kwargs: None)
        monkeypatch.setattr(runner, "_selective_logits_supported", selective)
        monkeypatch.setattr(runner, "_target_forward", forward)
        # The replay must drain the previous sample before building inputs.
        runner.execute_model(self._mixed_step(2))
        previous = runner.sample_tokens(None)
        assert isinstance(previous, mr.MetalAsyncModelRunnerOutput)
        runner.execute_model(step)
        assert previous.get_output().sampled_token_ids == [[], [2]]
        result = runner.sample_tokens(None)
        assert isinstance(result, ModelRunnerOutput)
        assert runner._request_states["p1"].generated_tokens == 3
        assert result.req_ids == ["p0", "p1", "r0"]
        assert result.sampled_token_ids == [[], [3], [1]]
        assert runner._request_states["p1"].token_ids == [10, 11, 12, 13, 3]
        assert runner._paged_request_seq_lens == {"p0": 6, "p1": 4, "r0": 3}

    @pytest.mark.parametrize("offset", [2, 6])
    @pytest.mark.parametrize(
        "params",
        [
            SamplingParams(temperature=0.7),
            SamplingParams(temperature=0, logprobs=2),
            SamplingParams(temperature=0, min_tokens=2, stop_token_ids=[3]),
        ],
    )
    def test_mixed_prefill_requires_native_greedy_prompt(
        self, mixed_runner, offset, params
    ):
        mixed_runner._request_states["p0"].sampling_params = params
        assert not mixed_runner._evaluate_pipeline_gate(
            self._mixed_step(offset)
        ).eligible

    @pytest.mark.parametrize("offset", [2, 6])
    @pytest.mark.parametrize(
        "configure",
        [_prefix_caching, _enable_mm_inputs, _attach_mm_adapter, _other_vlm],
    )
    def test_qwen4_mixed_requires_adapter_free_text(
        self, qwen4_text_runner, offset, configure
    ):
        runner = qwen4_text_runner
        step = self._mixed_step(offset)
        decision = runner._evaluate_pipeline_gate(step)
        assert decision.eligible and decision.mixed_plan is not None
        assert decision.mixed_plan.wait_index is None
        assert not decision.mixed_plan.finish_prefill
        configure(runner, step)
        assert not runner._evaluate_pipeline_gate(step).eligible

    @pytest.fixture
    def pending_mixed_prompt(self, mixed_runner, monkeypatch):
        runner = mixed_runner
        runner.vllm_config.cache_config.enable_prefix_caching = False
        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **kw: None)

        def forward(input_ids, **kwargs):
            winners = [1, 0, 0] if input_ids.shape[1] == 3 else [2, 0, 3, 0, 0]
            return mr.TargetModelForwardOutput(
                logits=mx.eye(4)[mx.array(winners)][None, :, :]
            )

        monkeypatch.setattr(runner, "_target_forward", forward)
        step = self._mixed_step(4)
        fresh = NewRequestData(
            req_id="fresh",
            prompt_token_ids=[2, 3],
            prefill_token_ids=[2, 3],
            mm_features=[],
            sampling_params=SamplingParams(temperature=0),
            pooling_params=None,
            block_ids=([2],),
            num_computed_tokens=0,
            lora_request=None,
        )
        step.scheduled_new_reqs = [fresh]
        step.num_scheduled_tokens["fresh"] = 2
        step.total_num_scheduled_tokens += 2
        assert not runner._evaluate_pipeline_gate(step).eligible
        runner.execute_model(self._mixed_step(2))
        previous = runner.sample_tokens(None)
        return step, previous

    @pytest.mark.parametrize(
        "configure",
        [
            _partial_prompt,
            _prefix_caching,
            _vlm,
            _multiple_prompts,
            _awaiting_readmission,
            _active_request,
            _resumed_request,
        ],
    )
    def test_mixed_decode_rejects_unsupported_admission(
        self, mixed_runner, pending_mixed_prompt, configure
    ):
        step, previous = pending_mixed_prompt
        configure(mixed_runner, step)
        assert not mixed_runner._evaluate_pipeline_gate(step).eligible
        assert previous.get_output().sampled_token_ids == [[], [1]]

    @pytest.mark.parametrize(
        "changes",
        [
            pytest.param({"num_computed_tokens": 1}, id="replay"),
            pytest.param(
                {"sampling_params": SamplingParams(temperature=0, prompt_logprobs=1)},
                id="logprobs",
            ),
            pytest.param({"prompt_embeds": Mock()}, id="multimodal"),
            pytest.param({"prompt_is_token_ids": [True, True]}, id="token-mask"),
            pytest.param(
                {"sampling_params": SamplingParams(temperature=0.8)}, id="random"
            ),
            pytest.param({"lora_request": Mock()}, id="lora"),
            pytest.param({"mm_features": [Mock()]}, id="media"),
            pytest.param({"pooling_params": Mock()}, id="pooling"),
        ],
    )
    def test_mixed_decode_rejects_unsupported_new_prompt(
        self, mixed_runner, pending_mixed_prompt, changes
    ):
        step, previous = pending_mixed_prompt
        step.scheduled_new_reqs[0] = replace(step.scheduled_new_reqs[0], **changes)
        assert not mixed_runner._evaluate_pipeline_gate(step).eligible
        assert previous.get_output().sampled_token_ids == [[], [1]]

    def test_mixed_decode_can_admit_one_complete_plain_prompt(
        self, mixed_runner, pending_mixed_prompt
    ):
        runner = mixed_runner
        step, previous = pending_mixed_prompt
        runner.execute_model(step)
        plan = runner._decode_pipeline.mixed_plan
        assert plan is not None and not plan.finish_prefill
        assert plan.wait_index == 14
        current = runner.sample_tokens(None)
        assert isinstance(current, mr.MetalAsyncModelRunnerOutput)
        assert previous.get_output().sampled_token_ids == [[], [1]]
        output = current.get_output()
        assert dict(zip(output.req_ids, output.sampled_token_ids, strict=True)) == {
            "fresh": [3],
            "p0": [],
            "r0": [2],
        }
        assert runner._request_states["fresh"].token_ids == [2, 3, 3]

    @pytest.fixture
    def pending_gdn_release(self, mixed_gdn_runner, monkeypatch):
        runner = mixed_gdn_runner
        runtime = runner._paged_attention_runtime
        cache = runtime.state_caches[0]
        runner._request_states["gone"] = self._decode_state("gone")
        runner._state_block_ids_by_req["gone"] = [[3]]
        # Slot 3 is about to be recycled. Slot 4 still belongs to r0.
        cache.set_pending_conv_state(
            0, [3, 4], mx.full((2, 1, 4), 7, dtype=cache.conv_states[0].dtype)
        )
        cache.set_pending_recurrent_state(
            0, [3, 4], mx.full((2, 1, 4, 32), 9, dtype=mx.float32)
        )

        pending_at_forward = []

        def forward(input_ids, **kwargs):
            pending_at_forward.append(
                (cache.has_pending_conv_state(0), cache.has_pending_recurrent_state(0))
            )
            return mr.TargetModelForwardOutput(
                logits=mx.eye(4)[mx.array([1, 0, 3])][None, :, :]
            )

        monkeypatch.setattr(runner, "_target_forward", forward)
        return pending_at_forward

    def test_finished_gdn_flushes_before_mixed_forward(
        self, mixed_gdn_runner, pending_gdn_release
    ):
        step = self._mixed_step(2)
        step.finished_req_ids = {"gone"}
        mixed_gdn_runner.execute_model(step)
        assert pending_gdn_release == [(False, False)]
        result = mixed_gdn_runner.sample_tokens(None)
        assert isinstance(result, mr.MetalAsyncModelRunnerOutput)
        assert result.get_output().sampled_token_ids == [[], [1]]
        self._assert_gdn_slot_reuse(mixed_gdn_runner)

    def test_preempted_gdn_releases_synchronously(
        self, mixed_gdn_runner, pending_gdn_release
    ):
        step = self._mixed_step(2)
        step.preempted_req_ids = {"gone"}
        mixed_gdn_runner.execute_model(step)
        result = mixed_gdn_runner.sample_tokens(None)
        assert isinstance(result, ModelRunnerOutput)
        assert result.sampled_token_ids == [[], [1]]
        self._assert_gdn_slot_reuse(mixed_gdn_runner)

    def _assert_gdn_slot_reuse(self, runner):
        runtime = runner._paged_attention_runtime
        cache = runtime.state_caches[0]
        assert not cache.has_pending_conv_state(0)
        assert not cache.has_pending_recurrent_state(0)
        for array, value in ((cache.conv_states[0], 7), (cache.recurrent_states[0], 9)):
            np.testing.assert_array_equal(np.array(array[3]), value)

        runtime.populate_step_context(
            req_ids=["fresh", "r0"],
            ctx=PagedAttentionContext(slot_mapping=[]),
            state_block_ids=[[[3]], [[4]]],
            step_positions=[(0, 2), (2, 1)],
        )
        for array, value in ((cache.conv_states[0], 7), (cache.recurrent_states[0], 9)):
            np.testing.assert_array_equal(np.array(array[3]), 0)
            np.testing.assert_array_equal(np.array(array[4]), value)

    @pytest.mark.parametrize(
        "configure", [_prefix_caching, _default_threshold, _turboquant]
    )
    def test_mixed_gdn_requires_progressive_sync(self, mixed_gdn_runner, configure):
        runner = mixed_gdn_runner
        step = self._mixed_step(6)
        assert runner._evaluate_pipeline_gate(step).eligible
        configure(runner, step)
        assert not runner._evaluate_pipeline_gate(step).eligible

    @pytest.mark.parametrize(
        "flag", ["VLLM_METAL_DECODE_PIPELINE", "VLLM_METAL_MIXED_DECODE_PIPELINE"]
    )
    def test_mixed_decode_requires_both_flags(self, mixed_runner, monkeypatch, flag):
        monkeypatch.setenv(flag, "0")
        assert not mixed_runner._evaluate_pipeline_gate(self._mixed_step(2)).eligible

    @pytest.mark.parametrize(
        ("req_id", "changes"),
        [
            pytest.param(
                "r0",
                {"sampling_params": SamplingParams(temperature=0, logprobs=2)},
                id="logprobs",
            ),
            pytest.param(
                "r0", {"sampling_params": SamplingParams(temperature=0.7)}, id="random"
            ),
            pytest.param("r0", {"lora_id": 1}, id="lora"),
            pytest.param("p0", {"mrope_position_delta": 0}, id="mrope"),
            pytest.param(
                "p0", {"token_ids": [10, 11, 12], "prompt_len": 3}, id="overrun"
            ),
        ],
    )
    def test_unsupported_mixed_decode_stays_synchronous(
        self, mixed_runner, req_id, changes
    ):
        states = mixed_runner._request_states
        states[req_id] = replace(states[req_id], **changes)
        assert not mixed_runner._evaluate_pipeline_gate(self._mixed_step(2)).eligible

    def test_mixed_decode_rejects_kv_transfer(self, mixed_runner, monkeypatch):
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: True)
        assert not mixed_runner._evaluate_pipeline_gate(self._mixed_step(2)).eligible

    def test_mixed_decode_rejects_prompt_logprobs(self, mixed_runner):
        mixed_runner._prompt_logprobs_tracker.register("p0", 1)
        assert not mixed_runner._evaluate_pipeline_gate(self._mixed_step(2)).eligible

    def test_mixed_decode_rejects_unsupported_hybrid(self, mixed_runner):
        mixed_runner.hybrid_runtime_plan = make_gdn_shortconv_hybrid_plan()
        assert not mixed_runner._evaluate_pipeline_gate(self._mixed_step(2)).eligible

    def test_mixed_decode_rejects_vlm(self, mixed_runner):
        mixed_runner._is_vlm = True
        assert not mixed_runner._evaluate_pipeline_gate(self._mixed_step(2)).eligible

    def test_unregistered_prefill_rows_in_deferred_submit_raise(self) -> None:
        # Arrange
        runner = make_stub_runner()
        state = self._decode_state("r0")
        prefill = mr.PrefillRequest(
            req_id="p0",
            token_ids=[5],
            sampling_params=SamplingParams(),
            block_ids=[[0]],
            generator=None,
            prompt_len=1,
            start_pos=0,
            full_prompt_token_ids=None,
        )
        runner._execute_model_state = self._paged_state(
            runner, [("r0", state)], prefill_reqs=[prefill]
        )

        # Act / Assert
        with pytest.raises(RuntimeError, match="aligned prefills"):
            runner._submit_deferred_decode_sample()


def _body_stub(input_ids, cache=None):
    return input_ids


class TestIntermediateBodyOnlyForward:
    """Intermediate-only prefill chunks run the transformer body only."""

    def _intermediate_prefill_request(
        self, req_id: str = "r0", start_pos: int = 0
    ) -> mr.PrefillRequest:
        return mr.PrefillRequest(
            req_id=req_id,
            token_ids=[5, 6],
            sampling_params=SamplingParams(),
            block_ids=[[0]],
            generator=None,
            prompt_len=None,
            start_pos=start_pos,
            full_prompt_token_ids=None,
        )

    def _make_scheduler_output(
        self, num_scheduled_tokens: dict[str, int] | None = None
    ) -> SchedulerOutput:
        scheduled = (
            num_scheduled_tokens if num_scheduled_tokens is not None else {"r0": 2}
        )
        return SchedulerOutput(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData.make_empty(),
            num_scheduled_tokens=scheduled,
            total_num_scheduled_tokens=sum(scheduled.values()),
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            num_spec_tokens_to_schedule=0,
        )

    def test_intermediate_only_step_runs_body_and_skips_lm_head(
        self, monkeypatch
    ) -> None:
        # Arrange
        captured: dict[str, object] = {}
        hidden = mx.zeros((1, 2, 8))

        def body(input_ids, cache=None):
            captured["body_input_ids"] = input_ids.tolist()
            return hidden

        runner = make_stub_runner(model=SimpleNamespace(model=body))
        runner.num_layers = 0

        def unexpected_target_forward(*args, **kwargs):
            raise AssertionError("intermediate-only step must not run lm_head")

        def record_submit(*outputs):
            captured["submitted"] = outputs

        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_target_forward", unexpected_target_forward)
        monkeypatch.setattr(runner, "_submit_paged_forward_outputs", record_submit)

        # Act
        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[self._intermediate_prefill_request()],
            decode_reqs=[],
            scheduler_output=self._make_scheduler_output(),
        )

        # Assert — the body ran on the chunk tokens, its hidden states were
        # submitted (forcing the KV/GDN cache writes through the lazy graph),
        # and no logits exist for the sampling step.
        assert captured["body_input_ids"] == [[5, 6]]
        assert any(out is hidden for out in captured["submitted"])
        state = runner._execute_model_state
        assert state is not None
        assert state.logits is None
        assert state.target_hidden_states is None
        assert state.intermediate_only is True
        assert state.cu_seqlens == [0, 2]

    @pytest.mark.parametrize("case", ["final_prefill", "with_decode", "drafter"])
    def test_non_intermediate_only_steps_run_full_forward(
        self, monkeypatch, case
    ) -> None:
        # A final chunk, a decode row, or any installed drafter (its
        # propose() bookkeeping must run every step) keeps the full forward.
        # Arrange
        captured: dict[str, object] = {}

        def body(input_ids, cache=None):
            raise AssertionError("body-only path must not run on this step")

        runner = make_stub_runner(model=SimpleNamespace(model=body))
        runner.num_layers = 0
        prefill_reqs = [self._intermediate_prefill_request()]
        decode_reqs: list[tuple[str, mr.RequestState]] = []
        scheduled = {"r0": 2}
        if case == "final_prefill":
            final = mr.PrefillRequest(
                req_id="r1",
                token_ids=[7, 8],
                sampling_params=SamplingParams(),
                block_ids=[[1]],
                generator=None,
                prompt_len=2,
                start_pos=0,
                full_prompt_token_ids=[7, 8],
            )
            prefill_reqs.append(final)
            scheduled["r1"] = 2
        elif case == "with_decode":
            state = mr.RequestState(
                token_ids=[3, 9],
                prompt_len=1,
                sampling_params=SamplingParams(temperature=0.0),
                generator=None,
                generated_tokens=1,
                block_ids=[[2]],
            )
            decode_reqs = [("d0", state)]
            runner._paged_request_seq_lens = {"d0": 1}
            scheduled["d0"] = 1
        else:
            runner._drafter = SimpleNamespace(
                needs_target_hidden_states=lambda decode_segments, has_final_prefill: (
                    False
                )
            )

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache, collect_hidden_states, logits_indices
            captured["full_forward_tokens"] = input_ids.tolist()
            num_tokens = input_ids.shape[1]
            return mr.TargetModelForwardOutput(
                logits=mx.zeros((1, num_tokens, 16)),
                hidden_states=None,
            )

        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        # Act
        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=prefill_reqs,
            decode_reqs=decode_reqs,
            scheduler_output=self._make_scheduler_output(scheduled),
        )

        # Assert
        assert "full_forward_tokens" in captured
        state_after = runner._execute_model_state
        assert state_after is not None
        assert state_after.logits is not None

    def test_unsupported_capability_runs_full_forward_silently(
        self, monkeypatch, caplog
    ) -> None:
        # A model the adapter cannot run projection-free keeps the full
        # forward on intermediate steps, with no per-step warning noise.
        # Arrange
        captured: dict[str, object] = {}
        runner = make_stub_runner(model=SimpleNamespace())
        runner.num_layers = 0
        runner._intermediate_forward_supported = False

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache, collect_hidden_states, logits_indices
            captured["full_forward_tokens"] = input_ids.tolist()
            return mr.TargetModelForwardOutput(
                logits=mx.zeros((1, 2, 16)), hidden_states=None
            )

        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        # Act
        with caplog.at_level("WARNING"):
            runner._start_paged_forward(
                mr._ExecutionBatch(),
                prefill_reqs=[self._intermediate_prefill_request()],
                decode_reqs=[],
                scheduler_output=self._make_scheduler_output(),
            )

        # Assert — the full forward ran, the step is still marked
        # intermediate-only (sampling skipped downstream), and no warning.
        assert captured["full_forward_tokens"] == [[5, 6]]
        state = runner._execute_model_state
        assert state is not None
        assert state.intermediate_only is True
        assert not [r for r in caplog.records if r.levelname == "WARNING"]

    def test_load_model_resolves_capability_once_from_the_adapter(self) -> None:
        # Arrange — the capability is a load-time fact, not a per-step probe.
        events: list[str] = []
        runner = make_stub_runner(
            model=SimpleNamespace(model=_body_stub),
            model_config=SimpleNamespace(runner_type="generate", hf_config=None),
            metal_config=SimpleNamespace(),
            scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=1),
            kv_cache_dtype=None,
        )
        runner._intermediate_forward_supported = False
        runner._model_lifecycle = SimpleNamespace(
            load=lambda: events.append("load"),
            install_decode_dispatch=lambda: events.append("install"),
        )
        runner._lora = SimpleNamespace(
            enabled=False, setup=lambda **kwargs: events.append("lora")
        )

        # Act
        runner.load_model()

        # Assert
        assert runner._intermediate_forward_supported is True

    def test_drafter_needing_hidden_states_forces_full_forward(
        self, monkeypatch
    ) -> None:
        # A drafter that wants target hidden states from this step excludes
        # the body-only path even when every chunk is intermediate — the
        # hidden states only exist on the full forward.
        # Arrange
        captured: dict[str, object] = {}

        def body(input_ids, cache=None):
            raise AssertionError("body-only path must not run for the drafter")

        runner = make_stub_runner(model=SimpleNamespace(model=body))
        runner.num_layers = 0
        runner._drafter = SimpleNamespace(
            needs_target_hidden_states=lambda decode_segments, has_final_prefill: True
        )

        def fake_target_forward(
            input_ids, *, cache, collect_hidden_states, logits_indices=None
        ):
            del cache, logits_indices
            captured["collect_hidden_states"] = collect_hidden_states
            return mr.TargetModelForwardOutput(
                logits=mx.zeros((1, 2, 16)),
                hidden_states=mx.zeros((1, 2, 8)),
            )

        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **k: None)
        monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

        # Act
        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[self._intermediate_prefill_request()],
            decode_reqs=[],
            scheduler_output=self._make_scheduler_output(),
        )

        # Assert
        assert captured["collect_hidden_states"] is True
        state = runner._execute_model_state
        assert state is not None
        assert state.target_hidden_states is not None

    def _intermediate_only_state(
        self,
        batch: mr._ExecutionBatch,
        prefill_reqs: list[mr.PrefillRequest],
        decode_reqs: list[tuple[str, mr.RequestState]],
        logits: mx.array | None = None,
    ) -> mr._PagedForwardState:
        return mr._PagedForwardState(
            batch=batch,
            prefill_reqs=prefill_reqs,
            decode_reqs=decode_reqs,
            scheduler_output=self._make_scheduler_output(),
            logits=logits,
            target_hidden_states=None,
            pooling_hidden_states=None,
            cu_seqlens=[0, 2],
            logits_cu_seqlens=[0, 2],
            decode_segments=(),
            num_decode_tokens=len(decode_reqs),
            mm_prefill_deltas={},
            intermediate_only=True,
        )

    def test_sample_paged_batch_books_seq_lens_without_logits(self) -> None:
        # Arrange — a continuation chunk (start_pos=3) stashes logits=None;
        # sampling must advance the seq len exactly like the full path
        # (start_pos + chunk length) and leave the pre-filled empty output.
        runner = make_stub_runner(model=SimpleNamespace())
        request = self._intermediate_prefill_request(start_pos=3)
        batch = mr._ExecutionBatch()
        output_idx = batch.add_output("r0", [])
        batch.paged_prefill_entries.append(
            mr._PendingPrefillEntry(
                output_idx=output_idx,
                prefill=request,
                result_mode="intermediate",
            )
        )
        runner._paged_request_seq_lens = {"r0": 3}
        runner._execute_model_state = self._intermediate_only_state(
            batch, [request], []
        )

        # Act
        result_batch, _ = runner._sample_paged_batch()

        # Assert
        assert result_batch.sampled_tokens == [[]]
        assert runner._paged_request_seq_lens["r0"] == 5

    def test_intermediate_only_skips_sampling_even_with_logits(
        self, monkeypatch
    ) -> None:
        # An unsupported adapter ran the full forward, so logits exist —
        # sampling must still be skipped so a seeded request's RNG never
        # advances on a discarded token.
        # Arrange
        runner = make_stub_runner(model=SimpleNamespace())
        generator = torch.Generator()
        generator.manual_seed(7)
        generator_state_before = generator.get_state()
        request = mr.PrefillRequest(
            req_id="r0",
            token_ids=[5, 6],
            sampling_params=SamplingParams(temperature=0.8, seed=7),
            block_ids=[[0]],
            generator=generator,
            prompt_len=None,
            start_pos=0,
            full_prompt_token_ids=None,
        )
        batch = mr._ExecutionBatch()
        output_idx = batch.add_output("r0", [])
        batch.paged_prefill_entries.append(
            mr._PendingPrefillEntry(
                output_idx=output_idx,
                prefill=request,
                result_mode="intermediate",
            )
        )
        runner._paged_request_seq_lens = {"r0": 0}
        runner._execute_model_state = self._intermediate_only_state(
            batch, [request], [], logits=mx.zeros((1, 2, 16))
        )

        def unexpected_sample(*args, **kwargs):
            raise AssertionError("intermediate-only step must not sample")

        monkeypatch.setattr(mr, "sample_prefill_tokens", unexpected_sample)
        monkeypatch.setattr(mr, "sample_decode_tokens", unexpected_sample)

        # Act
        result_batch, _ = runner._sample_paged_batch()

        # Assert
        assert result_batch.sampled_tokens == [[]]
        assert runner._paged_request_seq_lens["r0"] == 2
        assert torch.equal(generator.get_state(), generator_state_before)


@pytest.mark.parametrize("has_final_prefill", [False, True])
def test_intermediate_prefill_keeps_rng_and_drafter_bookkeeping(has_final_prefill):
    runner = make_stub_runner(model_args={"vocab_size": 8}, _sampler=Sampler())
    # An installed drafter excludes the intermediate-only short-circuit.
    # It must still receive every chunk, including those that sample nothing.
    runner._drafter = Mock()
    runner._drafter.propose.return_value = None
    params = SamplingParams(temperature=0.8, seed=7, logprobs=2)
    generator = torch.Generator().manual_seed(7)
    before = generator.get_state()
    prefills = [
        mr.PrefillRequest("chunk", [1, 2], params, [[0]], generator, None, 0, None)
    ]
    if has_final_prefill:
        prefills.append(
            mr.PrefillRequest(
                "final",
                [3, 4],
                SamplingParams(temperature=0, logprobs=2),
                [[1]],
                None,
                2,
                0,
                None,
            )
        )
    batch = mr._ExecutionBatch()
    for pr in prefills:
        if pr.prompt_len is not None:
            admit_prefill_request(runner, pr)
        batch.paged_prefill_entries.append(
            mr._PendingPrefillEntry(
                output_idx=batch.add_output(pr.req_id, []),
                prefill=pr,
                result_mode="intermediate" if pr.prompt_len is None else "final",
            )
        )
    runner._request_states["chunk"] = mr.RequestState(
        token_ids=[1, 2, 3, 4],
        prompt_len=4,
        sampling_params=params,
        generator=generator,
        block_ids=[[0]],
    )
    boundaries = list(range(0, 2 * len(prefills) + 1, 2))
    runner._execute_model_state = mr._PagedForwardState(
        batch=batch,
        prefill_reqs=prefills,
        decode_reqs=[],
        scheduler_output=SimpleNamespace(
            num_spec_tokens_to_schedule=3, finished_req_ids=set()
        ),
        logits=mx.broadcast_to(mx.arange(8), (1, boundaries[-1], 8)).astype(mx.float32),
        target_hidden_states=None,
        cu_seqlens=boundaries,
        logits_cu_seqlens=boundaries,
        decode_segments=(),
        num_decode_tokens=0,
        mm_prefill_deltas={},
    )

    result, _ = runner._sample_paged_batch()

    assert torch.equal(generator.get_state(), before)
    assert result.sampled_tokens[0] == []
    assert result.sample_logprobs[0] is None
    assert runner._request_states["chunk"].token_ids == [1, 2, 3, 4]
    assert runner._paged_request_seq_lens["chunk"] == 2
    runner._drafter.propose.assert_called_once()
    ctx = runner._drafter.propose.call_args.args[0]
    assert ctx.prefill_reqs == prefills
    assert ctx.prefill_result_modes[0] == "intermediate"
    if has_final_prefill:
        assert result.sampled_tokens[1] == [7]
        assert result.sample_logprobs[1].logprob_token_ids[0, 0] == 7
        assert runner._request_states["final"].token_ids == [3, 4, 7]
        assert ctx.prefill_token_ids[1] == 7


def test_masked_token_ids_mask_sampling_but_not_prompt_logprobs():
    runner = make_stub_runner(
        model_args={"vocab_size": 8}, _masked_token_ids=mx.array([7])
    )
    params = SamplingParams(temperature=0, prompt_logprobs=0)
    prefill = mr.PrefillRequest("p", [1, 7], params, [[0]], None, 2, 0, [1, 7])
    admit_prefill_request(runner, prefill)
    batch = mr._ExecutionBatch()
    batch.paged_prefill_entries = [
        mr._PendingPrefillEntry(batch.add_output("p", []), prefill, "final")
    ]
    runner._execute_model_state = mr._PagedForwardState(
        batch=batch,
        prefill_reqs=[prefill],
        decode_reqs=[],
        scheduler_output=SimpleNamespace(
            num_spec_tokens_to_schedule=0, finished_req_ids=set()
        ),
        logits=mx.broadcast_to(mx.arange(8.0), (1, 2, 8)),
        target_hidden_states=None,
        cu_seqlens=[0, 2],
        logits_cu_seqlens=[0, 2],
        decode_segments=(),
        num_decode_tokens=0,
        mm_prefill_deltas={},
    )

    result, _ = runner._sample_paged_batch()

    assert result.sampled_tokens == [[6]]
    assert result.prompt_logprobs_dict["p"].logprobs[0, 0] > -1.0


class TestStateBlockIdLifecycle:
    """Track the mamba group rows that the align runtime keys on."""

    def _make_runner(self) -> mr.MetalModelRunner:
        return make_stub_runner(
            _paged_attention_runtime=ForwardOutputRuntimeStub([]),
            _paged_scheduler_group_indices=(3,),
            _paged_state_group_indices=(0, 1, 2),
        )

    def _new_req(self, req_id: str, *, num_computed_tokens: int = 0) -> NewRequestData:
        return NewRequestData(
            req_id=req_id,
            prompt_token_ids=[1, 2, 3, 4, 5, 6],
            prefill_token_ids=[1, 2, 3, 4, 5, 6],
            mm_features=[],
            sampling_params=SamplingParams(),
            pooling_params=None,
            block_ids=([10, 11], [20, 21], [30, 31], [40, 41]),
            num_computed_tokens=num_computed_tokens,
            lora_request=None,
        )

    def test_admission_tracks_mamba_groups_and_restore_pos(self) -> None:
        runner = self._make_runner()
        batch = mr._ExecutionBatch()

        runner._handle_new_requests(
            batch,
            [self._new_req("hit", num_computed_tokens=2)],  # prefix-hit admission
            SimpleNamespace(num_scheduled_tokens={"hit": 2}),
        )

        assert runner._state_block_ids_by_req["hit"] == [
            [10, 11],
            [20, 21],
            [30, 31],
        ]
        entry = batch.paged_prefill_entries[0]
        assert entry.prefill.start_pos == 2  # restore position, not zero

    def test_cached_append_extends_every_mamba_group(self) -> None:
        runner = self._make_runner()
        runner._state_block_ids_by_req["r"] = [[10], [20], [30]]
        runner._request_states["r"] = mr.RequestState(
            token_ids=[1],
            prompt_len=1,
            sampling_params=SamplingParams(),
            block_ids=[[40]],
        )

        runner._update_cached_request_blocks(
            CachedRequestData(
                req_ids=["r"],
                new_token_ids=[],
                new_block_ids=[([12], [22], [32], [42])],
                num_computed_tokens=[1],
                num_output_tokens=[0],
            )
        )

        assert runner._state_block_ids_by_req["r"] == [[10, 12], [20, 22], [30, 32]]
        assert runner._request_states["r"].block_ids == [[40, 42]]

    def test_readmission_replaces_every_block_group(self) -> None:
        runner = self._make_runner()
        runner._state_block_ids_by_req["r"] = [[10], [20], [30]]
        runner._request_states["r"] = mr.RequestState(
            token_ids=[1],
            prompt_len=1,
            sampling_params=SamplingParams(),
            block_ids=[[40]],
        )

        new_req = self._new_req("r")
        new_req.block_ids = ([50], [60], [70], [80])
        runner._reconcile_request_lifecycle(set(), preempted_req_ids={"r"})
        runner._handle_new_requests(
            mr._ExecutionBatch(),
            [new_req],
            SimpleNamespace(num_scheduled_tokens={"r": 1}),
        )

        assert runner._state_block_ids_by_req["r"] == [[50], [60], [70]]
        assert runner._request_states["r"].block_ids == [[80]]


class TestRequestAdmission:
    """Fresh and preempted requests share the V2 admission contract."""

    def _new_req(
        self,
        prefill_token_ids: list[int],
        *,
        num_computed_tokens: int,
        sampling_params: SamplingParams | None = None,
    ) -> NewRequestData:
        return NewRequestData(
            req_id="r",
            prompt_token_ids=prefill_token_ids[:4],
            mm_features=[],
            sampling_params=sampling_params or SamplingParams(),
            pooling_params=None,
            block_ids=([10, 11],),
            num_computed_tokens=num_computed_tokens,
            lora_request=None,
            prefill_token_ids=prefill_token_ids,
        )

    def _scheduler_output(
        self,
        new_req: NewRequestData | None,
        num_scheduled_tokens: int,
        *,
        preempted_req_ids: set[str] | None = None,
        cached_reqs: CachedRequestData | None = None,
    ) -> SchedulerOutput:
        return SchedulerOutput(
            scheduled_new_reqs=[new_req] if new_req else [],
            scheduled_cached_reqs=cached_reqs or CachedRequestData.make_empty(),
            num_scheduled_tokens=(
                {"r": num_scheduled_tokens} if num_scheduled_tokens else {}
            ),
            total_num_scheduled_tokens=num_scheduled_tokens,
            scheduled_spec_decode_tokens={},
            scheduled_encoder_inputs={},
            finished_req_ids=set(),
            free_encoder_mm_hashes=[],
            preempted_req_ids=preempted_req_ids or set(),
            has_structured_output_requests=False,
        )

    def _cached_reqs(
        self, token_ids: list[int], num_computed_tokens: int
    ) -> CachedRequestData:
        return CachedRequestData(
            req_ids=["r"],
            new_block_ids=[None],
            num_computed_tokens=[num_computed_tokens],
            num_output_tokens=[len(token_ids) - 4],
            new_token_ids=[],
        )

    def _admit(
        self, runner: mr.MetalModelRunner, new_req: NewRequestData, num_scheduled: int
    ) -> mr._PendingPrefillEntry:
        batch = mr._ExecutionBatch()
        runner._handle_new_requests(
            batch, [new_req], self._scheduler_output(new_req, num_scheduled)
        )
        return batch.paged_prefill_entries[0]

    def _preempted_runner(
        self, generator: torch.Generator | None = None
    ) -> mr.MetalModelRunner:
        runner = make_stub_runner()
        runner._request_states["r"] = mr.RequestState(
            token_ids=[1, 2, 3, 4, 5, 6, 99],
            prompt_len=4,
            sampling_params=SamplingParams(),
            generator=generator,
            generated_tokens=3,
        )
        return runner

    @pytest.mark.parametrize("num_scheduled", [2, 4])
    def test_empty_output_is_allowed_only_for_intermediate_prefill(
        self, monkeypatch, num_scheduled
    ):
        runner = make_stub_runner()
        new_req = self._new_req([1, 2, 3, 4], num_computed_tokens=0)
        scheduled = self._scheduler_output(new_req, num_scheduled)
        batch = mr._ExecutionBatch()
        runner._handle_new_requests(batch, [new_req], scheduled)
        error = Mock()
        monkeypatch.setattr(mr.logger, "error", error)

        runner._validate_scheduled_outputs(batch, scheduled)

        assert error.called is (num_scheduled == 4)

    def test_readmission_continues_from_prefill_tokens(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        generator = torch.Generator().manual_seed(0)
        runner = self._preempted_runner(generator)
        runner._paged_attention_runtime = Mock(spec=SDPAPagedAttentionRuntime)
        runner._paged_scheduler_group_indices = (0,)
        runner._request_states["r"].block_ids = [[0, 1]]
        runner._request_states["r"].mrope_position_delta = -2
        runner._paged_request_seq_lens["r"] = 7
        forward = Mock()
        monkeypatch.setattr(runner, "_start_paged_forward", forward)
        new_req = self._new_req([1, 2, 3, 4, 5, 6], num_computed_tokens=5)

        runner.execute_model(self._scheduler_output(None, 0, preempted_req_ids={"r"}))
        forward.assert_not_called()
        runner.execute_model(self._scheduler_output(new_req, 1))
        forward.assert_called_once()
        entry = forward.call_args.args[0].paged_prefill_entries[0]

        state = runner._request_states["r"]
        assert entry.prefill.token_ids == [6]
        assert entry.prefill.start_pos == 5
        assert entry.prefill.generator is generator
        assert entry.result_mode == "final"
        assert state.token_ids == [1, 2, 3, 4, 5, 6]
        assert state.prompt_len == 4
        assert state.block_ids == [[10, 11]]
        assert state.generated_tokens == 0
        assert state.mrope_position_delta == -2
        assert "r" not in runner._paged_request_seq_lens
        assert "r" not in runner._awaiting_readmission

    def _seeded_chunked_prefill(
        self, monkeypatch: pytest.MonkeyPatch, *, deferred: bool
    ) -> tuple[mr.MetalModelRunner, list[int]]:
        monkeypatch.setenv("VLLM_METAL_DECODE_PIPELINE", str(int(deferred)))
        monkeypatch.setattr(mr, "prepare_grouped", lambda *a, **k: None)
        runner = make_stub_runner(
            model_args={"vocab_size": 512},
            _native_sampling_enabled=True,
            _paged_attention_runtime=ForwardOutputRuntimeStub([]),
            _intermediate_forward_supported=False,
            num_layers=0,
        )
        monkeypatch.setattr(
            runner,
            "_target_forward",
            lambda input_ids, **kwargs: mr.TargetModelForwardOutput(
                logits=mx.zeros((*input_ids.shape, 512))
            ),
        )
        new_req = self._new_req(
            [1, 2, 3, 4],
            num_computed_tokens=0,
            sampling_params=SamplingParams(temperature=0.8, seed=42),
        )
        runner.execute_model(self._scheduler_output(new_req, 2))
        assert not runner._decode_pipeline.step_eligible
        assert runner.sample_tokens(None).sampled_token_ids == [[]]
        state = runner._request_states["r"]
        assert state.generated_tokens == 0

        runner.execute_model(
            self._scheduler_output(
                None, 2, cached_reqs=self._cached_reqs(state.token_ids, 2)
            )
        )
        assert not runner._decode_pipeline.step_eligible
        tokens = list(runner.sample_tokens(None).sampled_token_ids[0])
        assert state.generated_tokens == len(tokens) == 1
        return runner, tokens

    def _seeded_decode_step(
        self, runner: mr.MetalModelRunner, *, deferred: bool
    ) -> ModelRunnerOutput | mr.MetalAsyncModelRunnerOutput:
        state = runner._request_states["r"]
        runner.execute_model(
            self._scheduler_output(
                None,
                1,
                cached_reqs=self._cached_reqs(
                    state.token_ids, len(state.token_ids) - 1
                ),
            )
        )
        assert runner._decode_pipeline.step_eligible is deferred
        output = runner.sample_tokens(None)
        assert isinstance(output, mr.MetalAsyncModelRunnerOutput) is deferred
        assert state.generated_tokens == len(state.token_ids) - state.prompt_len
        assert runner._native_sampling_step == 0
        return output

    def _seeded_decode_tokens(
        self, runner: mr.MetalModelRunner, count: int, *, deferred: bool
    ) -> list[int]:
        tokens = []
        for _ in range(count):
            output = self._seeded_decode_step(runner, deferred=deferred)
            if deferred:
                output = output.get_output()
            tokens.extend(output.sampled_token_ids[0])
        return tokens

    def test_seeded_deferred_decode_matches_sync_after_chunked_prefill(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        streams = []
        for deferred in (False, True):
            runner, tokens = self._seeded_chunked_prefill(
                monkeypatch, deferred=deferred
            )
            tokens.extend(self._seeded_decode_tokens(runner, 7, deferred=deferred))
            assert runner._request_states["r"].token_ids[4:] == tokens
            streams.append(tokens)

        assert streams[0] == streams[1]
        assert len(set(streams[0])) > 1

    def test_seeded_deferred_decode_matches_sync_after_preemption(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Recompute may reset the phase counter, but must preserve seed positions."""
        sync_runner, expected = self._seeded_chunked_prefill(
            monkeypatch, deferred=False
        )
        expected.extend(self._seeded_decode_tokens(sync_runner, 7, deferred=False))
        runner, tokens = self._seeded_chunked_prefill(monkeypatch, deferred=True)
        tokens.extend(self._seeded_decode_tokens(runner, 1, deferred=True))

        # Preempt with a pending token that the scheduler discards.
        output = self._seeded_decode_step(runner, deferred=True)
        state = runner._request_states["r"]
        committed_tokens = state.token_ids[:-1]
        runner.execute_model(self._scheduler_output(None, 0, preempted_req_ids={"r"}))
        assert not runner._decode_pipeline.step_eligible
        discarded = output.get_output().sampled_token_ids
        resume = self._scheduler_output(
            self._new_req(
                committed_tokens,
                num_computed_tokens=0,
                sampling_params=state.sampling_params,
            ),
            2,
        )
        runner.execute_model(resume)
        assert not runner._decode_pipeline.step_eligible
        assert runner.sample_tokens(None).sampled_token_ids == [[]]
        state = runner._request_states["r"]
        assert state.generated_tokens == 0
        assert len(state.token_ids) - state.prompt_len == len(tokens)

        runner.execute_model(
            self._scheduler_output(
                None,
                len(committed_tokens) - 2,
                cached_reqs=self._cached_reqs(state.token_ids, 2),
            )
        )
        assert not runner._decode_pipeline.step_eligible
        output = runner.sample_tokens(None)
        assert output.sampled_token_ids == discarded
        tokens.extend(output.sampled_token_ids[0])
        assert state.generated_tokens == len(tokens)
        tokens.extend(self._seeded_decode_tokens(runner, 5, deferred=True))

        assert tokens == expected
        assert state.token_ids[4:] == tokens
        assert state.generated_tokens == len(tokens)
        assert len(set(tokens)) > 1

    @pytest.mark.parametrize(
        ("prefill_token_ids", "owes_prompt_logprobs"),
        [([1, 2, 3, 4], True), ([1, 2, 3, 4, 5], False)],
    )
    def test_readmission_owes_prompt_logprobs_only_without_output(
        self, prefill_token_ids: list[int], owes_prompt_logprobs: bool
    ) -> None:
        runner = self._preempted_runner()
        new_req = self._new_req(
            prefill_token_ids,
            num_computed_tokens=0,
            sampling_params=SamplingParams(prompt_logprobs=1),
        )

        runner._reconcile_request_lifecycle(set(), preempted_req_ids={"r"})
        self._admit(runner, new_req, len(prefill_token_ids))

        assert runner._prompt_logprobs_tracker.wants("r") is owes_prompt_logprobs

    def test_finished_id_reentering_in_the_same_step_is_admitted_fresh(
        self,
    ) -> None:
        old_generator = torch.Generator().manual_seed(42)
        runner = self._preempted_runner(old_generator)
        runner._request_states["r"].mrope_position_delta = -2
        new_req = self._new_req(
            [7, 8, 9, 10],
            num_computed_tokens=0,
            sampling_params=SamplingParams(seed=7),
        )

        runner._reconcile_request_lifecycle({"r"}, preempted_req_ids={"r"})
        entry = self._admit(runner, new_req, 4)

        assert entry.prefill.token_ids == [7, 8, 9, 10]
        assert entry.prefill.prompt_len == 4
        assert entry.result_mode == "final"
        state = runner._request_states["r"]
        assert state.generator is not old_generator
        assert state.generator.initial_seed() == 7
        assert state.mrope_position_delta is None

    @pytest.mark.parametrize("preempted", [False, True], ids=["fresh", "readmitted"])
    def test_full_history_survives_chunked_prefill(self, monkeypatch, preempted):
        """History is admitted before sampling; replay stays prefill until complete."""
        runner = make_stub_runner(
            model_args={"vocab_size": 8},
            _paged_attention_runtime=ForwardOutputRuntimeStub([]),
            block_size=16,
            _intermediate_forward_supported=False,
            _sampler=Sampler(),
            num_layers=0,
        )
        seen_inputs = []

        def forward(input_ids, **kwargs):
            seen_inputs.append(input_ids.tolist()[0])
            return mr.TargetModelForwardOutput(
                logits=mx.broadcast_to(mx.arange(8), (*input_ids.shape, 8)).astype(
                    mx.float32
                )
            )

        monkeypatch.setattr(runner, "_target_forward", forward)
        new_req = self._new_req(
            [1, 2, 3, 4, 5, 6],
            num_computed_tokens=2,
            sampling_params=SamplingParams(temperature=0),
        )
        if preempted:
            runner._request_states["r"] = self._preempted_runner()._request_states["r"]
            runner.execute_model(
                self._scheduler_output(None, 0, preempted_req_ids={"r"})
            )
        runner.execute_model(self._scheduler_output(new_req, 2))
        state = runner._request_states["r"]
        assert state.token_ids == [1, 2, 3, 4, 5, 6]
        assert runner.sample_tokens(None).sampled_token_ids == [[]]

        continuation = self._scheduler_output(None, 2)
        continuation.scheduled_cached_reqs = CachedRequestData(
            req_ids=["r"],
            new_token_ids=[],
            new_block_ids=[None],
            num_computed_tokens=[4],
            num_output_tokens=[2],
        )
        runner.execute_model(continuation)
        output = runner.sample_tokens(None)

        assert seen_inputs == [[3, 4], [5, 6]]
        assert output.sampled_token_ids == [[7]]
        state = runner._request_states["r"]
        assert state.token_ids == [1, 2, 3, 4, 5, 6, 7]
        assert state.generated_tokens == 3
        assert state.prompt_len == 4
        assert new_req.prefill_token_ids == [1, 2, 3, 4, 5, 6]

    def test_sampled_token_does_not_extend_the_scheduler_token_buffer(
        self, monkeypatch
    ) -> None:
        """The scheduler passes its own TokenBuffer as prompt and prefill ids."""
        runner = make_stub_runner(
            model_args={"vocab_size": 8},
            _paged_attention_runtime=ForwardOutputRuntimeStub([]),
            block_size=16,
            _sampler=Sampler(),
            num_layers=0,
        )
        seen_inputs = []

        def forward(input_ids, **kwargs):
            seen_inputs.append(input_ids.tolist()[0])
            return mr.TargetModelForwardOutput(
                logits=mx.broadcast_to(mx.arange(8), (*input_ids.shape, 8)).astype(
                    mx.float32
                )
            )

        monkeypatch.setattr(runner, "_target_forward", forward)
        prompt = TokenBuffer([1, 2, 3, 4])
        new_req = NewRequestData(
            req_id="r",
            prompt_token_ids=prompt,
            prefill_token_ids=prompt,
            mm_features=[],
            sampling_params=SamplingParams(temperature=0),
            pooling_params=None,
            block_ids=([10, 11],),
            num_computed_tokens=0,
            lora_request=None,
        )

        runner.execute_model(self._scheduler_output(new_req, 4))
        output = runner.sample_tokens(None)

        assert seen_inputs == [[1, 2, 3, 4]]
        assert output.sampled_token_ids == [[7]]
        assert runner._request_states["r"].token_ids == [1, 2, 3, 4, 7]
        assert prompt == [1, 2, 3, 4]

    def test_non_last_pp_stage_keeps_the_prefill_tokens(self, monkeypatch) -> None:
        runner = make_stub_runner(
            pp=SimpleNamespace(size=2, is_last=False),
            _paged_attention_runtime=ForwardOutputRuntimeStub([]),
            block_size=16,
        )
        forward = Mock()
        monkeypatch.setattr(runner, "_start_paged_forward", forward)
        new_req = self._new_req([1, 2, 3, 4, 5, 6], num_computed_tokens=5)

        runner.execute_model(self._scheduler_output(new_req, 1))

        state = runner._request_states["r"]
        assert state.token_ids == [1, 2, 3, 4, 5, 6]
        assert state.prompt_len == 4
        assert state.num_computed_tokens == 5
        assert forward.call_args.args[1][0].token_ids == [6]

        cached = self._scheduler_output(None, 1)
        cached.scheduled_cached_reqs = CachedRequestData(
            req_ids=["r"],
            new_token_ids=[[7]],
            new_block_ids=[None],
            num_computed_tokens=[6],
            num_output_tokens=[3],
        )
        runner.execute_model(cached)

        assert state.token_ids == [1, 2, 3, 4, 5, 6, 7]
        assert forward.call_args.args[2] == [("r", state)]


class _ForwardReachedError(Exception):
    pass


def test_paged_step_maps_each_state_kind_to_its_own_block(monkeypatch) -> None:
    plan = make_gdn_shortconv_hybrid_plan()
    runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
    initialize_hybrid_runtime(runtime, 8)
    gdn, conv = runtime.state_caches
    runner = make_stub_runner(tokenizer=object(), is_hybrid=True)
    runner.num_layers = len(plan.layers.layer_roles)
    runner.install_paged_attention_runtime(runtime)
    gdn_block, conv_block = 3, 5
    runner._state_block_ids_by_req["p0"] = [[gdn_block], [conv_block]]
    prefill = mr.PrefillRequest(
        req_id="p0",
        token_ids=[9],
        sampling_params=SamplingParams(),
        block_ids=[[1]],
        generator=None,
        prompt_len=1,
        start_pos=0,
        full_prompt_token_ids=[9],
    )
    captured = {}

    def fake_target_forward(input_ids, **_kwargs):
        ctx = get_context()
        captured["slots"] = [cache.step_slot_ids(ctx, 0, 1) for cache in (gdn, conv)]
        raise _ForwardReachedError

    monkeypatch.setattr(runner, "_target_forward", fake_target_forward)

    with pytest.raises(_ForwardReachedError):
        runner._start_paged_forward(
            mr._ExecutionBatch(),
            prefill_reqs=[prefill],
            decode_reqs=[],
            scheduler_output=SchedulerOutput.make_empty(),
        )

    assert captured["slots"] == [[gdn_block], [conv_block]]
