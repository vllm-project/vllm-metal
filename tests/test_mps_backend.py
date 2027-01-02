# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MPS request mapping, cache sizing and normalization parity."""

import mmap
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheLayout
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.token_buffer import TokenBuffer
from vllm.v1.worker.gpu import attn_utils
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.sample import sampler, states
from vllm.v1.worker.gpu.states import RequestState

from tests.mps_worker import MPSWorker
from tests.test_native_sampling import _check_mps_sampler_against_upstream
from vllm_metal.pytorch_backend.bindings import install, register_kernel_overrides
from vllm_metal.pytorch_backend.input_ops import (
    get_num_sampled_and_rejected,
    post_update,
)
from vllm_metal.pytorch_backend.sampling import apply_top_k_top_p

pytestmark = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS required"
)


@pytest.fixture
def state():
    install()
    return RequestState(4, 64, 16, 0, 64, torch.device("mps"))


@pytest.fixture(scope="module")
def mps_worker():
    """Share one fresh MPS worker across the integration checks in this module."""
    worker = MPSWorker()
    try:
        yield worker
    finally:
        worker.close()


@pytest.mark.parametrize("num_groups", [1, 2])
def test_request_slots_and_dummy_padding(num_groups):
    install()
    tables = BlockTables(
        [16] * num_groups,
        4,
        16,
        [4] * num_groups,
        torch.device("mps"),
    )
    tables.append_block_ids(3, ([8, 9], [12, 13])[:num_groups], True)
    tables.append_block_ids(0, ([2, 4], [6, 7])[:num_groups], True)
    tables.apply_staged_writes()
    assert tables.num_blocks.gpu.tolist() == [[2, 0, 0, 2]] * num_groups
    mapping = torch.tensor([0, 3], dtype=torch.int32, device="mps")
    gathered = tables.gather_block_tables(mapping, num_reqs_padded=3)
    assert [table[:, :2].tolist() for table in gathered] == [
        [[2, 4], [8, 9], [0, 0]],
        [[6, 7], [12, 13], [0, 0]],
    ][:num_groups]
    # Real/dummy control from vLLM v0.32.0, tests/v1/worker/test_gpu_block_table.py
    # (test_dummy_request_slot_mapping_is_pad). Keep our mixed rows and padding.
    query_start_loc = torch.tensor([0, 1, 4], dtype=torch.int32, device="mps")
    positions = torch.tensor([17, 14, 15, 16, 99999, 99999], device="mps")
    slots = tables.compute_slot_mappings(
        mapping, query_start_loc, positions, num_tokens_padded=8
    )
    expected_slots = [
        [65, 142, 143, 144] + [PAD_SLOT_ID] * 4,
        [113, 206, 207, 208] + [PAD_SLOT_ID] * 4,
    ]
    assert slots.tolist() == expected_slots[:num_groups]
    # The new dummy row must clear a stale real slot, not preserve existing PAD.
    slots[:, 4] = slots[:, 0].clone()
    dummy = tables.compute_slot_mappings(
        torch.tensor([0, 3, -1], dtype=torch.int32, device="mps"),
        torch.tensor([0, 1, 4, 5], dtype=torch.int32, device="mps"),
        positions,
        num_tokens_padded=8,
    )
    assert dummy.tolist() == expected_slots[:num_groups]


def test_gather_nulls_blocks_below_sliding_window():
    # Oracle from vLLM v0.33.0, tests/v1/worker/test_gpu_block_table.py
    # (test_gather_block_tables_nulls_blocks_below_sliding_window).
    install()
    tables = BlockTables(
        [16, 16], 4, 64, [16, 16], torch.device("mps"), sliding_window_reach=[0, 31]
    )
    full_ids = [list(range(1, 13)), list(range(41, 53))]
    swa_ids = [list(range(21, 33)), list(range(61, 73))]
    for req, slot in enumerate([0, 2]):
        tables.append_block_ids(slot, (full_ids[req], swa_ids[req]), True)
    tables.apply_staged_writes()
    mapping = torch.tensor([0, 2], dtype=torch.int32, device="mps")
    computed = torch.tensor([145, 0, 120, 0], dtype=torch.int32, device="mps")

    full, swa = tables.gather_block_tables(
        mapping, num_reqs_padded=3, num_computed_tokens=computed
    )
    full_rows, swa_rows = full[:, :12].tolist(), swa[:, :12].tolist()
    _, unmasked = tables.gather_block_tables(mapping, num_reqs_padded=2)

    assert full_rows[:2] == full_ids
    assert swa_rows == [
        [0] * 7 + swa_ids[0][7:],
        [0] * 5 + swa_ids[1][5:],
        [0] * 12,
    ]
    assert tables.block_tables[1].gpu[0, :12].tolist() == swa_ids[0]
    assert unmasked[0, :12].tolist() == swa_ids[0]


def test_gather_clears_rows_left_by_larger_batch():
    # Oracle from vLLM v0.33.0, tests/v1/worker/test_gpu_block_table.py
    # (test_shared_block_tables_clear_rows_from_larger_batch).
    install()
    tables = BlockTables([16], 4, 64, [3], torch.device("mps"))
    for slot in range(4):
        tables.append_block_ids(slot, ([slot + 1] * 3,), True)
    tables.apply_staged_writes()
    tables.gather_block_tables(
        torch.arange(4, dtype=torch.int32, device="mps"), num_reqs_padded=4
    )

    (view,) = tables.gather_block_tables(
        torch.tensor([2], dtype=torch.int32, device="mps"), num_reqs_padded=1
    )

    assert view.tolist() == [[3, 3, 3]]
    assert tables.input_block_tables[0][1:].count_nonzero().item() == 0


def test_token_buffer_prompts_reach_request_state(state):
    # The scheduler admits prompts as TokenBuffers, which vLLM stages by reference.
    state.add_request("a", 3, TokenBuffer([5, 6, 7]), 1, 4)
    state.add_request("b", 2, TokenBuffer([8, 9]), 0, 4)
    slots = [state.req_id_to_index[req_id] for req_id in ("a", "b")]

    state.apply_staged_writes()

    assert state.all_token_ids.gpu[slots, :3].tolist() == [[5, 6, 7], [8, 9, 0]]
    assert state.total_len.gpu[slots].tolist() == [3, 2]
    assert state.num_computed_tokens.gpu[slots].tolist() == [1, 0]


def test_post_update_stores_drafts_by_request_slot(state):
    # The last PP rank's drafts land in the request-slot rows, as in vLLM
    # v0.33.0's _post_update_kernel; a removed (-1) row writes nothing.
    drafts_out = torch.zeros((4, 2), dtype=torch.int64, device="mps")

    post_update(
        torch.tensor([2, -1, 0], dtype=torch.int32, device="mps"),
        state.num_computed_tokens.gpu,
        state.last_sampled_tokens,
        None,
        torch.zeros((3, 1), dtype=torch.int64, device="mps"),
        torch.zeros(3, dtype=torch.int32, device="mps"),
        torch.zeros(3, dtype=torch.int32, device="mps"),
        None,
        state.all_token_ids.gpu,
        state.total_len.gpu,
        draft_tokens=torch.tensor([[5, 6], [7, 8], [9, 10]], device="mps"),
        draft_tokens_out=drafts_out,
    )

    assert drafts_out.tolist() == [[9, 10], [0, 0], [5, 6], [0, 0]]


def test_single_token_sampling_counts_one_token_per_finished_prefill():
    # vLLM's sampler passes single_token=True with an uninitialized count. A
    # request still prefilling in chunks samples nothing.
    def i32(values):
        return torch.tensor(values, dtype=torch.int32, device="mps")

    count, rejected = get_num_sampled_and_rejected(
        i32([7, -3, 99]),
        i32([10, 4, 8]),
        i32([0, 1, 2, 3]),
        i32([2, 0, 1]),
        i32([5, 8, 6]),
        single_token=True,
    )

    assert count.tolist() == [1, 0, 1]
    assert rejected.tolist() == [0, 0, 0]


@pytest.mark.parametrize("num_sampled", [0, 1, 3])
def test_removed_request_writeback_at_capacity(state, num_sampled):
    # The second request disappears before writeback. Its -1 slot must not
    # alias slot zero and overwrite the surviving request's sampled token.
    start = state.all_token_ids.gpu.shape[1] - num_sampled
    state.num_computed_tokens.gpu[0] = start - 1
    state.total_len.gpu[0] = start
    state.last_sampled_tokens[0, 0] = 40
    state.all_token_ids.gpu[0].fill_(7)
    # Unused output columns may extend beyond the end of a full history row.
    sampled_ids = [41, 42, 43]
    post_update(
        torch.tensor([0, -1], dtype=torch.int32, device="mps"),
        state.num_computed_tokens.gpu,
        state.last_sampled_tokens,
        None,
        torch.tensor([sampled_ids, [999] * len(sampled_ids)], device="mps"),
        torch.full((2,), num_sampled, dtype=torch.int32, device="mps"),
        torch.zeros(2, dtype=torch.int32, device="mps"),
        torch.tensor(
            [0, num_sampled, 2 * num_sampled], dtype=torch.int32, device="mps"
        ),
        state.all_token_ids.gpu,
        state.total_len.gpu,
    )
    expected_last = sampled_ids[num_sampled - 1] if num_sampled else 40
    assert state.last_sampled_tokens[0, 0].item() == expected_last
    assert (
        state.all_token_ids.gpu[0].tolist() == [7] * start + sampled_ids[:num_sampled]
    )
    assert state.total_len.gpu[0].item() == start + num_sampled
    assert state.num_computed_tokens.gpu[0].item() == start - 1 + num_sampled


def test_writeback_does_not_clamp_out_of_bounds_tokens():
    """A broken capacity contract must fail, not overwrite the final token.

    Use CPU tensors so a failed bound does not poison the MPS command buffer.
    """
    with pytest.raises(IndexError, match="out of bounds"):
        post_update(
            mapping=torch.tensor([0]),
            computed=torch.tensor([6]),
            last=torch.tensor([[40]]),
            bins=None,
            tokens=torch.tensor([[41, 42, 43]]),
            count=torch.tensor([3]),
            rejected=torch.tensor([0]),
            cu=None,
            all_ids=torch.zeros((1, 8), dtype=torch.int64),
            total=torch.tensor([7]),
        )


@pytest.fixture
def mps_memory(monkeypatch):
    """Fake a 4 GiB GPU working set with 128 MiB already allocated.

    Yields the native override that sets maxBufferLength for the test.
    """
    from vllm_metal.pytorch_backend.mps_ops import _load_mps_module

    monkeypatch.setattr(torch.mps, "synchronize", lambda: None)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 128 << 20)
    monkeypatch.setattr(torch.mps, "recommended_max_memory", lambda: 4 << 30)
    override = _load_mps_module()._override_max_buffer_length_for_test
    override(4 << 30)
    try:
        yield override
    finally:
        override(-1)


@pytest.mark.parametrize(
    ("config_name", "fields", "width"),
    [
        ("Qwen3Config", {"hidden_size": 64, "intermediate_size": 192}, 192),
        ("OPTConfig", {"hidden_size": 64, "ffn_dim": 192}, 192),
        ("GPT2Config", {"n_embd": 64, "n_inner": 192}, 192),
        ("GPT2Config", {"n_embd": 64}, 256),
        ("WhisperConfig", {"d_model": 64, "decoder_ffn_dim": 192}, 192),
        ("PretrainedConfig", {"hidden_size": 64}, None),
    ],
)
def test_cache_budget_handles_model_dimensions(mps_memory, config_name, fields, width):
    import transformers

    from vllm_metal.pytorch_backend.worker import MPSWorker

    mps_memory(1 << 30)  # Both budgets below exceed one Metal buffer.
    hf = getattr(transformers, config_name)(**fields)
    worker = SimpleNamespace(
        cache_config=SimpleNamespace(
            kv_cache_memory_bytes=None, resolved_gpu_memory_utilization=0.5
        ),
        model_config=SimpleNamespace(
            hf_text_config=hf, get_hidden_size=lambda: hf.hidden_size
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
    )
    if width is None:
        with pytest.raises(ValueError, match="--kv-cache-memory-bytes"):
            MPSWorker.determine_available_memory(worker)
    else:
        expected = (2 << 30) - (128 << 20) - (512 << 20) - 8 * (width * 2 + 64 * 8) * 4
        assert MPSWorker.determine_available_memory(worker) == expected
    # Explicit budgets bypass dimension introspection, including unknown layouts.
    worker.cache_config.kv_cache_memory_bytes = 2 << 30
    worker.model_config = None
    assert MPSWorker.determine_available_memory(worker) == 2 << 30


_ATTENTION_LAYERS = ("a0", "a1", "a2")


def _mps_cache_config(*, hybrid=False, num_blocks=64):
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
    from vllm.v1.kv_cache_interface import AttentionSpec

    from tests.stub_runner import make_cache_config, make_cache_groups

    # 64 blocks of 16 KiB give each attention layer 1 MiB.
    attention = AttentionSpec(
        block_size=32, num_kv_heads=2, head_size=64, dtype=torch.float16
    )
    groups = make_cache_groups(attention, _ATTENTION_LAYERS, with_state=hybrid)
    config = SimpleNamespace(
        cache_config=make_cache_config(block_size=32),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    return get_kv_cache_config_from_groups(config, groups, num_blocks)


@pytest.mark.parametrize(
    ("hybrid", "kernel_sizes", "limit_mib"),
    [(False, [16], 3), (True, None, 4)],
)
def test_mps_kv_cache_matches_upstream(mps_memory, hybrid, kernel_sizes, limit_mib):
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.worker.utils import allocate_kv_cache, copy_kv_cache_blocks_inplace

    install()
    mps_memory(limit_mib << 20)
    config = _mps_cache_config(hybrid=hybrid)
    args = (config, torch.device("mps"), KVCacheLayout.LBNHC, kernel_sizes)
    expected = allocate_kv_cache(*args)
    actual = attn_utils.allocate_kv_cache(*args)
    # Both limits allow at most 2 MiB after strict 2 MiB heap rounding.
    storage = {v.untyped_storage() for v in actual.values()}
    assert sorted(buf.nbytes() for buf in storage) == [1 << 20, 2 << 20]
    torch.testing.assert_close(actual, expected, check_stride=True)
    for views in (expected, actual):
        # Write only attention layers. Overlaid state must reflect the same writes.
        for i, name in enumerate(_ATTENTION_LAYERS, 1):
            views[name][0].fill_(i)
        copy_kv_cache_blocks_inplace(
            list(views.values()), config.num_blocks, [KVCacheBlockCopy(0, 2)]
        )
    blocks = actual["a2"].unflatten(0, (config.num_blocks, -1))
    assert torch.all(blocks[2][0] == 3)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_mps_kv_cache_rejects_oversize_layer(mps_memory):
    install()
    mps_memory(4 << 20)
    config = _mps_cache_config(num_blocks=192)
    with pytest.raises(ValueError, match=f"a0.*{3 << 20} bytes.*one Metal buffer"):
        attn_utils.allocate_kv_cache(config, torch.device("mps"), KVCacheLayout.LBNHC)


def test_mps_allocator_preserves_custom_cpu_allocation():
    install()
    config = _mps_cache_config(num_blocks=1)
    backing = torch.zeros(config.kv_cache_tensors[0].size, dtype=torch.int8)
    views = attn_utils.allocate_kv_cache(
        config, torch.device("cpu"), KVCacheLayout.LBNHC, allocate=lambda size: backing
    )
    views["a0"].fill_(1)
    assert backing.any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize(
    ("fused", "num_tokens", "hidden_size", "float_weight"),
    [
        (False, 4, 128, False),
        (True, 4, 128, False),
        (True, 1, 1024, False),
        (True, 4, 1024, False),
        (True, 3, 1028, False),
        (False, 1, 5120, True),
        (True, 1, 5120, True),
        (False, 3, 1028, True),
        (True, 3, 1028, True),
    ],
    ids=[
        "plain",
        "residual",
        "decode",
        "batched-decode",
        "tail",
        "qwen38-float-weight",
        "qwen38-float-weight-residual",
        "float-weight-tail",
        "float-weight-residual-tail",
    ],
)
def test_rms_norm_parity(dtype, fused, num_tokens, hidden_size, float_weight):
    from vllm import ir

    import vllm_metal.pytorch_backend.normalization  # noqa: F401

    op = ir.ops.fused_add_rms_norm if fused else ir.ops.rms_norm
    args = op.generate_inputs(
        num_tokens=num_tokens, hidden_size=hidden_size, dtype=dtype, device="cpu"
    )
    args[-2].copy_(
        torch.tensor([1.25, 1.75, 0.75, 1.5], dtype=dtype).repeat(hidden_size // 4)
    )
    if float_weight:
        args = list(args)
        args[-2] = args[-2].float() + 0.00390625
    if fused:
        # This row distinguishes FP32 accumulation and cast-before-weight from
        # rounding the sum early or applying the learned weight before casting.
        args[0][0].fill_(1)
        args[1][0] = (
            torch.tensor([0.125, 0.375, 0.625, 0.875], dtype=dtype).repeat(
                hidden_size // 4
            )
            * torch.finfo(dtype).eps
        )
    with op.set_priority(["native"]):
        expected = op(*args)
    gpu_args = tuple(x.to("mps") if isinstance(x, torch.Tensor) else x for x in args)
    with op.set_priority(["torch_mps", "native"]):
        assert op.dispatch(*gpu_args).provider == "torch_mps"
        actual = op(*gpu_args)
    if fused:
        actual, residual = actual
        expected, expected_residual = expected
        torch.testing.assert_close(residual.cpu(), expected_residual, atol=0, rtol=0)
        torch.testing.assert_close(actual[0].cpu(), expected[0], atol=0, rtol=0)
        for original, gpu_arg in zip(args[:-1], gpu_args[:-1], strict=True):
            torch.testing.assert_close(gpu_arg.cpu(), original, atol=0, rtol=0)
    torch.testing.assert_close(actual.cpu(), expected, **op.get_tolerance(dtype))


def test_rms_norm_direct_fp32_preserves_pytorch_path():
    from vllm import ir

    from vllm_metal.pytorch_backend import normalization

    op = ir.ops.rms_norm
    args = op.generate_inputs(
        num_tokens=2, hidden_size=8, dtype=torch.float32, device="cpu"
    )
    with op.set_priority(["native"]):
        expected = op(*args)
    gpu_args = tuple(x.to("mps") if isinstance(x, torch.Tensor) else x for x in args)
    with patch.object(
        normalization,
        "_normalization_library",
        side_effect=AssertionError("FP32 direct calls must stay on the PyTorch path"),
    ) as kernel_loader:
        # Match Omni's direct call, without the IR registry's supports_args check.
        actual = normalization.rms_norm(*gpu_args)
        kernel_loader.assert_not_called()
    assert actual.dtype == torch.float32
    torch.testing.assert_close(
        actual.cpu(), expected, **op.get_tolerance(torch.float32)
    )
    for original, gpu_arg in zip(args[:-1], gpu_args[:-1], strict=True):
        torch.testing.assert_close(gpu_arg.cpu(), original, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("fused", "strided_arg", "float_weight"),
    [
        (True, 0, False),
        (True, 1, False),
        (True, 2, False),
        (False, 1, True),
        (True, 0, True),
    ],
    ids=["input", "residual", "weight", "plain-float-weight", "residual-float-weight"],
)
def test_rms_norm_falls_back_for_noncontiguous_inputs(fused, strided_arg, float_weight):
    from vllm import ir

    from vllm_metal.pytorch_backend import normalization

    op = ir.ops.fused_add_rms_norm if fused else ir.ops.rms_norm
    args = list(
        op.generate_inputs(
            num_tokens=4,
            hidden_size=1024,
            dtype=torch.bfloat16,
            epsilon=1e-3,
            device="mps",
        )
    )
    if float_weight:
        args[-2] = args[-2].float() + 0.00390625
    source = args[strided_arg]
    storage = torch.empty(
        (*source.shape[:-1], source.shape[-1] * 2), device="mps", dtype=source.dtype
    )
    args[strided_arg] = storage[..., ::2]
    args[strided_arg].copy_(source)
    assert not args[strided_arg].is_contiguous()
    before = [arg.cpu() if isinstance(arg, torch.Tensor) else arg for arg in args]
    with op.set_priority(["native"]):
        expected = op(*before)
    with (
        op.set_priority(["torch_mps", "native"]),
        patch.object(
            normalization,
            "_add_rms_norm_kernel" if fused else "_normalization_library",
            side_effect=AssertionError(
                "Noncontiguous inputs must bypass the Metal kernel"
            ),
        ) as kernel_loader,
    ):
        assert op.dispatch(*args).provider == "torch_mps"
        actual = op(*args)
        kernel_loader.assert_not_called()
    actual_rows = actual if fused else (actual,)
    expected_rows = expected if fused else (expected,)
    for result, reference in zip(actual_rows, expected_rows, strict=True):
        torch.testing.assert_close(
            result.cpu(), reference, **op.get_tolerance(args[0].dtype)
        )
    for arg, original in zip(args[:-1], before[:-1], strict=True):
        torch.testing.assert_close(arg.cpu(), original, atol=0, rtol=0)


@pytest.mark.parametrize("case", ["empty", "unweighted", "partial-variance"])
def test_residual_rms_norm_retains_native_fallback(case):
    from vllm import ir

    import vllm_metal.pytorch_backend.normalization  # noqa: F401

    op = ir.ops.fused_add_rms_norm
    args = list(
        op.generate_inputs(
            num_tokens=0 if case == "empty" else 1,
            hidden_size=1024,
            dtype=torch.bfloat16,
            device="cpu",
        )
    )
    if case == "unweighted":
        args[2] = None
    elif case == "partial-variance":
        args.append(512)
    with op.set_priority(["native"]):
        expected = op(*args)
    gpu_args = tuple(
        arg.to("mps") if isinstance(arg, torch.Tensor) else arg for arg in args
    )
    with op.set_priority(["torch_mps", "native"]):
        assert op.dispatch(*gpu_args).provider == "native"
        actual = op(*gpu_args)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(
            result.cpu(), reference, **op.get_tolerance(torch.bfloat16)
        )


def test_shortconv_checkpoint_survives_resume(hybrid_state):
    from vllm_metal.pytorch_backend.input_ops import preprocess_state
    from vllm_metal.pytorch_backend.runner import MPSKVBlockZeroer

    device = torch.device("mps")
    cache = torch.arange(12, dtype=torch.float16, device=device).reshape(3, 2, 2)
    checkpoint = cache[2].clone()
    zeroer = MPSKVBlockZeroer([cache.flatten()], num_blocks=3)
    config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["conv"])])
    context = SimpleNamespace(
        static_forward_context={"conv": SimpleNamespace(kv_cache=[cache])}
    )
    state = hybrid_state
    state._mamba_state_idx_gpu.copy_(torch.tensor([-1, 0], device=device))
    state._mamba_ctx = SimpleNamespace(mamba_group_ids=[0], block_size=4)
    state.vllm_config.compilation_config = context
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping=torch.tensor([1], device=device, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=device, dtype=torch.int32),
    )
    tables = (torch.tensor([[2, 0]], device=device, dtype=torch.int32),)
    computed = torch.tensor([0, 4], device=device, dtype=torch.int32)

    # Resume the four-token prefix in block 2, continuing in recycled block 0.
    expected = cache.clone()
    expected[0].zero_()
    zeroer.zero_block_ids([0])
    assert torch.equal(cache, expected)
    preprocess_state(state, batch, tables, config, computed)
    assert torch.equal(cache[0], checkpoint)

    # Advancing within the same block must not reload or mutate the checkpoint.
    cache[0].add_(1)
    computed[1] = 5
    preprocess_state(state, batch, tables, config, computed)
    assert torch.equal(cache[0], checkpoint + 1)
    assert torch.equal(cache[2], checkpoint)

    # Re-admission at the cached prefix must restore the original state again.
    state._mamba_state_idx_gpu[1] = 0
    computed[1] = 4
    preprocess_state(state, batch, tables, config, computed)
    assert torch.equal(cache[0], checkpoint)
    assert torch.equal(cache[2], checkpoint)


def test_shortconv_claims_no_state_inside_a_prompt_chunk():
    from vllm.config import CacheConfig
    from vllm.model_executor.layers.mamba.abstract import (
        get_kv_cache_checkpoint_alignment,
    )
    from vllm.model_executor.layers.mamba.short_conv import ShortConv

    install()
    # The constructor needs a model config; only the class matters here.
    layer = ShortConv.__new__(ShortConv)
    config = SimpleNamespace(
        cache_config=CacheConfig(enable_prefix_caching=True),
        compilation_config=SimpleNamespace(static_forward_context={"conv": layer}),
    )

    assert get_kv_cache_checkpoint_alignment(config) is None


@pytest.mark.parametrize("logits_mode", [False, True])
@pytest.mark.parametrize("num_logprobs", [0, 2])
def test_mps_logprobs(mps_worker, num_logprobs, logits_mode):
    mps_worker.run(_check_logprobs, num_logprobs, logits_mode)


def _check_logprobs(num_logprobs, logits_mode):
    # Include the selected token even outside top-k, with correct tie ranks.
    logits = torch.tensor([[3.0, 3.0, 1.0, -2.0], [1.0, 5.0, 2.0, 0.0]])
    _assert_logprobs_match_fp64(logits, [2, 1], num_logprobs, logits_mode)


def test_chunked_logprobs_match_fp64_reference(mps_worker):
    mps_worker.run(_check_chunked_logprobs)


def _check_chunked_logprobs():
    from vllm_metal.pytorch_backend.sampling import _MAX_LOGPROB_CHUNK_ELEMENTS

    # bf16 rows as wide as Qwen3.5's vocabulary check the fp32 normalizer, and
    # they fill one scoring chunk and part of a second.
    vocab_size = 248320
    num_rows = _MAX_LOGPROB_CHUNK_ELEMENTS // vocab_size + 7
    torch.manual_seed(0)
    logits = (torch.randn(num_rows, vocab_size) * 4).bfloat16()
    _assert_logprobs_match_fp64(logits, logits.argmin(-1).tolist(), num_logprobs=2)


def _assert_logprobs_match_fp64(logits, sampled, num_logprobs, logits_mode=False):
    from vllm.v1.worker.gpu.sample.logprob import compute_topk_scores

    from vllm_metal.platform import MetalPlatform

    MetalPlatform.register_triton_kernel_overrides()
    install()
    actual = compute_topk_scores(
        logits.to("mps"),
        num_logprobs,
        torch.tensor(sampled, device="mps"),
        logits_mode=logits_mode,
    )
    # CPU fp32 log_softmax drifts by 1e-4 at a 248k vocabulary; fp64 does not.
    expected = logits.double() if logits_mode else logits.double().log_softmax(-1)
    expected = expected.float()
    selected = logits.gather(-1, torch.tensor(sampled)[:, None])
    assert actual.logprobs.device.type == "mps"
    assert actual.logprob_token_ids[:, 0].tolist() == sampled
    ranks = (logits >= selected).sum(-1)
    assert actual.selected_token_ranks.tolist() == ranks.tolist()
    torch.testing.assert_close(
        actual.logprobs.cpu(), expected.gather(-1, actual.logprob_token_ids.cpu())
    )
    torch.testing.assert_close(
        actual.logprobs[:, 1:].cpu(), expected.topk(num_logprobs, -1).values
    )


def test_prompt_logprobs_match_cpu_reference(mps_worker):
    mps_worker.run(_check_prompt_logprobs)


def _check_prompt_logprobs():
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker

    from vllm_metal.platform import MetalPlatform

    MetalPlatform.register_triton_kernel_overrides()
    install()
    device = torch.device("mps")
    worker = PromptLogprobsWorker(4, device)
    prompt_lens = np.array([8, 4, 150, 4])
    for req_id, slot, k in (("b", 0, 0), ("c", 1, None), ("a", 2, 2), ("d", 3, 1)):
        worker.add_request(req_id, slot, SamplingParams(prompt_logprobs=k))
    torch.manual_seed(0)
    all_ids = torch.randint(0, 32, (4, 160), dtype=torch.int32, device=device)
    computed = torch.zeros(4, dtype=torch.int32, device=device)
    chunk_rows = []

    def logits_fn(hidden_states):
        chunk_rows.append(hidden_states.shape[0])
        return hidden_states

    def step(req_ids, slots, done, scheduled):
        slots_np = np.array(slots)
        cu_np = np.concatenate([[0], np.cumsum(scheduled)]).astype(np.int32)
        logits = torch.randn(int(cu_np[-1]), 32, device=device)
        batch = SimpleNamespace(
            req_ids=req_ids,
            idx_mapping=torch.tensor(slots_np, dtype=torch.int32, device=device),
            idx_mapping_np=slots_np,
            num_tokens=int(cu_np[-1]),
            query_start_loc=torch.tensor(cu_np, device=device),
            query_start_loc_np=cu_np,
            num_computed_prefill_tokens_np=np.array(done),
            num_scheduled_tokens=np.array(scheduled),
            prefill_len_np=prompt_lens[slots_np],
        )
        computed[batch.idx_mapping.long()] = torch.tensor(
            done, dtype=torch.int32, device=device
        )
        out = worker.compute_prompt_logprobs(
            logits_fn, logits, batch, all_ids, computed, prompt_lens
        )
        return out, logits.cpu().log_softmax(-1), cu_np

    # Slots out of batch order; "b" spans both steps and "d" is decoding.
    first, first_expected, first_cu = step(
        ["a", "b", "c", "d"], [2, 0, 1, 3], [0, 0, 0, 9], [150, 5, 4, 1]
    )
    second, second_expected, _ = step(["b"], [0], [5], [3])
    assert sorted(first) == ["a"] and sorted(second) == ["b"]
    assert chunk_rows == [128, 32, 3]
    ids = all_ids.cpu().long()
    cases = (
        (first["a"], first_expected[:149], ids[2, 1:150], 2),
        (
            second["b"],
            torch.cat([first_expected[first_cu[1] : first_cu[2]], second_expected[:2]]),
            ids[0, 1:8],
            0,
        ),
    )
    for actual, expected, targets, k in cases:
        expected_target = expected.gather(-1, targets[:, None])
        assert actual.logprob_token_ids.shape == (len(targets), k + 1)
        assert actual.logprob_token_ids[:, 0].tolist() == targets.tolist()
        torch.testing.assert_close(actual.logprobs[:, 0].cpu(), expected_target[:, 0])
        torch.testing.assert_close(
            actual.logprobs[:, 1:].cpu(), expected.topk(k, -1).values
        )
        ranks = (expected >= expected_target).sum(-1)
        assert actual.selected_token_ranks.tolist() == ranks.tolist()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,heads,kv_heads,head_size,gapped_heads",
    [(1, 16, 8, 128, False), (37, 3, 1, 64, False), (37, 4, 2, 64, True)],
)
def test_rope_matches_upstream(dtype, rows, heads, kv_heads, head_size, gapped_heads):
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    from vllm_metal.pytorch_backend.rotary import apply_rope

    # Packed projections exercise row strides and nonzero storage offsets.
    widths = [heads * head_size, kv_heads * head_size, kv_heads * head_size]
    packed = torch.randn(rows + 1, sum(widths), device="mps", dtype=dtype)
    q, k, _ = packed[1:].split(widths, dim=-1)
    if gapped_heads:
        q = q.view(rows, heads, head_size)[:, ::2]
        k = k.view(rows, kv_heads, head_size)[:, ::2]
    positions = torch.randperm(64, device="mps")[:rows]
    cache = torch.randn(64, head_size, device="mps", dtype=dtype)
    expected = RotaryEmbedding.forward_static(
        positions, q, k, head_size, head_size, cache, True
    )
    actual = apply_rope(positions, q, k, cache, head_size)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


def test_vision_encoder_attention_runs_on_mps():
    # Upstream registers this op for the platform's CPU key only.
    from vllm.v1.attention.ops.vit_attn_wrappers import vit_torch_sdpa_wrapper

    install()
    q, k, v = torch.randn(3, 1, 9, 4, 64).unbind(0)
    cu_seqlens = torch.tensor([0, 2, 9], dtype=torch.int32)
    expected = vit_torch_sdpa_wrapper(q, k, v, cu_seqlens=cu_seqlens)
    actual = vit_torch_sdpa_wrapper(
        q.to("mps"), k.to("mps"), v.to("mps"), cu_seqlens=cu_seqlens.to("mps")
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("logprobs", [None, 5])
def test_chunked_verification_matches_full_batch(mps_worker, logprobs):
    """Verify fixed logits in a fresh worker."""
    mps_worker.run(_check_chunked_verification, logprobs)


def _check_chunked_verification(logprobs):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler

    from vllm_metal.platform import MetalPlatform

    MetalPlatform.register_triton_kernel_overrides()
    install()
    state = RequestState(4, 64, 16, 0, 64, torch.device("mps"))
    sampler = Sampler(
        SimpleNamespace(reasoning_config=None, speculative_config=None),
        4,
        64,
        torch.device("mps"),
        state,
    )
    state.prefill_len.np[:] = 10
    state.prefill_len.copy_to_uva()
    for slot in range(4):
        sampler.add_request(slot, SamplingParams(temperature=0, logprobs=logprobs))
    sampler.apply_staged_writes()
    verifier = rejection_sampler.RejectionSampler(
        sampler,
        SimpleNamespace(
            num_speculative_tokens=3,
            enable_adaptive_verification=False,
            rejection_sample_method="standard",
            fly_entropy_threshold=0.3,
            fly_entropy_top_k=3,
        ),
        torch.device("mps"),
    )
    widths = np.array([4, 4, 3, 1], dtype=np.int32)
    cu_np = np.array([0, 4, 8, 11, 12], dtype=np.int32)
    slots_np = np.array([3, 0, 2, 1])

    def to_device(values):
        return torch.tensor(values, device="mps", dtype=torch.int32)

    batch = SimpleNamespace(
        num_reqs=4,
        input_ids=to_device([0, 1, 2, 3, 0, 5, 9, 7, 0, 2, 3, 0]),
        positions=to_device([10, 11, 12, 13, 10, 11, 12, 13, 8, 9, 10, 8]),
        logits_indices=torch.arange(12, device="mps"),
        idx_mapping=to_device(slots_np),
        idx_mapping_np=slots_np,
        expanded_idx_mapping=to_device(np.repeat(slots_np, widths)),
        expanded_local_pos=to_device([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 0]),
        cu_num_logits=to_device(cu_np),
        cu_num_logits_np=cu_np,
        seq_lens=to_device([14, 14, 11, 9]),
        seq_lens_cpu_upper_bound=torch.tensor([14, 14, 11, 9]),
    )
    winners = to_device([1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 6]).long()
    logits = torch.arange(64, device="mps", dtype=torch.float32).repeat(12, 1) / 100
    logits.scatter_(1, winners[:, None], 10)
    # Chunk/full oracle from vLLM v0.32.0,
    # tests/v1/worker/test_gpu_rejection_sampler_chunking.py. Keep real verification
    # and our fixed acceptance/prefill expectations instead of its fake verifier.
    rejection_sampler.get_max_chunk_logits = lambda _: 1024
    full = verifier(logits, batch)
    rejection_sampler.get_max_chunk_logits = lambda _: 4
    chunked = verifier(logits, batch)
    assert full.num_sampled.tolist() == [4, 2, 1, 0]
    assert full.num_rejected.tolist() == [0, 2, 2, 0]
    assert full.sampled_token_ids.tolist() == [
        [1, 2, 3, 4],
        [5, 6, -1, -1],
        [2, -1, -1, -1],
        [6, -1, -1, -1],
    ]
    assert torch.equal(chunked.num_sampled, full.num_sampled)
    assert torch.equal(chunked.num_rejected, full.num_rejected)
    assert torch.equal(chunked.sampled_token_ids, full.sampled_token_ids)
    if logprobs is None:
        assert full.logprobs_tensors is None and chunked.logprobs_tensors is None
    else:
        scores = full.logprobs_tensors
        chunked_scores = chunked.logprobs_tensors
        assert scores is not None and chunked_scores is not None
        kept = torch.tensor([0, 1, 2, 3, 4, 5, 8], device="mps")
        torch.testing.assert_close(scores.logprob_token_ids[kept, 0], winners[kept])
        expected = logits.log_softmax(-1).gather(1, winners[:, None])[:, 0]
        torch.testing.assert_close(scores.logprobs[kept, 0], expected[kept])
        assert scores.cu_num_generated_tokens == cu_np.tolist()
        assert torch.equal(chunked_scores.logprob_token_ids, scores.logprob_token_ids)
        assert torch.equal(chunked_scores.logprobs, scores.logprobs)
        assert torch.equal(
            chunked_scores.selected_token_ranks, scores.selected_token_ranks
        )
        assert chunked_scores.cu_num_generated_tokens == scores.cu_num_generated_tokens


def test_eagle3_draft_decode_inputs_run_on_mps(mps_worker):
    mps_worker.run(_check_eagle3_draft_decode_inputs)


def _check_eagle3_draft_decode_inputs():
    from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator

    from vllm_metal.pytorch_backend.bindings import register_kernel_overrides

    register_kernel_overrides()
    device = torch.device("mps")
    buffers = SimpleNamespace(
        input_ids=torch.zeros(4, dtype=torch.int32, device=device),
        positions=torch.tensor([5, 9, 7, 7], device=device),
        query_start_loc=torch.full((5,), 7, dtype=torch.int32, device=device),
        seq_lens=torch.full((4,), 7, dtype=torch.int32, device=device),
    )
    speculator = SimpleNamespace(
        draft_tokens=torch.tensor([[11, 0], [12, 0], [0, 0], [0, 0]], device=device),
        input_buffers=buffers,
        sample_src_positions=torch.tensor([3, 4, 0, 0], device=device),
        max_model_len=10,
        max_num_reqs=4,
        advance_draft_positions=True,
    )
    batch = SimpleNamespace(
        seq_lens=torch.tensor([6, 10, 0, 0], dtype=torch.int32, device=device)
    )
    num_rejected = torch.tensor([1, 0], dtype=torch.int32, device=device)

    EagleSpeculator._prepare_decode_inputs(
        speculator,
        batch,
        num_rejected,
        num_reqs=2,
        skip_attn=False,
        batch_desc=None,
    )

    assert buffers.input_ids.tolist() == [11, 12, 0, 0]
    # The second request is at max_model_len, so its position and length clamp.
    assert buffers.positions.tolist() == [6, 9, 7, 7]
    assert buffers.seq_lens.tolist() == [6, 10, 0, 0]
    assert buffers.query_start_loc.tolist() == [0, 1, 2, 2, 2]
    assert speculator.sample_src_positions.tolist() == [4, 5, 0, 0]


def test_mrope_positions_preserve_ragged_prefill_and_decode():
    from vllm_metal.pytorch_backend.input_ops import prepare_rope_positions

    state = SimpleNamespace(
        num_dims=3,
        max_model_len=8,
        positions=torch.full((3, 7), -1, device="mps", dtype=torch.int64),
        prefill_positions=SimpleNamespace(
            gpu=torch.arange(4 * 3 * 8, device="mps").reshape(12, 8)
        ),
        prefill_delta=SimpleNamespace(gpu=torch.tensor([0, 7, 0, 0], device="mps")),
    )
    prepare_rope_positions(
        state,
        torch.tensor([3, 1], device="mps"),
        torch.tensor([0, 2, 5], device="mps"),
        torch.tensor([0, 4, 0, 3], device="mps"),
        torch.tensor([1, 2, 4, 5, 6, 999], device="mps"),
    )
    assert state.positions.cpu().tolist() == [
        [73, 74, 11, 12, 13, 0, -1],
        [81, 82, 11, 12, 13, 0, -1],
        [89, 90, 11, 12, 13, 0, -1],
    ]


def test_mps_penalties_match_upstream():
    """Verify repetition, frequency, presence penalties and draft-window counts."""
    from vllm.model_executor.layers.utils import apply_penalties as reference

    from vllm_metal.pytorch_backend.sampling import apply_penalties, bincount

    vocab_size = 36
    torch.manual_seed(11)
    logits = torch.randn(5, vocab_size, dtype=torch.float32) * 3.0
    logits[2, 5] = -float("inf")
    # Include token 31 to verify signed int32 sign-bit packing/unpacking.
    prompts = torch.tensor([[0, 31], [2, 3], [5, 6]])
    outputs = torch.tensor([[1, 1], [0, 3], [5, 7]])
    rep = torch.tensor([1.2, 1.5, 1.0])
    freq = torch.tensor([0.3, 0.5, 0.0])
    pres = torch.tensor([0.2, 0.4, 0.0])
    # Slot 1 drafts token 3. Slot 0's prefill placeholder must leave counts unchanged.
    slots = [1, 1, 2, 0, 0]
    row_prompts = prompts[slots]
    row_outputs = torch.tensor(
        [[0, 3, -1], [0, 3, 3], [5, 7, -1], [1, 1, -1], [1, 1, -1]]
    )
    row_outputs_ref = torch.where(row_outputs >= 0, row_outputs, vocab_size)
    with torch.compiler.set_stance("force_eager"):
        expected = reference(
            logits.clone(),
            row_prompts,
            row_outputs_ref,
            pres[slots],
            freq[slots],
            rep[slots],
        )

    ids = torch.cat([prompts, outputs], dim=1).to("mps")
    # Pre-fill with stale non-zero values to confirm bincount clears reused slots.
    mask = torch.full((3, 2), -1, dtype=torch.int32, device="mps")
    counts = torch.full((3, vocab_size), 99, dtype=torch.int32, device="mps")
    init_slots = torch.tensor([0, 1, 2], device="mps")
    bincount(
        init_slots,
        ids,
        torch.tensor([2, 2, 2], device="mps"),
        torch.tensor([4, 4, 4], device="mps"),
        mask,
        counts,
        4,
    )
    actual = logits.to("mps")
    apply_penalties(
        actual,
        torch.tensor(slots, dtype=torch.int32, device="mps"),
        torch.tensor([0, 3, 7, 1, -1], dtype=torch.int32, device="mps"),
        torch.tensor([0, 1, 0, 0, 1], dtype=torch.int32, device="mps"),
        rep.to("mps"),
        freq.to("mps"),
        pres.to("mps"),
        mask,
        counts,
    )
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("with_metadata", [False, True])
def test_omni_macos_transport_handles_long_names_and_page_padding(with_metadata):
    pytest.importorskip("vllm_omni")
    from vllm_metal.pytorch_backend.omni_connector import MetalSharedMemoryConnector

    connector = MetalSharedMemoryConnector({})
    key = "speech-" + "long-request-id-" * 8
    try:
        ok, size, metadata = connector.put("0", "1", key, {"frame": 7})
        assert ok
        connector.reap_consumed()
        result = connector.get("0", "1", key, metadata if with_metadata else None)
        assert result == ({"frame": 7}, size)
        assert connector.get("0", "1", key) is None
    finally:
        connector.close()


@pytest.mark.parametrize(
    "pooled",
    [
        pytest.param(False, id="dense"),
        pytest.param(True, id="pooled", marks=pytest.mark.slow),
    ],
)
def test_gdn_state_carries_across_chunked_prefill_and_decode(pooled):
    """Preserve #1244's resumed-prefill regression above INT_MAX fp32 elements.

    The shared kernel copies the slot into private state before recurrence,
    avoiding MPSGraph matmuls on the pooled view. Metal wires the whole buffer
    on first use, so the large-pool case remains slow.
    """
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID

    from vllm_metal.pytorch_backend.models.qwen3_5 import _gdn_core
    from vllm_metal.pytorch_backend.mps_ops import _load_mps_module

    pool_bytes = (2**31 + (1 << 20)) * 4
    if pooled and (
        _load_mps_module().max_buffer_length() <= pool_bytes
        or torch.mps.recommended_max_memory() < 2 * pool_bytes
    ):
        pytest.skip("Needs a Metal buffer past INT_MAX fp32 elements, with headroom")
    k_heads, v_heads, k_dim, v_dim, width = 2, 4, 32, 8, 4
    channels = 2 * k_heads * k_dim + v_heads * v_dim
    layer = SimpleNamespace(
        key_dim=k_heads * k_dim,
        value_dim=v_heads * v_dim,
        tp_size=1,
        head_k_dim=k_dim,
        head_v_dim=v_dim,
        activation="silu",
        conv1d=SimpleNamespace(
            weight=torch.randn(channels, 1, width, device="mps"), bias=None
        ),
        A_log=torch.randn(v_heads, device="mps"),
        dt_bias=torch.randn(v_heads, device="mps"),
        kv_cache=[
            torch.randn(4, width - 1, channels, device="mps"),
            torch.randn(4, v_heads, v_dim, k_dim, device="mps"),
        ],
    )
    if pooled:
        pool = torch.empty(pool_bytes // 4, device="mps")
        start = 0
        for i, t in enumerate(layer.kv_cache):
            layer.kv_cache[i] = pool[start : start + t.numel()].view_as(t).copy_(t)
            start += t.numel()
    untouched = [t[2].clone() for t in layer.kv_cache]
    qkv = torch.randn(76, channels, device="mps")
    ba = torch.randn(76, 2 * v_heads, device="mps")
    b, a = ba.chunk(2, dim=-1)

    def step(lo, hi, decode, resumed):
        # A padded decode row rides along with every prefill; it must stay untouched.
        x = torch.cat([qkv[:1] * 0, qkv[lo:hi]])
        md = SimpleNamespace(
            num_decodes=2 if decode else 1,
            num_decode_tokens=2 if decode else 1,
            num_prefills=0 if decode else 1,
            num_prefill_tokens=0 if decode else hi - lo,
            non_spec_state_indices_tensor=torch.tensor([PAD_SLOT_ID, 1], device="mps"),
            non_spec_query_start_loc=torch.tensor([0, 1, 1 + hi - lo], device="mps"),
            has_initial_state=torch.tensor([False, resumed], device="mps"),
        )
        # vLLM's GDN forward passes strided b/a views and an uninitialized output.
        step_b, step_a = torch.cat([ba[:1], ba[lo:hi]]).chunk(2, dim=-1)
        out = torch.full((len(x), v_heads, v_dim), float("nan"), device="mps")
        _gdn_core(layer, x, step_b, step_a, out, md)
        assert out[0].isnan().all()
        return out[1:].cpu()

    got = torch.cat(
        [step(0, 70, False, False), step(70, 75, False, True), step(75, 76, True, True)]
    )

    weight = layer.conv1d.weight[:, 0].cpu()
    tail, state = torch.zeros(width - 1, channels), torch.zeros(v_heads, k_dim, v_dim)
    for t in range(76):
        hist = torch.cat([tail, qkv[t : t + 1].cpu()])
        x, tail = torch.nn.functional.silu((hist.T * weight).sum(-1)), hist[1:]
        q, k, v = x.split([k_heads * k_dim, k_heads * k_dim, v_heads * v_dim])
        q, k = (
            torch.nn.functional.normalize(
                y.view(k_heads, k_dim), dim=-1
            ).repeat_interleave(2, 0)
            for y in (q, k)
        )
        g = -torch.exp(layer.A_log.cpu()) * torch.nn.functional.softplus(
            a[t].cpu() + layer.dt_bias.cpu()
        )
        state = state * torch.exp(g)[:, None, None]
        delta = (
            v.view(v_heads, v_dim) - torch.einsum("hk,hkv->hv", k, state)
        ) * torch.sigmoid(b[t].cpu())[:, None]
        state = state + k[:, :, None] * delta[:, None, :]
        torch.testing.assert_close(
            got[t],
            torch.einsum("hk,hkv->hv", q * k_dim**-0.5, state),
            atol=1e-4,
            rtol=1e-4,
        )
    torch.testing.assert_close(
        layer.kv_cache[1][1].cpu().transpose(-1, -2),
        state,
        atol=1e-4,
        rtol=1e-4,
    )
    assert all(
        torch.equal(t[2], u) for t, u in zip(layer.kv_cache, untouched, strict=True)
    )


def test_seeded_sampling_preserves_distribution_and_batch_isolation(mps_worker):
    # vLLM registers overrides at worker startup, before optional libraries load.
    mps_worker.run(_check_seeded_sampling)


def _check_seeded_sampling():
    from vllm.v1.worker.gpu.sample import sampler

    from vllm_metal.pytorch_backend.bindings import register_kernel_overrides

    register_kernel_overrides()
    install()
    gumbel_sample = sampler.gumbel_sample
    rows = 8192
    # Cross a reduction-block boundary, including a partial final block.
    token_ids = torch.tensor([0, 1023, 1024])
    logits = torch.full((1, 1025), -float("inf"))
    logits[:, token_ids] = torch.tensor([0.2, 0.3, 0.5]).log()
    logits = logits.to("mps").expand(rows, -1)
    mapping = torch.zeros(rows, dtype=torch.int32, device="mps")
    positions = torch.arange(rows, device="mps")
    seed = torch.tensor([42], device="mps")
    temperature = torch.ones(1, device="mps")
    actual = gumbel_sample(logits, mapping, temperature, seed, positions, False, False)
    frequencies = torch.bincount(actual.cpu(), minlength=1025)[token_ids] / rows
    torch.testing.assert_close(
        frequencies, torch.tensor([0.2, 0.3, 0.5]), atol=0.02, rtol=0
    )
    # Request scheduling must not change the random stream for a given position.
    order = torch.arange(rows - 1, -1, -1, device="mps")
    reordered = gumbel_sample(
        logits, mapping, temperature, seed, positions[order], False, False
    )
    assert torch.equal(actual[order], reordered)
    greedy = gumbel_sample(
        logits, mapping, temperature * 0, seed, positions, False, False
    )
    assert greedy.eq(1024).all()


def test_mrv2_sampling_filters_preserve_request_mapping(mps_worker):
    mps_worker.run(_check_mrv2_sampling_filters)


def _check_mrv2_sampling_filters():
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    from vllm_metal.pytorch_backend.bindings import register_kernel_overrides

    register_kernel_overrides()
    install()
    state = RequestState(4, 64, 16, 0, 64, torch.device("mps"))
    state.prompt_len.np[:] = 10
    state.prompt_len.copy_to_uva()
    sampler = Sampler(
        SimpleNamespace(reasoning_config=None, speculative_config=None),
        4,
        5,
        torch.device("mps"),
        state,
    )
    params = [
        SamplingParams(temperature=0),
        SamplingParams(temperature=0.5, top_k=2, top_p=0.95, seed=17),
        SamplingParams(
            temperature=1,
            top_k=3,
            top_p=0.7,
            min_p=0.2,
            seed=42,
        ),
    ]
    for slot, param in enumerate(params):
        sampler.add_request(slot, param)
    sampler.apply_staged_writes()
    slots = np.array([2, 0, 1])
    mapping = torch.tensor(slots, device="mps", dtype=torch.int32)
    logits = torch.tensor(
        [
            [2.0, 3.0, 4.0, 5.0, 1.0],
            [0.0, 1.0, 2.0, 3.0, 4.0],
            [0.0, 4.0, 4.0, 0.0, 0.0],
        ],
        device="mps",
    )
    zeros = torch.zeros(3, device="mps", dtype=torch.int32)

    def sample(position):
        return sampler.sample(
            logits,
            mapping,
            mapping,
            slots,
            torch.full((3,), position, device="mps"),
            zeros,
            zeros,
            np.full(3, position + 1),
        )

    first, processed = sample(10)
    assert first[:2].tolist() == [3, 4]
    assert first[2].item() in (1, 2)
    assert processed[0].isfinite().tolist() == [False, False, False, True, False]
    assert processed[2, 1:3].tolist() == [8.0, 8.0]
    assert processed[2].isfinite().tolist() == [False, True, True, False, False]
    assert torch.equal(sample(10)[0], first)


@pytest.mark.parametrize(
    "filters",
    [
        pytest.param({"k": [20, 2048, 7, 1]}, id="top-k"),
        pytest.param({"p": [1.0, 0.9, 0.5, 0.75]}, id="top-p"),
        pytest.param(
            {"k": [20, 2048, 7, 1], "p": [1.0, 0.9, 0.5, 0.75]}, id="top-k-and-p"
        ),
    ],
)
@pytest.mark.parametrize("sampling_module", ["sampler", "states"])
def test_mps_sampling_filter_matches_upstream_on_padded_rows_without_sort(
    mps_worker, filters, sampling_module
):
    mps_worker.run(_check_mps_sampling_filter_on_padded_rows, filters, sampling_module)


def test_mps_sampler_matches_upstream_with_padding(mps_worker):
    """Padded MPS rows preserve upstream draws and token-ID ties."""
    mps_worker.run(_check_mps_sampler_against_upstream)


def _check_mps_sampling_filter_on_padded_rows(filters, sampling_module):
    register_kernel_overrides()
    install()
    filter_logits = {
        "sampler": sampler.apply_top_k_top_p,
        "states": states.apply_top_k_top_p,
    }[sampling_module]
    logits = torch.randn((4, 2048), generator=torch.Generator().manual_seed(123)) * 2.5
    cpu_filters = {
        "k": None,
        "p": None,
        **{name: torch.tensor(values) for name, values in filters.items()},
    }
    mps_filters = {
        "k": None,
        "p": None,
        **{
            name: torch.tensor(values, device="mps") for name, values in filters.items()
        },
    }
    expected = apply_top_k_top_p_pytorch(logits.clone(), **cpu_filters)
    padded = torch.nn.functional.pad(logits.to("mps"), (1, 2), value=1000.0)
    sliced = padded[:, 1:-2]

    with patch.object(
        torch.Tensor, "sort", side_effect=AssertionError("Unexpected sort")
    ):
        actual = filter_logits(sliced, **mps_filters)

    assert torch.equal(actual.cpu(), expected)
    assert actual.data_ptr() == sliced.data_ptr()
    assert padded[:, 0].eq(1000.0).all()
    assert padded[:, -2:].eq(1000.0).all()


def test_mps_top_k_top_p_matches_upstream_with_one_dominant_token():
    logits = torch.tensor(
        [[0.0] + [tail] * 999 + [-40.0] * 3096 for tail in (-14.0, -15.9)]
    )
    top_k = torch.tensor([1000, 1000], dtype=torch.int32)
    top_p = torch.full((2,), 0.999999)
    expected = apply_top_k_top_p_pytorch(logits.clone(), top_k, top_p)

    actual = apply_top_k_top_p(logits.to("mps"), top_k.to("mps"), top_p.to("mps")).cpu()

    # Equal-score tokens can have different IDs across sort implementations.
    assert torch.equal(actual.sort(dim=-1).values, expected.sort(dim=-1).values)


def test_mps_top_p_keeps_half_the_candidates_when_all_logits_tie():
    logits = torch.full((1, 2000), 1.5, device="mps")
    expected = torch.tensor([[-torch.inf] * 1000 + [1.5] * 1000])

    actual = apply_top_k_top_p(logits, None, torch.tensor([0.5], device="mps"))

    assert torch.equal(actual.cpu().sort(dim=-1).values, expected)


@pytest.mark.parametrize("row_stride", [0, 2], ids=["broadcast", "overlap"])
def test_mps_sampling_filter_does_not_write_overlapping_rows(row_stride):
    storage = torch.arange(6.0, 0.0, -1.0, device="mps")
    logits = storage.as_strided((2, 4), (row_stride, 1))
    top_k = torch.tensor([1, 3], dtype=torch.int32)
    expected = apply_top_k_top_p_pytorch(logits.cpu().clone(), top_k, None)

    actual = apply_top_k_top_p(logits, top_k.to("mps"), None)

    assert torch.equal(actual.cpu(), expected)
    assert storage.tolist() == [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]


def test_mps_top_p_preserves_top_k_for_positive_infinity():
    logits = torch.tensor([[float("inf"), 3.0, 2.0, 1.0]])
    top_k = torch.tensor([2], dtype=torch.int32)
    top_p = torch.tensor([0.9])
    expected = apply_top_k_top_p_pytorch(logits.clone(), top_k, top_p)

    actual = apply_top_k_top_p(logits.to("mps"), top_k.to("mps"), top_p.to("mps"))

    assert torch.equal(actual.cpu(), expected)


def test_mps_logit_bias_controls(state):
    """Upstream LogitBiasState drives allowed_token_ids, logit_bias, and min_tokens.

    Covers ragged list lengths, interaction order (bias after allowed-token
    masking), min_tokens release at min_len, and all-masked stop restoration.
    """
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.logits_processor.interface import (
        LogitsContext,
        LogitsProcRequestState,
    )

    device = torch.device("mps")
    state.prompt_len.np[:] = 4
    state.prompt_len.copy_to_uva()
    lb = LogitBiasState(None, LogitsProcRequestState.from_request_state(state))
    lb.add_request(
        0,
        SamplingParams(
            temperature=0.0, allowed_token_ids=[0, 4], logit_bias={0: 1.5, 1: 3.0}
        ),
    )
    lb.add_request(1, SamplingParams(temperature=0.0))
    lb.add_request(
        2,
        SamplingParams(
            temperature=0.0,
            logit_bias={3: -1.0},
            min_tokens=2,
            stop_token_ids=[2, 4],
        ),
    )
    lb.add_request(
        3,
        SamplingParams(
            temperature=0.0,
            allowed_token_ids=[2],
            min_tokens=2,
            stop_token_ids=[2],
            structured_outputs=StructuredOutputsParams(choice=["a"]),
        ),
    )
    lb.apply_staged_writes()

    slots_np = np.array([2, 2, 1, 0, 3])
    mapping = torch.tensor(slots_np, dtype=torch.int32, device=device)
    logits = torch.tensor(
        [
            [1.0, 2.0, 9.0, 3.0, 8.0],
            [1.0, 2.0, 9.0, 3.0, 8.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [0.5, 9.0, 8.0, 7.0, 2.5],
            [9.0, 8.0, 1.5, 7.0, 6.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    zeros = torch.zeros(5, dtype=torch.int32, device=device)
    ctx = LogitsContext(
        expanded_idx_mapping=mapping,
        idx_mapping=mapping,
        idx_mapping_np=slots_np,
        expanded_local_pos=zeros,
        input_ids=zeros,
        pos=torch.tensor([4, 5, 4, 4, 4], dtype=torch.int64, device=device),
        seq_lens_upper_bound_np=np.full(5, 5, dtype=np.int32),
    )
    out = lb.apply(logits, ctx).cpu()
    inf = float("inf")
    expected = torch.tensor(
        [
            [1.0, 2.0, -inf, 2.0, -inf],
            [1.0, 2.0, 9.0, 2.0, 8.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [2.0, -inf, -inf, -inf, 2.5],
            [-inf, -inf, 1.5, -inf, -inf],
        ],
        dtype=torch.float32,
    )
    assert torch.equal(out, expected)


def test_mps_thinking_budget_matches_upstream(state):
    """Upstream ThinkingBudgetState matches CPUThinkingBudgetState on MPS.

    Covers multi-token start/natural-end/forced-end markers, budget=0, mixed
    unbudgeted slots, incremental cache updates, speculative draft windows,
    forced-end prefix continuation, and preemption cache resets.
    """
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.cpu.sampler import CPUThinkingBudgetState
    from vllm.v1.worker.gpu.sample.logits_processor.interface import LogitsContext
    from vllm.v1.worker.gpu.sample.thinking_budget import ThinkingBudgetState

    device = torch.device("mps")
    vocab_size = 32
    reasoning_cfg = SimpleNamespace(
        reasoning_start_token_ids=[10, 11],
        natural_reasoning_end_token_ids=[20, 21],
        reasoning_end_token_ids=[19, 20, 21],
    )
    cpu_req_state = SimpleNamespace(
        max_num_reqs=state.max_num_reqs,
        device=torch.device("cpu"),
        all_token_ids=torch.zeros((4, 64), dtype=torch.int32),
        total_len=torch.zeros(4, dtype=torch.int32),
    )
    mps_tb = ThinkingBudgetState(state, reasoning_cfg)
    cpu_tb = CPUThinkingBudgetState(cpu_req_state, reasoning_cfg)

    for slot, budget in ((0, 2), (1, 0), (2, 1), (3, None)):
        params = SamplingParams(temperature=0.0, thinking_token_budget=budget)
        mps_tb.add_request(slot, params)
        cpu_tb.add_request(slot, params)
    mps_tb.apply_staged_writes()

    def set_history(seqs: dict[int, list[int]]) -> None:
        for slot, seq in seqs.items():
            t = torch.tensor(seq, dtype=torch.int32)
            state.all_token_ids.gpu[slot, : len(seq)] = t.to(device)
            state.total_len.gpu[slot] = len(seq)
            cpu_req_state.all_token_ids[slot, : len(seq)] = t
            cpu_req_state.total_len[slot] = len(seq)

    def run_step(
        idx_map: list[int],
        exp_map: list[int],
        local_pos: list[int],
        input_ids: list[int],
        seed: int,
    ) -> torch.Tensor:
        torch.manual_seed(seed)
        base_logits = torch.randn(len(exp_map), vocab_size, dtype=torch.float32)
        mps_logits = base_logits.to(device)
        cpu_logits = base_logits.clone()
        idx_np = np.array(idx_map, dtype=np.int32)
        seq_ub = np.full(len(idx_map), 64, dtype=np.int32)

        def make_ctx(dev: torch.device) -> LogitsContext:
            return LogitsContext(
                expanded_idx_mapping=torch.tensor(
                    exp_map, dtype=torch.int32, device=dev
                ),
                idx_mapping=torch.tensor(idx_map, dtype=torch.int32, device=dev),
                idx_mapping_np=idx_np,
                expanded_local_pos=torch.tensor(
                    local_pos, dtype=torch.int32, device=dev
                ),
                input_ids=torch.tensor(input_ids, dtype=torch.int32, device=dev),
                pos=torch.zeros(len(exp_map), dtype=torch.int64, device=dev),
                seq_lens_upper_bound_np=seq_ub,
            )

        mps_tb.apply(mps_logits, make_ctx(device))
        cpu_tb.apply(cpu_logits, make_ctx(torch.device("cpu")))
        torch.testing.assert_close(mps_logits.cpu(), cpu_logits, atol=0.0, rtol=0.0)
        return mps_logits.cpu()

    # Step 1 (cold scan):
    # - slot 0: under budget (1 reasoning token < 2)
    # - slot 1: budget=0 right after start marker -> forces 19
    # - slot 2: reasoning already closed naturally
    # - slot 3: unbudgeted with unclosed reasoning -> untouched
    set_history(
        {
            0: [1, 10, 11, 5],
            1: [2, 10, 11],
            2: [10, 11, 5, 20, 21, 6],
            3: [10, 11, 5, 6, 7],
        }
    )
    out1 = run_step([0, 1, 2, 3], [0, 1, 2, 3], [0, 0, 0, 0], [5, 11, 6, 7], seed=1)
    assert out1[1, 19].item() == 1.0e9
    assert (out1[0] == 1.0e9).sum().item() == 0
    assert (out1[2] == 1.0e9).sum().item() == 0
    assert (out1[3] == 1.0e9).sum().item() == 0

    # Step 2 (incremental + speculative verification + preemption reset):
    # - slot 0 hits budget=2 and drafts [19, 20, 21]:
    #   row 0 -> forces 19; row 1 -> forces 20; row 2 -> forces 21;
    #   row 3 sees [20, 21] natural end -> no force.
    # - slot 1 preempted to shorter history without <think> -> cache resets, no force.
    # - slot 2 drafts [10, 11, 8] -> crosses start marker + budget=1 -> forces 19.
    set_history(
        {
            0: [1, 10, 11, 5, 6],
            1: [2],
            2: [10, 11, 5, 20, 21, 6],
            3: [10, 11, 5, 6, 7, 8],
        }
    )
    out2 = run_step(
        idx_map=[0, 1, 2, 3],
        exp_map=[0, 0, 0, 0, 1, 2, 2, 2, 2, 3],
        local_pos=[0, 1, 2, 3, 0, 0, 1, 2, 3, 0],
        input_ids=[6, 19, 20, 21, 2, 6, 10, 11, 8, 8],
        seed=2,
    )
    assert out2[0, 19].item() == 1.0e9
    assert out2[1, 20].item() == 1.0e9
    assert out2[2, 21].item() == 1.0e9
    assert (out2[3] == 1.0e9).sum().item() == 0
    assert (out2[4] == 1.0e9).sum().item() == 0
    assert (out2[5:8] == 1.0e9).sum().item() == 0
    assert out2[8, 19].item() == 1.0e9
    assert (out2[9] == 1.0e9).sum().item() == 0


def test_mps_thinking_budget_cold_scan_across_chunk_boundary():
    """Chunked cold scan finds multi-token markers straddling the 1024-token boundary."""
    from vllm_metal.pytorch_backend.sampling import apply_thinking_budget

    device = torch.device("mps")
    all_ids = torch.full((2, 1200), 3, dtype=torch.int32, device=device)
    # Slot 0: start marker [10, 11] straddles chunk boundary at 1023..1024.
    all_ids[0, 1023] = 10
    all_ids[0, 1024] = 11
    # Slot 1: start at 100, closed at 1023..1024 -> must not force.
    all_ids[1, 100] = 10
    all_ids[1, 101] = 11
    all_ids[1, 1023] = 20
    all_ids[1, 1024] = 21

    logits = torch.zeros((3, 32), dtype=torch.float32, device=device)
    cached_start = torch.full((2,), -1, dtype=torch.int32, device=device)
    cached_end = torch.full((2,), -1, dtype=torch.int32, device=device)
    cached_scan = torch.zeros(2, dtype=torch.int32, device=device)
    # Include a -1 padded slot to ensure inactive rows do not clobber slot 0.
    slots = torch.tensor([0, 1, -1], dtype=torch.int32, device=device)

    apply_thinking_budget(
        logits,
        slots,
        slots,
        torch.tensor([10, 10], dtype=torch.int32, device=device),
        all_ids,
        torch.tensor([1100, 1100], dtype=torch.int32, device=device),
        torch.tensor([3, 3, 3], dtype=torch.int32, device=device),
        torch.zeros(3, dtype=torch.int32, device=device),
        cached_start,
        cached_end,
        cached_scan,
        torch.tensor([10, 11], dtype=torch.int32, device=device),
        torch.tensor([20, 21], dtype=torch.int32, device=device),
        torch.tensor([20, 21], dtype=torch.int32, device=device),
    )
    assert cached_start.cpu().tolist() == [1023, 100]
    assert cached_end.cpu().tolist() == [-1, 1023]
    assert cached_scan.cpu().tolist() == [1099, 1099]
    assert logits[0, 20].item() == 1.0e9
    assert (logits[1] == 1.0e9).sum().item() == 0
    assert (logits[2] == 1.0e9).sum().item() == 0


def test_mps_grammar_bitmask(mps_worker):
    mps_worker.run(_check_grammar_bitmask)


def _check_grammar_bitmask():
    """Upstream StructuredOutputsWorker masks each grammar request's own rows."""
    from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

    register_kernel_overrides()
    install()
    device = torch.device("mps")
    vocab_size = 70
    # Speculation gives each request up to three rows; "b" uses one of them.
    worker = StructuredOutputsWorker(vocab_size=vocab_size, mask_stride=3)
    batch = SimpleNamespace(
        req_ids=["a", "b", "c"],
        cu_num_logits=torch.tensor([0, 3, 4, 7], dtype=torch.int32, device=device),
    )
    allowed = torch.zeros(6, vocab_size, dtype=torch.bool)
    allowed[range(6), [0, 31, 32, 63, 64, 69]] = True
    # Bit 31 is the sign bit of a packed word.
    padded = np.pad(allowed.numpy(), ((0, 0), (0, 96 - vocab_size)))
    bitmask = np.packbits(padded, axis=1, bitorder="little").view(np.int32).copy()
    logits = torch.zeros(7, vocab_size, device=device)

    # Queue enough GPU work that the bitmask upload is still pending below.
    busy = torch.rand(2048, 2048, device=device)
    for _ in range(20):
        busy = (busy @ busy).tanh()
    worker.apply_grammar_bitmask(logits, batch, ["c", "b"], bitmask)
    # The scheduler refills its buffer for the next step without waiting.
    bitmask[:] = 0

    expected = torch.zeros(7, vocab_size)
    expected[4:7].masked_fill_(~allowed[:3], -float("inf"))
    expected[3].masked_fill_(~allowed[3], -float("inf"))
    assert torch.equal(logits.cpu(), expected)


def test_omni_platform_peak_memory_resets_per_interval():
    pytest.importorskip("vllm_omni")
    from vllm_metal.pytorch_backend.omni_platform import MPSOmniPlatform

    size = 256 << 20
    MPSOmniPlatform.reset_peak_memory_stats()
    start = MPSOmniPlatform.max_memory_reserved()
    with mmap.mmap(-1, size) as buf:
        for offset in range(0, size, 1 << 20):
            buf[offset : offset + (1 << 20)] = b"\x01" * (1 << 20)
    peak = MPSOmniPlatform.max_memory_reserved()
    assert peak - start >= size * 0.9
    assert MPSOmniPlatform.max_memory_allocated() >= peak

    MPSOmniPlatform.reset_peak_memory_stats()
    assert MPSOmniPlatform.max_memory_reserved() < peak - size // 2


def test_omni_platform_diffusion_defaults():
    pytest.importorskip("vllm_omni")
    from vllm_omni.diffusion.attention.backends.registry import (
        DiffusionAttentionBackendEnum,
    )

    from vllm_metal.pytorch_backend.omni_platform import MPSOmniPlatform

    assert MPSOmniPlatform.is_initialized()
    assert (
        MPSOmniPlatform.get_diffusion_attn_backend_cls(None, 64)
        == DiffusionAttentionBackendEnum.TORCH_SDPA.get_path()
    )


def test_omni_platform_worker_classes_validate():
    pytest.importorskip("vllm_omni")
    from vllm_omni.worker.omni_connector_validation import (
        validate_worker_omni_connector,
    )

    from vllm_metal.pytorch_backend.omni_platform import MPSOmniPlatform

    validate_worker_omni_connector(MPSOmniPlatform.get_omni_ar_worker_cls(), True)
    validate_worker_omni_connector(
        MPSOmniPlatform.get_omni_generation_worker_cls(), True
    )


@pytest.mark.parametrize("separate_copy_stream", [False, True])
def test_omni_platform_event_syncs_streams(separate_copy_stream):
    """Diffusion offload records platform events on copy streams and waits on
    them from the compute stream (vllm-omni layerwise/DLO backends)."""
    pytest.importorskip("vllm_omni")
    from vllm_omni.platforms import current_omni_platform as platform

    compute = platform.current_stream()
    copy_stream = torch.mps.Stream() if separate_copy_stream else compute
    src = torch.arange(1 << 20, dtype=torch.float32)
    event = platform.Event()
    with platform.stream(copy_stream):
        dst = src.to("mps", non_blocking=True)
        event.record(copy_stream)
    compute.wait_event(event)

    assert torch.equal(dst.cpu(), src)


@pytest.fixture
def hybrid_state():
    """Use the upstream constructor so deleted state fields cannot be faked."""
    from vllm.config import CacheConfig
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    install()
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_inputs_embeds_size=lambda: 4,
            dtype=torch.float16,
            enable_prompt_embeds=False,
            uses_mrope=False,
            supports_multimodal_inputs=False,
            max_model_len=16,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
        cache_config=CacheConfig(enable_prefix_caching=True, mamba_block_size=4),
        compilation_config=SimpleNamespace(static_forward_context={}),
        num_spec_tokens_for_verification=0,
        use_replayssm_trackers=False,
    )
    return MambaHybridModelState(config, torch.nn.Module(), None, torch.device("mps"))


def test_hybrid_prefix_cache_uses_mps_aligned_indices(hybrid_state):
    from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec

    spec = MambaSpec(
        block_size=4,
        shapes=((2, 2),),
        dtypes=(torch.float16,),
        mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
    )
    hybrid_state.model.get_mamba_state_copy_funcs = lambda types: {
        spec.mamba_type: (get_temporal_copy_spec,)
    }
    context = hybrid_state.vllm_config.compilation_config.static_forward_context
    context["conv"] = SimpleNamespace(kv_cache=[torch.zeros((6, 2, 2), device="mps")])
    config = KVCacheConfig(
        num_blocks=6,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers(
                {"conv": MambaManager.layer_config(spec, enable_prefix_caching=True)}
            )
        ],
    )
    tables = BlockTables([4], 2, 8, [4], torch.device("mps"))
    tables.append_block_ids(0, ([1, 2, 3, 4],), True)
    tables.append_block_ids(1, ([4, 3, 2, 1],), True)
    tables.apply_staged_writes()
    tables.gather_block_tables(torch.tensor([1, 0], device="mps"), 2)
    hybrid_state.initialize_kv_cache(config, tables)
    indices = hybrid_state._mamba_ctx.compute_aligned_state_indices(
        torch.tensor([5, 4], device="mps"), 2
    )
    assert indices.tolist() == [[[3], [1]]]
    tables.gather_block_tables(torch.tensor([0], device="mps"), 1)
    assert hybrid_state._mamba_ctx.compute_aligned_state_indices(
        torch.tensor([9], device="mps"), 1
    ).tolist() == [[[3]]]
    assert hybrid_state._mamba_ctx.compute_aligned_state_indices(
        torch.empty(0, device="mps"), 0
    ).shape == (1, 0, 1)


@pytest.mark.parametrize("mapping", [[0, 1], [1, 0]])
def test_mrope_decode_positions_follow_token_order(mapping):
    from vllm.v1.worker.gpu.mm.rope import RopeState

    install()
    state = RopeState(3, 2, 4, 32, torch.device("mps"))
    state.prefill_delta.gpu.copy_(torch.tensor([3, 7], device="mps"))
    state.prepare_positions(
        torch.tensor(mapping, device="mps"),
        torch.tensor([0, 1, 2], device="mps"),
        torch.tensor([4, 4], device="mps"),
        torch.tensor([20, 10], device="mps"),
    )
    expected = [20 + [3, 7][mapping[0]], 10 + [3, 7][mapping[1]]]
    assert state.get_positions(2).tolist() == [expected] * 3


@pytest.mark.parametrize("num_tokens", [1, 33], ids=["decode", "prefill"])
def test_moe_experts_match_per_token_reference(num_tokens):
    """Routing and the per-expert GEMMs equal running each token's experts."""
    from torch.nn.functional import silu
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FUSED_MOE_UNQUANTIZED_CONFIG,
    )

    from vllm_metal.pytorch_backend.moe import MPSExperts, topk_softmax

    torch.manual_seed(0)
    num_experts, topk, hidden, intermediate = 6, 4, 16, 8
    w1 = torch.randn(num_experts, 2 * intermediate, hidden)
    w2 = torch.randn(num_experts, hidden, intermediate)
    x = torch.randn(num_tokens, hidden)
    logits = torch.randn(num_tokens, num_experts)
    weights = torch.empty(num_tokens, topk)
    ids = torch.empty(num_tokens, topk, dtype=torch.int32)
    topk_softmax(weights, ids, None, logits, renormalize=True)

    expected = torch.zeros(num_tokens, hidden)
    for token, top in enumerate(logits.topk(topk).indices):
        for expert, weight in zip(top, logits[token, top].softmax(-1), strict=True):
            gate, up = (w1[expert] @ x[token]).chunk(2)
            expected[token] += weight * (w2[expert] @ (silu(gate) * up))

    experts = MPSExperts.__new__(MPSExperts)
    experts.quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
    out = torch.empty(num_tokens, hidden, device="mps")
    args = [t.to("mps") for t in (x, w1, w2, weights, ids)]
    rest = (MoEActivation.SILU, num_experts, *[None] * 6, False)
    experts.apply(out, *args, *rest)
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-4)

    # BF16 sums depend on their order, so a token's rows need a fixed one.
    args[:3] = [t.to(torch.bfloat16) for t in args[:3]]
    repeats = [out.to(torch.bfloat16).clone() for _ in range(8)]
    for repeat in repeats:
        experts.apply(repeat, *args, *rest)
    assert all(torch.equal(repeat, repeats[0]) for repeat in repeats)


@pytest.mark.parametrize(
    "num_tokens, dtype, group_size, actorder",
    [
        (1, torch.bfloat16, 128, None),
        (257, torch.float16, 64, "weight"),
        (5, torch.float16, 32, "static"),
    ],
)
def test_packed_moe_matches_dequantized_experts(
    num_tokens, dtype, group_size, actorder
):
    """Every route, including the last partial chunk, uses its own expert's scales."""
    from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
    from compressed_tensors.quantization import QuantizationArgs
    from torch.nn.functional import silu
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    from vllm_metal.pytorch_backend.w4a16 import MPSW4A16MoEMethod

    torch.manual_seed(0)
    n, k, hidden, inner = 6, 4, 128, 128
    moe = SimpleNamespace(
        activation=MoEActivation.SILU,
        has_bias=False,
        swiglu_limit=None,
        num_experts=n,
        is_act_and_mul=True,
    )
    quant = QuantizationArgs(
        num_bits=4, strategy="group", group_size=group_size, actorder=actorder
    )
    method = MPSW4A16MoEMethod(quant, None, moe)
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    method.create_weights(layer, n, hidden, inner, dtype)

    def fill(packed, scales):
        codes = torch.randint(
            -8, 8, (*packed.shape[:-1], packed.shape[-1] * 8), dtype=torch.int8
        )
        packed.copy_(pack_to_int32(codes, num_bits=4))
        scales.uniform_(0.001, 0.02)
        return codes.float() * scales.float().repeat_interleave(group_size, dim=-1)

    w1 = fill(layer.w13_weight_packed, layer.w13_weight_scale)
    w2 = fill(layer.w2_weight_packed, layer.w2_weight_scale)
    layer.to("mps")
    method.process_weights_after_loading(layer)
    x = torch.randn(num_tokens, hidden, dtype=dtype)
    scores, ids = torch.randn(num_tokens, n).topk(k)
    weights = scores.softmax(-1)
    gate, up = (w1[ids] @ x.float()[:, None, :, None]).chunk(2, dim=-2)
    down = (w2[ids] @ (silu(gate) * up)).squeeze(-1)
    expected = (down * weights.unsqueeze(-1)).sum(1)
    out = method.apply(layer, x.to("mps"), weights.to("mps"), ids.to("mps"), None, None)
    atol = 0.015 if dtype == torch.bfloat16 else 0.002
    torch.testing.assert_close(out.cpu().float(), expected, rtol=0.005, atol=atol)


@pytest.mark.parametrize(
    ("is_moe", "quantization", "fmt", "supported"),
    [
        (True, None, None, True),
        (True, "compressed-tensors", "pack-quantized", True),
        (True, "compressed-tensors", "float-quantized", False),
        (True, "fp8", None, False),
        (False, "fp8", None, True),
    ],
)
def test_mps_supports_quantization_limits_moe_to_packed_compressed_tensors(
    is_moe, quantization, fmt, supported
):
    from vllm_metal.pytorch_backend.worker import _supports_quantization

    model = SimpleNamespace(
        is_moe=is_moe,
        quantization=quantization,
        model_arch_config=SimpleNamespace(
            quantization_config=None if fmt is None else {"format": fmt}
        ),
    )
    assert _supports_quantization(model) is supported
