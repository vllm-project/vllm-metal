# SPDX-License-Identifier: Apache-2.0
"""Qwen4's hybrid plan and its per-layer n-gram embedding (PLE) on paged state."""

from __future__ import annotations

import copy
from dataclasses import asdict
from itertools import accumulate, pairwise

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
import torch
from mlx.utils import tree_map
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpPLELayer
from mlx_vlm.models.qwen4_moe.config import TextConfig
from mlx_vlm.utils import get_model_and_args, update_module_configs
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec

from tests.stub_runner import DenseStateViews, initialize_hybrid_runtime
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import (
    OffsetCache,
    PagedAttentionContext,
    PagedKVGroupContext,
    clear_context,
    set_context,
)
from vllm_metal.attention.impls.linear import GDNPagedAttentionWrapper
from vllm_metal.attention.impls.ple import PLEPagedWrapper
from vllm_metal.attention.impls.sdpa_wrapper import SDPAPagedAttentionWrapper
from vllm_metal.attention.runtime.factory import build_hybrid_runtime_plan
from vllm_metal.attention.runtime.families.gdn import GDN_STATE_KIND
from vllm_metal.attention.runtime.families.qwen4 import (
    PLE_STATE_KIND,
    QWEN4_FAMILY,
)
from vllm_metal.attention.runtime.hybrid import HybridPagedAttentionRuntime

QWEN4_TINY_ARGS = {
    "model_type": "qwen4_moe_text",
    "full_attention_interval": 4,
    "linear_num_key_heads": 1,
    "linear_num_value_heads": 1,
    "linear_key_head_dim": 1,
    "linear_value_head_dim": 2,
    "linear_conv_kernel_dim": 2,
    "ple_layer_ids": [2],
    "ngram_size": 3,
    "ple_conv_kernel_size": 4,
    "hidden_size": 16,
    "hc_count": 4,
}
EOS = 7


# A shrunken qwen4_moe checkpoint: two GDN+QSA periods, PLE on layer 1.
TINY_QWEN4_MOE = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "model_type": "qwen4_moe",
    "tie_word_embeddings": False,
    "eos_token_id": EOS,
    "text_config": {
        "eos_token_id": EOS,
        "vocab_size": 512,
        "hidden_size": 64,
        "num_hidden_layers": 8,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2,
        "head_dim": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "hc_lowrank": 16,
        "indexer_budget": 16,
        "indexer_head_dim": 32,
        "ple_layer_ids": [2],
        "ple_embed_dim": 64,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 1000,
        "split_ngram_parts": 4,
        "max_position_embeddings": 4096,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "type": "default",
        },
    },
    "vision_config": {
        "depth": 1,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_heads": 2,
        "out_hidden_size": 64,
        "num_position_embeddings": 16,
    },
}


def _tiny_ple_layer() -> Qwen4ExpPLELayer:
    config = TextConfig(
        hidden_size=16,
        hc_count=4,
        ple_embed_dim=32,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=101,
        split_ngram_parts=2,
        make_ngram_vocab_size_divisible_by=8,
        vocab_size=300,
        eos_token_id=EOS,
        ple_layer_ids=[2],
    )
    layer = Qwen4ExpPLELayer(config, 1, 0)
    mx.random.seed(0)
    _randomize(layer)
    return layer


def _randomize(module) -> None:
    def randomize(value):
        if isinstance(value, mx.array) and mx.issubdtype(value.dtype, mx.floating):
            return 0.05 * mx.random.normal(value.shape)
        return value

    module.update(tree_map(randomize, module.parameters()))
    mx.eval(module.parameters())


def _tiny_qwen4_model():
    model_class, _ = get_model_and_args(config=copy.deepcopy(TINY_QWEN4_MOE))
    model_config = update_module_configs(
        model_class.ModelConfig.from_dict(copy.deepcopy(TINY_QWEN4_MOE)),
        model_class,
        copy.deepcopy(TINY_QWEN4_MOE),
        ["text", "vision"],
    )
    return model_class.Model(model_config)


class TestQwen4Plan:
    @pytest.mark.parametrize("model_type", ["qwen4_moe_text", "qwen4_exp_text"])
    def test_gdn_covers_state_layers_and_ple_sits_on_layer_one(
        self, model_type: str
    ) -> None:
        args = {**QWEN4_TINY_ARGS, "model_type": model_type}
        expected_ple_spec = MambaSpec(
            shapes=((9, 64), (2,)),
            dtypes=(torch.bfloat16, torch.float32),
            block_size=16,
            page_size_padded=None,
            mamba_type=MambaAttentionBackendEnum.SHORT_CONV,
            tp_replicated=True,
        )

        plan = build_hybrid_runtime_plan(args, 8, (torch.bfloat16, torch.float32))
        gdn_state, ple_state = plan.state_kinds

        assert plan.family == QWEN4_FAMILY
        assert gdn_state.spec == GDN_STATE_KIND
        assert gdn_state.layer_indices == (0, 1, 2, 4, 5, 6)
        assert ple_state.spec == PLE_STATE_KIND
        assert ple_state.layer_indices == (1,)
        assert (
            ple_state.state_cache_spec(mamba_block_size=16, page_size_padded=None)
            == expected_ple_spec
        )

    @pytest.mark.parametrize("ple_conv_kernel_size", [4, 1])
    def test_empty_ple_layer_ids_leave_only_gdn_state(
        self, ple_conv_kernel_size: int
    ) -> None:
        args = {
            **QWEN4_TINY_ARGS,
            "ple_layer_ids": [],
            "ple_conv_kernel_size": ple_conv_kernel_size,
        }

        plan = build_hybrid_runtime_plan(args, 8, (torch.bfloat16, torch.float32))

        assert [kind.spec for kind in plan.state_kinds] == [GDN_STATE_KIND]

    def test_unknown_type_with_qwen4_fields_still_rejects(self) -> None:
        args = {**QWEN4_TINY_ARGS, "model_type": "qwen4_next_text"}

        with pytest.raises(NotImplementedError, match="no state family"):
            build_hybrid_runtime_plan(args, 8, (torch.bfloat16, torch.float32))

    def test_omitted_ple_key_rejects_with_the_key_name(self) -> None:
        args = {k: v for k, v in QWEN4_TINY_ARGS.items() if k != "ngram_size"}
        expected = "Qwen4 hybrid model args are missing required 'ngram_size'."

        with pytest.raises(ValueError) as excinfo:
            build_hybrid_runtime_plan(args, 8, (torch.bfloat16, torch.float32))
        assert str(excinfo.value) == expected

    def test_ple_conv_kernel_size_one_rejects(self) -> None:
        args = {**QWEN4_TINY_ARGS, "ple_conv_kernel_size": 1}
        expected = (
            "Qwen4 hybrid requires ple_conv_kernel_size >= 2 when ple_layer_ids is "
            "not empty so each PLE layer keeps a convolution tail, got "
            "ple_conv_kernel_size=1."
        )

        with pytest.raises(ValueError) as excinfo:
            build_hybrid_runtime_plan(args, 8, (torch.bfloat16, torch.float32))
        assert str(excinfo.value) == expected


class TestPLEPagedWrapper:
    def test_packed_steps_match_native_per_request_caches(self) -> None:
        # Request 0 prefills five tokens, request 1 three (one is EOS); both then
        # decode one token, and request 1 prefills a second chunk while request 0
        # decodes, covering the per-request and the batched decode paths.
        steps = [
            [[3, 7, 11, 13, 17], [19, EOS, 23]],
            [[29], [31]],
            [[37], [41, 43]],
        ]
        layer = _tiny_ple_layer()
        width = 64
        hidden = [
            [mx.random.normal((1, len(ids), width)) for ids in step] for step in steps
        ]
        native_caches = [ArraysCache(4), ArraysCache(4)]
        expected = [
            mx.concatenate(
                [
                    layer(h, mx.array([ids]), native_caches[request], None)
                    for request, (h, ids) in enumerate(
                        zip(step_hidden, step, strict=True)
                    )
                ],
                axis=1,
            )
            for step_hidden, step in zip(hidden, steps, strict=True)
        ]
        state_cache = PagedStateCache(
            [
                DenseStateViews([mx.zeros((2, 9, width))]),
                DenseStateViews([mx.zeros((2, 2))]),
            ]
        )
        wrapper = PLEPagedWrapper(layer, 1, 0, state_cache)
        offsets = [0, 0]
        actual = []
        for step_hidden, step in zip(hidden, steps, strict=True):
            lengths = [len(ids) for ids in step]
            set_context(
                PagedAttentionContext(
                    slot_mapping=[],
                    offsets=list(offsets),
                    cu_seqlens=[0, *np.cumsum(lengths).tolist()],
                    state_slot_mapping=[0, 1],
                )
            )
            try:
                actual.append(
                    wrapper(
                        mx.concatenate(step_hidden, axis=1),
                        mx.array([[token for ids in step for token in ids]]),
                        None,
                        None,
                    )
                )
            finally:
                clear_context()
            offsets = [offset + n for offset, n in zip(offsets, lengths, strict=True)]

        for got, want in zip(actual, expected, strict=True):
            np.testing.assert_allclose(np.array(got), np.array(want), atol=1e-6)

    def test_paged_requests_match_mlx_vlm_through_chunks_decode_and_reuse(
        self,
    ) -> None:
        mx.random.seed(7)
        reference = _tiny_qwen4_model()
        _randomize(reference)
        paged = _tiny_qwen4_model()
        paged.update(reference.parameters())
        reference_lm, paged_lm = reference.language_model, paged.language_model
        plan = build_hybrid_runtime_plan(
            asdict(paged_lm.args), 8, (torch.float32, torch.float32)
        )
        runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
        initialize_hybrid_runtime(
            runtime, 40, block_size=16, num_kv_heads=2, head_dim=64
        )
        patched = runtime.patch_model(paged_lm.model)
        num_kv_groups = len(runtime.kv_scheduler_group_indices())
        num_state_groups = len(runtime.state_scheduler_group_indices())
        requests = ("a", "b", "c")
        # The scheduler gives every cache group its own blocks.
        kv_blocks = {
            req: [[3 * (3 * g + r) + i for i in range(3)] for g in range(num_kv_groups)]
            for r, req in enumerate(requests)
        }
        state_blocks = {
            req: [18 + r * num_state_groups + g for g in range(num_state_groups)]
            for r, req in enumerate(requests)
        }
        # c's PLE state reuses the block a's layer 2 GDN held; that layer runs
        # after PLE on layer 1.
        ple_group = runtime.state_caches[1].layer_group_ordinal(0)
        gdn_group = runtime.state_caches[0].layer_group_ordinal(2)
        state_blocks["c"][ple_group] = state_blocks["a"][gdn_group]
        ids = list(range(9, 60))
        # (requests, token segments, decode requests); a finishes after these.
        steps_with_a = [
            (("a", "b"), (ids[:7], ids[7:12]), 0),
            (("a", "b"), (ids[12:13], ids[13:14]), 2),
            (("a", "b"), (ids[14:15], ids[15:21]), 1),
            (("a", "b"), (ids[21:22], ids[22:23]), 2),
        ]
        steps_after_a = [
            (("b", "c"), (ids[23:24], ids[24:30]), 1),
            (("b", "c"), (ids[30:31], ids[31:32]), 2),
            (("b", "c"), (ids[32:33], ids[33:34]), 2),
        ]
        reference_caches = {req: reference_lm.make_cache() for req in requests}
        expected = [
            (
                req,
                np.array(
                    reference_lm.lm_head(
                        reference_lm.model(
                            mx.array([tokens]), cache=reference_caches[req]
                        )
                    )
                ),
            )
            for step_requests, segments, _ in (*steps_with_a, *steps_after_a)
            for req, tokens in zip(step_requests, segments, strict=True)
        ]
        offsets = dict.fromkeys(requests, 0)

        def run_paged_step(step_requests, segments, num_decode):
            positions = [
                (req, pos)
                for req, tokens in zip(step_requests, segments, strict=True)
                for pos in range(offsets[req], offsets[req] + len(tokens))
            ]
            groups = tuple(
                PagedKVGroupContext(
                    slot_mapping=[
                        kv_blocks[req][g][pos // 16] * 16 + pos % 16
                        for req, pos in positions
                    ],
                    block_tables=[kv_blocks[req][g] for req in step_requests],
                    block_size=16,
                )
                for g in range(num_kv_groups)
            )
            ctx = PagedAttentionContext(
                slot_mapping=groups[0].slot_mapping,
                block_tables=groups[0].block_tables,
                kv_groups=groups,
                context_lens=[
                    offsets[req] + len(tokens)
                    for req, tokens in zip(step_requests, segments, strict=True)
                ],
                offsets=[offsets[req] for req in step_requests],
                cu_seqlens=list(accumulate(map(len, segments), initial=0)),
                num_decode_requests=num_decode,
            )
            runtime.populate_step_context(
                req_ids=list(step_requests),
                ctx=ctx,
                state_block_ids=[
                    [[block] for block in state_blocks[req]] for req in step_requests
                ],
                step_positions=[
                    (offsets[req], len(tokens))
                    for req, tokens in zip(step_requests, segments, strict=True)
                ],
            )
            set_context(ctx)
            try:
                logits = paged_lm.lm_head(
                    paged_lm.model(
                        mx.array(
                            [[token for segment in segments for token in segment]]
                        ),
                        cache=[OffsetCache(max(ctx.offsets)) for _ in range(8)],
                    )
                )
                outputs = [logits]
                runtime.extend_forward_eval_outputs(outputs)
                mx.eval(*outputs)
            finally:
                clear_context()
            for req, tokens in zip(step_requests, segments, strict=True):
                offsets[req] += len(tokens)
            return [
                np.array(logits[:, start:end])
                for start, end in pairwise(ctx.cu_seqlens)
            ]

        actual = [out for step in steps_with_a for out in run_paged_step(*step)]
        runtime.release_requests({"a"})
        actual += [out for step in steps_after_a for out in run_paged_step(*step)]

        assert patched == 9
        for (req, want), got in zip(expected, actual, strict=True):
            np.testing.assert_allclose(got, want, atol=2e-3, err_msg=req)


class _FakeGDN(nn.Module):
    num_k_heads = 1
    num_v_heads = 1

    def __init__(self) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(4, 4)
        self.conv1d = nn.Conv1d(4, 4, 2)


class _FakeSDPA(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(4, 4)
        self.k_proj = nn.Linear(4, 4)
        self.v_proj = nn.Linear(4, 4)
        self.o_proj = nn.Linear(4, 4)


class _Layer(nn.Module):
    def __init__(self, layer_idx: int) -> None:
        super().__init__()
        if (layer_idx + 1) % 4:
            self.linear_attn = _FakeGDN()
        else:
            self.self_attn = _FakeSDPA()


class TestQwen4Runtime:
    def test_layer_one_wraps_gdn_and_ple_into_their_own_caches(self) -> None:
        plan = build_hybrid_runtime_plan(
            QWEN4_TINY_ARGS, 4, (torch.float32, torch.float32)
        )
        runtime = HybridPagedAttentionRuntime(hybrid_plan=plan, dtype=mx.float32)
        initialize_hybrid_runtime(runtime, 8)
        model = nn.Module()
        model.layers = [_Layer(i) for i in range(4)]
        model.layers[1].ple = _tiny_ple_layer()

        patched = runtime.patch_model(model)
        gdn_cache, ple_cache = runtime.state_caches

        assert patched == 5
        assert {"layers.1.linear_attn", "layers.1.ple"} <= set(runtime.storage.specs)
        assert isinstance(model.layers[1].linear_attn, GDNPagedAttentionWrapper)
        assert model.layers[1].linear_attn._gdn_state_cache is gdn_cache
        assert model.layers[1].linear_attn._gdn_cache_idx == 1
        assert isinstance(model.layers[1].ple, PLEPagedWrapper)
        assert model.layers[1].ple._state_cache is ple_cache
        assert model.layers[1].ple._cache_idx == 0
        assert isinstance(model.layers[3].self_attn, SDPAPagedAttentionWrapper)
        assert ple_cache.conv_states[0].shape[1:] == (9, 64)
        assert ple_cache.recurrent_states[0].shape[1:] == (2,)
