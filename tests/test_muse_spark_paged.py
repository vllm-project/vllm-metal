# SPDX-License-Identifier: Apache-2.0
"""Muse Spark attention and expert regressions."""

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models import muse_spark
from mlx_vlm.models.muse_spark import config, language

from tests.stub_runner import make_kv_cache
from vllm_metal.attention.attention_contracts import attention_contract_for
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.sdpa import sdpa_forward
from vllm_metal.grouped_experts import install_grouped_experts

_CONFIG = {
    "hidden_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_hidden_layers": 2,
    "vocab_size": 32,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "rope_parameters": {"rope_theta": 500000.0},
    "layer_rope_theta": [500000.0, 0],
    "layer_types": ["sliding_attention", "full_attention"],
    "sliding_window": 16,
    "final_logit_softcapping": 20.0,
    "output_multiplier": 0.18,
    "num_local_experts": 4,
    "num_experts_per_tok": 2,
    "moe_hidden_size": 32,
    "moe_intermediate_size": 32,
}


def _mlx_lm_attention(use_rope: bool):
    args = muse_spark.TextArgs.from_dict(_CONFIG)
    return muse_spark.Attention(args, use_rope=use_rope)


def _mlx_vlm_attention(use_rope: bool):
    args = config.TextConfig.from_dict(_CONFIG)
    return language.Attention(args, use_rope=use_rope)


@pytest.mark.parametrize("use_rope", [True, False], ids=["rope", "nope"])
@pytest.mark.parametrize(
    "build", [_mlx_lm_attention, _mlx_vlm_attention], ids=["mlx_lm", "mlx_vlm"]
)
# bf16 allows about one ulp near 1.
@pytest.mark.parametrize(
    ("dtype", "tol"), [(mx.float32, 2e-5), (mx.bfloat16, 1e-2)], ids=["fp32", "bf16"]
)
def test_paged_attention_matches_upstream(
    build, use_rope: bool, dtype: mx.Dtype, tol: float
) -> None:
    """The fused qkvg split, query scale and normed output gate must reach the
    kernel; the reference is the module's own forward."""
    mx.random.seed(0)
    attention = build(use_rope)
    attention.set_dtype(dtype)
    x = mx.random.normal((1, 6, 128)).astype(dtype)
    cache = make_kv_cache(
        num_layers=1,
        num_kv_heads=2,
        head_dim=64,
        num_blocks=1,
        block_size=16,
        dtype=dtype,
    )
    context = PagedAttentionContext(
        slot_mapping=list(range(6)),
        block_tables=[[0]],
        context_lens=[6],
        offsets=[],
        cu_seqlens=[0, 6],
    )

    actual, _ = sdpa_forward(
        attention,
        x,
        context,
        cache,
        layer_idx=0,
        attention_contract=attention_contract_for(attention),
    )
    expected = attention(x, mask="causal")
    mx.eval(actual, expected)

    assert mx.allclose(actual, expected, atol=tol, rtol=tol).item()


@pytest.mark.parametrize(
    "block,args",
    [(muse_spark.MoE, muse_spark.TextArgs), (language.MoE, config.TextConfig)],
    ids=["mlx_lm", "mlx_vlm"],
)
def test_grouped_experts_preserve_post_expert_norm(block, args, grouped_projection):
    moe = block(args.from_dict(_CONFIG))
    moe.set_dtype(mx.bfloat16)
    nn.quantize(moe.experts, group_size=16, bits=4, mode="nvfp4")
    moe.eval()
    x = mx.random.normal((2, 1, _CONFIG["hidden_size"])).astype(mx.bfloat16)
    expected = moe(x)
    install_grouped_experts(moe)
    assert mx.array_equal(moe(x), expected)
    assert grouped_projection.called
