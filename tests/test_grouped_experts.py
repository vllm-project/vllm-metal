# SPDX-License-Identifier: Apache-2.0
"""Grouped Metal projections must match upstream MLX expert outputs."""

from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models import switch_layers as lm
from mlx_vlm.models import switch_layers as vlm

from vllm_metal.grouped_experts import install_grouped_experts
from vllm_metal.metal import get_ops

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


@pytest.fixture
def project():
    ops = get_ops()
    with patch.object(ops, "grouped_projection", wraps=ops.grouped_projection) as spy:
        yield spy


def _install(mlp):
    host = nn.Module()
    host.mlp = mlp.eval()
    install_grouped_experts(host)
    return host.mlp


@pytest.mark.parametrize(
    "switch,dtype", [(lm.SwitchGLU, mx.bfloat16), (vlm.SwitchMLP, mx.float16)]
)
def test_dense_experts_stay_on_upstream_mlx(switch, dtype):
    mlp = switch(64, 128, 8)
    mlp.set_dtype(dtype)
    assert _install(mlp) is mlp


@pytest.mark.parametrize(
    "width,hidden,mode,bits,group_size",
    [
        (192, 192, "affine", 4, 64),
        (512, 256, "affine", 4, 128),
        (192, 192, "mxfp4", 4, 32),
        (512, 512, "mxfp4", 4, 32),
        (256, 256, "mxfp8", 8, 32),
    ],
)
def test_paired_projections_match_mlx(project, width, hidden, mode, bits, group_size):
    biased = mode != "affine"
    mlp = lm.SwitchGLU(width, hidden, 8, bias=biased)
    if biased:
        for layer in (mlp.up_proj, mlp.gate_proj, mlp.down_proj):
            layer.bias = mx.random.normal(layer.bias.shape)
    mlp.set_dtype(mx.bfloat16)
    nn.quantize(mlp, group_size=group_size, bits=bits, mode=mode)
    grouped = _install(mlp)
    x = mx.random.normal((1, 7, width)).astype(mx.bfloat16)
    indices = mx.array([[[1, 2], [2, 4], [3, 2], [2, 4], [1, 2], [3, 4], [6, 5]]])
    assert mx.array_equal(grouped(x, indices), mlp(x, indices))
    assert project.call_count == 2  # Paired up/gate, then down.


@pytest.mark.parametrize("projection,use_grouped", [("fc1", False), ("fc2", True)])
def test_grouping_allows_fp32_output_bias(project, projection, use_grouped):
    mlp = lm.SwitchMLP(64, 128, 4)
    mlp.set_dtype(mx.bfloat16)
    nn.quantize(mlp, group_size=32, bits=4)
    mlp[projection].bias = mx.random.normal(mlp[projection].weight.shape[:2])
    grouped = _install(mlp)
    x = mx.random.normal((2, 64)).astype(mx.bfloat16)
    indices = mx.array([[0, 1], [1, 2]])
    actual, expected = grouped(x, indices), mlp(x, indices)
    assert actual.dtype == expected.dtype
    assert mx.array_equal(actual, expected)
    assert project.called == use_grouped


def test_reject_invalid_tiles():
    ops = get_ops()
    routes = mx.array([0, 1, 0, 2], dtype=mx.uint32)
    with pytest.raises(ValueError, match="tile_rows"):
        ops.pack_expert_tiles(routes, 4, 3)
    with pytest.raises(ValueError, match="1024"):
        ops.pack_expert_tiles(routes, 1025, 2)

    tiles_r4 = ops.pack_expert_tiles(routes, 4, 4)
    x = mx.zeros((2, 512), dtype=mx.bfloat16)
    w = mx.zeros((4, 16, 64), dtype=mx.uint32)
    scales = mx.zeros((4, 16, 16), dtype=mx.uint8)
    with pytest.raises(ValueError, match="32 values per lane"):
        ops.grouped_projection(x, tiles_r4, w, scales, 4, 32, False, 2, 4)


@pytest.mark.parametrize(
    "library,experts,threshold", [(lm, 8, 32), (vlm, 32, 64)], ids=["sort", "density"]
)
def test_mixed_experts_use_native_matrix_reduction(
    project, library, experts, threshold
):
    mlp = library.SwitchMLP(128, 256, experts)
    mlp.set_dtype(mx.bfloat16)
    mlp.fc1 = mlp.fc1.to_quantized(group_size=32, bits=4, mode="mxfp4")
    scale = {"global_scale": True} if library is lm else {}
    mlp.fc2 = mlp.fc2.to_quantized(group_size=16, bits=4, mode="nvfp4", **scale)
    grouped = _install(mlp)
    x = mx.random.normal((threshold, 1, 128)).astype(mx.bfloat16)
    ids = mx.tile(mx.array([[[0, 1]], [[2, 0]]]), (threshold // 2, 1, 1))
    for n, use_grouped in ((threshold - 1, True), (threshold, False)):
        project.reset_mock()
        assert mx.array_equal(grouped(x[:n], ids[:n]), mlp(x[:n], ids[:n]))
        assert project.called == use_grouped


@pytest.mark.parametrize(
    "name,scale", [("weight_global_scale", 1.25), ("weight_scale_2", [0.5, 1.25])]
)
def test_nvfp4_scales_follow_experts_across_tiles(project, name, scale):
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear

    mlp = vlm.SwitchGLU(16, 16, 2)
    mlp.set_dtype(mx.float16)
    for proj in ("up_proj", "gate_proj", "down_proj"):
        layer = mlp[proj].to_quantized(group_size=16, bits=4, mode="nvfp4")
        mlp[proj] = ScaledQuantizedSwitchLinear(layer, mx.array(scale), name)
    grouped = _install(mlp)
    x = mx.random.normal((5, 1, 16)).astype(mx.float16)
    indices = mx.array([[[0, 1]], [[1, 0]], [[1, 0]], [[0, 1]], [[1, 0]]])
    assert mx.array_equal(grouped(x, indices), mlp(x, indices))
    assert project.called


def test_short_vlm_blocks_keep_residual_and_masking(project):
    mlp = vlm.SwitchGLU(128, 128, 8)
    mlp.set_dtype(mx.bfloat16)
    mlp.gate_proj = mlp.gate_proj.to_quantized(group_size=32, bits=8, mode="mxfp8")
    nn.quantize(mlp, group_size=16, bits=4, mode="nvfp4")
    grouped = _install(mlp)
    assert not grouped.training
    # MLX-VLM sorts per position. Each has 32 routes, the full block has 64.
    x = mx.random.normal((16, 2, 128)).astype(mx.bfloat16)
    indices = mx.tile(mx.array([[[1, 2], [2, 0]]]), (16, 1, 1))
    residual = (x[:, :, None, :], mx.ones((16, 2, 1)), mx.ones((16, 2, 1, 1)))
    weights = mx.broadcast_to(mx.array([0.25, 0.75]), indices.shape)
    args = (x, indices, weights, x, residual)
    assert mx.array_equal(grouped(*args), mlp(*args))
    assert project.call_count == 3  # Up and gate use different formats.
    masked = mx.where(indices == 2, -1, indices)
    assert mx.array_equal(grouped.masked(x, masked), mlp.masked(x, masked))
