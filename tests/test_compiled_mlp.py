# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the compiled stateless-MLP decode dispatch."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import switch_layers as lm
from mlx_lm.models.qwen3_next import (
    ModelArgs,
    Qwen3NextMLP,
    Qwen3NextSparseMoeBlock,
)
from mlx_vlm.models import switch_layers as vlm
from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
from mlx_vlm.models.qwen3_5_moe.config import TextConfig
from mlx_vlm.models.qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock

from tests.stub_runner import make_stub_runner
from vllm_metal import switch_layers
from vllm_metal.compiled_mlp import CompiledMLPBlock, CompiledMLPBlocks
from vllm_metal.metal import get_ops
from vllm_metal.v1.model_lifecycle import ModelLifecycle

DIM = 64
HIDDEN = 128


def _require_metal() -> None:
    try:
        available = mx.metal.is_available()
    except AttributeError:
        available = False
    if not available:
        pytest.skip("MLX Metal is not available")


@pytest.fixture(autouse=True)
def _clear_flag(monkeypatch):
    monkeypatch.delenv("VLLM_METAL_COMPILED_MLP", raising=False)
    yield


class _Host(nn.Module):
    """Minimal module tree hosting one MLP block (the install target)."""

    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        self.mlp = mlp


def _dense_mlp(*, vlm: bool = False) -> Qwen3NextMLP | Qwen3_5MLP:
    mx.random.seed(11)
    cls = Qwen3_5MLP if vlm else Qwen3NextMLP
    mlp = cls(DIM, HIDDEN)
    mlp.eval()  # mirror serve state: mlx_lm load puts models in eval mode
    mx.eval(mlp.parameters())
    return mlp


def _moe_block(
    *, vlm: bool = False
) -> Qwen3NextSparseMoeBlock | Qwen3_5MoeSparseMoeBlock:
    mx.random.seed(12)
    dims = {
        "hidden_size": DIM,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "linear_num_value_heads": 4,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "shared_expert_intermediate_size": HIDDEN,
        "moe_intermediate_size": HIDDEN,
        "rms_norm_eps": 1e-6,
        "vocab_size": 128,
        "num_key_value_heads": 2,
        "max_position_embeddings": 2048,
        "head_dim": 16,
    }
    if vlm:
        block = Qwen3_5MoeSparseMoeBlock(
            TextConfig(model_type="qwen3_5_moe_text", **dims)
        )
    else:
        block = Qwen3NextSparseMoeBlock(
            ModelArgs(
                model_type="qwen3_next",
                intermediate_size=HIDDEN,
                decoder_sparse_step=1,
                mlp_only_layers=[],
                rope_theta=10000.0,
                partial_rotary_factor=0.25,
                **dims,
            )
        )
    block.eval()
    mx.eval(block.parameters())
    return block


def _install(monkeypatch, model: nn.Module) -> int:
    monkeypatch.setenv("VLLM_METAL_COMPILED_MLP", "1")
    return CompiledMLPBlocks.install(model)


def _spy_compiled(wrapper: CompiledMLPBlock) -> dict[str, int]:
    """Reach spy: count dispatches through the compiled trace."""
    calls = {"n": 0}
    orig = wrapper._compiled

    def spy(x):
        calls["n"] += 1
        return orig(x)

    wrapper._compiled = spy
    return calls


@pytest.fixture
def grouped_projection():
    _require_metal()
    ops = get_ops()
    with patch.object(
        ops, "grouped_projection", wraps=ops.grouped_projection
    ) as project:
        yield project


def _install_grouped(mlp):
    mlp.eval()
    host = _Host(mlp)
    switch_layers.install_grouped_experts(host)
    return host.mlp


@pytest.mark.parametrize(
    "switch,dtype", [(lm.SwitchGLU, mx.bfloat16), (vlm.SwitchMLP, mx.float16)]
)
def test_dense_experts_stay_on_upstream_mlx(switch, dtype):
    _require_metal()
    mlp = switch(DIM, HIDDEN, 8)
    mlp.set_dtype(dtype)
    assert _install_grouped(mlp) is mlp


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
def test_grouped_experts_preserve_output_and_bias_order(
    grouped_projection, width, hidden, mode, bits, group_size
):
    biased = mode != "affine"
    mlp = lm.SwitchGLU(width, hidden, 8, bias=biased)
    if biased:
        for layer in (mlp.up_proj, mlp.gate_proj, mlp.down_proj):
            layer.bias = mx.random.normal(layer.bias.shape)
    mlp.set_dtype(mx.bfloat16)
    nn.quantize(mlp, group_size=group_size, bits=bits, mode=mode)
    grouped = _install_grouped(mlp)
    x = mx.random.normal((1, 7, width)).astype(mx.bfloat16)
    indices = mx.array([[[1, 2], [2, 4], [3, 2], [2, 4], [1, 2], [3, 4], [6, 5]]])
    assert mx.array_equal(grouped(x, indices), mlp(x, indices))
    assert grouped_projection.call_count == 2  # Paired up/gate, then down.


@pytest.mark.parametrize("projection,use_grouped", [("fc1", False), ("fc2", True)])
def test_grouped_experts_allow_fp32_bias_only_on_output(
    grouped_projection, projection, use_grouped
):
    mlp = lm.SwitchMLP(DIM, HIDDEN, 4)
    mlp.set_dtype(mx.bfloat16)
    nn.quantize(mlp, group_size=32, bits=4)
    mlp[projection].bias = mx.random.normal(mlp[projection].weight.shape[:2])
    grouped = _install_grouped(mlp)
    x = mx.random.normal((2, DIM)).astype(mx.bfloat16)
    indices = mx.array([[0, 1], [1, 2]])
    actual = grouped(x, indices)
    expected = mlp(x, indices)
    assert actual.dtype == expected.dtype
    assert mx.array_equal(actual, expected)
    assert grouped_projection.called == use_grouped


def test_grouped_experts_reject_invalid_tiles():
    _require_metal()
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
    grouped_projection, library, experts, threshold
):
    mlp = library.SwitchMLP(128, 256, experts)
    mlp.set_dtype(mx.bfloat16)
    mlp.fc1 = mlp.fc1.to_quantized(group_size=32, bits=4, mode="mxfp4")
    scale = {"global_scale": True} if library is lm else {}
    mlp.fc2 = mlp.fc2.to_quantized(group_size=16, bits=4, mode="nvfp4", **scale)
    grouped = _install_grouped(mlp)
    x = mx.random.normal((threshold, 1, 128)).astype(mx.bfloat16)
    ids = mx.tile(mx.array([[[0, 1]], [[2, 0]]]), (threshold // 2, 1, 1))
    for n, use_grouped in ((threshold - 1, True), (threshold, False)):
        grouped_projection.reset_mock()
        assert mx.array_equal(grouped(x[:n], ids[:n]), mlp(x[:n], ids[:n]))
        assert grouped_projection.called == use_grouped


@pytest.mark.parametrize(
    "name,scale", [("weight_global_scale", 1.25), ("weight_scale_2", [0.5, 1.25])]
)
def test_nvfp4_scales_follow_experts_across_tiles(grouped_projection, name, scale):
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedSwitchLinear

    mlp = vlm.SwitchGLU(16, 16, 2)
    mlp.set_dtype(mx.float16)
    for proj in ("up_proj", "gate_proj", "down_proj"):
        layer = mlp[proj].to_quantized(group_size=16, bits=4, mode="nvfp4")
        mlp[proj] = ScaledQuantizedSwitchLinear(layer, mx.array(scale), name)
    grouped = _install_grouped(mlp)
    x = mx.random.normal((5, 1, 16)).astype(mx.float16)
    indices = mx.array([[[0, 1]], [[1, 0]], [[1, 0]], [[0, 1]], [[1, 0]]])
    assert mx.array_equal(grouped(x, indices), mlp(x, indices))
    assert grouped_projection.called


def test_short_vlm_blocks_preserve_weighted_residual_and_masked_calls(
    grouped_projection,
):
    mlp = vlm.SwitchGLU(128, 128, 8)
    mlp.set_dtype(mx.bfloat16)
    mlp.gate_proj = mlp.gate_proj.to_quantized(group_size=32, bits=8, mode="mxfp8")
    nn.quantize(mlp, group_size=16, bits=4, mode="nvfp4")
    grouped = _install_grouped(mlp)
    # MLX-VLM sorts per position. Each has 32 routes, the full block has 64.
    x = mx.random.normal((16, 2, 128)).astype(mx.bfloat16)
    indices = mx.tile(mx.array([[[1, 2], [2, 0]]]), (16, 1, 1))
    residual = (x[:, :, None, :], mx.ones((16, 2, 1)), mx.ones((16, 2, 1, 1)))
    weights = mx.broadcast_to(mx.array([0.25, 0.75]), indices.shape)
    args = (x, indices, weights, x, residual)
    assert mx.array_equal(grouped(*args), mlp(*args))
    assert grouped_projection.call_count == 3  # Up and gate use different formats.
    masked = mx.where(indices == 2, -1, indices)
    assert mx.array_equal(grouped.masked(x, masked), mlp.masked(x, masked))


class TestInstall:
    def test_kill_switch_leaves_modules_untouched(self, monkeypatch):
        # Arrange
        _require_metal()
        mlp = _dense_mlp()
        host = _Host(mlp)
        monkeypatch.setenv("VLLM_METAL_COMPILED_MLP", "0")

        # Act
        wrapped = CompiledMLPBlocks.install(host)

        # Assert
        assert wrapped == 0
        assert host.mlp is mlp

    def test_install_wraps_exact_types_only(self, monkeypatch):
        # Arrange
        _require_metal()

        class NotQuiteMLP(Qwen3NextMLP):
            pass

        host = _Host(_dense_mlp())
        sub = NotQuiteMLP(DIM, HIDDEN)
        sub_host = _Host(sub)

        # Act
        wrapped = _install(monkeypatch, host)
        wrapped_sub = _install(monkeypatch, sub_host)

        # Assert: exact type wraps; a subclass is not silently claimed.
        assert wrapped == 1
        assert isinstance(host.mlp, CompiledMLPBlock)
        assert wrapped_sub == 0
        assert sub_host.mlp is sub

    def test_install_counts_every_target_in_a_nested_tree(self, monkeypatch):
        # Arrange — dense and MoE targets at different depths.
        _require_metal()

        class _Deep(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = [_Host(_dense_mlp()), _Host(_moe_block())]
                self.head = _Host(_dense_mlp())

        deep = _Deep()

        # Act
        wrapped = _install(monkeypatch, deep)

        # Assert — the MoE block counts once; its inner shared expert is
        # part of the compiled trace, not a second install target.
        assert wrapped == 3
        assert all(isinstance(h.mlp, CompiledMLPBlock) for h in deep.layers)
        assert isinstance(deep.head.mlp, CompiledMLPBlock)

    def test_install_is_idempotent(self, monkeypatch):
        # Arrange — the MoE block nests another target (its shared-expert
        # MLP); a re-install must not wrap anything beneath the existing
        # wrapper.
        _require_metal()
        host = _Host(_moe_block())

        # Act
        first = _install(monkeypatch, host)
        wrapper = host.mlp
        second = _install(monkeypatch, host)

        # Assert
        assert first == 1
        assert second == 0
        assert host.mlp is wrapper
        assert not isinstance(wrapper.inner.shared_expert, CompiledMLPBlock)

    def test_non_module_install_target_fails_fast(self, monkeypatch):
        # Arrange / Act / Assert
        monkeypatch.setenv("VLLM_METAL_COMPILED_MLP", "1")
        with pytest.raises(TypeError, match="expects an mlx nn.Module"):
            CompiledMLPBlocks.install(object())

    def test_weights_stay_in_the_parameter_tree(self, monkeypatch):
        # Arrange — the wrapper registers the inner module normally.
        _require_metal()
        host = _Host(_dense_mlp())
        from mlx.utils import tree_flatten

        before = {k for k, _ in tree_flatten(host.parameters())}

        # Act
        _install(monkeypatch, host)
        after = {k for k, _ in tree_flatten(host.parameters())}

        # Assert — same parameter set, re-rooted under the wrapper.
        assert {k.replace("mlp.", "mlp.inner.") for k in before} == after


class TestDispatch:
    @pytest.mark.parametrize("vlm", [False, True], ids=["qwen3_next", "qwen3_5"])
    @pytest.mark.parametrize("block", ["dense", "moe"])
    def test_decode_shaped_call_engages_and_is_bitwise_identical(
        self, monkeypatch, block: str, vlm: bool
    ):
        # Arrange — quantized blocks, mirroring serve checkpoints: the
        # quantized path is bitwise-stable under compile, while unquantized
        # fp16 fusion may reorder accumulation at the 1e-9 ulp level.
        _require_metal()
        if block == "dense":
            inner = _dense_mlp(vlm=vlm)
            nn.quantize(inner, group_size=64, bits=4)
        else:
            inner = _moe_block(vlm=vlm)
            nn.quantize(inner.switch_mlp, group_size=64, bits=4)
            nn.quantize(inner.shared_expert, group_size=64, bits=4)
        mx.eval(inner.parameters())
        host = _Host(inner)
        x = mx.random.normal((1, 3, DIM)).astype(mx.float16)
        reference = inner(x)
        assert _install(monkeypatch, host) == 1
        calls = _spy_compiled(host.mlp)

        # Act
        out = host.mlp(x)

        # Assert — the compiled trace really ran, bitwise-equal output.
        assert calls["n"] == 1
        mx.eval(reference, out)
        np.testing.assert_array_equal(
            np.array(reference.astype(mx.float32)),
            np.array(out.astype(mx.float32)),
        )

    def test_prefill_sized_call_keeps_the_eager_path(self, monkeypatch):
        # Arrange — one past the token cap stays eager, at the cap compiles.
        _require_metal()
        host = _Host(_dense_mlp())
        assert _install(monkeypatch, host) == 1
        calls = _spy_compiled(host.mlp)
        cap = CompiledMLPBlocks.MAX_COMPILED_TOKENS
        at_cap = mx.random.normal((1, cap, DIM)).astype(mx.float16)
        over_cap = mx.random.normal((1, cap + 1, DIM)).astype(mx.float16)

        # Act
        host.mlp(at_cap)
        engaged_at_cap = calls["n"]
        host.mlp(over_cap)

        # Assert
        assert engaged_at_cap == 1
        assert calls["n"] == 1  # over-cap call stayed eager

    def test_mlx_lm_target_rejects_stray_positional_flag(self, monkeypatch):
        # Arrange — the mlx_lm blocks take no extra arguments, so a stray
        # positional False must NOT be treated as the plain call; it
        # delegates to the inner block, which raises like the unwrapped
        # module would.
        _require_metal()
        host = _Host(_dense_mlp())
        assert _install(monkeypatch, host) == 1
        calls = _spy_compiled(host.mlp)
        x = mx.random.normal((1, 2, DIM)).astype(mx.float16)

        # Act / Assert
        with pytest.raises(TypeError):
            host.mlp(x, False)
        assert calls["n"] == 0

    def test_lora_serve_skips_the_install(self, monkeypatch):
        # Arrange — LoRA setup rebinds projections inside the blocks after
        # install; the lifecycle must keep LoRA serves on the eager path.
        def unexpected_install(model):
            raise AssertionError("LoRA serve must not install compiled MLPs")

        monkeypatch.setattr(
            switch_layers, "install_grouped_experts", unexpected_install
        )
        monkeypatch.setattr(CompiledMLPBlocks, "install", unexpected_install)
        runner = make_stub_runner(model=SimpleNamespace())
        runner.vllm_config.lora_config = object()
        lifecycle = ModelLifecycle(runner, runner._model_adapter)

        # Act / Assert (no raise)
        lifecycle.install_decode_dispatch()

    def test_train_mode_keeps_the_eager_path(self, monkeypatch):
        # Arrange — train()/eval() propagate through the registered inner.
        _require_metal()
        host = _Host(_dense_mlp())
        assert _install(monkeypatch, host) == 1
        calls = _spy_compiled(host.mlp)
        x = mx.random.normal((1, 2, DIM)).astype(mx.float16)

        # Act
        host.train()
        host.mlp(x)
        host.eval()
        host.mlp(x)

        # Assert
        assert calls["n"] == 1  # only the eval-mode call engaged


class TestLifecycleInstall:
    def test_compiled_moe_keeps_grouped_dispatch_and_fresh_inputs(
        self, monkeypatch, grouped_projection
    ):
        monkeypatch.setenv("VLLM_METAL_COMPILED_MLP", "1")
        host = _Host(_moe_block())
        host.set_dtype(mx.bfloat16)
        nn.quantize(host.mlp.switch_mlp, group_size=32, bits=4)
        host.eval()
        inputs = [mx.random.normal((1, n, DIM)).astype(mx.bfloat16) for n in (2, 4, 4)]
        expected = [host.mlp(x) for x in inputs]
        mx.eval(expected)
        runner = make_stub_runner(model=host)
        ModelLifecycle(runner, runner._model_adapter).install_decode_dispatch()
        calls = _spy_compiled(host.mlp)
        for x, ref in zip(inputs, expected, strict=True):
            assert mx.array_equal(host.mlp(x), ref)
        assert grouped_projection.called
        assert calls["n"] == len(inputs)

    def test_install_decode_dispatch_threads_the_forward_model(self, monkeypatch):
        # Arrange — the lifecycle hook must hand the runner's forward model
        # (not some other object) to the installer.
        received: list[object] = []
        monkeypatch.setattr(
            CompiledMLPBlocks, "install", lambda model: received.append(model)
        )
        runner = make_stub_runner(model=SimpleNamespace())
        lifecycle = ModelLifecycle(runner, runner._model_adapter)

        # Act
        lifecycle.install_decode_dispatch()

        # Assert
        assert received == [runner._forward_model]

    def test_pooling_runner_skips_decode_dispatch_install(self, monkeypatch):
        # Arrange — pooling runners never decode, and their backends may
        # wrap the model in non-nn.Module shims install must not walk.
        def unexpected_install(model):
            raise AssertionError("pooling runner must not install decode dispatch")

        monkeypatch.setattr(
            switch_layers, "install_grouped_experts", unexpected_install
        )
        monkeypatch.setattr(CompiledMLPBlocks, "install", unexpected_install)
        runner = make_stub_runner(
            model=SimpleNamespace(),
            model_config=SimpleNamespace(
                runner_type="pooling", get_head_size=lambda: 128, max_model_len=64
            ),
            _is_pooling=True,
            _pooling_backend=None,
        )
        lifecycle = ModelLifecycle(runner, runner._model_adapter)

        # Act / Assert (no raise)
        lifecycle.install_decode_dispatch()
