# SPDX-License-Identifier: Apache-2.0
"""Pin the intended per-backend GDN decode-conv activation and its divergence.

The shared decode convolution compiles two SiLU variants per dtype
(``kernels_v2/gdn_conv1d_update.metal``): ``round_sigmoid=true`` rounds the
sigmoid to the model dtype before multiplying, as MLX's ``nn.silu`` does, and
``round_sigmoid=false`` runs SiLU in FP32 on the rounded convolution. The MLX
Primitive (``metal/gdn.cpp``) dispatches the rounded variant through the
MLX-native dtype names (``half``/``bfloat16_t``/``float``) while the MPS
launcher (``pytorch_backend/mps_ops.py``) dispatches the FP32-SiLU variant
(``fp16``/``bf16``/``fp32``). That split is deliberate (4f915fa) and each side
matches its own upstream reference bitwise, but the same checkpoint decodes to
different activations per backend: the two backends are not numerically
interchangeable. These tests pin each backend's activation choice and bound
the measured divergence. No behaviour is changed.
"""

import numpy as np
import pytest
import torch

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Requires Apple Silicon MPS"
)

# Dyadic inputs keep every FP32 dot product exact, so any output difference
# comes from the activation rounding, not from accumulation order.
_ROWS, _CHANNELS, _WIDTH = 3, 67, 4
_SLOTS = np.array([2, -1, 0], dtype=np.int32)  # row 1 is a PAD row
_PAD = 19.0


def _inputs():
    rng = np.random.default_rng(3)
    x = rng.integers(-128, 129, (_ROWS, _CHANNELS)).astype(np.float32) / 64
    w = rng.integers(-128, 129, (_CHANNELS, _WIDTH)).astype(np.float32) / 64
    hist = (
        rng.integers(-128, 129, (3, _WIDTH - 1, _CHANNELS)).astype(np.float32) / 64
    )
    # Force the SiLU rounding split the repo tests document: taps 0..W-2 are
    # zeroed except tap W-2, so the conv accumulator equals x for channel 0.
    w[0] = 0
    w[0, -2:] = np.array([0.625, 1.0], dtype=np.float32)
    hist[2, -1, 0] = -4.9375
    x[0, 0] = 0.1875
    x[1, 0] = 0.1875
    return x, w, hist


def _run_mlx(x, w, hist, dtype):
    import mlx.core as mx

    from vllm_metal.metal import get_ops

    xm = mx.array(x).astype(dtype)
    wm = mx.array(w).astype(dtype)
    hm = mx.array(hist).astype(dtype)
    slots = mx.array(_SLOTS)
    mx.eval(xm, wm, hm, slots)
    out, updated = get_ops().gdn_conv1d_update(xm, hm, wm, slots)
    mx.eval(out, updated)
    return np.array(out.astype(mx.float32)), np.array(updated.astype(mx.float32))


def _run_mps(x, w, hist, dtype):
    from vllm_metal.pytorch_backend import mps_ops

    xt = torch.tensor(x).to(dtype).to("mps")
    wt = torch.tensor(w).to(dtype).to("mps")
    # MPS indexes state as [slots, channels, taps]; pass a transposed view so
    # the kernel sees non-contiguous strides, like the real conv cache.
    state = torch.tensor(hist).to(dtype).to("mps").transpose(1, 2)
    slots = torch.tensor(_SLOTS, dtype=torch.int32, device="mps")
    out = torch.full_like(xt, _PAD)
    mps_ops.gdn_conv1d_update(xt, state, wt, slots, out)
    torch.mps.synchronize()
    return (
        out.cpu().float().numpy(),
        state.transpose(1, 2).contiguous().cpu().float().numpy(),
    )


def _shifted_history(x, hist):
    """The logical history update: drop the oldest tap, append the sample."""
    out = hist.copy()
    for row, slot in enumerate(_SLOTS):
        if slot >= 0:
            out[slot] = np.concatenate([hist[slot][1:], x[row][None]], axis=0)
    return out


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@requires_mps
@torch.inference_mode()
def test_mps_decode_conv_matches_vllm_torch_oracle_bitwise(dtype):
    """The MPS launcher's FP32-SiLU variant is bitwise the vLLM torch oracle."""
    from vllm.model_executor.layers.mamba.ops.cpu.causal_conv1d import (
        causal_conv1d_update_torch,
    )

    x, w, hist = _inputs()
    out, _ = _run_mps(x, w, hist, dtype)
    live = _SLOTS >= 0
    idx = torch.nonzero(torch.tensor(_SLOTS) >= 0).flatten()
    ref = causal_conv1d_update_torch(
        torch.tensor(x).to(dtype)[idx].unsqueeze(-1),
        torch.tensor(hist).to(dtype)[torch.tensor(_SLOTS)[idx]]
        .transpose(1, 2)
        .contiguous(),
        torch.tensor(w).to(dtype),
        None,
        "silu",
    ).squeeze(-1)
    np.testing.assert_array_equal(out[live], ref.float().numpy())
    assert (out[~live] == _PAD).all()  # PAD rows keep the sentinel


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@requires_mps
def test_mlx_decode_conv_matches_mlx_silu_bitwise(dtype):
    """The MLX Primitive's rounded-sigmoid variant is bitwise MLX-native SiLU.

    The history pool aliases the output, so the reference must be evaluated
    before the primitive call updates the history in place.
    """
    import mlx.core as mx
    import mlx.nn as nn

    mx_dtype = mx.float16 if dtype == torch.float16 else mx.bfloat16
    x, w, hist = _inputs()
    xm = mx.array(x).astype(mx_dtype)
    wm = mx.array(w).astype(mx_dtype)
    hm = mx.array(hist).astype(mx_dtype)
    slots = mx.array(_SLOTS)
    mx.eval(xm, wm, hm, slots)
    # The eager MLX model path: nn.silu(nn.Conv1d(groups=C)) over
    # concat(history, x). Evaluate it before the primitive mutates the pool.
    conv = nn.Conv1d(_CHANNELS, _CHANNELS, _WIDTH, groups=_CHANNELS, bias=False)
    conv.weight = wm[:, :, None]
    refs = {}
    for row, slot in enumerate(_SLOTS):
        if slot < 0:
            continue
        conv_input = mx.concatenate([hm[slot : slot + 1], xm[row : row + 1][None]], 1)
        refs[row] = nn.silu(conv(conv_input))[0, -1, :]
    mx.eval(*refs.values())

    out, updated = _run_mlx(x, w, hist, mx_dtype)
    for row, ref in refs.items():
        np.testing.assert_array_equal(out[row], np.array(ref.astype(mx.float32)))
    # The shifted history is exact in fp16/bf16 for dyadic inputs.
    np.testing.assert_array_equal(updated, _shifted_history(x, hist))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@requires_mps
@torch.inference_mode()
def test_backend_activation_divergence_is_bounded(dtype):
    """The two backends give the same conv history but different activations.

    Pin the channel-0 values, where SiLU(round(conv)) and round(SiLU(conv))
    disagree, and bound the elementwise divergence. A change that silently
    aligns the backends (or widens the split) must update this pin on purpose.
    """
    import mlx.core as mx

    mx_dtype = mx.float16 if dtype == torch.float16 else mx.bfloat16
    x, w, hist = _inputs()
    mlx_out, mlx_hist = _run_mlx(x, w, hist, mx_dtype)
    mps_out, mps_hist = _run_mps(x, w, hist, dtype)

    # The history update is identical; only the activation rounding differs.
    np.testing.assert_array_equal(mlx_hist, mps_hist)
    np.testing.assert_array_equal(mps_hist, _shifted_history(x, hist))

    live = _SLOTS >= 0
    a, b = mlx_out[live], mps_out[live]
    if dtype == torch.float16:
        # SiLU(round(-2.8984375)) in fp16: MLX -0.15148926, MPS -0.15136719.
        assert a[0, 0] == np.float32(-0.15148926)
        assert b[0, 0] == np.float32(-0.15136719)
        max_abs, max_rel = 2**-7, 2e-3  # one fp16 ulp of SiLU near 1
    else:
        # bf16: MLX -0.15136719, MPS -0.15039062.
        assert a[0, 0] == np.float32(-0.15136719)
        assert b[0, 0] == np.float32(-0.15039062)
        max_abs, max_rel = 2**-5, 2e-2  # one bf16 ulp of SiLU near 1
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    assert diff.max() <= max_abs
    rel = diff / np.maximum(np.abs(a.astype(np.float64)), 1e-30)
    assert rel.max() <= max_rel
