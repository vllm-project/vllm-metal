# SPDX-License-Identifier: Apache-2.0
"""DSpark parity must reject wrong proposal IDs, even within logit tolerance."""

import mlx.core as mx
import pytest
import torch

from tools.dspark_parity import check_tokens, compare


def test_proposal_mismatch_is_not_accepted_as_a_near_tie():
    native = mx.array([[[18.25, 18.5]]])
    reference = torch.tensor([[[18.25, 18.25]]])
    # Floating-point tolerance alone would accept this difference.
    compare(native, reference, atol=0.25, rtol=0.02)
    with pytest.raises(AssertionError, match="row 0, position 0"):
        check_tokens(mx.array([[1]]), torch.tensor([[0]]), native, reference)


def test_proposal_shapes_must_match():
    with pytest.raises(AssertionError, match="shapes"):
        check_tokens(mx.array([[1]]), torch.tensor([[1, 2]]), None, None)


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_reference_device_tensors_compare_and_report_mismatches(device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    native = mx.array([[[1.0, 2.0]]])
    reference = torch.tensor([[[1.0, 2.0]]], device=device, requires_grad=True)
    tokens = torch.tensor([[1]], device=device)
    assert compare(native, reference, atol=0, rtol=0)["exact"]
    check_tokens(mx.array([[1]]), tokens, native, reference)
    with pytest.raises(AssertionError, match="native token 0, reference token 1"):
        check_tokens(mx.array([[0]]), tokens, native, reference)


@pytest.mark.parametrize("value", [None, "1"])
@pytest.mark.parametrize(
    "module",
    [
        "tools.speculative_parity",
        "tools.dspark_parity",
    ],
)
def test_import_does_not_override_caller_tf32_setting(monkeypatch, value, module):
    import importlib
    import os

    if value is None:
        monkeypatch.delenv("MLX_ENABLE_TF32", raising=False)
    else:
        monkeypatch.setenv("MLX_ENABLE_TF32", value)
    importlib.reload(importlib.import_module(module))
    assert os.environ.get("MLX_ENABLE_TF32") == value
