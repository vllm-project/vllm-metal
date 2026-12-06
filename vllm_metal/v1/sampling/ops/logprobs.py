# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Vendored from vllm b46907cce0f7 (== v0.33.0), Apache-2.0:
# vllm/v1/sample/ops/logprobs.py,
# which vllm-project/vllm#63373 removes. Local change: fall back to eager when
# the compiled kernel cannot be built (see batched_count_greater_than).
"""Some utilities for logprobs, including logits."""

import torch
from torch._dynamo.exc import BackendCompilerFailed
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _count_greater_than(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    torch._check(x.shape[0] >= 1)
    torch._check(x.shape[0] == values.shape[0])
    return (x >= values).sum(-1)


_compiled_count_greater_than = torch.compile(
    _count_greater_than, backend=current_platform.simple_compile_backend
)
_use_compiled = True


def batched_count_greater_than(x: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Counts elements in each row of x that are greater than the corresponding
    value in values.  Use torch.compile to generate an optimized kernel for
    this function. otherwise, it will create additional copies of the input
    tensors and cause memory issues.

    Inductor builds the kernel with the host C++ toolchain on first use. Without
    a working one (no Command Line Tools, or a stale precompiled header in
    inductor's cache) the eager expression gives the same counts.

    Args:
        x (torch.Tensor): A 2D tensor of shape (batch_size, n_elements).
        values (torch.Tensor): A 2D tensor of shape (batch_size, 1).

    Returns:
        torch.Tensor: A 1D tensor of shape (batch_size,) with the counts.

    """
    global _use_compiled
    if _use_compiled:
        try:
            return _compiled_count_greater_than(x, values)
        except BackendCompilerFailed as exc:
            logger.warning_once(
                "Compiling the logprob rank kernel failed; using eager PyTorch, "
                "which is slower for large batches. Install the Xcode Command Line "
                "Tools or clear the torch inductor cache to restore it. Cause: %s",
                str(exc).splitlines()[0],
            )
            _use_compiled = False
    return _count_greater_than(x, values)
