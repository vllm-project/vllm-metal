# SPDX-License-Identifier: Apache-2.0
"""Shared constants for Metal paged-attention partitioning."""

PARTITION_SIZE = 512

# The paged attention Metal kernel is template-instantiated for these block
# sizes only.  Sorted descending so the kernel block size picker selects the
# largest valid divisor first, minimising the block-table expansion ratio.
KERNEL_BLOCK_SIZES = (32, 16, 8)

# Uncompressed paged attention (GQA decode and tiled prefill) is instantiated
# for all eight head sizes below; the source builder emits this list into the
# Metal source. GQA window decode covers the subset <= PA_WINDOW_MAX_HEAD_SIZE,
# and M5 NAX prefill covers {64, 96, 128, 256, 512}.
KERNEL_HEAD_SIZES = (64, 80, 96, 112, 128, 192, 256, 512)

# TurboQuant's FWHT rotation requires power-of-two head dimensions >= 64.
TQ_KERNEL_HEAD_SIZES = (64, 128, 256, 512)

# The head-tiled MLA paged decode kernel admits a narrower set than the general
# paged kernel above: it is instantiated for block sizes 16 and 32 only.
# Membership test only, so a frozenset (no picker order is needed).
MLA_KERNEL_BLOCK_SIZES = frozenset({16, 32})

# Simdgroups in one threadgroup of the GQA-family kernels. Each kernel declares
# 32 * GQA_MAX_SIMDGROUPS threads as its bound, and larger query-head groups
# run in more threadgroups. M1/M2 cap register-heavy pipelines below 1024
# threads, and a launch past a pipeline's cap writes nothing.
GQA_MAX_SIMDGROUPS = 8

# Query rows per warp in GQA spec-verify window mode. 2 rows saturate memory
# bandwidth with concurrent cache reuse across sub-windows, whereas 4 rows adds
# ~44% per-pass register/ALU cost and regresses W=2 and W=6 on M5 Max. Injected
# into both the Metal source (#define) and C++/MPS builds (-D) so host and
# shader never drift.
GQA_WINDOW_ROWS = 2

# Largest head size GQA window mode serves. Per-thread register state in window
# mode scales with GQA_WINDOW_ROWS * ceil(head_size / 32) accumulator floats, so
# 512 keeps the expanded 1-row-per-segment verify layout (prepare_unified), and
# the C++ binding rejects wider window hints (-DVLLM_METAL_PA_WINDOW_MAX_HEAD).
PA_WINDOW_MAX_HEAD_SIZE = 256
