# SPDX-License-Identifier: Apache-2.0
"""Shared constants for Metal paged-attention partitioning."""

PARTITION_SIZE = 512

# The paged attention Metal kernel is template-instantiated for these block
# sizes only.  Sorted descending so the kernel block size picker selects the
# largest valid divisor first, minimising the block-table expansion ratio.
KERNEL_BLOCK_SIZES = (32, 16, 8)

# The general paged attention kernel is template-instantiated for these head
# sizes only; the source builder emits this list into the Metal source.  Every
# non-MLA MLX attention dispatch can fall back to it, so it bounds the head
# sizes those layers can serve; the tiled, NAX and GQA-decode kernels are
# optional fast paths over subsets of it.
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

# Query rows per threadgroup in the decode kernel's spec-verify window mode.
# 2 is the measured register/occupancy sweet spot on Apple GPUs: 2 rows run at
# 0.5-0.75x a one-row threadgroup per row, 4+ rows collapse to ~2x.  Injected
# into both the C++ dispatch (-DVLLM_METAL_PA_WINDOW_ROWS) and the shader
# source (#define) so host and kernel can never drift.
PA_WINDOW_ROWS = 2

# Largest head size window mode serves.  Per-thread register state in window
# mode is PA_WINDOW_ROWS * ceil(head_size / 32) accumulator floats, so 512
# would collapse occupancy the same way 4-row sub-windows did.  Models past
# this bound keep the expanded per-token verify layout (prepare_unified), and
# the C++ binding rejects wider window hints (-DVLLM_METAL_PA_WINDOW_MAX_HEAD).
PA_WINDOW_MAX_HEAD_SIZE = 256
