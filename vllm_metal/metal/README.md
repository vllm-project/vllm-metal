# Metal kernels

The MLX and PyTorch MPS launchers share shaders in [kernels_v2](kernels_v2/).
For paged attention, start with the launcher that chooses the kernel and
binds its buffers.

| Backend | Entry point | Dispatch |
|---|---|---|
| MLX | [get_ops](./__init__.py) and [nanobind bindings](mlx_bindings.cpp) | [paged_attention.cpp](paged_attention.cpp) |
| PyTorch MPS | [mps_ops.py](../pytorch_backend/mps_ops.py) | [mps_ops.mm](../pytorch_backend/mps_ops.mm) |

[paged_attention_kernels.h](paged_attention_kernels.h) defines shared kernel
names and grid calculations. Keep both launchers in sync with the shader
when changing buffer indices, function constants or tile sizes.

For [MLA decode](kernels_v2/mla.metal), keep kernel geometry, function
constant indices and split selection in the shared header. The MLX launcher
in [mla.cpp](mla.cpp) supplies device limits and builds the per-query rows
and compact workspace from exact context lengths. MLA runs on MLX only.

## Packed NAX prefill

[pagedattention_nax.metal](kernels_v2/pagedattention_nax.metal) uses Metal
Performance Primitives (MPP) on devices supporting Apple GPU family 10 and
macOS 26.2 or later. It supports FP16 and BF16, head sizes 64, 96, 128, 256
and 512, and kernel page sizes 8, 16 and 32. Before profiling MLX, check
`nax_eligible` and `select_paged_attention_route` in the launcher. For
example, MLX sends multimodal prefix ranges to tiled prefill.

MLX NAX prefill accepts per-head or per-query sinks and a bounded
`relative_bias[row, head, distance]`. Rows index the packed batch, including
any leading decode rows. Distance counts tokens back from the query within
its sequence. Bias is added after scaling, with zero bias beyond the
supplied extent. Each sink contributes once to the softmax denominator.
Prefills that combine attention softcap with per-query sinks or relative
bias use tiled attention.

### How a query maps to the grid

Let `G = query_heads / kv_heads` and `W = ceil(head_size / 128)`. Each
threadgroup handles one KV head (x) and one tile of `BQ = 64 / W` rows (y)
(`64` for head sizes up to 128, `32` for 256, `16` for 512). Each row is a
`(token, local head)` pair. If `G` does not divide `BQ`, the heads of one token
can span two tiles.

For single-pass launches, the host's `nax_pair_blocks` and the shader's
`first_q_block` in [utils.metal](kernels_v2/utils.metal) use the same formula.
Sequence `i` starts at block `floor(cu_seqlens_q[i] * G / BQ) + i`.
The extra block per sequence keeps partial tiles disjoint. The final
boundary gives the grid height. The shader uses `find_seq_idx<BQ>` to map
each block back to its sequence.

When estimating parallelism, count only active tiles. When a sequence's
pairs are an exact multiple of `BQ`, its trailing block exits before loading
Q or KV.

- In mixed MLX batches, the same formula skips the decode prefix when
  decode runs separately. The prefill kernel still indexes the full batch.
- Within a partial query tile, inactive rows read a valid query and skip
  the store. Only the final incomplete KV tile needs guarded loads.
  Causal and sliding-window masks still apply.
- Each SIMD group caps its output accumulator at 128 columns (`<= 64` FP32
  registers per thread). Head size 256 teams two SIMD groups per 16 rows
  (`BQ = 32`, splitting the 32 keys), and head size 512 teams all four SIMD
  groups per 16 rows (`BQ = 16`, splitting two 16-key halves across two
  256-dim halves). Each team exchanges FP32 scores in 4 KiB of threadgroup
  memory, computes QK once, and writes disjoint 128-column output slices.

### Adaptive KV splitting

MLX and MPS use `plan_nax_prefill` to choose a common KV chunk size from
host length bounds. Each request gets its own partition count. The planner
budgets four threadgroups per GPU core for split work, counting
`ceil(query_tokens * G / BQ) * kv_heads` active threadgroups per partition.
Single-pass requests write directly and consume none of this budget.

The shader divides each query tile's visible KV range across its partitions.
Only split requests write FP32 partials. The reducer rescales them to a
shared softmax maximum before normalizing. With an unknown GPU core count
or missing multi-request length metadata, the batch runs in one pass.

## Finding a shader

The [source builders](./__init__.py) strip local includes and concatenate
the files listed below. Paged attention, NAX, TurboQuant, GDN and MLA all
include `utils.metal` first.
See [build.py](build.py) for the library mapping and [constants.py](constants.py)
for shared build parameters.

| Library | Workload | Shaders in `kernels_v2/` |
|---|---|---|
| `paged_attention_v2_kern` | KV scatter, decode, verification windows and tiled prefill | `reshape_and_cache.metal`, `pagedattention.metal`, `pagedattention_tiled.metal` |
| `paged_attention_nax_kern` | Optional packed prefill | `pagedattention_nax.metal` |
| `turboquant_kern` | Quantized KV writes, attention and reduction | `turboquant.metal` |
| `gdn_kern` | Convolution, recurrence, state updates and Inkling short convolution | `gdn_conv1d_update.metal`, `recurrent_scan.metal`, `gdn_linear_attention.metal`, `gdn_state_scatter.metal`, `inkling_short_conv.metal` |
| `paged_mla_kern` | Head-tiled paged MLA decode with optional split-KV reduction | `mla.metal` |
| `rope_kern` | Q and K rotation | `rope.metal` |
| `normalization_kern` | RMS normalization and residual addition | `normalization.metal` |
| `sampling_kern` | Sampling and filtering | `sampling.metal`, `sampling_filter.metal` |
| `grouped_experts_kern` | Quantized MoE route packing and grouped projections | `expert_tiles.metal`, `grouped_projection.metal` |

`recurrent_scan.metal` holds the scan that GDN, KDA and Mamba-2 share. MLX fixes the
sizes with function constants, because reading them at run time slows one-token
steps. PyTorch-MPS launches GDN with `torch.mps.load_metallib`, which cannot set
function constants, so it enters through `gdn_linear_attention.metal`. On MLX, a
step in which some request brings more than one token packs eight value rows per
SIMD group when the key dimension is 128 and the value dimension is divisible by
eight. Every other launch uses one row.

MLX also compiles individual shaders at runtime with `mx.fast.metal_kernel`.

- [packed_conv.py](../attention/impls/packed_conv.py) loads `packed_conv1d.metal`
  with `utils.metal` for GDN prefill and Mamba-2 (SiLU) and LFM ShortConv (B and
  C gates).
- [qsa.py](../attention/impls/qsa.py) uses the same head-tiled MMA kernel
  (`qsa_sparse_attention.metal`) for prefill, mixed batches and decode.
  Small grids with enough active KV tiles split the work across threadgroups.
  Only these launches need `qsa_sparse_attention_reduce.metal` to merge FP32
  partials. MMA and partitioning change the reduction order, so the tests
  compare the result with FP64 attention using dtype-specific tolerances.
- [raw_block.py](../gguf/raw_block.py) uses `gguf_raw_block.metal` for
  dequantization and matrix-vector products, including gathered experts.

## Testing a change

Workers load prebuilt artifacts by default. To test source changes, follow
the [build guide](../../docs/CONTRIBUTING.md#editing-the-metal-kernels).
Use macOS SDK 26.2 or later to build the optional NAX library. From the
repository root, rebuild both launchers and check prefill on both backends.

```bash
python -m vllm_metal.metal.build
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m pytest -q tests/test_nax_prefill.py tests/test_mps_attention.py
python tools/nax_prefill_parity.py
```

The parity tool requires a NAX-capable GPU and compares NAX with tiled prefill.
Check tile boundaries, odd GQA ratios, mixed batches and D512 when changing the
grid. For serving experiments, set `VLLM_METAL_BUILD_FROM_SOURCE=1` and restart
workers after edits. Use `VLLM_METAL_DISABLE_NAX=1` for a fallback comparison.
Verify the executed route separately from timing. See the
[profiling guide](../../docs/profiling.md) and
[macOS benchmark guide](../../docs/benchmarking-macos.md).

## Sources and licenses

Portions of `utils.metal` and `pagedattention.metal` are adapted from Apple's
[MLX](https://github.com/ml-explore/mlx) framework (Apache-2.0, © 2023 Apple
Inc.). `pagedattention.metal` also adapts portions of the
[vLLM project](https://github.com/vllm-project/vllm) (Apache-2.0).
`turboquant.metal`, `pagedattention_tiled.metal`, and `mla.metal` are
vLLM-project Apache-2.0 sources. `pagedattention_nax.metal` adapts MLX's
`steel_attention_nax` (MIT, © 2025 Apple Inc.).
`recurrent_scan.metal` adapts mlx-lm's packed recurrence layout
(MIT, © 2025 Apple Inc.). `qsa_sparse_attention.metal` adapts mlx-vlm's indexed
QSA kernel (MIT, © 2025 Prince Canuma).
