# MoE Expert Offloading

Mixture-of-experts checkpoints are mostly expert weights, but each token runs
only `top_k` of them. With expert offloading, the experts stay in the
checkpoint on disk and each MoE layer reads the experts its tokens route to,
through a cache in unified memory. This serves MoE models that do not fit in
memory when fully loaded.

Each step stacks the selected expert weights and remaps the router's indices
to their positions in the stack. The layer uses mlx-lm's `SwitchGLU` or
`SwitchMLP` with the checkpoint's projection weights and quantization settings.

## Quick Start

```bash
vllm serve mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit \
  --max-model-len 4096 \
  --max-num-seqs 2 \
  --additional-config '{"moe_expert_offload": {"cache_gb": 1.5}}'
```

| Key | Description |
|-----|-------------|
| `moe_expert_offload.cache_gb` | Memory for cached experts, in GiB. Required to enable offloading. |

The cache retains at most `cache_gb` GiB of expert weights between calls. A long
prefill can touch every expert in a layer. Those weights must stay available
until MLX stacks them, even when they exceed the cache size. KV sizing
therefore reserves the larger of the cache and the largest expert layer, plus
one copy of that layer for the stacked projections.

## Choosing the cache size

The cache keeps each layer's own experts, and shares what those private caches
leave unused across layers. With a single request, each decode step reads
`top_k` experts per layer; a layer keeps the experts of its last call, so a
cache below what one step reads no longer evicts a layer's experts for the layer
that runs next. A prefill reads many more experts than a decode step, and can
only fit by reclaiming the other layers' private caches for that call; they
refill when their layer runs again. The cache stays below the memory reserved
for it, so a small cache keeps its per-layer experts instead of reclaiming.
Offloading targets one to a few concurrent requests on Macs that cannot hold the
model.

Expect lower decode throughput than a resident model, because every MoE layer
waits for its routing before it reads experts, and misses read from the SSD.

## Supported checkpoints

- mlx-lm text models whose experts are mlx-lm `SwitchGLU` or `SwitchMLP` layers, in two
  safetensors layouts: experts stacked under `<block>.switch_mlp` (mlx-community
  conversions such as Qwen3-30B-A3B) and one tensor per expert under
  `<block>.experts.<j>` (OLMoE and Qwen1.5-MoE conversions).
- [GGUF](gguf.md) MoE checkpoints (Qwen3 MoE), with quantized or F16/BF16/F32
  experts. Each expert is read from the `.gguf` file, and outputs match the
  resident model up to kernel rounding.
- Shared experts, attention and embeddings stay resident.

Not supported: the MPS backend, AWQ and multimodal checkpoints,
pipeline and data parallelism, LoRA, speculative decoding, and checkpoints that name
expert projections differently (Mixtral's `w1`/`w2`/`w3`).
