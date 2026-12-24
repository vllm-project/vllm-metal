# GGUF

vllm-metal supports dense decoder (including Gemma 3 and Gemma 4), Qwen3 MoE,
Qwen3.5, Qwen3.5 MoE, and Inkling 2 Mini GGUF checkpoints through the MLX
runtime. A GGUF file carries weights only, so it needs a Hugging Face config and
tokenizer source. That source can be a quantized checkpoint, such as an
mlx-community 4-bit, FP8, or AWQ repository; vllm-metal reads only its config
and tokenizer.

## Local weights

Use a local `.gguf` file and point `--tokenizer` at the matching config and
tokenizer source:

```bash
vllm serve /path/to/model.gguf \
  --tokenizer Qwen/Qwen3-0.6B
```

If `config.json` is next to the `.gguf`, `--tokenizer` is optional.

## Remote weights

Remote references use the same `repo_id:quant` shape as vLLM's GGUF plugin:

```bash
vllm serve bartowski/Qwen_Qwen3-0.6B-GGUF:Q8_0 \
  --tokenizer Qwen/Qwen3-0.6B
```

The source priority is:

```text
--hf-config-path > --tokenizer > GGUF weights repository
```

vllm-metal downloads exactly one matching `.gguf` file from the remote
repository. A quant published both as one file and as that file's shards
resolves to the single file. Missing or ambiguous matches, and quants published
only as shards, fail before model load. A config from an unsupported model
family fails earlier, before the `.gguf` file is selected or downloaded.

With `HF_HUB_OFFLINE=1`, remote references select from the cached repo listing
of the requested revision, or from its cached files when the cache has no
listing. Cache the matching GGUF file and companion config/tokenizer first;
missing, ambiguous, or shard-only matches also fail before model load.

## Hadamard-folded weights

Prism Hadamard checkpoints store linear weights folded by a block normalized
Sylvester-Walsh-Hadamard rotation and optional +/-1 signs. vllm-metal reads
`prism.hadamard` version 1 metadata and applies the matching float32 rotation
and signs to each folded layer's activation before its matmul, keeping the
packed weights untouched. Sign modes `identity`, `explicit` and `explicit-post`
are supported on the llama.cpp-verified archs (`llama`, `qwen3`, `qwen3moe`,
`qwen35`, `qwen35moe`). `prism.hadamard.gdn_v_grouped` keeps a folded
`ssm_out` weight in grouped value-head order instead of applying the tiled V
head column permutation. Folded weights must be quantized `nn.Linear` weights
stored unmerged. Version 2 manifests (tied latent output), inverse-lookup
tables, folded embeddings and unsupported archs fail at load.

Loyal 6GB is a dense Qwen3.8-27B (`qwen35`) checkpoint with TQ1_0 ternary
weights and folded weights:

```bash
vllm serve /path/to/loyal-6gb.gguf --tokenizer Qwen/Qwen3.8-27B
```

## Current scope

- Supported model families: Qwen2, Qwen3, Qwen3 MoE (`qwen3moe`), Llama,
  Mistral, Qwen3.5 (`qwen35`), Qwen3.5 MoE (`qwen35moe`), Gemma 3 (`gemma3`),
  dense Gemma 4 (`gemma4`), Muse Glimmer (`muse_glimmer`), and Inkling 2 Mini
  (`inkling2_loop`).
- Muse Glimmer serves text only:
    - Point `--tokenizer` at `meta-models/Muse-Glimmer-1.5-30B`, or at a local
      copy of its config and tokenizer.
    - Meta's 4-bit file loads as `meta-models/Muse-Glimmer-1.5-30B-GGUF:Q4_K`.
    - The `mmproj` projector and the drafter in that repository are not
      loaded, so image and video input are unavailable.
    - For reasoning and tool-call flags and for speculative decoding, see the
      Muse Glimmer notes under
      [Text-Only Language Models](supported_models.md#text-only-language-models).
- Gemma 3 serves text only. Point `--tokenizer` at the 1B text config or a 4B+
  `Gemma3ForConditionalGeneration` repository, such as `google/gemma-3-4b-it`.
- Gemma 4 serves text only, for the dense E2B, E4B, 12B and 31B checkpoints.
  Point `--tokenizer` at the original repository, such as
  `google/gemma-4-E2B-it`. The 26B-A4B MoE checkpoint is not supported.
- Qwen3.5 and Qwen3.5 MoE serve text only and images are refused. Point
  `--tokenizer` at the `Qwen3_5ForConditionalGeneration` or
  `Qwen3_5MoeForConditionalGeneration` repository, such as `Qwen/Qwen3.5-9B`
  or `Qwen/Qwen3.6-35B-A3B`.
  vllm-metal does not load `mmproj` files. Files that embed a
  multi-token-prediction block, such as unsloth's `-MTP-GGUF` repos, load
  with that block skipped. MTP speculative decoding is not supported.
- Inkling 2 Mini serves text only. Point `--tokenizer` at
  `thinkingmachines/Inkling-2-Mini`. Files that keep NVFP4 experts, such as
  ggml-org's NVFP4 and every unsloth UD file, do not load.
- Supported qtypes: Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K,
  Q6_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, and TQ1_0,
  plus plain F32/F16/BF16 tensors, mixed freely within one file, so
  llama.cpp's Q4_K_M, Q5_K_M, IQ3_M, IQ3_XS, IQ3_XXS, IQ2_M, IQ2_S, IQ2_XS
  and IQ2_XXS exports, bartowski's Q4_K_L, and unsloth's UD-Q4_K_XL load.
  Remote reference tags accept Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q2_K and
  Q2_K_S/M/L, Q3_K and Q3_K_S/M/L, Q4_K and Q4_K_S/M/L, Q5_K_S/M/L, Q6_K,
  Q6_K_L, IQ4_NL, IQ4_XS, IQ3_S, IQ3_M, IQ3_XS, IQ3_XXS, IQ2_M, IQ2_S,
  IQ2_XS, IQ2_XXS, and the plain types.
- IQ4_NL and IQ4_XS weights need about twice their file size in memory, so
  a mostly-IQ4 file uses more than the same model's Q4_K_M. IQ3_S weights
  also need more memory than their file size, so an IQ3_M file uses about as
  much as the same model's Q4_K_M. TQ1_0 ternary weights repack into MLX's
  2-bit affine form with group size 128, so they need about a third more
  memory than their file size.
- Q2_K/Q3_K/Q6_K/IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS weights stay in their GGUF
  blocks and run on custom Metal kernels. Small batches use a fused kernel on
  the packed blocks, and larger ones, such as a prefill, dequantize a
  transient dense copy of the weight for one GEMM and free it afterwards.
- When a tied model's file also carries `output.weight`, logits use it, as
  llama.cpp does: llama-quantize stores that table at the output qtype (for
  example Q6_K) even when `token_embd` uses a lower one. An `output.weight` in
  a qtype the loader cannot run is skipped and the head stays tied.
- Unsupported: IQ1, Q2_0, MXFP4, NVFP4 and TQ2_0, MoE models other than
  Qwen3 MoE, Qwen3.5 MoE and Inkling 2 Mini, SSM or hybrid models other than
  Qwen3.5 and Qwen3.5 MoE, vision input, sharded GGUF files, Hadamard
  manifests other than the version 1 scope above, and LoRA
  (`--enable-lora`).
