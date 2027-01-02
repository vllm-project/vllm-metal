# Supported Models

vllm-metal supports text language models and a small set of native multimodal
models on Apple Silicon. For speech and image generation through vLLM-Omni,
see [Omni](omni.md).

## Legend

| Symbol | Meaning |
| --- | --- |
| ✅ | Supported model/feature |
| 🔵 | Experimental supported model/feature |
| ❌ | Not supported model/feature |
| 🟡 | Verified only with a tiny model; real checkpoint unverified |

Each row tracks a model family. The **Example checkpoint** is one configuration
we have actually run on Metal — a starting point, not the only checkpoint that
works. For MLX, other sizes and quantizations of the same family generally work too;
per-machine details (chip, RAM, macOS, reference match) and the full change
history live in the project's PRs, not in this table. If a model or checkpoint
does not work, please open an issue rather than adding more rows or example
checkpoints.

The **PyTorch MPS** column covers the opt-in `VLLM_METAL_BACKEND=mps` path;
blank MPS cells are unverified.

<!-- Keep this a high-level support matrix. Add a feature column only once at
least one shipped model uses it (e.g. speculative decoding, tensor parallel) —
do not add columns for unimplemented features. -->

## Text Pooling

The MLX backend has experimental text-only pooling support. See
[Text Pooling](text_embedding_pooling.md) for scope, usage, and
validation guidance. Rerankers converted from a causal LM need
`hf_overrides` with their classifier tokens, as shown there.

D3 (Decision 3.0) answers choice, yes/no, and score questions about text or JSON.
See [Structured decisions](structured_decisions.md) for supported checkpoints
and `/v1/systemone` usage.

| Model | MLX | PyTorch MPS | Runner | Example checkpoint |
| --- | --- | --- | --- | --- |
| Qwen3-Embedding | 🔵 | | `pooling` / `embed` (paged) | `mlx-community/Qwen3-Embedding-0.6B-8bit` |
| Qwen3-Reranker | 🔵 | | `pooling` / `classify` (paged) | `mku64/Qwen3-Reranker-0.6B-mlx-8Bit` |
| mxbai-rerank-v2 | 🔵 | | `pooling` / `classify` (paged) | `mixedbread-ai/mxbai-rerank-base-v2` |
| bge-reranker-v2-gemma | 🔵 | | `pooling` / `classify` (paged) | `BAAI/bge-reranker-v2-gemma` |
| d3 (Decision 3.0) | 🔵 | | `pooling` / `classify` + `/v1/systemone` (text-only) | `vllm-sr/d3-nano` |
| BGE-M3 | 🔵 | | `pooling` / `embed`, `token_classify` (encoder) | `BAAI/bge-m3` |
| Multilingual E5 Base | 🔵 | | `pooling` / `embed` (encoder) | `intfloat/multilingual-e5-base` |
| EmbeddingGemma 2 | 🔵 | | `pooling` / `embed` (text, image, audio, video) | `google/embeddinggemma-2` |

## Multimodal Language Models

Native multimodal support uses the paged backend. Video token pruning is
unsupported; leave `--video-pruning-rate` unset.

| Model | MLX | PyTorch MPS | Runner | Scope | Example checkpoint |
| --- | --- | --- | --- | --- | --- |
| Qwen3-VL | 🔵 | | native multimodal paged generation | image and video input | `mlx-community/Qwen3-VL-4B-Instruct-4bit` |
| Qwen3.5 / 3.6 (dense and MoE) | 🔵 | | native multimodal paged generation | image and video input, including block-FP8 checkpoints. GGUF stays text-only | `mlx-community/Qwen3.5-4B-MLX-4bit` |
| Ternary-Bonsai 2 / 2.5 (PrismML) | 🔵 | | native multimodal paged generation | image input; `--language-model-only` supported; MLX packs only | `prism-ml/Ternary-Bonsai-2-2B-mlx-2bit` |
| PaddleOCR-VL | 🔵 | | native multimodal paged generation | image input, no video | `PaddlePaddle/PaddleOCR-VL-1.6` |
| LFM2-VL / LFM2.5-VL | 🔵 | 🔵 | native multimodal paged generation on the ShortConv text tower | image input, no video; one tile grid plus thumbnail per image; needs a checkpoint packaged for Transformers, which the MLX conversions are not | `LiquidAI/LFM2.5-VL-1.6B` |
| LFM3-VL | 🔵 | | native multimodal paged generation on the LFM3 text tower | image input, no video; the image processor comes from mlx-vlm | `LiquidAI/LFM3-VL-2B-MLX-4bit` |
| LFM3-Audio | 🔵 | | native multimodal paged generation on the LFM3 text tower | audio input to text, clips up to 30 seconds; no speech output | `LiquidAI/LFM3-Audio-2B-MLX-4bit` |
| Gemma 4 | 🔵 | | mlx_lm text backbone + mlx-vlm encoder sidecar, paged generation | image input; audio and video input on E2B/E4B; bidirectional attention inside image blocks on sliding-window layers | `mlx-community/unsloth-gemma-4-26B-A4B-it-qat-oQ4`, `mlx-community/gemma-4-e2b-it-4bit` (audio, video) |

Qwen3.5 and 3.6 checkpoints with the `qwen3_5` or `qwen3_5_moe` architecture,
2D E4M3 weights, 128×128 blocks and floating-point inverse scales accept
text, images and video by default. MLX-VLM converts these weights to MXFP8.
Use `--language-model-only` to keep the MLX-LM BF16 text path for dense
data parallelism, LoRA adapters targeting MoE experts or MLX-LM config
overrides. Generated text can differ between the two loaders.

Gemma 4 keeps its text path exactly as on the text-only table (mlx_lm model,
selective logits, intermediate forward); only `vision_tower` and `embed_vision`
are loaded from the checkpoint through mlx-vlm, plus `audio_tower` and
`embed_audio` on checkpoints whose config has an `audio_config` (E2B and E4B).
Those checkpoints accept audio input; audio soft tokens attend causally, as in
HF. E2B and E4B also accept video: vLLM's processor samples up to 32 frames
at 70 soft tokens each, and the sidecar encodes them through the same vision
tower, two frames at a time. The 26B and 31B checkpoints keep video off,
since their bidirectional image attention needs a whole video (up to 2,496
tokens) inside one prefill step. The sidecar activates in
`VLLM_METAL_MULTIMODAL_MODE=auto` when the checkpoint resolves to a local
safetensors directory with `vision_tower.*` weights, the HF `Gemma4Processor`
builds (the checkpoint's `processor_config.json` needs a `video_processor`
block with transformers 5.14+), and no speculative decoding is configured;
otherwise the model stays text-only and the reason is logged. For a repo ID,
the sidecar checks the cache selected by `--download-dir`, or the default
Hugging Face cache when the flag is omitted.
To use a separate disk, run `hf download <repo> --cache-dir /path/to/cache`
first, then serve with `--download-dir /path/to/cache`. A cache miss keeps
the model in text-only mode. Not every conversion meets these conditions:
`mlx-community/gemma-4-12B-it-4bit` ships no vision weights, so it serves
text-only.

Image soft tokens attend bidirectionally to each other inside their own image
block on sliding-window layers, matching HF's
`create_masks_for_vision_model` semantics; full-attention layers and text
tokens stay causal. By default the tiled Metal prefill kernel applies this
mask itself from a per-row range buffer (vLLM's `mm_prefix` contract) and the
engine logs `Metal: mm_prefix ranges on R row(s)` the first time a prefill
batch carries image-block rows; `VLLM_METAL_MM_PREFIX_PATH=recompute` selects
the reference path instead, which recomputes the block rows with MLX SDPA
after the kernel and logs `Metal: bidirectional image attention: N
segment(s), M block(s), R row(s)`. Both paths give the same mask; the kernel
path attends each row once. A float32 KV cache keeps the recompute path,
since the tiled kernel has no float32 instantiation.
At startup the engine logs which path image blocks take, for example
`Metal: image blocks attend through the tiled prefill kernel
(VLLM_METAL_MM_PREFIX_PATH=kernel, bfloat16 KV cache)`. An image block that
does not fit inside one prefill
step falls back to causal attention for the rest of the request, with a
warning containing `falling back to causal attention`; raise
`--max-num-batched-tokens` or lower `--max-num-seqs` to keep the block inside
one step instead. `--max-num-batched-tokens` must be at least the image
soft-token count plus two (282 by default, for the boi/eoi tokens) so a block
fits one prefill step at all. TurboQuant KV cache compression is refused at
load time in sidecar mode because neither image-attention path supports it: the
tiled kernel has no TurboQuant variant, and the recompute reads K/V back from
the paged cache unquantized.

## Text-Only Language Models

Prefix caching is enabled by default where supported, as shown in the table
below. It is currently disabled for Nemotron-H and Granite 4.0 hybrid models.

HF AWQ checkpoints load through mlx-lm's `_transform_awq_weights` repack, with an
entry-point preflight that normalizes AutoAWQ aliases (`w_bit`, `q_group_size`,
uppercase `"GEMM"`) and rejects unsupported variants (`gemv`, `bits != 4`,
`group_size != 128`, `zero_point=false`) before model state is built. Verified
for Qwen2.5, Llama 3, and Mistral
([#340](https://github.com/vllm-project/vllm-metal/pull/340),
[#381](https://github.com/vllm-project/vllm-metal/pull/381)).

GGUF checkpoints serve by detection like AWQ, with no env flag:
vllm-metal's GGUF engine integration sets `quantization=gguf` from the file
(vLLM 0.24 moved its in-tree GGUF support to the CUDA/ROCm-only
[vllm-gguf-plugin](https://github.com/vllm-project/vllm-gguf-plugin)). Dense
`qwen2`/`qwen3`/`llama`/`mistral`, Qwen3 MoE (`qwen3moe`), and text-only
Qwen3.5 (`qwen35`), Qwen3.5 MoE (`qwen35moe`), Gemma 3 (`gemma3`), dense
Gemma 4 (`gemma4`), Inkling 2 Mini (`inkling2_loop`) and Muse Glimmer
(`muse_glimmer`) checkpoints load from a
local `.gguf` (including llama.cpp's Q4_K_M and Q5_K_M exports) or a remote
`repo_id:quant` reference and stay quantized in memory. Qwen3.5/3.8
checkpoints with TQ1_0 ternary tensors and version-1 `prism.hadamard` folded
weights, such as Loyal 6GB, load through the same GGUF path. See
[GGUF](gguf.md) for the supported qtypes, exclusions, and serve examples.
Verified end-to-end on Qwen3-0.6B, Llama-3.2-1B-Instruct, and
Mistral-7B-Instruct-v0.3 in Q8_0 and Q4_K_M, on Qwen3.5-0.8B Q8_0, 4B
Q5_K_M, and 9B Q4_K_M, on Gemma 3 4B Q4_K_M, on Qwen3.6-35B-A3B Q4_K_M, on
Gemma 4 E2B Q4_0 and BF16 and 12B Q4_0, and on Inkling 2 Mini Q8_0, Q4_K_M and
Q2_K ([#415](https://github.com/vllm-project/vllm-metal/issues/415),
[#761](https://github.com/vllm-project/vllm-metal/issues/761)).

Mistral Small 3.1 (`mlx-community/Mistral-Small-3.1-24B-Instruct-2503-4bit`) is
a vision-language model. By default vllm-metal serves its text backbone through
mlx_lm and rejects image input. Ministral 3 and Devstral Small 2 take the same
path but fail at load on `attn_scale`
([#1130](https://github.com/vllm-project/vllm-metal/issues/1130)).

Ling-3.0 Tiny supports the official BF16 checkpoint and MLX-native MXFP8
checkpoints converted from it. Direct loading of the official serialized
block-FP8 checkpoint is not supported.

**Muse Glimmer** serves text only. Image and video input are refused.

- Loads Meta's `Muse-Glimmer-30B` and `Muse-Glimmer-1.5-30B` checkpoints and
  the 1.5 4-bit GGUF file (see [GGUF](gguf.md)).
- For reasoning output, add `--reasoning-parser muse_glimmer`. For tool calls,
  add `--enable-auto-tool-choice --tool-call-parser muse_glimmer`.
- Glimmer 1.5 supports DFlash-2 speculative decoding on both the BF16 and the
  GGUF checkpoint, with either of Meta's draft models:
    - `meta-models/Muse-Glimmer-1.5-30B-assistant` (BF16).
    - `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, which accepts as
      many drafted tokens and uses about 4.5 GB less memory.

    ```bash
    --speculative-config '{"method": "dflash", "model": "meta-models/Muse-Glimmer-1.5-30B-assistant", "num_speculative_tokens": 15}'
    ```

- Meta's INT4 draft model does not load.
- Not checked yet: n-gram and draft-model speculation, and TurboQuant.

Muse Spark has no multimodal adapter, so vllm-metal serves it through mlx-vlm
and refuses image, video and audio input.

| Model | MLX | PyTorch MPS | Attention Kernel | Automatic Prefix Cache | Example checkpoint |
| --- | --- | --- | --- | --- | --- |
| Qwen3 | ✅ | 🔵 | GQA (paged) | ✅ | `Qwen/Qwen3-0.6B` |
| Qwen3.5 / 3.6 / 3.8 | ✅ | 🔵 | Hybrid SDPA + GDN linear (3.6 adds MoE) | 🔵 | `mlx-community/Qwen3.8-27B-8bit` |
| Qwen3-Next | ✅ | | Hybrid SDPA + GDN linear | 🔵 | `mlx-community/Qwen3-Next-80B-A3B-Instruct-8bit` |
| LFM2 / LFM2.5 | ✅ | 🔵 | Hybrid SDPA + ShortConv | ✅ | `LiquidAI/LFM2.5-1.2B-Instruct` |
| LFM3 | 🔵 | | Hybrid full/sliding SDPA + ShortConv | ✅ | `LiquidAI/LFM3-1.7B-MLX-4bit` |
| Inkling 2 Mini | 🔵 | | Looped relative-position GQA + short convolutions, NAX or tiled prefill | ✅ | `thinkingmachines/Inkling-2-Mini` |
| Qwen4 (35B-A3B) | 🔵 | | Hybrid QSA sparse attention (SDPA at `--max-model-len 2051` or less) + GDN linear (MoE) + per-layer n-gram embedding | ❌ | `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` |
| Nemotron-H (Nemotron 3.5 Lightning) | 🔵 | | Hybrid SDPA + Mamba-2 (MoE) | ❌ | `mlx-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit` |
| Granite 4.0-h-micro | 🔵 | | Hybrid SDPA + Mamba-2 | ❌ | `mlx-community/granite-4.0-h-micro-4bit` |
| Gemma 4 | ✅ | | GQA + per-layer sliding window + YOCO | ✅ | `mlx-community/gemma-4-e2b-it-4bit` |
| Gemma 3 | ✅ | | GQA + per-layer sliding window (paged) | ✅ | `mlx-community/gemma-3-1b-it-qat-4bit` |
| Llama 3 | ✅ | | GQA (paged) | ✅ | `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` |
| Mistral-7B | ✅ | | GQA (paged) | ✅ | `mlx-community/Mistral-7B-Instruct-v0.3-4bit` |
| Mistral-Small-24B | 🔵 | | GQA (paged) | ✅ | `mlx-community/Mistral-Small-24B-Instruct-2501-4bit` |
| StableLM 2 | ✅ | | MHA + partial RoPE (paged) | ✅ | `mlx-community/stablelm-2-zephyr-1_6b-4bit` |
| Phi 1.5 / Phi 2 | ✅ | | MHA + partial RoPE (paged) | ✅ | `mlx-community/phi-2-hf-4bit-mlx` |
| GPT-OSS | 🔵 | | Sink attention (paged) | ✅ | `openai/gpt-oss-20b` |
| Flint | 🔵 | | GQA + per-layer sliding window + learned sinks, no RoPE on full-attention layers (paged) | ✅ | `RecursiveSI/flint-int4` |
| Ling-3.0 Tiny | 🔵 | | Hybrid MLA + KDA (paged latent + recurrent state) | 🔵 | `inclusionAI/Ling-3.0-tiny` (BF16 or converted MXFP8) |
| GLM-4.5 | Not verified | | GQA (paged) | Not verified | — |
| MiniCPM3-4B | ✅ | | MLA (paged latent cache) | ✅ | `mlx-community/MiniCPM3-4B-4bit` |
| MiniCPM4 | ✅ | | GQA (paged) | ✅ | `openbmb/MiniCPM4-0.5B-mlx` (needs `--trust-remote-code`) |
| GLM-4.7-Flash | 🔵 | | MLA (paged latent cache) | ✅ | `mlx-community/GLM-4.7-Flash-4bit` |
| DeepSeek-R1-Distill-Qwen | ✅ | | GQA (paged) | ✅ | `mlx-community/DeepSeek-R1-Distill-Qwen-7B-3bit` |
| Phi-4-mini | ✅ | | GQA packed qkv (paged) | ✅ | `microsoft/Phi-4-mini-instruct` |
| Phi-3.5-mini | ✅ | | MHA packed qkv (paged) | ✅ | `mlx-community/Phi-3.5-mini-instruct-4bit` |
| Qwen2.5 | ✅ | 🔵 | GQA (paged) | ✅ | `mlx-community/Qwen2.5-7B-Instruct-4bit` |
| Qwen2-7B | ✅ | | GQA (paged) | ✅ | `mlx-community/Qwen2-7B-Instruct-4bit` |
| Yi-1.5-9B | ✅ | | GQA (paged, LlamaForCausalLM) | ✅ | `mlx-community/Yi-1.5-9B-Chat-4bit` |
| SmolLM3-3B | ✅ | 🔵 | GQA (paged) | ✅ | `mlx-community/SmolLM3-3B-4bit` |
| Granite 3.3 | 🔵 | | GQA (paged) | ✅ | `mlx-community/granite-3.3-8b-instruct-4bit` |
| Granite 3.1 MoE | 🔵 | 🔵 | GQA (paged) | 🔵 | `ibm-granite/granite-3.1-1b-a400m-instruct` |
| EXAONE 4.0 | 🔵 | | GQA (paged) | ✅ | `mlx-community/exaone-4.0-1.2b-4bit` |
| Laguna | ✅  | | GQA (paged) | ✅ | `poolside/Laguna-XS-2.1-NVFP4-mlx` |
| Hunyuan (dense) | ✅ | 🔵 | GQA + QK norm (paged) | ✅ | `tencent/Hunyuan-1.8B-Instruct` |
| MiniMax M2 | 🟡 | | GQA + full-projection QK norm (paged) | Not verified | — |
| OLMo 2 | ✅ | 🔵 | MHA + full-projection QK norm (paged) | ✅ | `allenai/OLMo-2-0425-1B-Instruct` |
| OLMoE | ✅ | | MHA + full-projection QK norm (paged) | ✅ | `mlx-community/OLMoE-1B-7B-0125-Instruct-4bit` |
| OLMo 3 | 🔵 | | MHA + per-layer sliding window (paged) | ✅ | `mlx-community/Olmo-3-7B-Instruct-4bit` |
| Muse Glimmer | 🔵 | | GQA + per-layer sliding window, gated attention with QK norm (paged) | ✅ | `meta-models/Muse-Glimmer-1.5-30B` |
| Muse Spark | 🟡 | | GQA + per-layer sliding window, fused QKV and gate projection, gated attention with QK norm (paged) | Not verified | — |
| Nanbeige 4.2 | 🔵 | | GQA, weight-tied looped decoder (paged) | ✅ | `mlx-community/Nanbeige4.2-3B-OptiQ-4bit` |
| ERNIE 4.5 (dense) | ✅ | 🔵 | GQA (paged) | ✅ | `baidu/ERNIE-4.5-0.3B-PT` |

**Hunyuan on MPS:** use `--generation-config vllm` to override the checkpoint’s unsupported `repetition_penalty=1.05` default.

LFM3 support covers text generation with BF16 and MLX-quantized checkpoints.
LFM3-VL image input and LFM3-Audio audio input are listed under multimodal models.
Omni and d1 variants require separate integrations.

Inkling 2 Mini supports text generation from the official mixed NVFP4/MXFP8
checkpoint through MLX-VLM. Each loop visit has separate KV and convolution
history, including for chunked prefill and prefix reuse. Metal GQA decode, NAX
prefill, and tiled prefill read KV pages directly and apply the learned distance
bias and query-dependent sink. MLX-VLM loads the model and weights. Cache block
sizes 8, 16, and 32 with FP16 or BF16 KV caches are supported. Images,
speculative decoding (including DSpark), LoRA, pipeline parallelism, KV
transfer, and TurboQuant are unsupported.

Qwen4-35B-A3B supports text generation from MLX-VLM-layout checkpoints such as
`mlx-community/Qwen4-35B-A3B-oQ4e-mtp` and MLX-LM-layout checkpoints such as
`mlx-community/Qwen4-35B-A3B-4bit`. Chat requests need `--tokenizer-mode hf`. The
oQ4e checkpoint ships no chat template, so it also needs `--chat-template`, such
as `tokenizer-compat/chat_template.jinja` from `Qwen/Qwen4-35B-A3B`. Images,
speculative decoding (including MTP) and KV offloading are unsupported, prefix
caching is turned off, and TurboQuant needs `--max-model-len 2051` or less.

LFM3-Audio accepts waveform input through the offline API and audio chat
requests, resampled to 16 kHz mono. Clips must be nonempty and at most
30 seconds (375 audio tokens). Only text output is supported; precomputed
audio embeddings and transcription/translation REST endpoints are unsupported.

sliding-window attention (SWA) is not fully optimized.

## Diffusion Language Models

Block-diffusion LMs generate a whole canvas of tokens per block through
iterative denoising. DiffusionGemma also supports sample logprobs and
[structured decisions](structured_decisions.md) for yes/no, choice, and score questions.

| Model | MLX | PyTorch MPS | Runner | Scope | Example checkpoint |
| --- | --- | --- | --- | --- | --- |
| DiffusionGemma | 🔵 | | mlx-vlm model, paged block diffusion | text input only, synchronous scheduling, no prompt logprobs or LoRA | `mlx-community/diffusiongemma-26B-A4B-it-4bit` |

```bash
vllm serve mlx-community/diffusiongemma-26B-A4B-it-4bit \
  --diffusion-config '{"canvas_length": 32}'
```

The canvas sampler follows the checkpoint's `generation_config.json`
(temperature schedule, entropy-bound acceptance, convergence thresholds);
top-k and top-p are unsupported, and penalties are ignored with a warning.
Async scheduling is turned off automatically, since each step's canvas must
reach the scheduler before the next one is scheduled.

## Image Generation

Diffusion image models run through vLLM-Omni on the PyTorch MPS backend
(`VLLM_METAL_BACKEND=mps`). See [Omni](omni.md) for setup, serving commands,
and the other Omni models.

| Model | PyTorch MPS | Scope | Example checkpoint |
| --- | --- | --- | --- |
| MOSS-Image | 🔵 | text-to-image, BF16, one request at a time; rank-local layer offload needs a MOSS-Image checkpoint adapter in vLLM-Omni ([#1578](https://github.com/vllm-project/vllm-metal/issues/1578)) | `OpenMOSS-Team/MOSS-Image-Base` |
