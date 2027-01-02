# Text Pooling

The MLX backend has experimental text-only `embed`, `classify`, and
`token_classify` pooling support for compatible pooling models. Supported
requests return CPU tensors through vLLM's `pooler_output` contract and do not
sample generation tokens.

It also has experimental text-only `classify` support for original Qwen3
reranker checkpoints that vLLM converts with
`Qwen3ForSequenceClassification`, `classifier_from_token=["no", "yes"]`, and
`is_original_qwen3_reranker=True`. This path returns one scalar score tensor
per request through the same `pooler_output` contract.

Canonical unquantized `BAAI/bge-m3` is supported on the encoder pooling path
for dense `embed` output and sparse `token_classify` lexical weights.

## Scope

Current scope is intentionally narrow:

- text `embed` requests with `runner="pooling"` and embedding-capable
  pooler configs (`pooler_config.task` unset or `pooler_config.task="embed"`)
- original Qwen3 reranker `classify` requests with
  `Qwen3ForSequenceClassification`, `classifier_from_token=["no", "yes"]`,
  and `is_original_qwen3_reranker=True`
- decoder-style text models that expose token hidden states through the MLX
  transformer body
- decoder sequence embeddings from the final prompt-token hidden state with
  LAST pooling and L2 normalization on the paged MLX path
- Qwen3 reranker cross-encoder scores from the final prompt-token hidden state,
  using `lm_head` for untied checkpoints or `embed_tokens.as_linear` when word
  embeddings are tied
- BGE-M3 dense embeddings from the CLS hidden state, L2-normalized
- unquantized XLM-R/RoBERTa encoder embeddings with CLS, LAST, or MEAN
  pooling and L2 normalization, including `intfloat/multilingual-e5-base`
- unquantized EmbeddingGemma 2 text, image, audio, and video embeddings with
  MEAN pooling and L2 normalization
- BGE-M3 sparse lexical weights through `/pooling` with
  `pooler_config.task="token_classify"`
- decoder STEP `token_classify` for `--convert classify` checkpoints with
  `classifier_from_token` and `method="no_post_processing"`: one row of
  classifier-token logits per prompt token equal to `step_tag_id`, read from
  the LM-head rows of those tokens

## Unsupported

The Metal runner rejects these cases with diagnostic errors:

- generic classification heads, generic reranking models, and late interaction
- decoder sequence pooling strategies other than LAST (`MEAN`, `CLS`)
- token-level pooling outside BGE-M3 and decoder STEP `token_classify`
- STEP pooling with `--enable-chunked-prefill`, or with
  `--enable-prefix-caching` on a hybrid model, because both split long
  prompts across steps
- chunked long-input embedding aggregation (`enable_chunked_processing`)
- multimodal embeddings and scheduled encoder inputs outside EmbeddingGemma 2
- prompt embeddings
- unsafe dimension requests
- MLX Community BGE-M3 checkpoints that do not ship the sparse sidecar required
  by `token_classify`

Direct model-provided embedding tensors are intentionally out of scope for this
MVP. Add that path only after a real model requires it and the output contract
is validated end to end.

## Usage

Encoder pooling models such as BGE-M3 do not use decoder KV cache or paged attention.

### Offline Embeddings

```python
from vllm import LLM

llm = LLM(
    model="mlx-community/Qwen3-Embedding-0.6B-8bit",
    runner="pooling",
    max_model_len=512,
)
outputs = llm.embed(["hello metal", "semantic search"])
print(len(outputs), len(outputs[0].outputs.embedding))
```

### Embedding Server

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 \
vllm serve mlx-community/Qwen3-Embedding-0.6B-8bit \
  --runner pooling \
  --max-model-len 512
```

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"mlx-community/Qwen3-Embedding-0.6B-8bit","input":["hello metal","semantic search"]}'
```

### Reduced Embedding Dimensions

Dense `embed` requests support `dimensions` for Matryoshka-trained models.
vLLM validates the model's Matryoshka metadata and allowed dimensions before
scheduling. Metal truncates the pooled hidden state before L2 normalization.
Without a configured default or request override, embeddings keep their full size.

[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
supports dimensions from 32 to 1024. The MLX conversion used above omits the
Matryoshka metadata. Setting `is_matryoshka=true` alone lets vLLM accept any
dimension from 1 to 1024, including values below Qwen's published minimum.
Add an explicit allowlist to the server command, for example:

```bash
--hf-overrides '{"is_matryoshka":true,"matryoshka_dimensions":[32,64,128,256,512,1024]}'
```

This example permits only the listed dimensions. Add other values within
Qwen's published 32–1024 range to `matryoshka_dimensions` as needed.
Then request a shorter vector:

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"mlx-community/Qwen3-Embedding-0.6B-8bit","input":["hello metal","semantic search"],"dimensions":256}'
```

For offline requests, pass `PoolingParams(dimensions=256)` to `LLM.embed`.
`--pooler-config '{"dimensions":256}'` sets a server default; an explicit
request dimension overrides it. Use the checkpoint's published Matryoshka
capabilities when supplying this metadata.

### Offline Qwen3 Reranking

Original Qwen3 reranker checkpoints need vLLM's sequence-classification
overrides. `LLM.score` can format the query/document pair for this checkpoint
without a separate local template file.

```python
from vllm import LLM

llm = LLM(
    model="mku64/Qwen3-Reranker-0.6B-mlx-8Bit",
    revision="ba80418a47fa1c4368a6c2287b0e449904063576",
    runner="pooling",
    max_model_len=512,
    hf_overrides={
        "architectures": ["Qwen3ForSequenceClassification"],
        "classifier_from_token": ["no", "yes"],
        "is_original_qwen3_reranker": True,
    },
)
outputs = llm.score(
    ["What is the capital of China?"],
    ["The capital of China is Beijing."],
)
print(outputs[0].outputs.score)
```

### Qwen3 Reranking Server

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 \
vllm serve mku64/Qwen3-Reranker-0.6B-mlx-8Bit \
  --revision ba80418a47fa1c4368a6c2287b0e449904063576 \
  --runner pooling \
  --max-model-len 512 \
  --hf-overrides '{
    "architectures": ["Qwen3ForSequenceClassification"],
    "classifier_from_token": ["no", "yes"],
    "is_original_qwen3_reranker": true
  }'
```

```bash
curl http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"text_1":["What is the capital of China?"],"text_2":["The capital of China is Beijing."]}'
```

### Multilingual E5 Embeddings

[`intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base)
uses the XLM-R encoder with MEAN pooling and returns 768-dimensional,
L2-normalized embeddings. vLLM reads the pooling strategy from the checkpoint's
Sentence Transformers configuration.

```bash
vllm serve intfloat/multilingual-e5-base \
  --runner pooling \
  --max-model-len 512
```

For retrieval, prefix queries with `query: ` and documents with `passage: `,
including non-English inputs, as specified in the model card.

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"intfloat/multilingual-e5-base","input":["query: what is semantic search?","passage: Semantic search retrieves documents by meaning."]}'
```

### EmbeddingGemma 2 Embeddings

[`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2)
returns 768-dimensional, L2-normalized embeddings for text, images, audio,
video, and combinations of these. The encoder uses
bidirectional attention, including the model's sliding-window layers, and
applies its learned embedding projection before MEAN pooling.

For text-only serving, omit the vision and audio towers:

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 \
vllm serve google/embeddinggemma-2 \
  --runner pooling \
  --language-model-only \
  --max-model-len 1024
```

For retrieval, use the model's query and document prefixes:

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"google/embeddinggemma-2","input":["task: search result | query: what is semantic search?","title: none | text: Semantic search retrieves documents by meaning."]}'
```

For multimodal inputs, omit `--language-model-only`. For example, using the
offline API:

```python
import numpy as np
from PIL import Image
from vllm import LLM

llm = LLM(
    model="google/embeddinggemma-2",
    runner="pooling",
    max_model_len=2048,
    limit_mm_per_prompt={
        "image": 1,
        "audio": 1,
        "video": 1,
    },
)
image = Image.open("image.jpg").convert("RGB")
audio = np.zeros(16000, dtype=np.float32)  # Mono waveform at 16 kHz.
frames = np.zeros((2, 64, 64, 3), dtype=np.uint8)  # RGB video frames.
metadata = {
    "fps": 1.0,
    "duration": 2.0,
    "total_num_frames": 2,
    "frames_indices": [0, 1],
    "video_backend": "opencv",
    "do_sample_frames": False,
}
outputs = llm.embed(
    [
        {"prompt": "<|image|>", "multi_modal_data": {"image": image}},
        {"prompt": "<|audio|>", "multi_modal_data": {"audio": (audio, 16000)}},
        {"prompt": "<|video|>", "multi_modal_data": {"video": (frames, metadata)}},
    ]
)
print([len(output.outputs.embedding) for output in outputs])  # [768, 768, 768]
```

Supply one placeholder per media item; text and modalities can be combined in
one prompt. Choose `max_model_len` and modality limits to fit the expanded
media tokens. Quantized checkpoints and precomputed media embeddings are not
supported.

For the HTTP API, start without `--language-model-only`:

```bash
vllm serve google/embeddinggemma-2 --runner pooling --max-model-len 2048 \
  --limit-mm-per-prompt '{"image":1,"audio":1,"video":1}'
```

Send media as chat content to `/v1/embeddings`. Set `add_special_tokens` to
`true`, because the chat template does not add the BOS and EOS tokens that the
model expects. For example:

```bash
IMAGE_BASE64=$(base64 < image.png | tr -d '\n')
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"google/embeddinggemma-2\",\"add_special_tokens\":true,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$IMAGE_BASE64\"}}]}]}"
```

For audio, use a content item with `type: "input_audio"` and
`input_audio: {"data": "<base64 WAV>", "format": "wav"}`. For video, use
`type: "video_url"` and `video_url: {"url": "data:video/mp4;base64,<base64 MP4>"}`.

### BGE-M3 Dense Embeddings

```bash
vllm serve BAAI/bge-m3 \
  --runner pooling \
  --max-model-len 8192
```

```bash
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"BAAI/bge-m3","input":["what is sparse retrieval?","lexical matching example"]}'
```

### BGE-M3 Sparse Lexical Weights

Start the server with the `token_classify` pooling task and the BGE-M3
architecture override expected by vLLM's pooling contract.

```bash
vllm serve BAAI/bge-m3 \
  --runner pooling \
  --max-model-len 8192 \
  --pooler-config '{"task":"token_classify"}' \
  --hf-overrides '{"architectures":["BgeM3EmbeddingModel"]}'
```

```bash
curl http://localhost:8000/pooling \
  -H "Content-Type: application/json" \
  -d '{"model":"BAAI/bge-m3","input":["what is sparse retrieval?"]}'
```

## Validation

Do not add a model row to [Supported Models](supported_models.md) until a real
`LLM.embed`, `/v1/embeddings`, `LLM.score`, `/score`, or `/pooling` smoke
passes on Apple Silicon with the model name, revision, command, and output
shape recorded.

EmbeddingGemma 2 was verified on Apple Silicon with the command above,
checkpoint revision `914f7f89142e33e77833254d9c9b90c3cef7303b`, and BF16
weights. `/v1/embeddings` returned shape `[4, 768]` for English and Chinese
queries and documents, including a prompt longer than the 512-token sliding
window. String inputs matched requests using the same token IDs. The vectors
also matched direct mlx-vlm 0.7.10 within `1e-6`; HF Transformers comparisons
used the same weights and token IDs with cosine similarity above `0.9998`.
