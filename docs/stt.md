# Speech-to-Text (STT)

Whisper, Qwen3-ASR, and Voxtral use PyTorch MPS for speech-to-text on Apple Silicon.
Set `VLLM_METAL_BACKEND=mps` when starting the server. MLX remains the default.

## Quick Start

```bash
# Start server with a Whisper model
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 \
  vllm serve openai/whisper-small --port 8000

# Transcribe audio
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F "file=@recording.wav"
```

Some audio formats require FFmpeg (`brew install ffmpeg`).

## Supported Models

### Whisper

Unquantized HuggingFace FP16/BF16 Whisper checkpoints:

| Model | Parameters | HuggingFace ID |
|-------|-----------|----------------|
| Whisper Tiny | 39M | `openai/whisper-tiny` |
| Whisper Base | 74M | `openai/whisper-base` |
| Whisper Small | 244M | `openai/whisper-small` |
| Whisper Medium | 769M | `openai/whisper-medium` |
| Whisper Large V3 | 1.5B | `openai/whisper-large-v3` |
| Whisper Large V3 Turbo | 809M | `openai/whisper-large-v3-turbo` |

Quantized / MLX-format Whisper checkpoints (e.g. `mlx-community`) are not supported; use standard HuggingFace checkpoints instead.

### Qwen3-ASR

| Model | Parameters | HuggingFace ID |
|-------|-----------|----------------|
| Qwen3-ASR-0.6B | 0.6B | `Qwen/Qwen3-ASR-0.6B` |

> Qwen3-ASR is transcription-only: translation (`/v1/audio/translations`) is not supported.
> The model auto-detects language; `language` and `prompt` parameters are ignored.

### Voxtral and Voxtral Realtime

| Model | Parameters | HuggingFace ID | Endpoints |
|-------|-----------|----------------|-----------|
| Voxtral Mini 3B | 3B | `mistralai/Voxtral-Mini-3B-2507` | `/v1/audio/transcriptions`, `/v1/chat/completions` |
| Voxtral Mini 4B Realtime | 4B | `mistralai/Voxtral-Mini-4B-Realtime-2602` | `WS /v1/realtime`, `/v1/audio/transcriptions` |

`Voxtral-Mini-4B-Realtime-2602` uses a 4x block-pooled causal Whisper encoder
(80 ms streaming frames, `block_size=8` selected automatically) and defaults to
`max_model_len=131072`. Cap `--max-model-len` and `--kv-cache-memory-bytes` so
the KV pool does not claim your whole unified memory budget:

```bash
# ~14 GiB total footprint (up to 4 concurrent sessions, 4K max context)
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 \
  vllm serve mistralai/Voxtral-Mini-4B-Realtime-2602 \
  --dtype bfloat16 --max-model-len 4096 --max-num-seqs 4 \
  --max-num-batched-tokens 1024 --kv-cache-memory-bytes 4294967296 \
  --port 8000
```

LoRA, sleep mode, MoE expert offloading, TurboQuant, KV offloading, and pipeline
or data parallelism are refused at startup. Whisper also rejects speculative decoding.

## API Endpoints

### `POST /v1/audio/transcriptions`

Transcribe audio to text.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `file` | file | required | Audio file (wav, mp3, m4a, etc.) |
| `model` | string | `"whisper"` | Model identifier |
| `language` | string | `null` | ISO 639-1 language code (e.g. `en`, `zh`) |
| `prompt` | string | `null` | Guide transcription (e.g. proper nouns) |
| `response_format` | string | `"json"` | `json`, `text`, or `verbose_json` |
| `temperature` | float | `0.0` | Sampling temperature; `0` decodes greedily |
| `top_p` / `top_k` / `min_p` | float / int / float | disabled | Restrict the candidate tokens sampled at each step |
| `seed` | int | `null` | Makes a sampled transcription reproducible |
| `repetition_penalty` | float | `1.0` | Penalize tokens already in the prompt or the transcript |
| `frequency_penalty` / `presence_penalty` | float | `0.0` | Penalize tokens already in the transcript |

`max_completion_tokens` caps the transcript. Transcription requests do not
carry `logit_bias` or `min_tokens`.

### `POST /v1/audio/translations`

Translate audio to English. Same parameters as transcriptions (except `language`).

### `WS /v1/realtime`

Stream live 16 kHz mono PCM16 audio chunks over WebSocket and receive incremental
`transcription.delta` events followed by `transcription.done` (for example with
upstream vLLM's `examples/speech_to_text/realtime/openai_realtime_client.py`
against `mistralai/Voxtral-Mini-4B-Realtime-2602`). The endpoint decodes
greedily (`temperature=0.0`).

## Response Formats

**`json`** (default):
```json
{"text": "Hello, world."}
```

**`verbose_json`**:
```json
{
  "text": "Hello, world.",
  "language": "en",
  "duration": 2.5
}
```

**`text`**: Plain text output.
