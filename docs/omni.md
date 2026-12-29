# Omni on Apple Silicon

Use the optional vLLM-Omni integration for speech and image generation and
duplex audio/video conversations through the PyTorch-MPS backend.

## Setup

After the [development setup](CONTRIBUTING.md#development-setup), install:

```bash
VLLM_OMNI_TARGET_DEVICE=cpu uv pip install -e '.[omni]'
```

Run the commands below from the repository root on a single Mac. Models run
in FP16/BF16, or in per-tensor/per-channel FP8 (pre-quantized checkpoints, or
online `--quantization fp8` / `fp8_per_channel`).

## Qwen3-TTS

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 vllm-omni serve \
  Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --omni \
  --deploy-config vllm_metal/pytorch_backend/deploy/qwen3_tts_mps.yaml \
  --host 127.0.0.1 --port 8091
```

Save generated speech to a WAV file:

```bash
curl http://127.0.0.1:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, have a wonderful day.","voice":"Ryan","language":"English","response_format":"wav"}' \
  --output speech.wav
```

The default profile uses greedy decoding. For streaming and sampling options,
see the [Omni Speech API](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/speech_api/).

## Text-to-image

Generate images with SDXL:

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 vllm-omni serve \
  stabilityai/stable-diffusion-xl-base-1.0 --omni --dtype bfloat16 \
  --host 127.0.0.1 --port 8092
```

Save the generated image to a PNG file:

```bash
curl --fail --show-error http://127.0.0.1:8092/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "A cat is sitting inside a bowl.",
    "size": "1024x1024",
    "num_inference_steps": 20,
    "guidance_scale": 5.0,
    "seed": 42,
    "response_format": "file"
  }' --output image.png
```

For request options, see the
[Omni Image Generation API](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/image_generation_api/).

Serve MOSS-Image-Base the same way. Keep `--enforce-eager` and one request at
a time:

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 vllm-omni serve \
  OpenMOSS-Team/MOSS-Image-Base --omni --dtype bfloat16 --enforce-eager \
  --max-num-seqs 1 --host 127.0.0.1 --port 8092
```

Send the request above with `"num_inference_steps": 50`,
`"guidance_scale": 3.0` and `"flow_shift": 5.0`, the model's recommended
settings. Without offload a 1024x1024 image peaks at about 31 GiB, so use a
Mac with 64 GB of memory. For the other sampling options, see the
[MOSS-Image recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/MOSS-Image/MOSS-Image-Base.md).

### Models larger than memory

`--enable-layerwise-offload` keeps a pinned host copy of every layer. On
unified memory that copy uses the same RAM as the GPU, so it raises peak
memory instead of lowering it. To keep transformer weights on disk and read
one block at a time, select rank-local layerwise offload:

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 vllm-omni serve \
  <model> --omni --dtype bfloat16 \
  --diffusion-offload-config '{"mode": "layer", "components": ["dit"],
    "layer_options": {"dit": {"weight_transfer": "rank-local", "resident_layers": 1}}}'
```

The log shows `DLO host-weight plan active (rank-local, checkpoint_mmap)`
when the weights are memory-mapped from the safetensors files. Each denoising
step reads the transformer from disk again, so SSD bandwidth limits speed.
If a checkpoint name does not match a runtime parameter, vLLM-Omni logs the
unmatched tensors and loads the model normally; that model then needs a
checkpoint adapter in vLLM-Omni.

## MiniCPM-o 4.5

Run native duplex audio and video conversations with vLLM-Omni. The included
profile uses the original BF16 checkpoint, an 8K Thinker context, and a limit
of two active sessions. One- and two-session speech workloads were validated
on an M2 Max with 64 GB of unified memory. Playback can have gaps, especially
with two sessions; functional duplex support does not guarantee gapless
realtime conversation.

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 vllm-omni serve \
  openbmb/MiniCPM-o-4_5 --omni \
  --deploy-config vllm_metal/pytorch_backend/deploy/minicpmo_4_5_mps.yaml \
  --host 127.0.0.1 --port 8097
```

Leave the server running. In another terminal with the same environment,
send a short question from a mono, 16 kHz, PCM16 WAV file named `question.wav`.
Save the following as `client.py` beside it and run `python client.py`.
This one-turn check saves the first spoken response to `reply.wav` at 24 kHz:

```python
import asyncio
import wave
from pathlib import Path

from vllm_omni.clients.duplex import DuplexClient, read_pcm16_wav
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config


async def main():
    async with (
        asyncio.timeout(60),
        DuplexClient(
            "ws://127.0.0.1:8097/v1/realtime?duplex=1",
            model="openbmb/MiniCPM-o-4_5",
            config=create_duplex_session_config(),
        ) as client,
    ):
        await client.stream_pcm(read_pcm16_wav(Path("question.wav")), chunk_ms=200)
        await client.commit(create_response=False)
        async for response in client.responses():
            if response.decision == "listen":
                continue
            with wave.open("reply.wav", "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(24000)
                async for chunk in response.audio():
                    output.writeframes(chunk)
            await response.wait()
            print(response.transcript)
            break


asyncio.run(main())
```

The model's bundled voice is used unless the client supplies reference audio.
For continuous input, video, and playback acknowledgements, see
[Omni's DuplexClient guide](https://github.com/vllm-project/vllm-omni/blob/main/docs/serving/realtime_duplex_api.md#using-duplexclient).

## MiniCPM-o 5.5 (experimental)

The [MPS profile](../vllm_metal/pytorch_backend/deploy/minicpmo_5_5_mps.yaml)
runs two duplex sessions with an 8K Thinker context on a 64 GB Mac.
Use a checkpoint with [packed W4A16 routed experts](pytorch-mps.md#try-the-backend).
The original BF16 weights alone exceed 64 GB.

This profile requires newer dependencies than the versions pinned here.
Use a vLLM build with [MiniCPMO5_5](https://github.com/vllm-project/vllm/pull/76852),
a vLLM-Omni build with the [5.5 speech pipeline](https://github.com/vllm-project/vllm-omni/pull/12930),
and an MPS-compatible `minicpmo-utils` speech decoder. The decoder runs
its flow model on MPS and its float64 vocoder on CPU.

Set `MODEL_PATH` to a local 5.5 directory with the duplex tokenizer, processor,
reference audio and causal vocoder from the [base model](https://huggingface.co/openbmb/MiniCPM-o-5_5).
The [AWQ snapshot](https://huggingface.co/openbmb/MiniCPM-o-5_5-AWQ/tree/18f05f3c37521a3d2af5448de8817ee3884c5f68)
requires these assets, the base model's vision tensor names and a
`compressed-tensors` configuration targeting only the routed experts.

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 vllm-omni serve \
  "$MODEL_PATH" --omni --trust-remote-code --served-model-name minicpmo55 \
  --deploy-config vllm_metal/pytorch_backend/deploy/minicpmo_5_5_mps.yaml \
  --host 127.0.0.1 --port 8097
```

Use the [4.5 client](#minicpm-o-45) with `model="minicpmo55"`.
For video, pair each frame with a second of 16 kHz mono PCM16 audio.
The server streams mono 24 kHz speech. Playback can have gaps.

## LFM3-Omni

Serve turn-based speech and multimodal chat (text, image, and 16 kHz audio
inputs; text and 24 kHz speech outputs) with vLLM-Omni's built-in profile.
Add `--async-chunk` to stream audio frames as they are generated:

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 vllm-omni serve \
  LiquidAI/LFM3-Omni-2B --omni --trust-remote-code --async-chunk \
  --host 127.0.0.1 --port 8091
```

Save synthesized speech to a 24 kHz WAV file:

```bash
curl http://127.0.0.1:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"The quick brown fox jumps over the lazy dog.","response_format":"wav"}' \
  --output speech.wav
```

For interleaved text and speech replies over `/v1/chat/completions`, include
the system prompt `Respond with interleaved text and audio.` and pass
`"modalities": ["text", "audio"]`. For single-stage text-only serving, pass
`--deploy-config` pointing to vLLM-Omni's `lfm3_omni_text.yaml` and omit
`--async-chunk`. See the
[LFM3-Omni-2B recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/LiquidAI/LFM3-Omni-2B.md)
for sampling options and input formats.
