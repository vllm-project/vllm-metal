# Omni on Apple Silicon

Use the optional vLLM-Omni integration for speech, music and image generation and
duplex audio/video conversations through the PyTorch-MPS backend.

## Setup

After the [development setup](CONTRIBUTING.md#development-setup), install:

```bash
VLLM_OMNI_TARGET_DEVICE=cpu uv pip install -e '.[omni]'
```

Run the commands below from the repository root. Quantized models and
distributed serving are not supported.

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

## YuE2-3B text-to-music

Use the original BF16 [YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) and
FP32 [YuE2-Vae](https://huggingface.co/m-a-p/YuE2-Vae) checkpoints. Both
are licensed CC BY-NC 4.0. To run offline, replace the model ID with a local
directory containing the weights, `config.json` and `qwen.tiktoken`, and set
`YUE2_VAE` to the local VAE directory.

```bash
VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 vllm-omni serve \
  m-a-p/YuE2-3B --omni \
  --deploy-config vllm_metal/pytorch_backend/deploy/yue2_mps.yaml \
  --host 127.0.0.1 --port 8093
```

Send lyrics in `input` and the desired arrangement in `instructions`.
The example requests an eight-second preview at 25 audio frames per second.
Increase `max_new_tokens` for a longer song. The response includes
`X-Audio-Truncated: true` when generation reaches the frame budget.

```bash
curl --fail --show-error http://127.0.0.1:8093/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "[verse]\nWe follow the river under the moon",
    "instructions": "Acoustic folk, fingerpicked guitar, gentle vocals",
    "max_new_tokens": 200,
    "seed": 831001,
    "response_format": "wav"
  }' --output song.wav
```

The profile allows two active sequences and a 10,240-token context shared
by the prompt, optional ABC score and audio tokens for each song. Acoustic
synthesis runs synchronously on the same worker, so other requests wait
while each song is rendered. The endpoint returns a complete 48 kHz stereo
WAV. Long songs require additional memory for acoustic attention and decoding.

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
