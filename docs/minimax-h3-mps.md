# MiniMax-H3 Turbo on a 32 GiB Mac

This staged MiniMax-H3 FL2VA run generated a 288 x 192, 22-frame video with
stereo audio on a 32 GiB Apple Silicon Mac. It reused saved conditioning from
an INT4 text encoder and ran the BF16 DiT, video decoder, and audio decoder in
separate processes. The DiT streamed all 50 blocks from checkpoint mmap with
the LightX2V four-step Turbo adapter active.

| Process | Elapsed | Peak physical footprint |
| --- | ---: | ---: |
| DiT load, LoRA setup, and denoising | 4,761.08 s | 8.91 GiB |
| Video VAE and H.264 encoding | 141.45 s | 5.76 GiB |
| Audio VAE and MP4 mux | 20.39 s | 2.46 GiB |

The three process times total 4,922.92 s (1 h 22 min 03 s). DiT loading and
offload setup took 264.389 s. Four denoising steps, including writing
per-step latents in the measured run, took 4,444.144 s. The footprint is
macOS `/usr/bin/time -l` peak memory footprint for each process, converted
to GiB. Text encoding and simultaneous service residency are outside this
measurement. The final MP4 passed full FFmpeg decoding and contained
22 frames at 24 fps plus 32 kHz stereo audio.

This is the staged validation for [RFC #1578](https://github.com/vllm-project/vllm-metal/issues/1578).
Use [Omni on Apple Silicon](omni.md) for the general serving setup.

<details markdown="1">
<summary>Snapshot, inputs, and replay commands</summary>

## Runtime and checkpoints

Use a native arm64 Python 3.12 environment with the dependencies from the
[Omni setup](omni.md#setup), plus FFmpeg. The run used vLLM
`0.35.0+cpu`, PyTorch `2.16.0.dev20261130`, Metal
`38d4f91c80d72c998ec1a0b93c1db81f2e1a6b84`, and Omni
`2a12bbe29e7c6f5145b722b50e72a8fe8795e5b2`. The run applied local
versions of explicit mmap and MPS RoPE transfer, plus the MPS indexed
modulation dispatch. The two published patches are tracked in
[Omni #12453](https://github.com/vllm-project/vllm-omni/pull/12453) and
[Omni #12426](https://github.com/vllm-project/vllm-omni/pull/12426).

Use a disposable vLLM-Omni checkout for the runtime adjustments below.
The source paths select the runtime changes from each patch.

```bash
git switch --detach 2a12bbe29e7c6f5145b722b50e72a8fe8795e5b2
curl -fsSL https://github.com/lailoo/vllm-omni/commit/561c1e8c1abe99e7a32acc8de352a917ac1642bb.patch |
  git apply --include='vllm_omni/diffusion/offloader/config.py' \
    --include='vllm_omni/diffusion/model_loader/diffusers_loader.py'
curl -fsSL https://github.com/vllm-project/vllm-omni/commit/be5414b28456227592f1f1c2718ca122d14a4468.patch |
  git apply --include='vllm_omni/diffusion/models/minimax_h3/denoise_loop.py'
perl -pi -e 's/if (x|residual)\.is_cpu:/if $1.device.type in {"cpu", "mps"}:/' \
  vllm_omni/diffusion/layers/indexed_modulation.py
git diff --check
VLLM_OMNI_TARGET_DEVICE=cpu uv pip install --no-deps -e .
```

Use the [MiniMax-H3 FL2VA snapshot](https://www.modelscope.cn/models/MiniMax/MiniMax-H3)
at revision `824573e7e59eb2f7c69efe82081c5092a19400b0` and the
[LightX2V adapter](https://www.modelscope.cn/models/LightX2V/Minimax-h3-Turbo)
at revision `5e2b0335e6b17639e03990d90bfdf55ce0418212`. Keep the
checkpoint SSD mounted throughout denoising. Set these paths in the
activated environment:

```bash
export H3_MODEL=/path/to/MiniMax-H3
export H3_ADAPTER=/path/to/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors
export H3_CONDITIONING=/path/to/text-conditioning-int4.safetensors
export H3_OUTPUT="$PWD/h3-turbo-output"
export VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$H3_OUTPUT"
```

`modelscope` can fetch the pinned files to these paths when needed:

```bash
modelscope download MiniMax/MiniMax-H3 \
  --revision 824573e7e59eb2f7c69efe82081c5092a19400b0 \
  --local-dir "$H3_MODEL" --include 'FL2VA/*'
modelscope download LightX2V/Minimax-h3-Turbo \
  --revision 5e2b0335e6b17639e03990d90bfdf55ce0418212 \
  --local-dir "$(dirname "$H3_ADAPTER")" --include "$(basename "$H3_ADAPTER")"
```

`H3_MODEL` contains the `FL2VA` directory. `H3_CONDITIONING` is a
safetensors file from the FL2VA text encoder with rank-two `hidden_states`
and a `token_tags` vector of the same token length. The measured conditioning
was saved from the INT4 text stage for this prompt:

> A single red diamond-shaped paper kite flies above a sandy beach under a
> clear blue sky. Its red ribbon tail flutters as the camera follows the kite
> from left to right, with the ocean horizon low in the frame.

## Replay

Use this stage driver as `h3_stages.py`. It writes final audio and video
latents, then decodes them in two fresh processes. The VAE stages import
the modeling code shipped with the pinned checkpoint.

```python
import argparse
import importlib
import json
import os
import subprocess
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

DEVICE = torch.device("mps:0")
DTYPE = torch.bfloat16
WIDTH, HEIGHT, FRAMES, FPS = 288, 192, 22, 24


def denoise(root, output):
    from vllm.config import LoadConfig, set_current_vllm_config
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import (
        AttentionConfig,
        OmniDiffusionConfig,
        TransformerConfig,
    )
    from vllm_omni.diffusion.distributed.parallel_state import (
        destroy_distributed_env,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm_omni.diffusion.forward_context import set_forward_context
    from vllm_omni.diffusion.model_loader.diffusers_loader import (
        DiffusersPipelineLoader,
    )
    from vllm_omni.diffusion.models.minimax_h3.time_request import (
        MINIMAX_H3_SHAPE_PLANNER,
    )
    from vllm_omni.diffusion.offloader import enable_offload_backend
    from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    from vllm_omni.lora.manager import LoRAManager
    from vllm_omni.lora.request import LoRARequest
    from vllm_omni.model_executor.models.minimax_h3.conditioning import (
        MiniMaxH3EncoderConditioning,
    )

    architecture = json.loads((root / "FL2VA/transformer/config.json").read_text())
    config = OmniDiffusionConfig(
        model=str(root),
        model_class_name="MiniMaxH3Pipeline",
        task_type="fl2va",
        tf_model_config=TransformerConfig.from_dict(architecture),
        model_loaded={"text_encoder": False, "vae_encoder": False, "vae_decoder": False},
        dtype=DTYPE,
        enforce_eager=True,
        diffusion_attention_config=AttentionConfig(default="TORCH_SDPA"),
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit"],
            "layer_options": {"dit": {"weight_transfer": "rank-local", "backing": "checkpoint_mmap"}},
            "pin_memory": False,
        },
    )
    runtime = create_diffusion_vllm_config(DEVICE, config)
    with (
        TemporaryDirectory(prefix="h3-gloo-") as rendezvous,
        set_current_vllm_config(runtime),
        set_current_diffusion_config(config),
        set_forward_context(vllm_config=runtime, omni_diffusion_config=config),
        ExitStack() as cleanup,
    ):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0, backend="gloo",
            distributed_init_method=(Path(rendezvous) / "init").as_uri(),
        )
        cleanup.callback(destroy_distributed_env)
        initialize_model_parallel(tensor_parallel_size=1)
        loader = DiffusersPipelineLoader(LoadConfig(), config)
        pipeline = loader.load_model(load_device="cpu", device=DEVICE)
        plan = loader.host_weight_plan
        if plan is None or plan.backing_kind != "checkpoint_mmap" or "transformer." not in plan.planned_source_prefixes:
            raise RuntimeError("The DiT was not planned for checkpoint mmap")
        pipeline, backend = enable_offload_backend(config, pipeline, device=DEVICE)
        if backend is None:
            raise RuntimeError("The MPS offload backend is unavailable")
        cleanup.callback(backend.shutdown)
        if not backend._using_rank_local_mmap:
            raise RuntimeError("The DiT did not enable rank-local checkpoint mmap")
        manager = LoRAManager(pipeline, DEVICE, DTYPE)
        cleanup.callback(manager.close)
        request = LoRARequest("h3-turbo", 1, str(Path(os.environ["H3_ADAPTER"]).resolve(strict=True)))
        manager.set_active_adapter(request)
        planner = MINIMAX_H3_SHAPE_PLANNER
        text = load_file(os.environ["H3_CONDITIONING"])
        conditioning = MiniMaxH3EncoderConditioning(
            hidden_states=text["hidden_states"], token_tags=text["token_tags"],
            task="t2va", height=HEIGHT, width=WIDTH, num_frames=FRAMES,
            latent_t=planner.video_latent_t(FRAMES), audio_t=planner.audio_latent_t(FRAMES / FPS),
        )
        sampling = OmniDiffusionSamplingParams(
            height=HEIGHT, width=WIDTH, num_frames=FRAMES, seed=1578,
            num_inference_steps=4, lora_request=request, quality="lossless",
            extra_args={"task": "t2va", "flow_shift": 6.0, "audio_flow_shift": 3.0},
        )
        context = pipeline._prepare_encoder_conditioning_inputs(conditioning, sampling)
        video, audio = pipeline.diffuse(**pipeline._denoise_kwargs(context), request_context=context)
        latents = {"video": video.cpu().contiguous(), "audio": audio.cpu().contiguous()}
        if any(not value.isfinite().all().item() for value in latents.values()):
            raise RuntimeError("The DiT returned non-finite latents")
        save_file(latents, output / "latents.safetensors")


def decode_video(root, output):
    from accelerate import init_empty_weights
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    path = root / "FL2VA/video_vae"
    config = json.loads((path / "config.json").read_text())
    wrapper = get_class_from_dynamic_module(config["auto_map"]["AutoModel"], str(path), local_files_only=True)
    module = importlib.import_module(wrapper.__module__)
    if config["vae_parallel_tiling"]:
        module._ensure_vae_parallel_state()
    source = path / config["source_path"]
    cls = module._SOURCE_CLASSES[config["source_class_name"]]
    options = (
        "clip_length", "token_drop", "encoder_tiling", "decoder_tiling", "parallel_tiling",
        "tile_size", "tile_overlap_min", "encoder_parallel", "decoder_parallel", "chunk_dim",
    )
    with init_empty_weights(include_buffers=False):
        vae, _ = cls.from_config(
            cls.load_config(str(source)), return_unused_kwargs=True,
            **{key: int(config[f"vae_{key}"]) for key in options},
        )
    del vae.encoder, vae.quant_conv
    state = {}
    with safe_open(source / config["source_safetensors_path"], framework="pt", device="cpu") as weights:
        for name, template in vae.state_dict().items():
            layer = vae.get_submodule(name.rpartition(".")[0])
            dtype = torch.float16 if isinstance(layer, torch.nn.Linear) else template.dtype
            state[name] = weights.get_tensor(name).to(device=DEVICE, dtype=dtype)
        vae.load_state_dict(state, strict=True, assign=True)
    del state
    vae.eval().to(DEVICE)
    with safe_open(output / "latents.safetensors", framework="pt", device="cpu") as inputs:
        latent = inputs.get_tensor("video").to(DEVICE)
    mean = latent.new_tensor(config["latents_mean"])[None, :, None, None, None]
    std = latent.new_tensor(config["latents_std"])[None, :, None, None, None]
    with torch.autocast("mps", dtype=torch.float16, cache_enabled=False):
        pixels = vae.decode_base(latent * std + mean, frame_num=FRAMES)
    pixels = vae.processor.revert_tensor(pixels)[..., :HEIGHT, :WIDTH]
    if pixels.shape != (1, 3, FRAMES, HEIGHT, WIDTH) or not pixels.isfinite().all().item():
        raise RuntimeError("The video decoder returned invalid pixels")
    frames = pixels[0].permute(1, 2, 3, 0).mul(255).round().to(torch.uint8).contiguous().cpu()
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
         "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0", "-an",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output / "video.mp4")],
        input=frames.numpy().tobytes(), check=True,
    )


def decode_audio(root, output):
    from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3AudioVAE

    eager = nullcontext() if hasattr(torch.jit, "script") else patch.object(torch.jit, "script", lambda fn: fn, create=True)
    with eager:
        vae = MiniMaxH3AudioVAE(str(root / "FL2VA/audio_vae"), device=DEVICE, decode_only=True, trust_remote_code=True)
    with safe_open(output / "latents.safetensors", framework="pt", device="cpu") as inputs:
        latent = inputs.get_tensor("audio").to(device=DEVICE, dtype=torch.float32)
    waveform = vae.decode_latent(latent)
    samples = round(FRAMES * vae.sample_rate / FPS)
    if waveform.ndim != 3 or waveform.shape[:2] != (1, 2) or waveform.shape[-1] < samples:
        raise RuntimeError("The audio decoder returned invalid stereo output")
    pcm = waveform[0, :, :samples].T.float().contiguous().cpu()
    if not pcm.isfinite().all().item():
        raise RuntimeError("The audio decoder returned non-finite samples")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(output / "video.mp4"),
         "-f", "f32le", "-ar", str(vae.sample_rate), "-ac", "2", "-i", "pipe:0",
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
         str(output / "h3-turbo.mp4")],
        input=pcm.numpy().tobytes(), check=True,
    )


if __name__ == "__main__":
    stages = {"denoise": denoise, "video": decode_video, "audio": decode_audio}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=stages)
    args = parser.parse_args()
    with torch.inference_mode():
        stages[args.stage](Path(os.environ["H3_MODEL"]).resolve(), Path(os.environ["H3_OUTPUT"]))
```

Run each stage as its own process and inspect the produced streams:

```bash
/usr/bin/time -l env PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.80 \
  PYTORCH_MPS_LOW_WATERMARK_RATIO=0.65 python -u h3_stages.py denoise
for stage in video audio; do
  /usr/bin/time -l env PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.72 \
    PYTORCH_MPS_LOW_WATERMARK_RATIO=0.55 python -u h3_stages.py "$stage"
done
ffprobe -v error -show_entries stream=codec_type,width,height,avg_frame_rate,nb_frames,sample_rate,channels \
  -of json "$H3_OUTPUT/h3-turbo.mp4"
ffmpeg -nostdin -v error -xerror -i "$H3_OUTPUT/h3-turbo.mp4" -map 0:v -map 0:a -f null -
```

The measured run logged `DLO host-weight plan active (rank-local, checkpoint_mmap)`
for `transformer.` with 535 bindings. The final video latent was
`[1, 24, 7, 12, 18]` and the audio latent was `[2, 32, 37]`.

</details>
