# SPDX-License-Identifier: Apache-2.0
"""Optional real HTTP regressions using local Omni checkpoints."""

import asyncio
import base64
import importlib.util
import io
import json
import os
import socket
import subprocess
import sys
import time
import wave
from pathlib import Path

import httpx
import pytest
import torch

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not torch.backends.mps.is_available()
        or importlib.util.find_spec("vllm_omni") is None,
        reason="Requires MPS and the Omni extra",
    ),
]


@pytest.fixture(scope="module")
def speech_server(tmp_path_factory, request):
    model_env, profile, extra_args = request.param
    model = os.environ.get(model_env)
    if not model:
        pytest.skip(f"Set {model_env} to a local checkpoint directory")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    directory = tmp_path_factory.mktemp("mps-omni")
    log = directory / "server.log"
    env = dict(
        os.environ,
        VLLM_METAL_BACKEND="mps",
        PYTORCH_ENABLE_MPS_FALLBACK="0",
        VLLM_NO_USAGE_STATS="1",
        HF_HUB_OFFLINE="1",
    )
    cmd = [
        sys.executable,
        "-m",
        "vllm_omni.entrypoints.cli.main",
        "serve",
        model,
        "--omni",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *extra_args,
    ]
    if profile is not None:
        cmd.extend(
            [
                "--deploy-config",
                str(
                    Path(__file__).resolve().parents[2]
                    / "vllm_metal/pytorch_backend/deploy"
                    / profile
                ),
            ]
        )
    with log.open("w") as output:
        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            url = f"http://127.0.0.1:{port}"
            with httpx.Client(timeout=2, trust_env=False) as client:
                for _ in range(180):
                    assert process.poll() is None, log.read_text()
                    try:
                        if client.get(f"{url}/health").status_code == 200:
                            break
                    except (httpx.ConnectError, httpx.TimeoutException):
                        pass
                    time.sleep(1)
                else:
                    pytest.fail(f"Omni server did not become ready:\n{log.read_text()}")
            yield url
        finally:
            process.terminate()
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def speech_request(index):
    return {
        "input": [
            "Hello, have a wonderful day.",
            "Please remember to bring your ticket. The library closes at six.",
        ][index % 2],
        "task_type": "CustomVoice",
        "voice": "Ryan",
        "language": "English",
        "max_new_tokens": 128,
        "response_format": "pcm",
        "stream": True,
    }


@pytest.mark.parametrize(
    "speech_server",
    [("QWEN3_TTS_TEST_MODEL", "qwen3_tts_mps.yaml", ())],
    indirect=True,
    ids=["qwen3_tts"],
)
@pytest.mark.parametrize("concurrency,temperature", [(1, 0), (4, 0), (8, 0), (1, 0.9)])
async def test_speech_streams_complete_for_concurrent_requests(
    speech_server, concurrency, temperature
):
    async with httpx.AsyncClient(timeout=90, trust_env=False) as client:

        async def generate(index):
            events, audio = [], bytearray()
            request = speech_request(index)
            request["extra_params"] = {"temperature": temperature}
            async with client.stream(
                "POST", f"{speech_server}/v1/audio/speech", json=request
            ) as response:
                assert response.status_code == 200
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    event = json.loads(line[6:])
                    assert event["type"] != "speech.audio.error", event
                    events.append(event["type"])
                    if event["type"] == "speech.audio.delta":
                        audio.extend(base64.b64decode(event["audio"]))
                    elif event["type"] == "speech.audio.done":
                        assert event["usage"]["output_tokens"] < 128
            assert audio
            assert events.count("speech.audio.delta") > 1
            assert events[-1] == "speech.audio.done"

        await asyncio.gather(*(generate(index) for index in range(concurrency)))


_LFM3_OMNI_SERVER = (
    "LFM3_OMNI_TEST_MODEL",
    None,
    ("--trust-remote-code", "--async-chunk"),
)


@pytest.mark.parametrize(
    "speech_server", [_LFM3_OMNI_SERVER], indirect=True, ids=["lfm3_omni"]
)
@pytest.mark.parametrize(
    "concurrency,audio_temperature", [(1, 0.0), (4, 0.0), (8, 0.0), (1, 0.4)]
)
async def test_lfm3_omni_speech_streams_complete(
    speech_server, concurrency, audio_temperature
):
    sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "Hello from Apple Silicon running PyTorch Metal.",
    ]
    async with httpx.AsyncClient(timeout=240, trust_env=False) as client:

        async def generate(index):
            chunks, audio = 0, bytearray()
            request = {
                "input": sentences[index % len(sentences)],
                "seed": 42 + index,
                "max_new_tokens": 96,
                "extra_params": {"audio_temperature": audio_temperature},
                "response_format": "pcm",
                "stream": True,
                "stream_format": "audio",
            }
            async with client.stream(
                "POST", f"{speech_server}/v1/audio/speech", json=request
            ) as response:
                assert response.status_code == 200
                async for chunk in response.aiter_bytes():
                    if chunk:
                        chunks += 1
                        audio.extend(chunk)
            assert chunks > 1
            assert len(audio) >= 1920 * 2  # At least one 24 kHz LiquidCodec frame.
            assert any(audio)

        await asyncio.gather(*(generate(index) for index in range(concurrency)))


@pytest.mark.parametrize(
    "speech_server", [_LFM3_OMNI_SERVER], indirect=True, ids=["lfm3_omni"]
)
def test_lfm3_omni_speech_wav_and_multimodal_chat(speech_server):
    from PIL import Image, ImageDraw

    model = os.environ["LFM3_OMNI_TEST_MODEL"]
    with httpx.Client(timeout=240, trust_env=False) as client:
        speech = client.post(
            f"{speech_server}/v1/audio/speech",
            json={
                "input": "Hello from the Mac.",
                "response_format": "wav",
                "seed": 42,
                "max_new_tokens": 96,
                "extra_params": {"audio_temperature": 0.0},
            },
        )
        speech.raise_for_status()
        with wave.open(io.BytesIO(speech.content)) as wav:
            assert wav.getframerate() == 24000
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            samples = wav.readframes(wav.getnframes())
            assert len(samples) >= 1920 * 2
            assert any(samples)

        image = Image.new("RGB", (256, 256), "white")
        ImageDraw.Draw(image).ellipse((48, 48, 208, 208), fill="red")
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode()
        chat = client.post(
            f"{speech_server}/v1/chat/completions",
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_b64}"
                                },
                            },
                            {
                                "type": "text",
                                "text": "What shape and color are in this image? Answer briefly.",
                            },
                        ],
                    }
                ],
                "modalities": ["text"],
                "temperature": 0.0,
                "max_tokens": 32,
                "seed": 42,
            },
        )
        chat.raise_for_status()
        reply = chat.json()["choices"][0]["message"]["content"].lower()
        assert "red" in reply and "circle" in reply

        interleaved = client.post(
            f"{speech_server}/v1/chat/completions",
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Respond with interleaved text and audio.",
                    },
                    {"role": "user", "content": "What is two plus three?"},
                ],
                "modalities": ["text", "audio"],
                "temperature": 0.0,
                "max_tokens": 128,
                "seed": 42,
            },
        )
        interleaved.raise_for_status()
        message = interleaved.json()["choices"][0]["message"]
        assert "five" in message["content"].lower() or "5" in message["content"]
        wav_bytes = base64.b64decode(message["audio"]["data"])
        with wave.open(io.BytesIO(wav_bytes)) as wav:
            assert wav.getframerate() == 24000
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            samples = wav.readframes(wav.getnframes())
            assert len(samples) >= 1920 * 2
            assert any(samples)
