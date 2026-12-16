# SPDX-License-Identifier: Apache-2.0

import io
import json

import pytest
import torch
from safetensors.torch import load_file, save

from tools import make_minimax_h3_fixture as fixture

_INDEX = "model.safetensors.index.json"
_SOURCE_SHARD = "first.safetensors"


def _metadata(component, prefix):
    config = (
        {"num_layers": 2, "hidden_size": 3}
        if component == "transformer"
        else {"text_config": {"num_hidden_layers": 2, "layer_types": ["a", "b"]}}
    )
    tensors = {
        f"{prefix}.0.linear.weight": torch.empty((2, 3), dtype=torch.bfloat16),
        "shared.weight": torch.empty((4, 2), dtype=torch.float32),
    }
    index = {
        "weight_map": {
            **dict.fromkeys(tensors, _SOURCE_SHARD),
            f"{prefix}.1.linear.weight": "omitted.safetensors",
        },
    }
    data = save(tensors)
    header_end = 8 + int.from_bytes(data[:8], "little")
    files = {
        "config.json": json.dumps(config).encode(),
        _INDEX: json.dumps(index).encode(),
        _SOURCE_SHARD: data[:header_end],
    }
    return files, tensors


def test_generate_keeps_layout_and_rewrites_component_metadata(tmp_path, monkeypatch):
    source = tmp_path / "source"
    output = tmp_path / "fixture"
    components = {
        "transformer": "blocks",
        "text_encoder": "model.language_model.layers",
    }
    expected = {}
    for component, prefix in components.items():
        files, expected[component] = _metadata(component, prefix)
        folder = source / component
        folder.mkdir(parents=True)
        for name, data in files.items():
            (folder / name).write_bytes(data)

    monkeypatch.setattr(fixture, "_SHARD_BYTES", 32)
    sizes = fixture.generate(str(source), output, dit_layers=1, text_layers=1)
    for component, tensors in expected.items():
        folder = output / component
        index = json.loads((folder / _INDEX).read_bytes())
        weight_map = index["weight_map"]
        assert set(weight_map) == set(tensors)
        assert len(set(weight_map.values())) == 2
        assert sizes[component] == index["metadata"]["total_size"] == 44
        for key, original in tensors.items():
            actual = load_file(folder / weight_map[key])[key]
            assert (actual.shape, actual.dtype) == (original.shape, original.dtype)
            assert torch.isfinite(actual).all()

    dit = json.loads((output / "transformer" / "config.json").read_bytes())
    text = json.loads((output / "text_encoder" / "config.json").read_bytes())
    assert (dit["num_layers"], dit["hidden_size"]) == (1, 3)
    assert text["text_config"] == {"num_hidden_layers": 1, "layer_types": ["a"]}


@pytest.mark.parametrize("honor_range", [True, False])
def test_remote_generation_requires_exact_header_ranges(
    tmp_path, monkeypatch, honor_range
):
    files, _ = _metadata("transformer", "blocks")
    seen = []

    def open_request(request, *, timeout):
        name = request.full_url.rsplit("/", 1)[-1]
        data = files[name]
        requested_range = request.get_header("Range")
        if name != _SOURCE_SHARD:
            assert requested_range is None
            return io.BytesIO(data)
        seen.append(requested_range)
        start, end = map(int, requested_range.removeprefix("bytes=").split("-"))
        response = io.BytesIO(data[start : end + 1])
        response.status = 206 if honor_range else 200
        response.headers = {"Content-Range": f"bytes {start}-{end}/10000"}
        return response

    monkeypatch.setattr(fixture, "urlopen", open_request)
    output = tmp_path / "fixture"
    args = ("https://example.com/FL2VA", output)
    if honor_range:
        fixture.generate(*args, dit_layers=1, text_layers=0)
        assert seen == ["bytes=0-7", f"bytes=8-{len(files[_SOURCE_SHARD]) - 1}"]
        assert (output / "transformer" / _INDEX).is_file()
    else:
        with pytest.raises(ValueError, match="did not honor the Range request"):
            fixture.generate(*args, dit_layers=1, text_layers=0)
        assert seen == ["bytes=0-7"]
        assert not output.exists()
