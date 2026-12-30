# SPDX-License-Identifier: Apache-2.0
"""Tests for MoE expert offloading."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models import olmoe
from mlx_lm.models.switch_layers import SwitchMLP

from vllm_metal.config import moe_expert_cache_bytes
from vllm_metal.moe_offload import (
    ByteRange,
    ExpertStore,
    OffloadedExpertStack,
    OffloadedSwitchLayer,
    offload_experts,
)
from vllm_metal.safetensors_offload import find_expert_stacks

NUM_EXPERTS = 8
TOP_K = 2


def _tiny_olmoe(seed: int) -> nn.Module:
    mx.random.seed(seed)
    args = olmoe.ModelArgs.from_dict(
        {
            "model_type": "olmoe",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "rms_norm_eps": 1e-5,
            "vocab_size": 128,
            "num_experts": NUM_EXPERTS,
            "num_experts_per_tok": TOP_K,
            "mlp_bias": True,
            "tie_word_embeddings": False,
        }
    )
    model = olmoe.Model(args)
    for layer in model.model.layers:
        projection = layer.mlp.switch_mlp.down_proj
        projection.bias = mx.broadcast_to(
            mx.arange(NUM_EXPERTS, dtype=mx.float32)[:, None], projection.bias.shape
        )
    nn.quantize(model, group_size=32, bits=4)
    mx.eval(model.parameters())
    return model


def _save_checkpoint(
    model: nn.Module,
    model_dir: Path,
    *,
    per_expert: bool,
    drop: str = "",
    custom_shards: bool = False,
) -> None:
    weights = {}
    for name, array in tree_flatten(model.parameters()):
        if drop and ".switch_mlp." in name and name.endswith(drop):
            continue
        if per_expert and ".switch_mlp." in name:
            block, rest = name.split(".switch_mlp.", 1)
            for expert in range(array.shape[0]):
                weights[f"{block}.experts.{expert}.{rest}"] = array[expert]
        else:
            weights[name] = array
    model_dir.mkdir()
    if not custom_shards:
        mx.save_safetensors(str(model_dir / "model.safetensors"), weights)
        return
    # Indexed shards that mlx-lm's ``model*.safetensors`` glob misses (#1420).
    shards: dict[str, dict[str, mx.array]] = {
        "layers.safetensors": {},
        "outside.safetensors": {},
    }
    for name, array in weights.items():
        shard = (
            "layers.safetensors" if ".switch_mlp." in name else "outside.safetensors"
        )
        shards[shard][name] = array
    for shard, shard_weights in shards.items():
        mx.save_safetensors(str(model_dir / shard), shard_weights)
    weight_map = {
        name: shard for shard, shard_weights in shards.items() for name in shard_weights
    }
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )


def _expert_bytes(model: nn.Module) -> int:
    switch = model.model.layers[0].mlp.switch_mlp
    return sum(
        array.nbytes // NUM_EXPERTS for _, array in tree_flatten(switch.parameters())
    )


@pytest.fixture(params=["stacked", "per_expert"])
def checkpoint(request, tmp_path) -> tuple[nn.Module, Path]:
    model = _tiny_olmoe(seed=1)
    model_dir = tmp_path / request.param
    _save_checkpoint(model, model_dir, per_expert=request.param == "per_expert")
    return model, model_dir


def _offloaded_twin(reference: nn.Module, model_dir: Path, cache_bytes: int):
    twin = _tiny_olmoe(seed=2)
    twin.load_weights(tree_flatten(reference.parameters()))
    return twin, _offload(twin, model_dir, cache_bytes)


def _offload(model: nn.Module, model_dir: Path, cache_bytes: int):
    store = offload_experts(model, find_expert_stacks(model, model_dir), cache_bytes)
    mx.eval(model.parameters())
    return store


@pytest.mark.parametrize("num_tokens", [1, 4, 32, 128])
def test_offloaded_forward_matches_resident_model(checkpoint, num_tokens) -> None:
    """Both SwitchGLU paths (sorted gather from 64 routed slots) stay bit-exact."""
    reference, model_dir = checkpoint
    # Room for two experts: every layer call evicts, so misses are exercised.
    cache_bytes = 2 * _expert_bytes(reference)
    twin, store = _offloaded_twin(reference, model_dir, cache_bytes)
    tokens = mx.random.randint(0, 128, (1, num_tokens))

    expected = reference(tokens)
    actual = twin(tokens)

    assert mx.array_equal(expected, actual)
    assert store.bytes <= cache_bytes
    assert store.misses > 0
    switch = twin.model.layers[0].mlp.switch_mlp
    assert isinstance(switch, OffloadedSwitchLayer)
    assert tree_flatten(switch.parameters()) == []


def test_indexed_custom_shard_names_are_read(tmp_path) -> None:
    """Shards named only by the index load without mlx-lm's compat view (#1420)."""
    reference = _tiny_olmoe(seed=1)
    model_dir = tmp_path / "custom_shards"
    _save_checkpoint(reference, model_dir, per_expert=False, custom_shards=True)
    twin, _ = _offloaded_twin(reference, model_dir, _expert_bytes(reference))
    tokens = mx.random.randint(0, 128, (1, 4))

    assert mx.array_equal(reference(tokens), twin(tokens))


class _LetterStack(OffloadedExpertStack):
    """Expert ``e`` is the letter at byte ``e`` of ``path``."""

    def __init__(self, path: Path, sizes: dict[str, int] | None = None) -> None:
        self.num_experts = 4
        self.expert_bytes = 1
        self._path = path
        self._sizes = sizes or {}

    def byte_ranges_in_file(self, expert: int) -> list[ByteRange]:
        return [ByteRange(self._path, expert, 1)]

    def decode(self, expert: int, raws: list[bytes]) -> tuple[str, int]:
        letter = raws[0].decode()
        return letter, self._sizes.get(letter.lower(), 1)

    def assemble(self, replaced: nn.Module, parts: list[str]) -> nn.Module:
        raise NotImplementedError


def _fetch(
    store: ExpertStore, stack: _LetterStack, letters: str, layer: int = 0
) -> str:
    experts = ["abcd".index(letter) for letter in letters]
    return "".join(store.fetch(stack, experts, layer)())


def test_store_evicts_the_least_recently_used_down_to_its_budget(
    tmp_path: Path,
) -> None:
    path = tmp_path / "values"
    path.write_bytes(b"abcd")
    stack = _LetterStack(path)
    store = ExpertStore(cache_bytes=3, stack_bytes=0)
    _fetch(store, stack, "abc")
    _fetch(store, stack, "a")
    path.write_bytes(b"ABCD")

    assert _fetch(store, stack, "d") == "D"
    # b was the least recently used; the others come from the cache.
    assert _fetch(store, stack, "acdb") == "acDB"


def test_store_returns_a_call_over_budget_without_retaining_it(
    tmp_path: Path,
) -> None:
    """A layer gets every expert it touches; the cache still keeps its budget."""
    path = tmp_path / "values"
    path.write_bytes(b"abcd")
    stack = _LetterStack(path, sizes={"a": 2, "b": 2})
    store = ExpertStore(cache_bytes=1, stack_bytes=0)
    _fetch(store, stack, "c")

    assert _fetch(store, stack, "ab") == "ab"
    assert store.bytes == 0
    assert _fetch(store, stack, "ab") == "ab"
    assert (store.hits, store.misses) == (0, 5)


def test_private_caches_keep_each_layers_experts_below_one_step(tmp_path: Path) -> None:
    """A cache smaller than a step still serves each layer its own experts (#1634)."""

    class _WideStack(_LetterStack):
        def __init__(self, path: Path) -> None:
            super().__init__(path)
            self.num_experts = 16

    stacks = []
    for name in ("a", "b"):
        path = tmp_path / name
        path.write_bytes(b"abcd" + b"x" * 12)
        stacks.append(_WideStack(path))
    # 16 one-byte experts per layer and a step of 4 bytes: the cache is smaller
    # than one step, but the stack still leaves it room, so nothing is reclaimed.
    store = ExpertStore(cache_bytes=6, stack_bytes=16, num_layers=2)
    for layer in range(len(stacks)):
        store.observe_step(layer, 4)

    def step() -> str:
        return "".join(
            _fetch(store, stack, "abcd", layer) for layer, stack in enumerate(stacks)
        )

    step()
    hits, misses = store.hits, store.misses

    # The other layer's reads no longer evict the three experts each layer keeps.
    assert step() == "abcdabcd"
    assert (store.hits - hits, store.misses - misses) == (6, 2)
    assert store.bytes <= 6


def test_a_small_cache_keeps_hitting_across_steps(tmp_path: Path) -> None:
    """A step wider than a layer's share must not reclaim the other layers.

    A 128 MiB OLMoE cache lost every hit when a plain decode step counted as
    wide enough to reclaim every other layer's private cache.
    """

    class _WideStack(_LetterStack):
        def __init__(self, path: Path) -> None:
            super().__init__(path)
            self.num_experts = 64

    path = tmp_path / "wide"
    path.write_bytes(b"x" * 64)
    stack = _WideStack(path)
    # OLMoE's shape: 16 layers, 216 bytes of experts each, a 28-byte step and a
    # 128-byte cache, so a layer's share holds 8 of the 28 experts it reads.
    store = ExpertStore(cache_bytes=128, stack_bytes=216, num_layers=16)

    def step() -> None:
        for layer in range(16):
            store.observe_step(layer, 28)
            store.fetch(stack, list(range(28)), layer)()

    step()
    hits, misses = store.hits, store.misses
    step()

    # Each layer still serves the eight experts it kept: none was reclaimed.
    assert (store.hits - hits, store.misses - misses) == (128, 320)
    assert store.bytes <= 128


def test_a_thrashing_layer_only_takes_from_the_shared_budget(tmp_path: Path) -> None:
    """One layer's misses evict the shared cache, not another layer's own experts."""

    class _WideStack(_LetterStack):
        def __init__(self, path: Path) -> None:
            super().__init__(path)
            self.num_experts = 16

    quiet_path = tmp_path / "quiet"
    quiet_path.write_bytes(b"ab")
    quiet = _WideStack(quiet_path)
    noisy_path = tmp_path / "noisy"
    noisy_path.write_bytes(b"a" * 16)
    noisy = _WideStack(noisy_path)
    store = ExpertStore(cache_bytes=24, stack_bytes=0, num_layers=2)
    store.observe_step(0, 2)
    store.observe_step(1, 2)
    assert store.fetch(quiet, [0, 1], 0)() == ["a", "b"]

    for first in range(0, 16, 2):
        store.fetch(noisy, [first, first + 1], 1)()

    assert store.fetch(quiet, [0, 1], 0)() == ["a", "b"]
    assert (store.hits, store.misses) == (2, 18)
    assert store.bytes <= 24


def test_a_spilled_private_cache_keeps_no_shared_reservation(tmp_path: Path) -> None:
    """Experts larger than a layer's share all spill to the shared cache, so the
    layer must not keep reserving space for its empty private cache."""

    class _BigStack(_LetterStack):
        def __init__(self, path: Path) -> None:
            super().__init__(path, sizes={"a": 5, "b": 5, "c": 5, "d": 5})

    path = tmp_path / "big"
    path.write_bytes(b"abcd")
    stack = _BigStack(path)
    store = ExpertStore(cache_bytes=8, stack_bytes=0, num_layers=2)
    store.observe_step(0, 10)
    store.fetch(stack, [0, 1], 0)()

    hits, misses = store.hits, store.misses
    store.fetch(stack, [0, 1], 0)()

    # Room for one 5-byte expert survives: the empty private share is not held.
    assert (store.hits - hits, store.misses - misses) == (1, 1)
    assert store.bytes <= 8


def test_a_wide_prefill_reclaims_the_other_layers_private_caches(
    tmp_path: Path,
) -> None:
    """A call many times wider than a decode step takes the other layers'
    private entries, so its own experts are not evicted straight away."""

    class _WideStack(_LetterStack):
        def __init__(self, path: Path) -> None:
            super().__init__(path)
            self.num_experts = 32

    wide_path = tmp_path / "wide"
    wide_path.write_bytes(b"a" * 32)
    wide = _WideStack(wide_path)
    store = ExpertStore(cache_bytes=24, stack_bytes=0, num_layers=4)
    warm = []
    for layer in range(3):
        path = tmp_path / f"warm{layer}"
        path.write_bytes(b"abcd")
        warm.append(_LetterStack(path))
        store.observe_step(layer, 4)
        store.fetch(warm[layer], [0, 1, 2, 3], layer)()

    store.observe_step(3, 20)
    store.fetch(wide, list(range(20)), 3)()

    hits, misses = store.hits, store.misses
    store.fetch(wide, list(range(20)), 3)()

    assert (store.hits - hits, store.misses - misses) == (20, 0)
    assert store.bytes <= 24


def test_private_budget_follows_the_layers_latest_step(tmp_path: Path) -> None:
    """A prefill-sized call must not pin a layer's budget for later decode steps."""

    class _WideStack(_LetterStack):
        def __init__(self, path: Path) -> None:
            super().__init__(path)
            self.num_experts = 32

    wide_path = tmp_path / "wide"
    wide_path.write_bytes(b"a" * 32)
    wide = _WideStack(wide_path)
    other_path = tmp_path / "other"
    other_path.write_bytes(b"b" * 32)
    other = _WideStack(other_path)
    store = ExpertStore(cache_bytes=64, stack_bytes=0, num_layers=2)

    store.observe_step(0, 32)
    store.fetch(wide, list(range(32)), 0)()
    store.observe_step(1, 32)
    store.fetch(other, list(range(32)), 1)()
    assert store.bytes <= 64

    # Decode is small again: the private caches shrink and the shared pool grows.
    store.observe_step(0, 2)
    store.fetch(wide, [0, 1], 0)()
    store.observe_step(1, 2)
    hits, misses = store.hits, store.misses
    store.fetch(wide, [0, 1], 0)()
    store.fetch(other, [0, 1], 1)()

    assert (store.hits - hits, store.misses - misses) == (4, 0)
    assert store.bytes <= 64


def test_failed_read_is_retried(checkpoint) -> None:
    """A short read caches nothing, so the next call reads the expert again."""
    reference, model_dir = checkpoint
    twin, store = _offloaded_twin(reference, model_dir, _expert_bytes(reference))
    stack = twin.model.layers[0].mlp.switch_mlp.up_proj.expert_stack
    shard = model_dir / "model.safetensors"
    data = shard.read_bytes()
    shard.write_bytes(b"")
    with pytest.raises(ValueError):
        store.fetch(stack, [1])()

    shard.write_bytes(data)
    (part,) = store.fetch(stack, [1])()
    assert mx.array_equal(
        part["weight"], reference.model.layers[0].mlp.switch_mlp.up_proj.weight[1]
    )
    assert (store.hits, store.misses) == (0, 1)


@pytest.mark.parametrize(
    ("cache_experts", "reserved_experts"),
    [(2, 2 * NUM_EXPERTS), (NUM_EXPERTS + 2, 2 * NUM_EXPERTS + 2)],
)
def test_reserve_covers_inputs_and_one_stacked_layer(
    checkpoint, cache_experts, reserved_experts
) -> None:
    reference, model_dir = checkpoint
    expert_bytes = _expert_bytes(reference)

    _, store = _offloaded_twin(reference, model_dir, cache_experts * expert_bytes)

    assert store.reserved_bytes == reserved_experts * expert_bytes


def _switch_mlp_model(seed: int) -> nn.Module:
    mx.random.seed(seed)
    model = nn.Module()
    model.mlp = SwitchMLP(32, 16, NUM_EXPERTS, bias=True)
    mx.eval(model.parameters())
    return model


def test_offloaded_switch_mlp_matches_resident_layer(tmp_path) -> None:
    """SwitchMLP experts (fc1/fc2 with per-expert biases) offload like SwitchGLU."""
    reference = _switch_mlp_model(seed=1)
    model_dir = tmp_path / "switch_mlp"
    model_dir.mkdir()
    mx.save_safetensors(
        str(model_dir / "model.safetensors"), dict(tree_flatten(reference.parameters()))
    )
    twin = _switch_mlp_model(seed=2)
    _offload(twin, model_dir, 1)
    # 40 tokens x top-2 crosses SwitchMLP's sort threshold (64 assignments).
    x = mx.random.normal((40, 32))
    indices = mx.random.randint(0, NUM_EXPERTS, (40, TOP_K))

    assert mx.allclose(reference.mlp(x, indices), twin.mlp(x, indices))
    assert tree_flatten(twin.parameters()) == []


@pytest.mark.parametrize(
    ("drop", "match"),
    [
        ("weight", "layers.0.mlp.switch_mlp.down_proj.weight expert 0"),
        ("scales", "layers.0.mlp.switch_mlp.down_proj.scales expert 0"),
    ],
)
def test_missing_expert_tensors_fail_at_install(tmp_path, drop, match) -> None:
    reference = _tiny_olmoe(seed=1)
    broken = tmp_path / "broken"
    _save_checkpoint(reference, broken, per_expert=False, drop=f"down_proj.{drop}")

    with pytest.raises(KeyError, match=match):
        _offload(_tiny_olmoe(seed=3), broken, 1 << 20)


def test_dense_model_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="SwitchGLU"):
        _offload(nn.Linear(4, 4), tmp_path, 1 << 20)


def test_shutdown_closes_expert_checkpoint(tmp_path) -> None:
    import psutil

    from vllm_metal.v1.worker import MetalWorker

    reference = _tiny_olmoe(seed=1)
    directory = tmp_path / "checkpoint"
    _save_checkpoint(reference, directory, per_expert=False)
    model, store = _offloaded_twin(reference, directory, 4096)
    mx.eval(model(mx.array([[1, 2]])))
    shard = str((directory / "model.safetensors").resolve())
    worker = object.__new__(MetalWorker)
    worker.model_runner = SimpleNamespace(model=model, _expert_store=store)
    worker._metal_profiler = None
    assert shard in {file.path for file in psutil.Process().open_files()}
    worker.shutdown()
    assert shard not in {file.path for file in psutil.Process().open_files()}


class TestConfig:
    def test_cache_gb_sets_the_byte_budget(self) -> None:
        assert moe_expert_cache_bytes({"moe_expert_offload": {"cache_gb": 1.5}}) == int(
            1.5 * 2**30
        )

    def test_absent_key_keeps_offloading_off(self) -> None:
        assert moe_expert_cache_bytes({"turboquant": True}) == 0

    @pytest.mark.parametrize(
        "options",
        [True, {}, {"cache_gb": 0}, {"cache_gb": "2"}, {"cache_gb": 2, "x": 1}],
    )
    def test_invalid_options_are_rejected(self, options) -> None:
        with pytest.raises(ValueError, match="moe_expert_offload"):
            moe_expert_cache_bytes({"moe_expert_offload": options})


class TestPlatformGuards:
    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("lora_config", SimpleNamespace(), "LoRA"),
            ("speculative_config", SimpleNamespace(method="ngram"), "speculative"),
        ],
    )
    def test_unsupported_features_are_rejected(self, field, value, match) -> None:
        from vllm_metal.platform import MetalPlatform

        vllm_config = SimpleNamespace(lora_config=None, speculative_config=None)
        setattr(vllm_config, field, value)

        with pytest.raises(NotImplementedError, match=match):
            MetalPlatform._check_moe_expert_offload_config(vllm_config)
