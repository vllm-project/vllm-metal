# SPDX-License-Identifier: Apache-2.0
"""Config-time tests for the KV offloading platform wiring.

MetalPlatform.check_and_update_config performs the --kv-offloading-size ->
kv_transfer_config translation itself (it runs before vLLM's own translation,
which would force-set a connector this platform cannot serve) and routes the
connector/spec lookups to the Metal classes.
"""

import os
from types import SimpleNamespace

import pytest
import torch
from vllm.config import AuxOutputConfig, CacheConfig

from vllm_metal.config import reset_config
from vllm_metal.platform import MetalPlatform
from vllm_metal.v1.kv_offload.config import (  # noqa: E402
    AUTO_POOL_KEY,
    configure_kv_offloading,
)

_CONFIG_LOGGER = "vllm_metal.v1.kv_offload.config"


def _base_config(**cache_overrides) -> SimpleNamespace:
    cache_config = SimpleNamespace(
        # What vLLM fills for an unset --block-size before the platform hook.
        block_size=CacheConfig.DEFAULT_BLOCK_SIZE,
        user_specified_block_size=False,
        mamba_block_size=None,
        num_gpu_blocks=None,
        enable_prefix_caching=False,
        kv_offloading_size=None,
        kv_offloading_backend="native",
        prefix_caching_hash_algo="sha256",
        cache_dtype="auto",
        # Read by _pick_mb_buffer_default (#637).
        resolved_gpu_memory_utilization=0.9,
        # Populated by --kv-cache-dtype turboquant_*; Metal rejects it up
        # front (TurboQuant runs off --additional-config).
        kv_cache_dtype_skip_layers=[],
    )
    for key, value in cache_overrides.items():
        setattr(cache_config, key, value)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            worker_cls="auto",
            distributed_executor_backend="auto",
            pipeline_parallel_size=1,
            tensor_parallel_size=1,
            prefill_context_parallel_size=1,
            data_parallel_size=1,
            disable_custom_all_reduce=False,
        ),
        cache_config=cache_config,
        speculative_config=None,
        model_config=SimpleNamespace(
            model="test-model",
            revision=None,
            disable_cascade_attn=False,
            tokenizer=None,
            max_model_len=4096,
            multimodal_config=None,
            hf_config=SimpleNamespace(model_type="qwen3"),
            hf_text_config=SimpleNamespace(model_type="qwen3"),
            is_hybrid=False,
            runner_type="generate",
            use_mla=False,
            quantization=None,
            enable_sleep_mode=False,
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=False,
            enable_chunked_prefill=True,
            max_num_batched_tokens=2048,
            max_num_scheduled_tokens=None,
            long_prefill_token_threshold=0,
        ),
        lora_config=None,
        aux_output_config=AuxOutputConfig(),
        watermark_config=None,
        kv_transfer_config=None,
        # Real VllmConfig always carries this; the events path reads it.
        kv_events_config=None,
        # The platform hook reads this directly (vllm-metal #604 dropped the
        # getattr fallback in favour of trusting vLLM's typed config).
        additional_config=None,
    )


@pytest.fixture(autouse=True)
def _offline_platform(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        "vllm_metal.utils.get_model_download_path",
        lambda model, *, revision: model,
    )
    monkeypatch.setattr(
        "vllm_metal.stt.detection.is_stt_model",
        lambda _model, *, revision: False,
    )
    # Below the MLX_MAX_MB_PER_BUFFER threshold, so the hook leaves the
    # environment alone on any host.
    monkeypatch.setattr(
        "vllm_metal.platform.psutil.virtual_memory",
        lambda: SimpleNamespace(total=64 * (1 << 30), available=48 * (1 << 30)),
    )
    reset_config()
    yield
    reset_config()


def test_offloading_size_drops_a_user_set_auto_pool_marker() -> None:
    """The marker is internal; an explicit size is never capped."""
    vllm_config = _base_config(kv_offloading_size=2.0)
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={AUTO_POOL_KEY: True},
    )
    MetalPlatform.check_and_update_config(vllm_config)
    assert AUTO_POOL_KEY not in vllm_config.kv_transfer_config.kv_connector_extra_config


def test_offloading_size_translates_to_metal_connector() -> None:
    vllm_config = _base_config(kv_offloading_size=2.0)
    MetalPlatform.check_and_update_config(vllm_config)

    ktc = vllm_config.kv_transfer_config
    assert ktc is not None
    assert ktc.kv_connector == "MetalOffloadingConnector"
    assert ktc.kv_connector_module_path == "vllm_metal.v1.kv_offload.connector"
    assert ktc.kv_role == "kv_both"
    extra = ktc.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == 2 * (1 << 30)
    assert AUTO_POOL_KEY not in extra
    # One spec serves both the plain host pool and secondary tiers.
    assert extra["spec_name"] == "MetalTieringOffloadingSpec"
    assert extra["spec_module_path"] == "vllm_metal.v1.kv_offload.spec"
    # Upstream translation must be disarmed (it would force-set a connector
    # name after this hook has run).
    assert vllm_config.cache_config.kv_offloading_size is None


@pytest.mark.parametrize("method", ["dflash", "dspark"])
@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize(
    "source", [None, "size", "OffloadingConnector", "MetalOffloadingConnector"]
)
def test_block_drafting_rejects_kv_offloading(method, prefix_caching, source):
    vllm_config = _base_config(
        enable_prefix_caching=prefix_caching,
        kv_offloading_size=1.0 if source == "size" else None,
    )
    vllm_config.speculative_config = SimpleNamespace(
        method=method, custom_method=None, num_speculative_tokens=3
    )
    if source not in (None, "size"):
        vllm_config.kv_transfer_config = SimpleNamespace(
            kv_connector=source,
            kv_connector_module_path=None,
            kv_role="kv_both",
            kv_connector_extra_config={"cpu_bytes_to_use": 1 << 30},
        )

    if source is None:
        MetalPlatform.check_and_update_config(vllm_config)
        assert vllm_config.kv_transfer_config is None
        assert vllm_config.cache_config.enable_prefix_caching is prefix_caching
    else:
        with pytest.raises(NotImplementedError, match="(?i)KV offloading.*" + method):
            MetalPlatform.check_and_update_config(vllm_config)


def test_secondary_tiers_select_tiering_spec() -> None:
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={
            "secondary_tiers": [{"type": "fs", "root_dir": "/tmp/kv"}]
        },
    )
    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    assert extra["spec_name"] == "MetalTieringOffloadingSpec"


def test_offloading_requires_uni_executor() -> None:
    """The host pool is anonymous RAM shared within one process, so a
    multi-process executor would give the worker a disjoint pool."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.parallel_config.distributed_executor_backend = "mp"
    with pytest.raises(NotImplementedError, match="single-process executor"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_offloading_refuses_data_parallelism() -> None:
    """Each DP engine would cap the same disk root and evict the others' files."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    # The dense DP over Ray shape Metal otherwise admits.
    vllm_config.model_config.is_moe = False
    vars(vllm_config.parallel_config).update(
        data_parallel_size=2,
        data_parallel_backend="ray",
        data_parallel_size_local=1,
        data_parallel_external_lb=False,
        data_parallel_hybrid_lb=False,
    )
    with pytest.raises(NotImplementedError, match="data parallelism"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_inert_kv_transfer_config_passes_through() -> None:
    """A kv_transfer_config with no connector and no offloading request was
    inert upstream and must stay untouched (no guards, no spec injection)."""
    vllm_config = _base_config()
    inert = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role="kv_both",
        kv_connector_extra_config={},
    )
    vllm_config.kv_transfer_config = inert
    MetalPlatform.check_and_update_config(vllm_config)

    assert vllm_config.kv_transfer_config is inert
    assert inert.kv_connector is None
    assert inert.kv_connector_module_path is None
    assert inert.kv_connector_extra_config == {}


def _nixl_config() -> SimpleNamespace:
    return SimpleNamespace(
        kv_connector="NixlConnector",
        kv_connector_module_path=None,
        kv_role="kv_both",
        kv_connector_extra_config={},
    )


def test_other_connector_without_offloading_is_left_alone() -> None:
    vllm_config = _base_config()
    vllm_config.kv_transfer_config = _nixl_config()
    vllm_config.kv_transfer_config.kv_connector_extra_config["canonical_layout"] = True
    before = vars(vllm_config.kv_transfer_config).copy()
    MetalPlatform.check_and_update_config(vllm_config)
    assert vars(vllm_config.kv_transfer_config) == before


def test_other_connector_with_offloading_rejected() -> None:
    vllm_config = _base_config()
    vllm_config.kv_transfer_config = _nixl_config()
    vllm_config.cache_config.kv_offloading_size = 4
    with pytest.raises(NotImplementedError, match="NixlConnector"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_unknown_spec_name_rejected() -> None:
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={"spec_name": "ARCOffloadingSpec"},
    )
    with pytest.raises(NotImplementedError, match="ARCOffloadingSpec"):
        MetalPlatform.check_and_update_config(vllm_config)


def _canonical_config(connector, size, value) -> SimpleNamespace:
    vllm_config = _base_config(kv_offloading_size=size)
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=connector,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={"canonical_layout": value},
    )
    return vllm_config


@pytest.mark.parametrize(
    "connector,size,value",
    [
        (None, 1.0, True),
        ("OffloadingConnector", None, True),
        ("MetalOffloadingConnector", None, True),
        (None, 1.0, "false"),
    ],
)
def test_canonical_layout_rejected(connector, size, value) -> None:
    """Reject every entry path using upstream's truthiness rules."""
    vllm_config = _canonical_config(connector, size, value)
    with pytest.raises(NotImplementedError, match="canonical_layout"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_canonical_layout_off_is_accepted() -> None:
    vllm_config = _canonical_config(None, 1.0, False)
    MetalPlatform.check_and_update_config(vllm_config)
    assert vllm_config.kv_transfer_config.kv_connector == "MetalOffloadingConnector"


def test_simple_kv_offload_env_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vllm.envs.VLLM_USE_SIMPLE_KV_OFFLOAD", True, raising=False)
    vllm_config = _base_config(kv_offloading_size=1.0)
    with pytest.raises(NotImplementedError, match="VLLM_USE_SIMPLE_KV_OFFLOAD"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_lmcache_backend_rejected() -> None:
    vllm_config = _base_config(kv_offloading_size=1.0, kv_offloading_backend="lmcache")
    with pytest.raises(NotImplementedError, match="lmcache"):
        MetalPlatform.check_and_update_config(vllm_config)


def test_validate_metal_support_guards() -> None:
    """Only a single full-attention group reaches the offload path."""
    import torch
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        HiddenStateCacheSpec,
        MLAAttentionSpec,
        SlidingWindowSpec,
    )

    from vllm_metal.v1.kv_offload.connector import validate_metal_support

    dims = {
        "block_size": 16,
        "num_kv_heads": 2,
        "head_size": 64,
        "dtype": torch.float16,
    }
    full = FullAttentionSpec(**dims)

    def check(spec, layer_names=("layer0",)):
        group = SimpleNamespace(kv_cache_spec=spec, layer_names=layer_names)
        validate_metal_support(SimpleNamespace(kv_cache_groups=[group]))

    with pytest.raises(NotImplementedError, match="2 groups"):
        group = SimpleNamespace(kv_cache_spec=full, layer_names=("layer0",))
        validate_metal_support(SimpleNamespace(kv_cache_groups=[group, group]))
    with pytest.raises(NotImplementedError, match="SlidingWindowSpec"):
        check(SlidingWindowSpec(**dims, sliding_window=128))
    # MLA keeps one latent head per token and offloads like full attention.
    check(MLAAttentionSpec(**{**dims, "num_kv_heads": 1}))
    with pytest.raises(NotImplementedError, match="HiddenStateCacheSpec"):
        check(HiddenStateCacheSpec(**{**dims, "num_kv_heads": 1}))
    # Draft-model spec decode shares the full-attention group; point the user
    # at the flag.
    with pytest.raises(NotImplementedError, match="--speculative-config"):
        check(full, ("layer0", "draft_layers.0.self_attn"))

    check(full)  # no raise


def test_secondary_tier_gate_is_idempotent() -> None:
    """check_and_update_config runs again in the engine core process, on a
    config MetalTieringOffloadingSpec has already rewritten to name the Metal
    tier class. The gate has to accept its own rewrite or the engine dies at
    startup with 'tier type MetalFileSystemTierManager is not supported'."""
    from vllm_metal.v1.kv_offload.spec import route_fs_tiers_to_metal

    tiers = [{"type": "fs", "root_dir": "/tmp/unused"}]
    config = _base_config(
        kv_offloading_size=8,
    )
    config.kv_transfer_config = SimpleNamespace(
        kv_connector="OffloadingConnector",
        kv_role=None,
        kv_connector_module_path=None,
        kv_connector_extra_config={"secondary_tiers": tiers},
    )
    MetalPlatform.check_and_update_config(config)

    # The spec rewrites the tier in place, exactly as it does at runtime.
    route_fs_tiers_to_metal(config.kv_transfer_config.kv_connector_extra_config)
    assert tiers[0]["type"] == "MetalFileSystemTierManager"

    # Second pass over the rewritten config must not raise.
    MetalPlatform.check_and_update_config(config)


def test_kv_events_enable_the_tier_switch() -> None:
    """A KV-aware router consumes the BlockStored events the tier emits, and
    the tier only emits them when its own enable_kv_events is set AND events
    are on globally. Set them up for the user rather than making them line up
    two switches by hand."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.kv_events_config = SimpleNamespace(enable_kv_cache_events=True)
    tiers = [{"type": "fs", "root_dir": "/tmp/kv"}]
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={"secondary_tiers": tiers},
    )
    MetalPlatform.check_and_update_config(vllm_config)
    assert tiers[0]["enable_kv_events"] is True


def test_tier_events_without_global_events_are_accepted() -> None:
    """The reverse combination emits nothing. Upstream's tier warns; the
    config is accepted and left as given."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.kv_events_config = None
    tier = {"type": "fs", "root_dir": "/tmp/kv", "enable_kv_events": True}
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={"secondary_tiers": [tier]},
    )
    MetalPlatform.check_and_update_config(vllm_config)
    assert tier["enable_kv_events"] is True


def test_pooling_rejected_at_config_time() -> None:
    """Shapes the offload path does not serve fail before the weights load,
    not at KV cache registration after them."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.model_config.runner_type = "pooling"
    with pytest.raises(NotImplementedError, match="pooling"):
        MetalPlatform.check_and_update_config(vllm_config)


@pytest.mark.parametrize("use_mla", [False, True])
def test_hybrid_rejected_at_config_time(use_mla: bool) -> None:
    """Hybrids fail before the weights load: Qwen3.5 (use_mla=False), and Ling
    and Kimi Linear (use_mla=True), which the old use_mla check refused here."""
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.model_config.use_mla = use_mla
    vllm_config.model_config.is_hybrid = True
    with pytest.raises(NotImplementedError, match="single full-attention KV cache"):
        configure_kv_offloading(vllm_config)


def test_mla_accepted_at_config_time() -> None:
    vllm_config = _base_config(kv_offloading_size=1.0)
    vllm_config.model_config.use_mla = True
    MetalPlatform.check_and_update_config(vllm_config)
    assert vllm_config.kv_transfer_config.kv_connector == "MetalOffloadingConnector"


def _tiered(kv_offloading_size: float = 1.0) -> SimpleNamespace:
    vllm_config = _base_config(kv_offloading_size=kv_offloading_size)
    vllm_config.kv_transfer_config = SimpleNamespace(
        kv_connector=None,
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={
            "secondary_tiers": [{"type": "fs", "root_dir": "/tmp/kv"}]
        },
    )
    return vllm_config


@pytest.mark.parametrize("hash_algo", ["sha256", "sha256_cbor"])
def test_fixed_seed_hash_algo_without_a_seed_is_accepted(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, hash_algo: str
) -> None:
    """vLLM gives the sha256 family a fixed seed, so a restarted Metal
    server finds the disk tier's blocks. The hook must not set PYTHONHASHSEED:
    that would override the fixed seed."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    env_before = dict(os.environ)
    vllm_config = _tiered()
    vllm_config.cache_config.prefix_caching_hash_algo = hash_algo
    with caplog.at_level("WARNING", logger=_CONFIG_LOGGER):
        MetalPlatform.check_and_update_config(vllm_config)
    assert "PYTHONHASHSEED" not in caplog.text
    assert "PYTHONHASHSEED" not in os.environ
    assert dict(os.environ) == env_before


@pytest.mark.parametrize("hash_algo", ["xxhash", "xxhash_cbor"])
def test_random_seed_hash_algo_without_a_seed_is_accepted(
    monkeypatch: pytest.MonkeyPatch, hash_algo: str
) -> None:
    """Upstream warns that the hashes are not reproducible. The config is
    accepted and no seed is set for the user."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    env_before = dict(os.environ)
    vllm_config = _tiered()
    vllm_config.cache_config.prefix_caching_hash_algo = hash_algo
    MetalPlatform.check_and_update_config(vllm_config)
    assert dict(os.environ) == env_before


def test_random_seed_hash_algo_with_a_seed_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTHONHASHSEED", "42")
    vllm_config = _tiered()
    vllm_config.cache_config.prefix_caching_hash_algo = "xxhash"
    MetalPlatform.check_and_update_config(vllm_config)
    assert os.environ["PYTHONHASHSEED"] == "42"


def test_random_seed_hash_algo_without_a_disk_tier_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The host pool lives and dies with the process, so the seed is moot."""
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    vllm_config = _base_config(
        kv_offloading_size=1.0, prefix_caching_hash_algo="xxhash"
    )
    MetalPlatform.check_and_update_config(vllm_config)
    assert "PYTHONHASHSEED" not in os.environ


def test_no_offloading_leaves_the_config_as_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without offloading the hook must do exactly what it did before the
    offload wiring. Settings the offload path would refuse are set here to
    prove it is not consulted."""
    import vllm_metal.v1.kv_offload.config as config_module

    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    monkeypatch.setattr("vllm.envs.VLLM_USE_SIMPLE_KV_OFFLOAD", True, raising=False)

    def build() -> SimpleNamespace:
        reset_config()
        vllm_config = _base_config(
            prefix_caching_hash_algo="xxhash", kv_offloading_backend="lmcache"
        )
        vllm_config.parallel_config.distributed_executor_backend = "mp"
        vllm_config.model_config.use_mla = True
        return vllm_config

    env_before = dict(os.environ)
    with_offload_hook = build()
    MetalPlatform.check_and_update_config(with_offload_hook)
    assert dict(os.environ) == env_before

    monkeypatch.setattr(config_module, "configure_kv_offloading", lambda _: None)
    without_offload_hook = build()
    MetalPlatform.check_and_update_config(without_offload_hook)

    assert with_offload_hook == without_offload_hook
    assert with_offload_hook.kv_transfer_config is None


def _metal_connector_without_size() -> SimpleNamespace:
    return SimpleNamespace(
        kv_connector="MetalOffloadingConnector",
        kv_connector_module_path=None,
        kv_role=None,
        kv_connector_extra_config={},
    )


def _uniform_model(vllm_config, *, layers=36, kv_heads=8, head_size=128) -> None:
    model_config = vllm_config.model_config
    model_config.dtype = torch.float16
    model_config.get_num_layers_by_block_type = (
        lambda parallel_config, block_type="attention": layers
    )
    model_config.get_num_kv_heads = lambda parallel_config: kv_heads
    model_config.get_head_size = lambda: head_size


def test_connector_without_size_defaults_the_pool_to_two_requests() -> None:
    vllm_config = _base_config()
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    _uniform_model(vllm_config)

    MetalPlatform.check_and_update_config(vllm_config)

    ktc = vllm_config.kv_transfer_config
    assert ktc.kv_connector == "MetalOffloadingConnector"
    assert ktc.kv_role == "kv_both"
    # 2 * layers * kv_heads * head_size * float16 bytes, for two 4096-token requests.
    expected = 2 * 36 * 8 * 128 * 2 * 4096 * 2
    extra = ktc.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == expected
    # Marked so the memory planner may cap it to the budget.
    assert extra[AUTO_POOL_KEY] is True

    # The engine core runs the hook again; size and marker survive.
    MetalPlatform.check_and_update_config(vllm_config)
    assert extra["cpu_bytes_to_use"] == expected
    assert extra[AUTO_POOL_KEY] is True


def test_default_pool_rounds_the_request_up_to_whole_blocks() -> None:
    vllm_config = _base_config(block_size=16)
    vllm_config.model_config.max_model_len = 4100
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    _uniform_model(vllm_config, layers=1, kv_heads=1, head_size=1)

    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == 2 * 2 * 4112 * 2


@pytest.mark.parametrize("use_mla", [False, True])
def test_default_pool_for_mla_holds_one_latent_row_per_token(use_mla: bool) -> None:
    """Metal runs MLA whenever the checkpoint has kv_lora_rank. vLLM 0.32
    reports MiniCPM3 as use_mla=False, with 40 KV heads of 32, which would
    size the pool 8.9x too big."""
    vllm_config = _base_config()
    vllm_config.model_config.use_mla = use_mla
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        model_type="minicpm3", kv_lora_rank=256, qk_rope_head_dim=32
    )
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    _uniform_model(vllm_config, layers=62, kv_heads=40, head_size=32)

    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    # layers * (kv_lora_rank + qk_rope_head_dim) * fp16, two 4096-token requests.
    assert extra["cpu_bytes_to_use"] == 62 * 288 * 2 * 4096 * 2 == 292_552_704


def test_default_pool_for_mla_without_rope_dim_uses_the_runtime_default() -> None:
    vllm_config = _base_config()
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        model_type="deepseek_v2", kv_lora_rank=512
    )
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    _uniform_model(vllm_config, layers=2, kv_heads=1, head_size=576)
    vllm_config.model_config.dtype = torch.float32

    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    # layers * (kv_lora_rank + default rope 64) * fp32, two 4096-token requests.
    assert extra["cpu_bytes_to_use"] == 2 * 576 * 4 * 4096 * 2


def test_default_pool_for_null_kv_lora_rank_holds_k_and_v() -> None:
    vllm_config = _base_config()
    vllm_config.model_config.hf_text_config = SimpleNamespace(
        model_type="qwen3", kv_lora_rank=None
    )
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    _uniform_model(vllm_config, layers=2, kv_heads=4, head_size=64)

    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == 2 * 2 * 4 * 64 * 2 * 4096 * 2


def test_mla_pool_rope_default_matches_the_runtime() -> None:
    from vllm_metal.attention.impls.mla import MLA_DEFAULT_QK_ROPE_HEAD_DIM
    from vllm_metal.v1.kv_offload import config

    assert config._MLA_DEFAULT_QK_ROPE_HEAD_DIM == MLA_DEFAULT_QK_ROPE_HEAD_DIM


def test_explicit_pool_bytes_in_the_connector_config_are_kept() -> None:
    vllm_config = _base_config()
    vllm_config.kv_transfer_config = _metal_connector_without_size()
    vllm_config.kv_transfer_config.kv_connector_extra_config["cpu_bytes_to_use"] = 123

    MetalPlatform.check_and_update_config(vllm_config)

    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    assert extra["cpu_bytes_to_use"] == 123
    # A user-set size is never capped.
    assert AUTO_POOL_KEY not in extra


@pytest.mark.parametrize(
    ("cache_dtype", "expected"), [("auto", 2), ("bfloat16", 2), ("fp8", 1)]
)
def test_default_pool_follows_the_kv_cache_dtype(cache_dtype, expected) -> None:
    from vllm_metal.v1.kv_offload.config import _kv_dtype_bytes

    assert _kv_dtype_bytes(cache_dtype, torch.float16) == expected


def _attach_offloading_source(vllm_config: SimpleNamespace, source: str | None) -> None:
    if source == "size":
        vllm_config.cache_config.kv_offloading_size = 1.0
    elif source is not None:
        vllm_config.kv_transfer_config = SimpleNamespace(
            kv_connector=source,
            kv_connector_module_path=None,
            kv_role="kv_both",
            kv_connector_extra_config={},
        )


@pytest.mark.parametrize(
    "source", [None, "size", "OffloadingConnector", "MetalOffloadingConnector"]
)
def test_diffusion_rejected_at_config_time(
    monkeypatch: pytest.MonkeyPatch, source: str | None
) -> None:
    """Diffusion models use mixed sliding+full KV with canvas rollback and
    must fail before weights load when KV offloading is configured."""
    monkeypatch.setattr(MetalPlatform, "_serves_diffusion", False)
    monkeypatch.setattr(MetalPlatform, "_diffusion_canvas_length", None)

    vllm_config = _base_config()
    vllm_config.model_config.is_diffusion = True
    vllm_config.model_config.hf_config = SimpleNamespace(model_type="diffusion_gemma")
    vllm_config.diffusion_config = SimpleNamespace(canvas_length=32)
    _attach_offloading_source(vllm_config, source)

    if source is None:
        MetalPlatform.check_and_update_config(vllm_config)
        assert vllm_config.kv_transfer_config is None
    else:
        with pytest.raises(NotImplementedError, match="diffusion"):
            MetalPlatform.check_and_update_config(vllm_config)


@pytest.mark.parametrize(
    "source",
    [None, "NixlConnector", "size", "OffloadingConnector", "MetalOffloadingConnector"],
)
def test_stt_rejected_at_config_time(
    monkeypatch: pytest.MonkeyPatch, source: str | None
) -> None:
    """STT runners own no paged KV cache; fail at config time before weights
    load or default host-pool sizing runs."""
    import vllm_metal.v1.kv_offload.config as config_module

    monkeypatch.setattr(
        "vllm_metal.stt.detection.is_stt_model",
        lambda _model, *, revision: True,
    )
    monkeypatch.setattr(
        config_module,
        "default_host_pool_bytes",
        lambda _cfg: pytest.fail("STT must fail before host-pool sizing"),
    )

    vllm_config = _base_config(enable_prefix_caching=True)
    _attach_offloading_source(vllm_config, source)

    if source in (None, "NixlConnector"):
        MetalPlatform.check_and_update_config(vllm_config)
        assert vllm_config.cache_config.enable_prefix_caching is False
    else:
        with pytest.raises(NotImplementedError, match="STT"):
            MetalPlatform.check_and_update_config(vllm_config)


def _mps_config() -> SimpleNamespace:
    vllm_config = _base_config()
    vllm_config.additional_config = {}
    vllm_config.parallel_config.world_size = 1
    vllm_config.compilation_config = SimpleNamespace(mode=None, cudagraph_mode=None)
    vars(vllm_config.model_config).update(
        get_head_size=lambda: 128,
        is_encoder_decoder=False,
        is_diffusion=False,
        is_mm_prefix_lm=False,
        is_moe=False,
        has_inner_state=False,
        dtype=torch.float16,
        enforce_eager=False,
    )
    return vllm_config


@pytest.mark.parametrize(
    "source", [None, "size", "OffloadingConnector", "MetalOffloadingConnector"]
)
def test_mps_backend_rejects_kv_offloading_at_config_time(
    monkeypatch: pytest.MonkeyPatch, source: str | None
) -> None:
    """--kv-offloading-size must fail inside check_and_update_config on MPS
    rather than slipping past configure_mps and failing after worker spawn."""
    monkeypatch.setenv("VLLM_METAL_BACKEND", "mps")
    monkeypatch.setattr(MetalPlatform, "_serves_omni", False)
    monkeypatch.setattr(MetalPlatform, "_mps_speculative", False)

    vllm_config = _mps_config()
    _attach_offloading_source(vllm_config, source)

    if source is None:
        MetalPlatform.check_and_update_config(vllm_config)
        assert (
            vllm_config.parallel_config.worker_cls
            == "vllm_metal.pytorch_backend.worker.MPSWorker"
        )
    else:
        with pytest.raises(NotImplementedError, match="KV transfer"):
            MetalPlatform.check_and_update_config(vllm_config)


def test_configure_kv_offloading_rejects_non_mlx_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_METAL_BACKEND", "mps")
    vllm_config = _base_config(kv_offloading_size=1.0)
    with pytest.raises(NotImplementedError, match="MLX backend only"):
        configure_kv_offloading(vllm_config)
