# SPDX-License-Identifier: Apache-2.0
"""Tests for vLLM Metal configuration."""

import pytest

import vllm_metal.envs as envs
from vllm_metal.config import (
    MetalConfig,
    get_config,
    reset_config,
)


class TestMetalConfig:
    """Tests for MetalConfig class."""

    @pytest.fixture(autouse=True)
    def _reset(self, monkeypatch):
        """Reset config singleton before and after each test."""
        for var in envs.environment_variables:
            monkeypatch.delenv(var, raising=False)
        reset_config()
        yield
        reset_config()

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = MetalConfig.from_env()

        assert config.mlx_device == "gpu"
        assert config.multimodal_mode == "auto"

    def test_custom_config_from_env(self, monkeypatch) -> None:
        """Test configuration from environment variables."""
        monkeypatch.setenv("VLLM_MLX_DEVICE", "cpu")
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "multimodal-native")

        config = MetalConfig.from_env()

        assert config.mlx_device == "cpu"
        assert config.multimodal_mode == "multimodal-native"

    def test_get_config_singleton(self) -> None:
        """Test that get_config returns a singleton."""
        config1 = get_config()
        config2 = get_config()

        assert config1 is config2

    def test_reset_config(self) -> None:
        """Test that reset_config clears the singleton."""
        config1 = get_config()
        reset_config()
        config2 = get_config()

        # After reset, we get a new config instance
        # (but with same values since env vars haven't changed)
        assert config1 is not config2

    def test_turboquant_defaults(self) -> None:
        """Test default TurboQuant config values."""
        config = MetalConfig.from_env()
        assert config.turboquant is False
        assert config.k_quant == "q8_0"
        assert config.v_quant == "q3_0"

    @pytest.mark.parametrize("mode", ["text-only-compat", "vlm"])
    def test_invalid_multimodal_mode_rejected(self, mode: str) -> None:
        with pytest.raises(ValueError, match="Invalid VLLM_METAL_MULTIMODAL_MODE"):
            MetalConfig(
                mlx_device="gpu",
                multimodal_mode=mode,  # type: ignore[arg-type]
            )

    def test_turboquant_invalid_k_quant_rejected(self) -> None:
        """Test that invalid k_quant values are rejected."""
        with pytest.raises(ValueError, match="Invalid k_quant"):
            MetalConfig(
                mlx_device="gpu",
                turboquant=True,
                k_quant="fp16",
            )

    def test_turboquant_invalid_v_quant_rejected(self) -> None:
        """Test that invalid v_quant values are rejected."""
        with pytest.raises(ValueError, match="Invalid v_quant"):
            MetalConfig(
                mlx_device="gpu",
                turboquant=True,
                k_quant="q8_0",
                v_quant="fp16",
            )

    @pytest.mark.parametrize(
        "additional_config,k_quant,v_quant",
        [
            ({"turboquant": True}, "q8_0", "q3_0"),
            (
                {"turboquant": True, "k_quant": "q4_0", "v_quant": "q5_0"},
                "q4_0",
                "q5_0",
            ),
        ],
    )
    def test_turboquant_applies_defaults_and_explicit_formats(
        self, additional_config: dict[str, object], k_quant: str, v_quant: str
    ) -> None:
        config = MetalConfig(mlx_device="gpu")

        enabled = config.apply_turboquant(additional_config)

        assert enabled
        assert (config.turboquant, config.k_quant, config.v_quant) == (
            True,
            k_quant,
            v_quant,
        )

    @pytest.mark.parametrize(
        "additional_config",
        [{}, {"turboquant": False}, {"moe_expert_offload": {"cache_gb": 2}}],
    )
    def test_options_without_turboquant_keep_the_default_config(
        self, additional_config: dict[str, object]
    ) -> None:
        config = MetalConfig(mlx_device="gpu")

        enabled = config.apply_turboquant(additional_config)

        assert not enabled
        assert config == MetalConfig(mlx_device="gpu")

    @pytest.mark.parametrize(
        "additional_config",
        [None, {}, {"turboquant": False}, {"moe_expert_offload": {"cache_gb": 2}}],
    )
    def test_options_without_turboquant_reset_active_config_to_defaults(
        self, additional_config: object
    ) -> None:
        """Clearing or disabling TurboQuant must not leave prior engine state sticky."""
        config = MetalConfig(
            mlx_device="gpu",
            turboquant=True,
            k_quant="q4_0",
            v_quant="q5_0",
        )

        enabled = config.apply_turboquant(additional_config)

        assert not enabled
        assert config == MetalConfig(mlx_device="gpu")

    def test_with_turboquant_resolves_without_mutating(self) -> None:
        """with_turboquant validates and resolves options on a copy."""
        default = MetalConfig(mlx_device="gpu")
        enabled = default.with_turboquant(
            {"turboquant": True, "k_quant": "q4_0", "v_quant": "q5_0"}
        )
        assert enabled == MetalConfig(
            mlx_device="gpu", turboquant=True, k_quant="q4_0", v_quant="q5_0"
        )
        assert default == MetalConfig(mlx_device="gpu")

        disabled = enabled.with_turboquant({})
        assert disabled == MetalConfig(mlx_device="gpu")
        assert enabled == MetalConfig(
            mlx_device="gpu", turboquant=True, k_quant="q4_0", v_quant="q5_0"
        )

    @pytest.mark.parametrize("field", ["k_quant", "v_quant"])
    @pytest.mark.parametrize("value", ["bogus", ["q4_0"], {}, None])
    @pytest.mark.parametrize("enabled", [False, True])
    def test_invalid_quant_format_leaves_existing_config_unchanged(
        self, field: str, value: object, enabled: bool
    ) -> None:
        config = MetalConfig(
            mlx_device="gpu", turboquant=enabled, k_quant="q5_0", v_quant="q4_0"
        )

        with pytest.raises(ValueError, match=f"Invalid {field}"):
            config.apply_turboquant({"turboquant": True, field: value})

        assert config == MetalConfig(
            mlx_device="gpu", turboquant=enabled, k_quant="q5_0", v_quant="q4_0"
        )

    @pytest.mark.parametrize("value", ["false", "true", 1, None])
    def test_turboquant_non_bool_rejected(self, value: object) -> None:
        config = MetalConfig(mlx_device="gpu")

        with pytest.raises(ValueError, match="turboquant must be true or false"):
            config.apply_turboquant({"turboquant": value})

        assert config.turboquant is False

    @pytest.mark.parametrize(
        "additional_config",
        [
            {"k_quant": "q4_0"},
            {"turboquant": False, "v_quant": "q4_0"},
        ],
    )
    def test_turboquant_quant_keys_require_turboquant(
        self, additional_config: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError, match="turboquant must be true to set"):
            MetalConfig(mlx_device="gpu").apply_turboquant(additional_config)

    def test_text_only_multimodal_mode_is_accepted(self, monkeypatch) -> None:
        monkeypatch.setenv("VLLM_METAL_MULTIMODAL_MODE", "text-only")
        reset_config()
        try:
            assert get_config().multimodal_mode == "text-only"
        finally:
            reset_config()
