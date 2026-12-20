# SPDX-License-Identifier: Apache-2.0
"""Configuration for vLLM Metal plugin via environment variables."""

from dataclasses import dataclass, replace
from typing import Any, Literal, cast

import vllm_metal.envs as envs

# Per-runner DSpark weight conversion, selected through additional_config.
DSPARK_DRAFT_QUANTIZATION_KEY = "dspark_draft_quantization"
DSPARK_DRAFT_QUANTIZATION_Q4 = "q4"
DSPARK_Q4_GROUP_SIZE = 64

TURBOQUANT_DEFAULT_K_QUANT = "q8_0"
TURBOQUANT_DEFAULT_V_QUANT = "q3_0"

# Valid key quantization types for TurboQuant (mirrors QUANT_PARAMS in turboquant.py).
# Kept here as a plain set so config can be imported without MLX.
TURBOQUANT_VALID_K_QUANTS: frozenset[str] = frozenset(
    {"q8_0", "int8", "uint8", "q5_0", "q4_0", "int4", "uint4", "int2", "uint2"}
)

# Valid value quantization types for TurboQuant.
# V uses Lloyd-Max quantization with FWHT rotation.
TURBOQUANT_VALID_V_QUANTS: frozenset[str] = frozenset(
    {"q2_0", "q3_0", "q4_0", "q5_0", "q8_0"}
)

MultimodalMode = Literal["auto", "multimodal-native", "text-only"]
VALID_MULTIMODAL_MODES: frozenset[MultimodalMode] = frozenset(
    cast(tuple[MultimodalMode, ...], envs.MULTIMODAL_MODES)
)


@dataclass
class MetalConfig:
    """Configuration for vLLM Metal plugin."""

    mlx_device: Literal["gpu", "cpu"]
    multimodal_mode: MultimodalMode = "auto"
    turboquant: bool = False  # Enable TurboQuant KV cache compression
    k_quant: str = (
        TURBOQUANT_DEFAULT_K_QUANT  # Key quant: q8_0, q4_0, int8, uint8, etc.
    )
    v_quant: str = (
        TURBOQUANT_DEFAULT_V_QUANT  # Value quant: q2_0, q3_0, q4_0, q5_0 (Lloyd-Max)
    )

    def __post_init__(self) -> None:
        if self.multimodal_mode not in VALID_MULTIMODAL_MODES:
            available = ", ".join(sorted(VALID_MULTIMODAL_MODES))
            raise ValueError(
                f"Invalid VLLM_METAL_MULTIMODAL_MODE={self.multimodal_mode!r}. "
                f"Available modes: {available}."
            )

        self._validate_turboquant()

    def _validate_turboquant(self) -> None:
        """Validate enabled TurboQuant formats."""
        if not self.turboquant:
            return
        for field, quant_type, supported_types in (
            ("k_quant", self.k_quant, TURBOQUANT_VALID_K_QUANTS),
            ("v_quant", self.v_quant, TURBOQUANT_VALID_V_QUANTS),
        ):
            if not isinstance(quant_type, str) or quant_type not in supported_types:
                available = ", ".join(sorted(supported_types))
                raise ValueError(
                    f"Invalid {field}={quant_type!r}. "
                    f"Available quantization types: {available}"
                )

    def with_turboquant(self, additional_config: object) -> "MetalConfig":
        """Return a copy with validated TurboQuant options (or defaults)."""
        if not isinstance(additional_config, dict):
            return replace(
                self,
                turboquant=False,
                k_quant=TURBOQUANT_DEFAULT_K_QUANT,
                v_quant=TURBOQUANT_DEFAULT_V_QUANT,
            )
        turboquant = additional_config.get("turboquant", False)
        if not isinstance(turboquant, bool):
            raise ValueError(f"turboquant must be true or false, got {turboquant!r}")
        if not turboquant:
            quant_keys = [k for k in ("k_quant", "v_quant") if k in additional_config]
            if quant_keys:
                raise ValueError(
                    f"turboquant must be true to set {' and '.join(quant_keys)}, e.g. "
                    '--additional-config \'{"turboquant": true, "k_quant": "q4_0"}\''
                )
            return replace(
                self,
                turboquant=False,
                k_quant=TURBOQUANT_DEFAULT_K_QUANT,
                v_quant=TURBOQUANT_DEFAULT_V_QUANT,
            )
        return replace(
            self,
            turboquant=True,
            k_quant=additional_config.get("k_quant", TURBOQUANT_DEFAULT_K_QUANT),
            v_quant=additional_config.get("v_quant", TURBOQUANT_DEFAULT_V_QUANT),
        )

    def apply_turboquant(self, additional_config: object) -> bool:
        """Apply valid TurboQuant options (resetting defaults if disabled)."""
        validated = self.with_turboquant(additional_config)
        self.turboquant = validated.turboquant
        self.k_quant = validated.k_quant
        self.v_quant = validated.v_quant
        return self.turboquant

    @classmethod
    def from_env(cls) -> "MetalConfig":
        """Load configuration from environment variables."""
        # TurboQuant config is set via --additional-config, not env vars.
        # See MetalPlatform.check_and_update_config() for how it's applied.
        return cls(
            mlx_device=envs.VLLM_MLX_DEVICE,  # type: ignore[arg-type]
            multimodal_mode=envs.VLLM_METAL_MULTIMODAL_MODE,  # type: ignore[arg-type]
        )


def moe_expert_cache_bytes(additional_config: Any) -> int:
    """Read ``{"moe_expert_offload": {"cache_gb": <float>}}`` from --additional-config."""
    if not isinstance(additional_config, dict):
        return 0
    options = additional_config.get("moe_expert_offload")
    if options is None:
        return 0
    if not isinstance(options, dict) or set(options) != {"cache_gb"}:
        raise ValueError(
            "moe_expert_offload takes exactly one key, cache_gb, e.g. "
            '--additional-config \'{"moe_expert_offload": {"cache_gb": 2}}\''
        )
    cache_gb = options["cache_gb"]
    if isinstance(cache_gb, bool) or not isinstance(cache_gb, int | float):
        raise ValueError(
            f"moe_expert_offload.cache_gb must be a number, got {cache_gb!r}"
        )
    if cache_gb <= 0:
        raise ValueError(
            f"moe_expert_offload.cache_gb must be positive, got {cache_gb!r}"
        )
    return int(cache_gb * 2**30)


# Global config instance
_config: MetalConfig | None = None


def get_config() -> MetalConfig:
    """Get the global Metal configuration."""
    global _config
    if _config is None:
        _config = MetalConfig.from_env()
    return _config


def reset_config() -> None:
    """Reset the global config (useful for testing)."""
    global _config
    _config = None
