# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MetalPlatform.update_block_size_for_backend() and _find_non_ssm_backends().

Tests cover:
1. _find_non_ssm_backends returns MetalBackend with correct kernel block alignment
2. update_block_size_for_backend preserves vLLM base block-size behavior
3. Metal-specific adjustments (block_size multiple of 16 for paged attention)
"""

from unittest.mock import MagicMock, patch

import pytest
from vllm.config import CacheConfig, ModelConfig, ParallelConfig, VllmConfig

from vllm_metal.platform import MetalPlatform


class TestFindNonSsmBackends:
    """Test suite for _find_non_ssm_backends() method."""

    def test_returns_metal_backend_class(self):
        """Test: _find_non_ssm_backends returns only the MetalBackend class."""
        backends = MetalPlatform._find_non_ssm_backends(None)  # type: ignore

        assert [backend.get_name() for backend in backends] == ["METAL_ATTN"]

    def test_metal_backend_kernel_block_sizes(self):
        """Test: MetalBackend returns MultipleOf(16) for kernel block sizes.

        16 is the Metal paged-attention kernel sweet spot: bs=8 gives no
        speedup, bs=32 is ~46% slower TPOT. Advertising MultipleOf(16) lets
        hybrid alignment compute multiples-of-16 for SSM/Mamba page sizes.
        """
        from vllm.v1.attention.backend import MultipleOf

        backend_cls = MetalPlatform._find_non_ssm_backends(None)[0]  # type: ignore
        sizes = backend_cls.get_supported_kernel_block_sizes()

        assert len(sizes) == 1
        assert isinstance(sizes[0], MultipleOf)
        assert sizes[0].base == 16


class TestMetalPreferredBlockSize:
    """Dense models keep the kernels' block size unless the user sets one."""

    @pytest.mark.parametrize(
        ("requested", "expected"), [(None, 16), (64, 64)], ids=["default", "explicit"]
    )
    def test_dense_model_block_size_through_the_upstream_selector(
        self, requested: int | None, expected: int
    ) -> None:
        cache_config = CacheConfig(block_size=requested)
        model_config = MagicMock(spec=ModelConfig)
        model_config.is_hybrid = False
        vllm_config = MagicMock(spec=VllmConfig)
        vllm_config.model_config = model_config
        vllm_config.cache_config = cache_config

        MetalPlatform.update_block_size_for_backend(vllm_config)

        assert cache_config.block_size == expected

    def test_mps_block_pooled_encoder_negotiates_block_size_8(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace

        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
        from vllm.model_executor.models import whisper_causal

        from vllm_metal import envs
        from vllm_metal.pytorch_backend.attention import MPSAttentionBackend
        from vllm_metal.pytorch_backend.bindings import install

        install()
        monkeypatch.setattr(envs, "VLLM_METAL_BACKEND", "mps")
        pooled_backend = (
            whisper_causal.create_whisper_attention_backend_with_block_pooling(
                MPSAttentionBackend, 4
            )
        )

        class _FakeLayer(AttentionLayerBase):
            def __init__(self, backend):
                super().__init__()
                self._backend = backend

            def get_attn_backend(self):
                return self._backend

            def get_kv_cache_config(self, vllm_config):
                raise NotImplementedError

        cache_config = CacheConfig(block_size=None)
        cache_config.block_size = 16
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(is_hybrid=False),
            cache_config=cache_config,
            compilation_config=SimpleNamespace(
                static_forward_context={
                    "encoder.attn": _FakeLayer(pooled_backend),
                    "decoder.attn": _FakeLayer(MPSAttentionBackend),
                }
            ),
        )

        MetalPlatform.update_block_size_for_backend(vllm_config)  # type: ignore[arg-type]

        assert cache_config.block_size == 8


class TestUpdateBlockSizeForBackend:
    """Test suite for update_block_size_for_backend() method."""

    # ========================================================================
    # Fixtures
    # ========================================================================

    @pytest.fixture
    def base_cache_config(self):
        """Create a base CacheConfig mock for testing."""
        cache_config = MagicMock(spec=CacheConfig)
        cache_config.block_size = 16
        cache_config.user_specified_block_size = False
        cache_config.gpu_memory_utilization = 0.9
        cache_config.cache_dtype = "auto"
        cache_config.enable_prefix_caching = False
        cache_config.mamba_block_size = None
        cache_config.mamba_page_size_padded = None
        # MagicMock(spec=CacheConfig) does not synthesize default_factory fields.
        cache_config.kv_cache_dtype_skip_layers = []
        return cache_config

    @pytest.fixture
    def base_model_config(self):
        """Create a base ModelConfig mock for testing."""
        import torch

        model_config = MagicMock(spec=ModelConfig)
        model_config.is_hybrid = True
        model_config.architecture = "Qwen3_5ForCausalLM"
        model_config.dtype = torch.float16
        model_config.max_model_len = 512
        model_config.get_num_kv_heads.return_value = 8
        model_config.get_head_size.return_value = 128
        return model_config

    @pytest.fixture
    def vllm_config(self, base_cache_config, base_model_config):
        """Create a complete VllmConfig for hybrid model testing."""
        parallel_config = MagicMock(spec=ParallelConfig)
        parallel_config.tensor_parallel_size = 1
        parallel_config.pipeline_parallel_size = 1

        config = MagicMock(spec=VllmConfig)
        config.model_config = base_model_config
        config.cache_config = base_cache_config
        config.parallel_config = parallel_config
        return config

    @pytest.fixture
    def stub_super_update(self):
        """Stub vLLM's ``Platform.update_block_size_for_backend`` (the base
        method ``super()`` resolves to). Tests in this suite assert *Metal's*
        wrapping behavior — the warning and the post-super multiple-of-32
        adjustment — not vLLM's internal
        ``_align_hybrid_block_size`` math, which has its own coverage upstream
        and reads ``ModelConfig`` attributes our mocks deliberately don't carry.
        """
        with patch(
            "vllm.platforms.interface.Platform.update_block_size_for_backend"
        ) as m:
            yield m

    # ========================================================================
    # Core Functionality Tests
    # ========================================================================

    def test_preserves_base_block_size_update(self, vllm_config, stub_super_update):
        """Test: wrapper keeps vLLM base implementation as the owner of block size."""

        def _base_update(config):
            config.cache_config.block_size = 64

        stub_super_update.side_effect = _base_update

        with patch("vllm_metal.config.get_config") as mock_get_config:
            mock_metal_config = MagicMock()
            mock_get_config.return_value = mock_metal_config

            MetalPlatform.update_block_size_for_backend(vllm_config)

        assert vllm_config.cache_config.block_size == 64

    def test_non_hybrid_model_uses_base_update_only(
        self, vllm_config, stub_super_update, caplog, monkeypatch
    ):
        """Test: non-hybrid models delegate to vLLM without hybrid warning."""
        import logging

        def _base_update(config):
            config.cache_config.block_size = 64

        stub_super_update.side_effect = _base_update
        vllm_config.model_config.is_hybrid = False
        monkeypatch.setattr(logging.getLogger("vllm_metal"), "propagate", True)

        with patch("vllm_metal.config.get_config") as mock_get_config:
            mock_metal_config = MagicMock()
            mock_get_config.return_value = mock_metal_config

            with caplog.at_level(logging.WARNING, logger="vllm_metal.platform"):
                MetalPlatform.update_block_size_for_backend(vllm_config)

        stub_super_update.assert_called_once_with(vllm_config)
        assert vllm_config.cache_config.block_size == 64
        assert "Hybrid model" not in caplog.text

    def test_model_config_none(self):
        """Test: None model_config returns early without error."""
        cache_config = MagicMock(spec=CacheConfig)
        config = MagicMock(spec=VllmConfig)
        config.model_config = None
        config.cache_config = cache_config

        # Execute (should not raise)
        MetalPlatform.update_block_size_for_backend(config)

    # ========================================================================
    # Metal-Specific Adjustments
    # ========================================================================

    def test_paged_attention_logs_warning(
        self, vllm_config, stub_super_update, caplog, monkeypatch
    ):
        """Test: Hybrid + paged attention emits the block-size-translation warning.

        ``vllm_metal/__init__.py`` sets ``propagate=False`` on the
        ``vllm_metal`` logger so its messages don't double-print through
        vLLM's handler. caplog hooks the root logger via propagation, so we
        re-enable it for this test only (monkeypatch auto-restores after).
        """
        import logging

        # _configure_logging() sets propagate=False on the parent logger so
        # vllm_metal messages don't double-print through vLLM's handler.
        # caplog captures via root propagation, so re-enable for this test.
        monkeypatch.setattr(logging.getLogger("vllm_metal"), "propagate", True)

        with patch("vllm_metal.config.get_config") as mock_get_config:
            mock_metal_config = MagicMock()
            mock_get_config.return_value = mock_metal_config

            with caplog.at_level(logging.WARNING, logger="vllm_metal.platform"):
                MetalPlatform.update_block_size_for_backend(vllm_config)

            assert "Hybrid model" in caplog.text
            assert "paged attention" in caplog.text
