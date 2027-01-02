# SPDX-License-Identifier: Apache-2.0
"""GGUF model-family adapter: the single owner of GGUF name and scope policy.

``GGUFModelAdapter`` owns everything the loader must not inline: the arch
allowlist, the out-of-scope tensor markers, the global-tensor name overrides, the
skip set, architecture normalization and enum resolution, the per-tensor
translation from a GGUF name to a live MLX module-parameter path, and the
per-arch weight-layout policy (which tensors llama.cpp stores merged, split per
layer, or in another row, column or value layout, and how to undo it).

The name map combines two sources (see ``codex/GGUF_PR3_DESIGN.md`` §6): a small
static override for the global tensors whose MLX target may be absent from a tied
skeleton (``output`` -> ``lm_head``), and a live-derived map built by inverting
``gguf.get_tensor_name_map`` over the freshly built model's own parameter names,
or the arch's own table where that map cannot name them.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, cast

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


class GGUFLoadError(RuntimeError):
    """Raised when a GGUF checkpoint cannot be loaded through the MLX path."""


class GGUFPlainTransform(Protocol):
    """Undo how llama.cpp stores a plain tensor relative to its live parameter."""

    def source_shapes(
        self, model_shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        """The shapes the file may store a parameter of ``model_shape`` in."""
        ...

    def apply(self, source: mx.array) -> mx.array:
        """Map a shape-checked source tensor into the live parameter's layout."""
        ...


class _SqueezedUnitAxis:
    """The file squeezes a conv kernel ``(C, K, 1)`` to ``(C, K)``."""

    def source_shapes(
        self, model_shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        return (model_shape[:-1],)

    def apply(self, source: mx.array) -> mx.array:
        return mx.expand_dims(source, -1)


class _NegatedExp:
    """The file stores ``-exp(x)`` (llama.cpp's ``ssm_a = -exp(A_log)``)."""

    def source_shapes(
        self, model_shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        return (model_shape,)

    def apply(self, source: mx.array) -> mx.array:
        return mx.log(-source)


class _ShiftedByOne:
    """The file stores ``x + 1`` (llama.cpp folds Gemma's ``1 + weight`` norm)."""

    def source_shapes(
        self, model_shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        return (model_shape,)

    def apply(self, source: mx.array) -> mx.array:
        return source - 1


class _SqueezedLeadingUnitAxis:
    """The file may squeeze a ``(1, n)`` weight to ``(n,)`` (llama-quantize does)."""

    def source_shapes(
        self, model_shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        return (model_shape[1:], model_shape)

    def apply(self, source: mx.array) -> mx.array:
        return source.reshape(1, -1)


class _Transposed:
    """The file stores the matrix transposed."""

    def source_shapes(
        self, model_shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        return (model_shape[::-1],)

    def apply(self, source: mx.array) -> mx.array:
        return source.T


class _ReversedTaps:
    """The file stores a ``(taps, C)`` kernel as ``(C, taps)``, last tap first."""

    def source_shapes(
        self, model_shape: tuple[int, ...]
    ) -> tuple[tuple[int, ...], ...]:
        return (model_shape[::-1],)

    def apply(self, source: mx.array) -> mx.array:
        return source.T[::-1]


@dataclass(frozen=True)
class GGUFArchSpec:
    """How llama.cpp stores one supported GGUF arch relative to its MLX model."""

    # Config model_types (besides the arch name) that llama.cpp converts here.
    config_model_types: frozenset[str] = frozenset()
    # Out-of-scope substrings this arch's own tensors carry.
    admitted_substrings: frozenset[str] = frozenset()
    # Live parameter-path segment -> the name llama.cpp converts it under.
    param_aliases: Mapping[str, str] = field(default_factory=dict)
    # Per-layer GGUF tensor -> how llama.cpp changed its layout or values.
    layer_transforms: Mapping[str, GGUFPlainTransform] = field(default_factory=dict)
    # Global GGUF tensor -> how llama.cpp changed its layout or values.
    global_transforms: Mapping[str, GGUFPlainTransform] = field(default_factory=dict)
    # q/k rows stored in llama.cpp's interleaved RoPE layout.
    rope_permuted_qk: bool = False
    # Gated DeltaNet V heads tiled across the K heads instead of grouped.
    tiled_v_heads: bool = False
    # Per-layer tensor llama.cpp merges from others -> those tensors, in row order.
    merged_tensors: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # MTP blocks appended after the decoder, which mlx-lm has no module for.
    appended_mtp_blocks: bool = False
    # token_embd cut to the tokenizer's tokens, so config vocab_size can exceed it.
    trimmed_vocab: bool = False
    # Config flag marking an MoE variant that shares this arch and model_type.
    moe_config_flag: str | None = None
    # Arch verified to apply Prism Hadamard-folded weights on all linear paths.
    hadamard_weights: bool = False
    # Live parameter -> GGUF tensor, used instead of the gguf name map; layer
    # entries drop the ``model.layers.N.`` and ``blk.N.`` prefixes.
    param_to_gguf: Mapping[str, str] = field(default_factory=dict)
    # Key of ``param_to_gguf`` -> its layout change (two keys can share a GGUF name).
    param_transforms: Mapping[str, GGUFPlainTransform] = field(default_factory=dict)
    # Per-layer GGUF tensors with no live parameter (llama.cpp synthesizes them).
    skipped_layer_tensors: frozenset[str] = frozenset()


@dataclass(frozen=True)
class GGUFMergedParts:
    """The tensors llama.cpp stacked into one merged GGUF tensor."""

    # Each part's GGUF name and row count, in row order.
    parts: tuple[tuple[str, int], ...]
    in_features: int
    # Set for MoE expert stacks, whose rows merge per expert.
    num_experts: int | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        """The merged tensor's logical ``([experts,] rows, in)``."""
        rows = (sum(rows for _, rows in self.parts), self.in_features)
        return rows if self.num_experts is None else (self.num_experts, *rows)

    def row_slices(self) -> Iterator[tuple[str, slice]]:
        """Each part's GGUF name and its rows in the merged tensor."""
        start = 0
        for name, rows in self.parts:
            yield name, slice(start, start + rows)
            start += rows


class GGUFModelAdapter:
    """Own GGUF name/scope policy: translate tensor names to live MLX
    parameter paths, and the per-arch weight-layout policy (which tensors need
    llama.cpp's merge, per-layer split, row, column or value layout undone, and the
    parts, index or transform)."""

    # mlx-vlm's Inkling 2 parameter -> llama.cpp's INKLING2_LOOP tensor
    # (gguf-py/gguf/constants.py); no gguf release has the arch, and llama.cpp
    # maps the checkpoint's names, which mlx-vlm renames.
    _INKLING2_LOOP_PARAM_TO_GGUF: Mapping[str, str] = {
        "model.embed_norm.weight": "token_embd_norm.weight",
        "model.final_input.query": "output_res_query.weight",
        "model.message_queries": "loop_msg_query.weight",
        "input_layernorm.weight": "attn_norm.weight",
        "q_input_layernorm.weight": "attn_q_inp_norm.weight",
        "k_input_layernorm.weight": "attn_k_inp_norm.weight",
        "v_input_layernorm.weight": "attn_v_inp_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "attention_input.query": "attn_res_query.weight",
        "mlp_input.query": "ffn_res_query.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.gate_proj.weight": "attn_gate.weight",
        "self_attn.r_proj.weight": "attn_rel.weight",
        "self_attn.sink_proj.weight": "attn_sink_proj.weight",
        "self_attn.q_scale": "attn_q_clip.weight",
        "self_attn.rel_scale": "attn_rel_clip.weight",
        "self_attn.rel_proj": "attn_rel_bias.weight",
        "self_attn.k_sconv.conv.weight": "attn_k_conv.weight",
        "self_attn.k_sconv.static_weight": "attn_k_conv.weight",
        "self_attn.k_sconv.weight_proj.weight": "attn_k_conv_proj.weight",
        "self_attn.v_sconv.conv.weight": "attn_v_conv.weight",
        "self_attn.v_sconv.static_weight": "attn_v_conv.weight",
        "self_attn.v_sconv.weight_proj.weight": "attn_v_conv_proj.weight",
        "attn_sconv.conv.weight": "attn_post_conv.weight",
        "mlp_sconv.conv.weight": "ffn_post_conv.weight",
        "mlp.gate_weight": "ffn_gate_inp.weight",
        "mlp.e_score_correction_bias": "exp_probs_b.bias",
        "mlp.switch_mlp.gate_proj.weight": "ffn_gate_exps.weight",
        "mlp.switch_mlp.up_proj.weight": "ffn_up_exps.weight",
        "mlp.switch_mlp.down_proj.weight": "ffn_down_exps.weight",
        "controllers.attn.down_weight": "loop_q_ctrl_down.weight",
        "controllers.attn.gain_weight": "loop_q_ctrl_gain.weight",
        "controllers.attn.forget_weight": "loop_q_ctrl_forget.weight",
        "controllers.k.down_weight": "loop_k_ctrl_down.weight",
        "controllers.k.gain_weight": "loop_k_ctrl_gain.weight",
        "controllers.k.forget_weight": "loop_k_ctrl_forget.weight",
        "controllers.v.down_weight": "loop_v_ctrl_down.weight",
        "controllers.v.gain_weight": "loop_v_ctrl_gain.weight",
        "controllers.v.forget_weight": "loop_v_ctrl_forget.weight",
        "controllers.mlp.down_weight": "loop_ffn_ctrl_down.weight",
        "controllers.mlp.gain_weight": "loop_ffn_ctrl_gain.weight",
        "controllers.mlp.forget_weight": "loop_ffn_ctrl_forget.weight",
    }

    # gguf-py releases predate llama.cpp's muse-glimmer arch, so mlx-vlm's Muse
    # Glimmer language model maps onto the tensor names
    # conversion/muse_glimmer.py writes (gguf-py MODEL_TENSOR names).
    _MUSE_GLIMMER_PARAM_TO_GGUF: Mapping[str, str] = {
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.gate_proj.weight": "attn_gate.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "post_attention_norm.weight",
        "pre_feedforward_layernorm.weight": "ffn_norm.weight",
        "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
    }

    # Archs this loader is verified against, each with every rule it needs. The
    # scope guard is an allowlist (default-deny), so an untested arch is never
    # silently admitted. MistralForCausalLM converts under llama; a .gguf
    # declaring a raw "mistral" or "qwen3_5" arch is not a llama.cpp product.
    _ARCH_SPECS: Mapping[str, GGUFArchSpec] = {
        "qwen2": GGUFArchSpec(),
        "qwen3": GGUFArchSpec(hadamard_weights=True),
        "llama": GGUFArchSpec(
            config_model_types=frozenset({"mistral"}),
            rope_permuted_qk=True,
            hadamard_weights=True,
        ),
        # conversion/muse_glimmer.py adds 1 to the four centered layer norms
        # and un-permutes Q/K into llama.cpp's interleaved RoPE layout. It also
        # synthesizes QK-norm weights that absorb qk_scale_factor; mlx-vlm's
        # port applies the weightless QK norm and query scale itself.
        "muse_glimmer": GGUFArchSpec(
            layer_transforms={
                "attn_norm.weight": _ShiftedByOne(),
                "post_attention_norm.weight": _ShiftedByOne(),
                "ffn_norm.weight": _ShiftedByOne(),
                "post_ffw_norm.weight": _ShiftedByOne(),
            },
            rope_permuted_qk=True,
            skipped_layer_tensors=frozenset(
                {"attn_q_norm.weight", "attn_k_norm.weight"}
            ),
            param_to_gguf=_MUSE_GLIMMER_PARAM_TO_GGUF,
        ),
        "qwen35": GGUFArchSpec(
            config_model_types=frozenset({"qwen3_5"}),
            admitted_substrings=frozenset({"attn_qkv", "ssm_"}),
            param_aliases={"dt_bias": "dt_proj.bias"},
            layer_transforms={
                "ssm_a": _NegatedExp(),
                "ssm_conv1d.weight": _SqueezedUnitAxis(),
            },
            tiled_v_heads=True,
            # llama.cpp's Qwen3_5TextModel._SHARED_INPUT_MERGES (conversion/qwen.py).
            merged_tensors={
                "attn_qkv_gate.weight": ("attn_qkv.weight", "attn_gate.weight"),
                "ssm_beta_alpha.weight": ("ssm_beta.weight", "ssm_alpha.weight"),
            },
            appended_mtp_blocks=True,
            hadamard_weights=True,
        ),
        "gemma3": GGUFArchSpec(
            config_model_types=frozenset({"gemma3_text"}),
            layer_transforms={
                "attn_norm.weight": _ShiftedByOne(),
                "attn_q_norm.weight": _ShiftedByOne(),
                "attn_k_norm.weight": _ShiftedByOne(),
                "post_attention_norm.weight": _ShiftedByOne(),
                "ffn_norm.weight": _ShiftedByOne(),
                "post_ffw_norm.weight": _ShiftedByOne(),
            },
            global_transforms={"output_norm.weight": _ShiftedByOne()},
            trimmed_vocab=True,
        ),
        "qwen35moe": GGUFArchSpec(
            config_model_types=frozenset({"qwen3_5_moe"}),
            admitted_substrings=frozenset(
                {"attn_qkv", "ssm_", "_exps", "ffn_gate_inp"}
            ),
            param_aliases={"dt_bias": "dt_proj.bias", "switch_mlp": "experts"},
            layer_transforms={
                "ssm_a": _NegatedExp(),
                "ssm_conv1d.weight": _SqueezedUnitAxis(),
                "ffn_gate_inp_shexp.weight": _SqueezedLeadingUnitAxis(),
            },
            tiled_v_heads=True,
            appended_mtp_blocks=True,
            hadamard_weights=True,
        ),
        # llama.cpp adds ".weight" when naming mlx-lm's layer_scalar.
        "gemma4": GGUFArchSpec(
            config_model_types=frozenset({"gemma4_text", "gemma4_unified"}),
            param_aliases={"layer_scalar": "layer_scalar.weight"},
            moe_config_flag="enable_moe_block",
        ),
        "qwen3moe": GGUFArchSpec(
            config_model_types=frozenset({"qwen3_moe"}),
            admitted_substrings=frozenset({"_exps", "ffn_gate_inp"}),
            param_aliases={"switch_mlp": "experts"},
            hadamard_weights=True,
        ),
        # llama.cpp's Inkling2Model.modify_tensors (conversion/inkling2.py) writes
        # each expert's w13 as gate rows then up rows and a global layer's static
        # kernel as flip(0).T.
        "inkling2_loop": GGUFArchSpec(
            admitted_substrings=frozenset({"_exps", "gate_up_exps", "ffn_gate_inp"}),
            merged_tensors={
                "ffn_gate_up_exps.weight": (
                    "ffn_gate_exps.weight",
                    "ffn_up_exps.weight",
                )
            },
            param_to_gguf=_INKLING2_LOOP_PARAM_TO_GGUF,
            param_transforms={
                "self_attn.rel_proj": _Transposed(),
                "self_attn.k_sconv.conv.weight": _SqueezedUnitAxis(),
                "self_attn.k_sconv.static_weight": _ReversedTaps(),
                "self_attn.v_sconv.conv.weight": _SqueezedUnitAxis(),
                "self_attn.v_sconv.static_weight": _ReversedTaps(),
                "attn_sconv.conv.weight": _SqueezedUnitAxis(),
                "mlp_sconv.conv.weight": _SqueezedUnitAxis(),
            },
        ),
    }

    SUPPORTED_ARCHS = frozenset(_ARCH_SPECS)
    HADAMARD_ARCHS = frozenset(
        arch for arch, spec in _ARCH_SPECS.items() if spec.hadamard_weights
    )

    # Substrings flagging an out-of-scope tensor: fused QKV, SSM/Mamba, MoE
    # experts + router, fused gate/up experts, vision/mmproj. Defense in depth
    # behind the arch allowlist; an arch admits only the markers its own decoder
    # tensors carry.
    # ``ffn_gate_inp`` is the MoE router: llama-family MoE (e.g. Mixtral) declares
    # general.architecture "llama", so its expert tensors (caught by ``_exps``)
    # and router (this) are reachable once "llama" is admitted.
    OUT_OF_SCOPE_TENSOR_SUBSTRINGS = (
        "attn_qkv",
        "ssm_",
        "_exps",
        "gate_up_exps",
        "ffn_gate_inp",
        "mmproj",
        "mm.",
        "v.blk",
        "v.patch",
    )

    # GGUF globals whose MLX target has no live parameter to invert from on a tied
    # model (``output`` -> ``lm_head``), so they translate independently of the
    # live parameter tree. The only load-bearing override for every supported arch.
    _STATIC_GLOBAL_OVERRIDE = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    }

    # GGUF tensors with no MLX counterpart (precomputed buffers MLX recreates).
    _KNOWN_SKIP = frozenset({"rope_freqs.weight"})

    def __init__(
        self,
        *,
        translation_map: dict[str, str | None],
        permute_index: dict[str, mx.array] | None = None,
        column_index: dict[str, mx.array] | None = None,
        plain_transforms: dict[str, GGUFPlainTransform] | None = None,
        merged_parts: dict[str, GGUFMergedParts] | None = None,
        split_parts: dict[str, tuple[str, int]] | None = None,
    ) -> None:
        self._translation_map = translation_map
        self._permute_index = permute_index or {}
        self._column_index = column_index or {}
        self._plain_transforms = plain_transforms or {}
        self._merged_parts = merged_parts or {}
        self._split_parts = split_parts or {}

    def translate(self, gguf_name: str) -> str | None:
        """Return the live MLX parameter path for a GGUF tensor name."""
        if gguf_name not in self._translation_map:
            raise GGUFLoadError(f"Unmapped GGUF tensor {gguf_name!r}.")
        return self._translation_map[gguf_name]

    def row_permute_index(self, gguf_name: str) -> mx.array | None:
        """Row index that undoes llama.cpp's stored row order, or ``None``.

        A plain table lookup, like :meth:`translate`; the loader applies it to
        the tensor, quantized or plain, and to its bias.
        """
        return self._permute_index.get(gguf_name)

    def column_permute_index(self, gguf_name: str) -> mx.array | None:
        """Input-column index ``c`` with live weight ``stored[:, c]``, or ``None``."""
        return self._column_index.get(gguf_name)

    def plain_transform(self, gguf_name: str) -> GGUFPlainTransform | None:
        """How llama.cpp changed a plain tensor's layout or values, or ``None``."""
        return self._plain_transforms.get(gguf_name)

    def merged_parts(self, gguf_name: str) -> GGUFMergedParts | None:
        """The parts llama.cpp stacked into a merged tensor, or ``None``."""
        return self._merged_parts.get(gguf_name)

    def split_part(self, gguf_name: str) -> tuple[str, int] | None:
        """The tensor llama.cpp split this per-layer part from, and its row, or
        ``None``."""
        return self._split_parts.get(gguf_name)

    @classmethod
    def resolve_arch(cls, *, gguf_arch: str, config_model_type: str) -> str:
        """Normalize, allowlist-gate, and cross-check the GGUF vs config arch.

        The .gguf is the source of truth for its own architecture; reject anything
        outside the allowlist, then require the companion config to describe the
        same model. Returns the canonical arch for ``from_model``.
        """
        arch = cls._normalize_arch(gguf_arch)
        if arch not in cls.SUPPORTED_ARCHS:
            raise GGUFLoadError(
                f"Architecture {arch!r} is not supported; the GGUF loader "
                f"supports {sorted(cls.SUPPORTED_ARCHS)}."
            )
        config_arch = cls._config_model_type_to_gguf_arch(config_model_type)
        if arch != config_arch:
            raise GGUFLoadError(
                f"GGUF architecture {arch!r} does not match config model_type "
                f"{config_model_type!r} (maps to GGUF arch {config_arch!r}); "
                "the .gguf and config_dir describe different models."
            )
        return arch

    @classmethod
    def validate_config(cls, config: Mapping[str, Any]) -> None:
        """Reject a config the loader rejects for every .gguf, before a download."""
        config_model_type = str(config.get("model_type", ""))
        config_arch = cls._config_model_type_to_gguf_arch(config_model_type)
        if config_arch not in cls.SUPPORTED_ARCHS:
            raise GGUFLoadError(
                f"Config model_type {config_model_type!r} is not supported; the "
                f"GGUF loader supports {sorted(cls.SUPPORTED_ARCHS)}."
            )
        # The MoE files of a dense arch fail preflight on their expert tensors.
        flag = cls._ARCH_SPECS[config_arch].moe_config_flag
        text_config = config.get("text_config")
        if flag is not None and (
            config.get(flag)
            or (isinstance(text_config, Mapping) and text_config.get(flag))
        ):
            raise GGUFLoadError(
                f"Config {flag}=true marks an MoE {config_arch!r} checkpoint; the "
                f"GGUF loader supports {config_arch!r} dense checkpoints only."
            )

    @classmethod
    def is_out_of_scope_tensor(cls, gguf_name: str, arch: str) -> bool:
        """Whether ``gguf_name`` has an out-of-scope substring ``arch`` does not admit."""
        admitted = cls._ARCH_SPECS[arch].admitted_substrings
        return any(
            substring in gguf_name
            for substring in cls.OUT_OF_SCOPE_TENSOR_SUBSTRINGS
            if substring not in admitted
        )

    @classmethod
    def trimmed_vocab_arch(cls, config_model_type: str) -> str | None:
        """The GGUF arch of a trimmed-vocab family, or ``None`` for any other config."""
        arch = cls._config_model_type_to_gguf_arch(config_model_type)
        spec = cls._ARCH_SPECS.get(arch)
        return arch if spec is not None and spec.trimmed_vocab else None

    @classmethod
    def vocab_overrides(
        cls, config: dict[str, Any], *, arch: str, embedding_rows: int | None
    ) -> dict[str, Any]:
        """Config values that set ``vocab_size`` to the file's embedding rows.

        Only a trimmed-vocab arch needs them, as vllm-gguf-plugin does; the text
        config gets the value too when the config has one.
        """
        if not cls._ARCH_SPECS[arch].trimmed_vocab or embedding_rows is None:
            return {}
        overrides: dict[str, Any] = {"vocab_size": embedding_rows}
        if isinstance(config.get("text_config"), dict):
            overrides["text_config"] = {"vocab_size": embedding_rows}
        return overrides

    @classmethod
    def skeleton_config(
        cls, config: dict[str, Any], *, arch: str, embedding_rows: int | None
    ) -> dict[str, Any]:
        """Return the config to build ``arch``'s skeleton from."""
        overrides = cls.vocab_overrides(
            config, arch=arch, embedding_rows=embedding_rows
        )
        skeleton = {**config, **overrides}
        if "text_config" in overrides:
            skeleton["text_config"] = {
                **config["text_config"],
                **overrides["text_config"],
            }
        return skeleton

    @staticmethod
    def text_model(model: nn.Module) -> nn.Module:
        """Return the text model a GGUF fills (``language_model`` when wrapped)."""
        return model.language_model if hasattr(model, "language_model") else model

    @classmethod
    def from_model(
        cls,
        model: nn.Module,
        *,
        gguf: Any,
        arch: str,
        num_hidden_layers: int,
        nextn_predict_layers: int,
        folded_weight_names: frozenset[str] = frozenset(),
        gdn_v_grouped: bool = False,
    ) -> GGUFModelAdapter:
        """Build the reverse map from ``model``'s live parameter names.

        Enumerates the live model's parameter names so every translated path is a
        real attribute path on the freshly built skeleton (including any family
        prefix), then maps each to its GGUF name via the ``gguf`` package, or via
        the arch's ``param_to_gguf`` table. The ``nextn_predict_layers`` MTP blocks
        after the decoder are skipped.
        """
        spec = cls._ARCH_SPECS[arch]
        arch_enum = cls._resolve_arch_enum(gguf, arch)
        reverse: dict[str, str] = {}
        table_transforms: dict[str, GGUFPlainTransform] = {}
        params = cast("list[tuple[str, Any]]", tree_flatten(model.parameters()))
        checkpoint_prefix = "model.language_model."
        nested_qwen = arch in {"qwen35", "qwen35moe"} and any(
            name.startswith(checkpoint_prefix) for name, _ in params
        )
        if spec.param_to_gguf:
            for mlx_name, _ in params:
                key, prefix = cls._table_key(mlx_name)
                if key not in spec.param_to_gguf:
                    continue
                gguf_name = prefix + spec.param_to_gguf[key]
                reverse[gguf_name] = mlx_name
                if key in spec.param_transforms:
                    table_transforms[gguf_name] = spec.param_transforms[key]
        else:
            if arch_enum is None:  # pragma: no cover - archs without a table resolve
                raise GGUFLoadError(f"Unknown GGUF architecture {arch!r}.")
            name_map = gguf.get_tensor_name_map(arch_enum, num_hidden_layers)
            for mlx_name, _ in params:
                lookup_name = mlx_name
                if nested_qwen and mlx_name.startswith(checkpoint_prefix):
                    lookup_name = "model." + mlx_name.removeprefix(checkpoint_prefix)
                gguf_name = name_map.get_name(
                    cls._converted_name(lookup_name, spec),
                    try_suffixes=(".weight", ".bias"),
                )
                if gguf_name is not None:
                    reverse.setdefault(gguf_name, mlx_name)
        if not reverse:
            raise GGUFLoadError(
                f"Empty GGUF->MLX name map for arch {arch!r} "
                f"({num_hidden_layers} layers); cannot map any weight."
            )
        translation_map: dict[str, str | None] = dict(reverse)
        for name, path in cls._STATIC_GLOBAL_OVERRIDE.items():
            if not nested_qwen or name not in translation_map:
                translation_map[name] = path
        for name in cls._KNOWN_SKIP:
            translation_map[name] = None
        for layer in range(num_hidden_layers):
            for tensor in spec.skipped_layer_tensors:
                translation_map[f"blk.{layer}.{tensor}"] = None
        if spec.appended_mtp_blocks:
            for name in cls._nextn_block_names(
                gguf, arch_enum, num_hidden_layers, nextn_predict_layers
            ):
                translation_map[name] = None
        if arch == "gemma4":
            # Some exports retain unused weights on layers that reuse earlier KV.
            first_shared_layer = num_hidden_layers - model.args.num_kv_shared_layers
            kv_tensors = (
                gguf.MODEL_TENSOR.ATTN_K,
                gguf.MODEL_TENSOR.ATTN_V,
                gguf.MODEL_TENSOR.ATTN_K_NORM,
            )
            for bid in range(first_shared_layer, num_hidden_layers):
                for kind in kv_tensors:
                    name = gguf.TENSOR_NAMES[kind].format(bid=bid)
                    translation_map.setdefault(f"{name}.weight", None)
        split_parts: dict[str, tuple[str, int]] = {}
        if arch == "inkling2_loop":
            # llama.cpp's Inkling2LoopModel.modify_tensors splits the cross-pass
            # queries into one tensor per loop core layer, in the parameter's row order.
            loop_config = model.config.loop_config
            for bid in range(loop_config.core_start, loop_config.core_end):
                split_parts[f"blk.{bid}.loop_msg_query.weight"] = (
                    "loop_msg_query.weight",
                    bid - loop_config.core_start,
                )
        v_head_rows, v_head_columns = (
            cls._build_v_head_index(
                model,
                folded_weight_names=folded_weight_names,
                gdn_v_grouped=gdn_v_grouped,
            )
            if spec.tiled_v_heads
            else ({}, {})
        )
        rope_rows = (
            cls._build_permute_index(model, num_hidden_layers)
            if spec.rope_permuted_qk
            else {}
        )
        return cls(
            translation_map=translation_map,
            permute_index={**rope_rows, **v_head_rows},
            column_index=v_head_columns,
            plain_transforms={
                **spec.global_transforms,
                **{
                    f"blk.{i}.{tensor}": transform
                    for i in range(num_hidden_layers)
                    for tensor, transform in spec.layer_transforms.items()
                },
                **table_transforms,
            },
            merged_parts=cls._build_merged_parts(
                spec, reverse, dict(params), num_hidden_layers
            ),
            split_parts=split_parts,
        )

    @staticmethod
    def _table_key(mlx_name: str) -> tuple[str, str]:
        """``mlx_name``'s key in a ``param_to_gguf`` table, and its GGUF prefix."""
        if not mlx_name.startswith("model.layers."):
            return mlx_name, ""
        layer, _, leaf = mlx_name.removeprefix("model.layers.").partition(".")
        return leaf, f"blk.{layer}."

    @staticmethod
    def _build_merged_parts(
        spec: GGUFArchSpec,
        reverse: Mapping[str, str],
        live: Mapping[str, mx.array],
        num_hidden_layers: int,
    ) -> dict[str, GGUFMergedParts]:
        """Map each merged tensor's parts onto the live MLX weights.

        A layer gets an entry only where every part is live, as llama.cpp merges
        only the layers that own them (qwen35's Gated DeltaNet ones). Expert stacks
        ``(experts, rows, in)`` merge their rows per expert.
        """
        merged_parts: dict[str, GGUFMergedParts] = {}
        for i in range(num_hidden_layers):
            for merged, parts in spec.merged_tensors.items():
                names = [f"blk.{i}.{part}" for part in parts]
                if not all(name in reverse for name in names):
                    continue
                shapes = [live[reverse[name]].shape for name in names]
                merged_parts[f"blk.{i}.{merged}"] = GGUFMergedParts(
                    parts=tuple(
                        (name, shape[-2])
                        for name, shape in zip(names, shapes, strict=True)
                    ),
                    in_features=shapes[0][-1],
                    num_experts=shapes[0][0] if len(shapes[0]) == 3 else None,
                )
        return merged_parts

    @classmethod
    def _build_permute_index(
        cls, model: nn.Module, num_hidden_layers: int
    ) -> dict[str, mx.array]:
        """Precompute the RoPE row-permutation index per q/k GGUF tensor name.

        The index reorders each head's interleaved pairs back to the HF half-split.
        ``out_features`` is read off the BUILT q/k projections (whose head_dim is
        already resolved), not ``args.head_dim`` which stays ``None`` when the
        config omits it (the #449 omitted-default trap). llama.cpp permutes both
        the q/k weight AND its bias, so the same index covers ``.bias``.
        """
        args = model.args
        attn = model.model.layers[0].self_attn
        idx_q = cls._rope_permute_index(
            attn.q_proj.weight.shape[0], args.num_attention_heads
        )
        idx_k = cls._rope_permute_index(
            attn.k_proj.weight.shape[0], args.num_key_value_heads
        )
        permute_index: dict[str, mx.array] = {}
        for i in range(num_hidden_layers):
            for suffix, idx in ((".weight", idx_q), (".bias", idx_q)):
                permute_index[f"blk.{i}.attn_q{suffix}"] = idx
            for suffix, idx in ((".weight", idx_k), (".bias", idx_k)):
                permute_index[f"blk.{i}.attn_k{suffix}"] = idx
        return permute_index

    @classmethod
    def _build_v_head_index(
        cls,
        model: nn.Module,
        *,
        folded_weight_names: frozenset[str] = frozenset(),
        gdn_v_grouped: bool = False,
    ) -> tuple[dict[str, mx.array], dict[str, mx.array]]:
        """Precompute the rows and ``ssm_out`` columns that regroup tiled V heads.

        Head counts and dims are read off each BUILT Gated DeltaNet. llama.cpp
        reorders only when ``nv != nk``, and only the V part (after the
        ``2 * nk * dk`` q/k rows) of the fused qkv and conv tensors. A
        Hadamard-folded ``ssm_out`` weight keeps grouped V columns
        (``prism.hadamard.gdn_v_grouped``, required when ``nv != nk``), so its
        column permutation is skipped.
        """
        rows: dict[str, mx.array] = {}
        columns: dict[str, mx.array] = {}
        for i, layer in enumerate(model.model.layers):
            if "linear_attn" not in layer:
                continue
            gdn = layer.linear_attn
            nk, nv = gdn.num_k_heads, gdn.num_v_heads
            if nv == nk:
                continue
            heads = cls._v_head_untile_index(nk, nv, 1)
            values = cls._v_head_untile_index(nk, nv, gdn.head_v_dim)
            qk_rows = 2 * gdn.key_dim
            qkv = mx.concatenate([mx.arange(qk_rows), qk_rows + values])
            for tensor, index in (
                ("attn_qkv.weight", qkv),
                ("ssm_conv1d.weight", qkv),
                ("attn_gate.weight", values),
                ("ssm_alpha.weight", heads),
                ("ssm_beta.weight", heads),
                ("ssm_a", heads),
                ("ssm_dt.bias", heads),
            ):
                rows[f"blk.{i}.{tensor}"] = index
            ssm_out = f"blk.{i}.ssm_out.weight"
            if ssm_out not in folded_weight_names:
                columns[ssm_out] = values
            elif not gdn_v_grouped:
                raise GGUFLoadError(
                    f"prism.hadamard folded ssm_out weight {ssm_out!r} "
                    "requires prism.hadamard.gdn_v_grouped."
                )
        return rows, columns

    @staticmethod
    def _nextn_block_names(
        gguf: Any, arch_enum: Any, num_hidden_layers: int, nextn_predict_layers: int
    ) -> list[str]:
        """GGUF names of the MTP blocks llama.cpp appends after the decoder."""
        kinds = [
            *gguf.MODEL_TENSORS[arch_enum],
            *(kind for kind in gguf.MODEL_TENSOR if kind.name.startswith("NEXTN_")),
        ]
        return [
            f"{gguf.TENSOR_NAMES[kind].format(bid=bid)}.weight"
            for bid in range(
                num_hidden_layers, num_hidden_layers + nextn_predict_layers
            )
            for kind in kinds
            if "{bid}" in gguf.TENSOR_NAMES[kind]
        ]

    @staticmethod
    def _rope_permute_index(out_features: int, n_head: int) -> mx.array:
        """Inverse of llama.cpp's HF->GGUF q/k RoPE permutation, as an out-axis
        row index. Reorders each head's interleaved (2, head_dim//2) pairs back
        to the (head_dim//2, 2) half-split HF layout."""
        return (
            mx.arange(out_features)
            .reshape(n_head, out_features // n_head // 2, 2)
            .swapaxes(1, 2)
            .reshape(out_features)
        )

    @staticmethod
    def _v_head_untile_index(
        num_k_heads: int, num_v_heads: int, head_dim: int
    ) -> mx.array:
        """Inverse of llama.cpp's grouped->tiled V-head reorder, as a row index.

        The file holds V heads as ``(nv // nk, nk, head_dim)``; mlx-lm groups
        them as ``(nk, nv // nk, head_dim)``.
        """
        return (
            mx.arange(num_v_heads * head_dim)
            .reshape(num_v_heads // num_k_heads, num_k_heads, head_dim)
            .swapaxes(0, 1)
            .reshape(-1)
        )

    @staticmethod
    def _converted_name(mlx_name: str, spec: GGUFArchSpec) -> str:
        """Return the name llama.cpp converts a live parameter under."""
        return ".".join(spec.param_aliases.get(p, p) for p in mlx_name.split("."))

    @staticmethod
    def _normalize_arch(name: str) -> str:
        return name.strip().lower().replace("-", "_")

    @classmethod
    def _config_model_type_to_gguf_arch(cls, model_type: str) -> str:
        """Map a config ``model_type`` to the GGUF arch its family converts under."""
        model_type = cls._normalize_arch(model_type)
        for arch, spec in cls._ARCH_SPECS.items():
            if model_type in spec.config_model_types:
                return arch
        return model_type

    @classmethod
    def _resolve_arch_enum(cls, gguf: Any, arch: str) -> Any | None:
        for arch_enum, name in gguf.MODEL_ARCH_NAMES.items():
            if cls._normalize_arch(str(name)) == arch:
                return arch_enum
        return None
