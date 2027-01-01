# SPDX-License-Identifier: Apache-2.0
"""Local GGUF loader for mlx-lm and mlx-vlm models."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import gguf
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.switch_layers import SwitchLinear
from mlx_lm.utils import load_config, load_model
from mlx_vlm.models.switch_layers import SwitchLinear as VLMSwitchLinear
from mlx_vlm.utils import load_model as mlx_vlm_load_model

from vllm_metal.compat import ensure_mlx_lm_gemma3_config_only_sanitize
from vllm_metal.gguf.adapter import (
    GGUFLoadError,
    GGUFMergedParts,
    GGUFModelAdapter,
    GGUFPlainTransform,
)
from vllm_metal.gguf.decode import (
    GGUFQuantTensor,
    decode_dequantized_tensor,
    decode_plain_tensor,
    decode_quant_tensor,
)
from vllm_metal.gguf.hadamard import (
    GGUFHadamardSpec,
    GGUFHadamardTensor,
    GGUFHadamardTransform,
)
from vllm_metal.gguf.layout import GGUFColumnPermutedTensor
from vllm_metal.gguf.mlx_native import AFFINE_GGUF_TYPES, GGUFMLXQuantizedTensor
from vllm_metal.gguf.offload import GGUFExpertStack, GGUFMoEInfo
from vllm_metal.gguf.raw_block import RAW_KERNEL_GGUF_TYPES
from vllm_metal.gguf.source import GGUFLoadSource
from vllm_metal.gguf.tensor import GGUFTensor
from vllm_metal.gguf.wrappers import GGUFEmbedding, GGUFLinear, GGUFSwitchLinear
from vllm_metal.hub import DEFAULT_HUB_CACHE
from vllm_metal.moe_offload import (
    ExpertStore,
    OffloadedSwitchLinear,
    find_expert_projections,
    offload_experts,
)

__all__ = ["GGUFLoadError", "GGUFModelLoader"]

_WEIGHT_SUFFIX = ".weight"
_BIAS_SUFFIX = ".bias"
_BIAS_PARAM = "bias"
_WEIGHT_PARAM = "weight"
_NUM_LAYERS_KEYS = ("num_hidden_layers", "n_layers", "num_layers", "n_layer")
_QUANTIZATION_KEYS = ("quantization", "quantization_config")
_PLAIN_GGUF_TYPES = frozenset(
    {
        gguf.GGMLQuantizationType.F32,
        gguf.GGMLQuantizationType.F16,
        gguf.GGMLQuantizationType.BF16,
    }
)
_QUANT_GGUF_TYPES = AFFINE_GGUF_TYPES | RAW_KERNEL_GGUF_TYPES
_ALLOWED_WEIGHT_TYPES = _QUANT_GGUF_TYPES | _PLAIN_GGUF_TYPES
_PLAIN_QTYPE_NAMES = "/".join(t.name for t in sorted(_PLAIN_GGUF_TYPES))
_SUPPORTED_QTYPES_NOTE = (
    f"only {'/'.join(t.name for t in sorted(_QUANT_GGUF_TYPES))} "
    f"(and plain {_PLAIN_QTYPE_NAMES}) are supported."
)
_CONFIG_ALLOW_PATTERNS = ("config.json", "generation_config.json")
_SWITCH_LINEAR_TYPES = (SwitchLinear, VLMSwitchLinear)


GGUFWrapper = GGUFLinear | GGUFEmbedding | GGUFSwitchLinear


@dataclass(frozen=True)
class _FileTensor:
    """A tensor the loader derives from the file's, laid out like the reader's."""

    name: str
    tensor_type: gguf.GGMLQuantizationType
    shape: np.ndarray
    data: np.ndarray


@dataclass(frozen=True)
class _PartitionedTensors:
    """GGUF tensors split by how the loader installs them."""

    quant: dict[str, GGUFTensor]
    plain: dict[str, mx.array]
    biases: dict[str, mx.array]


@dataclass(frozen=True)
class _InstalledWrapper:
    """A quantized wrapper installed onto the live model tree."""

    module_path: str
    wrapper: GGUFWrapper


class GGUFModelLoader:
    """Load a GGUF checkpoint into its MLX model.

    Args:
        gguf_path: Path to a local ``.gguf`` file.
        config_dir: Companion HF config source that defines the model skeleton.
        target_dtype: Compute dtype for dequantized embedding rows / activations.
        expert_cache_bytes: When nonzero, MoE experts stay on disk and are
            read through ``expert_store``, an LRU of this many bytes.
        use_mlx_vlm: Build the skeleton with mlx-vlm instead of mlx-lm.
    """

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        config_dir: str | Path,
        target_dtype: mx.Dtype,
        expert_cache_bytes: int = 0,
        use_mlx_vlm: bool = False,
    ) -> None:
        self._gguf_path = Path(gguf_path)
        self._config_dir = Path(config_dir)
        if not self._config_dir.exists() and not self._config_dir.is_absolute():
            self._config_dir = DEFAULT_HUB_CACHE.snapshot(
                config_dir, allow_patterns=list(_CONFIG_ALLOW_PATTERNS)
            )
        self._target_dtype = target_dtype
        self._expert_cache_bytes = expert_cache_bytes
        self._use_mlx_vlm = use_mlx_vlm
        self.expert_store: ExpertStore | None = None

    def load(self) -> nn.Module:
        """Load model weights without constructing a tokenizer.

        Raises:
            GGUFLoadError: On any unsupported file, arch, qtype, shape mismatch, or
                an incompletely populated model (fail fast, never silent).
        """
        # Open the local GGUF + companion config and validate they describe one arch.
        reader, config = self._open_inputs()
        arch = GGUFModelAdapter.resolve_arch(
            gguf_arch=self._gguf_arch(reader),
            config_model_type=str(config.get("model_type", "")),
        )
        self._preflight(reader, arch)
        hadamard = GGUFHadamardSpec.from_reader(reader)
        if hadamard is not None:
            if arch not in GGUFModelAdapter.HADAMARD_ARCHS:
                raise GGUFLoadError(
                    f"prism.hadamard folded weights are not supported for GGUF arch "
                    f"{arch!r}; supported: {sorted(GGUFModelAdapter.HADAMARD_ARCHS)}."
                )
            folded_ssm_out = sorted(
                name
                for name in hadamard.weight_names
                if name.endswith(".ssm_out.weight")
            )
            if folded_ssm_out and not hadamard.gdn_v_grouped:
                raise GGUFLoadError(
                    f"prism.hadamard folded ssm_out weight {folded_ssm_out[0]!r} "
                    "requires prism.hadamard.gdn_v_grouped."
                )

        # llama.cpp computes logits from output.weight whenever the file has one,
        # and llama-quantize stores that table at the output qtype (e.g. Q6_K)
        # even when token_embd sits at the base qtype, so a tied config still
        # builds an untied head to read it.
        if self._has_loadable_output(reader):
            config = self._untied_config(config)

        # Build the skeleton lazily; the GGUF replaces every parameter of its text
        # model, so the skeleton's own weights are never materialized.
        use_mlx_vlm = self._use_mlx_vlm
        model = self._build_skeleton(
            GGUFModelAdapter.skeleton_config(
                config, arch=arch, embedding_rows=self._embedding_rows(reader)
            ),
            use_mlx_vlm=use_mlx_vlm,
        )
        text_model = GGUFModelAdapter.text_model(model)
        # mlx-lm resolves the text config on ``args``, mlx-vlm on ``config``.
        text_args = text_model.config if use_mlx_vlm else text_model.args
        tied = bool(getattr(text_args, "tie_word_embeddings", False))
        self._preflight_deferred_output(reader, tied=tied)
        # The per-parameter dtype policy, read where mlx_lm.convert and
        # mlx_vlm.convert read it (qwen3_5 keeps A_log float32).
        cast_predicate = getattr(model, "cast_predicate", lambda _: True)

        # Derive the GGUF->MLX name translation from the live model structure.
        adapter = GGUFModelAdapter.from_model(
            text_model,
            gguf=gguf,
            arch=arch,
            num_hidden_layers=self._num_hidden_layers(config),
            nextn_predict_layers=self._nextn_predict_layers(reader, arch),
            folded_weight_names=(
                hadamard.weight_names if hadamard is not None else frozenset()
            ),
        )
        hadamard_transforms = self._hadamard_transforms(
            reader, text_model, adapter, hadamard
        )

        # Swap in the offloaded experts before any weight is read, so
        # partitioning skips them.
        if self._expert_cache_bytes:
            self.expert_store = offload_experts(
                text_model,
                self._expert_stacks(reader, text_model, adapter, cast_predicate),
                self._expert_cache_bytes,
            )

        try:
            # Replace each tensor llama.cpp merged with its parts, and each
            # parameter it split per layer with their stack, as the model has them.
            tensors = self._stack_tensors(
                self._unmerge_tensors(reader, adapter), adapter
            )

            # Split tensors into wrapper installs, plain weights, and side biases.
            partition = self._partition(
                tensors,
                text_model,
                tied,
                adapter,
                cast_predicate,
                hadamard_transforms,
            )
            installed = self._install_quant_modules(
                text_model, partition.quant, partition.biases
            )
            self._load_plain_weights(text_model, partition.plain, installed)
        except BaseException:
            if self.expert_store is not None:
                self.expert_store.close()
            raise

        return model

    def _open_inputs(self) -> tuple[Any, dict[str, Any]]:
        if (
            not GGUFLoadSource.is_weights_path(str(self._gguf_path))
            or not self._gguf_path.is_file()
        ):
            raise GGUFLoadError(f"Not a local .gguf file: {str(self._gguf_path)!r}")
        if GGUFLoadSource.is_sharded_weights_path(self._gguf_path.name):
            raise GGUFLoadError(
                "Sharded GGUF files are not supported yet: "
                f"{str(self._gguf_path)!r}; pass a single-file .gguf or merge "
                "the shards."
            )
        if not (self._config_dir / "config.json").is_file():
            raise GGUFLoadError(
                f"No config.json in config_dir {str(self._config_dir)!r}"
            )
        try:
            reader = gguf.GGUFReader(str(self._gguf_path))
        except (ValueError, OSError, IndexError) as exc:
            # A cut header surfaces as IndexError; all three mean unreadable input.
            raise GGUFLoadError(
                f"Could not read GGUF file {str(self._gguf_path)!r}: {exc}"
            ) from exc
        return reader, load_config(self._config_dir)

    def _preflight(self, reader: Any, arch: str) -> None:
        """Reject out-of-scope tensors / qtypes from the reader, before any load."""
        for tensor in reader.tensors:
            name = tensor.name
            if GGUFModelAdapter.is_out_of_scope_tensor(name, arch):
                raise GGUFLoadError(
                    f"Out-of-scope GGUF tensor {name!r} (fused-QKV/SSM/MoE/vision) "
                    f"is not supported for GGUF arch {arch!r}."
                )
            if name == "output.weight":
                continue
            if (
                name.endswith(_WEIGHT_SUFFIX)
                and tensor.tensor_type not in _ALLOWED_WEIGHT_TYPES
            ):
                raise GGUFLoadError(
                    f"Unsupported qtype {tensor.tensor_type.name} on mapped weight "
                    f"{name!r}; {_SUPPORTED_QTYPES_NOTE}"
                )
            if (
                not name.endswith(_WEIGHT_SUFFIX)
                and tensor.tensor_type not in _PLAIN_GGUF_TYPES
            ):
                raise GGUFLoadError(
                    f"Unsupported qtype {tensor.tensor_type.name} on {name!r}; "
                    f"biases and other non-weight tensors must be plain "
                    f"{_PLAIN_QTYPE_NAMES}."
                )

    @staticmethod
    def _build_skeleton(config: dict[str, Any], *, use_mlx_vlm: bool) -> nn.Module:
        """Build the mlx-lm or mlx-vlm skeleton from the companion config alone."""
        skeleton_config = {
            key: value for key, value in config.items() if key not in _QUANTIZATION_KEYS
        }
        with TemporaryDirectory(prefix="vllm-metal-gguf-") as config_only_dir:
            config_path = Path(config_only_dir)
            (config_path / "config.json").write_text(json.dumps(skeleton_config))
            if use_mlx_vlm:
                # mlx-vlm's loader wants a weight file; an empty one adds none.
                mx.save_safetensors(str(config_path / "model.safetensors"), {})
                return mlx_vlm_load_model(config_path, lazy=True, strict=False)
            ensure_mlx_lm_gemma3_config_only_sanitize()
            model, _ = load_model(config_path, lazy=True, strict=False)
        return model

    @staticmethod
    def _output_tensor(reader: Any) -> Any | None:
        return next(
            (tensor for tensor in reader.tensors if tensor.name == "output.weight"),
            None,
        )

    @classmethod
    def _has_loadable_output(cls, reader: Any) -> bool:
        output = cls._output_tensor(reader)
        return output is not None and output.tensor_type in _ALLOWED_WEIGHT_TYPES

    @staticmethod
    def _untied_config(config: dict[str, Any]) -> dict[str, Any]:
        """Return ``config`` with weight tying off, in ``text_config`` too."""
        untied = {**config, "tie_word_embeddings": False}
        text_config = config.get("text_config")
        if isinstance(text_config, dict):
            untied["text_config"] = {**text_config, "tie_word_embeddings": False}
        return untied

    def _preflight_deferred_output(self, reader: Any, *, tied: bool) -> None:
        """Validate ``output.weight`` after the live model resolves weight tying.

        The head stays tied only when ``output.weight`` is absent or in a qtype
        the loader cannot run, and a tied head never reads that table.
        """
        output = self._output_tensor(reader)
        if output is None or tied or output.tensor_type in _ALLOWED_WEIGHT_TYPES:
            return
        raise GGUFLoadError(
            f"Unsupported qtype {output.tensor_type.name} on mapped weight "
            f"'output.weight'; {_SUPPORTED_QTYPES_NOTE}"
        )

    def _to_target_dtype(self, array: mx.array) -> mx.array:
        """Cast a plain floating tensor to the compute dtype.

        GGUF stores norm weights (and biases) as F32. Left as-is, the first
        RMSNorm promotes the activations to float32 and the whole forward
        pass runs there regardless of ``target_dtype``.
        """
        if mx.issubdtype(array.dtype, mx.floating):
            return array.astype(self._target_dtype)
        return array

    def _expert_stacks(
        self,
        reader: Any,
        model: nn.Module,
        adapter: GGUFModelAdapter,
        cast_predicate: Callable[[str], bool],
    ) -> dict[str, GGUFExpertStack]:
        """The file's expert stacks, keyed like ``find_expert_projections``.

        Reads only tensor metadata; ``offload_experts`` reports any projection
        the file lacks. Plain experts follow ``cast_predicate``, as resident
        weights do.
        """
        projections = find_expert_projections(model)
        stacks: dict[str, GGUFExpertStack] = {}
        for tensor in reader.tensors:
            name = tensor.name
            translated = adapter.translate(name)
            if translated is None:
                continue
            module_path, _, param_name = translated.rpartition(".")
            projection = projections.get(module_path)
            if projection is None:
                continue
            if (
                param_name != _WEIGHT_PARAM
                or adapter.row_permute_index(name) is not None
                or adapter.column_permute_index(name) is not None
                or adapter.plain_transform(name) is not None
            ):
                raise GGUFLoadError(
                    f"MoE expert offloading cannot read GGUF tensor {name!r} as "
                    f"{translated!r}."
                )
            shape = self._logical_shape(tensor)
            expected = tuple(int(dim) for dim in projection.weight.shape)
            if shape != expected:
                raise GGUFLoadError(
                    f"GGUF experts of {module_path} have dims {shape}, the model "
                    f"expects {expected}."
                )
            location = GGUFMoEInfo(
                path=self._gguf_path,
                offset=int(tensor.data_offset),
                nbytes=int(tensor.n_bytes),
                shape=shape,
                qtype=gguf.GGMLQuantizationType(tensor.tensor_type),
            )
            plain_cast_dtype = (
                self._target_dtype if cast_predicate(translated) else None
            )
            stacks[module_path] = GGUFExpertStack(location, plain_cast_dtype)
        return stacks

    @classmethod
    def _unmerge_tensors(cls, reader: Any, adapter: GGUFModelAdapter) -> Iterator[Any]:
        """Yield the file's tensors with each merged tensor replaced by its parts.

        llama.cpp stacks the parts' rows (per expert in an expert stack) and no
        GGML block crosses a row, so each part is a row slice of the memory map,
        exact in any qtype.
        """
        names = {tensor.name for tensor in reader.tensors}
        for tensor in reader.tensors:
            merged_parts = adapter.merged_parts(tensor.name)
            if merged_parts is None:
                yield tensor
                continue
            cls._validate_merged_tensor(tensor, merged_parts, names)
            for name, rows in merged_parts.row_slices():
                data = tensor.data[..., rows, :]
                shape = tensor.shape.copy()
                shape[1] = data.shape[-2]
                yield _FileTensor(name, tensor.tensor_type, shape, data)

    @classmethod
    def _validate_merged_tensor(
        cls, tensor: Any, merged_parts: GGUFMergedParts, names: set[str]
    ) -> None:
        """Check a merged tensor against its parts before a slice could mask it."""
        for name, _ in merged_parts.parts:
            if name in names:
                raise GGUFLoadError(
                    f"GGUF tensor {name!r} is stored both on its own and merged into "
                    f"{tensor.name!r}."
                )
        actual = cls._logical_shape(tensor)
        if actual != merged_parts.shape:
            stacked = " + ".join(
                f"{name!r} ({rows})" for name, rows in merged_parts.parts
            )
            raise GGUFLoadError(
                f"GGUF tensor {tensor.name!r} shape {actual} != expected "
                f"{merged_parts.shape}, the rows of {stacked}."
            )

    @staticmethod
    def _stack_tensors(
        tensors: Iterable[Any], adapter: GGUFModelAdapter
    ) -> Iterator[Any]:
        """Yield ``tensors`` with the per-layer parts of a split parameter stacked.

        Each part goes to the row the adapter gives it; the stack's shape is
        checked against the live parameter like any other tensor's.
        """
        stacks: dict[str, dict[int, Any]] = {}
        for tensor in tensors:
            part = adapter.split_part(tensor.name)
            if part is None:
                yield tensor
                continue
            name, row = part
            stacks.setdefault(name, {})[row] = tensor
        for name, parts_by_row in stacks.items():
            parts = [parts_by_row[row] for row in sorted(parts_by_row)]
            data = np.stack([part.data for part in parts])
            shape = np.array([*parts[0].shape, len(parts)], parts[0].shape.dtype)
            yield _FileTensor(name, parts[0].tensor_type, shape, data)

    def _hadamard_transforms(
        self,
        reader: Any,
        text_model: nn.Module,
        adapter: GGUFModelAdapter,
        spec: GGUFHadamardSpec | None,
    ) -> dict[str, GGUFHadamardTransform]:
        """Validate every folded weight and build its activation transform."""
        if spec is None:
            return {}
        tensors = {tensor.name: tensor for tensor in reader.tensors}
        transforms: dict[str, GGUFHadamardTransform] = {}
        for name in sorted(spec.weight_names):
            tensor = tensors.get(name)
            if tensor is None:
                raise GGUFLoadError(f"prism.hadamard weight not found: {name}")
            if (
                adapter.merged_parts(name) is not None
                or adapter.split_part(name) is not None
            ):
                raise GGUFLoadError(
                    f"prism.hadamard weight {name!r} is a merged or split "
                    "tensor; folded weights must be stored unmerged."
                )
            translated = adapter.translate(name)
            if translated is None:
                raise GGUFLoadError(
                    f"prism.hadamard weight {name!r} maps to no model weight."
                )
            module_path, _, param_name = translated.rpartition(".")
            try:
                current = self._resolve_path(text_model, module_path)
            except (AttributeError, KeyError, IndexError) as exc:
                raise GGUFLoadError(
                    f"prism.hadamard weight {name!r} maps to {translated!r} "
                    "but its module is absent from the model."
                ) from exc
            if (
                param_name != _WEIGHT_PARAM
                or tensor.tensor_type not in _QUANT_GGUF_TYPES
                or not isinstance(current, nn.Linear)
            ):
                raise GGUFLoadError(
                    f"prism.hadamard weight {name!r} must be a quantized "
                    f"nn.Linear weight; got {tensor.tensor_type.name} mapped "
                    f"to {translated!r}."
                )
            width = self._logical_shape(tensor)[1]
            transforms[name] = spec.transform_for(width)
        return transforms

    def _partition(
        self,
        tensors: Iterable[Any],
        model: nn.Module,
        tied: bool,
        adapter: GGUFModelAdapter,
        cast_predicate: Callable[[str], bool],
        hadamard_transforms: Mapping[str, GGUFHadamardTransform] | None = None,
    ) -> _PartitionedTensors:
        """Route each GGUF tensor to quant-install / plain-load / bias-side-map.

        Tensors are read from the reader's memory map, so the file only needs
        read access. Plain weights the ``cast_predicate`` allows take the
        compute dtype.
        """
        quant: dict[str, GGUFTensor] = {}
        plain: dict[str, mx.array] = {}
        biases: dict[str, mx.array] = {}
        for tensor in tensors:
            name = tensor.name
            translated = adapter.translate(name)
            if translated is None:
                continue
            hadamard = (
                hadamard_transforms.get(name)
                if hadamard_transforms is not None
                else None
            )
            if tied and translated == "lm_head.weight":
                continue  # unloadable output table; the tied head uses as_linear

            module_path, _, param_name = translated.rpartition(".")

            try:
                current = self._resolve_path(model, module_path)
            except (AttributeError, KeyError, IndexError) as exc:
                raise GGUFLoadError(
                    f"GGUF tensor {name!r} maps to {translated!r} but module "
                    f"{module_path!r} is absent from the model."
                ) from exc
            if isinstance(current, OffloadedSwitchLinear):
                continue  # read from the file per call

            # The adapter returns the indexes that undo llama.cpp's stored row and
            # column order. GGUF is a file boundary, so each branch checks the
            # source shape before a gather could mask a bad count.
            permute = adapter.row_permute_index(name)
            columns = adapter.column_permute_index(name)

            if param_name == _BIAS_PARAM:
                bias = self._to_target_dtype(self._plain_tensor(tensor))
                self._validate_plain_shape(model, translated, bias, name)
                biases[module_path] = bias[permute] if permute is not None else bias
            elif (
                tensor.tensor_type in _QUANT_GGUF_TYPES and param_name == _WEIGHT_PARAM
            ):
                is_moe = isinstance(current, _SWITCH_LINEAR_TYPES)
                qt = self._quant_tensor(tensor, is_moe=is_moe)
                self._validate_quant_shape(
                    module_path, current, qt, name, is_moe=is_moe
                )
                if isinstance(current, nn.Linear) and isinstance(
                    qt, GGUFMLXQuantizedTensor
                ):
                    qt = qt.compact_q4_k()
                qt = qt.permute_rows(permute) if permute is not None else qt
                if columns is not None:
                    qt = GGUFColumnPermutedTensor(qt, columns)
                if hadamard is not None:
                    qt = GGUFHadamardTensor(qt, hadamard)
                quant[module_path] = qt
            else:  # plain, or dequantized since only a module's weight takes a wrapper
                if hadamard is not None:
                    raise GGUFLoadError(
                        f"prism.hadamard weight {name!r} must be a quantized "
                        "nn.Linear weight."
                    )
                transform = adapter.plain_transform(name)
                weight = self._plain_tensor(tensor)
                self._validate_plain_shape(model, translated, weight, name, transform)
                weight = transform.apply(weight) if transform is not None else weight
                weight = weight[permute] if permute is not None else weight
                weight = weight[:, columns] if columns is not None else weight
                if cast_predicate(translated):
                    weight = self._to_target_dtype(weight)
                plain[translated] = weight

        # A bias whose weight is plain (not quantized) loads through the normal
        # path; only biases paired with a quant weight go to GGUFLinear.
        for module_path in [path for path in biases if path not in quant]:
            plain[f"{module_path}{_BIAS_SUFFIX}"] = biases.pop(module_path)
        return _PartitionedTensors(quant=quant, plain=plain, biases=biases)

    @staticmethod
    def _quant_tensor(tensor: Any, *, is_moe: bool) -> GGUFQuantTensor:
        """Build a quantized tensor from the reader's raw block bytes."""
        logical = GGUFModelLoader._logical_shape(tensor)
        if is_moe:
            logical = GGUFModelLoader._stack_experts(logical)
        return decode_quant_tensor(tensor.data.reshape(-1), logical, tensor.tensor_type)

    @staticmethod
    def _stack_experts(shape: tuple[int, ...]) -> tuple[int, ...]:
        """Map MoE experts ``(E, out, in)`` to the ``(E * out, in)`` rows they're
        stored as."""
        num_experts, out_features, in_features = shape
        return (num_experts * out_features, in_features)

    @staticmethod
    def _plain_tensor(tensor: Any) -> mx.array:
        """Read a tensor as an array: F32/F16/BF16 in its file dtype, a quantized
        one dequantized to float32."""
        shape = GGUFModelLoader._logical_shape(tensor)
        if tensor.tensor_type in _QUANT_GGUF_TYPES:
            return decode_dequantized_tensor(tensor.data, shape, tensor.tensor_type)
        return decode_plain_tensor(tensor.data, shape, tensor.tensor_type)

    @staticmethod
    def _logical_shape(tensor: Any) -> tuple[int, ...]:
        # GGUFReader reports ne order (fastest dim first); reverse to the
        # model's (out, in) layout.
        return tuple(int(dim) for dim in reversed(tensor.shape))

    def _install_quant_modules(
        self,
        model: nn.Module,
        quant: dict[str, GGUFTensor],
        biases: dict[str, mx.array],
    ) -> list[_InstalledWrapper]:
        """Replace each quantized module with a GGUF wrapper on the live tree."""
        installed: list[_InstalledWrapper] = []
        for module_path, qt in quant.items():
            current = self._resolve_path(model, module_path)
            bias = biases.get(module_path)
            if isinstance(current, nn.Embedding):
                wrapper: GGUFWrapper = GGUFEmbedding(qt, self._target_dtype)
            elif isinstance(current, nn.Linear):
                # Installing the wrapper drops the original bias leaf, so a bias the
                # model expects but the GGUF omitted would vanish before the
                # completeness check could catch it. Fail fast here instead.
                if bias is None and "bias" in current:
                    raise GGUFLoadError(
                        f"Model module {module_path!r} expects a bias but the GGUF "
                        "has no matching .bias tensor."
                    )
                wrapper = GGUFLinear(qt, bias=bias)
            elif isinstance(current, _SWITCH_LINEAR_TYPES):
                wrapper = GGUFSwitchLinear(qt, current.num_experts)
            else:
                raise GGUFLoadError(
                    f"Unsupported quantized target module "
                    f"{type(current).__name__!r} at {module_path!r}; expected "
                    "nn.Linear, nn.Embedding or SwitchLinear."
                )
            self._assign_path(model, module_path, wrapper)
            installed.append(
                _InstalledWrapper(module_path=module_path, wrapper=wrapper)
            )
        return installed

    def _load_plain_weights(
        self,
        model: nn.Module,
        plain: dict[str, mx.array],
        installed: list[_InstalledWrapper],
    ) -> None:
        model.eval()
        model.load_weights(list(plain.items()), strict=False)
        self._assert_complete(model, plain, installed)
        mx.eval(model.parameters())
        for installed_wrapper in installed:
            installed_wrapper.wrapper.eval_arrays()

    def _assert_complete(
        self,
        model: nn.Module,
        plain: dict[str, mx.array],
        installed: list[_InstalledWrapper],
    ) -> None:
        """Fail fast unless every live parameter was populated and no key orphaned.

        ``load_weights(strict=False)`` silently tolerates missing keys (left at
        random init), orphan/typo keys, and shape mismatches, so this replaces the
        coverage half of ``strict=True`` (shapes are validated per-tensor in
        ``_partition``). This exists because ``strict=True`` cannot see the wrapper-
        installed leaves that replace the original quantized ``.weight`` parameters.
        A wrapper's bias leaf counts as owned; the wrappers' hidden quant arrays are
        not parameter leaves.
        """
        owned = set(plain)
        for installed_wrapper in installed:
            wrapper_leaves = cast(
                "list[tuple[str, Any]]",
                tree_flatten(installed_wrapper.wrapper.parameters()),
            )
            for leaf_name, _ in wrapper_leaves:
                owned.add(f"{installed_wrapper.module_path}.{leaf_name}")

        model_leaves = cast("list[tuple[str, Any]]", tree_flatten(model.parameters()))
        live = {name for name, _ in model_leaves}
        unfed = sorted(live - owned)
        orphan = sorted(set(plain) - live)
        if unfed or orphan:
            raise GGUFLoadError(
                f"Incomplete GGUF load: {len(unfed)} uninitialized "
                f"{unfed[:6]}; {len(orphan)} orphan keys {orphan[:6]}."
            )

    def _validate_quant_shape(
        self,
        module_path: str,
        module: Any,
        qt: GGUFQuantTensor,
        name: str,
        *,
        is_moe: bool,
    ) -> None:
        weight = module.weight
        expected = tuple(int(d) for d in weight.shape)
        if is_moe:
            expected = self._stack_experts(expected)
        actual = (qt.out_features, qt.in_features)
        if actual != expected:
            raise GGUFLoadError(
                f"GGUF tensor {name!r} dims {actual} != model {module_path!r} "
                f"{expected}."
            )

    def _validate_plain_shape(
        self,
        model: nn.Module,
        param_path: str,
        array: mx.array,
        name: str,
        transform: GGUFPlainTransform | None = None,
    ) -> None:
        module_path, _, param_name = param_path.rpartition(".")
        model_shape = tuple(
            int(d)
            for d in getattr(self._resolve_path(model, module_path), param_name).shape
        )
        expected = (
            (model_shape,)
            if transform is None
            else transform.source_shapes(model_shape)
        )
        actual = tuple(int(d) for d in array.shape)
        if actual not in expected:
            raise GGUFLoadError(
                f"GGUF tensor {name!r} shape {actual} != expected "
                f"{' or '.join(map(str, expected))} for model {param_path!r}."
            )

    @classmethod
    def read_vocab_header(cls, gguf_path: str | Path) -> tuple[str, int | None]:
        """The file's architecture and ``token_embd`` rows, read without the weights."""
        try:
            reader = gguf.GGUFReader(str(gguf_path))
        except (ValueError, OSError) as exc:
            raise GGUFLoadError(
                f"Could not read GGUF file {str(gguf_path)!r}: {exc}"
            ) from exc
        return cls._gguf_arch(reader), cls._embedding_rows(reader)

    @staticmethod
    def _embedding_rows(reader: Any) -> int | None:
        """Rows of the file's ``token_embd.weight``, or ``None`` when absent."""
        for tensor in reader.tensors:
            if tensor.name == "token_embd.weight":
                return GGUFModelLoader._logical_shape(tensor)[0]
        return None

    @staticmethod
    def _gguf_arch(reader: Any) -> str:
        field = reader.get_field("general.architecture")
        if field is None:
            raise GGUFLoadError("GGUF file has no general.architecture metadata.")
        return str(field.contents())

    @staticmethod
    def _nextn_predict_layers(reader: Any, arch: str) -> int:
        """Count the MTP blocks llama.cpp appends after the decoder layers."""
        field = reader.get_field(gguf.Keys.LLM.NEXTN_PREDICT_LAYERS.format(arch=arch))
        return 0 if field is None else int(field.contents())

    @staticmethod
    def _num_hidden_layers(config: dict[str, Any]) -> int:
        for source in (config, config.get("text_config")):
            if isinstance(source, dict):
                for key in _NUM_LAYERS_KEYS:
                    value = source.get(key)
                    if value is not None:
                        return int(value)
        raise GGUFLoadError("Could not determine num_hidden_layers from config.")

    @staticmethod
    def _resolve_path(root: Any, path: str) -> Any:
        obj = root
        for part in path.split("."):
            if part.isdigit() and isinstance(obj, list):
                obj = obj[int(part)]
            elif isinstance(obj, dict):
                obj = obj[part]
            else:
                obj = getattr(obj, part)
        return obj

    @staticmethod
    def _assign_path(root: Any, path: str, value: Any) -> None:
        parent_path, _, leaf = path.rpartition(".")
        parent = (
            GGUFModelLoader._resolve_path(root, parent_path) if parent_path else root
        )
        if leaf.isdigit() and isinstance(parent, list):
            parent[int(leaf)] = value
        elif isinstance(parent, dict):
            parent[leaf] = value
        else:
            setattr(parent, leaf, value)
