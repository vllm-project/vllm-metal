# SPDX-License-Identifier: Apache-2.0
"""Model-graph walking and the shared paged-attention patch loop.

``find_layers`` / ``find_attn_attr`` locate the attention submodule inside an
mlx_lm (or mlx-vlm) model; ``walk_and_wrap`` is the single loop every paged
attention runtime uses to install its wrappers — fail-loud, no silent skip.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

# ---------------------------------------------------------------------------
# Model introspection
# ---------------------------------------------------------------------------


def find_layers(model: Any) -> list[Any]:
    """Find transformer layers in an mlx_lm / mlx-vlm model.

    Supports model structures like:
        model.language_model.model.layers   (VLMs)
        model.model.layers
        model.layers
    """
    # Unwrap VLM wrapper (e.g. LLaVA, Pixtral via mlx-vlm)
    root = getattr(model, "language_model", model)
    # Try root.model.layers (Qwen3 Model wrapper)
    layers_container = getattr(root, "model", root)
    if hasattr(layers_container, "layers"):
        return layers_container.layers
    elif hasattr(root, "layers"):
        return root.layers
    else:
        raise ValueError(
            f"Cannot find transformer layers in model of type {type(model)}"
        )


def find_num_loops(model: Any) -> int:
    """Return how many times the backbone runs its layer stack per forward.

    Weight-tied looped decoders (Nanbeige 4.2) set ``num_loops`` on the
    backbone and pass each loop its own cache entries; other models run once.
    """
    root = getattr(model, "language_model", model)
    num_loops = getattr(getattr(root, "model", root), "num_loops", 1)
    if type(num_loops) is not int or num_loops < 1:
        raise ValueError(f"num_loops must be a positive int, got {num_loops!r}")
    return num_loops


# Attribute names to probe on each layer, in priority order. LFM2 uses
# ``conv`` for its ShortConv layers, which have no attention submodule.
DEFAULT_ATTN_ATTR_NAMES = ("self_attn", "linear_attn", "attention", "conv")


def find_attn_attr(
    layer: Any, attr_names: tuple[str, ...] = DEFAULT_ATTN_ATTR_NAMES
) -> str | None:
    """Return the attention attribute name for a single layer, or None."""
    for name in attr_names:
        if hasattr(layer, name):
            return name
    return None


# ---------------------------------------------------------------------------
# Shared patch loop
# ---------------------------------------------------------------------------


def walk_and_wrap(
    model: Any,
    wrap_layer: Any,
    *,
    only_layers: list[int] | None = None,
    attr_names: tuple[str, ...] = DEFAULT_ATTN_ATTR_NAMES,
) -> int:
    """Walk a model's attention layers and install paged-attention wrappers.

    This is the single patch loop shared by every paged attention runtime.  For
    each transformer layer that has an attention submodule, it calls
    ``wrap_layer(layer_idx, attn)`` and installs the returned wrapper.

    ``wrap_layer`` must return the wrapper to install — either a freshly built
    one, or the *existing* wrapper after rebinding its cache refs in place (in
    which case it returns the same object and no re-assignment happens).  It
    must **raise** if it cannot handle a layer: there is no silent skip.  That
    is what closes the gap where a misclassified hybrid layer used to keep its
    original, unpaged attention.

    Args:
        wrap_layer: callable ``(layer_idx, attn) -> wrapper``.
        only_layers: if given, only patch these layer indices; others are left
            untouched (KV-sharing subsets and hybrid plans that own a subset).
        attr_names: attribute names probed on each layer; a family whose
            modules sit behind another name (Nemotron-H ``mixer``) opts in.

    Returns the number of patched layers.
    """
    only_set = set(only_layers) if only_layers is not None else None
    patched = 0
    for layer_idx, layer in enumerate(find_layers(model)):
        if only_set is not None and layer_idx not in only_set:
            continue
        attn_attr = find_attn_attr(layer, attr_names)
        if attn_attr is None:
            continue
        attn = getattr(layer, attn_attr)
        wrapper = wrap_layer(layer_idx, attn)
        if wrapper is None:
            raise RuntimeError(
                f"walk_and_wrap: wrap_layer returned None for layer {layer_idx} "
                f"({type(attn).__name__}); it must return a wrapper or raise."
            )
        if wrapper is not attn:
            setattr(layer, attn_attr, wrapper)
        patched += 1
    return patched


def walk_and_wrap_modules(
    model: Any,
    wrap_module: Any,
    *,
    layer_modules: Mapping[int, Sequence[str]],
) -> int:
    """Wrap every named state submodule on each planned layer.

    ``layer_modules`` maps a model layer index to the attribute names that
    layer hosts. A layer may appear once with several names, which is how a
    decoder layer hosting two state families is patched. A missing attribute
    is a plan/model mismatch and raises.

    Returns the number of patched modules.
    """
    layers = find_layers(model)
    patched = 0
    for layer_idx in sorted(layer_modules):
        if layer_idx >= len(layers):
            raise RuntimeError(
                f"walk_and_wrap_modules: layer {layer_idx} is outside the model's "
                f"{len(layers)} layers."
            )
        layer = layers[layer_idx]
        for attr_name in layer_modules[layer_idx]:
            if not hasattr(layer, attr_name):
                raise RuntimeError(
                    f"walk_and_wrap_modules: layer {layer_idx} has no "
                    f"{attr_name!r} module planned as a state owner."
                )
            module = getattr(layer, attr_name)
            wrapper = wrap_module(layer_idx, attr_name, module)
            if wrapper is None:
                raise RuntimeError(
                    f"walk_and_wrap_modules: wrap_module returned None for layer "
                    f"{layer_idx} {attr_name!r}; it must return a wrapper or raise."
                )
            if wrapper is not module:
                setattr(layer, attr_name, wrapper)
            patched += 1
    return patched
