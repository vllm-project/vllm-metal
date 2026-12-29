# SPDX-License-Identifier: Apache-2.0
"""Run packed compressed-tensors experts with the shared Metal projections."""

from functools import cache

import torch
from torch.nn.functional import silu
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import WNA16MoEBackend
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
    CompressedTensorsMoEMethod,
    compressed_tensors_moe_wna16,
)

# One thread per route or expert in the shared tile packer.
_MAX_ROUTES = 1024


@cache
def _kernels(dtype, group_size):
    from vllm_metal import envs
    from vllm_metal.metal.build import prepare_metallib

    path = prepare_metallib(
        "grouped_experts_kern", build_from_source=envs.VLLM_METAL_BUILD_FROM_SOURCE
    )
    lib = torch.mps.load_metallib(path)
    suffix = {torch.float16: "half", torch.bfloat16: "bfloat16_t"}[dtype]
    proj = getattr(lib, f"grouped_projection_affine_g{group_size}_p16_{suffix}")
    return lib, lib.pack_expert_tiles_r2, proj


def _project(kernel, tiles, x, weight, scale, offset, rows_per_input):
    routes = x.shape[0] * rows_per_input
    channels = weight.shape[1]
    out = x.new_empty(routes, channels)
    # Each threadgroup handles up to two routes and eight output channels.
    kernel(
        x.contiguous(),
        tiles,
        weight,
        scale,
        offset,
        out,
        x.shape[1],
        channels,
        rows_per_input,
        2,
        threads=(64 * routes, 1, channels // 8),
        group_size=(64, 1, 1),
    )
    return out


class MPSW4A16MoEMethod(compressed_tensors_moe_wna16.CompressedTensorsWNA16MoEMethod):
    """Keep vLLM's N-first checkpoint layout and per-expert weight loader."""

    def __init__(self, weight_quant, input_quant, moe, layer_name=None):
        # The parent selects an in-tree backend and repacks for its kernel.
        CompressedTensorsMoEMethod.__init__(self, moe)
        if (
            weight_quant.num_bits != 4
            or weight_quant.type != "int"
            or not weight_quant.symmetric
            or weight_quant.strategy != "group"
            or weight_quant.group_size not in (32, 64, 128)
            or weight_quant.actorder not in (None, "static")
            or input_quant is not None
            or moe.activation != MoEActivation.SILU
            or not moe.is_act_and_mul
            or moe.has_bias
            or moe.swiglu_limit is not None
            or moe.num_experts > _MAX_ROUTES
            or moe.num_experts != moe.num_local_experts
        ):
            raise NotImplementedError(
                "MPS requires symmetric grouped INT4 experts with groups of "
                "32, 64 or 128, unquantized inputs and unbiased SwiGLU."
            )
        self.weight_quant = weight_quant
        self.input_quant = input_quant
        self.strategy = weight_quant.strategy
        self.symmetric = weight_quant.symmetric
        self.group_size = weight_quant.group_size
        self.num_bits = weight_quant.num_bits
        self.packed_factor = 32 // self.num_bits
        self.wna16_backend = WNA16MoEBackend.NONE

    def process_weights_after_loading(self, layer):
        if layer.apply_router_weight_on_input:
            raise NotImplementedError("MPS INT4 experts require output weighting.")
        # The checkpoint stores signed int4 as unsigned codes with zero at 8.
        self.offset13 = -8 * layer.w13_weight_scale
        self.offset2 = -8 * layer.w2_weight_scale

    def apply(
        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
    ):
        _, pack, project = _kernels(x.dtype, self.group_size)
        rows, hidden = x.shape
        topk = topk_ids.shape[1]
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        chunk_size = _MAX_ROUTES // topk
        for start in range(0, rows, chunk_size):
            chunk = slice(start, start + chunk_size)
            ids = topk_ids[chunk].to(torch.int32).contiguous()
            routes = ids.numel()
            tiles = ids.new_empty(1 + 3 * routes)
            threads = (max(routes, self.moe.num_experts) + 31) // 32 * 32
            pack(
                ids,
                tiles,
                routes,
                self.moe.num_experts,
                threads=threads,
                group_size=threads,
            )
            gate_up = _project(
                project,
                tiles,
                x[chunk],
                layer.w13_weight_packed,
                layer.w13_weight_scale,
                self.offset13,
                topk,
            )
            gate, up = gate_up.chunk(2, dim=-1)
            down = _project(
                project,
                tiles,
                silu(gate) * up,
                layer.w2_weight_packed,
                layer.w2_weight_scale,
                self.offset2,
                1,
            )
            weights = topk_weights[chunk].to(x.dtype).unsqueeze(-1)
            out[chunk] = (down.view(-1, topk, hidden) * weights).sum(1)
        return out


def install():
    # vLLM 0.36 imports the WNA16 method lazily and has no OOT oracle entry.
    compressed_tensors_moe_wna16.CompressedTensorsWNA16MoEMethod = MPSW4A16MoEMethod
