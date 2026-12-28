# SPDX-License-Identifier: Apache-2.0
"""MLX launcher for grouped quantized expert projections."""

from functools import cache
from typing import Any, NamedTuple

import mlx.core as mx

from vllm_metal.metal import _read_v2_metal_source


class PackedWeights(NamedTuple):
    """[experts, outputs, packed inputs] with per-group scales."""

    weight: mx.array
    scales: mx.array
    bits: int
    group_size: int
    biases: mx.array | None = None  # affine group offsets
    global_scale: mx.array | None = None  # NVFP4 absmax per expert

    @property
    def lane_width(self) -> int:
        # Match the vector kernel's reduction order for fully aligned rows.
        pack = 32 // self.bits
        return 2 * pack if self.weight.shape[-1] % 64 == 0 else pack

    def buffers(self) -> list[mx.array]:
        # MXFP has no offset. Reuse the scale binding, which is ignored here.
        if self.group_size == 16 and self.global_scale is None:
            raise ValueError("NVFP4 requires a scale per expert")
        extra = self.biases if self.biases is not None else self.global_scale
        return [self.weight, self.scales, self.scales if extra is None else extra]


@cache
def _tile_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="expert_tiles",
        input_names=["routes"],
        output_names=["tiles"],
        header=_read_v2_metal_source("expert_tiles.metal"),
        source="""
            threadgroup ExpertScratch<EXPERTS> scratch;
            pack_expert_tiles<R>(routes, tiles, routes_shape[0], scratch,
                                 thread_index_in_threadgroup);
        """,
    )


@cache
def _projection_kernel(paired: bool) -> Any:
    return mx.fast.metal_kernel(
        name="grouped_up_gate" if paired else "grouped_projection",
        input_names=["x", "tiles", "w", "scales", "offsets"]
        + (["w2", "scales2", "offsets2"] if paired else []),
        output_names=["out", "out2"] if paired else ["out"],
        header=_read_v2_metal_source("grouped_projection.metal"),
        source="""
            project_expert_pair<R, P, GS, BITS, AFFINE>(
                x, tiles, w, scales, offsets, w2, scales2, offsets2, out, out2,
                x_shape[1], w_shape[1], TOP_K, threadgroup_position_in_grid,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
        """
        if paired
        else """
            project_expert_tile<R, P, GS, BITS, AFFINE>(
                x, tiles, w, scales, offsets, out, x_shape[1], w_shape[1], TOP_K,
                threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
                thread_index_in_simdgroup);
        """,
        compile_options={"math_mode": "safe"},
    )


class ExpertTiles:
    """Group unmasked expert IDs once for the input and output projections."""

    @staticmethod
    def supports(experts: int, routes: int) -> bool:
        # The packer uses one thread per route or expert in a single group.
        return 0 < routes <= 1024 and 0 < experts <= 1024

    def __init__(self, indices: mx.array, *weights: PackedWeights):
        experts = weights[0].weight.shape[0]
        self.top_k = indices.shape[-1]
        self.routes = n = indices.size
        if not self.supports(experts, n):
            raise ValueError("Expert or route count exceeds the Metal packer capacity")
        # Keep at most 32 activation values per lane for any projection.
        self.rows = r = min(4, 32 // max(w.lane_width for w in weights))
        threads = (max(experts, n) + 31) // 32 * 32
        # At most one partial tile per expert. Keep the live count on device.
        self.capacity = (n + (r - 1) * min(experts, n)) // r
        self.tiles = _tile_kernel()(
            inputs=[indices.reshape(-1)],
            template=[("EXPERTS", experts), ("R", r)],
            grid=(threads, 1, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(1 + self.capacity * (r + 1),)],
            output_dtypes=[mx.uint32],
        )[0]

    def project(
        self, x: mx.array, weights: PackedWeights, gate: PackedWeights | None = None
    ) -> list[mx.array]:
        """Return one output per route, in the original token and expert order."""
        # A fused pair shares one unpacking format. Different formats can
        # still reuse the same route tiles in separate dispatches.
        if gate is not None and (
            gate.weight.shape != weights.weight.shape
            or (gate.biases is None) != (weights.biases is None)
            or gate.bits != weights.bits
            or gate.group_size != weights.group_size
            or gate.scales.dtype != weights.scales.dtype
        ):
            return self.project(x, weights) + self.project(x, gate)
        inputs = [x, self.tiles, *weights.buffers()]
        outputs = 1
        if gate is not None:
            inputs.extend(gate.buffers())
            outputs = 2
        n = weights.weight.shape[1]
        return _projection_kernel(gate is not None)(
            inputs=inputs,
            template=[
                ("P", weights.lane_width),
                ("R", self.rows),
                ("GS", weights.group_size),
                ("BITS", weights.bits),
                ("AFFINE", weights.biases is not None),
                ("TOP_K", 1 if x.shape[0] == self.routes else self.top_k),
            ],
            grid=(32 * self.capacity, 2, outputs * n // 8),
            threadgroup=(32, 2, 1),
            output_shapes=[(self.routes, n)] * outputs,
            output_dtypes=[x.dtype] * outputs,
        )
