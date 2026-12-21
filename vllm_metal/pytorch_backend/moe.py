# SPDX-License-Identifier: Apache-2.0
import torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from torch.nn.functional import linear, silu
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey


def topk_softmax(
    topk_weights,
    topk_ids,
    token_expert_indices,
    gating_output,
    renormalize=False,
    *,
    is_padding=None,
) -> None:
    # Torch stand-in for the compiled _moe_C launcher, after upstream's CPURouter.
    logits = gating_output.float()
    top, ids = logits.topk(topk_ids.shape[1], dim=-1, sorted=False)
    if renormalize:
        top = top.softmax(dim=-1)
    else:
        top = (top - logits.logsumexp(dim=-1, keepdim=True)).exp()
    topk_weights.copy_(top)
    topk_ids.copy_(ids)


class MPSExperts(mk.FusedMoEExpertsModular):
    """Unquantized experts in Torch ops: two GEMMs per active expert.

    Rows are sorted by expert so each expert reads its weights once, with no
    per-row weight copy. The per-expert row counts cost one host sync a layer.
    """

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return True

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(weight_key, activation_key) -> bool:
        return (weight_key, activation_key) == (None, None)

    @staticmethod
    def _supports_routing_method(
        routing_method: RoutingMethodType,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return routing_method in (
            RoutingMethodType.Default,
            RoutingMethodType.RenormalizeNaive,
        )

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(moe_parallel_config) -> bool:
        return not moe_parallel_config.use_all2all_kernels

    def workspace_shapes(
        self,
        num_tokens,
        intermediate,
        hidden,
        topk,
        global_num_experts,
        local_num_experts,
        expert_tokens_meta,
        activation,
    ):
        return (0,), (0,), (num_tokens, hidden)

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ) -> None:
        topk = topk_ids.shape[1]
        expert_ids = topk_ids.reshape(-1)
        order = expert_ids.argsort(stable=True)
        tokens = order // topk
        x = hidden_states[tokens]
        weights = topk_weights.reshape(-1)[order].unsqueeze(-1).to(output.dtype)
        b1, b2 = self.w1_bias, self.w2_bias
        output.zero_()
        start = 0
        counts = torch.bincount(expert_ids, minlength=w1.shape[0]).tolist()
        for expert, count in enumerate(counts):
            if not count:
                continue
            rows = slice(start, start + count)
            start += count
            gate, up = linear(
                x[rows], w1[expert], None if b1 is None else b1[expert]
            ).chunk(2, dim=-1)
            y = linear(silu(gate) * up, w2[expert], None if b2 is None else b2[expert])
            if not apply_router_weight_on_input:
                y = y * weights[rows]
            output.index_add_(0, tokens[rows], y)


@UnquantizedFusedMoEMethod.register_oot
class MPSUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    # Upstream selects no experts for an out-of-tree platform.
    def __init__(self, moe):
        super().__init__(moe)
        supported, reason = MPSExperts.is_supported_config(
            MPSExperts, moe, None, None, MPSExperts.activation_format()
        )
        if supported and moe.swiglu_limit is not None:
            supported, reason = False, "kernel does not support a SwiGLU clamp"
        if not supported:
            raise NotImplementedError(f"MPS MoE {reason}")
        self.experts_cls = MPSExperts

    def process_weights_after_loading(self, layer) -> None:
        super().process_weights_after_loading(layer)
        if self.moe_kernel is None:  # upstream leaves kernel setup to OOT
            self._setup_kernel(layer, layer.w13_weight, layer.w2_weight)
