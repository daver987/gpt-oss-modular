from __future__ import annotations


from collections.abc import Iterable

from max.dtype import DType
from max.graph import DeviceRef, TensorValue, Weight, ops
from max.nn.clamp import clamp
from max.nn.kernels import grouped_matmul_ragged, moe_create_indices
from max.nn.layer import Shardable
from max.pipelines.architectures.gpt_oss.layers.moe import (
    GptOssMoE as BaseGptOssMoE,
)

from packages.gpt_oss_max.mxfp4_linear import MXFP4Linear

QK_MXFP4 = 32


class GptOssMoE(BaseGptOssMoE, Shardable):
    """MXFP4-aware GPT-OSS MoE implementation."""

    def _init_experts(self) -> None:  # type: ignore[override]
        super()._init_experts()

        self._mxfp4_active = False
        self._experts_gate_up_proj_q: Weight | None = None
        self._experts_gate_up_proj_e: Weight | None = None
        self._experts_down_proj_q: Weight | None = None
        self._experts_down_proj_e: Weight | None = None
        self._gate_up_linear: MXFP4Linear | None = None
        self._down_linear: MXFP4Linear | None = None
        self._mxfp4_weight_suffix: str = ""

    def enable_mxfp4(self) -> None:
        for attr in (
            "_experts_gate_up_proj_weight",
            "_experts_down_proj_weight",
        ):
            weight_obj = getattr(self, attr, None)
            if isinstance(weight_obj, Weight):
                self._layer_weights.pop(weight_obj.name, None)
            setattr(self, attr, None)

        suffix = getattr(self, "_mxfp4_weight_suffix", "")

        if self._experts_gate_up_proj_q is None:
            self._experts_gate_up_proj_q = Weight(
                f"experts.gate_up_proj.weight.q{suffix}",
                shape=[
                    self.num_experts,
                    2 * self.moe_dim,
                    self.hidden_dim // 2,
                ],
                dtype=DType.uint8,
                device=self.devices[0],
            )
        if self._experts_gate_up_proj_e is None:
            self._experts_gate_up_proj_e = Weight(
                f"experts.gate_up_proj.weight.e{suffix}",
                shape=[
                    self.num_experts,
                    2 * self.moe_dim,
                    self.hidden_dim // QK_MXFP4,
                ],
                dtype=DType.uint8,
                device=self.devices[0],
            )
        if self._experts_down_proj_q is None:
            self._experts_down_proj_q = Weight(
                f"experts.down_proj.weight.q{suffix}",
                shape=[
                    self.num_experts,
                    self.hidden_dim,
                    self.moe_dim // 2,
                ],
                dtype=DType.uint8,
                device=self.devices[0],
            )
        if self._experts_down_proj_e is None:
            self._experts_down_proj_e = Weight(
                f"experts.down_proj.weight.e{suffix}",
                shape=[
                    self.num_experts,
                    self.hidden_dim,
                    self.moe_dim // QK_MXFP4,
                ],
                dtype=DType.uint8,
                device=self.devices[0],
            )
        self._mxfp4_active = True
        self._gate_up_linear = MXFP4Linear(
            out_features=2 * self.moe_dim,
            q_weight=self._experts_gate_up_proj_q,
            e_weight=self._experts_gate_up_proj_e,
        )
        self._down_linear = MXFP4Linear(
            out_features=self.hidden_dim,
            q_weight=self._experts_down_proj_q,
            e_weight=self._experts_down_proj_e,
        )

    def disable_mxfp4(self) -> None:
        self._mxfp4_active = False
        for attr in (
            "_experts_gate_up_proj_q",
            "_experts_gate_up_proj_e",
            "_experts_down_proj_q",
            "_experts_down_proj_e",
        ):
            weight = getattr(self, attr)
            if isinstance(weight, Weight):
                self._layer_weights.pop(weight.name, None)
            setattr(self, attr, None)
        self._gate_up_linear = None
        self._down_linear = None

    def _has_mxfp4_weights(self) -> bool:
        return bool(self._mxfp4_active)

    def __call__(self, x: TensorValue) -> TensorValue:  # type: ignore[override]
        seq_len = x.shape[0]
        router_idx, router_weight = self.gate(x)
        router_idx = ops.reshape(router_idx, [-1])
        router_idx_i32 = ops.cast(router_idx, DType.int32)

        (
            token_expert_order,
            expert_start_indices,
            restore_token_order,
            expert_ids,
            expert_usage_stats,
        ) = moe_create_indices(router_idx_i32, self.num_experts)

        permutated_states = ops.gather(
            x,
            ops.cast(
                token_expert_order // self.num_experts_per_token, DType.int32
            ),
            axis=0,
        )

        expert_assignments = ops.gather(
            router_idx_i32, token_expert_order, axis=0
        )
        expert_assignments_i32 = expert_assignments

        use_mxfp4 = self._has_mxfp4_weights()

        if use_mxfp4:
            if self._gate_up_linear is None:
                raise ValueError("MXFP4 gate-up projection is not initialized")
            gate_up_output = self._gate_up_linear.grouped_matmul(
                permutated_states, expert_assignments_i32
            )
        else:
            gate_up_output = grouped_matmul_ragged(
                permutated_states,
                self.gate_up_proj,
                expert_start_indices,
                expert_ids,
                expert_usage_stats.to(DeviceRef.CPU()),
            )

        bias_per_token = ops.gather(
            self.gate_up_proj_bias_stacked.to(self.devices[0]),
            expert_assignments,
            axis=0,
        )
        gate_up_output = gate_up_output + bias_per_token

        # Split gate and up projections
        gate = gate_up_output[:, 0::2]
        up = gate_up_output[:, 1::2]

        gate = ops.min(gate, self.limit)
        up = clamp(up, min=-self.limit, max=self.limit)

        glu = gate * ops.sigmoid(gate * self.alpha)
        gated_output = (up + 1.0) * glu

        if use_mxfp4:
            if self._down_linear is None:
                raise ValueError("MXFP4 down projection is not initialized")
            down_output = self._down_linear.grouped_matmul(
                gated_output, expert_assignments_i32
            )
        else:
            down_output = grouped_matmul_ragged(
                gated_output,
                self.down_proj,
                expert_start_indices,
                expert_ids,
                expert_usage_stats.to(DeviceRef.CPU()),
            )

        down_bias_per_token = ops.gather(
            self.down_proj_bias_stacked.to(self.devices[0]),
            expert_assignments,
            axis=0,
        )
        down_output = down_output + down_bias_per_token

        down_output = ops.gather(
            down_output, restore_token_order, axis=0
        ).reshape([seq_len, self.num_experts_per_token, -1])

        if not self.apply_router_weight_first:
            routed_expert_out = (
                ops.unsqueeze(router_weight, axis=1) @ down_output
            )
            routed_expert_out = ops.squeeze(routed_expert_out, axis=1).cast(
                x.dtype
            )
        else:
            routed_expert_out = down_output.transpose(1, 2)
            routed_expert_out = ops.squeeze(
                ops.sum(routed_expert_out, axis=2), axis=2
            ).cast(x.dtype)

        if self.has_shared_experts:
            routed_expert_out += self.shared_experts(x)

        return routed_expert_out

    def shard(self, devices: Iterable[DeviceRef]) -> list["GptOssMoE"]:  # type: ignore[override]
        if not self._has_mxfp4_weights():
            return super().shard(devices)  # type: ignore[return-value]
        devices = list(devices)
        if len(devices) != 1:
            raise ValueError(
                "MXFP4 MoE sharding only supports a single device."
            )
        return [self]


__all__ = ["GptOssMoE"]
