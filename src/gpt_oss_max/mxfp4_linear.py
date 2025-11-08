from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Optional

from max.graph import DeviceRef, TensorType, TensorValue, Weight, ops


TensorOrWeight = TensorValue | Weight


@dataclass
class MXFP4Linear:
    """Helper that wraps the custom MXFP4 kernels for use inside MAX graphs."""

    out_features: int
    q_weight: TensorOrWeight
    e_weight: TensorOrWeight
    bias: Optional[TensorOrWeight] = None
    _cpu_q_weight: TensorValue | None = None
    _cpu_e_weight: TensorValue | None = None

    @staticmethod
    def _force_cpu() -> bool:
        return os.getenv("GPTOSS_MXFP4_FORCE_CPU") == "1"

    def _cpu_weights(self) -> tuple[TensorValue, TensorValue]:
        if self._cpu_q_weight is None or self._cpu_e_weight is None:
            self._cpu_q_weight = TensorValue(self.q_weight).to(DeviceRef.CPU())
            self._cpu_e_weight = TensorValue(self.e_weight).to(DeviceRef.CPU())
        return self._cpu_q_weight, self._cpu_e_weight

    def matmul(self, inputs: TensorValue) -> TensorValue:
        """Apply the MXFP4 linear to a dense activation matrix."""
        batch_dim = inputs.shape[1]
        force_cpu = self._force_cpu()
        orig_device = inputs.device
        target_device = DeviceRef.CPU() if force_cpu else orig_device
        out_type = TensorType(
            dtype=inputs.dtype,
            shape=[self.out_features, batch_dim],
            device=target_device,
        )
        if force_cpu:
            q_weight, e_weight = self._cpu_weights()
            inputs = inputs.to(DeviceRef.CPU())
        else:
            q_weight = self.q_weight
            e_weight = self.e_weight
        result = ops.custom(
            name="modular_ops::mxfp4_qmatmul_f32_exq",
            device=target_device,
            values=[q_weight, e_weight, inputs],
            out_types=[out_type],
        )[0].tensor
        if force_cpu:
            result = result.to(orig_device)
        if self.bias is not None:
            bias = TensorValue(self.bias)
            result = ops.add(
                result,
                ops.broadcast_to(bias, [self.out_features, batch_dim]),
            )
        return result

    def grouped_matmul(
        self, hidden_states: TensorValue, expert_assignments: TensorValue
    ) -> TensorValue:
        """Apply the MXFP4 linear to router-grouped tokens."""
        force_cpu = self._force_cpu()
        orig_device = hidden_states.device
        target_device = DeviceRef.CPU() if force_cpu else orig_device
        out_type = TensorType(
            dtype=hidden_states.dtype,
            shape=[hidden_states.shape[0], self.out_features],
            device=target_device,
        )
        if force_cpu:
            hidden_states = hidden_states.to(DeviceRef.CPU())
            expert_assignments = expert_assignments.to(DeviceRef.CPU())
            q_weight, e_weight = self._cpu_weights()
        else:
            q_weight = self.q_weight
            e_weight = self.e_weight
        result = ops.custom(
            name="modular_ops::mxfp4_grouped_matmul_f32_exq",
            device=target_device,
            values=[
                hidden_states,
                q_weight,
                e_weight,
                expert_assignments,
            ],
            out_types=[out_type],
        )[0].tensor
        if force_cpu:
            result = result.to(orig_device)
        return result
