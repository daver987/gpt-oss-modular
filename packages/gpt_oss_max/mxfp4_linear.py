from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Optional

from max.dtype import DType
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

    @staticmethod
    def _compare_cpu() -> bool:
        return os.getenv("GPTOSS_MXFP4_COMPARE_CPU") == "1"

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
        orig_dtype = inputs.dtype
        input_tensor = inputs
        if input_tensor.dtype != DType.float32:
            input_tensor = ops.cast(input_tensor, DType.float32)
        target_device = DeviceRef.CPU() if force_cpu else orig_device
        out_type = TensorType(
            dtype=DType.float32,
            shape=[self.out_features, batch_dim],
            device=target_device,
        )
        if force_cpu:
            q_weight, e_weight = self._cpu_weights()
            input_tensor = input_tensor.to(DeviceRef.CPU())
        else:
            q_weight = self.q_weight
            e_weight = self.e_weight
        result = ops.custom(
            name="modular_ops::mxfp4_qmatmul_f32_exq",
            device=target_device,
            values=[q_weight, e_weight, input_tensor],
            out_types=[out_type],
        )[0].tensor
        if force_cpu:
            result = result.to(orig_device)
        if self.bias is not None:
            bias = TensorValue(self.bias)
            if bias.dtype != DType.float32:
                bias = ops.cast(bias, DType.float32)
            result = ops.add(
                result,
                ops.broadcast_to(bias, [self.out_features, batch_dim]),
            )
        if orig_dtype != DType.float32:
            result = ops.cast(result, orig_dtype)
        return result

    def grouped_matmul(
        self, hidden_states: TensorValue, expert_assignments: TensorValue
    ) -> TensorValue:
        """Apply the MXFP4 linear to router-grouped tokens."""
        force_cpu = self._force_cpu()
        compare_cpu = self._compare_cpu() and not force_cpu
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

        if compare_cpu:
            ops.print(
                "GPTOSS_MXFP4_COMPARE inputs:",
                "tokens=",
                hidden_states.shape[0],
                "out_features=",
                self.out_features,
            )
            cpu_hidden = hidden_states.to(DeviceRef.CPU())
            cpu_assignments = expert_assignments.to(DeviceRef.CPU())
            cpu_q, cpu_e = self._cpu_weights()
            cpu_out_type = TensorType(
                dtype=hidden_states.dtype,
                shape=[hidden_states.shape[0], self.out_features],
                device=DeviceRef.CPU(),
            )
            cpu_result = ops.custom(
                name="modular_ops::mxfp4_grouped_matmul_f32_exq",
                device=DeviceRef.CPU(),
                values=[cpu_hidden, cpu_q, cpu_e, cpu_assignments],
                out_types=[cpu_out_type],
            )[0].tensor.to(orig_device)
            diff = ops.abs(result - cpu_result)
            max_diff = ops.max(diff)
            sum_diff = ops.sum(diff)
            ops.print("GPTOSS_MXFP4_COMPARE max diff:", max_diff)
            ops.print("GPTOSS_MXFP4_COMPARE sum diff:", sum_diff)

        return result
