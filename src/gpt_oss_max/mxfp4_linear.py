from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from max.graph import TensorType, TensorValue, ops
from max.graph.weights import Weight


TensorOrWeight = TensorValue | Weight


@dataclass
class MXFP4Linear:
    """Helper that wraps the custom MXFP4 kernels for use inside MAX graphs."""

    out_features: int
    q_weight: TensorOrWeight
    e_weight: TensorOrWeight
    bias: Optional[TensorOrWeight] = None

    def matmul(self, inputs: TensorValue) -> TensorValue:
        """Apply the MXFP4 linear to a dense activation matrix."""
        batch_dim = inputs.shape[1]
        out_type = TensorType(
            dtype=inputs.dtype,
            shape=[self.out_features, batch_dim],
            device=inputs.device,
        )
        result = ops.custom(
            name="modular_ops::mxfp4_qmatmul_f32_exq",
            device=inputs.device,
            values=[self.q_weight, self.e_weight, inputs],
            out_types=[out_type],
        )[0].tensor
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
        out_type = TensorType(
            dtype=hidden_states.dtype,
            shape=[hidden_states.shape[0], self.out_features],
            device=hidden_states.device,
        )
        return ops.custom(
            name="modular_ops::mxfp4_grouped_matmul_f32_exq",
            device=hidden_states.device,
            values=[hidden_states, self.q_weight, self.e_weight, expert_assignments],
            out_types=[out_type],
        )[0].tensor
