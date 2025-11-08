from __future__ import annotations

import numpy as np

import argparse
import os
from pathlib import Path

from max.driver import Accelerator, CPU, Tensor
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

from gpt_oss_max.architecture.moe import GptOssMoE, QK_MXFP4
from gpt_oss_max.testing.mxfp4 import MXFP4Reference

def main() -> None:
    parser = argparse.ArgumentParser(description="MXFP4 grouped matmul repro")
    parser.add_argument(
        "--force-cpu",
        action="store_true",
        help="Run with GPTOSS_MXFP4_FORCE_CPU=1",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Enable GPTOSS_MXFP4_COMPARE_CPU to diff GPU vs CPU outputs",
    )
    parser.add_argument(
        "--dump",
        type=Path,
        help="Path to save the resulting tensor (numpy .npy)",
    )
    args = parser.parse_args()

    if args.force_cpu:
        os.environ["GPTOSS_MXFP4_FORCE_CPU"] = "1"
    if args.compare:
        os.environ["GPTOSS_MXFP4_COMPARE_CPU"] = "1"

    hidden_dim = 32
    moe_dim = 32
    num_experts = 2
    tokens = 4

    device = DeviceRef.GPU(0)

    class Config:
        devices = [device]
        hidden_size = hidden_dim
        intermediate_size = moe_dim
        num_local_experts = num_experts
        num_experts_per_tok = 1
        dtype = DType.float32

    moe = GptOssMoE(Config)
    rng = np.random.default_rng(0)
    gate_q = np.zeros((num_experts, 2 * moe_dim, hidden_dim // 2), dtype=np.uint8)
    gate_e = np.zeros((num_experts, 2 * moe_dim, hidden_dim // QK_MXFP4), dtype=np.uint8)
    for expert in range(num_experts):
        raw = rng.standard_normal((2 * moe_dim, hidden_dim)).astype(np.float32)
        q, e = MXFP4Reference.quantize(raw)
        gate_q[expert] = q
        gate_e[expert] = e

    state_dict = {
        "experts.gate_up_proj": rng.standard_normal((num_experts, hidden_dim, 2 * moe_dim)).astype(np.float32),
        "experts.down_proj": rng.standard_normal((num_experts, moe_dim, hidden_dim)).astype(np.float32),
        "experts.gate_up_proj_bias": np.zeros((num_experts, 2 * moe_dim), dtype=np.float32),
        "experts.down_proj_bias": np.zeros((num_experts, hidden_dim), dtype=np.float32),
        "experts.gate_up_proj.weight.q": gate_q,
        "experts.gate_up_proj.weight.e": gate_e,
        "experts.down_proj.weight.q": np.zeros((num_experts, hidden_dim, moe_dim // 2), dtype=np.uint8),
        "experts.down_proj.weight.e": np.zeros((num_experts, hidden_dim, moe_dim // QK_MXFP4), dtype=np.uint8),
    }

    print("enable MXFP4 + load state")
    moe.enable_mxfp4()
    moe.load_state_dict(state_dict, strict=False)

    hidden = rng.standard_normal((tokens, hidden_dim)).astype(np.float32)
    assignments = rng.integers(0, num_experts, size=(tokens,), dtype=np.int32)

    kernels_dir = Path(__file__).resolve().parents[1] / "kernels"

    print("build graph")
    with Graph(
        "gpu_grouped",
        input_types=[TensorType(DType.float32, [tokens, hidden_dim], device)],
        custom_extensions=[kernels_dir],
    ) as graph:
        (hidden_in,) = graph.inputs
        assignments_const = ops.constant(assignments, dtype=DType.int32, device=device).tensor
        out = moe._gate_up_linear.grouped_matmul(hidden_in, assignments_const)
        graph.output(out)

    print("create session")
    session = InferenceSession(devices=[Accelerator(0)])
    print("load model")
    model = session.load(
        graph,
        weights_registry={
            "experts.gate_up_proj.weight.q": gate_q,
            "experts.gate_up_proj.weight.e": gate_e,
        },
    )
    print("execute")
    (result_tensor,) = model.execute(Tensor.from_numpy(hidden).to(Accelerator(0)))
    print("result", result_tensor.shape)
    if args.dump:
        dump_path = args.dump
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        cpu_tensor = result_tensor.to(CPU())
        np.save(dump_path, cpu_tensor.to_numpy())
        print(f"Saved tensor to {dump_path}")

if __name__ == "__main__":
    main()
