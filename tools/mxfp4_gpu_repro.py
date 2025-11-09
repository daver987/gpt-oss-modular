from __future__ import annotations

import argparse
import faulthandler
import json
import os
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

faulthandler.enable()

from max.driver import Accelerator, CPU, Tensor, accelerator_count
from max.dtype import DType
try:
    from max.engine import GPUProfilingMode, InferenceSession, LogLevel
except ImportError:  # pragma: no cover - older MAX builds
    from max.engine import InferenceSession  # type: ignore

    GPUProfilingMode = None  # type: ignore
    LogLevel = None  # type: ignore
from max.graph import DeviceRef, Graph, TensorType, ops

from packages.gpt_oss_max.src.architecture.moe import GptOssMoE, QK_MXFP4
from packages.gpt_oss_max.src.architecture.model import _ensure_mojo_package_path
from packages.gpt_oss_max.testing import MXFP4Reference


@dataclass
class Scenario:
    hidden_dim: int
    moe_dim: int
    num_experts: int
    tokens: int
    hidden: np.ndarray
    assignments: np.ndarray
    gate_q: np.ndarray
    gate_e: np.ndarray
    state_dict: Dict[str, Any]


def _build_config(hidden_dim: int, moe_dim: int, num_experts: int, device: DeviceRef):
    class Config:
        devices = [device]
        hidden_size = hidden_dim
        intermediate_size = moe_dim
        num_local_experts = num_experts
        num_experts_per_tok = 1
        dtype = DType.float32

    return Config


def _generate_scenario(
    hidden_dim: int,
    moe_dim: int,
    num_experts: int,
    tokens: int,
    seed: int,
) -> Scenario:
    rng = np.random.default_rng(seed)
    gate_q = np.zeros((num_experts, 2 * moe_dim, hidden_dim // 2), dtype=np.uint8)
    gate_e = np.zeros(
        (num_experts, 2 * moe_dim, hidden_dim // QK_MXFP4), dtype=np.uint8
    )
    gate_up_weight = np.zeros((num_experts, hidden_dim, 2 * moe_dim), dtype=np.float32)
    down_weight = rng.standard_normal((num_experts, moe_dim, hidden_dim)).astype(
        np.float32
    )

    for expert in range(num_experts):
        raw = rng.standard_normal((2 * moe_dim, hidden_dim)).astype(np.float32)
        q, e = MXFP4Reference.quantize(raw)
        gate_q[expert] = q
        gate_e[expert] = e
        gate_up_weight[expert] = raw.transpose(1, 0)

    state_dict = {
        "experts.gate_up_proj": gate_up_weight,
        "experts.down_proj": down_weight,
        "experts.gate_up_proj_bias": np.zeros(
            (num_experts, 2 * moe_dim), dtype=np.float32
        ),
        "experts.down_proj_bias": np.zeros((num_experts, hidden_dim), dtype=np.float32),
        "experts.gate_up_proj.weight.q": gate_q,
        "experts.gate_up_proj.weight.e": gate_e,
        "experts.down_proj.weight.q": np.zeros(
            (num_experts, hidden_dim, moe_dim // 2), dtype=np.uint8
        ),
        "experts.down_proj.weight.e": np.zeros(
            (num_experts, hidden_dim, moe_dim // QK_MXFP4), dtype=np.uint8
        ),
    }

    hidden = rng.standard_normal((tokens, hidden_dim)).astype(np.float32)
    assignments = rng.integers(0, num_experts, size=(tokens,), dtype=np.int32)

    return Scenario(
        hidden_dim=hidden_dim,
        moe_dim=moe_dim,
        num_experts=num_experts,
        tokens=tokens,
        hidden=hidden,
        assignments=assignments,
        gate_q=gate_q,
        gate_e=gate_e,
        state_dict=state_dict,
    )


def _run_once(
    scenario: Scenario,
    device_kind: str,
    kernels_pkg: Path,
    enable_compare_logging: bool,
) -> Tuple[np.ndarray, str]:
    if device_kind == "gpu":
        if accelerator_count() == 0:
            raise RuntimeError("GPU requested but no accelerators are visible")
        device_ref = DeviceRef.GPU(0)
        runtime_device = Accelerator(0)
        label = "gpu"
    else:
        device_ref = DeviceRef.CPU()
        runtime_device = CPU()
        label = "cpu"

    config = _build_config(
        scenario.hidden_dim, scenario.moe_dim, scenario.num_experts, device_ref
    )
    moe = GptOssMoE(config)
    moe.enable_mxfp4()
    moe.load_state_dict(scenario.state_dict, strict=False)

    _ensure_mojo_package_path()

    print(f"[{label}] building MXFP4 graph via {kernels_pkg}")
    with Graph(
        f"mxfp4_grouped_{label}",
        input_types=[
            TensorType(
                DType.float32,
                [scenario.tokens, scenario.hidden_dim],
                device_ref,
            )
        ],
        custom_extensions=[kernels_pkg],
    ) as graph:
        (hidden_in,) = graph.inputs
        assignments_const = ops.constant(
            scenario.assignments, dtype=DType.int32, device=device_ref
        ).tensor
        out = moe._gate_up_linear.grouped_matmul(hidden_in, assignments_const)
        graph.output(out)
    print(f"[{label}] compiling graph complete, launching inference")

    try:
        session = InferenceSession(devices=[runtime_device], logging="op")
    except TypeError:
        session = InferenceSession(devices=[runtime_device])  # type: ignore[call-arg]
    if LogLevel is not None:
        try:
            session.set_mojo_log_level(LogLevel.TRACE)
        except AttributeError:
            pass
    if GPUProfilingMode is not None:
        try:
            session.gpu_profiling(GPUProfilingMode.DETAILED)
        except AttributeError:
            pass
    weights_registry = {
        "experts.gate_up_proj.weight.q": scenario.gate_q,
        "experts.gate_up_proj.weight.e": scenario.gate_e,
    }
    model = session.load(graph, weights_registry=weights_registry)
    (result_tensor,) = model.execute(
        Tensor.from_numpy(scenario.hidden).to(runtime_device)
    )
    output = result_tensor.to(CPU()).to_numpy()

    if enable_compare_logging and device_kind == "gpu":
        os.environ.setdefault("GPTOSS_MXFP4_COMPARE_CPU", "1")

    return output, label


def _write_log(log_path: Path, payload: Dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="MXFP4 grouped matmul repro harness")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument(
        "--compare", action="store_true", help="Run both GPU and CPU and diff outputs"
    )
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--moe-dim", type=int, default=32)
    parser.add_argument("--experts", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--kernels",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "packages"
        / "mojo-kernels"
        / "kernels"
        / "dist",
    )
    parser.add_argument(
        "--dump", type=Path, help="Path to save the primary output tensor (.npy)"
    )
    parser.add_argument(
        "--log",
        type=Path,
        help="Optional JSON log file capturing config and diff stats",
    )
    args = parser.parse_args()

    scenario = _generate_scenario(
        hidden_dim=args.hidden_dim,
        moe_dim=args.moe_dim,
        num_experts=args.experts,
        tokens=args.tokens,
        seed=args.seed,
    )

    kernels_path = args.kernels.resolve()
    if not kernels_path.exists():
        raise FileNotFoundError(f"Kernel path not found: {kernels_path}")
    custom_extension = kernels_path
    if kernels_path.is_dir():
        packages = sorted(kernels_path.glob("*.mojopkg"))
        if not packages:
            raise FileNotFoundError(
                f"No .mojopkg files found under {kernels_path}"
            )
        custom_extension = packages[0]
        existing_stdlib = os.environ.get("MOJO_PACKAGE_LIBRARY_PATH", "")
        if str(kernels_path) not in existing_stdlib.split(os.pathsep):
            joined = (
                f"{existing_stdlib}{os.pathsep}{kernels_path}"
                if existing_stdlib
                else str(kernels_path)
            )
            os.environ["MOJO_PACKAGE_LIBRARY_PATH"] = joined

    primary_output, primary_label = _run_once(
        scenario,
        args.device,
        custom_extension,
        enable_compare_logging=args.compare,
    )
    print(f"Primary run ({primary_label}) complete. shape={primary_output.shape}")

    diff_stats: Dict[str, Any] | None = None
    if args.compare:
        secondary_device = "cpu" if args.device == "gpu" else "gpu"
        try:
            secondary_output, secondary_label = _run_once(
                scenario,
                secondary_device,
                custom_extension,
                enable_compare_logging=False,
            )
            diff = primary_output - secondary_output
            diff_stats = {
                "primary": primary_label,
                "secondary": secondary_label,
                "max_abs": float(np.max(np.abs(diff))),
                "mean_abs": float(np.mean(np.abs(diff))),
                "l2": float(np.linalg.norm(diff)),
            }
            print(
                "Diff stats:",
                json.dumps(
                    {
                        k: round(v, 6) if isinstance(v, float) else v
                        for k, v in diff_stats.items()
                    }
                ),
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Secondary run ({secondary_device}) failed: {exc}")

    if args.dump:
        args.dump.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.dump, primary_output)
        print(f"Saved tensor to {args.dump}")

    if args.log:
        payload = {
            "config": {
                "device": args.device,
                "compare": args.compare,
                "hidden_dim": args.hidden_dim,
            "moe_dim": args.moe_dim,
            "experts": args.experts,
            "tokens": args.tokens,
            "seed": args.seed,
            "kernels": str(kernels_path),
        },
        "diff": diff_stats,
    }
        _write_log(args.log, payload)
        print(f"Wrote log to {args.log}")


if __name__ == "__main__":
    main()
