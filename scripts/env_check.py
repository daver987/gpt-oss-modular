#!/usr/bin/env python3
"""
Lightweight environment diagnostic script for the Pixi workflow.

Prints Python version, platform, Pixi package roots, toolchain availability
(Pixi, Bazel, Mojo, MAX), and GPU presence so contributors can confirm
prerequisites quickly.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from typing import Iterable


def _run(command: list[str]) -> tuple[int, str, str]:
    """Run a subprocess and return (rc, stdout, stderr)."""

    proc = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _print_header(title: str) -> None:
    print(f"\n=== {title} ===")


def _print_path(label: str, path: str | None) -> None:
    print(f"{label:<20}: {path or 'not found'}")


def _print_version(
    label: str, binary: str, args: Iterable[str] = ("--version",)
) -> None:
    path = shutil.which(binary)
    if not path:
        print(f"{label:<20}: not found")
        return
    ret, stdout, stderr = _run([binary, *args])
    version = stdout or stderr or f"exit code {ret}"
    print(f"{label:<20}: {path} ({version})")


def _print_gpu_info() -> None:
    nvidia = shutil.which("nvidia-smi")
    rocminfo = shutil.which("rocminfo")
    if nvidia:
        ret, stdout, stderr = _run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version",
                "--format=csv,noheader",
            ]
        )
        payload = stdout or stderr or f"exit code {ret}"
        first_line = payload.splitlines()[0] if payload else "unavailable"
        print(f"NVIDIA GPU         : {first_line}")
    elif rocminfo:
        ret, stdout, stderr = _run(["rocminfo"])
        status = "available" if ret == 0 else f"exit code {ret}"
        print(f"AMD GPU (rocminfo) : {status}")
    else:
        print("GPU tools          : none detected (install nvidia-smi or rocminfo)")


def main() -> None:
    _print_header("Environment Diagnostics")
    print(f"Python executable  : {sys.executable}")
    print(f"Python version     : {sys.version.replace(chr(10), ' ')}")
    print(f"Platform           : {sys.platform}")

    _print_header("Tooling")
    _print_path("Pixi executable", shutil.which("pixi"))
    _print_version("Bazel", "bazel", ("version",))
    _print_version("Mojo CLI", "mojo")
    _print_version("MAX CLI", "max", ("--version",))
    _print_gpu_info()

    _print_header("Python Site-Packages")
    ret, stdout, stderr = _run(
        ["python", "-c", "import site, json; print(json.dumps(site.getsitepackages()))"]
    )
    if ret == 0 and stdout:
        try:
            paths = json.loads(stdout)
        except json.JSONDecodeError:
            paths = []
        if paths:
            for path in paths:
                print(f"  - {path}")
            return
    print(f"Unavailable ({stderr or 'unknown error'})")


if __name__ == "__main__":
    main()
