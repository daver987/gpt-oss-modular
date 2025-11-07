#!/usr/bin/env python3
"""
Lightweight environment diagnostic script for the Pixi workflow.

Prints Python version, platform, Pixi package roots, and MAX CLI availability
so contributors can confirm prerequisites quickly.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys


def _run(command: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def main() -> None:
    print("=== Environment Diagnostics ===")
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.replace(chr(10), ' ')}")
    print(f"Platform          : {sys.platform}")

    pixi_prefix = shutil.which("pixi")
    print(f"Pixi executable   : {pixi_prefix or 'not found'}")

    max_prefix = shutil.which("max")
    if max_prefix:
        ret, stdout, stderr = _run(["max", "--version"])
        version = stdout or stderr or f"exit code {ret}"
        print(f"MAX CLI          : {max_prefix} ({version})")
    else:
        print("MAX CLI          : not found on PATH")

    ret, stdout, _ = _run(
        ["python", "-c", "import site, json; print(json.dumps(site.getsitepackages()))"]
    )
    if ret == 0 and stdout:
        try:
            paths = json.loads(stdout)
        except json.JSONDecodeError:
            paths = []
        print("Site packages     :")
        for path in paths:
            print(f"  - {path}")
    else:
        print("Site packages     : unavailable")


if __name__ == "__main__":
    main()
