#!/usr/bin/env python3
"""Build the MXFP4 Mojo kernels via Bazel and echo the artifact path."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

TARGET = "//packages/mojo-kernels/kernels:mxfp4_kernels_pkg"
ARTIFACT = Path("bazel-bin/packages/mojo-kernels/kernels/mxfp4_kernels.mojopkg")
DIST_DIR = Path("packages/mojo-kernels/kernels/dist")
DIST_ARTIFACT = DIST_DIR / "mxfp4_kernels.mojopkg"
METADATA = DIST_DIR / "mxfp4_kernels.json"


def _run(cmd: list[str]) -> int:
    env = os.environ.copy()
    env.setdefault("PIXICMD", "pixi run --")
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    os.chdir(repo)

    rc = _run(["bazel", "build", TARGET])
    if rc != 0:
        sys.exit(rc)

    artifact = repo / ARTIFACT
    if not artifact.exists():
        print(
            "Bazel reported success but artifact was not found at", artifact,
            file=sys.stderr,
        )
        sys.exit(1)

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    try:
        DIST_ARTIFACT.unlink()
    except FileNotFoundError:
        pass
    shutil.copy2(artifact, DIST_ARTIFACT)

    metadata = {
        "artifact": str(DIST_ARTIFACT.resolve()),
        "source": str(artifact.resolve()),
        "git_commit": _git_commit(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    METADATA.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Built MXFP4 kernels: {DIST_ARTIFACT}")
    print(
        "Export GPTOSS_MXFP4_KERNELS=$(pwd)/packages/mojo-kernels/kernels/dist "
        "before launching MAX."
    )


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return result.stdout.strip()
    except Exception:  # pragma: no cover - fallback when git missing
        return "unknown"


if __name__ == "__main__":
    main()
