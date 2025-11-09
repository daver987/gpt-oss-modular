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
    prefix = env.get("CONDA_PREFIX")
    if prefix:
        ld_paths = [f"{prefix}/lib"]
        existing = env.get("LD_LIBRARY_PATH")
        if existing:
            ld_paths.append(existing)
        env["LD_LIBRARY_PATH"] = ":".join(ld_paths)
    env.setdefault("BAZEL_REPO_CONTENTS_CACHE", "/tmp/bazel_repo_cache")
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
    _copy_stdlib(DIST_DIR)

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


def _copy_stdlib(dist_dir: Path) -> None:
    """Ship stdlib.mojopkg alongside the custom package for runtime imports."""

    mojo_bin = os.environ.get("MOJO_BIN") or shutil.which("mojo")
    if not mojo_bin:
        print("Warning: mojo binary not found; stdlib.mojopkg not copied.")
        return
    stdlib_src = (
        Path(mojo_bin).resolve().parents[1] / "lib" / "mojo" / "stdlib.mojopkg"
    )
    if not stdlib_src.exists():
        print(
            f"Warning: expected stdlib at {stdlib_src}, skipping stdlib copy.",
            file=sys.stderr,
        )
        return
    stdlib_dest = dist_dir / "stdlib.mojopkg"
    try:
        shutil.copy2(stdlib_src, stdlib_dest)
    except OSError as exc:  # pragma: no cover - defensive
        print(f"Warning: failed to copy stdlib.mojopkg: {exc}", file=sys.stderr)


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
