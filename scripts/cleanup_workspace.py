#!/usr/bin/env python3
"""Remove stray cache directories or duplicate src trees from the workspace root.

Run this from inside gptoss-120-server after any tooling accidentally writes to
the parent workspace.  Use --dry-run to see what would be removed.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the actions without deleting anything.",
    )
    return parser.parse_args(argv)


def _remove_path(path: Path, *, dry_run: bool) -> None:
    if dry_run:
        print(f"[dry-run] Would remove {path}")
        return

    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()
    print(f"Removed {path}")


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    project_root = Path(__file__).resolve().parents[1]
    workspace_root = project_root.parent

    targets = [
        workspace_root / "src",
        workspace_root / ".pytest_cache",
        workspace_root / ".ruff_cache",
    ]

    for target in targets:
        if not target.exists():
            continue
        if project_root in target.parents:
            # Extra safety guard: never delete anything inside the repo itself.
            print(f"Skipping {target} (inside project root)")
            continue
        _remove_path(target, dry_run=args.dry_run)

    if not any(path.exists() for path in targets):
        print("No stray workspace directories found.")


if __name__ == "__main__":
    main()
