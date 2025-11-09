#!/usr/bin/env python
"""Download or synthesise GPT-OSS MXFP4 weights into a local cache.

Usage examples:
    python tools/prepare_model.py --model openai/gpt-oss-20b
    python tools/prepare_model.py --model stub --dummy --cache-dir ./tmp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Iterable

try:
    from huggingface_hub import snapshot_download
except ModuleNotFoundError:  # pragma: no cover - optional when running dummy mode only
    snapshot_download = None  # type: ignore

DEFAULT_CACHE = Path("~/.cache/gptoss-mxfp4").expanduser()
DUMMY_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "integration"
    / "fixtures"
    / "mxfp4_dummy"
)
MANIFEST_NAME = "manifest.json"


def _slug(model_id: str) -> str:
    return model_id.replace("/", "--")


def _target_dir(cache_dir: Path, model_id: str, revision: str | None) -> Path:
    base = cache_dir / _slug(model_id)
    if revision:
        return base / revision
    return base


def _iter_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_manifest(root: Path) -> dict[str, str]:
    manifest = {}
    for path in _iter_files(root):
        if path.name == MANIFEST_NAME:
            continue
        manifest[str(path.relative_to(root))] = _hash_file(path)
    return manifest


def _load_manifest(root: Path) -> dict[str, str] | None:
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.exists():
        return None
    with manifest_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_manifest(root: Path, manifest: dict[str, str]) -> None:
    (root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _ensure_manifest(root: Path) -> None:
    new_manifest = _compute_manifest(root)
    existing = _load_manifest(root)
    if existing is not None and existing != new_manifest:
        missing = sorted(set(existing) ^ set(new_manifest))
        raise ValueError(
            "Existing manifest mismatch for %s. Differing entries: %s" % (root, missing)
        )
    _write_manifest(root, new_manifest)


def _copy_dummy(target: Path) -> None:
    if not DUMMY_SOURCE.exists():
        raise RuntimeError(f"Dummy fixture not found: {DUMMY_SOURCE}")
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(DUMMY_SOURCE, target)


def _download_model(model_id: str, revision: str | None, target: Path) -> None:
    if snapshot_download is None:
        raise RuntimeError("huggingface_hub is required for real model downloads")
    snapshot_download(
        repo_id=model_id,
        revision=revision,
        local_dir=target,
        local_dir_use_symlinks=False,
        resume_download=True,
    )


def prepare_model(
    *,
    model_id: str,
    cache_dir: Path = DEFAULT_CACHE,
    revision: str | None = None,
    use_dummy: bool = False,
) -> Path:
    cache_dir = cache_dir.expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = _target_dir(cache_dir, model_id, revision)
    if target.exists():
        _ensure_manifest(target)
        return target
    if use_dummy:
        _copy_dummy(target)
    else:
        _download_model(model_id, revision, target)
    _ensure_manifest(target)
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Hugging Face repo id, e.g. openai/gpt-oss-20b"
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE),
        help="Cache directory (default: %(default)s)",
    )
    parser.add_argument("--revision", default=None, help="Optional model revision/tag")
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Generate synthetic weights instead of downloading",
    )
    args = parser.parse_args(argv)

    prepared = prepare_model(
        model_id=args.model,
        cache_dir=Path(args.cache_dir),
        revision=args.revision,
        use_dummy=args.dummy,
    )
    print(prepared)


if __name__ == "__main__":
    main()
