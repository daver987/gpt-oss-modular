from __future__ import annotations

import json
from pathlib import Path

import pytest

import sys


sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts import prepare_model as prep


@pytest.fixture
def temp_cache(tmp_path: Path) -> Path:
    return tmp_path / "cache"


def test_prepare_dummy_creates_manifest(temp_cache: Path) -> None:
    path = prep.prepare_model(
        model_id="dummy/model", cache_dir=temp_cache, use_dummy=True
    )
    manifest = path / prep.MANIFEST_NAME
    assert manifest.exists()
    data = json.loads(manifest.read_text())
    # dummy fixture contains config.json and dummy.txt
    assert "config.json" in data
    assert "dummy.txt" in data


def test_prepare_dummy_is_idempotent(temp_cache: Path) -> None:
    first = prep.prepare_model(
        model_id="dummy/model", cache_dir=temp_cache, use_dummy=True
    )
    manifest_path = first / prep.MANIFEST_NAME
    old_manifest = manifest_path.read_text()
    second = prep.prepare_model(
        model_id="dummy/model", cache_dir=temp_cache, use_dummy=True
    )
    assert second == first
    assert manifest_path.read_text() == old_manifest


def test_prepare_dummy_detects_mutation(temp_cache: Path) -> None:
    path = prep.prepare_model(
        model_id="dummy/model", cache_dir=temp_cache, use_dummy=True
    )
    target_file = path / "dummy.txt"
    target_file.write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError):
        prep.prepare_model(model_id="dummy/model", cache_dir=temp_cache, use_dummy=True)
