from __future__ import annotations

import json
import platform
from copy import deepcopy
from pathlib import Path

import pytest

from kvbench.gates.environment import (
    GateFailure,
    validate_dataset_manifest,
    validate_version_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = REPO_ROOT / "kvbench" / "configs"


def test_committed_dataset_manifest_is_immutable() -> None:
    manifest = json.loads((CONFIG_ROOT / "datasets.json").read_text(encoding="utf-8"))
    validate_dataset_manifest(manifest)


def test_ruler_manifest_registers_the_32768_tier() -> None:
    # The RULER 32768 artifact is registered as a fourth tier, mirroring the three
    # existing tiers, and the pinned-manifest validator (pinned lengths + whole-file pin)
    # accepts it.
    manifest = json.loads((CONFIG_ROOT / "datasets.json").read_text(encoding="utf-8"))
    ruler = manifest["datasets"]["ruler"]
    assert ruler["configurations"] == ["4096", "8192", "16384", "32768"]
    tier = next(
        artifact
        for artifact in ruler["artifacts"]
        if artifact["path"] == "32768/test-00000-of-00001.parquet"
    )
    assert tier["sha256"] == (
        "0802c68b1405ce0e0917222e421cc5b239bb8ebc1cc0df8a35e7544e1f1d5f4f"
    )
    assert tier["size_bytes"] == 390123600
    validate_dataset_manifest(manifest)


def test_sabotage_mutable_dataset_revision_is_rejected() -> None:
    manifest = json.loads((CONFIG_ROOT / "datasets.json").read_text(encoding="utf-8"))
    changed = deepcopy(manifest)
    changed["datasets"]["ruler"]["revision"] = "main"
    with pytest.raises(GateFailure, match="immutable revision"):
        validate_dataset_manifest(changed)


def test_sabotage_bad_artifact_digest_is_rejected() -> None:
    manifest = json.loads((CONFIG_ROOT / "datasets.json").read_text(encoding="utf-8"))
    changed = deepcopy(manifest)
    changed["datasets"]["ruler"]["artifacts"][0]["sha256"] = "bad"
    with pytest.raises(GateFailure, match="artifact SHA-256"):
        validate_dataset_manifest(changed)


def test_sabotage_valid_looking_artifact_tamper_is_rejected() -> None:
    manifest = json.loads((CONFIG_ROOT / "datasets.json").read_text(encoding="utf-8"))
    changed = deepcopy(manifest)
    changed["datasets"]["ruler"]["artifacts"][0]["sha256"] = "0" * 64
    with pytest.raises(GateFailure, match="registered artifact pins"):
        validate_dataset_manifest(changed)


@pytest.mark.parametrize(
    ("dataset", "field"),
    [
        ("longbench_v1", "configurations"),
        ("ruler", "task_sets"),
        ("needle_corpus", "available_splits"),
    ],
)
def test_sabotage_missing_benchmark_metadata_is_rejected(dataset: str, field: str) -> None:
    manifest = json.loads((CONFIG_ROOT / "datasets.json").read_text(encoding="utf-8"))
    changed = deepcopy(manifest)
    del changed["datasets"][dataset][field]
    with pytest.raises(GateFailure, match="fields|configuration|task sets"):
        validate_dataset_manifest(changed)


def test_sabotage_wrong_ruler_split_is_rejected() -> None:
    manifest = json.loads((CONFIG_ROOT / "datasets.json").read_text(encoding="utf-8"))
    changed = deepcopy(manifest)
    changed["datasets"]["ruler"]["split"] = "train"
    with pytest.raises(GateFailure, match="task sets or split"):
        validate_dataset_manifest(changed)


_ON_LOCKED_PLATFORM = platform.system() == "Linux" and platform.machine() == "x86_64"


def test_committed_version_manifest_matches_pyproject_and_lock() -> None:
    validate_version_manifest(REPO_ROOT, check_runtime=False)


@pytest.mark.skipif(
    not _ON_LOCKED_PLATFORM,
    reason="requirements.lock targets Linux x86_64 with CUDA 12.6 wheels",
)
def test_installed_runtime_matches_lock() -> None:
    validate_version_manifest(REPO_ROOT)


def test_sabotage_changed_pin_is_rejected(tmp_path: Path) -> None:
    manifest = json.loads((CONFIG_ROOT / "versions.json").read_text(encoding="utf-8"))
    manifest["direct_packages"]["numpy"] = "0.0.0"
    changed = tmp_path / "versions.json"
    changed.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(GateFailure, match="numpy"):
        validate_version_manifest(REPO_ROOT, manifest_path=changed, check_runtime=False)


def test_sabotage_transitive_pin_drift_is_rejected(tmp_path: Path) -> None:
    manifest = json.loads((CONFIG_ROOT / "versions.json").read_text(encoding="utf-8"))
    manifest["resolved_packages"]["networkx"] = "0.0.0"
    changed = tmp_path / "versions.json"
    changed.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(GateFailure, match="networkx"):
        validate_version_manifest(REPO_ROOT, manifest_path=changed, check_runtime=False)


def test_sabotage_false_kvpress_source_identity_is_rejected(tmp_path: Path) -> None:
    manifest = json.loads((CONFIG_ROOT / "versions.json").read_text(encoding="utf-8"))
    manifest["kvpress_source"]["commit"] = "0" * 40
    manifest["kvpress_source"]["distribution_sha256"] = "0" * 64
    changed = tmp_path / "versions.json"
    changed.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(GateFailure, match="source release or commit"):
        validate_version_manifest(REPO_ROOT, manifest_path=changed, check_runtime=False)


def test_added_tiers_tasks_and_datasets_are_accepted() -> None:
    manifest = json.loads((CONFIG_ROOT / "datasets.json").read_text(encoding="utf-8"))
    grown = deepcopy(manifest)
    grown["datasets"]["ruler"]["configurations"].append("65536")
    grown["datasets"]["ruler"]["artifacts"].append(
        {"path": "65536/test-00000-of-00001.parquet", "sha256": "a" * 64, "size_bytes": 1}
    )
    grown["datasets"]["longbench_v1"]["configurations"].append("lsht")
    grown["datasets"]["longbench_v1"]["artifacts"].append(
        {"path": "lsht/test-00000-of-00001.parquet", "sha256": "b" * 64, "size_bytes": 1}
    )
    grown["datasets"]["my_dataset"] = {
        "repository_id": "someone/my-dataset",
        "revision": "c" * 40,
        "artifacts": [{"path": "data.parquet", "sha256": "d" * 64, "size_bytes": 1}],
    }
    validate_dataset_manifest(grown)
    # ...while the paper's own artifacts stay pinned
    grown["datasets"]["ruler"]["artifacts"][0]["size_bytes"] += 1
    with pytest.raises(GateFailure, match="registered artifact pins"):
        validate_dataset_manifest(grown)
