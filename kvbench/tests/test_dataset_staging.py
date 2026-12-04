from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from kvbench.runner.datasets import (
    ArtifactNotOnHubError,
    DatasetFetchError,
    load_manifest,
    main,
    require_receipted_dataset,
    stage_dataset,
    verify_dataset,
)

_PAYLOADS = {
    "corpus/part-a.bin": b"test-only artifact bytes A\n" * 64,
    "corpus/part-b.bin": b"test-only artifact bytes B\n" * 96,
}


def _manifest() -> dict:
    return {
        "fixture_set": {
            "repository_id": "test-only/fixture-set",
            "revision": "a" * 40,
            "runtime_role": "test_only_fixture",
            "artifacts": [
                {
                    "path": path,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "size_bytes": len(payload),
                }
                for path, payload in sorted(_PAYLOADS.items())
            ],
        }
    }


def _downloader(repository_id, revision, artifact_path, destination: Path):
    assert repository_id == "test-only/fixture-set"
    assert revision == "a" * 40
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(_PAYLOADS[artifact_path])


def test_stage_verify_and_receipt_round_trip(tmp_path: Path, monkeypatch) -> None:
    evidence = stage_dataset(
        "fixture_set", tmp_path, manifest=_manifest(), downloader=_downloader
    )
    assert evidence["total_bytes"] == sum(map(len, _PAYLOADS.values()))
    receipt = tmp_path / "fixture_set" / "VERIFICATION.json"
    assert json.loads(receipt.read_text(encoding="utf-8")) == evidence
    monkeypatch.setattr(
        "kvbench.runner.datasets.load_manifest", lambda: _manifest()
    )
    handed_over = require_receipted_dataset("fixture_set", tmp_path)
    assert handed_over == tmp_path / "fixture_set"
    live = verify_dataset("fixture_set", tmp_path, manifest=_manifest())
    assert live == evidence


def test_corrupted_artifact_is_named_and_refused(tmp_path: Path) -> None:
    stage_dataset(
        "fixture_set", tmp_path, manifest=_manifest(), downloader=_downloader
    )
    victim = tmp_path / "fixture_set" / "corpus" / "part-a.bin"
    payload = bytearray(victim.read_bytes())
    payload[0] ^= 0xFF
    victim.write_bytes(bytes(payload))
    with pytest.raises(DatasetFetchError, match="part-a.bin digest"):
        verify_dataset("fixture_set", tmp_path, manifest=_manifest())


def test_wrong_download_bytes_refuse_and_remove_the_artifact(
    tmp_path: Path,
) -> None:
    def hostile(repository_id, revision, artifact_path, destination: Path):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"not the pinned bytes")

    with pytest.raises(DatasetFetchError, match="bytes, manifest pins"):
        stage_dataset(
            "fixture_set", tmp_path, manifest=_manifest(), downloader=hostile
        )
    assert not (tmp_path / "fixture_set" / "corpus" / "part-a.bin").exists()
    assert not (tmp_path / "fixture_set" / "VERIFICATION.json").exists()


def test_traversal_artifact_path_is_refused(tmp_path: Path) -> None:
    manifest = _manifest()
    manifest["fixture_set"]["artifacts"][0]["path"] = "../escape.bin"
    with pytest.raises(DatasetFetchError, match="normalized relative"):
        stage_dataset(
            "fixture_set", tmp_path, manifest=manifest, downloader=_downloader
        )


def test_unregistered_key_is_refused(tmp_path: Path) -> None:
    with pytest.raises(DatasetFetchError, match="not registered"):
        verify_dataset("no_such_set", tmp_path, manifest=_manifest())


def test_tampered_receipt_is_refused(tmp_path: Path, monkeypatch) -> None:
    stage_dataset(
        "fixture_set", tmp_path, manifest=_manifest(), downloader=_downloader
    )
    receipt = tmp_path / "fixture_set" / "VERIFICATION.json"
    doctored = json.loads(receipt.read_text(encoding="utf-8"))
    doctored["total_bytes"] += 1
    receipt.write_text(json.dumps(doctored), encoding="utf-8")
    monkeypatch.setattr(
        "kvbench.runner.datasets.load_manifest", lambda: _manifest()
    )
    with pytest.raises(DatasetFetchError, match="disagrees with its receipt"):
        require_receipted_dataset("fixture_set", tmp_path)


def test_missing_receipt_is_refused(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "kvbench.runner.datasets.load_manifest", lambda: _manifest()
    )
    with pytest.raises(DatasetFetchError, match="no VERIFICATION.json"):
        require_receipted_dataset("fixture_set", tmp_path)


def test_cli_verify_only_names_the_missing_tree(tmp_path: Path, capsys) -> None:
    code = main(["--data-root", str(tmp_path), "--verify-only",
                 "--only", "needle_corpus"])
    assert code == 1
    assert "missing on disk" in capsys.readouterr().err


def test_committed_manifest_is_itself_valid(tmp_path: Path) -> None:
    """The staging validator accepts every committed entry (structure only:
    full-hex revisions and digests, positive sizes, safe relative paths)."""
    manifest = load_manifest()
    for key in manifest:
        with pytest.raises(DatasetFetchError, match="missing on disk"):
            verify_dataset(key, tmp_path, manifest=manifest)


def _hub_without_part_b(repository_id, revision, artifact_path, destination: Path):
    if artifact_path == "corpus/part-b.bin":
        raise ArtifactNotOnHubError("not served at the pinned revision")
    _downloader(repository_id, revision, artifact_path, destination)


def test_artifact_missing_from_the_hub_is_recorded_as_not_staged(
    tmp_path: Path, monkeypatch
) -> None:
    evidence = stage_dataset(
        "fixture_set", tmp_path, manifest=_manifest(), downloader=_hub_without_part_b
    )
    assert [item["path"] for item in evidence["artifacts"]] == ["corpus/part-a.bin"]
    payload_b = _PAYLOADS["corpus/part-b.bin"]
    assert evidence["not_staged"] == [
        {
            "path": "corpus/part-b.bin",
            "sha256": hashlib.sha256(payload_b).hexdigest(),
            "size_bytes": len(payload_b),
        }
    ]
    monkeypatch.setattr("kvbench.runner.datasets.load_manifest", lambda: _manifest())
    assert require_receipted_dataset("fixture_set", tmp_path) == tmp_path / "fixture_set"
    # A verified copy placed later is noticed, and restaging records it as staged.
    placed = tmp_path / "fixture_set" / "corpus" / "part-b.bin"
    placed.write_bytes(payload_b)
    with pytest.raises(DatasetFetchError, match="restage"):
        require_receipted_dataset("fixture_set", tmp_path)
    restaged = stage_dataset(
        "fixture_set", tmp_path, manifest=_manifest(), downloader=_hub_without_part_b
    )
    assert "not_staged" not in restaged
    assert require_receipted_dataset("fixture_set", tmp_path) == tmp_path / "fixture_set"


def test_download_failure_other_than_absence_still_refuses(tmp_path: Path) -> None:
    def offline(repository_id, revision, artifact_path, destination: Path):
        raise ConnectionError("network unreachable")

    with pytest.raises(DatasetFetchError, match="ConnectionError"):
        stage_dataset("fixture_set", tmp_path, manifest=_manifest(), downloader=offline)
    assert not (tmp_path / "fixture_set" / "VERIFICATION.json").exists()


def test_pre_placed_artifact_is_accepted_without_download(tmp_path: Path) -> None:
    placed = tmp_path / "fixture_set" / "corpus" / "part-b.bin"
    placed.parent.mkdir(parents=True)
    placed.write_bytes(_PAYLOADS["corpus/part-b.bin"])

    def hub_without_part_b(repository_id, revision, artifact_path, destination: Path):
        assert artifact_path != "corpus/part-b.bin", "a verified file must not be re-fetched"
        _downloader(repository_id, revision, artifact_path, destination)

    evidence = stage_dataset(
        "fixture_set", tmp_path, manifest=_manifest(), downloader=hub_without_part_b
    )
    assert evidence["total_bytes"] == sum(map(len, _PAYLOADS.values()))
