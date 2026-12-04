"""The needle-engine gate (gates/needle_engine.py) and its individual checks."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

from kvbench.engine.gqa import sum_query_head_votes
from kvbench.gates.harness import GateFailure
from kvbench.gates.needle_engine import (
    assert_method_blind_engine,
    compare_nontiming_artifacts,
    run_needle_engine_gate,
    validate_result_provenance,
    verify_grouped_aggregation,
)
from kvbench.runner.identity import config_hash
from kvbench.tests.factories import resolved_run_config


KVBENCH_ROOT = Path(__file__).resolve().parents[1]


def _artifact_folders(tmp_path: Path) -> tuple[Path, Path]:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    stable = {
        "config.json": b"{}",
        "cases.jsonl": b'{"value":1}\n',
        "predictions.jsonl": b'{"value":2}\n',
        "cache_metrics.jsonl": b'{"value":3}\n',
        "metrics.json": b'{"value":4}\n',
        "log.txt": b"complete\n",
    }
    for name, payload in stable.items():
        (first / name).write_bytes(payload)
        (second / name).write_bytes(payload)
    (first / "timing.jsonl").write_text('{"clock":1}\n', encoding="utf-8")
    (second / "timing.jsonl").write_text('{"clock":2}\n', encoding="utf-8")
    return first, second


def test_nontiming_artifact_comparator_allows_only_timing_bytes_to_differ(tmp_path: Path) -> None:
    first, second = _artifact_folders(tmp_path)
    hashes = compare_nontiming_artifacts(first, second)
    assert "timing.jsonl" not in hashes
    assert set(hashes) == {
        "config.json",
        "cases.jsonl",
        "predictions.jsonl",
        "cache_metrics.jsonl",
        "metrics.json",
        "log.txt",
    }


def test_sabotage_changed_nontiming_artifact_is_rejected(tmp_path: Path) -> None:
    first, second = _artifact_folders(tmp_path)
    (second / "predictions.jsonl").write_text('{"value":999}\n', encoding="utf-8")
    with pytest.raises(GateFailure, match="predictions.jsonl"):
        compare_nontiming_artifacts(first, second)


def test_engine_dependency_and_method_name_checks_are_live(tmp_path: Path) -> None:
    assert_method_blind_engine(KVBENCH_ROOT / "engine")
    sabotage = tmp_path / "engine"
    sabotage.mkdir()
    (sabotage / "bad.py").write_text("from kvbench.presses import anything\n", encoding="utf-8")
    with pytest.raises(GateFailure, match="forbidden engine dependency"):
        assert_method_blind_engine(sabotage)
    (sabotage / "bad.py").write_text("contourkv_threshold = 1\n", encoding="utf-8")
    with pytest.raises(GateFailure, match="forbidden scientific logic"):
        assert_method_blind_engine(sabotage)


def test_sabotage_missing_row_provenance_is_rejected(tmp_path: Path) -> None:
    config = resolved_run_config()
    common = {
        "config_hash": config_hash(config),
        "harness_version": "needle-engine-v1",
        "source_commit": config["source"]["commit"],
    }
    for name in ("cases.jsonl", "predictions.jsonl", "cache_metrics.jsonl", "timing.jsonl"):
        (tmp_path / name).write_text(json.dumps(common) + "\n", encoding="utf-8")
    (tmp_path / "metrics.json").write_text(json.dumps(common) + "\n", encoding="utf-8")
    validate_result_provenance(tmp_path, config)
    (tmp_path / "predictions.jsonl").write_text(
        json.dumps({"harness_version": "needle-engine-v1", "source_commit": common["source_commit"]})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(GateFailure, match="config_hash"):
        validate_result_provenance(tmp_path, config)


def test_grouped_aggregation_verifier_accepts_real_sum_and_rejects_mean(
) -> None:
    verify_grouped_aggregation(sum_query_head_votes)

    def impostor(votes: torch.Tensor, *, num_kv_heads: int) -> torch.Tensor:
        group = votes.shape[1] // num_kv_heads
        reshaped = votes.reshape(votes.shape[0], num_kv_heads, group, *votes.shape[2:])
        return reshaped.mean(dim=2)

    with pytest.raises(GateFailure, match="group sum"):
        verify_grouped_aggregation(impostor)


_SABOTAGE_NAMES = {
    "off_by_one_needle_document",
    "duplicate_planted_fact",
    "wrong_kv_head_selection_shape",
    "duplicate_or_unsorted_indices",
    "slice_view_placebo_not_deletion",
    "masking_placebo_keeps_everything",
    "invalid_grouped_query_layout",
    "incorrect_group_aggregation",
    "nonmonotonic_raw_timing",
    "invalid_derived_timing",
    "false_numeric_gpu_peak_on_cpu",
    "false_gpu_peak_in_result_rows",
    "wrong_required_device",
    "changed_nontiming_artifact",
    "forbidden_method_dependency",
    "forbidden_method_logic",
    "forbidden_method_registry_branching",
    "missing_row_provenance",
    "omitted_backend_artifact",
    "nested_engine_module_dependency",
    "dynamic_import_in_engine",
    "edited_registration_refused",
    "malformed_source_identity_refused",
}


def test_needle_engine_gate_end_to_end(tmp_path: Path) -> None:
    """Run the complete development gate: production validation against the disposable
    fixture repository, two repeated 4096-token backend runs, byte comparison,
    provenance and cache accounting, and the full sabotage suite."""
    evidence = run_needle_engine_gate(workspace=tmp_path / "gate")
    assert evidence["context_length_tokens"] == 4096
    assert evidence["case_count"] == 2
    assert evidence["grouped_query_layout"] == {"query_heads": 4, "kv_heads": 2}
    assert set(evidence["nontiming_artifact_sha256"]) == {
        "config.json",
        "cases.jsonl",
        "predictions.jsonl",
        "cache_metrics.jsonl",
        "metrics.json",
        "log.txt",
    }
    assert evidence["cache_accounting"] == {
        "events": 8,
        "expected_layer_bytes": 64 * 2 * (8 + 8) * 4,
        "expected_total_bytes": 2 * 64 * 2 * (8 + 8) * 4,
    }
    assert {check["name"] for check in evidence["sabotage_checks"]} == _SABOTAGE_NAMES
    assert evidence["done_marker"] == "absent"
    assert evidence["publication"] == "none"
    if shutil.which("git") is None:
        assert evidence["fixture_commit"] is None  # a plain fixture directory records no commit
    else:
        assert len(evidence["fixture_commit"]) == 40
    for run_dir in evidence["runs"]:
        assert not (Path(run_dir) / "DONE").exists()
