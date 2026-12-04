from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

from kvbench.gates.ruler_longbench import RULER_TASKS, run_ruler_longbench_gate
from kvbench.runner.harness_backend import HarnessBackendError, sample_per_task
from kvbench.tables.build import TableBuildError, collect_rows

_CHECKOUT = Path(os.environ.get("KVBENCH_KVPRESS_SOURCE", Path(__file__).resolve().parents[3] / "kvpress-src"))

requires_checkout = pytest.mark.skipif(
    not (_CHECKOUT / "evaluation" / "evaluate.py").is_file() or shutil.which("git") is None,
    reason="needs the pinned kvpress checkout, and git to verify it (see kvbench/README.md)",
)


def test_sample_per_task_is_deterministic_head_per_task() -> None:
    frame = pd.DataFrame(
        {
            "task": ["b", "a", "a", "b", "a"],
            "value": [0, 1, 2, 3, 4],
        }
    )
    sampled = sample_per_task(frame, 2)
    assert sampled[sampled["task"] == "a"]["value"].tolist() == [1, 2]
    assert sampled[sampled["task"] == "b"]["value"].tolist() == [0, 3]
    with pytest.raises(HarnessBackendError):
        sample_per_task(frame, 0)


def test_table_builder_rejects_missing_provenance(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text("{}", encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps({"scores": {}}), encoding="utf-8")
    with pytest.raises(TableBuildError, match="provenance"):
        collect_rows(tmp_path)


@requires_checkout
def test_ruler_longbench_gate_end_to_end(tmp_path: Path) -> None:
    evidence = run_ruler_longbench_gate(workspace=tmp_path / "gate", checkout=_CHECKOUT)
    assert set(evidence["benchmarks"]) == {"ruler", "longbench"}
    ruler = evidence["benchmarks"]["ruler"]
    assert ruler["row_count"] == len(RULER_TASKS)
    assert set(ruler["scores"]) == set(RULER_TASKS)
    assert set(evidence["benchmarks"]["longbench"]["scores"]) == {"narrativeqa"}
    for benchmark in evidence["benchmarks"].values():
        assert set(benchmark["artifact_sha256"]) == {
            "config.json",
            "predictions.csv",
            "metrics.json",
            "log.txt",
        }
    names = {check["name"] for check in evidence["sabotage_checks"]}
    assert {
        "wrong_checkout_commit_refused",
        "official_scorer_sensitivity",
        "tampered_metrics_detected",
        "tampered_table_provenance_detected",
        "missing_official_column_refused",
        "answer_limit_envelope_enforced",
        "unlabeled_development_backend_refused",
        "nonpositive_sample_count_refused",
    } == names
    assert evidence["table_rows"] == len(RULER_TASKS) + 1
    assert evidence["done_marker"] == "absent"
