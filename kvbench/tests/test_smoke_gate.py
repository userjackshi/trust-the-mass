from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from kvbench.gates.smoke import run_smoke_gate, smoke_methods

_CHECKOUT = Path(os.environ.get("KVBENCH_KVPRESS_SOURCE", Path(__file__).resolve().parents[3] / "kvpress-src"))

requires_checkout = pytest.mark.skipif(
    not (_CHECKOUT / "evaluation" / "evaluate.py").is_file() or shutil.which("git") is None,
    reason="needs the pinned kvpress checkout, and git to verify it (see kvbench/README.md)",
)


def test_roster_covers_every_plan_method_with_disclosed_skips() -> None:
    runnable, skipped = smoke_methods()
    runnable_ids = {registry_id for _name, registry_id in runnable}
    assert runnable_ids >= {
        "snapkv", "pyramidkv", "tova", "streaming_llm",
        "critical_snapkv", "keydiff", "knorm",
        "compactor",
        # ContourKV's per-layer form ranks by SnapKV window attention, so it needs no
        # reconstruction pass and no tokenizer and runs on the fixture model.
        "contourkv_perlayer",
    }
    skipped_names = {entry["method"] for entry in skipped}
    assert skipped_names >= {
        "CompressKV",
        "Ada-KV", "DuoAttention", "ExpectedAttention", "FastKVzip",
        "KVzap", "KVzip", "ContourKV", "ContourKVEnforced",
    }
    for entry in skipped:
        assert entry["reason"]
        assert entry["must_reinclude"]


@requires_checkout
def test_reduced_smoke_end_to_end(tmp_path: Path) -> None:
    """Two-method smoke through all three benchmarks plus H2O and dense."""
    evidence = run_smoke_gate(
        workspace=tmp_path / "smoke",
        checkout=_CHECKOUT,
        method_filter=["knorm", "tova"],
    )
    by_benchmark: dict[str, set[str]] = {}
    for cell in evidence["cells"]:
        assert cell["status"] == "ok"
        by_benchmark.setdefault(cell["benchmark"], set()).add(cell["method"])
    assert by_benchmark["ruler"] == {"knorm", "tova", "dense"}
    assert by_benchmark["longbench"] == {"knorm", "tova", "dense"}
    assert by_benchmark["needle"] == {"knorm", "tova", "h2o_engine", "dense"}
    assert {check["name"] for check in evidence["sabotage_checks"]} == {
        "unknown_press_registry_id_refused",
        "planted_press_failure_surfaces",
        "h2o_rejects_degenerate_budget",
    }
    assert evidence["done_marker"] == "absent"


def test_a_methods_json_entry_can_declare_its_own_smoke_skip(monkeypatch) -> None:
    import kvbench.gates.smoke as smoke_gate

    roster = dict(smoke_gate.load_roster())
    roster["MyPress"] = {
        "attachment": "reading_time",
        "implementation": "kvpress",
        "registry_id": "my_press",
        "fixture_smoke_skip": {"reason": "downloads a scorer", "must_reinclude": "on real models"},
    }
    roster["MyRunnablePress"] = {
        "attachment": "reading_time",
        "implementation": "kvpress",
        "registry_id": "my_runnable_press",
    }
    monkeypatch.setattr(smoke_gate, "load_roster", lambda: roster)
    runnable, skipped = smoke_gate.smoke_methods()
    assert ("MyRunnablePress", "my_runnable_press") in runnable
    declared = [entry for entry in skipped if entry["method"] == "MyPress"]
    assert declared == [
        {"method": "MyPress", "reason": "downloads a scorer", "must_reinclude": "on real models"}
    ]
