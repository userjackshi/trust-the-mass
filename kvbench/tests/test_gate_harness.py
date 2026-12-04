from __future__ import annotations

import pytest

from kvbench.gates.harness import GateFailure, expect_failure, run_gates


def test_gate_harness_runs_all_registered_checks() -> None:
    seen: list[str] = []
    results = run_gates(
        {
            "first": lambda: seen.append("first"),
            "second": lambda: seen.append("second"),
        }
    )
    assert seen == ["first", "second"]
    assert [item.name for item in results] == ["first", "second"]


def test_sabotage_that_does_not_fail_breaks_the_harness() -> None:
    with pytest.raises(GateFailure, match="unexpectedly passed"):
        expect_failure("test-only sabotage", lambda: None, ValueError)


def test_expected_sabotage_failure_is_verified() -> None:
    def fail() -> None:
        raise ValueError("planted defect")

    expect_failure("test-only sabotage", fail, ValueError, contains="planted defect")

