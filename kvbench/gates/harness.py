"""Small fail-loud harness shared by correctness gates and sabotage checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence


class GateFailure(AssertionError):
    """Raised when a correctness gate or its sabotage self-check fails."""


@dataclass(frozen=True)
class GateResult:
    """One successful named gate result."""

    name: str


def run_gates(gates: Mapping[str, Callable[[], None]]) -> list[GateResult]:
    """Run gates in registration order and stop at the first failure."""
    results: list[GateResult] = []
    for name, gate in gates.items():
        try:
            gate()
        except GateFailure:
            raise
        except Exception as exc:
            raise GateFailure(f"gate {name!r} failed: {exc}") from exc
        results.append(GateResult(name=name))
    return results


def expect_failure(
    name: str,
    sabotage: Callable[[], None],
    expected_exception: type[BaseException],
    *,
    contains: str | None = None,
) -> None:
    """Prove that a planted defect reaches its intended failure path."""
    try:
        sabotage()
    except expected_exception as exc:
        if contains is not None and contains not in str(exc):
            raise GateFailure(
                f"sabotage {name!r} failed for the wrong reason: {exc}"
            ) from exc
        return
    except Exception as exc:
        raise GateFailure(
            f"sabotage {name!r} raised {type(exc).__name__}, expected "
            f"{expected_exception.__name__}"
        ) from exc
    raise GateFailure(f"sabotage {name!r} unexpectedly passed")


def assert_hash_sensitive(
    hasher: Callable[[dict[str, Any]], str],
    base: dict[str, Any],
    variants: Sequence[dict[str, Any]],
) -> None:
    """Require every supplied runtime mutation to change the run identity."""
    base_hash = hasher(base)
    for index, variant in enumerate(variants):
        if hasher(variant) == base_hash:
            raise GateFailure(f"hash did not change for variant {index}")

