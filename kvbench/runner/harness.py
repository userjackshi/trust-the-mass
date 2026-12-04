# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: official_press configures the registry press as kvpress evaluation/evaluate.py
# EvaluationRunner._setup_press does (the DuoAttention head ratio). See NOTICE.
"""Verified access to the pinned kvpress evaluation harness source.

The kvpress wheel installs the runtime library but omits the top-level evaluation
harness, so the official dataset conventions and scorers come from a DETACHED source
checkout outside this repository (see kvbench/README.md). This module verifies
that checkout against the pinned commit recorded in configs/versions.json before any
scorer import, and refuses a wrong commit or edited tracked files. Nothing from the checkout is
copied into this repository and nothing in it is ever modified.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

_SCORER_MODULES = {
    "longbench": "benchmarks.longbench.calculate_metrics",
    "ruler": "benchmarks.ruler.calculate_metrics",
}


class HarnessSourceError(RuntimeError):
    """Raised when the detached harness checkout cannot be verified."""


def pinned_commit() -> str:
    manifest = json.loads((_CONFIG_DIR / "versions.json").read_text(encoding="utf-8"))
    return manifest["kvpress_source"]["commit"]


def _git_output(root: Path, *arguments: str) -> str:
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("GIT_")}
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            env=environment,
        )
    except OSError as exc:
        raise HarnessSourceError(
            f"git is needed to verify the kvpress checkout at {root}: {exc}"
        ) from exc
    if completed.returncode != 0:
        raise HarnessSourceError(
            f"git {' '.join(arguments)} failed in {root}: {completed.stderr.strip()}"
        )
    return completed.stdout.strip()


@dataclass(frozen=True)
class HarnessSource:
    """One verified checkout of the pinned kvpress source."""

    root: Path
    commit: str

    @property
    def evaluation_dir(self) -> Path:
        return self.root / "evaluation"


def verify_harness_source(root: Path) -> HarnessSource:
    """Verify the checkout commit and cleanliness against the pinned identity."""
    root = Path(root).resolve()
    if not (root / "evaluation" / "evaluate.py").is_file():
        raise HarnessSourceError(f"not a kvpress source checkout: {root}")
    commit = _git_output(root, "rev-parse", "HEAD")
    expected = pinned_commit()
    if commit != expected:
        raise HarnessSourceError(
            f"harness checkout commit {commit} does not match pinned {expected}"
        )
    # Only edits to tracked files count: caches or other untracked files that Python
    # or the user leave in the checkout do not change the pinned evaluation code.
    if _git_output(root, "status", "--porcelain", "--untracked-files=no"):
        raise HarnessSourceError("harness checkout has local modifications")
    return HarnessSource(root=root, commit=commit)


def official_scorer(source: HarnessSource, benchmark: str) -> Callable:
    """Import the OFFICIAL per-benchmark scorer from the verified checkout.

    The checkout's evaluation directory joins sys.path for the import (read-only);
    the returned callable is calculate_metrics(df) exactly as the official harness
    calls it (evaluation/evaluate_registry.py SCORER_REGISTRY).
    """
    if benchmark not in _SCORER_MODULES:
        raise HarnessSourceError(f"no official scorer module for benchmark {benchmark!r}")
    evaluation_dir = str(source.evaluation_dir)
    if evaluation_dir not in sys.path:
        sys.path.insert(0, evaluation_dir)
    module = __import__(_SCORER_MODULES[benchmark], fromlist=["calculate_metrics"])
    return module.calculate_metrics


def official_press(source: HarnessSource, registry_id: str, compression_ratio: float):
    """Fetch one press instance from the OFFICIAL registry of the verified checkout.

    Returns the unmodified registry object with its compression_ratio set, exactly
    the way the official evaluation runner configures it
    (evaluation/evaluate.py _setup_press). Refuses unknown identifiers.
    """
    evaluation_dir = str(source.evaluation_dir)
    if evaluation_dir not in sys.path:
        sys.path.insert(0, evaluation_dir)
    module = __import__("evaluate_registry", fromlist=["PRESS_REGISTRY"])
    registry = module.PRESS_REGISTRY
    if registry_id not in registry:
        raise HarnessSourceError(
            f"press {registry_id!r} is not in the pinned official registry"
        )
    press = registry[registry_id]
    from kvpress import DuoAttentionPress

    if isinstance(press, DuoAttentionPress):
        # The official runner special-cases this press (evaluate.py _setup_press):
        # it takes a head compression ratio, and its compression_ratio attribute is
        # a property that raises before a forward pass, so the generic branch below
        # would crash on it.
        press.head_compression_ratio = compression_ratio
    elif hasattr(press, "compression_ratio"):
        press.compression_ratio = compression_ratio
    return press
