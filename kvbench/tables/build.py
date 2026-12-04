"""Method-blind table builder: every table is regenerated from run folders.

One command reads completed run folders and regenerates every table; nothing is
hand-assembled and no method-specific branch exists anywhere in this module. A run
folder participates only if it carries config.json and metrics.json; the builder
re-derives every printed number from those files and refuses folders whose metrics
lack provenance.

Usage:
    python -B -m kvbench.tables.build --runs-root <dir> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


class TableBuildError(ValueError):
    """Raised when a run folder is malformed or provenance is missing."""

_PROVENANCE_FIELDS = ("config_hash", "harness_version", "source_commit", "run_label")


def _load_run(run_dir: Path) -> dict | None:
    config_path = run_dir / "config.json"
    metrics_path = run_dir / "metrics.json"
    if not config_path.is_file() or not metrics_path.is_file():
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    for field in _PROVENANCE_FIELDS:
        if field not in metrics:
            raise TableBuildError(f"{run_dir}: metrics.json lacks provenance field {field}")
    if metrics["config_hash"] != _config_hash(config):
        raise TableBuildError(f"{run_dir}: metrics config_hash disagrees with config.json")
    return {"dir": run_dir, "config": config, "metrics": metrics}


def _config_hash(config: dict) -> str:
    from kvbench.runner.identity import config_hash

    return config_hash(config)


def _flatten_scores(scores: dict) -> list[tuple[str, str, float]]:
    rows = []
    for task, value in sorted(scores.items()):
        if isinstance(value, dict):
            for metric, number in sorted(value.items()):
                rows.append((str(task), str(metric), float(number)))
        else:
            rows.append((str(task), "score", float(value)))
    return rows


def collect_rows(runs_root: Path) -> list[dict]:
    """One output row per (run, task, metric), fully derived from run folders."""
    rows = []
    for metrics_path in sorted(runs_root.rglob("metrics.json")):
        run = _load_run(metrics_path.parent)
        if run is None:
            continue
        experiment = run["config"]["experiment"]
        benchmark = experiment["benchmark"]["name"]
        scores = run["metrics"].get("scores")
        if not isinstance(scores, dict):
            raise TableBuildError(f"{metrics_path.parent}: metrics.json lacks a scores object")
        for task, metric, value in _flatten_scores(scores):
            rows.append(
                {
                    "benchmark": benchmark,
                    "model": experiment["model"]["repository_id"],
                    "method": experiment["method"]["registry_id"],
                    "kept_tokens_per_kv_head": (
                        experiment["budget"].get("kept_tokens_per_kv_head")
                        if experiment["budget"]["mode"] == "absolute"
                        else "keep_all"
                    ),
                    "task": task,
                    "metric": metric,
                    "score": value,
                    "rows": run["metrics"].get("row_count", ""),
                    "config_hash": run["metrics"]["config_hash"][:12],
                    "run_label": run["metrics"]["run_label"],
                }
            )
    return rows


_COLUMNS = (
    "benchmark", "model", "method", "kept_tokens_per_kv_head",
    "task", "metric", "score", "rows", "config_hash", "run_label",
)


def write_tables(rows: list[dict], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    benchmarks = sorted({row["benchmark"] for row in rows})
    for benchmark in benchmarks:
        selected = [row for row in rows if row["benchmark"] == benchmark]
        selected.sort(key=lambda r: (r["model"], r["method"], str(r["kept_tokens_per_kv_head"]),
                                     r["task"], r["metric"]))
        path = out_dir / f"{benchmark}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(selected)
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--out-dir", required=True)
    arguments = parser.parse_args(argv)
    rows = collect_rows(Path(arguments.runs_root))
    if not rows:
        raise TableBuildError(f"no completed run folders under {arguments.runs_root}")
    for path in write_tables(rows, Path(arguments.out_dir)):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
