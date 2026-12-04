# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: the RULER and LongBench score recomputations follow kvpress
# evaluation/benchmarks/ruler/calculate_metrics.py (string_match_part, string_match_all) and
# evaluation/benchmarks/longbench/calculate_metrics.py (scorer). See NOTICE.
"""Paths, the cell inventory, run readers and the estimator shared by the analysis scripts.

Every contrast uses one estimator:
  - same documents: per-document paired differences, document-level cluster bootstrap,
    B=1000, seed 20260710;
  - different documents: two-sample bootstrap with the same B and seed, flagged
    pairing=unpaired;
  - aggregates: mean over cells within one stratum, CI by cluster bootstrap over cells.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
# Locations (environment variable, default):
#   KVBENCH_TREE            source tree whose kvbench/configs define the cells (this repository)
#   KVBENCH_RUNS            results root, the --result-dir given to the launcher (<repo>/runs)
#   KVBENCH_KVPRESS_SOURCE  pinned kvpress checkout with evaluation/ (<repo>/../kvpress-src)
#   KVBENCH_ANALYSIS_OUT    where the tables and parquet files are written (./out)
TREE = Path(os.environ.get("KVBENCH_TREE", _REPO))
RUNS = Path(os.environ.get("KVBENCH_RUNS", _REPO / "runs"))
KVPRESS_SRC = Path(os.environ.get("KVBENCH_KVPRESS_SOURCE", _REPO.parent / "kvpress-src"))
OUT = Path(os.environ.get("KVBENCH_ANALYSIS_OUT", _HERE / "out"))

MODELS = ["llama-3.1-8b-instruct", "qwen2.5-7b-instruct", "qwen3-8b", "qwen3-14b"]

B = 1000
SEED = 20260710
CI_LO, CI_HI = 2.5, 97.5  # 95% percentile bootstrap

# registry_id -> method name in configs/methods.json
REGISTRY_LABELS = {
    "snapkv": "SnapKV",
    "adakv_snapkv": "Ada-KV",
    "pyramidkv": "PyramidKV",
    "tova": "TOVA",
    "streaming_llm": "StreamingLLM",
    "critical_snapkv": "CriticalKV",
    "keydiff": "KeyDiff",
    "knorm": "KNorm",
    "duo_attention": "DuoAttention",
    "kvzip": "KVzip",
    "fastkvzip": "FastKVzip",
    "expected_attention": "ExpectedAttention",
    "compactor": "Compactor",
    "kvzap_mlp_head": "KVzap",
    "h2o_engine": "H2O",
    "contourkv": "ContourKV",
    "contourkv_engine": "ContourKVEngine",
}

# dataset_sampling seed -> registration. Cells of one registration share documents, so
# contrasts within a registration are paired and contrasts across registrations are not.
RECORD_OF_SEED = {
    20260722: "needle-v1",
    20260726: "needle-extended-v1",
    20260745: "benchmarks-v1",
}
# The registrations whose cells make up the main needle and benchmark tables.
MAIN_RECORDS = frozenset(RECORD_OF_SEED.values())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def registered_cells() -> list[dict]:
    """The cells of the main registrations, from the experiment files under kvbench/configs.

    Runs are joined to cells by experiment_source.sha256, the SHA-256 of the cell's file.
    """
    cells = []
    for model in MODELS:
        for bench in ["needle", "ruler", "longbench"]:
            for f in sorted((TREE / "kvbench/configs" / bench / model).glob("*.json")):
                exp = json.loads(f.read_text())
                if exp["comparison"]["pass_fail_registration_id"] not in MAIN_RECORDS:
                    continue
                stem = f.stem
                method = exp["method"]["registry_id"]
                cell = {
                    "bench": bench,
                    "model": model,
                    "stem": stem,
                    "method": method,
                    "method_label": REGISTRY_LABELS[method],
                    "attachment": exp["method"]["attachment"],
                    "budget": exp["budget"]["kept_tokens_per_kv_head"],
                    "record": exp["comparison"]["pass_fail_registration_id"],
                    "seed_dataset": exp["seeds"]["dataset_sampling"],
                    "config_key": f"{bench}/{model}/{stem}",
                    "source_sha256": sha256_file(f),
                }
                if bench == "needle":
                    cell["length"] = exp["benchmark"]["context_length_tokens"]
                    cell["samples_per_cell"] = exp["benchmark"]["samples_per_cell"]
                    cell["n_depths"] = len(exp["benchmark"]["depths"])
                elif bench == "ruler":
                    cell["length"] = exp["benchmark"]["context_length_tokens"]
                    cell["n_tasks"] = len(exp["benchmark"]["task_sets"])
                else:
                    cell["task_set"] = exp["benchmark"]["task_set"]
                cells.append(cell)
    return cells


def scan_publications() -> list[dict]:
    """One pass over the results root: every run folder's config.json with its identity."""
    pubs = []
    if RUNS.is_dir():
        for cfg in RUNS.rglob("config.json"):
            c = json.loads(cfg.read_text())
            src = c.get("experiment_source", {})
            d = cfg.parent
            pubs.append(
                {
                    "dir": str(d),
                    "source_sha256": src.get("sha256"),
                    "source_path": src.get("path"),
                    "commit": c.get("source", {}).get("commit"),
                    "config_hash_dir": d.name,
                    "has_metrics": (d / "metrics.json").is_file(),
                    "has_refusal": (d / "refusal.json").is_file(),
                }
            )
    return pubs


def load_index() -> pd.DataFrame:
    return pd.read_json(OUT / "corpus_index.jsonl", lines=True)


# ---------------------------------------------------------------- needle reader

def read_needle_cell(cell_dir: str) -> dict:
    """Per-document hits and realized bytes for one needle cell."""
    d = Path(cell_dir)
    metrics = json.loads((d / "metrics.json").read_text())
    depth_of, doc_sha = {}, {}
    with (d / "cases.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            depth_of[r["case_id"]] = r["requested_depth"]
            doc_sha[r["case_id"]] = r["document_sha256"]
    rows: dict[str, dict] = {}
    with (d / "predictions.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            assert r["case_id"] not in rows, f"two predictions for case {r['case_id']} in {cell_dir}"
            rows[r["case_id"]] = r
    case_bytes: dict[str, dict] = {}
    with (d / "cache_metrics.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            if "final" in r:
                b = r["final"]["total_backing_storage_bytes"]
                case_bytes[r["case_id"]] = {"final": b, "peak": b, "before": None}
            else:
                a = r["after"]["total_backing_storage_bytes"]
                slot = case_bytes.setdefault(
                    r["case_id"],
                    {"final": a, "peak": a, "before": r["before"]["total_backing_storage_bytes"]},
                )
                slot["final"] = a
                slot["peak"] = max(slot["peak"], a)
    docs = []
    for case_id, row in rows.items():
        bt = case_bytes.get(case_id) or {}
        docs.append(
            {
                "case_id": case_id,
                "case_index": row["case_index"],
                "depth": depth_of[case_id],
                "document_sha256": doc_sha[case_id],
                "hit": bool(row["hit"]),
                "bytes_final": bt.get("final"),
                "bytes_peak": bt.get("peak"),
                "bytes_before": bt.get("before"),
            }
        )
    docs.sort(key=lambda r: r["case_index"])
    frame = pd.DataFrame(docs)
    assert len(frame) == metrics["document_count"], cell_dir
    assert int(frame["hit"].sum()) == metrics["hit_count"], cell_dir
    return {"frame": frame, "metrics": metrics}


# ---------------------------------------------------------------- RULER and LongBench reader

_NP_PATTERN = re.compile(r"[\x00-\x1f]")
_LB_FIRSTLINE = {"trec", "triviaqa", "samsum", "lsht"}


def _lb_metrics_module():
    ev = KVPRESS_SRC / "evaluation"
    for p in (str(ev), str(ev / "benchmarks")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from benchmarks.longbench import calculate_metrics as lb  # noqa: PLC0415

    return lb


def _parse_listish(value: str):
    """Parse a CSV-round-tripped list column.

    The harness frames hold numpy arrays for sequence columns, so predictions.csv
    stores e.g. "['a' 'b'\n 'c']" (space-separated, newline-wrapped, no commas).
    ast.literal_eval would CONCATENATE adjacent string literals; tokenizing and
    collecting each STRING token yields one element per literal for both numpy
    reprs and ordinary python list reprs.
    """
    import io
    import tokenize as tk

    value = value.strip()
    if value in ("", "None"):
        return None
    if not value.startswith("["):
        return ast.literal_eval(value)
    items = []
    for tok in tk.generate_tokens(io.StringIO(value).readline):
        if tok.type == tk.STRING:
            items.append(ast.literal_eval(tok.string))
        elif tok.type == tk.NUMBER:
            items.append(tok.string)
    return items


def read_benchmark_cell(cell_dir: str, bench: str) -> dict:
    """Per-row official scores for one RULER or LongBench cell, checked against metrics.json.

    The per-row scorer is the pinned official scorer's own row body (imported from the
    kvpress checkout for LongBench, reproduced for RULER), and the cell's published
    aggregate must be recomputed exactly; a mismatch is an error.
    """
    d = Path(cell_dir)
    metrics = json.loads((d / "metrics.json").read_text())
    frame = pd.read_csv(d / "predictions.csv", dtype=str, keep_default_na=False)
    rows = []
    if bench == "ruler":
        preds = frame["predicted_answer"].map(lambda x: _NP_PATTERN.sub("", x.strip()).strip())
        for i in range(len(frame)):
            task = frame["task"].iat[i]
            refs = _parse_listish(frame["answer"].iat[i])
            pred = preds.iat[i]
            per_ref = [1.0 if r.lower() in pred.lower() else 0.0 for r in refs]
            score = max(per_ref) if task.split("_")[0] == "qa" else sum(per_ref) / len(per_ref)
            rows.append({"task": task, "question": frame["question"].iat[i], "score": score})
        out = pd.DataFrame(rows)
        for task, grp in out.groupby("task"):
            # Sequential Python sum in row order, replicating the official scorer's
            # accumulation exactly (pairwise numpy summation can differ at the ulp
            # and flip the official round-to-2).
            recomputed = round(sum(grp["score"].tolist()) / len(grp) * 100, 2)
            published = metrics["scores"][task]["string_match"]
            assert recomputed == published, (cell_dir, task, recomputed, published)
    else:
        lb = _lb_metrics_module()
        task = frame["task"].iat[0]
        all_classes = _parse_listish(frame["all_classes"].iat[0])
        metric_fn = lb.dataset2metric[task]
        for i in range(len(frame)):
            prediction = frame["predicted_answer"].iat[i]
            if task in _LB_FIRSTLINE:
                prediction = prediction.lstrip().split("\n")[0]
            gts = _parse_listish(frame["answers"].iat[i])
            score = 0.0
            for gt in gts:
                score = max(score, metric_fn(prediction.lstrip(), gt, all_classes=all_classes))
            rows.append({"task": task, "question": frame["question"].iat[i], "score": float(score)})
        out = pd.DataFrame(rows)
        published = metrics["scores"][task]
        recomputed = round(100 * sum(out["score"].tolist()) / len(out), 2)
        assert recomputed == published, (cell_dir, task, recomputed, published)
    assert len(out) == metrics["row_count"], cell_dir
    return {"frame": out, "metrics": metrics}


# ---------------------------------------------------------------- the estimator

def paired_contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Same documents: per-document paired differences, document-cluster bootstrap."""
    assert a.shape == b.shape
    n = len(a)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, size=(B, n))
    deltas = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return {
        "delta": float(a.mean() - b.mean()),
        "ci_lo": float(np.percentile(deltas, CI_LO)),
        "ci_hi": float(np.percentile(deltas, CI_HI)),
        "n": n,
        "pairing": "paired",
    }


def unpaired_contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Different documents: two-sample bootstrap within the stratum (flagged unpaired)."""
    rng = np.random.default_rng(SEED)
    ia = rng.integers(0, len(a), size=(B, len(a)))
    ib = rng.integers(0, len(b), size=(B, len(b)))
    deltas = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return {
        "delta": float(a.mean() - b.mean()),
        "ci_lo": float(np.percentile(deltas, CI_LO)),
        "ci_hi": float(np.percentile(deltas, CI_HI)),
        "n": f"{len(a)}+{len(b)}",
        "pairing": "unpaired",
    }


def cell_cluster_mean(values: np.ndarray) -> dict:
    """Aggregate over cells within one stratum: cluster bootstrap over cells."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(values), size=(B, len(values)))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_lo": float(np.percentile(means, CI_LO)),
        "ci_hi": float(np.percentile(means, CI_HI)),
        "n_cells": len(values),
    }


def verdict(delta: float, ci_lo: float, ci_hi: float, noise_floor: float) -> str:
    """win or loss when the 95% CI excludes zero, tie otherwise; a win or loss with
    |delta| below noise_floor is marked (sub-noise-floor)."""
    if ci_lo > 0:
        v = "win"
    elif ci_hi < 0:
        v = "loss"
    else:
        v = "tie"
    if v != "tie" and abs(delta) < noise_floor:
        v += "(sub-noise-floor)"
    return v
