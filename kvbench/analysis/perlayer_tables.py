"""ContourKVPerLayer against every method of the main tables and against ContourKVEnforced.

ContourKVPerLayer ranks by SnapKV window attention and realizes the budget as one rectangle
per layer. Its cells reuse the dataset seeds of benchmarks-v1 (20260745), so contrasts are
document-paired, checked on the (task, question) sequence; any other contrast uses the
two-sample form. Two families of contrasts, both with the estimator of kvlib (B=1000, seed
20260710, noise floor 0.05):
  1. against every method of the main tables (out/needle_docs.parquet and
     out/benchmark_docs.parquet; run needle_tables.py and benchmark_tables.py first);
  2. against ContourKVEnforced at the same condition, read from its own run folders, with
     document identity asserted.

Every metrics.json is checked by the kvlib readers (needle: document and hit counts; RULER
and LongBench: the official aggregate recomputed exactly).

Outputs: out/perlayer_cells.csv, out/perlayer_needle_contrasts.csv,
out/perlayer_benchmark_contrasts.csv.

Usage:
  python -B perlayer_tables.py [--require-complete]
--require-complete fails unless every registered cell has a run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import kvlib

REGISTERED_CELLS = 160  # ContourKVPerLayer cells under kvbench/configs
ENFORCED_LABEL = "ContourKVEnforced"  # not in the main tables' parquet files
NOISE_FLOOR = 0.05

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--require-complete",
    action="store_true",
    help="fail unless every registered cell has a run",
)
args = parser.parse_args()


# ------------------------------------------------------------------- inventories

def committed_inventory(tree: Path, glob: str) -> dict[str, dict]:
    """The cells of one method under kvbench/configs, keyed by the SHA-256 of their files.

    Runs are joined to cells by experiment_source.sha256 and nothing else.
    """
    inventory = {}
    for bench in ["needle", "ruler", "longbench"]:
        for model in kvlib.MODELS:
            for f in sorted((tree / "kvbench/configs" / bench / model).glob(glob)):
                exp = json.loads(f.read_text())
                inventory[kvlib.sha256_file(f)] = {
                    "bench": bench,
                    "model": model,
                    "stem": f.stem,
                    "budget": exp["budget"]["kept_tokens_per_kv_head"],
                    "record": exp["comparison"]["pass_fail_registration_id"],
                    "length": exp["benchmark"].get("context_length_tokens", -1),
                    "task_set": exp["benchmark"].get("task_set"),
                    "seed_dataset": exp["seeds"]["dataset_sampling"],
                }
    return inventory


def published_cells(store: Path, inventory: dict[str, dict]) -> list[dict]:
    """Run folders of one method, joined to its cells on experiment_source.sha256."""
    published = []
    for cfg in store.rglob("config.json"):
        c = json.loads(cfg.read_text())
        sha = c.get("experiment_source", {}).get("sha256")
        if sha in inventory and (cfg.parent / "metrics.json").is_file():
            published.append({**inventory[sha], "dir": str(cfg.parent)})
    published.sort(key=lambda r: (r["bench"], r["model"], r["stem"]))
    return published


def condition_key(cell: dict) -> tuple:
    """The condition of a cell: what makes two methods' cells comparable."""
    if cell["bench"] == "longbench":
        return ("longbench", cell["model"], cell["budget"], cell["task_set"])
    return (cell["bench"], cell["model"], cell["budget"], cell["length"])


inventory = committed_inventory(kvlib.TREE, "contourkv_perlayer__*.json")
assert len(inventory) == REGISTERED_CELLS, f"registered per-layer cells {len(inventory)}"
published = published_cells(kvlib.RUNS, inventory)
print(f"registered per-layer cells: {len(inventory)}")
print(f"published per-layer cells: {len(published)}")

if len(published) != REGISTERED_CELLS:
    have = {(v["bench"], v["model"], v["stem"]) for v in published}
    missing = [v for v in inventory.values() if (v["bench"], v["model"], v["stem"]) not in have]
    by_bench: dict[tuple, int] = {}
    for m in missing:
        by_bench[(m["bench"], m["model"])] = by_bench.get((m["bench"], m["model"]), 0) + 1
    print(f"PARTIAL: {len(missing)} registered cells have no run")
    for (bench, model), n in sorted(by_bench.items()):
        print(f"    {bench:<10} {model:<22} {n}")
assert not args.require_complete or len(published) == REGISTERED_CELLS, (
    f"--require-complete: {len(published)} published != {REGISTERED_CELLS} registered"
)

enforced_inventory = committed_inventory(kvlib.TREE, "contourkv_enforced__*.json")
enforced_published = published_cells(kvlib.RUNS, enforced_inventory)
enforced_by_condition = {}
for cell in enforced_published:
    key = condition_key(cell)
    assert key not in enforced_by_condition, f"duplicate ContourKVEnforced condition {key}"
    enforced_by_condition[key] = cell
print(f"registered ContourKVEnforced cells: {len(enforced_inventory)}; published: {len(enforced_published)}")

needle_docs = pd.read_parquet(kvlib.OUT / "needle_docs.parquet")
benchmark_docs = pd.read_parquet(kvlib.OUT / "benchmark_docs.parquet")

_enforced_cache: dict[str, dict] = {}
_without_enforced: list[tuple] = []


def enforced_counterpart(cell: dict) -> dict | None:
    """The ContourKVEnforced cell at the same condition, read from its run folder, or None
    when that cell has no run yet (its contrast is then skipped and counted)."""
    key = condition_key(cell)
    mate = enforced_by_condition.get(key)
    if mate is None:
        _without_enforced.append(key)
        return None
    if mate["dir"] not in _enforced_cache:
        if cell["bench"] == "needle":
            _enforced_cache[mate["dir"]] = kvlib.read_needle_cell(mate["dir"])
        else:
            _enforced_cache[mate["dir"]] = kvlib.read_benchmark_cell(mate["dir"], cell["bench"])
    return _enforced_cache[mate["dir"]]


# ------------------------------------------------------------------------- read

cell_rows, ncon, wcon = [], [], []
cost_needle, cost_benchmark = [], []

for cell in published:
    if cell["bench"] == "needle":
        got = kvlib.read_needle_cell(cell["dir"])
        frame = got["frame"]
        cell_rows.append(
            {
                "bench": "needle", "model": cell["model"], "budget": cell["budget"],
                "length": cell["length"], "record": cell["record"],
                "n": len(frame), "score": float(frame["hit"].mean()),
                "bytes_final_mean": float(frame["bytes_final"].mean()),
            }
        )
        mine = frame.sort_values("case_id")
        field = needle_docs[
            (needle_docs.model == cell["model"])
            & (needle_docs.length == cell["length"])
            & (needle_docs.budget == cell["budget"])
        ]
        for method, sub in field.groupby("method"):
            sub = sub.sort_values("case_id")
            same_docs = list(sub["document_sha256"]) == list(mine["document_sha256"])
            if same_docs:
                stats = kvlib.paired_contrast(
                    mine["hit"].to_numpy(float), sub["hit"].to_numpy(float)
                )
            else:
                stats = kvlib.unpaired_contrast(
                    mine["hit"].to_numpy(float), sub["hit"].to_numpy(float)
                )
            ncon.append(
                {
                    "model": cell["model"], "length": cell["length"],
                    "budget": cell["budget"], "vs": method, **stats,
                    "verdict": kvlib.verdict(stats["delta"], stats["ci_lo"], stats["ci_hi"], NOISE_FLOOR),
                }
            )
        # ... and against ContourKVEnforced at the same condition and seeds, with document
        # identity asserted.
        mate = enforced_counterpart(cell)
        if mate is None:
            continue
        theirs = mate["frame"].sort_values("case_id")
        assert list(theirs["document_sha256"]) == list(mine["document_sha256"]), (
            f"ContourKVEnforced/ContourKVPerLayer documents differ at {condition_key(cell)}"
        )
        stats = kvlib.paired_contrast(
            mine["hit"].to_numpy(float), theirs["hit"].to_numpy(float)
        )
        ncon.append(
            {
                "model": cell["model"], "length": cell["length"],
                "budget": cell["budget"], "vs": ENFORCED_LABEL, **stats,
                "verdict": kvlib.verdict(stats["delta"], stats["ci_lo"], stats["ci_hi"], NOISE_FLOOR),
            }
        )
        cost_needle.append(
            {
                "model": cell["model"], "length": cell["length"], "budget": cell["budget"],
                "perlayer": float(frame["bytes_final"].mean()),
                "enforced": float(mate["frame"]["bytes_final"].mean()),
            }
        )
    else:
        got = kvlib.read_benchmark_cell(cell["dir"], cell["bench"])
        frame = got["frame"]
        cell_rows.append(
            {
                "bench": cell["bench"], "model": cell["model"], "budget": cell["budget"],
                "length": cell["length"], "record": cell["record"],
                "task_set": cell.get("task_set"), "n": len(frame),
                "score": float(frame["score"].mean()),
                "compression_ratio": got["metrics"].get("press_compression_ratio"),
            }
        )
        if cell["bench"] == "ruler":
            field = benchmark_docs[
                (benchmark_docs.bench == "ruler")
                & (benchmark_docs.model == cell["model"])
                & (benchmark_docs.length == cell["length"])
                & (benchmark_docs.budget == cell["budget"])
            ]
            cond = {"length": cell["length"]}
        else:
            field = benchmark_docs[
                (benchmark_docs.bench == "longbench")
                & (benchmark_docs.model == cell["model"])
                & (benchmark_docs.task == cell["task_set"])
                & (benchmark_docs.budget == cell["budget"])
            ]
            cond = {"task": cell["task_set"]}
        for method, sub in field.groupby("method"):
            sub = sub.reset_index(drop=True)
            assert list(sub["task"]) == list(frame["task"]), (cell["dir"], method)
            assert list(sub["question"]) == list(frame["question"]), (cell["dir"], method)
            stats = kvlib.paired_contrast(
                frame["score"].to_numpy(float), sub["score"].to_numpy(float)
            )
            wcon.append(
                {
                    "bench": cell["bench"], "model": cell["model"],
                    "budget": cell["budget"], **cond, "vs": method, **stats,
                    "verdict": kvlib.verdict(stats["delta"], stats["ci_lo"], stats["ci_hi"], NOISE_FLOOR),
                }
            )
        mate = enforced_counterpart(cell)
        if mate is None:
            continue
        theirs = mate["frame"].reset_index(drop=True)
        assert list(theirs["task"]) == list(frame["task"]), (
            f"ContourKVEnforced/ContourKVPerLayer task sequences differ at {condition_key(cell)}"
        )
        assert list(theirs["question"]) == list(frame["question"]), (
            f"ContourKVEnforced/ContourKVPerLayer question sequences differ at {condition_key(cell)}"
        )
        stats = kvlib.paired_contrast(
            frame["score"].to_numpy(float), theirs["score"].to_numpy(float)
        )
        wcon.append(
            {
                "bench": cell["bench"], "model": cell["model"],
                "budget": cell["budget"], **cond, "vs": ENFORCED_LABEL, **stats,
                "verdict": kvlib.verdict(stats["delta"], stats["ci_lo"], stats["ci_hi"], NOISE_FLOOR),
            }
        )
        cost_benchmark.append(
            {
                "bench": cell["bench"], "model": cell["model"], "budget": cell["budget"],
                "perlayer": got["metrics"].get("press_compression_ratio"),
                "enforced": mate["metrics"].get("press_compression_ratio"),
            }
        )

pd.DataFrame(cell_rows).to_csv(kvlib.OUT / "perlayer_cells.csv", index=False)
pd.DataFrame(ncon).to_csv(kvlib.OUT / "perlayer_needle_contrasts.csv", index=False)
pd.DataFrame(wcon).to_csv(kvlib.OUT / "perlayer_benchmark_contrasts.csv", index=False)
print(f"cells read: {len(cell_rows)}; needle contrasts {len(ncon)}; RULER and LongBench contrasts {len(wcon)}")
if _without_enforced:
    print(f"PARTIAL: {len(_without_enforced)} cells have no published ContourKVEnforced cell at "
          "their condition; their contrast with it is skipped")

# ------------------------------------------------------------------- integrity

assert len(cell_rows) == len(published), "a published cell produced no row"
n_frame = pd.DataFrame(ncon)
w_frame = pd.DataFrame(wcon)
for name, table, keys in [
    ("needle", n_frame, ["model", "length", "budget"]),
    ("benchmarks", w_frame, ["bench", "model", "budget"]),
]:
    if table.empty:
        continue
    # every row carries a finite estimate, a verdict, the condition of a published
    # cell, and the method it is compared with
    assert table[["delta", "ci_lo", "ci_hi"]].notna().all().all(), f"{name}: NaN estimate"
    assert table["verdict"].notna().all(), f"{name}: verdict missing"
    assert table["vs"].notna().all(), f"{name}: comparand missing"
    assert table[keys].notna().all().all(), f"{name}: condition key missing"
cells = pd.DataFrame(cell_rows, columns=None if cell_rows else ["bench"])
for bench, grp in cells.groupby("bench"):
    # every published cell of this benchmark whose ContourKVEnforced cell is published has
    # exactly one ContourKVEnforced row, and no such row exists without a cell
    table = n_frame if bench == "needle" else w_frame[w_frame.bench == bench]
    assert len(table), f"{bench}: cells read but no contrasts"
    got_enforced = table[table.vs == ENFORCED_LABEL] if len(table) else table
    expected = len(grp) - sum(1 for key in _without_enforced if key[0] == bench)
    assert len(got_enforced) == expected, (
        f"{bench}: {len(got_enforced)} ContourKVEnforced rows for {expected} cells"
    )

# ---------------------------------------------------------------------- summary


def wtl(grp: pd.DataFrame) -> tuple[int, int, int]:
    wins = int((grp.verdict.str.startswith("win")).sum())
    losses = int((grp.verdict.str.startswith("loss")).sum())
    return wins, len(grp) - wins - losses, losses


def agg(deltas) -> str:
    """Aggregate over cells within one stratum, in points (x100)."""
    stats = kvlib.cell_cluster_mean(np.asarray(list(deltas), dtype=float))
    return (
        f"{100 * stats['mean']:+7.2f} "
        f"[{100 * stats['ci_lo']:+7.2f}, {100 * stats['ci_hi']:+7.2f}] "
        f"over {stats['n_cells']:>3} cells"
    )


if wcon:
    print("\n== RULER and LongBench: ContourKVPerLayer vs each method, wins/ties/losses")
    for vs, grp in w_frame.groupby("vs"):
        wins, ties, losses = wtl(grp)
        print(f"  vs {vs:<18} {wins}W / {ties}T / {losses}L over {len(grp)}")
if ncon:
    print("\n== needle: ContourKVPerLayer vs each method, wins/ties/losses")
    for vs, grp in n_frame.groupby("vs"):
        wins, ties, losses = wtl(grp)
        paired = int((grp.pairing == "paired").sum())
        print(f"  vs {vs:<22} {wins}W / {ties}T / {losses}L over {len(grp)} ({paired} paired)")

print("\n" + "=" * 78)
print("RULER and LongBench: ContourKVPerLayer vs SnapKV and Compactor")
print("=" * 78)
for vs in ["SnapKV", "Compactor"]:
    grp = w_frame[w_frame.vs == vs] if not w_frame.empty else w_frame
    if len(grp) == 0:
        print(f"  vs {vs:<12} no cells")
        continue
    wins, ties, losses = wtl(grp)
    print(f"  vs {vs:<12} {wins}W / {ties}T / {losses}L over {len(grp)}")
    for (bench, budget), sub in grp.groupby(["bench", "budget"]):
        w2, t2, l2 = wtl(sub)
        print(f"      {bench:<10} s{budget:<4} delta x100 = {agg(sub.delta)}   {w2}W/{t2}T/{l2}L")
    print(f"      {'ALL':<10} {'':<5} delta x100 = {agg(grp.delta)}")

print("\n" + "=" * 78)
print("needle: ContourKVPerLayer vs ContourKVEngine")
print("=" * 78)
eng = n_frame[n_frame.vs == "ContourKVEngine"] if not n_frame.empty else n_frame
if len(eng) == 0:
    print("  no needle cells")
    unpaired_engine = 0
else:
    unpaired_engine = int((eng.pairing != "paired").sum())
    wins, ties, losses = wtl(eng)
    print(f"  overall      {wins}W / {ties}T / {losses}L over {len(eng)} "
          f"({len(eng) - unpaired_engine} paired, {unpaired_engine} unpaired)")
    print(f"  ALL          delta x100 = {agg(eng.delta)}")
    for model, sub in eng.groupby("model"):
        w2, t2, l2 = wtl(sub)
        print(f"    {model:<24} {agg(sub.delta)}   {w2}W/{t2}T/{l2}L")
    for budget, sub in eng.groupby("budget"):
        w2, t2, l2 = wtl(sub)
        print(f"    s{budget:<23} {agg(sub.delta)}   {w2}W/{t2}T/{l2}L")

print("\n" + "=" * 78)
print(f"ContourKVPerLayer vs {ENFORCED_LABEL}")
print("=" * 78)
cap_n = n_frame[n_frame.vs == ENFORCED_LABEL] if not n_frame.empty else n_frame
if len(cap_n) == 0:
    print("  needle: no cells")
else:
    wins, ties, losses = wtl(cap_n)
    paired = int((cap_n.pairing == "paired").sum())
    print(f"  needle       {wins}W / {ties}T / {losses}L over {len(cap_n)} ({paired} paired)")
    print(f"  ALL          delta x100 = {agg(cap_n.delta)}")
    for model, sub in cap_n.groupby("model"):
        w2, t2, l2 = wtl(sub)
        print(f"    {model:<24} {agg(sub.delta)}   {w2}W/{t2}T/{l2}L")
    for budget, sub in cap_n.groupby("budget"):
        w2, t2, l2 = wtl(sub)
        print(f"    s{budget:<23} {agg(sub.delta)}   {w2}W/{t2}T/{l2}L")
    cn = pd.DataFrame(cost_needle)
    ratio = (cn.perlayer / cn.enforced).to_numpy(float)
    print(f"    bytes: mean bytes_final ContourKVPerLayer/ContourKVEnforced = {ratio.mean():.4f} "
          f"(min {ratio.min():.4f}, max {ratio.max():.4f}) over {len(cn)} cells")

cap_w = w_frame[w_frame.vs == ENFORCED_LABEL] if not w_frame.empty else w_frame
if len(cap_w) == 0:
    print("  RULER and LongBench: no cells")
else:
    wins, ties, losses = wtl(cap_w)
    print(f"\n  RULER and LongBench  {wins}W / {ties}T / {losses}L over {len(cap_w)}")
    for (bench, budget), sub in cap_w.groupby(["bench", "budget"]):
        w2, t2, l2 = wtl(sub)
        print(f"      {bench:<10} s{budget:<4} delta x100 = {agg(sub.delta)}   {w2}W/{t2}T/{l2}L")
    print(f"      {'ALL':<10} {'':<5} delta x100 = {agg(cap_w.delta)}")
    cw = pd.DataFrame(cost_benchmark).dropna(subset=["perlayer", "enforced"])
    if len(cw):
        print(f"      compression ratio: mean press_compression_ratio ContourKVPerLayer "
              f"{cw.perlayer.mean():.4f} vs ContourKVEnforced {cw.enforced.mean():.4f} over {len(cw)} cells")

# the ContourKVEngine comparison is only meaningful when paired
assert unpaired_engine == 0, f"{unpaired_engine} ContourKVEngine needle rows are unpaired"
print("\nPERLAYER TABLES OK" + ("" if len(published) == REGISTERED_CELLS else " (PARTIAL)"))
