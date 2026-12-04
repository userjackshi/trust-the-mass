"""CompressKV against every method of the main tables, ContourKVEnforced and ContourKVPerLayer.

The CompressKV cells run upstream's own selection and allocation code (compresskv_port,
implementation compresskv-port-v1) on the two models of the paper that upstream calibrated,
Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct, on RULER and LongBench only. They reuse the
dataset seeds of benchmarks-v1 (20260745), so every contrast is document-paired, checked on
the (task, question) sequence of each cell.

Three families of contrasts, all with the estimator of kvlib (paired bootstrap, B=1000, seed
20260710, noise floor 0.05):
  1. against every method of the main tables (out/benchmark_docs.parquet; run
     benchmark_tables.py first);
  2. against ContourKVEnforced, read from its own run folders;
  3. against ContourKVPerLayer, which like CompressKV keeps one rectangle per layer with the
     same total. A counterpart cell without a run is skipped and counted.

Every metrics.json is checked by the kvlib reader (the official aggregate recomputed exactly).

Outputs: out/compresskv_cells.csv, out/compresskv_benchmark_contrasts.csv.

Usage:
  python -B compresskv_tables.py [--require-complete]
--require-complete fails unless every registered cell has a run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import kvlib

# written by compresskv_eval/end_to_end_check.py
CHECK_RESULTS = Path(__file__).resolve().parent / "compresskv_eval" / "results"

REGISTERED_CELLS = 80  # CompressKV cells under kvbench/configs
IDENTIFIER = "compresskv-port-v1"  # implementation_version of the CompressKV press
# Every inventory below is restricted to the calibrated models and to RULER and LongBench.
ELIGIBLE_MODELS = ["llama-3.1-8b-instruct", "qwen2.5-7b-instruct"]
BENCHES = ["ruler", "longbench"]
ENFORCED_LABEL = "ContourKVEnforced"  # not in the main tables' parquet files
PERLAYER_LABEL = "ContourKVPerLayer"  # not in the main tables' parquet files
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

    Runs are joined to cells by experiment_source.sha256 and nothing else. Restricted to
    the calibrated models and to RULER and LongBench, the conditions CompressKV has cells in.
    """
    inventory = {}
    for bench in BENCHES:
        for model in ELIGIBLE_MODELS:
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


inventory = committed_inventory(kvlib.TREE, "compresskv_port__*.json")
assert len(inventory) == REGISTERED_CELLS, f"registered CompressKV cells {len(inventory)}"
published = published_cells(kvlib.RUNS, inventory)
print(f"registered CompressKV cells: {len(inventory)}  ({IDENTIFIER})")
print(f"published CompressKV cells: {len(published)}")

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

print(f"\nmodels: {', '.join(ELIGIBLE_MODELS)} (upstream ships calibration only for these;")
print("  the press refuses Qwen3-8B and Qwen3-14B)")
print(f"benchmarks: {', '.join(BENCHES)}")


# --------------------------------------------------------------- comparand arms

def counterpart_family(label: str, tree: Path, store: Path, glob: str) -> dict:
    """One comparison method, read from its own run folders and indexed by condition."""
    arm_inventory = committed_inventory(tree, glob)
    arm_published = published_cells(store, arm_inventory)
    by_condition: dict[tuple, dict] = {}
    for cell in arm_published:
        key = condition_key(cell)
        assert key not in by_condition, f"duplicate {label} condition {key}"
        by_condition[key] = cell
    print(
        f"registered {label} cells at eligible conditions: {len(arm_inventory)}; "
        f"published: {len(arm_published)}"
    )
    return {"label": label, "by_condition": by_condition, "cache": {}, "missing": []}


def counterpart(family: dict, cell: dict) -> dict | None:
    """The comparison method's cell at the same condition, or None when that cell has no run
    yet (its contrast is then skipped and counted)."""
    key = condition_key(cell)
    mate = family["by_condition"].get(key)
    if mate is None:
        family["missing"].append(key)
        return None
    if mate["dir"] not in family["cache"]:
        family["cache"][mate["dir"]] = kvlib.read_benchmark_cell(mate["dir"], cell["bench"])
    return family["cache"][mate["dir"]]


print()
families = [
    counterpart_family(ENFORCED_LABEL, kvlib.TREE, kvlib.RUNS, "contourkv_enforced__*.json"),
    counterpart_family(PERLAYER_LABEL, kvlib.TREE, kvlib.RUNS, "contourkv_perlayer__*.json"),
]

benchmark_docs = pd.read_parquet(kvlib.OUT / "benchmark_docs.parquet")


# ------------------------------------------------------------------------- read

cell_rows, wcon, cost_benchmark = [], [], []

for cell in published:
    assert cell["model"] in ELIGIBLE_MODELS and cell["bench"] in BENCHES, cell["dir"]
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
    # family 1: every method of the main tables at this condition, document-paired;
    # the (task, question) sequence is asserted per method.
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
    # families 2 and 3: ContourKVEnforced and ContourKVPerLayer at the same condition
    # and seeds, with sequence identity asserted.
    cost = {
        "bench": cell["bench"], "model": cell["model"], "budget": cell["budget"],
        "compresskv": got["metrics"].get("press_compression_ratio"),
    }
    for family in families:
        mate = counterpart(family, cell)
        if mate is None:
            continue
        theirs = mate["frame"].reset_index(drop=True)
        assert list(theirs["task"]) == list(frame["task"]), (
            f"{family['label']}/CompressKV task sequence broken at {condition_key(cell)}"
        )
        assert list(theirs["question"]) == list(frame["question"]), (
            f"{family['label']}/CompressKV question sequence broken at {condition_key(cell)}"
        )
        stats = kvlib.paired_contrast(
            frame["score"].to_numpy(float), theirs["score"].to_numpy(float)
        )
        wcon.append(
            {
                "bench": cell["bench"], "model": cell["model"],
                "budget": cell["budget"], **cond, "vs": family["label"], **stats,
                "verdict": kvlib.verdict(stats["delta"], stats["ci_lo"], stats["ci_hi"], NOISE_FLOOR),
            }
        )
        cost[family["label"]] = mate["metrics"].get("press_compression_ratio")
    cost_benchmark.append(cost)

pd.DataFrame(cell_rows).to_csv(kvlib.OUT / "compresskv_cells.csv", index=False)
pd.DataFrame(wcon).to_csv(kvlib.OUT / "compresskv_benchmark_contrasts.csv", index=False)
print(f"\ncells read: {len(cell_rows)}; contrasts {len(wcon)}")
for family in families:
    if family["missing"]:
        print(f"PARTIAL: {len(family['missing'])} cells have no published {family['label']} cell "
              "at their condition; their contrast with it is skipped")

# ------------------------------------------------------------------- integrity

assert len(cell_rows) == len(published), "a published cell produced no row"
w_frame = pd.DataFrame(wcon)
if not w_frame.empty:
    # every row carries a finite estimate, a verdict, the condition of a published
    # cell, and the method it is compared with
    assert w_frame[["delta", "ci_lo", "ci_hi"]].notna().all().all(), "NaN estimate"
    assert w_frame["verdict"].notna().all(), "verdict missing"
    assert w_frame["vs"].notna().all(), "comparison method missing"
    assert w_frame[["bench", "model", "budget"]].notna().all().all(), "condition key missing"
    # every contrast here shares documents; an unpaired row would mean the seeds differ
    assert (w_frame["pairing"] == "paired").all(), "an unpaired contrast row"
cells = pd.DataFrame(cell_rows)
if not cells.empty:
    for bench, grp in cells.groupby("bench"):
        # every published cell of this benchmark has exactly one row per family of
        # contrasts, and no such row exists without a cell
        table = w_frame[w_frame.bench == bench]
        assert len(table), f"{bench}: cells read but no contrasts"
        for family in families:
            got_rows = table[table.vs == family["label"]]
            expected = len(grp) - sum(1 for key in family["missing"] if key[0] == bench)
            assert len(got_rows) == expected, (
                f"{bench}: {len(got_rows)} {family['label']} rows for {expected} cells"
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


def breakdown(grp: pd.DataFrame) -> None:
    """Per (bench, budget) strata, then the pooled row.

    The two budgets are printed separately throughout: at s=32 CompressKV's layer
    allocation is uniform, so s=32 tests its scoring alone and s=128 adds its allocation.
    """
    for (bench, budget), sub in grp.groupby(["bench", "budget"]):
        w2, t2, l2 = wtl(sub)
        print(f"      {bench:<10} s{budget:<4} delta x100 = {agg(sub.delta)}   {w2}W/{t2}T/{l2}L")
    print(f"      {'ALL':<10} {'':<5} delta x100 = {agg(grp.delta)}")


def rows_vs(label: str) -> pd.DataFrame:
    return w_frame[w_frame.vs == label] if not w_frame.empty else w_frame


if wcon:
    print("\n== CompressKV vs each method, wins/ties/losses")
    for vs, grp in w_frame.groupby("vs"):
        wins, ties, losses = wtl(grp)
        print(f"  vs {vs:<18} {wins}W / {ties}T / {losses}L over {len(grp)}")

print("\n" + "=" * 78)
print("CompressKV vs SnapKV and Compactor")
print("=" * 78)
for vs in ["SnapKV", "Compactor"]:
    grp = rows_vs(vs)
    if len(grp) == 0:
        print(f"  vs {vs:<12} no cells")
        continue
    wins, ties, losses = wtl(grp)
    print(f"  vs {vs:<12} {wins}W / {ties}T / {losses}L over {len(grp)}")
    breakdown(grp)

print("\n" + "=" * 78)
print(f"CompressKV vs {ENFORCED_LABEL} at matched memory")
print("=" * 78)
cap_w = rows_vs(ENFORCED_LABEL)
if len(cap_w) == 0:
    print("  no cells yet")
else:
    wins, ties, losses = wtl(cap_w)
    print(f"  overall      {wins}W / {ties}T / {losses}L over {len(cap_w)}")
    breakdown(cap_w)
    for model, sub in cap_w.groupby("model"):
        w2, t2, l2 = wtl(sub)
        print(f"    {model:<24} {agg(sub.delta)}   {w2}W/{t2}T/{l2}L")

print("\n" + "=" * 78)
print(f"CompressKV vs {PERLAYER_LABEL}: one rectangle per layer, same total")
print("=" * 78)
per_w = rows_vs(PERLAYER_LABEL)
if len(per_w) == 0:
    print("  no cells yet")
else:
    wins, ties, losses = wtl(per_w)
    print(f"  overall      {wins}W / {ties}T / {losses}L over {len(per_w)}")
    breakdown(per_w)
    for model, sub in per_w.groupby("model"):
        w2, t2, l2 = wtl(sub)
        print(f"    {model:<24} {agg(sub.delta)}   {w2}W/{t2}T/{l2}L")

cw = pd.DataFrame(cost_benchmark)
if len(cw) and {"compresskv", ENFORCED_LABEL, PERLAYER_LABEL} <= set(cw.columns):
    # equal bytes hold by construction (CompressKV's per-layer total is s * n_layers);
    # compresskv_eval/cache_bytes_check.py measures them.
    kept = cw.dropna(subset=["compresskv", ENFORCED_LABEL, PERLAYER_LABEL])
    if len(kept):
        print(f"\n  compression ratio: mean press_compression_ratio CompressKV {kept.compresskv.mean():.4f} "
              f"vs {ENFORCED_LABEL} {kept[ENFORCED_LABEL].mean():.4f} "
              f"vs {PERLAYER_LABEL} {kept[PERLAYER_LABEL].mean():.4f} over {len(kept)} cells")

print("\n" + "=" * 78)
print("RULER by budget")
print("=" * 78)
for vs in ["SnapKV", ENFORCED_LABEL]:
    print(f"\n  CompressKV vs {vs}")
    for budget in [128, 32]:
        sel = (
            w_frame[(w_frame.bench == "ruler") & (w_frame.budget == budget) & (w_frame.vs == vs)]
            if not w_frame.empty
            else w_frame
        )
        if len(sel) == 0:
            print(f"      ruler      s{budget:<4} no cells")
            continue
        w2, t2, l2 = wtl(sel)
        print(f"      ruler      s{budget:<4} delta x100 = {agg(sel.delta)}   {w2}W/{t2}T/{l2}L")

print("\n" + "=" * 78)
print("Layer allocation by budget")
print("=" * 78)
print("  CompressKV differs from one plain rectangle per layer in two ways: it scores with")
print("  calibrated retrieval heads (first_k=4, one score vector per layer) and it allocates")
print("  budget across layers by calibrated error. Upstream's")
print("  error_aware_layer_budget_allocation (longbench/pred_compresskv.py:18) seeds")
print("  every layer with min_tokens and spends only remaining_budget =")
print("  total - n_layers * min_tokens, where total = s * n_layers and min_tokens = 32.")
print("  At s=32 that remainder is zero, so every layer gets 32:")
print("    s=32  tests the retrieval-head scoring alone;")
print("    s=128 adds the layer allocation.")
checks_seen = 0
for model in ELIGIBLE_MODELS:
    path = CHECK_RESULTS / f"end_to_end__{model}.json"
    if not path.is_file():
        continue
    for row in json.loads(path.read_text()):
        widths = row["per_layer_budget"]
        checks_seen += 1
        print(f"    measured {model:<22} s{row['budget_s']:<4} "
              f"n_layers {len(widths):>3}  per-layer budget min {min(widths):>4} "
              f"max {max(widths):>4} distinct {len(set(widths)):>3}  "
              f"sum {sum(widths):>5} == uniform-eviction {row['uniform_eviction_tokens']:>5}  "
              f"ragged={row['ragged_across_layers']}")
        if row["budget_s"] == 32:
            # uniform allocation at s=32, checked on the press's own record
            assert set(widths) == {32}, f"s32 allocation not inert for {model}: {sorted(set(widths))}"
        assert sum(widths) == row["uniform_eviction_tokens"], f"total broken for {model}"
if checks_seen:
    print("    (measured rows above come from compresskv_eval/results/end_to_end__*.json;")
    print("     the s=32 uniformity is asserted here)")
else:
    print("    (no compresskv_eval/results/end_to_end__*.json found: the s=32 uniformity")
    print("     follows from upstream's pred_compresskv.py:18-25)")

print("\nCOMPRESSKV TABLES OK" + ("" if len(published) == REGISTERED_CELLS else " (PARTIAL)"))
