"""ContourKVEnforced (ContourKV with the budget enforced) against every method of the main tables.

The ContourKVEnforced cells reuse the dataset seeds of needle-extended-v1 and benchmarks-v1,
so contrasts against those cells are document-paired, checked on document identity; any
other contrast uses the two-sample form. Run after needle_tables.py and benchmark_tables.py.

Outputs: out/enforced_cells.csv, out/enforced_needle_contrasts.csv,
out/enforced_benchmark_contrasts.csv.
"""

import json
from pathlib import Path

import pandas as pd

import kvlib

# the ContourKVEnforced cells, keyed by the SHA-256 of their experiment files
inventory = {}
for bench in ["needle", "ruler", "longbench"]:
    for model in kvlib.MODELS:
        for f in sorted((kvlib.TREE / "kvbench/configs" / bench / model).glob(
            "contourkv_enforced__*.json"
        )):
            exp = json.loads(f.read_text())
            inventory[kvlib.sha256_file(f)] = {
                "bench": bench,
                "model": model,
                "stem": f.stem,
                "budget": exp["budget"]["kept_tokens_per_kv_head"],
                "record": exp["comparison"]["pass_fail_registration_id"],
                "length": exp["benchmark"].get("context_length_tokens", -1),
                "task_set": exp["benchmark"].get("task_set"),
            }
print(f"registered ContourKVEnforced cells: {len(inventory)}")

published = []
for cfg in kvlib.RUNS.rglob("config.json"):
    c = json.loads(cfg.read_text())
    sha = c.get("experiment_source", {}).get("sha256")
    if sha in inventory and (cfg.parent / "metrics.json").is_file():
        published.append({**inventory[sha], "dir": str(cfg.parent)})
print(f"published ContourKVEnforced cells: {len(published)}")

needle_docs = pd.read_parquet(kvlib.OUT / "needle_docs.parquet")
benchmark_docs = pd.read_parquet(kvlib.OUT / "benchmark_docs.parquet")

cell_rows, ncon, wcon = [], [], []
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
                    "verdict": kvlib.verdict(stats["delta"], stats["ci_lo"], stats["ci_hi"], 0.05),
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
                    "verdict": kvlib.verdict(stats["delta"], stats["ci_lo"], stats["ci_hi"], 0.05),
                }
            )

pd.DataFrame(cell_rows).to_csv(kvlib.OUT / "enforced_cells.csv", index=False)
pd.DataFrame(ncon).to_csv(kvlib.OUT / "enforced_needle_contrasts.csv", index=False)
pd.DataFrame(wcon).to_csv(kvlib.OUT / "enforced_benchmark_contrasts.csv", index=False)
print(f"cells read: {len(cell_rows)}; needle contrasts {len(ncon)}; RULER and LongBench contrasts {len(wcon)}")

if wcon:
    w = pd.DataFrame(wcon)
    print("\n== RULER and LongBench: ContourKVEnforced vs each method, wins/ties/losses")
    for vs, grp in w.groupby("vs"):
        wins = int((grp.verdict.str.startswith("win")).sum())
        losses = int((grp.verdict.str.startswith("loss")).sum())
        print(f"  vs {vs:<18} {wins}W / {len(grp)-wins-losses}T / {losses}L over {len(grp)}")
if ncon:
    n = pd.DataFrame(ncon)
    print("\n== needle: ContourKVEnforced vs each method, wins/ties/losses")
    for vs, grp in n.groupby("vs"):
        wins = int((grp.verdict.str.startswith("win")).sum())
        losses = int((grp.verdict.str.startswith("loss")).sum())
        paired = int((grp.pairing == "paired").sum())
        print(f"  vs {vs:<22} {wins}W / {len(grp)-wins-losses}T / {losses}L over {len(grp)} ({paired} paired)")
print("ENFORCED TABLES OK")
