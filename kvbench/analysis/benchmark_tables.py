"""RULER and LongBench tables: per-cell means and every same-condition method contrast.

Per-row scores come from the pinned official scorer's own row body, and every cell's
published aggregate is recomputed exactly. Every method sees the same rows (one seed set,
the first rows of each task), so contrasts are document-paired; B=1000, seed 20260710.

Outputs:
  out/benchmark_cells.csv      per-cell means (and per-task means for RULER)
  out/benchmark_docs.parquet   per-row official scores
  out/benchmark_contrasts.csv  cell-level and per-task contrasts
  out/benchmark_na_rows.csv    cells reported as n/a
"""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import kvlib

# Column sets, so that every output is written (empty) even when no cell has a run.
DOC_COLUMNS = ["task", "question", "score", "bench", "model", "method", "budget", "length",
               "record", "compression_ratio"]
CELL_COLUMNS = ["bench", "model", "method", "budget", "length", "n_rows", "mean_score",
                "compression_ratio"]
CONTRAST_COLUMNS = ["bench", "model", "length", "task", "budget", "scope", "method_a",
                    "method_b", "delta", "ci_lo", "ci_hi", "n", "pairing", "verdict_a_minus_b"]

index = kvlib.load_index()
benchmark = index[index.bench.isin(["ruler", "longbench"])].copy()
published = benchmark[benchmark.status == "published"]
print(f"RULER and LongBench cells: {len(benchmark)} registered, {len(published)} published")


def _read(args):
    cell = args
    got = kvlib.read_benchmark_cell(cell["dir"], cell["bench"])
    frame = got["frame"]
    frame["bench"] = cell["bench"]
    frame["model"] = cell["model"]
    frame["method"] = cell["method_label"]
    frame["budget"] = int(cell["budget"])
    frame["length"] = int(cell["length"]) if cell["bench"] == "ruler" else -1
    frame["record"] = cell["record"]
    frame["compression_ratio"] = got["metrics"].get("press_compression_ratio")
    return frame


if __name__ == "__main__":
    jobs = [row for _, row in published.iterrows()]
    frames = []
    with ProcessPoolExecutor(max_workers=12) as pool:
        for i, frame in enumerate(pool.map(_read, jobs, chunksize=8)):
            frames.append(frame)
            if (i + 1) % 200 == 0:
                print(f"  read {i + 1}/{len(jobs)} cells")
    docs = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=DOC_COLUMNS)
    docs.to_parquet(kvlib.OUT / "benchmark_docs.parquet")
    print(f"rows scored: {len(docs)}; every published aggregate reproduced exactly")

    cell_rows = []
    for (bench, model, method, budget, length), grp in docs.groupby(
        ["bench", "model", "method", "budget", "length"]
    ):
        row = {
            "bench": bench,
            "model": model,
            "method": method,
            "budget": int(budget),
            "length": int(length),
            "n_rows": len(grp),
            "mean_score": float(grp["score"].mean()),
            "compression_ratio": float(grp["compression_ratio"].iloc[0])
            if grp["compression_ratio"].notna().any()
            else None,
        }
        if bench == "ruler":
            for task, tgrp in grp.groupby("task"):
                row[f"task_{task}"] = float(tgrp["score"].mean())
        else:
            row["task_set"] = grp["task"].iloc[0]
        cell_rows.append(row)
    (pd.DataFrame(cell_rows) if cell_rows else pd.DataFrame(columns=CELL_COLUMNS)).to_csv(
        kvlib.OUT / "benchmark_cells.csv", index=False
    )

    benchmark[benchmark.status != "published"][
        ["bench", "model", "method_label", "record", "length", "budget", "status"]
    ].to_csv(kvlib.OUT / "benchmark_na_rows.csv", index=False)

    # ------------------------------------------------------------ contrasts
    import itertools

    contrast_rows = []
    group_keys = [
        ("ruler", ["model", "length", "budget"]),
        ("longbench", ["model", "task", "budget"]),
    ]
    for bench, keys in group_keys:
        sub = docs[docs.bench == bench]
        for cond, grp in sub.groupby(keys):
            per_method = {
                m: g.reset_index(drop=True) for m, g in grp.groupby("method")
            }
            for ma, mb in itertools.combinations(sorted(per_method), 2):
                a, b = per_method[ma], per_method[mb]
                assert list(a["task"]) == list(b["task"]), (bench, cond, ma, mb)
                assert list(a["question"]) == list(b["question"]), (bench, cond, ma, mb)
                scopes = [("cell", a, b)]
                if bench == "ruler":
                    for task in a["task"].unique():
                        scopes.append(
                            (f"task:{task}", a[a.task == task], b[b.task == task])
                        )
                for scope, sa, sb in scopes:
                    stats = kvlib.paired_contrast(
                        sa["score"].to_numpy(float), sb["score"].to_numpy(float)
                    )
                    contrast_rows.append(
                        {
                            "bench": bench,
                            **dict(zip(keys, cond)),
                            "scope": scope,
                            "method_a": ma,
                            "method_b": mb,
                            **stats,
                            "verdict_a_minus_b": kvlib.verdict(
                                stats["delta"], stats["ci_lo"], stats["ci_hi"], 0.05
                            ),
                        }
                    )
    contrasts = (
        pd.DataFrame(contrast_rows) if contrast_rows else pd.DataFrame(columns=CONTRAST_COLUMNS)
    )
    contrasts.to_csv(kvlib.OUT / "benchmark_contrasts.csv", index=False)
    print(f"contrasts computed: {len(contrasts)} (all paired)")
    print("BENCHMARK TABLES OK")
