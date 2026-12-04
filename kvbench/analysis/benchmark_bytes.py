"""Realized cache bytes of RULER and LongBench cells, from meter_cache_bytes.py.

The RULER and LongBench runs record a compression ratio, not bytes, so run
meter_cache_bytes.py first, on one GPU, once per model:

    PYTHONPATH=. python -B kvbench/analysis/meter_cache_bytes.py --model <model>

Reads the cache_bytes/<model>.jsonl files it writes (files named <model>__<tag>.jsonl are
quick or tagged runs and are skipped) and writes out/benchmark_bytes.csv: per condition and
method, the realized bytes, their fraction of the dense cache, and their ratio to SnapKV at
the same condition. No score is read.
"""

import json
import sys
from pathlib import Path

import pandas as pd

import kvlib

MET = Path(__file__).resolve().parent / "cache_bytes"

rows = []
for path in sorted(MET.glob("*.jsonl")):
    if "__" in path.name:  # <model>__<tag>.jsonl: quick or tagged runs
        continue
    with path.open() as fh:
        for line in fh:
            r = json.loads(line)
            rows.append(
                {
                    "model": r["model"],
                    "bench": r["bench"],
                    "condition": r["condition"],
                    "budget": r["budget"],
                    "method": r["method"],
                    "context_index": r["context_index"],
                    "context_tokens": r["context_tokens"],
                    "total_bytes": r["total_bytes"],
                    "mean_tokens_per_layer": sum(r["tokens_per_layer"]) / len(r["tokens_per_layer"]),
                    "max_tokens_per_layer": max(r["tokens_per_layer"]),
                    "dense_total_bytes": r.get("dense_total_bytes"),
                    "bound_ratio": r.get("bound_compression_ratio"),
                }
            )
raw = pd.DataFrame(rows)
if not len(raw):
    print(
        f"SKIPPED: no metering file in {MET}. The RULER and LongBench runs record no bytes; run "
        "meter_cache_bytes.py first, on one GPU, once per model (PYTHONPATH=. python -B "
        "kvbench/analysis/meter_cache_bytes.py --model <model>), then rerun this script."
    )
    sys.exit(0)

dense = raw[raw.method == "dense"][
    ["model", "bench", "condition", "context_index", "total_bytes"]
].rename(columns={"total_bytes": "dense_bytes"})
arms = raw[raw.method != "dense"].merge(
    dense, on=["model", "bench", "condition", "context_index"], validate="many_to_one"
)
arms["frac_of_dense"] = arms.total_bytes / arms.dense_bytes

cell = (
    arms.groupby(["model", "bench", "condition", "budget", "method"])
    .agg(
        n_contexts=("context_index", "count"),
        bytes_mean=("total_bytes", "mean"),
        bytes_min=("total_bytes", "min"),
        bytes_max=("total_bytes", "max"),
        frac_of_dense=("frac_of_dense", "mean"),
        mean_tokens_per_layer=("mean_tokens_per_layer", "mean"),
        bound_ratio=("bound_ratio", "first"),
    )
    .reset_index()
)
snap = cell[cell.method == "snapkv"][
    ["model", "bench", "condition", "budget", "bytes_mean"]
].rename(columns={"bytes_mean": "snapkv_bytes"})
cell = cell.merge(snap, on=["model", "bench", "condition", "budget"], how="left")
cell["vs_snapkv"] = cell.bytes_mean / cell.snapkv_bytes
cell.to_csv(kvlib.OUT / "benchmark_bytes.csv", index=False)

pd.set_option("display.width", 250)
print("== realized fraction of dense, by method (all conditions pooled)")
print(
    cell.groupby("method")[["frac_of_dense", "vs_snapkv"]]
    .agg(["mean", "min", "max"])
    .round(4)
    .to_string()
)
print()
print("== ContourKV vs SnapKV byte ratio, per condition")
op = cell[cell.method == "contourkv"].sort_values(["model", "bench", "condition", "budget"])
print(
    op[
        ["model", "bench", "condition", "budget", "frac_of_dense", "vs_snapkv",
         "mean_tokens_per_layer", "n_contexts"]
    ]
    .round(3)
    .to_string(index=False)
)
print()
q = op.vs_snapkv.describe()
print(
    f"ContourKV/SnapKV byte ratio: min {op.vs_snapkv.min():.2f} "
    f"median {op.vs_snapkv.median():.2f} max {op.vs_snapkv.max():.2f} "
    f"over {len(op)} conditions"
)
print("BENCHMARK BYTES OK")
