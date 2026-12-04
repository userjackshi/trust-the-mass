"""Realized cache bytes per needle cell, against the condition median and the dense cache.

Needle cells only, since the needle engine meters the bytes the cache holds; RULER and
LongBench cells record the press's compression ratio instead (meter_cache_bytes.py replays
their contexts to measure bytes).

Outputs:
  out/needle_bytes.csv             realized bytes per (condition, method), relative to the
                                   condition median and to the dense cache
  out/needle_bytes_off_median.csv  methods whose realized bytes deviate >1% from the
                                   condition median
"""

import pandas as pd

import kvlib

cells = pd.read_csv(kvlib.OUT / "needle_cells.csv")

# dense cache per (model, length): the pre-eviction cache measured by the engine rules
dense = (
    cells.dropna(subset=["bytes_before_mean"])
    .groupby(["model", "length"])["bytes_before_mean"]
    .max()
    .rename("dense_bytes")
    .reset_index()
)

rows = []
for (model, length, budget), grp in cells.groupby(["model", "length", "budget"]):
    med = grp["bytes_final_mean"].median()
    danchor = dense[(dense.model == model) & (dense.length == length)]["dense_bytes"]
    dense_bytes = float(danchor.iloc[0]) if len(danchor) else None
    for _, r in grp.iterrows():
        rows.append(
            {
                "model": model,
                "length": length,
                "budget": budget,
                "method": r["method"],
                "record": r["record"],
                "bytes_final_mean": r["bytes_final_mean"],
                "bytes_peak_mean": r["bytes_peak_mean"],
                "n_documents": r["n_documents"],
                "vs_condition_median": r["bytes_final_mean"] / med if med else None,
                "vs_dense": (r["bytes_final_mean"] / dense_bytes) if dense_bytes else None,
            }
        )
costs = pd.DataFrame(rows) if rows else pd.DataFrame(
    columns=["model", "length", "budget", "method", "record", "bytes_final_mean",
             "bytes_peak_mean", "n_documents", "vs_condition_median", "vs_dense"]
)
costs.to_csv(kvlib.OUT / "needle_bytes.csv", index=False)

flags = costs[(costs.vs_condition_median > 1.01) | (costs.vs_condition_median < 0.99)]
flags.to_csv(kvlib.OUT / "needle_bytes_off_median.csv", index=False)
print(f"rows: {len(costs)}; deviations of more than 1% from the condition median: {len(flags)}")
print(
    flags.groupby("method")["vs_condition_median"]
    .agg(["count", "min", "max"])
    .to_string()
)
print("NEEDLE BYTES OK")
