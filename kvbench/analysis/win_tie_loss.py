"""Win/tie/loss tallies of ContourKV against every baseline, and realized-byte classes.

Every number comes from the contrast tables of needle_tables.py and benchmark_tables.py;
nothing is re-estimated here. On the needle benchmark the tallies are for ContourKVEngine,
the generation-time form whose cache the engine meters at the budget. On RULER and LongBench
they are for ContourKV at the press's configured compression ratio.
"""

import numpy as np
import pandas as pd

import kvlib

nc = pd.read_csv(kvlib.OUT / "needle_contrasts.csv")
wc = pd.read_csv(kvlib.OUT / "benchmark_contrasts.csv")
cells = pd.read_csv(kvlib.OUT / "needle_cells.csv")


def pick(frame, a, b):
    """Contrast rows for pair (a,b) oriented as a-minus-b."""
    fwd = frame[(frame.method_a == a) & (frame.method_b == b)].copy()
    rev = frame[(frame.method_a == b) & (frame.method_b == a)].copy()
    rev[["delta", "ci_lo", "ci_hi"]] = -rev[["delta", "ci_hi", "ci_lo"]].to_numpy()
    rev[["method_a", "method_b"]] = rev[["method_b", "method_a"]].to_numpy()
    if "record_a" in rev.columns:
        rev[["record_a", "record_b"]] = rev[["record_b", "record_a"]].to_numpy()
    out = pd.concat([fwd, rev], ignore_index=True)
    out["verdict"] = [
        kvlib.verdict(r.delta, r.ci_lo, r.ci_hi, 0.05) for r in out.itertuples()
    ]
    return out


# ------------------------------------------------------------- bytes classes
print("=" * 88)
print("REALIZED BYTES BY CLASS (needle engine metering)")
costs = pd.read_csv(kvlib.OUT / "needle_bytes.csv")
MASKED = ["KVzip", "FastKVzip", "Ada-KV", "ExpectedAttention", "DuoAttention"]
for label, methods in [
    ("evicting presses (SnapKV-class + Compactor/KVzap/CriticalKV/KeyDiff/KNorm)",
     ["SnapKV", "PyramidKV", "TOVA", "StreamingLLM", "KNorm", "KeyDiff", "CriticalKV", "Compactor", "KVzap"]),
    ("generation-time rules (H2O, ContourKVEngine)", ["H2O", "ContourKVEngine"]),
    ("masking presses, dense bytes (no physical savings)", MASKED),
    ("ContourKV reading-time press", ["ContourKV"]),
]:
    sub = costs[costs.method.isin(methods)]
    print(
        f"  {label}: vs condition median {sub.vs_condition_median.min():.2f}x .. "
        f"{sub.vs_condition_median.max():.2f}x ; vs dense "
        f"{sub.vs_dense.min():.4f} .. {sub.vs_dense.max():.4f}"
    )

# ------------------------------------------------------------- tallies
print()
print("=" * 88)
print("WIN/TIE/LOSS (needle: ContourKVEngine, metered at the budget)")


def summarize(tag, frame):
    frame = frame.copy()
    w = int((frame.verdict.str.startswith("win")).sum())
    l = int((frame.verdict.str.startswith("loss")).sum())
    t = int((frame.verdict == "tie").sum())
    sub = int(frame.verdict.str.contains("sub-noise-floor").sum())
    print(f"  {tag}: {w} win / {t} tie / {l} loss over {len(frame)} conditions"
          + (f"  [{sub} sub-noise-floor]" if sub else ""))
    return {"contrast": tag, "win": w, "tie": t, "loss": l, "n": len(frame), "sub_noise": sub}


rows = []
fe = "ContourKVEngine"
for opp in ["SnapKV", "TOVA", "StreamingLLM", "H2O", "KVzip", "Compactor", "KeyDiff",
            "CriticalKV", "PyramidKV", "KNorm", "KVzap", "FastKVzip", "Ada-KV",
            "ExpectedAttention", "DuoAttention"]:
    sub = pick(nc, fe, opp)
    if not len(sub):
        continue
    rows.append({**summarize(f"needle {fe} vs {opp}", sub), "stratum": "needle"})

print()
print("  needle, per budget (ContourKVEngine vs SnapKV):")
fs = pick(nc, fe, "SnapKV")
for budget, grp in fs.groupby("budget"):
    summarize(f"    s={budget}", grp)

print()
print("  RULER and LongBench (ContourKV press at the configured compression ratio; the")
print("   benchmark pipeline records no bytes, see benchmark_bytes.py):")
for opp in ["KVzip", "SnapKV", "Compactor", "ExpectedAttention", "KVzap", "FastKVzip"]:
    sub = pick(wc[wc.scope == "cell"], "ContourKV", opp)
    if not len(sub):
        continue
    rows.append({**summarize(f"benchmarks ContourKV vs {opp}", sub), "stratum": "benchmarks"})

pd.DataFrame(rows).to_csv(kvlib.OUT / "win_tie_loss.csv", index=False)

# --------------------------------------------------- against the best baseline
print()
print("  needle, ContourKVEngine minus the best evicting baseline per condition:")
evict = ["SnapKV", "PyramidKV", "TOVA", "StreamingLLM", "KNorm", "KeyDiff", "CriticalKV",
         "Compactor", "KVzap", "H2O"]
ncells = cells[cells.method.isin(evict)]
best = ncells.loc[ncells.groupby(["model", "length", "budget"]).hit_rate.idxmax()]
fe_cells = cells[cells.method == fe][["model", "length", "budget", "hit_rate"]]
merged = best.merge(fe_cells, on=["model", "length", "budget"], suffixes=("_best", "_floor"))
merged["floor_minus_best"] = merged.hit_rate_floor - merged.hit_rate_best
print(merged.groupby(["model", "budget"])["floor_minus_best"].agg(["mean", "min", "max"]).round(3).to_string())

# --------------------------------------------------------------- length trend
print()
print("MARGIN BY LENGTH (ContourKVEngine minus SnapKV, per model and budget):")
trend = fs.pivot_table(index=["model", "budget"], columns="length", values="delta")
print(trend.round(3).to_string())
print()
print("WIN/TIE/LOSS OK")
