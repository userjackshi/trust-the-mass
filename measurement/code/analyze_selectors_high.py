"""The high-budget selector audit analysis: the BINARY headroom AUC of the selector audit (dropped mass
predicting each deployed rule's excess error; App. C, Figure 4) re-tested at native budgets -- pure stdlib, no torch/numpy.

Reads the per-family ``runs/selectors_high_*/selectors_high.json`` blobs (``{report, records}`` from ``audit_selectors_high.py``;
each SLIM record is one instance (example, layer, head, row, budget s in {64,128,256}) carrying the
two DEPLOYABLE references ``es_mass`` (top-mass) / ``es_bal`` (balancing) + ``dropped_mass`` + one
``es_<method>`` per KV-eviction rule). At native budgets there is NO ES oracle, so the binary headroom
label is anchored on the two references instead:

  * **headroom vs mass** -- ``es_method >= 1.11 * es_mass`` (vs the deployed incumbent). Its AUC
    (dropped_mass -> label) with a head-cluster-bootstrap 95% CI is the statistic this analysis tests:
    at ``s <= 32`` this saturated (frac 0.75-0.99, AUC 0.49-0.64); the expectation is that at native
    budgets frac de-saturates and AUC >= 0.70 for the mass-anchored rules.
  * **headroom vs bal** -- ``es_method >= 1.11 * es_bal`` (vs the cheap optimum). ``es_bal`` is a
    heuristic reference one-sided the WRONG way (``es_bal >= the true balancing optimum``), so this
    label is CONSERVATIVE (a higher threshold than 1.11x the true optimum -> under-reports headroom).

Uses the SAME Mann-Whitney ``auc``, head-cluster bootstrap, ``spearman`` and ``quantile`` as
``analyze_selectors`` / ``dropped_mass_auc`` (imported when available, else mirrored) so the tables agree
cell-for-cell with the selector audit (analyze_selectors.py) and the dropped-mass figures (fig_dropped_mass.py).

PRE-REGISTERED verdict:
  the binary headroom AUC, tested in the regime that admits it: labels = es_method >= 1.11*es_mass
  (vs the deployable incumbent) and >= 1.11*es_bal (vs the cheap optimum); expectation: frac_headroom
  de-saturates and AUC(dropped_mass -> headroom-vs-mass) >= 0.70 for the mass-anchored rules would
  support the binary form of the headroom prediction; reported either way.

Usage:
    python code/analyze_selectors_high.py --runs 'runs/selectors_high_*/selectors_high.json' --out-csv out/selectors_high.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple
import paths

# Reuse the shared stat kernels (auc / head-cluster bootstrap / spearman / quantile / family_label) so
# the high-budget selector audit numbers match the dropped-mass tables (§2, Table 1) cell-for-cell; mirror them if the import surface moves.
try:
    from analyze_selectors import auc, spearman, quantile, family_label, _auc_boot_ci, _finite
except Exception:                                                        # pragma: no cover
    import random as _random
    from dropped_mass_auc import auc, spearman                                 # type: ignore
    from fig_dropped_mass import quantile                                      # type: ignore

    def _finite(x) -> bool:
        return isinstance(x, (int, float)) and math.isfinite(x)

    def family_label(model_id: str) -> str:
        return str(model_id).split("/")[-1]

    def _auc_boot_ci(clusters, n_boot, seed: int = 0):
        K = len(clusters)
        if K < 2:
            return float("nan"), float("nan")
        rng = _random.Random(seed)
        aucs = []
        for _ in range(n_boot):
            scores, labels = [], []
            for _k in range(K):
                for sc, lb in clusters[rng.randrange(K)]:
                    scores.append(sc)
                    labels.append(lb)
            a = auc(scores, labels)
            if math.isfinite(a):
                aucs.append(a)
        if len(aucs) < max(20, n_boot // 10):
            return float("nan"), float("nan")
        aucs.sort()
        return aucs[int(0.025 * len(aucs))], aucs[min(len(aucs) - 1, int(0.975 * len(aucs)))]

# The four mass-anchored methods the pre-registered verdict tests; StreamingLLM is the positional
# control; quest_oracle is the granularity diagnostic. All recorded, none is a leaderboard claim.
MASS_METHODS = ["snapkv", "h2o", "tova_cf", "quest"]

# (method, reading, es-field). quest_p16 is recorded at EVERY native budget here (in-regime), so
# unlike the selector audit there is no budget filter, and there is no top-mass identity row (no ES cert).
METHODS: List[Tuple[str, str, str]] = [
    ("snapkv",       "pq", "es_snapkv"),
    ("snapkv_cf",    "cf", "es_snapkv_cf"),
    ("h2o",          "pq", "es_h2o"),
    ("h2o_cf",       "cf", "es_h2o_cf"),
    ("tova_cf",      "cf", "es_tova_cf"),
    ("quest",        "pq", "es_quest"),
    ("quest_p16",    "pq", "es_quest_p16"),
    ("quest_oracle", "pq", "es_quest_oracle"),
    ("streaming",    "pq", "es_streaming"),
]

REPORT_TEXT = (
    "the binary headroom AUC, tested in the regime that admits it: labels = es_method >= "
    "1.11*es_mass (vs the deployable incumbent) and >= 1.11*es_bal (vs the cheap optimum); "
    "expectation: frac_headroom de-saturates and AUC(dropped_mass -> headroom-vs-mass) >= 0.70 for "
    "the mass-anchored rules would support the binary form of the headroom prediction; reported either way.")

SELECTOR_HIGH_COLS = ["family", "method", "reading", "s", "n", "frac_hr_vs_mass", "auc_vs_mass",
               "auc_lo95", "auc_hi95", "frac_hr_vs_bal", "auc_vs_bal", "med_over_mass",
               "spearman_dm_es_method"]


# --------------------------------------------------------------------------- loading

def _expand(patterns: Sequence[str]) -> List[str]:
    paths: List[str] = []
    for pat in patterns:
        paths.extend(sorted(glob.glob(pat)) or ([pat] if os.path.exists(pat) else []))
    return paths


def load_runs(patterns: Sequence[str]) -> "Dict[str, List[dict]]":
    """{model_id: records} for the high-budget selector audit blobs (first blob per model wins)."""
    out: Dict[str, List[dict]] = {}
    for path in _expand(patterns):
        with open(path) as f:
            blob = json.load(f)
        rep = blob.get("report", {}) or {}
        model = rep.get("model") or os.path.basename(os.path.dirname(path))
        if model in out:
            continue
        out[model] = blob["records"]
    return out


# --------------------------------------------------------------------------- per-method row

def method_row(records: List[dict], family: str, method: str, reading: str, es_field: str,
               s: int, win_tol: float, n_boot: int) -> Optional[dict]:
    """One selectors_high.csv row for (family, method, reading, budget s). Both binary labels are anchored on
    the deployable references (there is no ES oracle). A record qualifies only if es_method, dropped_
    mass, es_mass (>0) and es_bal (>0) are all finite -- instances where top-mass is already
    exact (es_mass = 0) are dropped, which is exactly where the binary label would be vacuous."""
    thr = 1.0 / win_tol                                                  # 1.11
    dms: List[float] = []
    ess: List[float] = []
    lab_mass: List[int] = []
    lab_bal: List[int] = []
    over_mass: List[float] = []
    clusters: Dict[Tuple[int, int], List[Tuple[float, int]]] = defaultdict(list)
    for r in records:
        if r.get("s") != s:
            continue
        es_m = r.get(es_field)
        dm = r.get("dropped_mass")
        esmass = r.get("es_mass")
        esbal = r.get("es_bal")
        if not (_finite(es_m) and _finite(dm) and _finite(esmass) and esmass > 0
                and _finite(esbal) and esbal > 0):
            continue
        lm = 1 if es_m >= thr * esmass else 0
        lb = 1 if es_m >= thr * esbal else 0
        dms.append(dm)
        ess.append(es_m)
        lab_mass.append(lm)
        lab_bal.append(lb)
        over_mass.append(es_m / esmass)
        clusters[(r["layer"], r["head"])].append((dm, lm))
    if not dms:
        return None

    a_mass = auc(dms, lab_mass)
    a_bal = auc(dms, lab_bal)
    lo, hi = _auc_boot_ci(list(clusters.values()), n_boot)
    return {
        "family": family, "method": method, "reading": reading, "s": int(s), "n": len(dms),
        "frac_hr_vs_mass": round(sum(lab_mass) / len(lab_mass), 4),
        "auc_vs_mass": round(a_mass, 4) if math.isfinite(a_mass) else float("nan"),
        "auc_lo95": round(lo, 4) if math.isfinite(lo) else float("nan"),
        "auc_hi95": round(hi, 4) if math.isfinite(hi) else float("nan"),
        "frac_hr_vs_bal": round(sum(lab_bal) / len(lab_bal), 4),
        "auc_vs_bal": round(a_bal, 4) if math.isfinite(a_bal) else float("nan"),
        "med_over_mass": round(st.median(over_mass), 4),
        "spearman_dm_es_method": round(spearman(dms, ess), 4),
    }


def build_rows(by_model: Dict[str, List[dict]], win_tol: float, n_boot: int) -> List[dict]:
    rows: List[dict] = []
    for model, recs in by_model.items():
        fam = family_label(model)
        budgets = sorted({r["s"] for r in recs if _finite(r.get("s"))})
        for method, reading, es_field in METHODS:
            for s in budgets:
                row = method_row(recs, fam, method, reading, es_field, s, win_tol, n_boot)
                if row is not None:
                    rows.append(row)
    return rows


# --------------------------------------------------------------------------- CSV + verdict

def _write_csv(path: str, cols: List[str], rows: List[dict]) -> None:
    import csv
    with open(path, "w", newline="\n") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(cols)
        for r in rows:
            wr.writerow([r[c] for c in cols])
    print(f"wrote {path}  ({len(rows)} rows)")


def print_verdict(rows: List[dict], families: List[str]) -> None:
    """Print the pre-registered verdict: does frac de-saturate and does AUC(dm->headroom-vs-mass) reach
    0.70 for the mass-anchored rules? Reported either way (no hard gate here -- the point is
    to give the binary headroom label a regime where it CAN pass or fail on its merits)."""
    idx = {(r["family"], r["method"], r["s"]): r for r in rows}
    budgets = sorted({r["s"] for r in rows})
    print("\n=== the high-budget selector audit: binary headroom AUC at native budgets ===")
    print(REPORT_TEXT)
    print(f"\n{'family':13} {'method':13} {'rd':>3} {'s':>4} {'n':>6} {'frcHRm':>7} {'AUCm':>6} "
          f"{'[lo,hi]':>15} {'frcHRb':>7} {'AUCb':>6} {'medOvM':>7} {'rho':>6}")
    for r in rows:
        ci = (f"[{r['auc_lo95']:.2f},{r['auc_hi95']:.2f}]" if math.isfinite(r["auc_lo95"]) else "[--,--]")
        aucm = r["auc_vs_mass"] if math.isfinite(r["auc_vs_mass"]) else float("nan")
        aucb = r["auc_vs_bal"] if math.isfinite(r["auc_vs_bal"]) else float("nan")
        print(f"{r['family']:13} {r['method']:13} {r['reading']:>3} {r['s']:>4} {r['n']:>6} "
              f"{r['frac_hr_vs_mass']*100:>6.1f}% {aucm:>6.3f} {ci:>15} "
              f"{r['frac_hr_vs_bal']*100:>6.1f}% {aucb:>6.3f} {r['med_over_mass']:>7.3f} "
              f"{r['spearman_dm_es_method']:>6.2f}")

    # de-saturation: at s <= 32 the label saturates (frac 0.75-0.99, App. C); call it de-saturated if the mass-anchored
    # rules' median headroom fraction has moved meaningfully off the ceiling (<= 0.90).
    print("\n-- de-saturation + AUC>=0.70 for the mass-anchored rules (per family x budget) --")
    for fam in families:
        for s in budgets:
            fr = [idx[(fam, m, s)]["frac_hr_vs_mass"] for m in MASS_METHODS if (fam, m, s) in idx]
            au = [idx[(fam, m, s)]["auc_vs_mass"] for m in MASS_METHODS
                  if (fam, m, s) in idx and math.isfinite(idx[(fam, m, s)]["auc_vs_mass"])]
            if not fr:
                continue
            med_fr = st.median(fr)
            desat = "de-saturated" if med_fr <= 0.90 else "still saturated"
            n_ge = sum(1 for a in au if a >= 0.70)
            head = f"  {fam:13} s={s:>4}  median frac_hr_vs_mass={med_fr:.3f} ({desat}); "
            if au:
                print(head + f"AUC>=0.70 on {n_ge}/{len(au)} mass rules (median AUC={st.median(au):.3f})")
            else:
                print(head + "AUC undefined")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[os.path.join(paths.RUNS, "selectors_high_*/selectors_high.json")],
                    help="selectors_high.json paths or globs (one per family)")
    ap.add_argument("--win-tol", type=float, default=0.90,
                    help="headroom iff es_method >= (1/win_tol)*ref (win_tol=0.90 -> 1.11)")
    ap.add_argument("--boot", type=int, default=2000, help="head-cluster bootstrap resamples")
    ap.add_argument("--out-csv", default=os.path.join(paths.RESULTS, "selectors_high.csv"))
    args = ap.parse_args(argv)

    by_model = load_runs(args.runs)
    if not by_model:
        raise SystemExit("no selectors_high.json matched --runs")
    rows = build_rows(by_model, args.win_tol, args.boot)
    _write_csv(args.out_csv, SELECTOR_HIGH_COLS, rows)
    print_verdict(rows, [family_label(m) for m in by_model])


if __name__ == "__main__":
    raise SystemExit(main())
