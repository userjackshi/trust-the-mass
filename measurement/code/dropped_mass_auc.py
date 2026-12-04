"""Cross-model replication analysis -- pure Python, no torch.

Reads several finished ``heads.json`` runs (one per model) and asks: does the
paper's picture replicate across model families? Three replication checks per model,
each a claim from the paper:

  1. EDGE STRUCTURE (edge/int in Table 1, App. B.1). Wins -- instances where a subset other than
     top-mass wins, kappahat >= 1/win_tol (1.11 at the default) -- concentrate at the network edges.
     We split layers by normalised depth into edge-first / edge-last / interior and report
     the win rate in each, the edge/interior ratio with a head-cluster-bootstrap
     95% CI, a per-decile profile, and the per-layer rank correlation between the
     dropped-mass profile and the win-rate profile (rho_depth in Table 1).
  2. SURROGATE (rho(Phi, ES_pool) in Table 1 and App. B.5). The residual Phi tracks the optimum:
     Spearman(Phi, ES) high -- reported pooled AND as the median of within-(layer,head)
     correlations (pooled rank stats include between-head scale variation; the within-head
     median controls for it).
  3. DROPPED-MASS AUC (§2 "Dropped mass"; AUC in Table 1). The O(N) dropped mass bar-m_s predicts the
     win label: AUC(dropped_mass -> win). This is the paper's dropped-mass prediction -- a
     statistical one. The spectral control AUC(-r_eff) is also reported; it does not outperform
     bar-m_s on any model (App. B.6, "Absolute forms"), so the replication check uses the
     dropped-mass AUC.

Also reports the balancing-selector sanity (median kappa_bal ~ 1, median swaps) when present.

Usage:
    python code/dropped_mass_auc.py --runs 'runs/heads_*/heads.json'
    python code/dropped_mass_auc.py --runs runs/heads_A/heads.json runs/heads_B/heads.json --out-csv out/xm.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import statistics as st
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from jsonio import load_json  # transparent .gz (the 20-document runs are stored as heads.json.gz)


# --------------------------------------------------------------------------- helpers

def _finite(xs):
    return [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]


def spearman(a: List[float], b: List[float]) -> float:
    """Spearman rank correlation (average ranks for ties), over jointly-finite pairs."""
    pairs = [(x, y) for x, y in zip(a, b) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 3:
        return float("nan")
    ra = _avg_ranks([p[0] for p in pairs])
    rb = _avg_ranks([p[1] for p in pairs])
    n = len(pairs)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = math.sqrt(sum((x - ma) ** 2 for x in ra))
    vb = math.sqrt(sum((y - mb) ** 2 for y in rb))
    return cov / (va * vb) if va > 0 and vb > 0 else float("nan")


def _avg_ranks(xs: List[float]) -> List[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0                      # average 1-based rank of the tie block
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def auc(scores: List[float], labels: List[int]) -> float:
    """ROC-AUC = P(score of a positive > score of a negative), via the rank-sum (Mann-Whitney).
    Higher score should mean 'more likely positive'."""
    pairs = [(s, l) for s, l in zip(scores, labels) if math.isfinite(s)]
    pos = [s for s, l in pairs if l == 1]
    neg = [s for s, l in pairs if l == 0]
    if not pos or not neg:
        return float("nan")
    ranks = _avg_ranks([s for s, _ in pairs])
    sum_pos = sum(r for r, (_, l) in zip(ranks, pairs) if l == 1)
    n_pos, n_neg = len(pos), len(neg)
    u = sum_pos - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def edge_zone(layer: int, n_layers: int, lo_frac: float, hi_frac: float) -> str:
    """Classify a layer by normalised depth: 'edge_first' | 'edge_last' | 'interior'."""
    n_first = max(1, round(lo_frac * n_layers))
    n_last = max(1, round(hi_frac * n_layers))
    if layer < n_first:
        return "edge_first"
    if layer >= n_layers - n_last:
        return "edge_last"
    return "interior"


def _edge_ratio_boot_ci(records: List[dict], n_layers: int, lo_frac: float, hi_frac: float,
                        n_boot: int = 1000, seed: int = 0) -> Tuple[float, float]:
    """Head-cluster bootstrap 95% CI for the edge/interior win-rate ratio.

    Instances within a (layer, head) cluster are correlated (same rows/docs/budgets), so we
    resample whole clusters with replacement and recompute the ratio; percentile interval. The
    edge rate uses the SAME estimator as ``summarize_model`` -- the unweighted mean of the
    edge-first and edge-last zone rates, not a pooled edge rate -- so the interval brackets the
    reported point estimate (pooling the two edges instead can leave the point outside the CI when
    the two edges differ sharply, e.g. an output-sharpened QK-norm model).
    """
    clusters = defaultdict(lambda: [0, 0, ""])                   # (layer,head) -> [wins, n, zone]
    for r in records:
        c = clusters[(r["layer"], r["head"])]
        c[0] += r["_win"]; c[1] += 1
        c[2] = edge_zone(r["layer"], n_layers, lo_frac, hi_frac)
    cl = list(clusters.values())
    rng = random.Random(seed)
    ratios = []
    for _ in range(n_boot):
        acc = {"edge_first": [0, 0], "edge_last": [0, 0], "interior": [0, 0]}   # zone -> [wins, n]
        for _k in range(len(cl)):
            w, n, z = cl[rng.randrange(len(cl))]
            acc[z][0] += w; acc[z][1] += n
        edge = [acc[z][0] / acc[z][1] for z in ("edge_first", "edge_last") if acc[z][1] > 0]
        iw, inn = acc["interior"]
        if edge and inn > 0 and iw > 0:
            ratios.append((sum(edge) / len(edge)) / (iw / inn))
    if len(ratios) < max(20, n_boot // 10):
        return float("nan"), float("nan")
    ratios.sort()
    return ratios[int(0.025 * len(ratios))], ratios[min(len(ratios) - 1, int(0.975 * len(ratios)))]


# --------------------------------------------------------------------------- per model

def summarize_model(records: List[dict], *, win_tol: float, lo_frac: float, hi_frac: float,
                    budget: Optional[int]) -> Dict:
    if budget is not None:
        records = [r for r in records if r.get("s") == budget]
    if not records:
        return {}
    n_layers = max(r["layer"] for r in records) + 1

    # recompute the win label from ES/es_mass so --win-tol is authoritative across runs
    for r in records:
        r["_win"] = 1 if (r["es_mass"] > 0 and r["ES"] <= win_tol * r["es_mass"]) else 0

    zones = defaultdict(list)                           # zone -> [win flags]
    for r in records:
        zones[edge_zone(r["layer"], n_layers, lo_frac, hi_frac)].append(r["_win"])
    zone_rate = {z: (sum(v) / len(v) if v else float("nan")) for z, v in zones.items()}

    # per-decile depth profile of the win rate (for a figure)
    dec = defaultdict(list)
    for r in records:
        d = min(9, int(10 * r["layer"] / max(n_layers, 1)))
        dec[d].append(r["_win"])
    profile = [round(sum(dec[d]) / len(dec[d]), 4) if dec.get(d) else float("nan") for d in range(10)]

    interior = zone_rate.get("interior", float("nan"))
    edge = _finite([zone_rate.get("edge_first"), zone_rate.get("edge_last")])
    edge_rate = sum(edge) / len(edge) if edge else float("nan")
    ci_lo, ci_hi = _edge_ratio_boot_ci(records, n_layers, lo_frac, hi_frac)

    # per-layer profiles: does the dropped-mass depth profile predict the win-rate depth
    # profile? (rho_depth in Table 1; the edge/interior ratio is its summary)
    lay_win, lay_dm = defaultdict(list), defaultdict(list)
    for r in records:
        lay_win[r["layer"]].append(r["_win"])
        lay_dm[r["layer"]].append(r.get("dropped_mass", float("nan")))
    layers_sorted = sorted(lay_win)
    def _mean_fin(xs):
        f = _finite(xs)
        return sum(f) / len(f) if f else float("nan")
    depth_rank_corr = spearman(
        [_mean_fin(lay_dm[l]) for l in layers_sorted],
        [sum(lay_win[l]) / len(lay_win[l]) for l in layers_sorted])

    # within-(layer,head) surrogate correlation: median across clusters (controls for the
    # between-head scale variation that inflates the pooled rank correlation)
    by_head = defaultdict(list)
    for r in records:
        by_head[(r["layer"], r["head"])].append(r)
    within = []
    for rs in by_head.values():
        if len(rs) >= 6:
            rho = spearman([r.get("phi_tail", float("nan")) for r in rs], [r["ES"] for r in rs])
            if math.isfinite(rho):
                within.append(rho)
    within_med = st.median(within) if within else float("nan")

    kap = _finite([r["kappa"] for r in records])
    kbal = _finite([r.get("kappa_bal", float("nan")) for r in records])
    return {
        "n_instances": len(records),
        "n_layers": n_layers,
        "nonmass_overall": round(sum(r["_win"] for r in records) / len(records), 4),
        "nonmass_edge": round(edge_rate, 4),
        "nonmass_interior": round(interior, 4),
        "edge_over_interior": round(edge_rate / interior, 3) if interior and interior == interior and interior > 0 else float("inf"),
        "edge_ci_lo": round(ci_lo, 3) if math.isfinite(ci_lo) else float("nan"),
        "edge_ci_hi": round(ci_hi, 3) if math.isfinite(ci_hi) else float("nan"),
        "depth_profile": profile,
        "depth_rank_corr": round(depth_rank_corr, 4) if math.isfinite(depth_rank_corr) else float("nan"),
        "spearman_phi_ES": round(spearman([r.get("phi_tail", float("nan")) for r in records],
                                          [r["ES"] for r in records]), 4),
        "spearman_phi_ES_within_med": round(within_med, 4) if math.isfinite(within_med) else float("nan"),
        # the dropped-mass prediction: the O(N) dropped mass predicts headroom ...
        "auc_droppedmass_headroom": round(auc([r.get("dropped_mass", float("nan")) for r in records],
                                              [r["_win"] for r in records]), 4),
        "spearman_win_droppedmass": round(spearman([r.get("dropped_mass", float("nan")) for r in records],
                                                   [float(r["_win"]) for r in records]), 4),
        "spearman_win_D": round(spearman([r.get("D", float("nan")) for r in records],
                                         [float(r["_win"]) for r in records]), 4),
        # ... and the spectral control, reported only (it does not outperform the dropped mass,
        # App. B.6; see module docstring)
        "auc_reff_headroom": round(auc([-r.get("r_eff", float("nan")) for r in records],
                                       [r["_win"] for r in records]), 4),
        "median_kappa": round(st.median(kap), 4) if kap else float("nan"),
        "median_kappa_bal": round(st.median(kbal), 4) if kbal else float("nan"),
        "median_swaps": round(st.median(_finite([r.get("n_swaps", float("nan")) for r in records])), 2)
                        if _finite([r.get("n_swaps", float("nan")) for r in records]) else float("nan"),
    }


def replicates(s: Dict, edge_ratio_bar: float, spearman_bar: float, auc_bar: float) -> Tuple[bool, str]:
    """Three replication signals. The replication check uses the dropped-mass AUC; AUC(-r_eff) is reported but NOT checked -- it
    is the spectral control, which does not outperform the dropped mass (App. B.6)."""
    checks = []
    e = s["edge_over_interior"] >= edge_ratio_bar
    checks.append(("edge>interior", e, s["edge_over_interior"]))
    sp = s["spearman_phi_ES"] >= spearman_bar
    checks.append(("Phi->ES", sp, s["spearman_phi_ES"]))
    au = s["auc_droppedmass_headroom"] >= auc_bar
    checks.append(("dropmass->headroom", au, s["auc_droppedmass_headroom"]))
    ok = e and sp and au
    tag = ", ".join(f"{name}{'OK' if good else 'X'}({val})" for name, good, val in checks)
    return ok, tag


# --------------------------------------------------------------------------- driver

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="heads.json paths or globs (one per model)")
    ap.add_argument("--win-tol", type=float, default=0.90,
                    help="win (a subset other than top-mass wins) iff ES <= win_tol*es_mass")
    ap.add_argument("--edge-lo", type=float, default=0.08, help="fraction of layers counted as edge-first")
    ap.add_argument("--edge-hi", type=float, default=0.15, help="fraction of layers counted as edge-last")
    ap.add_argument("--budget", type=int, default=None, help="restrict to one budget s (else pool all)")
    ap.add_argument("--edge-ratio-bar", type=float, default=1.5)
    ap.add_argument("--spearman-bar", type=float, default=0.90)
    ap.add_argument("--auc-bar", type=float, default=0.60)
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args(argv)

    paths = []
    for pat in args.runs:
        matched = sorted(glob.glob(pat))
        if matched:
            paths.extend(matched)
        elif os.path.exists(pat) or os.path.exists(pat + ".gz"):
            paths.append(pat)                              # explicit path; jsonio resolves the .gz sibling
    if not paths:
        raise SystemExit("no run files matched --runs")

    summaries = {}
    for path in paths:
        blob = load_json(path)                            # transparent gzip (the 20-document runs are .gz)
        records = blob["records"] if "records" in blob else blob
        model = (blob.get("report", {}) or {}).get("model") or os.path.basename(os.path.dirname(path))
        summaries[model] = summarize_model(records, win_tol=args.win_tol, lo_frac=args.edge_lo,
                                           hi_frac=args.edge_hi, budget=args.budget)

    # ---- comparison table ----
    scope = f"budget s={args.budget}" if args.budget else "pooled over budgets"
    print(f"\nCross-model replication ({scope}; edge = first {args.edge_lo:.0%} + last {args.edge_hi:.0%} of layers)\n")
    hdr = (f"{'model':32} {'L':>3} {'n':>7} {'nm_all':>7} {'nm_edge':>8} {'nm_int':>7} "
           f"{'edge/int[95%CI]':>18} {'depth_rc':>8} {'rho(Phi,ES)':>11} {'rho_within':>10} "
           f"{'AUC(mbar)':>9} {'AUC(reff)':>9} {'med_kap':>7} {'kap_bal':>7}")
    print(hdr); print("-" * len(hdr))
    for model, s in summaries.items():
        if not s:
            print(f"{model:32} (no records)"); continue
        ci = f"[{s['edge_ci_lo']:.2f},{s['edge_ci_hi']:.2f}]" if s['edge_ci_lo'] == s['edge_ci_lo'] else "[--,--]"
        print(f"{model[:32]:32} {s['n_layers']:>3} {s['n_instances']:>7} "
              f"{s['nonmass_overall']*100:>6.1f}% {s['nonmass_edge']*100:>7.1f}% {s['nonmass_interior']*100:>6.1f}% "
              f"{s['edge_over_interior']:>6.2f} {ci:>11} {s['depth_rank_corr']:>8.3f} "
              f"{s['spearman_phi_ES']:>11.3f} {s['spearman_phi_ES_within_med']:>10.3f} "
              f"{s['auc_droppedmass_headroom']:>9.3f} {s['auc_reff_headroom']:>9.3f} "
              f"{s['median_kappa']:>7.3f} {s['median_kappa_bal']:>7.3f}")

    print("\nreplication verdict per model (bars: edge/int>=%.1f, rho>=%.2f, AUC>=%.2f):"
          % (args.edge_ratio_bar, args.spearman_bar, args.auc_bar))
    n_ok = 0
    for model, s in summaries.items():
        if not s:
            continue
        ok, tag = replicates(s, args.edge_ratio_bar, args.spearman_bar, args.auc_bar)
        n_ok += ok
        print(f"  {'REPLICATES ' if ok else 'partial    '} {model[:40]:40}  [{tag}]")
    print(f"\n{n_ok}/{sum(1 for s in summaries.values() if s)} models replicate all three signals.")

    print("\ndepth profile (win rate by decile, 0=first layers .. 9=last):")
    for model, s in summaries.items():
        if s:
            print(f"  {model[:32]:32} " + " ".join(f"{x:.2f}" if x == x else " -- " for x in s["depth_profile"]))

    if args.out_csv:
        with open(args.out_csv, "w") as f:
            scalar_cols = ["model", "n_layers", "n_instances", "nonmass_overall", "nonmass_edge",
                           "nonmass_interior", "edge_over_interior", "edge_ci_lo", "edge_ci_hi",
                           "depth_rank_corr", "spearman_phi_ES", "spearman_phi_ES_within_med",
                           "auc_droppedmass_headroom", "spearman_win_droppedmass", "spearman_win_D",
                           "auc_reff_headroom", "median_kappa", "median_kappa_bal", "median_swaps"]
            cols = scalar_cols + [f"decile_{d}" for d in range(10)]
            f.write(",".join(cols) + "\n")
            for model, s in summaries.items():
                if not s:
                    continue
                row = [model] + [s[c] for c in scalar_cols[1:]] + s["depth_profile"]
                f.write(",".join(str(x) for x in row) + "\n")
        print(f"\nwrote {args.out_csv}")


if __name__ == "__main__":
    raise SystemExit(main())
