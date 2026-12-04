"""Selector-audit analysis: the deployed-selector verdict from the offline audit (§2 "Deployed
selectors and loss" and App. C; the three checks below) -- pure stdlib, no torch/numpy.

Reads the per-family ``runs/selectors_*/selectors.json`` blobs (``{report, records}`` from
``audit_selectors.py``; each SLIM record is one instance (example, layer, head, row, budget s) carrying
the measurement scalars ``ES`` / ``es_mass`` / ``dropped_mass`` and one ``es_<method>`` per KV-
eviction rule) and computes the three checks below, using the SAME Mann-Whitney ``auc`` and
head-cluster bootstrap as ``dropped_mass_auc.py`` so the tables agree cell-for-cell with the dropped-mass tables (§2, Table 1):

  * **dropped-mass prediction** -- whether the O(N) dropped mass predicts, a priori, WHERE each method
    leaves headroom. Per (family, method, reading, s): AUC(dropped_mass -> es_method >= 1.11*ES), a 95%
    head-cluster-bootstrap CI on it, and the headroom fraction. ``selectors.csv``. At s <= 32 the label
    is almost always 1 for the deployed rules, and App. C reports AUCs, pooled across families, of
    0.49 to 0.64 for mass rules and the positional control alike.
  * **gap ratios** -- the gap the mass tracks, descriptively: med / p90 of es_method/ES, med of
    es_method/es_mass, and Spearman(dropped_mass, es_method). Same ``selectors.csv`` row.
  * **allocation check** -- per family and uniform budget s_u, the cell-mean es of each selector
    (top-mass, balancing) under each allocator (uniform, Ada-KV-style mass-greedy, PyramidKV-style
    depth decay, the map) at a matched total budget. ``selector_allocation.csv``. App. B.6 reports that
    reallocating budget across heads by the map, or by the Ada-KV / PyramidKV-style allocators,
    increases pooled reconstruction error relative to a uniform budget at matched total memory
    (budget_allocation.py adds the cell-cluster CIs for map vs uniform). The console also checks, on
    the flat-cell aggregate, whether balancing at uniform allocation beats top-mass under every allocator.

Both readings are kept side by side -- *per-query* (es_snapkv/es_h2o/es_quest, an
upper bound on the method) and *cache-faithful* (es_snapkv_cf/es_h2o_cf/es_tova_cf, the harder
one-kept-set-serves-all-queries reading) -- so the two bracket each method. StreamingLLM is the
positional control (mass-free), and TOVA per-query is exactly top-mass, so its row is the
"certificate" row of Figure 4 (``identity_topmass`` = True, es_method := es_mass).

AUC CHECK (pre-registered; the rule in AUC_GATE_TEXT, which audit_selectors.py also records in
each run's report):
  The dropped-mass prediction holds iff pooled AUC(dropped_mass -> es_method >= 1.11*ES) >= 0.70
  for >= 3 of 4
  mass-based methods (SnapKV, H2O, TOVA-cf, Quest) on >= 3 of 4 families, AND StreamingLLM's AUC is
  not within 0.05 of the weakest passing mass-based method. The es_method/ES ratios are descriptive. Hard abort on
  any qk-verify failure.
The verdict is printed and written to ``selectors_gate.json`` (family-level pooled-AUC matrix + pass/fail).
The streaming clause is read directionally, since the positional control must fail the test
informatively: streaming's median-over-families pooled AUC must sit at least 0.05 BELOW the weakest
passing mass-based method's.

--check-prose joins the audit against the 3-document measurement runs (runs/heads_*/heads.json) on
(example, layer, head, row, s) per model and reports the median / p95 relative drift of ES and
es_mass; GPU nondeterminism is tolerated (median <= 1e-3 -> OK), systematic drift is not (WARN).

Usage:
    python code/analyze_selectors.py --runs 'runs/selectors_*/selectors.json' --out-csv out/selectors.csv \
        --alloc-csv out/selector_allocation.csv --check-prose 'runs/heads_*/heads.json'
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import statistics as st
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

# Reuse the stat kernels of dropped_mass_auc and fig_dropped_mass, so the selector-audit numbers match the
# dropped-mass tables (§2, Table 1) cell-for-cell (auc/spearman from dropped_mass_auc; quantile/FAMILIES from
# the fig_dropped_mass toolkit). Pure stdlib on both sides.
from dropped_mass_auc import auc, spearman
from fig_dropped_mass import FAMILIES, quantile
import paths

# The four mass-based methods the AUC check tests; StreamingLLM is the positional control.
MASS_METHODS = ["snapkv", "h2o", "tova_cf", "quest"]

# Method -> (reading, es-field, budget filter or None, identity-with-top-mass?). The reading tags
# the two readings; the identity flag marks the TOVA-pq == top-mass row (Figure 4's
# "certificate" row), whose es_method is es_mass and med_over_mass is forced to 1.0.
METHODS: List[Tuple[str, str, str, Optional[frozenset], bool]] = [
    ("snapkv",       "pq", "es_snapkv",       None,                 False),
    ("snapkv_cf",    "cf", "es_snapkv_cf",    None,                 False),
    ("h2o",          "pq", "es_h2o",          None,                 False),
    ("h2o_cf",       "cf", "es_h2o_cf",       None,                 False),
    ("tova_cf",      "cf", "es_tova_cf",      None,                 False),
    ("quest",        "pq", "es_quest",        None,                 False),
    ("quest_p16",    "pq", "es_quest_p16",    frozenset({16, 32}),  False),
    ("quest_oracle", "pq", "es_quest_oracle", None,                 False),
    ("streaming",    "pq", "es_streaming",    None,                 False),
    ("tova",         "pq", "es_mass",         None,                 True),
]

GRID = [4, 8, 16, 32]                       # the selector audit budget grid (the budget grid of §2)
ALLOCATORS = ["uniform", "adakv", "pyramidkv", "map"]
SELECTORS = [("topmass", "es_mass"), ("balancing", "es_bal")]

AUC_GATE_TEXT = (
    "The dropped-mass prediction holds iff pooled AUC(dropped_mass -> es_method >= 1.11*ES) >= 0.70 for >= 3 of 4 "
    "mass-based methods (SnapKV, H2O, TOVA-cf, Quest) on >= 3 of 4 families, AND StreamingLLM's AUC "
    "is not within 0.05 of the weakest passing mass-based method. The es_method/ES ratios are descriptive. Hard abort "
    "on any qk-verify failure.")

_FAMILY_LABEL = {fid: label for fid, label, *_ in FAMILIES}


def family_label(model_id: str) -> str:
    """Short family label for a model id, as in the dropped-mass figures (basename for unknown families)."""
    return _FAMILY_LABEL.get(model_id, str(model_id).split("/")[-1])


# --------------------------------------------------------------------------- loading

def _expand(patterns: Sequence[str]) -> List[str]:
    paths: List[str] = []
    for pat in patterns:
        paths.extend(sorted(glob.glob(pat)) or ([pat] if os.path.exists(pat) else []))
    return paths


def load_selector_runs(patterns: Sequence[str]) -> "Dict[str, List[dict]]":
    """{model_id: records} for the selector-audit blobs (first blob per model wins, like fig_dropped_mass)."""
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


# --------------------------------------------------------------------------- dropped-mass prediction + gap-ratio metrics

def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def _es_value(rec: dict, es_field: str, identity: bool) -> Optional[float]:
    """The method's forced-weight error es for this record (es_mass for the top-mass identity row)."""
    v = rec.get("es_mass") if identity else rec.get(es_field)
    return v if _finite(v) else None


def cert_label(rec: dict, win_tol: float) -> Optional[int]:
    """Win label (a subset other than top-mass wins), recomputed from ES/es_mass exactly as
    dropped_mass_auc.py (authoritative under --win-tol): 1 iff ES <= win_tol*es_mass with es_mass > 0,
    else 0; None if es_mass degenerate."""
    esm, ES = rec.get("es_mass"), rec.get("ES")
    if not (_finite(esm) and _finite(ES)) or esm <= 0:
        return None
    return 1 if ES <= win_tol * esm else 0


def _auc_boot_ci(clusters: List[List[Tuple[float, int]]], n_boot: int, seed: int = 0
                 ) -> Tuple[float, float]:
    """Head-cluster bootstrap 95% CI for AUC(score -> label) (mirrors dropped_mass_auc._edge_ratio_boot_ci):
    instances within a (layer, head) cluster are correlated, so resample whole clusters with
    replacement, pool their (score, label) pairs, recompute the Mann-Whitney AUC, percentile interval.
    Seeded random.Random(seed) -> reproducible."""
    K = len(clusters)
    if K < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    aucs: List[float] = []
    for _ in range(n_boot):
        scores: List[float] = []
        labels: List[int] = []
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


def method_row(records: List[dict], family: str, method: str, reading: str, es_field: str,
               identity: bool, s: int, win_tol: float, n_boot: int) -> Optional[dict]:
    """One selectors.csv row: dropped-mass AUC + CI + headroom fraction and the es_method/ES ratios for
    (family, method, reading, budget s). Degenerate ES <= 0 records are dropped (their headroom
    label / ratio is undefined) and counted by the caller. Returns None if no records qualify."""
    thr = 1.0 / win_tol
    valid: List[Tuple[float, int, float, float, float]] = []          # (dm, label, es, ES, es_mass)
    clusters: Dict[Tuple[int, int], List[Tuple[float, int]]] = defaultdict(list)
    n_present = n_degen = 0
    for r in records:
        if r.get("s") != s:
            continue
        es = _es_value(r, es_field, identity)
        if es is None:
            continue
        n_present += 1
        ES = r.get("ES")
        if not (_finite(ES) and ES > 0):
            n_degen += 1
            continue
        dm = r.get("dropped_mass")
        if not _finite(dm):
            continue
        label = 1 if es >= thr * ES else 0
        valid.append((dm, label, es, ES, r.get("es_mass", float("nan"))))
        clusters[(r["layer"], r["head"])].append((dm, label))
    if not valid:
        return None

    scores = [v[0] for v in valid]
    labels = [v[1] for v in valid]
    a = auc(scores, labels)
    lo, hi = _auc_boot_ci(list(clusters.values()), n_boot)
    ratios_es = sorted(v[2] / v[3] for v in valid)                    # es_method / ES  (ES > 0)
    over_mass = [v[2] / v[4] for v in valid if _finite(v[4]) and v[4] > 0]
    med_over = 1.0 if identity else (st.median(over_mass) if over_mass else float("nan"))
    return {
        "family": family, "method": method, "reading": reading, "s": int(s), "n": len(valid),
        "auc_headroom": round(a, 4) if math.isfinite(a) else float("nan"),
        "auc_lo95": round(lo, 4) if math.isfinite(lo) else float("nan"),
        "auc_hi95": round(hi, 4) if math.isfinite(hi) else float("nan"),
        "frac_headroom": round(sum(labels) / len(labels), 4),
        "med_ratio_ES": round(quantile(ratios_es, 0.50), 4),
        "p90_ratio_ES": round(quantile(ratios_es, 0.90), 4),
        "med_over_mass": round(med_over, 4) if math.isfinite(med_over) else float("nan"),
        "spearman_dm_es_method": round(spearman(scores, [v[2] for v in valid]), 4),
        "identity_topmass": bool(identity),
        "_n_degenerate": n_degen,
    }


def pooled_auc(records: List[dict], es_field: str, identity: bool, win_tol: float) -> float:
    """Pooled-over-budgets AUC(dropped_mass -> es_method >= 1.11*ES) (the AUC-check statistic)."""
    thr = 1.0 / win_tol
    scores: List[float] = []
    labels: List[int] = []
    for r in records:
        es = _es_value(r, es_field, identity)
        ES = r.get("ES")
        dm = r.get("dropped_mass")
        if es is None or not (_finite(ES) and ES > 0) or not _finite(dm):
            continue
        scores.append(dm)
        labels.append(1 if es >= thr * ES else 0)
    return auc(scores, labels)


# --------------------------------------------------------------------------- AUC check

def auc_gate(by_model: Dict[str, List[dict]], win_tol: float) -> dict:
    """Family-level pooled-AUC matrix + the pre-registered pass/fail (see AUC_GATE_TEXT)."""
    es_of = {m: (f, ident) for m, _rd, f, _s, ident in METHODS}
    families = [family_label(mid) for mid in by_model]
    matrix: Dict[str, Dict[str, float]] = {}
    for m in MASS_METHODS + ["streaming"]:
        f, ident = es_of[m]
        matrix[m] = {family_label(mid): pooled_auc(recs, f, ident, win_tol)
                     for mid, recs in by_model.items()}

    def _med(m: str) -> float:
        vals = [v for v in matrix[m].values() if math.isfinite(v)]
        return st.median(vals) if vals else float("nan")

    per_method = {}
    for m in MASS_METHODS:
        n_ge = sum(1 for v in matrix[m].values() if math.isfinite(v) and v >= 0.70)
        per_method[m] = {"n_families_ge_0.70": n_ge, "median_auc": round(_med(m), 4),
                         "passes": n_ge >= 3}
    passing = [m for m in MASS_METHODS if per_method[m]["passes"]]
    methods_ok = len(passing) >= 3

    weakest = min((_med(m) for m in passing), default=float("nan"))
    streaming_auc = _med("streaming")
    margin = (weakest - streaming_auc) if (math.isfinite(weakest) and math.isfinite(streaming_auc)) \
        else float("nan")
    streaming_ok = math.isfinite(margin) and margin >= 0.05
    return {
        "auc_gate_text": AUC_GATE_TEXT,
        "win_tol": win_tol,
        "headroom_threshold": round(1.0 / win_tol, 4),
        "mass_methods": MASS_METHODS,
        "families": families,
        "pooled_auc_matrix": {m: {k: (round(v, 4) if math.isfinite(v) else None)
                                  for k, v in row.items()} for m, row in matrix.items()},
        "per_method": per_method,
        "n_methods_passing": len(passing),
        "claim_i_methods_ok": methods_ok,
        "weakest_passing_median_auc": round(weakest, 4) if math.isfinite(weakest) else None,
        "streaming_median_auc": round(streaming_auc, 4) if math.isfinite(streaming_auc) else None,
        "streaming_margin_below_weakest": round(margin, 4) if math.isfinite(margin) else None,
        "streaming_clause_ok": bool(streaming_ok),
        "auc_gate_pass": bool(methods_ok and streaming_ok),
    }


# --------------------------------------------------------------------------- allocation check

def cell_grid_medians(records: List[dict], field: str) -> "Dict[Tuple[int, int], Dict[int, float]]":
    """{(layer, head): {s: median(field)}} over the finite records of each cell/budget."""
    buckets: Dict[Tuple[int, int], Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        v = r.get(field)
        if _finite(v):
            buckets[(r["layer"], r["head"])][r.get("s")].append(v)
    return {c: {s: st.median(vs) for s, vs in d.items()} for c, d in buckets.items()}


def _complete_cells(*maps: "Dict[Tuple[int, int], Dict[int, float]]") -> "List[Tuple[int, int]]":
    """Cells present at every grid budget in every supplied per-cell map (allocation needs the
    es/retained-mass at all of {4,8,16,32} to move a cell across the grid)."""
    cells = set.intersection(*[set(m) for m in maps]) if maps else set()
    ok = [c for c in cells if all(all(g in m[c] for g in GRID) for m in maps)]
    return sorted(ok)


def _gnext(g: int) -> Optional[int]:
    i = GRID.index(g)
    return GRID[i + 1] if i + 1 < len(GRID) else None


def alloc_uniform(cells, s_u) -> "Dict[Tuple[int, int], int]":
    return {c: s_u for c in cells}


def alloc_adakv(cells, rm, s_u) -> "Dict[Tuple[int, int], int]":
    """Ada-KV (arXiv:2407.11550) discrete waterfilling: start every cell at budget 4, repeatedly
    upgrade the cell with the max marginal retained-mass gain per key (rm(next)-rm(cur))/(next-cur)
    whose key-cost fits the remaining budget, until B = n_cells*s_u is spent. Ties -> earliest cell
    order (deterministic). Only affordable upgrades are considered, so the total lands exactly on B
    (the grid's power-of-two-times-4 steps make a stuck sub-budget impossible for s_u in {8,16})."""
    B = len(cells) * s_u
    lev = {c: 4 for c in cells}
    total = len(cells) * 4
    while total < B:
        remaining = B - total
        best_c = None
        best_gain = None
        for c in cells:                                          # cells is sorted -> earliest tie wins
            nxt = _gnext(lev[c])
            if nxt is None:
                continue
            step = nxt - lev[c]
            if step > remaining:
                continue
            gain = (rm[c][nxt] - rm[c][lev[c]]) / step
            if best_gain is None or gain > best_gain:
                best_gain, best_c = gain, c
        if best_c is None:
            break
        total += _gnext(lev[best_c]) - lev[best_c]
        lev[best_c] = _gnext(lev[best_c])
    if total != B:
        raise ValueError(f"adakv landed total={total}, expected B={B}")
    return lev


def alloc_pyramidkv(cells, s_u) -> "Dict[Tuple[int, int], int]":
    """PyramidKV (arXiv:2406.02069): per-layer budget linearly decaying in depth, uniform within a
    layer. Raw s_l propto (L - l) scaled so the cell-weighted mean is s_u, then quantized to the grid
    by largest remainder: floor each layer to the grid, then bump layers up one grid level in order
    of largest linear remainder, taking only bumps whose key-cost fits the outstanding budget, until
    the cell-weighted total equals B exactly."""
    layers = sorted({l for (l, _h) in cells})
    n_l = Counter(l for (l, _h) in cells)
    L = max(layers) + 1
    total_cells = sum(n_l.values())
    B = total_cells * s_u
    raw = {l: (L - l) for l in layers}                           # linear depth decay (l=0 deepest budget)
    denom = sum(n_l[l] * raw[l] for l in layers)
    c = s_u * total_cells / denom if denom else float(s_u)
    target = {l: raw[l] * c for l in layers}

    def gfloor(x: float) -> int:
        v = GRID[0]
        for g in GRID:
            if g <= x:
                v = g
        return v

    lev = {l: gfloor(target[l]) for l in layers}
    rem = {l: (target[l] - lev[l] if _gnext(lev[l]) is not None else -1.0) for l in layers}
    total = sum(n_l[l] * lev[l] for l in layers)
    while total < B:
        remaining = B - total
        best_l = None
        for l in layers:
            nxt = _gnext(lev[l])
            if nxt is None:
                continue
            if n_l[l] * (nxt - lev[l]) > remaining:
                continue
            if best_l is None or rem[l] > rem[best_l]:
                best_l = l
        if best_l is None:
            break
        nxt = _gnext(lev[best_l])
        total += n_l[best_l] * (nxt - lev[best_l])
        lev[best_l] = nxt
        rem[best_l] = target[best_l] - nxt if _gnext(nxt) is not None else -1.0
    if total != B:
        raise ValueError(f"pyramidkv landed total={total}, expected B={B}")
    return {c: lev[l] for c in cells for (l, _h) in [c]}


def map_ranking(cells, dm8) -> "List[Tuple[int, int]]":
    """Cells ranked by median dropped mass at s=8 descending -- flattest cells (the ones the top-mass
    rule serves worst) first; ties broken by cell order for determinism."""
    return sorted(cells, key=lambda c: (-dm8[c], c))


def alloc_map(cells, dm8, s_u) -> "Dict[Tuple[int, int], int]":
    """Map allocator (the map, Figure 3): rank cells flattest-first (map_ranking), start all at 4,
    then sweep the ranking upgrading 4->8->16->32, advancing the flattest cell with an affordable next
    step each time -- so the flat cells (which retain the most headroom) are upgraded first -- until
    B = n_cells*s_u is spent. Only affordable steps are taken, so the total lands exactly on B (the
    grid's power-of-two-times-4 steps make a stuck sub-budget impossible for s_u in {8,16})."""
    B = len(cells) * s_u
    order = map_ranking(cells, dm8)
    lev = {c: 4 for c in cells}
    total = len(cells) * 4
    while total < B:
        remaining = B - total
        upgraded = False
        for c in order:                                         # flattest first; advance one level
            nxt = _gnext(lev[c])
            if nxt is None or (nxt - lev[c]) > remaining:
                continue
            total += nxt - lev[c]
            lev[c] = nxt
            upgraded = True
            break
        if not upgraded:
            break
    if total != B:
        raise ValueError(f"map landed total={total}, expected B={B}")
    return lev


def alloc_rows(records: List[dict], family: str, s_us: Sequence[int], flat_thr: float) -> List[dict]:
    """The selector_allocation.csv rows for one family: for each s_u, each allocator, each selector, the
    cell-mean es / retained mass at the allocated budget, plus the flat/non-flat-cell aggregates
    (agg_es_flatcells / agg_es_peakedcells)."""
    dm_med = cell_grid_medians(records, "dropped_mass")
    esmass = cell_grid_medians(records, "es_mass")
    esbal = cell_grid_medians(records, "es_bal")
    cells = _complete_cells(dm_med, esmass, esbal)
    rows: List[dict] = []
    if not cells:
        return rows
    rm = {c: {g: 1.0 - dm_med[c][g] for g in GRID} for c in cells}
    dm8 = {c: dm_med[c][8] for c in cells}
    flat = {c for c in cells if dm8[c] > flat_thr}
    es_by_sel = {"es_mass": esmass, "es_bal": esbal}

    for s_u in s_us:
        allocs = {
            "uniform": alloc_uniform(cells, s_u),
            "adakv": alloc_adakv(cells, rm, s_u),
            "pyramidkv": alloc_pyramidkv(cells, s_u),
            "map": alloc_map(cells, dm8, s_u),
        }
        for allocator in ALLOCATORS:
            alloc = allocs[allocator]
            frac_up = sum(1 for c in cells if alloc[c] > 4) / len(cells)
            agg_rm = st.mean(rm[c][alloc[c]] for c in cells)
            for sel_name, sel_field in SELECTORS:
                em = es_by_sel[sel_field]
                es_cells = [em[c][alloc[c]] for c in cells]
                es_flat = [em[c][alloc[c]] for c in cells if c in flat]
                es_peak = [em[c][alloc[c]] for c in cells if c not in flat]
                rows.append({
                    "family": family, "s_uniform": int(s_u), "total_budget": len(cells) * s_u,
                    "allocator": allocator, "selector": sel_name,
                    "agg_es": round(st.mean(es_cells), 6),
                    "agg_retained_mass": round(agg_rm, 6),
                    "frac_cells_upgraded": round(frac_up, 4),
                    "agg_es_flatcells": round(st.mean(es_flat), 6) if es_flat else float("nan"),
                    "agg_es_peakedcells": round(st.mean(es_peak), 6) if es_peak else float("nan"),
                })
    return rows


# --------------------------------------------------------------------------- --check-prose

def _index_prose(patterns: Sequence[str]) -> "Dict[str, Dict[Tuple, Tuple[float, float]]]":
    """{model: {(example,layer,head,row,s): (ES, es_mass)}} over the 3-document prose measurement runs
    (skip content=='diverse'; keep the first prose/None run per model)."""
    idx: Dict[str, Dict[Tuple, Tuple[float, float]]] = {}
    for path in _expand(patterns):
        with open(path) as f:
            blob = json.load(f)
        rep = blob.get("report", {}) or {}
        model = rep.get("model")
        if rep.get("content") == "diverse" or not model or model in idx:
            continue
        d: Dict[Tuple, Tuple[float, float]] = {}
        for r in blob["records"]:
            d[(r["example"], r["layer"], r["head"], r["row"], r["s"])] = (r.get("ES"), r.get("es_mass"))
        idx[model] = d
    return idx


def check_prose(by_model: Dict[str, List[dict]], patterns: Sequence[str]) -> List[dict]:
    """Join each selector-audit run to its 3-document measurement run on (example,layer,head,row,s); report the median
    and p95 relative drift of ES and es_mass. WARN if median |ES_audit/ES_heads - 1| > 1e-3."""
    prose_index = _index_prose(patterns)
    out: List[dict] = []
    for model, recs in by_model.items():
        idx = prose_index.get(model)
        if not idx:
            out.append({"family": family_label(model), "model": model, "matched": 0,
                        "note": "no 3-document run for this model"})
            continue
        d_es: List[float] = []
        d_mass: List[float] = []
        matched = 0
        for r in recs:
            key = (r.get("example"), r.get("layer"), r.get("head"), r.get("row"), r.get("s"))
            ref = idx.get(key)
            if ref is None:
                continue
            matched += 1
            ES1, ESM1 = ref
            if _finite(ES1) and ES1 > 0 and _finite(r.get("ES")):
                d_es.append(abs(r["ES"] / ES1 - 1.0))
            if _finite(ESM1) and ESM1 > 0 and _finite(r.get("es_mass")):
                d_mass.append(abs(r["es_mass"] / ESM1 - 1.0))
        es_med = st.median(d_es) if d_es else float("nan")
        rec = {
            "family": family_label(model), "model": model, "matched": matched,
            "es_med_reldiff": es_med,
            "es_p95_reldiff": quantile(sorted(d_es), 0.95) if d_es else float("nan"),
            "mass_med_reldiff": st.median(d_mass) if d_mass else float("nan"),
            "mass_p95_reldiff": quantile(sorted(d_mass), 0.95) if d_mass else float("nan"),
            "status": "OK" if (math.isfinite(es_med) and es_med <= 1e-3) else "WARN",
        }
        out.append(rec)
    return out


# --------------------------------------------------------------------------- CSV writers

def _write_csv(path: str, cols: List[str], rows: List[dict]) -> None:
    import csv
    with open(path, "w", newline="\n") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(cols)
        for r in rows:
            wr.writerow([r[c] for c in cols])
    print(f"wrote {path}  ({len(rows)} rows)")


SELECTOR_COLS = ["family", "method", "reading", "s", "n", "auc_headroom", "auc_lo95", "auc_hi95",
            "frac_headroom", "med_ratio_ES", "p90_ratio_ES", "med_over_mass",
            "spearman_dm_es_method", "identity_topmass"]
ALLOC_COLS = ["family", "s_uniform", "total_budget", "allocator", "selector", "agg_es",
              "agg_retained_mass", "frac_cells_upgraded", "agg_es_flatcells", "agg_es_peakedcells"]


def build_selector_rows(by_model: Dict[str, List[dict]], win_tol: float, n_boot: int
                   ) -> "Tuple[List[dict], Dict[str, int]]":
    """All selectors.csv rows across families/methods/readings/budgets, plus per-family degenerate counts."""
    rows: List[dict] = []
    degen: Dict[str, int] = defaultdict(int)
    for model, recs in by_model.items():
        fam = family_label(model)
        budgets = sorted({r["s"] for r in recs if _finite(r.get("s"))})
        for method, reading, es_field, s_set, identity in METHODS:
            for s in budgets:
                if s_set is not None and s not in s_set:
                    continue
                row = method_row(recs, fam, method, reading, es_field, identity, s, win_tol, n_boot)
                if row is None:
                    continue
                degen[fam] += row.pop("_n_degenerate")
                rows.append(row)
    return rows, dict(degen)


# --------------------------------------------------------------------------- driver

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[os.path.join(paths.RUNS, "selectors_*/selectors.json")],
                    help="selectors.json paths or globs (one per family)")
    ap.add_argument("--win-tol", type=float, default=0.90,
                    help="headroom iff es_method >= (1/win_tol)*ES (win_tol=0.90 -> 1.11)")
    ap.add_argument("--boot", type=int, default=2000, help="head-cluster bootstrap resamples")
    ap.add_argument("--out-csv", default=os.path.join(paths.RESULTS, "selectors.csv"))
    ap.add_argument("--alloc-csv", default=os.path.join(paths.RESULTS, "selector_allocation.csv"))
    ap.add_argument("--gate-json", default=os.path.join(paths.RESULTS, "selectors_gate.json"))
    ap.add_argument("--flat-thresh", type=float, default=0.25,
                    help="allocation flat cell iff median dropped mass at s=8 > this")
    ap.add_argument("--s-uniform", default="8 16", help="uniform budgets s_u for the allocation grid")
    ap.add_argument("--check-prose", nargs="+", default=None,
                    help="heads.json glob(s) of the 3-document runs for the regression join")
    args = ap.parse_args(argv)

    by_model = load_selector_runs(args.runs)
    if not by_model:
        raise SystemExit("no selectors.json matched --runs")
    s_us = [int(x) for x in args.s_uniform.split()]

    # ---- dropped-mass prediction + gap ratios: the per-method headroom table ----
    rows, degen = build_selector_rows(by_model, args.win_tol, args.boot)
    out_rows = [{**r, "identity_topmass": str(r["identity_topmass"])} for r in rows]
    _write_csv(args.out_csv, SELECTOR_COLS, out_rows)

    # ---- AUC check verdict ----
    gate = auc_gate(by_model, args.win_tol)
    with open(args.gate_json, "w") as f:
        json.dump(gate, f, indent=2)
    print(f"wrote {args.gate_json}")

    # ---- allocation check ----
    alloc: List[dict] = []
    for model, recs in by_model.items():
        alloc.extend(alloc_rows(recs, family_label(model), s_us, args.flat_thresh))
    _write_csv(args.alloc_csv, ALLOC_COLS, alloc)

    # ---- console findings ----
    print(f"\nselector audit over {len(by_model)} families: " + ", ".join(family_label(m) for m in by_model))
    if any(degen.values()):
        print("degenerate ES==0 records dropped: " +
              ", ".join(f"{k}={v}" for k, v in sorted(degen.items()) if v))
    print(f"\n{'family':13} {'method':13} {'rd':>3} {'s':>3} {'n':>6} {'AUC':>6} "
          f"{'[lo,hi]':>15} {'hd%':>6} {'medES':>7} {'p90ES':>7} {'ovMass':>7}")
    for r in rows:
        ci = (f"[{r['auc_lo95']:.2f},{r['auc_hi95']:.2f}]"
              if math.isfinite(r["auc_lo95"]) else "[--,--]")
        print(f"{r['family']:13} {r['method']:13} {r['reading']:>3} {r['s']:>3} {r['n']:>6} "
              f"{r['auc_headroom'] if math.isfinite(r['auc_headroom']) else float('nan'):>6.3f} "
              f"{ci:>15} {r['frac_headroom']*100:>5.1f}% {r['med_ratio_ES']:>7.3f} "
              f"{r['p90_ratio_ES']:>7.3f} {r['med_over_mass']:>7.3f}")

    print(f"\nAUC check: {'PASS' if gate['auc_gate_pass'] else 'FAIL'}  "
          f"({gate['n_methods_passing']}/4 mass methods pass on >=3/4 families; "
          f"streaming median AUC {gate['streaming_median_auc']} vs weakest passing "
          f"{gate['weakest_passing_median_auc']}, margin {gate['streaming_margin_below_weakest']} "
          f"{'>=' if gate['streaming_clause_ok'] else '<'} 0.05)")
    for m in MASS_METHODS:
        pm = gate["per_method"][m]
        print(f"  {m:9} pooled AUC by family: " +
              " ".join(f"{k}={v}" for k, v in gate["pooled_auc_matrix"][m].items()) +
              f"   -> {'PASS' if pm['passes'] else 'fail'} ({pm['n_families_ge_0.70']}/"
              f"{len(gate['families'])} >= 0.70)")

    # ---- allocation check: does balancing@uniform beat top-mass under every allocator (flat cells)? ----
    print("\nallocation check -- flat-cell aggregate es (lower is better); "
          "does balancing@uniform beat top-mass under every allocator?")
    for model in by_model:
        fam = family_label(model)
        frows = [r for r in alloc if r["family"] == fam]
        for s_u in s_us:
            bal_uni = next((r["agg_es_flatcells"] for r in frows
                            if r["s_uniform"] == s_u and r["allocator"] == "uniform"
                            and r["selector"] == "balancing"), float("nan"))
            beats = []
            for allocator in ALLOCATORS:
                tm = next((r["agg_es_flatcells"] for r in frows if r["s_uniform"] == s_u
                           and r["allocator"] == allocator and r["selector"] == "topmass"),
                          float("nan"))
                beats.append((allocator, math.isfinite(bal_uni) and math.isfinite(tm)
                              and bal_uni < tm, tm))
            ok = all(b for _a, b, _t in beats)
            print(f"  {fam:13} s_u={s_u:>2} bal@uniform={bal_uni:.4f}  "
                  + " ".join(f"{a}:{'<' if b else '>='}{t:.4f}" for a, b, t in beats)
                  + f"   -> {'holds' if ok else 'NO'}")

    # ---- --check-prose regression join ----
    if args.check_prose:
        print("\n--check-prose (relative ES / es_mass drift vs the 3-document measurement runs; "
              "median <= 1e-3 -> OK):")
        for r in check_prose(by_model, args.check_prose):
            if r.get("matched", 0) == 0:
                print(f"  {r['family']:13} {r.get('note', 'no match')}")
                continue
            print(f"  {r['status']:4} {r['family']:13} matched={r['matched']:>7}  "
                  f"ES med={r['es_med_reldiff']:.2e} p95={r['es_p95_reldiff']:.2e}  "
                  f"mass med={r['mass_med_reldiff']:.2e} p95={r['mass_p95_reldiff']:.2e}")

    print("\nfigure: python code/fig_selectors.py --runs '%s' --out-dir out" % args.runs[0])


if __name__ == "__main__":
    raise SystemExit(main())
