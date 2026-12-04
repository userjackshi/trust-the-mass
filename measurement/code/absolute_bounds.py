"""Absolute-vs-ratio separation (App. B.6, "Absolute forms"): absolute bounds score a set's own error, not
the optimality gap. SPEC OF RECORD (pre-registered: the populations,
the two absolute forms, the win label, the two small-mass handles, and the column contract below
are FINAL and reported as-is -- never tuned post hoc). No new captures, no model loads: it reads
the finished ``runs/heads_<tag>/heads.json`` measurement runs (the cross-model grid + the
large-model runs) and re-reduces their per-instance scalars.

THE OBJECT. The
prior-art ABSOLUTE bounds score a *given* set's error; they say nothing about the OPTIMALITY
GAP. This analysis measures exactly that separation. Per instance, on the recorded top-mass set M_s:

  * abs_diam = 2 * D * bar_m_s            the diameter/radius form of the head--tail diameter
                                          bound (tvtopk; Lemma 2.1): es(M_s) <= 2 D bar_m_s.
  * abs_var  = sqrt(bar_m_s/(1-bar_m_s)) * sigma   tvtopk's top-mass variance refinement
                                          es(M_s) <= sqrt(bar_m/(1-bar_m)) sigma. sigma is the
                                          mass-weighted dispersion sqrt(sum_j p_j ||v_j-mu||^2)
                                          (recorded field ``sigma``). Branch bar_m_s >= 1 -> +inf
                                          (counted n_var_inf; none on the real grid). This is the
                                          TOP-MASS variant, NOT the any-set variant.

Both rank the mass set's OWN error es_mass well (Spearman up to 0.98) but rank the gap
kappahat = es_mass/ES only at Spearman 0.21 to 0.70 (§2 "Dropped mass"), and as classifiers of the
win label they sit below the bare dropped mass bar_m_s (AUC). The gap is a separate measurement.

Measured quantities per (family, s) and per family pooled-over-budgets (``kind`` distinguishes):
  * Spearman rho of abs_diam and of abs_var vs each of {es_mass, ES, kappahat}, plus rho(bar_m,
    kappahat) -- rank logic of dropped_mass_auc.spearman (imported), ties handled identically, +inf KEPT
    (ranked at top, never dropped; only NaN pairs dropped -- ``_rank_corr``).
  * AUC of abs_diam, abs_var, and bar_m_s vs the win label -- dropped_mass_auc.auc (imported).
  * Every rho/AUC with a 95% cluster-bootstrap CI ((layer,head) cells within a family; pooled-over-
    budgets keeps (layer,head); B=1000; seed=(BASE_SEED<<16)^crc32(scope_key); no wall-clock). The
    ten metrics of a scope SHARE one resample stream (common random numbers; each axis ranked once
    per replicate then reused) -- each replicate's statistic is still exactly dropped_mass_auc's on the
    resampled pool, only the draws are shared (a valid, deterministic cluster bootstrap).

WIN LABEL (the consistency gate's calibration): recomputed EXACTLY as dropped_mass_auc.summarize_model --
  win = 1 iff es_mass > 0 and ES <= WIN_TOL * es_mass   (WIN_TOL = 0.90).
This is the dropped_mass_auc convention, NOT the recorded ``nonmass_wins`` field (which diverges on 2
Qwen2.5-1.5B rows at the win_tol boundary and would fail the gate). CONSISTENCY GATE: at each
(family, s=8) the AUC(bar_m -> win) here reproduces ``out/dropped_mass_auc_s8.csv`` (dropped_mass_auc.py)
auc_droppedmass_headroom to <= 1e-3 (asserted in tests/test_absolute_bounds.py against that
CSV -- if it ever disagrees, the filter here differs from dropped_mass_auc and is fixed here, never the
assertion, never the CSV).

SMALL-MASS MECHANISM (Example A.2, ex:smallmass, on measured heads; handles REGISTERED up front, no post-hoc
tuning): the rows where the absolute bound certifies a negligible error while the gap blows up.
  * kind=smallmass    (primary handle):   bar_m_s <= 0.1  AND  kappahat >= 2.
  * kind=smallmass_q  (secondary handle): bar_m_s below the family median AND kappahat in the
                                          family top decile (both thresholds per (family, s)).
Per (family, s) per handle: n_rows and medians of {bar_m, kappahat, abs_diam, es_mass, and the
per-row ratio abs_diam/es_mass}. A family with 0 qualifying rows reports n_rows=0 (kept, not
dropped; medians NaN). One extra family="POOLED" row per budget aggregates the PRIMARY handle over
all families (its thresholds are family-independent) -- the one scope that pools every
family; in the most concentrated families the dropped mass underflows bf16 to 0 (the documented capture
divergence: population medians robust, per-row m_bar=0 makes abs_diam=0 on those rows), so the
pooled median is the one to report (the secondary handle is per-family only -- its deciles are).

ANCHOR: rho_phi_es_recorded (kind=meta) is READ per family from ``out/dropped_mass_auc.csv``
column spearman_phi_ES (joined by short model name) -- that CSV (dropped_mass_auc.py) is the
source of record; the recorded per-row phi_tail is instance-noisy (bf16 capture join fragility)
and is NEVER recomputed here.

PROVENANCE (explicit paths -- NEVER glob runs/heads_*: runs/heads_diverse reports the same model
key 'Qwen/Qwen2.5-1.5B' as the prose run, so its records would be merged into that family). The
grid is enumeration_bracket's 8 explicit pairs verbatim + the two large-model runs (flagged is_large). Budgets
{4,8,16,32}. Determinism: BASE_SEED=20260710; content-addressed bootstrap seeds, no wall-clock.
Float format %.6g.

COLUMN CONTRACT (single CSV ``out/absolute_bounds.csv``, csv.writer, explicit header, LONG/tidy):
  family,is_large,kind,s,n,metric,value,lo95,hi95
one row per measured scalar. ``kind`` in {corr, corr_pooled, smallmass, smallmass_q, meta}.
``s`` is the budget (corr/smallmass/smallmass_q) or empty (corr_pooled/meta). ``n`` is the count
of the population this row summarises: instances at the scope (corr/corr_pooled), qualifying rows
(smallmass/smallmass_q), pooled instances (meta). ``value`` is the point estimate; ``lo95``/``hi95``
are the 95% CI (filled only for corr/corr_pooled rho/AUC rows, empty otherwise).

Usage:
    python code/absolute_bounds.py                       # writes out/absolute_bounds.csv
    python code/absolute_bounds.py --out out/absolute_bounds.csv --nboot 1000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import zlib
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import paths
import provenance
from jsonio import load_json  # transparent .gz (the 20-document captures are stored as heads.json.gz)
# Rank logic of record: import so ties are handled IDENTICALLY to the dropped-mass tables (§2, Table 1) and the
# consistency gate is exact. dropped_mass_auc is stdlib-pure (no numpy). _avg_ranks ranks +inf natively;
# _rank_corr below reuses it and equals dropped_mass_auc.spearman on finite data (test register).
from dropped_mass_auc import auc as _xm_auc, _avg_ranks

# --------------------------------------------------------------------------- registered constants
BASE_SEED = 20260710                                   # fixed base (shared across the suite)
SEED_NAMESPACE = "b10"                                 # fixed seed namespace of the published intervals; changing it changes every interval
WIN_TOL = 0.90                                          # dropped_mass_auc default: win iff ES <= 0.9*es_mass
BUDGETS = (4, 8, 16, 32)                                # deployment budgets of record
N_BOOT = 1000                                           # cluster-bootstrap replicates (dropped_mass_auc default)
CI_LO, CI_HI = 0.025, 0.975
SMALL_MBAR = 0.1                                        # primary handle: bar_m_s <= this
SMALL_KAPPA = 2.0                                       # primary handle: kappahat >= this
Q_TOPDECILE = 0.90                                      # secondary handle: kappahat >= P90(kappahat)

# The cross-model grid of record (enumeration_bracket's 8 pairs, the four headline families read from the
# 20-document captures heads20_*) + the two large-model cross-scale runs (Qwen2.5-7B @16k and
# Qwen3-14B), model -> (run JSON relative to paths.RUNS, is_large). Explicit paths only -- the module
# docstring hazard note (never glob; heads_diverse reports Qwen/Qwen2.5-1.5B, a colliding model key).
PROVENANCE: Tuple[Tuple[str, str, bool], ...] = (
    ("Qwen/Qwen2.5-1.5B",       "heads20_Qwen_Qwen2.5-1.5B/heads.json",       False),
    ("meta-llama/Llama-3.2-1B", "heads20_meta-llama_Llama-3.2-1B/heads.json", False),
    ("allenai/OLMo-2-0425-1B",  "heads20_allenai_OLMo-2-0425-1B/heads.json",  False),
    ("Qwen/Qwen3-1.7B",         "heads20_Qwen_Qwen3-1.7B/heads.json",         False),
    ("Qwen/Qwen3-0.6B",         "heads_Qwen_Qwen3-0.6B/heads.json",             False),
    ("Qwen/Qwen3-4B",           "heads_Qwen_Qwen3-4B/heads.json",               False),
    ("google/gemma-2-2b",       "heads_google_gemma-2-2b/heads.json",           False),
    ("google/gemma-3-1b-pt",    "heads_google_gemma-3-1b-pt/heads.json",        False),
    ("Qwen/Qwen2.5-7B",         "heads_Qwen_Qwen2.5-7B/heads.json",             True),   # large-model run (16k)
    ("Qwen/Qwen3-14B",          "heads20_Qwen_Qwen3-14B/heads.json",                   True),   # large-model run (14B/20-doc)
)

# Spearman metric specs: (metric name, x-field, y-field). abs_diam/abs_var rank es_mass (own error)
# yet not kappahat (the gap); rho(bar_m, kappahat) is the mass reference.
SPEARMAN_SPECS: Tuple[Tuple[str, str, str], ...] = (
    ("rho_absdiam_esmass",  "abs_diam", "es_mass"),
    ("rho_absdiam_ES",      "abs_diam", "ES"),
    ("rho_absdiam_kappahat", "abs_diam", "kappahat"),
    ("rho_absvar_esmass",   "abs_var",  "es_mass"),
    ("rho_absvar_ES",       "abs_var",  "ES"),
    ("rho_absvar_kappahat", "abs_var",  "kappahat"),
    ("rho_mbar_kappahat",   "mbar",     "kappahat"),
)
# AUC metric specs vs the win label: (metric name, score-field). bar_m on top (the bare
# dropped-mass predictor); the two absolute forms sit below it.
AUC_SPECS: Tuple[Tuple[str, str], ...] = (
    ("auc_mbar_win",    "mbar"),
    ("auc_absdiam_win", "abs_diam"),
    ("auc_absvar_win",  "abs_var"),
)
# small-mass median summaries (metric name, field or ratio sentinel)
SMALL_METRICS: Tuple[str, ...] = (
    "med_mbar", "med_kappahat", "med_absdiam", "med_esmass", "med_ratio_absdiam_esmass",
)

CSV_COLS = ["family", "is_large", "kind", "s", "n", "metric", "value", "lo95", "hi95"]


# --------------------------------------------------------------------------- seed / numeric helpers
def _seed(scope_key: str) -> int:
    """Content-addressed per-stream seed: crc32(scope_key) mixed into BASE_SEED<<16."""
    return (BASE_SEED << 16) ^ zlib.crc32(scope_key.encode())


def _short(model: str) -> str:
    return model.split("/")[-1]


def _isnan(x: float) -> bool:
    return isinstance(x, float) and math.isnan(x)


def _kappahat(es_mass: float, ES: float) -> float:
    """Measured top-mass gap es_mass/ES_pool with the degenerate convention of enumeration_bracket._kappahat:
    ES>0 -> es_mass/ES; ES=0 & es_mass=0 -> 1.0 (top-mass optimal); ES=0 & es_mass>0 -> +inf."""
    if ES > 0.0:
        return es_mass / ES
    return 1.0 if es_mass <= 0.0 else float("inf")


def _abs_var(mbar: float, sigma: float) -> float:
    """tvtopk variance refinement sqrt(bar_m/(1-bar_m)) * sigma; bar_m>=1 -> +inf (n_var_inf)."""
    if mbar >= 1.0:
        return float("inf")
    return math.sqrt(mbar / (1.0 - mbar)) * sigma


def _rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation with dropped_mass_auc's tie-handling (_avg_ranks, average ranks), but
    with +/-inf KEPT (ranked, never dropped) -- only NaN pairs are dropped. On all-finite input
    this is IDENTICAL to dropped_mass_auc.spearman (asserted in the test register); +inf (a kappahat or
    abs_var degeneracy) then sits at the top rank, which is what a rank statistic wants."""
    pairs = [(x, y) for x, y in zip(xs, ys) if not (_isnan(x) or _isnan(y))]
    if len(pairs) < 3:
        return float("nan")
    ra = _avg_ranks([p[0] for p in pairs])
    rb = _avg_ranks([p[1] for p in pairs])
    n = len(pairs)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((a - ma) * (b - mb) for a, b in zip(ra, rb))
    va = math.sqrt(sum((a - ma) ** 2 for a in ra))
    vb = math.sqrt(sum((b - mb) ** 2 for b in rb))
    return cov / (va * vb) if va > 0 and vb > 0 else float("nan")


def _quantile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile over the finite values."""
    ys = sorted(float(x) for x in xs if x is not None and math.isfinite(x))
    if not ys:
        return float("nan")
    pos = q * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def _median(xs: Sequence[float]) -> float:
    return _quantile(xs, 0.5)


# --------------------------------------------------------------------------- cluster bootstrap
def _cluster_boot_ci(clusters: List[List], stat_fn: Callable[[List], float], scope_key: str,
                     nboot: int) -> Tuple[float, float]:
    """95% CI by cluster bootstrap: resample the (layer,head) cells with replacement, pool their
    members, recompute stat_fn; drop non-finite (degenerate/one-class) draws. Stdlib random.Random
    resampling. Percentile interval via _quantile."""
    ncl = len(clusters)
    if ncl < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(_seed(scope_key))
    stats: List[float] = []
    for _ in range(nboot):
        pool: List = []
        for _ in range(ncl):
            pool.extend(clusters[rng.randrange(ncl)])
        v = stat_fn(pool)
        if isinstance(v, float) and math.isfinite(v):
            stats.append(v)
    if not stats:
        return (float("nan"), float("nan"))
    return (_quantile(stats, CI_LO), _quantile(stats, CI_HI))


def _spearman_stat(pool: List[Tuple[float, float]]) -> float:
    return _rank_corr([p[0] for p in pool], [p[1] for p in pool])


def _auc_stat(pool: List[Tuple[float, float]]) -> float:
    return _xm_auc([p[0] for p in pool], [p[1] for p in pool])


# The six axes ranked once per replicate and shared across all ten metrics of a scope.
_RANK_AXES = ("abs_diam", "abs_var", "mbar", "es_mass", "ES", "kappahat")


def _tie_groups(vals: Sequence[float]) -> List[List[int]]:
    """Item-index groups of equal value in ascending-value order (dropped_mass_auc tie convention: stable
    sort by value, consecutive equals form a mid-rank group). Computed once per axis per scope."""
    n = len(vals)
    order = sorted(range(n), key=vals.__getitem__)
    groups: List[List[int]] = []
    i = 0
    while i < n:
        j = i
        vi = vals[order[i]]
        while j + 1 < n and vals[order[j + 1]] == vi:
            j += 1
        groups.append(order[i:j + 1])
        i = j + 1
    return groups


def _scope_boot_cis(cells: List[List[dict]], scope_key: str, nboot: int) -> Dict[str, Tuple[float, float]]:
    """All ten metric CIs for one scope via a RANK-SHARED cluster bootstrap. Each replicate resamples
    the (layer,head) cells once (common random numbers across metrics) and ranks each of the six axes
    ONCE via analytic pooled-multiset mid-ranks -- no pool materialisation, no per-metric re-sort --
    then combines every rho/AUC from those shared ranks. Each replicate's statistic is numerically
    identical to dropped_mass_auc.spearman / dropped_mass_auc.auc on the explicit pooled sample (proven in the
    test register); the shared resample stream is a common-random-number choice, deterministic via
    _seed(scope_key). Requires all six axes finite (the caller falls back to the exact per-metric
    path otherwise -- e.g. an abs_var/kappahat +inf, absent on the real grid). Returns {metric:(lo,hi)}."""
    ncl = len(cells)
    item_cluster: List[int] = []
    axvals: Dict[str, List[float]] = {a: [] for a in _RANK_AXES}
    wins: List[int] = []
    for c, cell in enumerate(cells):
        for r in cell:
            item_cluster.append(c)
            wins.append(r["win"])
            for a in _RANK_AXES:
                axvals[a].append(r[a])
    n = len(item_cluster)
    out: Dict[str, Tuple[float, float]] = {}
    if ncl < 2 or n < 3:
        for m, *_ in SPEARMAN_SPECS:
            out[m] = (float("nan"), float("nan"))
        for m, *_ in AUC_SPECS:
            out[m] = (float("nan"), float("nan"))
        return out
    groups = {a: _tie_groups(axvals[a]) for a in _RANK_AXES}
    pos_idx = [i for i, w in enumerate(wins) if w == 1]
    rng = random.Random(_seed(scope_key))
    rc = rng.randrange
    stats: Dict[str, List[float]] = {m: [] for m, *_ in SPEARMAN_SPECS}
    for m, *_ in AUC_SPECS:
        stats[m] = []
    rng_axes = _RANK_AXES
    for _ in range(nboot):
        mult = [0] * ncl
        for _ in range(ncl):
            mult[rc(ncl)] += 1
        mi = [mult[c] for c in item_cluster]
        M = sum(mi)
        if M <= 0:
            continue
        R: Dict[str, List[float]] = {}
        S1: Dict[str, float] = {}
        S2: Dict[str, float] = {}
        for a in rng_axes:
            r = [0.0] * n
            L = 0
            s1 = 0.0
            s2 = 0.0
            for grp in groups[a]:
                if len(grp) == 1:                       # the common (near-continuous) case
                    i = grp[0]
                    w = mi[i]
                    avg = L + (w + 1) * 0.5
                    r[i] = avg
                    s1 += avg * w
                    s2 += avg * avg * w
                    L += w
                else:
                    T = 0
                    for i in grp:
                        T += mi[i]
                    avg = L + (T + 1) * 0.5
                    for i in grp:
                        r[i] = avg
                    s1 += avg * T
                    s2 += avg * avg * T
                    L += T
            R[a] = r
            S1[a] = s1
            S2[a] = s2
        for m, xk, yk in SPEARMAN_SPECS:
            rx, ry = R[xk], R[yk]
            sxy = sum(w * a * b for w, a, b in zip(mi, rx, ry))
            cov = sxy - S1[xk] * S1[yk] / M
            vx = S2[xk] - S1[xk] * S1[xk] / M
            vy = S2[yk] - S1[yk] * S1[yk] / M
            if vx > 0.0 and vy > 0.0:
                stats[m].append(cov / math.sqrt(vx * vy))
        for m, xk in AUC_SPECS:
            npos = sum(mi[i] for i in pos_idx)
            nneg = M - npos
            if npos == 0 or nneg == 0:
                continue
            rx = R[xk]
            sp = sum(mi[i] * rx[i] for i in pos_idx)
            stats[m].append((sp - npos * (npos + 1) / 2.0) / (npos * nneg))
    for m, v in stats.items():
        out[m] = (_quantile(v, CI_LO), _quantile(v, CI_HI)) if v else (float("nan"), float("nan"))
    return out


def _all_finite(insts: List[dict]) -> bool:
    return all(math.isfinite(r[a]) for r in insts for a in _RANK_AXES)


# --------------------------------------------------------------------------- instance loading
def load_records(path: str, expected_model: str) -> List[dict]:
    """Per-instance absolute-bound scalars at every budget in BUDGETS from one heads.json (recorded
    scalars only -- no model load, no recompute of es/ES/sigma/D). Provenance is asserted: the
    file's report.model must equal the expected model key (else the merge would silently mis-join
    a run whose model key collides, e.g. heads_diverse, which reports Qwen/Qwen2.5-1.5B)."""
    blob = load_json(path)
    rep = blob.get("report", {}) or {}
    if rep.get("model") != expected_model:
        raise SystemExit(f"provenance mismatch: {path} reports model {rep.get('model')!r}, "
                         f"expected {expected_model!r}")
    out: List[dict] = []
    for r in blob.get("records", []):
        s = r.get("s")
        if s not in BUDGETS:
            continue
        D = float(r["D"])
        mbar = float(r["dropped_mass"])
        sigma = float(r["sigma"])
        es_mass = float(r["es_mass"])
        ES = float(r["ES"])
        es_exact = float(r.get("es_exact", 1.0))
        av = _abs_var(mbar, sigma)
        kh = _kappahat(es_mass, ES)
        out.append({
            "s": int(s), "layer": int(r["layer"]), "head": int(r["head"]),
            "D": D, "mbar": mbar, "sigma": sigma, "es_mass": es_mass, "ES": ES,
            "abs_diam": 2.0 * D * mbar, "abs_var": av, "kappahat": kh,
            "win": 1 if (es_mass > 0.0 and ES <= WIN_TOL * es_mass) else 0,
            "es_exact_ne1": 1 if es_exact != 1.0 else 0,
            "kappa_inf": 1 if (math.isinf(kh)) else 0,
            "var_inf": 1 if (math.isinf(av)) else 0,
        })
    return out


def _clusters(insts: List[dict]) -> List[List[dict]]:
    """(layer,head) clusters, in first-seen (deterministic) order."""
    cl: Dict[Tuple[int, int], List[dict]] = {}
    for r in insts:
        cl.setdefault((r["layer"], r["head"]), []).append(r)
    return list(cl.values())


# --------------------------------------------------------------------------- row assembly
def _row(family: str, is_large: bool, kind: str, s, n, metric: str,
         value, lo=None, hi=None) -> dict:
    return {"family": family, "is_large": int(is_large), "kind": kind, "s": s, "n": n,
            "metric": metric, "value": value, "lo95": lo, "hi95": hi}


def corr_rows(family: str, is_large: bool, kind: str, s, insts: List[dict], nboot: int) -> List[dict]:
    """The 10 rho/AUC rows (point + 95% cluster-bootstrap CI) for one scope (a (family,s) or a
    per-family pooled-over-budgets scope). ``kind`` in {corr, corr_pooled}; s is the budget or ''.

    Point estimates use dropped_mass_auc's exact rho/AUC (imported). CIs use the rank-shared bootstrap
    (_scope_boot_cis, one seed per scope) when every axis is finite -- the real grid always is;
    otherwise the exact per-metric path (_cluster_boot_ci) is used, so results are correct for any
    input."""
    rows: List[dict] = []
    n = len(insts)
    cells = _clusters(insts)
    stag = "pooled" if s in (None, "") else f"s{s}"
    fast = _all_finite(insts)
    cis = _scope_boot_cis(cells, f"{SEED_NAMESPACE}|{kind}|{family}|{stag}", nboot) if fast else None
    for metric, xk, yk in SPEARMAN_SPECS:
        pt = _rank_corr([r[xk] for r in insts], [r[yk] for r in insts])
        if fast:
            lo, hi = cis[metric]
        else:
            cl = [[(r[xk], r[yk]) for r in cell] for cell in cells]
            lo, hi = _cluster_boot_ci(cl, _spearman_stat, f"{SEED_NAMESPACE}|{kind}|{family}|{stag}|{metric}", nboot)
        rows.append(_row(family, is_large, kind, s, n, metric, pt, lo, hi))
    for metric, xk in AUC_SPECS:
        pt = _xm_auc([r[xk] for r in insts], [r["win"] for r in insts])
        if fast:
            lo, hi = cis[metric]
        else:
            cl = [[(r[xk], r["win"]) for r in cell] for cell in cells]
            lo, hi = _cluster_boot_ci(cl, _auc_stat, f"{SEED_NAMESPACE}|{kind}|{family}|{stag}|{metric}", nboot)
        rows.append(_row(family, is_large, kind, s, n, metric, pt, lo, hi))
    return rows


def _small_summary(family: str, is_large: bool, kind: str, s: int, qual: List[dict]) -> List[dict]:
    """The 5 median-summary rows for one small-mass handle at (family,s). n = #qualifying rows;
    a handle with 0 rows still emits the rows (medians NaN) so the family is kept, not dropped."""
    n = len(qual)
    ratio = [r["abs_diam"] / r["es_mass"] for r in qual if r["es_mass"] > 0.0]
    vals = {
        "med_mbar": _median([r["mbar"] for r in qual]),
        "med_kappahat": _median([r["kappahat"] for r in qual]),
        "med_absdiam": _median([r["abs_diam"] for r in qual]),
        "med_esmass": _median([r["es_mass"] for r in qual]),
        "med_ratio_absdiam_esmass": _median(ratio),
    }
    return [_row(family, is_large, kind, s, n, m, vals[m]) for m in SMALL_METRICS]


def _primary_qual(insts: List[dict]) -> List[dict]:
    """The registered PRIMARY small-mass handle: bar_m <= 0.1 AND kappahat >= 2 (family-independent
    thresholds; +inf kappahat is a maximal gap and qualifies)."""
    return [r for r in insts if r["mbar"] <= SMALL_MBAR and r["kappahat"] >= SMALL_KAPPA]


def smallmass_rows(family: str, is_large: bool, s: int, insts: List[dict]) -> List[dict]:
    """Both registered small-mass handles at (family,s): the deterministic separation realised on
    measured heads (tiny dropped mass AND large gap)."""
    prim = _primary_qual(insts)
    # secondary: bar_m below the family median AND kappahat in the family top decile (per (family,s))
    med_mbar = _median([r["mbar"] for r in insts])
    kap_p90 = _quantile([r["kappahat"] for r in insts], Q_TOPDECILE)
    sec = [r for r in insts if r["mbar"] < med_mbar and r["kappahat"] >= kap_p90]
    return (_small_summary(family, is_large, "smallmass", s, prim)
            + _small_summary(family, is_large, "smallmass_q", s, sec))


def meta_rows(family: str, is_large: bool, pooled: List[dict], recorded_rho: Dict[str, float]) -> List[dict]:
    """Per-family provenance / anchor rows (no CI): the rho(phi,ES) anchor read from dropped_mass_auc.csv
    + the pooled degeneracy counts (all 0 on the real grid; the branches exist for the class)."""
    rho = recorded_rho.get(family)
    return [
        _row(family, is_large, "meta", "", len(pooled), "rho_phi_es_recorded",
             rho if rho is not None else float("nan")),
        _row(family, is_large, "meta", "", len(pooled), "n_instances", len(pooled)),
        _row(family, is_large, "meta", "", len(pooled), "n_es_exact_ne1",
             sum(r["es_exact_ne1"] for r in pooled)),
        _row(family, is_large, "meta", "", len(pooled), "n_kappa_inf",
             sum(r["kappa_inf"] for r in pooled)),
        _row(family, is_large, "meta", "", len(pooled), "n_var_inf",
             sum(r["var_inf"] for r in pooled)),
    ]


def _load_recorded_rho(path: str) -> Dict[str, float]:
    """{short_model: spearman_phi_ES} from out/dropped_mass_auc.csv -- the anchor of record (never
    recomputed from the instance-noisy per-row phi_tail)."""
    out: Dict[str, float] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                out[_short(row["model"])] = float(row["spearman_phi_ES"])
            except (KeyError, TypeError, ValueError):
                continue
    return out


# --------------------------------------------------------------------------- driver
def build(runs: Sequence[Tuple[str, str, bool]], recorded_rho: Dict[str, float],
          nboot: int) -> Tuple[List[dict], Dict]:
    """Load every run (streamed file-by-file), assemble corr / corr_pooled / smallmass /
    smallmass_q / meta rows. Returns (rows, meta)."""
    rows: List[dict] = []
    meta_models: List[dict] = []
    pooled_small: Dict[int, List[dict]] = {s: [] for s in BUDGETS}   # primary handle, over families
    for model, rel, is_large in runs:
        pth = rel if os.path.isabs(rel) else os.path.join(paths.RUNS, rel)
        insts = load_records(pth, model)
        for r in insts:
            r["model"] = model
        family = _short(model)
        by_s = {s: [r for r in insts if r["s"] == s] for s in BUDGETS}
        for s in BUDGETS:
            si = by_s[s]
            if si:
                rows.extend(corr_rows(family, is_large, "corr", s, si, nboot))
                rows.extend(smallmass_rows(family, is_large, s, si))
                pooled_small[s].extend(_primary_qual(si))
        rows.extend(corr_rows(family, is_large, "corr_pooled", "", insts, nboot))
        rows.extend(meta_rows(family, is_large, insts, recorded_rho))
        meta_models.append({"family": family, "is_large": is_large, "path": pth,
                            "n": len(insts), "by_s": {s: len(by_s[s]) for s in BUDGETS}})
    # POOLED primary-handle small-mass row per budget (the clean single-citation scope)
    for s in BUDGETS:
        if pooled_small[s]:
            rows.extend(_small_summary("POOLED", False, "smallmass", s, pooled_small[s]))
    return rows, {"models": meta_models, "nboot": nboot}


def _fmt(x) -> str:
    """enumeration_bracket CSV float format: %.6g, explicit inf/nan, passthrough for str/int/bool, ''=None."""
    if isinstance(x, bool):
        return str(int(x))
    if isinstance(x, int):
        return str(x)
    if isinstance(x, str):
        return x
    if x is None:
        return ""
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        if not math.isfinite(x):
            return "inf" if x > 0 else "-inf"
        return "%.6g" % x
    return str(x)


def write_csv(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_COLS)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in CSV_COLS])


def report(rows: List[dict], meta: Dict, recorded_s8: Optional[Dict[str, float]]) -> None:
    """Printed acceptance report: provenance, the rho collapse at s=8, the AUC
    ordering, the small-mass separation, and the consistency-gate deltas vs dropped_mass_auc_s8.csv."""
    print("=== absolute-vs-ratio separation -- acceptance report ===")
    print("-- provenance (explicit paths; heads_diverse deliberately excluded) --")
    for m in meta["models"]:
        large = " [the large-model run]" if m["is_large"] else ""
        print(f"  {m['family']:16s}{large:5s} n={m['n']:<7} by_s={m['by_s']}  {m['path']}")
    print(f"  cluster bootstrap: nboot={meta['nboot']}, seed=(BASE_SEED<<16)^crc32(scope_key), "
          f"BASE_SEED={BASE_SEED}; win_tol={WIN_TOL}")

    def at(family, s, metric):
        for r in rows:
            if r["family"] == family and r["kind"] == "corr" and r["s"] == s and r["metric"] == metric:
                return r
        return None

    fams = [m["family"] for m in meta["models"]]
    print("-- s=8: the rho collapse (abs form ranks its own error es_mass, not the gap kappahat) --")
    hdr = (f"  {'family':16s} {'rho(diam,esm)':>13} {'rho(diam,kap)':>13} {'rho(var,esm)':>12} "
           f"{'rho(var,kap)':>12} {'rho(mbar,kap)':>13}")
    print(hdr)
    for fam in fams:
        r1, r2 = at(fam, 8, "rho_absdiam_esmass"), at(fam, 8, "rho_absdiam_kappahat")
        r3, r4 = at(fam, 8, "rho_absvar_esmass"), at(fam, 8, "rho_absvar_kappahat")
        r5 = at(fam, 8, "rho_mbar_kappahat")
        if r1:
            print(f"  {fam:16s} {r1['value']:>13.3f} {r2['value']:>13.3f} {r3['value']:>12.3f} "
                  f"{r4['value']:>12.3f} {r5['value']:>13.3f}")
    print("-- s=8: AUC(win) head-to-head (bar_m on top; the absolute forms sit below) --")
    print(f"  {'family':16s} {'AUC(mbar)':>11} {'AUC(abs_diam)':>13} {'AUC(abs_var)':>12}  gate|Δ vs xm_s8")
    for fam in fams:
        am, ad, av = at(fam, 8, "auc_mbar_win"), at(fam, 8, "auc_absdiam_win"), at(fam, 8, "auc_absvar_win")
        if not am:
            continue
        gate = ""
        if recorded_s8 and fam in recorded_s8:
            d = abs(am["value"] - recorded_s8[fam])
            gate = f"  {recorded_s8[fam]:.4f}|Δ={d:.2e} {'OK' if d <= 1e-3 else 'MISMATCH'}"
        print(f"  {fam:16s} {am['value']:>11.4f} {ad['value']:>13.4f} {av['value']:>12.4f}{gate}")

    print("-- s=8: small-mass separation (primary handle bar_m<=0.1 & kappahat>=2; POOLED = all families) --")
    print(f"  {'family':16s} {'n_rows':>6} {'med bar_m':>10} {'med kappahat':>12} "
          f"{'med abs_diam':>12} {'med es_mass':>11} {'med ratio':>10}")
    for fam in fams + ["POOLED"]:
        srows = [r for r in rows if r["family"] == fam and r["kind"] == "smallmass" and r["s"] == 8]
        if not srows:
            continue
        d = {r["metric"]: r["value"] for r in srows}
        n = srows[0]["n"]
        star = " <<" if fam == "POOLED" else ""
        print(f"  {fam:16s} {n:>6} {d['med_mbar']:>10.4g} {d['med_kappahat']:>12.4g} "
              f"{d['med_absdiam']:>12.4g} {d['med_esmass']:>11.4g} "
              f"{d['med_ratio_absdiam_esmass']:>10.4g}{star}")
    print("=== report end ===")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Absolute-vs-ratio separation panel.")
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "absolute_bounds.csv"))
    ap.add_argument("--nboot", type=int, default=N_BOOT, help="cluster-bootstrap replicates")
    ap.add_argument("--dropped-mass-auc", default=os.path.join(paths.RESULTS, "dropped_mass_auc.csv"),
                    help="anchor CSV (spearman_phi_ES per family)")
    ap.add_argument("--dropped-mass-auc-s8", default=os.path.join(paths.RESULTS, "dropped_mass_auc_s8.csv"),
                    help="consistency-gate reference (auc_droppedmass_headroom at s=8)")
    ap.add_argument("--runs", nargs="+", default=None, metavar="MODEL=RUNFILE",
                    help="analyse these runs instead of the paper's list (paths relative to the "
                         "runs dir); default: the paper's list, minus runs not captured")
    args = ap.parse_args(argv)

    recorded_rho = _load_recorded_rho(args.dropped_mass_auc)
    recorded_s8: Optional[Dict[str, float]] = None
    if os.path.exists(args.dropped_mass_auc_s8):
        with open(args.dropped_mass_auc_s8) as f:
            recorded_s8 = {_short(row["model"]): float(row["auc_droppedmass_headroom"])
                            for row in csv.DictReader(f)}

    prov = (provenance.override(args.runs, PROVENANCE) if args.runs
            else provenance.present(PROVENANCE, "absolute_bounds"))
    rows, meta = build(prov, recorded_rho, args.nboot)
    write_csv(args.out, rows)
    report(rows, meta, recorded_s8)
    print(f"wrote {args.out} ({len(rows)} rows, {len(CSV_COLS)} cols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
