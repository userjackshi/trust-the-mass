"""Enumeration-bracket driver: the top-mass bracket on the event {kappa(s) <= c0}, measured at
deployment budgets s in {4,8} on the existing cross-model grid -> the provenance CSV of record
(``out/enumeration_bracket.csv``) + a printed acceptance report. No new captures, no model loads: it
reads the finished ``runs/heads_<tag>/heads.json`` measurement runs (the cross-model grid below) and
re-reduces their per-instance records.

THE OBJECT (es, ES and kappa(s) as in §2; kappa_hat: Definition 2.2). Pointwise on the event
{kappa(s) <= c0}, deterministically and for every mass-maximal choice,

        ES(s)  <=  es(M_s)  =  Phi / p(M_s)  <=  c0 * ES(s)

the one-pass O(Nd) surrogate Phi/p(M_s) brackets the optimum ES(s), NP-hard to compute (Proposition 2.1), to the
factor c0, with NO condition on the masses and NO binom(N,s) search. Here (§2 and
Definition 2.2):

  * es(M_s)     = ||mu - m_{M_s}||         forced-weight error of the top-mass set M_s (=A*_s).
  * ES(s)       = min_{|A|=s} es(A)        the optimum; measured as the EXACT pool optimum ES_pool
                                           (best_subset: A*_s is always in the pool, ES_pool>=ES_true).
  * p(M_s)      = 1 - bar_m_s              retained top-s mass (bar_m_s = dropped mass, recorded).
  * Phi         = bar_m_s ||m_{(M_s)^c}-mu||  = ||g_{M_s}||, the one-pass tail dispersion of App. B.5.
                                           Lemma 2.1 (lem:identities) makes
                                           Phi/p(M_s) === es(M_s) EXACTLY -- so the faithful,
                                           float64-exact surrogate value IS es(M_s)=es_mass.
  * kappa(s)    = es(M_s)/ES(s) >= 1       top-mass gap. Measured kappahat = es_mass/ES_pool.

BOUND DIRECTION (best_subset docstring): ES_pool >= ES_true, so kappahat = es_mass/ES_pool
<= kappa_true. Hence {kappa_true <= c0} SUBSET {kappahat <= c0}: our measured COVERAGE of the
event OVER-estimates the true coverage (a pool subset outside the pool could only lower
ES and raise kappa). kappahat >= 1 by construction (A*_s in pool), so the lower bracket ES_pool <=
es_mass is deterministic; the degenerate branch (ES=es_mass=0, bar_m_s=0) is read as kappa:=1
(covered), the convention of _kappahat below.

WHAT THE BRACKET REPORTS, per (model, s, c0) and pooled, at s in {4,8}:
  * COVERAGE  = fraction with kappahat <= c0, over the registered grid c0 in {1+1e-9,1.25,1.5,2}
                (all four, no post-hoc selection), with a (layer,head)-cluster bootstrap 95% CI.
  * TIGHTNESS = quantiles (med/q90/max) of the surrogate/ES_opt ratio (= es_mass/ES_pool = kappahat)
                ON the event {kappahat <= c0}: where inside [1, c0] the surrogate sits; med with a
                cluster-bootstrap 95% CI.
  * VIOLATIONS of the deterministic inclusion, verified numerically with the identity-true surrogate
                es_mass: on the event, count viol_lower = [ES_pool > es_mass] and viol_upper =
                [es_mass > c0*ES_pool] (rel tol IDENT_TOL). Both are expected 0; any nonzero is an
                implementation/statement mismatch (investigate).

RECORDED phi_tail COLUMN -- a data-provenance finding (reported, not used for the bracket). The
measurement runs' recorded ``phi_tail`` does NOT satisfy the exact identity Phi = p(M_s)*es_mass
(median rel residual ~1e-3 -- bf16 precision -- tail to O(1)); it individually respects the physical
bound Phi <= bar_m_s*D. es_mass/ES/kappa/dropped_mass are mutually exact (kappa=es_mass/ES to 0 ulp,
kappa>=1 always). This is the instance-join fragility of bf16 massive-activation captures:
population rank-stats are robust, per-row joins are not. The bracket
therefore uses the identity-true surrogate es_mass (which Lemma 2.1 makes
Phi/p(M_s) equal). Columns phi_id_{med,q90,max}/n_phi_break quantify the recorded-column residual;
rec_viol_total is how many bracket inclusions the LITERAL recorded phi_tail/p(M_s) would break (large
-> the column is unreliable at instance resolution, which is why es_mass is used).

Determinism: BASE_SEED = 20260710; every bootstrap stream is seeded (BASE_SEED<<16) ^ crc32(cell_key). No wall-clock seeds. Float format %.6g.

PROVENANCE (explicit paths -- NEVER glob runs/heads_*: runs/heads_diverse reports the same model key
'Qwen/Qwen2.5-1.5B' as the prose run, so its records would be merged into that family). The grid
is exactly the 8 models of the dropped_mass_auc grid (ALL8 in RUNS.md). runs/heads_Qwen_Qwen2.5-7B
also carries s in {4,8} but is absent from the s4/s8 grid of record, so it is excluded here to match.

Usage:
    python code/enumeration_bracket.py                       # writes out/enumeration_bracket.csv
    python code/enumeration_bracket.py --out out/enumeration_bracket.csv --nboot 1000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import paths
import provenance
from jsonio import load_json  # transparent .gz (the 20-document captures are stored as heads.json.gz)

# --------------------------------------------------------------------------- registered constants
BASE_SEED = 20260710                                   # fixed base; shared across the suite
SEED_NAMESPACE = "b7"                                  # fixed seed namespace of the published intervals; changing it changes every interval
C0_GRID = (1.0 + 1e-9, 1.25, 1.5, 2.0)                 # factor grid (report all four)
S_GRID = (4, 8)                                        # the two budgets of the cross-model grid of record
IDENT_TOL = 1e-6                                       # rel tol: bracket inclusion + phi-identity flag
N_BOOT = 1000                                          # cluster-bootstrap replicates (dropped_mass_auc default)
POOLED = "POOLED"

# The cross-model grid of record (the ALL8 models of dropped_mass_auc_s8.csv), model -> run JSON
# (relative to paths.RUNS). Explicit paths only -- see the module docstring hazard note.
PROVENANCE: Tuple[Tuple[str, str], ...] = (
    ("Qwen/Qwen2.5-1.5B",       "heads20_Qwen_Qwen2.5-1.5B/heads.json"),
    ("meta-llama/Llama-3.2-1B", "heads20_meta-llama_Llama-3.2-1B/heads.json"),
    ("allenai/OLMo-2-0425-1B",  "heads20_allenai_OLMo-2-0425-1B/heads.json"),
    ("Qwen/Qwen3-1.7B",         "heads20_Qwen_Qwen3-1.7B/heads.json"),
    ("Qwen/Qwen3-0.6B",         "heads_Qwen_Qwen3-0.6B/heads.json"),
    ("Qwen/Qwen3-4B",           "heads_Qwen_Qwen3-4B/heads.json"),
    ("google/gemma-2-2b",       "heads_google_gemma-2-2b/heads.json"),
    ("google/gemma-3-1b-pt",    "heads_google_gemma-3-1b-pt/heads.json"),
)


# --------------------------------------------------------------------------- seed / numeric helpers
def _seed(cell_key: str) -> int:
    """Independent, stable per-cell RNG seed: crc32(cell_key) mixed into BASE_SEED."""
    return (BASE_SEED << 16) ^ zlib.crc32(cell_key.encode())


def quantile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile over the given values."""
    ys = sorted(float(x) for x in xs if x is not None and math.isfinite(x))
    if not ys:
        return float("nan")
    pos = q * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def _fmt(x) -> str:
    """CSV float format: %.6g, with explicit inf/nan and passthrough for str/int/None."""
    if isinstance(x, bool):
        return str(int(x))
    if isinstance(x, str):
        return x
    if isinstance(x, int):
        return str(x)
    if x is None:
        return ""
    if isinstance(x, float) and not math.isfinite(x):
        return "inf" if x > 0 else ("-inf" if x < 0 else "nan")
    return "%.6g" % x


def _write_csv(path: str, cols: Sequence[str], rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(_fmt(r.get(c)) for c in cols) + "\n")


# --------------------------------------------------------------------------- instance loading
def _kappahat(es_mass: float, ES: float) -> float:
    """Measured top-mass gap es_mass/ES_pool, with the degenerate convention for ES_pool == 0.

    ES_pool==0 with es_mass==0 (Phi=0): kappa := 1 (top-mass optimal, covered).
    ES_pool==0 with es_mass>0: kappa := +inf (a pool subset hits exact 0; top-mass does not -> the
    branch excluded by kappa<=c0<inf, i.e. never covered).
    """
    if ES > 0.0:
        return es_mass / ES
    return 1.0 if es_mass <= 0.0 else float("inf")


def load_instances(path: str, s: int) -> List[dict]:
    """Per-instance bracket quantities at budget s from one heads.json.

    Returns dicts with cell=(layer,head), es_mass, ES(=ES_pool), p_s, kappahat, and the recorded
    phi_tail / identity-residual for the provenance diagnostic. Only recorded scalars are used --
    no model load, no recompute of es/ES/phi.
    """
    blob = load_json(path)
    out: List[dict] = []
    for r in blob.get("records", []):
        if r.get("s") != s:
            continue
        es_mass = float(r["es_mass"])
        ES = float(r["ES"])
        bm = float(r["dropped_mass"])
        p_s = 1.0 - bm
        kh = _kappahat(es_mass, ES)
        # recorded-phi identity residual: |phi_rec/p_s - es_mass| / |es_mass|  (Phi/p(M_s)===es_mass)
        phi = r.get("phi_tail")
        if phi is None or not math.isfinite(float(phi)) or p_s <= 0.0:
            surr_rec = float("nan")
        else:
            surr_rec = float(phi) / p_s
        if math.isfinite(surr_rec):
            denom = max(abs(es_mass), 1e-300)
            phi_res = abs(surr_rec - es_mass) / denom if denom > 0 else 0.0
        else:
            phi_res = float("nan")
        out.append({
            "layer": int(r["layer"]), "head": int(r["head"]),
            "es_mass": es_mass, "ES": ES, "p_s": p_s,
            "kappahat": kh, "degenerate": (ES <= 0.0),
            "surr_rec": surr_rec, "phi_res": phi_res,
        })
    return out


# --------------------------------------------------------------------------- cluster bootstrap
def _clusterize(insts: List[dict], pooled: bool) -> Dict[tuple, List[dict]]:
    cl: Dict[tuple, List[dict]] = {}
    for r in insts:
        key = (r.get("model"), r["layer"], r["head"]) if pooled else (r["layer"], r["head"])
        cl.setdefault(key, []).append(r)
    return cl


def _boot_coverage_ci(clusters: List[np.ndarray], c0: float, seed: int,
                      nboot: int) -> Tuple[float, float]:
    """95% cluster-bootstrap CI for coverage = (# kappahat<=c0)/(# instances), resampling whole
    (layer,head) cells with replacement (correlated within a cell; dropped_mass_auc convention)."""
    if not clusters:
        return float("nan"), float("nan")
    ev = np.array([int((c <= c0).sum()) for c in clusters], dtype=np.int64)   # events per cluster
    sz = np.array([c.size for c in clusters], dtype=np.int64)                 # size per cluster
    rng = np.random.default_rng(seed)
    k = len(clusters)
    idx = rng.integers(0, k, size=(nboot, k))                                # resampled cell indices
    num = ev[idx].sum(axis=1)
    den = sz[idx].sum(axis=1)
    cov = num / np.maximum(den, 1)
    return float(np.quantile(cov, 0.025)), float(np.quantile(cov, 0.975))


def _boot_medonevent_ci(clusters_on: List[np.ndarray], seed: int,
                        nboot: int) -> Tuple[float, float]:
    """95% cluster-bootstrap CI for the median of kappahat ON the event, resampling cells. Cells with
    no on-event instance contribute nothing; a replicate with zero on-event instances is dropped."""
    nonempty = [c for c in clusters_on if c.size > 0]
    if not nonempty:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    k = len(clusters_on)
    meds: List[float] = []
    for _ in range(nboot):
        pick = rng.integers(0, k, size=k)
        vals = np.concatenate([clusters_on[j] for j in pick if clusters_on[j].size > 0]) \
            if any(clusters_on[j].size > 0 for j in pick) else None
        if vals is not None and vals.size > 0:
            meds.append(float(np.median(vals)))
    if len(meds) < max(20, nboot // 10):
        return float("nan"), float("nan")
    meds.sort()
    return float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


# --------------------------------------------------------------------------- row assembly
def _phi_diag(insts: List[dict]) -> Dict[str, float]:
    """c0-independent recorded-phi_tail identity residual summary over the instances."""
    res = [r["phi_res"] for r in insts if math.isfinite(r["phi_res"])]
    n_break = sum(1 for x in res if x > IDENT_TOL)
    return {"phi_id_med": quantile(res, 0.5), "phi_id_q90": quantile(res, 0.9),
            "phi_id_max": (max(res) if res else float("nan")), "n_phi_break": n_break,
            "n_phi_finite": len(res)}


def bracket_row(scope: str, model: str, s: int, insts: List[dict], c0: float,
                pooled: bool, nboot: int, phi: Dict[str, float]) -> dict:
    """One (scope, model, s, c0) row: coverage (+CI), tightness on-event (+CI), violations, phi diag."""
    clusters = _clusterize(insts, pooled)
    cl_kappa = [np.array([r["kappahat"] for r in v], dtype=np.float64) for v in clusters.values()]
    n_inst = len(insts)
    n_deg = sum(1 for r in insts if r["degenerate"] and r["es_mass"] > 0.0)   # ES=0 & es_mass>0

    kh_all = np.array([r["kappahat"] for r in insts], dtype=np.float64)
    covered = kh_all <= c0                                                    # kappahat<=c0 (inf excluded)
    coverage = float(covered.mean()) if n_inst else float("nan")
    ckey = f"{SEED_NAMESPACE}|cov|{scope}|{model}|{s}|{c0!r}"
    cov_lo, cov_hi = _boot_coverage_ci(cl_kappa, c0, _seed(ckey), nboot)

    # tightness: surrogate/ES_opt = es_mass/ES_pool = kappahat, ON the event {kappahat<=c0}
    on = [r for r in insts if r["kappahat"] <= c0]
    kh_on = [r["kappahat"] for r in on]
    tkey = f"{SEED_NAMESPACE}|tight|{scope}|{model}|{s}|{c0!r}"
    clusters_on = [np.array([x for x in (r["kappahat"] for r in v) if x <= c0], dtype=np.float64)
                   for v in clusters.values()]
    tmed_lo, tmed_hi = _boot_medonevent_ci(clusters_on, _seed(tkey), nboot)

    # deterministic inclusion, verified with the identity-true surrogate es_mass, on the event
    tol = IDENT_TOL
    viol_lower = sum(1 for r in on if r["ES"] > r["es_mass"] * (1.0 + tol) + 1e-300)   # ES<=es_mass
    viol_upper = sum(1 for r in on if r["es_mass"] > c0 * r["ES"] * (1.0 + tol) + 1e-300)  # es_mass<=c0 ES
    # same inclusion but with the LITERAL recorded phi_tail surrogate (exposes the column's residual)
    rec_lower = rec_upper = 0
    for r in on:
        sr = r["surr_rec"]
        if not math.isfinite(sr):
            continue
        if r["ES"] > sr * (1.0 + tol) + 1e-300:
            rec_lower += 1
        if sr > c0 * r["ES"] * (1.0 + tol) + 1e-300:
            rec_upper += 1

    return {
        "scope": scope, "model": model, "s": s, "c0": c0,
        "n_inst": n_inst, "n_clusters": len(clusters), "n_degenerate": n_deg,
        "coverage": coverage, "cov_lo": cov_lo, "cov_hi": cov_hi,
        "n_event": len(on),
        "tight_med": quantile(kh_on, 0.5), "tight_q90": quantile(kh_on, 0.9),
        "tight_max": (max(kh_on) if kh_on else float("nan")),
        "tight_med_lo": tmed_lo, "tight_med_hi": tmed_hi,
        "viol_lower": viol_lower, "viol_upper": viol_upper,
        "viol_total": viol_lower + viol_upper,
        "phi_id_med": phi["phi_id_med"], "phi_id_q90": phi["phi_id_q90"],
        "phi_id_max": phi["phi_id_max"], "n_phi_break": phi["n_phi_break"],
        "rec_viol_total": rec_lower + rec_upper,
    }


CSV_COLS = [
    "scope", "model", "s", "c0", "n_inst", "n_clusters", "n_degenerate",
    "coverage", "cov_lo", "cov_hi", "n_event",
    "tight_med", "tight_q90", "tight_max", "tight_med_lo", "tight_med_hi",
    "viol_lower", "viol_upper", "viol_total",
    "phi_id_med", "phi_id_q90", "phi_id_max", "n_phi_break", "rec_viol_total",
]


# --------------------------------------------------------------------------- driver
def build(runs: Sequence[Tuple[str, str]], nboot: int) -> Tuple[List[dict], Dict]:
    """Load every run, assemble (model, s, c0) + pooled rows. Returns (rows, meta)."""
    # load once per model: {model: {s: [instances]}}
    loaded: Dict[str, Dict[int, List[dict]]] = {}
    meta_models: List[dict] = []
    for model, rel in runs:
        pth = rel if os.path.isabs(rel) else os.path.join(paths.RUNS, rel)
        rep_model = (load_json(pth).get("report", {}) or {}).get("model")
        if rep_model != model:
            raise SystemExit(f"provenance mismatch: {pth} reports model {rep_model!r}, expected {model!r}")
        loaded[model] = {}
        for s in S_GRID:
            insts = load_instances(pth, s)
            for r in insts:
                r["model"] = model
            loaded[model][s] = insts
        meta_models.append({"model": model, "path": pth,
                            "n_s4": len(loaded[model][4]), "n_s8": len(loaded[model][8])})

    rows: List[dict] = []
    for s in S_GRID:
        for model, _ in runs:
            insts = loaded[model][s]
            phi = _phi_diag(insts)
            for c0 in C0_GRID:
                rows.append(bracket_row("model", model, s, insts, c0, False, nboot, phi))
        pooled_insts = [r for model, _ in runs for r in loaded[model][s]]
        phi_p = _phi_diag(pooled_insts)
        for c0 in C0_GRID:
            rows.append(bracket_row("pooled", POOLED, s, pooled_insts, c0, True, nboot, phi_p))
    return rows, {"models": meta_models, "nboot": nboot}


def report(rows: List[dict], meta: Dict) -> None:
    """Printed acceptance report."""
    print("=== enumeration bracket: top-mass bracket on {kappa(s) <= c0} -- acceptance report ===")
    print("-- provenance (explicit paths; heads_diverse deliberately excluded) --")
    for m in meta["models"]:
        print(f"  {m['model']:26s} n(s4)={m['n_s4']:<6} n(s8)={m['n_s8']:<6} {m['path']}")
    print(f"  cluster bootstrap: nboot={meta['nboot']}, seed=(BASE_SEED<<16)^crc32(cell_key), "
          f"BASE_SEED={BASE_SEED}")

    tot_viol = sum(r["viol_total"] for r in rows)
    print("-- deterministic inclusion check (identity-true surrogate es_mass; expect 0 violations) --")
    print(f"  total bracket violations across all rows: {tot_viol}  -> {'OK' if tot_viol == 0 else 'INVESTIGATE'}")

    print("-- recorded phi_tail identity residual (provenance finding; NOT used for the bracket) --")
    for s in S_GRID:
        pr = next(r for r in rows if r["scope"] == "pooled" and r["s"] == s and r["c0"] == C0_GRID[0])
        print(f"  pooled s={s}: |phi_rec/p_s - es_mass|/es_mass med={pr['phi_id_med']:.2e} "
              f"q90={pr['phi_id_q90']:.2e} max={pr['phi_id_max']:.2e}  "
              f"n_break(>{IDENT_TOL:g})={pr['n_phi_break']}  rec_phi bracket-breaks={pr['rec_viol_total']}")

    for s in S_GRID:
        print(f"-- coverage & tightness, s={s} (kappahat=es_mass/ES_pool; kappahat<=kappa_true so "
              f"coverage is an UPPER estimate) --")
        hdr = (f"  {'model':26s} {'n':>6} {'c0':>10} {'coverage[95%CI]':>22} "
               f"{'n_evt':>6} {'tight med/q90/max (on-event)':>30} {'viol':>5}")
        print(hdr)
        for scope_want in ("model", "pooled"):
            for r in [x for x in rows if x["s"] == s and x["scope"] == scope_want]:
                ci = f"{r['coverage']:.3f}[{r['cov_lo']:.3f},{r['cov_hi']:.3f}]"
                tt = f"{r['tight_med']:.4f}/{r['tight_q90']:.4f}/{r['tight_max']:.4f}"
                print(f"  {r['model'][:26]:26s} {r['n_inst']:>6} {r['c0']:>10.6g} {ci:>22} "
                      f"{r['n_event']:>6} {tt:>30} {r['viol_total']:>5}")
    print("=== report end ===")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Enumeration bracket: the top-mass bracket on {kappa(s) <= c0} at s in {4,8}.")
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "enumeration_bracket.csv"))
    ap.add_argument("--nboot", type=int, default=N_BOOT, help="cluster-bootstrap replicates")
    ap.add_argument("--runs", nargs="*", default=None,
                    help="override provenance as model=path pairs (default: the dropped_mass_auc grid)")
    args = ap.parse_args(argv)

    if args.runs:
        runs = tuple((kv.split("=", 1)[0], kv.split("=", 1)[1]) for kv in args.runs)
    else:
        runs = provenance.present(PROVENANCE, "enumeration_bracket")

    rows, meta = build(runs, args.nboot)
    _write_csv(args.out, CSV_COLS, rows)
    report(rows, meta)
    print(f"wrote {args.out} ({len(rows)} rows, {len(CSV_COLS)} cols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
