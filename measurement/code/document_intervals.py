"""The document-cluster CI panel: error bars on the per-family dropped-mass statistics,
resampled over the INDEPENDENT input unit -- the document -- with an effective-sample-size
disclosure for runs with few documents (the default runs carry three).
No new captures, no model loads: it reads the finished
``runs/heads_<tag>/heads.json`` measurement runs (the five dropped-mass-table families) and re-reduces
their per-instance scalars, exactly as ceiling.py does.

THE OBJECT. The dropped-mass tables (§2, Table 1) report four numbers per family: the dropped-mass
AUC(dropped_mass -> win), the win rate (share of instances where a subset other than top-mass wins,
κ̂ > 1.11), the median top-mass gap kappa, and the median balancing gap kappa_bal. Those points are
reproduced here EXACTLY (the consistency gate below). This panel adds their uncertainty: a bootstrap over
the documents (the ``example`` field -- the independent input unit; the content-diversity run's
document-bootstrap precedent) rather than over heads or instances. With three documents (the default
runs) that resample space is TINY, so the intervals are wide and lumpy; the 20-document runs (``--runs``
below) narrow them. The disclosure is carried by ``n_docs`` and the ``ess_limited`` flag (set when
n_docs < 5).

WIN LABEL (the gate's calibration; the same recompute absolute_bounds registers). The win label is
recomputed from ES/es_mass, NEVER read from the recorded ``nonmass_wins`` field:

    win = 1  iff  es_mass > 0  and  ES <= WIN_TOL * es_mass      (WIN_TOL = 0.90).

This is dropped_mass_auc.summarize_model's convention. The recorded ``nonmass_wins`` diverges from it on
two Qwen2.5-1.5B rows at the win_tol boundary (the recorded-flag deviation of record) and would fail
the gate; the from-scratch recompute is authoritative.

PER FAMILY x SCOPE, scope in {s8, pooled-over-all-budgets}:
  * auc_m         = AUC(dropped_mass -> win)   via dropped_mass_auc.auc (imported; the dropped-mass AUC).
  * winrate       = mean(win)                  the win rate.
  * med_kappa     = median(kappa over finite)  dropped_mass_auc's median_kappa convention (+inf dropped).
  * med_kappa_bal = median(kappa_bal over finite).
Each with a 95% percentile document-cluster bootstrap CI: resample the scope's distinct ``example``
values with replacement (a whole document's records enter the pooled multiset once per pick, so a
doc drawn twice contributes twice -- the cluster-bootstrap semantics of the content-diversity run), B=N_BOOT, seed
content-addressed per (family, scope) as (BASE_SEED<<16)^crc32("<SEED_NAMESPACE>|family|scope").
A resample is DEGENERATE when a statistic is undefined -- the named case is a single-class AUC draw
(all resampled records share one win label) -- and is skipped for every statistic (paired common
random numbers); ``n_boot_valid`` reports how many of the B replicates survived. On the paper's runs
every resample carries both classes, so n_boot_valid == N_BOOT and the width comes purely from the
document resample space.

rho_es READOUT (second CSV). Per family x s in {4,8,16,32}: the median and
the >=1/2 fraction of the recorded ``rho_es`` field -- but ONLY when the records carry it.
measure_heads.py records it on every instance; a run captured without it gets ``rho_es_available=0``
and empty value columns.

CONSISTENCY GATE (hard). The point ``auc_m`` reproduces the dropped-mass tables (out/dropped_mass_auc*.csv
from dropped_mass_auc.py; §2, Table 1) to <= 1e-3: at s8 the four grid families vs ``dropped_mass_auc_s8.csv``
and the large-model 7B run vs ``dropped_mass_auc_large_s8.csv``; pooled-over-budgets all five vs
``dropped_mass_auc.csv`` / ``dropped_mass_auc_large.csv``. Column ``auc_droppedmass_headroom``, joined by short
model name; a family with no reference row is skipped. Under the default provenance a miss aborts the driver
(no CSV written) and prints the discrepancy; when the reference CSVs were built from the same runs, a miss
means the recompute here differs from dropped_mass_auc and is fixed HERE, never in the CSV. Under a
``--runs`` override the runs can differ from those behind the reference CSVs, so the gate is reported as
informational only and never aborts.

PROVENANCE (explicit paths -- NEVER glob runs/heads_*: runs/heads_diverse reports the same model key
'Qwen/Qwen2.5-1.5B' as the prose run, so a glob would mix the two). The five
dropped-mass-table families: the four 1-2B grid families + the large-model Qwen2.5-7B 16k run (is_large). Loaded
through jsonio.load_json (transparent .gz), report.model asserted against the expected key.
Determinism: BASE_SEED=20260710, content-addressed bootstrap seeds, no wall-clock. Float format
%.6g. Pure stdlib (no numpy/torch/pandas) -- runs on any CPU.

Usage:
    python code/document_intervals.py                                  # default 3-document runs (gate enforced)
    python code/document_intervals.py --nboot 1000
    # the runs behind Table 1's intervals (gate informational): each main model's 20-document run
    # runs/heads20_<tag>/heads.json (<tag> = the model id with / replaced by _), plus the 7B run:
    python code/document_intervals.py --runs \\
        Qwen/Qwen2.5-1.5B=runs/heads20_Qwen_Qwen2.5-1.5B/heads.json \\
        meta-llama/Llama-3.2-1B=runs/heads20_meta-llama_Llama-3.2-1B/heads.json \\
        Qwen/Qwen3-1.7B=runs/heads20_Qwen_Qwen3-1.7B/heads.json \\
        allenai/OLMo-2-0425-1B=runs/heads20_allenai_OLMo-2-0425-1B/heads.json \\
        Qwen/Qwen2.5-7B=runs/heads_Qwen_Qwen2.5-7B/heads.json
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import statistics as st
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import paths
import provenance
from jsonio import load_json
# The dropped-mass AUC of record: import so ties are handled IDENTICALLY to the dropped-mass tables and
# the consistency gate is exact. dropped_mass_auc is stdlib-pure (no numpy).
from dropped_mass_auc import auc as _xm_auc

# --------------------------------------------------------------------------- registered constants
BASE_SEED = 20260710                                   # fixed base (shared across the suite)
SEED_NAMESPACE = "b13"                                 # fixed seed namespace of the published intervals; changing it changes every interval
WIN_TOL = 0.90                                          # dropped_mass_auc default: win iff ES <= 0.9*es_mass
BUDGETS = (4, 8, 16, 32)                                # enumeration budgets of record
S8 = 8                                                  # the single-budget scope
N_BOOT = 1000                                           # document-cluster bootstrap replicates
CI_LO, CI_HI = 0.025, 0.975                             # 95% percentile CI
ESS_MIN_DOCS = 5                                        # ess_limited = 1 when n_docs < this
RHO_HALF = 0.5                                          # frac_rho_es_ge_half threshold
S8_SCOPE = "s8"
POOLED_SCOPE = "pooled"
GATE_TOL = 1e-3                                         # |auc_m - reference| must be <= this

# The five dropped-mass-table families, model -> (run JSON relative to paths.RUNS, is_large). Explicit
# paths only -- the module docstring hazard note (never glob; heads_diverse reports Qwen2.5-1.5B,
# so a glob would mix it in). The 7B is the large-model 16,384-token run (is_large -> gated vs dropped_mass_auc_large*.csv).
PROVENANCE: Tuple[Tuple[str, str, bool], ...] = (
    ("Qwen/Qwen2.5-1.5B",       "heads_Qwen_Qwen2.5-1.5B/heads.json",       False),
    ("meta-llama/Llama-3.2-1B", "heads_meta-llama_Llama-3.2-1B/heads.json", False),
    ("Qwen/Qwen3-1.7B",         "heads_Qwen_Qwen3-1.7B/heads.json",         False),
    ("allenai/OLMo-2-0425-1B",  "heads_allenai_OLMo-2-0425-1B/heads.json",  False),
    ("Qwen/Qwen2.5-7B",         "heads_Qwen_Qwen2.5-7B/heads.json",         True),    # large-model run (16k)
)
_PROV_LARGE: Dict[str, bool] = {m: large for m, _rel, large in PROVENANCE}

MAIN_COLS = [
    "family", "scope", "n_docs", "n_records", "ess_limited",
    "auc_m", "auc_lo95", "auc_hi95",
    "winrate", "win_lo95", "win_hi95",
    "med_kappa", "kappa_lo95", "kappa_hi95",
    "med_kappa_bal", "kbal_lo95", "kbal_hi95",
    "n_boot_valid",
]
RHO_COLS = ["family", "s", "n", "rho_es_available", "med_rho_es", "frac_rho_es_ge_half"]


# --------------------------------------------------------------------------- seed / numeric helpers
def _short(model: str) -> str:
    """Family label = the trailing path component."""
    return model.split("/")[-1]


def _seed(scope_key: str) -> int:
    """Content-addressed per-row RNG seed: crc32(scope_key) mixed into BASE_SEED<<16."""
    return (BASE_SEED << 16) ^ zlib.crc32(scope_key.encode())


def quantile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile over the finite values of xs."""
    ys = sorted(float(x) for x in xs if x is not None and math.isfinite(x))
    if not ys:
        return float("nan")
    pos = q * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def _pct_ci(dist: List[float]) -> Tuple[float, float]:
    """95% percentile interval of a bootstrap distribution; nan/nan if empty. No minimum-replicate
    floor: the whole point of this panel is to EXPOSE a thin/degenerate interval, disclosed alongside via
    n_boot_valid, not to hide it as nan."""
    if not dist:
        return float("nan"), float("nan")
    return quantile(dist, CI_LO), quantile(dist, CI_HI)


def _fmt(x) -> str:
    """ceiling CSV float format: %.6g, explicit inf/nan, passthrough str/int/bool, ''=None."""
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


def _write_csv(path: str, cols: Sequence[str], rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in cols])


# --------------------------------------------------------------------------- statistics on a pool
# Each per-instance record is reduced to the four scalars the panel's statistics read:
#   m  = dropped_mass   (the predictor)     w = win (recomputed label)
#   k  = kappa          (top-mass gap; +inf kept)   kb = kappa_bal (balancing gap)
def _auc_pool(pool: List[dict]) -> float:
    """The dropped-mass AUC on a pooled multiset -- dropped_mass_auc.auc verbatim (single-class -> nan)."""
    return _xm_auc([r["m"] for r in pool], [r["w"] for r in pool])


def _winrate_pool(pool: List[dict]) -> float:
    return sum(r["w"] for r in pool) / len(pool) if pool else float("nan")


def _median_finite(xs: Sequence[float]) -> float:
    """dropped_mass_auc's median_kappa convention: median over the FINITE values (+/-inf dropped)."""
    ys = [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]
    return st.median(ys) if ys else float("nan")


def _medk_pool(pool: List[dict]) -> float:
    return _median_finite([r["k"] for r in pool])


def _medkb_pool(pool: List[dict]) -> float:
    return _median_finite([r["kb"] for r in pool])


# --------------------------------------------------------------------------- instance loading
def load_family(path: str, expected_model: str) -> Tuple[List[dict], bool]:
    """The document-interval analysis per-instance scalars (recorded fields only -- no model load, no recompute of es/ES)
    from one heads.json, plus whether the records carry the ``rho_es`` field. Provenance is
    asserted: report.model must equal the expected key (else the merge would silently mis-join, e.g.
    heads_diverse reports Qwen/Qwen2.5-1.5B). Loaded through jsonio (transparent .gz for the 20-document runs)."""
    blob = load_json(path)
    rep = blob.get("report", {}) or {}
    if rep.get("model") != expected_model:
        raise SystemExit(f"provenance mismatch: {path} reports model {rep.get('model')!r}, "
                         f"expected {expected_model!r} (a colliding run such as heads_diverse? -- explicit paths only)")
    out: List[dict] = []
    has_rho = False
    for r in blob.get("records", []):
        s = r.get("s")
        if s not in BUDGETS:
            continue
        es_mass = float(r["es_mass"])
        ES = float(r["ES"])
        rho = None
        if "rho_es" in r and r["rho_es"] is not None:
            rho = float(r["rho_es"])
            has_rho = True
        out.append({
            "ex": int(r["example"]), "s": int(s),
            "m": float(r["dropped_mass"]),
            "w": 1 if (es_mass > 0.0 and ES <= WIN_TOL * es_mass) else 0,
            "k": float(r["kappa"]),
            "kb": float(r.get("kappa_bal", float("nan"))),
            "rho": rho,
        })
    return out, has_rho


# --------------------------------------------------------------------------- document bootstrap
def _doc_bootstrap(docs: List[List[dict]], scope_key: str,
                   nboot: int) -> Tuple[Dict[str, List[float]], int]:
    """PAIRED document-cluster bootstrap: each replicate resamples the n_docs documents with
    replacement (a document's records enter the pooled multiset once per pick), then recomputes ALL
    four statistics on that ONE resample (common random numbers). A replicate is dropped for EVERY
    statistic iff any statistic is undefined -- the named case is a single-class AUC draw; the count
    of surviving replicates is returned as n_boot_valid. Deterministic via _seed(scope_key).

    The statistic on a pooled multiset depends only on the per-document multiplicity vector, so it is
    memoised by that vector -- with n_docs=3 there are at most C(5,3)=10 distinct resamples, making
    the 3-document panel instant; the memo is exact for any n_docs."""
    n = len(docs)
    dists: Dict[str, List[float]] = {"auc": [], "win": [], "mk": [], "mkb": []}
    if n == 0:
        return dists, 0
    rng = random.Random(_seed(scope_key))
    cache: Dict[Tuple[int, ...], Tuple[float, float, float, float]] = {}
    n_valid = 0
    for _ in range(nboot):
        counts = [0] * n
        for _k in range(n):
            counts[rng.randrange(n)] += 1              # draw n_docs documents with replacement
        key = tuple(counts)
        vals = cache.get(key)
        if vals is None:
            pool: List[dict] = []
            for i, c in enumerate(counts):
                if c:
                    pool.extend(docs[i] * c)           # a doc picked c times contributes c copies
            vals = (_auc_pool(pool), _winrate_pool(pool), _medk_pool(pool), _medkb_pool(pool))
            cache[key] = vals
        a, w, mk, mkb = vals
        if all(isinstance(v, float) and math.isfinite(v) for v in vals):
            dists["auc"].append(a)
            dists["win"].append(w)
            dists["mk"].append(mk)
            dists["mkb"].append(mkb)
            n_valid += 1
    return dists, n_valid


# --------------------------------------------------------------------------- row assembly
def main_row(family: str, scope: str, recs: List[dict], nboot: int) -> dict:
    """One (family, scope) row: the four point statistics + their document-cluster 95% CIs, the
    document count / effective-sample-size disclosure, and the surviving-replicate count."""
    n_records = len(recs)
    by_doc: Dict[int, List[dict]] = {}
    for r in recs:
        by_doc.setdefault(r["ex"], []).append(r)
    n_docs = len(by_doc)
    docs = list(by_doc.values())

    auc_pt = _auc_pool(recs)
    win_pt = _winrate_pool(recs)
    mk_pt = _medk_pool(recs)
    mkb_pt = _medkb_pool(recs)

    dists, n_valid = _doc_bootstrap(docs, f"{SEED_NAMESPACE}|{family}|{scope}", nboot)
    auc_lo, auc_hi = _pct_ci(dists["auc"])
    win_lo, win_hi = _pct_ci(dists["win"])
    k_lo, k_hi = _pct_ci(dists["mk"])
    kb_lo, kb_hi = _pct_ci(dists["mkb"])

    return {
        "family": family, "scope": scope, "n_docs": n_docs, "n_records": n_records,
        "ess_limited": 1 if n_docs < ESS_MIN_DOCS else 0,
        "auc_m": auc_pt, "auc_lo95": auc_lo, "auc_hi95": auc_hi,
        "winrate": win_pt, "win_lo95": win_lo, "win_hi95": win_hi,
        "med_kappa": mk_pt, "kappa_lo95": k_lo, "kappa_hi95": k_hi,
        "med_kappa_bal": mkb_pt, "kbal_lo95": kb_lo, "kbal_hi95": kb_hi,
        "n_boot_valid": n_valid,
    }


def rho_rows(family: str, recs: List[dict], has_rho: bool) -> List[dict]:
    """The rho_es readout: per s in BUDGETS, the median and >=1/2 fraction of the recorded
    rho_es -- but only when the field is present (else empty strings + rho_es_available=0). n is the
    record count at (family, s), reported either way so the sample size is visible."""
    rows: List[dict] = []
    for s in BUDGETS:
        rs = [r for r in recs if r["s"] == s]
        n = len(rs)
        if has_rho:
            finite = [r["rho"] for r in rs if r["rho"] is not None and math.isfinite(r["rho"])]
            med = st.median(finite) if finite else float("nan")
            frac = (sum(1 for x in finite if x >= RHO_HALF) / len(finite)) if finite else float("nan")
            rows.append({"family": family, "s": s, "n": n, "rho_es_available": 1,
                         "med_rho_es": med, "frac_rho_es_ge_half": frac})
        else:
            rows.append({"family": family, "s": s, "n": n, "rho_es_available": 0,
                         "med_rho_es": None, "frac_rho_es_ge_half": None})       # empty strings
    return rows


# --------------------------------------------------------------------------- consistency gate
def load_gate_targets(results_dir: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    """(s8_targets, pooled_targets), short_model -> reference auc_droppedmass_headroom. s8 merges
    dropped_mass_auc_s8.csv (grid families) with dropped_mass_auc_large_s8.csv (the 7B run); pooled reads
    dropped_mass_auc.csv (which already carries the 7B row). Missing files contribute nothing (the gate is
    then skipped for the families they would have covered)."""
    def _read(name: str) -> Dict[str, float]:
        p = os.path.join(results_dir, name)
        out: Dict[str, float] = {}
        if not os.path.exists(p):
            return out
        with open(p) as f:
            for row in csv.DictReader(f):
                try:
                    out[_short(row["model"])] = float(row["auc_droppedmass_headroom"])
                except (KeyError, TypeError, ValueError):
                    continue
        return out

    s8 = _read("dropped_mass_auc_s8.csv")
    s8.update(_read("dropped_mass_auc_large_s8.csv"))
    pooled = _read("dropped_mass_auc.csv")
    pooled.update(_read("dropped_mass_auc_large.csv"))
    return s8, pooled


def check_gate(rows: List[dict], s8_targets: Dict[str, float],
               pooled_targets: Dict[str, float]) -> List[Tuple[str, str, float, float, float]]:
    """Per main row, |auc_m - reference| vs GATE_TOL. Returns the list of misses
    (family, scope, got, want, delta); families without a reference value are skipped."""
    fails: List[Tuple[str, str, float, float, float]] = []
    for r in rows:
        tgt = (s8_targets if r["scope"] == S8_SCOPE else pooled_targets).get(r["family"])
        if tgt is None:
            continue
        d = abs(r["auc_m"] - tgt)
        if d > GATE_TOL:
            fails.append((r["family"], r["scope"], r["auc_m"], tgt, d))
    return fails


# --------------------------------------------------------------------------- driver
def _resolve_run_dir(value: str) -> str:
    """Resolve a --runs override value (a run directory or a json path, relative to CWD, the suite
    root or the runs dir) to a heads.json path; jsonio.load_json then resolves a .gz sibling."""
    for cand in (value, os.path.join(paths.ROOT, value), os.path.join(paths.RUNS, value)):
        if os.path.isdir(cand):
            return os.path.join(cand, "heads.json")
        if os.path.exists(cand) or os.path.exists(cand + ".gz"):
            return cand
    return os.path.join(value, "heads.json")      # let load_json fail loudly


def resolve_runs(overrides: Optional[List[str]]) -> List[Tuple[str, str, bool]]:
    """The list of (model, path, is_large) to analyse: the default PROVENANCE, or the
    ``model=rundir`` overrides (is_large inherited from PROVENANCE by model key; unknown -> False)."""
    if not overrides:
        return [(m, os.path.join(paths.RUNS, rel), large)
                for m, rel, large in provenance.present(PROVENANCE, "document_intervals")]
    runs: List[Tuple[str, str, bool]] = []
    for spec in overrides:
        if "=" not in spec:
            raise SystemExit(f"--runs entry must be model=rundir, got {spec!r}")
        model, rundir = spec.split("=", 1)
        runs.append((model, _resolve_run_dir(rundir), _PROV_LARGE.get(model, False)))
    return runs


def build(runs: Sequence[Tuple[str, str, bool]], nboot: int) -> Tuple[List[dict], List[dict], Dict]:
    """Load every family (streamed file-by-file), assemble the main (family x {s8,pooled}) rows and
    the per-(family,s) rho rows. Returns (main_rows, rho_rows, meta)."""
    main_rows: List[dict] = []
    rrows: List[dict] = []
    meta_models: List[dict] = []
    for model, path, is_large in runs:
        recs, has_rho = load_family(path, model)
        family = _short(model)
        s8_recs = [r for r in recs if r["s"] == S8]
        main_rows.append(main_row(family, S8_SCOPE, s8_recs, nboot))
        main_rows.append(main_row(family, POOLED_SCOPE, recs, nboot))
        rrows.extend(rho_rows(family, recs, has_rho))
        meta_models.append({"model": model, "family": family, "is_large": is_large, "path": path,
                            "n_records": len(recs), "n_s8": len(s8_recs), "has_rho": has_rho,
                            "n_docs": len({r["ex"] for r in recs})})
    return main_rows, rrows, {"models": meta_models, "nboot": nboot}


def report(main_rows: List[dict], rrows: List[dict], meta: Dict,
           s8_targets: Dict[str, float], pooled_targets: Dict[str, float],
           enforced: bool) -> None:
    """Printed acceptance report: provenance, the consistency-gate deltas, and the
    per-family document-cluster intervals with their n_docs / ess disclosure."""
    print("=== document-cluster CI panel -- acceptance report ===")
    print("-- provenance (explicit paths; heads_diverse deliberately excluded) --")
    for m in meta["models"]:
        large = " [large-model run, 16k]" if m["is_large"] else ""
        rho = "rho_es" if m["has_rho"] else "no-rho_es"
        print(f"  {m['family']:16s} n_docs={m['n_docs']} n(s8/pooled)={m['n_s8']}/{m['n_records']:<7} "
              f"{rho:9s} {m['path']}{large}")
    print(f"  document-cluster bootstrap: nboot={meta['nboot']}, "
          f"seed=(BASE_SEED<<16)^crc32(scope_key), BASE_SEED={BASE_SEED}; win_tol={WIN_TOL}")

    print(f"-- consistency gate: point auc_m vs reference auc_droppedmass_headroom "
          f"({'ENFORCED' if enforced else 'informational (override runs)'}; tol={GATE_TOL:g}) --")
    print(f"  {'family':16s} {'scope':>7} {'auc_m':>9} {'reference':>10} {'delta':>10}  verdict")
    for r in main_rows:
        tgt = (s8_targets if r["scope"] == S8_SCOPE else pooled_targets).get(r["family"])
        if tgt is None:
            print(f"  {r['family']:16s} {r['scope']:>7} {r['auc_m']:>9.4f} {'--':>10} {'--':>10}  no-ref")
            continue
        d = abs(r["auc_m"] - tgt)
        print(f"  {r['family']:16s} {r['scope']:>7} {r['auc_m']:>9.4f} {tgt:>10.4f} {d:>10.2e}  "
              f"{'OK' if d <= GATE_TOL else 'MISMATCH'}")

    print("-- document-cluster 95% CIs (resampled over the n_docs documents) --")
    hdr = (f"  {'family':16s} {'scope':>7} {'nd':>3} {'ess_lim':>7} {'AUC(mbar)[95%CI]':>26} "
           f"{'winrate[95%CI]':>24} {'med_kappa[95%CI]':>26} {'n_bv':>5}")
    print(hdr)
    for r in main_rows:
        auc = f"{r['auc_m']:.4f}[{r['auc_lo95']:.4f},{r['auc_hi95']:.4f}]"
        win = f"{r['winrate']:.4f}[{r['win_lo95']:.4f},{r['win_hi95']:.4f}]"
        kap = f"{r['med_kappa']:.4f}[{r['kappa_lo95']:.4f},{r['kappa_hi95']:.4f}]"
        print(f"  {r['family']:16s} {r['scope']:>7} {r['n_docs']:>3} {r['ess_limited']:>7} "
              f"{auc:>26} {win:>24} {kap:>26} {r['n_boot_valid']:>5}")

    rho_avail = sum(1 for r in rrows if r["rho_es_available"])
    print(f"-- rho_es readout: {rho_avail}/{len(rrows)} (family,s) rows carry rho_es "
          f"(0 for runs captured without the field) --")
    print("=== report end ===")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The document-cluster CI panel (the module docstring is "
                                             "the spec of record).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "document_intervals.csv"),
                    help="main per-family CI CSV")
    ap.add_argument("--out-rho", default=os.path.join(paths.RESULTS, "document_intervals_rho.csv"),
                    help="the rho_es readout CSV")
    ap.add_argument("--nboot", type=int, default=N_BOOT, help="document-cluster bootstrap replicates")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="override model=rundir pairs (e.g. the 20-document runs; gate informational)")
    args = ap.parse_args(argv)

    runs = resolve_runs(args.runs)
    enforced = args.runs is None                       # gate is a hard stop only under the default provenance
    main_rows, rrows, meta = build(runs, args.nboot)

    s8_targets, pooled_targets = load_gate_targets(paths.RESULTS)
    fails = check_gate(main_rows, s8_targets, pooled_targets)
    if fails and enforced:
        print("=== document-interval CONSISTENCY GATE FAILED -- no CSV written (if the reference CSVs come from "
              "the same runs, fix the recompute here, never the CSV) ===")
        for fam, scope, got, want, d in fails:
            print(f"  {fam} [{scope}]: auc_m={got:.6f} vs reference={want:.6f}  delta={d:.3e} > {GATE_TOL:g}")
        return 1

    _write_csv(args.out, MAIN_COLS, main_rows)
    _write_csv(args.out_rho, RHO_COLS, rrows)
    report(main_rows, rrows, meta, s8_targets, pooled_targets, enforced)
    if fails and not enforced:
        print(f"  NOTE: {len(fails)} row(s) differ from the reference CSVs -- possible under "
              f"--runs (the runs can differ from those behind the CSVs).")
    print(f"wrote {args.out} ({len(main_rows)} rows, {len(MAIN_COLS)} cols) and "
          f"{args.out_rho} ({len(rrows)} rows, {len(RHO_COLS)} cols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
