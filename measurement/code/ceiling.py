"""Oracle-ceiling panel (§2, Figures 1-2): how much of the top-mass -> dense reconstruction gap a size-s subset
of the candidate set (ES_pool, Definition 2.2) can close, and where balancing sits against that ceiling -> the
provenance CSV of record (``out/ceiling.csv``). No new captures, no model loads: it reads the finished
``runs/heads_<tag>/heads.json`` measurement runs (the cross-model grid + the two large-model runs) and
re-reduces their per-instance records.

THE OBJECT. At reconstruction level, for a
head-row instance at budget s, decompose the residual gap from the top-mass subset down to DENSE:

  * dense residual      == 0                            (keeping every key, the renormalized output is exact).
  * es_mass = ||mu - m_{M_s}||    the top-mass subset's residual (=es(A*_s); A*_s is in the candidate set, Definition 2.2).
  * ES      = min_{|A|=s} es(A)   the size-s OPTIMUM, measured as the EXACT POOL optimum ES_pool
                                  (best_subset: A*_s is always in the pool, so ES_pool >= ES_true).
  * es_bal  = ||mu - m_{B_s}||    the balancing selector's residual (B_s in the same pool).

Since dense == 0, the WHOLE gap to dense IS es_mass; the exact pool optimum ES is the floor -- the
LOWEST residual any size-s subset of the candidate set can reach -- so the remainder ES (as a fraction
ES/es_mass of the gap) is UNCLOSABLE by any size-s subset of the candidate set (ES_pool, Definition
2.2), by exact enumeration of that set. The panel quantifies, per family and budget:

  * closure_oracle    = 1 - ES/es_mass       the CLOSABLE share: the fraction of the top-mass gap the
                                             exact size-s optimum removes (1 - this is the unclosable
                                             floor ES/es_mass).
  * closure_bal       = 1 - es_bal/es_mass    balancing's share of the same gap.
  * recovery_closable = (es_mass - es_bal) / (es_mass - ES)   balancing's recovery of the CLOSABLE
                                             gap only (in [0,1]: es_bal in [ES, es_mass]; == 1 iff
                                             balancing attains the pool optimum es_bal == ES).

The reading this licenses: any "X% of the gap recovered" claim must be read against the CLOSABLE share
(es_mass - ES), not against dense (es_mass) -- most of the gap to dense is unclosable by any size-s
subset of the candidate set (ES_pool, Definition 2.2), and balancing sits on the closable floor
(closure_bal ~ closure_oracle; median recovery_closable near 1).

ONE-SIDEDNESS (best_subset docstring). ES is the exact optimum OVER THE ENUMERATED POOL:
ES_pool >= ES_true (a size-s subset outside the pool could only lower ES). Hence closure_oracle =
1 - ES_pool/es_mass <= 1 - ES_true/es_mass: the reported CLOSABLE share is a LOWER bound on the true
closable share, and the "unclosable remainder" ES_pool/es_mass is a PER-POOL statement whose tightness
is bounded by the candidate-set sweep (pool_sweep.py; App. B.2). Balancing is compared on the SAME pool
(same-pool comparison). es_bal >= ES and es_bal <= es_mass hold by construction, so recovery_closable
is genuinely in [0,1]; a median of 1 means >= half the instances have es_bal == ES exactly.

kappahat = es_mass/ES_pool >= 1 (top-mass gap) carries a degenerate convention only to COUNT
the pool-exact-zero branch (ES==0 & es_mass>0 -> +inf), reported as n_kappa_inf; it is not otherwise
used here.

PROVENANCE (explicit paths -- NEVER glob runs/heads_*: runs/heads_diverse reports the SAME model key
'Qwen/Qwen2.5-1.5B' as the prose run, so its records would be merged into that family). The eight
of-record families are exactly the enumeration_bracket.py / dropped_mass_auc grid; the last two entries are the large-model runs
(Qwen2.5-7B @ 16,384-token context and Qwen3-14B, is_large=True), per-family rows only -- EXCLUDED from the
POOLED rows (a different context or model scale). No new captures.

Determinism: BASE_SEED = 20260710; every row's cluster bootstrap is seeded (BASE_SEED<<16) ^
crc32(scope_key). No wall-clock seeds. Float format %.6g. Pure stdlib (no numpy/torch/pandas): re-runs on any CPU.

Usage:
    python code/ceiling.py                              # writes out/ceiling.csv
    python code/ceiling.py --out out/ceiling.csv --nboot 1000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import zlib
from itertools import chain
from typing import Dict, List, Optional, Sequence, Tuple

import paths
import provenance
from jsonio import load_json  # transparent .gz (the 20-document captures are stored as heads.json.gz)

# --------------------------------------------------------------------------- registered constants
BASE_SEED = 20260710                                   # fixed base; shared across the suite
SEED_NAMESPACE = "b9"                                  # fixed seed namespace of the published intervals; changing it changes every interval
S_GRID = (4, 8, 16, 32)                                 # all budgets of record
N_BOOT = 1000                                           # cluster-bootstrap replicates (dropped_mass_auc default)
CI_LO, CI_HI = 0.025, 0.975                             # 95% percentile CI
POOLED = "POOLED"

# The cross-model grid of record, model -> (run JSON relative to paths.RUNS, is_large). The first eight
# are copied VERBATIM from enumeration_bracket.PROVENANCE (out/dropped_mass_auc_s*.csv), with the four headline
# families on the 20-document captures (heads20_*); the last two are the large-model
# cross-scale runs (Qwen2.5-7B @16k and Qwen3-14B), per-family rows only and EXCLUDED from POOLED.
# Explicit paths only -- see the module docstring hazard note (heads_diverse reports
# 'Qwen/Qwen2.5-1.5B', a colliding model key).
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


# --------------------------------------------------------------------------- seed / numeric helpers
def _short(model: str) -> str:
    """Family label = the trailing path component."""
    return model.split("/")[-1]


def _seed(scope_key: str) -> int:
    """Content-addressed per-row RNG seed: crc32(scope_key) mixed into BASE_SEED."""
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


def _median_sorted(ys: List[float]) -> float:
    """Linear-interpolation median of an ALREADY-sorted, all-finite list (bootstrap inner loop)."""
    n = len(ys)
    if n == 0:
        return float("nan")
    pos = 0.5 * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def _kappahat(es_mass: float, ES: float) -> float:
    """Measured top-mass gap es_mass/ES_pool, with the degenerate convention of enumeration_bracket._kappahat.

    ES_pool==0 & es_mass==0 (both-zero degenerate): kappa := 1 (top-mass optimal).
    ES_pool==0 & es_mass>0: kappa := +inf (a pool subset hits exact 0; top-mass does not).
    """
    if ES > 0.0:
        return es_mass / ES
    return 1.0 if es_mass <= 0.0 else float("inf")


def _fmt(x) -> str:
    """CSV float format shared across the suite: %.6g, with explicit inf/nan and passthrough for str/int/None."""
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
def instance_from_record(r: dict) -> dict:
    """The ceiling analysis per-instance decomposition from one heads.json record. Only recorded scalars are
    used -- no model load, no recompute of es/ES/es_bal; the win label is recomputed from the
    dropped-mass tables' own definition (a win iff es_mass > 0 and ES <= 0.9*es_mass), because the
    recorded nonmass_wins flag deviates from it on degenerate es_mass == 0 rows."""
    es_mass = float(r["es_mass"])
    ES = float(r["ES"])
    es_bal = float(r["es_bal"])
    win = 1 if (es_mass > 0.0 and ES <= 0.9 * es_mass) else 0
    kh = _kappahat(es_mass, ES)
    if es_mass <= 0.0:                                  # nothing to close (dense already attained)
        closure_oracle = 0.0
        closure_bal = 0.0
        zero_mass = True
    else:
        closure_oracle = 1.0 - ES / es_mass
        closure_bal = 1.0 - es_bal / es_mass
        zero_mass = False
    gap = es_mass - ES                                  # the CLOSABLE gap (>= 0 by ES <= es_mass)
    if gap > 0.0:
        recovery_closable = (es_mass - es_bal) / gap    # in [0,1]: es_bal in [ES, es_mass]
        no_gap = False
    else:
        recovery_closable = None                        # excluded from the recovery median
        no_gap = True
    return {
        "layer": int(r["layer"]), "head": int(r["head"]), "win": win,
        "closure_oracle": closure_oracle, "closure_bal": closure_bal,
        "recovery_closable": recovery_closable,
        "zero_mass": zero_mass, "no_gap": no_gap, "kappa_inf": math.isinf(kh),
    }


def load_family(path: str, model: str) -> Dict[int, List[dict]]:
    """{s: [instances]} at every budget from one heads.json, with the provenance guard. One
    json.load per family, then the raw blob is dropped (the largest file is 79 MB -- never hold two
    raw dicts at once). Aborts loudly if report.model != model (the guard against a run whose model
    key collides, e.g. heads_diverse, which reports Qwen/Qwen2.5-1.5B)."""
    blob = load_json(path)
    rep_model = (blob.get("report", {}) or {}).get("model")
    if rep_model != model:
        raise SystemExit(f"provenance mismatch: {path} reports model {rep_model!r}, expected "
                         f"{model!r} (a colliding run such as heads_diverse? -- use explicit paths only)")
    out: Dict[int, List[dict]] = {s: [] for s in S_GRID}
    for r in blob.get("records", []):
        s = r.get("s")
        if s in out:
            inst = instance_from_record(r)
            inst["model"] = model
            out[s].append(inst)
    return out


# --------------------------------------------------------------------------- cluster bootstrap
def _clusterize(insts: List[dict], pooled: bool) -> List[dict]:
    """Group instances into (layer,head) [or (model,layer,head) when pooled] cells, pre-aggregating
    the per-cell quantities the estimators need: win sum/count and the per-metric value lists (all
    instances for closure_*; recovery excludes no-gap; the _win lists are the win subset)."""
    cells: Dict[tuple, dict] = {}
    for r in insts:
        key = (r["model"], r["layer"], r["head"]) if pooled else (r["layer"], r["head"])
        c = cells.get(key)
        if c is None:
            c = cells[key] = {"win_sum": 0, "win_n": 0, "co": [], "cb": [], "rc": [],
                              "cow": [], "cbw": []}
        c["win_sum"] += r["win"]
        c["win_n"] += 1
        c["co"].append(r["closure_oracle"])
        c["cb"].append(r["closure_bal"])
        if r["recovery_closable"] is not None:
            c["rc"].append(r["recovery_closable"])
        if r["win"] == 1:
            c["cow"].append(r["closure_oracle"])
            c["cbw"].append(r["closure_bal"])
    return list(cells.values())


def _ci(dist: List[float], nboot: int) -> Tuple[float, float]:
    """95% percentile CI of a bootstrap distribution; nan if too few non-degenerate replicates."""
    if len(dist) < max(20, nboot // 10):
        return float("nan"), float("nan")
    return quantile(dist, CI_LO), quantile(dist, CI_HI)


def bootstrap_cis(clusters: List[dict], scope_key: str, nboot: int) -> Dict[str, Tuple[float, float]]:
    """One PAIRED cluster bootstrap per row: resample whole cells with replacement (B=nboot) from a
    single content-addressed stream (``random.choices``), and recompute EVERY metric on the SAME
    resample. Returns {metric: (lo95, hi95)} for win_rate + the five medians. Replicates with an
    empty subset for a given metric (no win cell / no gap) are dropped for that metric only (enumeration_bracket
    convention). The value lists are concatenated C-side via itertools.chain then sorted once."""
    k = len(clusters)
    if k == 0:
        nan = (float("nan"), float("nan"))
        return {m: nan for m in ("win_rate", "co", "cb", "rc", "cow", "cbw")}
    win_sums = [c["win_sum"] for c in clusters]
    win_ns = [c["win_n"] for c in clusters]
    co_l = [c["co"] for c in clusters]
    cb_l = [c["cb"] for c in clusters]
    rc_l = [c["rc"] for c in clusters]
    cow_l = [c["cow"] for c in clusters]
    cbw_l = [c["cbw"] for c in clusters]
    rng = random.Random(_seed(scope_key))
    pop = range(k)
    d_wr: List[float] = []
    d_co: List[float] = []
    d_cb: List[float] = []
    d_rc: List[float] = []
    d_cow: List[float] = []
    d_cbw: List[float] = []
    for _ in range(nboot):
        idx = rng.choices(pop, k=k)                     # one resample, reused for every metric
        wn = sum(win_ns[j] for j in idx)
        if wn:
            d_wr.append(sum(win_sums[j] for j in idx) / wn)
        co = sorted(chain.from_iterable(co_l[j] for j in idx))
        if co:
            d_co.append(_median_sorted(co))
        cb = sorted(chain.from_iterable(cb_l[j] for j in idx))
        if cb:
            d_cb.append(_median_sorted(cb))
        rc = sorted(chain.from_iterable(rc_l[j] for j in idx))
        if rc:
            d_rc.append(_median_sorted(rc))
        cow = sorted(chain.from_iterable(cow_l[j] for j in idx))
        if cow:
            d_cow.append(_median_sorted(cow))
        cbw = sorted(chain.from_iterable(cbw_l[j] for j in idx))
        if cbw:
            d_cbw.append(_median_sorted(cbw))
    return {"win_rate": _ci(d_wr, nboot), "co": _ci(d_co, nboot), "cb": _ci(d_cb, nboot),
            "rc": _ci(d_rc, nboot), "cow": _ci(d_cow, nboot), "cbw": _ci(d_cbw, nboot)}


# --------------------------------------------------------------------------- row assembly
def ceiling_row(family: str, is_large: bool, s: int, insts: List[dict], pooled: bool,
                nboot: int) -> dict:
    """One (family, s) [or (POOLED, s)] row: counts, win_rate, and the five medians, each with a
    cluster-bootstrap 95% CI. Point estimates over the instances; CIs over resampled cells."""
    n = len(insts)
    n_zero_mass = sum(1 for r in insts if r["zero_mass"])
    n_no_gap = sum(1 for r in insts if r["no_gap"])
    n_kappa_inf = sum(1 for r in insts if r["kappa_inf"])
    win_sum = sum(r["win"] for r in insts)
    win_rate = win_sum / n if n else float("nan")

    all_co = [r["closure_oracle"] for r in insts]
    all_cb = [r["closure_bal"] for r in insts]
    all_rc = [r["recovery_closable"] for r in insts if r["recovery_closable"] is not None]
    all_cow = [r["closure_oracle"] for r in insts if r["win"] == 1]
    all_cbw = [r["closure_bal"] for r in insts if r["win"] == 1]

    med_co = quantile(all_co, 0.5) if all_co else float("nan")
    med_cb = quantile(all_cb, 0.5) if all_cb else float("nan")
    med_rc = quantile(all_rc, 0.5) if all_rc else float("nan")
    med_cow = quantile(all_cow, 0.5) if all_cow else float("nan")
    med_cbw = quantile(all_cbw, 0.5) if all_cbw else float("nan")

    clusters = _clusterize(insts, pooled)
    ci = bootstrap_cis(clusters, f"{SEED_NAMESPACE}|{family}|{int(s)}", nboot)

    return {
        "family": family, "is_large": int(bool(is_large)), "s": int(s), "n": n,
        "n_zero_mass": n_zero_mass, "n_no_gap": n_no_gap, "n_kappa_inf": n_kappa_inf,
        "win_rate": win_rate, "win_rate_lo95": ci["win_rate"][0], "win_rate_hi95": ci["win_rate"][1],
        "med_closure_oracle": med_co,
        "closure_oracle_lo95": ci["co"][0], "closure_oracle_hi95": ci["co"][1],
        "med_closure_bal": med_cb,
        "closure_bal_lo95": ci["cb"][0], "closure_bal_hi95": ci["cb"][1],
        "med_recovery_closable": med_rc,
        "recovery_closable_lo95": ci["rc"][0], "recovery_closable_hi95": ci["rc"][1],
        "med_closure_oracle_win": med_cow,
        "closure_oracle_win_lo95": ci["cow"][0], "closure_oracle_win_hi95": ci["cow"][1],
        "med_closure_bal_win": med_cbw,
        "closure_bal_win_lo95": ci["cbw"][0], "closure_bal_win_hi95": ci["cbw"][1],
    }


CSV_COLS = [
    "family", "is_large", "s", "n", "n_zero_mass", "n_no_gap", "n_kappa_inf",
    "win_rate", "win_rate_lo95", "win_rate_hi95",
    "med_closure_oracle", "closure_oracle_lo95", "closure_oracle_hi95",
    "med_closure_bal", "closure_bal_lo95", "closure_bal_hi95",
    "med_recovery_closable", "recovery_closable_lo95", "recovery_closable_hi95",
    "med_closure_oracle_win", "closure_oracle_win_lo95", "closure_oracle_win_hi95",
    "med_closure_bal_win", "closure_bal_win_lo95", "closure_bal_win_hi95",
]


# --------------------------------------------------------------------------- driver
def build(runs: Sequence[Tuple[str, str, bool]], nboot: int) -> Tuple[List[dict], Dict]:
    """Load every run family-by-family (one raw blob resident at a time), assemble the per-(family,s)
    rows in provenance order, then the POOLED-over-s rows (of-record families only, large-model runs excluded)."""
    rows: List[dict] = []
    meta_models: List[dict] = []
    pooled_by_s: Dict[int, List[dict]] = {s: [] for s in S_GRID}
    for model, rel, is_large in runs:
        pth = rel if os.path.isabs(rel) else os.path.join(paths.RUNS, rel)
        fam = _short(model)
        by_s = load_family(pth, model)
        meta_models.append({"model": model, "family": fam, "is_large": is_large, "path": pth,
                            "n_by_s": {s: len(by_s[s]) for s in S_GRID}})
        for s in S_GRID:
            rows.append(ceiling_row(fam, is_large, s, by_s[s], pooled=False, nboot=nboot))
        if not is_large:                                   # a large-model run is a per-family row only
            for s in S_GRID:
                pooled_by_s[s] += by_s[s]
    for s in S_GRID:
        rows.append(ceiling_row(POOLED, False, s, pooled_by_s[s], pooled=True, nboot=nboot))
    return rows, {"models": meta_models, "nboot": nboot,
                  "n_pooled_by_s": {s: len(pooled_by_s[s]) for s in S_GRID}}


def report(rows: List[dict], meta: Dict) -> None:
    """Printed acceptance report."""
    print("=== oracle-ceiling panel -- acceptance report ===")
    print("-- provenance (explicit paths; heads_diverse deliberately excluded) --")
    for m in meta["models"]:
        large = "  [large-model run; POOLED-excluded]" if m["is_large"] else ""
        print(f"  {m['family']:16s} n(s4/8/16/32)="
              f"{'/'.join(str(m['n_by_s'][s]) for s in S_GRID):<28} {m['path']}{large}")
    print(f"  POOLED (8 of-record families) n/budget: "
          f"{'/'.join(str(meta['n_pooled_by_s'][s]) for s in S_GRID)}")
    print(f"  cluster bootstrap: nboot={meta['nboot']}, seed=(BASE_SEED<<16)^crc32(scope_key), "
          f"BASE_SEED={BASE_SEED}")

    hdr = (f"  {'family':16s} {'s':>3} {'n':>6} {'win_rate[95%CI]':>22} "
           f"{'med clo_orac[95%CI]':>26} {'med clo_bal[95%CI]':>26} {'med recov':>10}")
    for scope in ("family", "pooled"):
        want_pooled = (scope == "pooled")
        print(f"-- {'POOLED' if want_pooled else 'per-family'} closure of the top-mass->dense gap "
              f"(closure_oracle = 1 - ES_pool/es_mass; ES_pool >= ES_true so this is a LOWER bound) --")
        print(hdr)
        for r in rows:
            if (r["family"] == POOLED) != want_pooled:
                continue
            wr = f"{r['win_rate']:.3f}[{r['win_rate_lo95']:.3f},{r['win_rate_hi95']:.3f}]"
            co = (f"{r['med_closure_oracle']:.4f}"
                  f"[{r['closure_oracle_lo95']:.4f},{r['closure_oracle_hi95']:.4f}]")
            cb = (f"{r['med_closure_bal']:.4f}"
                  f"[{r['closure_bal_lo95']:.4f},{r['closure_bal_hi95']:.4f}]")
            large = "*" if r["is_large"] else " "
            print(f" {large}{r['family']:16s} {r['s']:>3} {r['n']:>6} {wr:>22} {co:>26} {cb:>26} "
                  f"{r['med_recovery_closable']:>10.4f}")
    print("  (* = large-model run, per-family row only)")
    print("=== report end ===")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Oracle-ceiling panel (the module docstring is the "
                                             "spec of record).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "ceiling.csv"))
    ap.add_argument("--nboot", type=int, default=N_BOOT, help="cluster-bootstrap replicates")
    ap.add_argument("--runs", nargs="+", default=None, metavar="MODEL=RUNFILE",
                    help="analyse these runs instead of the paper's list (paths relative to the "
                         "runs dir); default: the paper's list, minus runs not captured")
    args = ap.parse_args(argv)

    prov = (provenance.override(args.runs, PROVENANCE) if args.runs
            else provenance.present(PROVENANCE, "ceiling"))
    rows, meta = build(prov, args.nboot)
    _write_csv(args.out, CSV_COLS, rows)
    report(rows, meta)
    print(f"wrote {args.out} ({len(rows)} rows, {len(CSV_COLS)} cols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
