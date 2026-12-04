"""Full-key solver substitution-robustness panel (Table 3, App. B.4): if every instance the MISOCP
solver IMPROVED were re-scored with the found (globally better) subset instead of the enumerated-pool
optimum ``ES_pool``, would ceiling.py's oracle-ceiling medians move?
-> ``out/solver_substitution.csv``. No new captures, no solver, no
model loads: it reads the full-key solver CSVs (``out/solver_misocp.csv``, ``out/solver_manifest.csv``,
both from full_key_solver.py) and the four 20-document measurement runs, and re-reduces their per-instance
records.

THE PROBLEM. ceiling.py reports, per (family, budget), the median CLOSABLE SHARE 1 - ES_pool/es_mass and the
balancing gap kappa_bal = es_bal/ES_pool over the WHOLE population of head-row instances. ES_pool is
the exact optimum over a RESTRICTED candidate pool, so ES_pool >= ES_true (best_subset): every one of
those numbers is one-sided. The full-key solver (App. B.2) addresses exactly that gap by MISOCP on a
stratified sample of 960 instances; in the paper's run it solved 939, and on 46 of them it found a real
subset materially better than the pool optimum (es_misocp_hi/es_pool <= 0.99). This panel asks: HOW FAR
could the population medians move if the whole population were re-scored against the true optimum?

THE ARGUMENT (three steps; the report prints each).

  A. CONCENTRATION. The manifest is stratified uniformly over the within-(family,budget) dropped-mass
     DECILES, so the observed improvement count k/n estimates the improvement rate in the ELIGIBLE
     population (es_mass > 0 and ES_pool > 0 -- the rows full_key_solver deems certifiable). Its Wilson 95% upper
     bound f_hi is the per-budget headroom of record. A CONSERVATIVE variant f_hi_cons additionally
     charges every UNSOLVED manifest row as if it had been an improvement.

  B. PAIRED SUBSTITUTION on the solved manifest itself: for each solved instance, swap es_pool ->
     es_misocp_hi and recompute both statistics,

         closable = 1 - es/es_mass        (rises when es falls)
         kappa_bal = es_bal/es            (rises when es falls)

     Since es_misocp_hi <= es_pool, substitution is MONOTONE UPWARD in both. The paired medians
     before/after on the sample bound the size of the per-instance effect; the improved-only block
     bounds its worst case.

  C. POPULATION BOUND by the quantile-shift lemma. THE MATHEMATICAL FACT: if the values of at most a
     fraction f of a sample are RAISED (and none lowered), the sample median cannot fall, and cannot
     rise above the OLD (0.5 + f)-quantile. [Proof: after the change at least ceil(n/2) of the
     original values at or below the old median are still at or below their own new values, so the
     median cannot fall; and at most fn values moved, so at least the original (0.5+f)-quantile still
     dominates half the sample from above.] Hence, WITHOUT solving a single further instance, the
     post-substitution population median of either statistic is pinned inside

         [ Q_old(0.5) , Q_old(0.5 + f_hi) ]                        (and [.., Q_old(0.5+f_hi_cons)])

     evaluated on the FULL population of every 20-document family. Both statistics move upward
     under substitution (step B), so this is the correct one-sided bracket for both.

  D. rho0 := P(kappa_bal <= 1 + 1e-9), the share of instances where BALANCING EXACTLY ATTAINS the
     pool optimum. In the worst case every improved instance is drawn from that atom, so the median
     kappa_bal provably stays exactly 1.00 iff rho0 - f > 0.5. The panel reports the margin
     rho0 - 0.5 - f_hi per (family, budget) and flags any cell where it is <= 0.

CONVENTIONS (inherited verbatim, so the panel is directly comparable to ceiling.py's out/ceiling.csv).
  * closable share == ceiling.instance_from_record's ``closure_oracle``: 1 - ES/es_mass, with the
    DEGENERATE branch es_mass <= 0 contributing closure 0.0 and STILL BEING COUNTED in n.
  * quantiles are the linear-interpolation ``quantile`` of ceiling.py / full_key_solver.py over the FINITE values.
  * kappa_bal is the recorded per-record field (== es_bal/ES exactly where ES > 0; +inf on the
    degenerate ES == 0 rows, which the quantile convention therefore drops).
  * float format %.6g, explicit header, '\\n' line endings.
  * D is a hard CONSISTENCY GATE: the recomputed per-(family,budget) median closable share must
    reproduce ``out/ceiling.csv``'s ``med_closure_oracle`` to 1e-4 absolute, else FAIL.

PROVENANCE (explicit paths -- NEVER glob runs/heads_*: runs/heads_diverse reports the same model key
'Qwen/Qwen2.5-1.5B' as the prose run, so the two would collide). The four
20-document families, i.e. exactly full_key_solver.PROVENANCE_20DOC. Deterministic: no RNG anywhere (the
Wilson interval is closed-form; every quantile is an order statistic). One raw blob resident at a
time; the per-family arrays that survive are float64 vectors, not dicts of records.

Usage:
    python code/solver_substitution.py                          # -> out/solver_substitution.csv + printed report
    python code/solver_substitution.py --out out/solver_substitution.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import paths
import provenance
import jsonio

# --------------------------------------------------------------------------- registered constants
BUDGETS = (4, 8, 16, 32)                                # deployment budgets of record
POOLED = "POOLED"
IMPROVE_TOL = 0.99                                      # improved iff es_misocp_hi/es_pool <= this
KAPPA_GATE = 1.11                                       # "balancing materially beaten" threshold
RHO_TOL = 1e-9                                          # kappa_bal <= 1 + RHO_TOL == exact attainment
Z95 = 1.959963984540054                                 # Phi^{-1}(0.975); Wilson 95%
# es_pool vs the record's ES. solver_misocp.csv stores es_pool through the suite's %.6g formatter, so the
# STRONGEST attainable check is the string identity '%.6g' % ES == the CSV field (asserted below, and
# it holds for all 939 rows). Numerically that permits a half-ulp at 6 significant digits, i.e. up to
# 5e-6 RELATIVE when the mantissa starts at 1.0 -- so a nominal 1e-6 tolerance is unattainable BY
# CONSTRUCTION and is reported as a diagnostic only, not enforced.
JOIN_RTOL = 5e-6                                        # enforced: %.6g half-ulp
JOIN_RTOL_NOMINAL = 1e-6                                # reported: the nominal ask
GATE_TOL = 1e-4                                         # ceiling consistency gate, absolute
# The fixed sensitivity grid of substitution fractions for the quantile-shift lemma (step C).
F_GRID = (0.009, 0.016, 0.031, 0.034, 0.066, 0.154, 0.206)

# model -> run directory, relative to paths.RUNS (jsonio resolves .json vs .json.gz transparently).
# Copied VERBATIM from full_key_solver.PROVENANCE_20DOC. Explicit paths only (see the docstring hazard).
PROVENANCE_20DOC: Tuple[Tuple[str, str], ...] = (
    ("Qwen/Qwen2.5-1.5B",       "heads20_Qwen_Qwen2.5-1.5B"),
    ("meta-llama/Llama-3.2-1B", "heads20_meta-llama_Llama-3.2-1B"),
    ("Qwen/Qwen3-1.7B",         "heads20_Qwen_Qwen3-1.7B"),
    ("allenai/OLMo-2-0425-1B",  "heads20_allenai_OLMo-2-0425-1B"),
)


# --------------------------------------------------------------------------- generic helpers
def _short(model: str) -> str:
    """Family label = trailing path component."""
    return model.split("/")[-1]


def _fmt(x) -> str:
    """CSV float format shared across the suite: %.6g, explicit inf/nan, passthrough str/int/bool, ''=None."""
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
    """Explicit-header CSV, '\\n'-terminated, %.6g floats (byte-stable across runs)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(_fmt(r.get(c)) for c in cols) + "\n")


def quantile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile over finite values; nan if empty."""
    ys = sorted(float(x) for x in xs if x is not None and isinstance(x, (int, float))
                and math.isfinite(x))
    if not ys:
        return float("nan")
    pos = q * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def quantile_sorted(ys: np.ndarray, q: float) -> float:
    """The SAME linear-interpolation rule on an already-sorted, all-finite float64 vector (the
    population arrays are ~2e5 long per cell, so they are sorted once and queried many times)."""
    n = int(ys.size)
    if n == 0:
        return float("nan")
    q = min(1.0, max(0.0, float(q)))
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, n - 1)
    return float(ys[lo] + (pos - lo) * (ys[hi] - ys[lo]))


def wilson(k: int, n: int, z: float = Z95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (closed form; no RNG, no continuity fudge)."""
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1.0 + z * z / n
    ctr = (p + z * z / (2.0 * n)) / den
    hw = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return max(0.0, ctr - hw), min(1.0, ctr + hw)


def _key(r: dict) -> Tuple[str, int, int, int, int, int]:
    """The join key of record: (family, example, layer, head, row, s)."""
    return (r["family"], int(r["example"]), int(r["layer"]), int(r["head"]), int(r["row"]),
            int(r["s"]))


# --------------------------------------------------------------------------- input CSVs
def load_misocp(path: str) -> List[dict]:
    """out/solver_misocp.csv -> one dict per SOLVED instance, floats parsed, ``improved`` RECOMPUTED
    from the panel's own definition (es_pool > 0 and es_misocp_hi/es_pool <= IMPROVE_TOL). The CSV's
    own ``improved`` column uses the solver's any-tightening flag (492/939 rows, mostly numerical
    noise at the 1e-9 level) and is deliberately NOT used."""
    out: List[dict] = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            es_pool = float(r["es_pool"])
            es_hi = float(r["es_misocp_hi"])
            ratio = (es_hi / es_pool) if es_pool > 0.0 else float("nan")
            out.append({
                "model": r["model"], "family": r["family"],
                "example": int(r["example"]), "layer": int(r["layer"]), "head": int(r["head"]),
                "row": int(r["row"]), "s": int(r["s"]), "N": int(r["N"]),
                "es_pool": es_pool, "es_pool_str": r["es_pool"],
                "es_mass": float(r["es_mass"]), "es_misocp_hi": es_hi,
                "es_misocp_lo": float(r["es_misocp_lo"]),
                "certified": int(float(r["certified"])), "status": r["status"],
                "ratio": ratio,
                "improved": bool(es_pool > 0.0 and ratio <= IMPROVE_TOL),
            })
    return out


def load_manifest(path: str) -> List[dict]:
    """out/solver_manifest.csv -> one dict per SAMPLED instance (the 960-row stratified manifest)."""
    out: List[dict] = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.append({
                "model": r["model"], "family": r["family"],
                "example": int(r["example"]), "layer": int(r["layer"]), "head": int(r["head"]),
                "row": int(r["row"]), "s": int(r["s"]),
                "es_pool": float(r["es_pool"]), "es_mass": float(r["es_mass"]),
            })
    return out


def load_ceiling(path: str) -> Dict[Tuple[str, int], float]:
    """out/ceiling.csv -> {(family, s): med_closure_oracle}, per-family rows of the non-large models only."""
    out: Dict[Tuple[str, int], float] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["family"] == POOLED or int(float(r["is_large"])):
                continue
            out[(r["family"], int(r["s"]))] = float(r["med_closure_oracle"])
    return out


# --------------------------------------------------------------------------- family extraction
def scan_family(rundir: str, model: str, want: set) -> Dict:
    """ONE pass over one measurement blob: the per-budget POPULATION vectors plus the per-instance lookup
    restricted to ``want`` (the manifest keys). The raw blob is dropped before returning -- never
    hold two parsed blobs at once (the largest is ~250k records).

    Population vectors, per budget s:
      closable[s]  -- 1 - ES/es_mass with ceiling.py's degenerate branch (es_mass <= 0 -> 0.0, still counted)
      kbal[s]      -- the recorded kappa_bal (finite filtering is left to the quantile convention)
    plus the degenerate counts the report needs to state the conservatism of applying an
    eligible-population rate f to the FULL population.
    """
    family = _short(model)
    path = jsonio.resolve_run_json(os.path.join(paths.RUNS, rundir, "heads.json"))
    blob = jsonio.load_json(path)
    rep_model = (blob.get("report", {}) or {}).get("model")
    if rep_model != model:
        raise SystemExit(f"provenance mismatch: {path} reports model {rep_model!r}, expected "
                         f"{model!r} (a colliding model key, e.g. heads_diverse? -- use explicit paths only)")

    clo: Dict[int, List[float]] = {s: [] for s in BUDGETS}
    kbl: Dict[int, List[float]] = {s: [] for s in BUDGETS}
    n_zero_mass = {s: 0 for s in BUDGETS}                # es_mass <= 0 (ceiling.py's degenerate branch)
    n_zero_es = {s: 0 for s in BUDGETS}                  # ES <= 0 (full_key_solver-ineligible)
    n_kbal_nonfinite = {s: 0 for s in BUDGETS}           # dropped by the quantile convention
    lookup: Dict[Tuple[str, int, int, int, int, int], dict] = {}

    for r in blob.get("records", []):
        s = r.get("s")
        if s not in clo:
            continue
        es_mass = float(r["es_mass"])
        ES = float(r["ES"])
        es_bal = float(r["es_bal"])
        kb = float(r["kappa_bal"])
        clo[s].append(0.0 if es_mass <= 0.0 else 1.0 - ES / es_mass)
        kbl[s].append(kb)
        if es_mass <= 0.0:
            n_zero_mass[s] += 1
        if ES <= 0.0:
            n_zero_es[s] += 1
        if not math.isfinite(kb):
            n_kbal_nonfinite[s] += 1
        k = (family, int(r["example"]), int(r["layer"]), int(r["head"]), int(r["row"]), int(s))
        if k in want:
            lookup[k] = {"ES": ES, "es_mass": es_mass, "es_bal": es_bal, "kappa_bal": kb}

    del blob
    out = {
        "family": family, "model": model, "path": path, "lookup": lookup,
        "closable": {s: np.sort(np.asarray(clo[s], dtype=np.float64)) for s in BUDGETS},
        "kbal": {}, "n": {s: len(clo[s]) for s in BUDGETS},
        "n_zero_mass": n_zero_mass, "n_zero_es": n_zero_es,
        "n_kbal_nonfinite": n_kbal_nonfinite,
    }
    for s in BUDGETS:                                   # quantile convention: finite values only
        v = np.asarray(kbl[s], dtype=np.float64)
        out["kbal"][s] = np.sort(v[np.isfinite(v)])
    out["rho0"] = {s: int(np.count_nonzero(out["kbal"][s] <= 1.0 + RHO_TOL)) for s in BUDGETS}
    return out


# --------------------------------------------------------------------------- A. concentration
def improvement_cells(solved: List[dict], manifest: List[dict], families: Sequence[str]
                      ) -> Dict[Tuple[str, int], dict]:
    """{(family|POOLED, s): counts + Wilson bounds}. ``n`` counts SOLVED instances (the denominator
    of the improvement rate); ``n_manifest``/``n_unsolved`` carry the conservative variant."""
    solved_keys = {_key(r) for r in solved}
    cells: Dict[Tuple[str, int], dict] = {}
    scopes = list(families) + [POOLED]
    for fam in scopes:
        for s in BUDGETS:
            cells[(fam, s)] = {"family": fam, "s": s, "n": 0, "k": 0, "n_manifest": 0,
                               "n_unsolved": 0, "ratios": []}
    for r in solved:
        for fam in (r["family"], POOLED):
            c = cells[(fam, r["s"])]
            c["n"] += 1
            if r["improved"]:
                c["k"] += 1
                c["ratios"].append(r["ratio"])
    for r in manifest:
        miss = _key(r) not in solved_keys
        for fam in (r["family"], POOLED):
            c = cells[(fam, r["s"])]
            c["n_manifest"] += 1
            if miss:
                c["n_unsolved"] += 1
    for c in cells.values():
        lo, hi = wilson(c["k"], c["n"])
        c["rate"] = (c["k"] / c["n"]) if c["n"] else float("nan")
        c["f_lo"], c["f_hi"] = lo, hi
        _, hic = wilson(c["k"] + c["n_unsolved"], c["n_manifest"])
        c["f_hi_cons"] = hic
        c["rate_cons"] = ((c["k"] + c["n_unsolved"]) / c["n_manifest"]) if c["n_manifest"] else float("nan")
    return cells


# --------------------------------------------------------------------------- B. paired substitution
def pair_instances(solved: List[dict], lookup: Dict) -> Tuple[List[dict], Dict]:
    """Join every solved instance to its measurement record and build the paired before/after quantities.
    Aborts if the join is not 100%; records (does not silently fix) the numerical anomalies."""
    paired: List[dict] = []
    anom = {"join_miss": [], "es_pool_mismatch": [], "es_pool_str_mismatch": [],
            "es_pool_over_nominal": 0, "hi_zero": [], "hi_gt_pool": [],
            "hi_gt_pool_improved": 0, "max_hi_over_pool_rel": 0.0, "max_es_pool_rel_dev": 0.0}
    for r in solved:
        k = _key(r)
        rec = lookup.get(k)
        if rec is None:
            anom["join_miss"].append(k)
            continue
        ES = rec["ES"]
        if ("%.6g" % ES) != r["es_pool_str"]:            # the exact, strongest form of the check
            anom["es_pool_str_mismatch"].append((k, "%.17g" % ES, r["es_pool_str"]))
        dev = abs(r["es_pool"] - ES) / max(abs(ES), 1e-300)
        anom["max_es_pool_rel_dev"] = max(anom["max_es_pool_rel_dev"], dev)
        if dev > JOIN_RTOL_NOMINAL:
            anom["es_pool_over_nominal"] += 1
        if dev > JOIN_RTOL:
            anom["es_pool_mismatch"].append((k, r["es_pool"], ES))
        es_mass = rec["es_mass"]
        es_bal = rec["es_bal"]
        hi = r["es_misocp_hi"]
        if hi > r["es_pool"]:
            anom["hi_gt_pool"].append((k, r["status"], hi / r["es_pool"] - 1.0))
            anom["max_hi_over_pool_rel"] = max(anom["max_hi_over_pool_rel"], hi / r["es_pool"] - 1.0)
            anom["hi_gt_pool_improved"] += int(bool(r["improved"]))
        if hi <= 0.0:
            anom["hi_zero"].append((k, bool(r["improved"])))
        paired.append({
            "family": r["family"], "s": r["s"], "improved": r["improved"], "ratio": r["ratio"],
            "closable_pool": 1.0 - r["es_pool"] / es_mass if es_mass > 0.0 else 0.0,
            "closable_solver": 1.0 - hi / es_mass if es_mass > 0.0 else 0.0,
            "kbal_pool": es_bal / r["es_pool"] if r["es_pool"] > 0.0 else float("inf"),
            "kbal_solver": es_bal / hi if hi > 0.0 else float("inf"),
        })
    if anom["join_miss"]:
        raise SystemExit(f"solver_substitution: {len(anom['join_miss'])} solved rows failed to join the 20-document "
                         f"records (first: {anom['join_miss'][0]}) -- provenance mismatch")
    if anom["es_pool_str_mismatch"]:
        raise SystemExit(f"solver_substitution: {len(anom['es_pool_str_mismatch'])} rows where "
                         f"'%.6g' % ES != the CSV's es_pool field (first: "
                         f"{anom['es_pool_str_mismatch'][0]}) -- solver_misocp.csv is not the "
                         f"certification of THESE records")
    if anom["es_pool_mismatch"]:
        raise SystemExit(f"solver_substitution: {len(anom['es_pool_mismatch'])} rows exceed the enforced "
                         f"{JOIN_RTOL:g} relative es_pool/ES tolerance (first: "
                         f"{anom['es_pool_mismatch'][0]})")
    return paired, anom


def paired_block(rows: List[dict]) -> dict:
    """The before/after medians and material-loss fractions over one group of paired instances."""
    n = len(rows)
    if not n:
        return {"n": 0}
    cp = [r["closable_pool"] for r in rows]
    cs = [r["closable_solver"] for r in rows]
    kp = [r["kbal_pool"] for r in rows]
    ks = [r["kbal_solver"] for r in rows]
    return {
        "n": n,
        "med_closable_pool": quantile(cp, 0.5), "med_closable_solver": quantile(cs, 0.5),
        "med_kbal_pool": quantile(kp, 0.5), "med_kbal_solver": quantile(ks, 0.5),
        "frac_kbal_gt111_pool": sum(1 for v in kp if v > KAPPA_GATE) / n,
        "frac_kbal_gt111_solver": sum(1 for v in ks if v > KAPPA_GATE) / n,
        "n_kbal_solver_inf": sum(1 for v in ks if not math.isfinite(v)),
    }


# --------------------------------------------------------------------------- CSV schema
CSV_COLS = [
    "scope", "family", "s", "n", "n_improved", "rate", "f_hi", "f_hi_cons",
    "med_closable_pool", "med_closable_solver", "med_kbal_pool", "med_kbal_solver",
    "frac_kbal_gt111_pool", "frac_kbal_gt111_solver",
    "q50_closable", "q50f_closable", "q50fc_closable",
    "q50_kbal", "q50f_kbal", "q50fc_kbal", "rho0", "rho0_margin",
]


# --------------------------------------------------------------------------- driver
def build(misocp_path: str, manifest_path: str, ceiling_path: str) -> Tuple[List[dict], Dict]:
    """Load -> A/B/C/D -> (csv rows, everything the report prints)."""
    solved = load_misocp(misocp_path)
    manifest = load_manifest(manifest_path)
    ceiling = load_ceiling(ceiling_path)
    families = [_short(m) for m, _ in PROVENANCE_20DOC]

    # ---- A. concentration ------------------------------------------------------------------
    cells = improvement_cells(solved, manifest, families)
    ratios_all = sorted(r["ratio"] for r in solved if r["improved"])
    ratios_32 = sorted(r["ratio"] for r in solved if r["improved"] and r["s"] == 32)

    # ---- population scan (one blob at a time) + B's lookup ---------------------------------
    want = {_key(r) for r in solved} | {_key(r) for r in manifest}
    fam_data: Dict[str, Dict] = {}
    lookup: Dict = {}
    for model, rundir in PROVENANCE_20DOC:
        fd = scan_family(rundir, model, want)
        lookup.update(fd.pop("lookup"))
        fam_data[fd["family"]] = fd

    # ---- B. paired substitution ------------------------------------------------------------
    paired, anom = pair_instances(solved, lookup)
    man_blocks: Dict[Tuple[str, int], dict] = {}
    for fam in families + [POOLED]:
        for s in BUDGETS:
            grp = [r for r in paired if r["s"] == s and (fam == POOLED or r["family"] == fam)]
            man_blocks[(fam, s)] = paired_block(grp)
    imp = [r for r in paired if r["improved"]]
    imp_block = {
        "n": len(imp),
        "med_kbal_solver": quantile([r["kbal_solver"] for r in imp], 0.5),
        "max_kbal_solver": max((r["kbal_solver"] for r in imp), default=float("nan")),
        "med_kbal_pool": quantile([r["kbal_pool"] for r in imp], 0.5),
        "med_dclosable": quantile([r["closable_solver"] - r["closable_pool"] for r in imp], 0.5),
        "max_dclosable": max((r["closable_solver"] - r["closable_pool"] for r in imp),
                             default=float("nan")),
    }

    # ---- C. population bounds --------------------------------------------------------------
    # The shift fraction applied to a POPULATION cell is the BUDGET-level (pooled-over-families)
    # Wilson upper: the per-family manifest cell is only 60 rows, far too thin to bound a rate.
    f_by_s = {s: cells[(POOLED, s)]["f_hi"] for s in BUDGETS}
    fc_by_s = {s: cells[(POOLED, s)]["f_hi_cons"] for s in BUDGETS}

    pop: Dict[Tuple[str, int], dict] = {}
    pooled_clo: Dict[int, np.ndarray] = {}
    pooled_kbl: Dict[int, np.ndarray] = {}
    for s in BUDGETS:
        pooled_clo[s] = np.sort(np.concatenate([fam_data[f]["closable"][s] for f in families]))
        pooled_kbl[s] = np.sort(np.concatenate([fam_data[f]["kbal"][s] for f in families]))
    for fam in families + [POOLED]:
        for s in BUDGETS:
            if fam == POOLED:
                clo, kbl = pooled_clo[s], pooled_kbl[s]
                n_all = sum(fam_data[f]["n"][s] for f in families)
                n_rho = sum(fam_data[f]["rho0"][s] for f in families)
                n_zm = sum(fam_data[f]["n_zero_mass"][s] for f in families)
                n_ze = sum(fam_data[f]["n_zero_es"][s] for f in families)
            else:
                fd = fam_data[fam]
                clo, kbl = fd["closable"][s], fd["kbal"][s]
                n_all, n_rho = fd["n"][s], fd["rho0"][s]
                n_zm, n_ze = fd["n_zero_mass"][s], fd["n_zero_es"][s]
            f, fc = f_by_s[s], fc_by_s[s]
            rho0 = n_rho / n_all if n_all else float("nan")
            pop[(fam, s)] = {
                "n": n_all, "n_kbal": int(kbl.size), "n_zero_mass": n_zm, "n_zero_es": n_ze,
                "f_hi": f, "f_hi_cons": fc, "rho0": rho0, "rho0_margin": rho0 - 0.5 - f,
                "rho0_margin_own": rho0 - 0.5 - cells[(fam, s)]["f_hi"],
                "q50_closable": quantile_sorted(clo, 0.5),
                "q50f_closable": quantile_sorted(clo, 0.5 + f),
                "q50fc_closable": quantile_sorted(clo, 0.5 + fc),
                "q50_kbal": quantile_sorted(kbl, 0.5),
                "q50f_kbal": quantile_sorted(kbl, 0.5 + f),
                "q50fc_kbal": quantile_sorted(kbl, 0.5 + fc),
                "grid_closable": [quantile_sorted(clo, 0.5 + g) for g in F_GRID],
                "grid_kbal": [quantile_sorted(kbl, 0.5 + g) for g in F_GRID],
            }

    # ---- D. consistency gate ---------------------------------------------------------------
    gate: List[dict] = []
    for fam in families:
        for s in BUDGETS:
            mine = pop[(fam, s)]["q50_closable"]
            ref = ceiling.get((fam, s), float("nan"))
            d = abs(mine - ref)
            gate.append({"family": fam, "s": s, "n": pop[(fam, s)]["n"], "mine": mine,
                         "ceiling": ref, "diff": d, "pass": bool(d <= GATE_TOL)})

    # ---- CSV rows --------------------------------------------------------------------------
    rows: List[dict] = []
    for fam in families + [POOLED]:
        for s in BUDGETS:
            c, b = cells[(fam, s)], man_blocks[(fam, s)]
            rows.append({
                "scope": "manifest", "family": fam, "s": s, "n": c["n"], "n_improved": c["k"],
                "rate": c["rate"], "f_hi": c["f_hi"], "f_hi_cons": c["f_hi_cons"],
                "med_closable_pool": b.get("med_closable_pool"),
                "med_closable_solver": b.get("med_closable_solver"),
                "med_kbal_pool": b.get("med_kbal_pool"),
                "med_kbal_solver": b.get("med_kbal_solver"),
                "frac_kbal_gt111_pool": b.get("frac_kbal_gt111_pool"),
                "frac_kbal_gt111_solver": b.get("frac_kbal_gt111_solver"),
            })
    for fam in families + [POOLED]:
        for s in BUDGETS:
            p = pop[(fam, s)]
            rows.append({
                "scope": "population", "family": fam, "s": s, "n": p["n"],
                "f_hi": p["f_hi"], "f_hi_cons": p["f_hi_cons"],
                "q50_closable": p["q50_closable"], "q50f_closable": p["q50f_closable"],
                "q50fc_closable": p["q50fc_closable"],
                "q50_kbal": p["q50_kbal"], "q50f_kbal": p["q50f_kbal"],
                "q50fc_kbal": p["q50fc_kbal"],
                "rho0": p["rho0"], "rho0_margin": p["rho0_margin"],
            })

    meta = {
        "families": families, "cells": cells, "man_blocks": man_blocks, "imp_block": imp_block,
        "pop": pop, "gate": gate, "anom": anom, "fam_data": fam_data,
        "ratios_all": ratios_all, "ratios_32": ratios_32,
        "n_solved": len(solved), "n_manifest": len(manifest),
        "n_improved": sum(1 for r in solved if r["improved"]),
        "f_by_s": f_by_s, "fc_by_s": fc_by_s,
        "paths": {"misocp": misocp_path, "manifest": manifest_path, "ceiling": ceiling_path},
    }
    return rows, meta


# --------------------------------------------------------------------------- report
def _g(v, spec="%.4f"):
    """Format a possibly-None/nan scalar for the fixed-width report tables."""
    if v is None:
        return "-"
    try:
        if isinstance(v, float) and math.isnan(v):
            return "nan"
        return spec % v
    except (TypeError, ValueError):
        return str(v)


def report(rows: List[dict], meta: Dict) -> None:
    fams = meta["families"]
    cells, pop, blocks = meta["cells"], meta["pop"], meta["man_blocks"]

    print("=== full-key solver substitution-robustness panel -- acceptance report ===")
    print("-- provenance (explicit paths; heads_diverse deliberately excluded) --")
    for f in fams:
        fd = meta["fam_data"][f]
        print(f"  {f:16s} n/budget={'/'.join(str(fd['n'][s]) for s in BUDGETS):<32} {fd['path']}")
    n_pop = {s: sum(meta['fam_data'][f]['n'][s] for f in fams) for s in BUDGETS}
    print(f"  POOLED population n/budget: {'/'.join(str(n_pop[s]) for s in BUDGETS)}   "
          f"(total {sum(n_pop.values())} records)")
    print(f"  certification: {meta['paths']['misocp']} ({meta['n_solved']} solved) vs "
          f"{meta['paths']['manifest']} ({meta['n_manifest']} sampled)")
    print(f"  improved := es_pool > 0 and es_misocp_hi/es_pool <= {IMPROVE_TOL}  -> "
          f"{meta['n_improved']} instances")

    # ------------------------------------------------------------------ A
    print("")
    print("-- A. improvement concentration (rate that the pool optimum is NOT the true optimum) --")
    print("   the manifest is uniform over within-(family,budget) dropped-mass deciles, so k/n")
    print("   estimates the rate in the ELIGIBLE population (es_mass>0 and ES_pool>0).")
    print(f"  {'family':16s} {'s':>3} {'n_solved':>9} {'k_impr':>7} {'rate':>8} {'lo95':>8} "
          f"{'f_hi':>8} {'n_man':>6} {'unsolv':>7} {'f_hi_cons':>10}")
    for fam in fams + [POOLED]:
        for s in BUDGETS:
            c = cells[(fam, s)]
            print(f"  {fam:16s} {s:>3} {c['n']:>9} {c['k']:>7} {c['rate']:>8.4f} "
                  f"{c['f_lo']:>8.4f} {c['f_hi']:>8.4f} {c['n_manifest']:>6} "
                  f"{c['n_unsolved']:>7} {c['f_hi_cons']:>10.4f}")
        if fam != POOLED:
            print("")
    ra, r32 = meta["ratios_all"], meta["ratios_32"]
    print(f"  improvement ratio es_misocp_hi/es_pool over the {len(ra)} improved instances: "
          f"min={_g(ra[0], '%.6f')} median={_g(quantile(ra, 0.5), '%.6f')} "
          f"max={_g(ra[-1], '%.6f')}")
    print(f"  ... restricted to s=32 ({len(r32)} instances):                          "
          f"min={_g(r32[0], '%.6f')} median={_g(quantile(r32, 0.5), '%.6f')} "
          f"max={_g(r32[-1], '%.6f')}")

    # ------------------------------------------------------------------ B
    print("")
    print("-- B. manifest-level PAIRED substitution (es_pool -> es_misocp_hi on the same instance) --")
    print("   closable = 1 - es/es_mass (rises when es falls); kappa_bal = es_bal/es (rises too).")
    print("   CAVEAT: the manifest is UNIFORM over dropped-mass deciles, so these medians/fractions")
    print("   size the per-instance EFFECT; they are not population estimates (that is section C).")
    print(f"  {'scope':22s} {'s':>3} {'n':>5} {'med closable':>25} {'med kappa_bal':>29} "
          f"{'frac kbal>1.11':>20}")
    print(f"  {'':22s} {'':>3} {'':>5} {'pool -> solver':>25} {'pool -> solver':>29} "
          f"{'pool -> solver':>20}")

    def _brow(label, s, b):
        print(f"  {label:22s} {s:>3} {b['n']:>5} "
              f"{_g(b['med_closable_pool'], '%.5f') + ' -> ' + _g(b['med_closable_solver'], '%.5f'):>25} "
              f"{_g(b['med_kbal_pool'], '%.7f') + ' -> ' + _g(b['med_kbal_solver'], '%.7f'):>29} "
              f"{_g(b['frac_kbal_gt111_pool'], '%.4f') + ' -> ' + _g(b['frac_kbal_gt111_solver'], '%.4f'):>20}")

    for s in BUDGETS:
        _brow("POOLED (4 families)", s, blocks[(POOLED, s)])
    print("")
    for fam in fams:
        _brow(fam, 32, blocks[(fam, 32)])
    ib = meta["imp_block"]
    print("")
    print(f"  over the {ib['n']} IMPROVED instances only:")
    print(f"    kappa_bal(solver):            median={_g(ib['med_kbal_solver'], '%.5f')}  "
          f"max={_g(ib['max_kbal_solver'], '%.5f')}   (pool-side median {_g(ib['med_kbal_pool'], '%.5f')})")
    print(f"    closable_solver - closable_pool: median={_g(ib['med_dclosable'], '%.5f')}  "
          f"max={_g(ib['max_dclosable'], '%.5f')}")
    n_inf = sum(b.get("n_kbal_solver_inf", 0) for b in
                (blocks[(POOLED, s)] for s in BUDGETS))
    print(f"    es_misocp_hi == 0 (kappa_bal(solver) := +inf): {n_inf} instance(s)")

    # ------------------------------------------------------------------ C
    print("")
    print("-- C. POPULATION robustness bounds via the quantile-shift lemma --")
    print("   FACT: if the values of at most a fraction f of a sample are RAISED and none lowered,")
    print("   the sample median cannot fall, and cannot rise above the OLD (0.5+f)-quantile. Both")
    print("   statistics move UP under substitution (es_misocp_hi <= es_pool), so the post-")
    print("   substitution population median lies in [Q(0.5), Q(0.5+f)].")
    print("   Applying an ELIGIBLE-population rate f to the FULL population is conservative: the")
    print("   ineligible rows (es_mass<=0 / ES_pool<=0) cannot be improved at all.")
    for stat, lbl in (("closable", "closable share  1 - ES/es_mass"),
                      ("kbal", "kappa_bal  es_bal/ES_pool")):
        print("")
        print(f"  [{lbl}] POOLED over the 4 families, quantile-shift sensitivity grid")
        head = (f"  {'s':>3} {'n':>8} {'Q(0.5)':>10} " +
                " ".join(f"{'+%.3f' % g:>10}" for g in F_GRID) +
                f" {'+f_hi':>10} {'+f_cons':>10}")
        print(head)
        for s in BUDGETS:
            p = pop[(POOLED, s)]
            nn = p["n"] if stat == "closable" else p["n_kbal"]
            print(f"  {s:>3} {nn:>8} {_g(p['q50_' + stat], '%.6f'):>10} " +
                  " ".join(f"{_g(v, '%.6f'):>10}" for v in p["grid_" + stat]) +
                  f" {_g(p['q50f_' + stat], '%.6f'):>10} {_g(p['q50fc_' + stat], '%.6f'):>10}")
        print(f"       (f_hi per budget: " +
              ", ".join(f"s={s}:{meta['f_by_s'][s]:.4f}" for s in BUDGETS) +
              " | f_hi_cons: " +
              ", ".join(f"s={s}:{meta['fc_by_s'][s]:.4f}" for s in BUDGETS) + ")")

    print("")
    print("  per-family population medians and their worst-case shifted values")
    print(f"  {'family':16s} {'s':>3} {'n':>8} {'clo Q(.5)':>11} {'clo Q(.5+f)':>12} "
          f"{'clo Q(.5+fc)':>13} {'kb Q(.5)':>10} {'kb Q(.5+f)':>11} {'kb Q(.5+fc)':>12}")
    for fam in fams + [POOLED]:
        for s in BUDGETS:
            p = pop[(fam, s)]
            print(f"  {fam:16s} {s:>3} {p['n']:>8} {_g(p['q50_closable'], '%.6f'):>11} "
                  f"{_g(p['q50f_closable'], '%.6f'):>12} {_g(p['q50fc_closable'], '%.6f'):>13} "
                  f"{_g(p['q50_kbal'], '%.6f'):>10} {_g(p['q50f_kbal'], '%.6f'):>11} "
                  f"{_g(p['q50fc_kbal'], '%.6f'):>12}")

    print("")
    print("  rho0 = P(kappa_bal <= 1 + 1e-9): balancing EXACTLY attains the pool optimum.")
    print("  Worst case (every improved instance drawn from that atom) the median kappa_bal stays")
    print("  exactly 1.00 iff rho0 - f > 0.5, i.e. iff the margin below is > 0.")
    print(f"  {'family':16s} {'s':>3} {'n':>8} {'n_kbal_fin':>11} {'rho0':>8} {'f_hi':>8} "
          f"{'margin':>9} {'flag':>6}")
    flagged = []
    for fam in fams + [POOLED]:
        for s in BUDGETS:
            p = pop[(fam, s)]
            ok = p["rho0_margin"] > 0.0
            if fam != POOLED and not ok:
                flagged.append((fam, s, p["rho0_margin"]))
            print(f"  {fam:16s} {s:>3} {p['n']:>8} {p['n_kbal']:>11} {p['rho0']:>8.4f} "
                  f"{p['f_hi']:>8.4f} {p['rho0_margin']:>9.4f} {'ok' if ok else 'FLAG':>6}")
    if flagged:
        print("  FLAGGED cells (rho0 - f_hi <= 0.5): " +
              ", ".join(f"{f}/s={s} (margin {m:+.4f})" for f, s, m in flagged))
    else:
        print("  FLAGGED cells (rho0 - f_hi <= 0.5): none")
    own = min((pop[(f, s)]["rho0_margin_own"], f, s) for f in fams for s in BUDGETS)
    print(f"  cross-check with each cell's OWN family-level f_hi instead of the budget-level one: "
          f"min margin {own[0]:+.4f} at {own[1]}/s={own[2]}")

    # ------------------------------------------------------------------ D
    print("")
    print("-- D. CONSISTENCY GATE: recomputed median closable share vs ceiling.csv --")
    print(f"  {'family':16s} {'s':>3} {'n':>8} {'recomputed':>12} {'ceiling med_closure_oracle':>22} "
          f"{'|diff|':>10} {'verdict':>8}")
    for g in meta["gate"]:
        print(f"  {g['family']:16s} {g['s']:>3} {g['n']:>8} {_g(g['mine'], '%.9f'):>12} "
              f"{_g(g['ceiling'], '%.9f'):>22} {_g(g['diff'], '%.2e'):>10} "
              f"{'PASS' if g['pass'] else 'FAIL':>8}")
    n_pass = sum(1 for g in meta["gate"] if g["pass"])
    max_d = max((g["diff"] for g in meta["gate"]), default=float("nan"))
    print(f"  gate: {n_pass}/{len(meta['gate'])} cells within {GATE_TOL:g} absolute; "
          f"max |diff| = {max_d:.3e} "
          f"({'PASS' if n_pass == len(meta['gate']) else 'FAIL'})")

    # ------------------------------------------------------------------ anomalies
    a = meta["anom"]
    print("")
    print("-- anomalies --")
    print(f"  join misses (solved rows without a measurement record): {len(a['join_miss'])}  "
          f"(join is {meta['n_solved'] - len(a['join_miss'])}/{meta['n_solved']} = 100%)")
    print(f"  '%.6g' % ES != the CSV's es_pool field: {len(a['es_pool_str_mismatch'])} "
          f"(exact string identity holds on every solved row)")
    print(f"  es_pool != record ES beyond the NOMINAL {JOIN_RTOL_NOMINAL:g} relative: "
          f"{a['es_pool_over_nominal']} of {meta['n_solved']}; beyond the ENFORCED {JOIN_RTOL:g}: "
          f"{len(a['es_pool_mismatch'])} (max relative deviation {a['max_es_pool_rel_dev']:.3e})")
    print(f"    -> this is entirely the CSV's own %.6g quantization (half an ulp at 6")
    print(f"       significant digits is 5e-6 relative when the mantissa starts at 1.0), NOT a")
    print(f"       provenance disagreement: the string check above is exact on every solved row.")
    print(f"  es_misocp_hi == 0 (kappa_bal(solver) := +inf): {len(a['hi_zero'])}")
    print(f"  es_misocp_hi > es_pool (CSV %.6g round-trip; substitution nominally non-improving): "
          f"{len(a['hi_gt_pool'])} of {meta['n_solved']} "
          f"(max relative excess {a['max_hi_over_pool_rel']:.3e}; "
          f"{a['hi_gt_pool_improved']} of them 'improved')")
    print(f"    -> the quantile-shift lemma's 'none lowered' premise therefore holds up to a "
          f"{a['max_hi_over_pool_rel']:.1e} relative")
    print(f"       slack on {len(a['hi_gt_pool'])}/{meta['n_solved']} "
          f"({100.0 * len(a['hi_gt_pool']) / meta['n_solved']:.2f}%) of instances -- immaterial at "
          f"the reported precision.")
    zm = {s: sum(meta['fam_data'][f]['n_zero_mass'][s] for f in fams) for s in BUDGETS}
    ze = {s: sum(meta['fam_data'][f]['n_zero_es'][s] for f in fams) for s in BUDGETS}
    kn = {s: sum(meta['fam_data'][f]['n_kbal_nonfinite'][s] for f in fams) for s in BUDGETS}
    print(f"  degenerate population rows per budget -- es_mass<=0: "
          f"{'/'.join(str(zm[s]) for s in BUDGETS)}; ES_pool<=0: "
          f"{'/'.join(str(ze[s]) for s in BUDGETS)}; kappa_bal non-finite (dropped by the quantile "
          f"convention): {'/'.join(str(kn[s]) for s in BUDGETS)}")

    # ------------------------------------------------------------------ HEADLINE
    print("")
    print("=== HEADLINE ===")
    print(f"[1] the {meta['n_improved']} improved instances (es_misocp_hi/es_pool <= {IMPROVE_TOL}) "
          f"-- k_improved / n_solved")
    print(f"    {'family':16s} " + " ".join(f"{'s=%d' % s:>12}" for s in BUDGETS) + f" {'all':>12}")
    for fam in fams + [POOLED]:
        tot_k = sum(cells[(fam, s)]["k"] for s in BUDGETS)
        tot_n = sum(cells[(fam, s)]["n"] for s in BUDGETS)
        print(f"    {fam:16s} " +
              " ".join(f"{('%d/%d' % (cells[(fam, s)]['k'], cells[(fam, s)]['n'])):>12}"
                       for s in BUDGETS) + f" {('%d/%d' % (tot_k, tot_n)):>12}")
    print("")
    print("[2] per-budget improvement rate, Wilson 95% upper f_hi, and the conservative variant")
    print(f"    {'s':>3} {'n_solved':>9} {'k':>4} {'rate':>8} {'f_hi':>8} {'unsolved':>9} "
          f"{'n_manifest':>11} {'f_hi_cons':>10}")
    for s in BUDGETS:
        c = cells[(POOLED, s)]
        print(f"    {s:>3} {c['n']:>9} {c['k']:>4} {c['rate']:>8.4f} {c['f_hi']:>8.4f} "
              f"{c['n_unsolved']:>9} {c['n_manifest']:>11} {c['f_hi_cons']:>10.4f}")
    at_s32 = blocks[(POOLED, 32)]
    print("")
    print(f"[3] manifest s=32, pooled over the 4 families (n={at_s32['n']} solved): paired medians "
          f"BEFORE -> AFTER substitution")
    print(f"    closable share   {_g(at_s32['med_closable_pool'], '%.6f')} -> "
          f"{_g(at_s32['med_closable_solver'], '%.6f')}   "
          f"(delta {at_s32['med_closable_solver'] - at_s32['med_closable_pool']:+.6f})")
    print(f"    kappa_bal        {_g(at_s32['med_kbal_pool'], '%.8f')} -> "
          f"{_g(at_s32['med_kbal_solver'], '%.8f')}   "
          f"(delta {at_s32['med_kbal_solver'] - at_s32['med_kbal_pool']:+.3e})")
    print(f"    frac kappa_bal>1.11  {_g(at_s32['frac_kbal_gt111_pool'], '%.4f')} -> "
          f"{_g(at_s32['frac_kbal_gt111_solver'], '%.4f')}")
    print("")
    print("[4] POPULATION medians and their worst-case post-substitution ceiling Q(0.5+f_hi)")
    print(f"    {'s':>3} {'n':>8} {'clo Q(0.5)':>12} {'clo Q(.5+f_hi)':>15} {'delta':>10}  "
          f"{'kbal Q(0.5)':>14} {'kbal Q(.5+f_hi)':>16} {'delta':>10}")
    for s in BUDGETS:
        p = pop[(POOLED, s)]
        print(f"    {s:>3} {p['n']:>8} {_g(p['q50_closable'], '%.6f'):>12} "
              f"{_g(p['q50f_closable'], '%.6f'):>15} "
              f"{p['q50f_closable'] - p['q50_closable']:>+10.6f}  "
              f"{_g(p['q50_kbal'], '%.9f'):>14} {_g(p['q50f_kbal'], '%.9f'):>16} "
              f"{p['q50f_kbal'] - p['q50_kbal']:>+10.3e}")
    print("")
    mn = min((pop[(f, s)]["rho0_margin"], f, s) for f in fams for s in BUDGETS)
    mn8 = min((pop[(f, 8)]["rho0_margin"], f) for f in fams)
    print(f"[5] rho0 margin (rho0 - 0.5 - f_hi); > 0 => the median kappa_bal provably stays 1.00")
    print(f"    minimum over all {len(fams) * len(BUDGETS)} (family,budget) cells: {mn[0]:+.4f} "
          f"at {mn[1]}/s={mn[2]}")
    print(f"    across families at s=8: " +
          ", ".join(f"{f}={pop[(f, 8)]['rho0_margin']:+.4f}" for f in fams) +
          f"  (min {mn8[0]:+.4f} at {mn8[1]})")
    print(f"    POOLED margins: " +
          ", ".join(f"s={s}:{pop[(POOLED, s)]['rho0_margin']:+.4f}" for s in BUDGETS))
    print(f"    flagged cells (margin <= 0): {len(flagged) if flagged else 0}")
    print("")
    print(f"[6] consistency gate vs ceiling.csv: "
          f"{'PASS' if n_pass == len(meta['gate']) else 'FAIL'} "
          f"({n_pass}/{len(meta['gate'])} cells, tol {GATE_TOL:g} abs, max |diff| {max_d:.3e})")
    print("=== report end ===")


def main(argv=None) -> int:
    global PROVENANCE_20DOC
    ap = argparse.ArgumentParser(description="Full-key solver substitution-robustness panel (the module "
                                             "docstring is the spec of record).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--misocp", default=os.path.join(paths.RESULTS, "solver_misocp.csv"))
    ap.add_argument("--manifest", default=os.path.join(paths.RESULTS, "solver_manifest.csv"))
    ap.add_argument("--ceiling", default=os.path.join(paths.RESULTS, "ceiling.csv"))
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "solver_substitution.csv"))
    ap.add_argument("--runs", nargs="+", default=None, metavar="MODEL=RUNDIR",
                    help="families to analyse (run dirs relative to the runs dir); default: the "
                         "paper's four, minus runs not captured")
    args = ap.parse_args(argv)
    PROVENANCE_20DOC = (provenance.override(args.runs, PROVENANCE_20DOC) if args.runs
                      else provenance.present(PROVENANCE_20DOC, "solver_substitution"))

    rows, meta = build(args.misocp, args.manifest, args.ceiling)
    _write_csv(args.out, CSV_COLS, rows)
    report(rows, meta)
    print(f"wrote {args.out} ({len(rows)} rows, {len(CSV_COLS)} cols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
