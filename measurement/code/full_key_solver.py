"""Full-key MISOCP oracle certification (App. B.2 and B.4): does the recorded pool optimum ``ES`` equal the TRUE
size-s optimum, or can a subset OUTSIDE the enumerated pool beat it? The measurement's ``ES`` field is the
exact minimum over a RESTRICTED candidate pool (top-s mass set union <=24 challengers) -- an UPPER
bound on the true optimum (best_subset: ES_pool >= ES_true). The solver certifies or improves it GLOBALLY by
mixed-integer second-order-cone programming (MISOCP): a feasibility model over ALL x in {0,1}^N,
binary-searched on the threshold tau.

THE OBJECT. For an instance (p in R^N_{>=0} ~ summing to 1, and
the pre-centred vectors a_j = p_j (v_j - mu) in R^d supplied by the dump), the forced-weight error
of a size-s subset A is

        es(A) = || sum_{j in A} a_j ||_2 / sum_{j in A} p_j          (= ||m_A - mu||, metrics.es)

and ES(s) = min_{|A|=s} es(A). The GLOBAL feasibility test at threshold tau is the MISOCP

        exists x in {0,1}^N :  1^T x = s ,  || sum_j a_j x_j ||_2 <= tau * (p^T x)

which is feasible iff some size-s subset has es(A) <= tau. Binary-searching tau brackets ES(s):

  * es_misocp_hi = a REAL subset's es (certified-feasible UPPER bound; <= es_pool). Improvements
                   only ever TIGHTEN ES -- the one-sided ES_pool >= ES_true logic is preserved.
  * es_misocp_lo = the largest certified-INFEASIBLE tau (a GLOBAL LOWER bound on ES_true: no size-s
                   subset -- inside OR outside the pool -- achieves es < es_misocp_lo). Hence
                   kappahat = es_mass / es_misocp_lo is an UPPER bound on the true top-mass gap that
                   SURVIVES a solver timeout (an open bracket still brackets ES_true).

THREE SUBCOMMANDS (see each function's docstring for the spec of record):
  * ``manifest``  -- build the stratified instance sample out/solver_manifest.csv (family x budget x
                     within-(family,s) dropped-mass decile; ~6/cell). Pure stdlib. Deterministic.
  * ``solve``     -- per manifest row (sharded row_index % ntasks == task; idempotent), load the
                     dumped (a, p, warm) and bisect the feasibility MISOCP -> one JSON/instance.
                     numpy loads the npz; pyscipopt is a LAZY import inside ScipBackend.
  * ``aggregate`` -- join the per-instance JSONs -> out/solver_misocp.csv (per instance) +
                     out/solver_summary.csv (per (family,s) + POOLED). Pure stdlib.

The module imports cleanly WITHOUT pyscipopt (and without numpy): the manifest/aggregate halves are
pure-stdlib; numpy is imported only to load the dump in ``solve``; pyscipopt only inside ScipBackend.

PROVENANCE (explicit paths -- NEVER glob runs/heads_*: runs/heads_diverse reports the same model key
'Qwen/Qwen2.5-1.5B' as the prose run, so its records would be merged into that family). The default
grid is the FOUR 20-document families; ``--include-14b`` adds the Qwen3-14B run. The 7B large-model run is
NEVER included (a different context/scale). Determinism: BASE_SEED=20260710; the manifest RNG is
content-addressed (BASE_SEED<<16) ^ crc32(b"<SEED_NAMESPACE>|manifest"). Float format %.6g.

Usage:
    python code/full_key_solver.py manifest                         # -> out/solver_manifest.csv
    python code/full_key_solver.py solve --dump-dir ../runs/solver_dump --task 0 --ntasks 64
    python code/full_key_solver.py aggregate                        # -> out/solver_misocp.csv + summary
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
import zlib
from typing import Dict, List, Optional, Sequence, Tuple

import paths
import provenance
import jsonio

# --------------------------------------------------------------------------- registered constants
BASE_SEED = 20260710                                   # fixed base (shared across the suite)
SEED_NAMESPACE = "b11"                                 # fixed seed namespace of the published solver manifest; changing it changes the sampled instances
BUDGETS = (4, 8, 16, 32)                                # deployment budgets of record
N_DECILES = 10                                          # dropped-mass strata within a (family, s)
PER_CELL = 6                                            # target instances per (family, s, decile)

# The default certification grid: the FOUR 20-document families, model -> run directory (relative to
# paths.RUNS; jsonio resolves heads.json vs heads.json.gz transparently). Explicit paths
# only -- the module docstring hazard note (never glob; heads_diverse reports Qwen/Qwen2.5-1.5B too).
PROVENANCE_20DOC: Tuple[Tuple[str, str], ...] = (
    ("Qwen/Qwen2.5-1.5B",       "heads20_Qwen_Qwen2.5-1.5B"),
    ("meta-llama/Llama-3.2-1B", "heads20_meta-llama_Llama-3.2-1B"),
    ("Qwen/Qwen3-1.7B",         "heads20_Qwen_Qwen3-1.7B"),
    ("allenai/OLMo-2-0425-1B",  "heads20_allenai_OLMo-2-0425-1B"),
)
METHOD_14B: Tuple[str, str] = ("Qwen/Qwen3-14B", "heads20_Qwen_Qwen3-14B")   # --include-14b only

# Never certify the 7B large-model run (a different context/scale) or heads_diverse (a colliding
# model key; see docstring).
FORBIDDEN_MODELS = frozenset({"Qwen/Qwen2.5-7B"})
FORBIDDEN_SUBSTR = ("heads_diverse", "Qwen2.5-7B", "Qwen_Qwen2.5-7B")

HEADS_JSON = "heads.json"

# per-instance record / CSV column contracts
MANIFEST_COLS = ["model", "family", "example", "layer", "head", "row", "s", "N",
                 "dropped_mass", "es_pool", "es_mass"]
MISOCP_COLS = MANIFEST_COLS + ["es_misocp_hi", "es_misocp_lo", "certified", "improved", "status",
                               "n_solves", "dual_bound", "solve_time_total", "widened", "method",
                               "es_pool_npz"]
SUMMARY_COLS = ["family", "s", "n", "certified_frac", "improved_frac", "improvement_med",
                "improvement_p90", "timeout_frac", "med_open_gap_rel", "solve_time_med",
                "solve_time_p95"]
POOLED = "POOLED"
_INT_FIELDS = ("example", "layer", "head", "row", "s", "N")
_FLOAT_FIELDS = ("dropped_mass", "es_pool", "es_mass")


# --------------------------------------------------------------------------- generic helpers
def _short(model: str) -> str:
    """Family label = trailing path component."""
    return model.split("/")[-1]


def _sanitize_model(model: str) -> str:
    """HF id with '/'->'_' (the dump's per-model npz basename)."""
    return model.replace("/", "_")


def _manifest_seed() -> int:
    """Deterministic content-addressed manifest RNG seed (the _seed convention shared across the suite)."""
    return (BASE_SEED << 16) ^ zlib.crc32(f"{SEED_NAMESPACE}|manifest".encode())


def _fmt(x) -> str:
    """CSV float format shared across the suite: %.6g, explicit inf/nan, passthrough for str/int/bool, ''=None."""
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


def subset_es(a, p, idx) -> float:
    """es(A) = || sum_{j in idx} a_j ||_2 / sum_{j in idx} p_j -- the AUTHORITATIVE forced-weight
    error of a subset, recomputed from the dumped vectors. Pure-python (loops over the <=s indices
    only, never over N), so it runs with plain lists (tests) or numpy rows (production) alike and
    keeps es_misocp_hi one-sided: it is always a REAL subset's es, never a solver-reported bound."""
    idx = list(idx)
    if not idx:
        return float("inf")
    d = len(a[0])
    acc = [0.0] * d
    ps = 0.0
    for j in idx:
        row = a[j]
        for k in range(d):
            acc[k] += float(row[k])
        ps += float(p[j])
    if ps <= 0.0:
        return float("inf")
    return math.sqrt(sum(c * c for c in acc)) / ps


# --------------------------------------------------------------------------- run resolution
def _run_json(rundir: str) -> str:
    """Absolute heads.json path for a run directory (relative to paths.RUNS unless absolute)."""
    base = rundir if os.path.isabs(rundir) else os.path.join(paths.RUNS, rundir)
    return os.path.join(base, HEADS_JSON)


def _guard_provenance(runs: Sequence[Tuple[str, str]]) -> None:
    """Reject heads_diverse (a colliding model key) and the 7B large-model run (never certified); reject
    glob metacharacters."""
    for model, rundir in runs:
        if model in FORBIDDEN_MODELS:
            raise SystemExit(f"refusing to certify forbidden run {model!r} (7B large-model run -- see docstring)")
        for bad in FORBIDDEN_SUBSTR:
            if bad in model or bad in rundir:
                raise SystemExit(f"refusing forbidden token {bad!r} in ({model!r}, {rundir!r})")
        for ch in "*?[]":
            if ch in rundir:
                raise SystemExit(f"glob metacharacter in run dir {rundir!r} (explicit paths only)")


def parse_runs(spec: Optional[str], include_14b: bool) -> Tuple[Tuple[str, str], ...]:
    """--runs "model=rundir,model=rundir" -> tuple; default = the four 20-document families. --include-14b
    appends the Qwen3-14B run. The 7B large-model run and heads_diverse are rejected (guard)."""
    if spec:
        runs: List[Tuple[str, str]] = []
        for tok in spec.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" not in tok:
                raise SystemExit(f"--runs entry {tok!r} is not model=rundir")
            model, rundir = tok.split("=", 1)
            runs.append((model.strip(), rundir.strip()))
        runs_t = tuple(runs)
    else:
        runs_t = PROVENANCE_20DOC
    if include_14b and METHOD_14B not in runs_t:
        runs_t = runs_t + (METHOD_14B,)
    _guard_provenance(runs_t)
    return runs_t


# --------------------------------------------------------------------------- MANIFEST
def eligible_rows(model: str, blob: dict) -> Tuple[List[dict], int]:
    """The certifiable manifest rows from one measurement blob at every budget: exclude es_mass<=0 or
    ES<=0 (nothing to certify -- dense already attained / the pool hit exact zero). Returns
    (rows, n_excluded). Recorded scalars only; no model load."""
    family = _short(model)
    rows: List[dict] = []
    excluded = 0
    for r in blob.get("records", []):
        s = r.get("s")
        if s not in BUDGETS:
            continue
        es_mass = float(r["es_mass"])
        ES = float(r["ES"])
        if es_mass <= 0.0 or ES <= 0.0:
            excluded += 1
            continue
        rows.append({
            "model": model, "family": family,
            "example": int(r["example"]), "layer": int(r["layer"]), "head": int(r["head"]),
            "row": int(r["row"]), "s": int(s), "N": int(r["N"]),
            "dropped_mass": float(r["dropped_mass"]), "es_pool": ES, "es_mass": es_mass,
        })
    return rows, excluded


def _assign_deciles(rows: List[dict]) -> None:
    """Assign each row a within-group dropped-mass decile 0..9 by CONTIGUOUS rank (balanced cells).
    The sort key is fully specified (dropped_mass, example, layer, head, row) so ties break
    deterministically -> byte-identical decile labels across runs."""
    n = len(rows)
    order = sorted(range(n), key=lambda i: (rows[i]["dropped_mass"], rows[i]["example"],
                                            rows[i]["layer"], rows[i]["head"], rows[i]["row"]))
    for pos, i in enumerate(order):
        rows[i]["_decile"] = min(N_DECILES - 1, (pos * N_DECILES) // n)


def build_manifest(runs: Sequence[Tuple[str, str]], per_cell: int = PER_CELL
                   ) -> Tuple[List[dict], Dict]:
    """The stratified instance sample: strata = (family x budget s x within-(family,s) dropped-mass
    decile); ~per_cell rows/cell over the given families (~960 at 4 families x 4 budgets x 10 deciles
    x 6). DETERMINISTIC: one content-addressed RNG stream consumed in a FIXED order (families in
    provenance order, then budgets, then deciles 0..9, sampling a sorted cell) -> two builds are
    byte-identical. Rows with es_mass<=0 or ES<=0 are excluded and counted in the summary."""
    rng = random.Random(_manifest_seed())
    picked_rows: List[dict] = []
    fam_summ: List[dict] = []
    excluded_total = 0
    for model, rundir in runs:
        blob = jsonio.load_json(_run_json(rundir))
        rep_model = (blob.get("report", {}) or {}).get("model")
        if rep_model != model:
            raise SystemExit(f"provenance mismatch: {_run_json(rundir)} reports model "
                             f"{rep_model!r}, expected {model!r} (a colliding run such as heads_diverse?)")
        elig, excl = eligible_rows(model, blob)
        excluded_total += excl
        family = _short(model)
        by_s = {s: [r for r in elig if r["s"] == s] for s in BUDGETS}
        n_by_cell: Dict[Tuple[int, int], int] = {}
        for s in BUDGETS:
            grp = by_s[s]
            if not grp:
                continue
            _assign_deciles(grp)
            for dec in range(N_DECILES):
                cell = sorted((r for r in grp if r.get("_decile") == dec),
                              key=lambda r: (r["example"], r["layer"], r["head"], r["row"]))
                if not cell:
                    continue
                k = min(per_cell, len(cell))
                chosen = rng.sample(cell, k)                # deterministic given the seeded stream
                chosen.sort(key=lambda r: (r["example"], r["layer"], r["head"], r["row"]))
                picked_rows.extend(chosen)
                n_by_cell[(s, dec)] = k
        fam_summ.append({"family": family, "model": model, "n_eligible": len(elig),
                         "n_excluded": excl, "n_by_s": {s: len(by_s[s]) for s in BUDGETS},
                         "n_cells": len(n_by_cell)})
    meta = {"families": fam_summ, "excluded_total": excluded_total, "per_cell": per_cell,
            "n_rows": len(picked_rows)}
    return picked_rows, meta


def _cmd_manifest(args) -> int:
    runs = parse_runs(args.runs, args.include_14b)
    if not args.runs:                                  # default list: drop families not captured
        runs = provenance.present(runs, "full_key_solver")
    rows, meta = build_manifest(runs, per_cell=args.per_cell)
    _write_csv(args.out, MANIFEST_COLS, rows)
    print("=== full-key solver manifest -- stratified certification sample ===")
    print(f"  strata = family x budget{BUDGETS} x dropped-mass decile(0..9); target {args.per_cell}/cell")
    print(f"  manifest RNG seed = (BASE_SEED<<16)^crc32(b'{SEED_NAMESPACE}|manifest'), BASE_SEED={BASE_SEED}")
    for fs in meta["families"]:
        print(f"  {fs['family']:16s} eligible={fs['n_eligible']:<7} excluded(es_mass<=0|ES<=0)="
              f"{fs['n_excluded']:<4} cells={fs['n_cells']:<3} n/budget="
              f"{'/'.join(str(fs['n_by_s'][s]) for s in BUDGETS)}")
    print(f"  total excluded rows: {meta['excluded_total']}")
    print(f"wrote {args.out} ({len(rows)} rows, {len(MANIFEST_COLS)} cols)")
    return 0


# --------------------------------------------------------------------------- SOLVE: SCIP backend
class ScipBackend:
    """SCIP MISOCP backend (solver-agnostic interface; pyscipopt is a LAZY import so the MODULE
    imports without SCIP). Two entry points share one base model builder:

      * feasible(a, p, s, tau, warm, time_cap)      -> (status, dual_or_none, sol_idx_or_none, secs)
        the bisection feasibility test: binaries x; 1^T x = s; auxiliary y_k = sum_j a[j,k] x_j (d
        linear equalities, explicit +-sum_j|a[j,k]| bounds to help presolve); w = tau*(p^T x) with
        w>=0; and the SECOND-ORDER CONE sum_k y_k^2 <= w^2 (SCIP's nonlinear handler detects the SOC
        from w's nonneg bound -- we do NOT write the nonconvex ||.||^2 <= tau^2 (p^T x)^2 product).
        status in {feasible, infeasible, timeout}.
      * minimize_shift(a, p, s, lam, warm, time_cap) -> (opt_value, sol_idx_or_none, secs, status,
        dual): the Dinkelbach subproblem min ||sum a x|| - lam (p^T x) via t>=||y|| (cone), objective
        t - lam (p^T x). status in {optimal, feasible, timeout}.

    Warm start: setSolVal on the warm indices + the implied y/w(/t), added only when numerically
    feasible at this tau (an infeasible incumbent would be discarded anyway); wrapped so a pyscipopt
    version mismatch degrades to a slower solve rather than a crash."""

    def __init__(self):
        import pyscipopt                                  # lazy: module imports fine without SCIP
        self._scip = pyscipopt

    # -- shared model skeleton ------------------------------------------------
    def _base_model(self, a, p, s):
        scip = self._scip
        N = len(p)
        d = len(a[0])
        m = scip.Model()
        m.hideOutput()
        try:
            m.setParam("display/verblevel", 0)
        except Exception:
            pass
        x = [m.addVar(vtype="B", name="x%d" % j) for j in range(N)]
        m.addCons(scip.quicksum(x) == s)
        y = []
        for k in range(d):
            col = [float(a[j][k]) for j in range(N)]
            bnd = sum(abs(c) for c in col)
            yk = m.addVar(vtype="C", lb=-bnd, ub=bnd, name="y%d" % k)
            m.addCons(yk == scip.quicksum(col[j] * x[j] for j in range(N)))
            y.append(yk)
        return m, x, y, N, d

    def _add_warm(self, m, x, y, a, p, warm, *, aux):
        """setSolVal a full warm solution (x indicator + y_k + the caller's aux var values) and try
        to store it. Returns whether accepted (None if no warm / on API mismatch)."""
        if not warm:
            return None
        try:
            wset = set(int(j) for j in warm)
            sol = m.createSol()
            for j in range(len(p)):
                m.setSolVal(sol, x[j], 1.0 if j in wset else 0.0)
            for k in range(len(y)):
                m.setSolVal(sol, y[k], sum(float(a[j][k]) for j in wset))
            for var, val in aux:
                m.setSolVal(sol, var, val)
            return bool(m.addSol(sol, free=True))
        except Exception:
            return None                                    # warm start is an accelerator, not required

    # -- feasibility (bisection) ---------------------------------------------
    def feasible(self, a, p, s, tau, warm, time_cap):
        scip = self._scip
        t0 = time.perf_counter()
        m, x, y, N, d = self._base_model(a, p, s)
        wub = max(tau * sum(abs(float(p[j])) for j in range(N)), 0.0) + 1e-9
        w = m.addVar(vtype="C", lb=0.0, ub=wub, name="w")
        m.addCons(w == tau * scip.quicksum(float(p[j]) * x[j] for j in range(N)))
        m.addCons(scip.quicksum(y[k] * y[k] for k in range(d)) <= w * w)   # SOC via w>=0
        m.setObjective(0.0)                                # pure feasibility
        if warm and subset_es(a, p, warm) <= tau:          # only inject a feasible incumbent
            self._add_warm(m, x, y, a, p, warm, aux=[(w, tau * sum(float(p[j]) for j in set(warm)))])
        try:
            m.setParam("limits/time", float(time_cap))
            m.setParam("limits/solutions", 1)              # stop at the first feasible point
        except Exception:
            pass
        m.optimize()
        secs = time.perf_counter() - t0
        nsols = m.getNSols()
        st = m.getStatus()
        dual = None
        try:
            dual = float(m.getDualbound())
        except Exception:
            dual = None
        sol_idx = None
        if nsols > 0:
            sol = m.getBestSol()
            sol_idx = [j for j in range(N) if m.getSolVal(sol, x[j]) > 0.5]
        try:
            m.freeProb()
        except Exception:
            pass
        if sol_idx is not None:
            return "feasible", dual, sol_idx, secs
        if st == "infeasible":
            return "infeasible", dual, None, secs
        return "timeout", dual, None, secs

    def warm_accepted(self, a, p, s, tau, warm) -> bool:
        """Whether SCIP accepts the warm subset as a feasible incumbent at ``tau`` (the spec's
        tau = es_pool*(1+1e-9) sanity check). Falls back to the exact numeric feasibility test
        (es(warm) <= tau) if the pyscipopt warm-start API path is unavailable in this version."""
        try:
            m, x, y, N, d = self._base_model(a, p, s)
            wub = max(tau * sum(abs(float(p[j])) for j in range(N)), 0.0) + 1e-9
            w = m.addVar(vtype="C", lb=0.0, ub=wub, name="w")
            m.addCons(w == tau * self._scip.quicksum(float(p[j]) * x[j] for j in range(N)))
            m.addCons(self._scip.quicksum(y[k] * y[k] for k in range(d)) <= w * w)
            acc = self._add_warm(m, x, y, a, p, warm,
                                 aux=[(w, tau * sum(float(p[j]) for j in set(warm)))])
            try:
                m.freeProb()
            except Exception:
                pass
            if acc is not None:
                return bool(acc)
        except Exception:
            pass
        return subset_es(a, p, warm) <= tau

    # -- Dinkelbach subproblem ------------------------------------------------
    def minimize_shift(self, a, p, s, lam, warm, time_cap):
        scip = self._scip
        t0 = time.perf_counter()
        m, x, y, N, d = self._base_model(a, p, s)
        tub = sum(math.sqrt(sum(float(a[j][k]) ** 2 for k in range(d))) for j in range(N)) + 1e-9
        t = m.addVar(vtype="C", lb=0.0, ub=tub, name="t")
        m.addCons(scip.quicksum(y[k] * y[k] for k in range(d)) <= t * t)   # t >= ||y||, SOC
        m.setObjective(t - lam * scip.quicksum(float(p[j]) * x[j] for j in range(N)), "minimize")
        if warm:
            wset = set(int(j) for j in warm)
            tval = math.sqrt(sum((sum(float(a[j][k]) for j in wset)) ** 2 for k in range(d)))
            self._add_warm(m, x, y, a, p, warm, aux=[(t, tval)])
        try:
            m.setParam("limits/time", float(time_cap))
        except Exception:
            pass
        m.optimize()
        secs = time.perf_counter() - t0
        nsols = m.getNSols()
        st = m.getStatus()
        dual = None
        try:
            dual = float(m.getDualbound())
        except Exception:
            dual = None
        if nsols > 0:
            sol = m.getBestSol()
            idx = [j for j in range(N) if m.getSolVal(sol, x[j]) > 0.5]
            val = float(m.getSolObjVal(sol))
            try:
                m.freeProb()
            except Exception:
                pass
            return val, idx, secs, ("optimal" if st == "optimal" else "feasible"), dual
        try:
            m.freeProb()
        except Exception:
            pass
        return float("inf"), None, secs, "timeout", dual


# --------------------------------------------------------------------------- SOLVE: drivers
def _trivial_record() -> dict:
    """es_pool == 0: dense already attained by a size-s subset -- trivially certified, no solve."""
    return {"es_misocp_hi": 0.0, "es_misocp_lo": 0.0, "certified": True, "improved": False,
            "status": "optimal", "n_solves": 0, "dual_bound": None, "solve_time_total": 0.0,
            "widened": False}


def certify_bisect(a, p, s, es_pool, warm_idx, backend, *, eps_rel, tau_cap, inst_cap) -> dict:
    """Bisect the feasibility MISOCP on tau in [0, es_pool] to bracket ES(s).

    The warm subset PROVES tau_hi = es_pool feasible; we assert es(warm) <= tau_hi numerically
    before any solve, widening tau_hi by machine slack (recorded as ``widened``) if fp rounding puts
    it just above. Then, until tau_hi - tau_lo <= max(eps_rel*es_pool, 1e-12):
        feasible(mid)   -> tau_hi = mid; keep the returned subset as the new warm start; es_misocp_hi
                           tracks the best REAL subset es found (<= es_pool).
        infeasible(mid) -> tau_lo = mid; es_misocp_lo = mid (a certified GLOBAL lower bound on ES).
        timeout         -> stop with an OPEN (but still valid) bracket [es_misocp_lo, es_misocp_hi].
    ONE-SIDEDNESS (preserved): es_misocp_lo <= ES_true <= es_misocp_hi; kappahat upper bounds survive
    timeouts and improvements only tighten ES."""
    if es_pool <= 0.0:
        return _trivial_record()
    es_warm = subset_es(a, p, warm_idx)
    tau_hi = es_pool
    widened = False
    if es_warm > tau_hi:                                   # fp: warm es just above es_pool -> widen
        tau_hi = es_warm * (1.0 + 1e-9)
        widened = True
    es_hi = es_warm                                        # best real subset es (feasible upper bnd)
    tau_lo = 0.0
    es_lo = 0.0                                            # largest certified-infeasible tau
    cur_warm = list(warm_idx)
    tol = max(eps_rel * es_pool, 1e-12)
    n_solves = 0
    t_total = 0.0
    last_dual: Optional[float] = None
    status = "optimal"
    while tau_hi - tau_lo > tol:
        remaining = inst_cap - t_total
        if remaining <= 0.0:
            status = "timeout"
            break
        mid = 0.5 * (tau_lo + tau_hi)
        st, dual, sol, secs = backend.feasible(a, p, s, mid, cur_warm, min(tau_cap, remaining))
        n_solves += 1
        t_total += secs
        if dual is not None:
            last_dual = dual
        if st == "feasible":
            tau_hi = mid
            if sol:
                e = subset_es(a, p, sol)
                if e < es_hi:
                    es_hi = e
                cur_warm = list(sol)                       # keep as the new warm start
        elif st == "infeasible":
            tau_lo = mid
            if mid > es_lo:
                es_lo = mid
        else:                                              # timeout -> open bracket
            status = "timeout"
            break
    certified = (status != "timeout") and (tau_hi - tau_lo <= tol)
    return {"es_misocp_hi": es_hi, "es_misocp_lo": es_lo, "certified": bool(certified),
            "improved": bool(es_hi < es_pool * (1.0 - 1e-9)), "status": status,
            "n_solves": n_solves, "dual_bound": last_dual, "solve_time_total": t_total,
            "widened": bool(widened)}


# Dinkelbach: the shifted optimum F(lam) = min(||sum a x|| - lam (p^T x)) is decreasing in lam and
# hits 0 at lam = ES. F(lam) >= 0 certifies ES >= lam (a global lower bound); F(lam) < 0 yields a
# strictly better subset (ratio e < lam) -> update lam = e. Converges to ES super-linearly from above.
_DINK_MAX_ITERS = 64
_DINK_ABS_EPS = 1e-9


def certify_dinkelbach(a, p, s, es_pool, warm_idx, backend, *, eps_rel, tau_cap, inst_cap) -> dict:
    """Dinkelbach fractional-programming variant (``--method dinkelbach``; same record schema). The
    optional alternative to the bisection: fewer, harder subproblems that converge to ES super-
    linearly. es_misocp_hi tracks the best REAL subset (one-sided as ever). The RIGOROUS lower bound:
    F(lam) = min(||sum a x|| - lam (p^T x)) >= 0 certifies ES >= lam. Because the SOC solve reports
    F(ES) only to a numerical tol (its sign at the optimum is not reliable), es_misocp_lo is
    established by a CONFIRMING solve at lam_c = e - tol once the ratio has converged: F(lam_c) >= 0
    proves no size-s subset beats lam_c (the exact analogue of the bisection's infeasibility
    certificate at tau_lo). If that solve does not clear zero, the bracket is left OPEN (es_lo=0)."""
    if es_pool <= 0.0:
        return _trivial_record()
    es_warm = subset_es(a, p, warm_idx)
    lam = es_warm
    es_hi = es_warm
    es_lo = 0.0
    cur_warm = list(warm_idx)
    tol = max(eps_rel * es_pool, 1e-12)
    n_solves = 0
    t_total = 0.0
    last_dual: Optional[float] = None
    status = "optimal"
    converged = False

    def _solve(lm):
        nonlocal n_solves, t_total, last_dual
        remaining = inst_cap - t_total
        if remaining <= 0.0:
            return None
        val, sol, secs, st, dual = backend.minimize_shift(a, p, s, lm, cur_warm,
                                                          min(tau_cap, remaining))
        n_solves += 1
        t_total += secs
        if dual is not None:
            last_dual = dual
        return val, sol, st

    for _ in range(_DINK_MAX_ITERS):
        out = _solve(lam)
        if out is None:
            status = "timeout"
            break
        val, sol, st = out
        if sol:
            cur_warm = list(sol)
            e = subset_es(a, p, sol)
            if e < es_hi:
                es_hi = e
        else:
            status = "timeout" if st == "timeout" else status
            break
        if st == "optimal" and val >= 0.0:                 # F(lam) >= 0: ES >= lam (rigorous)
            es_lo = max(es_lo, lam)
            converged = True
            break
        if lam - e <= tol:                                 # ratio converged -> confirm the lower bnd
            lam_c = max(0.0, e - tol)
            conf = _solve(lam_c)
            if conf is not None:
                vc, _sc, stc = conf
                if stc == "optimal" and vc >= -_DINK_ABS_EPS:   # F(lam_c) >= ~0 -> ES >= lam_c
                    es_lo = max(es_lo, lam_c)
            converged = True
            break
        lam = e                                            # F(lam) < 0: tighten to the found ratio
    # the confirming solve targets a width of exactly tol; a standard fp slack keeps it certified
    certified = converged and (status != "timeout") and (es_hi - es_lo <= tol * (1.0 + 1e-9) + 1e-12)
    return {"es_misocp_hi": es_hi, "es_misocp_lo": es_lo, "certified": bool(certified),
            "improved": bool(es_hi < es_pool * (1.0 - 1e-9)), "status": status,
            "n_solves": n_solves, "dual_bound": last_dual, "solve_time_total": t_total,
            "widened": False}


# --------------------------------------------------------------------------- SOLVE: orchestration
def read_manifest(path: str) -> List[dict]:
    """out/solver_manifest.csv -> list of typed dicts (int/float casts per the column contract)."""
    out: List[dict] = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d = dict(r)
            for k in _INT_FIELDS:
                d[k] = int(r[k])
            for k in _FLOAT_FIELDS:
                d[k] = float(r[k])
            out.append(d)
    return out


def _npz_stem(row: dict) -> str:
    return "e%d_l%d_h%d_r%d_s%d" % (int(row["example"]), int(row["layer"]), int(row["head"]),
                                    int(row["row"]), int(row["s"]))


def _out_name(row: dict) -> str:
    return "%s__%s.json" % (_sanitize_model(row["model"]), _npz_stem(row))


def _verify_npz_model(npz, model: str) -> None:
    """If the dump carries a model tag, assert it matches (the heads_diverse mis-join guard). Tag
    absent -> silent (the dump format is owned by the capture agent; sanitized-name join is primary)."""
    for key in ("__meta", "meta", "__model", "model"):
        if key in getattr(npz, "files", []):
            try:
                raw = npz[key]
                val = raw.item() if hasattr(raw, "item") else raw
                if isinstance(val, bytes):
                    val = val.decode()
                if isinstance(val, str) and val.strip().startswith("{"):
                    val = json.loads(val).get("model", val)
                if isinstance(val, str) and val and val != model:
                    raise SystemExit(f"npz model tag {val!r} != manifest model {model!r}")
            except SystemExit:
                raise
            except Exception:
                return
            return


def _atomic_write_json(path: str, rec: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, sort_keys=True)
    os.replace(tmp, path)


def solve_manifest(manifest_path: str, dump_dir: str, task: int, ntasks: int, out_dir: str, *,
                   tau_cap: float, inst_cap: float, eps_rel: float, method: str) -> dict:
    """Process manifest rows with row_index % ntasks == task (idempotent: skip rows whose output
    JSON already exists). numpy loads the per-model npz once; the driver + backend run on plain
    python lists (a.tolist()/p.tolist()). The ScipBackend is built lazily on the first row needing a
    solve (es_pool > 0), so a task of only-trivial rows needs neither pyscipopt nor a GPU."""
    import numpy as np                                     # lazy: manifest/aggregate stay stdlib-pure
    rows = read_manifest(manifest_path)
    os.makedirs(out_dir, exist_ok=True)
    driver = certify_dinkelbach if method == "dinkelbach" else certify_bisect
    backend = None
    npz_cache: Dict[str, object] = {}
    n_proc = n_skip = n_timeout = n_improved = n_trivial = 0
    for i, row in enumerate(rows):
        if i % ntasks != task:
            continue
        out_path = os.path.join(out_dir, _out_name(row))
        if os.path.exists(out_path):
            n_skip += 1
            continue
        sm = _sanitize_model(row["model"])
        npz = npz_cache.get(sm)
        if npz is None:
            npz = np.load(os.path.join(dump_dir, sm + ".npz"))
            _verify_npz_model(npz, row["model"])
            npz_cache[sm] = npz
        stem = _npz_stem(row)
        a = npz[stem + "__a"].tolist()
        p = npz[stem + "__p"].tolist()
        warm = [int(j) for j in npz[stem + "__aes"].tolist()]
        es_pool_npz = float(npz[stem + "__es"])
        es_pool = float(row["es_pool"])
        s = int(row["s"])
        if es_pool > 0.0 and backend is None:
            backend = ScipBackend()
        res = driver(a, p, s, es_pool, warm, backend, eps_rel=eps_rel, tau_cap=tau_cap,
                     inst_cap=inst_cap)
        rec = dict(row)
        rec.update(res)
        rec["method"] = method
        rec["es_pool_npz"] = es_pool_npz
        _atomic_write_json(out_path, rec)
        n_proc += 1
        n_timeout += int(res["status"] == "timeout")
        n_improved += int(res["improved"])
        n_trivial += int(res["n_solves"] == 0)
    summ = {"n_processed": n_proc, "n_skipped": n_skip, "n_timeout": n_timeout,
            "n_improved": n_improved, "n_trivial": n_trivial}
    return summ


def _cmd_solve(args) -> int:
    summ = solve_manifest(args.manifest, args.dump_dir, args.task, args.ntasks, args.out_dir,
                          tau_cap=args.tau_cap, inst_cap=args.inst_cap, eps_rel=args.eps_rel,
                          method=args.method)
    print(f"=== full-key solver solve -- task {args.task}/{args.ntasks} method={args.method} ===")
    print(f"  processed={summ['n_processed']} skipped(existing)={summ['n_skipped']} "
          f"trivial(es_pool=0)={summ['n_trivial']} timeouts={summ['n_timeout']} "
          f"improved={summ['n_improved']}")
    print(f"  out-dir {args.out_dir}")
    return 0


# --------------------------------------------------------------------------- AGGREGATE
def _load_solved(solve_dir: str) -> List[dict]:
    recs: List[dict] = []
    for fn in sorted(os.listdir(solve_dir)):
        if fn.endswith(".json") and not fn.endswith(".tmp"):
            with open(os.path.join(solve_dir, fn)) as f:
                recs.append(json.load(f))
    return recs


def _summary_block(family: str, s, recs: List[dict]) -> dict:
    """One (family, s) [or (POOLED, s)] summary row over its solved instances."""
    n = len(recs)
    certified = [1 if r.get("certified") else 0 for r in recs]
    improved = [r for r in recs if r.get("improved")]
    timeouts = [r for r in recs if r.get("status") == "timeout"]
    ratios = [float(r["es_misocp_hi"]) / float(r["es_pool"])
              for r in improved if float(r["es_pool"]) > 0.0]
    open_gaps = [(float(r["es_misocp_hi"]) - float(r["es_misocp_lo"])) / float(r["es_pool"])
                 for r in timeouts if float(r["es_pool"]) > 0.0]
    times = [float(r.get("solve_time_total", 0.0)) for r in recs]
    return {
        "family": family, "s": s, "n": n,
        "certified_frac": (sum(certified) / n) if n else float("nan"),
        "improved_frac": (len(improved) / n) if n else float("nan"),
        "improvement_med": quantile(ratios, 0.5),
        "improvement_p90": quantile(ratios, 0.9),
        "timeout_frac": (len(timeouts) / n) if n else float("nan"),
        "med_open_gap_rel": quantile(open_gaps, 0.5),
        "solve_time_med": quantile(times, 0.5),
        "solve_time_p95": quantile(times, 0.95),
    }


def aggregate(solve_dir: str, out_misocp: str, out_summary: str,
              manifest_path: Optional[str] = None) -> Tuple[List[dict], List[dict], Dict]:
    """Join the per-instance JSONs -> the per-instance CSV (out/solver_misocp.csv) and the per-
    (family,s) + POOLED summary (out/solver_summary.csv). Pure stdlib. If a manifest is given it is
    used only to order rows and report coverage (how many manifest rows have a solve JSON)."""
    solved = _load_solved(solve_dir)
    by_key = {(_sanitize_model(r["model"]), _npz_stem(r)): r for r in solved}

    order: List[dict] = []
    coverage = {"n_manifest": None, "n_solved": len(solved), "n_missing": None}
    if manifest_path and os.path.exists(manifest_path):
        man = read_manifest(manifest_path)
        coverage["n_manifest"] = len(man)
        missing = 0
        seen = set()
        for row in man:
            k = (_sanitize_model(row["model"]), _npz_stem(row))
            r = by_key.get(k)
            if r is None:
                missing += 1
            else:
                order.append(r)
                seen.add(k)
        for r in solved:                                   # any solved rows not in the manifest
            k = (_sanitize_model(r["model"]), _npz_stem(r))
            if k not in seen:
                order.append(r)
        coverage["n_missing"] = missing
    else:
        order = sorted(solved, key=lambda r: (r.get("family", ""), int(r["s"]),
                                              int(r["example"]), int(r["layer"]),
                                              int(r["head"]), int(r["row"])))

    _write_csv(out_misocp, MISOCP_COLS, order)

    # per (family, s) then POOLED (all families) per budget
    fams: List[str] = []
    for r in order:
        fam = r.get("family", "")
        if fam not in fams:
            fams.append(fam)
    summ_rows: List[dict] = []
    for fam in fams:
        for s in BUDGETS:
            grp = [r for r in order if r.get("family") == fam and int(r["s"]) == s]
            if grp:
                summ_rows.append(_summary_block(fam, s, grp))
    for s in BUDGETS:
        grp = [r for r in order if int(r["s"]) == s]
        if grp:
            summ_rows.append(_summary_block(POOLED, s, grp))
    _write_csv(out_summary, SUMMARY_COLS, summ_rows)
    return order, summ_rows, coverage


def _cmd_aggregate(args) -> int:
    order, summ_rows, cov = aggregate(args.solve_dir, args.out, args.summary, args.manifest)
    print("=== full-key solver aggregate -- MISOCP certification ===")
    if cov["n_manifest"] is not None:
        print(f"  manifest rows={cov['n_manifest']} solved={cov['n_solved']} "
              f"missing(unsolved)={cov['n_missing']}")
    else:
        print(f"  solved instances={cov['n_solved']} (no manifest join)")
    hdr = (f"  {'family':16s} {'s':>3} {'n':>5} {'cert':>6} {'improv':>7} {'imp_med':>8} "
           f"{'to_frac':>7} {'gap_med':>8} {'t_med':>7} {'t_p95':>7}")
    print(hdr)
    for r in summ_rows:
        print(f"  {r['family']:16s} {r['s']:>3} {r['n']:>5} {r['certified_frac']:>6.3f} "
              f"{r['improved_frac']:>7.3f} {r['improvement_med']:>8.4g} {r['timeout_frac']:>7.3f} "
              f"{r['med_open_gap_rel']:>8.4g} {r['solve_time_med']:>7.3g} {r['solve_time_p95']:>7.3g}")
    print(f"wrote {args.out} ({len(order)} rows) and {args.summary} ({len(summ_rows)} rows)")
    return 0


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Full-key MISOCP oracle-certification harness (the module "
                                             "docstring is the spec of record).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    mp = sub.add_parser("manifest", help="build out/solver_manifest.csv (stratified sample)")
    mp.add_argument("--runs", default=None, help='"model=rundir,..." (default: the four 20-document families)')
    mp.add_argument("--include-14b", action="store_true", help="append the Qwen3-14B run")
    mp.add_argument("--out", default=os.path.join(paths.RESULTS, "solver_manifest.csv"))
    mp.add_argument("--per-cell", type=int, default=PER_CELL)
    mp.set_defaults(func=_cmd_manifest)

    sp = sub.add_parser("solve", help="certify the manifest rows of one task shard")
    sp.add_argument("--manifest", default=os.path.join(paths.RESULTS, "solver_manifest.csv"))
    sp.add_argument("--dump-dir", default=os.path.join(paths.RUNS, "solver_dump"),
                    help="dir of <sanitized_model>.npz vector dumps")
    sp.add_argument("--task", type=int, required=True)
    sp.add_argument("--ntasks", type=int, required=True)
    sp.add_argument("--out-dir", default=os.path.join(paths.RUNS, "solver_runs"))
    sp.add_argument("--tau-cap", type=float, default=120.0, help="per-solve time cap (s)")
    sp.add_argument("--inst-cap", type=float, default=600.0, help="per-instance total time cap (s)")
    sp.add_argument("--eps-rel", type=float, default=1e-3, help="relative bracket tolerance")
    sp.add_argument("--method", choices=["bisect", "dinkelbach"], default="bisect")
    sp.set_defaults(func=_cmd_solve)

    gp = sub.add_parser("aggregate", help="join per-instance JSONs -> the two results CSVs")
    gp.add_argument("--solve-dir", default=os.path.join(paths.RUNS, "solver_runs"))
    gp.add_argument("--manifest", default=os.path.join(paths.RESULTS, "solver_manifest.csv"))
    gp.add_argument("--out", default=os.path.join(paths.RESULTS, "solver_misocp.csv"))
    gp.add_argument("--summary", default=os.path.join(paths.RESULTS, "solver_summary.csv"))
    gp.set_defaults(func=_cmd_aggregate)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
