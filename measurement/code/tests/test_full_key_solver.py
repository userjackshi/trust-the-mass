"""Stdlib guard for full_key_solver.py (the MISOCP oracle-certification harness). Every test runs WITHOUT
pyscipopt except the one real-solver smoke (skipif). Covers:

  * subset_es == brute-force forced-weight error (the one-sided es_misocp_hi is always a real
    subset's es, so this is the load-bearing primitive).
  * the bisection driver against a scripted MockBackend: certifies to tolerance; a timeout leaves a
    VALID open bracket; an improvement is detected when the mock returns a better subset; the warm
    start is carried between tau-solves; es_pool==0 is trivially certified with no solve.
  * the Dinkelbach driver against a scripted MockBackend (the optional variant) certifies + improves.
  * manifest: two builds are byte-identical; the stratification covers every non-empty
    (family,s,decile) cell; es_mass<=0 / ES<=0 rows are excluded and counted; the provenance guard
    rejects the 7B large-model run and heads_diverse (a colliding model key).
  * aggregate: exact arithmetic on hand-built instance JSONs; the frozen column contract for BOTH the
    per-instance CSV and the (family,s)+POOLED summary.
  * real-solver smoke (pyscipopt): a synthetic N=8,d=2,s=2 instance, brute-forced over all C(8,2)
    subsets, whose certified bracket must contain -- and (generous caps) attain -- the true optimum.

Mirrors the other analysis guards (tests/test_ceiling.py / test_absolute_bounds.py): no torch, and
numpy only where the real solver needs it, so the suite runs anywhere.
"""

import csv
import json
import math
import os
from itertools import combinations

import pytest

import full_key_solver as B

try:
    import pyscipopt  # noqa: F401
    HAS_SCIP = True
except Exception:                                          # pragma: no cover - env dependent
    HAS_SCIP = False


# --------------------------------------------------------------------------- primitives
def _brute(a, p, s):
    """(ES_true, argmin) by exhaustive enumeration of the C(N,s) subsets."""
    best, arg = float("inf"), None
    for c in combinations(range(len(p)), s):
        e = B.subset_es(a, p, list(c))
        if e < best:
            best, arg = e, list(c)
    return best, arg


def test_subset_es_matches_bruteforce_and_dims():
    # d=1: es({i,j}) = |a_i+a_j| / (p_i+p_j)
    a1 = [[1.0], [1.0], [0.5], [0.5]]
    p1 = [1.0, 1.0, 1.0, 1.0]
    assert B.subset_es(a1, p1, [0, 1]) == pytest.approx(1.0)
    assert B.subset_es(a1, p1, [2, 3]) == pytest.approx(0.5)
    # d=2: ||(3,4)|| / (1+1) = 2.5
    a2 = [[3.0, 4.0], [0.0, 0.0]]
    assert B.subset_es(a2, [1.0, 1.0], [0, 1]) == pytest.approx(2.5)
    # empty / zero-mass -> +inf (never a valid subset)
    assert math.isinf(B.subset_es(a1, p1, []))
    assert math.isinf(B.subset_es(a1, [0.0, 0.0, 1.0, 1.0], [0, 1]))


# --------------------------------------------------------------------------- MockBackend (bisect)
class ThresholdMock:
    """Feasible iff tau >= threshold, returning a fixed better subset; records every call's warm."""
    def __init__(self, opt_idx, threshold, dual=0.0):
        self.opt_idx = list(opt_idx)
        self.threshold = threshold
        self.dual = dual
        self.calls = []

    def feasible(self, a, p, s, tau, warm, time_cap):
        self.calls.append({"tau": tau, "warm": list(warm), "time_cap": time_cap})
        if tau >= self.threshold:
            return "feasible", self.dual, list(self.opt_idx), 0.01
        return "infeasible", self.dual, None, 0.01


class ScriptMock:
    """Returns a scripted list of (status, sol) responses in order (for the timeout path)."""
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def feasible(self, a, p, s, tau, warm, time_cap):
        self.calls.append({"tau": tau, "warm": list(warm)})
        st, sol = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
        return st, 0.0, (list(sol) if sol else None), 0.01


A1 = [[1.0], [1.0], [0.5], [0.5]]
P1 = [1.0, 1.0, 1.0, 1.0]                                   # es{0,1}=1.0 (warm), es{2,3}=0.5 (opt)


def test_bisect_certifies_to_tolerance():
    mk = ThresholdMock([2, 3], threshold=0.5)
    r = B.certify_bisect(A1, P1, 2, es_pool=1.0, warm_idx=[0, 1], backend=mk,
                         eps_rel=1e-3, tau_cap=10, inst_cap=100)
    assert r["status"] == "optimal" and r["certified"] is True
    tol = max(1e-3 * 1.0, 1e-12)
    assert r["es_misocp_lo"] <= 0.5 <= r["es_misocp_hi"] + 1e-12       # bracket contains ES
    assert r["es_misocp_hi"] - r["es_misocp_lo"] <= tol + 1e-12        # closed to tolerance
    assert r["es_misocp_hi"] == pytest.approx(0.5)                     # a real subset's es
    assert r["dual_bound"] == 0.0


def test_bisect_improvement_detected():
    # opt es 0.5 << es_pool 1.0 -> improved True
    mk = ThresholdMock([2, 3], threshold=0.5)
    r = B.certify_bisect(A1, P1, 2, 1.0, [0, 1], mk, eps_rel=1e-3, tau_cap=10, inst_cap=100)
    assert r["improved"] is True
    # a warm that is already optimal (threshold above es_pool never reached) -> no improvement
    mk2 = ThresholdMock([0, 1], threshold=1e9)             # never feasible below es_pool
    r2 = B.certify_bisect(A1, P1, 2, 1.0, [0, 1], mk2, eps_rel=1e-3, tau_cap=10, inst_cap=100)
    assert r2["improved"] is False and r2["es_misocp_hi"] == pytest.approx(1.0)


def test_bisect_warm_start_carried_between_solves():
    mk = ThresholdMock([2, 3], threshold=0.5)
    B.certify_bisect(A1, P1, 2, 1.0, [0, 1], mk, eps_rel=1e-3, tau_cap=10, inst_cap=100)
    warms = [c["warm"] for c in mk.calls]
    assert warms[0] == [0, 1]                               # first solve uses the given warm
    assert warms[-1] == [2, 3]                              # later solves carry the found subset
    assert any(w == [2, 3] for w in warms[1:])              # the update happened after a feasible hit


def test_bisect_timeout_leaves_valid_open_bracket():
    # feasible, then infeasible, then timeout -> stop with an open (but valid) bracket
    mk = ScriptMock([("feasible", [2, 3]), ("infeasible", None), ("timeout", None)])
    r = B.certify_bisect(A1, P1, 2, 1.0, [0, 1], mk, eps_rel=1e-6, tau_cap=10, inst_cap=100)
    assert r["status"] == "timeout" and r["certified"] is False
    assert r["es_misocp_lo"] <= r["es_misocp_hi"]           # still a valid bracket (lo <= hi)
    assert 0.0 <= r["es_misocp_lo"] and r["es_misocp_hi"] <= 1.0


def test_bisect_inst_cap_forces_timeout():
    # a zero-time-budget instance can do no solves -> immediate open-bracket timeout
    mk = ThresholdMock([2, 3], threshold=0.5)
    r = B.certify_bisect(A1, P1, 2, 1.0, [0, 1], mk, eps_rel=1e-3, tau_cap=10, inst_cap=0.0)
    assert r["status"] == "timeout" and r["n_solves"] == 0 and r["certified"] is False


def test_bisect_trivial_es_pool_zero():
    r = B.certify_bisect(A1, P1, 2, es_pool=0.0, warm_idx=[0, 1], backend=None,
                         eps_rel=1e-3, tau_cap=10, inst_cap=100)
    assert r["certified"] is True and r["improved"] is False
    assert r["n_solves"] == 0 and r["es_misocp_hi"] == 0.0 and r["es_misocp_lo"] == 0.0


def test_bisect_widens_when_warm_exceeds_es_pool():
    # warm es (0.5) reported es_pool slightly below it -> tau_hi widened, flagged
    mk = ThresholdMock([0, 1], threshold=1e9)              # never improves; just exercises the widen
    r = B.certify_bisect([[0.5], [0.5]], [1.0, 1.0], 2, es_pool=0.49, warm_idx=[0, 1],
                         backend=mk, eps_rel=1e-3, tau_cap=10, inst_cap=100)
    assert r["widened"] is True and r["es_misocp_hi"] == pytest.approx(0.5)


# --------------------------------------------------------------------------- Dinkelbach variant
class DinkMock:
    """Exact Dinkelbach subproblem oracle: returns the fixed optimum subset and the exact shifted
    value ||sum a|| - lam*(p^T x) computed from that subset."""
    def __init__(self, opt_idx):
        self.opt_idx = list(opt_idx)
        self.calls = []

    def minimize_shift(self, a, p, s, lam, warm, time_cap):
        self.calls.append(lam)
        g = sum(p[j] for j in self.opt_idx)
        norm = B.subset_es(a, p, self.opt_idx) * g          # ||sum a_j||
        return norm - lam * g, list(self.opt_idx), 0.01, "optimal", 0.0


def test_dinkelbach_certifies_and_improves():
    mk = DinkMock([2, 3])                                   # opt es 0.5, warm es 1.0
    r = B.certify_dinkelbach(A1, P1, 2, es_pool=1.0, warm_idx=[0, 1], backend=mk,
                             eps_rel=1e-3, tau_cap=10, inst_cap=100)
    assert r["certified"] is True and r["improved"] is True
    assert r["es_misocp_hi"] == pytest.approx(0.5) and r["es_misocp_lo"] == pytest.approx(0.5)
    assert r["status"] == "optimal"


# --------------------------------------------------------------------------- MANIFEST
def _write_run(tmp_path, model, tag, incl_bad=True):
    """A tiny hand-written heads.json under runs/<tag>/ (read back via jsonio.load_json)."""
    rd = tmp_path / "runs" / tag
    rd.mkdir(parents=True, exist_ok=True)
    recs = []
    for s in B.BUDGETS:
        for ex in range(2):
            for layer in range(4):
                for head in range(3):
                    dm = ((layer * 3 + head) + ex * 12) / 24.0        # spread 0..~1 for deciles
                    recs.append(dict(example=ex, layer=layer, head=head, row=100 + layer, s=s,
                                     N=200 + layer, dropped_mass=dm,
                                     ES=0.5 + 0.01 * (layer + head), es_mass=1.0 + 0.01 * (layer + head)))
    if incl_bad:                                            # two rows that MUST be excluded
        recs.append(dict(example=0, layer=0, head=0, row=999, s=8, N=200, dropped_mass=0.0,
                         ES=0.0, es_mass=1.0))              # ES <= 0
        recs.append(dict(example=0, layer=0, head=1, row=999, s=8, N=200, dropped_mass=0.0,
                         ES=0.5, es_mass=0.0))              # es_mass <= 0
    with open(rd / "heads.json", "w") as f:
        json.dump({"report": {"model": model}, "records": recs}, f)
    return (model, str(rd))


def test_manifest_determinism_byte_identical(tmp_path):
    runs = (_write_run(tmp_path, "org/AA", "heads20_AA"),
            _write_run(tmp_path, "org/BB", "heads20_BB"))
    rows1, _ = B.build_manifest(runs, per_cell=3)
    rows2, _ = B.build_manifest(runs, per_cell=3)
    o1 = str(tmp_path / "m1.csv")
    o2 = str(tmp_path / "m2.csv")
    B._write_csv(o1, B.MANIFEST_COLS, rows1)
    B._write_csv(o2, B.MANIFEST_COLS, rows2)
    with open(o1, "rb") as f1, open(o2, "rb") as f2:
        assert f1.read() == f2.read()                      # byte-identical
    # header contract
    with open(o1) as f:
        assert f.readline().rstrip("\n") == ",".join(B.MANIFEST_COLS)


def test_manifest_stratification_covers_every_nonempty_cell(tmp_path):
    runs = (_write_run(tmp_path, "org/AA", "heads20_AA"),
            _write_run(tmp_path, "org/BB", "heads20_BB"))
    rows, meta = B.build_manifest(runs, per_cell=3)
    assert meta["n_rows"] == len(rows) and rows
    for model, rd in runs:
        blob = json.load(open(os.path.join(rd, "heads.json")))
        elig, _ = B.eligible_rows(model, blob)
        fam = B._short(model)
        for s in B.BUDGETS:
            grp = [r for r in elig if r["s"] == s]
            B._assign_deciles(grp)
            elig_decs = {r["_decile"] for r in grp}
            man_decs = {r["_decile"] for r in rows if r["family"] == fam and r["s"] == s}
            assert elig_decs <= man_decs, (fam, s, elig_decs - man_decs)


def test_manifest_excludes_nonpositive_and_counts(tmp_path):
    runs = (_write_run(tmp_path, "org/AA", "heads20_AA", incl_bad=True),)
    rows, meta = B.build_manifest(runs, per_cell=6)
    assert meta["excluded_total"] == 2                     # the two bad rows
    assert not any(r["row"] == 999 for r in rows)          # never sampled
    # the manifest es_pool is the record ES (positive) and es_mass positive by construction
    assert all(r["es_pool"] > 0.0 and r["es_mass"] > 0.0 for r in rows)


def test_provenance_guard_rejects_forbidden():
    with pytest.raises(SystemExit):
        B.parse_runs("Qwen/Qwen2.5-7B=heads_x", include_14b=False)       # the 7B large-model run
    with pytest.raises(SystemExit):
        B.parse_runs("org/X=heads_diverse", include_14b=False)        # colliding model key
    with pytest.raises(SystemExit):
        B.parse_runs("org/X=heads20_*", include_14b=False)             # glob metacharacter
    # the default four 20-document families pass, and --include-14b appends exactly the 14B run
    default = B.parse_runs(None, include_14b=False)
    assert default == B.PROVENANCE_20DOC
    with14 = B.parse_runs(None, include_14b=True)
    assert with14[-1] == B.METHOD_14B and len(with14) == len(B.PROVENANCE_20DOC) + 1


# --------------------------------------------------------------------------- AGGREGATE
def _rec(model, fam, ex, layer, head, row, s, es_pool, hi, lo, cert, imp, status, t):
    return dict(model=model, family=fam, example=ex, layer=layer, head=head, row=row, s=s, N=100,
                dropped_mass=0.5, es_pool=es_pool, es_mass=2.0, es_misocp_hi=hi, es_misocp_lo=lo,
                certified=cert, improved=imp, status=status, n_solves=5, dual_bound=0.0,
                solve_time_total=t, widened=False, method="bisect", es_pool_npz=es_pool)


def _dump_solved(sd, recs):
    os.makedirs(sd, exist_ok=True)
    for r in recs:
        with open(os.path.join(sd, B._out_name(r)), "w") as f:
            json.dump(r, f)


def test_aggregate_exact_arithmetic(tmp_path):
    sd = str(tmp_path / "solve")
    recs = [
        _rec("org/AA", "AA", 0, 0, 0, 1, 8, 1.0, 0.5, 0.49, True, True, "optimal", 1.0),   # ratio .5
        _rec("org/AA", "AA", 0, 0, 1, 1, 8, 1.0, 0.8, 0.79, True, True, "optimal", 2.0),   # ratio .8
        _rec("org/AA", "AA", 0, 1, 0, 1, 8, 1.0, 1.0, 0.99, True, False, "optimal", 3.0),  # no improve
        _rec("org/AA", "AA", 0, 1, 1, 1, 8, 1.0, 0.9, 0.20, False, True, "timeout", 4.0),  # open .7
    ]
    _dump_solved(sd, recs)
    order, summ, cov = B.aggregate(sd, str(tmp_path / "solver_misocp.csv"),
                                   str(tmp_path / "solver_summary.csv"), manifest_path=None)
    row = next(r for r in summ if r["family"] == "AA" and r["s"] == 8)
    assert row["n"] == 4
    assert row["certified_frac"] == pytest.approx(0.75)               # 3/4
    assert row["improved_frac"] == pytest.approx(0.75)                # 3/4
    assert row["improvement_med"] == pytest.approx(0.8)               # median [.5,.8,.9]
    assert row["improvement_p90"] == pytest.approx(0.88)              # p90 [.5,.8,.9]
    assert row["timeout_frac"] == pytest.approx(0.25)                 # 1/4
    assert row["med_open_gap_rel"] == pytest.approx(0.7)              # (0.9-0.2)/1.0
    assert row["solve_time_med"] == pytest.approx(2.5)                # median [1,2,3,4]
    # a POOLED block over the same budget mirrors the single family here
    pooled = next(r for r in summ if r["family"] == B.POOLED and r["s"] == 8)
    assert pooled["n"] == 4 and pooled["certified_frac"] == pytest.approx(0.75)


def test_aggregate_csv_column_contracts(tmp_path):
    sd = str(tmp_path / "solve")
    recs = [_rec("org/AA", "AA", 0, 0, 0, 1, 8, 1.0, 0.5, 0.49, True, True, "optimal", 1.0),
            _rec("org/BB", "BB", 0, 0, 0, 1, 4, 0.0, 0.0, 0.0, True, False, "optimal", 0.0)]  # trivial
    _dump_solved(sd, recs)
    om = str(tmp_path / "solver_misocp.csv")
    os_ = str(tmp_path / "solver_summary.csv")
    order, summ, cov = B.aggregate(sd, om, os_, manifest_path=None)
    with open(om) as f:
        rd = list(csv.reader(f))
    assert rd[0] == B.MISOCP_COLS                           # frozen per-instance header
    assert all(len(r) == len(B.MISOCP_COLS) for r in rd[1:])
    body = [dict(zip(B.MISOCP_COLS, r)) for r in rd[1:]]
    assert {b["family"] for b in body} == {"AA", "BB"}
    assert {b["status"] for b in body} == {"optimal"}
    assert {b["certified"] for b in body} == {"1"}         # bools -> 0/1
    with open(os_) as f:
        sr = list(csv.reader(f))
    assert sr[0] == B.SUMMARY_COLS                          # frozen summary header
    assert all(len(r) == len(B.SUMMARY_COLS) for r in sr[1:])


def test_aggregate_manifest_join_reports_coverage(tmp_path):
    # manifest has 3 rows; only 2 solved -> coverage reports 1 missing
    runs = (_write_run(tmp_path, "org/AA", "heads20_AA", incl_bad=False),)
    rows, _ = B.build_manifest(runs, per_cell=1)
    man_path = str(tmp_path / "solver_manifest.csv")
    B._write_csv(man_path, B.MANIFEST_COLS, rows[:3])
    sd = str(tmp_path / "solve")
    solved = []
    for row in rows[:2]:
        rr = dict(row)
        rr.update(es_misocp_hi=float(row["es_pool"]), es_misocp_lo=0.4, certified=True,
                  improved=False, status="optimal", n_solves=3, dual_bound=0.0,
                  solve_time_total=0.5, widened=False, method="bisect", es_pool_npz=float(row["es_pool"]))
        solved.append(rr)
    _dump_solved(sd, solved)
    order, summ, cov = B.aggregate(sd, str(tmp_path / "o.csv"), str(tmp_path / "s.csv"),
                                   manifest_path=man_path)
    assert cov["n_manifest"] == 3 and cov["n_solved"] == 2 and cov["n_missing"] == 1


# --------------------------------------------------------------------------- real solver smoke
@pytest.mark.skipif(not HAS_SCIP, reason="needs pyscipopt")
def test_scip_smoke_bruteforce_bracket():
    """N=8, d=2, s=2 with known vectors: the certified MISOCP bracket must CONTAIN the brute-force
    optimum and (generous caps) ATTAIN it, with the warm subset accepted at tau=es_pool*(1+1e-9)."""
    p = [0.20, 0.20, 0.15, 0.15, 0.10, 0.10, 0.05, 0.05]
    a = [[1.0, 0.5], [0.9, -0.4], [0.2, 0.7], [-0.3, 0.2],
         [0.05, -0.9], [0.6, 0.1], [0.30, -0.28], [-0.32, 0.30]]
    s = 2
    es_true, arg = _brute(a, p, s)
    assert es_true > 0.0
    warm = [0, 1]                                          # top-mass pair (deliberately sub-optimal)
    es_pool = B.subset_es(a, p, warm)
    assert es_pool > es_true                               # so an improvement exists to certify

    backend = B.ScipBackend()
    # the warm subset is accepted at a threshold just above its own es
    assert backend.warm_accepted(a, p, s, es_pool * (1 + 1e-9), warm) is True

    r = B.certify_bisect(a, p, s, es_pool, warm, backend, eps_rel=1e-4, tau_cap=60, inst_cap=180)
    assert r["status"] == "optimal" and r["certified"] is True
    # the certified bracket contains the true optimum ...
    assert r["es_misocp_lo"] <= es_true + 1e-6
    assert es_true <= r["es_misocp_hi"] + 1e-6
    # ... and (generous caps) attains it: es_misocp_hi is the true global optimum's es
    assert r["es_misocp_hi"] == pytest.approx(es_true, abs=1e-4)
    assert r["improved"] is True
