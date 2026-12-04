"""The native-budget INCUMBENT anchor: how much of the top-mass -> dense gap a REAL, deployable
subset already closes at the native budgets s in {64,128,256}, in one convention that also spans the
small-budget grid s in {4,8,16,32} -> the provenance CSV of record (``out/high_budget_anchor.csv``).
No new captures, no model loads, no solves: it re-reduces per-instance scalars already recorded in runs/.

THE OBJECT. For
an attention-row instance (p in R^N summing to 1, centred atoms a_j = p_j (v_j - mu) in R^d) at budget
s, the forced-weight subset error of a size-s subset A and its size-s optimum are

        es(A) = || sum_{j in A} a_j ||_2 / sum_{j in A} p_j ,      ES(s) = min_{|A|=s} es(A)

and, since keeping every key recovers mu exactly (dense residual == 0), the WHOLE gap from the
deployed top-mass subset down to dense IS ``es_mass``. The ceiling analysis (ceiling.py) reports the ORACLE closable share
1 - ES/es_mass at s <= 32, where ES is available as an exact pool optimum. At s in {64,128,256} there
is NO ES oracle (audit_selectors_high.py: "no ES oracle at native budgets (combinatorially infeasible)"), so this
panel anchors the same gap from the INCUMBENT side instead:

        c_inc = 1 - es_bal / es_mass        (the BALANCING-INCUMBENT closable share)

``es_bal`` is the balancing selector's residual -- a REAL subset's error, hence an UPPER bound on
ES(s) -- so c_inc is a valid LOWER bound on the true closable share 1 - ES(s)/es_mass. Two things
follow, and both are the point of the table:

  * every number here is achieved by a subset you can actually build (no oracle, no solver), so it is
    a floor on what is closable, not an estimate of it;
  * the s = 4..256 rows are ONE convention end to end (balancing-incumbent closure, NOT the ceiling analysis's oracle
    closure 1 - ES/es_mass), so the native-budget rows continue the small-budget ceiling panel without
    a definitional break. Read against the ceiling analysis: c_inc <= closure_oracle at every budget by construction.

CONVENTIONS (all inherited, none new).
  * Degenerate es_mass <= 0 (dense already attained by the top-mass subset): c_inc := 0 -- ceiling.
    instance_from_record's zero-mass branch. Such rows are COUNTED in n (and in n_zero_mass) and enter
    the c_inc quantiles as zeros; they can never be a win. ``med_bal_over_mass`` is the one column
    taken over the es_mass > 0 rows only.
  * Material win: es_mass > 0 and es_bal <= 0.9 * es_mass (the repo-wide >=10% convention; ceiling
    uses it verbatim for ES). Denominator = n, so zero-mass rows dilute the fraction exactly as in the ceiling analysis.
  * Quantiles: linear interpolation over finite values (full_key_solver.quantile / ceiling.quantile).
  * Float format %.6g.

PROVENANCE (explicit paths -- NEVER glob runs/heads_*: runs/heads_diverse reports the same model key
'Qwen/Qwen2.5-1.5B' as the prose run, so the two would collide). Two
families only, because the native-budget capture (the high-budget selector audit) exists for exactly these two:

  s in {64,128,256}   runs/selectors_high_<model>/selectors_high.json          3 docs x all layers x all heads x 6 rows
  s in {4,8,16,32}    runs/heads20_<model>/heads.json.gz 20-doc population, RESTRICTED to
                      example in {0,1,2} so the small-budget rows are the SAME three-document slice
                      as the native-budget rows (a 20-doc small-budget row would not be comparable).

Every blob's report.model is checked against the expected model id (the guard against a colliding
model key such as heads_diverse's).

CONSISTENCY GATE (hard; runs before anything is written). Re-derive, from the audit_selectors_high records alone,
the out/selectors_high.csv cell from analyze_selectors_high.py (family=Qwen2.5-1.5B, method=snapkv, reading=pq,
s=64), column med_over_mass (1.8065 in the paper's run), under analyze_selectors_high.method_row's qualification
rule (es_method, dropped_mass, es_mass>0 and es_bal>0 all finite). Mismatch > 0.01 aborts: it would mean this
module is parsing the native-budget records differently from the analyzer that produced that table.

Determinism: BASE_SEED = 20260710 (the fixed base, shared across the suite) is declared for
provenance only -- this panel is a pure deterministic reduction and consumes no RNG stream. Pure
stdlib (no numpy/torch/pandas): runs on CPU.

Usage:
    python code/high_budget_anchor.py                       # -> out/high_budget_anchor.csv
    python code/high_budget_anchor.py --out out/high_budget_anchor.csv
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import paths
import provenance
from jsonio import load_json  # transparent .gz (the 20-doc captures are written as .json.gz)

# --------------------------------------------------------------------------- registered constants
BASE_SEED = 20260710                                    # fixed base; no RNG used
NATIVE_BUDGETS = (64, 128, 256)                         # the high-budget selector audit native grid (no ES oracle)
SMALL_BUDGETS = (4, 8, 16, 32)                          # the ceiling and full-key solver grid (ES oracle available)
ALL_BUDGETS = SMALL_BUDGETS + NATIVE_BUDGETS
SLICE_EXAMPLES = frozenset({0, 1, 2})                   # the audit_selectors_high three-document slice
WIN_TOL = 0.9                                           # material win iff es_bal <= 0.9 * es_mass
POOLED = "POOLED"

# model -> (native-budget audit_selectors_high blob, small-budget measurement blob), both relative to paths.RUNS.
# Explicit paths only -- see the module docstring hazard note.
PROVENANCE: Tuple[Tuple[str, str, str], ...] = (
    ("Qwen/Qwen2.5-1.5B",      "selectors_high_Qwen_Qwen2.5-1.5B/selectors_high.json",
                               "heads20_Qwen_Qwen2.5-1.5B/heads.json"),
    ("allenai/OLMo-2-0425-1B", "selectors_high_allenai_OLMo-2-0425-1B/selectors_high.json",
                               "heads20_allenai_OLMo-2-0425-1B/heads.json"),
)

# The selectors_high.csv cell the gate reproduces (out/selectors_high.csv), and its tolerance.
GATE_CELL = ("Qwen2.5-1.5B", "snapkv", "pq", 64)
GATE_FIELD = "es_snapkv"
GATE_COL = "med_over_mass"
GATE_TOL = 0.01

CSV_COLS = ["family", "s", "n", "n_zero_mass", "med_c_inc", "q10_c_inc", "q90_c_inc",
            "frac_bal_win", "med_bal_over_mass", "med_dropped_mass"]


# --------------------------------------------------------------------------- generic helpers
def _short(model: str) -> str:
    """Family label = trailing path component."""
    return model.split("/")[-1]


def _finite(x) -> bool:
    """analyze_selectors_high._finite: a real, finite number (bools excluded by the isinstance chain)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _fmt(x) -> str:
    """The suite's CSV float format: %.6g, explicit inf/nan, passthrough for str/int/bool."""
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
    ys = sorted(float(x) for x in xs if _finite(x))
    if not ys:
        return float("nan")
    pos = q * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


# --------------------------------------------------------------------------- instance reduction
def instance_from_record(r: dict) -> dict:
    """The per-instance incumbent decomposition from one record (audit_selectors_high or measurement). Recorded
    scalars only -- no model load, no recompute of es_mass/es_bal. The zero-mass branch is ceiling.
    instance_from_record's: nothing to close, so c_inc := 0 and the row can never be a win."""
    es_mass = float(r["es_mass"])
    es_bal = float(r["es_bal"])
    zero_mass = not (es_mass > 0.0)
    if zero_mass:
        c_inc = 0.0
        bal_over_mass: Optional[float] = None            # undefined; excluded from its median
    else:
        c_inc = 1.0 - es_bal / es_mass
        bal_over_mass = es_bal / es_mass
    return {
        "c_inc": c_inc,
        "bal_over_mass": bal_over_mass,
        "win": 1 if (not zero_mass and es_bal <= WIN_TOL * es_mass) else 0,
        "zero_mass": zero_mass,
        "dropped_mass": float(r["dropped_mass"]),
    }


def anchor_row(family: str, s: int, insts: List[dict]) -> dict:
    """One (family, s) [or (POOLED, s)] row: counts + the five incumbent-anchor statistics."""
    n = len(insts)
    c_inc = [r["c_inc"] for r in insts]
    bom = [r["bal_over_mass"] for r in insts if r["bal_over_mass"] is not None]
    return {
        "family": family, "s": int(s), "n": n,
        "n_zero_mass": sum(1 for r in insts if r["zero_mass"]),
        "med_c_inc": quantile(c_inc, 0.5),
        "q10_c_inc": quantile(c_inc, 0.10),
        "q90_c_inc": quantile(c_inc, 0.90),
        "frac_bal_win": (sum(r["win"] for r in insts) / n) if n else float("nan"),
        "med_bal_over_mass": quantile(bom, 0.5),
        "med_dropped_mass": quantile([r["dropped_mass"] for r in insts], 0.5),
    }


# --------------------------------------------------------------------------- loading
def _abs(rel: str) -> str:
    return rel if os.path.isabs(rel) else os.path.join(paths.RUNS, rel)


def _guard_model(path: str, blob: dict, model: str) -> None:
    """Abort loudly if report.model != the expected id."""
    rep_model = (blob.get("report", {}) or {}).get("model")
    if rep_model != model:
        raise SystemExit(f"provenance mismatch: {path} reports model {rep_model!r}, expected "
                         f"{model!r} (a colliding model key, e.g. heads_diverse? -- use explicit paths only)")


def load_native(rel: str, model: str) -> Tuple[Dict[int, List[dict]], List[dict], Dict]:
    """Read one runs/selectors_high_*/selectors_high.json -> ({s: [instances]} over NATIVE_BUDGETS, raw records, meta).
    The raw records are returned as well because the consistency gate re-reads the per-method fields;
    one blob is resident at a time (the caller drops it before the next family)."""
    path = _abs(rel)
    with open(path) as f:
        blob = json.load(f)
    _guard_model(path, blob, model)
    recs = blob.get("records", [])
    out: Dict[int, List[dict]] = {s: [] for s in NATIVE_BUDGETS}
    for r in recs:
        s = r.get("s")
        if s in out:
            out[s].append(instance_from_record(r))
    meta = {"path": path, "n_records": len(recs),
            "n_by_s": {s: len(out[s]) for s in NATIVE_BUDGETS}}
    return out, recs, meta


def load_small(rel: str, model: str) -> Tuple[Dict[int, List[dict]], Dict]:
    """Read one runs/heads20_*/heads.json[.gz] -> {s: [instances]} over SMALL_BUDGETS, RESTRICTED
    to example in SLICE_EXAMPLES so the small-budget rows are the same three-document slice as the
    native-budget rows. One json.load per family, then the raw blob is dropped (200 MB decompressed --
    never hold two at once; ceiling.load_family convention)."""
    path = _abs(rel)
    blob = load_json(path)
    _guard_model(path, blob, model)
    out: Dict[int, List[dict]] = {s: [] for s in SMALL_BUDGETS}
    n_all = n_slice = 0
    for r in blob.get("records", []):
        s = r.get("s")
        if s not in out:
            continue
        n_all += 1
        if int(r["example"]) not in SLICE_EXAMPLES:
            continue
        n_slice += 1
        out[s].append(instance_from_record(r))
    meta = {"path": path, "n_records_at_budgets": n_all, "n_in_slice": n_slice,
            "n_by_s": {s: len(out[s]) for s in SMALL_BUDGETS}}
    return out, meta


# --------------------------------------------------------------------------- consistency gate
def _recorded_cell(csv_path: str, family: str, method: str, reading: str, s: int,
                    col: str) -> Optional[float]:
    """The selectors_high.csv value (out/ by default) at (family, method, reading, s), column ``col``."""
    import csv as _csv
    with open(csv_path, newline="") as f:
        for row in _csv.DictReader(f):
            if (row["family"] == family and row["method"] == method
                    and row["reading"] == reading and int(row["s"]) == s):
                return float(row[col])
    return None


def gate_median_over_mass(records: List[dict], s: int, es_field: str) -> Tuple[float, int]:
    """Re-derive analyze_selectors_high.method_row's ``med_over_mass``: the median of es_method/es_mass over
    the records at budget ``s`` that QUALIFY there -- es_method, dropped_mass, es_mass and es_bal all
    finite with es_mass > 0 and es_bal > 0 (the analyzer drops the instances where top-mass is already
    exact and the binary label would be vacuous). statistics.median on an even count is the
    linear-interpolation median, so ``quantile(.,0.5)`` reproduces it exactly. Returns (median, n_qualifying)."""
    vals: List[float] = []
    for r in records:
        if r.get("s") != s:
            continue
        es_m, dm = r.get(es_field), r.get("dropped_mass")
        es_mass, es_bal = r.get("es_mass"), r.get("es_bal")
        if not (_finite(es_m) and _finite(dm) and _finite(es_mass) and es_mass > 0
                and _finite(es_bal) and es_bal > 0):
            continue
        vals.append(es_m / es_mass)
    return quantile(vals, 0.5), len(vals)


def run_gate(records_by_family: Dict[str, List[dict]], csv_path: str) -> dict:
    """The hard consistency gate (see the module docstring). Returns the verdict dict; raises
    SystemExit on mismatch or if the reference cell / family is missing."""
    family, method, reading, s = GATE_CELL
    recs = records_by_family.get(family)
    if recs is None:
        raise SystemExit(f"consistency gate: family {family!r} not among the loaded audit_selectors_high runs")
    if not os.path.exists(csv_path):
        raise SystemExit(f"consistency gate: {csv_path} (from analyze_selectors_high.py) not found")
    recorded = _recorded_cell(csv_path, family, method, reading, s, GATE_COL)
    if recorded is None:
        raise SystemExit(f"consistency gate: no {GATE_CELL} row in {csv_path}")
    got, n = gate_median_over_mass(recs, s, GATE_FIELD)
    delta = abs(got - recorded)
    verdict = {"family": family, "method": method, "reading": reading, "s": s, "n": n,
               "recorded": recorded, "recomputed": got, "delta": delta,
               "tol": GATE_TOL, "pass": bool(delta <= GATE_TOL), "csv": csv_path}
    if not verdict["pass"]:
        raise SystemExit(f"consistency gate FAILED: recomputed {GATE_COL}={got:.6g} vs selectors_high.csv "
                         f"{recorded:.6g} (|delta|={delta:.3g} > {GATE_TOL}) -- parsing mismatch")
    return verdict


# --------------------------------------------------------------------------- driver
def build(provenance: Sequence[Tuple[str, str, str]], gate_csv: str) -> Tuple[List[dict], Dict]:
    """Load every run family-by-family (one raw blob resident at a time), run the consistency gate,
    then assemble the per-(family, s) rows in provenance order followed by the POOLED-over-families
    rows, both at every budget in ALL_BUDGETS."""
    per_family: Dict[str, Dict[int, List[dict]]] = {}
    fam_order: List[str] = []
    meta_models: List[dict] = []
    gate_records: Dict[str, List[dict]] = {}
    for model, native_rel, small_rel in provenance:
        fam = _short(model)
        fam_order.append(fam)
        by_s: Dict[int, List[dict]] = {}
        nat, recs, nat_meta = load_native(native_rel, model)
        by_s.update(nat)
        gate_records[fam] = recs
        sml, sml_meta = load_small(small_rel, model)
        by_s.update(sml)
        per_family[fam] = by_s
        meta_models.append({"model": model, "family": fam, "native": nat_meta, "small": sml_meta})

    gate = run_gate(gate_records, gate_csv)
    gate_records.clear()                                 # the raw native records are no longer needed

    rows: List[dict] = []
    for fam in fam_order:
        for s in ALL_BUDGETS:
            rows.append(anchor_row(fam, s, per_family[fam].get(s, [])))
    for s in ALL_BUDGETS:
        pooled: List[dict] = []
        for fam in fam_order:
            pooled += per_family[fam].get(s, [])
        rows.append(anchor_row(POOLED, s, pooled))
    return rows, {"models": meta_models, "gate": gate, "families": fam_order}


def report(rows: List[dict], meta: Dict) -> None:
    """Printed acceptance report."""
    gate = meta["gate"]
    print("=== native-budget incumbent anchor -- acceptance report ===")
    print("  object: c_inc = 1 - es_bal/es_mass, the BALANCING-INCUMBENT closable share of the")
    print("          top-mass -> dense gap. es_bal is a REAL subset's error (es_bal >= ES(s)), so")
    print("          c_inc <= 1 - ES(s)/es_mass: a valid LOWER bound on the true closable share.")
    print("          NOT the ceiling analysis's oracle closure -- one convention across s = 4..256.")
    print("-- provenance (explicit paths; heads_diverse deliberately excluded) --")
    for m in meta["models"]:
        nat, sml = m["native"], m["small"]
        print(f"  {m['family']:16s} native  n={nat['n_records']:<6} "
              f"n/budget(64/128/256)={'/'.join(str(nat['n_by_s'][s]) for s in NATIVE_BUDGETS):<18} "
              f"{nat['path']}")
        print(f"  {'':16s} small   n={sml['n_in_slice']:<6} "
              f"n/budget(4/8/16/32)={'/'.join(str(sml['n_by_s'][s]) for s in SMALL_BUDGETS):<18} "
              f"{sml['path']}")
        print(f"  {'':16s}         (20-doc population restricted to example in "
              f"{sorted(SLICE_EXAMPLES)}: {sml['n_in_slice']}/{sml['n_records_at_budgets']} records)")
    print("-- consistency gate: re-derive the selectors_high.csv cell from the native records --")
    print(f"  cell (family={gate['family']}, method={gate['method']}, reading={gate['reading']}, "
          f"s={gate['s']}) column {GATE_COL}")
    print(f"  csv={gate['recorded']:.6g}  recomputed={gate['recomputed']:.6g}  "
          f"|delta|={gate['delta']:.3g} <= tol={gate['tol']}  n_qualifying={gate['n']}   "
          f"verdict: {'PASS' if gate['pass'] else 'FAIL'}")
    print(f"  source: {gate['csv']}")

    hdr = (f"  {'family':16s} {'s':>4} {'n':>6} {'n_zm':>5} {'med c_inc':>10} {'q10':>9} {'q90':>9} "
           f"{'frac_win':>9} {'med bal/mass':>13} {'med drop_m':>11}")
    for scope in ("family", "pooled"):
        want_pooled = (scope == "pooled")
        print(f"-- {'POOLED (both families)' if want_pooled else 'per-family'} incumbent closure "
              f"c_inc = 1 - es_bal/es_mass (s<=32: 3-doc slice of the 20-document run; s>=64: audit_selectors_high) --")
        print(hdr)
        for r in rows:
            if (r["family"] == POOLED) != want_pooled:
                continue
            mark = " " if r["s"] in NATIVE_BUDGETS else "."
            print(f" {mark}{r['family']:16s} {r['s']:>4} {r['n']:>6} {r['n_zero_mass']:>5} "
                  f"{r['med_c_inc']:>10.4f} {r['q10_c_inc']:>9.4f} {r['q90_c_inc']:>9.4f} "
                  f"{r['frac_bal_win']:>9.4f} {r['med_bal_over_mass']:>13.4f} "
                  f"{r['med_dropped_mass']:>11.4f}")
    print("  ('.' = small-budget continuity row from the 20-document measurement run; blank = native-budget row from the high-budget selector audit)")
    print("  reading: c_inc is achieved by a subset you can build -- a FLOOR on the closable share,")
    print("           not an estimate of it; a certified ceiling at s in {64,128} needs a MISOCP")
    print("           harness (not included in this release), not this table.")
    print("=== report end ===")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="The native-budget incumbent anchor (the module "
                                             "docstring is the spec of record).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "high_budget_anchor.csv"))
    ap.add_argument("--gate-csv", default=os.path.join(paths.RESULTS, "selectors_high.csv"),
                    help="the high-budget selector audit table (from analyze_selectors_high.py) that the consistency gate reproduces")
    ap.add_argument("--runs", nargs="+", default=None, metavar="MODEL=RUNFILE[,RUNFILE]",
                    help="analyse these runs instead of the paper's list (paths relative to the "
                         "runs dir); default: the paper's list, minus runs not captured")
    args = ap.parse_args(argv)

    prov = (provenance.override(args.runs, PROVENANCE) if args.runs
            else provenance.present(PROVENANCE, "high_budget_anchor"))
    rows, meta = build(prov, args.gate_csv)
    _write_csv(args.out, CSV_COLS, rows)
    report(rows, meta)
    print(f"wrote {args.out} ({len(rows)} rows, {len(CSV_COLS)} cols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
