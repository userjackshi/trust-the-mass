"""Allocation-panel analyzer (App. B.6, "Cross-head budget allocation"): at a MATCHED total budget, allocate per-head
budgets by the map (Figure 3) vs uniform vs mass-greedy (Ada-KV's objective) vs PyramidKV, and score
each allocation x selector on BOTH the raw reconstruction error (already in ``out/selector_allocation.csv``)
AND ceiling.py's floor-normalised scale -- what fraction of the top-mass->dense gap is closable at the
allocated budget, and how much of the CLOSABLE gap the selector actually recovers. Pure stdlib, no
torch/numpy; reads the finished ``selectors.json`` (or, under --runs, ``heads.json[.gz]``) blobs
and re-reduces their per-instance records -- no new captures, no model loads.

WHAT THIS ADDS OVER selector_allocation.csv (which carries agg_es / agg_retained_mass / frac_cells_upgraded /
agg_es_flatcells / agg_es_peakedcells per (family, s_uniform, allocator, selector)):

  * The whole allocation machinery is REUSED verbatim from ``analyze_selectors`` -- ``alloc_rows`` produces
    selector_allocation.csv's ALLOC_COLS byte-for-byte, and the same ``alloc_uniform`` / ``alloc_adakv``
    (= mass-greedy Ada-KV) / ``alloc_pyramidkv`` / ``alloc_map`` decide each cell's budget here. So
    budget_allocation is a faithful SUPERSET of selector_allocation (the consistency gate below proves it, <= 1e-6).

  * FLOOR-NORMALISED SCORING (the errors es and ES of §2; ceiling.instance_from_record). For each complete
    (layer, head) cell at ITS allocated budget b_c, from the cell-median es_mass / ES / es_sel
    (es_sel = es_mass for the top-mass selector, es_bal for balancing):
        closure_oracle    = 1 - ES / es_mass            the ORACLE-closable fraction of the top-mass
                                                         gap (what the size-b_c candidate-set optimum
                                                         ES_pool of Definition 2.2 removes;
                                                         selector-independent -- the closable ceiling).
        recovery_closable = (es_mass - es_sel) / (es_mass - ES)   the fraction of the CLOSABLE gap
                                                         (es_mass - ES) the selector recovers; in [0,1]
                                                         when ES <= es_sel <= es_mass, == 1 iff
                                                         es_sel == ES. Top-mass recovers 0 by
                                                         construction (es_sel == es_mass), so the
                                                         column is the selector's closable-gap bite.
    Guards (division by the gap): a cell with es_mass == ES has NO closable gap -- it contributes
    recovery 1.0 when es_sel == ES (the selector already sits on the floor) else it is EXCLUDED from
    the recovery aggregate and COUNTED in n_recovery_excluded; es_mass == 0 (dense already attained)
    -> closure_oracle := 0 (ceiling.py's convention). ES <= es_bal, es_mass hold at the cell-median level (order
    statistics preserve the per-instance ES <= es_sel), so recovery <= 1 always; balancing worse than
    top-mass on a cell gives recovery < 0 (kept, not clamped).
    Aggregated per (family, s_uniform, allocator, selector) as the median over cells (ceiling.py's convention)
    AND the mean over cells (audit_selectors's convention for the shared agg_es columns), for direct comparability.

  * CLUSTER-BOOTSTRAP CI on the main comparison, map allocator vs uniform (selector fixed), written
    to a SEPARATE ``out/budget_allocation_delta.csv`` (one row per (family, s_uniform, selector)) -- a delta does
    not belong on a single-allocator row, and keeping budget_allocation.csv's row universe identical to
    selector_allocation.csv keeps the gate clean. delta_es_map_vs_uniform = agg_es(map) - agg_es(uniform) (lower es
    is better, so NEGATIVE = map wins). The allocation is FIXED (computed once on the full cell set);
    the bootstrap resamples whole CELLS with replacement (each cell is a cluster of pre-aggregated
    per-instance medians) B times and recomputes the paired mean-delta -- it quantifies sampling
    variability over the cell population, not allocator instability. One content-addressed stream per
    (family, s_uniform) (seed (BASE_SEED<<16)^crc32("<SEED_NAMESPACE>|family|s"), shared by both selectors on the
    SAME resample -> paired), mirroring ceiling; no wall-clock seeds -> byte-identical re-runs.

CONSISTENCY GATE (hard): on every (family, s_uniform, allocator, selector) row shared with
``out/selector_allocation.csv`` (from analyze_selectors.py), budget_allocation's agg_es and agg_retained_mass
must reproduce it to <= 1e-6. Because the shared columns come STRAIGHT from analyze_selectors.alloc_rows on
the same records, the deviation is 0. The gate is enforced (SystemExit on any breach) under the DEFAULT
provenance and skipped under --runs (a different corpus -- the numbers are SUPPOSED to move).

PROVENANCE (explicit paths, never a glob -- a glob can pick up a run whose model key would collide, e.g.
heads_diverse reports Qwen/Qwen2.5-1.5B). These four are exactly the selector_allocation.csv population, in the
dropped_mass_auc order (so the rows line up with that CSV). --runs overrides with
'model=rundir' (or 'model=path/to.json') pairs -- the loader is jsonio.load_json, so the
20-document runs at runs/heads20_<tag>/heads.json.gz resolve from the plain path
(measurement records carry the same ES / es_mass / es_bal / dropped_mass / layer / head / s schema).

Usage:
    python code/budget_allocation.py                                  # default runs -> budget_allocation.csv + budget_allocation_delta.csv (gate enforced)
    python code/budget_allocation.py --nboot 2000
    python code/budget_allocation.py --runs 'Qwen/Qwen2.5-1.5B=heads20_Qwen_Qwen2.5-1.5B' \
        'meta-llama/Llama-3.2-1B=heads20_meta-llama_Llama-3.2-1B' ...   # 20-document runs (gate skipped)
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import statistics as st
from typing import Dict, List, Optional, Sequence, Tuple

import paths
import provenance
import jsonio

# Reuse analyze_selectors' allocation machinery VERBATIM so budget_allocation is a faithful superset of selector_allocation.csv (the gate
# proves it). Importing analyze_selectors is side-effect-free (its work is under a __main__ guard) and pulls
# only stdlib (dropped_mass_auc/fig_dropped_mass are pure-stdlib too). ceiling's seed/quantile give the shared
# content-addressed bootstrap + linear-interpolation quantile.
import analyze_selectors as selmod
from analyze_selectors import (
    ALLOC_COLS, ALLOCATORS, SELECTORS, GRID,
    alloc_rows, alloc_uniform, alloc_adakv, alloc_pyramidkv, alloc_map,
    cell_grid_medians, _complete_cells, family_label,
)
from ceiling import BASE_SEED, _seed, quantile

# --------------------------------------------------------------------------- registered constants
SEED_NAMESPACE = "b12"                                 # fixed seed namespace of the published intervals; changing it changes every interval
S_UNIFORM = (8, 16)                                    # the matched-budget grid of record (audit_selectors default)
FLAT_THRESH = 0.25                                     # fig_head_map flat-cell threshold (audit_selectors default)
N_BOOT = 1000                                          # cluster-bootstrap replicates (ceiling/dropped_mass_auc default)
CI_LO, CI_HI = 0.025, 0.975                            # 95% percentile CI
EQ_TOL = 1e-12                                         # es_sel == ES equality guard (order-preserving medians)
GATE_TOL = 1e-6                                        # selector_allocation reproduction tolerance (hard requirement)

# The selector_allocation.csv population, VERBATIM and in-order.
# Explicit selectors.json relpaths (relative to paths.RUNS) -- never a glob.
PROVENANCE: Tuple[Tuple[str, str], ...] = (
    ("Qwen/Qwen2.5-1.5B",       "selectors_Qwen_Qwen2.5-1.5B/selectors.json"),
    ("meta-llama/Llama-3.2-1B", "selectors_meta-llama_Llama-3.2-1B/selectors.json"),
    ("allenai/OLMo-2-0425-1B",  "selectors_allenai_OLMo-2-0425-1B/selectors.json"),
    ("Qwen/Qwen3-1.7B",         "selectors_Qwen_Qwen3-1.7B/selectors.json"),
)

# analyze_selectors' ALLOC_COLS (byte-for-byte with selector_allocation.csv) + ceiling.py's floor-normalised additions.
NEW_COLS = [
    "n_cells",
    "agg_closure_oracle", "agg_closure_oracle_mean",
    "agg_recovery_closable", "agg_recovery_closable_mean",
    "n_recovery_nogap", "n_recovery_excluded",
]
BUDGET_ALLOC_COLS = list(ALLOC_COLS) + NEW_COLS
BUDGET_DELTA_COLS = [
    "family", "s_uniform", "selector", "n_cells",
    "agg_es_uniform", "agg_es_map", "delta_es_map_vs_uniform",
    "delta_es_lo95", "delta_es_hi95", "n_boot",
]

_SEL_FIELD = {name: field for name, field in SELECTORS}   # topmass->es_mass, balancing->es_bal


# --------------------------------------------------------------------------- numeric helpers
def _rnd(x, nd: int = 6) -> float:
    """round to nd decimals (audit_selectors agg_* style), passing nan through for the CSV writer."""
    return round(x, nd) if isinstance(x, (int, float)) and math.isfinite(x) else float("nan")


def floor_norm_cell(es_mass: float, ES: float, es_sel: float, eq_tol: float = EQ_TOL
                    ) -> "Tuple[float, Optional[float], bool]":
    """The ceiling analysis per-cell floor-normalisation at one allocated budget. Returns
    (closure_oracle, recovery_closable_or_None, is_nogap):

      closure_oracle    = 1 - ES/es_mass          (0 when es_mass <= 0: dense already attained).
      recovery_closable = (es_mass - es_sel)/(es_mass - ES)  when the closable gap es_mass - ES > 0;
      is_nogap          = True when es_mass == ES (no closable gap). Then recovery is 1.0 if
                          es_sel == ES (selector already on the floor) else None (EXCLUDED from the
                          recovery aggregate but flagged so the caller can COUNT it).
    """
    closure_oracle = (1.0 - ES / es_mass) if es_mass > 0.0 else 0.0
    gap = es_mass - ES
    if gap > 0.0:
        return closure_oracle, (es_mass - es_sel) / gap, False
    if abs(es_sel - ES) <= eq_tol:                     # es_sel == ES: on the (degenerate) floor
        return closure_oracle, 1.0, True
    return closure_oracle, None, True                  # excluded-and-counted


# --------------------------------------------------------------------------- cell state / allocation
def _cell_state(records: List[dict]) -> dict:
    """The per-cell median maps + derived allocation inputs, replicating audit_selectors.alloc_rows EXACTLY
    (same cell_grid_medians / _complete_cells / retained-mass), plus the oracle floor ES that
    alloc_rows does not need but the floor-normalisation does. cells are complete at every GRID budget
    for dropped_mass/es_mass/es_bal (== alloc_rows' set); ES is complete on the same cells (verified)."""
    dm = cell_grid_medians(records, "dropped_mass")
    esm = cell_grid_medians(records, "es_mass")
    esb = cell_grid_medians(records, "es_bal")
    esE = cell_grid_medians(records, "ES")
    cells = _complete_cells(dm, esm, esb)
    rm = {c: {g: 1.0 - dm[c][g] for g in GRID} for c in cells}
    dm8 = {c: dm[c][8] for c in cells}
    return {"esm": esm, "esb": esb, "esE": esE, "cells": cells, "rm": rm, "dm8": dm8}


def _allocations(state: dict, s_u: int) -> "Dict[str, Dict[Tuple[int, int], int]]":
    """{allocator: {cell: budget}} at s_u, via the audit_selectors allocators (identical to alloc_rows)."""
    cells, rm, dm8 = state["cells"], state["rm"], state["dm8"]
    return {
        "uniform": alloc_uniform(cells, s_u),
        "adakv": alloc_adakv(cells, rm, s_u),
        "pyramidkv": alloc_pyramidkv(cells, s_u),
        "map": alloc_map(cells, dm8, s_u),
    }


def _es_map(state: dict, sel_field: str) -> "Dict[Tuple[int, int], Dict[int, float]]":
    return state["esm"] if sel_field == "es_mass" else state["esb"]


# --------------------------------------------------------------------------- budget_allocation rows
def allocation_rows(records: List[dict], family: str, s_us: Sequence[int], flat_thr: float
                   ) -> List[dict]:
    """The budget_allocation.csv rows for one family: audit_selectors.alloc_rows (the byte-exact ALLOC_COLS) enriched with
    the floor-normalised aggregates, computed at the SAME per-cell budgets the allocators pick."""
    base = alloc_rows(records, family, s_us, flat_thr)     # ALLOC_COLS, reproduces selector_allocation exactly
    if not base:
        return []
    state = _cell_state(records)
    cells, esm, esE = state["cells"], state["esm"], state["esE"]
    by_key = {(r["s_uniform"], r["allocator"], r["selector"]): r for r in base}
    out: List[dict] = []
    for s_u in s_us:
        allocs = _allocations(state, int(s_u))
        for allocator in ALLOCATORS:
            alloc = allocs[allocator]
            for sel_name, sel_field in SELECTORS:
                es_sel = _es_map(state, sel_field)
                co_vals: List[float] = []
                rc_vals: List[float] = []
                n_nogap = n_excl = 0
                for c in cells:
                    b = alloc[c]
                    co, rc, nogap = floor_norm_cell(esm[c][b], esE[c][b], es_sel[c][b])
                    co_vals.append(co)
                    n_nogap += int(nogap)
                    if rc is None:
                        n_excl += 1
                    else:
                        rc_vals.append(rc)
                row = dict(by_key[(int(s_u), allocator, sel_name)])
                row["n_cells"] = len(cells)
                row["agg_closure_oracle"] = _rnd(quantile(co_vals, 0.5))
                row["agg_closure_oracle_mean"] = _rnd(st.mean(co_vals)) if co_vals else float("nan")
                row["agg_recovery_closable"] = _rnd(quantile(rc_vals, 0.5)) if rc_vals else float("nan")
                row["agg_recovery_closable_mean"] = _rnd(st.mean(rc_vals)) if rc_vals else float("nan")
                row["n_recovery_nogap"] = n_nogap
                row["n_recovery_excluded"] = n_excl
                out.append(row)
    return out


# --------------------------------------------------------------------------- map-vs-uniform delta + CI
def _delta_boot(arrs: "Dict[str, Tuple[List[float], List[float]]]", scope_key: str, nboot: int
                ) -> "Dict[str, Tuple[float, float]]":
    """One content-addressed cluster bootstrap per (family, s_uniform): resample whole cells with
    replacement ONCE per replicate and recompute EVERY selector's paired mean-delta (map - uniform) on
    the SAME resample. Returns {selector: (lo95, hi95)}. Fixed allocation -> this is the CI of the
    aggregation over the cell population."""
    any_uni = next(iter(arrs.values()))[0]
    k = len(any_uni)
    dists: Dict[str, List[float]] = {sel: [] for sel in arrs}
    if k == 0:
        return {sel: (float("nan"), float("nan")) for sel in arrs}
    rng = random.Random(_seed(scope_key))
    pop = range(k)
    for _ in range(nboot):
        idx = rng.choices(pop, k=k)                       # one resample, reused for every selector
        for sel, (eu, em) in arrs.items():
            mu_u = sum(eu[j] for j in idx) / k
            mu_m = sum(em[j] for j in idx) / k
            dists[sel].append(mu_m - mu_u)
    out: Dict[str, Tuple[float, float]] = {}
    thresh = max(20, nboot // 10)
    for sel, d in dists.items():
        out[sel] = (quantile(d, CI_LO), quantile(d, CI_HI)) if len(d) >= thresh \
            else (float("nan"), float("nan"))
    return out


def delta_rows(records: List[dict], family: str, s_us: Sequence[int], nboot: int) -> List[dict]:
    """The budget_allocation_delta.csv rows for one family: the map-vs-uniform agg_es delta and its cluster-bootstrap
    95% CI, per (s_uniform, selector). delta = agg_es(map) - agg_es(uniform) (negative = map wins)."""
    state = _cell_state(records)
    cells = state["cells"]
    if not cells:
        return []
    rows: List[dict] = []
    for s_u in s_us:
        allocs = _allocations(state, int(s_u))
        uni, mp = allocs["uniform"], allocs["map"]
        arrs: Dict[str, Tuple[List[float], List[float]]] = {}
        for sel_name, sel_field in SELECTORS:
            es_sel = _es_map(state, sel_field)
            arrs[sel_name] = ([es_sel[c][uni[c]] for c in cells],
                              [es_sel[c][mp[c]] for c in cells])
        cis = _delta_boot(arrs, f"{SEED_NAMESPACE}|{family}|{int(s_u)}", nboot)
        for sel_name, _field in SELECTORS:
            eu, em = arrs[sel_name]
            mu_u, mu_m = st.mean(eu), st.mean(em)
            lo, hi = cis[sel_name]
            rows.append({
                "family": family, "s_uniform": int(s_u), "selector": sel_name, "n_cells": len(cells),
                "agg_es_uniform": _rnd(mu_u), "agg_es_map": _rnd(mu_m),
                "delta_es_map_vs_uniform": _rnd(mu_m - mu_u),
                "delta_es_lo95": _rnd(lo), "delta_es_hi95": _rnd(hi), "n_boot": int(nboot),
            })
    return rows


# --------------------------------------------------------------------------- loading (jsonio; guarded)
def _parse_runs(items: Sequence[str]) -> "Tuple[Tuple[str, str], ...]":
    """--runs 'model=path' pairs (path a rundir or a .json[.gz])."""
    out: List[Tuple[str, str]] = []
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--runs entry must be model=path, got {it!r}")
        model, path = it.split("=", 1)
        if not model or not path:
            raise SystemExit(f"--runs entry must be model=path, got {it!r}")
        out.append((model, path))
    return tuple(out)


def _resolve(rel: str) -> str:
    """Absolute path to a run JSON: rel may be absolute or relative to paths.RUNS, and may be a run
    directory (then the canonical heads.json is appended) or a JSON file itself. jsonio resolves
    the .gz form downstream, so a plain heads.json path works even when only the .gz exists."""
    p = rel if os.path.isabs(rel) else os.path.join(paths.RUNS, rel)
    if os.path.isdir(p):
        p = os.path.join(p, "heads.json")
    return p


def load_records(model: str, rel: str) -> List[dict]:
    """records from one run blob (selectors.json or heads.json[.gz]) via jsonio, with the ceiling
    provenance guard: abort loudly if report.model != model (wrong run, or a colliding model key such as heads_diverse)."""
    path = _resolve(rel)
    blob = jsonio.load_json(path)
    rep_model = (blob.get("report", {}) or {}).get("model")
    if rep_model != model:
        raise SystemExit(f"provenance mismatch: {jsonio.resolve_run_json(path)} reports model "
                         f"{rep_model!r}, expected {model!r} (wrong run, or a colliding model key such as heads_diverse?)")
    return blob["records"]


# --------------------------------------------------------------------------- CSV writer (audit_selectors style)
def _write_csv(path: str, cols: Sequence[str], rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="\n") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(cols)
        for r in rows:
            wr.writerow([r.get(c) for c in cols])
    print(f"wrote {path}  ({len(rows)} rows, {len(cols)} cols)")


# --------------------------------------------------------------------------- consistency gate
def check_alloc_gate(alloc: List[dict], alloc_check_csv: str) -> dict:
    """Compare budget_allocation's agg_es / agg_retained_mass to selector_allocation.csv (analyze_selectors.py) on the shared
    (family, s_uniform, allocator, selector) keys. status PASS iff every shared row is within GATE_TOL
    and no budget_allocation row is missing from selector_allocation; SKIP if that CSV is absent."""
    if not os.path.exists(alloc_check_csv):
        return {"status": "SKIP", "reason": f"reference {alloc_check_csv} missing (written by analyze_selectors.py)"}
    com: Dict[tuple, dict] = {}
    with open(alloc_check_csv) as f:
        for r in csv.DictReader(f):
            com[(r["family"], int(r["s_uniform"]), r["allocator"], r["selector"])] = r
    maxdev = 0.0
    worst = None
    n = 0
    missing: List[tuple] = []
    for r in alloc:
        key = (r["family"], int(r["s_uniform"]), r["allocator"], r["selector"])
        c = com.get(key)
        if c is None:
            missing.append(key)
            continue
        n += 1
        for col in ("agg_es", "agg_retained_mass"):
            d = abs(float(r[col]) - float(c[col]))
            if d > maxdev:
                maxdev, worst = d, (key, col, float(r[col]), float(c[col]))
    ok = (not missing) and maxdev <= GATE_TOL
    return {"status": "PASS" if ok else "FAIL", "max_abs_dev": maxdev, "n_checked": n,
            "n_recorded": len(com), "missing": missing, "worst": worst}


# --------------------------------------------------------------------------- report
def report(meta: List[tuple], alloc: List[dict], delta: List[dict], gate: dict, s_us: Sequence[int],
           override: bool) -> None:
    print("=== allocation panel -- acceptance report ===")
    print("-- provenance (explicit paths; heads_diverse excluded) --")
    for fam, model, path, n in meta:
        print(f"  {fam:16s} n_records={n:<8} {model:26s} {path}")

    print(f"-- consistency gate vs selector_allocation.csv (agg_es, agg_retained_mass; <= {GATE_TOL:g}) --")
    if gate["status"] == "SKIP":
        print(f"  SKIP: {gate['reason']}")
    elif override:
        print(f"  (informational only under --runs: {gate['n_checked']} shared keys, "
              f"max abs dev {gate['max_abs_dev']:.3e} -- a different corpus is SUPPOSED to move)")
    else:
        verdict = "PASS" if gate["status"] == "PASS" else "FAIL"
        print(f"  {verdict}: {gate['n_checked']}/{gate['n_recorded']} shared rows, "
              f"max abs dev {gate['max_abs_dev']:.3e}")
        if gate["missing"]:
            print(f"  MISSING from selector_allocation: {gate['missing']}")
        if gate["worst"] and gate["max_abs_dev"] > 0:
            print(f"  worst: {gate['worst']}")

    print("-- floor-normalised panel (balancing selector; closure_oracle = closable ceiling, "
          "recovery = closable-gap bite; lower agg_es better) --")
    dget = {(r["family"], r["s_uniform"], r["selector"]): r for r in delta}
    for fam, _model, _p, _n in meta:
        for s_u in s_us:
            rows = {(r["allocator"]): r for r in alloc
                    if r["family"] == fam and r["s_uniform"] == s_u and r["selector"] == "balancing"}
            if "uniform" not in rows or "map" not in rows:
                continue
            u, m = rows["uniform"], rows["map"]
            d = dget.get((fam, s_u, "balancing"), {})
            print(f"  {fam:14s} s_u={s_u:>2}  agg_es uni={u['agg_es']:.4f} map={m['agg_es']:.4f}  "
                  f"delta={d.get('delta_es_map_vs_uniform', float('nan')):+.4f}"
                  f"[{d.get('delta_es_lo95', float('nan')):+.4f},{d.get('delta_es_hi95', float('nan')):+.4f}]"
                  f"  closure_oracle uni={u['agg_closure_oracle']:.3f} map={m['agg_closure_oracle']:.3f}"
                  f"  recov(bal) uni={u['agg_recovery_closable']:.3f} map={m['agg_recovery_closable']:.3f}")
    print("=== report end ===")


# --------------------------------------------------------------------------- driver
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Allocation panel (the module docstring is the spec "
                                             "of record).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "budget_allocation.csv"))
    ap.add_argument("--delta-out", default=os.path.join(paths.RESULTS, "budget_allocation_delta.csv"))
    ap.add_argument("--s-uniform", default="8 16", help="matched-budget grid s_u (audit_selectors default '8 16')")
    ap.add_argument("--flat-thresh", type=float, default=FLAT_THRESH)
    ap.add_argument("--nboot", type=int, default=N_BOOT, help="cluster-bootstrap replicates")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="override provenance with 'model=rundir' (or 'model=path.json[.gz]') pairs "
                         "(e.g. the 20-document heads20_* runs); the selector_allocation gate is then skipped")
    ap.add_argument("--check-alloc", default=os.path.join(paths.RESULTS, "selector_allocation.csv"),
                    help="selector_allocation.csv (from analyze_selectors.py) for the reproduction gate")
    args = ap.parse_args(argv)

    s_us = [int(x) for x in args.s_uniform.split()]
    override = args.runs is not None
    prov = _parse_runs(args.runs) if override else provenance.present(PROVENANCE, "budget_allocation")

    alloc: List[dict] = []
    delta: List[dict] = []
    meta: List[tuple] = []
    for model, rel in prov:
        recs = load_records(model, rel)
        fam = family_label(model)
        alloc.extend(allocation_rows(recs, fam, s_us, args.flat_thresh))
        delta.extend(delta_rows(recs, fam, s_us, args.nboot))
        meta.append((fam, model, _resolve(rel), len(recs)))

    _write_csv(args.out, BUDGET_ALLOC_COLS, alloc)
    _write_csv(args.delta_out, BUDGET_DELTA_COLS, delta)

    gate = check_alloc_gate(alloc, args.check_alloc)
    report(meta, alloc, delta, gate, s_us, override)

    if not override and gate["status"] == "FAIL":
        raise SystemExit(f"CONSISTENCY GATE FAILED: max abs dev {gate['max_abs_dev']:.3e} > {GATE_TOL:g} "
                         f"(missing={gate['missing']}, worst={gate['worst']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
