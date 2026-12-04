"""Stdlib guard for budget_allocation.py (the allocation panel). No torch/numpy -- runs anywhere, like the
other analysis guards (mirrors tests/test_ceiling.py / test_analyze_selectors.py).

Covers: (1) every allocator lands the matched total budget exactly on n_cells*s_u; (2) Ada-KV
(mass-greedy) marginal-allocation monotonicity on the proven 3-cell hand case; (3) the map
allocator's flattest-first ordering + tie-break; (4) recovery_closable in [0,1] and == 1 iff
es_sel == ES; (5) the closure/recovery guard branches (es_mass == ES cell, incl. the excluded-and-
counted aggregate); (6) the frozen CSV column contract (budget_allocation = ALLOC_COLS-prefixed superset,
budget_allocation_delta header); (7) bootstrap determinism (two full runs byte-identical); (8) the
selector_allocation.csv reproduction gate on one full family (<= 1e-6), which needs
out/selector_allocation.csv from analyze_selectors.py and the OLMo-2-1B selectors run.
"""

import csv
import json
import math
import os

import pytest

import paths
from analyze_selectors import ALLOC_COLS, map_ranking
from budget_allocation import (
    BUDGET_ALLOC_COLS, BUDGET_DELTA_COLS, NEW_COLS, EQ_TOL, PROVENANCE,
    floor_norm_cell, _cell_state, _allocations, allocation_rows, delta_rows,
    load_records, _write_csv, main,
)


# --------------------------------------------------------------------------- record fixtures
def _rec(layer, head, s, es_mass, ES, es_bal, dm):
    """One record with exactly the fields budget_allocation reads (audit_selectors / measurement shared schema)."""
    return {"layer": layer, "head": head, "s": int(s), "es_mass": float(es_mass),
            "ES": float(ES), "es_bal": float(es_bal), "dropped_mass": float(dm)}


def _records_from_dm(dm_by_cell, es_mass=1.0, ES=0.4, es_bal=0.7):
    """Records for cells whose per-budget dropped_mass is given explicitly ({cell: {s: dm}}); es
    scalars constant and finite (ES <= es_bal <= es_mass) so every cell is complete."""
    recs = []
    for (l, h), by_s in dm_by_cell.items():
        for s, dm in by_s.items():
            recs.append(_rec(l, h, s, es_mass, ES, es_bal, dm))
    return recs


def _family_records(n_layers=2, n_heads=3):
    """A small complete family across n_layers x n_heads cells at every GRID budget, with monotone
    dropped mass (decreasing in s -> retained mass increasing) and es shrinking with budget, spanning
    the flat/non-flat threshold so both aggregate columns are populated."""
    recs = []
    idx = 0
    for l in range(n_layers):
        for h in range(n_heads):
            d0 = 0.1 + 0.1 * idx                                   # s=8 dropped mass (0.1..)
            dm = {4: min(0.95, d0 + 0.15), 8: d0,
                  16: max(0.02, d0 - 0.10), 32: max(0.01, d0 - 0.15)}
            for s in (4, 8, 16, 32):
                em = (0.2 + 0.1 * idx) * (32.0 / s)                # more budget -> smaller es
                recs.append(_rec(l, h, s, em, 0.4 * em, 0.7 * em, dm[s]))
            idx += 1
    return recs


# --------------------------------------------------------------------------- (1) budget lands exactly
def test_every_allocator_lands_total_budget():
    recs = _family_records(n_layers=2, n_heads=3)                  # 6 cells across 2 layers
    state = _cell_state(recs)
    n_cells = len(state["cells"])
    assert n_cells == 6
    for s_u in (8, 16):
        allocs = _allocations(state, s_u)
        assert set(allocs) == {"uniform", "adakv", "pyramidkv", "map"}
        for name, alloc in allocs.items():
            assert sum(alloc.values()) == n_cells * s_u, (name, s_u)
            assert all(b in (4, 8, 16, 32) for b in alloc.values()), name
        assert allocs["uniform"] == {c: s_u for c in state["cells"]}


# --------------------------------------------------------------------------- (2) adakv monotonicity
def test_adakv_marginal_monotonicity_handcase():
    # Proven 3-cell waterfilling: cell (0,0) has steep retained-mass gains at every level, the others
    # nearly flat, so mass-greedy Ada-KV pours the whole surplus into (0,0). rm = 1 - dropped_mass.
    rm = {(0, 0): {4: 0.1, 8: 0.4, 16: 0.7, 32: 0.95},
          (0, 1): {4: 0.5, 8: 0.52, 16: 0.54, 32: 0.56},
          (0, 2): {4: 0.5, 8: 0.51, 16: 0.52, 32: 0.53}}
    dm_by_cell = {c: {s: 1.0 - rm[c][s] for s in (4, 8, 16, 32)} for c in rm}
    state = _cell_state(_records_from_dm(dm_by_cell))
    adakv = _allocations(state, 8)["adakv"]                        # B = 24, surplus 12
    assert adakv == {(0, 0): 16, (0, 1): 4, (0, 2): 4}            # high-gain cell wins BOTH upgrades
    assert sum(adakv.values()) == 24
    # monotone marginal preference: the steep cell strictly outranks the flat ones
    assert adakv[(0, 0)] > adakv[(0, 1)] == adakv[(0, 2)] == 4


# --------------------------------------------------------------------------- (3) map ordering
def test_map_flattest_first_ordering_handcase():
    dm8 = {(0, 0): 0.60, (0, 1): 0.30, (0, 2): 0.05}              # (0,0) flattest -> upgraded first
    dm_by_cell = {c: {4: dm8[c], 8: dm8[c], 16: dm8[c], 32: dm8[c]} for c in dm8}
    state = _cell_state(_records_from_dm(dm_by_cell))
    assert map_ranking(state["cells"], state["dm8"]) == [(0, 0), (0, 1), (0, 2)]
    mp = _allocations(state, 8)["map"]                            # B = 24
    assert mp == {(0, 0): 16, (0, 1): 4, (0, 2): 4}
    assert sum(mp.values()) == 24
    # tie-break is deterministic (earliest cell tuple first among equal dropped mass at s=8)
    tie = {(0, 0): 0.30, (0, 1): 0.30, (1, 0): 0.90}
    tstate = _cell_state(_records_from_dm({c: {s: tie[c] for s in (4, 8, 16, 32)} for c in tie}))
    assert map_ranking(tstate["cells"], tstate["dm8"]) == [(1, 0), (0, 0), (0, 1)]


# --------------------------------------------------------------------------- (4) recovery in [0,1]
def test_recovery_unit_interval_and_one_iff_es_sel_eq_ES():
    # es_mass=2, ES=1 -> closable gap 1, closure_oracle 0.5. recovery = (2 - es_sel)/1.
    co, rc, nogap = floor_norm_cell(2.0, 1.0, 1.0)               # es_sel == ES
    assert not nogap and abs(co - 0.5) < 1e-12 and abs(rc - 1.0) < 1e-12
    _, rc0, _ = floor_norm_cell(2.0, 1.0, 2.0)                   # es_sel == es_mass (top-mass baseline)
    assert abs(rc0 - 0.0) < 1e-12
    _, rch, _ = floor_norm_cell(2.0, 1.0, 1.5)
    assert abs(rch - 0.5) < 1e-12
    for es_sel in (1.0, 1.2, 1.5, 1.8, 2.0):
        _, rc, _ = floor_norm_cell(2.0, 1.0, es_sel)
        assert -1e-12 <= rc <= 1.0 + 1e-12
        assert (abs(rc - 1.0) < 1e-12) == (abs(es_sel - 1.0) <= EQ_TOL)   # == 1 iff es_sel == ES


# --------------------------------------------------------------------------- (5) guard branches
def test_guard_es_mass_equals_ES_and_excluded_counted():
    # es_mass == ES: NO closable gap. es_sel == ES -> recovery 1.0; es_sel != ES -> excluded (None).
    co, rc, nogap = floor_norm_cell(1.0, 1.0, 1.0)
    assert nogap and abs(co - 0.0) < 1e-12 and abs(rc - 1.0) < 1e-12
    co, rc, nogap = floor_norm_cell(1.0, 1.0, 1.4)
    assert nogap and rc is None                                  # excluded-and-counted
    co, rc, nogap = floor_norm_cell(0.0, 0.0, 0.0)              # zero-mass (dense attained)
    assert nogap and co == 0.0 and abs(rc - 1.0) < 1e-12

    # aggregate end-to-end: a cell whose s=8 median has es_mass==ES but es_bal>ES is EXCLUDED from the
    # balancing recovery aggregate and COUNTED, while the top-mass row (es_sel==es_mass==ES) is not.
    dm = {(0, 0): {4: 0.5, 8: 0.5, 16: 0.5, 32: 0.5}, (0, 1): {4: 0.5, 8: 0.5, 16: 0.5, 32: 0.5}}
    recs = []
    for (l, h), by_s in dm.items():
        for s, d in by_s.items():
            # cell (0,0): gap-zero at every budget with balancing strictly above ES (excluded for bal)
            if (l, h) == (0, 0):
                recs.append(_rec(l, h, s, 1.0, 1.0, 1.5, d))     # es_mass == ES == 1, es_bal = 1.5
            else:
                recs.append(_rec(l, h, s, 2.0, 1.0, 1.2, d))     # normal closable gap
    rows = allocation_rows(recs, "Fam", [8], 0.25)
    uni_bal = next(r for r in rows if r["allocator"] == "uniform" and r["selector"] == "balancing")
    uni_top = next(r for r in rows if r["allocator"] == "uniform" and r["selector"] == "topmass")
    assert uni_bal["n_recovery_nogap"] >= 1 and uni_bal["n_recovery_excluded"] >= 1
    assert uni_top["n_recovery_excluded"] == 0                   # top-mass sits on the floor -> never excluded


# --------------------------------------------------------------------------- (6) CSV column contract
def test_csv_column_contract(tmp_path):
    assert BUDGET_ALLOC_COLS[:len(ALLOC_COLS)] == list(ALLOC_COLS)  # ALLOC_COLS is a verbatim prefix
    assert BUDGET_ALLOC_COLS[len(ALLOC_COLS):] == NEW_COLS
    assert len(BUDGET_ALLOC_COLS) == 17
    for c in ("agg_closure_oracle", "agg_recovery_closable", "agg_closure_oracle_mean",
              "agg_recovery_closable_mean", "n_cells", "n_recovery_nogap", "n_recovery_excluded"):
        assert c in BUDGET_ALLOC_COLS

    recs = _family_records()
    alloc = allocation_rows(recs, "Fam", [8, 16], 0.25)
    assert len(alloc) == 2 * 4 * 2                              # s_u x allocator x selector
    out = str(tmp_path / "budget_allocation.csv")
    _write_csv(out, BUDGET_ALLOC_COLS, alloc)
    with open(out) as f:
        rd = list(csv.reader(f))
    assert rd[0] == BUDGET_ALLOC_COLS
    assert len(rd) == len(alloc) + 1
    with open(out) as f:
        dr = list(csv.DictReader(f))
    for r in dr:
        assert r["family"] == "Fam" and r["allocator"] in ("uniform", "adakv", "pyramidkv", "map")
        for col in ("agg_es", "agg_retained_mass", "agg_closure_oracle", "agg_recovery_closable"):
            float(r[col])                                       # numeric token (raises otherwise)
        int(r["n_cells"]); int(r["n_recovery_nogap"]); int(r["n_recovery_excluded"])

    delta = delta_rows(recs, "Fam", [8, 16], 100)
    assert len(delta) == 2 * 2                                  # s_u x selector
    dout = str(tmp_path / "budget_allocation_delta.csv")
    _write_csv(dout, BUDGET_DELTA_COLS, delta)
    with open(dout) as f:
        drd = list(csv.reader(f))
    assert drd[0] == BUDGET_DELTA_COLS
    # the delta point estimate matches agg_es(map) - agg_es(uniform) from the alloc rows (<= rounding)
    for dr_ in delta:
        fam, s_u, sel = dr_["family"], dr_["s_uniform"], dr_["selector"]
        u = next(r for r in alloc if r["s_uniform"] == s_u and r["allocator"] == "uniform"
                 and r["selector"] == sel)
        m = next(r for r in alloc if r["s_uniform"] == s_u and r["allocator"] == "map"
                 and r["selector"] == sel)
        assert abs(dr_["delta_es_map_vs_uniform"] - (m["agg_es"] - u["agg_es"])) <= 2e-6
        assert dr_["delta_es_lo95"] <= dr_["delta_es_hi95"]


# --------------------------------------------------------------------------- (7) determinism
def test_delta_rows_deterministic():
    recs = _family_records(n_layers=3, n_heads=4)
    a = delta_rows(recs, "Fam", [8, 16], 500)
    b = delta_rows(recs, "Fam", [8, 16], 500)
    assert a == b                                              # content-addressed seed -> identical


def test_full_run_byte_identical(tmp_path):
    """Two end-to-end runs (via the --runs override on a synthetic measurement blob) are byte-identical --
    no wall-clock seeds anywhere. Also exercises the loader / provenance guard / gate-SKIP path."""
    blob = {"report": {"model": "org/Syn"}, "records": _family_records(n_layers=3, n_heads=4)}
    rundir = tmp_path / "heads_syn"
    rundir.mkdir()
    (rundir / "heads.json").write_text(json.dumps(blob))

    def _run(tag):
        out = str(tmp_path / f"alloc_{tag}.csv")
        dout = str(tmp_path / f"delta_{tag}.csv")
        rc = main(["--runs", f"org/Syn={rundir}", "--out", out, "--delta-out", dout,
                   "--nboot", "300", "--check-alloc", str(tmp_path / "does_not_exist.csv")])
        assert rc == 0
        return out, dout

    o1, d1 = _run("a")
    o2, d2 = _run("b")
    assert open(o1, "rb").read() == open(o2, "rb").read()
    assert open(d1, "rb").read() == open(d2, "rb").read()
    # the delta CSV actually carries a non-degenerate bootstrap interval
    with open(d1) as f:
        rows = list(csv.DictReader(f))
    assert rows and all(float(r["delta_es_lo95"]) <= float(r["delta_es_hi95"]) for r in rows)
    assert any(float(r["delta_es_lo95"]) < float(r["delta_es_hi95"]) for r in rows)


# --------------------------------------------------------------------------- (8) selector_allocation gate
_ALLOC = os.path.join(paths.RESULTS, "selector_allocation.csv")
_OLMO_REL = "selectors_allenai_OLMo-2-0425-1B/selectors.json"
_OLMO_RUN = os.path.join(paths.RUNS, _OLMO_REL)


@pytest.mark.skipif(not (os.path.exists(_ALLOC) and os.path.exists(_OLMO_RUN)),
                    reason="needs out/selector_allocation.csv (analyze_selectors.py) and "
                           "runs/selectors_allenai_OLMo-2-0425-1B/selectors.json")
def test_alloc_consistency_gate_one_family():
    """budget_allocation reproduces selector_allocation.csv's agg_es + agg_retained_mass to <= 1e-6 on a full family
    (OLMo-2-1B, the smallest run), which checks that it reuses analyze_selectors' allocation exactly."""
    recs = load_records("allenai/OLMo-2-0425-1B", _OLMO_REL)
    rows = allocation_rows(recs, "OLMo-2-1B", [8, 16], 0.25)
    assert len(rows) == 2 * 4 * 2
    com = {}
    with open(_ALLOC) as f:
        for r in csv.DictReader(f):
            if r["family"] == "OLMo-2-1B":
                com[(int(r["s_uniform"]), r["allocator"], r["selector"])] = r
    assert com, "OLMo-2-1B rows missing from selector_allocation.csv"
    maxdev = 0.0
    for r in rows:
        c = com[(r["s_uniform"], r["allocator"], r["selector"])]
        for col in ("agg_es", "agg_retained_mass"):
            maxdev = max(maxdev, abs(float(r[col]) - float(c[col])))
    assert maxdev <= 1e-6, f"max abs dev {maxdev:.3e} exceeds 1e-6"
