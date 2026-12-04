"""CPU tests for analyze_selectors.py + fig_selectors.py (stdlib only, no torch): the headroom AUC /
labeling, the seeded head-cluster bootstrap, the three allocators (hand-solvable instances),
AUC-gate pass/fail logic, the --check-prose join, exact CSV column sets, and an end-to-end figure
render. Mirrors tests/test_fig_head_map.py's synthetic-fixture approach."""

import json
import math
import xml.dom.minidom as minidom

import fig_selectors
import analyze_selectors
from analyze_selectors import (
    ALLOC_COLS, SELECTOR_COLS, alloc_adakv, alloc_map, alloc_pyramidkv, build_selector_rows, check_prose,
    auc_gate, map_ranking, method_row, pooled_auc,
)

MASS_ES = ["snapkv", "snapkv_cf", "h2o", "h2o_cf", "tova_cf", "quest", "quest_oracle", "streaming"]


def _rec(example, layer, head, row, s, es_mass, ES, es_bal, dm, **over):
    """One SLIM selector-audit record (eviction_rules.evaluate_selectors schema). Every es_<method> defaults to
    es_mass unless overridden; es_quest_p16 present only at s in {16,32}, as in the real audit."""
    r = dict(example=example, layer=layer, head=head, row=row, s=int(s), N=512,
             es_mass=float(es_mass), ES=float(ES), es_bal=float(es_bal), dropped_mass=float(dm),
             nonmass_wins=float(es_mass > 0 and ES <= 0.9 * es_mass), es_exact=1.0)
    for f in MASS_ES:
        r["es_" + f] = float(over.get(f, es_mass))
    if int(s) in (16, 32):
        r["es_quest_p16"] = float(over.get("quest_p16", es_mass))
    return r


# --------------------------------------------------------------------------- dropped-mass prediction + gap ratios

def _snapkv_recs():
    # dropped_mass perfectly ranks the snapkv headroom label (es_snapkv >= 1.11*ES); 2 cells.
    return [
        _rec(0, 0, 0, 300, 8, 1.0, 1.0, 1.0, 0.40, snapkv=2.0),   # label 1
        _rec(0, 0, 0, 301, 8, 1.0, 1.0, 1.0, 0.30, snapkv=1.5),   # label 1
        _rec(0, 0, 1, 300, 8, 1.0, 1.0, 1.0, 0.20, snapkv=1.0),   # label 0 (1.0 < 1.111)
        _rec(0, 0, 1, 301, 8, 1.0, 1.0, 1.0, 0.10, snapkv=1.0),   # label 0
    ]


def test_auc_and_headroom_labeling():
    row = method_row(_snapkv_recs(), "F", "snapkv", "pq", "es_snapkv", False, 8, 0.90, 300)
    assert row["n"] == 4
    assert row["auc_headroom"] == 1.0                     # high dropped mass -> headroom, perfectly
    assert abs(row["frac_headroom"] - 0.5) < 1e-12
    assert abs(row["med_ratio_ES"] - 1.25) < 1e-9         # median(2,1.5,1,1)
    assert abs(row["med_over_mass"] - 1.25) < 1e-9        # es_mass = 1
    assert row["identity_topmass"] is False


def test_headroom_threshold_is_one_over_win_tol():
    # es exactly straddling 1/0.9 = 1.1111...: 1.2 is headroom, 1.05 is not.
    recs = [_rec(0, 0, 0, 300, 8, 1.0, 1.0, 1.0, 0.4, snapkv=1.2),
            _rec(0, 0, 1, 300, 8, 1.0, 1.0, 1.0, 0.1, snapkv=1.05)]
    row = method_row(recs, "F", "snapkv", "pq", "es_snapkv", False, 8, 0.90, 100)
    assert abs(row["frac_headroom"] - 0.5) < 1e-12


def test_degenerate_es_zero_dropped_and_counted():
    recs = _snapkv_recs() + [_rec(0, 0, 2, 300, 8, 1.0, 0.0, 1.0, 0.9, snapkv=3.0)]  # ES==0
    row = method_row(recs, "F", "snapkv", "pq", "es_snapkv", False, 8, 0.90, 100)
    assert row["n"] == 4 and row["_n_degenerate"] == 1


def test_bootstrap_ci_reproducible_same_seed():
    data = [((0, 0), 0.40, 1), ((0, 0), 0.12, 0), ((0, 1), 0.35, 1),
            ((0, 1), 0.18, 0), ((0, 2), 0.30, 0), ((0, 2), 0.22, 1)]   # imperfect predictor
    recs = [_rec(0, lh[0], lh[1], 300 + i, 8, 1.0, 1.0, 1.0, dm, snapkv=(2.0 if lab else 1.0))
            for i, (lh, dm, lab) in enumerate(data)]
    a = method_row(recs, "F", "snapkv", "pq", "es_snapkv", False, 8, 0.90, 500)
    b = method_row(recs, "F", "snapkv", "pq", "es_snapkv", False, 8, 0.90, 500)
    assert a["auc_lo95"] == b["auc_lo95"] and a["auc_hi95"] == b["auc_hi95"]   # seeded -> identical
    assert a["auc_lo95"] <= a["auc_headroom"] <= a["auc_hi95"]


# --------------------------------------------------------------------------- allocation check

def test_adakv_waterfilling_3cell_exact():
    cells = [(0, 0), (0, 1), (0, 2)]
    rm = {(0, 0): {4: 0.1, 8: 0.4, 16: 0.7, 32: 0.95},     # steep gains all the way up
          (0, 1): {4: 0.5, 8: 0.52, 16: 0.54, 32: 0.56},   # nearly flat marginal gains
          (0, 2): {4: 0.5, 8: 0.51, 16: 0.52, 32: 0.53}}
    alloc = alloc_adakv(cells, rm, 8)                       # B = 24, remaining 12
    assert alloc == {(0, 0): 16, (0, 1): 4, (0, 2): 4}     # cell 0 wins both upgrades (0.075, 0.0375)
    assert sum(alloc.values()) == 24


def test_pyramidkv_sum_preserved_and_pyramid_shape():
    cells = [(l, h) for l in range(4) for h in range(2)]   # 8 cells, layers 0..3, 2 heads each
    alloc = alloc_pyramidkv(cells, 8)                       # B = 64
    assert sum(alloc.values()) == 64
    per_layer = [alloc[(l, 0)] for l in range(4)]
    assert all(alloc[(l, 0)] == alloc[(l, 1)] for l in range(4))       # uniform within layer
    assert per_layer == [16, 8, 4, 4]                                  # hand-computed decay
    assert all(per_layer[i] >= per_layer[i + 1] for i in range(3))     # non-increasing with depth
    assert sum(alloc_pyramidkv(cells, 16).values()) == 8 * 16          # exact at s_u=16 too


def test_map_flat_first_ordering():
    cells = [(0, 0), (0, 1), (0, 2)]
    dm8 = {(0, 0): 0.60, (0, 1): 0.30, (0, 2): 0.05}       # (0,0) flattest -> upgraded first
    assert map_ranking(cells, dm8) == [(0, 0), (0, 1), (0, 2)]
    alloc = alloc_map(cells, dm8, 8)                        # B = 24
    assert alloc == {(0, 0): 16, (0, 1): 4, (0, 2): 4}
    assert sum(alloc.values()) == 24


# --------------------------------------------------------------------------- AUC gate

def _gate_by_model(specs):
    """specs: [(model, {passing mass methods}, streaming_passes)]. A 'passing' method's headroom
    label aligns with dropped mass (AUC 1.0); a failing one is inverted (AUC 0.0)."""
    bm = {}
    for model, passset, spass in specs:
        recs = []
        for k, dm in enumerate([0.4, 0.3, 0.2, 0.1]):
            over = {}
            for method in ["snapkv", "h2o", "tova_cf", "quest"]:
                lab = (dm >= 0.25) if method in passset else (dm < 0.25)
                over[method] = 2.0 if lab else 1.0
            slab = (dm >= 0.25) if spass else (dm < 0.25)
            over["streaming"] = 2.0 if slab else 1.0
            recs.append(_rec(0, k // 2, k % 2, 300, 8, 1.0, 1.0, 1.0, dm, **over))
        bm[model] = recs
    return bm


def test_pooled_auc_perfect_and_inverted():
    bm = _gate_by_model([("m", {"snapkv"}, False)])
    assert pooled_auc(bm["m"], "es_snapkv", False, 0.90) == 1.0
    assert pooled_auc(bm["m"], "es_h2o", False, 0.90) == 0.0     # h2o not in passset -> inverted


def test_gate_pass():
    g = auc_gate(_gate_by_model([(f"m{i}", {"snapkv", "h2o", "tova_cf"}, False) for i in range(4)]),
               0.90)
    assert g["n_methods_passing"] == 3 and g["claim_i_methods_ok"] is True
    assert g["streaming_clause_ok"] is True and g["auc_gate_pass"] is True


def test_gate_fail_too_few_methods():
    g = auc_gate(_gate_by_model([(f"m{i}", {"snapkv", "h2o"}, False) for i in range(4)]), 0.90)
    assert g["n_methods_passing"] == 2 and g["auc_gate_pass"] is False


def test_gate_fail_streaming_not_informative():
    # all four methods pass but the control also scores high -> streaming clause fails.
    g = auc_gate(_gate_by_model([(f"m{i}", {"snapkv", "h2o", "tova_cf", "quest"}, True)
                               for i in range(4)]), 0.90)
    assert g["claim_i_methods_ok"] is True
    assert g["streaming_clause_ok"] is False and g["auc_gate_pass"] is False


def test_gate_needs_three_of_four_families():
    # snapkv/h2o/tova_cf pass on only 2 of 4 families -> no method passes the >=3-family bar.
    specs = [("m0", {"snapkv", "h2o", "tova_cf"}, False), ("m1", {"snapkv", "h2o", "tova_cf"}, False),
             ("m2", set(), False), ("m3", set(), False)]
    g = auc_gate(_gate_by_model(specs), 0.90)
    assert g["n_methods_passing"] == 0 and g["auc_gate_pass"] is False


# --------------------------------------------------------------------------- --check-prose

def test_check_prose_ok_and_warn(tmp_path):
    model = "Qwen/Qwen2.5-1.5B"
    sel_recs = [_rec(0, 0, 0, 300, 8, 0.20, 0.10, 0.10, 0.3)]
    ok = tmp_path / "heads_ok.json"
    ok.write_text(json.dumps({"report": {"model": model, "content": None}, "records": [
        dict(example=0, layer=0, head=0, row=300, s=8, ES=0.10 * 1.0005, es_mass=0.20 * 1.0005)]}))
    res = check_prose({model: sel_recs}, [str(ok)])
    assert res[0]["matched"] == 1 and res[0]["status"] == "OK"    # 5e-4 <= 1e-3

    warn = tmp_path / "heads_warn.json"
    warn.write_text(json.dumps({"report": {"model": model, "content": None}, "records": [
        dict(example=0, layer=0, head=0, row=300, s=8, ES=0.10 * 1.01, es_mass=0.20)]}))
    res2 = check_prose({model: sel_recs}, [str(warn)])
    assert res2[0]["status"] == "WARN"                           # 1e-2 median drift

    # a diverse run for the same model must be skipped (not the prose join target of the 3-document runs)
    div = tmp_path / "heads_div.json"
    div.write_text(json.dumps({"report": {"model": model, "content": "diverse"}, "records": []}))
    res3 = check_prose({model: sel_recs}, [str(div)])
    assert res3[0]["matched"] == 0


# --------------------------------------------------------------------------- CSVs + figure end-to-end

def _family_blob(model, seed=0):
    import random as _r
    rng = _r.Random(seed)
    recs = []
    for layer in range(3):
        for head in range(2):
            flat = (layer + head) % 2 == 0                       # alternate flat / non-flat cells
            for row in (300, 350):
                for s in (4, 8, 16, 32):
                    dm = max(0.0, min(0.99, (0.5 if flat else 0.10) + 0.02 * rng.random()))
                    es_mass = 0.20 + 0.10 * rng.random()
                    ES = es_mass * (0.60 if flat else 0.98)
                    meth = es_mass * (1.3 if flat else 1.02) + 0.001 * rng.random()
                    recs.append(_rec(0, layer, head, row, s, es_mass, ES, ES, dm,
                                     snapkv=meth, h2o=meth, tova_cf=meth, quest=meth,
                                     snapkv_cf=meth, h2o_cf=meth, quest_oracle=meth,
                                     quest_p16=meth, streaming=es_mass * 1.01))
    return {"report": {"model": model, "content": None}, "records": recs}


def test_build_rows_identity_and_quest_p16():
    recs = []
    for s in (8, 16):
        for k, dm in enumerate((0.4, 0.1)):
            recs.append(_rec(0, 0, k, 300, s, 1.0, 0.8, 0.8, dm))
    rows, _degen = build_selector_rows({"F": recs}, 0.90, 50)
    tova = [r for r in rows if r["method"] == "tova"]
    assert tova and all(r["identity_topmass"] is True for r in tova)
    assert all(r["med_over_mass"] == 1.0 for r in tova)
    assert [r["s"] for r in rows if r["method"] == "quest_p16"] == [16]   # never at s=8
    assert {r["reading"] for r in rows if r["method"] == "tova_cf"} == {"cf"}


def test_end_to_end_csvs_and_figure(tmp_path):
    for i, model in enumerate(("Qwen/Qwen2.5-1.5B", "meta-llama/Llama-3.2-1B")):
        d = tmp_path / f"selectors_run{i}"
        d.mkdir()
        (d / "selectors.json").write_text(json.dumps(_family_blob(model, seed=i)))
    runs = str(tmp_path / "selectors_run*/selectors.json")
    out_csv, alloc_csv, gate = tmp_path / "selectors.csv", tmp_path / "selector_allocation.csv", tmp_path / "g.json"

    analyze_selectors.main(["--runs", runs, "--out-csv", str(out_csv), "--alloc-csv", str(alloc_csv),
                      "--gate-json", str(gate), "--boot", "150"])

    head = out_csv.read_text().splitlines()[0].split(",")
    assert head == SELECTOR_COLS                                      # exact column set of record
    ahead = alloc_csv.read_text().splitlines()[0].split(",")
    assert ahead == ALLOC_COLS
    assert "\r" not in out_csv.read_text() + alloc_csv.read_text()
    g = json.loads(gate.read_text())
    assert set(("auc_gate_pass", "pooled_auc_matrix", "per_method")) <= set(g)
    # every allocator/selector row is present for both s_u, and lands on the matched budget
    alloc_rows = alloc_csv.read_text().splitlines()[1:]
    assert len(alloc_rows) == 2 * 2 * len(analyze_selectors.ALLOCATORS) * len(analyze_selectors.SELECTORS)

    outdir = tmp_path / "figs"
    fig_selectors.main(["--runs", runs, "--out-dir", str(outdir), "--out-csv", str(tmp_path / "roc.csv"),
                     "--boot", "80"])
    svg = (outdir / "selectors_audit.svg").read_text()
    minidom.parseString(svg)                                     # well-formed XML
    assert svg.lstrip().startswith("<svg") and "certificate" in svg
    rhead = (tmp_path / "roc.csv").read_text().splitlines()[0].split(",")
    assert rhead == ["family", "method", "s", "auc", "auc_lo95", "auc_hi95"]
