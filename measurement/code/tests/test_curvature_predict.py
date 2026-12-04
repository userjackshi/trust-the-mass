"""CPU/stdlib tests for the curvature predictor Stage 2 (curvature_predict): the targeting groups, the mixed-field
group_pred passthrough, the capture share, the grad_thresh threshold, and the seeded control.

Anchors: (1) ``--flat-from`` sniffs both a loss.json (per_cell flat==1) and a flat_cells dict;
(2) additive path (no group_pred): the PRIMARY ranking/thresholding is dce_pred2_8 -- grad_matched is
the |map| most-negative dce_pred2_8 cells (distinct from BOTH the map and the first-order ordering);
pred_dce{s} sums dce_pred2_{s}; graceful fallback to dce_pred8 for first-order-only tables; (3) GROUP_PRED
passthrough: map_targeted/global/random_matched take pred_dce8/16 DIRECTLY from the exact mixed-field
block (additive sums miss the cross-cell H off-diagonals); random_matched cells come from the
capture-time draw (random_s0), random_matched_2 = random_s1; grad_matched stays additive and is
labelled so; capture_share_pred = map/global on the group_pred numbers; (4) random_matched is
seed-deterministic via THE shared sampler (curvature_capture imports it, so capture == deploy cells);
(5) run() round-trips through JSON. No torch."""

import json

from curvature_predict import (DEFAULT_T0, build_prediction, group, load_cells, load_flat_map,
                          primary_keys, random_cells, run, sniff_flat_map)

# 8 cells (l in {0,1}, h in 0..3). Flat = {(0,0),(1,1)}. The second-order values D2 deliberately
# re-order the cells vs the first-order D8: top-2 by D2 = {(0,1),(1,2)}, by D8 = {(0,2),(1,2)}, and
# neither equals the map -- so grad_matched distinguishes primary-vs-control-vs-map exactly.
D8 = {(0, 0): -0.001, (0, 1): 0.002, (0, 2): -0.010, (0, 3): -0.008,
      (1, 0): 0.001, (1, 1): -0.0003, (1, 2): -0.009, (1, 3): 0.005}
D2 = {(0, 0): -0.002, (0, 1): -0.020, (0, 2): -0.001, (0, 3): 0.003,
      (1, 0): 0.000, (1, 1): -0.004, (1, 2): -0.015, (1, 3): 0.001}
FLAT = {(0, 0), (1, 1)}

# an exact mixed-field group_pred block (values deliberately DIFFERENT from any additive sum)
GP = {"8": {"map_targeted": {"pred_dce": -0.0301, "lin": -0.0001, "quad": -0.03, "n_cells": 2,
                             "cells": [[0, 0], [1, 1]]},
            "random_s0": {"pred_dce": -0.0777, "lin": -0.0007, "quad": -0.077, "n_cells": 2,
                          "cells": [[0, 2], [1, 0]]},
            "random_s1": {"pred_dce": -0.0555, "lin": -0.0005, "quad": -0.055, "n_cells": 2,
                          "cells": [[0, 3], [1, 3]]},
            "global": {"pred_dce": -0.1234, "lin": -0.0034, "quad": -0.12, "n_cells": None,
                       "cells": None}},
      "16": {"map_targeted": {"pred_dce": -0.0101, "lin": 0.0, "quad": -0.0101, "n_cells": 2,
                              "cells": [[0, 0], [1, 1]]},
             "random_s0": {"pred_dce": -0.0202, "lin": 0.0, "quad": -0.0202, "n_cells": 2,
                           "cells": [[0, 2], [1, 0]]},
             "random_s1": {"pred_dce": -0.0303, "lin": 0.0, "quad": -0.0303, "n_cells": 2,
                           "cells": [[0, 3], [1, 3]]},
             "global": {"pred_dce": -0.0404, "lin": 0.0, "quad": -0.0404, "n_cells": None,
                        "cells": None}}}


def _cells(second_order=True):
    out = {}
    for (li, h), d8 in D8.items():
        rec = {"dce_pred8": d8, "dce_pred16": d8 * 1.5, "es_gain8": abs(d8) * 10,
               "es_gain16": abs(d8) * 12, "g_norm": 1.0 + li, "wo_norm": 2.0 + h, "n_inst": 40}
        if second_order:
            d2 = D2[(li, h)]
            rec.update({"dce_pred2_8": d2, "dce_pred2_16": d2 * 2.0,
                        "q_mass8": 0.1, "q_bal8": 0.1 + 2 * (d2 - d8)})   # identity-consistent
        out[(li, h)] = rec
    return out


def _cells_json(group_pred=None):
    blob = {"report": {"model": "org/ModelX", "budgets": [8, 16], "n_scored": 1791,
                       "estimator": "v2.1-fullrow"},
            "cells": {f"{li},{h}": rec for (li, h), rec in _cells().items()}}
    if group_pred is not None:
        blob["group_pred"] = group_pred
    return blob


def _deploy_json():
    """A held-out loss.json-shaped blob: per_cell rows (2 methods x the 8 cells), flat==1 on FLAT."""
    per_cell = []
    for method in ("topmass", "targeted"):
        for (li, h) in D8:
            per_cell.append({"arm": method, "s": 8, "layer": li, "head": h,
                             "flat": int((li, h) in FLAT), "es_mean": 0.1, "n": 100})
    return {"report": {"model": "org/ModelX"}, "per_cell": per_cell}


def test_sniff_deploy_and_dict():
    fm, src = sniff_flat_map(_deploy_json())
    assert fm == FLAT and src == "deploy_per_cell"
    fm2, src2 = sniff_flat_map({"flat_cells": {"0": [0], "1": [1]}})
    assert fm2 == FLAT and src2 == "flat_cells_dict"
    fm3, _ = sniff_flat_map({"flat_cells": {"0": [0, 3], "1": [2]}})
    assert fm3 == {(0, 0), (0, 3), (1, 2)}


def test_primary_is_second_order_with_first_order_fallback():
    assert primary_keys(_cells()) == ("dce_pred2_8", "dce_pred2_16")
    assert primary_keys(_cells(second_order=False)) == ("dce_pred8", "dce_pred16")


def test_random_cells_sampler_deterministic():
    uni = sorted(D8)
    a = random_cells(uni, 3, 0)
    b = random_cells(uni, 3, 0)
    c = random_cells(uni, 3, 1)
    assert a == b and len(a) == 3 and all(x in uni for x in a)
    assert random_cells(uni, 99, 0) == uni                     # k > |universe| -> everything
    assert isinstance(c, list)


def test_groups_membership_sums_and_capture_share_additive():
    """The additive path (no group_pred): membership, sums, capture share."""
    cells = _cells()
    pred = build_prediction(cells, FLAT, t0=DEFAULT_T0, seed=0)
    g = pred["groups"]
    assert pred["primary_stat"] == "dce_pred2_8" and pred["group_pred_used"] is False

    assert {tuple(c) for c in g["map_targeted"]["cells"]} == FLAT
    assert abs(g["map_targeted"]["pred_dce8"] - sum(D2[c] for c in FLAT)) < 1e-12
    assert abs(g["map_targeted"]["pred_dce8_first_order"] - sum(D8[c] for c in FLAT)) < 1e-12
    assert g["global"]["n_cells"] == 8
    assert abs(g["global"]["pred_dce8"] - sum(D2.values())) < 1e-12

    # grad_matched: |flat| most-negative dce_pred2_8 (NOT the first-order top-2), labelled additive
    gm = {tuple(c) for c in g["grad_matched"]["cells"]}
    assert gm == {(0, 1), (1, 2)} and gm != {(0, 2), (1, 2)}
    assert g["grad_matched"]["additive"] is True

    # random_matched drawn by THE shared sampler
    assert [tuple(c) for c in g["random_matched"]["cells"]] == random_cells(sorted(cells), 2, 0)

    cs = pred["capture_share_pred"]
    assert abs(cs - g["map_targeted"]["pred_dce8"] / g["global"]["pred_dce8"]) < 1e-12


def test_group_pred_passthrough():
    """With group_pred: the deployed groups take the EXACT mixed-field numbers; random cells come from
    the capture-time draw; random_matched_2 appears; grad_matched stays additive."""
    cells = _cells()
    pred = build_prediction(cells, FLAT, t0=DEFAULT_T0, seed=0, group_pred=GP)
    g = pred["groups"]
    assert pred["group_pred_used"] is True

    assert g["map_targeted"]["pred_dce8"] == -0.0301 and g["map_targeted"]["pred_dce16"] == -0.0101
    assert g["global"]["pred_dce8"] == -0.1234 and g["global"]["pred_dce16"] == -0.0404
    assert g["map_targeted"]["source"] == "group_pred"
    # map cells stay the flat map's (unchanged), first-order sums stay additive
    assert {tuple(c) for c in g["map_targeted"]["cells"]} == FLAT
    assert abs(g["map_targeted"]["pred_dce8_first_order"] - sum(D8[c] for c in FLAT)) < 1e-12

    # random groups: cells from the capture-time draws, preds from group_pred
    assert [tuple(c) for c in g["random_matched"]["cells"]] == [(0, 2), (1, 0)]
    assert g["random_matched"]["pred_dce8"] == -0.0777 and g["random_matched"]["seed"] == 0
    assert [tuple(c) for c in g["random_matched_2"]["cells"]] == [(0, 3), (1, 3)]
    assert g["random_matched_2"]["pred_dce8"] == -0.0555 and g["random_matched_2"]["seed"] == 1
    assert g["random_matched_2"]["pred_dce16"] == -0.0303

    # grad_matched unchanged: additive selection control
    assert g["grad_matched"]["additive"] is True
    assert abs(g["grad_matched"]["pred_dce8"] - (D2[(0, 1)] + D2[(1, 2)])) < 1e-12

    # capture share on the group_pred numbers
    assert abs(pred["capture_share_pred"] - (-0.0301 / -0.1234)) < 1e-12


def test_grad_thresh_threshold():
    cells = _cells()
    default = build_prediction(cells, FLAT, t0=DEFAULT_T0, seed=0)
    gt = {tuple(c) for c in default["groups"]["grad_thresh"]["cells"]}
    assert gt == {(0, 0), (0, 1), (0, 2), (1, 1), (1, 2)}
    tight = build_prediction(cells, FLAT, t0=0.005, seed=0)
    assert {tuple(c) for c in tight["groups"]["grad_thresh"]["cells"]} == {(0, 1), (1, 2)}


def test_first_order_fallback_table():
    cells = _cells(second_order=False)
    pred = build_prediction(cells, FLAT, t0=DEFAULT_T0, seed=0)
    assert pred["primary_stat"] == "dce_pred8"
    g = pred["groups"]
    assert {tuple(c) for c in g["grad_matched"]["cells"]} == {(0, 2), (1, 2)}
    assert g["global"]["pred_dce8"] == g["global"]["pred_dce8_first_order"]


def test_ranks_orderings_and_ladder():
    cells = _cells()
    pred = build_prediction(cells, FLAT, t0=DEFAULT_T0, seed=0)
    ranks = pred["ranks"]
    assert ranks["dce_pred2_8_asc"][0][:2] == [0, 1]
    assert [r[2] for r in ranks["dce_pred2_8_asc"]] == sorted(r[2] for r in ranks["dce_pred2_8_asc"])
    assert ranks["dce_pred8_asc"][0][:2] == [0, 2]
    for key in ("es_gain8_desc", "gnorm_es8_desc", "wo_es8_desc"):
        vals = [r[2] for r in ranks[key]]
        assert vals == sorted(vals, reverse=True) and len(ranks[key]) <= 30


def test_run_end_to_end_json(tmp_path):
    cells_path = tmp_path / "curvature_cells.json"
    flat_path = tmp_path / "loss.json"
    out_path = tmp_path / "curvature_pred.json"
    cells_path.write_text(json.dumps(_cells_json(group_pred=GP)))
    flat_path.write_text(json.dumps(_deploy_json()))

    cells, rep, gp = load_cells(str(cells_path))
    assert len(cells) == 8 and rep["model"] == "org/ModelX" and gp == GP
    fm, src = load_flat_map(str(flat_path))
    assert fm == FLAT and src == "deploy_per_cell"

    blob = run(str(cells_path), str(flat_path), str(out_path), seed=0)
    disk = json.loads(out_path.read_text())
    assert disk["report"]["group_pred_used"] is True
    assert disk["report"]["primary_stat"] == "dce_pred2_8"
    assert set(disk["groups"]) == {"map_targeted", "global", "grad_matched", "grad_thresh",
                                   "random_matched", "random_matched_2"}
    assert disk["groups"]["map_targeted"]["pred_dce8"] == -0.0301
    assert disk["groups"]["random_matched"]["pred_dce8"] == -0.0777
    assert abs(disk["capture_share_pred"] - (-0.0301 / -0.1234)) < 1e-12
    assert disk["capture_share_pred"] == blob["capture_share_pred"]
    for d in disk["groups"].values():
        assert {"pred_dce8", "pred_dce16", "pred_dce8_first_order",
                "pred_dce16_first_order"} <= set(d)

    # without group_pred the run falls back to additive sums (and no random_matched_2)
    cells_path.write_text(json.dumps(_cells_json()))
    run(str(cells_path), str(flat_path), str(out_path), seed=0)
    disk2 = json.loads(out_path.read_text())
    assert disk2["report"]["group_pred_used"] is False
    assert "random_matched_2" not in disk2["groups"]
    assert abs(disk2["groups"]["map_targeted"]["pred_dce8"] - sum(D2[c] for c in FLAT)) < 1e-12

