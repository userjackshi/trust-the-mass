"""CPU tests for the curvature predictor analysis (analyze_curvature, stdlib-only).

Synthetic pred + measured JSONs with planted values pin both modes exactly:
  * --scatter : the (family, group, s, pred, measured, n_cells) rows are exact; Spearman on a
                hand-known ranking is 1.0 and the scatter check is GO; a sign-flipped/ scrambled measured
                run flips it to NO-GO.
  * --control : the capture ratios ΔCE(method)/ΔCE(global) are exact and the control check flips with its
                thresholds.
Pure stdlib (no torch), like the module under test.
"""

import csv
import json
import math

import analyze_curvature

MODEL = "Qwen/Qwen3-1.7B"
FAM = "Qwen3-1.7B"


# --------------------------------------------------------------------------- blob builders


def _ppl_entry(ce, ntok):
    return {"nll_sum": ce * ntok, "n_tokens": ntok, "ppl": math.exp(ce), "ce": ce}


def _deploy_blob(ce_by_method, model=MODEL, ndocs=3, ntok=100):
    """A loss.json-shaped blob: ce_by_method is a list of (method, s, ce). Per-doc nll is constant
    per method so the aggregate CE == the planted ce exactly (and the doc-bootstrap CI is degenerate)."""
    ppl, per_doc = {}, []
    for (method, s, ce) in ce_by_method:
        ppl.setdefault(method, {})[str(s)] = _ppl_entry(ce, ntok * ndocs)
        for ex in range(ndocs):
            per_doc.append({"example": ex, "arm": method, "s": s, "nll_sum": ce * ntok,
                            "n_tokens": ntok})
    methods = []
    for (method, _, _) in ce_by_method:
        if method not in methods:
            methods.append(method)
    return {"report": {"model": model, "arms": methods}, "ppl": ppl, "recon": {},
            "per_doc": per_doc, "per_cell": []}


def _pred_blob(groups, capture_share_pred=0.2, model=MODEL):
    return {"report": {"model": model}, "groups": groups,
            "capture_share_pred": capture_share_pred}


def _write(tmp_path, name, blob):
    p = tmp_path / name
    with open(p, "w") as f:
        json.dump(blob, f)
    return str(p)


# --------------------------------------------------------------------------- (a) scatter check


def _scatter_inputs(tmp_path, ce_balancing8):
    """Pred groups map_targeted (pred -0.02 @8, -0.03 @16) + global (pred -0.10 @8); a held-out-loss-shaped
    measured blob with targeted/balancing/topmass. dce(targeted,8)=-0.01, dce(targeted,16)=-0.02,
    dce(balancing,8)=ce_balancing8-0.50."""
    pred = _pred_blob({
        "map_targeted": {"cells": [[0, 0]] * 5, "n_cells": 5, "pred_dce8": -0.02, "pred_dce16": -0.03},
        "global": {"cells": [], "n_cells": 40, "pred_dce8": -0.10},
    })
    measured = _deploy_blob([
        ("topmass", 8, 0.50), ("topmass", 16, 0.45),
        ("targeted", 8, 0.49), ("targeted", 16, 0.43),
        ("balancing", 8, ce_balancing8),
    ])
    pp = _write(tmp_path, "curvature_pred.json", pred)
    mp = _write(tmp_path, "loss.json", measured)
    return pp, mp


def _rows_by_key(rows):
    return {(r[1], r[2]): (round(r[3], 5), round(r[4], 5), r[5]) for r in rows}


def test_scatter_rows_and_go(tmp_path):
    pp, mp = _scatter_inputs(tmp_path, ce_balancing8=0.42)      # dce(balancing,8) = -0.08
    out = tmp_path / "curvature_scatter.csv"
    res = analyze_curvature.main(["--scatter", "--pred-glob", pp, "--measured-glob", mp,
                             "--out-csv", str(out)])
    by = _rows_by_key(res["rows"])
    # (group, s) -> (pred, measured, n_cells)
    assert by[("map_targeted", 8)] == (-0.02, -0.01, 5)
    assert by[("map_targeted", 16)] == (-0.03, -0.02, 5)
    assert by[("global", 8)] == (-0.1, -0.08, 40)
    assert abs(res["spearman"] - 1.0) < 1e-9                    # pred ranks == measured ranks
    # every qualifying (|measured|>0.01) point has pred/measured signs agreeing -> scatter check GO
    assert res["sign_agree"] == res["n_qual"] and res["n_qual"] >= 2
    assert res["gate"] == "GO"

    with open(out) as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["family", "group", "s", "pred", "measured", "n_cells"]
    body = {(r[1], r[2]): (float(r[3]), float(r[4])) for r in rows[1:]}
    assert abs(body[("map_targeted", "8")][1] - (-0.01)) < 1e-9
    assert abs(body[("global", "8")][0] - (-0.10)) < 1e-9


def test_scatter_sign_flip_is_no_go(tmp_path):
    """Flip dce(balancing,8) positive (ce=0.58 -> +0.08 vs pred -0.10): the ranking scrambles
    (Spearman<0.8) AND the global sign disagrees, so the scatter check flips to NO-GO."""
    pp, mp = _scatter_inputs(tmp_path, ce_balancing8=0.58)      # dce(balancing,8) = +0.08
    res = analyze_curvature.main(["--scatter", "--pred-glob", pp, "--measured-glob", mp])
    by = _rows_by_key(res["rows"])
    assert by[("global", 8)] == (-0.1, 0.08, 40)
    assert res["spearman"] < 0.8
    assert res["sign_agree"] < res["n_qual"]                    # global sign disagrees
    assert res["gate"] == "NO-GO"


# --------------------------------------------------------------------------- (b) control check


def _control_deploy(tmp_path):
    """dce: global -0.10, map -0.02 (ratio .2), grad -0.07 (ratio .7), random -0.01 (ratio .1)."""
    dep = _deploy_blob([
        ("dense", 0, 0.30), ("topmass", 8, 0.50),
        ("map_targeted", 8, 0.48), ("grad_matched", 8, 0.43),
        ("random_matched", 8, 0.49), ("global", 8, 0.40),
    ])
    return _write(tmp_path, "curvature_deploy.json", dep)


def test_control_ratios_and_go(tmp_path):
    dep = _control_deploy(tmp_path)
    out = tmp_path / "curvature_control.csv"
    res = analyze_curvature.main(["--control", "--deploy", dep, "--map-ref-ratio", "0.2",
                             "--control-min", "0.60", "--boot", "200", "--out-csv", str(out)])
    r = res["ratios"]
    assert abs(r["map_targeted"] - 0.2) < 1e-9
    assert abs(r["grad_matched"] - 0.7) < 1e-9
    assert abs(r["random_matched"] - 0.1) < 1e-9
    assert res["clauses"] == {"grad": True, "rand": True, "map": True}
    assert res["gate"] == "GO"
    with open(out) as f:
        hdr = next(csv.reader(f))
    assert hdr == ["family", "arm", "s", "dce", "dce_lo95", "dce_hi95", "ratio_vs_global"]


def test_control_no_go_on_threshold(tmp_path):
    dep = _control_deploy(tmp_path)
    # grad ratio 0.7 < control_min 0.8 -> grad clause fails -> NO-GO
    res_hi = analyze_curvature.main(["--control", "--deploy", dep, "--map-ref-ratio", "0.2",
                                "--control-min", "0.80", "--boot", "50"])
    assert res_hi["clauses"]["grad"] is False and res_hi["gate"] == "NO-GO"
    # map ref far from 0.2 -> map clause fails -> NO-GO
    res_map = analyze_curvature.main(["--control", "--deploy", dep, "--map-ref-ratio", "0.9",
                                 "--control-min", "0.60", "--boot", "50"])
    assert res_map["clauses"]["map"] is False and res_map["gate"] == "NO-GO"
