"""Curvature predictor -- turn the conversion-predictor capture into deploy targeting groups (no GPU / stdlib).

Reads ``curvature_capture.py``'s ``curvature_cells.json`` -- per (layer,head): the second-order attributions
dce_pred2_{8,16} (primary), the first-order control dce_pred{8,16}, q_mass/q_bal, es_gain{8,16},
g_norm, wo_norm, n_inst; plus the top-level ``group_pred`` block of EXACT mixed-field group
predictions -- and a flat-cell map (``--flat-from``), and emits the predicted downstream CE change per
candidate cell-set. This is the one-pass a-priori answer to "which cells will the balancing switch
convert (lower loss), and does the map (Figure 3) point at them?"

MIXED-FIELD group predictions: per-cell sums are not additive across cells, because cross-cell Hessian
off-diagonals dominate (on Qwen3-1.7B the random set beats both selected sets, App. E, Figure 5), so
a group S's prediction must come from its OWN deployed
field delta_mix(S) (= delta_bal on S, delta_mass elsewhere):

    pred_dce(S) = [<g, delta_mix(S)> + 1/2 delta_mix(S)^T H delta_mix(S)]
                - [<g, delta_mass >  + 1/2 delta_mass^T  H delta_mass ]

curvature_capture computes these exactly (one HVP per field) and emits them as ``group_pred``. When present,
``map_targeted`` / ``global`` / ``random_matched`` (= random_s0) / ``random_matched_2`` (= random_s1)
take pred_dce8/16 DIRECTLY from it (dicts carry ``source: "group_pred"``); ``grad_matched`` keeps the
additive per-cell sum as a ladder control (``additive: true`` -- a control; on Qwen3-1.7B no ranking of
cells tried beat the random set, App. E). Without ``group_pred`` (a cells file lacking the block)
every group falls back to the additive sums. ``capture_share_pred`` = pred_dce8(map)/pred_dce8(global),
group_pred-based when available. The first-order sums ``pred_dce{s}_first_order`` are always additive
(first order IS additive: lin(S) == Sigma_{c in S} dce_pred{s}).

``random_cells`` is THE shared sampler: curvature_capture's capture-time random groups and the deployed
random_matched method must be the SAME cells (seed 0; random_matched_2 seed 1) -- pinned by test.

Groups: map_targeted (the flat map), global (all cells), grad_matched (|map| most-negative dce_pred2_8,
additive control), grad_thresh (dce_pred2_8 < -t0, t0 = DEFAULT_T0),
random_matched(+_2). Plus the controls ladder: rankings by dce_pred2_8, dce_pred8, es_gain8,
g_norm*es_gain8, wo_norm*es_gain8 (top-30 each).

``--flat-from`` sniffs its input by keys: a held-out loss run's ``loss.json`` (has ``per_cell`` -> cells with
flat==1), a prefill-probe ``meta.json`` (a top-level ``flat_cells`` dict).
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List, Optional, Set, Tuple

Cell = Tuple[int, int]
CS_EPS = 1e-12
DEFAULT_T0 = 0.0005                            # grad_thresh threshold on the primary stat


def random_cells(universe, k: int, seed: int) -> List[Cell]:
    """THE shared random-group sampler. curvature_capture (capture-time mixed fields random_s{0,1}) and this
    module (the deployed random_matched method) MUST draw identical sets, so both use this single helper:
    sorted sample of size k from the SORTED universe under random.Random(seed)."""
    uni = sorted(universe)
    return sorted(random.Random(seed).sample(uni, min(int(k), len(uni))))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def load_cells(path: str) -> Tuple[Dict[Cell, dict], dict, dict]:
    """``curvature_cells.json`` -> ({(layer,head): record}, report, group_pred ({} when absent))."""
    with open(path) as f:
        blob = json.load(f)
    cells: Dict[Cell, dict] = {}
    for k, rec in blob.get("cells", {}).items():
        li, h = k.split(",")
        cells[(int(li), int(h))] = rec
    return cells, blob.get("report", {}), blob.get("group_pred", {}) or {}


def primary_keys(cells: Dict[Cell, dict]) -> Tuple[str, str]:
    """(k8, k16): the second-order columns if the table carries them, else the first-order fallback
    (a cells file without second-order columns -- flagged upstream via report.primary_stat)."""
    if any("dce_pred2_8" in rec for rec in cells.values()):
        return "dce_pred2_8", "dce_pred2_16"
    return "dce_pred8", "dce_pred16"


def sniff_flat_map(blob: dict) -> Tuple[Set[Cell], str]:
    """Recover the flat-cell set from either accepted shape -> (set of (layer,head), source).

    A held-out loss run's ``loss.json``: a ``per_cell`` list whose rows carry ``flat`` in {0,1} (a cell is flat iff
    any of its rows has flat==1). A prefill-probe ``meta.json``: a top-level ``flat_cells`` dict
    ``{str(layer): [heads]}``.
    """
    if isinstance(blob.get("per_cell"), list):
        fm = {(int(r["layer"]), int(r["head"])) for r in blob["per_cell"] if int(r.get("flat", 0)) == 1}
        return fm, "deploy_per_cell"
    fc = blob.get("flat_cells")
    if fc is None and isinstance(blob.get("report"), dict):
        fc = blob["report"].get("flat_cells")
    if isinstance(fc, dict):
        fm = {(int(lk), int(h)) for lk, hs in fc.items() for h in hs}
        return fm, "flat_cells_dict"
    raise ValueError("--flat-from: could not sniff a flat map (need a loss.json 'per_cell' list "
                     "or a meta.json 'flat_cells' dict).")


def load_flat_map(path: str) -> Tuple[Set[Cell], str]:
    with open(path) as f:
        return sniff_flat_map(json.load(f))


# ---------------------------------------------------------------------------
# Groups
# ---------------------------------------------------------------------------


def _sum(cells: Dict[Cell, dict], cell_list: List[Cell], key: str) -> float:
    return float(sum(cells[c].get(key, 0.0) for c in cell_list if c in cells))


def group(cells: Dict[Cell, dict], cell_list: List[Cell], k8: str = "dce_pred2_8",
          k16: str = "dce_pred2_16") -> dict:
    """{cells, n_cells, pred_dce8, pred_dce16, pred_dce{8,16}_first_order} -- the ADDITIVE sums of the
    per-cell columns (group_pred overrides the second-order sums for the deployed groups when
    available; the *_first_order sums are exact regardless, first order being additive)."""
    cl = sorted(c for c in cell_list if c in cells)
    return {
        "cells": [[li, h] for (li, h) in cl], "n_cells": len(cl),
        "pred_dce8": _sum(cells, cl, k8), "pred_dce16": _sum(cells, cl, k16),
        "pred_dce8_first_order": _sum(cells, cl, "dce_pred8"),
        "pred_dce16_first_order": _sum(cells, cl, "dce_pred16"),
    }


def _ranking(cells: Dict[Cell, dict], all_cells: List[Cell], valfn, reverse: bool, n: int = 30
             ) -> List[list]:
    ordered = sorted(all_cells, key=valfn, reverse=reverse)[:n]
    return [[li, h, float(valfn((li, h)))] for (li, h) in ordered]


def _gp(group_pred: dict, name: str, s: int) -> dict:
    return (group_pred.get(str(s), {}) or {}).get(name, {}) or {}


def _apply_group_pred(groups: Dict[str, dict], cells: Dict[Cell, dict], group_pred: dict,
                      k8: str, k16: str) -> None:
    """Overwrite the deployed groups' pred_dce8/16 with the EXACT mixed-field predictions and add
    random_matched(_2) from the capture-time draws (authoritative cells)."""
    for gname, pname in (("map_targeted", "map_targeted"), ("global", "global")):
        for s, key in ((8, "pred_dce8"), (16, "pred_dce16")):
            d = _gp(group_pred, pname, s)
            if d:
                groups[gname][key] = float(d.get("pred_dce", 0.0))
        groups[gname]["source"] = "group_pred"
    for gname, pname, seed in (("random_matched", "random_s0", 0), ("random_matched_2",
                                                                    "random_s1", 1)):
        d8 = _gp(group_pred, pname, 8)
        cl = [tuple(c) for c in d8.get("cells", [])] if d8.get("cells") is not None else None
        if cl is None:                                          # fallback: shared sampler
            k = groups["map_targeted"]["n_cells"]
            cl = random_cells(sorted(cells), k, seed)
        g = group(cells, cl, k8, k16)
        for s, key in ((8, "pred_dce8"), (16, "pred_dce16")):
            d = _gp(group_pred, pname, s)
            if d:
                g[key] = float(d.get("pred_dce", 0.0))
        g["source"] = "group_pred"
        g["seed"] = seed
        groups[gname] = g


def build_prediction(cells: Dict[Cell, dict], flat_map: Set[Cell], t0: float, seed: int,
                     group_pred: Optional[dict] = None) -> dict:
    """Assemble every group + the capture-share + the controls-ladder rankings from a per-cell table
    (and, when present, the exact mixed-field ``group_pred`` -- per-cell sums are not additive across cells,
    so the deployed groups' predictions come from their own fields). Ranking/thresholding use the
    primary (second-order) per-cell column; first-order stays in the ladder."""
    k8, k16 = primary_keys(cells)
    all_cells = sorted(cells)
    present_flat = [c for c in all_cells if c in flat_map]      # flat cells we actually measured
    k = len(present_flat)

    by_primary_asc = sorted(all_cells, key=lambda c: cells[c].get(k8, 0.0))   # most negative first
    grad_matched = by_primary_asc[:k]
    grad_thresh = [c for c in all_cells if cells[c].get(k8, 0.0) < -t0]
    random_matched = random_cells(all_cells, k, seed) if all_cells else []

    groups = {
        "map_targeted": group(cells, present_flat, k8, k16),
        "global": group(cells, all_cells, k8, k16),
        "grad_matched": {**group(cells, grad_matched, k8, k16), "additive": True},
        "grad_thresh": {**group(cells, grad_thresh, k8, k16), "t0": float(t0)},
        "random_matched": group(cells, random_matched, k8, k16),
    }
    if group_pred:
        _apply_group_pred(groups, cells, group_pred, k8, k16)
    g_global = groups["global"]["pred_dce8"]
    capture_share = (groups["map_targeted"]["pred_dce8"] / g_global
                     if abs(g_global) > CS_EPS else None)

    def v_primary(c):
        return cells[c].get(k8, 0.0)

    def v_dce8(c):
        return cells[c].get("dce_pred8", 0.0)

    def v_es8(c):
        return cells[c].get("es_gain8", 0.0)

    def v_gn_es(c):
        return cells[c].get("g_norm", 0.0) * cells[c].get("es_gain8", 0.0)

    def v_wo_es(c):
        return cells[c].get("wo_norm", 0.0) * cells[c].get("es_gain8", 0.0)

    ranks = {
        "dce_pred2_8_asc": _ranking(cells, all_cells, v_primary, reverse=False),   # primary converters
        "dce_pred8_asc": _ranking(cells, all_cells, v_dce8, reverse=False),        # first-order control
        "es_gain8_desc": _ranking(cells, all_cells, v_es8, reverse=True),
        "gnorm_es8_desc": _ranking(cells, all_cells, v_gn_es, reverse=True),
        "wo_es8_desc": _ranking(cells, all_cells, v_wo_es, reverse=True),
    }
    return {"groups": groups, "capture_share_pred": capture_share, "ranks": ranks,
            "n_flat_measured": k, "primary_stat": k8,
            "group_pred_used": bool(group_pred)}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(cells_path: str, flat_from: str, out: str, seed: int) -> dict:
    cells, cells_report, group_pred = load_cells(cells_path)
    flat_map, flat_source = load_flat_map(flat_from)
    t0 = DEFAULT_T0
    pred = build_prediction(cells, flat_map, t0, seed, group_pred)
    out_blob = {
        "report": {
            "cells": os.path.abspath(cells_path), "flat_from": os.path.abspath(flat_from),
            "flat_source": flat_source, "n_flat": len(flat_map),
            "n_flat_measured": pred["n_flat_measured"], "n_cells_measured": len(cells),
            "primary_stat": pred["primary_stat"], "group_pred_used": pred["group_pred_used"],
            "t0": t0, "seed": int(seed),
            "model": cells_report.get("model"), "budgets": cells_report.get("budgets"),
            "estimator": cells_report.get("estimator"), "n_scored": cells_report.get("n_scored"),
        },
        "groups": pred["groups"], "capture_share_pred": pred["capture_share_pred"],
        "ranks": pred["ranks"],
    }
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out_blob, f, indent=2)
    os.replace(tmp, out)

    g = pred["groups"]
    cs = pred["capture_share_pred"]
    print(f"=== curvature predict ({pred['primary_stat']}; group_pred={'YES' if pred['group_pred_used'] else 'no'}): "
          f"{len(cells)} cells, {len(flat_map)} flat ({pred['n_flat_measured']} measured), "
          f"map source {flat_source} ===", flush=True)
    names = ["map_targeted", "grad_matched", "grad_thresh", "random_matched"]
    if "random_matched_2" in g:
        names.append("random_matched_2")
    names.append("global")
    for name in names:
        d = g[name]
        src = "  [exact-field]" if d.get("source") == "group_pred" else ""
        print(f"  {name:16s} n={d['n_cells']:4d}  pred_dce8={d['pred_dce8']:+.5f}  "
              f"(1st-order {d['pred_dce8_first_order']:+.5f})  pred_dce16={d['pred_dce16']:+.5f}"
              f"{src}", flush=True)
    print(f"  capture_share_pred = {cs if cs is None else round(cs, 4)}  (t0={t0}, seed={seed}) -> {out}",
          flush=True)
    return out_blob


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True, help="curvature_capture.py's curvature_cells.json")
    ap.add_argument("--flat-from", required=True,
                    help="flat-cell map: a held-out loss run's loss.json OR a prefill-probe meta.json (top-level flat_cells)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    run(args.cells, args.flat_from, args.out, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
