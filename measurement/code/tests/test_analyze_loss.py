"""Stdlib guard for analyze_loss.py: the pre-registered GO/STOP verdict fires correctly and the CSV
rows have the right shape. No torch -- runs anywhere, like the other analysis guards."""

import math

from analyze_loss import analyze_one


def _blob(ce_targeted, es_flat_targeted=0.10):
    """A loss.json-shaped blob at s=8: top-mass CE 0.100, dense 0.090, mass_vnorm 0.099,
    targeted at ce_targeted; flat-cell reconstruction drops under balancing."""
    def ppl(ce):
        return {"nll_sum": ce * 1000, "n_tokens": 1000, "ppl": math.exp(ce), "ce": ce}
    per_doc = []
    for method, ce in [("topmass", 0.100), ("mass_vnorm", 0.099), ("targeted", ce_targeted),
                    ("balancing", ce_targeted), ("dense", 0.090)]:
        s = 0 if method == "dense" else 8
        for ex in range(12):
            per_doc.append({"example": ex, "arm": method, "s": s, "nll_sum": ce * 1000, "n_tokens": 1000})
    return {
        "report": {"model": "org/ModelX", "seq_len": 2048, "content": "prose", "n_examples": 12,
                   "primary_budget": 8, "go_min_margin_ce": 0.002, "n_flat_cells": 2, "n_total_cells": 4},
        "ppl": {"dense": {"0": ppl(0.090)}, "topmass": {"8": ppl(0.100)},
                "mass_vnorm": {"8": ppl(0.099)}, "targeted": {"8": ppl(ce_targeted)},
                "balancing": {"8": ppl(ce_targeted)}},
        "recon": {"topmass": {"8": {"es_flat_mean": 0.20, "es_peaked_mean": 0.05, "es_mean": 0.12}},
                  "mass_vnorm": {"8": {"es_flat_mean": 0.19, "es_peaked_mean": 0.05, "es_mean": 0.11}},
                  "targeted": {"8": {"es_flat_mean": es_flat_targeted, "es_peaked_mean": 0.05,
                                     "es_mean": 0.08}}},
        "per_doc": per_doc,
        "per_cell": [{"arm": "targeted", "s": 8, "layer": 0, "head": 0, "flat": 1,
                      "es_mean": es_flat_targeted, "n": 100}],
    }


def test_verdict_go():
    csv_rows, ci_rows, v = analyze_one(_blob(0.095), boot=300)   # targeted clearly below top-mass
    assert v[0] == "ModelX" and v[1] == "LOSS-GO"
    assert v[3] < 0 and v[5] < 0                                  # dce and its upper CI below 0
    # csv has the family-prefixed columns and one row per (method,budget)
    assert all(len(r) == 12 for r in csv_rows)
    assert all(len(r) == 10 for r in ci_rows)
    assert any(r[1] == "targeted" for r in csv_rows)


def test_verdict_stop():
    _, _, v = analyze_one(_blob(0.1005), boot=300)               # targeted ~ top-mass (tie)
    assert v[1] == "LOSS-STOP"                                      # precondition holds but dce CI incl. 0


def test_verdict_invalid_when_no_recon_drop():
    # targeted es_flat == top-mass es_flat -> mechanism precondition fails -> INVALID (not STOP)
    _, _, v = analyze_one(_blob(0.095, es_flat_targeted=0.20), boot=200)
    assert v[1] == "LOSS-INVALID"
