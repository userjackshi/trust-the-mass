"""Stdlib guard for analyze_selector_loss.py: the protocol-identity gate fires, the merge of synthetic held-out loss + selector-loss
loss.json blobs yields the expected columns, the reading classification and recovery_frac are
correct, and the paired document bootstrap is reproducible. No torch -- runs anywhere, like the other
analysis guards (mirrors tests/test_analyze_loss.py)."""

import math

import pytest

from analyze_selector_loss import analyze_family, _reading, PROTOCOL_TOL

NDOC = 12


def _ppl_entry(ce):
    return {"nll_sum": ce * 1000, "n_tokens": 1000, "ppl": math.exp(ce), "ce": ce}


def _per_doc(method_s_ce):
    """[(method, s, ce)] -> per_doc list with NDOC constant-CE docs (nll=ce*1000, ntok=1000), so the
    bootstrap CI collapses to the point ΔCE -- hand-checkable."""
    out = []
    for method, s, ce in method_s_ce:
        for ex in range(NDOC):
            out.append({"example": ex, "arm": method, "s": s, "nll_sum": ce * 1000, "n_tokens": 1000})
    return out


def _loss_blob(model="org/ModelX"):
    """A minimal loss.json blob of the held-out loss run: dense@0, topmass@{8,16,32}, mass_vnorm, targeted, bal@8."""
    methods = [("dense", 0, 0.090), ("topmass", 8, 0.100), ("topmass", 16, 0.100), ("topmass", 32, 0.100),
            ("mass_vnorm", 8, 0.099), ("targeted", 8, 0.097), ("balancing", 8, 0.095)]
    ppl = {}
    for method, s, ce in methods:
        ppl.setdefault(method, {})[str(s)] = _ppl_entry(ce)
    return {"report": {"model": model, "seq_len": 2048, "n_examples": NDOC, "primary_budget": 8},
            "ppl": ppl, "recon": {}, "per_doc": _per_doc(methods), "per_cell": []}


def _sel_loss_blob(model="org/ModelX", ce_topmass8=0.100, ce_hybrid_snapkv=0.096, ce_snapkv8=0.102):
    """A minimal selector-loss blob: topmass@8 (protocol ref), snapkv@{8,16}, h2o/quest/streaming@8, cf@8,
    hybrid_*@8. Numbers are chosen so recovery_frac(hybrid_snapkv) is hand-checkable."""
    methods = [("topmass", 8, ce_topmass8),
            ("snapkv", 8, ce_snapkv8), ("snapkv", 16, 0.098),
            ("h2o", 8, 0.101), ("quest", 8, 0.103), ("streaming", 8, 0.110),
            ("tova_cf", 8, 0.104), ("h2o_cf", 8, 0.103),
            ("hybrid_snapkv", 8, ce_hybrid_snapkv), ("hybrid_h2o", 8, 0.0965),
            ("hybrid_quest", 8, 0.0970)]
    ppl, recon = {}, {}
    for method, s, ce in methods:
        ppl.setdefault(method, {})[str(s)] = _ppl_entry(ce)
        recon.setdefault(method, {})[str(s)] = {"es_mean": 0.5, "es_flat_mean": 0.7, "es_peaked_mean": 0.3}
    return {"report": {"model": model, "seq_len": 2048, "n_examples": NDOC, "primary_budget": 8},
            "ppl": ppl, "recon": recon, "per_doc": _per_doc(methods), "per_cell": []}


# --------------------------------------------------------------------------- protocol gate


def test_protocol_gate_passes_on_matching_topmass():
    csv_rows, ci_rows, v = analyze_family(_loss_blob(), _sel_loss_blob(ce_topmass8=0.1005), boot=200)
    assert abs(v["protocol_dce"] - 0.0005) < 1e-9 and abs(v["protocol_dce"]) < PROTOCOL_TOL
    assert csv_rows and ci_rows


def test_protocol_gate_aborts_on_mismatch():
    # topmass@8 differs by 0.005 > 1e-3 -> abort loudly (SystemExit), NOT a STOP
    with pytest.raises(SystemExit) as ei:
        analyze_family(_loss_blob(), _sel_loss_blob(ce_topmass8=0.105), boot=50)
    assert "PROTOCOL-IDENTITY GATE FAILED" in str(ei.value)
    assert "0.10" in str(ei.value)                             # prints both CE values


# --------------------------------------------------------------------------- columns / classification


def test_csv_columns_and_reading():
    csv_rows, ci_rows, _ = analyze_family(_loss_blob(), _sel_loss_blob(), boot=200)
    assert all(len(r) == 15 for r in csv_rows)                 # the 15 selector_loss.csv columns
    assert all(len(r) == 10 for r in ci_rows)
    by_method = {r[1]: r for r in csv_rows}
    assert by_method["snapkv"][2] == "pq"                         # reading column
    assert by_method["tova_cf"][2] == "cf"
    assert by_method["hybrid_snapkv"][2] == "hybrid"
    assert _reading("streaming") == "pq" and _reading("h2o_cf") == "cf"


def test_dce_vs_topmass_uses_loss_topmass_at_higher_budget():
    """snapkv@16 has no analyze_selector_loss topmass@16; the merge supplies the held-out loss run's topmass@16 (=0.100) as the reference."""
    csv_rows, _, _ = analyze_family(_loss_blob(), _sel_loss_blob(), boot=200)
    row = next(r for r in csv_rows if r[1] == "snapkv" and r[3] == 16)
    assert abs(row[5] - (0.098 - 0.100)) < 1e-9                # dce_vs_topmass = -0.002


# --------------------------------------------------------------------------- recovery_frac


def test_recovery_frac_hybrid():
    """recovery_frac = (ce_base - ce_hybrid)/(ce_base - ce_balancing), balancing from the held-out loss blob.
    base snapkv=0.102, hybrid=0.096, balancing(held-out loss)=0.095 -> (0.006)/(0.007) = 0.857."""
    csv_rows, ci_rows, _ = analyze_family(_loss_blob(), _sel_loss_blob(), boot=200)
    row = next(r for r in csv_rows if r[1] == "hybrid_snapkv" and r[3] == 8)
    assert abs(row[14] - (0.006 / 0.007)) < 1e-4               # recovery_frac column (last)
    # non-hybrid rows carry an empty recovery_frac
    snap = next(r for r in csv_rows if r[1] == "snapkv" and r[3] == 8)
    assert snap[14] == ""
    # dce_vs_dense = ce - ce_dense(0.090); snapkv@8 = 0.102 - 0.090 = 0.012
    assert abs(snap[8] - 0.012) < 1e-9


def test_bootstrap_ci_collapses_on_constant_docs():
    """Constant per-doc CE -> every resample gives the same ΔCE -> lo95 == hi95 == point ΔCE."""
    csv_rows, _, _ = analyze_family(_loss_blob(), _sel_loss_blob(), boot=300)
    row = next(r for r in csv_rows if r[1] == "quest" and r[3] == 8)
    dce, lo, hi = row[5], row[6], row[7]
    assert abs(lo - dce) < 1e-9 and abs(hi - dce) < 1e-9       # 0.103 - 0.100 = 0.003


def test_hybrid_gate_pass_recorded():
    """hybrid_snapkv: dce_vs_base = 0.096-0.102 = -0.006 (<0) and recovery 0.857 (>=0.5) -> gate hit."""
    _, _, v = analyze_family(_loss_blob(), _sel_loss_blob(), boot=200)
    assert v["gate_hits"]["snapkv"] is True
