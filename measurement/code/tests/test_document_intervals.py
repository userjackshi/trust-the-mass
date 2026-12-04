"""Stdlib guard for document_intervals.py (the document-cluster CI panel). No torch/numpy -- runs anywhere,
like the other analysis guards (register of tests/test_ceiling.py / test_absolute_bounds.py).

Covers: the win label is recomputed from ES/es_mass (dropped_mass_auc's rule) and IGNORES the recorded
nonmass_wins field, incl. an es_mass=0 row; the document-cluster bootstrap is content-addressed /
byte-reproducible; n_docs counting + the ess_limited disclosure flag; the rho_es readout branch
(present -> median/fraction, absent -> empty strings + rho_es_available=0); degenerate single-class
AUC draws are skipped-and-counted via n_boot_valid; the two CSV column contracts; and the real
consistency gate -- the point auc_m reproduces dropped_mass_auc.py's dropped_mass_auc*.csv (grid families vs
dropped_mass_auc_s8.csv, the 7B large-model run vs dropped_mass_auc_large_s8.csv, pooled vs dropped_mass_auc.csv) to <= 1e-3 for
all five families."""

import csv
import json
import math
import os

import pytest

import paths
import document_intervals as B
from dropped_mass_auc import auc as xm_auc


# --------------------------------------------------------------------------- fixtures
def _rec(example, s, dropped_mass, es_mass, ES, kappa_bal=1.0, rho_es=None, nonmass_wins=None):
    """A synthetic measurement record with the fields document_intervals reads. kappa follows the recorded
    degenerate convention (ES>0 -> es_mass/ES; both-zero -> 1; ES=0 & es_mass>0 -> +inf)."""
    if ES > 0:
        kappa = es_mass / ES
    else:
        kappa = 1.0 if es_mass <= 0 else float("inf")
    r = {"example": example, "s": s, "dropped_mass": dropped_mass, "es_mass": es_mass,
         "ES": ES, "kappa": kappa, "kappa_bal": kappa_bal}
    if rho_es is not None:
        r["rho_es"] = rho_es
    if nonmass_wins is not None:
        r["nonmass_wins"] = nonmass_wins            # deliberately present so we can prove it is ignored
    return r


def _write_run(tmp_path, model, records):
    blob = {"report": {"model": model}, "records": records}
    p = os.path.join(str(tmp_path), f"{model.split('/')[-1]}.json")
    with open(p, "w") as f:
        json.dump(blob, f)
    return p


def _synth_runs(tmp_path, n_docs=4):
    """Two synthetic families (one flagged as a large-model run), n_docs documents at every budget, mixed win classes,
    NO rho_es field -- for a full build() over the contract/determinism paths."""
    runs = []
    for fam, is_large in (("org/SynthA", False), ("org/SynthB", True)):
        recs = []
        for ex in range(n_docs):
            for s in B.BUDGETS:
                for h in range(4):
                    ES = 0.02 if (h % 2 == 0) else 0.10       # h even -> win (0.02<=0.09), odd -> not
                    recs.append(_rec(ex, s, 0.05 + 0.1 * h, 0.10, ES))
        runs.append((fam, _write_run(tmp_path, fam, recs), is_large))
    return tuple(runs)


# --------------------------------------------------------------------------- (1) win-label parity
def test_win_label_recompute_matches_dropped_mass_auc_and_ignores_recorded_flag(tmp_path):
    recs = [
        _rec(0, 8, 0.1, 0.10, 0.100),                     # 0: 0.100<=0.09? no  -> win 0
        _rec(0, 8, 0.2, 0.10, 0.050),                     # 1: 0.050<=0.09  yes -> win 1
        _rec(0, 8, 0.3, 0.00, 0.000),                     # 2: es_mass=0        -> win 0
        _rec(0, 8, 0.4, 0.10, 0.090),                     # 3: 0.090<=0.09  yes -> win 1
        _rec(0, 8, 0.5, 0.10, 0.095, nonmass_wins=1.0),   # 4: 0.095<=0.09? no  -> win 0 (flag=1 ignored)
        _rec(0, 8, 0.6, 0.10, 0.080, nonmass_wins=0.0),   # 5: 0.080<=0.09  yes -> win 1 (flag=0 ignored)
    ]
    path = _write_run(tmp_path, "org/SynthWin", recs)
    insts, has_rho = B.load_family(path, "org/SynthWin")
    assert has_rho is False

    def xwin(r):                                          # dropped_mass_auc.summarize_model's exact rule
        return 1 if (r["es_mass"] > 0 and r["ES"] <= 0.90 * r["es_mass"]) else 0
    assert [i["w"] for i in insts] == [xwin(r) for r in recs] == [0, 1, 0, 1, 0, 1]
    assert insts[2]["w"] == 0                             # es_mass=0 row
    assert insts[4]["w"] == 0 and insts[5]["w"] == 1      # recompute wins over the recorded flag
    # and the panel's AUC is dropped_mass_auc.auc verbatim on those labels
    assert B._auc_pool(insts) == pytest.approx(
        xm_auc([r["dropped_mass"] for r in recs], [xwin(r) for r in recs]))


# --------------------------------------------------------------------------- (2) bootstrap determinism
def test_doc_bootstrap_byte_reproducible(tmp_path):
    runs = _synth_runs(tmp_path)
    m1, r1, _ = B.build(runs, nboot=80)
    m2, r2, _ = B.build(runs, nboot=80)
    out1, out2 = os.path.join(str(tmp_path), "a.csv"), os.path.join(str(tmp_path), "b.csv")
    ro1, ro2 = os.path.join(str(tmp_path), "ra.csv"), os.path.join(str(tmp_path), "rb.csv")
    B._write_csv(out1, B.MAIN_COLS, m1); B._write_csv(out2, B.MAIN_COLS, m2)
    B._write_csv(ro1, B.RHO_COLS, r1); B._write_csv(ro2, B.RHO_COLS, r2)
    with open(out1, "rb") as a, open(out2, "rb") as b:
        assert a.read() == b.read()                       # identical CIs -> identical bytes
    with open(ro1, "rb") as a, open(ro2, "rb") as b:
        assert a.read() == b.read()


# --------------------------------------------------------------------------- (3) n_docs + ess flag
def test_n_docs_counting_and_ess_flag(tmp_path):
    def _rows(n_docs):
        recs = [_rec(ex, s, 0.05 + 0.1 * h, 0.10, 0.02 if h % 2 == 0 else 0.10)
                for ex in range(n_docs) for s in B.BUDGETS for h in range(4)]
        insts, _ = B.load_family(_write_run(tmp_path, f"org/Docs{n_docs}", recs), f"org/Docs{n_docs}")
        s8 = [r for r in insts if r["s"] == 8]
        return B.main_row(f"Docs{n_docs}", B.S8_SCOPE, s8, nboot=50)
    r3 = _rows(3)
    assert r3["n_docs"] == 3 and r3["ess_limited"] == 1   # 3 < 5 -> flagged
    r6 = _rows(6)
    assert r6["n_docs"] == 6 and r6["ess_limited"] == 0   # 6 >= 5 -> not flagged


# --------------------------------------------------------------------------- (4) rho_es branch
def test_rho_es_present_and_absent(tmp_path):
    # PRESENT: four s=8 rho values {0.2,0.4,0.6,0.8} -> median 0.5, frac(>=0.5)=2/4=0.5
    recs = [_rec(i % 3, 8, 0.1, 0.10, 0.05, rho_es=v) for i, v in enumerate((0.2, 0.4, 0.6, 0.8))]
    insts, has_rho = B.load_family(_write_run(tmp_path, "org/SynthRho", recs), "org/SynthRho")
    assert has_rho is True
    rr = B.rho_rows("SynthRho", insts, has_rho)
    r8 = next(r for r in rr if r["s"] == 8)
    assert r8["rho_es_available"] == 1
    assert r8["med_rho_es"] == pytest.approx(0.5)
    assert r8["frac_rho_es_ge_half"] == pytest.approx(0.5)
    assert r8["n"] == 4
    # ABSENT: no rho_es field -> available 0, value columns None -> empty strings in the CSV
    recs2 = [_rec(i % 3, 8, 0.1, 0.10, 0.05) for i in range(4)]
    insts2, has_rho2 = B.load_family(_write_run(tmp_path, "org/SynthNoRho", recs2), "org/SynthNoRho")
    assert has_rho2 is False
    rr2 = B.rho_rows("SynthNoRho", insts2, has_rho2)
    assert len(rr2) == len(B.BUDGETS)
    assert all(r["rho_es_available"] == 0 and r["med_rho_es"] is None
               and r["frac_rho_es_ge_half"] is None for r in rr2)
    out = os.path.join(str(tmp_path), "rho.csv")
    B._write_csv(out, B.RHO_COLS, rr2)
    with open(out) as f:
        dr = list(csv.DictReader(f))
    assert all(d["med_rho_es"] == "" and d["frac_rho_es_ge_half"] == "" and d["rho_es_available"] == "0"
               for d in dr)


# --------------------------------------------------------------------------- (5) degenerate draw
def test_degenerate_single_class_draw_skipped_and_counted(tmp_path):
    """Two documents, each single-class (doc0 all win, doc1 all lose). The (0,0) and (1,1) resamples
    are single-class -> AUC undefined -> the whole replicate is skipped; only mixed (0,1)/(1,0) draws
    survive. n_boot_valid is strictly between 0 and nboot, and the surviving draws still yield a
    finite AUC interval."""
    recs = ([_rec(0, 8, 0.60 + 0.01 * i, 0.10, 0.01) for i in range(6)]      # doc0: ES 0.01 -> win 1
            + [_rec(1, 8, 0.20 + 0.01 * i, 0.10, 0.10) for i in range(6)])   # doc1: ES 0.10 -> win 0
    insts, _ = B.load_family(_write_run(tmp_path, "org/SynthDeg", recs), "org/SynthDeg")
    s8 = [r for r in insts if r["s"] == 8]
    row = B.main_row("SynthDeg", B.S8_SCOPE, s8, nboot=200)
    assert row["n_docs"] == 2
    assert 0 < row["n_boot_valid"] < 200                  # single-class draws dropped, counted out
    assert math.isfinite(row["auc_m"])                    # point AUC (both docs) is defined = 1.0
    assert row["auc_m"] == pytest.approx(1.0)
    assert math.isfinite(row["auc_lo95"]) and math.isfinite(row["auc_hi95"])   # from the mixed draws
    assert math.isfinite(row["med_kappa"]) and math.isfinite(row["winrate"])


# --------------------------------------------------------------------------- (6) CSV column contracts
def test_csv_column_contracts(tmp_path):
    runs = _synth_runs(tmp_path)
    main_rows, rrows, _ = B.build(runs, nboot=40)
    out_main = os.path.join(str(tmp_path), "document_intervals.csv")
    out_rho = os.path.join(str(tmp_path), "document_intervals_rho.csv")
    B._write_csv(out_main, B.MAIN_COLS, main_rows)
    B._write_csv(out_rho, B.RHO_COLS, rrows)
    with open(out_main) as f:
        mr = list(csv.reader(f))
    assert mr[0] == B.MAIN_COLS and len(B.MAIN_COLS) == 18
    body = mr[1:]
    assert all(len(r) == len(B.MAIN_COLS) for r in body)
    assert len(body) == 2 * len(runs)                     # {s8, pooled} per family
    assert {r[1] for r in body} == {B.S8_SCOPE, B.POOLED_SCOPE}
    # every main cell reloads as a numeric token (family/scope aside)
    dm = [dict(zip(B.MAIN_COLS, r)) for r in body]
    for d in dm:
        assert d["family"] and d["scope"] in (B.S8_SCOPE, B.POOLED_SCOPE)
        for c in ("auc_m", "auc_lo95", "winrate", "med_kappa", "med_kappa_bal", "n_boot_valid"):
            float(d[c])
        assert d["n_docs"] == "4" and d["ess_limited"] == "1"      # 4 docs -> flagged
    with open(out_rho) as f:
        rr = list(csv.reader(f))
    assert rr[0] == B.RHO_COLS and len(B.RHO_COLS) == 6
    rbody = rr[1:]
    assert all(len(r) == len(B.RHO_COLS) for r in rbody)
    assert len(rbody) == len(runs) * len(B.BUDGETS)
    dr = [dict(zip(B.RHO_COLS, r)) for r in rbody]
    assert all(d["rho_es_available"] == "0" and d["med_rho_es"] == ""
               and d["frac_rho_es_ge_half"] == "" for d in dr)     # synthetic runs carry no rho_es


# --------------------------------------------------------------------------- (7) real consistency gate
def test_consistency_gate_vs_dropped_mass_auc():
    """Point auc_m reproduces the dropped-mass tables (§2, Table 1) to <= 1e-3 for ALL FIVE families:
    s8 vs dropped_mass_auc_s8.csv (grid) / dropped_mass_auc_large_s8.csv (7B), pooled vs dropped_mass_auc.csv."""
    s8_targets, pooled_targets = B.load_gate_targets(paths.RESULTS)
    if not s8_targets or not pooled_targets:
        pytest.skip("needs out/dropped_mass_auc*.csv from dropped_mass_auc.py")
    # dropped_mass_auc*.csv reads the four headline families from their 20-document runs (heads20_*), while
    # document_intervals.PROVENANCE names the 3-document runs; resolve those four to their 20-document runs
    # here to compare against dropped_mass_auc like-for-like (the 7B large-model run keeps its own run).
    _twenty = {
        "Qwen/Qwen2.5-1.5B":       "heads20_Qwen_Qwen2.5-1.5B/heads.json",
        "meta-llama/Llama-3.2-1B": "heads20_meta-llama_Llama-3.2-1B/heads.json",
        "Qwen/Qwen3-1.7B":         "heads20_Qwen_Qwen3-1.7B/heads.json",
        "allenai/OLMo-2-0425-1B":  "heads20_allenai_OLMo-2-0425-1B/heads.json",
    }
    present = [(m, _twenty.get(m, rel), large) for (m, rel, large) in B.PROVENANCE
               if os.path.exists(os.path.join(paths.RUNS, _twenty.get(m, rel)))
               or os.path.exists(os.path.join(paths.RUNS, _twenty.get(m, rel)) + ".gz")]
    if not present:
        pytest.skip("needs the runs/heads20_* and runs/heads_Qwen_Qwen2.5-7B captures (measure_heads.py)")
    for model, rel, is_large in present:
        fam = B._short(model)
        insts, _ = B.load_family(os.path.join(paths.RUNS, rel), model)
        got_s8 = B._auc_pool([r for r in insts if r["s"] == 8])
        got_pool = B._auc_pool(insts)
        assert fam in s8_targets and fam in pooled_targets, fam
        assert abs(got_s8 - s8_targets[fam]) <= B.GATE_TOL, (fam, "s8", got_s8, s8_targets[fam])
        assert abs(got_pool - pooled_targets[fam]) <= B.GATE_TOL, (fam, "pooled", got_pool, pooled_targets[fam])
    # every family whose run is present must clear the gate; with every capture present that is all five
    assert len(present) == len(B.PROVENANCE)


# --------------------------------------------------------------------------- (8) provenance guard
def test_provenance_guard():
    assert len(B.PROVENANCE) == 5                          # the five dropped-mass-table families
    rels = [rel for _m, rel, _large in B.PROVENANCE]
    assert all(not any(ch in p for ch in "*?[]") for p in rels)   # explicit, never globbed
    assert all("heads_diverse" not in p for p in rels)               # heads_diverse (colliding model key) excluded
    assert [m for m, _rel, large in B.PROVENANCE if large] == ["Qwen/Qwen2.5-7B"]   # only the large-model run
    assert {m for m, _rel, _large in B.PROVENANCE} == {
        "Qwen/Qwen2.5-1.5B", "meta-llama/Llama-3.2-1B", "Qwen/Qwen3-1.7B",
        "allenai/OLMo-2-0425-1B", "Qwen/Qwen2.5-7B"}
