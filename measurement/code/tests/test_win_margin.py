"""Stdlib guard for win_margin.py (the AUC threshold-sensitivity analyzer).
No torch/numpy -- runs anywhere, like the other analysis guards (register of
tests/test_ceiling.py / test_absolute_bounds.py).

Covers: winrate monotone-nonincreasing as the win margin tightens (the label is nested); exact
Kendall tau-b on hand orderings incl. a documented tie case, and the stability-row ordering /
degenerate-column handling; the MISOCP join + win_cert relabel on a synthetic manifest/records pair
(incl. a partial join and the family/model fallback); content-addressed bootstrap determinism
(byte-identical reruns); the frozen column contracts of BOTH CSVs (single-class cells -> empty AUC +
degenerate=1); and the real consistency gate vs dropped_mass_auc.py's dropped_mass_auc_s8.csv (skipped if absent).
"""

import csv
import json
import math
import os

import pytest

import paths
import win_margin as B
from dropped_mass_auc import auc as xm_auc


# --------------------------------------------------------------------------- fixtures
def _rec(s, layer, head, es_mass, ES, dm, example=0, row=0):
    return dict(s=s, example=example, layer=layer, head=head, row=row,
                dropped_mass=dm, es_mass=es_mass, ES=ES)


def _write_run(tmp_path, model, records):
    blob = {"report": {"model": model}, "records": records}
    p = os.path.join(str(tmp_path), model.split("/")[-1] + ".json")
    with open(p, "w") as f:
        json.dump(blob, f)
    return p


# --------------------------------------------------------------------------- (1) winrate monotonicity
def test_winrate_monotone_nonincreasing_as_margin_tightens(tmp_path):
    """The win set {ES <= win_tol*es_mass} is NESTED in win_tol, so winrate is monotone nonincreasing
    as win_tol falls 1.00 -> 0.70 (the margin kappa_thresh = 1/win_tol rises). Fixture with a spread of
    ES/es_mass ratios so the rate genuinely moves across the grid."""
    recs = []
    ratios = [0.55, 0.62, 0.71, 0.78, 0.83, 0.88, 0.93, 0.98]      # ES = ratio * es_mass (es_mass=1)
    for i, ratio in enumerate(ratios):
        recs.append(_rec(8, layer=i % 3, head=i % 2, es_mass=1.0, ES=ratio, dm=0.1 * i))
    path = _write_run(tmp_path, "org/SynthMono", recs)
    insts = B.load_records(path, "org/SynthMono")
    rates = []
    for win_tol in B.WIN_TOLS:                                     # already descending 1.00 -> 0.70
        row = B.margin_row("SynthMono", False, 8, win_tol, "records", insts, B._win_label, nboot=25)
        rates.append(row["winrate"])
    assert rates == sorted(rates, reverse=True)                    # nonincreasing
    assert rates[0] == pytest.approx(1.0)                          # win_tol=1.00: ES<=es_mass always
    assert rates[-1] < rates[0]                                    # actually moves (not flat)


# --------------------------------------------------------------------------- (2) Kendall tau + ordering
def test_kendall_tau_hand_orderings_and_ties():
    """tau-b on hand-aligned score vectors (higher = better). Documented conventions:
    identical -> +1; fully reversed -> -1; one adjacent swap in n=4 -> (5-1)/6 = 0.667; a pair tied on
    one axis is excluded from the numerator and corrected in the denominator (tau-b)."""
    assert B.kendall_tau([4, 3, 2, 1], [4, 3, 2, 1]) == pytest.approx(1.0)
    assert B.kendall_tau([4, 3, 2, 1], [1, 2, 3, 4]) == pytest.approx(-1.0)
    # top-two adjacent swap: x ranks item0>item1>item2>item3, y swaps the top two
    assert B.kendall_tau([0.9, 0.8, 0.7, 0.6], [0.8, 0.9, 0.7, 0.6]) == pytest.approx(4.0 / 6.0)
    # tie case: items 0,1 tied in x, strict in y -> tau_b = 2/sqrt((3-1)(3-0)) = 2/sqrt(6)
    assert B.kendall_tau([1.0, 1.0, 2.0], [1.0, 2.0, 3.0]) == pytest.approx(2.0 / math.sqrt(6.0))
    assert math.isnan(B.kendall_tau([1.0], [1.0]))                 # <2 items -> nan


def test_stability_rows_ordering_and_degenerate_column():
    """stability_rows ranks the four HEADLINE families by records AUC (descending), joins with '>',
    and takes Kendall-tau vs the win_tol=0.90 column over families non-degenerate in BOTH; a saturated
    (mostly-None) column with <2 rankable families reports tau=None (empty)."""
    fams = [B._short(m) for m in B.HEADLINE]                       # Qwen2.5-1.5B, Llama-3.2-1B, Qwen3-1.7B, OLMo-2-0425-1B
    idx = {}
    # win_tol=0.90 reference ordering: Qwen3 > Qwen2.5 > Llama > OLMo
    ref = {fams[2]: 0.90, fams[0]: 0.85, fams[1]: 0.80, fams[3]: 0.75}
    for f, a in ref.items():
        idx[(f, 8, 0.90)] = a
    # win_tol=0.85 identical ordering -> tau = +1
    for f, a in {fams[2]: 0.92, fams[0]: 0.88, fams[1]: 0.82, fams[3]: 0.70}.items():
        idx[(f, 8, 0.85)] = a
    # win_tol=0.80 one adjacent swap (Llama <-> Qwen2.5) -> tau = 0.667
    for f, a in {fams[2]: 0.95, fams[1]: 0.90, fams[0]: 0.85, fams[3]: 0.60}.items():
        idx[(f, 8, 0.80)] = a
    # win_tol=1.00 saturated: only Qwen2.5 rankable (rest degenerate/None) -> tau empty
    idx[(fams[0], 8, 1.00)] = 0.99

    rows = {r["win_tol"]: r for r in B.stability_rows(idx) if r["s"] == 8}
    assert rows[0.90]["ordering"] == ">".join([fams[2], fams[0], fams[1], fams[3]])
    assert rows[0.90]["kendall_tau_vs_090"] == pytest.approx(1.0)   # self-comparison
    assert rows[0.85]["kendall_tau_vs_090"] == pytest.approx(1.0)
    assert rows[0.80]["ordering"] == ">".join([fams[2], fams[1], fams[0], fams[3]])
    assert rows[0.80]["kendall_tau_vs_090"] == pytest.approx(4.0 / 6.0)
    assert rows[1.00]["ordering"] == fams[0]                        # only the one rankable family
    assert rows[1.00]["kendall_tau_vs_090"] is None                # <2 rankable -> empty


# --------------------------------------------------------------------------- (3) MISOCP join + relabel
def test_misocp_join_and_relabel(tmp_path):
    """--misocp joins on (family, example, layer, head, row, s), relabels win_cert = es_mass>0 and
    es_misocp_hi <= win_tol*es_mass, and appends source='misocp' rows on the JOINED subsample only
    (unmatched records excluded). Fixture: A,B,C matched (D omitted)."""
    recs = [
        _rec(8, layer=0, head=0, es_mass=1.0, ES=0.50, dm=0.9, row=0),   # A: cert-win (hi 0.40)
        _rec(8, layer=0, head=1, es_mass=1.0, ES=0.50, dm=0.7, row=0),   # B: cert-loss (hi 0.95)
        _rec(8, layer=1, head=0, es_mass=1.0, ES=0.95, dm=0.3, row=0),   # C: cert-win (hi 0.40)
        _rec(8, layer=1, head=1, es_mass=1.0, ES=0.95, dm=0.1, row=0),   # D: no MISOCP row -> excluded
    ]
    path = _write_run(tmp_path, "org/SynthMIS", recs)
    # MISOCP CSV: A,B,C only; leave one family cell blank to exercise the short(model) fallback
    mis = os.path.join(str(tmp_path), "solver_misocp.csv")
    with open(mis, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "family", "example", "layer", "head", "row", "s", "es_misocp_hi"])
        w.writerow(["org/SynthMIS", "SynthMIS", 0, 0, 0, 0, 8, 0.40])     # A
        w.writerow(["org/SynthMIS", "",         0, 0, 1, 0, 8, 0.95])     # B (family blank -> fallback)
        w.writerow(["org/SynthMIS", "SynthMIS", 0, 1, 0, 0, 8, 0.40])     # C
    mmap = B.load_misocp(mis)
    assert mmap[("SynthMIS", 0, 0, 0, 0, 8)] == pytest.approx(0.40)
    assert mmap[("SynthMIS", 0, 0, 1, 0, 8)] == pytest.approx(0.95)       # fallback keyed by short model
    assert len(mmap) == 3

    margin, _stab, meta = B.build([("org/SynthMIS", path, False)], nboot=25, misocp_map=mmap)
    mis_rows = [r for r in margin if r["source"] == "misocp"]
    assert mis_rows and all(r["family"] == "SynthMIS" for r in mis_rows)
    r090 = next(r for r in mis_rows if r["s"] == 8 and r["win_tol"] == 0.90)
    assert r090["n"] == 3 and r090["degenerate"] == 0                     # D excluded; 2-class
    assert r090["n_win"] == 2                                             # A,C cert-win; B cert-loss
    assert r090["auc"] is not None
    # relabel really differs from the records label at 0.90 (records: A,B win by ES; misocp: A,C by hi)
    rec090 = next(r for r in margin if r["source"] == "records" and r["s"] == 8 and r["win_tol"] == 0.90)
    assert rec090["n"] == 4 and rec090["n_win"] == 2                      # A,B (ES=0.5 <= 0.9)
    assert meta["misocp_cov"][("SynthMIS", 8)] == (3, 4)                  # coverage matched/total


# --------------------------------------------------------------------------- (4) bootstrap determinism
def _synth_headline_grid(tmp_path):
    """Four runs keyed by the real HEADLINE model names, each with 6 (layer,head) cells per budget: a
    win instance (ES=0.4) and a loss instance (ES=0.97) per cell, so win_tol in [0.70,0.95] is 2-class
    (non-degenerate) while win_tol=1.00 saturates (all-win -> degenerate). To give the four families
    DISTINCT AUCs (so the ordering is well-defined, no tie collapse), the first `fi` winners per budget
    are mis-ranked below the losers -> AUC = (6-fi)/6 = {1.00, 0.833, 0.667, 0.500} across families."""
    runs = []
    for fi, model in enumerate(B.HEADLINE):
        recs = []
        for s in B.BUDGETS:
            wcount = 0
            for layer in range(3):
                for head in range(2):
                    win_dm = 0.1 if wcount < fi else 0.8         # first `fi` winners mis-ranked low
                    wcount += 1
                    recs.append(_rec(s, layer, head, es_mass=1.0, ES=0.40, dm=win_dm, row=0))
                    recs.append(_rec(s, layer, head, es_mass=1.0, ES=0.97, dm=0.2, row=1))
        runs.append((model, _write_run(tmp_path, model, recs), False))
    return runs


def test_bootstrap_is_reproducible(tmp_path):
    runs = _synth_headline_grid(tmp_path)
    m1, s1, _ = B.build(runs, nboot=64)
    m2, s2, _ = B.build(runs, nboot=64)
    km = lambda rows: [tuple(B._fmt(r.get(c)) for c in B.MARGIN_COLS) for r in rows]
    ks = lambda rows: [tuple(B._fmt(r.get(c)) for c in B.STAB_COLS) for r in rows]
    assert km(m1) == km(m2)                                       # byte-identical (content-addressed seeds)
    assert ks(s1) == ks(s2)


# --------------------------------------------------------------------------- (5) CSV column contracts
def test_margin_csv_column_contract(tmp_path):
    runs = _synth_headline_grid(tmp_path)
    margin, stability, _ = B.build(runs, nboot=40)
    out = os.path.join(str(tmp_path), "win_margin.csv")
    B.write_csv(out, B.MARGIN_COLS, margin)
    with open(out) as f:
        rd = list(csv.reader(f))
    assert rd[0] == B.MARGIN_COLS
    body = rd[1:]
    assert all(len(r) == len(B.MARGIN_COLS) for r in body)
    dr = [dict(zip(B.MARGIN_COLS, r)) for r in body]
    assert {r["source"] for r in dr} == {"records"}               # no --misocp -> records only
    assert {r["win_tol"] for r in dr} == {B._fmt(t) for t in B.WIN_TOLS}
    # non-degenerate rows carry auc + both CI columns; degenerate rows leave all three empty
    nd = [r for r in dr if r["degenerate"] == "0"]
    dg = [r for r in dr if r["degenerate"] == "1"]
    assert nd and all(r["auc"] != "" for r in nd)
    assert dg and all(r["auc"] == "" and r["auc_lo95"] == "" and r["auc_hi95"] == "" for r in dg)
    # win_tol=1.00 is the saturated (all-win) column -> degenerate for every family
    assert all(r["degenerate"] == "1" for r in dr if r["win_tol"] == B._fmt(1.0))
    # kappa_thresh = 1/win_tol on every row (stored at %.6g, ~6 sig figs)
    for r in dr:
        assert float(r["kappa_thresh"]) == pytest.approx(1.0 / float(r["win_tol"]), rel=1e-4)


def test_stability_csv_column_contract(tmp_path):
    runs = _synth_headline_grid(tmp_path)
    _margin, stability, _ = B.build(runs, nboot=40)
    out = os.path.join(str(tmp_path), "win_margin_stability.csv")
    B.write_csv(out, B.STAB_COLS, stability)
    with open(out) as f:
        rd = list(csv.reader(f))
    assert rd[0] == B.STAB_COLS
    body = [dict(zip(B.STAB_COLS, r)) for r in rd[1:]]
    assert all(len(r) == len(B.STAB_COLS) for r in rd[1:])
    assert len(body) == len(B.BUDGETS) * len(B.WIN_TOLS)          # full (s, win_tol) grid
    head_short = {B._short(m) for m in B.HEADLINE}
    for r in body:
        if r["ordering"]:
            assert set(r["ordering"].split(">")) <= head_short    # short names joined by '>'
    # the win_tol=0.90 self-row exists for every budget with tau=1 (distinct AUCs -> no tie collapse)
    ref = [r for r in body if r["win_tol"] == B._fmt(B.REF_TOL)]
    assert len(ref) == len(B.BUDGETS)
    assert all(float(r["kendall_tau_vs_090"]) == pytest.approx(1.0) for r in ref)


# --------------------------------------------------------------------------- (6) real consistency gate
def test_consistency_gate_vs_dropped_mass_auc_s8():
    """records-source AUC(dropped_mass -> win) at (s=8, win_tol=0.90) reproduces the
    dropped_mass_auc_s8.csv auc_droppedmass_headroom to <= 1e-3 for every of-record family present. Direct
    recompute from the real run files (no bootstrap); also checks the generated win_margin.csv if present."""
    s8 = os.path.join(paths.RESULTS, "dropped_mass_auc_s8.csv")
    if not os.path.exists(s8):
        pytest.skip("needs out/dropped_mass_auc_s8.csv from dropped_mass_auc.py")
    with open(s8) as f:
        recorded = {B._short(r["model"]): float(r["auc_droppedmass_headroom"]) for r in csv.DictReader(f)}

    # dropped_mass_auc_s8.csv reads the four headline families from their 20-document runs (heads20_*), while
    # win_margin.PROVENANCE names the 3-document runs, so resolve those four to their 20-document runs here to
    # compare against dropped_mass_auc like-for-like.
    _twenty = {
        "Qwen/Qwen2.5-1.5B":       "heads20_Qwen_Qwen2.5-1.5B/heads.json",
        "meta-llama/Llama-3.2-1B": "heads20_meta-llama_Llama-3.2-1B/heads.json",
        "Qwen/Qwen3-1.7B":         "heads20_Qwen_Qwen3-1.7B/heads.json",
        "allenai/OLMo-2-0425-1B":  "heads20_allenai_OLMo-2-0425-1B/heads.json",
    }
    checked = 0
    for model, rel, _large in B.PROVENANCE:
        rel = _twenty.get(model, rel)
        pth = os.path.join(paths.RUNS, rel)
        fam = B._short(model)
        if not (os.path.exists(pth) or os.path.exists(pth + ".gz")) or fam not in recorded:
            continue
        insts = [r for r in B.load_records(pth, model) if r["s"] == 8]
        labels = [B._win_label(r, 0.90) for r in insts]
        got = xm_auc([r["dropped_mass"] for r in insts], labels)
        assert abs(got - recorded[fam]) <= 1e-3, f"{fam}: win_margin recompute {got} vs reference {recorded[fam]}"
        checked += 1
    if checked == 0:
        pytest.skip("needs the heads.json runs under runs/ (measure_heads.py) to recompute the gate")

    gen = os.path.join(paths.RESULTS, "win_margin.csv")
    if os.path.exists(gen):
        with open(gen) as f:
            for r in csv.DictReader(f):
                if (r["source"] == "records" and r["s"] == "8" and float(r["win_tol"]) == 0.90
                        and r["auc"] != "" and r["family"] in recorded):
                    assert abs(float(r["auc"]) - recorded[r["family"]]) <= 1e-3


# --------------------------------------------------------------------------- (7) provenance guard
def test_provenance_guard():
    assert isinstance(B.PROVENANCE, tuple) and len(B.PROVENANCE) == 9
    rels = [rel for _m, rel, _large in B.PROVENANCE]
    assert all("*" not in p and "?" not in p for p in rels)       # explicit, never globbed
    assert all("heads_diverse" not in p for p in rels)               # heads_diverse (colliding model key) excluded
    large = [m for m, _rel, is_large in B.PROVENANCE if is_large]
    assert large == ["Qwen/Qwen2.5-7B"]                              # exactly the large-model run flagged
    assert set(B.HEADLINE) <= {m for m, _rel, _large in B.PROVENANCE}  # headline families are all present
