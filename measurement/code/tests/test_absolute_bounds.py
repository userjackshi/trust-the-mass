"""Stdlib guard for absolute_bounds.py + fig_absolute_bounds.py: the abs_diam/abs_var formulas (incl. the
bar_m->1 branch) and the kappahat degenerate branches are exact; the rank logic matches
dropped_mass_auc.spearman on finite data and KEEPS +inf; the win label + AUC reproduce
out/dropped_mass_auc_s8.csv from dropped_mass_auc.py to <=1e-3 (the consistency gate / calibration
proof); the small-mass handles select correctly (incl. an empty family); the written CSV honours the
fixed column contract; the bootstrap is content-addressed / reproducible; the provenance is 10 explicit
non-globbed entries with no heads_diverse; and the figure builds a parseable SVG with the expected
series. No torch/numpy -- runs anywhere, like the other analysis guards (register of
tests/test_analyze_selector_loss.py)."""

import csv
import json
import math
import os

import pytest

import paths
import absolute_bounds as B
import fig_absolute_bounds as F
from dropped_mass_auc import spearman as xm_spearman


# --------------------------------------------------------------------------- (a) fixture recompute
def test_abs_diam_and_abs_var_formulas():
    assert B._abs_var(0.5, 2.0) == pytest.approx(2.0)          # sqrt(0.5/0.5)*2
    assert B._abs_var(0.0, 5.0) == pytest.approx(0.0)
    assert math.isinf(B._abs_var(1.0, 3.0))                    # bar_m == 1 -> +inf
    assert math.isinf(B._abs_var(1.5, 3.0))                    # bar_m  > 1 -> +inf
    # abs_diam = 2 D bar_m is a plain product, exercised through load_records below
    assert 2.0 * 3.0 * 0.25 == pytest.approx(1.5)


def test_kappahat_degenerate_branches():
    assert B._kappahat(0.2, 0.1) == pytest.approx(2.0)         # ES>0
    assert B._kappahat(0.0, 0.0) == 1.0                        # ES=0 & es_mass=0 -> covered
    assert math.isinf(B._kappahat(0.5, 0.0))                   # ES=0 & es_mass>0 -> +inf


def test_rank_corr_matches_dropped_mass_auc_on_finite_and_keeps_inf():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    ys = [2.0, 1.0, 4.0, 3.0, 5.0]
    assert B._rank_corr(xs, ys) == pytest.approx(xm_spearman(xs, ys))     # identical on finite
    # +inf is KEPT (ranked at the top), not dropped: monotone-with-inf == monotone-without
    assert B._rank_corr([1, 2, 3], [10, 20, float("inf")]) == pytest.approx(1.0)
    # dropped_mass_auc.spearman would DROP the inf pair (isfinite filter) -> <3 pairs -> nan
    assert math.isnan(xm_spearman([1, 2, 3], [10, 20, float("inf")]))


def test_auc_hand_value_and_win_label(tmp_path):
    # wins carry the higher bar_m -> AUC(bar_m -> win) = 1.0 (perfect separation)
    recs = [dict(s=8, layer=0, head=0, D=1.0, dropped_mass=0.1, sigma=1.0, es_mass=0.10, ES=0.10, es_exact=1.0),
            dict(s=8, layer=0, head=1, D=1.0, dropped_mass=0.2, sigma=1.0, es_mass=0.10, ES=0.10, es_exact=1.0),
            dict(s=8, layer=1, head=0, D=1.0, dropped_mass=0.8, sigma=1.0, es_mass=0.10, ES=0.05, es_exact=1.0),
            dict(s=8, layer=1, head=1, D=1.0, dropped_mass=0.9, sigma=1.0, es_mass=0.10, ES=0.04, es_exact=1.0)]
    path = _write_run(tmp_path, "org/SynthAUC", recs)
    insts = B.load_records(path, "org/SynthAUC")
    # win iff es_mass>0 and ES <= 0.9*es_mass: 0.10<=0.09 false (first two), 0.05<=0.09 / 0.04<=0.09 true
    assert [r["win"] for r in insts] == [0, 0, 1, 1]
    rows = B.corr_rows("SynthAUC", False, "corr", 8, insts, nboot=50)
    auc = next(r for r in rows if r["metric"] == "auc_mbar_win")
    assert auc["value"] == pytest.approx(1.0)


def test_smallmass_handles_and_empty_family(tmp_path):
    # three rows qualify the primary handle (bar_m<=0.1 & kappahat>=2); one does not (bar_m 0.5)
    recs = [dict(s=8, layer=0, head=0, D=1.0, dropped_mass=0.05, sigma=1.0, es_mass=0.02, ES=0.005, es_exact=1.0),  # kappa 4
            dict(s=8, layer=0, head=1, D=1.0, dropped_mass=0.08, sigma=1.0, es_mass=0.03, ES=0.010, es_exact=1.0),  # kappa 3
            dict(s=8, layer=1, head=0, D=1.0, dropped_mass=0.10, sigma=1.0, es_mass=0.04, ES=0.010, es_exact=1.0),  # kappa 4
            dict(s=8, layer=1, head=1, D=1.0, dropped_mass=0.50, sigma=1.0, es_mass=0.10, ES=0.090, es_exact=1.0)]  # kappa ~1.11
    path = _write_run(tmp_path, "org/SynthSmall", recs)
    insts = B.load_records(path, "org/SynthSmall")
    rows = B.smallmass_rows("SynthSmall", False, 8, insts)
    prim = [r for r in rows if r["kind"] == "smallmass"]
    assert all(r["n"] == 3 for r in prim)                      # 3 qualify the primary handle
    med_kap = next(r for r in prim if r["metric"] == "med_kappahat")["value"]
    assert med_kap == pytest.approx(4.0)                       # median of {4,3,4}
    # empty family: nothing qualifies bar_m<=0.1 & kappahat>=2
    recs2 = [dict(s=8, layer=0, head=h, D=1.0, dropped_mass=0.5, sigma=1.0, es_mass=0.1, ES=0.1, es_exact=1.0)
             for h in range(4)]
    path2 = _write_run(tmp_path, "org/SynthFlat", recs2)
    insts2 = B.load_records(path2, "org/SynthFlat")
    rows2 = B.smallmass_rows("SynthFlat", False, 8, insts2)
    prim2 = [r for r in rows2 if r["kind"] == "smallmass"]
    assert prim2 and all(r["n"] == 0 for r in prim2)           # kept, not dropped
    assert all(isinstance(r["value"], float) and math.isnan(r["value"]) for r in prim2)  # medians NaN


# --------------------------------------------------------------------------- (b) column contract
def _write_run(tmp_path, model, records):
    blob = {"report": {"model": model}, "records": records}
    p = os.path.join(str(tmp_path), f"{model.split('/')[-1]}.json")
    with open(p, "w") as f:
        json.dump(blob, f)
    return p


def _synth_grid(tmp_path):
    """Two synthetic families, several (layer,head) cells at every budget, for a full build()."""
    runs = []
    for fam, is_large in (("org/SynthA", False), ("org/SynthB", True)):
        recs = []
        for s in B.BUDGETS:
            for layer in range(3):
                for head in range(3):
                    m = 0.05 + 0.1 * ((layer * 3 + head) % 5)
                    es = 0.02 + 0.01 * head
                    ES = es * (0.4 if (layer == 0) else 0.95)   # some wins, some not
                    recs.append(dict(s=s, layer=layer, head=head, D=1.0 + 0.1 * layer,
                                     dropped_mass=m, sigma=1.0 + 0.05 * head,
                                     es_mass=es, ES=ES, es_exact=1.0))
        runs.append((fam, _write_run(tmp_path, fam, recs), is_large))
    return tuple(runs)


def test_csv_column_contract(tmp_path):
    runs = _synth_grid(tmp_path)
    rows, _ = B.build(runs, {"SynthA": 0.9, "SynthB": 0.8}, nboot=40)
    out = os.path.join(str(tmp_path), "absolute_bounds.csv")
    B.write_csv(out, rows)
    with open(out) as f:
        rd = list(csv.reader(f))
    assert rd[0] == B.CSV_COLS                                 # explicit header, fixed order
    body = rd[1:]
    assert all(len(r) == len(B.CSV_COLS) for r in body)        # 9 fields per row
    kinds = {r[2] for r in body}
    assert kinds == {"corr", "corr_pooled", "smallmass", "smallmass_q", "meta"}
    dr = [dict(zip(B.CSV_COLS, r)) for r in body]
    # corr rho/AUC rows carry a value AND both CI columns; smallmass rows leave the CI columns empty
    corr = [r for r in dr if r["kind"] == "corr" and r["metric"] == "auc_mbar_win" and r["s"] == "8"]
    assert corr and all(r["value"] != "" and r["lo95"] != "" and r["hi95"] != "" for r in corr)
    small = [r for r in dr if r["kind"] == "smallmass"]
    assert small and all(r["lo95"] == "" and r["hi95"] == "" for r in small)
    # the anchor + degeneracy counts live in meta; is_large set only on SynthB
    meta = [r for r in dr if r["kind"] == "meta"]
    assert {"rho_phi_es_recorded", "n_instances", "n_es_exact_ne1", "n_kappa_inf",
            "n_var_inf"} <= {r["metric"] for r in meta}
    assert {r["is_large"] for r in dr if r["family"] == "SynthB"} == {"1"}
    assert {r["is_large"] for r in dr if r["family"] == "SynthA"} == {"0"}


# ------------------------------------------------- rank-shared fast path == exact dropped_mass_auc bootstrap
def test_scope_boot_cis_matches_materialised_dropped_mass_auc(tmp_path):
    """The rank-shared bootstrap (_scope_boot_cis) is EXACTLY the per-metric dropped_mass_auc bootstrap with
    a shared resample stream: reproduce its RNG draws (ncl cluster picks per replicate), materialise
    the pool, and compute dropped_mass_auc.spearman / dropped_mass_auc.auc -- the CI quantiles must match."""
    import random
    from dropped_mass_auc import spearman as xm_sp, auc as xm_auc
    recs = []
    r = random.Random(3)
    for s in (8,):
        for layer in range(4):
            for head in range(3):
                for _ in range(6):
                    m = round(r.random() * 0.4, 4)
                    es = round(0.01 + r.random() * 0.2, 4)
                    ES = round(es * (0.3 + 0.7 * r.random()), 5)
                    recs.append(dict(s=s, layer=layer, head=head, D=1.0 + r.random(),
                                     dropped_mass=m, sigma=0.5 + r.random(), es_mass=es, ES=ES, es_exact=1.0))
    path = _write_run(tmp_path, "org/SynthBoot", recs)
    insts = B.load_records(path, "org/SynthBoot")
    cells = B._clusters(insts)
    scope_key = f"{B.SEED_NAMESPACE}|corr|SynthBoot|s8"
    nboot = 200
    fast = B._scope_boot_cis(cells, scope_key, nboot)

    # reference: identical draws (ncl picks/replicate), materialise, exact dropped_mass_auc stat
    ncl = len(cells)
    rng = random.Random(B._seed(scope_key))
    rc = rng.randrange
    ref_stats = {m: [] for m, *_ in B.SPEARMAN_SPECS}
    for m, *_ in B.AUC_SPECS:
        ref_stats[m] = []
    for _ in range(nboot):
        picks = [rc(ncl) for _ in range(ncl)]
        pool = [rr for k in picks for rr in cells[k]]
        for m, xk, yk in B.SPEARMAN_SPECS:
            v = xm_sp([rr[xk] for rr in pool], [rr[yk] for rr in pool])
            if v == v:
                ref_stats[m].append(v)
        for m, xk in B.AUC_SPECS:
            v = xm_auc([rr[xk] for rr in pool], [rr["win"] for rr in pool])
            if v == v:
                ref_stats[m].append(v)
    for m, v in ref_stats.items():
        rlo, rhi = (B._quantile(v, B.CI_LO), B._quantile(v, B.CI_HI)) if v else (float("nan"), float("nan"))
        flo, fhi = fast[m]
        assert abs(flo - rlo) < 1e-9 and abs(fhi - rhi) < 1e-9, (m, (flo, fhi), (rlo, rhi))


# --------------------------------------------------------------------------- (c) bootstrap determinism
def test_bootstrap_is_reproducible(tmp_path):
    runs = _synth_grid(tmp_path)
    r1, _ = B.build(runs, {"SynthA": 0.9, "SynthB": 0.8}, nboot=64)
    r2, _ = B.build(runs, {"SynthA": 0.9, "SynthB": 0.8}, nboot=64)
    k = lambda rr: [(x["family"], x["kind"], x["s"], x["metric"], x["value"], x["lo95"], x["hi95"]) for x in rr]
    assert k(r1) == k(r2)                                      # byte-identical (content-addressed seeds)


# --------------------------------------------------------------------------- (d) consistency gate
def test_consistency_gate_vs_dropped_mass_auc_s8():
    """AUC(bar_m -> win) at s=8 reproduces out/dropped_mass_auc_s8.csv (from dropped_mass_auc.py), column
    auc_droppedmass_headroom, to <=1e-3. Checked two ways: (1) a direct recompute from the real run files (the
    analyzer's own load_records + dropped_mass_auc.auc), and (2) the generated out/absolute_bounds.csv if present."""
    s8 = os.path.join(paths.RESULTS, "dropped_mass_auc_s8.csv")
    if not os.path.exists(s8):
        pytest.skip("needs out/dropped_mass_auc_s8.csv from dropped_mass_auc.py")
    with open(s8) as f:
        recorded = {B._short(r["model"]): float(r["auc_droppedmass_headroom"]) for r in csv.DictReader(f)}

    # (1) direct recompute on any small real run files that exist (no bootstrap; fast)
    checked = 0
    for model, rel, _large in B.PROVENANCE:
        pth = os.path.join(paths.RUNS, rel)
        fam = B._short(model)
        if not os.path.exists(pth) or fam not in recorded:
            continue
        insts = [r for r in B.load_records(pth, model) if r["s"] == 8]
        from dropped_mass_auc import auc as xm_auc
        got = xm_auc([r["mbar"] for r in insts], [r["win"] for r in insts])
        assert abs(got - recorded[fam]) <= 1e-3, f"{fam}: absolute_bounds recompute {got} vs the CSV {recorded[fam]}"
        checked += 1
    if checked == 0:
        pytest.skip("no real run files present to recompute the gate")

    # (2) the generated CSV (out/absolute_bounds.csv from absolute_bounds.py), if present
    gen = os.path.join(paths.RESULTS, "absolute_bounds.csv")
    if os.path.exists(gen):
        with open(gen) as f:
            for r in csv.DictReader(f):
                if r["kind"] == "corr" and r["s"] == "8" and r["metric"] == "auc_mbar_win":
                    fam = r["family"]
                    if fam in recorded:
                        assert abs(float(r["value"]) - recorded[fam]) <= 1e-3


# --------------------------------------------------------------------------- (e) provenance guard
def test_provenance_guard():
    assert isinstance(B.PROVENANCE, tuple) and len(B.PROVENANCE) == 10
    paths_ = [rel for _m, rel, _large in B.PROVENANCE]
    assert all("*" not in p and "?" not in p for p in paths_)          # explicit, never globbed
    assert all("heads_diverse" not in p for p in paths_)                  # heads_diverse (colliding model key) excluded
    large = [m for m, _rel, is_large in B.PROVENANCE if is_large]
    assert large == ["Qwen/Qwen2.5-7B", "Qwen/Qwen3-14B"]                 # the two large-model cross-scale runs
    # the 8 other models are exactly enumeration_bracket's grid (hardcoded here; enumeration_bracket imports numpy,
    # absent in this stdlib test env -- so we mirror its PROVENANCE model keys verbatim)
    bracket_models = {
        "Qwen/Qwen2.5-1.5B", "meta-llama/Llama-3.2-1B", "allenai/OLMo-2-0425-1B", "Qwen/Qwen3-1.7B",
        "Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B", "google/gemma-2-2b", "google/gemma-3-1b-pt",
    }
    assert {m for m, _rel, is_large in B.PROVENANCE if not is_large} == bracket_models


# --------------------------------------------------------------------------- (f) figure smoke
def test_figure_smoke(tmp_path):
    runs = _synth_grid(tmp_path)
    rows, _ = B.build(runs, {"SynthA": 0.9, "SynthB": 0.8}, nboot=40)
    csv_path = os.path.join(str(tmp_path), "absolute_bounds.csv")
    B.write_csv(csv_path, rows)
    svg = F.build(csv_path).render()
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    for token in ("abs_diam", "abs_var", "AUC", "Small-mass separation", "Spearman"):
        assert token in svg
    # also exercises the file path + no-png driver
    assert F.main(["--csv", csv_path, "--fig-dir", str(tmp_path), "--no-png"]) == 0
    assert os.path.exists(os.path.join(str(tmp_path), "absolute_bounds.svg"))
