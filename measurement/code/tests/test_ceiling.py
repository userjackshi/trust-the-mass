"""Stdlib guard for ceiling.py (the oracle-ceiling panel) + its figure. No torch/numpy -- runs
anywhere, like the other analysis guards (mirrors tests/test_analyze_selector_loss.py).

Covers: every per-instance branch (es_mass=0; ES=0 & es_mass>0 -> kappahat=+inf, closure_oracle=1;
es_bal=es_mass -> recovery 0; es_bal=ES -> recovery 1); a hand-computed median + win-subset row; the
frozen CSV column contract; cluster-bootstrap determinism (identical CI strings); the provenance
guard (no globs, exactly 10 entries, none heads_diverse); and a figure smoke render.
"""

import csv
import json
import os
import xml.etree.ElementTree as ET

from ceiling import (
    CSV_COLS, PROVENANCE, SEED_NAMESPACE, _fmt, bootstrap_cis, build, ceiling_row, _clusterize,
    instance_from_record, _write_csv,
)


# --------------------------------------------------------------------------- per-instance branches

def _rec(s, es_mass, ES, es_bal, win=0, layer=0, head=0):
    return {"s": s, "es_mass": es_mass, "ES": ES, "es_bal": es_bal,
            "nonmass_wins": win, "layer": layer, "head": head}


def test_branch_zero_mass():
    """es_mass=0 (=> ES=0): zero_mass, no gap, closure_oracle=closure_bal=0, recovery excluded,
    kappahat=1 (both-zero) so NOT counted toward n_kappa_inf."""
    i = instance_from_record(_rec(8, 0.0, 0.0, 0.0))
    assert i["zero_mass"] is True and i["no_gap"] is True and i["kappa_inf"] is False
    assert i["closure_oracle"] == 0.0 and i["closure_bal"] == 0.0
    assert i["recovery_closable"] is None


def test_branch_es_pool_zero_masspos():
    """ES=0 & es_mass>0: kappahat=+inf (n_kappa_inf), closure_oracle=1 (whole gap closable by the
    zero-residual pool subset); es_bal=1 of es_mass=2 -> closure_bal=0.5, recovery=(2-1)/2=0.5."""
    i = instance_from_record(_rec(8, 2.0, 0.0, 1.0))
    assert i["kappa_inf"] is True and i["zero_mass"] is False and i["no_gap"] is False
    assert i["closure_oracle"] == 1.0 and i["closure_bal"] == 0.5
    assert abs(i["recovery_closable"] - 0.5) < 1e-12


def test_branch_recovery_zero_es_bal_equals_es_mass():
    """es_bal=es_mass (balancing no better than top-mass): closure_bal=0, recovery_closable=0."""
    i = instance_from_record(_rec(8, 2.0, 1.0, 2.0))
    assert abs(i["closure_oracle"] - 0.5) < 1e-12 and i["closure_bal"] == 0.0
    assert i["recovery_closable"] == 0.0


def test_branch_recovery_one_es_bal_equals_es():
    """es_bal=ES (balancing attains the pool optimum): recovery_closable=1, closure_bal=closure_oracle."""
    i = instance_from_record(_rec(8, 2.0, 1.0, 1.0))
    assert abs(i["closure_oracle"] - 0.5) < 1e-12 and abs(i["closure_bal"] - 0.5) < 1e-12
    assert abs(i["recovery_closable"] - 1.0) < 1e-12


# --------------------------------------------------------------------------- hand-computed row

def _inst(layer, head, win, co, cb, rc):
    return {"layer": layer, "head": head, "win": win, "closure_oracle": co, "closure_bal": cb,
            "recovery_closable": rc, "zero_mass": False, "no_gap": (rc is None),
            "kappa_inf": False, "model": "M"}


def test_row_medians_and_win_subset():
    """Five instances, two wins. med over ALL = middle of the sorted list; win-subset median over
    the two win rows; win_rate = 2/5; counts all zero."""
    insts = [
        _inst(0, 0, 0, 0.10, 0.09, 1.0),
        _inst(0, 0, 1, 0.20, 0.18, 0.9),
        _inst(1, 0, 0, 0.30, 0.28, 0.8),
        _inst(1, 0, 1, 0.40, 0.35, 1.0),
        _inst(2, 0, 0, 0.50, 0.45, 0.7),
    ]
    r = ceiling_row("Fam", False, 8, insts, pooled=False, nboot=200)
    assert r["n"] == 5 and r["n_zero_mass"] == 0 and r["n_no_gap"] == 0 and r["n_kappa_inf"] == 0
    assert abs(r["win_rate"] - 0.4) < 1e-12
    assert abs(r["med_closure_oracle"] - 0.30) < 1e-12       # median of [.1,.2,.3,.4,.5]
    assert abs(r["med_closure_bal"] - 0.28) < 1e-12          # median of [.09,.18,.28,.35,.45]
    assert abs(r["med_recovery_closable"] - 0.90) < 1e-12    # median of sorted [.7,.8,.9,1,1]
    assert abs(r["med_closure_oracle_win"] - 0.30) < 1e-12   # median of [.20,.40]
    assert abs(r["med_closure_bal_win"] - 0.265) < 1e-12     # median of [.18,.35]
    assert r["is_large"] == 0 and r["family"] == "Fam" and r["s"] == 8


def test_no_gap_excluded_from_recovery_but_counted():
    """A no-gap instance (recovery None) is counted in n_no_gap and dropped from the recovery median."""
    insts = [_inst(0, 0, 0, 0.2, 0.2, None), _inst(0, 0, 0, 0.4, 0.3, 0.5),
             _inst(1, 0, 0, 0.6, 0.5, 0.7)]
    r = ceiling_row("Fam", False, 4, insts, pooled=False, nboot=100)
    assert r["n"] == 3 and r["n_no_gap"] == 1
    assert abs(r["med_recovery_closable"] - 0.6) < 1e-12     # median of [.5,.7]


# --------------------------------------------------------------------------- CSV column contract

def _write_run(path, model, records):
    with open(path, "w") as f:
        json.dump({"report": {"model": model}, "records": records}, f)


def _two_family_runs(tmp_path):
    p1 = str(tmp_path / "a.json")
    p2 = str(tmp_path / "b.json")
    recs1, recs2 = [], []
    for s in (4, 8, 16, 32):
        for k in range(8):
            recs1.append(_rec(s, 2.0, 1.0 + 0.01 * k, 1.0 + 0.01 * k, win=(k % 3 == 0),
                              layer=k % 2, head=k % 4))
            recs2.append(_rec(s, 3.0, 1.5, 1.6, win=(k % 2 == 0), layer=k % 3, head=k % 2))
    _write_run(p1, "org/AA", recs1)
    _write_run(p2, "org/BB", recs2)
    return p1, p2


def test_csv_header_contract(tmp_path):
    p1, p2 = _two_family_runs(tmp_path)
    runs = (("org/AA", p1, False), ("org/BB", p2, True))    # BB flagged as a large-model run -> excluded from POOLED
    rows, meta = build(runs, nboot=100)
    out = str(tmp_path / "ceiling.csv")
    _write_csv(out, CSV_COLS, rows)
    with open(out) as f:
        header = f.readline().rstrip("\n")
    assert header == ",".join(CSV_COLS)
    assert len(CSV_COLS) == 25
    # AA is of-record (is_large=0) -> pooled = AA only; BB (is_large=1) is a per-family row, POOLED excludes it
    fams = {r["family"] for r in rows}
    assert "POOLED" in fams and "AA" in fams and "BB" in fams
    pooled = [r for r in rows if r["family"] == "POOLED" and r["s"] == 8][0]
    aa = [r for r in rows if r["family"] == "AA" and r["s"] == 8][0]
    assert pooled["n"] == aa["n"]                           # pooled excludes the large-model run BB
    bb = [r for r in rows if r["family"] == "BB"][0]
    assert bb["is_large"] == 1


def test_csv_rows_reload_as_floats(tmp_path):
    """Every written cell is either a float token, an int, or a family string -- reloads cleanly."""
    p1, p2 = _two_family_runs(tmp_path)
    rows, _ = build((("org/AA", p1, False), ("org/BB", p2, True)), nboot=100)
    out = str(tmp_path / "ceiling.csv")
    _write_csv(out, CSV_COLS, rows)
    with open(out) as f:
        rd = list(csv.DictReader(f))
    assert len(rd) == len(rows)
    for r in rd:
        assert r["family"] and r["is_large"] in ("0", "1")
        for c in ("win_rate", "med_closure_oracle", "med_recovery_closable"):
            float(r[c])                                     # raises if not a numeric token


# --------------------------------------------------------------------------- bootstrap determinism

def test_bootstrap_ci_deterministic():
    insts = [_inst(l, h, (l + h) % 2, 0.1 + 0.03 * (l + h), 0.09 + 0.03 * (l + h),
                   0.8 + 0.02 * ((l * h) % 5))
             for l in range(6) for h in range(5) for _ in range(4)]
    clusters = _clusterize(insts, pooled=False)
    a = bootstrap_cis(clusters, f"{SEED_NAMESPACE}|Fam|8", 500)
    b = bootstrap_cis(clusters, f"{SEED_NAMESPACE}|Fam|8", 500)
    assert a == b                                           # identical CI tuples, same seed
    # a different scope_key gives a different (but still deterministic) stream
    c = bootstrap_cis(clusters, f"{SEED_NAMESPACE}|Fam|16", 500)
    assert c == bootstrap_cis(clusters, f"{SEED_NAMESPACE}|Fam|16", 500)


def test_row_ci_strings_identical_across_calls():
    insts = [_inst(l, h, (l * h) % 2, 0.12 + 0.02 * l, 0.11 + 0.02 * l, 0.7 + 0.05 * h)
             for l in range(5) for h in range(4) for _ in range(3)]
    r1 = ceiling_row("Fam", False, 8, insts, pooled=False, nboot=400)
    r2 = ceiling_row("Fam", False, 8, insts, pooled=False, nboot=400)
    ci_cols = [c for c in CSV_COLS if c.endswith(("lo95", "hi95"))]
    assert [_fmt(r1[c]) for c in ci_cols] == [_fmt(r2[c]) for c in ci_cols]


# --------------------------------------------------------------------------- provenance guard

def test_provenance_guard():
    assert len(PROVENANCE) == 10                            # 8 of-record families + the two large-model runs
    is_large = [p[2] for p in PROVENANCE]
    assert sum(1 for x in is_large if x) == 2 and is_large[-1] is True   # two large-model runs (7B, 14B), last flagged
    for model, path, _ in PROVENANCE:
        assert not any(ch in path for ch in "*?[]"), path  # no glob metacharacters
        assert "heads_diverse" not in path and "heads_diverse" not in model
    # the eight of-record entries are the dropped_mass_auc grid (verbatim), none of them heads_diverse
    # (a run whose model key would collide: it reports Qwen/Qwen2.5-1.5B)
    assert PROVENANCE[0][0] == "Qwen/Qwen2.5-1.5B"
    assert PROVENANCE[-2][0] == "Qwen/Qwen2.5-7B"           # the 16k large-model run
    assert PROVENANCE[-1][0] == "Qwen/Qwen3-14B"            # the 14B/20-doc large-model run


# --------------------------------------------------------------------------- figure smoke

def _synthetic_csv(path):
    """A minimal ceiling.csv exercising POOLED, a normal family, and a large-model run at every budget."""
    def row(fam, is_large, s, co, cb, rec, win):
        d = {c: "" for c in CSV_COLS}
        d.update(family=fam, is_large=is_large, s=s, n=1000, n_zero_mass=0, n_no_gap=0, n_kappa_inf=0,
                 win_rate=win, win_rate_lo95=win - 0.02, win_rate_hi95=win + 0.02,
                 med_closure_oracle=co, closure_oracle_lo95=co - 0.005, closure_oracle_hi95=co + 0.005,
                 med_closure_bal=cb, closure_bal_lo95=cb - 0.005, closure_bal_hi95=cb + 0.005,
                 med_recovery_closable=rec, recovery_closable_lo95=rec - 0.01,
                 recovery_closable_hi95=min(1.0, rec + 0.01),
                 med_closure_oracle_win=co * 2, closure_oracle_win_lo95=co * 2 - 0.01,
                 closure_oracle_win_hi95=co * 2 + 0.01,
                 med_closure_bal_win=cb * 2, closure_bal_win_lo95=cb * 2 - 0.01,
                 closure_bal_win_hi95=cb * 2 + 0.01)
        return d
    rows = []
    for s, co in zip((4, 8, 16, 32), (0.026, 0.041, 0.045, 0.042)):
        rows.append(row("POOLED", 0, s, co, co - 0.003, 1.0, 0.35))
        rows.append(row("Qwen2.5-1.5B", 0, s, co * 0.8, co * 0.8 - 0.002, 1.0, 0.26))
        rows.append(row("Qwen2.5-7B", 1, s, co * 1.2, co * 1.2 - 0.004, 1.0, 0.40))
    with open(path, "w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)


def test_figure_renders(tmp_path):
    import fig_ceiling
    csv_path = str(tmp_path / "ceiling.csv")
    _synthetic_csv(csv_path)
    rc = fig_ceiling.main(["--csv", csv_path, "--fig-dir", str(tmp_path), "--no-png"])
    assert rc == 0
    svg_path = str(tmp_path / "ceiling_grid.svg")
    assert os.path.exists(svg_path)
    with open(svg_path) as f:
        raw = f.read()
    ET.fromstring(raw)                                      # well-formed XML (parses without error)
    for needle in ("Balancing recovers the closable share", "POOLED (8 families)", "Qwen2.5-7B",
                   "16k ctx", "remainder to dense", "cap  ĉ", "balancing level",
                   "candidate-set optimum"):
        assert needle in raw, needle
