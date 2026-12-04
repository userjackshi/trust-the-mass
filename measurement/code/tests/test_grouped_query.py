"""Stdlib guard for grouped_query.py (the GQA shared-subset analyzer). No torch/numpy -- runs anywhere,
like the other analysis guards (register of tests/test_ceiling.py / test_absolute_bounds.py).

The suite needs no real runs (the ``heads20_*`` / ``heads20_Qwen_Qwen3-14B`` captures of measure_heads.py
--group-eval): it validates the analyzer on synthetic fixtures written
to tmp dirs against the documented group_records schema. Covers: the (example,layer,head,row,s) join
+ orphan fail-loud; the MHA (group_size 1) identity gate (pass + perturbed-fail); the
share_over_mass / share_over_ES arithmetic on hand-computed rows; the -1.0 sentinel exclusion+count;
frac_degraded / frac_improved on a mixed fixture; content-addressed bootstrap determinism;
the frozen CSV column contract; gzip fixture loading through jsonio via the plain path; the missing-
group_records error; and the provenance guard.
"""

import csv
import gzip
import json
import math
import os

import pytest

from grouped_query import (
    CSV_COLS, PROVENANCE, build, join_members, load_family, write_csv, parse_runs, _fmt, _short,
)


# --------------------------------------------------------------------------- fixture helpers
def _pair(example, layer, kv_group, group_size, head, row, s, es_mass, ES, es_shared, gmr):
    """One instance as a (per-row record, per-group-member group_record) pair with consistent keys.
    es_shared_over_mass follows the schema: es_shared/es_mass, or the -1.0 sentinel when es_mass<=0."""
    rec = {"example": example, "layer": layer, "head": head, "row": row, "s": s,
           "es_mass": es_mass, "ES": ES}
    som = (es_shared / es_mass) if es_mass > 0.0 else -1.0
    grec = {"example": example, "layer": layer, "kv_group": kv_group, "group_size": group_size,
            "head": head, "row": row, "s": s, "es_shared": es_shared,
            "es_shared_over_mass": som, "group_mass_retained": gmr}
    return rec, grec


def _write_blob(path, model, records, group_records, gz=False, drop_group_key=False):
    blob = {"report": {"model": model}, "records": records}
    if not drop_group_key:
        blob["group_records"] = group_records
    if gz:
        with gzip.open(path, "wt") as f:
            json.dump(blob, f)
    else:
        with open(path, "w") as f:
            json.dump(blob, f)


# --------------------------------------------------------------------------- (1) join integrity
def test_join_integrity_orphan_fires(tmp_path):
    recs, grecs = [], []
    for head in (0, 1):
        r, g = _pair(0, 0, 0, 2, head, 256, 8, es_mass=1.0, ES=0.5, es_shared=1.2, gmr=0.8)
        recs.append(r)
        grecs.append(g)
    # an orphan group record: head=9 has NO matching per-row record
    _, g_orphan = _pair(0, 0, 0, 2, 9, 256, 8, es_mass=1.0, ES=0.5, es_shared=1.0, gmr=0.9)
    grecs.append(g_orphan)

    # detection is directly testable (no raise inside join_members)
    members, orphans = join_members(recs, grecs)
    assert len(members) == 2 and len(orphans) == 1
    assert orphans[0] == (0, 0, 9, 256, 8)              # (example,layer,head,row,s)

    # build() FAILS loudly on the orphan
    p = str(tmp_path / "orphan.json")
    _write_blob(p, "org/Fam", recs, grecs)
    with pytest.raises(SystemExit) as ei:
        build((("org/Fam", p),), nboot=50)
    assert "JOIN FAILURE" in str(ei.value)


# --------------------------------------------------------------------------- (2) MHA identity gate
def test_mha_identity_gate(tmp_path):
    recs, grecs = [], []
    for head in range(4):                               # group_size 1: each head is its own KV group
        em = 1.0 + 0.1 * head
        r, g = _pair(0, head % 2, head, 1, head, 256, 8, es_mass=em, ES=0.5, es_shared=em, gmr=1.0)
        recs.append(r)
        grecs.append(g)
    p = str(tmp_path / "olmo.json")
    _write_blob(p, "allenai/OLMo-2-0425-1B", recs, grecs)

    rows, _ = build((("allenai/OLMo-2-0425-1B", p),), nboot=50)      # passes the gate
    row = [r for r in rows if r["s"] == 8][0]
    assert row["group_size"] == 1
    assert row["med_share_over_mass"] == pytest.approx(1.0)         # the control readout
    assert row["p10_share_over_mass"] == pytest.approx(1.0)
    assert row["p90_share_over_mass"] == pytest.approx(1.0)
    assert row["frac_degraded"] == 0.0 and row["frac_improved"] == 0.0

    # perturb ONE member so es_shared != es_mass -> the gate raises
    grecs[0]["es_shared"] = grecs[0]["es_shared"] * 1.5
    p2 = str(tmp_path / "olmo_bad.json")
    _write_blob(p2, "allenai/OLMo-2-0425-1B", recs, grecs)
    with pytest.raises(SystemExit) as ei:
        build((("allenai/OLMo-2-0425-1B", p2),), nboot=50)
    assert "IDENTITY GATE FAILED" in str(ei.value)


# --------------------------------------------------------------------------- (3) ratio arithmetic
def test_share_ratios_arithmetic(tmp_path):
    # 3 eligible members; hand-computed medians/quantiles below.
    specs = [  # (kv_group, head, es_mass, ES, es_shared, gmr)
        (0, 0, 1.0, 1.0, 2.0, 0.9),      # som 2.0  soe 2.0
        (0, 1, 3.0, 1.0, 1.5, 0.8),      # som 0.5  soe 1.5   (sharing BEATS own top-mass)
        (1, 2, 2.0, 1.0, 2.0, 0.7),      # som 1.0  soe 2.0
    ]
    recs, grecs = [], []
    for kv, head, em, ES, esh, gmr in specs:
        r, g = _pair(0, 0, kv, 2, head, 256, 8, es_mass=em, ES=ES, es_shared=esh, gmr=gmr)
        recs.append(r)
        grecs.append(g)
    p = str(tmp_path / "arith.json")
    _write_blob(p, "org/Arith", recs, grecs)

    rows, _ = build((("org/Arith", p),), nboot=100)
    row = [r for r in rows if r["s"] == 8][0]
    assert row["n_members"] == 3 and row["n_sentinel"] == 0 and row["n_orphans"] == 0
    # share_over_mass sorted [0.5, 1.0, 2.0]
    assert row["med_share_over_mass"] == pytest.approx(1.0)
    assert row["p10_share_over_mass"] == pytest.approx(0.6)         # 0.5 + 0.2*(1.0-0.5)
    assert row["p90_share_over_mass"] == pytest.approx(1.8)         # 1.0 + 0.8*(2.0-1.0)
    # share_over_ES sorted [1.5, 2.0, 2.0]
    assert row["med_share_over_ES"] == pytest.approx(2.0)
    assert row["p90_share_over_ES"] == pytest.approx(2.0)
    assert row["frac_degraded"] == pytest.approx(1.0 / 3.0)         # only member 0
    assert row["frac_improved"] == pytest.approx(1.0 / 3.0)         # only member 1
    assert row["med_group_mass_retained"] == pytest.approx(0.8)     # median of [0.7,0.8,0.9]


# --------------------------------------------------------------------------- (4) sentinel
def test_sentinel_excluded_and_counted(tmp_path):
    recs, grecs = [], []
    for head in (0, 1):
        r, g = _pair(0, 0, 0, 2, head, 256, 8, es_mass=1.0, ES=0.5, es_shared=1.1, gmr=0.8)
        recs.append(r)
        grecs.append(g)
    # a sentinel member: es_mass<=0 -> es_shared_over_mass == -1.0
    r, g = _pair(0, 0, 0, 2, 2, 256, 8, es_mass=0.0, ES=0.0, es_shared=0.0, gmr=1.0)
    assert g["es_shared_over_mass"] == -1.0
    recs.append(r)
    grecs.append(g)
    p = str(tmp_path / "sent.json")
    _write_blob(p, "org/Sent", recs, grecs)

    rows, _ = build((("org/Sent", p),), nboot=100)
    row = [r for r in rows if r["s"] == 8][0]
    assert row["n_members"] == 2                        # sentinel excluded from the ratio population
    assert row["n_sentinel"] == 1                       # and counted
    assert math.isfinite(row["med_share_over_mass"])    # computed over the 2 eligible members only


# --------------------------------------------------------------------------- (5) degrade/improve
def test_frac_degraded_improved_mixed(tmp_path):
    specs = [  # (head, es_mass, ES, es_shared)
        (0, 1.0, 0.5, 2.0),      # es_shared > es_mass          -> degraded
        (1, 2.0, 0.5, 1.0),      # es_shared < es_mass          -> improved
        (2, 1.0, 0.5, 1.0),      # es_shared == es_mass         -> neither
        (3, 1.0, 0.5, 3.0),      # degraded
    ]
    recs, grecs = [], []
    for head, em, ES, esh in specs:
        r, g = _pair(0, 0, 0, 2, head, 256, 8, es_mass=em, ES=ES, es_shared=esh, gmr=0.5)
        recs.append(r)
        grecs.append(g)
    p = str(tmp_path / "mix.json")
    _write_blob(p, "org/Mix", recs, grecs)

    rows, _ = build((("org/Mix", p),), nboot=100)
    row = [r for r in rows if r["s"] == 8][0]
    assert row["n_members"] == 4
    assert row["frac_degraded"] == pytest.approx(2.0 / 4.0)
    assert row["frac_improved"] == pytest.approx(1.0 / 4.0)


# --------------------------------------------------------------------------- (6) determinism
def test_bootstrap_determinism(tmp_path):
    recs, grecs = [], []
    for layer in range(4):
        for kv in range(3):
            for h in range(2):
                head_id = layer * 100 + kv * 10 + h     # globally unique join key
                em = 1.0 + 0.01 * (layer * 6 + kv * 2 + h)
                esh = em * (0.9 + 0.02 * h)
                r, g = _pair(0, layer, kv, 2, head_id, 256, 8, es_mass=em, ES=0.4,
                             es_shared=esh, gmr=0.5 + 0.01 * h)
                recs.append(r)
                grecs.append(g)
    p = str(tmp_path / "boot.json")
    _write_blob(p, "org/Boot", recs, grecs)

    r1, _ = build((("org/Boot", p),), nboot=500)
    r2, _ = build((("org/Boot", p),), nboot=500)
    fmtd = lambda rows: [[_fmt(r[c]) for c in CSV_COLS] for r in rows]
    assert fmtd(r1) == fmtd(r2)                          # byte-identical (content-addressed seeds)
    row = [r for r in r1 if r["s"] == 8][0]
    assert math.isfinite(row["som_lo95"]) and math.isfinite(row["som_hi95"])   # not degenerate
    assert row["som_lo95"] <= row["med_share_over_mass"] <= row["som_hi95"]


# --------------------------------------------------------------------------- (7) CSV contract
def test_csv_column_contract(tmp_path):
    recs, grecs = [], []
    for s in (4, 8):
        for head in range(3):
            r, g = _pair(0, 0, head // 2, 2, head, 256, s, es_mass=1.0, ES=0.5,
                         es_shared=1.1, gmr=0.8)
            recs.append(r)
            grecs.append(g)
    p = str(tmp_path / "contract.json")
    _write_blob(p, "org/Contract", recs, grecs)

    rows, _ = build((("org/Contract", p),), nboot=50)
    out = str(tmp_path / "grouped_query.csv")
    write_csv(out, rows)
    with open(out) as f:
        rd = list(csv.reader(f))
    assert rd[0] == CSV_COLS                             # explicit header, fixed order
    assert len(CSV_COLS) == 18
    body = rd[1:]
    assert body and all(len(r) == 18 for r in body)
    dr = [dict(zip(CSV_COLS, r)) for r in body]
    for r in dr:
        assert r["family"] == "Contract"
        int(r["group_size"]); int(r["n_members"]); int(r["n_orphans"]); int(r["n_sentinel"])
        float(r["med_share_over_mass"]); float(r["frac_degraded"]); float(r["med_group_mass_retained"])
    assert {r["s"] for r in dr} == {"4", "8"}            # one row per budget present
    assert all(r["n_orphans"] == "0" for r in dr)        # audit column: join verified complete


# --------------------------------------------------------------------------- (8) gzip via jsonio
def test_gz_fixture_loading(tmp_path):
    recs, grecs = [], []
    for head in range(3):
        r, g = _pair(0, 0, 0, 2, head, 256, 8, es_mass=1.0, ES=0.5, es_shared=1.2, gmr=0.8)
        recs.append(r)
        grecs.append(g)
    plain = str(tmp_path / "heads.json")
    gz = plain + ".gz"
    _write_blob(gz, "org/Gz", recs, grecs, gz=True)
    assert not os.path.exists(plain) and os.path.exists(gz)

    # load_family via the PLAIN path -> jsonio resolves to the .gz on disk
    members, orphans, group_size = load_family(plain, "org/Gz")
    assert len(members) == 3 and not orphans and group_size == 2
    # and the full build through the plain path
    rows, _ = build((("org/Gz", plain),), nboot=50)
    assert [r for r in rows if r["s"] == 8][0]["n_members"] == 3


# --------------------------------------------------------------------------- (9) missing group key
def test_missing_group_records_key_errors(tmp_path):
    p = str(tmp_path / "nog.json")
    _write_blob(p, "org/NoG", records=[], group_records=[], drop_group_key=True)
    with pytest.raises(SystemExit) as ei:
        load_family(p, "org/NoG")
    msg = str(ei.value)
    assert "group_records" in msg and "nog.json" in msg     # names the run


# --------------------------------------------------------------------------- (10) provenance guard
def test_provenance_guard():
    assert isinstance(PROVENANCE, tuple) and len(PROVENANCE) == 5
    models = [m for m, _ in PROVENANCE]
    assert "allenai/OLMo-2-0425-1B" in models               # the MHA (group_size 1) control
    for m, rel in PROVENANCE:
        assert not any(ch in rel for ch in "*?[]"), rel      # explicit, never globbed
        assert "heads_diverse" not in rel and "heads_diverse" not in m
        assert rel.endswith("heads.json")
    assert {_short(m) for m, _ in PROVENANCE} == {
        "Qwen2.5-1.5B", "Llama-3.2-1B", "Qwen3-1.7B", "OLMo-2-0425-1B", "Qwen3-14B"}
    # --runs override parsing (the fixture entry point)
    assert parse_runs(["org/AA=/tmp/a.json"]) == (("org/AA", "/tmp/a.json"),)
    with pytest.raises(SystemExit):
        parse_runs(["noequals"])
