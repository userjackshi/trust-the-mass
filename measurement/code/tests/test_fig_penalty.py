"""CPU-only guards for the penalty diagnostic figures of fig_penalty.py (pytest, no torch/GPU/model).

Loads the ``runs/heads_*/heads.json`` records (measure_heads.py) once (module fixture) and checks:
  (i)   equal-count binning is deterministic and its bin counts sum to the family record count;
  (ii)  the penalty_table.csv Qwen2.5-1.5B slice reproduces the known med_pi / geo / lev table;
  (iii) the scaling + overview SVGs are well-formed XML and non-trivially sized;
  (iv)  the Panel-A worked-instance constants (0, 1/11, 19/11, ES=9/22, EF=0, μ=0.5) are exact.
"""

import csv
import os
import sys
import xml.etree.ElementTree as ET

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = os.path.abspath(os.path.join(HERE, ".."))
if SUITE not in sys.path:
    sys.path.insert(0, SUITE)

import fig_penalty as D  # noqa: E402
import paths  # noqa: E402

RUN_GLOB = os.path.join(paths.RUNS, "heads_*", "heads.json")
KNOWN = {4: (1.07, 1.40, 6.8), 8: (1.16, 1.73, 9.7), 16: (1.39, 1.96, 13.8), 32: (1.79, 2.06, 20.3)}


@pytest.fixture(scope="module")
def by_model():
    bm = D.load_runs([RUN_GLOB], D.WIN_TOL)
    if not bm:
        pytest.skip("needs runs/heads_*/heads.json from measure_heads.py")
    return bm


# (iv) Panel-A constants -------------------------------------------------------------------------

def test_panel_a_constants():
    c = D.panel_a_worked()
    assert c["mu"] == 0.5
    assert c["EF"] == 0.0
    m = c["m_a"]
    assert any(abs(x - 0.0) < 1e-12 for x in m), m           # renorm {v1,v2} -> 0
    assert any(abs(x - 1.0 / 11.0) < 1e-9 for x in m), m     # renorm {v1,v3} -> 1/11
    assert any(abs(x - 19.0 / 11.0) < 1e-9 for x in m), m    # renorm {v2,v3} -> 19/11
    assert abs(c["ES"] - 9.0 / 22.0) < 1e-9, c["ES"]         # best renorm miss = 9/22


# (i) deterministic, exhaustive binning ----------------------------------------------------------

def test_binning_deterministic_and_total(by_model):
    seen = 0
    for fid, *_ in D.FAMILIES:
        recs = by_model.get(fid)
        if not recs:
            continue
        seen += 1
        pairs = D.family_pairs(recs)
        b1 = D.equal_count_bins(pairs, D.N_BINS)
        b2 = D.equal_count_bins(pairs, D.N_BINS)
        assert b1 == b2                                       # deterministic
        assert sum(b["n"] for b in b1) == len(pairs)         # exhaustive: no record lost/duplicated
        assert len(b1) == D.N_BINS
        # bins are ordered and non-overlapping in x
        assert all(b1[i]["bin_hi"] <= b1[i + 1]["bin_lo"] + 1e-9 for i in range(len(b1) - 1))
    assert seen >= 4                                          # at least the four headline families


# (ii) provenance-table check --------------------------------------------------------------------

def test_table_reproduces_known_qwen15b(by_model):
    rows = D.build_table_rows(by_model)
    assert D.check_gate(rows) is None                         # the script's provenance check passes
    got = {r["budget"]: (round(r["med_pi"], 2), round(r["med_geo_over_mass"], 2),
                         round(r["med_lev_over_mass"], 1))
           for r in rows if r["family"] == "Qwen2.5-1.5B"}
    for s, exp in KNOWN.items():
        assert got[s] == exp, (s, got[s], exp)


def test_written_table_csv_matches():
    path = os.path.join(paths.RESULTS, "penalty_table.csv")
    if not os.path.exists(path):
        pytest.skip("penalty_table.csv not written yet (run fig_penalty.py first)")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    got = {int(r["budget"]): (round(float(r["med_pi"]), 2), round(float(r["med_geo_over_mass"]), 2),
                             round(float(r["med_lev_over_mass"]), 1))
           for r in rows if r["family"] == "Qwen2.5-1.5B"}
    for s, exp in KNOWN.items():
        assert got[s] == exp, (s, got[s], exp)


# (iii) SVG well-formedness ----------------------------------------------------------------------

def test_svgs_wellformed(by_model):
    for svg in (D.fig_scaling(by_model), D.fig_overview(by_model)):
        s = svg.render()
        assert len(s) > 3000                                 # non-trivially sized
        root = ET.fromstring(s)                               # raises on malformed XML
        assert root.tag.endswith("svg")
        assert float(root.attrib["width"]) > 100 and float(root.attrib["height"]) > 100
