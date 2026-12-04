"""CPU tests for fig_head_map.py (stdlib only): the kappa-coincidence and stability statistics on
planted inputs, the diverse split, and the composite SVG/CSV builders."""

import math

from fig_head_map import (
    TYPES, cell_median, coincidence_stats, draw_head_map, load_diverse, spearman, split_diverse,
    stability_stats, write_head_map_csvs,
)


def _rec(layer, head, s, dm, kappa, kappa_bal=1.0, example=0):
    return dict(layer=layer, head=head, s=s, dropped_mass=dm, kappa=kappa,
                kappa_bal=kappa_bal, example=example)


# --------------------------------------------------------------------------- helpers


def test_spearman_known_values():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-9
    assert abs(spearman([1, 2, 3, 4], [1, 1, 2, 2]) - 0.8944) < 1e-3   # ties via average ranks
    assert math.isnan(spearman([1], [2]))
    assert math.isnan(spearman([1, 2], [float("nan"), 3]))


def test_cell_median_field_and_budget_filter():
    recs = [_rec(0, 0, 8, 0.4, 1.5), _rec(0, 0, 8, 0.2, 1.1), _rec(0, 0, 8, 0.3, 1.3),
            _rec(0, 0, 16, 0.9, 9.9),                       # wrong budget: ignored
            _rec(1, 2, 8, 0.1, float("nan"))]               # nan kappa: dropped for kappa only
    assert cell_median(recs, 8, "dropped_mass") == {(0, 0): 0.3, (1, 2): 0.1}
    assert cell_median(recs, 8, "kappa") == {(0, 0): 1.3}


def test_split_diverse_mod3_matches_content_diversity():
    recs = [_rec(0, 0, 8, 0.1, 1.0, example=i) for i in range(6)]
    by = split_diverse(recs)
    assert [r["example"] for r in by["prose"]] == [0, 3]
    assert [r["example"] for r in by["code"]] == [1, 4]
    assert [r["example"] for r in by["multi"]] == [2, 5]
    assert list(by) == list(TYPES)


# --------------------------------------------------------------------------- coincidence


def test_coincidence_planted_flat_cells_carry_the_kappa_tail():
    # 2 flat cells (dm .4/.5) with hot kappa (1.5/1.8), 2 non-flat (dm .1/.2) with kappa 1.
    recs = []
    for (l, h), dm, k in [((0, 0), 0.4, 1.5), ((0, 1), 0.5, 1.8),
                          ((1, 0), 0.1, 1.0), ((1, 1), 0.2, 1.02)]:
        recs += [_rec(l, h, 8, dm + e, k + e, kappa_bal=1.0 + e) for e in (-0.01, 0.0, 0.01)]
    cs = coincidence_stats(recs, 8, flat_thr=0.25, hot_thr=1.11)
    assert cs["n_cells"] == 4 and abs(cs["frac_flat"] - 0.5) < 1e-9
    assert cs["frac_hot_flat"] == 1.0 and cs["frac_hot_peaked"] == 0.0
    assert cs["cell_auc"] == 1.0                             # dm perfectly ranks the hot cells
    assert abs(cs["med_kappa_flat"] - 1.65) < 1e-9           # median of {1.5, 1.8}
    assert abs(cs["med_kappabal_flat"] - 1.0) < 1e-9
    assert coincidence_stats([], 8, 0.25, 1.11) is None


# --------------------------------------------------------------------------- stability


def _diverse_recs(flip_cell_on_code=False):
    """3 contents x 2 cells x 3 rows; cell (0,0) flat everywhere, (0,1) non-flat everywhere,
    unless flip_cell_on_code makes (0,1) flat on code only (breaking unanimity)."""
    recs = []
    for ex in range(9):                                      # examples 0..8 -> content ex % 3
        ct = TYPES[ex % 3]
        dm_01 = 0.1 if not (flip_cell_on_code and ct == "code") else 0.6
        recs += [_rec(0, 0, 8, 0.4 + 0.01 * (ex % 3), 1.5, example=ex),
                 _rec(0, 1, 8, dm_01, 1.0, example=ex)]
    return recs


def test_stability_unanimous_when_maps_agree():
    ss = stability_stats(_diverse_recs(), 8, flat_thr=0.25)
    assert ss["n_cells"] == 2 and ss["unanimity"] == 1.0
    assert all(abs(v - 0.5) < 1e-9 for v in ss["frac_flat"].values())
    assert all(abs(v - 1.0) < 1e-9 for v in ss["pair_rho"].values())   # same cell ordering
    assert ss["flip_median_dist_to_thresh"] == 0.0           # no flips
    assert math.isnan(ss["prose_agreement"])              # no 3-document prose records supplied


def test_stability_flags_a_content_flip():
    ss = stability_stats(_diverse_recs(flip_cell_on_code=True), 8, flat_thr=0.25)
    assert abs(ss["unanimity"] - 0.5) < 1e-9                 # cell (0,1) flips on code
    assert abs(ss["frac_flat"]["code"] - 1.0) < 1e-9
    # the flipping cell's medians are 0.1 (prose/multi) and 0.6 (code): min dist to 0.25 is 0.15
    assert abs(ss["flip_median_dist_to_thresh"] - 0.15) < 1e-9


def test_stability_prose_agreement():
    prose_recs = [_rec(0, 0, 8, 0.45, 1.4), _rec(0, 1, 8, 0.12, 1.0)]    # same classes as prose
    ss = stability_stats(_diverse_recs(), 8, 0.25, prose_records=prose_recs)
    assert abs(ss["prose_agreement"] - 1.0) < 1e-9
    prose_flip = [_rec(0, 0, 8, 0.05, 1.0), _rec(0, 1, 8, 0.12, 1.0)]  # (0,0) disagrees
    ss = stability_stats(_diverse_recs(), 8, 0.25, prose_records=prose_flip)
    assert abs(ss["prose_agreement"] - 0.5) < 1e-9


# --------------------------------------------------------------------------- figure + CSVs


def _by_model_tiny():
    from fig_dropped_mass import FAMILIES
    fid = FAMILIES[0][0]
    recs = []
    for (l, h), dm, k in [((0, 0), 0.4, 1.5), ((0, 1), 0.1, 1.0),
                          ((1, 0), 0.3, 1.2), ((1, 1), 0.05, 1.0)]:
        recs += [_rec(l, h, 8, dm, k) for _ in range(3)]
    return {fid: recs}


def test_fig_and_csvs_render(tmp_path):
    diverse = {"report": {"model": list(_by_model_tiny())[0], "content": "diverse"},
               "records": _diverse_recs()}
    svg = draw_head_map(_by_model_tiny(), diverse, 8, 0.25, 1.11).render()
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert "The same map per content type" in svg and "m̄s" in svg
    assert "Qwen2.5-1.5B" in svg
    mp, sp = tmp_path / "m.csv", tmp_path / "s.csv"
    rows, ss = write_head_map_csvs(_by_model_tiny(), diverse, 8, 0.25, 1.11, str(mp), str(sp))
    assert rows and rows[0]["n_cells"] == 4 and abs(rows[0]["frac_flat"] - 0.5) < 1e-9
    head = mp.read_text().splitlines()
    assert head[0].split(",")[:4] == ["family", "qk_norm", "s", "n_cells"]
    slines = sp.read_text().splitlines()
    assert slines[0].startswith("model,s,flat_thresh,metric")
    assert any("unanimity" in ln for ln in slines)
    assert "\r" not in mp.read_text() + sp.read_text()       # LF of record


def test_fig_renders_without_diverse_run():
    svg = draw_head_map(_by_model_tiny(), None, 8, 0.25, 1.11).render()
    assert "no diverse run supplied" in svg


def test_load_diverse_picks_content_diverse(tmp_path):
    import json
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps({"report": {"content": "prose"}, "records": []}))
    b.write_text(json.dumps({"report": {"content": "diverse"}, "records": []}))
    got = load_diverse([str(a), str(b)])
    assert got and got["report"]["content"] == "diverse"
    assert load_diverse([str(a)]) is None
