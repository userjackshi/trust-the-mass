"""CPU tests for fig_dropped_mass.py helpers and the SVG builders (stdlib only, no torch/numpy)."""

import json
import math

from fig_dropped_mass import (
    FAMILIES, auc, ccdf, quantile, roc_curve, _ramp, _Svg, _Panel,
    cell_dropped_mass, depth_profile, load_runs,
    fig_kappa_ccdf, fig_depth_profile, fig_roc, fig_compressibility,
)


def test_auc_extremes_match_dropped_mass_auc():
    # same contract as dropped_mass_auc.auc, so the figures agree with the dropped-mass tables (§2, Table 1)
    assert auc([3, 2, 1, 0], [1, 1, 0, 0]) == 1.0
    assert auc([0, 1, 2, 3], [1, 1, 0, 0]) == 0.0
    assert math.isnan(auc([1, 2, 3], [1, 1, 1]))
    assert abs(auc([1, 1], [1, 0]) - 0.5) < 1e-9


def test_quantile_linear_interp():
    xs = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert abs(quantile(xs, 0.0) - 1.0) < 1e-9
    assert abs(quantile(xs, 1.0) - 5.0) < 1e-9
    assert abs(quantile(xs, 0.5) - 3.0) < 1e-9
    assert abs(quantile(xs, 0.25) - 2.0) < 1e-9
    assert math.isnan(quantile([], 0.5))
    assert quantile([7.0], 0.9) == 7.0


def test_ccdf_survival_is_monotone_nonincreasing():
    xs = [1.0, 1.0, 1.2, 2.0, 3.0]                 # n=5
    grid = [1.0, 1.1, 1.5, 2.5, 3.0]
    y = ccdf(xs, grid)
    assert abs(y[0] - 3 / 5) < 1e-9               # strictly > 1.0 : {1.2,2,3}
    assert abs(y[1] - 3 / 5) < 1e-9               # > 1.1 : {1.2,2,3}
    assert abs(y[2] - 2 / 5) < 1e-9               # > 1.5 : {2,3}
    assert abs(y[3] - 1 / 5) < 1e-9               # > 2.5 : {3}
    assert abs(y[4] - 0.0) < 1e-9                 # > 3.0 : none
    assert all(y[i] >= y[i + 1] - 1e-12 for i in range(len(y) - 1))


def test_roc_trapezoid_equals_ranksum_auc():
    # trapezoidal area under the (tie-grouped) ROC curve must equal the Mann-Whitney AUC,
    # ties included -- so the ROC figure and the reported AUC number are the same statistic.
    def trapz(pts):
        return sum((pts[i + 1][0] - pts[i][0]) * (pts[i][1] + pts[i + 1][1]) / 2
                   for i in range(len(pts) - 1))
    cases = [
        ([5, 4, 3, 2, 1], [1, 1, 0, 1, 0]),
        ([1, 2, 3, 4], [1, 0, 0, 1]),            # AUC 0.5
        ([2, 2, 2, 1, 1], [1, 0, 1, 0, 1]),      # heavy ties
        ([0.9, 0.8, 0.8, 0.3, 0.1, 0.05], [1, 1, 0, 1, 0, 0]),
    ]
    for scores, labels in cases:
        a = auc(scores, labels)
        t = trapz(roc_curve(scores, labels))
        assert abs(a - t) < 1e-9, (scores, labels, a, t)


def test_roc_curve_spans_unit_square():
    pts = roc_curve([5, 4, 3, 2, 1], [1, 1, 0, 1, 0])
    assert pts[0] == (0.0, 0.0)
    assert abs(pts[-1][0] - 1.0) < 1e-9 and abs(pts[-1][1] - 1.0) < 1e-9
    assert roc_curve([1, 2, 3], [1, 1, 1]) == []             # single class -> empty


def test_ramp_clamps_and_moves():
    assert _ramp(0.0) == "#fff7ec" and _ramp(1.0) == "#990000"
    assert _ramp(-5) == _ramp(0.0) and _ramp(5) == _ramp(1.0)   # clamp
    assert _ramp(float("nan")) == _ramp(0.0)                    # nan -> low end
    assert _ramp(0.5) != _ramp(0.0)                             # interpolates


def test_panel_maps_corners():
    p = _Panel(_Svg(100, 100), 10, 10, 80, 80, (0.0, 1.0), (0.0, 1.0))
    assert abs(p.x(0.0) - 10) < 1e-9 and abs(p.x(1.0) - 90) < 1e-9
    assert abs(p.y(0.0) - 90) < 1e-9 and abs(p.y(1.0) - 10) < 1e-9   # y inverted


def _synthetic_records(n_layers=20, n_heads=4):
    """Paper structure: edges win, winners have HIGH dropped mass (the predictor), low r_eff.
    Edge = first 15% + last 15% of depth (so it survives the 10-decile binning of depth_profile)."""
    recs, rng = [], 0
    for layer in range(n_layers):
        edge = layer < 0.15 * n_layers or layer >= 0.85 * n_layers
        for head in range(n_heads):
            for s in (4, 8, 16, 32):
                rng = (rng * 1103515245 + 12345) & 0x7FFFFFFF
                u = rng / 0x7FFFFFFF
                win = 1 if (edge and u < 0.6) or (not edge and u < 0.15) else 0
                es_mass = 0.2 + 0.1 * u
                ES = es_mass * (0.5 if win else 1.0)
                recs.append(dict(
                    s=s, layer=layer, head=head, row=300, es_mass=es_mass, ES=ES,
                    kappa=es_mass / ES, dropped_mass=(0.35 + 0.1 * u) if win else (0.05 + 0.1 * u),
                    r_eff=1.5 if win else 6.0 + 4 * u, phi_tail=ES + 0.001 * u,
                    _win=win))
    return recs


def test_depth_profile_recovers_edge_shape():
    prof = depth_profile(_synthetic_records())
    assert len(prof) == 10 and all(math.isfinite(v) for v in prof)
    edge = (prof[0] + prof[-1]) / 2
    interior = sum(prof[3:7]) / 4                            # populated middle deciles
    assert edge > interior                                   # both edges above the interior


def test_cell_map_covers_all_clusters():
    cmap = cell_dropped_mass(_synthetic_records(n_layers=16, n_heads=4), budget=8)
    assert len(cmap) == 16 * 4                               # one median per (layer, head)
    assert all(0.0 <= v <= 1.0 for v in cmap.values())


def _well_formed(svg_text: str) -> bool:
    return (svg_text.startswith("<svg") and svg_text.rstrip().endswith("</svg>")
            and svg_text.count("<svg") == 1 and svg_text.count("</svg>") == 1)


def test_all_four_figures_render_wellformed():
    by_model = {FAMILIES[0][0]: _synthetic_records(), FAMILIES[2][0]: _synthetic_records()}
    for builder in (lambda: fig_kappa_ccdf(by_model, 0.90),
                    lambda: fig_depth_profile(by_model),
                    lambda: fig_roc(by_model, 8),
                    lambda: fig_compressibility(by_model, 8)):
        txt = builder().render()
        assert _well_formed(txt)
        assert "<polyline" in txt or "<rect" in txt          # something was drawn


def test_load_runs_filters_diverse_and_unknown(tmp_path):
    def _blob(model, content=None):
        return {"report": {"model": model, "content": content},
                "records": [dict(s=8, layer=0, head=0, es_mass=0.3, ES=0.2, kappa=1.5,
                                 dropped_mass=0.4, r_eff=2.0, phi_tail=0.2)]}
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir(); (tmp_path / "c").mkdir(); (tmp_path / "d").mkdir()
    json.dump(_blob("Qwen/Qwen2.5-1.5B"), open(tmp_path / "a" / "heads.json", "w"))
    json.dump(_blob("Qwen/Qwen2.5-1.5B", "diverse"), open(tmp_path / "b" / "heads.json", "w"))
    json.dump(_blob("some/unknown-model"), open(tmp_path / "c" / "heads.json", "w"))
    json.dump(_blob("allenai/OLMo-2-0425-1B"), open(tmp_path / "d" / "heads.json", "w"))
    by_model = load_runs([str(tmp_path / "*" / "heads.json")], win_tol=0.90)
    assert set(by_model) == {"Qwen/Qwen2.5-1.5B", "allenai/OLMo-2-0425-1B"}   # diverse + unknown skipped
    assert by_model["Qwen/Qwen2.5-1.5B"][0]["_win"] == 1                       # ES=0.2 <= 0.9*0.3
