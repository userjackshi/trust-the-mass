"""CPU tests for dropped_mass_auc.py helpers and the per-model summary (stdlib only, no torch)."""

import math

from dropped_mass_auc import auc, edge_zone, spearman, summarize_model, replicates


def test_auc_extremes():
    # perfectly separable (higher score => positive) -> AUC 1; reversed -> 0
    assert auc([3, 2, 1, 0], [1, 1, 0, 0]) == 1.0
    assert auc([0, 1, 2, 3], [1, 1, 0, 0]) == 0.0
    assert math.isnan(auc([1, 2, 3], [1, 1, 1]))              # single class -> undefined
    # positives at the two extremes, negatives in the middle -> exactly 0.5 (Mann-Whitney)
    assert abs(auc([1, 2, 3, 4], [1, 0, 0, 1]) - 0.5) < 1e-9
    assert abs(auc([1, 1], [1, 0]) - 0.5) < 1e-9             # a single tie -> 0.5


def test_edge_zone_matches_paper_zones():
    # L=28 with defaults (0.08, 0.15): first 2, last 4 -> the edge zones of Table 1 (App. B.1).
    L = 28
    assert edge_zone(0, L, 0.08, 0.15) == "edge_first"
    assert edge_zone(1, L, 0.08, 0.15) == "edge_first"
    assert edge_zone(2, L, 0.08, 0.15) == "interior"
    assert edge_zone(23, L, 0.08, 0.15) == "interior"
    assert edge_zone(24, L, 0.08, 0.15) == "edge_last"
    assert edge_zone(27, L, 0.08, 0.15) == "edge_last"
    # a shallower model still gets >=1 edge layer each side
    assert edge_zone(0, 16, 0.08, 0.15) == "edge_first"
    assert edge_zone(15, 16, 0.08, 0.15) == "edge_last"


def test_spearman_monotone():
    assert abs(spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]) - 1.0) < 1e-9
    assert abs(spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) + 1.0) < 1e-9


def _synthetic_records(n_layers=28):
    """Records with the paper's structure: edges win, winners have HIGH dropped mass, winners have low r_eff (the plumbing for the reported
    -- spectral alternative, which does not outperform the dropped mass), and Phi tracks ES."""
    recs = []
    rng = 0
    for layer in range(n_layers):
        edge = layer < 2 or layer >= n_layers - 4
        for head in range(4):
            rng = (rng * 1103515245 + 12345) & 0x7FFFFFFF
            u = rng / 0x7FFFFFFF
            win = 1 if (edge and u < 0.6) or (not edge and u < 0.15) else 0
            es_mass = 0.2 + 0.1 * u
            ES = es_mass * (0.5 if win else 1.0)             # winners: ES well below mass
            recs.append(dict(
                s=8, layer=layer, head=head, row=300,
                es_mass=es_mass, ES=ES, EF=ES * 0.5,
                kappa=es_mass / ES, kappa_bal=1.0 + 0.02 * u, n_swaps=1.0 if win else 0.0,
                dropped_mass=(0.35 + 0.1 * u) if win else (0.05 + 0.1 * u),  # dropped-mass signal
                D=1.0 + u,                                    # dispersion: uninformative
                r_eff=1.5 if win else 6.0 + 4 * u,            # low r_eff on winners (headroom)
                phi_tail=ES + 0.001 * u,                     # Phi tracks ES
                nonmass_wins=float(win),
            ))
    return recs


def test_summary_recovers_structure():
    s = summarize_model(_synthetic_records(), win_tol=0.90, lo_frac=0.08, hi_frac=0.15, budget=8)
    assert s["n_layers"] == 28
    assert s["nonmass_edge"] > s["nonmass_interior"]         # edge structure present
    assert s["edge_over_interior"] > 1.5
    assert s["edge_ci_lo"] == s["edge_ci_lo"] and s["edge_ci_lo"] > 1.0   # bootstrap CI excludes 1
    assert s["edge_ci_hi"] >= s["edge_over_interior"] >= s["edge_ci_lo"] * 0.99
    assert s["spearman_phi_ES"] > 0.9                        # surrogate tracks ES
    assert s["auc_droppedmass_headroom"] > 0.9               # the dropped-mass prediction: dropped mass -> win
    assert s["depth_rank_corr"] > 0.3                        # dm depth profile predicts win profile
    assert s["auc_reff_headroom"] > 0.7                      # plumbing for the reported alternative
    ok, _ = replicates(s, 1.5, 0.90, 0.60)                   # gate uses the dropped-mass AUC
    assert ok
