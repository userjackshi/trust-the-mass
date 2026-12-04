"""CPU tests for the ES(s) oracle and per-instance evaluation.

Anchors: (1) Example A.1 (ex:bite) has ES(2)=9/22 at A={0,2}, kappa=11/9, EF=0 -> pi=inf,
and the win detector (a subset other than top-mass wins) must fire; (2) both the exact and the
local-search paths must return that optimum; (3) kappa_hat >= 1 always (A* is a seed); (4) on a
planted instance whose optimum is clearly not top-mass the search recovers a subset beating top-mass.
"""

import torch

from metrics import es, mean_mu, topmass_subset
from best_subset import (
    OracleConfig, candidate_pool, es_oracle, evaluate_instance, massplusnorm_subset,
)

torch.manual_seed(0)


def _paper_instance():
    v = torch.tensor([[-1.0], [1.0], [5.0]], dtype=torch.float64)
    p = torch.tensor([0.45, 0.45, 0.10], dtype=torch.float64)
    return p, v


def test_oracle_exact_paper_example():
    p, v = _paper_instance()
    mu = mean_mu(p, v)
    ES, A, info = es_oracle(p, v, 2, mu, OracleConfig())             # exact (C(3,2)=3)
    assert abs(ES - 9.0 / 22.0) < 1e-12
    assert sorted(A.tolist()) == [0, 2]                              # the balancing subset
    assert info["method"] == "exact"


def test_evaluate_instance_paper_example():
    p, v = _paper_instance()
    rec = evaluate_instance(p, v, 2, OracleConfig())
    assert abs(rec["es_mass"] - 0.5) < 1e-9
    assert abs(rec["ES"] - 9.0 / 22.0) < 1e-9
    assert abs(rec["kappa"] - 11.0 / 9.0) < 1e-9                     # 0.5 / (9/22)
    assert rec["EF"] < 1e-6 and rec["pi"] == float("inf")           # EF(2)=0
    assert rec["nonmass_wins"] == 1.0                                # 9/22 <= 0.9 * 1/2
    assert rec["es_exact"] == 1.0


def test_kappa_at_least_one_random():
    # A* is always in the pool, so ES <= es(A*) and kappa >= 1 on every instance.
    for _ in range(25):
        N, d = torch.randint(8, 60, (1,)).item(), torch.randint(1, 12, (1,)).item()
        p = torch.rand(N, dtype=torch.float64); p /= p.sum()
        v = torch.randn(N, d, dtype=torch.float64)
        s = torch.randint(2, min(N - 1, 10), (1,)).item()
        rec = evaluate_instance(p, v, s, OracleConfig(pool_extra=20))
        assert rec["kappa"] >= 1.0 - 1e-9
        assert rec["es_exact"] == 1.0                                # exact at these sizes


def test_exactness_is_adaptive():
    # The #combinations enumerated never exceeds exact_cap, yet ES is always exact (c_max>=1).
    from math import comb
    for s in (4, 8, 16, 32, 64):
        N, d = 512, 16
        p = torch.rand(N, dtype=torch.float64); p /= p.sum()
        v = torch.randn(N, d, dtype=torch.float64)
        mu = mean_mu(p, v)
        cfg = OracleConfig(pool_extra=24, exact_cap=200_000)
        _, _, info = es_oracle(p, v, s, mu, cfg)
        assert info["method"] == "exact"
        assert info["n_combos"] <= cfg.exact_cap
        assert info["n_chall"] >= 1                                  # at least one challenger tested


def test_pool_contains_topmass():
    for _ in range(10):
        N, d = torch.randint(8, 50, (1,)).item(), torch.randint(1, 8, (1,)).item()
        p = torch.rand(N, dtype=torch.float64); p /= p.sum()
        v = torch.randn(N, d, dtype=torch.float64)
        mu = mean_mu(p, v)
        s = torch.randint(2, 8, (1,)).item()
        pool = set(candidate_pool(p, v, s, mu, 20).tolist())
        assert set(topmass_subset(p, s).tolist()).issubset(pool)


def test_recovers_planted_nonmass_optimum():
    # Planted: the two heaviest keys are a redundant cluster off to one side ((1,+-1), mean (1,0)),
    # so their conditional mean misses mu=(-0.2,0) badly (es_mass=1.2). Including a heavy third key
    # on the far side ((-2,0)) renormalizes much closer (es=0.569), so a subset other than top-mass
    # wins by >10%. mu is NOT dominated by the top-2 here (their mass is 0.6, the tail 0.4), so
    # top-mass is genuinely sub-optimal.
    v = torch.tensor([[1.0, 1.0], [1.0, -1.0],          # heavy redundant pair, mean (1,0)
                      [-2.0, 0.0], [-2.0, 0.0]], dtype=torch.float64)  # far counterweight
    p = torch.tensor([0.30, 0.30, 0.25, 0.15], dtype=torch.float64)
    mu = mean_mu(p, v)
    Astar = topmass_subset(p, 2)                         # {0,1}: mean (1,0), far from mu=(-0.2,0)
    es_mass = es(p, v, Astar, mu)
    ES, A, _ = es_oracle(p, v, 2, mu, OracleConfig())
    assert ES < 0.9 * es_mass                            # a subset other than top-mass beats it by >10%
    rec = evaluate_instance(p, v, 2, OracleConfig())
    assert rec["nonmass_wins"] == 1.0


def test_massplusnorm_composition():
    # k = round(alpha*s) outliers by ||v|| + (s-k) mass winners. With alpha=0.25, s=8 -> k=2.
    # Plant one heavy-mass low-norm key set and a few tiny-mass huge-norm keys; the selector must
    # keep the top-6 mass keys AND the 2 largest-norm keys (which mass alone would drop).
    N, d = 40, 4
    torch.manual_seed(3)
    p = torch.rand(N, dtype=torch.float64); p /= p.sum()
    v = torch.randn(N, d, dtype=torch.float64)
    v[37] *= 50.0; v[38] *= 40.0; v[39] *= 30.0           # huge-norm keys
    p[37] = p[38] = p[39] = p.min() * 0.5                  # but negligible mass -> mass drops them
    p /= p.sum()
    s, alpha = 8, 0.25
    A = massplusnorm_subset(p, v, s, alpha)
    assert A.numel() == s and A.unique().numel() == s     # exactly s distinct keys
    k = round(alpha * s)                                   # 2
    mass_win = set(torch.topk(p, s - k).indices.tolist())
    norm_win = set(torch.topk(v.norm(dim=-1), k).indices.tolist())  # top-2 norm overall (all outside mass)
    assert mass_win.issubset(set(A.tolist()))             # keeps the s-k mass winners
    assert norm_win.issubset(set(A.tolist()))             # and rescues the k highest-norm keys
    # k=0 degenerates to pure top-mass:
    A0 = massplusnorm_subset(p, v, s, 0.0)
    assert sorted(A0.tolist()) == sorted(topmass_subset(p, s).tolist())
