"""CPU math tests for metrics, anchored on the closed-form Example A.1 (ex:bite).

The decisive anchor is Example A.1 ("Free and forced weights"): d=1, N=3, s=2,
v=(-1,1,5), p=(0.45,0.45,0.10), giving mu=0.5, EF(2)=0, ES(2)=9/22, es(A*)=1/2, kappa=11/9.
If the primitives reproduce those exact rationals, the operator is faithful to §2.
"""

import torch

from metrics import (
    conditional_mean, dropped_mass, ef, es, head_tail_residual, mean_mu,
    radius_D, topmass_subset,
)

torch.manual_seed(0)


def _paper_instance():
    v = torch.tensor([[-1.0], [1.0], [5.0]], dtype=torch.float64)
    p = torch.tensor([0.45, 0.45, 0.10], dtype=torch.float64)
    return p, v


def test_paper_example_mean_and_topmass():
    p, v = _paper_instance()
    mu = mean_mu(p, v)
    assert abs(float(mu) - 0.5) < 1e-12
    Astar = topmass_subset(p, 2)
    assert sorted(Astar.tolist()) == [0, 1]                      # the two heaviest points
    assert abs(es(p, v, Astar, mu) - 0.5) < 1e-12                # es(A*) = 1/2
    assert abs(dropped_mass(p, Astar) - 0.10) < 1e-12            # bar m_s = 0.1


def test_paper_example_conditional_means():
    p, v = _paper_instance()
    m01 = float(conditional_mean(p, v, torch.tensor([0, 1])))
    m02 = float(conditional_mean(p, v, torch.tensor([0, 2])))
    m12 = float(conditional_mean(p, v, torch.tensor([1, 2])))
    assert abs(m01 - 0.0) < 1e-12
    assert abs(m02 - 1.0 / 11.0) < 1e-12                          # 0.05/0.55
    assert abs(m12 - 19.0 / 11.0) < 1e-12                         # 0.95/0.55


def test_paper_example_free_weight_zero():
    # EF(2) = 0: mu=0.5 lies in conv{-1,1}, so the free-weight error on {0,1} vanishes.
    p, v = _paper_instance()
    mu = mean_mu(p, v)
    assert ef(v, torch.tensor([0, 1]), mu) < 1e-6
    # but the renormalized (forced-weight) error on the same set is 1/2 -> the constraint bites.
    assert abs(es(p, v, torch.tensor([0, 1]), mu) - 0.5) < 1e-12


def test_head_tail_identity_random():
    # The head-tail decomposition behind Lemma 2.1: mu = p(A) m_A + bar p(A) m_{A^c} exactly.
    for _ in range(20):
        N, d = torch.randint(4, 30, (1,)).item(), torch.randint(1, 8, (1,)).item()
        p = torch.rand(N, dtype=torch.float64); p /= p.sum()
        v = torch.randn(N, d, dtype=torch.float64)
        s = torch.randint(1, N - 1, (1,)).item()
        A = torch.randperm(N)[:s]
        assert head_tail_residual(p, v, A) < 1e-10


def test_es_dominates_ef_random():
    # Lemma 2.1: es(A) >= ef(A) for every A (forced weights never beat free weights).
    for _ in range(50):
        N, d = torch.randint(4, 40, (1,)).item(), torch.randint(1, 10, (1,)).item()
        p = torch.rand(N, dtype=torch.float64); p /= p.sum()
        v = torch.randn(N, d, dtype=torch.float64)
        s = torch.randint(2, N - 1, (1,)).item()
        A = torch.randperm(N)[:s]
        mu = mean_mu(p, v)
        assert es(p, v, A, mu) >= ef(v, A, mu) - 1e-7


def test_lemma2_bound_on_topmass():
    # es(A*_s) <= 2 D bar m_s  (Lemma 2.1).
    for _ in range(30):
        N, d = torch.randint(5, 40, (1,)).item(), torch.randint(1, 10, (1,)).item()
        p = torch.rand(N, dtype=torch.float64); p /= p.sum()
        v = torch.randn(N, d, dtype=torch.float64)
        s = torch.randint(1, N - 1, (1,)).item()
        mu = mean_mu(p, v)
        A = topmass_subset(p, s)
        assert es(p, v, A, mu) <= 2.0 * radius_D(v, mu) * dropped_mass(p, A) + 1e-9
