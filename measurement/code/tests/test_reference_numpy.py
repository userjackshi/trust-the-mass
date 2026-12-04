"""Dependency-light reference check (numpy only) of the measurement math and oracle.

This is an *independent* reimplementation of the core formulas (no torch), used to (a) pin the
closed-form Example A.1 (ex:bite), and (b) cross-check the algorithm logic that metrics.py /
best_subset.py implement in torch. It needs only numpy (no torch). The torch suite
(test_metrics.py, test_best_subset.py) is the canonical one and needs torch; this file guards
the mathematics itself.
"""

from itertools import combinations

import numpy as np


# --- reference primitives (mirror metrics.py) ---

def mu_of(p, v):
    return (p[:, None] * v).sum(0)


def cmean(p, v, A):
    pa = p[A]
    return (pa[:, None] * v[A]).sum(0) / pa.sum()


def es(p, v, A, mu):
    return float(np.linalg.norm(mu - cmean(p, v, A)))


def ef(v, A, mu, iters=500, tol=1e-14):
    VA = v[A]
    x = VA[np.argmin(((VA - mu) ** 2).sum(-1))].copy()
    for _ in range(iters):
        i = int(np.argmin(VA @ (x - mu)))
        d = VA[i] - x
        den = float(d @ d)
        if den <= tol:
            break
        g = float(((mu - x) @ d) / den)
        g = min(max(g, 0.0), 1.0)
        if g <= tol:
            break
        x = x + g * d
    return float(np.linalg.norm(x - mu))


def topmass(p, s):
    return np.sort(np.argsort(-p)[:s])


def candidate_pool(p, v, s, mu, extra):
    """Mirror of best_subset.candidate_pool: A* (top-s mass) union the top-``extra`` challengers
    ranked by single-key error p_j ||v_j - mu||, skipping keys already kept."""
    N = len(p)
    dev = np.linalg.norm(v - mu, axis=-1)
    keep = np.zeros(N, bool)
    keep[np.argsort(-p)[:s]] = True
    added = 0
    for j in np.argsort(-(p * dev)):
        if added >= extra:
            break
        if not keep[j]:
            keep[j] = True
            added += 1
    return np.nonzero(keep)[0]


def es_exact(p, v, s, mu, pool):
    best, bA = np.inf, None
    for c in combinations(pool.tolist(), s):
        A = np.array(c)
        e = es(p, v, A, mu)
        if e < best:
            best, bA = e, A
    return best, bA


def max_challengers_for_exact(s, N, cap):
    """Mirror of best_subset._max_challengers_for_exact (the adaptive exactness rule)."""
    from math import comb
    c = 0
    while s + (c + 1) <= N and comb(s + c + 1, s) <= cap:
        c += 1
    return c


# --- Example A.1 (ex:bite): free and forced weights ---

def test_ex_bite_reference():
    v = np.array([[-1.0], [1.0], [5.0]])
    p = np.array([0.45, 0.45, 0.10])
    mu = mu_of(p, v)
    assert abs(float(mu[0]) - 0.5) < 1e-12
    Astar = topmass(p, 2)
    assert sorted(Astar.tolist()) == [0, 1]
    assert abs(es(p, v, Astar, mu) - 0.5) < 1e-12                 # es(A*) = 1/2
    pool = candidate_pool(p, v, 2, mu, 10)
    ES, A = es_exact(p, v, 2, mu, pool)
    assert abs(ES - 9.0 / 22.0) < 1e-12 and sorted(A.tolist()) == [0, 2]
    assert ef(v, np.array([0, 1]), mu) < 1e-6                     # EF(2) = 0
    kappa = es(p, v, Astar, mu) / ES
    assert abs(kappa - 11.0 / 9.0) < 1e-9                         # kappa = 11/9


def test_planted_nonmass_optimum():
    # Mirrors test_best_subset.test_recovers_planted_nonmass_optimum: top-2 mass = {0,1} (mean
    # (1,0)) misses mu=(-0.2,0); the balancing pair with the far counterweight wins by >10%.
    v = np.array([[1.0, 1.0], [1.0, -1.0], [-2.0, 0.0], [-2.0, 0.0]])
    p = np.array([0.30, 0.30, 0.25, 0.15])
    mu = mu_of(p, v)
    pool = candidate_pool(p, v, 2, mu, 10)
    ES, _ = es_exact(p, v, 2, mu, pool)
    assert ES < 0.9 * es(p, v, topmass(p, 2), mu)               # a subset other than top-mass wins by >10%


def test_random_identities():
    rng = np.random.default_rng(0)
    for _ in range(40):
        N, d = int(rng.integers(6, 30)), int(rng.integers(1, 8))
        p = rng.random(N); p /= p.sum()
        v = rng.standard_normal((N, d))
        mu = mu_of(p, v)
        s = int(rng.integers(2, N - 1))
        A = rng.permutation(N)[:s]
        # mu = p(A) m_A + (1 - p(A)) m_{A^c}  (proof of Lemma 2.1)
        pa = p[A].sum()
        mask = np.zeros(N, bool); mask[A] = True
        Ac = np.nonzero(~mask)[0]
        recon = pa * cmean(p, v, A) + (1 - pa) * cmean(p, v, Ac)
        assert np.linalg.norm(mu - recon) < 1e-10
        # es >= ef
        assert es(p, v, A, mu) >= ef(v, A, mu) - 1e-7
        # Lemma 2.1 (lem:identities): es(A*_s) <= 2 D bar_m_s
        At = topmass(p, s)
        D = float(np.linalg.norm(v - mu, axis=-1).max())
        mbar = float(1 - p[At].sum())
        assert es(p, v, At, mu) <= 2 * D * mbar + 1e-9


def test_adaptive_challengers_keeps_exact():
    # The exactness rule must always admit >=1 challenger and keep C(s+c, s) <= cap.
    from math import comb
    cap = 200_000
    for s in (4, 8, 16, 32, 64, 128):
        N = 512
        c = max_challengers_for_exact(s, N, cap)
        assert c >= 1                                            # exact always feasible
        assert comb(s + c, s) <= cap                             # within the enumeration budget
        assert comb(s + c + 1, s) > cap or s + c + 1 > N         # c is maximal
