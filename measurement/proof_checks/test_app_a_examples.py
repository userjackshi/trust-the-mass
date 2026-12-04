"""Checks for the App. A statements of arXiv:2608.25230 that test_identities_and_hardness.py does not cover.

Example A.3 (ex:notsub)              exact Fractions on v=(0,1,2,3), p uniform: es is neither
                                     submodular nor supermodular.
Example A.1 (ex:bite)                exact Fractions: EF(2)=0, ES(2)=9/22 at {1,3}, top-mass 1/2
                                     (11/9 above).
Proposition A.1 (apx:prop:benchmark) EF(s) <= sigma/sqrt(s) <= D/sqrt(s) and EF(d+1)=0 on random
                                     instances; EF is computed per subset as the min-norm point of
                                     the hull (NNLS with a heavily weighted sum-to-one row) and
                                     minimized over all size-s subsets.

Run: pytest measurement/proof_checks   (needs numpy and scipy)
"""

from fractions import Fraction as F
from itertools import combinations
import math

import numpy as np
import pytest

nnls = pytest.importorskip("scipy.optimize").nnls


def es_1d(v, p, A):
    mu = sum(pi * vi for pi, vi in zip(p, v))
    pa = sum(p[j] for j in A)
    mA = sum(p[j] * v[j] for j in A) / pa
    return abs(mu - mA)


def test_ex_notsub():
    v = [F(0), F(1), F(2), F(3)]
    p = [F(1, 4)] * 4
    idx = {x: i for i, x in enumerate(v)}
    S = lambda *pts: tuple(idx[F(x)] for x in pts)
    e = lambda A: es_1d(v, p, A)
    assert sum(pi * vi for pi, vi in zip(p, v)) == F(3, 2)
    # not submodular: the increment of adding the key at 0 grows on the superset
    assert e(S(2)) == F(1, 2) and e(S(0, 2)) == F(1, 2)
    assert e(S(1, 2)) == 0 and e(S(0, 1, 2)) == F(1, 2)
    # not supermodular: the increment shrinks on the superset
    assert e(S(1)) == F(1, 2) and e(S(0, 1)) == 1
    assert e(S(1, 3)) == F(1, 2) and e(S(0, 1, 3)) == F(1, 6)


def test_ex_bite():
    v = [F(-1), F(1), F(5)]
    p = [F(45, 100), F(45, 100), F(10, 100)]
    vals = {A: es_1d(v, p, A) for A in combinations(range(3), 2)}
    ES = min(vals.values())
    assert ES == F(9, 22) and vals[(0, 2)] == ES
    assert vals[(0, 1)] == F(1, 2) and vals[(0, 1)] / ES == F(11, 9)
    # EF(2) = 0: mu = 1/2 lies in conv{-1, 1}
    mu = sum(pi * vi for pi, vi in zip(p, v))
    assert v[0] <= mu <= v[1]


def _hull_dist(V, mu):
    """min ||V^T w - mu|| over the simplex (V: k x d) via NNLS with a weighted sum row."""
    k = V.shape[0]
    big = 1e4
    A = np.vstack([V.T, big * np.ones((1, k))])
    b = np.concatenate([mu, [big]])
    w, _ = nnls(A, b, maxiter=5000)
    w = w / w.sum()
    return float(np.linalg.norm(V.T @ w - mu))


def test_prop_benchmark(trials=300, seed=0):
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        N = int(rng.integers(5, 10)); d = int(rng.integers(1, 4))
        p = rng.random(N) + 0.05; p /= p.sum()
        v = rng.standard_normal((N, d)) * rng.uniform(0.5, 3.0)
        mu = p @ v
        dev = np.linalg.norm(v - mu, axis=1)
        sigma = math.sqrt(float(p @ dev ** 2)); D = float(dev.max())
        for s in range(1, N + 1):
            EF = min(_hull_dist(v[list(A)], mu) for A in combinations(range(N), s))
            assert EF <= sigma / math.sqrt(s) + 1e-6, (N, d, s, EF, sigma)
            assert sigma <= D + 1e-12
            if s == d + 1:
                assert EF <= 1e-6, ("EF(d+1) != 0", N, d, EF)
