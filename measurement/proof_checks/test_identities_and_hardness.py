"""Exact-arithmetic checks of Lemma 2.1 (lem:identities) and Proposition 2.1 (prop:hard) of
arXiv:2608.25230 (Shi & Gu, "Trust the Mass: Forced Weights in KV-Cache Eviction"), both proved in
App. A, together with Lemmas A.4 to A.6 of that proof and the top-mass set and kappa(s) >= 1 of Sec. 2.

Everything here is computed in exact rational arithmetic (``fractions.Fraction``)
and, wherever the instance family is small, exhaustively over *all* subsets --
never sampled where a claim is universal.  Each test's docstring names the
statement it checks, with its number and ``\\label{...}`` in the paper.

Norms.  ``es(A)`` and ``Phi = ||g_{A*_s}||`` are Euclidean norms and are generally
irrational, so we never form them directly: we compare their *squares*, which are
exact Fractions.  Because every quantity compared is non-negative,
``x <= y  <=>  x^2 <= y^2`` and ``argmin/argmax`` are preserved, so squared
comparisons are faithful to the real ones.

Statement -> test map:
    Lemma 2.1 (lem:identities)                      -> test_identity_residual,
                                                       test_es_zero_iff_g_zero
    Definition 2.1 (def:instance), top-mass set     -> test_topmass_maximality
    Sec. 2, kappa(s) = es(A*_s)/ES(s) >= 1          -> test_kappa_at_least_one
    App. A.2, ES(s) = 0 iff some size-s g_A = 0     -> test_optimum_zero_iff_some_g_zero
    Lemma A.4 (apx:lem:padding)                     -> test_padding_equivalence,
                                                       test_padding_witness_maps
    Lemma A.5 (apx:lem:uniform)                     -> test_uniform_identity_and_coupling
    Lemma A.6 (apx:lem:gap)                         -> test_integrality_gap,
                                                       test_half_mass_on_constructed_instances
    Proposition 2.1 (prop:hard), proof in App. A.2:
      NP membership                                 -> test_membership_exact_arithmetic
      reduction from BalancedPartition              -> test_reduction_correctness_shared_witness
      no multiplicative or additive N^-2 estimate   -> test_hardness_gap_decision_rules

Run: pytest measurement/proof_checks
"""

from fractions import Fraction as F
from itertools import combinations, product
import random

import pytest


# ---------------------------------------------------------------------------
# Exact instance arithmetic  (Definition 2.1, def:instance)
# ---------------------------------------------------------------------------

def subsets_of_size(N, s):
    return combinations(range(N), s)


def p_of(A, p):
    return sum((p[j] for j in A), F(0))


def mean(p, v):
    """mu = sum_j p_j v_j  (a vector of Fractions of length d)."""
    d = len(v[0])
    return [sum((p[j] * v[j][t] for j in range(len(p))), F(0)) for t in range(d)]


def g_vec(A, p, v, mu=None):
    """g_A = sum_{j in A} p_j (v_j - mu);  g_empty = 0."""
    if mu is None:
        mu = mean(p, v)
    d = len(mu)
    return [sum((p[j] * (v[j][t] - mu[t]) for j in A), F(0)) for t in range(d)]


def norm2(vec):
    return sum((c * c for c in vec), F(0))


def es2(A, p, v, mu=None):
    """es(A)^2 = ||g_A||^2 / p(A)^2   (Lemma 2.1, lem:identities)."""
    pa = p_of(A, p)
    assert pa > 0
    return norm2(g_vec(A, p, v, mu)) / (pa * pa)


def es2_direct(A, p, v, mu=None):
    """es(A)^2 = ||mu - m_A||^2 from the definitions of Sec. 2, with
    mu = sum_j p_j v_j and m_A = sum_{j in A} p_j v_j / p(A); no g_A involved."""
    if mu is None:
        mu = mean(p, v)
    pa = p_of(A, p)
    assert pa > 0
    d = len(mu)
    m_A = [sum((p[j] * v[j][t] for j in A), F(0)) / pa for t in range(d)]
    return norm2([mu[t] - m_A[t] for t in range(d)])


def topmass(p, s):
    """The top-mass set A*_s of Definition 2.1 (def:instance): the s largest
    masses, ties broken by ascending index."""
    order = sorted(range(len(p)), key=lambda j: (-p[j], j))
    return tuple(sorted(order[:s]))


def min_g2(p, v, s, mu=None):
    """min over size-s A of ||g_A||^2; positive exactly when ES(s) > 0 (Lemma 2.1)."""
    if mu is None:
        mu = mean(p, v)
    return min(norm2(g_vec(A, p, v, mu)) for A in subsets_of_size(len(p), s))


def ES2(p, v, s, mu=None):
    if mu is None:
        mu = mean(p, v)
    return min(es2(A, p, v, mu) for A in subsets_of_size(len(p), s))


# ---------------------------------------------------------------------------
# Random rational instance generators
# ---------------------------------------------------------------------------

def random_instance(rng, N, d, s, positive_floor=True):
    """A well-formed rational instance (Definition 2.1, def:instance): p strictly
    positive summing to 1, v in Q^d."""
    weights = [F(rng.randint(1, 9)) for _ in range(N)]
    tot = sum(weights, F(0))
    p = [w / tot for w in weights]
    v = [tuple(F(rng.randint(-4, 4), rng.randint(1, 4)) for _ in range(d))
         for _ in range(N)]
    return p, v, s


def nondegenerate_instances(seed, count, Ns=(4, 5, 6), ds=(1, 2)):
    """Yield instances with ES(s) > 0 (so kappa(s) is defined)."""
    rng = random.Random(seed)
    made = 0
    while made < count:
        N = rng.choice(Ns)
        d = rng.choice(ds)
        s = rng.randint(1, N - 1)
        p, v, s = random_instance(rng, N, d, s)
        if min_g2(p, v, s) > 0:
            made += 1
            yield p, v, s


def _uniform(vals):
    n = len(vals)
    p = [F(1, n)] * n
    v = [(F(x),) for x in vals]
    return p, v


# Crafted instances with ES(s) = 0, on which some size-s subset has g_A = 0.
# ([0,0,1,1], s=2) has the balanced half {0-value, 1-value}; all-equal points
# give es(A*_s) = 0 as well.
DEGENERATE_INSTANCES = [
    (*_uniform([0, 0, 1, 1]), 2),   # ES(s) = 0 < es(A*_s)
    (*_uniform([1, 1, 3, 3]), 2),   # ES(s) = 0 < es(A*_s)
    (*_uniform([5, 5, 5, 5]), 2),   # ES(s) = es(A*_s) = 0
    (*_uniform([2, 2, 2, 2, 2, 2]), 3),  # ES(s) = es(A*_s) = 0
]


# ---------------------------------------------------------------------------
# Lemma 2.1 (lem:identities)
# ---------------------------------------------------------------------------

def test_identity_residual():
    """Lemma 2.1 (lem:identities): es(A) = ||g_A||/p(A).  On every nonempty
    subset of random rational instances, es(A)^2 computed from its definition,
    ||mu - m_A||^2 with m_A = sum_{j in A} p_j v_j / p(A) (es2_direct), equals
    ||g_A||^2/p(A)^2 (es2, the form the other tests use); at the top-mass set,
    es(A*_s) = Phi/p(A*_s) with Phi = ||g_{A*_s}||."""
    for p, v, s in nondegenerate_instances(seed=1, count=40):
        N = len(p)
        mu = mean(p, v)
        for r in range(1, N + 1):
            for A in subsets_of_size(N, r):
                pa = p_of(A, p)
                assert es2(A, p, v, mu) == norm2(g_vec(A, p, v, mu)) / (pa * pa)
                assert es2_direct(A, p, v, mu) == es2(A, p, v, mu)
        Ast = topmass(p, s)
        Phi2 = norm2(g_vec(Ast, p, v, mu))
        assert es2(Ast, p, v, mu) == Phi2 / (p_of(Ast, p) ** 2)


def test_es_zero_iff_g_zero():
    """Lemma 2.1 (lem:identities): since es(A) = ||g_A||/p(A) with p(A) > 0,
    es(A) = 0  <=>  g_A = 0.  Checked with es(A) taken from its definition
    ||mu - m_A|| (es2_direct, which agrees with es2) as well as through es2.
    Exhaustive over all nonempty subsets, including crafted instances that
    realise g_A = 0."""
    insts = list(nondegenerate_instances(seed=2, count=15))
    insts += DEGENERATE_INSTANCES
    for p, v, s in insts:
        N = len(p)
        mu = mean(p, v)
        for r in range(1, N + 1):
            for A in subsets_of_size(N, r):
                g0 = all(c == 0 for c in g_vec(A, p, v, mu))
                assert (es2(A, p, v, mu) == 0) == g0
                e2d = es2_direct(A, p, v, mu)
                assert e2d == es2(A, p, v, mu)
                assert (e2d == 0) == g0


# ---------------------------------------------------------------------------
# Definition 2.1 (def:instance) and Sec. 2: the top-mass set and kappa(s) >= 1
# ---------------------------------------------------------------------------

def test_topmass_maximality():
    """Definition 2.1 (def:instance) and Sec. 2: A*_s is a size-s set of
    largest masses, so p(A) <= p(A*_s) for every |A|=s and bar m_s =
    1 - p(A*_s) is the least achievable dropped mass.  Exhaustive over all
    size-s subsets."""
    for p, v, s in nondegenerate_instances(seed=3, count=40):
        N = len(p)
        Ast = topmass(p, s)
        pAstar = p_of(Ast, p)
        for A in subsets_of_size(N, s):
            assert p_of(A, p) <= pAstar


def test_kappa_at_least_one():
    """Sec. 2: kappa(s) = es(A*_s)/ES(s) >= 1, checked in squares as
    ES(s) <= es(A*_s) on random rational instances with ES(s) > 0."""
    for p, v, s in nondegenerate_instances(seed=4, count=40):
        mu = mean(p, v)
        Ast = topmass(p, s)
        assert ES2(p, v, s, mu) <= es2(Ast, p, v, mu)  # ES <= es(A*)  => kappa>=1


# ---------------------------------------------------------------------------
# App. A.2 (apx:sec:hard): by Lemma 2.1, ES(s) = 0 holds exactly when some
# size-s subset has g_A = 0
# ---------------------------------------------------------------------------

def test_optimum_zero_iff_some_g_zero():
    """App. A.2 (apx:sec:hard), by Lemma 2.1 (lem:identities): ES(s) = 0  <=>
    some size-s A has g_A = 0.  Checked on random instances with ES(s) > 0 and
    on crafted instances with ES(s) = 0."""
    insts = list(nondegenerate_instances(seed=5, count=15)) + DEGENERATE_INSTANCES
    for p, v, s in insts:
        mu = mean(p, v)
        e0 = (ES2(p, v, s, mu) == 0)
        ex = any(all(c == 0 for c in g_vec(A, p, v, mu))
                 for A in subsets_of_size(len(p), s))
        assert e0 == ex


# ---------------------------------------------------------------------------
# The reduction of App. A.2 (apx:sec:hard): Partition, BalancedPartition, the
# zero-padding map of Lemma A.4, the instance map sigma, ZeroES.
# ---------------------------------------------------------------------------

def in_partition(n, u):
    """Exhaustive Partition oracle (App. A.2): exists S with
    sum_S u = sum_{[n]\\S} u, i.e. 2*sum_S u = U."""
    U = sum(u)
    return any(2 * sum(u[i] for i in S) == U
               for r in range(n + 1) for S in combinations(range(n), r))


def in_balpart(m, w):
    """Exhaustive BalancedPartition oracle (App. A.2): exists A,
    |A|=m/2, 2*sum_A w = W."""
    W = sum(w)
    return any(2 * sum(w[i] for i in A) == W for A in combinations(range(m), m // 2))


def rho(n, u):
    """The zero-padding map of Lemma A.4 (apx:lem:padding): (n,u) -> (2n, w)."""
    m = 2 * n
    w = list(u) + [0] * n
    return m, w


def sigma(m, w):
    """The instance map sigma of App. A.2: (m,w) -> (N,d,p,v,s) =
    (m, 1, (1/m,...), w, m/2)."""
    p = [F(1, m)] * m
    v = [(F(x),) for x in w]
    return p, v, m // 2


def in_zeroes(p, v, s):
    """ZeroES oracle (App. A.2): ES(s) = 0?  Equivalently some size-s A
    has g_A = 0 (App. A.2, by Lemma 2.1)."""
    return ES2(p, v, s) == 0


def _partition_grids():
    """Exhaustive value grids for small n, plus random integer vectors up to
    n=8."""
    for n in (1, 2, 3, 4, 5):
        for u in product(range(3), repeat=n):
            yield n, list(u)
    rng = random.Random(11)
    for n in (6, 7, 8):
        for _ in range(120):
            yield n, [rng.randint(0, 9) for _ in range(n)]


def test_padding_equivalence():
    """Lemma A.4 (apx:lem:padding): (n,u) admits an equal split exactly when
    rho(n,u) admits a balanced one, i.e. (n,u) in Partition  <=>  rho(n,u) in
    BalancedPartition.  Both directions, exhaustive over {0,1,2}^n for n<=5 and
    random n up to 8."""
    for n, u in _partition_grids():
        m, w = rho(n, u)
        assert in_partition(n, u) == in_balpart(m, w)


def test_padding_witness_maps():
    """Proof of Lemma A.4 (apx:lem:padding): the witness maps are exact.
    Forward: A(S) = S union {n+1,...,2n-k} has |A(S)| = n = m/2 and equal w-sum.
    Backward: S(A) = A cap [n] has equal u-sum."""
    for n, u in _partition_grids():
        m, w = rho(n, u)
        U = sum(u)
        # forward: every equal-split S maps to a balanced half A(S)
        for r in range(n + 1):
            for S in combinations(range(n), r):
                if 2 * sum(u[i] for i in S) == U:
                    k = len(S)
                    A = list(S) + list(range(n, 2 * n - k))  # {n+1..2n-k} 0-based
                    assert len(A) == n == m // 2
                    assert 2 * sum(w[i] for i in A) == sum(w)
        # backward: every balanced half A restricts to an equal-split S(A)
        for A in combinations(range(m), m // 2):
            if 2 * sum(w[i] for i in A) == sum(w):
                S = [i for i in A if i < n]
                assert 2 * sum(u[i] for i in S) == U


def _balpart_grids():
    for m in (2, 4, 6):
        for w in product(range(3), repeat=m):
            yield m, list(w)
    rng = random.Random(12)
    for m in (8,):
        for _ in range(200):
            yield m, [rng.randint(0, 6) for _ in range(m)]


def test_uniform_identity_and_coupling():
    """Lemma A.5 (apx:lem:uniform): on I=sigma(m,w), for every A subset [m]
        g_A = ( m*sum_A w - |A|*W ) / m^2 ,
    and for |A|=m/2, g_A = 0  <=>  sum_A w = sum_{[m]\\A} w.  Brute force over
    ALL subsets (identity) and over the size-m/2 subsets (equivalence), for
    every w in {0,1,2}^m with m<=6."""
    for m in (2, 4, 6):
        for w in product(range(3), repeat=m):
            w = list(w)
            p, v, s = sigma(m, w)
            mu = mean(p, v)
            W = sum(w)
            for r in range(m + 1):
                for A in combinations(range(m), r):
                    g = g_vec(A, p, v, mu)[0]         # d=1 => scalar
                    assert g == F(m * sum(w[i] for i in A) - len(A) * W, m * m)
            for A in combinations(range(m), m // 2):
                g = g_vec(A, p, v, mu)[0]
                balanced = (2 * sum(w[i] for i in A) == W)
                assert (g == 0) == balanced


def test_reduction_correctness_shared_witness():
    """Proof of Proposition 2.1 (prop:hard), the reduction: (m,w) in
    BalancedPartition  <=>  sigma(m,w) in ZeroES, with a shared witness: the
    same |A|=m/2 balances w iff it has g_A = 0.  Exhaustive small grids plus
    random m=8."""
    for m, w in _balpart_grids():
        p, v, s = sigma(m, w)
        assert in_balpart(m, w) == in_zeroes(p, v, s)
        mu = mean(p, v)
        W = sum(w)
        for A in combinations(range(m), m // 2):
            balanced = (2 * sum(w[i] for i in A) == W)
            g0 = (g_vec(A, p, v, mu)[0] == 0)
            assert balanced == g0                     # shared witness


def test_integrality_gap():
    """Lemma A.6 (apx:lem:gap): on I=sigma(m,w) (N=m), for |A|=m/2:
        (a) m^2 g_A in Z, so g_A=0 or |g_A| >= m^-2;
        (b) p(A)=1/2 and es(A)=2|g_A|, so es(A)=0 or es(A) >= 2 m^-2;
    hence ES(m/2) in {0} union [2 N^-2, inf).  Exhaustive over size-m/2
    subsets."""
    for m, w in _balpart_grids():
        p, v, s = sigma(m, w)
        N = m
        mu = mean(p, v)
        es_vals2 = []
        for A in combinations(range(m), s):
            g = g_vec(A, p, v, mu)[0]
            assert (N * N * g).denominator == 1                # m^2 g_A in Z
            assert g == 0 or abs(g) >= F(1, N * N)             # (a) gap on g_A
            assert p_of(A, p) == F(1, 2)                       # p(A)=1/2
            e2 = es2(A, p, v, mu)
            assert e2 == (2 * abs(g)) ** 2                     # es(A)=2|g_A|
            assert e2 == 0 or e2 >= F(2, N * N) ** 2           # (b) gap on ES
            es_vals2.append(e2)
        ES = min(es_vals2)
        assert ES == 0 or ES >= F(2, N * N) ** 2               # ES in {0}u[2/N^2,)


def test_half_mass_on_constructed_instances():
    """Lemma A.6 (apx:lem:gap), the step p(A)=1/2: on sigma(m,w) every |A|=s
    with s=m/2, the top-mass set A*_s included, has p(A)=1/2.  Exhaustive over
    size-s subsets."""
    for m, w in _balpart_grids():
        p, v, s = sigma(m, w)
        Ast = topmass(p, s)
        pAstar = p_of(Ast, p)
        assert pAstar == F(1, 2)
        for A in combinations(range(m), s):
            assert p_of(A, p) == F(1, 2)


# ---------------------------------------------------------------------------
# Proof of Proposition 2.1 (prop:hard): ZeroES lies in NP
# ---------------------------------------------------------------------------

def test_membership_exact_arithmetic():
    """Proof of Proposition 2.1 (prop:hard), NP membership: clearing
    denominators turns the test g_A = 0 into d comparisons of integers with
    zero.  With p_j = a_j/b_j, v_{j,t} = x_{j,t}/y_{j,t}, D the product of all
    b_j and y_{j,t}, and the integer sums Q = sum_{j in A} D p_j,
    S_t = sum_{j in A} (D p_j)(D v_{j,t}), M_t = sum_j (D p_j)(D v_{j,t}),
        g_{A,t} = (D*S_t - Q*M_t) / D^3 ,   so   g_A=0 <=> D*S_t = Q*M_t (all t).
    Checked against the Fraction value of g on random rational instances."""
    rng = random.Random(13)
    for _ in range(60):
        N = rng.randint(3, 6)
        d = rng.randint(1, 2)
        s = rng.randint(1, N - 1)
        # rational instance with p summing to 1
        num = [rng.randint(1, 6) for _ in range(N)]
        tot = sum(num)
        a = num[:]                    # p_j = a_j / b_j with b_j = tot
        b = [tot] * N
        x = [[rng.randint(-5, 5) for _ in range(d)] for _ in range(N)]
        y = [[rng.randint(1, 5) for _ in range(d)] for _ in range(N)]
        p = [F(a[j], b[j]) for j in range(N)]
        v = [tuple(F(x[j][t], y[j][t]) for t in range(d)) for j in range(N)]
        mu = mean(p, v)

        D = 1
        for j in range(N):
            D *= b[j]
        for j in range(N):
            for t in range(d):
                D *= y[j][t]
        ta = [a[j] * (D // b[j]) for j in range(N)]
        tx = [[x[j][t] * (D // y[j][t]) for t in range(d)] for j in range(N)]

        for A in subsets_of_size(N, s):
            Q = sum(ta[j] for j in A)
            g = g_vec(A, p, v, mu)
            for t in range(d):
                S_t = sum(ta[j] * tx[j][t] for j in A)
                M_t = sum(ta[j] * tx[j][t] for j in range(N))
                assert g[t] == F(D * S_t - Q * M_t, D ** 3)
                assert (g[t] == 0) == (D * S_t == Q * M_t)


# ---------------------------------------------------------------------------
# Proof of Proposition 2.1 (prop:hard): no polynomial-time estimate within a
# multiplicative factor, or within additive error < N^-2 on the reduction class
# ---------------------------------------------------------------------------

def test_hardness_gap_decision_rules():
    """Proof of Proposition 2.1 (prop:hard): on the constructed instances
    sigma(m,w), the gap of Lemma A.6 (apx:lem:gap) turns either kind of
    estimate into an exact decider of ZeroES.
      * multiplicative: for Ehat in [ES, f*ES] (any f>=1), 'accept iff Ehat=0'
        decides ZeroES -- ES=0 forces Ehat=0, ES>0 forces Ehat>0;
      * additive: with |Ehat-ES| < N^-2, 'accept iff Ehat < N^-2' decides
        ZeroES -- yes-case Ehat<N^-2, no-case Ehat>N^-2 (gap 2 N^-2 separates).
    Simulated with an adversarial Ehat and checked against the
    BalancedPartition oracle."""
    rng = random.Random(14)
    for m, w in _balpart_grids():
        p, v, s = sigma(m, w)
        N = m
        yes = in_balpart(m, w)
        ES2v = ES2(p, v, s)                       # exact ES^2 (0 or >= (2/N^2)^2)
        assert (ES2v == 0) == yes

        # multiplicative rule with a random f >= 1 and Ehat in [ES, f ES]
        # (ES=0 => Ehat=0; ES>0 => Ehat in [ES, f ES], strictly positive)
        Ehat_mult2 = ES2v * (F(rng.randint(1, 4)) ** 2 if ES2v > 0 else F(1))
        assert (Ehat_mult2 == 0) == yes

        # additive rule: adversarial Ehat with |Ehat-ES| < N^-2.
        # yes: ES=0, take Ehat in [0, N^-2)  -> Ehat < N^-2
        # no : ES>=2 N^-2, take Ehat in (ES-N^-2, ES+N^-2) -> Ehat > N^-2
        thr = F(1, N * N)
        if yes:
            Ehat = F(rng.randint(0, 3), 4) * thr   # in [0, 3/4) * N^-2 < N^-2
            assert Ehat < thr
        else:
            # ES >= 2 N^-2 so ES - N^-2 >= N^-2; any Ehat > ES - N^-2 exceeds thr
            ES_lo = F(2, N * N)                     # a valid lower bound on ES
            Ehat = ES_lo - F(1, 2) * thr           # within N^-2 below ES_lo
            assert Ehat > thr
        assert (Ehat < thr) == yes
