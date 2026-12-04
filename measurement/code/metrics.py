"""Forced-weight penalty measurement -- pure-math core.

This module is the operator-faithful realisation of the quantities defined in
§2 of the paper (Definition 2.1). For a single finite distribution ``p`` on points
``v_1..v_N`` (one attention row and its value vectors), it computes:

  * mu        -- the mean / barycentre   mu = sum_j p_j v_j           (= dense output O_i)
  * m_A       -- the renormalized conditional mean  m_A = sum_{j in A} (p_j/p(A)) v_j
  * es(A)     -- the forced-weight error   ||mu - m_A||
  * ef(A)     -- the free-weight error  dist(mu, conv{v_j : j in A})  (idem; a projection QP)
  * D, sigma  -- radius and standard deviation of the points about mu
  * Phi       -- candidate one-pass dispersion statistics of the dropped set (phi_tail is the
                 statistic Phi = ||g_{A*_s}|| of App. B.5, by Lemma 2.1).

Everything is a finite weighted sum; no measure theory, matching §2. All math is
done in float64 for reproducibility. The
combinatorial optimum ES(s) and the free-weight benchmark EF(s) live in ``best_subset.py``;
this file holds only the per-subset primitives, which are unit-tested in
``tests/test_metrics.py`` against the closed-form Example A.1 (ex:bite) of the paper.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# Means and the two errors
# ---------------------------------------------------------------------------


def mean_mu(p: Tensor, v: Tensor) -> Tensor:
    """Barycentre mu = sum_j p_j v_j -> (d,). ``p`` (N,), ``v`` (N,d), float64."""
    return (p.unsqueeze(-1) * v).sum(0)


def conditional_mean(p: Tensor, v: Tensor, A: Tensor) -> Tensor:
    """Renormalized conditional mean m_A = sum_{j in A} (p_j/p(A)) v_j -> (d,).

    ``A`` is a 1-D LongTensor of indices. Forced (renormalized original) weights:
    this is the deployed sparse-attention operator, not a free-weight combination.
    """
    pa = p[A]
    return (pa.unsqueeze(-1) * v[A]).sum(0) / pa.sum().clamp_min(1e-300)


def es(p: Tensor, v: Tensor, A: Tensor, mu: Optional[Tensor] = None) -> float:
    """Forced-weight error es(A) = ||mu - m_A||."""
    if mu is None:
        mu = mean_mu(p, v)
    return float((mu - conditional_mean(p, v, A)).norm())


def ef(v: Tensor, A: Tensor, mu: Optional[Tensor] = None, *, p: Optional[Tensor] = None,
       iters: int = 500, tol: float = 1e-14) -> float:
    """Free-weight error ef(A) = dist(mu, conv{v_j : j in A}).

    The metric projection of ``mu`` onto the convex hull of the selected points, solved by
    Frank-Wolfe with exact line search on f(x) = 1/2 ||x - mu||^2 over the hull (ef of §2:
    the free-weight optimum is the projection, a tractable convex problem).
    ``p`` is unused (free weights ignore the masses) and accepted only for signature symmetry.
    """
    if mu is None:
        mu = mean_mu(p, v) if p is not None else v[A].mean(0)
    VA = v[A]                                                   # (s,d)
    d2 = ((VA - mu) ** 2).sum(-1)
    x = VA[int(d2.argmin())].clone()                           # start at the closest vertex
    for _ in range(iters):
        i_star = int((VA @ (x - mu)).argmin())                 # FW linear-min vertex
        direction = VA[i_star] - x
        denom = float((direction * direction).sum())
        if denom <= tol:
            break
        gamma = float(((mu - x) @ direction) / denom)
        gamma = min(max(gamma, 0.0), 1.0)
        if gamma <= tol:
            break
        x = x + gamma * direction
    return float((x - mu).norm())


# ---------------------------------------------------------------------------
# Masses, dispersion, top-mass subset
# ---------------------------------------------------------------------------


def dropped_mass(p: Tensor, A: Tensor) -> float:
    """Dropped mass  bar p(A) = 1 - sum_{j in A} p_j."""
    return float((1.0 - p[A].sum()).clamp_min(0.0))


def topmass_subset(p: Tensor, s: int) -> Tensor:
    """Top-mass subset A*_s: the s indices of largest mass p_j."""
    s = max(1, min(int(s), p.numel()))
    return torch.topk(p, s).indices.sort().values


def radius_D(v: Tensor, mu: Tensor) -> float:
    """Radius D = max_j ||v_j - mu||."""
    return float((v - mu).norm(dim=-1).max())


def variance_sigma2(p: Tensor, v: Tensor, mu: Tensor) -> float:
    """Variance sigma^2 = sum_j p_j ||v_j - mu||^2."""
    return float((p * (v - mu).pow(2).sum(-1)).sum())


# ---------------------------------------------------------------------------
# Head-tail identity -- used as a self-check
# ---------------------------------------------------------------------------


def head_tail_residual(p: Tensor, v: Tensor, A: Tensor, mu: Optional[Tensor] = None) -> float:
    """||mu - [p(A) m_A + bar p(A) m_{A^c}]||; should be ~0 by the law of total expectation.

    The Lemma states mu = p(A) m_A + bar p(A) m_{A^c}; this returns the (numerical) residual,
    so a test can assert it is within float64 tolerance.
    """
    if mu is None:
        mu = mean_mu(p, v)
    N = p.numel()
    mask = torch.zeros(N, dtype=torch.bool, device=p.device)
    mask[A] = True
    Ac = torch.nonzero(~mask, as_tuple=False).flatten()
    pa = float(p[A].sum())
    recon = pa * conditional_mean(p, v, A)
    if Ac.numel() > 0:
        recon = recon + (1.0 - pa) * conditional_mean(p, v, Ac)
    return float((mu - recon).norm())


# ---------------------------------------------------------------------------
# Candidate computable functionals Phi
# ---------------------------------------------------------------------------


def phi_tail(p: Tensor, v: Tensor, s: int, mu: Optional[Tensor] = None) -> float:
    """Tail-dispersion candidate Phi = bar m_s * ||m_{(A*_s)^c} - mu||.

    With indices sorted by decreasing p_j, this is the dropped mass of the top-mass set
    times the distance of the *dropped* complement's conditional mean from mu. By Lemma 2.1
    this equals ||g_{A*_s}||, the statistic Phi of Table 1 and App. B.5; the experiment
    regresses measured ES / kappa against this (and against bar m_s alone) to find which
    functional predicts the gap.
    """
    if mu is None:
        mu = mean_mu(p, v)
    A = topmass_subset(p, s)
    N = p.numel()
    mask = torch.zeros(N, dtype=torch.bool, device=p.device)
    mask[A] = True
    Ac = torch.nonzero(~mask, as_tuple=False).flatten()
    mbar = dropped_mass(p, A)
    if Ac.numel() == 0:
        return 0.0
    return mbar * float((conditional_mean(p, v, Ac) - mu).norm())


def phi_mass_dispersion(p: Tensor, v: Tensor, s: int, mu: Optional[Tensor] = None) -> float:
    """Alternative Phi: bar m_s * sqrt(tail variance) -- mass-weighted dispersion of the dropped set.

    A second candidate: the penalty should scale with how spread the *dropped*
    mass is, not how spread the points are overall. Computed as bar m_s * sqrt( sum_{j in tail}
    (p_j / bar m_s) ||v_j - mu||^2 ).
    """
    if mu is None:
        mu = mean_mu(p, v)
    A = topmass_subset(p, s)
    N = p.numel()
    mask = torch.zeros(N, dtype=torch.bool, device=p.device)
    mask[A] = True
    Ac = torch.nonzero(~mask, as_tuple=False).flatten()
    mbar = dropped_mass(p, A)
    if Ac.numel() == 0 or mbar <= 0:
        return 0.0
    tail_var = float((p[Ac] * (v[Ac] - mu).pow(2).sum(-1)).sum() / mbar)
    return mbar * (tail_var ** 0.5)


__all__ = [
    "mean_mu", "conditional_mean", "es", "ef",
    "dropped_mass", "topmass_subset", "radius_D", "variance_sigma2",
    "head_tail_residual", "phi_tail", "phi_mass_dispersion",
]
