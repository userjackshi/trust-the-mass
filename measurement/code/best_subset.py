"""Forced-weight penalty measurement -- the ES(s) oracle and per-instance evaluation.

This is the core measurement piece: a search for the
**optimal forced-weight subset** ES(s) = min_{|A|=s} ||mu - m_A||, so the **top-mass gap**
kappa(s) = es(A*_s)/ES(s) can be measured directly. The usual selection "oracles"
(CAOTE, a drop-one *score*; OMP, the *free-weight* value-residual optimum) do not
minimise the forced-weight es, so neither measures ES(s).

Design choice: **ES is computed EXACTLY** by vectorised enumeration over a candidate pool, not
by stochastic local search. (1-swap local search can stop at a subset whose es is well above ES;
an over-estimate of ES would under-report kappa and could make top-mass look near-optimal
when it is not.)
Exactness is kept tractable two ways:

  * Candidate pool: only keys with substantial mass OR substantial value-deviation can change
    es (a low-mass low-deviation key moves neither the mass nor the conditional mean), so we
    restrict to A* (top-s mass) union the strongest challengers, ranked by single-key error
    p_j ||v_j - mu||. Pool restriction is the ONLY approximation; a gap found on the pool is real.
  * Adaptive challenger count: enumerate C(|pool|, s) combinations only up to ``exact_cap``.
    Since C(s + c, s) = C(s + c, c) grows in the #challengers c, exactness is always feasible
    with c >= 1; we take the largest c (most challengers) keeping C <= exact_cap. This is rich
    at small s (the non-trivial regime where dropped mass is large) and sparse at large s
    (where es(A*) ~ 0 and kappa ~ 1 anyway).

Bound direction: ES is exact over the pool, so ES_pool >= ES_true (the pool is a
subset of all keys); hence kappa_hat = es(A*)/ES_pool <= kappa_true. A pool subset that beats
top-mass is therefore a real gap, while "kappa_hat ~ 1" suggests that
top-mass is near-optimal, modulo keys outside the pool (raise ``pool_extra`` to stress it). A*_s is always in the pool, so
kappa_hat >= 1 by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations as iter_combinations
from math import comb
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from metrics import (
    conditional_mean, dropped_mass, ef, es, mean_mu, phi_mass_dispersion, phi_tail,
    radius_D, topmass_subset, variance_sigma2,
)


@dataclass
class OracleConfig:
    pool_extra: int = 24          # requested # challenger keys beyond A* (trimmed to keep exact)
    exact_cap: int = 200_000      # max # combinations C(|pool|, s) to enumerate exactly
    chunk_elems: int = 8_000_000  # combination-batch size cap (~c*s*d elements) for memory
    ridge_alpha: float = 1.0      # ridge for the leverage selector
    win_tol: float = 0.90         # nonmass_wins = 1 iff ES <= win_tol * es(A*) (>=10% drop, kappa_hat >= 1/0.9)
    max_swaps: int = 16           # swap budget for the greedy balancing selector
    outlier_alpha: float = 0.25   # held-out-loss baseline "mass + top-||v|| outliers": fraction k/s of the budget spent on
                                  # high-value-norm keys (k = round(outlier_alpha * s)); the rest by mass


# ---------------------------------------------------------------------------
# Candidate pool (A* union the strongest challengers), sized to keep ES exact
# ---------------------------------------------------------------------------


def _max_challengers_for_exact(s: int, N: int, cap: int) -> int:
    """Largest c such that C(s + c, s) <= cap and s + c <= N (c >= 1 whenever s < N)."""
    c = 0
    while s + (c + 1) <= N and comb(s + c + 1, s) <= cap:
        c += 1
    return c


def candidate_pool(p: Tensor, v: Tensor, s: int, mu: Tensor, n_chall: int) -> Tensor:
    """A*_s (top-s mass) union the ``n_chall`` strongest challengers -> sorted indices.

    Challengers are ranked by single-key error p_j||v_j - mu||; these
    are the keys most able to lower the forced-weight error if substituted for a mass key.
    """
    N = p.numel()
    s = min(int(s), N)
    keep = torch.zeros(N, dtype=torch.bool, device=p.device)
    keep[torch.topk(p, s).indices] = True                       # A* always present
    if n_chall > 0:
        dev = (v - mu).norm(dim=-1)
        rank = p * dev                                          # single-key error
        order = torch.argsort(rank, descending=True)
        added = 0
        for j in order.tolist():
            if not keep[j]:
                keep[j] = True
                added += 1
                if added >= n_chall:
                    break
    return torch.nonzero(keep, as_tuple=False).flatten()


# ---------------------------------------------------------------------------
# ES(s): exact minimisation of es over size-s subsets of the pool
# ---------------------------------------------------------------------------


def _es_over_combos(p: Tensor, v: Tensor, mu: Tensor, combos: Tensor, chunk: int
                    ) -> Tuple[float, Tensor]:
    """Min es over the given (C, s) combination index tensor, chunked for memory."""
    best_e, best_A = float("inf"), combos[0]
    for c0 in range(0, combos.shape[0], chunk):
        idx = combos[c0:c0 + chunk]                             # (c, s)
        pa = p[idx]                                             # (c, s)
        va = v[idx]                                             # (c, s, d)
        m = (pa.unsqueeze(-1) * va).sum(1) / pa.sum(1, keepdim=True).clamp_min(1e-300)  # (c,d)
        e = (mu.unsqueeze(0) - m).norm(dim=-1)                  # (c,)
        j = int(e.argmin())
        if float(e[j]) < best_e:
            best_e, best_A = float(e[j]), idx[j].clone()
    return best_e, best_A


def es_oracle(p: Tensor, v: Tensor, s: int, mu: Tensor, cfg: OracleConfig
              ) -> Tuple[float, Tensor, Dict[str, float]]:
    """Exact ES(s) over the candidate pool -> (ES, argmin subset, info).

    info = {method, n_chall, pool_size, n_combos}. A*_s is always in the pool, so ES <= es(A*).
    """
    N = p.numel()
    s = max(1, min(int(s), N))
    c_max = _max_challengers_for_exact(s, N, cfg.exact_cap)
    n_chall = min(int(cfg.pool_extra), c_max, N - s)
    pool = candidate_pool(p, v, s, mu, n_chall)
    if pool.numel() <= s:                                       # degenerate: pool == budget
        A = pool if pool.numel() == s else topmass_subset(p, s)
        return es(p, v, A, mu), A, {"method": "trivial", "n_chall": 0.0,
                                    "pool_size": float(pool.numel()), "n_combos": 1.0}
    # Lazy enumeration via itertools (NOT torch.combinations: its ATen kernel materialises an
    # n^r meshgrid internally, which OOMs/hangs for any non-tiny s -- e.g. s=8, |pool|=20 builds
    # 20^8 ~ 2.6e10 elements before masking). n_combos <= exact_cap by construction (the adaptive
    # challenger rule), so the (<=200k, s) index tensor is small; mirrors test_reference_numpy.
    combos = torch.as_tensor(
        np.fromiter((j for c in iter_combinations(pool.tolist(), s) for j in c),
                    dtype=np.int64, count=int(comb(pool.numel(), s)) * s).reshape(-1, s),
        device=pool.device)                                     # (C, s) exact enumeration
    d = v.shape[-1]
    chunk = max(1024, int(cfg.chunk_elems // max(s * d, 1)))
    ES, A = _es_over_combos(p, v, mu, combos, chunk)
    return ES, A, {"method": "exact", "n_chall": float(n_chall),
                   "pool_size": float(pool.numel()), "n_combos": float(combos.shape[0])}


# ---------------------------------------------------------------------------
# Free-weight benchmark EF(s) and the geometric selectors
# ---------------------------------------------------------------------------


def ef_benchmark(v: Tensor, s: int, mu: Tensor, *, iters: int = 500) -> Tuple[float, Tensor]:
    """EF(s) proxy: Frank-Wolfe approximation of mu from all v_j -> (ef of support, support).

    Constructive approximate Caratheodory: FW on
    f(x)=1/2||x-mu||^2 over conv{v_j} picks vertices greedily; ef of its first-s support
    upper-bounds EF(s). Used for the forced-weight penalty pi = ES/EF (App. B.3).
    """
    N = v.shape[0]
    s = min(int(s), N)
    seed = int(((v - mu) ** 2).sum(-1).argmin())                # the starting vertex IS part of the
    x = v[seed].clone()                                         # support -- record it, else a fast
    support: list = [seed]                                      # FW convergence undersizes A and ef
    for _ in range(max(iters, s)):                              # spuriously inflates EF (-> wrong pi).
        i_star = int((v @ (x - mu)).argmin())
        if i_star not in support:
            support.append(i_star)
        direction = v[i_star] - x
        denom = float((direction * direction).sum())
        if denom <= 1e-14:
            break
        gamma = min(max(float(((mu - x) @ direction) / denom), 0.0), 1.0)
        x = x + gamma * direction
        if len(support) >= s and gamma < 1e-9:
            break
    A = torch.tensor(sorted(support[:s]) if support else [int(((v - mu) ** 2).sum(-1).argmin())],
                     device=v.device)
    return ef(v, A, mu), A


def geom_subset_fw(v: Tensor, p: Tensor, s: int, mu: Tensor) -> Tensor:
    """A^geo: the free-weight-optimal subset (FW support), padded to size s by top-mass.

    Under forced (renormalized) weights, this *free-weight-optimal* subset is not near-optimal for es
    (A^geo_s underperforms top-mass, App. B.3 and Table 5) -- the cleanest single test of the separation.
    """
    _, A = ef_benchmark(v, s, mu)
    if A.numel() < s:                                          # pad with the heaviest unused keys
        have = set(A.tolist())
        order = torch.argsort(p, descending=True).tolist()
        extra = [j for j in order if j not in have][: s - A.numel()]
        A = torch.tensor(sorted(A.tolist() + extra), device=v.device)
    return A


def leverage_subset(k_row: Tensor, s: int, alpha: float = 1.0) -> Tensor:
    """Ridge-leverage top-s on the key matrix K. tau_j =
    k_j^T (K^T K + lam I)^-1 k_j, lam = alpha tr(K^T K)/s."""
    K = k_row
    G = K.t() @ K
    lam = max(alpha * float(torch.diagonal(G).sum()) / max(s, 1), 1e-6)
    Minv = torch.linalg.inv(G + lam * torch.eye(K.shape[1], device=K.device, dtype=K.dtype))
    tau = ((K @ Minv) * K).sum(-1)
    return torch.topk(tau, min(int(s), K.shape[0])).indices.sort().values


def massplusnorm_subset(p: Tensor, v: Tensor, s: int, alpha: float = 0.25) -> Tensor:
    """The held-out-loss baseline "mass + top-||v|| outliers": keep the top-(s-k) keys by mass
    together with the top-k keys by value norm ||v_j||, with k = round(alpha * s). This is the
    cheap "massive-activations" heuristic -- a prefill-deployable competitor to top-mass that
    rescues a few high-norm value keys mass would drop. It ranks the outliers by the
    *query-independent* ||v_j|| (not ||v_j - mu||), so, unlike the balancing selector, it needs
    no dense output mu and is deployable at prefill. -> sorted 1-D LongTensor of indices."""
    N = p.numel()
    s = max(1, min(int(s), N))
    k = max(0, min(int(round(alpha * s)), s - 1, N - s))        # 0 <= k <= s-1, and s-k+k = s <= N
    n_mass = s - k
    base = torch.topk(p, n_mass).indices                        # mass winners
    if k == 0:
        return base.sort().values
    vn = v.norm(dim=-1).clone()
    vn[base] = float("-inf")                                    # exclude the mass winners, then take
    out = torch.topk(vn, k).indices                            # the k highest value-norm keys
    return torch.cat([base, out]).sort().values


# ---------------------------------------------------------------------------
# Balancing selector (the cheap optimal forced-weight rule) + the headroom criterion r_eff
# ---------------------------------------------------------------------------


def balancing_subset(p: Tensor, v: Tensor, s: int, mu: Tensor, pool: Tensor, max_swaps: int
                     ) -> Tuple[Tensor, float, int]:
    """The balancing selector of §2: greedy single swaps from top-mass that most reduce
    es, restricted to ``pool`` -> (subset, es, n_swaps). es is non-increasing, so over the
    oracle's pool es_bal in [ES, es(A*)]; kappa_bal = es_bal/ES tests whether a cheap
    bounded-swap rule reaches the optimum, and n_swaps is the realised swap budget."""
    A = topmass_subset(p, s)
    best_e = es(p, v, A, mu)
    n = 0
    pool_set = set(pool.tolist())
    for _ in range(max_swaps):
        cand = torch.tensor([j for j in pool_set if j not in set(A.tolist())],
                            device=p.device, dtype=torch.long)
        if cand.numel() == 0:
            break
        pa = p[A]; va = v[A]                                    # (s,), (s,d)
        Sv = (pa.unsqueeze(-1) * va).sum(0); Sp = pa.sum()      # (d,), scalar
        po = p[cand]; vo = v[cand]                              # (m,), (m,d)
        Sv_rm = Sv.unsqueeze(0) - pa.unsqueeze(-1) * va         # (s,d) after removing each kept key
        Sp_rm = Sp - pa                                         # (s,)
        Sv_new = Sv_rm.unsqueeze(1) + (po.unsqueeze(-1) * vo).unsqueeze(0)   # (s,m,d)
        Sp_new = Sp_rm.unsqueeze(1) + po.unsqueeze(0)           # (s,m)
        e_new = (mu.view(1, 1, -1) - Sv_new / Sp_new.clamp_min(1e-300).unsqueeze(-1)).norm(dim=-1)
        flat = int(e_new.argmin()); r, c = divmod(flat, e_new.shape[1])
        if float(e_new[r, c]) < best_e - 1e-12:
            best_e = float(e_new[r, c])
            A = torch.tensor(sorted([j for j in A.tolist() if j != int(A[r])] + [int(cand[c])]),
                             device=p.device)
            n += 1
        else:
            break                                              # 1-swap-stable: no improving swap
    return A, best_e, n


def tail_effective_rank(p: Tensor, v: Tensor, s: int, mu: Tensor) -> float:
    """The headroom criterion: effective rank of the
    dropped-tail deviation covariance Sigma_tail = (1/mbar) sum_{j not in A*} p_j d_j d_j^T,
    r_eff = tr(Sigma_tail)/lambda_max in [1, d]. Low r_eff => the tail pulls mu in few directions,
    so a few balancing atoms can cancel it (headroom); high r_eff => hard to balance (top-mass
    near-optimal). O(N d^2), no binom(N,s) search."""
    A = topmass_subset(p, s)
    N = p.numel()
    mask = torch.zeros(N, dtype=torch.bool, device=p.device); mask[A] = True
    tail = torch.nonzero(~mask, as_tuple=False).flatten()
    mbar = float(1.0 - p[A].sum())
    if tail.numel() == 0 or mbar <= 1e-12:
        return 1.0
    dv = v[tail] - mu                                          # (t,d)
    Sigma = torch.einsum("t,ti,tj->ij", p[tail], dv, dv) / mbar  # (d,d)
    tr = float(torch.diagonal(Sigma).sum())
    lam = float(torch.linalg.eigvalsh(Sigma)[-1])             # largest eigenvalue
    return tr / max(lam, 1e-30)


# ---------------------------------------------------------------------------
# Per-instance evaluation
# ---------------------------------------------------------------------------


def evaluate_instance(p: Tensor, v: Tensor, s: int, cfg: OracleConfig,
                      k_row: Optional[Tensor] = None,
                      needle_keys: Optional[list] = None) -> Dict[str, float]:
    """All quantities for one (p, v) instance at budget s -> a flat dict of floats.

    kappa = es(A*)/ES is the top-mass gap (§2). pi = ES/EF is the
    forced-weight penalty (App. B.3). es_fw / es_lev are the geometric selectors scored under
    forced weights (Table 5). es_exact flags whether ES was exact.

    ``needle_keys`` (task-structured-context runs only): global token positions of the retrieval-critical
    keys. When given, three needle-anatomy fields are appended (n_needle_keys / needle_in_mass /
    needle_in_aes), computed over the keys in the causal prefix (j <= row, i.e. j < p.numel()) against
    the top-mass set A* and the ES-argmin subset A_es. Left ABSENT when None (default), so a non-taskctx
    record keeps the base schema unchanged."""
    p = p.double(); v = v.double()
    mu = mean_mu(p, v)
    Astar = topmass_subset(p, s)
    es_mass = es(p, v, Astar, mu)
    ES, A_es, info = es_oracle(p, v, s, mu, cfg)
    EF, _ = ef_benchmark(v, s, mu)
    A_fw = geom_subset_fw(v, p, s, mu)
    es_fw = es(p, v, A_fw, mu)                                  # free-weight optimum, forced weights
    # the cheap balancing rule (over the oracle's pool, so es_bal >= ES => kappa_bal >= 1) and the
    # O(Nd^2) headroom score r_eff (the spectral alternative to the dropped mass, App. B.6).
    pool_bal = candidate_pool(p, v, s, mu, int(info["n_chall"]))
    A_bal, es_bal, n_swaps = balancing_subset(p, v, s, mu, pool_bal, cfg.max_swaps)
    r_eff = tail_effective_rank(p, v, s, mu)
    A_mvn = massplusnorm_subset(p, v, s, cfg.outlier_alpha)     # the held-out-loss "mass + top-||v||" baseline
    es_mvn = es(p, v, A_mvn, mu)

    rec = {
        "s": int(s),
        "N": int(p.numel()),
        "es_mass": es_mass,
        "ES": ES,
        "EF": EF,
        "es_fw": es_fw,
        "es_bal": es_bal,
        "es_massvnorm": es_mvn,                                 # held-out-loss baseline: mass + top-||v|| outliers
        "massvnorm_over_mass": es_mvn / es_mass if es_mass > 0 else float("nan"),  # <1: it helps recon
        "kappa": es_mass / ES if ES > 0 else float("inf"),
        "kappa_bal": es_bal / ES if ES > 0 else float("inf"),   # in [1,kappa]; ~1: balancing reaches the optimum
        "bal_over_mass": es_bal / es_mass if es_mass > 0 else float("nan"),  # <=1: balancing's gain
        "n_swaps": float(n_swaps),
        "r_eff": r_eff,                                          # headroom score (low => headroom)
        "pi": ES / EF if EF > 1e-12 else float("inf"),
        "fw_over_mass": es_fw / es_mass if es_mass > 0 else float("nan"),
        "dropped_mass": dropped_mass(p, Astar),
        "D": radius_D(v, mu),
        "sigma": variance_sigma2(p, v, mu) ** 0.5,
        "phi_tail": phi_tail(p, v, s, mu),
        "phi_mass_disp": phi_mass_dispersion(p, v, s, mu),
        "nonmass_wins": float(ES <= cfg.win_tol * es_mass),     # some pool subset beats mass by >=10%
        "es_exact": float(info["method"] == "exact"),
        "n_chall": info["n_chall"],
    }
    if k_row is not None:
        A_lev = leverage_subset(k_row.double(), s, cfg.ridge_alpha)
        rec["es_lev"] = es(p, v, A_lev, mu)
        rec["lev_over_mass"] = rec["es_lev"] / es_mass if es_mass > 0 else float("nan")
    # rho_es: mass ratio of the ES-optimal subset to the top-mass subset, p(A_es)/p(A*_s). >1 the
    # oracle's optimum keeps MORE mass than top-mass; <1 it trades mass for balance. Appended last so
    # every existing field keeps its value and position (A_es, Astar, p already computed above).
    p_astar = float(p[Astar].sum())
    rec["rho_es"] = float(p[A_es].sum() / p_astar) if p_astar > 0 else 0.0
    # task-context needle anatomy (taskctx only): |needle keys in context|, and how many the top-mass set A* and
    # the ES-argmin subset A_es retain. Restricted to j < p.numel() (== j <= row); sentinel 0s when no
    # needle key lies in the causal prefix. Appended last, guarded, so the non-taskctx schema is unchanged.
    if needle_keys is not None:
        n = p.numel()
        nk = [int(j) for j in needle_keys if 0 <= int(j) < n]
        a_set = set(Astar.tolist())
        e_set = set(A_es.tolist())
        rec["n_needle_keys"] = int(len(nk))
        rec["needle_in_mass"] = int(sum(1 for j in nk if j in a_set))
        rec["needle_in_aes"] = int(sum(1 for j in nk if j in e_set))
    return rec


__all__ = [
    "OracleConfig", "candidate_pool", "es_oracle", "ef_benchmark",
    "geom_subset_fw", "leverage_subset", "massplusnorm_subset", "balancing_subset",
    "tail_effective_rank", "evaluate_instance",
]
