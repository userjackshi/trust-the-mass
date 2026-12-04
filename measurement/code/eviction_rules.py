"""Deployed-selector library of the selector audit (§2, "Deployed selectors and loss"; App. C).

Each of the field's training-free KV-eviction / sparse-attention methods becomes a **subset
rule** ``A ⊆ {0..i}``, ``|A| ≤ s`` over one already-captured measurement instance (query row ``i``:
``p = P[i, :i+1]``, ``v = V[:i+1]``, keys ``K``). The forced-weight error of every method's
subset is scored by the SAME oracle primitive ``metrics.es(p, v, A, mu)`` used for ES(s),
so the ratios ``es(A_method) / ES`` are internally consistent and the map (Figure 3)
predicts each method's failure locus.

Method → paper (arXiv) map:
  * **TOVA**       arXiv:2401.06104 -- per-query ≡ top-mass (identity, no duplicate field); the
                   cache-faithful reading ``sequential_evict(..., 'tova')`` evicts the current
                   query's argmin-attention survivor.
  * **H2O**        arXiv:2306.14048 -- heavy:recent = 1:1, r = floor(s/2). Per-query = recent ∪
                   top-(s-r) accumulated column mass; cache-faithful = accumulated-score eviction.
  * **SnapKV**     arXiv:2404.14469 -- observation-window pooled attention; window w(s), pooled
                   prefix score, window ∪ top-(s-w). See POOLING NOTE below.
  * **Quest**      arXiv:2406.10774 -- query-aware page selection by the per-dim corner bound of
                   each page's key box, trimmed to exactly ``s`` by the exact per-key logit q·k.
  * **StreamingLLM** arXiv:2309.17453 -- sinks ∪ recency; the mass-free *positional control*
                   (the selector-panel analogue of the ``-r_eff`` spectral control, which does not
                   outperform bar_m_s, App. B.6 "Absolute forms").
  * **Ada-KV** arXiv:2407.11550 / **PyramidKV** arXiv:2406.02069 enter as cross-head budget allocators,
                   pure post-processing over the selector audit's per-cell medians (done at analysis time, not here).

EXACTNESS IDENTITY (the reason the sequential cache-faithful sims are exact).
  For any subset ``A`` the deployed operator renormalises the kept probabilities:
  ``m_A = Σ_{j∈A} (p_j / Σ_{k∈A} p_k) v_j``. Since ``p_j = softmax(ℓ)_j = e^{ℓ_j}/Σ_k e^{ℓ_k}``,
  ``p_j / Σ_{k∈A} p_k = e^{ℓ_j} / Σ_{k∈A} e^{ℓ_k} = softmax(ℓ|_A)_j`` -- i.e. **the survivor-
  renormalised restriction of the full softmax row equals the softmax over the survivors' logits**.
  So a sequential simulator that renormalises row ``t`` over the current survivor set ``S`` accumulates
  *exactly* the attention the model would have produced attending only to ``S`` -- no re-forward, no
  approximation. This makes ``es_tova_cf`` / ``es_h2o_cf`` cache-faithful and exact (cache-faithful:
  one kept set serves all future queries, the harder uniform-over-queries reading of §2).

POOLING NOTE (released SnapKV default vs the pre-registered choice; verified via
  the released source https://github.com/FasterDecoding/SnapKV, ``snapkv/monkeypatch/snapkv_utils.py``):
  ``SnapKVCluster.__init__(window_size=64, max_capacity_prompt=256+64, kernel_size=5, pooling='avgpool')``
  -- the *released library default is avgpool, kernel_size=5*. This module's **pre-registered default is
  max-pool, kernel 7** (stride 1, same padding), which IS the setting of SnapKV's own LongBench
  evaluation (verified: every ``experiments/LongBench/config/ablation_c*_w32_k7_maxpool.json`` in the
  released repo sets kernel_size=7, pooling=maxpool, window=32) -- i.e. the paper's reported numbers,
  not the constructor default; the ``pool`` argument (driver flag ``--snap-pool``,
  default ``max``) switches to ``avg`` and ``--snap-kernel`` sets the kernel, so ``--snap-pool avg
  --snap-kernel 5`` reproduces the released default exactly. Both branches call ``F.{max,avg}_pool1d``
  with ``padding=kernel//2, stride=1`` as SnapKV does.

Every selector returns a **sorted unique LongTensor**, ``|A| ≤ s`` (``== s`` when feasible), and
``max(A) ≤ i``; all selectors are deterministic. Budgets with ``s ≥ i+1`` are the caller's concern
(``audit_selectors.py`` skips them, following ``measure_heads`` precedent).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from metrics import dropped_mass, es, mean_mu, topmass_subset
from best_subset import OracleConfig, balancing_subset, candidate_pool, es_oracle


# ---------------------------------------------------------------------------
# Hyper-parameter rules
# ---------------------------------------------------------------------------


def snapkv_window(s: int) -> int:
    """SnapKV observation window w(s) = max(1, min(32, s//2)) (arXiv:2404.14469)."""
    return max(1, min(32, int(s) // 2))


def quest_page(s: int) -> int:
    """Quest adapted page size max(2, s//4); with n = s // page(s) pages -> exactly s keys at the
    budget grid s in {4,8,16,32} of §2 (arXiv:2406.10774)."""
    return max(2, int(s) // 4)


def streaming_sinks(s: int) -> int:
    """StreamingLLM sink count n_sink(s) = min(4, s//2) (arXiv:2309.17453)."""
    return min(4, int(s) // 2)


# ---------------------------------------------------------------------------
# TOVA (per-query) -- the top-mass identity (arXiv:2401.06104)
# ---------------------------------------------------------------------------


def tova_pq_subset(p: Tensor, s: int) -> Tensor:
    """TOVA per-query keeps the ``s`` keys of largest *current* attention P[i,j] = p_j -- which is
    exactly ``topmass_subset(p, s)`` (the identity asserted in the selector audit report, no duplicate es field).
    Implemented by an independent top-k so the report's ``tova_pq_identity`` check is a real guard."""
    s = max(1, min(int(s), p.numel()))
    return torch.topk(p, s).indices.sort().values


# ---------------------------------------------------------------------------
# H2O -- accumulated attention (arXiv:2306.14048)
# ---------------------------------------------------------------------------


def h2o_prefix(P: Tensor) -> Tensor:
    """Accumulated column mass over the query axis: prefix[t, j] = Σ_{t'≤t} P[t', j] (cumsum).
    Row ``i`` gives the H2O accumulated score c_j = Σ_{t≤i} P[t, j] for the per-query selector."""
    return P.cumsum(dim=0)


def h2o_subset(colmass: Tensor, i: int, s: int) -> Tensor:
    """H2O per-query subset: recent {i-r+1..i} ∪ top-(s-r) accumulated column mass over j ∉ recent,
    r = floor(s/2) (heavy:recent = 1:1). ``colmass`` = c = Σ_{t≤i} P[t, ·] (>= i+1 long)."""
    i = int(i)
    r = max(0, min(int(s) // 2, s))
    n_heavy = s - r
    recent = torch.arange(max(0, i - r + 1), i + 1, device=colmass.device)
    prefix_len = i - r + 1                                   # keys [0 .. i-r]
    if n_heavy <= 0 or prefix_len <= 0:
        return torch.unique(recent).sort().values
    c = colmass[:prefix_len]
    heavy = torch.topk(c, min(n_heavy, prefix_len)).indices
    return torch.unique(torch.cat([heavy, recent])).sort().values


# ---------------------------------------------------------------------------
# SnapKV -- observation-window pooled attention (arXiv:2404.14469)
# ---------------------------------------------------------------------------


def snapkv_scores(P_obs: Tensor, kernel: int = 7, pool: str = "max") -> Tensor:
    """Pooled prefix score: pool1d( Σ_{t∈obs} P[t, j] ) over the key axis. ``P_obs`` is the
    observation-window rows restricted to the prefix keys, shape (w, L) -> (L,) pooled scores.
    ``pool`` in {'max','avg'}, stride 1, same padding (kernel//2) -- as F.{max,avg}_pool1d in SnapKV."""
    colsum = P_obs.sum(0).float()                           # (L,)  Σ over the window queries
    kernel = int(kernel)
    if kernel <= 1 or colsum.numel() == 0:
        return colsum
    pad = kernel // 2
    x = colsum.view(1, 1, -1)
    if pool == "max":
        y = F.max_pool1d(x, kernel_size=kernel, stride=1, padding=pad)
    elif pool == "avg":
        y = F.avg_pool1d(x, kernel_size=kernel, stride=1, padding=pad)  # SnapKV default kwargs
    else:
        raise ValueError(f"snapkv pool must be 'max' or 'avg', got {pool!r}")
    return y.view(-1)[:colsum.numel()]


def snapkv_subset(P: Tensor, i: int, s: int, kernel: int = 7, pool: str = "max") -> Tensor:
    """SnapKV per-query subset: window {i-w+1..i} (always kept) ∪ top-(s-w) prefix keys j ≤ i-w by
    the pooled observation-window score, w = snapkv_window(s). ``P`` is the full (N,N) head matrix."""
    i = int(i)
    w = snapkv_window(s)
    start = max(0, i - w + 1)
    window = torch.arange(start, i + 1, device=P.device)
    prefix_len = start                                      # keys [0 .. start-1] are the prefix
    n_extra = min(s - window.numel(), prefix_len)
    if n_extra <= 0 or prefix_len <= 0:
        return torch.unique(window).sort().values
    obs = P[start:i + 1, :prefix_len]                       # (w, prefix_len)
    scores = snapkv_scores(obs, kernel=kernel, pool=pool)   # (prefix_len,)
    heavy = torch.topk(scores, n_extra).indices
    return torch.unique(torch.cat([heavy, window])).sort().values


# ---------------------------------------------------------------------------
# StreamingLLM -- sinks + recency, the positional control (arXiv:2309.17453)
# ---------------------------------------------------------------------------


def streaming_subset(i: int, s: int) -> Tensor:
    """StreamingLLM: {0..n_sink-1} ∪ {i-(s-n_sink)+1..i}, n_sink = streaming_sinks(s). Positional,
    mass-free -- identical in both readings. s=4 -> 2 sinks + 2 recent."""
    i = int(i)
    n_sink = min(streaming_sinks(s), i + 1)
    n_rec = s - n_sink
    sinks = torch.arange(0, n_sink)
    recent = torch.arange(max(0, i - n_rec + 1), i + 1) if n_rec > 0 else torch.arange(0, 0)
    return torch.unique(torch.cat([sinks, recent])).sort().values


# ---------------------------------------------------------------------------
# Quest -- query-aware page selection with per-dim corner bound (arXiv:2406.10774)
# ---------------------------------------------------------------------------


def _page_ranges(n_keys: int, page: int) -> List[Tuple[int, int]]:
    n_pages = (n_keys + page - 1) // page
    return [(pg * page, min((pg + 1) * page, n_keys)) for pg in range(n_pages)]


def quest_corners(K_eff: Tensor, page: int) -> Tensor:
    """Per-page key box: corners[pg] = (min_d, max_d) over the page's post-RoPE/post-norm keys.
    ``K_eff`` (n_keys, hd) already truncated to the causal prefix [0..i] -> (n_pages, 2, hd)."""
    n_keys, hd = K_eff.shape
    page = int(page)
    n_full = n_keys // page
    rem = n_keys - n_full * page
    mins: List[Tensor] = []
    maxs: List[Tensor] = []
    if n_full > 0:
        full = K_eff[:n_full * page].view(n_full, page, hd)
        mins.append(full.min(dim=1).values)
        maxs.append(full.max(dim=1).values)
    if rem > 0:
        last = K_eff[n_full * page:]
        mins.append(last.min(dim=0).values.view(1, hd))
        maxs.append(last.max(dim=0).values.view(1, hd))
    mn = torch.cat(mins, dim=0)
    mx = torch.cat(maxs, dim=0)
    return torch.stack([mn, mx], dim=1)                     # (n_pages, 2, hd)


def _corner_scores(q: Tensor, corners: Tensor) -> Tensor:
    """Quest page score Σ_d max(q_d·min_d, q_d·max_d) -- an upper bound on max_{k in box} q·k."""
    qc = q.view(1, 1, -1) * corners                         # (n_pages, 2, hd)
    return qc.max(dim=1).values.sum(-1)                     # (n_pages,)


def _quest_select(page_scores: Tensor, key_scores: Tensor, n_keys: int, s: int, page: int,
                  device) -> Tensor:
    """Shared page machinery: force-select the page containing i, add the top-scoring pages to n =
    s//page total, gather their keys, top up from the next-ranked page if the causal-truncated last
    page left < s, then trim to EXACTLY s by ``key_scores`` (exact logit for quest, mass for oracle)."""
    ranges = _page_ranges(n_keys, page)
    n_pages = len(ranges)
    page_of_i = n_pages - 1                                 # last page holds key i (always selected)
    n_sel = max(1, int(s) // int(page))
    order = torch.argsort(page_scores, descending=True).tolist()
    selected = [page_of_i]
    for pg in order:
        if len(selected) >= n_sel:
            break
        if pg != page_of_i:
            selected.append(pg)
    sel_set = set(selected)

    def _keys_of(pgs):
        return torch.cat([torch.arange(ranges[pg][0], ranges[pg][1], device=device) for pg in pgs])

    keys = _keys_of(selected)
    if keys.numel() < s:                                    # causal truncation deficit -> top up
        for pg in order:
            if pg not in sel_set:
                sel_set.add(pg)
                keys = torch.cat([keys, torch.arange(ranges[pg][0], ranges[pg][1], device=device)])
                if keys.numel() >= s:
                    break
    keys = torch.unique(keys)
    if keys.numel() > s:                                    # trim to exactly s by the per-key score
        ks = key_scores[keys]
        keep = torch.topk(ks, int(s)).indices
        keys = keys[keep]
    return torch.unique(keys).sort().values


def quest_subset(q_i: Tensor, corners: Tensor, k_eff: Tensor, i: int, s: int, page: int) -> Tensor:
    """Quest per-query native subset (arXiv:2406.10774). ``q_i`` (hd,) post-RoPE/post-norm query,
    ``corners`` = quest_corners(K_eff[:i+1], page), ``k_eff`` the post-RoPE/post-norm keys. Page
    score = corner bound; final trim to exactly s uses the exact per-key logit q·k_j."""
    n_keys = int(i) + 1
    q = q_i.float()
    K = k_eff[:n_keys].float()
    page_scores = _corner_scores(q, corners)
    key_scores = (K * q).sum(-1)                            # exact logits q·k_j (scaling monotone)
    return _quest_select(page_scores, key_scores, n_keys, s, page, q.device)


def quest_oracle_subset(p: Tensor, i: int, s: int, page: int) -> Tensor:
    """Quest diagnostic (needs only p): page score = max_{j∈page∩[0,i]} p_j; trim by p_j. Separates
    the page-granularity cost from the corner-bound cost."""
    n_keys = int(i) + 1
    pp = p[:n_keys].float()
    page = int(page)
    n_full = n_keys // page
    rem = n_keys - n_full * page
    parts: List[Tensor] = []
    if n_full > 0:
        parts.append(pp[:n_full * page].view(n_full, page).max(dim=1).values)
    if rem > 0:
        parts.append(pp[n_full * page:].max().view(1))
    page_scores = torch.cat(parts, dim=0)
    return _quest_select(page_scores, pp, n_keys, s, page, p.device)


# ---------------------------------------------------------------------------
# Cache-faithful sequential simulators (TOVA / H2O eviction) -- one sim per (P, s, rule)
# ---------------------------------------------------------------------------


def sequential_evict(P: Tensor, s: int, rule: str, rows, r_recent: Optional[int] = None
                     ) -> Dict[int, Tensor]:
    """ONE cache-faithful eviction simulation over query axis t=0..max(rows); returns the kept set at
    each requested row -> {row: sorted LongTensor}. Serves all sampled rows of a (head, s, rule).

    rule='tova' (arXiv:2401.06104): insert key t; if |S|>s evict argmin_{j∈S} P[t, j] (current
      query's attention to survivors). No recency protection.
    rule='h2o'  (arXiv:2306.14048): insert key t; acc_j += survivor-RENORMALISED row t (exact per the
      module identity); if |S|>s evict argmin acc among survivors EXCLUDING the r most recent surviving
      (r = r_recent, default floor(s/2)) -- H2O's heavy:recent protection.

    Efficient: survivors held as a compact ascending LongTensor (≤ s+1); every step is O(s) vectorised
    gather/argmin/scatter (no per-step python loop over keys). Survivors stay index-sorted, so the last
    r entries are the r most recent."""
    N = P.shape[0]
    rows_set = set(int(r) for r in rows)
    max_row = max(rows_set)
    s = int(s)
    r = (s // 2 if r_recent is None else int(r_recent)) if rule == "h2o" else 0
    device = P.device
    surv = torch.empty(0, dtype=torch.long, device=device)
    acc = torch.zeros(N, dtype=torch.float32, device=device) if rule == "h2o" else None
    out: Dict[int, Tensor] = {}
    tiny = torch.finfo(torch.float32).tiny
    for t in range(max_row + 1):
        surv = torch.cat([surv, torch.tensor([t], dtype=torch.long, device=device)])
        if rule == "h2o":
            row = P[t, surv].float()                        # (|S|,) attention of query t to survivors
            acc[surv] += row / row.sum().clamp_min(tiny)    # survivor-renormalised (exact identity)
        if surv.numel() > s:
            if rule == "tova":
                scores = P[t, surv].float().clone()
            else:                                           # h2o
                scores = acc[surv].clone()
                if r > 0:
                    scores[-r:] = float("inf")              # protect the r most recent survivors
            j_local = int(scores.argmin())
            surv = torch.cat([surv[:j_local], surv[j_local + 1:]])
        if t in rows_set:
            out[t] = surv.clone()                           # already ascending
    return out


# ---------------------------------------------------------------------------
# Per-instance method-subset builder + the selector audit evaluation (SLIM record)
# ---------------------------------------------------------------------------


def build_method_subsets(P: Tensor, i: int, s: int, q_i: Tensor, K_head: Tensor, colmass_i: Tensor,
                         tova_cf: Tensor, h2o_cf: Tensor, snapkv_prev: Optional[Tensor],
                         *, kernel: int = 7, pool: str = "max") -> Dict[str, Optional[Tensor]]:
    """All method subsets for one instance (row i, budget s) -> {name: LongTensor | None}.
    ``None`` fields (snapkv_cf at the first sampled row, quest_p16 off its {16,32} budgets) are
    omitted from the record by ``evaluate_selectors``. ``P`` full (N,N) head matrix; ``q_i`` (hd,) post-
    RoPE/post-norm query; ``K_head`` (N, hd) post-RoPE/post-norm kv-head keys; ``colmass_i`` = the
    H2O accumulated column mass row; ``tova_cf``/``h2o_cf`` the sequential_evict kept sets at row i."""
    i = int(i)
    page = quest_page(s)
    corners = quest_corners(K_head[:i + 1], page)
    subsets: Dict[str, Optional[Tensor]] = {
        "snapkv": snapkv_subset(P, i, s, kernel=kernel, pool=pool),
        "snapkv_cf": snapkv_prev,                           # previous sampled row's pq set (staleness)
        "h2o": h2o_subset(colmass_i, i, s),
        "h2o_cf": h2o_cf,
        "tova_cf": tova_cf,
        "quest": quest_subset(q_i, corners, K_head, i, s, page),
        "quest_p16": None,
        "quest_oracle": quest_oracle_subset(P[i, :i + 1], i, s, page),
        "streaming": streaming_subset(i, s),
    }
    if s in (16, 32):                                       # canonical page-16 Quest variant
        corners16 = quest_corners(K_head[:i + 1], 16)
        subsets["quest_p16"] = quest_subset(q_i, corners16, K_head, i, s, 16)
    return subsets


def evaluate_selectors(p: Tensor, v: Tensor, s: int, oracle_cfg: OracleConfig,
                 subsets: Dict[str, Optional[Tensor]]) -> Dict[str, float]:
    """One SLIM selector-audit record for instance (p, v) at budget s. Oracle path (float64, EXACTLY the measurement's):
    es_mass = es(A*), ES (es_oracle), es_bal (candidate_pool + balancing_subset), dropped_mass,
    nonmass_wins, es_exact. Then es_<name> = es(p, v, A_name, mu) for each non-None method subset --
    the SAME es() as the oracle, so ratios are internally consistent. No EF/FW/leverage/Phi (ratios at
    analysis time). Fields: s, N, es_mass, ES, es_bal, dropped_mass, nonmass_wins, es_exact,
    es_snapkv, [es_snapkv_cf], es_h2o, es_h2o_cf, es_tova_cf, es_quest, [es_quest_p16],
    es_quest_oracle, es_streaming."""
    p = p.double()
    v = v.double()
    mu = mean_mu(p, v)
    Astar = topmass_subset(p, s)
    es_mass = es(p, v, Astar, mu)
    ES, _A_es, info = es_oracle(p, v, s, mu, oracle_cfg)
    pool_bal = candidate_pool(p, v, s, mu, int(info["n_chall"]))
    _A_bal, es_bal, _n = balancing_subset(p, v, s, mu, pool_bal, oracle_cfg.max_swaps)
    rec: Dict[str, float] = {
        "s": int(s),
        "N": int(p.numel()),
        "es_mass": es_mass,
        "ES": ES,
        "es_bal": es_bal,
        "dropped_mass": dropped_mass(p, Astar),
        "nonmass_wins": float(ES <= oracle_cfg.win_tol * es_mass),
        "es_exact": float(info["method"] == "exact"),
    }
    for name, A in subsets.items():
        if A is None:
            continue
        rec["es_" + name] = es(p, v, A.to(torch.long), mu)
    return rec


__all__ = [
    "snapkv_window", "quest_page", "streaming_sinks",
    "tova_pq_subset", "h2o_prefix", "h2o_subset",
    "snapkv_scores", "snapkv_subset", "streaming_subset",
    "quest_corners", "quest_subset", "quest_oracle_subset",
    "sequential_evict", "build_method_subsets", "evaluate_selectors",
]
