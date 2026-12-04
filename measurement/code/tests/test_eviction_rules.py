"""CPU tests for the deployed selectors of the selector audit (eviction_rules.py).

Pins the pre-registered method definitions: budget/causality/
sorted-unique contract on every selector; TOVA per-query ≡ top-mass; StreamingLLM layout (incl.
s=4 -> 2 sinks + 2 recent); H2O vs brute-force accumulated column mass; SnapKV window-kept + pooling
vs hand-rolled; Quest corner bound >= exact page max and exact-s trim; Quest-oracle; and the cache-
faithful sequential_evict against a slow reference (renormalisation-exactness + H2O recency), plus
the softmax-restriction identity the module relies on.
"""

import math

import torch

from metrics import topmass_subset
from eviction_rules import (
    _corner_scores, _page_ranges, build_method_subsets, h2o_prefix, h2o_subset, quest_corners,
    quest_oracle_subset, quest_page, quest_subset, sequential_evict, snapkv_scores, snapkv_subset,
    snapkv_window, streaming_sinks, streaming_subset, tova_pq_subset,
)

BUDGETS = (4, 8, 16, 32)


def _rand_head(N, d, seed=0):
    """A synthetic (P, V, K, Q) head: P is a causal row-softmax matrix; V/K/Q random."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(N, N, generator=g)
    mask = torch.tril(torch.ones(N, N, dtype=torch.bool))
    P = torch.softmax(logits.masked_fill(~mask, float("-inf")), dim=-1)
    V = torch.randn(N, d, generator=g)
    K = torch.randn(N, d, generator=g)
    Q = torch.randn(N, d, generator=g)
    return P, V, K, Q


def _all_subsets_at(P, K, Q, i, s):
    """Every method subset at (row i, budget s), for the contract checks."""
    p = P[i, : i + 1]
    colmass = h2o_prefix(P)[i]
    page = quest_page(s)
    corners = quest_corners(K[: i + 1], page)
    subs = {
        "snapkv": snapkv_subset(P, i, s),
        "h2o": h2o_subset(colmass, i, s),
        "streaming": streaming_subset(i, s),
        "tova_pq": tova_pq_subset(p, s),
        "quest": quest_subset(Q[i], corners, K, i, s, page),
        "quest_oracle": quest_oracle_subset(p, i, s, page),
        "tova_cf": sequential_evict(P, s, "tova", [i])[i],
        "h2o_cf": sequential_evict(P, s, "h2o", [i], r_recent=s // 2)[i],
    }
    if s in (16, 32):
        c16 = quest_corners(K[: i + 1], 16)
        subs["quest_p16"] = quest_subset(Q[i], c16, K, i, s, 16)
    return subs


def test_contract_budget_causal_sorted():
    """|A| == s (feasible), sorted-unique LongTensor, max(A) <= i, for every selector and budget."""
    P, V, K, Q = _rand_head(72, 8, seed=1)
    i = 60
    for s in BUDGETS:
        for name, A in _all_subsets_at(P, K, Q, i, s).items():
            assert A.dtype == torch.long, name
            assert torch.equal(A, A.sort().values), name           # sorted
            assert A.unique().numel() == A.numel(), name           # unique
            assert A.numel() <= s, name
            assert A.numel() == s, name                            # feasible: exactly s
            assert int(A.max()) <= i, name                         # causal


def test_tova_pq_is_topmass():
    P, V, K, Q = _rand_head(64, 4, seed=2)
    for i in (30, 50):
        p = P[i, : i + 1]
        for s in BUDGETS:
            assert torch.equal(tova_pq_subset(p, s), topmass_subset(p, s))


def test_streaming_layout():
    assert streaming_sinks(4) == 2 and streaming_sinks(8) == 4 and streaming_sinks(32) == 4
    assert sorted(streaming_subset(50, 4).tolist()) == [0, 1, 49, 50]     # 2 sinks + 2 recent
    assert sorted(streaming_subset(50, 8).tolist()) == [0, 1, 2, 3, 47, 48, 49, 50]
    A = streaming_subset(50, 16)                                   # 4 sinks + 12 recent
    assert sorted(A.tolist()) == [0, 1, 2, 3] + list(range(39, 51))


def test_h2o_prefix_and_subset_bruteforce():
    P, V, K, Q = _rand_head(80, 4, seed=3)
    i = 60
    pref = h2o_prefix(P)
    assert torch.allclose(pref[i], P[: i + 1].sum(0), atol=1e-6)   # cumsum == brute-force colsum
    colmass = P[: i + 1].sum(0)
    for s in BUDGETS:
        r = s // 2
        recent = set(range(i - r + 1, i + 1))
        heavy = set(torch.topk(colmass[: i - r + 1], s - r).indices.tolist())
        assert set(h2o_subset(colmass, i, s).tolist()) == recent | heavy


def test_snapkv_window_kept_and_pooling():
    P, V, K, Q = _rand_head(80, 4, seed=4)
    i = 60
    for s in BUDGETS:
        w = snapkv_window(s)
        A = snapkv_subset(P, i, s)
        assert set(range(i - w + 1, i + 1)).issubset(set(A.tolist()))   # window always kept
    # pooling vs hand-rolled (max, kernel 7, pad 3) and avg (count_include_pad=True)
    w = snapkv_window(16)
    obs = P[i - w + 1: i + 1, : i - w + 1]
    colsum = obs.sum(0)
    L, k, pad = colsum.numel(), 7, 3
    padded_min = torch.cat([torch.full((pad,), float("-inf")), colsum, torch.full((pad,), float("-inf"))])
    hand_max = torch.stack([padded_min[j: j + k].max() for j in range(L)])
    assert torch.allclose(snapkv_scores(obs, 7, "max"), hand_max, atol=1e-6)
    padded0 = torch.cat([torch.zeros(pad), colsum, torch.zeros(pad)])
    hand_avg = torch.stack([padded0[j: j + k].mean() for j in range(L)])   # divide by k incl pad zeros
    assert torch.allclose(snapkv_scores(obs, 7, "avg"), hand_avg, atol=1e-6)


def test_quest_corner_bound_and_exact_trim():
    torch.manual_seed(0)
    hd, i, s = 8, 40, 8
    page = quest_page(s)
    K = torch.randn(i + 1, hd)
    q = torch.randn(hd)
    corners = quest_corners(K, page)
    page_scores = _corner_scores(q, corners)
    for pg, (a, b) in enumerate(_page_ranges(i + 1, page)):
        exact_max = (K[a:b] @ q).max()
        assert float(page_scores[pg]) >= float(exact_max) - 1e-5     # corner bound >= exact page max
    A = quest_subset(q, corners, K, i, s, page)
    assert A.numel() == s and int(A.max()) <= i                      # trimmed to exactly s


def test_quest_oracle_page_max():
    # 6 keys, page 2 -> pages [0,1],[2,3],[4,5]; mass peaks in page1 and the (forced) last page2.
    p = torch.tensor([0.05, 0.05, 0.40, 0.05, 0.05, 0.40])
    A = quest_oracle_subset(p, 5, 4, 2)                              # n_sel=2: last page + top-mass page
    assert sorted(A.tolist()) == [2, 3, 4, 5]


def _ref_sim(P, s, rule, rows, r):
    """Slow, obviously-correct reference for sequential_evict."""
    surv, acc, out = [], {}, {}
    for t in range(max(rows) + 1):
        surv.append(t)
        if rule == "h2o":
            row = P[t, surv]
            row = row / float(row.sum())
            for idx, j in enumerate(surv):
                acc[j] = acc.get(j, 0.0) + float(row[idx])
        if len(surv) > s:
            if rule == "tova":
                vals = [float(P[t, j]) for j in surv]
            else:
                prot = set(surv[-r:]) if r > 0 else set()
                vals = [math.inf if j in prot else acc[j] for j in surv]
            surv.pop(min(range(len(surv)), key=lambda x: vals[x]))
        if t in rows:
            out[t] = sorted(surv)
    return out


def test_sequential_evict_matches_reference():
    P, V, K, Q = _rand_head(64, 4, seed=7)
    rows = [20, 35, 55]
    for s in (4, 8, 16):
        for rule, r in (("tova", 0), ("h2o", s // 2)):
            got = sequential_evict(P, s, rule, rows, r_recent=(r if rule == "h2o" else None))
            ref = _ref_sim(P, s, rule, rows, r)
            for i in rows:
                assert got[i].tolist() == ref[i], (rule, s, i)
                assert got[i].numel() == min(i + 1, s)             # budget respected


def test_sequential_evict_no_resurrection():
    """Once evicted a key never returns: kept(r2) ∩ [0..r1] ⊆ kept(r1) for r1 < r2."""
    P, V, K, Q = _rand_head(64, 4, seed=8)
    rows = [20, 40, 60]
    for rule in ("tova", "h2o"):
        got = sequential_evict(P, 8, rule, rows, r_recent=4 if rule == "h2o" else None)
        for a in range(len(rows)):
            for b in range(a + 1, len(rows)):
                r1, r2 = rows[a], rows[b]
                old = set(j for j in got[r2].tolist() if j <= r1)
                assert old.issubset(set(got[r1].tolist())), (rule, r1, r2)


def test_softmax_restriction_identity():
    """The module's exactness identity: survivor-renormalised restriction == softmax over the subset."""
    torch.manual_seed(1)
    logits = torch.randn(40)
    p = torch.softmax(logits, dim=-1)
    A = torch.tensor([3, 7, 11, 19, 25])
    renorm = p[A] / p[A].sum()
    softmax_A = torch.softmax(logits[A], dim=-1)
    assert torch.allclose(renorm, softmax_A, atol=1e-6)


def test_build_method_subsets_keys_and_optional():
    """build_method_subsets emits the expected method names; quest_p16 present only at s in {16,32};
    snapkv_cf mirrors the passed previous set (None -> absent from evaluate_selectors)."""
    P, V, K, Q = _rand_head(72, 6, seed=9)
    i = 60
    colmass = h2o_prefix(P)[i]
    for s in BUDGETS:
        tova_cf = sequential_evict(P, s, "tova", [i])[i]
        h2o_cf = sequential_evict(P, s, "h2o", [i], r_recent=s // 2)[i]
        subs = build_method_subsets(P, i, s, Q[i], K, colmass, tova_cf, h2o_cf, None)
        for key in ("snapkv", "snapkv_cf", "h2o", "h2o_cf", "tova_cf", "quest",
                    "quest_p16", "quest_oracle", "streaming"):
            assert key in subs
        assert subs["snapkv_cf"] is None
        assert (subs["quest_p16"] is not None) == (s in (16, 32))
        prev = subs["snapkv"]
        subs2 = build_method_subsets(P, i, s, Q[i], K, colmass, tova_cf, h2o_cf, prev)
        assert torch.equal(subs2["snapkv_cf"], prev)
