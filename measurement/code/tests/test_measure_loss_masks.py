"""The selector-loss run's forward deployed-selector masks == the selector audit's offline subset rules, and == dense at full budget.

The downstream-forward experiment (measure_loss.py, the selector-loss run) runs a frozen LM with attention restricted to
each field method's selection rule inside a live forward pass (``sparse_attn.build_selection_mask`` /
``sparse_eager_attention_forward``). This file pins that every new method's forward keep-mask AGREES ROW-BY-
ROW with the corresponding ``eviction_rules`` offline subset on the SAME planted instance -- the
forward/offline consistency contract that lets the selector-loss run's CE numbers be read against the selector audit's es audit. It also pins: exact per-row budget & causality on every method;
the cache-faithful ``_seq_evict_mask`` == ``sequential_evict`` (both rules, the "one kept set serves
each query" reading); the Quest kwargs are plumbed (ValueError if absent); the hybrid methods are the
balancing selector on the flat cells and the base method elsewhere; s>=N full-budget dense-equivalence
(the operator == unpatched anchor, extending tests/test_sparse_attn.py); and ``_units`` rejects unknown methods.

Note (Quest & the P-trim): the forward trims Quest to exactly s by the softmax row P (strictly
monotone in the exact logit q.k within a row -- so top-k by P == top-k by q.k, as in the selector audit).
That equivalence needs P DERIVED from the same q,K, so the Quest instances here build
P = softmax(scaling * Q K^T + causal); the P-only methods may use any causal softmax P.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import sparse_attn  # noqa: E402
from sparse_attn import (  # noqa: E402
    SparseCfg, build_selection_mask, patch_eager, _apply_balancing_, _seq_evict_mask,
)
from eviction_rules import (  # noqa: E402
    h2o_prefix, h2o_subset, quest_corners, quest_page, quest_subset, sequential_evict,
    snapkv_subset, streaming_subset,
)
from config import DeployConfig  # noqa: E402
from measure_loss import _units  # noqa: E402

try:
    from transformers import AutoModelForCausalLM, Qwen2Config
except ImportError:  # pragma: no cover
    pytest.skip("transformers lacks Qwen2", allow_module_level=True)

BUDGETS = (4, 8, 16, 32)
NEW_METHODS = ("snapkv", "h2o", "quest", "streaming", "tova_cf", "h2o_cf",
            "hybrid_snapkv", "hybrid_h2o", "hybrid_quest")


# --------------------------------------------------------------------------- synthetic heads


def _rand_head(N, d, seed=0):
    """A causal (P, V) head from RANDOM logits (P decoupled from any q,K) -- for the P-only methods
    (snapkv / h2o / streaming / sequential eviction), matching tests/test_eviction_rules._rand_head."""
    g = torch.Generator().manual_seed(seed)
    tri = torch.tril(torch.ones(N, N, dtype=torch.bool))
    P = torch.softmax(torch.randn(N, N, generator=g).masked_fill(~tri, float("-inf")), dim=-1)
    V = torch.randn(N, d, generator=g)
    return P, V, tri


def _consistent_head(N, d, H, seed=0):
    """A causal head with P = softmax(scaling * Q K^T + causal) so P is strictly monotone in q.k
    within each row (the real forward) -- required for the Quest P-trim to equal the offline logit
    trim. Returns batched (1,H,...) tensors + the causal keep-mask."""
    g = torch.Generator().manual_seed(seed)
    Q = torch.randn(1, H, N, d, generator=g)
    K = torch.randn(1, H, N, d, generator=g)
    V = torch.randn(1, H, N, d, generator=g)
    tri = torch.tril(torch.ones(N, N, dtype=torch.bool))
    logits = torch.matmul(Q, K.transpose(-1, -2)) * (d ** -0.5)
    P = torch.softmax(logits.masked_fill(~tri[None, None], float("-inf")), dim=-1)
    keep = tri[None, None].expand(1, H, N, N)
    mu = torch.matmul(P, V)
    return P, V, Q, K, mu, keep


def _rowset(M, b, h, i):
    return set(M[b, h, i].nonzero().flatten().tolist())


# --------------------------------------------------------------------------- forward == offline subset


def test_perquery_masks_row_equal_offline_subsets():
    """snapkv / h2o / streaming forward masks are row-equal to snapkv_subset / h2o_subset /
    streaming_subset on random causal instances (P-only methods; any causal softmax P)."""
    N, d = 72, 8
    P, V, tri = _rand_head(N, d, seed=1)
    P4 = P.view(1, 1, N, N)
    keep = tri[None, None]
    rows = [30, 45, 60, 71]
    for s in BUDGETS:
        Msnap = build_selection_mask(P4, None, None, 0, SparseCfg(selector="snapkv", s=s), keep)
        Mh2o = build_selection_mask(P4, None, None, 0, SparseCfg(selector="h2o", s=s), keep)
        Mstr = build_selection_mask(P4, None, None, 0, SparseCfg(selector="streaming", s=s), keep)
        for i in rows:
            colmass = h2o_prefix(P)[i]
            assert _rowset(Msnap, 0, 0, i) == set(snapkv_subset(P, i, s).tolist()), ("snapkv", s, i)
            assert _rowset(Mh2o, 0, 0, i) == set(h2o_subset(colmass, i, s).tolist()), ("h2o", s, i)
            assert _rowset(Mstr, 0, 0, i) == set(streaming_subset(i, s).tolist()), ("streaming", s, i)


def test_quest_mask_row_equal_offline():
    """The query-aware Quest forward mask is row-equal to quest_subset on a q,K-consistent instance
    (P = softmax(scaling q.K)), across all budgets -- pages, corner bound, topup and P-trim."""
    N, d = 72, 8
    P, V, Q, K, mu, keep = _consistent_head(N, d, 1, seed=1)
    rows = [30, 45, 60, 71]
    for s in BUDGETS:
        pg = quest_page(s)
        Mq = build_selection_mask(P, V, mu, 0, SparseCfg(selector="quest", s=s), keep, query=Q, key=K)
        for i in rows:
            corners = quest_corners(K[0, 0, :i + 1], pg)
            want = set(quest_subset(Q[0, 0, i], corners, K[0, 0], i, s, pg).tolist())
            assert _rowset(Mq, 0, 0, i) == want, ("quest", s, i)


def test_seq_evict_mask_matches_sequential_evict():
    """_seq_evict_mask row t == sequential_evict kept set at row t, for BOTH rules on the same P (the
    forward/offline cache-faithful pin). Budget respected each row."""
    N, d = 64, 4
    P, V, tri = _rand_head(N, d, seed=7)
    P4 = P.view(1, 1, N, N)
    keep = tri[None, None]
    rows = [20, 35, 55, 63]
    for s in (4, 8, 16):
        Mt = _seq_evict_mask(P4, s, "tova", keep)
        Mh = _seq_evict_mask(P4, s, "h2o", keep, r_recent=s // 2)
        ref_t = sequential_evict(P, s, "tova", rows)
        ref_h = sequential_evict(P, s, "h2o", rows, r_recent=s // 2)
        for i in rows:
            assert _rowset(Mt, 0, 0, i) == set(ref_t[i].tolist()), ("tova", s, i)
            assert _rowset(Mh, 0, 0, i) == set(ref_h[i].tolist()), ("h2o", s, i)
            assert int(Mt[0, 0, i].sum()) == min(i + 1, s)
            assert int(Mh[0, 0, i].sum()) == min(i + 1, s)


def test_seq_evict_mask_via_build_selection_mask():
    """tova_cf / h2o_cf reach _seq_evict_mask through build_selection_mask with the imported r rule."""
    N, d = 48, 4
    P, V, tri = _rand_head(N, d, seed=11)
    P4 = P.view(1, 1, N, N)
    keep = tri[None, None]
    s = 8
    Mt = build_selection_mask(P4, None, None, 0, SparseCfg(selector="tova_cf", s=s), keep)
    Mh = build_selection_mask(P4, None, None, 0, SparseCfg(selector="h2o_cf", s=s), keep)
    ref_t = sequential_evict(P, s, "tova", [40])[40]
    ref_h = sequential_evict(P, s, "h2o", [40], r_recent=4)[40]
    assert _rowset(Mt, 0, 0, 40) == set(ref_t.tolist())
    assert _rowset(Mh, 0, 0, 40) == set(ref_h.tolist())


# --------------------------------------------------------------------------- budget / causality


def test_budget_and_keepable_every_method():
    """Every new method: exactly s keys per scored row where feasible (|valid| > s), never a future key."""
    N, d, H = 40, 8, 2
    P, V, Q, K, mu, keep = _consistent_head(N, d, H, seed=5)
    rows = [20, 30, 39]
    for s in (4, 8, 16):
        for method in NEW_METHODS:
            cfg = SparseCfg(selector=method, s=s, pool_c=8, pool_t=8, max_swaps=6,
                            flat_cells={0: {0}} if method.startswith("hybrid_") else {})
            M = build_selection_mask(P, V, mu, 0, cfg, keep, query=Q, key=K)
            for h in range(H):
                for i in rows:
                    row = M[0, h, i]
                    exp = s if i + 1 > s else i + 1
                    assert int(row.sum()) == exp, (method, s, h, i, int(row.sum()))
                    assert int(row.nonzero().max()) <= i, (method, "causal", s, h, i)


def test_quest_requires_query_and_key():
    """The Quest mask must be given the post-RoPE query & key; build_selection_mask raises otherwise."""
    N, d = 16, 4
    P, V, Q, K, mu, keep = _consistent_head(N, d, 1, seed=2)
    with pytest.raises(ValueError):
        build_selection_mask(P, V, mu, 0, SparseCfg(selector="quest", s=4), keep)  # no query/key
    with pytest.raises(ValueError):
        build_selection_mask(P, V, mu, 0, SparseCfg(selector="hybrid_quest", s=4, flat_cells={}),
                             keep, query=Q)  # key missing


# --------------------------------------------------------------------------- hybrid structure


def test_hybrid_is_balancing_on_flat_base_elsewhere():
    """hybrid_<base> == the balancing selector (top-mass seeded, reused unmodified) on the flat cells,
    and == the base method's mask on every other head -- for base in {snapkv, h2o, quest}."""
    N, d, H, s = 24, 8, 2, 8
    P, V, Q, K, mu, keep = _consistent_head(N, d, H, seed=3)
    common = dict(s=s, pool_c=8, pool_t=8, max_swaps=6)
    for base in ("snapkv", "h2o", "quest"):
        MH = build_selection_mask(P, V, mu, 0, SparseCfg(selector=f"hybrid_{base}", flat_cells={0: {0}},
                                                         **common), keep, query=Q, key=K)
        MB = build_selection_mask(P, V, mu, 0, SparseCfg(selector=base, **common), keep, query=Q, key=K)
        MBAL = build_selection_mask(P, V, mu, 0, SparseCfg(selector="balancing", **common), keep,
                                    query=Q, key=K)
        assert torch.equal(MH[0, 0], MBAL[0, 0]), (base, "flat head != balancing")
        assert torch.equal(MH[0, 1], MB[0, 1]), (base, "non-flat head != base")
        assert not torch.equal(MBAL[0, 0], MB[0, 0]), (base, "vacuous: balancing did not change base")
        # empty flat map -> hybrid is exactly the base method everywhere
        MH0 = build_selection_mask(P, V, mu, 0, SparseCfg(selector=f"hybrid_{base}", flat_cells={},
                                                          **common), keep, query=Q, key=K)
        assert torch.equal(MH0, MB), (base, "empty-map hybrid != base")


def test_hybrid_base_manual_apply_balancing():
    """Structural pin: hybrid == base mask with _apply_balancing_ applied in place on the flat heads."""
    N, d, H, s = 20, 8, 2, 8
    P, V, Q, K, mu, keep = _consistent_head(N, d, H, seed=8)
    cfg = SparseCfg(selector="hybrid_h2o", s=s, pool_c=8, pool_t=8, max_swaps=6, flat_cells={0: {1}})
    MH = build_selection_mask(P, V, mu, 0, cfg, keep, query=Q, key=K)
    MB = build_selection_mask(P, V, mu, 0, SparseCfg(selector="h2o", s=s), keep)
    MB_bal = MB.clone()
    _apply_balancing_(MB_bal, P, V, mu, 0, cfg, keep, [1])       # apply balancing on flat head 1
    assert torch.equal(MH, MB_bal)


# --------------------------------------------------------------------------- model-level dense-equiv


HQ, HKV, HD, LAYERS = 4, 2, 16, 2
NT = 64


def _tiny_eager():
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=HQ * HD, intermediate_size=64, num_hidden_layers=LAYERS,
        num_attention_heads=HQ, num_key_value_heads=HKV, max_position_embeddings=128,
        rope_theta=10_000.0, attention_dropout=0.0, use_sliding_window=False, tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").float().eval()
    if hasattr(m, "set_attn_implementation"):
        m.set_attn_implementation("eager")
    return m


def test_full_budget_dense_equivalence_every_method():
    """At s >= context every new method keeps all valid keys, so the patched forward reproduces the
    unpatched logits (extends tests/test_sparse_attn.py's operator == dense anchor to the selector-loss run's methods; catches
    mask / renormalise / GQA / query-key-threading errors)."""
    m = _tiny_eager()
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (NT,)).unsqueeze(0)
    with torch.no_grad():
        ref = m(input_ids=ids, use_cache=False).logits
    with patch_eager(m):
        for method in NEW_METHODS:
            sparse_attn._SPARSE.cfg = SparseCfg(selector=method, s=NT)     # budget >= context -> dense
            sparse_attn._SPARSE.reset()
            with torch.no_grad():
                out = m(input_ids=ids, use_cache=False).logits
            assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4), (method, float((out - ref).abs().max()))
    sparse_attn._SPARSE.cfg = None


def test_sparse_method_changes_logits():
    """A small budget on a selector-loss method must actually change the logits (sparsification bites)."""
    m = _tiny_eager()
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (NT,)).unsqueeze(0)
    with torch.no_grad():
        ref = m(input_ids=ids, use_cache=False).logits
    with patch_eager(m):
        sparse_attn._SPARSE.cfg = SparseCfg(selector="quest", s=4, min_ctx=8)
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            out = m(input_ids=ids, use_cache=False).logits
        assert not torch.allclose(out, ref, atol=1e-3)
    sparse_attn._SPARSE.cfg = None


# --------------------------------------------------------------------------- driver units guard


def test_units_maps_selector_methods_and_rejects_unknown():
    cfg = DeployConfig(methods=["topmass", "snapkv", "h2o", "quest", "streaming", "tova_cf", "h2o_cf",
                             "hybrid_snapkv", "hybrid_h2o", "hybrid_quest"],
                       budgets=[8], method_budgets=[8, 16, 32], cf_budgets=[8], hybrid_budgets=[8])
    units = _units(cfg)
    assert len(units) == 1 + 4 * 3 + 2 + 3                       # topmass + 4 methods + 2 cf + 3 hybrid
    assert ("snapkv", 16) in units and ("tova_cf", 8) in units and ("hybrid_quest", 8) in units
    with pytest.raises(ValueError):
        _units(DeployConfig(methods=["definitely_not_a_method"]))
