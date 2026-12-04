"""The decoding task's decode-time virtual-eviction engine == dense at s=0/s>=N, and faithful to the offline rules.

The task-level eviction slice (decode_with_eviction.py) runs real greedy generation with attention restricted to
a budget of ``s`` keys per query via ``decode_eviction.patch_eager(model, decode_eager_attention_forward)``.
A subtle error in the alive-mask growth, the −inf restriction, the per-method eviction rule, or the cache
handling would give plausible-but-wrong task numbers. This file pins faithfulness:

  * s=0 AND s>=N decode reproduce the UNPATCHED greedy generation token-for-token (the dense anchor;
    abort-level for the decoding task) -- catches cache/position/mask/GQA/renormalise errors;
  * the ``alive`` cache is monotone (once evicted, never resurrected) and never exceeds ``s`` after a
    decode step, per (layer, head);
  * the h2o / topmass decode rules are STEPWISE-EQUAL to ``eviction_rules.sequential_evict`` on the same
    teacher-forced attention history (the online<->offline consistency pin);
  * the targeted_bal drop-one picks the resident whose removal minimises es w.r.t. mu-over-residents;
  * state resets between examples and generation is deterministic.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import decode_eviction  # noqa: E402
from decode_eviction import (  # noqa: E402
    _DECODE, decode_eager_attention_forward, evict_h2o_idx, evict_targeted_idx, evict_topmass_idx,
    generate_with_eviction, patch_eager,
)
from eviction_rules import sequential_evict  # noqa: E402

try:
    from transformers import AutoModelForCausalLM, DynamicCache, Qwen2Config
except ImportError:  # pragma: no cover
    pytest.skip("transformers lacks Qwen2/DynamicCache", allow_module_level=True)

HQ, HKV, HD, LAYERS, VOCAB = 4, 2, 16, 3, 512
METHODS = ["topmass_evict", "h2o", "snapkv_r", "quest", "targeted_bal"]


def _tiny_eager():
    cfg = Qwen2Config(
        vocab_size=VOCAB, hidden_size=HQ * HD, intermediate_size=128, num_hidden_layers=LAYERS,
        num_attention_heads=HQ, num_key_value_heads=HKV, max_position_embeddings=256,
        rope_theta=10_000.0, attention_dropout=0.0, use_sliding_window=False,
        tie_word_embeddings=False)
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").float().eval()
    if hasattr(m, "set_attn_implementation"):
        m.set_attn_implementation("eager")
    return m


def _ids(seed=1, n=16):
    torch.manual_seed(seed)
    return torch.randint(0, VOCAB, (n,))


@torch.no_grad()
def _ref_greedy(model, ids, n):
    """Unpatched greedy generation with the same DynamicCache mechanics -- the dense reference."""
    x = ids.unsqueeze(0) if ids.dim() == 1 else ids
    cache = DynamicCache()
    out = model(input_ids=x, past_key_values=cache, use_cache=True)
    nl = out.logits[:, -1, :]
    gen = []
    for _ in range(n):
        t = nl.argmax(dim=-1)
        gen.append(t)
        out = model(input_ids=t.unsqueeze(-1), past_key_values=cache, use_cache=True)
        nl = out.logits[:, -1, :]
    return torch.stack(gen, dim=1)


# --------------------------------------------------------------------------- dense equivalence anchor


def test_dense_equivalence_s0():
    """s=0 decode == unpatched greedy generate EXACTLY over >= 8 steps, for every method."""
    m = _tiny_eager()
    ids = _ids()
    ref = _ref_greedy(m, ids, 10)
    for method in METHODS:
        got = generate_with_eviction(m, ids, method, 0, 10)
        assert torch.equal(got, ref), f"s=0 dense-equivalence failed for method {method}"
    assert _DECODE.states == {}                                    # reset on exit


def test_dense_equivalence_budget_geq_context():
    """s >= final cache length => no eviction ever triggers => identical to dense."""
    m = _tiny_eager()
    ids = _ids()
    ref = _ref_greedy(m, ids, 10)
    for method in METHODS:
        got = generate_with_eviction(m, ids, method, 200, 10)      # 200 >> 16 prompt + 10 gen
        assert torch.equal(got, ref), f"s>=N dense-equivalence failed for method {method}"


def test_small_budget_bites():
    """A tight budget must actually change the generated tokens (sparsification bites)."""
    m = _tiny_eager()
    ids = _ids()
    ref = _ref_greedy(m, ids, 10)
    assert not torch.equal(generate_with_eviction(m, ids, "h2o", 4, 10), ref)


# --------------------------------------------------------------------------- alive invariants


@torch.no_grad()
def _alive_history(model, ids, method, s, n):
    """Run generation manually and snapshot each layer's alive AFTER every decode step (post-evict)."""
    _DECODE.configure(method, s)
    hist = {li: [] for li in range(LAYERS)}
    try:
        with patch_eager(model, decode_eager_attention_forward):
            cache = DynamicCache()
            out = model(input_ids=ids.unsqueeze(0), past_key_values=cache, use_cache=True)
            for li in range(LAYERS):
                hist[li].append(_DECODE.states[li].alive.clone())
            nl = out.logits[:, -1, :]
            for _ in range(n):
                t = nl.argmax(dim=-1)
                out = model(input_ids=t.unsqueeze(-1), past_key_values=cache, use_cache=True)
                for li in range(LAYERS):
                    hist[li].append(_DECODE.states[li].alive.clone())
                nl = out.logits[:, -1, :]
    finally:
        _DECODE.reset()
    return hist


def test_alive_monotone_and_budget():
    m = _tiny_eager()
    ids = _ids()
    s = 6
    for method in ["topmass_evict", "h2o", "snapkv_r", "targeted_bal"]:
        hist = _alive_history(m, ids, method, s, 12)
        for li in range(LAYERS):
            for al in hist[li]:
                assert int(al.sum(dim=-1).max()) <= s, f"budget violated method={method} layer={li}"
            for a, b in zip(hist[li], hist[li][1:]):
                Tp = a.shape[-1]                                # only pre-existing keys
                assert not bool((~a & b[..., :Tp]).any()), f"resurrection method={method} layer={li}"


def test_quest_no_eviction_full_cache():
    """quest keeps the full resident cache alive (no persistent eviction; memory unbounded)."""
    m = _tiny_eager()
    ids = _ids()
    hist = _alive_history(m, ids, "quest", 6, 8)
    for li in range(LAYERS):
        assert bool(hist[li][-1].all())                        # every resident still alive


# --------------------------------------------------------------------------- offline<->online rules


def _causal_rowstochastic(N, seed):
    torch.manual_seed(seed)
    logits = torch.randn(N, N)
    tri = torch.tril(torch.ones(N, N, dtype=torch.bool))
    return torch.softmax(logits.masked_fill(~tri, float("-inf")), dim=-1)


def test_h2o_decode_stepwise_equals_sequential_evict():
    """The h2o decode rule (evict_h2o_idx + survivor-renorm accumulation) reproduces
    sequential_evict('h2o') survivor-for-survivor on a teacher-forced attention history."""
    N, s, r = 40, 8, 4
    P = _causal_rowstochastic(N, 0)
    ref = sequential_evict(P, s, "h2o", rows=list(range(s, N)), r_recent=r)
    alive = torch.zeros(1, 1, N, dtype=torch.bool)
    alive[..., :s] = True                                      # prefill = first s keys (no compression)
    acc = P[:s].sum(0).view(1, 1, N).clone()                  # colmass over the prefill rows
    for t in range(s, N):
        alive[..., t] = True
        row = P[t].view(1, 1, N) * alive
        acc = acc + row / row.sum(dim=-1, keepdim=True)
        if int(alive.sum()) > s:
            j = evict_h2o_idx(acc, alive, r)
            alive.scatter_(-1, j.unsqueeze(-1), False)
        assert set(alive[0, 0].nonzero().flatten().tolist()) == set(ref[t].tolist()), f"t={t}"


def test_topmass_decode_stepwise_equals_tova_cf():
    """topmass_evict == TOVA cache-faithful: reproduces sequential_evict('tova') stepwise."""
    N, s = 40, 8
    P = _causal_rowstochastic(N, 1)
    ref = sequential_evict(P, s, "tova", rows=list(range(s, N)))
    alive = torch.zeros(1, 1, N, dtype=torch.bool)
    alive[..., :s] = True
    for t in range(s, N):
        alive[..., t] = True
        row = P[t].view(1, 1, N) * alive
        renorm = row / row.sum(dim=-1, keepdim=True)
        if int(alive.sum()) > s:
            j = evict_topmass_idx(renorm, alive)
            alive.scatter_(-1, j.unsqueeze(-1), False)
        assert set(alive[0, 0].nonzero().flatten().tolist()) == set(ref[t].tolist()), f"t={t}"


# --------------------------------------------------------------------------- targeted_bal drop-one


def test_targeted_dropone_minimises_es():
    """The targeted_bal drop-one selects the resident whose removal minimises es w.r.t. mu_res over
    the residents; i.e. no other single drop yields a lower es (never a worse choice)."""
    torch.manual_seed(3)
    T, hd = 7, 4
    for _ in range(20):
        alive = torch.zeros(1, 1, T, dtype=torch.bool)
        idx = torch.randperm(T)[:4]                            # 4 residents
        alive[0, 0, idx] = True
        w = torch.rand(T) * alive[0, 0].float()
        p_row = (w / w.sum()).view(1, 1, T)                    # survivor-renormalised weights
        V = torch.randn(1, 1, T, hd)
        mu_res = (p_row.unsqueeze(-1) * V).sum(dim=-2)         # (1,1,hd)
        flat = torch.ones(1, 1, dtype=torch.bool)
        j = int(evict_targeted_idx(p_row, V, alive, mu_res, flat)[0, 0])
        assert bool(alive[0, 0, j])                            # a resident was chosen

        def _es_drop(k):
            m = alive.clone(); m[0, 0, k] = False
            pm = p_row * m
            mk = (pm.unsqueeze(-1) * V).sum(-2) / pm.sum(-1, keepdim=True).clamp_min(1e-30)
            return float((mu_res - mk).norm())

        chosen = _es_drop(j)
        others = [_es_drop(k) for k in idx.tolist()]
        assert chosen <= min(others) + 1e-6                    # chosen achieves the minimum es


# --------------------------------------------------------------------------- reset + determinism


def test_state_reset_between_examples():
    """Generation clears _DECODE.states, so a second example is independent of the first."""
    m = _tiny_eager()
    a, b = _ids(seed=1), _ids(seed=2)
    _ = generate_with_eviction(m, a, "h2o", 6, 8)
    assert _DECODE.states == {}                                   # cleared on exit
    g_after = generate_with_eviction(m, b, "h2o", 6, 8)
    g_alone = generate_with_eviction(m, b, "h2o", 6, 8)
    assert torch.equal(g_after, g_alone)                       # no leakage from example a


def test_determinism():
    m = _tiny_eager()
    ids = _ids()
    for method in METHODS:
        g1 = generate_with_eviction(m, ids, method, 6, 10)
        g2 = generate_with_eviction(m, ids, method, 6, 10)
        assert torch.equal(g1, g2), f"non-deterministic method {method}"
