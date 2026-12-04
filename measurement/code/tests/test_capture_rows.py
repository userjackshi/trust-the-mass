"""capture_heads_rows == capture_heads (output_attentions) on a tiny random Qwen2.

The rows path (capture.py, the long-N fix for the large-model runs) re-derives the sampled attention rows from
hooked q/k projections + the model's own RoPE. A subtle error there (rotation, GQA
mapping, scaling, normalisation) would produce plausible-looking but silently wrong
instances -- the worst failure mode available to the measurement. This file pins faithfulness:
on a tiny random-weight model built from config (real Qwen2 architecture code, no
downloads, CPU, float32) the recomputed rows must equal the model's own attention.

Tolerances: both models share one state_dict but run different attention kernels
(eager vs sdpa), whose hidden states drift at float32 epsilon scale across layers;
1e-5 absolute on probabilities is far above that drift and far below any real bug.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from capture import capture_heads, capture_heads_rows, query_rows  # noqa: E402

try:
    from transformers import AutoModelForCausalLM, Qwen2Config
except ImportError:  # pragma: no cover - ancient transformers
    pytest.skip("transformers lacks Qwen2", allow_module_level=True)

N = 96
ROWS = [8, 33, 57]
HQ, HKV, HD, LAYERS = 4, 2, 16, 3


def _tiny_pair():
    """One tiny random Qwen2, instantiated twice (shared weights): eager + sdpa."""
    cfg = Qwen2Config(
        vocab_size=512, hidden_size=HQ * HD, intermediate_size=128,
        num_hidden_layers=LAYERS, num_attention_heads=HQ, num_key_value_heads=HKV,
        max_position_embeddings=256, rope_theta=10_000.0, attention_dropout=0.0,
        use_sliding_window=False, tie_word_embeddings=False,
    )
    torch.manual_seed(0)

    def _make(impl):
        # deepcopy: in >=4.56 dispatch reads config._attn_implementation at FORWARD time and
        # from_config does not copy the config -- two models sharing one config would both
        # follow whichever implementation was set last.
        import copy
        m = AutoModelForCausalLM.from_config(copy.deepcopy(cfg),
                                             attn_implementation=impl).float().eval()
        if hasattr(m, "set_attn_implementation"):
            m.set_attn_implementation(impl)
        got = getattr(m.config, "_attn_implementation", "?")
        assert got == impl, f"attn_implementation: wanted {impl}, model has {got}"
        return m

    m_eager = _make("eager")
    m_sdpa = _make("sdpa")
    m_sdpa.load_state_dict(m_eager.state_dict())
    return m_eager, m_sdpa


def _ids():
    torch.manual_seed(1)
    ids = torch.randint(0, 512, (N,))
    ids[5] = ids[20] = 7                       # duplicate token at two positions (RoPE test)
    return ids


@pytest.fixture(scope="module")
def captures():
    m_eager, m_sdpa = _tiny_pair()
    ids = _ids()
    layers = tuple(range(LAYERS))
    dense = {(li, h): (P, V, K) for li, h, P, V, K in capture_heads(
        m_eager, ids, layers, Hq=HQ, Hkv=HKV, hd=HD, device="cpu", want_keys=True)}
    rows = {(li, h): (P, V, K) for li, h, P, V, K in capture_heads_rows(
        m_sdpa, ids, layers, Hq=HQ, Hkv=HKV, hd=HD, device="cpu", rows=ROWS, want_keys=True)}
    return dense, rows


def test_rows_equal_output_attentions(captures):
    """THE test: every sampled row of P identical between the two paths."""
    dense, rows = captures
    assert set(dense) == set(rows) and len(dense) == LAYERS * HQ
    for (li, h), (Pd, _, _) in dense.items():
        Pr = rows[(li, h)][0]
        assert set(Pr) == set(ROWS)
        for i in ROWS:
            assert torch.allclose(Pr[i], Pd[i, : i + 1], atol=1e-5, rtol=1e-4), \
                f"attention row mismatch at layer {li} head {h} row {i}"


def test_rows_are_distributions(captures):
    _, rows = captures
    for (Pr, _, _) in rows.values():
        for i, p in Pr.items():
            assert p.shape == (i + 1,)
            assert float(p.sum()) == pytest.approx(1.0, abs=1e-5)
            assert float(p.min()) >= 0.0


def test_v_and_k_match_dense(captures):
    dense, rows = captures
    for key, (_, Vd, Kd) in dense.items():
        _, Vr, Kr = rows[key]
        assert torch.allclose(Vr, Vd, atol=1e-5, rtol=1e-4)
        assert torch.allclose(Kr, Kd, atol=1e-5, rtol=1e-4)


def test_gqa_mapping(captures):
    """Heads sharing a kv-group get identical V/K; distinct q-heads give distinct rows."""
    _, rows = captures
    rep = HQ // HKV
    for li in range(LAYERS):
        for h in range(HQ):
            mate = (h // rep) * rep                      # first head of h's kv-group
            assert torch.equal(rows[(li, h)][1], rows[(li, mate)][1])
            assert torch.equal(rows[(li, h)][2], rows[(li, mate)][2])
        P0, P1 = rows[(li, 0)][0], rows[(li, 1)][0]      # same kv-group, different q-heads
        assert not torch.allclose(P0[ROWS[-1]], P1[ROWS[-1]], atol=1e-6)


def test_rope_position_sensitivity(captures):
    """ids[5] == ids[20] (same token): identical content, different positions -- the scores
    a late query gives them must differ, proving rotation is actually applied."""
    _, rows = captures
    p = rows[(0, 0)][0][ROWS[-1]]                        # layer 0: inputs identical, only RoPE differs
    assert not torch.allclose(p[5], p[20], atol=1e-7)


def test_refusal_guard_qk_norm():
    """A model with per-head q/k-norm must be REFUSED (never silently wrong data)."""
    m_eager, m_sdpa = _tiny_pair()
    m_sdpa.model.layers[1].self_attn.q_norm = torch.nn.Identity()
    with pytest.raises(RuntimeError, match="q_norm"):
        next(capture_heads_rows(m_sdpa, _ids(), (0, 1, 2), Hq=HQ, Hkv=HKV, hd=HD,
                                device="cpu", rows=ROWS))


def test_refusal_guard_training_mode():
    _, m_sdpa = _tiny_pair()
    m_sdpa.train()
    with pytest.raises(RuntimeError, match="eval"):
        next(capture_heads_rows(m_sdpa, _ids(), (0,), Hq=HQ, Hkv=HKV, hd=HD,
                                device="cpu", rows=ROWS))


def test_query_rows_long_context_geometry():
    """The large-model run sampling geometry: 6 evenly spaced rows at 16384 with min_ctx 256."""
    assert query_rows(16384, 6, 256) == [256, 2944, 5632, 8320, 11008, 13696]
