"""capture_qk_eff / verify_qk_row faithfulness + the selector audit driver inner loop (tiny random models).

The selector audit Quest selector needs the EFFECTIVE (post-RoPE, post-QK-norm) q & K the model's attention
consumes. ``capture_qk_eff`` records them by rebinding each family's module-global
``eager_attention_forward`` to a recorder that DELEGATES to the saved original (zero recompute), so
QK-norm (OLMo-2 full-width; Qwen3 per-head-dim) and RoPE are the model's own. This pins that the
recorded q/K reproduce the dense output-attentions row to < 1e-5 for every family/layer/head/row,
that the recorder restores the original function, and that sliding-window is refused. It also
exercises the driver's per-(layer,head) inner loop (subsets -> evaluate_selectors -> record) and asserts
the SLIM record schema matches the plan exactly.

Tiny random-weight models are built from config (real architecture code, no downloads, CPU, f32),
following tests/test_capture_rows.py. transformers is 5.12.1 -- config fields verified against the
installed package (rope_theta accepted via kwargs; Qwen3/Llama take head_dim, Qwen2/OLMo-2 derive it).
"""

import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from capture import capture_heads, capture_qk_eff, verify_qk_row      # noqa: E402
from eviction_rules import evaluate_selectors                                 # noqa: E402
from audit_selectors import evaluate_head                                   # noqa: E402
from best_subset import OracleConfig                                   # noqa: E402

N = 96
ROWS = [8, 33, 57]
HQ, HKV, HD, LAYERS = 4, 2, 16, 3
HID = HQ * HD                                                         # 64


def _cfg(family):
    common = dict(vocab_size=256, hidden_size=HID, intermediate_size=128,
                  num_hidden_layers=LAYERS, num_attention_heads=HQ, num_key_value_heads=HKV,
                  max_position_embeddings=128, rope_theta=10_000.0, attention_dropout=0.0,
                  tie_word_embeddings=False)
    if family == "qwen2":
        from transformers import Qwen2Config
        return Qwen2Config(use_sliding_window=False, **common)
    if family == "qwen3":
        from transformers import Qwen3Config
        return Qwen3Config(head_dim=HD, use_sliding_window=False, **common)   # per-head-dim QK-norm
    if family == "olmo2":
        from transformers import Olmo2Config
        return Olmo2Config(**common)                                          # full-width QK-norm
    if family == "llama":
        from transformers import LlamaConfig
        return LlamaConfig(head_dim=HD, **common)
    raise ValueError(family)


def _model(family):
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(copy.deepcopy(_cfg(family)),
                                         attn_implementation="eager").float().eval()
    if hasattr(m, "set_attn_implementation"):
        m.set_attn_implementation("eager")
    return m


def _ids():
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (N,))
    ids[5] = ids[20] = 7
    return ids


FAMILIES = ["qwen2", "qwen3", "olmo2", "llama"]


@pytest.mark.parametrize("family", FAMILIES)
def test_verify_qk_row_matches_dense(family):
    """The recorded effective q/K reproduce the model's own attention row to < 1e-5, every head/row."""
    m = _model(family)
    ids = _ids()
    layers = tuple(range(LAYERS))
    dense = {(li, h): P for li, h, P, V, K in capture_heads(
        m, ids, layers, Hq=HQ, Hkv=HKV, hd=HD, device="cpu", want_keys=False)}
    qk = capture_qk_eff(m, ids, layers, Hq=HQ, Hkv=HKV, hd=HD, device="cpu", rows=ROWS)
    assert set(qk) == set(layers)
    rep = HQ // HKV
    md = next(m.parameters()).dtype
    worst = 0.0
    for li in layers:
        q_rows, K_eff, scaling = qk[li]
        assert q_rows.shape == (len(ROWS), HQ, HD)
        assert K_eff.shape == (N, HKV, HD)
        for h in range(HQ):
            K_head = K_eff[:, h // rep, :]
            for r_idx, i in enumerate(ROWS):
                diff = verify_qk_row(dense[(li, h)][i, : i + 1], q_rows[r_idx, h], K_head, i,
                                     scaling, md)
                worst = max(worst, diff)
                assert diff < 1e-5, f"{family} layer {li} head {h} row {i}: diff {diff:.2e}"
    assert worst < 1e-5


def test_recorder_restores_original():
    """After capture_qk_eff the module-global eager_attention_forward is the original (context exit)."""
    import transformers.models.qwen2.modeling_qwen2 as mod
    orig = mod.eager_attention_forward
    m = _model("qwen2")
    capture_qk_eff(m, _ids(), (0, 1, 2), Hq=HQ, Hkv=HKV, hd=HD, device="cpu", rows=ROWS)
    assert mod.eager_attention_forward is orig


def test_sliding_window_refused():
    """capture_qk_eff refuses sliding-window narrower than the sequence (mirrors _refuse_unsupported)."""
    from transformers import AutoModelForCausalLM, Qwen2Config
    cfg = Qwen2Config(vocab_size=256, hidden_size=HID, intermediate_size=128,
                      num_hidden_layers=1, num_attention_heads=HQ, num_key_value_heads=HKV,
                      max_position_embeddings=128, attention_dropout=0.0, tie_word_embeddings=False,
                      use_sliding_window=True, sliding_window=32, layer_types=["sliding_attention"])
    m = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").float().eval()
    with pytest.raises(RuntimeError, match="sliding-window"):
        capture_qk_eff(m, _ids(), (0,), Hq=HQ, Hkv=HKV, hd=HD, device="cpu", rows=ROWS)


def test_driver_inner_loop_schema():
    """Exercise the driver's per-(layer,head) inner loop on captured tensors; assert the SLIM record
    schema matches the plan exactly (oracle scalars + per-query + cache-faithful es fields, with the
    optional es_snapkv_cf / es_quest_p16 appearing exactly per their rules)."""
    m = _model("qwen2")
    ids = _ids()
    layers = (0, 1, 2)
    dense = {(li, h): (P, V) for li, h, P, V, K in capture_heads(
        m, ids, layers, Hq=HQ, Hkv=HKV, hd=HD, device="cpu", want_keys=False)}
    qk = capture_qk_eff(m, ids, layers, Hq=HQ, Hkv=HKV, hd=HD, device="cpu", rows=ROWS)
    budgets = [4, 8, 16, 32]
    rep = HQ // HKV
    li, h = 1, 3
    P, V = dense[(li, h)]
    q_rows_l, K_eff_l, scaling = qk[li]
    recs, qk_max = evaluate_head(
        P.float(), V.float(), K_eff_l[:, h // rep, :], q_rows_l[:, h, :], scaling,
        ROWS, budgets, OracleConfig(), example=0, layer=li, head=h, kernel=7, pool="max",
        model_dtype=next(m.parameters()).dtype, compute_cf=True)
    assert qk_max < 1e-5
    # every (row, budget) with s < i+1 gives a record
    assert len(recs) == sum(1 for i in ROWS for s in budgets if s < i + 1)

    base = {"example", "layer", "head", "row", "s", "N", "es_mass", "ES", "es_bal",
            "dropped_mass", "nonmass_wins", "es_exact", "es_snapkv", "es_h2o", "es_h2o_cf",
            "es_tova_cf", "es_quest", "es_quest_oracle", "es_streaming"}
    # es_snapkv_cf (staleness) needs a PREVIOUS feasible row for that budget; here s=16,32 are
    # infeasible at row 8 (N=9), so row 33 is their first feasible row -> no snapkv_cf there. In the
    # real run every budget is feasible at every sampled row, so it reduces to "skip the first row".
    seen_feasible = {s: False for s in budgets}
    for rec in recs:                                             # records are ordered (row, budget)
        keys = set(rec)
        expect = set(base)
        if rec["s"] in (16, 32):
            expect.add("es_quest_p16")
        if seen_feasible[rec["s"]]:
            expect.add("es_snapkv_cf")
        seen_feasible[rec["s"]] = True
        assert keys == expect, (rec["row"], rec["s"], keys ^ expect)
        assert rec["example"] == 0 and rec["layer"] == li and rec["head"] == h
        assert rec["N"] == rec["row"] + 1
        assert rec["es_exact"] == 1.0                            # exact at these tiny sizes

    # --no-cf drops all cache-faithful fields
    recs_nocf, _ = evaluate_head(
        P.float(), V.float(), K_eff_l[:, h // rep, :], q_rows_l[:, h, :], scaling,
        ROWS, budgets, OracleConfig(), example=0, layer=li, head=h, kernel=7, pool="max",
        model_dtype=next(m.parameters()).dtype, compute_cf=False)
    for rec in recs_nocf:
        assert not ({"es_snapkv_cf", "es_h2o_cf", "es_tova_cf"} & set(rec))


def test_evaluate_selectors_ratios_consistent():
    """es_method uses the SAME es() as the oracle path: every es_method >= ES (ES is the minimiser)."""
    m = _model("llama")
    ids = _ids()
    dense = {(li, h): (P, V) for li, h, P, V, K in capture_heads(
        m, ids, (0,), Hq=HQ, Hkv=HKV, hd=HD, device="cpu", want_keys=False)}
    qk = capture_qk_eff(m, ids, (0,), Hq=HQ, Hkv=HKV, hd=HD, device="cpu", rows=ROWS)
    P, V = dense[(0, 0)]
    q_rows_l, K_eff_l, scaling = qk[0]
    recs, _ = evaluate_head(P.float(), V.float(), K_eff_l[:, 0, :], q_rows_l[:, 0, :], scaling,
                            ROWS, [8], OracleConfig(), example=0, layer=0, head=0, kernel=7,
                            pool="max", model_dtype=next(m.parameters()).dtype)
    for rec in recs:
        for k, val in rec.items():
            if k.startswith("es_") and k != "es_exact":
                assert val >= rec["ES"] - 1e-9, (k, val, rec["ES"])
