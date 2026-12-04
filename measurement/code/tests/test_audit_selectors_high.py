"""High-budget selector audit -- de-saturated method-headroom audit at native budgets.

Pins the three things the high-budget audit adds over the selector audit: (1) the SLIM record schema at native budgets --
NO ES/nonmass_wins/es_exact (there is no oracle), es_mass + es_bal references, and es_quest_p16 at
EVERY budget (not just s in {16,32}); (2) es_bal <= es_mass on planted instances (balancing never
worse than top-mass -- the reference is sound and, on a crafted instance, strictly better); (3) the
pure-stdlib analyzer's columns + both binary labels (vs es_mass, vs es_bal) hand-checked.

The driver inner loop is exercised on tiny random-weight models (the tests/test_audit_selectors.py
pattern), at budgets feasible for the tiny N -- the budget list is a parameter, the logic identical.
"""

import copy

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from capture import capture_heads, capture_qk_eff                    # noqa: E402
from audit_selectors_high import evaluate_selectors_high, evaluate_head                    # noqa: E402
from analyze_selectors_high import SELECTOR_HIGH_COLS, build_rows, method_row       # noqa: E402

N = 96
ROWS = [8, 33, 57]
HQ, HKV, HD, LAYERS = 4, 2, 16, 3
HID = HQ * HD


def _cfg(family):
    common = dict(vocab_size=256, hidden_size=HID, intermediate_size=128,
                  num_hidden_layers=LAYERS, num_attention_heads=HQ, num_key_value_heads=HKV,
                  max_position_embeddings=128, rope_theta=10_000.0, attention_dropout=0.0,
                  tie_word_embeddings=False)
    if family == "qwen2":
        from transformers import Qwen2Config
        return Qwen2Config(use_sliding_window=False, **common)
    if family == "olmo2":
        from transformers import Olmo2Config
        return Olmo2Config(**common)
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


# native budgets are >4096 for these tiny N; use a small feasible list -- the logic is budget-agnostic.
BUDGETS = [16, 32]
BASE = {"example", "layer", "head", "row", "s", "N", "es_mass", "es_bal", "dropped_mass",
        "es_snapkv", "es_h2o", "es_h2o_cf", "es_tova_cf", "es_quest", "es_quest_p16",
        "es_quest_oracle", "es_streaming"}
# fields that the selector audit had but the high-budget selector audit must NOT (no oracle):
FORBIDDEN = {"ES", "nonmass_wins", "es_exact"}


@pytest.mark.parametrize("family", ["qwen2", "olmo2", "llama"])
def test_record_schema_exact(family):
    """Every (row, budget) with s < i+1 gives a record whose keys are exactly the SLIM native-budget
    schema: es_mass + es_bal references, es_quest_p16 at EVERY budget, es_snapkv_cf only after a
    previous feasible row, and NONE of the oracle-only fields."""
    m = _model(family)
    ids = _ids()
    layers = (0, 1, 2)
    dense = {(li, h): (P, V) for li, h, P, V, K in capture_heads(
        m, ids, layers, Hq=HQ, Hkv=HKV, hd=HD, device="cpu", want_keys=False)}
    qk = capture_qk_eff(m, ids, layers, Hq=HQ, Hkv=HKV, hd=HD, device="cpu", rows=ROWS)
    rep = HQ // HKV
    li, h = 1, 3
    P, V = dense[(li, h)]
    q_rows_l, K_eff_l, scaling = qk[li]
    recs, qk_max = evaluate_head(
        P.float(), V.float(), K_eff_l[:, h // rep, :], q_rows_l[:, h, :], scaling, ROWS, BUDGETS,
        pool_extra=24, max_swaps=8, example=0, layer=li, head=h, kernel=7, pool="max",
        model_dtype=next(m.parameters()).dtype, compute_cf=True)
    assert qk_max < 1e-5
    assert len(recs) == sum(1 for i in ROWS for s in BUDGETS if s < i + 1)

    seen_feasible = {s: False for s in BUDGETS}
    for rec in recs:                                             # records ordered (row, budget)
        keys = set(rec)
        expect = set(BASE)
        if seen_feasible[rec["s"]]:
            expect.add("es_snapkv_cf")                          # staleness needs a previous row
        seen_feasible[rec["s"]] = True
        assert keys == expect, (rec["row"], rec["s"], keys ^ expect)
        assert not (FORBIDDEN & keys)                           # no ES / nonmass_wins / es_exact
        assert rec["N"] == rec["row"] + 1
        assert rec["es_bal"] <= rec["es_mass"] + 1e-9           # balancing never worse than top-mass
        # every es_method is a real forced-weight error >= 0
        for k, val in rec.items():
            if k.startswith("es_"):
                assert val >= -1e-12, (k, val)


def test_no_cf_drops_cache_faithful_fields():
    """--no-cf drops es_snapkv_cf / es_h2o_cf / es_tova_cf everywhere."""
    m = _model("qwen2")
    ids = _ids()
    dense = {(li, h): (P, V) for li, h, P, V, K in capture_heads(
        m, ids, (0,), Hq=HQ, Hkv=HKV, hd=HD, device="cpu", want_keys=False)}
    qk = capture_qk_eff(m, ids, (0,), Hq=HQ, Hkv=HKV, hd=HD, device="cpu", rows=ROWS)
    P, V = dense[(0, 0)]
    q_rows_l, K_eff_l, scaling = qk[0]
    recs, _ = evaluate_head(P.float(), V.float(), K_eff_l[:, 0, :], q_rows_l[:, 0, :], scaling,
                            ROWS, BUDGETS, pool_extra=24, max_swaps=8, example=0, layer=0, head=0,
                            kernel=7, pool="max", model_dtype=next(m.parameters()).dtype,
                            compute_cf=False)
    for rec in recs:
        assert not ({"es_snapkv_cf", "es_h2o_cf", "es_tova_cf"} & set(rec))


def test_es_bal_le_es_mass_and_strict_on_planted():
    """es_bal <= es_mass always (balancing starts from top-mass, only swaps to reduce es); on a planted
    instance where a swap strictly helps, es_bal < es_mass -- so the reference is non-trivial."""
    # random instances: the guaranteed direction
    torch.manual_seed(7)
    for _ in range(20):
        n = 12
        p = torch.softmax(torch.randn(n), dim=0)
        v = torch.randn(n, 4)
        rec = evaluate_selectors_high(p, v, s=3, pool_extra=24, max_swaps=8, subsets={})
        assert rec["es_bal"] <= rec["es_mass"] + 1e-9
        assert set(rec) == {"s", "N", "es_mass", "es_bal", "dropped_mass"}

    # planted 1-D instance where {0,2} beats top-mass {0,1}: mu=0.7, es_mass=0.325, es({0,2})=0.129
    p = torch.tensor([0.5, 0.3, 0.2])
    v = torch.tensor([[0.0], [1.0], [2.0]])
    rec = evaluate_selectors_high(p, v, s=2, pool_extra=24, max_swaps=8, subsets={})
    assert rec["es_bal"] < rec["es_mass"] - 1e-6                # balancing strictly improves
    assert abs(rec["es_mass"] - 0.325) < 1e-6
    assert abs(rec["es_bal"] - 0.129) < 1e-3                    # es({0,2}) = |0.7 - 0.4/0.7|


# --------------------------------------------------------------------------- analyzer

def _synthetic_records():
    """Four hand-checked snapkv records at s=64 (one (layer,head) cluster each). Labels:
    vs mass (thr=1.111*es_mass): [1,0,0,1] -> frac 0.5 ; vs bal (1.111*es_bal): [1,1,0,1] -> frac 0.75."""
    return [
        {"layer": 0, "head": 0, "s": 64, "es_snapkv": 2.0, "es_mass": 1.0, "es_bal": 0.5, "dropped_mass": 0.3},
        {"layer": 0, "head": 1, "s": 64, "es_snapkv": 1.05, "es_mass": 1.0, "es_bal": 0.9, "dropped_mass": 0.2},
        {"layer": 1, "head": 0, "s": 64, "es_snapkv": 0.4, "es_mass": 1.0, "es_bal": 0.5, "dropped_mass": 0.1},
        {"layer": 1, "head": 1, "s": 64, "es_snapkv": 3.0, "es_mass": 2.0, "es_bal": 1.0, "dropped_mass": 0.5},
    ]


def test_analyzer_columns_and_labels():
    """method_row's columns are exactly SELECTOR_HIGH_COLS, and both binary labels (vs es_mass, vs es_bal)
    plus the ratio/rank stats match the hand computation."""
    recs = _synthetic_records()
    row = method_row(recs, "qwen2.5", "snapkv", "pq", "es_snapkv", s=64, win_tol=0.90, n_boot=500)
    assert set(row) == set(SELECTOR_HIGH_COLS)
    assert row["family"] == "qwen2.5" and row["method"] == "snapkv" and row["reading"] == "pq"
    assert row["s"] == 64 and row["n"] == 4
    assert row["frac_hr_vs_mass"] == 0.5          # [1,0,0,1]
    assert row["frac_hr_vs_bal"] == 0.75          # [1,1,0,1]
    assert row["auc_vs_mass"] == 1.0              # positives dm {0.3,0.5} strictly above negatives {0.2,0.1}
    assert row["auc_vs_bal"] == 1.0              # positives {0.3,0.2,0.5} above the single negative {0.1}
    assert abs(row["med_over_mass"] - 1.275) < 1e-9   # median(2.0,1.05,0.4,1.5)
    assert row["spearman_dm_es_method"] == 1.0    # dm and es_snapkv are co-monotone here


def test_analyzer_build_rows_and_degenerate_filter():
    """build_rows emits one row per (family,method,s) present, and records with es_mass<=0 (non-flat
    cells, where the binary label is vacuous) are dropped."""
    recs = _synthetic_records()
    # add a degenerate non-flat record (es_mass == 0): must be excluded from snapkv@64
    recs2 = recs + [{"layer": 2, "head": 0, "s": 64, "es_snapkv": 0.0, "es_mass": 0.0,
                     "es_bal": 0.0, "dropped_mass": 0.0}]
    row = method_row(recs2, "qwen2.5", "snapkv", "pq", "es_snapkv", s=64, win_tol=0.90, n_boot=200)
    assert row["n"] == 4                          # the es_mass==0 record dropped
    rows = build_rows({"Qwen/Qwen2.5-1.5B": recs}, win_tol=0.90, n_boot=200)
    # only snapkv has es_ fields here; the other methods have no records -> not emitted
    snap = [r for r in rows if r["method"] == "snapkv"]
    assert len(snap) == 1 and snap[0]["s"] == 64
