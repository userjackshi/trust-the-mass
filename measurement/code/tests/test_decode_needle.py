"""The decoding task's needle-survival instrumentation.

Pins the opt-in needle tracking of decode_eviction / task_data:
  * the passkey needle_span decodes back to the 5-digit key (the span is correct);
  * tracking OFF is a strict regression pin -- generation is byte-identical to an untracked run and no
    summary is produced (``_DECODE.last_needle is None``);
  * tracking ON yields per-cell survival fractions in [0,1] aggregated correctly, s>=N gives survival
    1.0 everywhere (no eviction), and the flat/non-flat split (the *_flat / *_peaked fields) matches
    the supplied map (hand-checked on synthetic per-cell fractions).

The generation-equivalence pins of tests/test_decode_eviction.py (s=0 / s>=N == unpatched greedy) remain the
authoritative "generation unchanged" guard; here we only add that tracking does not perturb it.
"""

import math

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import task_data as D  # noqa: E402
from decode_eviction import (  # noqa: E402
    _DECODE, generate_with_eviction, needle_survival_summary,
)

try:
    from transformers import AutoModelForCausalLM, Qwen2Config
except ImportError:  # pragma: no cover
    pytest.skip("transformers lacks Qwen2", allow_module_level=True)

HQ, HKV, HD, LAYERS, VOCAB = 4, 2, 16, 3, 512
NEEDLE_FIELDS = ("needle_prefill_mean", "needle_final_mean", "needle_prefill_flat",
                 "needle_prefill_peaked", "needle_final_flat", "needle_final_peaked")


def _tiny():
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


class _StubTok:
    """Byte-level stub tokenizer (mirrors tests/test_task_data._StubTok): no offset mapping, so it
    exercises the decode-based needle-span locator."""
    bos_token_id = 256
    eos_token_id = 257

    def __call__(self, text, add_special_tokens=True, return_tensors=None, truncation=False):
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            ids = [self.bos_token_id] + ids

        class _R:
            pass

        r = _R()
        r.input_ids = torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids
        return r

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="ignore")


# --------------------------------------------------------------------------- needle span is correct


def test_needle_span_decodes_to_key():
    """build_passkey's needle_span slices back to exactly the 5-digit key (digits-only, robust to a
    leading space) for every example."""
    tok = _StubTok()
    ex = D.build_passkey(tok, n=10, lengths=(256, 512), depths=5, seed=0, max_new=16, max_pos=4096)
    for e in ex:
        assert "needle_span" in e
        a, b = e["needle_span"]
        assert 0 <= a < b <= e["ids"].numel()
        dec = tok.decode(e["ids"][a:b].tolist())
        digits = "".join(c for c in dec if c.isdigit())
        assert digits == e["answer"], (dec, e["answer"], e["needle_span"])


# --------------------------------------------------------------------------- tracking off = no change


def test_tracking_off_no_summary_and_identical_generation():
    """needle_span=None => _DECODE.last_needle is None and generation is byte-identical to the tracked
    run (tracking is read-only over the alive cache)."""
    m = _tiny()
    ids = _ids()
    for method in ["topmass_evict", "h2o", "snapkv_r", "quest", "targeted_bal"]:
        g_off = generate_with_eviction(m, ids, method, 6, 10)
        assert _DECODE.last_needle is None, f"summary leaked with tracking off (method {method})"
        g_on = generate_with_eviction(m, ids, method, 6, 10, needle_span=(2, 6))
        assert torch.equal(g_off, g_on), f"tracking changed generation for method {method}"
        assert _DECODE.last_needle is not None
    # a subsequent untracked run clears the stashed summary again
    generate_with_eviction(m, ids, "h2o", 6, 10)
    assert _DECODE.last_needle is None


# --------------------------------------------------------------------------- tracking on = valid range


def test_tracking_survival_in_unit_range():
    """Every summary value is in [0,1] (or nan for an empty split); a biting budget yields <1 survival
    somewhere."""
    m = _tiny()
    ids = _ids()
    generate_with_eviction(m, ids, "h2o", 6, 10, needle_span=(2, 6))
    s = _DECODE.last_needle
    assert set(s) == set(NEEDLE_FIELDS)
    for k, v in s.items():
        assert math.isnan(v) or (0.0 <= v <= 1.0), (k, v)
    # no split map supplied -> flat splits are empty (nan), overall/non-flat are real fractions
    assert math.isnan(s["needle_prefill_flat"]) and math.isnan(s["needle_final_flat"])
    assert 0.0 <= s["needle_prefill_mean"] <= 1.0
    # the needle cannot all survive a tight budget across every cell (some eviction happened)
    assert s["needle_final_mean"] < 1.0


def test_s_geq_n_survival_one_everywhere():
    """s >= final cache length => no eviction => needle survival 1.0 in every field, incl. the split."""
    m = _tiny()
    ids = _ids()
    split = {0: {0, 1}, 1: {2, 3}}                              # some flat heads in layers 0 and 1
    generate_with_eviction(m, ids, "topmass_evict", 200, 10, needle_span=(2, 6), split_cells=split)
    s = _DECODE.last_needle
    for k, v in s.items():
        assert v == 1.0, (k, v)                                # everything alive


# --------------------------------------------------------------------------- flat/non-flat split logic


def test_needle_survival_summary_split_hand_checked():
    """needle_survival_summary aggregates per-cell fractions with the flat/non-flat split exactly."""
    pre = {0: torch.tensor([1.0, 0.5, 0.0, 0.0]), 1: torch.tensor([1.0, 1.0, 0.5, 0.0])}
    fin = {0: torch.tensor([0.5, 0.5, 0.0, 0.0]), 1: torch.tensor([1.0, 0.0, 0.5, 0.0])}
    split = {0: {0, 1}, 1: {2}}                                # flat: (0,0),(0,1),(1,2)
    s = needle_survival_summary(pre, fin, split)
    assert abs(s["needle_prefill_mean"] - 0.5) < 1e-9          # 4.0/8
    assert abs(s["needle_final_mean"] - 0.3125) < 1e-9         # 2.5/8
    assert abs(s["needle_prefill_flat"] - 2.0 / 3) < 1e-9      # [1,0.5,0.5]
    assert abs(s["needle_prefill_peaked"] - 0.4) < 1e-9        # [0,0,1,1,0]
    assert abs(s["needle_final_flat"] - 0.5) < 1e-9            # [0.5,0.5,0.5]
    assert abs(s["needle_final_peaked"] - 0.2) < 1e-9          # [0,0,1,0,0]

    # no flat cells -> flat splits are nan, non-flat == overall
    s2 = needle_survival_summary(pre, fin, {})
    assert math.isnan(s2["needle_prefill_flat"]) and math.isnan(s2["needle_final_flat"])
    assert abs(s2["needle_prefill_peaked"] - 0.5) < 1e-9
    assert abs(s2["needle_final_peaked"] - 0.3125) < 1e-9


def test_flat_nonflat_split_consistent_with_map_in_run():
    """In a real (tiny-model) run the flat/non-flat split is drawn from the supplied map: with a biting
    budget the overall mean lies within [min, max] of the flat and non-flat means (they partition the
    cells)."""
    m = _tiny()
    ids = _ids()
    split = {0: {0, 2}, 1: {1}, 2: {0, 3}}
    generate_with_eviction(m, ids, "h2o", 6, 12, needle_span=(1, 5), split_cells=split)
    s = _DECODE.last_needle
    for part in ("needle_final_flat", "needle_final_peaked"):
        assert math.isnan(s[part]) or (0.0 <= s[part] <= 1.0)
    lo = min(s["needle_final_flat"], s["needle_final_peaked"])
    hi = max(s["needle_final_flat"], s["needle_final_peaked"])
    assert lo - 1e-9 <= s["needle_final_mean"] <= hi + 1e-9    # overall between the two partitions
