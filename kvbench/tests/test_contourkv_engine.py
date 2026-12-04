"""Verification of the ContourKV engine rule (presses/contourkv_engine.py).

The rule's keep is the floor-only allocation over the window rank, so this checks the recency
window, the allocation on a hand-computed toy, the per-layer rectangle the engine meters, the
decode-time keep, and the window score against the reference SnapKV pooling, each with the
sabotage leg it must detect.
"""

from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kvbench.engine.generation import generate_case
from kvbench.engine.metering import TorchPeakMemoryMeter
from kvbench.engine.needle import NeedleRuleIds, build_needle_case
from kvbench.presses.contourkv import floor_only_allocate
from kvbench.presses.contourkv_engine import (
    ContourKVEngineError,
    ContourKVEngineRule,
    recency_window,
    snapkv_pool,
    window_rank_scores,
)


def test_recency_window_matches_snapkv_floor() -> None:
    # w(T) = max(1, min(32, T//2)) capped to min(T, n); the last w positions.
    assert recency_window(256, 4096) == list(range(4064, 4096))   # w=32
    assert recency_window(4, 10) == [8, 9]                        # w=2
    assert recency_window(10, 3) == [0, 1, 2]                     # capped to n
    assert recency_window(2, 1) == [0]                            # capped to T and n


class _StepClock:
    def __init__(self) -> None:
        self.value = 0

    def now_ns(self) -> int:
        self.value += 1_000_000
        return self.value


def _tiny_model() -> LlamaForCausalLM:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=512,
            attention_dropout=0.0,
            eos_token_id=None,
        )
        # sdpa: the floor_only base keep is a ragged per-layer cache, which the eager global
        # causal mask cannot decode; the post-rotary query seam is captured at the rotary op,
        # so it works on the sdpa path all the same.
        config._attn_implementation = "sdpa"
        return LlamaForCausalLM(config).eval()


def _case(length: int = 48):
    needle = (2, 3, 2)
    return build_needle_case(
        haystack_token_ids=tuple(4 + i % 40 for i in range(length - len(needle))),
        needle_token_ids=needle,
        question_token_ids=(1, 1),
        answer_token_ids=(0,),
        document_token_count=length,
        needle_start_token=10,
        requested_depth=0.25,
        generation_seed=7,
        repetition_index=0,
        rules=NeedleRuleIds(
            corpus_assembly="test-only-corpus-v1",
            fact="test-only-fact-v1",
            question="test-only-question-v1",
            depth="test-only-depth-v1",
            prompt="test-only-prompt-v1",
            scoring="test-only-score-v1",
        ),
        corpus_record_ids=("test-only-row",),
    )


def test_rule_declares_the_four_seams() -> None:
    rule = ContourKVEngineRule(kept_tokens=8, doc_len=48)
    assert rule.identifier == "contourkv-engine-v1"
    # the keep comes from the key/query seams (no attention weights needed), and the ragged
    # floor_only rectangle is realized through the determines_layer_budget seam.
    assert rule.requires_attentions is False
    assert rule.requires_keys and rule.requires_queries and rule.determines_layer_budget
    with pytest.raises(ContourKVEngineError):
        ContourKVEngineRule(kept_tokens=1)


# --------------------------------------------------------------------------- #
# The floor_only keep and its rectangle realization
# --------------------------------------------------------------------------- #


def test_floor_only_reproduces_the_hand_computed_toy() -> None:
    """The keep is the floor_only allocation. On a hand-computed toy (T=2 -> recency
    floor {last 1}, budget 5 = floor_total 2 + remainder 3, a rank that fills A then B) it
    reproduces the exact per-cell kept sets A=[0,1,2], B=[0,2]."""
    # a score whose global (-score, cell, pos) order fills A:0, A:1, B:0 as the top-3 non-floor.
    score_by_cell = {
        (0, 0): torch.tensor([9.0, 8.0, 5.0]),  # cell "A"
        (0, 1): torch.tensor([7.0, 6.0, 4.0]),  # cell "B"
    }
    assign, diag = floor_only_allocate(score_by_cell, 2, 5)
    assert assign[(0, 0)] == [0, 1, 2]
    assert assign[(0, 1)] == [0, 2]
    assert sum(len(v) for v in assign.values()) == 5
    assert diag["remainder"] == 3 and diag["granted"] == 0 and diag["variant"] == "floor_only"
    # SABOTAGE: a perturbed remainder (wrong rank) would move a kept position.
    perturbed = {(0, 0): torch.tensor([1.0, 1.0, 1.0]), (0, 1): torch.tensor([9.0, 9.0, 9.0])}
    assert floor_only_allocate(perturbed, 2, 5)[0] != assign


def test_prefill_keep_is_the_floor_only_rectangle_realized_by_the_engine() -> None:
    """The rule's realized prefill keep is exactly the floor_only
    rectangle build_layer_selections produces from the same window-rank score, and the engine
    meters that per-layer rectangle, not a uniform scalar count."""
    case = _case(48)
    rule = ContourKVEngineRule(kept_tokens=8, doc_len=len(case.document_token_ids))
    result = generate_case(
        model=_tiny_model(),
        case=case,
        max_new_tokens=2,
        generation_seed=5,
        query_visible_to_attachment=True,
        eviction_rule=rule,
        kept_tokens_per_kv_head=8,
        clock=_StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )
    prefill = result.cache_events[0]
    assert prefill.phase == "prefill"
    # a genuine ragged per-layer rectangle, metered as the realized bytes (no scalar count).
    assert prefill.per_layer_kept_tokens is not None
    assert prefill.per_layer_kept_tokens == rule.per_layer_rectangle
    record = prefill.to_record()
    assert "per_layer_kept_tokens" in record and "kept_tokens_per_kv_head" not in record
    for layer_index, rectangle in enumerate(prefill.per_layer_kept_tokens):
        assert prefill.after.layers[layer_index].tokens == rectangle
    # the compression keep is floor_only: floor_total + global remainder == T * n_cells.
    n_cells = 2  # 2 layers x 1 kv head
    assert rule.alloc_diag["floor_total"] + rule.alloc_diag["remainder"] == 8 * n_cells
    assert rule.alloc_diag["variant"] == "floor_only"


def test_rule_runs_through_engine_and_keeps_every_key_at_decode() -> None:
    case = _case(48)
    rule = ContourKVEngineRule(kept_tokens=8, doc_len=len(case.document_token_ids))
    result = generate_case(
        model=_tiny_model(),
        case=case,
        max_new_tokens=4,
        generation_seed=5,
        query_visible_to_attachment=True,
        eviction_rule=rule,
        kept_tokens_per_kv_head=8,
        clock=_StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )
    # one prefill event + one per decode step; every event meters its realized per-layer keep.
    assert len(result.cache_events) == 4
    for event in result.cache_events:
        assert event.per_layer_kept_tokens is not None
    # the compression keep is fixed: each decode step keeps every present key, so a layer
    # grows by exactly the one appended token per step and nothing is evicted after prefill.
    prefill = result.cache_events[0]
    for step, event in enumerate(result.cache_events[1:], start=1):
        assert event.per_layer_kept_tokens == tuple(
            rectangle + step for rectangle in prefill.per_layer_kept_tokens
        )
    telemetry = rule.telemetry()
    assert telemetry["base_keep"] == "ContourKV allocation (window rank, no repeat pass)"
    assert telemetry["per_layer_rectangle"] == rule.per_layer_rectangle
    assert telemetry["window_diag"] is None


# --------------------------------------------------------------------------- #
# The window remainder SCORE itself (the "window" rank source) + sabotage
# --------------------------------------------------------------------------- #


def _reference_snapkv_scores():
    """The measurement code's SnapKV pooling (measurement/code/eviction_rules.py
    snapkv_scores), imported from the repository's measurement/ folder for the cross-check
    only; its modules are removed from sys.modules and sys.path afterwards."""
    import sys
    from pathlib import Path

    reference = Path(__file__).resolve().parents[2] / "measurement" / "code"
    if not (reference / "eviction_rules.py").is_file():
        pytest.skip(f"measurement/code reference not found at {reference}")
    sys.path.insert(0, str(reference))
    try:
        from eviction_rules import snapkv_scores  # noqa: E402
    except ImportError as exc:
        pytest.skip(f"measurement/code reference not importable: {exc}")
    finally:
        sys.path.remove(str(reference))
        for name in ("eviction_rules", "metrics", "best_subset"):
            sys.modules.pop(name, None)
    return snapkv_scores


def test_window_rank_score_matches_the_reference_snapkv_pooling() -> None:
    """The window remainder SCORE: the SnapKV pooling is byte-for-byte the measurement code's
    snapkv_scores (kernel=7/pool=max), and the full q/k -> window-row softmax -> group+window
    sum -> pool path reproduces it on a toy. A wrong pooling is detected."""
    snapkv_scores = _reference_snapkv_scores()

    # (i) the pooling is byte-exact with snapkv_scores (max/k7 and the avg leg).
    torch.manual_seed(0)
    wsum = torch.rand(20)
    ref_max7 = snapkv_scores(wsum.unsqueeze(0), kernel=7, pool="max")
    assert torch.equal(snapkv_pool(wsum, 7, "max"), ref_max7)
    assert torch.equal(
        snapkv_pool(wsum, 7, "avg"), snapkv_scores(wsum.unsqueeze(0), kernel=7, pool="avg")
    )

    # (ii) SABOTAGE: the convention is max/k7; the wrong pool or kernel is NOT the reference score.
    assert not torch.equal(snapkv_pool(wsum, 7, "avg"), ref_max7)
    assert not torch.equal(snapkv_pool(wsum, 3, "max"), ref_max7)

    # (iii) the full path: window_rank_scores (q/k -> softmax -> group+window sum -> SnapKV pool)
    #       reproduces the reference score from the SAME window-row attention.
    torch.manual_seed(1)
    hq, n_kv, n_keys, hd = 2, 1, 8, 4
    rep = hq // n_kv
    q = torch.randn(hq, n_keys, hd)
    k = torch.randn(n_kv, n_keys, hd)
    scaling = hd ** -0.5
    window = [6, 7]  # the last w=2 rows
    mine = window_rank_scores(q, k, scaling, None, window, n_kv, rep, kernel=7, pool="max")[0]
    # reference: the window rows' causal softmax attention, group + window summed, then pooled.
    col = torch.arange(n_keys)
    causal = col.view(1, -1) <= torch.tensor(window).view(-1, 1)
    logits = (
        (q[:, window, :].reshape(rep * len(window), hd) @ k[0].transpose(0, 1)) * scaling
    ).view(rep, len(window), n_keys)
    attn = torch.softmax(
        logits.masked_fill(~causal.view(1, len(window), n_keys), float("-inf")), dim=-1
    )
    ref = snapkv_scores(attn.sum(dim=(0, 1)).unsqueeze(0), kernel=7, pool="max")
    assert torch.allclose(mine, ref, atol=1e-6)
