"""Verification of the engine-side H2O baseline against its reference convention.

The reference convention is the cache-faithful H2O simulation in measurement/code
(eviction_rules.py sequential_evict, rule "h2o", and h2o_subset; decode_eviction.py
_h2o_prefill_alive): prefill keeps
the r most recent plus top-(s - r) accumulated column mass with r = s // 2; each
decode step adds the survivor-renormalised attention row to the accumulator and
evicts the minimum-accumulated survivor outside the r most recent. The replica below
is a straight-line reimplementation of exactly that convention over ORIGINAL key
indices; the engine rule operates over compacted cache positions, and the test composes
its selections through a position ledger to compare against the replica at every step.

The rule's per-key STATISTIC (the accumulated column mass at prefill, the live survivor row
at decode) is recomputed STREAMING from the post-rotary q/k seams (requires_attentions is
False), checked in tests/test_streaming_attention.py. The SELECTION
convention (_apply_prefill / _apply_decode) reads only that statistic, so this test drives those
two methods directly with the synthetic statistic and proves they match the reference exactly;
group width one makes the grouped row identical to the head row, so the comparison is exact.
"""

from __future__ import annotations

import pytest
import torch

from kvbench.engine.generation import generate_case
from kvbench.engine.metering import TorchPeakMemoryMeter
from kvbench.engine.needle import NeedleRuleIds, build_needle_case
from kvbench.presses.h2o import H2OEngineError, H2OEngineRule, h2o_prefill_keep
from transformers import LlamaConfig, LlamaForCausalLM


def _random_rows(total: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(total, total, generator=generator, dtype=torch.float64) * 2.0
    mask = torch.tril(torch.ones(total, total, dtype=torch.bool))
    logits = logits.masked_fill(~mask, float("-inf"))
    return torch.softmax(logits, dim=-1)


def _replica(rows: torch.Tensor, prefill_len: int, s: int, *, recency: bool = True):
    """Reference-convention survivors over original indices, step by step."""
    r = s // 2 if recency else 0
    accumulated = rows[:prefill_len].sum(dim=0).clone()
    prefix_len = prefill_len - (s // 2)
    keep = []
    if s // 2 > 0:
        keep.extend(range(prefill_len - (s // 2), prefill_len))
    heavy = torch.topk(accumulated[:prefix_len], s - (s // 2)).indices.tolist()
    survivors = sorted(set(heavy) | set(keep))
    trail = [list(survivors)]
    for t in range(prefill_len, rows.shape[0]):
        survivors.append(t)
        row = rows[t, survivors]
        row = row / row.sum()
        for local, original in enumerate(survivors):
            accumulated[original] += row[local]
        if len(survivors) > s:
            scores = [accumulated[j].item() for j in survivors]
            protect = len(survivors) - r
            candidates = scores[:protect] if r > 0 else scores
            victim_local = min(range(len(candidates)), key=candidates.__getitem__)
            survivors.pop(victim_local)
        trail.append(list(survivors))
    return trail


def _run_rule(rows: torch.Tensor, prefill_len: int, s: int):
    """Drive the H2O selection convention the way the engine does, but feed the per-key
    statistic directly (the score's SOURCE is the streaming q/k recompute;
    the SELECTION methods below are unchanged). Return the original-index trail."""
    rule = H2OEngineRule(kept_tokens=s)
    # prefill accumulated column mass == the eager grouped[0].sum(dim=1); one KV head.
    accumulated = rows[:prefill_len, :prefill_len].sum(dim=0).reshape(1, -1).float()
    selection = rule._apply_prefill(0, accumulated)
    original = selection[0, 0].tolist()
    trail = [list(original)]
    for t in range(prefill_len, rows.shape[0]):
        original.append(t)
        row = rows[t, original]
        row = (row / row.sum()).reshape(1, -1).float()  # (kv=1, keys) live survivor row
        selection = rule._apply_decode(0, row)
        original = [original[i] for i in selection[0, 0].tolist()]
        trail.append(list(original))
    return trail


def test_prefill_matches_reference_convention() -> None:
    rows = _random_rows(30, seed=7)
    for s in (4, 6, 8):
        accumulated = rows[:20, :20].sum(dim=0)
        ours = h2o_prefill_keep(accumulated.float(), s).tolist()
        reference = _replica(rows, 20, s)[0]
        assert ours == reference, f"prefill mismatch at s={s}"


@pytest.mark.parametrize("seed", [3, 11, 29])
def test_decode_sequence_matches_reference_convention(seed: int) -> None:
    rows = _random_rows(34, seed=seed)
    ours = _run_rule(rows, prefill_len=22, s=6)
    reference = _replica(rows, prefill_len=22, s=6)
    assert ours == reference


def test_recency_protection_is_load_bearing() -> None:
    """Sabotage guard: removing the recent-window protection must change the
    trajectory on at least one seed, proving the comparison can fail."""
    diverged = False
    for seed in (3, 11, 29, 41):
        rows = _random_rows(34, seed=seed)
        with_protection = _replica(rows, prefill_len=22, s=6, recency=True)
        without = _replica(rows, prefill_len=22, s=6, recency=False)
        if with_protection != without:
            diverged = True
            break
    assert diverged, "recency protection never mattered; the equivalence is vacuous"


def test_rule_flags_are_streaming_and_sdpa_capable() -> None:
    rule = H2OEngineRule(kept_tokens=6)
    assert rule.identifier == "h2o-engine-v2"
    # No attention map; the statistic streams from the key/query seams.
    assert rule.requires_attentions is False
    assert rule.requires_keys is True and rule.requires_queries is True
    assert rule.requires_values is False


def test_rule_contract_errors() -> None:
    with pytest.raises(H2OEngineError):
        H2OEngineRule(kept_tokens=1)
    # A decode statistic with no prefill snapshot is out of step with the cache.
    rule = H2OEngineRule(kept_tokens=4)
    with pytest.raises(H2OEngineError, match="out of step"):
        rule._apply_decode(0, torch.rand(1, 9))
    # select() refuses when the key/query seams are absent.
    other = H2OEngineRule(kept_tokens=4)

    class _NoSeamContext:
        phase = "prefill"
        cache_keys = None
        query_rows = None

    with pytest.raises(H2OEngineError, match="key and query seams"):
        other.select(_NoSeamContext())


# --------------------------------------------------------------------------- #
# End-to-end: the streaming rule runs through the real engine on both attention
# implementations and keeps a UNIFORM (non-ragged) cache, so sdpa decode is safe.
# --------------------------------------------------------------------------- #


def _tiny_model(attn: str) -> LlamaForCausalLM:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        config = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            max_position_embeddings=512, attention_dropout=0.0, eos_token_id=None,
        )
        config._attn_implementation = attn
        return LlamaForCausalLM(config).eval()


def _case(length: int = 40):
    needle = (2, 3, 2)
    return build_needle_case(
        haystack_token_ids=tuple(4 + i % 40 for i in range(length - len(needle))),
        needle_token_ids=needle, question_token_ids=(1, 1), answer_token_ids=(0,),
        document_token_count=length, needle_start_token=10, requested_depth=0.25,
        generation_seed=7, repetition_index=0,
        rules=NeedleRuleIds(
            corpus_assembly="c", fact="f", question="q", depth="d",
            prompt="test-only-prompt-v1", scoring="test-only-score-v1",
        ),
        corpus_record_ids=("test-only-row",),
    )


class _StepClock:
    def __init__(self) -> None:
        self.value = 0

    def now_ns(self) -> int:
        self.value += 1_000_000
        return self.value


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_streaming_rule_runs_end_to_end_with_uniform_cache(attn: str) -> None:
    result = generate_case(
        model=_tiny_model(attn),
        case=_case(),
        max_new_tokens=4,
        generation_seed=5,
        query_visible_to_attachment=True,
        eviction_rule=H2OEngineRule(kept_tokens=8),
        kept_tokens_per_kv_head=8,
        clock=_StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )
    assert len(result.generated_token_ids) == 4
    assert result.cache_events
    # Every eviction keeps a uniform per-KV-head rectangle (kept_tokens_per_kv_head set, no
    # per-layer vector), so the cache is never ragged and the sdpa decode mask stays valid.
    for event in result.cache_events:
        record = event.to_record()
        assert "kept_tokens_per_kv_head" in record
        assert "per_layer_kept_tokens" not in record
