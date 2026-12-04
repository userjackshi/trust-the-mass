from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kvbench.engine.generation import EvictionContext, generate_case
from kvbench.engine.metering import TorchPeakMemoryMeter
from kvbench.engine.needle import NeedleRuleIds, build_needle_case


class StepClock:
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
        config._attn_implementation = "sdpa"
        return LlamaForCausalLM(config).eval()


def _case():
    needle = (2, 3, 2)
    length = 48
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


class ValueAwareKeepRecent:
    identifier = "test-only-value-aware-keep-recent-v1"
    requires_attentions = False
    requires_values = True

    def __init__(self, kept: int) -> None:
        self.kept = kept
        self.seen_value_shapes: list[tuple[int, ...]] = []

    def select(self, context: EvictionContext):
        assert context.cache_values is not None
        assert len(context.cache_values) == len(context.cache_positions)
        self.seen_value_shapes = [tuple(v.shape) for v in context.cache_values]
        selections = []
        for positions in context.cache_positions:
            length = positions.shape[-1]
            idx = torch.arange(length - self.kept, length)
            selections.append(idx.reshape(1, 1, -1).expand(*positions.shape[:2], -1))
        return tuple(selections)


class BlindKeepRecent(ValueAwareKeepRecent):
    identifier = "test-only-blind-keep-recent-v1"
    requires_values = False

    def select(self, context: EvictionContext):
        assert context.cache_values is None
        selections = []
        for positions in context.cache_positions:
            length = positions.shape[-1]
            idx = torch.arange(length - self.kept, length)
            selections.append(idx.reshape(1, 1, -1).expand(*positions.shape[:2], -1))
        return tuple(selections)


def _run(rule):
    return generate_case(
        model=_tiny_model(),
        case=_case(),
        max_new_tokens=2,
        generation_seed=5,
        query_visible_to_attachment=True,
        eviction_rule=rule,
        kept_tokens_per_kv_head=8,
        clock=StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )


def test_value_requesting_rule_receives_cache_values_with_cache_shapes() -> None:
    rule = ValueAwareKeepRecent(kept=8)
    result = _run(rule)
    assert result.cache_events
    assert rule.seen_value_shapes
    for shape in rule.seen_value_shapes:
        assert len(shape) == 4 and shape[0] == 1 and shape[1] == 1 and shape[3] == 8


def test_rule_without_declaration_receives_no_cache_values() -> None:
    result = _run(BlindKeepRecent(kept=8))
    assert result.cache_events
