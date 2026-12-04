from __future__ import annotations

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kvbench.engine.generation import (
    EvictionContext,
    GenerationEngineError,
    generate_case,
)
from kvbench.engine.metering import TorchPeakMemoryMeter
from kvbench.engine.needle import NeedleRuleIds, build_needle_case


class StepClock:
    def __init__(self) -> None:
        self.value = 0

    def now_ns(self) -> int:
        self.value += 100
        return self.value


class KeepRecentRule:
    identifier = "test-only-keep-recent-v1"
    requires_attentions = False

    def __init__(self, kept_tokens: int) -> None:
        self.kept_tokens = kept_tokens

    def select(self, context: EvictionContext):
        selections = []
        for positions in context.cache_positions:
            start = positions.shape[-1] - self.kept_tokens
            indices = torch.arange(start, positions.shape[-1], dtype=torch.long)
            selections.append(indices.reshape(1, 1, -1).expand(*positions.shape[:2], -1))
        return tuple(selections)


def _model(*, eager: bool = False) -> LlamaForCausalLM:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=8192,
            bos_token_id=1,
            eos_token_id=None,
            pad_token_id=0,
            attention_dropout=0.0,
        )
        config._attn_implementation = "eager" if eager else "sdpa"
        return LlamaForCausalLM(config).eval()


def _case(length: int = 64):
    needle = (2, 3, 2)
    haystack = tuple(4 + index % 50 for index in range(length - len(needle)))
    return build_needle_case(
        haystack_token_ids=haystack,
        needle_token_ids=needle,
        question_token_ids=(1, 1),
        answer_token_ids=(0, 0, 0),
        document_token_count=length,
        needle_start_token=17,
        requested_depth=0.25,
        generation_seed=9,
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


def test_tiny_cpu_model_runs_prefill_decode_and_physical_eviction() -> None:
    result = generate_case(
        model=_model(),
        case=_case(),
        max_new_tokens=3,
        generation_seed=11,
        query_visible_to_attachment=False,
        eviction_rule=KeepRecentRule(kept_tokens=8),
        kept_tokens_per_kv_head=8,
        clock=StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )
    assert len(result.generated_token_ids) == 3
    assert len(result.cache_events) == 3
    assert all(event.after.layers[0].tokens == 8 for event in result.cache_events)
    assert all(
        event.after.total_backing_storage_bytes == event.after.total_logical_bytes
        for event in result.cache_events
    )
    assert result.timing.generated_token_count == 3
    assert result.device_memory.peak_gpu_memory_available is False


def test_attention_request_is_grouped_to_kv_heads_before_rule_receives_it() -> None:
    class InspectingRule(KeepRecentRule):
        requires_attentions = True

        def __init__(self) -> None:
            super().__init__(kept_tokens=8)
            self.grouped_shapes: list[tuple[int, ...]] = []

        def select(self, context: EvictionContext):
            assert context.grouped_attentions is not None
            self.grouped_shapes.extend(tuple(value.shape) for value in context.grouped_attentions)
            return super().select(context)

    rule = InspectingRule()
    generate_case(
        model=_model(eager=True),
        case=_case(32),
        max_new_tokens=2,
        generation_seed=11,
        query_visible_to_attachment=True,
        eviction_rule=rule,
        kept_tokens_per_kv_head=8,
        clock=StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )
    assert rule.grouped_shapes[0][1] == 1


def test_sabotage_wrong_required_device_is_rejected_before_inference() -> None:
    try:
        generate_case(
            model=_model(),
            case=_case(),
            max_new_tokens=1,
            generation_seed=11,
            query_visible_to_attachment=False,
            eviction_rule=KeepRecentRule(kept_tokens=8),
            kept_tokens_per_kv_head=8,
            clock=StepClock(),
            peak_memory_meter=TorchPeakMemoryMeter(),
            required_device_type="cuda",
        )
    except GenerationEngineError as exc:
        assert "required device" in str(exc)
    else:
        raise AssertionError("wrong-device sabotage unexpectedly passed")

