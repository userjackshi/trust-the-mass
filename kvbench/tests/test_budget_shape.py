from __future__ import annotations

import random

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kvbench.engine.generation import EvictionContext, generate_case
from kvbench.engine.metering import TorchPeakMemoryMeter
from kvbench.engine.needle import NeedleRuleIds, build_needle_case
from kvbench.runner.budget_shape import (
    BudgetShapeError,
    rectangularize_layer_budgets,
)


# --------------------------------------------------------------------------- #
# Unit tests: hand-computed cases
# --------------------------------------------------------------------------- #


def test_already_rectangular_is_identity() -> None:
    shaped = rectangularize_layer_budgets([[8, 8, 8], [4, 4]])
    assert shaped.per_layer_rectangle == (8, 4)
    assert shaped.logical_total == 32
    assert shaped.rectangular_total == 32
    assert shaped.padding_overhead_fraction == 0.0
    assert [layer.padding for layer in shaped.per_layer] == [0, 0]


def test_single_head_layers_are_identity() -> None:
    # A layer of one head is its own maximum, so rectangularization is a no-op.
    shaped = rectangularize_layer_budgets([[5], [9], [2]])
    assert shaped.per_layer_rectangle == (5, 9, 2)
    assert shaped.logical_total == 16
    assert shaped.rectangular_total == 16
    assert shaped.padding_overhead_fraction == 0.0


def test_hand_computed_ragged_accounting() -> None:
    # layer 0: heads [1, 3] -> rect 3, rectangular 6, logical 4, padding 2
    # layer 1: heads [10, 0, 0] -> rect 10, rectangular 30, logical 10, padding 20
    shaped = rectangularize_layer_budgets([[1, 3], [10, 0, 0]])
    assert shaped.per_layer_rectangle == (3, 10)
    assert shaped.logical_total == 14
    assert shaped.rectangular_total == 36
    assert shaped.padding_overhead_fraction == pytest.approx((36 - 14) / 14)
    first, second = shaped.per_layer
    assert (first.rectangle, first.rectangular_kept, first.logical_kept, first.padding) == (3, 6, 4, 2)
    assert (second.rectangle, second.rectangular_kept, second.logical_kept, second.padding) == (10, 30, 10, 20)


def test_zero_budget_heads_yield_zero_rectangle_with_floor_note() -> None:
    # A layer whose heads are all zero rectangularizes to zero. The pure rule reports
    # the zero honestly; the engine's floor of one kept token per head
    # (engine/cache.py rejects kept < 1) is a downstream realization concern.
    shaped = rectangularize_layer_budgets([[0, 0]])
    assert shaped.per_layer_rectangle == (0,)
    assert shaped.logical_total == 0
    assert shaped.rectangular_total == 0
    assert shaped.padding_overhead_fraction == 0.0

    # A mixed layer with some zero heads still rectangularizes to the layer maximum.
    mixed = rectangularize_layer_budgets([[0, 5, 0]])
    assert mixed.per_layer_rectangle == (5,)
    assert mixed.logical_total == 5
    assert mixed.rectangular_total == 15
    assert mixed.padding_overhead_fraction == pytest.approx(2.0)


def test_inverse_check_rectangle_dominates_and_is_achieved() -> None:
    budgets = [[1, 7, 3], [4, 4], [0, 9]]
    shaped = rectangularize_layer_budgets(budgets)
    for layer, heads in zip(shaped.per_layer, budgets):
        assert all(layer.rectangle >= value for value in heads)  # dominates every head
        assert layer.rectangle == max(heads)  # layerwise maximum achieved
        assert layer.rectangular_kept == layer.head_count * layer.rectangle


@pytest.mark.parametrize(
    "budgets, message",
    [
        ([], "at least one layer"),
        ([[]], "no heads"),
        ([[1, -2]], "nonnegative"),
        ([[1, 2.0]], "must be an integer"),
        ([[1, True]], "must be an integer"),
        ([1, 2], "sequence of per-head budgets"),
        ("48", "sequence of per-layer sequences"),
    ],
)
def test_invalid_budgets_are_refused(budgets, message: str) -> None:
    with pytest.raises(BudgetShapeError, match=message):
        rectangularize_layer_budgets(budgets)


# --------------------------------------------------------------------------- #
# Property sweep: random ragged vectors
# --------------------------------------------------------------------------- #


def test_property_random_ragged_vectors() -> None:
    generator = random.Random(20260721)
    for _ in range(2000):
        num_layers = generator.randint(1, 12)
        budgets = [
            [generator.randint(0, 2048) for _ in range(generator.randint(1, 10))]
            for _ in range(num_layers)
        ]
        shaped = rectangularize_layer_budgets(budgets)

        # The rectangle dominates every head pointwise and is the layerwise maximum.
        assert len(shaped.per_layer_rectangle) == num_layers
        for rectangle, heads in zip(shaped.per_layer_rectangle, budgets):
            assert rectangle == max(heads)
            assert all(rectangle >= value for value in heads)

        # Accounting identities hold exactly.
        assert shaped.logical_total == sum(sum(heads) for heads in budgets)
        assert shaped.rectangular_total == sum(
            len(heads) * max(heads) for heads in budgets
        )
        assert shaped.logical_total <= shaped.rectangular_total
        for layer in shaped.per_layer:
            assert layer.padding == layer.rectangular_kept - layer.logical_kept
            assert layer.padding >= 0
        if shaped.logical_total > 0:
            assert shaped.padding_overhead_fraction == pytest.approx(
                (shaped.rectangular_total - shaped.logical_total) / shaped.logical_total
            )
            assert shaped.padding_overhead_fraction >= 0.0
        else:
            assert shaped.padding_overhead_fraction == 0.0


# --------------------------------------------------------------------------- #
# CPU engine smoke: the engine meters the realized rectangle, not the ragged keep
# --------------------------------------------------------------------------- #


_HEAD_DIM = 8
_FLOAT32_BYTES = 4


class _StepClock:
    def __init__(self) -> None:
        self.value = 0

    def now_ns(self) -> int:
        self.value += 100
        return self.value


class _KeepRecentRule:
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


def _two_kv_head_model() -> LlamaForCausalLM:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=_HEAD_DIM,
            max_position_embeddings=8192,
            bos_token_id=1,
            eos_token_id=None,
            pad_token_id=0,
            attention_dropout=0.0,
        )
        config._attn_implementation = "sdpa"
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


def test_engine_meters_the_realized_rectangle_not_the_ragged_keep() -> None:
    # A genuinely ragged budget over one layer's two KV heads. Rectangularization
    # raises head 0 from 5 to the layer maximum 8; the ragged keep is 13 tokens but
    # the realized rectangle occupies 16.
    ragged = [[5, 8]]
    shaped = rectangularize_layer_budgets(ragged)
    assert shaped.per_layer_rectangle == (8,)
    assert shaped.logical_total == 13
    assert shaped.rectangular_total == 16
    rectangle = shaped.per_layer_rectangle[0]

    result = generate_case(
        model=_two_kv_head_model(),
        case=_case(),
        max_new_tokens=1,
        generation_seed=11,
        query_visible_to_attachment=False,
        eviction_rule=_KeepRecentRule(rectangle),
        kept_tokens_per_kv_head=rectangle,
        clock=_StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )

    # One prefill eviction event to the rectangle.
    assert len(result.cache_events) == 1
    after = result.cache_events[0].after
    assert after.layers[0].tokens == rectangle
    assert after.layers[0].kv_heads == 2

    # The engine's real-byte meter charges the rectangle, mirroring the needle-engine gate's
    # kept_layer_bytes formula: (key_head_dim + value_head_dim) * element_size per kept
    # (head, token). rectangular_total already sums head_count * rectangle over the
    # cache, so its byte image is the whole cache's logical bytes.
    per_head_token_bytes = (_HEAD_DIM + _HEAD_DIM) * _FLOAT32_BYTES
    rectangle_bytes = shaped.rectangular_total * per_head_token_bytes
    ragged_keep_bytes = shaped.logical_total * per_head_token_bytes

    assert after.total_logical_bytes == rectangle_bytes  # charges the realized rectangle
    assert after.total_logical_bytes != ragged_keep_bytes  # never the smaller ragged keep
    # Compact backing storage: the metered bytes are physically realized, not a view.
    assert after.total_backing_storage_bytes == after.total_logical_bytes
