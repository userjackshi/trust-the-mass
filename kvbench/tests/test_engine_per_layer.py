"""Engine per-layer budget seam.

apply_physical_eviction and the generation engine gain an optional per-layer rectangle
vector so a ragged per-(layer, KV-head) allocation rectangularized by
runner/budget_shape.py can be physically realized and metered at its TRUE per-layer
rectangles. These tests pin: the per-layer vector is accepted, the metered bytes equal
the per-layer rectangle formula, and the scalar uniform-count path keeps its scalar
record. The scalar path is also covered by test_physical_cache.py and
test_needle_engine_gate.py.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pytest
import torch
from jsonschema import Draft202012Validator
from transformers import LlamaConfig, LlamaForCausalLM

from kvbench.engine.cache import (
    PhysicalCacheError,
    apply_physical_eviction,
    inspect_cache,
)
from kvbench.engine.generation import EvictionContext, generate_case
from kvbench.engine.metering import TorchPeakMemoryMeter
from kvbench.engine.needle import NeedleRuleIds, build_needle_case
from kvbench.runner.budget_shape import rectangularize_layer_budgets
from kvbench.runner.config import ConfigError, _validate_translated_budget

_FLOAT32_BYTES = 4
_KEY_DIM = 3
_VALUE_DIM = 2


@dataclass
class FakeLayer:
    keys: torch.Tensor
    values: torch.Tensor


@dataclass
class FakeCache:
    layers: list[FakeLayer]


def _two_layer_cache(tokens: int = 6, kv_heads: int = 2) -> FakeCache:
    layers = []
    for layer_index in range(2):
        base = layer_index * 10_000
        keys = (base + torch.arange(kv_heads * tokens * _KEY_DIM, dtype=torch.float32)).reshape(
            1, kv_heads, tokens, _KEY_DIM
        )
        values = (base + 500 + torch.arange(kv_heads * tokens * _VALUE_DIM, dtype=torch.float32)).reshape(
            1, kv_heads, tokens, _VALUE_DIM
        )
        layers.append(FakeLayer(keys=keys, values=values))
    return FakeCache(layers)


# --------------------------------------------------------------------------- #
# apply_physical_eviction: per-layer acceptance and the per-layer byte formula
# --------------------------------------------------------------------------- #


def test_per_layer_vector_realizes_ragged_rectangles_and_meters_them() -> None:
    cache = _two_layer_cache(tokens=6, kv_heads=2)
    # layer 0 keeps 2 per head, layer 1 keeps 4 per head -- a genuinely ragged shape.
    layer0 = torch.tensor([[[0, 5], [1, 4]]], dtype=torch.long)
    layer1 = torch.tensor([[[0, 2, 3, 5], [0, 1, 4, 5]]], dtype=torch.long)
    record = apply_physical_eviction(
        cache, (layer0, layer1), per_layer_kept_tokens=[2, 4]
    )
    assert record.per_layer_kept_tokens == (2, 4)
    assert record.kept_tokens_per_kv_head == 4  # the largest rectangle, single-scalar summary
    assert record.after.layers[0].tokens == 2
    assert record.after.layers[1].tokens == 4

    # per-layer rectangle byte formula: rect * n_kv * (key_dim + value_dim) * element_size
    per_token = (_KEY_DIM + _VALUE_DIM) * _FLOAT32_BYTES
    assert record.after.layers[0].logical_bytes == 2 * 2 * per_token
    assert record.after.layers[1].logical_bytes == 4 * 2 * per_token
    assert record.after.total_logical_bytes == (2 + 4) * 2 * per_token
    # every realized rectangle is compact backing storage (real bytes)
    assert record.after.total_backing_storage_bytes == record.after.total_logical_bytes
    for layer in record.after.layers:
        assert layer.backing_storage_bytes == layer.logical_bytes


def test_per_layer_matches_the_budget_shape_bridge() -> None:
    # A ragged per-(layer, KV-head) budget rectangularized by budget_shape.py yields the
    # per-layer vector the engine consumes; the metered rectangle bytes equal the
    # module's rectangular_total byte image.
    ragged = [[1, 2], [4, 3]]  # per (layer, head) kept counts
    shaped = rectangularize_layer_budgets(ragged)
    assert shaped.per_layer_rectangle == (2, 4)
    cache = _two_layer_cache(tokens=6, kv_heads=2)
    layer0 = torch.tensor([[[0, 5], [1, 4]]], dtype=torch.long)
    layer1 = torch.tensor([[[0, 2, 3, 5], [0, 1, 4, 5]]], dtype=torch.long)
    record = apply_physical_eviction(
        cache, (layer0, layer1), per_layer_kept_tokens=list(shaped.per_layer_rectangle)
    )
    per_token = (_KEY_DIM + _VALUE_DIM) * _FLOAT32_BYTES
    assert record.after.total_logical_bytes == shaped.rectangular_total * per_token


def test_scalar_path_is_regression_identical() -> None:
    # The scalar uniform-count contract is unchanged: same record shape, and the event
    # record carries kept_tokens_per_kv_head with NO per_layer field.
    cache = _two_layer_cache(tokens=6, kv_heads=2)
    layer0 = torch.tensor([[[0, 2, 5], [1, 3, 4]]], dtype=torch.long)
    layer1 = torch.tensor([[[0, 2, 5], [1, 3, 4]]], dtype=torch.long)
    record = apply_physical_eviction(
        cache, (layer0, layer1), kept_tokens_per_kv_head=3
    )
    assert record.per_layer_kept_tokens is None
    assert record.kept_tokens_per_kv_head == 3
    assert all(layer.tokens == 3 for layer in record.after.layers)


# --------------------------------------------------------------------------- #
# Sabotage: the per-layer contract is as strict as the scalar one
# --------------------------------------------------------------------------- #


def test_sabotage_wrong_length_per_layer_vector_is_rejected() -> None:
    cache = _two_layer_cache()
    layer0 = torch.tensor([[[0, 5], [1, 4]]], dtype=torch.long)
    layer1 = torch.tensor([[[0, 2, 3, 5], [0, 1, 4, 5]]], dtype=torch.long)
    with pytest.raises(PhysicalCacheError, match="one entry for every cache layer"):
        apply_physical_eviction(cache, (layer0, layer1), per_layer_kept_tokens=[2])


def test_sabotage_selection_width_must_match_the_layer_rectangle() -> None:
    cache = _two_layer_cache()
    # layer 1 selection keeps 4 but the declared rectangle is 3.
    layer0 = torch.tensor([[[0, 5], [1, 4]]], dtype=torch.long)
    layer1 = torch.tensor([[[0, 2, 3, 5], [0, 1, 4, 5]]], dtype=torch.long)
    with pytest.raises(PhysicalCacheError, match="selection must match"):
        apply_physical_eviction(cache, (layer0, layer1), per_layer_kept_tokens=[2, 3])


def test_sabotage_both_budgets_at_once_is_rejected() -> None:
    cache = _two_layer_cache()
    layer0 = torch.tensor([[[0, 5], [1, 4]]], dtype=torch.long)
    layer1 = torch.tensor([[[0, 5], [1, 4]]], dtype=torch.long)
    with pytest.raises(PhysicalCacheError, match="not both"):
        apply_physical_eviction(
            cache, (layer0, layer1), kept_tokens_per_kv_head=2, per_layer_kept_tokens=[2, 2]
        )


def test_sabotage_nonpositive_per_layer_entry_is_rejected() -> None:
    cache = _two_layer_cache()
    layer0 = torch.tensor([[[0, 5], [1, 4]]], dtype=torch.long)
    layer1 = torch.tensor([[[0, 5], [1, 4]]], dtype=torch.long)
    with pytest.raises(PhysicalCacheError, match="must be positive"):
        apply_physical_eviction(cache, (layer0, layer1), per_layer_kept_tokens=[2, 0])


# --------------------------------------------------------------------------- #
# Generation engine end-to-end: a per-layer rule realizes ragged rectangles
# --------------------------------------------------------------------------- #


class _StepClock:
    def __init__(self) -> None:
        self.value = 0

    def now_ns(self) -> int:
        self.value += 100
        return self.value


class _PerLayerKeepRecentRule:
    identifier = "test-only-per-layer-keep-recent-v1"
    requires_attentions = False

    def __init__(self, per_layer_kept_tokens):
        self.per_layer_kept_tokens = list(per_layer_kept_tokens)

    def select(self, context: EvictionContext):
        selections = []
        for layer_index, positions in enumerate(context.cache_positions):
            keep = self.per_layer_kept_tokens[layer_index]
            start = positions.shape[-1] - keep
            indices = torch.arange(start, positions.shape[-1], dtype=torch.long)
            selections.append(indices.reshape(1, 1, -1).expand(*positions.shape[:2], -1))
        return tuple(selections)


def _two_layer_model() -> LlamaForCausalLM:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(91)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=8192,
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


def test_generate_case_realizes_per_layer_rectangles() -> None:
    # A ragged per-(layer, head) allocation -> per-layer rectangle vector via the bridge.
    ragged = [[5, 8], [3, 3]]
    shaped = rectangularize_layer_budgets(ragged)
    assert shaped.per_layer_rectangle == (8, 3)
    rectangles = list(shaped.per_layer_rectangle)

    result = generate_case(
        model=_two_layer_model(),
        case=_case(),
        max_new_tokens=3,
        generation_seed=11,
        query_visible_to_attachment=False,
        eviction_rule=_PerLayerKeepRecentRule(rectangles),
        kept_tokens_per_kv_head=None,
        per_layer_kept_tokens=rectangles,
        clock=_StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )
    # one prefill event + two decode events, each realizing the per-layer rectangles.
    assert len(result.cache_events) == 3
    per_token = (8 + 8) * _FLOAT32_BYTES  # head_dim 8 for keys and values
    for event in result.cache_events:
        assert event.per_layer_kept_tokens == (8, 3)
        assert event.after.layers[0].tokens == 8
        assert event.after.layers[1].tokens == 3
        assert event.after.layers[0].logical_bytes == 8 * 2 * per_token
        assert event.after.layers[1].logical_bytes == 3 * 2 * per_token
        assert event.after.total_backing_storage_bytes == event.after.total_logical_bytes
        record = event.to_record()
        assert record["per_layer_kept_tokens"] == [8, 3]
        assert "kept_tokens_per_kv_head" not in record  # per-layer events omit the scalar
    assert result.final_cache.layers[0].tokens == 8
    assert result.final_cache.layers[1].tokens == 3


def test_generate_case_scalar_event_record_is_unchanged() -> None:
    # Regression: the scalar path still emits kept_tokens_per_kv_head and no per-layer key.
    result = generate_case(
        model=_two_layer_model(),
        case=_case(),
        max_new_tokens=2,
        generation_seed=11,
        query_visible_to_attachment=False,
        eviction_rule=_PerLayerKeepRecentRule([5, 5]),
        kept_tokens_per_kv_head=5,
        clock=_StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )
    for event in result.cache_events:
        assert event.per_layer_kept_tokens is None
        record = event.to_record()
        assert record["kept_tokens_per_kv_head"] == 5
        assert "per_layer_kept_tokens" not in record


# --------------------------------------------------------------------------- #
# Config / schema seam: the per_layer translated budget is validated
# --------------------------------------------------------------------------- #

_RUN_SCHEMA = json.loads(
    (Path(__file__).resolve().parents[1] / "configs" / "run.schema.json").read_text(
        encoding="utf-8"
    )
)


def _translated_budget_validator() -> Draft202012Validator:
    schema = {"$defs": _RUN_SCHEMA["$defs"], **_RUN_SCHEMA["properties"]["translated_budget"]}
    return Draft202012Validator(schema)


def test_schema_accepts_per_layer_and_still_accepts_absolute_and_keep_all() -> None:
    validator = _translated_budget_validator()
    validator.validate(
        {"mode": "per_layer", "adapter_id": "op-v1", "per_layer_kept_tokens": [8, 3], "parameters": {}}
    )
    validator.validate(
        {"mode": "absolute", "adapter_id": "r", "kept_tokens_per_kv_head": 8, "parameters": {}}
    )
    validator.validate({"mode": "keep_all", "parameters": {}})
    # a per-layer vector of non-positive entries is refused by the schema
    assert not validator.is_valid(
        {"mode": "per_layer", "adapter_id": "op-v1", "per_layer_kept_tokens": [0], "parameters": {}}
    )
    # an empty per-layer vector is refused (minItems 1)
    assert not validator.is_valid(
        {"mode": "per_layer", "adapter_id": "op-v1", "per_layer_kept_tokens": [], "parameters": {}}
    )


def test_config_validator_accepts_per_layer_from_absolute_experiment() -> None:
    experiment_budget = {
        "mode": "absolute",
        "unit": "kept_tokens_per_kv_head",
        "kept_tokens_per_kv_head": 32,
        "translation_rule_id": "op-v1",
    }
    _validate_translated_budget(
        experiment_budget,
        {"mode": "per_layer", "adapter_id": "op-v1", "per_layer_kept_tokens": [40, 32], "parameters": {}},
    )
    with pytest.raises(ConfigError, match="adapter_id disagrees"):
        _validate_translated_budget(
            experiment_budget,
            {"mode": "per_layer", "adapter_id": "wrong", "per_layer_kept_tokens": [40], "parameters": {}},
        )
    with pytest.raises(ConfigError, match="requires an absolute experiment budget"):
        _validate_translated_budget(
            {"mode": "keep_all"},
            {"mode": "per_layer", "adapter_id": "op-v1", "per_layer_kept_tokens": [40], "parameters": {}},
        )
