"""The engine's document-boundary eviction seam: inert when unset, exact when declared.

Two halves, both on the CPU fixture model:

OFF  -- a rule that does not declare ``evicts_at_document_boundary`` (and a rule that
        declares it False) drives the DEFAULT engine path: document and question prefilled
        together, one eviction at the end of the joint prompt. The two results are compared
        record for record against each other, so the seam cannot move a byte of the default
        path.

ON   -- a rule that declares it has the SAME selection called at the document boundary: the
        event's absolute position is the document's last position, the selection sees the
        document and only the document, the question is prefilled afterwards against the
        compressed cache, and the position ledger carries the question's own offsets.

Plus the two guards the seam needs: an attachment and a boundary rule cannot compress the
same case, and a boundary rule whose realised cache is ragged ACROSS layers must declare
``requires_perlayer_masks`` -- without it the question forward dies in the shared causal
mask, which is exactly why the declaration exists.
"""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kvbench.engine.generation import (
    EvictionContext,
    GenerationEngineError,
    _perlayer_mask_scope,
    generate_case,
)
from kvbench.engine.metering import TorchPeakMemoryMeter
from kvbench.engine.needle import NeedleRuleIds, build_needle_case

DOCUMENT_TOKENS = 64
QUESTION_TOKENS = 5
KEPT_TOKENS = 8


class StepClock:
    def __init__(self) -> None:
        self.value = 0

    def now_ns(self) -> int:
        self.value += 100
        return self.value


class KeepRecentRule:
    """Keep the most recent kept_tokens at compression, then keep everything.

    The shape of every registered generation-time rule on this bench (a compression keep at
    prefill, an identity keep at decode), reduced to the part the seam touches. It records
    the width of the cache and of the query rows it was handed at every call, which is the
    evidence the boundary assertions read.
    """

    identifier = "test-only-keep-recent-v1"
    requires_attentions = False
    requires_keys = True
    requires_queries = True
    # the realised width is what the selection returns, exactly as the ContourKV engine rule
    # meters it, so the decode keep may hold the question block.
    determines_layer_budget = True

    def __init__(self, kept_tokens: int = KEPT_TOKENS) -> None:
        self.kept_tokens = kept_tokens
        self.calls: list[dict] = []

    def select(self, context: EvictionContext):
        self.calls.append(
            {
                "phase": context.phase,
                "absolute_position": context.absolute_position,
                "cache_tokens": tuple(
                    layer.tokens for layer in context.cache_metrics.layers
                ),
                "key_widths": tuple(int(keys.shape[2]) for keys in context.cache_keys),
                "query_rows": tuple(int(rows.shape[1]) for rows in context.query_rows),
                "positions": tuple(
                    tuple(int(value) for value in positions[0, 0].tolist())
                    for positions in context.cache_positions
                ),
            }
        )
        selections = []
        for positions in context.cache_positions:
            width = positions.shape[-1]
            start = max(0, width - self.kept_tokens) if context.phase == "prefill" else 0
            indices = torch.arange(start, width, dtype=torch.long)
            selections.append(indices.reshape(1, 1, -1).expand(*positions.shape[:2], -1))
        return tuple(selections)


class FlagOffRule(KeepRecentRule):
    """The same rule with the declaration explicitly off (the default value)."""

    evicts_at_document_boundary = False


class BoundaryRule(KeepRecentRule):
    """The same rule, declared to compress at the document boundary."""

    evicts_at_document_boundary = True


class RaggedBoundaryRule(BoundaryRule):
    """A boundary rule whose kept width DIFFERS per layer (the per-layer realization).

    ``requires_perlayer_masks`` is a plain class attribute so a subclass can turn it off,
    which is how the sabotage leg proves the declaration is load bearing.
    """

    requires_perlayer_masks = True

    def select(self, context: EvictionContext):
        super().select(context)
        selections = []
        for layer_index, positions in enumerate(context.cache_positions):
            width = positions.shape[-1]
            keep = width if context.phase == "decode" else self.kept_tokens + 2 * layer_index
            keep = min(keep, width)
            indices = torch.arange(width - keep, width, dtype=torch.long)
            selections.append(indices.reshape(1, 1, -1).expand(*positions.shape[:2], -1))
        return tuple(selections)


class UndeclaredRaggedBoundaryRule(RaggedBoundaryRule):
    """The sabotage: the same ragged boundary rule that forgets to declare the masks."""

    requires_perlayer_masks = False


def _model(layers: int = 1) -> LlamaForCausalLM:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=layers,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=8192,
            bos_token_id=1,
            eos_token_id=None,
            pad_token_id=0,
            attention_dropout=0.0,
        )
        config._attn_implementation = "sdpa"
        return LlamaForCausalLM(config).eval()


def _case(length: int = DOCUMENT_TOKENS):
    needle = (2, 3, 2)
    haystack = tuple(4 + index % 50 for index in range(length - len(needle)))
    return build_needle_case(
        haystack_token_ids=haystack,
        needle_token_ids=needle,
        question_token_ids=tuple(range(10, 10 + QUESTION_TOKENS)),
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


def _run(rule, *, layers: int = 1, max_new_tokens: int = 3, attachment=None):
    return generate_case(
        model=_model(layers),
        case=_case(),
        max_new_tokens=max_new_tokens,
        generation_seed=11,
        query_visible_to_attachment=False,
        eviction_rule=rule,
        kept_tokens_per_kv_head=KEPT_TOKENS,
        clock=StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
        prefill_attachment=attachment,
    )


# --------------------------------------------------------------------------- OFF


def test_seam_unset_leaves_the_joint_prefill_path_identical() -> None:
    """A rule without the attribute and a rule that declares it False are the same run."""
    without = KeepRecentRule()
    declared_off = FlagOffRule()
    left = _run(without)
    right = _run(declared_off)

    assert left.generated_token_ids == right.generated_token_ids
    assert [event.to_record() for event in left.cache_events] == [
        event.to_record() for event in right.cache_events
    ]
    assert left.final_cache.to_record() == right.final_cache.to_record()
    assert without.calls == declared_off.calls

    # ... and that shared path is the joint one: one prefill event at the END OF THE PROMPT,
    # over a cache and a query block that hold the document AND the question.
    prompt_tokens = DOCUMENT_TOKENS + QUESTION_TOKENS
    prefill = without.calls[0]
    assert prefill["phase"] == "prefill"
    assert prefill["absolute_position"] == prompt_tokens - 1
    assert prefill["cache_tokens"] == (prompt_tokens,)
    assert prefill["key_widths"] == (prompt_tokens,)
    assert prefill["query_rows"] == (prompt_tokens,)
    assert left.cache_events[0].absolute_position == prompt_tokens - 1
    # the first decode step meets the compressed cache plus ONE generated token: under the
    # joint path nothing else was ever prefilled against it.
    assert without.calls[1]["cache_tokens"] == (KEPT_TOKENS + 1,)


def test_scope_stays_inert_for_a_rule_that_does_not_declare_the_masks() -> None:
    model = _model()
    assert isinstance(_perlayer_mask_scope(model, None, KeepRecentRule()), type(nullcontext()))
    assert isinstance(_perlayer_mask_scope(model, None, BoundaryRule()), type(nullcontext()))
    assert not isinstance(
        _perlayer_mask_scope(model, None, RaggedBoundaryRule()), type(nullcontext())
    )


# ---------------------------------------------------------------------------- ON


def test_declared_seam_fires_the_event_at_the_document_boundary() -> None:
    rule = BoundaryRule()
    result = _run(rule)
    prompt_tokens = DOCUMENT_TOKENS + QUESTION_TOKENS

    prefill = rule.calls[0]
    assert prefill["phase"] == "prefill"
    # THE EVENT POSITION: the document's last position, not the prompt's.
    assert prefill["absolute_position"] == DOCUMENT_TOKENS - 1
    assert result.cache_events[0].absolute_position == DOCUMENT_TOKENS - 1
    assert result.cache_events[0].phase == "prefill"
    # THE SELECTION AXIS: document rows and document positions only, so the selection is
    # question-blind by construction.
    assert prefill["cache_tokens"] == (DOCUMENT_TOKENS,)
    assert prefill["key_widths"] == (DOCUMENT_TOKENS,)
    assert prefill["query_rows"] == (DOCUMENT_TOKENS,)
    assert prefill["positions"][0] == tuple(range(DOCUMENT_TOKENS))
    assert result.cache_events[0].before.layers[0].tokens == DOCUMENT_TOKENS
    assert result.cache_events[0].after.layers[0].tokens == KEPT_TOKENS

    # THE QUESTION MET THE COMPRESSED CACHE: at the first decode step the cache holds the
    # kept document rows, the whole question block, and the one token generated from it.
    first_decode = rule.calls[1]
    assert first_decode["phase"] == "decode"
    assert first_decode["cache_tokens"] == (KEPT_TOKENS + QUESTION_TOKENS + 1,)
    # THE LEDGER: the question rows carry their own absolute offsets, after the kept
    # document positions and before the generated ones.
    positions = first_decode["positions"][0]
    assert positions[KEPT_TOKENS:] == tuple(range(DOCUMENT_TOKENS, prompt_tokens + 1))
    assert positions[:KEPT_TOKENS] == tuple(
        range(DOCUMENT_TOKENS - KEPT_TOKENS, DOCUMENT_TOKENS)
    )
    assert result.final_cache.layers[0].tokens == KEPT_TOKENS + QUESTION_TOKENS + 2


def test_the_two_conditions_are_physically_different_runs() -> None:
    """Non-vacuousness: one selection, two conditions, two different physical runs.

    Asserted on the realised state rather than on the fixture model's argmax, which a
    64-token toy can coincide on: the event position, the state the question was read
    against, and the cache the answer was decoded from all differ.
    """
    joint_rule, boundary_rule = KeepRecentRule(), BoundaryRule()
    joint, boundary = _run(joint_rule), _run(boundary_rule)

    assert joint.cache_events[0].absolute_position != boundary.cache_events[0].absolute_position
    assert joint_rule.calls[0]["cache_tokens"] != boundary_rule.calls[0]["cache_tokens"]
    assert joint_rule.calls[1]["cache_tokens"] != boundary_rule.calls[1]["cache_tokens"]
    assert joint.final_cache.to_record() != boundary.final_cache.to_record()
    # under the joint condition the question rows were part of the compressed prompt; under
    # the boundary condition they were never available to the selection at all.
    assert boundary_rule.calls[0]["query_rows"] == (DOCUMENT_TOKENS,)
    assert joint_rule.calls[0]["query_rows"] == (DOCUMENT_TOKENS + QUESTION_TOKENS,)


def test_ragged_boundary_case_runs_under_the_declared_per_layer_masks() -> None:
    rule = RaggedBoundaryRule()
    result = _run(rule, layers=3)
    widths = result.cache_events[0].per_layer_kept_tokens
    assert widths == (KEPT_TOKENS, KEPT_TOKENS + 2, KEPT_TOKENS + 4)
    assert rule.calls[1]["cache_tokens"] == tuple(
        width + QUESTION_TOKENS + 1 for width in widths
    )


def test_ragged_boundary_case_without_the_declaration_cannot_prefill_the_question() -> None:
    """The sabotage leg: the same case with requires_perlayer_masks off dies in the shared
    causal mask transformers sizes from layer 0 -- the constraint the declaration repairs."""
    with pytest.raises(RuntimeError):
        _run(UndeclaredRaggedBoundaryRule(), layers=3)


def test_boundary_rule_and_an_attachment_cannot_compress_one_case() -> None:
    def attachment(model):
        return nullcontext()

    with pytest.raises(GenerationEngineError, match="cannot both compress"):
        _run(BoundaryRule(), attachment=attachment)


# ------------------------------------------------------- the rule and the dispatch


def test_committed_rule_declares_the_seam_only_when_configured() -> None:
    from kvbench.presses.contourkv_engine import ContourKVEngineRule

    base = ContourKVEngineRule(kept_tokens=KEPT_TOKENS)
    assert base.identifier == "contourkv-engine-v1"
    assert base.evicts_at_document_boundary is False
    assert base.requires_perlayer_masks is False

    boundary = ContourKVEngineRule(kept_tokens=KEPT_TOKENS, evict_at_document_boundary=True)
    assert boundary.identifier == "contourkv-engine-doc-boundary-v1"
    assert boundary.evicts_at_document_boundary is True
    assert boundary.requires_perlayer_masks is True
    # the selection contract is untouched: same seams, same statistic, same keep.
    for attribute in (
        "requires_attentions",
        "requires_keys",
        "requires_queries",
        "determines_layer_budget",
    ):
        assert getattr(base, attribute) == getattr(boundary, attribute)


def test_roster_entry_builds_the_declared_rule_through_the_needle_dispatch() -> None:
    import json
    from pathlib import Path

    from kvbench.launchers.needle_methods import build_method_attachment

    root = Path(__file__).resolve().parents[1]
    roster = json.loads((root / "configs" / "methods.json").read_text(encoding="utf-8"))
    entry = roster["methods"]["ContourKVEngineDocBoundary"]
    assert entry["registry_id"] == "contourkv_engine_doc_boundary"
    assert entry["implementation_version"] == "contourkv-engine-doc-boundary-v1"
    assert entry["engine_rule_config"] == {"evict_at_document_boundary": True}

    config = {
        "experiment": {
            "method": {
                "registry_id": "contourkv_engine_doc_boundary",
                "attachment": "generation_time",
            }
        }
    }
    attachment_factory, rule_factory = build_method_attachment(config)
    assert attachment_factory is None
    rule = rule_factory({"translated_budget": {"kept_tokens_per_kv_head": 64}}, None)
    assert rule.identifier == "contourkv-engine-doc-boundary-v1"
    assert rule.evicts_at_document_boundary is True
    assert rule.requires_perlayer_masks is True
    assert rule.kept_tokens == 64
