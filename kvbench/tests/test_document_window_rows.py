"""The engine rule's scoring window taken from document rows: inert when unset, exact when set.

``evicts_at_document_boundary`` moves the eviction event and thereby removes two things at
once -- the question block's attention to the uncompressed document, and the question rows from
the window rank's query rows -- so it can only measure their joint effect.
``window_document_rows_only`` removes the SECOND alone: the event stays at the end of the joint
prompt, so the question block has still attended the uncompressed document, and the only thing
that moves is which query rows the window rank is taken at.

OFF  -- a rule constructed without the flag and a rule that declares it False are one run,
        and the window they share is ``recency_window(T, n_keys)``: the last w(T) rows of the
        PROMPT, whose tail is question rows.

ON   -- the window is ``[doc_len - w, doc_len)``, the document tail, while the eviction event
        still fires at prompt end over the full-prompt axis, and the run genuinely differs.

Plus the sabotage leg that pins the window rows as the ONLY thing that moved (restore the
prompt-tail window underneath the declared flag and the default run comes back byte for byte),
the consequence recorded per case, the mutual-exclusion refusal, and the roster entry built
through the needle dispatch.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kvbench.engine.generation import generate_case
from kvbench.engine.metering import TorchPeakMemoryMeter
from kvbench.engine.needle import NeedleRuleIds, build_needle_case
from kvbench.presses import contourkv_engine
from kvbench.presses.contourkv_engine import (
    ContourKVEngineError,
    ContourKVEngineRule,
    recency_window,
)

DOCUMENT_TOKENS = 48
QUESTION_TOKENS = 8
KEPT_TOKENS = 8
PROMPT_TOKENS = DOCUMENT_TOKENS + QUESTION_TOKENS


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
        # sdpa, exactly as the rule's own suite runs it: the floor_only keep is a ragged
        # per-layer cache the eager global causal mask cannot decode.
        config._attn_implementation = "sdpa"
        return LlamaForCausalLM(config).eval()


def _case(length: int = DOCUMENT_TOKENS):
    needle = (2, 3, 2)
    return build_needle_case(
        haystack_token_ids=tuple(4 + i % 40 for i in range(length - len(needle))),
        needle_token_ids=needle,
        question_token_ids=tuple(range(10, 10 + QUESTION_TOKENS)),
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


def _run(rule, *, max_new_tokens: int = 3):
    case = _case()
    return generate_case(
        model=_tiny_model(),
        case=case,
        max_new_tokens=max_new_tokens,
        generation_seed=5,
        query_visible_to_attachment=True,
        eviction_rule=rule,
        kept_tokens_per_kv_head=KEPT_TOKENS,
        clock=_StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )


def _record_window(monkeypatch, substitute=None) -> list[list[int]]:
    """Record the window every ``window_rank_scores`` call is handed, optionally replacing it.

    The window rows ARE that argument -- ``window_rank_scores`` slices ``q_layer[:, window, :]``
    with it -- so recording it reads the rule's choice rather than inferring it. With a
    ``substitute`` the recorded window is replaced before the call, which is how the sabotage
    leg restores the prompt-tail window underneath a declared flag.
    """
    seen: list[list[int]] = []
    original = contourkv_engine.window_rank_scores

    def recording(q_layer, k_layer, scaling, softcap, window, n_kv, rep, *args, **kwargs):
        seen.append([int(position) for position in window])
        if substitute is not None:
            window = substitute(int(q_layer.shape[1]), list(window))
        return original(q_layer, k_layer, scaling, softcap, window, n_kv, rep, *args, **kwargs)

    monkeypatch.setattr(contourkv_engine, "window_rank_scores", recording)
    return seen


def _fingerprint(result, rule) -> dict:
    """Everything a run realises: the answer, every metered event, the final cache, the keep."""
    return {
        "generated": list(result.generated_token_ids),
        "events": [event.to_record() for event in result.cache_events],
        "final_cache": result.final_cache.to_record(),
        "rectangle": rule.per_layer_rectangle,
        "alloc_diag": rule.alloc_diag,
    }


# --------------------------------------------------------------------------- OFF


def test_unset_flag_leaves_the_prompt_tail_window_identical(monkeypatch) -> None:
    """A rule constructed without the flag and one that declares it False are the same run,
    and the window they share is taken over the whole prompt."""
    seen = _record_window(monkeypatch)
    without = ContourKVEngineRule(kept_tokens=KEPT_TOKENS, doc_len=DOCUMENT_TOKENS)
    declared_off = ContourKVEngineRule(
        kept_tokens=KEPT_TOKENS,
        doc_len=DOCUMENT_TOKENS,
        window_document_rows_only=False,
    )
    left = _fingerprint(_run(without), without)
    right = _fingerprint(_run(declared_off), declared_off)
    assert left == right
    assert without.window_diag is None and declared_off.window_diag is None

    # ... and that shared window is the last w(T) rows of the PROMPT, whose tail is question
    # rows.
    prompt_tail = recency_window(KEPT_TOKENS, PROMPT_TOKENS)
    assert prompt_tail[-1] == PROMPT_TOKENS - 1
    assert prompt_tail[0] >= DOCUMENT_TOKENS  # the window is question rows, which is the point
    assert seen and all(window == prompt_tail for window in seen)


# ---------------------------------------------------------------------------- ON


def test_declared_flag_takes_the_window_at_the_document_tail(monkeypatch) -> None:
    seen = _record_window(monkeypatch)
    rule = ContourKVEngineRule(
        kept_tokens=KEPT_TOKENS,
        doc_len=DOCUMENT_TOKENS,
        window_document_rows_only=True,
        window_document_length=DOCUMENT_TOKENS,
    )
    result = _run(rule)

    # THE WINDOW: rows [doc_len - w, doc_len), the document tail, at every layer.
    document_tail = recency_window(KEPT_TOKENS, DOCUMENT_TOKENS)
    assert document_tail == list(range(DOCUMENT_TOKENS - 4, DOCUMENT_TOKENS))
    assert seen and all(window == document_tail for window in seen)

    # THE EVENT DID NOT MOVE: still one prefill eviction at the END OF THE JOINT PROMPT, over
    # the whole prompt, so the question block has already attended the uncompressed document.
    prefill = result.cache_events[0]
    assert prefill.phase == "prefill"
    assert prefill.absolute_position == PROMPT_TOKENS - 1
    assert prefill.before.layers[0].tokens == PROMPT_TOKENS
    assert rule.window_diag["scored_axis_n_keys"] == PROMPT_TOKENS

    # THE RULE'S OWN EVIDENCE, the same fields a GPU cell announces to its job log.
    assert rule.window_diag["window_first_row"] == DOCUMENT_TOKENS - 4
    assert rule.window_diag["window_last_row"] == DOCUMENT_TOKENS - 1
    assert rule.window_diag["window_width"] == 4
    assert rule.window_diag["window_is_document_tail"] is True
    assert rule.window_diag["window_document_length"] == DOCUMENT_TOKENS
    assert rule.window_diag["question_rows"] == QUESTION_TOKENS


def test_the_two_windows_are_physically_different_runs() -> None:
    """Non-vacuousness, on the realised state rather than the toy model's argmax: a different
    rank fills the global remainder differently, so a different physical cache is realised."""
    joint = ContourKVEngineRule(kept_tokens=KEPT_TOKENS, doc_len=DOCUMENT_TOKENS)
    restricted = ContourKVEngineRule(
        kept_tokens=KEPT_TOKENS,
        doc_len=DOCUMENT_TOKENS,
        window_document_rows_only=True,
        window_document_length=DOCUMENT_TOKENS,
    )
    left = _fingerprint(_run(joint), joint)
    right = _fingerprint(_run(restricted), restricted)
    assert left != right
    assert left["events"] != right["events"]
    # the budget is untouched: both spend exactly T * n_cells on the same floor_only variant.
    n_cells = 2  # 2 layers x 1 kv head
    for diag in (joint.alloc_diag, restricted.alloc_diag):
        assert diag["floor_total"] + diag["remainder"] == KEPT_TOKENS * n_cells
        assert diag["variant"] == "floor_only"


def test_restoring_the_prompt_tail_window_reproduces_the_default_run(monkeypatch) -> None:
    """The SABOTAGE leg: the window rows are the ONLY thing the flag moves.

    Declare the flag, then put the prompt-tail window back underneath it. If the flag had
    reached anything else -- the scored axis, the floors, the allocation, a constant -- this
    run could not come back byte for byte to the default one.
    """
    joint = ContourKVEngineRule(kept_tokens=KEPT_TOKENS, doc_len=DOCUMENT_TOKENS)
    default = _fingerprint(_run(joint), joint)

    seen = _record_window(
        monkeypatch,
        substitute=lambda n_keys, window: list(range(n_keys - len(window), n_keys)),
    )
    sabotaged = ContourKVEngineRule(
        kept_tokens=KEPT_TOKENS,
        doc_len=DOCUMENT_TOKENS,
        window_document_rows_only=True,
        window_document_length=DOCUMENT_TOKENS,
    )
    restored = _fingerprint(_run(sabotaged), sabotaged)

    assert seen and all(window == recency_window(KEPT_TOKENS, DOCUMENT_TOKENS) for window in seen)
    assert restored == default


def test_the_consequence_is_recorded_per_case() -> None:
    """The window rank is a causal attention mass, so document-row queries put zero mass on the
    question keys that follow them: question keys rank at the bottom and survive only through
    the untouched recency floor and the SnapKV pooling that spreads past the boundary. The
    count that survives is RECORDED, per case, in the rule's own diagnostic."""
    rule = ContourKVEngineRule(
        kept_tokens=KEPT_TOKENS,
        doc_len=DOCUMENT_TOKENS,
        window_document_rows_only=True,
        window_document_length=DOCUMENT_TOKENS,
    )
    _run(rule)
    kept_question = rule.window_diag["question_rows_kept_cell00"]
    # the floor is the PROMPT's last w(T) positions and is untouched by the flag, so at least
    # that many question rows survive, and strictly fewer than all of them do.
    floor_width = len(recency_window(KEPT_TOKENS, PROMPT_TOKENS))
    assert floor_width <= kept_question < QUESTION_TOKENS


def test_a_missing_document_length_refuses_rather_than_running_inert() -> None:
    """``doc_len`` is NOT the document length on the needle arms: the roster leaves it unset,
    the rule resolves it to the whole prompt, and a window taken at THAT axis is the prompt
    tail -- the question rows the flag is supposed to remove. A restricted window without a
    real document length would silently measure the default arm, so it refuses at selection.
    """
    unset = ContourKVEngineRule(kept_tokens=KEPT_TOKENS, window_document_rows_only=True)
    with pytest.raises(ContourKVEngineError, match="document length"):
        _run(unset)
    # a length that is not strictly inside the scored axis is the same failure wearing the
    # prompt's own number, and refuses on the same line.
    whole_prompt = ContourKVEngineRule(
        kept_tokens=KEPT_TOKENS,
        window_document_rows_only=True,
        window_document_length=PROMPT_TOKENS,
    )
    with pytest.raises(ContourKVEngineError, match="document length"):
        _run(whole_prompt)


# ------------------------------------------------------- the rule and the dispatch


def test_the_two_flags_are_mutually_exclusive() -> None:
    with pytest.raises(ContourKVEngineError, match="mutually exclusive"):
        ContourKVEngineRule(
            kept_tokens=KEPT_TOKENS,
            evict_at_document_boundary=True,
            window_document_rows_only=True,
            window_document_length=DOCUMENT_TOKENS,
        )
    with pytest.raises(ContourKVEngineError, match="must be a boolean"):
        ContourKVEngineRule(kept_tokens=KEPT_TOKENS, window_document_rows_only="yes")
    with pytest.raises(ContourKVEngineError, match="must be an integer"):
        ContourKVEngineRule(kept_tokens=KEPT_TOKENS, window_document_length="48")


def test_rule_declares_no_engine_seam_when_the_window_is_restricted() -> None:
    base = ContourKVEngineRule(kept_tokens=KEPT_TOKENS)
    restricted = ContourKVEngineRule(
        kept_tokens=KEPT_TOKENS,
        window_document_rows_only=True,
        window_document_length=DOCUMENT_TOKENS,
    )
    assert base.identifier == "contourkv-engine-v1"
    assert restricted.identifier == "contourkv-engine-doc-window-v1"
    # NO engine seam is engaged: the event stays where the engine always fires it, so there is
    # no separate question forward and no per-layer mask scope.
    assert restricted.evicts_at_document_boundary is False
    assert restricted.requires_perlayer_masks is False
    # the selection contract is untouched: same seams, same statistic, same keep.
    for attribute in (
        "requires_attentions",
        "requires_keys",
        "requires_queries",
        "determines_layer_budget",
    ):
        assert getattr(base, attribute) == getattr(restricted, attribute)


def test_roster_entry_builds_the_declared_rule_through_the_needle_dispatch() -> None:
    from kvbench.launchers.needle_methods import build_method_attachment

    root = Path(__file__).resolve().parents[1]
    roster = json.loads((root / "configs" / "methods.json").read_text(encoding="utf-8"))
    entry = roster["methods"]["ContourKVEngineDocWindow"]
    assert entry["registry_id"] == "contourkv_engine_doc_window"
    assert entry["implementation_version"] == "contourkv-engine-doc-window-v1"
    assert entry["engine_rule_config"] == {"window_document_rows_only": True}
    assert entry["engine_rule_document_length_key"] == "window_document_length"

    config = {
        "experiment": {
            "method": {
                "registry_id": "contourkv_engine_doc_window",
                "attachment": "generation_time",
            }
        }
    }
    attachment_factory, rule_factory = build_method_attachment(config)
    assert attachment_factory is None
    budget = {"translated_budget": {"kept_tokens_per_kv_head": 64}}

    # the CASE-FREE construction (needle_attn_implementation sizes the model before any case
    # exists) leaves the length at its own default -- it does not invent one.
    sized = rule_factory(budget, None)
    assert sized.identifier == "contourkv-engine-doc-window-v1"
    assert sized.window_document_rows_only is True
    assert sized.evicts_at_document_boundary is False
    assert sized.requires_perlayer_masks is False
    assert sized.kept_tokens == 64
    assert sized.window_document_length == -1


def test_the_production_dispatch_hands_the_rule_the_case_document_length(monkeypatch) -> None:
    """The path the cells run, end to end: the backend builds the rule per case through this
    factory, so the rule is built here exactly that way and driven through the engine, and the
    window it takes must be the document tail while its own doc_len stays the whole prompt."""
    from kvbench.launchers.needle_methods import build_method_attachment

    config = {
        "experiment": {
            "method": {
                "registry_id": "contourkv_engine_doc_window",
                "attachment": "generation_time",
            }
        }
    }
    _, rule_factory = build_method_attachment(config)
    case = _case()
    rule = rule_factory(
        {"translated_budget": {"kept_tokens_per_kv_head": KEPT_TOKENS}}, case
    )
    assert rule.window_document_length == len(case.document_token_ids) == DOCUMENT_TOKENS
    assert rule.doc_len == -1  # the rule's own document axis was not co-opted

    seen = _record_window(monkeypatch)
    result = _run(rule)
    assert seen and all(
        window == recency_window(KEPT_TOKENS, DOCUMENT_TOKENS) for window in seen
    )
    assert result.cache_events[0].absolute_position == PROMPT_TOKENS - 1
    assert rule.window_diag["window_is_document_tail"] is True
    assert rule.window_diag["window_document_length"] == DOCUMENT_TOKENS
    assert rule.window_diag["scored_axis_n_keys"] == PROMPT_TOKENS
    assert rule.telemetry()["doc_len"] == PROMPT_TOKENS
