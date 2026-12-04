from __future__ import annotations

from dataclasses import replace

import pytest

from kvbench.engine.needle import (
    NeedleGenerationError,
    NeedleRuleIds,
    build_needle_case,
)


RULES = NeedleRuleIds(
    corpus_assembly="test-only-corpus-v1",
    fact="test-only-fact-v1",
    question="test-only-question-v1",
    depth="test-only-depth-v1",
    prompt="test-only-prompt-v1",
    scoring="test-only-score-v1",
)


def _case():
    return build_needle_case(
        haystack_token_ids=(10, 11, 12, 13, 14, 15, 16, 17, 18),
        needle_token_ids=(2, 3, 4),
        question_token_ids=(20, 21),
        answer_token_ids=(30,),
        document_token_count=12,
        needle_start_token=4,
        requested_depth=0.4,
        generation_seed=101,
        repetition_index=2,
        rules=RULES,
        corpus_record_ids=("row-0", "row-1"),
    )


def test_needle_case_has_exact_length_one_fact_and_stable_identity() -> None:
    first = _case()
    second = _case()
    assert len(first.document_token_ids) == 12
    assert first.document_token_ids[4:7] == (2, 3, 4)
    assert first.document_token_ids.count(2) == 1
    assert first.prompt_token_ids == first.document_token_ids + first.question_token_ids
    assert first == second
    assert len(first.case_id) == 64
    assert len(first.document_sha256) == 64


def test_sabotage_off_by_one_document_is_rejected() -> None:
    with pytest.raises(NeedleGenerationError, match="haystack token count"):
        build_needle_case(
            haystack_token_ids=(10,) * 10,
            needle_token_ids=(2, 3, 4),
            question_token_ids=(20,),
            answer_token_ids=(30,),
            document_token_count=12,
            needle_start_token=4,
            requested_depth=0.4,
            generation_seed=101,
            repetition_index=0,
            rules=RULES,
            corpus_record_ids=("row-0",),
        )


def test_sabotage_duplicate_fact_is_rejected() -> None:
    with pytest.raises(NeedleGenerationError, match="already contains the needle"):
        build_needle_case(
            haystack_token_ids=(10, 2, 3, 4, 11, 12, 13, 14, 15),
            needle_token_ids=(2, 3, 4),
            question_token_ids=(20,),
            answer_token_ids=(30,),
            document_token_count=12,
            needle_start_token=4,
            requested_depth=0.4,
            generation_seed=101,
            repetition_index=0,
            rules=RULES,
            corpus_record_ids=("row-0",),
        )


def test_case_metadata_cannot_be_rewritten_through_dataclass_assignment() -> None:
    case = _case()
    with pytest.raises(NeedleGenerationError, match="needle span|case identity"):
        replace(case, needle_start_token=5)
    with pytest.raises(AttributeError):
        case.needle_start_token = 5  # type: ignore[misc]
