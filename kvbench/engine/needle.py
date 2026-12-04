"""Pure token-level construction for resolved needle cases."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence


class NeedleGenerationError(ValueError):
    """Raised when resolved needle inputs cannot form one exact document."""


@dataclass(frozen=True)
class NeedleRuleIds:
    """Names of every scientific rule resolved before token-level construction."""

    corpus_assembly: str
    fact: str
    question: str
    depth: str
    prompt: str
    scoring: str

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not value or value != value.strip():
                raise NeedleGenerationError(f"needle rule identifier is invalid: {name}")


@dataclass(frozen=True)
class NeedleCase:
    """One immutable resolved document, question, answer, and provenance record."""

    case_id: str
    document_token_ids: tuple[int, ...]
    question_token_ids: tuple[int, ...]
    answer_token_ids: tuple[int, ...]
    needle_token_ids: tuple[int, ...]
    needle_start_token: int
    requested_depth: float
    generation_seed: int
    repetition_index: int
    rules: NeedleRuleIds
    corpus_record_ids: tuple[str, ...]
    document_sha256: str

    def __post_init__(self) -> None:
        _validate_case_fields(self)
        expected_document_hash = _token_sha256(self.document_token_ids)
        if self.document_sha256 != expected_document_hash:
            raise NeedleGenerationError("document digest does not match document tokens")
        if self.case_id != _case_identity(self):
            raise NeedleGenerationError("case identity does not match case contents")

    @property
    def prompt_token_ids(self) -> tuple[int, ...]:
        """Return document and question tokens without choosing a text prompt template."""
        return self.document_token_ids + self.question_token_ids

    def to_record(self) -> dict[str, Any]:
        """Return stable provenance without duplicating the complete tokenized document."""
        return {
            "case_id": self.case_id,
            "corpus_record_ids": list(self.corpus_record_ids),
            "document_sha256": self.document_sha256,
            "document_token_count": len(self.document_token_ids),
            "generation_seed": self.generation_seed,
            "needle_start_token": self.needle_start_token,
            "needle_token_count": len(self.needle_token_ids),
            "question_token_count": len(self.question_token_ids),
            "repetition_index": self.repetition_index,
            "requested_depth": self.requested_depth,
            "rules": asdict(self.rules),
        }


def _plain_token_ids(values: Sequence[int], name: str, *, allow_empty: bool = False) -> tuple[int, ...]:
    tokens = tuple(values)
    if not tokens and not allow_empty:
        raise NeedleGenerationError(f"{name} must not be empty")
    for index, token in enumerate(tokens):
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise NeedleGenerationError(f"{name}[{index}] must be a nonnegative integer")
    return tokens


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _token_sha256(tokens: Sequence[int]) -> str:
    return hashlib.sha256(_canonical_bytes(list(tokens))).hexdigest()


def _case_payload(case: NeedleCase) -> dict[str, Any]:
    return {
        "answer_token_ids": list(case.answer_token_ids),
        "corpus_record_ids": list(case.corpus_record_ids),
        "document_sha256": case.document_sha256,
        "document_token_ids": list(case.document_token_ids),
        "generation_seed": case.generation_seed,
        "needle_start_token": case.needle_start_token,
        "needle_token_ids": list(case.needle_token_ids),
        "question_token_ids": list(case.question_token_ids),
        "repetition_index": case.repetition_index,
        "requested_depth": case.requested_depth,
        "rules": asdict(case.rules),
    }


def _case_identity(case: NeedleCase) -> str:
    return hashlib.sha256(_canonical_bytes(_case_payload(case))).hexdigest()


def _subsequence_count(sequence: Sequence[int], subsequence: Sequence[int]) -> int:
    width = len(subsequence)
    if width == 0 or width > len(sequence):
        return 0
    return sum(
        tuple(sequence[start : start + width]) == tuple(subsequence)
        for start in range(len(sequence) - width + 1)
    )


def _validate_case_fields(case: NeedleCase) -> None:
    _plain_token_ids(case.document_token_ids, "document_token_ids")
    _plain_token_ids(case.question_token_ids, "question_token_ids")
    _plain_token_ids(case.answer_token_ids, "answer_token_ids")
    _plain_token_ids(case.needle_token_ids, "needle_token_ids")
    if not math.isfinite(case.requested_depth) or not 0.0 <= case.requested_depth <= 1.0:
        raise NeedleGenerationError("requested_depth must be finite and within [0, 1]")
    if case.generation_seed < 0 or case.repetition_index < 0:
        raise NeedleGenerationError("generation seed and repetition index must be nonnegative")
    if not case.corpus_record_ids or any(not value for value in case.corpus_record_ids):
        raise NeedleGenerationError("corpus_record_ids must contain nonempty identifiers")
    end = case.needle_start_token + len(case.needle_token_ids)
    if case.needle_start_token < 0 or end > len(case.document_token_ids):
        raise NeedleGenerationError("needle span is outside the document")
    if case.document_token_ids[case.needle_start_token:end] != case.needle_token_ids:
        raise NeedleGenerationError("recorded needle span does not match document tokens")
    if _subsequence_count(case.document_token_ids, case.needle_token_ids) != 1:
        raise NeedleGenerationError("document must contain the needle exactly once")


def build_needle_case(
    *,
    haystack_token_ids: Sequence[int],
    needle_token_ids: Sequence[int],
    question_token_ids: Sequence[int],
    answer_token_ids: Sequence[int],
    document_token_count: int,
    needle_start_token: int,
    requested_depth: float,
    generation_seed: int,
    repetition_index: int,
    rules: NeedleRuleIds,
    corpus_record_ids: Sequence[str],
) -> NeedleCase:
    """Insert one resolved needle into an exact-length resolved haystack.

    This function deliberately does not choose templates, depth rounding, corpus rows,
    separators, or scoring behavior. Callers must resolve and name those rules first.
    """
    if isinstance(document_token_count, bool) or not isinstance(document_token_count, int):
        raise NeedleGenerationError("document_token_count must be an integer")
    if document_token_count <= 0:
        raise NeedleGenerationError("document_token_count must be positive")
    haystack = _plain_token_ids(haystack_token_ids, "haystack_token_ids", allow_empty=True)
    needle = _plain_token_ids(needle_token_ids, "needle_token_ids")
    question = _plain_token_ids(question_token_ids, "question_token_ids")
    answer = _plain_token_ids(answer_token_ids, "answer_token_ids")
    expected_haystack = document_token_count - len(needle)
    if len(haystack) != expected_haystack:
        raise NeedleGenerationError(
            f"haystack token count must be {expected_haystack}, got {len(haystack)}"
        )
    if _subsequence_count(haystack, needle):
        raise NeedleGenerationError("resolved haystack already contains the needle")
    if needle_start_token < 0 or needle_start_token > len(haystack):
        raise NeedleGenerationError("needle_start_token is outside insertion range")
    document = haystack[:needle_start_token] + needle + haystack[needle_start_token:]
    if len(document) != document_token_count:
        raise NeedleGenerationError("constructed document has the wrong token count")
    if _subsequence_count(document, needle) != 1:
        raise NeedleGenerationError("constructed document does not contain exactly one needle")
    records = tuple(corpus_record_ids)
    document_sha256 = _token_sha256(document)
    identity_payload = {
        "answer_token_ids": list(answer),
        "corpus_record_ids": list(records),
        "document_sha256": document_sha256,
        "document_token_ids": list(document),
        "generation_seed": generation_seed,
        "needle_start_token": needle_start_token,
        "needle_token_ids": list(needle),
        "question_token_ids": list(question),
        "repetition_index": repetition_index,
        "requested_depth": requested_depth,
        "rules": asdict(rules),
    }
    case = NeedleCase(
        case_id=hashlib.sha256(_canonical_bytes(identity_payload)).hexdigest(),
        document_token_ids=document,
        question_token_ids=question,
        answer_token_ids=answer,
        needle_token_ids=needle,
        needle_start_token=needle_start_token,
        requested_depth=requested_depth,
        generation_seed=generation_seed,
        repetition_index=repetition_index,
        rules=rules,
        corpus_record_ids=records,
        document_sha256=document_sha256,
    )
    return case
