# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: _chat_scaffold follows kvpress pipeline.py preprocess; the needle, question and
# answer-prefix strings are RULER's niah_single_2 strings (NVIDIA RULER, Apache-2.0). See NOTICE.
"""The registered needle production rule implementations.

The registration record is configs/registrations/needle-rules-v1.md; the single
activation is launchers/needle_registration.py (imported by the launcher). Every needle
experiment file carries the same rule ids (prompt_rule_id=needle_committed_v1,
scoring_rule_id=em_substring, answer_length_rule_id=fixed_8), and these implementations
were registered for them before any needle cell ran. This module supplies the
six implementations the engine's NeedleRuleIds require (corpus_assembly, fact,
question, depth, prompt, scoring) plus the derivable decode/timing rules, and
REGISTERS NOTHING BY ITSELF: importing it has no side effect, and foreign or unknown
rule pairs still refuse at the launcher.

No human-facing string is invented here. Every planted-fact, question, answer-prefix
and preamble string is verbatim from the staged RULER niah_single_2 data
($KVBENCH_DATA_ROOT/ruler, every file checked against its SHA-256); the haystack is the
staged Paul Graham essay corpus (needle_corpus, checked the same way); the decode/scoring
conventions are greedy decoding, 8 new tokens, and exact match as key substring
(needle-rules-v1.md). The chat-template split mirrors the RULER path through the kvpress
pipeline (kvpress pipeline preprocess; kvbench/runner/factories._prompt_token_count).
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from kvbench.engine.metering import DerivedTiming, RawTimingEvents
from kvbench.engine.needle import NeedleCase, NeedleRuleIds, build_needle_case
from kvbench.runner.datasets import require_receipted_dataset

# --------------------------------------------------------------------------- #
# Rule identifiers: three carried by every needle experiment file, four named by the
# registration record
# --------------------------------------------------------------------------- #

PROMPT_RULE_ID = "needle_committed_v1"          # in all 846 needle experiment files
SCORING_RULE_ID = "em_substring"                # in all 846 needle experiment files
ANSWER_LENGTH_RULE_ID = "fixed_8"               # in all 846 needle experiment files
CORPUS_ASSEMBLY_RULE_ID = "pg_essays_seeded_v1"  # needle-rules-v1.md, corpus
FACT_RULE_ID = "niah_magic_number_v1"           # needle-rules-v1.md, fact
QUESTION_RULE_ID = "niah_question_v1"           # needle-rules-v1.md, question
DEPTH_RULE_ID = "depth_token_round_v1"          # needle-rules-v1.md, depth
# Implementation-named (no config field carries them).
DECODER_ID = "needle_tokenizer_decode_v1"
TIMING_RULE_ID = "needle_timing_v1"
# The registration record binding these rules (needle-v1 and needle-extended-v1 both use
# them).
REGISTRATION_ID = "needle-rules-v1"

# --------------------------------------------------------------------------- #
# Verbatim strings (byte-exact from $KVBENCH_DATA_ROOT/ruler niah_single_2)
# --------------------------------------------------------------------------- #

PREAMBLE = (
    "A special magic number is hidden within the following text. Make sure to "
    "memorize it. I will quiz you about the number afterwards.\n"
)
NEEDLE_TEMPLATE = " One of the special magic numbers for {key} is: {number}."
QUESTION_TEMPLATE = (
    "What is the special magic number for {key} mentioned in the provided text? "
)
ANSWER_PREFIX_TEMPLATE = (
    "The special magic number for {key} mentioned in the provided text is"
)
HAYSTACK_SEPARATOR = "\n"   # essays concatenated in draw order (needle-rules-v1.md, corpus)
QUESTION_JOIN = "\n\n"      # haystack then "\n\n" then the question (needle-rules-v1.md, prompt)

_NIAH_TASK = "niah_single_2"
_NIAH_KEY_RE = re.compile(r"for (.*?) mentioned in the provided text")
_SENTENCE_END = (".", "!", "?")

# Module caches keyed by the (fixed, receipted) corpus tree so a build touches each
# parquet once; content is immutable under the receipt, so caching cannot drift.
_PARAGRAPH_CACHE: dict[str, tuple[str, ...]] = {}
_PAIR_CACHE: dict[str, tuple[tuple[str, str], ...]] = {}


class NeedleDraftError(RuntimeError):
    """Raised when the draft workload cannot be constructed from staged inputs."""


# --------------------------------------------------------------------------- #
# Rule 1: corpus_assembly -- seeded Paul-Graham-essay haystack
# --------------------------------------------------------------------------- #


def _paragraph_pool(data_root: Path) -> tuple[str, ...]:
    """Split the single-row essay blob into paragraph draw units on a blank line.

    The staged needle_corpus is one text column holding the whole essay corpus; the
    rule's "seeded essay draw" needs a drawable unit, and the blob separates its
    paragraphs on a blank line. Splitting there and joining draws with "\\n" is the
    separator of the rule (needle-rules-v1.md).
    """
    key = str(data_root)
    cached = _PARAGRAPH_CACHE.get(key)
    if cached is not None:
        return cached
    import pandas as pd

    tree = require_receipted_dataset("needle_corpus", data_root)
    frame = pd.read_parquet(tree / "data" / "train-00000-of-00001.parquet")
    text_column = next(column for column in frame.columns if frame[column].dtype == object)
    blob = str(frame.iloc[0][text_column])
    paragraphs = tuple(part for part in blob.split("\n\n") if part.strip())
    if not paragraphs:
        raise NeedleDraftError("needle_corpus produced no paragraph draw units")
    _PARAGRAPH_CACHE[key] = paragraphs
    return paragraphs


# --------------------------------------------------------------------------- #
# Rules 2 and 3: fact and question -- verbatim RULER niah key/number pairs
# --------------------------------------------------------------------------- #


def _key_number_pairs(data_root: Path) -> tuple[tuple[str, str], ...]:
    """Extract the (key, number) pairs verbatim from staged RULER niah_single_2 rows.

    The key is the adjective-noun phrase in the question column, the number the value
    in the answer column; both are RULER's own strings. Sorted for a deterministic
    pool that a seeded shuffle then draws from.
    """
    key = str(data_root)
    cached = _PAIR_CACHE.get(key)
    if cached is not None:
        return cached
    import pandas as pd

    tree = require_receipted_dataset("ruler", data_root)
    frame = pd.read_parquet(tree / "4096" / "test-00000-of-00001.parquet")
    rows = frame[frame["task"] == _NIAH_TASK]
    pairs: set[tuple[str, str]] = set()
    for question, answer in zip(rows["question"], rows["answer"]):
        match = _NIAH_KEY_RE.search(str(question))
        if match is None:
            continue
        value = answer[0] if hasattr(answer, "__len__") and not isinstance(answer, str) else answer
        pairs.add((match.group(1), str(value)))
    if not pairs:
        raise NeedleDraftError("RULER niah_single_2 produced no key/number pairs")
    ordered = tuple(sorted(pairs))
    _PAIR_CACHE[key] = ordered
    return ordered


# --------------------------------------------------------------------------- #
# Rule 5: prompt -- chat-template scaffold split (the kvpress pipeline convention)
# --------------------------------------------------------------------------- #


def _chat_scaffold(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Return (chat_prefix_ids, assistant_opener_ids) framing the user turn.

    Mirrors the pinned kvpress pipeline preprocess: render one user message through
    the model's own chat template with add_generation_prompt, then split at the
    content so the context prefix (compressed with the document) and the assistant-
    turn opener (part of the query) are isolated. Every piece is encoded with
    add_special_tokens=False exactly as the kvpress pipeline does.
    """
    if getattr(tokenizer, "chat_template", None) is None:
        bos = getattr(tokenizer, "bos_token", "") or ""
        prefix = tokenizer.encode(bos, add_special_tokens=False) if bos else []
        return list(prefix), list(tokenizer.encode("\n", add_special_tokens=False))
    sentinel = "NEEDLE-CONTENT"
    templated = tokenizer.apply_chat_template(
        [{"role": "user", "content": sentinel}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    prefix_text, opener_text = templated.split(sentinel)
    return (
        list(tokenizer.encode(prefix_text, add_special_tokens=False)),
        list(tokenizer.encode(opener_text, add_special_tokens=False)),
    )


# --------------------------------------------------------------------------- #
# Rule 4: depth -- token-rounded, snapped to the nearest preceding sentence
# --------------------------------------------------------------------------- #


def _sentence_boundaries(token_ids: Sequence[int], tokenizer: Any) -> list[int]:
    """Indices at which a fresh sentence may begin: 0 and after any sentence-ending
    token. A token ends a sentence when its own decoded text ends with . ! or ?."""
    decode_cache: dict[int, str] = {}

    def ends_sentence(token_id: int) -> bool:
        text = decode_cache.get(token_id)
        if text is None:
            text = tokenizer.decode([token_id]).rstrip()
            decode_cache[token_id] = text
        return text.endswith(_SENTENCE_END)

    boundaries = [0]
    for index in range(1, len(token_ids)):
        if ends_sentence(token_ids[index - 1]):
            boundaries.append(index)
    return boundaries


def _snapped_depth_index(depth: float, essay_ids: Sequence[int], tokenizer: Any) -> int:
    raw = round(depth * len(essay_ids))
    boundaries = _sentence_boundaries(essay_ids, tokenizer)
    eligible = [boundary for boundary in boundaries if boundary <= raw]
    return eligible[-1] if eligible else 0


# --------------------------------------------------------------------------- #
# Workload factory: the six rules composed into resolved NeedleCase objects
# --------------------------------------------------------------------------- #


def build_needle_cases(
    config: Mapping[str, Any], tokenizer: Any, data_root: Path
) -> tuple[NeedleCase, ...]:
    """Resolve a needle experiment into token-level cases (no model).

    Deterministic under the config's document_generation seed: one seeded shuffle
    assigns a unique verbatim RULER (key, number) pair to each document, and one
    per-document seeded stream draws essay paragraphs without replacement until the
    haystack budget is met. The document (chat prefix + preamble + haystack with the
    planted needle) is assembled at the token level to hit the configured context
    length exactly, as the engine backend requires.
    """
    experiment = config["experiment"]
    benchmark = experiment["benchmark"]
    comparison = experiment["comparison"]
    context_length = int(benchmark["context_length_tokens"])
    depths = list(benchmark["depths"])
    samples = int(benchmark["samples_per_cell"])
    document_seed = int(experiment["seeds"]["document_generation"])

    rules = NeedleRuleIds(
        corpus_assembly=CORPUS_ASSEMBLY_RULE_ID,
        fact=FACT_RULE_ID,
        question=QUESTION_RULE_ID,
        depth=DEPTH_RULE_ID,
        prompt=comparison["prompt_rule_id"],
        scoring=comparison["scoring_rule_id"],
    )

    chat_prefix, assistant_opener = _chat_scaffold(tokenizer)
    preamble_ids = list(tokenizer.encode(PREAMBLE, add_special_tokens=False))
    separator_ids = list(tokenizer.encode(HAYSTACK_SEPARATOR, add_special_tokens=False))
    paragraphs = _paragraph_pool(data_root)
    paragraph_ids = [list(tokenizer.encode(text, add_special_tokens=False)) for text in paragraphs]
    pairs = _key_number_pairs(data_root)

    total_cases = len(depths) * samples
    if total_cases > len(pairs):
        raise NeedleDraftError(
            f"needle cell needs {total_cases} unique keys but only {len(pairs)} RULER "
            "niah pairs are staged"
        )
    assignment = list(range(len(pairs)))
    random.Random(document_seed).shuffle(assignment)

    cases: list[NeedleCase] = []
    case_index = 0
    for depth in depths:
        for repetition in range(samples):
            key, number = pairs[assignment[case_index]]
            needle_ids = list(
                tokenizer.encode(
                    NEEDLE_TEMPLATE.format(key=key, number=number), add_special_tokens=False
                )
            )
            question_ids = (
                list(
                    tokenizer.encode(
                        QUESTION_JOIN + QUESTION_TEMPLATE.format(key=key),
                        add_special_tokens=False,
                    )
                )
                + assistant_opener
                + list(
                    tokenizer.encode(
                        ANSWER_PREFIX_TEMPLATE.format(key=key), add_special_tokens=False
                    )
                )
            )
            answer_ids = list(tokenizer.encode(number, add_special_tokens=False))

            budget = context_length - len(chat_prefix) - len(preamble_ids) - len(needle_ids)
            if budget <= 0:
                raise NeedleDraftError(
                    "fixed prompt tokens exceed the configured context length"
                )
            essay_ids, drawn = _draw_essay_haystack(
                paragraph_ids, separator_ids, budget, document_seed, case_index
            )
            depth_index = _snapped_depth_index(depth, essay_ids, tokenizer)
            haystack = chat_prefix + preamble_ids + essay_ids
            needle_start = len(chat_prefix) + len(preamble_ids) + depth_index

            cases.append(
                build_needle_case(
                    haystack_token_ids=haystack,
                    needle_token_ids=needle_ids,
                    question_token_ids=question_ids,
                    answer_token_ids=answer_ids,
                    document_token_count=context_length,
                    needle_start_token=needle_start,
                    requested_depth=depth,
                    generation_seed=document_seed,
                    repetition_index=repetition,
                    rules=rules,
                    corpus_record_ids=tuple(f"pg_para_{index}" for index in drawn),
                )
            )
            case_index += 1
    return tuple(cases)


def _draw_essay_haystack(
    paragraph_ids: Sequence[Sequence[int]],
    separator_ids: Sequence[int],
    budget: int,
    document_seed: int,
    case_index: int,
) -> tuple[list[int], list[int]]:
    """Seeded without-replacement paragraph draw truncated to exactly `budget` tokens."""
    order = list(range(len(paragraph_ids)))
    random.Random(document_seed * 1_000_003 + case_index).shuffle(order)
    tokens: list[int] = []
    drawn: list[int] = []
    for index in order:
        if tokens:
            tokens.extend(separator_ids)
        tokens.extend(paragraph_ids[index])
        drawn.append(index)
        if len(tokens) >= budget:
            break
    if len(tokens) < budget:
        raise NeedleDraftError("essay corpus is too small to fill the haystack budget")
    return tokens[:budget], drawn


# --------------------------------------------------------------------------- #
# Rule 6: scoring, plus the derivable decode and timing rules
# --------------------------------------------------------------------------- #


class DraftSubstringScoreRule:
    """em_substring: a hit iff the planted number is a substring of the continuation."""

    identifier = SCORING_RULE_ID

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def score(self, generated_token_ids: tuple[int, ...], case: NeedleCase) -> bool:
        generated = self._tokenizer.decode(list(generated_token_ids), skip_special_tokens=True)
        planted = self._tokenizer.decode(
            list(case.answer_token_ids), skip_special_tokens=True
        ).strip()
        return bool(planted) and planted in generated


class TokenizerDecoder:
    """Prediction-artifact decoder over the model's own tokenizer."""

    identifier = DECODER_ID

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def decode(self, token_ids: tuple[int, ...]) -> str:
        return self._tokenizer.decode(list(token_ids), skip_special_tokens=True)


class NeedleTimingRule:
    """Committed metering derivation (the _DevTimingRule shape, production-named)."""

    identifier = TIMING_RULE_ID

    def derive(self, events: RawTimingEvents) -> DerivedTiming:
        first = (events.first_token_ready_ns - events.started_ns) / 1e9
        decode_seconds = (events.completed_ns - events.first_token_ready_ns) / 1e9
        rate = events.generated_token_count / decode_seconds if decode_seconds > 0 else 0.0
        return DerivedTiming(
            rule_id=self.identifier,
            time_to_first_token_seconds=first,
            tokens_per_second=rate,
        )


def v1_binding() -> "NeedleRuleBinding":
    """Bundle the registered rules for register_needle_binding.

    Constructing this object registers NOTHING; the single activation lives in
    launchers/needle_registration.py (configs/registrations/needle-rules-v1.md).
    """
    from kvbench.launchers.needle_binding import NeedleRuleBinding

    return NeedleRuleBinding(
        registration_id=REGISTRATION_ID,
        prompt_rule_id=PROMPT_RULE_ID,
        scoring_rule_id=SCORING_RULE_ID,
        answer_length_rule_id=ANSWER_LENGTH_RULE_ID,
        build_workload_factory=lambda tokenizer, data_root: (
            lambda config: build_needle_cases(config, tokenizer, data_root)
        ),
        build_score_rule=DraftSubstringScoreRule,
        build_decoder=TokenizerDecoder,
        build_timing_rule=NeedleTimingRule,
    )
