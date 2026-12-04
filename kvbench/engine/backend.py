"""The needle benchmark backend: runs the needle engine through the runner contract."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from kvbench.engine.generation import GenerationEvictionRule, generate_case
from kvbench.engine.metering import Clock, PeakMemoryMeter, TimingRule, derive_timing
from kvbench.engine.needle import NeedleCase
from kvbench.runner.backend import BackendResult, RunRequest
from kvbench.runner.harness_backend import PRODUCTION_RUN_LABEL
from kvbench.runner.identity import canonical_json_bytes, config_hash


ENGINE_VERSION = "needle-engine-v1"


class NeedleBackendError(RuntimeError):
    """Raised when resolved fixture inputs violate the needle backend contract."""


class NeedleScoreRule(Protocol):
    """Named method-blind scorer supplied outside the engine."""

    identifier: str

    def score(self, generated_token_ids: tuple[int, ...], case: NeedleCase) -> bool:
        """Return one hit or miss."""
        ...


class TokenDecoder(Protocol):
    """Named decoder for prediction artifacts."""

    identifier: str

    def decode(self, token_ids: tuple[int, ...]) -> str:
        """Decode one token sequence without changing score semantics."""
        ...


WorkloadFactory = Callable[[Mapping[str, Any]], Sequence[NeedleCase]]
ModelFactory = Callable[[Mapping[str, Any]], Any]
EvictionRuleFactory = Callable[[Mapping[str, Any], NeedleCase], GenerationEvictionRule]
ClockFactory = Callable[[], Clock]
PeakMemoryMeterFactory = Callable[[], PeakMemoryMeter]


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("xb") as handle:
        handle.write(canonical_json_bytes(value))
        handle.write(b"\n")


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        raise NeedleBackendError(f"refusing to write empty artifact: {path.name}")
    with path.open("xb") as handle:
        for record in records:
            handle.write(canonical_json_bytes(record))
            handle.write(b"\n")


def _plain_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(canonical_json_bytes(config).decode("utf-8"))


@dataclass(frozen=True)
class NeedleBackend:
    """Inject every scientific rule and execute only resolved token-level cases.

    Accepts a `test-only-` run label (the development fixtures and the CPU gates) or the
    single launcher production label (kvbench.launchers.core, itself gated behind a
    registered needle rule binding). Any other label is refused so no development run can
    masquerade as a launched result -- the same contract HarnessRunBackend enforces.
    """

    workload_factory: WorkloadFactory
    model_factory: ModelFactory
    eviction_rule_factory: EvictionRuleFactory | None
    score_rule: NeedleScoreRule
    decoder: TokenDecoder
    timing_rule: TimingRule
    clock_factory: ClockFactory
    peak_memory_meter_factory: PeakMemoryMeterFactory
    required_device_type: str
    run_label: str
    # Reading-time methods attach as a context-manager factory over the model (the
    # kvpress press protocol); generation-time methods use eviction_rule_factory.
    # A dense reference run passes neither.
    prefill_attachment_factory: Callable[[Mapping[str, Any]], Any] | None = None

    def __post_init__(self) -> None:
        if not self.run_label.startswith("test-only-") and self.run_label != PRODUCTION_RUN_LABEL:
            raise NeedleBackendError(
                "needle runs require a test-only run label or the launcher production "
                f"label {PRODUCTION_RUN_LABEL!r}"
            )
        for name, value in (
            ("score rule", getattr(self.score_rule, "identifier", "")),
            ("decoder", getattr(self.decoder, "identifier", "")),
            ("timing rule", getattr(self.timing_rule, "identifier", "")),
            ("required device", self.required_device_type),
        ):
            if not isinstance(value, str) or not value or value != value.strip():
                raise NeedleBackendError(f"{name} identifier is invalid")

    def run(self, request: RunRequest) -> BackendResult:
        config = _plain_config(request.config)
        experiment = config.get("experiment")
        if not isinstance(experiment, dict):
            raise NeedleBackendError("resolved configuration lacks an experiment object")
        benchmark = experiment.get("benchmark")
        if not isinstance(benchmark, dict) or benchmark.get("name") != "needle":
            raise NeedleBackendError("needle backend requires a needle benchmark configuration")
        generation = experiment.get("generation")
        if not isinstance(generation, dict):
            raise NeedleBackendError("needle backend requires generation settings")
        if generation.get("do_sample") is not False or generation.get("num_beams") != 1:
            raise NeedleBackendError("the needle backend supports explicit greedy single-beam generation only")
        comparison = experiment.get("comparison")
        if not isinstance(comparison, dict):
            raise NeedleBackendError("needle backend requires comparison settings")
        if comparison.get("scoring_rule_id") != self.score_rule.identifier:
            raise NeedleBackendError("configured scoring rule disagrees with supplied score rule")
        query_visibility = comparison.get("query_visibility")
        if not isinstance(query_visibility, dict) or not isinstance(
            query_visibility.get("question_visible_to_compressor"), bool
        ):
            raise NeedleBackendError("query visibility must be explicit")
        translated_budget = config.get("translated_budget")
        if not isinstance(translated_budget, dict):
            raise NeedleBackendError("resolved configuration lacks a translated budget")
        per_layer_kept_tokens: list[int] | None = None
        budget_mode = translated_budget.get("mode")
        if budget_mode == "absolute":
            kept_tokens = translated_budget.get("kept_tokens_per_kv_head")
            if isinstance(kept_tokens, bool) or not isinstance(kept_tokens, int) or kept_tokens < 1:
                raise NeedleBackendError("translated kept-token budget is invalid")
        elif budget_mode == "per_layer":
            # The per-layer seam: one rectangle per layer,
            # uniform within a layer. The engine meters each layer's real rectangle.
            kept_tokens = None
            vector = translated_budget.get("per_layer_kept_tokens")
            if not isinstance(vector, list) or not vector:
                raise NeedleBackendError("per-layer budget must be a nonempty integer vector")
            for value in vector:
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise NeedleBackendError("per-layer budget entries must be positive integers")
            per_layer_kept_tokens = list(vector)
        elif budget_mode == "keep_all":
            kept_tokens = None
        else:
            raise NeedleBackendError(
                "the needle backend requires an explicit absolute, per_layer, or keep_all budget"
            )

        cases = tuple(self.workload_factory(config))
        expected_case_count = len(benchmark["depths"]) * benchmark["samples_per_cell"]
        if len(cases) != expected_case_count:
            raise NeedleBackendError(
                f"workload produced {len(cases)} cases, expected {expected_case_count}"
            )
        if len({case.case_id for case in cases}) != len(cases):
            raise NeedleBackendError("workload contains duplicate case identities")
        for case in cases:
            if len(case.document_token_ids) != benchmark["context_length_tokens"]:
                raise NeedleBackendError("case document length disagrees with benchmark configuration")
            if case.requested_depth not in benchmark["depths"]:
                raise NeedleBackendError("case depth is absent from benchmark configuration")
            if case.rules.prompt != comparison["prompt_rule_id"]:
                raise NeedleBackendError("case prompt rule disagrees with configuration")
            if case.rules.scoring != comparison["scoring_rule_id"]:
                raise NeedleBackendError("case scoring rule disagrees with configuration")

        model = self.model_factory(config)
        identity = config_hash(config)
        common = {
            "config_hash": identity,
            "harness_version": ENGINE_VERSION,
            "run_label": self.run_label,
            "source_commit": config["source"]["commit"],
        }
        has_attachment = self.prefill_attachment_factory is not None
        case_rows: list[dict[str, Any]] = []
        prediction_rows: list[dict[str, Any]] = []
        cache_rows: list[dict[str, Any]] = []
        timing_rows: list[dict[str, Any]] = []
        hits = 0
        for case_index, case in enumerate(cases):
            rule = (
                self.eviction_rule_factory(config, case)
                if self.eviction_rule_factory is not None
                else None
            )
            attachment = (
                self.prefill_attachment_factory(config)
                if self.prefill_attachment_factory is not None
                else None
            )
            if rule is not None and kept_tokens is None and per_layer_kept_tokens is None:
                raise NeedleBackendError("a generation-time rule requires a kept-token budget")
            result = generate_case(
                model=model,
                case=case,
                max_new_tokens=generation["max_new_tokens"],
                generation_seed=experiment["seeds"]["model_generation"],
                query_visible_to_attachment=query_visibility["question_visible_to_compressor"],
                eviction_rule=rule,
                kept_tokens_per_kv_head=kept_tokens if rule is not None else None,
                per_layer_kept_tokens=(
                    list(per_layer_kept_tokens)
                    if (rule is not None and per_layer_kept_tokens is not None)
                    else None
                ),
                clock=self.clock_factory(),
                peak_memory_meter=self.peak_memory_meter_factory(),
                required_device_type=self.required_device_type,
                prefill_attachment=attachment,
                eos_token_id=None,
            )
            hit = self.score_rule.score(result.generated_token_ids, case)
            if not isinstance(hit, bool):
                raise NeedleBackendError("score rule must return a boolean hit or miss")
            case_rows.append({**common, **case.to_record(), "case_index": case_index})
            prediction_rows.append(
                {
                    **common,
                    "case_id": case.case_id,
                    "case_index": case_index,
                    "decoder_id": self.decoder.identifier,
                    "expected_answer": self.decoder.decode(case.answer_token_ids),
                    "expected_answer_token_ids": list(case.answer_token_ids),
                    "generated_answer": self.decoder.decode(result.generated_token_ids),
                    "generated_token_ids": list(result.generated_token_ids),
                    "hit": hit,
                    "score_rule_id": self.score_rule.identifier,
                }
            )
            if result.cache_events:
                for event in result.cache_events:
                    cache_rows.append(
                        {
                            **common,
                            "case_id": case.case_id,
                            "case_index": case_index,
                            **event.to_record(),
                        }
                    )
            else:
                # Reading-time or dense run: no per-step events exist, so record the
                # final physical cache accounting once per case (cache bytes after
                # deletion are part of every needle output).
                cache_rows.append(
                    {
                        **common,
                        "case_id": case.case_id,
                        "case_index": case_index,
                        "phase": "reading_time" if has_attachment else "dense",
                        "final": result.final_cache.to_record(),
                    }
                )
            timing_rows.append(
                {
                    **common,
                    "case_id": case.case_id,
                    "case_index": case_index,
                    "derived": derive_timing(result.timing, self.timing_rule).to_record(),
                    "device_memory": result.device_memory.to_record(),
                    "raw_events": result.timing.to_record(),
                }
            )
            hits += int(hit)

        metrics = {
            **common,
            "document_count": len(cases),
            "hit_count": hits,
            "miss_count": len(cases) - hits,
            "score_rule_id": self.score_rule.identifier,
        }
        _write_jsonl(request.result_dir / "cases.jsonl", case_rows)
        _write_jsonl(request.result_dir / "predictions.jsonl", prediction_rows)
        _write_jsonl(request.result_dir / "cache_metrics.jsonl", cache_rows)
        _write_json(request.result_dir / "metrics.json", metrics)
        _write_jsonl(request.result_dir / "timing.jsonl", timing_rows)
        (request.result_dir / "log.txt").write_text(
            f"{self.run_label} completed {len(cases)} cases\n",
            encoding="utf-8",
        )
        return BackendResult(
            result_dir=request.result_dir,
            metadata={
                "document_count": len(cases),
                "harness_version": ENGINE_VERSION,
                "run_label": self.run_label,
            },
        )

