from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

import kvbench.runner.backend as runner_backend_module
from kvbench.engine.backend import NeedleBackend
from kvbench.engine.generation import EvictionContext
from kvbench.engine.metering import DerivedTiming, RawTimingEvents, TorchPeakMemoryMeter
from kvbench.engine.needle import NeedleRuleIds, build_needle_case
from kvbench.runner.backend import RunRequest, execute_backend
from kvbench.tests.factories import experiment_spec, resolved_run_config


REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = (
    "config.json",
    "cases.jsonl",
    "predictions.jsonl",
    "cache_metrics.jsonl",
    "metrics.json",
    "timing.jsonl",
    "log.txt",
)


class StepClock:
    def __init__(self) -> None:
        self.value = 0

    def now_ns(self) -> int:
        self.value += 1_000_000
        return self.value


class FixtureTimingRule:
    identifier = "test-only-timing-v1"

    def derive(self, events: RawTimingEvents) -> DerivedTiming:
        decode_seconds = (events.completed_ns - events.first_token_ready_ns) / 1e9
        return DerivedTiming(
            rule_id=self.identifier,
            time_to_first_token_seconds=(events.first_token_ready_ns - events.started_ns) / 1e9,
            tokens_per_second=events.generated_token_count / decode_seconds,
        )


class FixtureScorer:
    identifier = "test-only-score-v1"

    def score(self, generated_token_ids: tuple[int, ...], case) -> bool:
        return generated_token_ids == case.answer_token_ids


class FixtureDecoder:
    identifier = "test-only-integer-decoder-v1"

    def decode(self, token_ids: tuple[int, ...]) -> str:
        return " ".join(str(value) for value in token_ids)


class KeepRecentRule:
    identifier = "test-only-keep-recent-v1"
    requires_attentions = False

    def __init__(self, kept_tokens: int) -> None:
        self.kept_tokens = kept_tokens

    def select(self, context: EvictionContext):
        selections = []
        for positions in context.cache_positions:
            indices = torch.arange(positions.shape[-1] - self.kept_tokens, positions.shape[-1])
            selections.append(indices.reshape(1, 1, -1).expand(*positions.shape[:2], -1))
        return tuple(selections)


def _model_factory(config) -> LlamaForCausalLM:
    del config
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(44)
        model_config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=8192,
            eos_token_id=None,
            attention_dropout=0.0,
        )
        model_config._attn_implementation = "sdpa"
        return LlamaForCausalLM(model_config).eval()


def _workload_factory(config):
    del config
    needle = (2, 3, 2)
    length = 64
    return (
        build_needle_case(
            haystack_token_ids=tuple(4 + index % 50 for index in range(length - len(needle))),
            needle_token_ids=needle,
            question_token_ids=(1, 1),
            answer_token_ids=(0, 0, 0),
            document_token_count=length,
            needle_start_token=16,
            requested_depth=0.25,
            generation_seed=102,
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
        ),
    )


def _fixture_config() -> dict:
    config = resolved_run_config()
    config["experiment"] = experiment_spec("needle")
    config["experiment"]["benchmark"]["context_length_tokens"] = 64
    config["experiment"]["benchmark"]["depths"] = [0.25]
    config["experiment"]["benchmark"]["samples_per_cell"] = 1
    config["experiment"]["method"]["attachment"] = "generation_time"
    config["experiment"]["method"]["registry_id"] = "test-only-keep-recent"
    config["experiment"]["generation"]["max_new_tokens"] = 3
    config["translated_budget"]["kept_tokens_per_kv_head"] = 8
    config["experiment"]["budget"]["kept_tokens_per_kv_head"] = 8
    config["expected_artifacts"] = list(ARTIFACTS)
    return config


def _backend() -> NeedleBackend:
    return NeedleBackend(
        workload_factory=_workload_factory,
        model_factory=_model_factory,
        eviction_rule_factory=lambda config, case: KeepRecentRule(
            config["translated_budget"]["kept_tokens_per_kv_head"]
        ),
        score_rule=FixtureScorer(),
        decoder=FixtureDecoder(),
        timing_rule=FixtureTimingRule(),
        clock_factory=StepClock,
        peak_memory_meter_factory=TorchPeakMemoryMeter,
        required_device_type="cpu",
        run_label="test-only-needle-backend-v1",
    )


def test_needle_backend_runs_through_runner_contract_and_writes_declared_artifacts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(runner_backend_module, "validate_run_config", lambda *args, **kwargs: None)
    staging = tmp_path / "staging"
    result_dir = staging / "needle/model/method/budget/hash"
    result_dir.mkdir(parents=True)
    request = RunRequest(config=_fixture_config(), result_dir=result_dir, staging_root=staging)
    result = execute_backend(_backend(), request, repo_root=REPO_ROOT)

    assert result.result_dir == result_dir
    assert set(path.name for path in result_dir.iterdir()) == set(ARTIFACTS)
    assert not (result_dir / "DONE").exists()
    prediction = json.loads((result_dir / "predictions.jsonl").read_text(encoding="utf-8"))
    assert prediction["harness_version"] == "needle-engine-v1"
    assert prediction["run_label"] == "test-only-needle-backend-v1"
    assert prediction["score_rule_id"] == "test-only-score-v1"
    cache_rows = [
        json.loads(line)
        for line in (result_dir / "cache_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert cache_rows
    assert all(
        row["after"]["total_backing_storage_bytes"]
        == row["after"]["total_logical_bytes"]
        for row in cache_rows
    )
