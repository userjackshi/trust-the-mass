"""Needle-engine checks: the method-blind engine check, provenance checks, determinism
comparison, and the end-to-end needle engine gate.

The gate runs the needle engine end to end on CPU only: a deterministic tiny grouped-query
model, a 4096 token test-only needle fixture, two repeated backend executions in fresh
external temporary directories, byte comparison of every nontiming artifact, provenance and
physical cache accounting validation, and a sabotage suite proving each check can fail. Every
scientific value in the fixture is a labeled test-only value, never a registration. The gate
writes no DONE marker and publishes nothing.

Fixture repository: the gate writes the fixture experiment and registration into a
DISPOSABLE directory outside the project and passes that root to the unmodified production
validator and backend executor. When git is installed the directory is also committed, so
the recorded source identity carries a real commit; without git it stays a plain directory
and the commit is recorded as null, exactly as for a plain copy of the release. The JSON
schemas and the versions/datasets manifests load from the live tree's kvbench/configs by
module constant. The sabotage suite proves the remaining refusal paths for configuration
inputs (an edited registration that no longer matches its pinned SHA-256, a malformed
source identity record)."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from kvbench.engine.backend import ENGINE_VERSION, NeedleBackend
from kvbench.engine.cache import (
    PhysicalCacheError,
    apply_physical_eviction,
    assert_compact_cache,
)
from kvbench.engine.generation import (
    EvictionContext,
    GenerationEngineError,
    generate_case,
)
from kvbench.engine.gqa import GroupedQueryError, sum_query_head_votes
from kvbench.engine.metering import (
    DerivedTiming,
    DeviceMemoryObservation,
    MeteringError,
    PerfCounterClock,
    RawTimingEvents,
    TorchPeakMemoryMeter,
    derive_timing,
)
from kvbench.engine.needle import (
    NeedleCase,
    NeedleGenerationError,
    NeedleRuleIds,
    build_needle_case,
)
from kvbench.gates.harness import GateFailure, expect_failure
from kvbench.runner.backend import BackendContractError, RunRequest, execute_backend
from kvbench.runner.config import ConfigError, materialize_run_config, validate_run_config
from kvbench.runner.identity import canonical_json_bytes, config_hash

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _assert_external(path: Path, label: str) -> Path:
    """Refuse any gate workspace path that resolves inside the project repository."""
    resolved = path.resolve()
    if resolved == _PROJECT_ROOT or _PROJECT_ROOT in resolved.parents:
        raise GateFailure(
            f"{label} must be OUTSIDE the project repository, got {resolved}"
        )
    return resolved


_TIMING_ARTIFACT = "timing.jsonl"
_ROW_ARTIFACTS = (
    "cases.jsonl",
    "predictions.jsonl",
    "cache_metrics.jsonl",
    "timing.jsonl",
)
_FORBIDDEN_IMPORT_PREFIXES = ("kvbench.presses",)
_FORBIDDEN_ENGINE_NAMES = ("contourkv", "registry_id")


def _files(root: Path) -> dict[str, Path]:
    if not root.is_dir() or root.is_symlink():
        raise GateFailure(f"artifact root is not a plain directory: {root}")
    files: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise GateFailure(f"artifact tree contains a symlink: {path}")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = path
    return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compare_nontiming_artifacts(
    first: Path, second: Path, *, require_timing: bool = True
) -> dict[str, str]:
    """Require exact file sets and bytes except the one isolated timing artifact.

    require_timing=True (the needle engine's runs) demands the timing artifact be
    present; RULER and LongBench runs carry no timing artifact and pass False, in which
    case EVERY file is byte-compared.
    """
    left = _files(first)
    right = _files(second)
    if set(left) != set(right):
        missing = sorted(set(left) ^ set(right))[0]
        raise GateFailure(f"repeated runs have different artifact sets: {missing}")
    if require_timing and _TIMING_ARTIFACT not in left:
        raise GateFailure(f"repeated runs lack required timing artifact: {_TIMING_ARTIFACT}")
    hashes: dict[str, str] = {}
    for relative in sorted(left):
        if relative == _TIMING_ARTIFACT:
            continue
        first_hash = _sha256(left[relative])
        second_hash = _sha256(right[relative])
        if first_hash != second_hash:
            raise GateFailure(f"nontiming artifact differs across repeated runs: {relative}")
        hashes[relative] = first_hash
    return hashes


def _forbidden_name(value: str) -> str | None:
    lowered = value.lower()
    for forbidden in _FORBIDDEN_ENGINE_NAMES:
        if forbidden in lowered:
            return forbidden
    return None


_DYNAMIC_IMPORT_NAMES = ("import_module", "__import__")


def assert_method_blind_engine(engine_root: Path) -> None:
    """Reject method dependencies, registry branching, and deferred scientific logic.

    Covers the WHOLE engine source boundary recursively, and rejects dynamic-import
    primitives outright: a static firewall cannot follow importlib strings, so the
    engine simply may not use them.
    """
    paths = sorted(engine_root.rglob("*.py"))
    if not paths:
        raise GateFailure("engine source boundary contains no Python modules")
    for path in paths:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, SyntaxError) as exc:
            raise GateFailure(f"could not parse engine source {path}: {exc}") from exc
        for node in ast.walk(tree):
            imports: list[str] = []
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imports = [node.module]
            for imported in imports:
                if imported.startswith(_FORBIDDEN_IMPORT_PREFIXES):
                    raise GateFailure(f"forbidden engine dependency in {path.name}: {imported}")
            candidate: str | None = None
            if isinstance(node, ast.Name):
                candidate = node.id
            elif isinstance(node, ast.Attribute):
                candidate = node.attr
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                candidate = node.value
            if candidate is not None:
                if candidate in _DYNAMIC_IMPORT_NAMES:
                    raise GateFailure(
                        f"dynamic import is forbidden in the engine boundary: "
                        f"{path.name} uses {candidate}"
                    )
                forbidden = _forbidden_name(candidate)
                if forbidden is not None:
                    raise GateFailure(
                        f"forbidden scientific logic in {path.name}: {forbidden}"
                    )


def _load_json_records(path: Path) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    try:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            value = json.loads(line)
            if not isinstance(value, dict):
                raise GateFailure(f"result record is not an object: {path.name}:{line_number}")
            records.append(value)
    except (OSError, ValueError) as exc:
        raise GateFailure(f"could not parse result artifact {path}: {exc}") from exc
    if not records:
        raise GateFailure(f"result artifact is empty: {path.name}")
    return records


def validate_result_provenance(result_dir: Path, config: Mapping[str, Any]) -> None:
    """Require the run identity, source revision, and harness version on every result row."""
    expected = {
        "config_hash": config_hash(config),
        "harness_version": ENGINE_VERSION,
        "source_commit": config["source"]["commit"],
    }
    records: list[tuple[str, Mapping[str, Any]]] = []
    for name in _ROW_ARTIFACTS:
        for record in _load_json_records(result_dir / name):
            records.append((name, record))
    metrics_records = _load_json_records(result_dir / "metrics.json")
    if len(metrics_records) != 1:
        raise GateFailure("metrics.json must contain exactly one object")
    records.append(("metrics.json", metrics_records[0]))
    for name, record in records:
        for field, value in expected.items():
            if record.get(field) != value:
                raise GateFailure(f"{name} has missing or incorrect {field}")


# --------------------------------------------------------------------------- #
# Executable development gate: fixture settings and labeled test-only rules
# --------------------------------------------------------------------------- #

_RUN_LABEL = "test-only-needle-engine-gate-v1"
_RESULT_ARTIFACTS = (
    "config.json",
    "cases.jsonl",
    "predictions.jsonl",
    "cache_metrics.jsonl",
    "metrics.json",
    "timing.jsonl",
    "log.txt",
)
_FLOAT32_BYTES = 4


@dataclass(frozen=True)
class DevGateSettings:
    """Test-only fixture dimensions for the needle-engine gate.

    Every value is a test-only choice, not a registration. The default context length is
    the 4096 token fixture the gate runs.
    """

    context_length_tokens: int = 4096
    depths: tuple[float, ...] = (0.25, 0.75)
    samples_per_cell: int = 1
    kept_tokens_per_kv_head: int = 64
    max_new_tokens: int = 4
    question_token_count: int = 6
    vocab_size: int = 160
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 8
    max_position_embeddings: int = 8192
    model_seed: int = 20260720

    def __post_init__(self) -> None:
        if self.num_attention_heads % self.num_key_value_heads:
            raise GateFailure("development model must have an exact grouped-query layout")
        if self.num_attention_heads == self.num_key_value_heads:
            raise GateFailure("development model must be grouped-query, not multi-head")
        prompt = self.context_length_tokens + self.question_token_count
        if prompt + self.max_new_tokens > self.max_position_embeddings:
            raise GateFailure("development fixture exceeds the model position budget")
        if self.kept_tokens_per_kv_head >= self.context_length_tokens:
            raise GateFailure("development budget must actually delete cache entries")

    @property
    def prompt_token_count(self) -> int:
        return self.context_length_tokens + self.question_token_count

    @property
    def case_count(self) -> int:
        return len(self.depths) * self.samples_per_cell

    @property
    def kept_layer_bytes(self) -> int:
        per_token = self.num_key_value_heads * (self.head_dim + self.head_dim) * _FLOAT32_BYTES
        return self.kept_tokens_per_kv_head * per_token


class _DevGroupSummedTopMassRule:
    """Test-only generation-time rule: group-summed last-row scores, top budget kept.

    This is a development data-plane exercise of the grouped-attention seam, not a
    registered method. It reads only the grouped attentions and budget it is handed.
    """

    identifier = "test-only-group-summed-top-mass-v1"
    requires_attentions = True

    def __init__(self, kept_tokens: int) -> None:
        self.kept_tokens = kept_tokens

    def select(self, context: EvictionContext) -> Sequence[torch.Tensor]:
        if context.grouped_attentions is None:
            raise GenerationEngineError("development rule requires grouped attentions")
        selections = []
        for grouped in context.grouped_attentions:
            scores = grouped[:, :, -1, :]
            kept = min(self.kept_tokens, scores.shape[-1])
            indices = scores.topk(kept, dim=-1).indices.sort(dim=-1).values
            selections.append(indices)
        return tuple(selections)


class _DevKeepAllRule:
    """Sabotage-only rule that pretends masking is deletion by keeping every entry."""

    identifier = "test-only-masking-placebo-v1"
    requires_attentions = False

    def select(self, context: EvictionContext) -> Sequence[torch.Tensor]:
        selections = []
        for positions in context.cache_positions:
            length = positions.shape[-1]
            indices = torch.arange(length).reshape(1, 1, -1)
            selections.append(indices.expand(positions.shape[0], positions.shape[1], -1))
        return tuple(selections)


class _DevExactTokenScorer:
    identifier = "test-only-exact-token-match-v1"

    def score(self, generated_token_ids: tuple[int, ...], case: NeedleCase) -> bool:
        return tuple(generated_token_ids[: len(case.answer_token_ids)]) == case.answer_token_ids


class _DevIntegerDecoder:
    identifier = "test-only-integer-decoder-v1"

    def decode(self, token_ids: tuple[int, ...]) -> str:
        return " ".join(str(value) for value in token_ids)


class _DevTimingRule:
    identifier = "test-only-timing-derivation-v1"

    def derive(self, events: RawTimingEvents) -> DerivedTiming:
        first = (events.first_token_ready_ns - events.started_ns) / 1e9
        decode_seconds = (events.completed_ns - events.first_token_ready_ns) / 1e9
        rate = events.generated_token_count / decode_seconds if decode_seconds > 0 else 0.0
        return DerivedTiming(
            rule_id=self.identifier,
            time_to_first_token_seconds=first,
            tokens_per_second=rate,
        )


def _dev_rules() -> NeedleRuleIds:
    return NeedleRuleIds(
        corpus_assembly="test-only-synthetic-corpus-v1",
        fact="test-only-fact-v1",
        question="test-only-question-v1",
        depth="test-only-round-depth-v1",
        prompt="test-only-prompt-v1",
        scoring=_DevExactTokenScorer.identifier,
    )


def _dev_model_factory(
    settings: DevGateSettings, attn_implementation: str = "eager"
) -> Callable[[Mapping[str, Any]], Any]:
    """Deterministic tiny grouped-query model. Eager attention for rules that read
    attention probabilities; sdpa for press-compressed decoding, whose maskless
    causal path matches the kvpress generation convention."""

    def factory(config: Mapping[str, Any]) -> Any:
        del config
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(settings.model_seed)
            model_config = LlamaConfig(
                vocab_size=settings.vocab_size,
                hidden_size=settings.hidden_size,
                intermediate_size=settings.intermediate_size,
                num_hidden_layers=settings.num_hidden_layers,
                num_attention_heads=settings.num_attention_heads,
                num_key_value_heads=settings.num_key_value_heads,
                head_dim=settings.head_dim,
                max_position_embeddings=settings.max_position_embeddings,
                attention_dropout=0.0,
                eos_token_id=None,
            )
            model_config._attn_implementation = attn_implementation
            return LlamaForCausalLM(model_config).eval()

    return factory


def _dev_case(settings: DevGateSettings, *, seed: int, depth: float, repetition: int,
              case_index: int) -> NeedleCase:
    needle = (150, 151, 152, 153)
    question = tuple(140 + index for index in range(settings.question_token_count))
    answer = (120, 121)
    haystack_length = settings.context_length_tokens - len(needle)
    generator = random.Random(seed * 1000 + case_index)
    haystack = tuple(generator.randrange(10, 100) for _ in range(haystack_length))
    start = round(depth * haystack_length)
    return build_needle_case(
        haystack_token_ids=haystack,
        needle_token_ids=needle,
        question_token_ids=question,
        answer_token_ids=answer,
        document_token_count=settings.context_length_tokens,
        needle_start_token=start,
        requested_depth=depth,
        generation_seed=seed,
        repetition_index=repetition,
        rules=_dev_rules(),
        corpus_record_ids=(f"test-only-synthetic-row-{case_index}",),
    )


def _dev_workload_factory(settings: DevGateSettings) -> Callable[[Mapping[str, Any]], Any]:
    def factory(config: Mapping[str, Any]) -> tuple[NeedleCase, ...]:
        benchmark = config["experiment"]["benchmark"]
        seed = config["experiment"]["seeds"]["document_generation"]
        cases = []
        case_index = 0
        for depth in benchmark["depths"]:
            for repetition in range(benchmark["samples_per_cell"]):
                cases.append(
                    _dev_case(
                        settings,
                        seed=seed,
                        depth=depth,
                        repetition=repetition,
                        case_index=case_index,
                    )
                )
                case_index += 1
        return tuple(cases)

    return factory


def build_dev_backend(settings: DevGateSettings) -> NeedleBackend:
    """Assemble the labeled development backend for the executable gate."""
    return NeedleBackend(
        workload_factory=_dev_workload_factory(settings),
        model_factory=_dev_model_factory(settings),
        eviction_rule_factory=lambda config, case: _DevGroupSummedTopMassRule(
            config["translated_budget"]["kept_tokens_per_kv_head"]
        ),
        score_rule=_DevExactTokenScorer(),
        decoder=_DevIntegerDecoder(),
        timing_rule=_DevTimingRule(),
        clock_factory=PerfCounterClock,
        peak_memory_meter_factory=TorchPeakMemoryMeter,
        required_device_type="cpu",
        run_label=_RUN_LABEL,
    )


# --------------------------------------------------------------------------- #
# Disposable fixture repository: the documented development validation seam
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class DevFixtureRepo:
    """One disposable fixture repository for unweakened production validation.

    ``commit`` is the fixture's git commit, or None when git is not installed and the
    fixture is a plain directory.
    """

    root: Path
    experiment_relative: str
    commit: str | None


def _git(root: Path, *arguments: str) -> str:
    # Scrub inherited GIT_* variables: with GIT_DIR or GIT_WORK_TREE exported by a
    # caller, these commands would otherwise operate on that repository instead of
    # the disposable fixture.
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("GIT_")}
    completed = subprocess.run(
        [
            "git",
            "-c",
            "user.name=kvbench-dev-gate",
            "-c",
            "user.email=kvbench-dev-gate",
            "-c",
            "commit.gpgsign=false",
            *arguments,
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    if completed.returncode != 0:
        raise GateFailure(
            f"fixture repository command failed: git {' '.join(arguments)}: "
            f"{completed.stderr.strip()}"
        )
    return completed.stdout.strip()


def commit_fixture(root: Path, message: str) -> str | None:
    """Commit a fixture directory and return the commit, or None without git.

    The production validator records a git commit only when the repository root is a git
    work tree; a plain directory records commit null, so the fixtures run unchanged on a
    machine with no git binary.
    """
    if shutil.which("git") is None:
        return None
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", message)
    return _git(root, "rev-parse", "HEAD")


def _dev_experiment_document(settings: DevGateSettings, registration_sha256: str) -> dict:
    return {
        "schema_version": 1,
        "benchmark": {
            "name": "needle",
            "dataset_manifest_key": "needle_corpus",
            "context_length_tokens": settings.context_length_tokens,
            "depths": list(settings.depths),
            "samples_per_cell": settings.samples_per_cell,
            "corpus_split": "train",
        },
        "model": {
            "repository_id": "test-only/development-model",
            "revision": "1" * 40,
            "tokenizer_repository_id": "test-only/development-tokenizer",
            "tokenizer_revision": "2" * 40,
            "dtype": "float32",
            "trust_remote_code": False,
        },
        "method": {
            "registry_id": "test-only-development-rule",
            "attachment": "generation_time",
            "parameter_schema_id": "test-only-empty-v1",
            "parameters": {},
        },
        "budget": {
            "mode": "absolute",
            "unit": "kept_tokens_per_kv_head",
            "kept_tokens_per_kv_head": settings.kept_tokens_per_kv_head,
            "translation_rule_id": "test-only-direct-v1",
        },
        "comparison": {
            "query_visibility": {
                "source": "official_native",
                "question_visible_to_compressor": True,
            },
            "scoring_rule_id": _DevExactTokenScorer.identifier,
            "prompt_rule_id": "test-only-prompt-v1",
            "answer_length_rule_id": "test-only-answer-v1",
            "pass_fail_registration_id": "test-only-dev-gate-v1",
            "pass_fail_registration_sha256": registration_sha256,
        },
        "generation": {
            "do_sample": False,
            "max_new_tokens": settings.max_new_tokens,
            "temperature": 1.0,
            "top_p": 1.0,
            "num_beams": 1,
        },
        "seeds": {
            "dataset_sampling": 20260721,
            "document_generation": 20260722,
            "model_generation": 20260723,
            "method": 20260724,
        },
        "registrations": [
            {
                "id": "test-only-dev-gate-v1",
                "path": "kvbench/configs/registrations/test-only-dev-gate.json",
                "sha256": registration_sha256,
            }
        ],
    }


def build_dev_fixture_repository(
    parent: Path, settings: DevGateSettings, *, name: str = "fixture-repo"
) -> DevFixtureRepo:
    """Write (and, with git, commit) the fixture experiment in a disposable external
    repository."""
    root = _assert_external(parent, "fixture repository parent") / name
    registration_dir = root / "kvbench" / "configs" / "registrations"
    experiment_dir = root / "kvbench" / "configs" / "needle"
    registration_dir.mkdir(parents=True)
    experiment_dir.mkdir(parents=True)
    registration = registration_dir / "test-only-dev-gate.json"
    registration.write_text('{"test_only_development_gate": true}\n', encoding="utf-8")
    registration_sha256 = hashlib.sha256(registration.read_bytes()).hexdigest()
    experiment_relative = "kvbench/configs/needle/test-only-dev-gate.json"
    (root / experiment_relative).write_text(
        json.dumps(
            _dev_experiment_document(settings, registration_sha256),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    commit = commit_fixture(root, "needle-engine gate fixture")
    return DevFixtureRepo(root=root, experiment_relative=experiment_relative, commit=commit)


def materialize_dev_config(fixture: DevFixtureRepo, settings: DevGateSettings) -> dict:
    """Materialize the fixture run through the unmodified production validator."""
    return materialize_run_config(
        repo_root=fixture.root,
        experiment_path=fixture.experiment_relative,
        translated_budget={
            "mode": "absolute",
            "adapter_id": "test-only-direct-v1",
            "kept_tokens_per_kv_head": settings.kept_tokens_per_kv_head,
            "parameters": {},
        },
        backend={"identifier": "test-only-development-needle-backend", "parameters": {}},
        results_store_uri="file:///kvbench-needle-engine-gate/never-published",
        expected_artifacts=list(_RESULT_ARTIFACTS),
    )


def execute_dev_run(
    config: Mapping[str, Any],
    *,
    fixture_root: Path,
    workspace: Path,
    run_name: str,
    backend: Any,
) -> Path:
    """Execute one backend run in a fresh staging directory below the workspace."""
    staging = workspace / run_name
    staging.mkdir(parents=True)
    result_dir = staging / "needle-dev" / config_hash(config)[:12]
    result_dir.mkdir(parents=True)
    request = RunRequest(config=config, result_dir=result_dir, staging_root=staging)
    execute_backend(backend, request, repo_root=fixture_root)
    if (result_dir / "DONE").exists():
        raise GateFailure("development gate must never produce a DONE marker")
    return result_dir


# --------------------------------------------------------------------------- #
# Result validation: physical bytes, device-memory honesty, aggregation identity
# --------------------------------------------------------------------------- #


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def assert_physical_cache_accounting(result_dir: Path, settings: DevGateSettings) -> dict:
    """Require exact compact-byte arithmetic on every recorded eviction event."""
    rows = _read_jsonl(result_dir / "cache_metrics.jsonl")
    expected_events = settings.case_count * settings.max_new_tokens
    if len(rows) != expected_events:
        raise GateFailure(
            f"expected {expected_events} eviction events, found {len(rows)}"
        )
    expected_layer_bytes = settings.kept_layer_bytes
    expected_total = expected_layer_bytes * settings.num_hidden_layers
    for row in rows:
        after = row["after"]
        if len(after["layers"]) != settings.num_hidden_layers:
            raise GateFailure("eviction event does not cover every model layer")
        for layer in after["layers"]:
            if layer["tokens"] != settings.kept_tokens_per_kv_head:
                raise GateFailure("post-eviction cache does not hold the exact budget")
            if layer["kv_heads"] != settings.num_key_value_heads:
                raise GateFailure("post-eviction cache lost its key-value-head layout")
            if layer["logical_bytes"] != expected_layer_bytes:
                raise GateFailure("post-eviction logical bytes disagree with arithmetic")
            if layer["backing_storage_bytes"] != expected_layer_bytes:
                raise GateFailure("post-eviction backing storage is not compact")
        if after["total_logical_bytes"] != expected_total:
            raise GateFailure("post-eviction total logical bytes disagree with arithmetic")
        if after["total_backing_storage_bytes"] != expected_total:
            raise GateFailure("post-eviction total backing storage is not compact")
        before_tokens = {layer["tokens"] for layer in row["before"]["layers"]}
        if row["phase"] == "prefill":
            if before_tokens != {settings.prompt_token_count}:
                raise GateFailure("prefill eviction started from the wrong cache length")
        elif row["phase"] == "decode":
            if before_tokens != {settings.kept_tokens_per_kv_head + 1}:
                raise GateFailure("decode eviction started from the wrong cache length")
        else:
            raise GateFailure(f"eviction event has an unknown phase label: {row['phase']!r}")
        if row["kept_tokens_per_kv_head"] != settings.kept_tokens_per_kv_head:
            raise GateFailure("eviction event recorded the wrong kept budget")
    by_case: dict[str, dict[str, int]] = {}
    for row in rows:
        case = by_case.setdefault(str(row["case_id"]), {"prefill": 0, "decode": 0})
        case[row["phase"]] += 1
    if len(by_case) != settings.case_count:
        raise GateFailure(
            f"eviction events cover {len(by_case)} cases, expected {settings.case_count}"
        )
    for case_id, counts in by_case.items():
        if counts["prefill"] != 1 or counts["decode"] != settings.max_new_tokens - 1:
            raise GateFailure(f"case {case_id} has a wrong per-phase event split: {counts}")
    return {
        "events": len(rows),
        "expected_layer_bytes": expected_layer_bytes,
        "expected_total_bytes": expected_total,
    }


def assert_cpu_memory_honesty(result_dir: Path, expected_rows: int) -> None:
    """Reject any numeric GPU peak-memory value observed on a CPU run.

    Also pins the timing artifact's cardinality: exactly one row per case, so a
    silently dropped timing row can never pass (the timing file is the one artifact
    excluded from byte comparison, so its row count must be pinned here).
    """
    rows = _read_jsonl(result_dir / "timing.jsonl")
    if len(rows) != expected_rows:
        raise GateFailure(
            f"timing artifact has {len(rows)} rows, expected {expected_rows}"
        )
    for row in rows:
        memory = row["device_memory"]
        if memory["device_type"] != "cpu":
            raise GateFailure("development gate rows must come from the CPU device")
        if memory["peak_gpu_memory_available"] is not False:
            raise GateFailure("CPU rows must mark GPU peak memory unavailable")
        if memory["peak_gpu_memory_bytes"] is not None:
            raise GateFailure("CPU rows must record a null GPU peak, not a number")


def assert_metrics_sanity(result_dir: Path, settings: DevGateSettings) -> dict:
    metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
    if metrics["document_count"] != settings.case_count:
        raise GateFailure("metrics document count disagrees with the fixture workload")
    if metrics["hit_count"] + metrics["miss_count"] != settings.case_count:
        raise GateFailure("metrics hit and miss counts do not partition the workload")
    return {"document_count": metrics["document_count"], "hit_count": metrics["hit_count"]}


def verify_grouped_aggregation(
    aggregator: Callable[..., torch.Tensor],
    *,
    num_kv_heads: int = 2,
) -> None:
    """Require exact group-summed aggregation from a candidate implementation."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        votes = torch.randn(1, 4, 3, 5)
    group = votes.shape[1] // num_kv_heads
    expected = votes.reshape(1, num_kv_heads, group, 3, 5).sum(dim=2)
    candidate = aggregator(votes, num_kv_heads=num_kv_heads)
    if candidate.shape != expected.shape or not torch.equal(candidate, expected):
        raise GateFailure("grouped-query aggregation is not the exact group sum")


def assert_config_artifact_identity(result_dir: Path, config: Mapping[str, Any]) -> str:
    """Require the published config artifact to be the exact canonical run identity."""
    written = (result_dir / "config.json").read_bytes()
    if written != canonical_json_bytes(config):
        raise GateFailure("config.json does not equal the canonical resolved configuration")
    return config_hash(config)


# --------------------------------------------------------------------------- #
# Sabotage suite: prove every new check can fail
# --------------------------------------------------------------------------- #


def _tiny_cache(tokens: int = 32):
    """Build one real key-value cache from a deterministic two-head tiny model."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            max_position_embeddings=256,
            attention_dropout=0.0,
            eos_token_id=None,
        )
        config._attn_implementation = "sdpa"
        model = LlamaForCausalLM(config).eval()
        ids = torch.randint(2, 60, (1, tokens))
        with torch.inference_mode():
            output = model(input_ids=ids, use_cache=True)
    return model, output.past_key_values


def _tiny_case(document_tokens: int = 32) -> NeedleCase:
    return _dev_case(
        DevGateSettings(
            context_length_tokens=document_tokens,
            depths=(0.5,),
            kept_tokens_per_kv_head=4,
            question_token_count=2,
            max_new_tokens=1,
        ),
        seed=5,
        depth=0.5,
        repetition=0,
        case_index=0,
    )


@dataclass(frozen=True)
class _OmittingBackend:
    """Sabotage wrapper that deletes one declared artifact after the real run."""

    inner: Any

    def run(self, request: RunRequest) -> Any:
        result = self.inner.run(request)
        (request.result_dir / "metrics.json").unlink()
        return result


def run_sabotage_checks(
    *,
    settings: DevGateSettings,
    config: Mapping[str, Any],
    fixture_root: Path,
    workspace: Path,
    reference_run: Path,
) -> list[dict[str, str]]:
    """Prove each needle-engine check catches its planted defect; return the evidence list."""
    evidence: list[dict[str, str]] = []

    def check(name: str, sabotage: Callable[[], None],
              expected: type[BaseException], contains: str | None = None) -> None:
        expect_failure(name, sabotage, expected, contains=contains)
        evidence.append({"name": name, "caught": expected.__name__})

    tiny = DevGateSettings(
        context_length_tokens=32,
        depths=(0.5,),
        kept_tokens_per_kv_head=4,
        question_token_count=2,
        max_new_tokens=1,
    )

    def off_by_one() -> None:
        case = _tiny_case()
        build_needle_case(
            haystack_token_ids=case.document_token_ids[: 32 - len(case.needle_token_ids) - 1],
            needle_token_ids=case.needle_token_ids,
            question_token_ids=case.question_token_ids,
            answer_token_ids=case.answer_token_ids,
            document_token_count=32,
            needle_start_token=4,
            requested_depth=0.5,
            generation_seed=5,
            repetition_index=0,
            rules=_dev_rules(),
            corpus_record_ids=("test-only-row",),
        )

    check("off_by_one_needle_document", off_by_one, NeedleGenerationError, "token count")

    def duplicate_fact() -> None:
        needle = (150, 151, 152, 153)
        haystack = needle + tuple(11 for _ in range(32 - 2 * len(needle)))
        build_needle_case(
            haystack_token_ids=haystack,
            needle_token_ids=needle,
            question_token_ids=(140, 141),
            answer_token_ids=(120,),
            document_token_count=32,
            needle_start_token=16,
            requested_depth=0.5,
            generation_seed=5,
            repetition_index=0,
            rules=_dev_rules(),
            corpus_record_ids=("test-only-row",),
        )

    check("duplicate_planted_fact", duplicate_fact, NeedleGenerationError, "already contains")

    def wrong_selection_shape() -> None:
        _, cache = _tiny_cache()
        bad = torch.arange(4).reshape(1, 1, 4).expand(1, 3, 4)
        apply_physical_eviction(cache, (bad,), kept_tokens_per_kv_head=4)

    check(
        "wrong_kv_head_selection_shape",
        wrong_selection_shape,
        PhysicalCacheError,
        "key-value heads",
    )

    def unsorted_indices() -> None:
        _, cache = _tiny_cache()
        bad = torch.tensor([[[3, 3, 2, 1], [0, 1, 2, 3]]])
        apply_physical_eviction(cache, (bad,), kept_tokens_per_kv_head=4)

    check(
        "duplicate_or_unsorted_indices",
        unsorted_indices,
        PhysicalCacheError,
        "strictly increasing",
    )

    def slice_view_placebo() -> None:
        keys = torch.randn(1, 2, 32, 4)
        values = torch.randn(1, 2, 32, 4)
        layer = SimpleNamespace(keys=keys.narrow(2, 0, 4), values=values.narrow(2, 0, 4))
        assert_compact_cache(SimpleNamespace(layers=[layer]))

    check("slice_view_placebo_not_deletion", slice_view_placebo, PhysicalCacheError, "compact")

    def masking_placebo() -> None:
        model, cache = _tiny_cache()
        del model
        rule = _DevKeepAllRule()
        context = EvictionContext(
            phase="prefill",
            step_index=0,
            absolute_position=31,
            cache_metrics=None,  # type: ignore[arg-type]
            cache_positions=tuple(
                torch.arange(32).reshape(1, 1, -1).expand(1, 2, -1)
                for _ in range(1)
            ),
            grouped_attentions=None,
        )
        apply_physical_eviction(cache, tuple(rule.select(context)), kept_tokens_per_kv_head=4)

    check("masking_placebo_keeps_everything", masking_placebo, PhysicalCacheError, "shape")

    def invalid_group_layout() -> None:
        sum_query_head_votes(torch.randn(1, 5, 3, 7), num_kv_heads=2)

    check("invalid_grouped_query_layout", invalid_group_layout, GroupedQueryError, "divisible")

    def broken_aggregation() -> None:
        def impostor(votes: torch.Tensor, *, num_kv_heads: int) -> torch.Tensor:
            group = votes.shape[1] // num_kv_heads
            reshaped = votes.reshape(votes.shape[0], num_kv_heads, group, *votes.shape[2:])
            return reshaped.mean(dim=2)

        verify_grouped_aggregation(impostor)

    check("incorrect_group_aggregation", broken_aggregation, GateFailure, "group sum")

    def nonmonotonic_timing() -> None:
        RawTimingEvents(
            started_ns=50,
            prefill_model_completed_ns=40,
            first_eviction_completed_ns=60,
            first_token_ready_ns=70,
            completed_ns=80,
            generated_token_count=1,
        )

    check("nonmonotonic_raw_timing", nonmonotonic_timing, MeteringError, "monotonic")

    def invalid_derived_timing() -> None:
        class MislabeledRule:
            identifier = "test-only-mislabeled-v1"

            def derive(self, events: RawTimingEvents) -> DerivedTiming:
                return DerivedTiming(
                    rule_id="test-only-other-v1",
                    time_to_first_token_seconds=0.0,
                    tokens_per_second=0.0,
                )

        derive_timing(
            RawTimingEvents(
                started_ns=1,
                prefill_model_completed_ns=2,
                first_eviction_completed_ns=3,
                first_token_ready_ns=4,
                completed_ns=5,
                generated_token_count=1,
            ),
            MislabeledRule(),
        )

    check("invalid_derived_timing", invalid_derived_timing, MeteringError, "disagrees")

    def false_gpu_peak() -> None:
        DeviceMemoryObservation(
            device_type="cpu",
            peak_gpu_memory_available=False,
            peak_gpu_memory_bytes=123,
        )

    check("false_numeric_gpu_peak_on_cpu", false_gpu_peak, MeteringError, "null")

    def false_gpu_peak_in_rows() -> None:
        tampered = workspace / "sabotage-memory-rows"
        shutil.copytree(reference_run, tampered)
        rows = _read_jsonl(tampered / "timing.jsonl")
        rows[0]["device_memory"]["peak_gpu_memory_available"] = True
        (tampered / "timing.jsonl").write_text(
            "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
            encoding="utf-8",
        )
        assert_cpu_memory_honesty(tampered, settings.case_count)

    check("false_gpu_peak_in_result_rows", false_gpu_peak_in_rows, GateFailure, "unavailable")

    def wrong_device() -> None:
        model, _ = _tiny_cache()
        generate_case(
            model=model,
            case=_tiny_case(),
            max_new_tokens=1,
            generation_seed=1,
            query_visible_to_attachment=True,
            eviction_rule=None,
            kept_tokens_per_kv_head=None,
            clock=PerfCounterClock(),
            peak_memory_meter=TorchPeakMemoryMeter(),
            required_device_type="cuda",
        )

    check("wrong_required_device", wrong_device, GenerationEngineError, "required device")

    def changed_nontiming_artifact() -> None:
        tampered = workspace / "sabotage-changed-artifact"
        shutil.copytree(reference_run, tampered)
        payload = bytearray((tampered / "predictions.jsonl").read_bytes())
        payload[0] ^= 0x01
        (tampered / "predictions.jsonl").write_bytes(bytes(payload))
        compare_nontiming_artifacts(reference_run, tampered)

    check(
        "changed_nontiming_artifact",
        changed_nontiming_artifact,
        GateFailure,
        "predictions.jsonl",
    )

    def forbidden_dependency() -> None:
        sabotage_dir = workspace / "sabotage-engine-dependency"
        sabotage_dir.mkdir()
        (sabotage_dir / "bad.py").write_text(
            "from kvbench.presses import anything\n", encoding="utf-8"
        )
        assert_method_blind_engine(sabotage_dir)

    check("forbidden_method_dependency", forbidden_dependency, GateFailure, "dependency")

    def forbidden_deferred_logic() -> None:
        sabotage_dir = workspace / "sabotage-engine-logic"
        sabotage_dir.mkdir()
        (sabotage_dir / "bad.py").write_text("contourkv_threshold = 1\n", encoding="utf-8")
        assert_method_blind_engine(sabotage_dir)

    check("forbidden_method_logic", forbidden_deferred_logic, GateFailure)

    def forbidden_registry_branching() -> None:
        sabotage_dir = workspace / "sabotage-engine-registry"
        sabotage_dir.mkdir()
        (sabotage_dir / "bad.py").write_text(
            "chosen = experiment.registry_id\n", encoding="utf-8"
        )
        assert_method_blind_engine(sabotage_dir)

    check("forbidden_method_registry_branching", forbidden_registry_branching, GateFailure)

    def missing_provenance() -> None:
        tampered = workspace / "sabotage-provenance"
        shutil.copytree(reference_run, tampered)
        rows = _read_jsonl(tampered / "cases.jsonl")
        rows[0].pop("config_hash")
        (tampered / "cases.jsonl").write_text(
            "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
            encoding="utf-8",
        )
        validate_result_provenance(tampered, config)

    check("missing_row_provenance", missing_provenance, GateFailure, "config_hash")

    def omitted_artifact() -> None:
        execute_dev_run(
            config,
            fixture_root=fixture_root,
            workspace=workspace,
            run_name="sabotage-omitted-artifact",
            backend=_OmittingBackend(inner=build_dev_backend(settings)),
        )

    check("omitted_backend_artifact", omitted_artifact, BackendContractError, "metrics.json")

    def nested_engine_dependency() -> None:
        sabotage_dir = workspace / "sabotage-engine-nested"
        (sabotage_dir / "sub").mkdir(parents=True)
        (sabotage_dir / "ok.py").write_text("value = 1\n", encoding="utf-8")
        (sabotage_dir / "sub" / "bad.py").write_text(
            "from kvbench.presses import anything\n", encoding="utf-8"
        )
        assert_method_blind_engine(sabotage_dir)

    check("nested_engine_module_dependency", nested_engine_dependency, GateFailure)

    def dynamic_import_in_engine() -> None:
        sabotage_dir = workspace / "sabotage-engine-dynamic"
        sabotage_dir.mkdir()
        (sabotage_dir / "bad.py").write_text(
            "import importlib\nmodule = importlib.import_module(chr(107))\n",
            encoding="utf-8",
        )
        assert_method_blind_engine(sabotage_dir)

    check("dynamic_import_in_engine", dynamic_import_in_engine, GateFailure, "dynamic")

    def edited_registration_refused() -> None:
        edited = build_dev_fixture_repository(
            workspace, settings, name="sabotage-fixture-edited-registration"
        )
        registration = (
            edited.root / "kvbench" / "configs" / "registrations" / "test-only-dev-gate.json"
        )
        registration.write_text('{"test_only_development_gate": false}\n', encoding="utf-8")
        materialize_dev_config(edited, settings)

    check(
        "edited_registration_refused",
        edited_registration_refused,
        ConfigError,
        "registration SHA-256 mismatch",
    )

    def malformed_source_identity_refused() -> None:
        tampered_config = json.loads(canonical_json_bytes(config).decode("utf-8"))
        tampered_config["source"]["content_sha256"] = "not-a-digest"
        validate_run_config(tampered_config, repo_root=fixture_root)

    check(
        "malformed_source_identity_refused",
        malformed_source_identity_refused,
        ConfigError,
        "source",
    )

    return evidence


# --------------------------------------------------------------------------- #
# Gate orchestration
# --------------------------------------------------------------------------- #


def run_needle_engine_gate(
    settings: DevGateSettings | None = None,
    *,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """Run the complete needle-engine gate and return its evidence record."""
    started = time.perf_counter()
    settings = settings or DevGateSettings()
    if workspace is None:
        workspace = Path(tempfile.mkdtemp(prefix="kvbench-needle-engine-gate-"))
    workspace = _assert_external(workspace, "gate workspace")
    engine_root = Path(__file__).resolve().parents[1] / "engine"
    assert_method_blind_engine(engine_root)
    verify_grouped_aggregation(sum_query_head_votes)

    fixture = build_dev_fixture_repository(workspace, settings)
    config = materialize_dev_config(fixture, settings)
    backend = build_dev_backend(settings)
    first = execute_dev_run(
        config,
        fixture_root=fixture.root,
        workspace=workspace,
        run_name="run-1",
        backend=backend,
    )
    second = execute_dev_run(
        config,
        fixture_root=fixture.root,
        workspace=workspace,
        run_name="run-2",
        backend=backend,
    )
    nontiming = compare_nontiming_artifacts(first, second)
    identity = assert_config_artifact_identity(first, config)
    validate_result_provenance(first, config)
    validate_result_provenance(second, config)
    accounting_first = assert_physical_cache_accounting(first, settings)
    accounting_second = assert_physical_cache_accounting(second, settings)
    if accounting_first != accounting_second:
        raise GateFailure("repeated runs disagree on cache accounting")
    assert_cpu_memory_honesty(first, settings.case_count)
    assert_cpu_memory_honesty(second, settings.case_count)
    metrics = assert_metrics_sanity(first, settings)
    for run_dir in (first, second):
        if (run_dir / "DONE").exists():
            raise GateFailure("gate runs must not contain DONE markers")
    sabotage = run_sabotage_checks(
        settings=settings,
        config=config,
        fixture_root=fixture.root,
        workspace=workspace,
        reference_run=first,
    )
    return {
        "gate": "needle-engine-gate",
        "workspace": str(workspace),
        "fixture_commit": fixture.commit,
        "config_hash": identity,
        "runs": [str(first), str(second)],
        "case_count": settings.case_count,
        "context_length_tokens": settings.context_length_tokens,
        "kept_tokens_per_kv_head": settings.kept_tokens_per_kv_head,
        "grouped_query_layout": {
            "query_heads": settings.num_attention_heads,
            "kv_heads": settings.num_key_value_heads,
        },
        "nontiming_artifact_sha256": nontiming,
        "cache_accounting": accounting_first,
        "metrics": metrics,
        "engine_firewall": "pass",
        "aggregation_identity": "pass",
        "sabotage_checks": sabotage,
        "publication": "none",
        "done_marker": "absent",
        "wall_seconds": round(time.perf_counter() - started, 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the needle-engine gate at its test-only scale."""
    del argv
    evidence = run_needle_engine_gate()
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

