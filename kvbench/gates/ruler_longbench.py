"""RULER and LongBench gate: the kvpress-pipeline benchmark runners, end to end on CPU.

A tiny model runs one RULER length and one LongBench task set with a REAL press attached,
through the production backend contract, twice each in fresh external temporary
directories. The gate byte-compares every artifact, independently recomputes every metric
from the predictions with the OFFICIAL scorer from the verified pinned checkout, regenerates
the tables, and proves each new check can fail.

The fixture repository is built the same way as the needle-engine gate's (a disposable
directory outside the project, committed when git is installed). Every scientific choice
made by the fixture is a labeled test-only value; the model and tokenizer are built locally
from fixed seeds; nothing is downloaded; no DONE marker is written; nothing is published; no
number produced here is a scientific result.

Run from the repository root (requires the detached pinned kvpress checkout,
default ../kvpress-src, override with KVBENCH_KVPRESS_SOURCE):

    PYTHONDONTWRITEBYTECODE=1 python -B -m kvbench.gates.ruler_longbench
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd
import torch

from kvbench.gates.harness import GateFailure, expect_failure
from kvbench.gates.needle_engine import (
    _assert_external,
    _git,
    commit_fixture,
    compare_nontiming_artifacts,
)
from kvbench.runner.backend import RunRequest, execute_backend
from kvbench.runner.config import ConfigError, materialize_run_config
from kvbench.runner.harness import (
    HarnessSource,
    HarnessSourceError,
    official_scorer,
    verify_harness_source,
)
from kvbench.runner.harness_backend import (
    HarnessBackendError,
    HarnessRunBackend,
    sample_per_task,
)
from kvbench.runner.identity import config_hash
from kvbench.tables.build import TableBuildError, collect_rows, write_tables

_RESULT_ARTIFACTS = ("config.json", "predictions.csv", "metrics.json", "log.txt")
_RUN_LABEL = "test-only-ruler-longbench-gate-v1"
_DEFAULT_CHECKOUT = Path(__file__).resolve().parents[3] / "kvpress-src"


# --------------------------------------------------------------------------- #
# Development fixtures: vocabulary, tokenizer, model, datasets
# --------------------------------------------------------------------------- #

RULER_TASKS = (
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery",
    "vt", "cwe", "fwe", "qa_1", "qa_2",
)

_FILLER_WORDS = (
    "grass river stone cloud maple otter amber wind harbor candle meadow quiet "
    "lantern valley crow ember forest pebble drift anchor spruce willow barley "
    "tower salt crate winter market ridge torch square"
).split()


def _ruler_rows() -> list[dict]:
    """One tiny row per RULER task (all 13 tasks are configured)."""
    rows = []
    for index, task in enumerate(RULER_TASKS):
        code = str(7000 + 13 * index)
        filler = " ".join(
            _FILLER_WORDS[(index + offset) % len(_FILLER_WORDS)] for offset in range(48)
        )
        rows.append(
            {
                "task": task,
                "context": f"{filler} the special code is {code} remember it {filler} ",
                "question": "What is the special code mentioned in the context ?",
                "answer": [code],
            }
        )
    return rows


_RULER_ROWS = _ruler_rows()

_LONGBENCH_PAD = (
    "grass river stone cloud maple otter amber wind harbor candle meadow quiet "
    "lantern valley crow ember forest pebble drift anchor spruce willow barley "
    "tower salt crate winter market ridge torch square grass river stone cloud "
    "maple otter amber wind harbor candle meadow quiet lantern valley crow ember "
    "forest pebble drift anchor spruce willow barley tower salt crate winter "
    "market ridge torch square "
)

_LONGBENCH_ROWS = [
    {
        "task": "narrativeqa",
        "context": _LONGBENCH_PAD
        + "the shepherd counted his flock beneath the cold ridge and found "
          "one lamb missing so he lit a torch and searched the ravine ",
        "question": "What did the shepherd light ?",
        "answers": ["a torch"],
    },
    {
        "task": "narrativeqa",
        "context": _LONGBENCH_PAD
        + "the baker rose before dawn to fire the oven and the smell of "
          "warm bread drifted across the sleeping square ",
        "question": "When did the baker rise ?",
        "answers": ["before dawn"],
    },
]


def _fixture_vocabulary() -> list[str]:
    words: set[str] = set()
    for row in _RULER_ROWS:
        words.update(row["context"].split())
        words.update(row["question"].split())
        for answer in row["answer"]:
            words.update(answer.split())
    for row in _LONGBENCH_ROWS:
        words.update(row["context"].split())
        words.update(row["question"].split())
        for answer in row["answers"]:
            words.update(answer.split())
    return sorted(words)


def build_dev_tokenizer():
    """Word-level tokenizer built locally over the fixture vocabulary (no download)."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    specials = ["<unk>", "<bos>", "<eos>", "<pad>"]
    vocabulary = {token: index for index, token in enumerate(specials)}
    for word in _fixture_vocabulary():
        vocabulary.setdefault(word, len(vocabulary))
    tokenizer = Tokenizer(WordLevel(vocab=vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        clean_up_tokenization_spaces=False,
    )


def build_dev_pipeline_factory(seed: int = 20260725) -> Callable[[Mapping[str, Any]], Any]:
    """Factory building a CPU kv-press text-generation pipeline on a tiny model."""

    def factory(config: Mapping[str, Any]) -> Any:
        del config
        import kvpress  # noqa: F401  (registers the kv-press-text-generation task)
        from transformers import LlamaConfig, LlamaForCausalLM, pipeline

        tokenizer = build_dev_tokenizer()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model_config = LlamaConfig(
                vocab_size=len(tokenizer),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=4096,
                attention_dropout=0.0,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            model_config._attn_implementation = "sdpa"
            model = LlamaForCausalLM(model_config).eval()
        return pipeline(
            "kv-press-text-generation", model=model, tokenizer=tokenizer, device="cpu"
        )

    return factory


def _dataset_frame(benchmark: str) -> pd.DataFrame:
    if benchmark == "ruler":
        frame = pd.DataFrame(_RULER_ROWS)
    elif benchmark == "longbench":
        frame = pd.DataFrame(_LONGBENCH_ROWS)
        frame["all_classes"] = None
        frame["length"] = frame["context"].str.split().str.len()
    else:
        raise GateFailure(f"unknown fixture benchmark {benchmark!r}")
    frame["answer_prefix"] = ""
    frame["max_new_tokens"] = 6
    return frame


def build_dev_dataset_loader(benchmark: str) -> Callable[[Mapping[str, Any]], pd.DataFrame]:
    def loader(config: Mapping[str, Any]) -> pd.DataFrame:
        del config
        return _dataset_frame(benchmark)

    return loader


def build_dev_press_factory() -> Callable[[Mapping[str, Any]], Any]:
    """A REAL kvpress press (KnormPress) with a test-only ratio adapter.

    The absolute-budget to press-interface binding is a registered rule; this
    development adapter fixes ratio 0.5 and is named in
    the run artifacts so no number can be mistaken for a registered binding.
    """

    def factory(config: Mapping[str, Any]) -> Any:
        del config
        from kvpress import KnormPress

        return KnormPress(compression_ratio=0.5)

    return factory


# --------------------------------------------------------------------------- #
# Fixture repository (built as for the needle-engine gate)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class RulerLongBenchFixture:
    root: Path
    experiments: dict  # benchmark name -> repo-relative experiment path
    commit: str | None  # None when git is not installed (a plain fixture directory)


def _experiment_document(benchmark: str, registration_sha256: str) -> dict:
    if benchmark == "ruler":
        benchmark_block: dict = {
            "name": "ruler",
            "dataset_manifest_key": "ruler",
            "context_length_tokens": 4096,
            "task_sets": list(RULER_TASKS),
            "samples_per_task": {"mode": "count", "count": 1},
        }
    else:
        benchmark_block = {
            "name": "longbench",
            "dataset_manifest_key": "longbench_v1",
            "task_set": "narrativeqa",
            "sampling": {"mode": "count", "count": 2},
        }
    return {
        "schema_version": 1,
        "benchmark": benchmark_block,
        "model": {
            "repository_id": "test-only/development-model",
            "revision": "1" * 40,
            "tokenizer_repository_id": "test-only/development-tokenizer",
            "tokenizer_revision": "2" * 40,
            "dtype": "float32",
            "trust_remote_code": False,
        },
        "method": {
            "registry_id": "knorm",
            "attachment": "reading_time",
            "parameter_schema_id": "test-only-empty-v1",
            "parameters": {},
        },
        "budget": {
            "mode": "absolute",
            "unit": "kept_tokens_per_kv_head",
            "kept_tokens_per_kv_head": 8,
            "translation_rule_id": "test-only-fixed-ratio-v1",
        },
        "comparison": {
            "query_visibility": {
                "source": "official_native",
                "question_visible_to_compressor": False,
            },
            "scoring_rule_id": "official-harness-scorer-v1",
            "prompt_rule_id": "official-harness-prompt-v1",
            "answer_length_rule_id": "official-per-row-limits-v1",
            "pass_fail_registration_id": "test-only-dev-gate-v1",
            "pass_fail_registration_sha256": registration_sha256,
        },
        "generation": {
            "do_sample": False,
            "max_new_tokens": 6,
            "temperature": 1.0,
            "top_p": 1.0,
            "num_beams": 1,
        },
        "seeds": {
            "dataset_sampling": 20260731,
            "document_generation": 20260732,
            "model_generation": 20260733,
            "method": 20260734,
        },
        "registrations": [
            {
                "id": "test-only-dev-gate-v1",
                "path": "kvbench/configs/registrations/test-only-dev-gate.json",
                "sha256": registration_sha256,
            }
        ],
    }


def build_ruler_longbench_fixture(parent: Path) -> RulerLongBenchFixture:
    root = _assert_external(parent, "fixture repository parent") / "fixture-repo-ruler-longbench"
    registration_dir = root / "kvbench" / "configs" / "registrations"
    registration_dir.mkdir(parents=True)
    registration = registration_dir / "test-only-dev-gate.json"
    registration.write_text('{"test_only_development_gate": true}\n', encoding="utf-8")
    registration_sha256 = hashlib.sha256(registration.read_bytes()).hexdigest()
    experiments = {}
    for benchmark, folder in (("ruler", "ruler"), ("longbench", "longbench")):
        relative = f"kvbench/configs/{folder}/test-only-dev-gate.json"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                _experiment_document(benchmark, registration_sha256),
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        experiments[benchmark] = relative
    return RulerLongBenchFixture(
        root=root,
        experiments=experiments,
        commit=commit_fixture(root, "RULER and LongBench gate fixture"),
    )


def materialize_ruler_longbench_config(fixture: RulerLongBenchFixture, benchmark: str) -> dict:
    return materialize_run_config(
        repo_root=fixture.root,
        experiment_path=fixture.experiments[benchmark],
        translated_budget={
            "mode": "absolute",
            "adapter_id": "test-only-fixed-ratio-v1",
            "kept_tokens_per_kv_head": 8,
            "parameters": {},
        },
        backend={"identifier": "test-only-development-harness-backend", "parameters": {}},
        results_store_uri="file:///kvbench-ruler-longbench-gate/never-published",
        expected_artifacts=list(_RESULT_ARTIFACTS),
    )


def _dev_backend(benchmark: str, source: HarnessSource) -> HarnessRunBackend:
    return HarnessRunBackend(
        pipeline_factory=build_dev_pipeline_factory(),
        dataset_loader=build_dev_dataset_loader(benchmark),
        press_factory=build_dev_press_factory(),
        harness_source=source,
        run_label=_RUN_LABEL,
    )


def execute_ruler_longbench_run(
    config: Mapping[str, Any],
    *,
    fixture_root: Path,
    workspace: Path,
    run_name: str,
    backend: HarnessRunBackend,
) -> Path:
    staging = workspace / run_name
    staging.mkdir(parents=True)
    result_dir = staging / "harness-dev" / config_hash(config)[:12]
    result_dir.mkdir(parents=True)
    request = RunRequest(config=config, result_dir=result_dir, staging_root=staging)
    execute_backend(backend, request, repo_root=fixture_root)
    if (result_dir / "DONE").exists():
        raise GateFailure("development gate must never produce a DONE marker")
    return result_dir


# --------------------------------------------------------------------------- #
# Independent metric recomputation (the integrity check)
# --------------------------------------------------------------------------- #


def recompute_metrics(result_dir: Path, source: HarnessSource) -> None:
    """Re-derive every reported score from predictions.csv with the official scorer."""
    metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(result_dir / "predictions.csv")
    benchmark = metrics["benchmark"]
    if len(frame) != metrics["row_count"]:
        raise GateFailure("predictions row count disagrees with metrics")
    scorer = official_scorer(source, benchmark)
    if benchmark == "longbench":
        frame["answers"] = frame["answers"].apply(_literal)
        # all_classes round-trips through CSV as a string repr for classification
        # task sets and as NaN elsewhere; both must be inverted before the official
        # scorer sees them (a string here makes classification_score
        # iterate over characters and falsely fail the recompute).
        frame["all_classes"] = frame["all_classes"].where(
            frame["all_classes"].notna(), None
        ).apply(_literal)
        recomputed = {str(frame["task"].iloc[0]): scorer(frame)}
    else:
        frame["answer"] = frame["answer"].apply(_literal)
        recomputed = scorer(frame.copy())
    if recomputed != metrics["scores"]:
        raise GateFailure(
            f"metrics are not recomputable from predictions: {recomputed} != {metrics['scores']}"
        )


def _literal(value):
    import ast as _ast

    return _ast.literal_eval(value) if isinstance(value, str) else value


# --------------------------------------------------------------------------- #
# Sabotage
# --------------------------------------------------------------------------- #


def run_sabotage(
    *,
    workspace: Path,
    source: HarnessSource,
    reference_run: Path,
    config: Mapping[str, Any],
    fixture: RulerLongBenchFixture,
) -> list[dict[str, str]]:
    evidence: list[dict[str, str]] = []

    def check(name: str, sabotage: Callable[[], None],
              expected: type[BaseException], contains: str | None = None) -> None:
        expect_failure(name, sabotage, expected, contains=contains)
        evidence.append({"name": name, "caught": expected.__name__})

    def wrong_checkout() -> None:
        stub = workspace / "sabotage-wrong-checkout"
        (stub / "evaluation").mkdir(parents=True)
        (stub / "evaluation" / "evaluate.py").write_text("# stub\n", encoding="utf-8")
        _git(stub, "init", "-q")
        _git(stub, "add", "-A")
        _git(stub, "commit", "-q", "-m", "stub")
        verify_harness_source(stub)

    check("wrong_checkout_commit_refused", wrong_checkout, HarnessSourceError, "pinned")

    # Direct sensitivity assertion (not an expect-failure sabotage): the official
    # scorer must award a perfect prediction 100 and a flipped one 0, proving the
    # scoring path is live rather than constant.
    scorer = official_scorer(source, "ruler")
    frame = pd.DataFrame(
        {
            "task": ["niah_single_1"],
            "predicted_answer": ["the code is 7141"],
            "answer": [["7141"]],
        }
    )
    perfect = scorer(frame.copy())["niah_single_1"]["string_match"]
    frame.loc[0, "predicted_answer"] = "no idea"
    flipped = scorer(frame.copy())["niah_single_1"]["string_match"]
    if perfect != 100.0 or flipped != 0.0:
        raise GateFailure("official scorer did not react to a flipped prediction")
    evidence.append({"name": "official_scorer_sensitivity", "caught": "asserted"})

    def tampered_metrics() -> None:
        tampered = workspace / "sabotage-tampered-metrics"
        shutil.copytree(reference_run, tampered)
        metrics = json.loads((tampered / "metrics.json").read_text(encoding="utf-8"))
        first_task = sorted(metrics["scores"])[0]
        value = metrics["scores"][first_task]
        if isinstance(value, dict):
            metric_name = sorted(value)[0]
            value[metric_name] = 99.99
        else:
            metrics["scores"][first_task] = 99.99
        (tampered / "metrics.json").write_text(
            json.dumps(metrics, sort_keys=True), encoding="utf-8"
        )
        recompute_metrics(tampered, source)

    check("tampered_metrics_detected", tampered_metrics, GateFailure, "recomputable")

    def tampered_table_provenance() -> None:
        tampered = workspace / "sabotage-tampered-table"
        run_copy = tampered / "run"
        shutil.copytree(reference_run, run_copy)
        metrics = json.loads((run_copy / "metrics.json").read_text(encoding="utf-8"))
        metrics["config_hash"] = "0" * 64
        (run_copy / "metrics.json").write_text(
            json.dumps(metrics, sort_keys=True), encoding="utf-8"
        )
        collect_rows(tampered)

    check(
        "tampered_table_provenance_detected",
        tampered_table_provenance,
        TableBuildError,
        "config_hash",
    )

    def missing_official_column() -> None:
        backend = HarnessRunBackend(
            pipeline_factory=build_dev_pipeline_factory(),
            dataset_loader=lambda config: _dataset_frame("ruler").drop(
                columns=["answer_prefix"]
            ),
            press_factory=build_dev_press_factory(),
            harness_source=source,
            run_label=_RUN_LABEL,
        )
        execute_ruler_longbench_run(
            config,
            fixture_root=fixture.root,
            workspace=workspace,
            run_name="sabotage-missing-column",
            backend=backend,
        )

    check(
        "missing_official_column_refused",
        missing_official_column,
        HarnessBackendError,
        "official columns",
    )

    def envelope_violation() -> None:
        def loader(config_in: Mapping[str, Any]) -> pd.DataFrame:
            frame = _dataset_frame("ruler")
            frame["max_new_tokens"] = 4096
            return frame

        backend = HarnessRunBackend(
            pipeline_factory=build_dev_pipeline_factory(),
            dataset_loader=loader,
            press_factory=build_dev_press_factory(),
            harness_source=source,
            run_label=_RUN_LABEL,
        )
        execute_ruler_longbench_run(
            config,
            fixture_root=fixture.root,
            workspace=workspace,
            run_name="sabotage-envelope",
            backend=backend,
        )

    check(
        "answer_limit_envelope_enforced",
        envelope_violation,
        HarnessBackendError,
        "envelope",
    )

    def unlabeled_backend_refused() -> None:
        HarnessRunBackend(
            pipeline_factory=build_dev_pipeline_factory(),
            dataset_loader=build_dev_dataset_loader("ruler"),
            press_factory=build_dev_press_factory(),
            harness_source=source,
            run_label="production-launch",
        )

    check(
        "unlabeled_development_backend_refused",
        unlabeled_backend_refused,
        HarnessBackendError,
        "test-only",
    )

    def bad_sample_count() -> None:
        sample_per_task(_dataset_frame("ruler"), 0)

    check("nonpositive_sample_count_refused", bad_sample_count, HarnessBackendError)

    return evidence


# --------------------------------------------------------------------------- #
# Gate orchestration
# --------------------------------------------------------------------------- #


def run_ruler_longbench_gate(
    *, workspace: Path | None = None, checkout: Path | None = None
) -> dict[str, Any]:
    started = time.perf_counter()
    if workspace is None:
        workspace = Path(tempfile.mkdtemp(prefix="kvbench-ruler-longbench-gate-"))
    workspace = _assert_external(workspace, "gate workspace")
    checkout = checkout or Path(
        os.environ.get("KVBENCH_KVPRESS_SOURCE", str(_DEFAULT_CHECKOUT))
    )
    source = verify_harness_source(checkout)

    fixture = build_ruler_longbench_fixture(workspace)
    benchmarks: dict[str, dict[str, Any]] = {}
    table_root = workspace / "table-input"
    table_root.mkdir()
    reference_run: Path | None = None
    reference_config: Mapping[str, Any] | None = None
    for benchmark in ("ruler", "longbench"):
        config = materialize_ruler_longbench_config(fixture, benchmark)
        backend = _dev_backend(benchmark, source)
        first = execute_ruler_longbench_run(
            config,
            fixture_root=fixture.root,
            workspace=workspace,
            run_name=f"{benchmark}-run-1",
            backend=backend,
        )
        second = execute_ruler_longbench_run(
            config,
            fixture_root=fixture.root,
            workspace=workspace,
            run_name=f"{benchmark}-run-2",
            backend=backend,
        )
        hashes = compare_nontiming_artifacts(first, second, require_timing=False)
        recompute_metrics(first, source)
        metrics = json.loads((first / "metrics.json").read_text(encoding="utf-8"))
        for field in ("config_hash", "harness_version", "source_commit", "run_label",
                      "kvpress_source_commit"):
            if field not in metrics:
                raise GateFailure(f"{benchmark} metrics lack provenance field {field}")
        if metrics["config_hash"] != config_hash(config):
            raise GateFailure(f"{benchmark} metrics carry the wrong run identity")
        shutil.copytree(first, table_root / benchmark / "run")
        benchmarks[benchmark] = {
            "artifact_sha256": hashes,
            "row_count": metrics["row_count"],
            "scores": metrics["scores"],
            "runs": [str(first), str(second)],
        }
        if benchmark == "ruler":
            reference_run = first
            reference_config = config

    rows = collect_rows(table_root)
    tables = write_tables(rows, workspace / "tables")
    expected_pairs = {("ruler", "niah_single_1"), ("ruler", "qa_1"),
                      ("longbench", "narrativeqa")}
    seen_pairs = {(row["benchmark"], row["task"]) for row in rows}
    if not expected_pairs <= seen_pairs:
        raise GateFailure(f"table rows missing expected pairs: {expected_pairs - seen_pairs}")
    for row in rows:
        scores = benchmarks[row["benchmark"]]["scores"]
        task_scores = scores[row["task"]]
        expected_value = (
            task_scores[row["metric"]] if isinstance(task_scores, dict) else task_scores
        )
        if float(expected_value) != row["score"]:
            raise GateFailure("regenerated table disagrees with run metrics")

    assert reference_run is not None and reference_config is not None
    sabotage = run_sabotage(
        workspace=workspace,
        source=source,
        reference_run=reference_run,
        config=reference_config,
        fixture=fixture,
    )
    return {
        "gate": "ruler-longbench-gate",
        "workspace": str(workspace),
        "kvpress_source_commit": source.commit,
        "fixture_commit": fixture.commit,
        "benchmarks": benchmarks,
        "tables": [str(path) for path in tables],
        "table_rows": len(rows),
        "sabotage_checks": sabotage,
        "publication": "none",
        "done_marker": "absent",
        "wall_seconds": round(time.perf_counter() - started, 2),
    }


def main(argv=None) -> int:
    del argv
    print(json.dumps(run_ruler_longbench_gate(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
