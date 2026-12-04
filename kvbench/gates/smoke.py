"""The CPU smoke check: every method on every benchmark, one command.

Every method in the registered roster runs against every benchmark on a tiny locally
initialized model: the reading-time baselines come UNMODIFIED from the official
pinned kvpress registry, H2O runs engine-side through kvbench/presses/h2o.py, and a
keep-everything dense reference runs per benchmark. Any failing cell fails the check.

Roster source: configs/methods.json. Methods the random-weight fixture model cannot run
(smoke_methods in this module lists them, among them DuoAttention, whose press asserts a
supported checkpoint identifier and downloads per-model attention patterns, and Ada-KV,
whose adaptive masking's search fails on random-weight query distributions) are printed
in the evidence record with the condition for running them; nothing is silently dropped.

Built like the needle-engine and RULER/LongBench gates: a disposable fixture repository,
unmodified production validation, test-only labels everywhere, no downloads, no DONE
markers, nothing published, no scientific number.

Run from the repository root:

    PYTHONDONTWRITEBYTECODE=1 python -B -m kvbench.gates.smoke
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

from kvbench.engine.backend import NeedleBackend
from kvbench.gates.harness import GateFailure, expect_failure
from kvbench.gates.needle_engine import (
    DevGateSettings,
    _assert_external,
    _DevExactTokenScorer,
    _DevIntegerDecoder,
    _DevTimingRule,
    _dev_model_factory,
    _dev_workload_factory,
    commit_fixture,
    execute_dev_run,
)
from kvbench.gates.ruler_longbench import (
    _DEFAULT_CHECKOUT,
    build_dev_dataset_loader,
    build_dev_pipeline_factory,
    execute_ruler_longbench_run,
    recompute_metrics,
    _experiment_document as _ruler_longbench_experiment_document,
)
from kvbench.engine.metering import PerfCounterClock, TorchPeakMemoryMeter
from kvbench.presses.h2o import H2OEngineError, H2OEngineRule
from kvbench.runner.config import materialize_run_config
from kvbench.runner.harness import (
    HarnessSourceError,
    official_press,
    verify_harness_source,
)
from kvbench.runner.harness_backend import HarnessRunBackend

_METHODS_MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "methods.json"
_NEEDLE_ARTIFACTS = (
    "config.json", "cases.jsonl", "predictions.jsonl", "cache_metrics.jsonl",
    "metrics.json", "timing.jsonl", "log.txt",
)
_HARNESS_ARTIFACTS = ("config.json", "predictions.csv", "metrics.json", "log.txt")
_RUN_LABEL = "test-only-smoke-v1"
_SMOKE_SETTINGS = DevGateSettings(depths=(0.5,), samples_per_cell=1)
_SMOKE_KEPT = 64
# Construction-time compression ratio for the official registry presses in the smoke; a
# development value, never a scientific one (the production paths bind their ratio
# per context from the committed translation rule).
_SMOKE_RATIO = 0.5


def load_roster() -> dict[str, dict]:
    manifest = json.loads(_METHODS_MANIFEST.read_text(encoding="utf-8"))
    return manifest["methods"]


# Methods the tiny random fixture model cannot run, with the condition for running them on a
# real checkpoint instead. A methods.json entry can also declare its own fixture_smoke_skip.
_FIXTURE_SKIPS: dict[str, tuple[str, str]] = {
    "CompressKV": (
        "the port needs a checkpoint with upstream calibration and upstream's code",
        "checked against upstream by analysis/compresskv_eval/fidelity_gate.py; run it on the "
        "two calibrated models",
    ),
    "DuoAttention": (
        "the press needs released attention patterns for a supported checkpoint id",
        "on a supported real checkpoint",
    ),
    "ExpectedAttention": (
        "the registry form is AdaKV-wrapped, and its expected-query statistics fail on "
        "random-weight fixture models",
        "on real checkpoints",
    ),
    "KVzip": (
        "the press loads the model's tokenizer for its reconstruction prompts, which no "
        "fixture model has",
        "on real checkpoints",
    ),
    "ContourKV": (
        "the press inherits KVzip's reconstruction score and needs the model's tokenizer",
        "on real checkpoints",
    ),
    "ContourKVEnforced": (
        "the press inherits KVzip's reconstruction score and needs the model's tokenizer",
        "on real checkpoints",
    ),
    "FastKVzip": (
        "the press downloads per-model gates at attachment",
        "on real checkpoints with released gates",
    ),
    "KVzap": (
        "the press downloads a per-model trained scorer at attachment",
        "on real checkpoints with a released scorer",
    ),
    "Ada-KV": (
        "the adaptive masking's search fails on random-weight query distributions",
        "on RULER and LongBench with real checkpoints",
    ),
}


def smoke_methods() -> tuple[list[tuple[str, str]], list[dict]]:
    """(runnable reading-time methods as (name, registry_id)), (disclosed skips)."""
    runnable: list[tuple[str, str]] = []
    skipped: list[dict] = []
    for name, entry in sorted(load_roster().items()):
        if entry["attachment"] == "generation_time":
            continue  # engine-side; handled explicitly below
        declared = entry.get("fixture_smoke_skip")
        if isinstance(declared, dict):
            skipped.append(
                {
                    "method": name,
                    "reason": str(declared.get("reason", "declared in methods.json")),
                    "must_reinclude": str(
                        declared.get("must_reinclude", "in a smoke on a real checkpoint")
                    ),
                }
            )
            continue
        if name in _FIXTURE_SKIPS:
            reason, must_reinclude = _FIXTURE_SKIPS[name]
            skipped.append({"method": name, "reason": reason, "must_reinclude": must_reinclude})
            continue
        runnable.append((name, entry["registry_id"]))
    return runnable, skipped


# --------------------------------------------------------------------------- #
# Fixture repository covering every (benchmark, method) cell
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SmokeFixture:
    root: Path
    experiments: dict  # (benchmark, method_key) -> repo-relative path
    commit: str | None  # None when git is not installed (a plain fixture directory)


def _needle_experiment(registry_id: str, attachment: str,
                       registration_sha256: str) -> dict:
    document = {
        "schema_version": 1,
        "benchmark": {
            "name": "needle",
            "dataset_manifest_key": "needle_corpus",
            "context_length_tokens": _SMOKE_SETTINGS.context_length_tokens,
            "depths": list(_SMOKE_SETTINGS.depths),
            "samples_per_cell": _SMOKE_SETTINGS.samples_per_cell,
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
            "registry_id": registry_id,
            "attachment": attachment,
            "parameter_schema_id": "test-only-empty-v1",
            "parameters": {},
        },
        "budget": (
            {"mode": "keep_all"}
            if attachment == "none"
            else {
                "mode": "absolute",
                "unit": "kept_tokens_per_kv_head",
                "kept_tokens_per_kv_head": _SMOKE_KEPT,
                "translation_rule_id": "test-only-fixed-ratio-v1",
            }
        ),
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
            "max_new_tokens": _SMOKE_SETTINGS.max_new_tokens,
            "temperature": 1.0,
            "top_p": 1.0,
            "num_beams": 1,
        },
        "seeds": {
            "dataset_sampling": 20260741,
            "document_generation": 20260742,
            "model_generation": 20260743,
            "method": 20260744,
        },
        "registrations": [
            {
                "id": "test-only-dev-gate-v1",
                "path": "kvbench/configs/registrations/test-only-dev-gate.json",
                "sha256": registration_sha256,
            }
        ],
    }
    return document


def build_smoke_fixture(parent: Path, methods: list[tuple[str, str]]) -> SmokeFixture:
    root = _assert_external(parent, "fixture repository parent") / "fixture-repo-smoke"
    registration_dir = root / "kvbench" / "configs" / "registrations"
    registration_dir.mkdir(parents=True)
    registration = registration_dir / "test-only-dev-gate.json"
    registration.write_text('{"test_only_development_gate": true}\n', encoding="utf-8")
    sha = hashlib.sha256(registration.read_bytes()).hexdigest()
    experiments: dict = {}

    def _write(benchmark_folder: str, key: tuple, document: dict, stem: str) -> None:
        relative = f"kvbench/configs/{benchmark_folder}/{stem}.json"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        experiments[key] = relative

    for benchmark in ("ruler", "longbench"):
        base = _ruler_longbench_experiment_document(benchmark, sha)
        for name, registry_id in methods:
            document = json.loads(json.dumps(base))
            document["method"]["registry_id"] = registry_id
            document["budget"]["kept_tokens_per_kv_head"] = _SMOKE_KEPT
            _write(benchmark, (benchmark, registry_id), document,
                   f"test-only-smoke-{registry_id}")
        dense = json.loads(json.dumps(base))
        dense["method"] = {
            "registry_id": "no_compression",
            "attachment": "none",
            "parameter_schema_id": "test-only-empty-v1",
            "parameters": {},
        }
        dense["budget"] = {"mode": "keep_all"}
        _write(benchmark, (benchmark, "dense"), dense, "test-only-smoke-dense")

    for name, registry_id in methods:
        _write("needle", ("needle", registry_id),
               _needle_experiment(registry_id, "reading_time", sha),
               f"test-only-smoke-{registry_id}")
    _write("needle", ("needle", "h2o_engine"),
           _needle_experiment("h2o_engine", "generation_time", sha),
           "test-only-smoke-h2o-engine")
    _write("needle", ("needle", "dense"),
           _needle_experiment("no_compression", "none", sha),
           "test-only-smoke-dense")

    return SmokeFixture(
        root=root, experiments=experiments, commit=commit_fixture(root, "smoke fixture")
    )


def _materialize(fixture: SmokeFixture, key: tuple, *, keep_all: bool) -> dict:
    return materialize_run_config(
        repo_root=fixture.root,
        experiment_path=fixture.experiments[key],
        translated_budget=(
            {"mode": "keep_all", "parameters": {}}
            if keep_all
            else {
                "mode": "absolute",
                "adapter_id": "test-only-fixed-ratio-v1",
                "kept_tokens_per_kv_head": _SMOKE_KEPT,
                "parameters": {},
            }
        ),
        backend={"identifier": "test-only-smoke-backend", "parameters": {}},
        results_store_uri="file:///kvbench-smoke-gate/never-published",
        expected_artifacts=list(
            _NEEDLE_ARTIFACTS if key[0] == "needle" else _HARNESS_ARTIFACTS
        ),
    )


# --------------------------------------------------------------------------- #
# Needle-side backends for the smoke
# --------------------------------------------------------------------------- #


def _smoke_press(source: Any, registry_id: str) -> Any:
    """Construct one reading-time press for the smoke, method-blindly off methods.json.

    An official pinned-registry method takes the registry unchanged. A committed kvbench
    press (implementation ``kvbench_press``) is absent from that registry, so it is built
    from the SAME declared registry_id -> constructor map the production factory uses
    (runner/factories.kvbench_press_builder), with the entry's opaque press_config riding
    through and the smoke's own per-head budget seeding the allocator. No method algorithm
    is named here.
    """
    entry = next(
        (e for e in load_roster().values() if e.get("registry_id") == registry_id), None
    )
    if entry is not None and entry.get("implementation") == "kvbench_press":
        from kvbench.runner.factories import kvbench_press_builder

        builder = kvbench_press_builder(registry_id)
        if builder is None:
            raise GateFailure(
                f"reading-time kvbench press {registry_id!r} has no committed builder"
            )
        return builder(_SMOKE_KEPT, **dict(entry.get("press_config", {})))
    return official_press(source, registry_id, _SMOKE_RATIO)


def _needle_backend(
    press_factory: Callable[[Mapping[str, Any]], Any] | None,
    rule_factory: Callable[[Mapping[str, Any], Any], Any] | None,
) -> NeedleBackend:
    attachment_factory = None
    if press_factory is not None:
        def attachment_factory(config: Mapping[str, Any]):
            press = press_factory(config)
            attachment = lambda model: press(model)  # noqa: E731
            # Carry the press's declared per-layer-mask need to the engine, exactly
            # as the production dispatch does (launchers/needle_methods).
            attachment.requires_perlayer_masks = bool(
                getattr(press, "requires_perlayer_masks", False)
            )
            return attachment

    # Attention-reading rules need eager probabilities; press-compressed and dense
    # decoding use sdpa, whose maskless causal path matches the kvpress convention.
    attn_implementation = "eager" if rule_factory is not None else "sdpa"
    return NeedleBackend(
        workload_factory=_dev_workload_factory(_SMOKE_SETTINGS),
        model_factory=_dev_model_factory(_SMOKE_SETTINGS, attn_implementation),
        eviction_rule_factory=rule_factory,
        score_rule=_DevExactTokenScorer(),
        decoder=_DevIntegerDecoder(),
        timing_rule=_DevTimingRule(),
        clock_factory=PerfCounterClock,
        peak_memory_meter_factory=TorchPeakMemoryMeter,
        required_device_type="cpu",
        run_label=_RUN_LABEL,
        prefill_attachment_factory=attachment_factory,
    )


def _needle_metrics_check(result_dir: Path) -> None:
    """Recompute the needle metrics from the predictions artifact (every smoke run
    carries a recomputation check, RULER, LongBench and needle alike)."""
    metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (result_dir / "predictions.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    hits = sum(1 for row in rows if row["hit"])
    if metrics["document_count"] != len(rows):
        raise GateFailure("needle metrics document count disagrees with predictions")
    if metrics["hit_count"] != hits or metrics["miss_count"] != len(rows) - hits:
        raise GateFailure("needle metrics are not recomputable from predictions")
    for field in ("config_hash", "harness_version", "source_commit", "run_label"):
        if field not in metrics:
            raise GateFailure(f"needle metrics lack provenance field {field}")


def _needle_cache_check(result_dir: Path, *, compressed: bool,
                        prompt_tokens: int) -> dict:
    rows = [
        json.loads(line)
        for line in (result_dir / "cache_metrics.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    if not rows:
        raise GateFailure("needle run produced no cache accounting rows")
    summary = {}
    for row in rows:
        record = row.get("final") or row.get("after")
        tokens = {layer["tokens"] for layer in record["layers"]}
        for layer in record["layers"]:
            if layer["backing_storage_bytes"] != layer["logical_bytes"]:
                raise GateFailure("cache storage is not compact after the run")
        if compressed and max(tokens) >= prompt_tokens:
            raise GateFailure("compressed arm did not shrink the cache")
        if not compressed and max(tokens) < prompt_tokens:
            raise GateFailure("dense reference unexpectedly shrank the cache")
        summary = {"tokens": sorted(tokens)}
    return summary


# --------------------------------------------------------------------------- #
# Gate orchestration
# --------------------------------------------------------------------------- #


def run_smoke_gate(
    *,
    workspace: Path | None = None,
    checkout: Path | None = None,
    method_filter: list[str] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    if workspace is None:
        workspace = Path(tempfile.mkdtemp(prefix="kvbench-smoke-"))
    workspace = _assert_external(workspace, "gate workspace")
    checkout = checkout or Path(
        os.environ.get("KVBENCH_KVPRESS_SOURCE", str(_DEFAULT_CHECKOUT))
    )
    source = verify_harness_source(checkout)
    methods, skipped = smoke_methods()
    if method_filter is not None:
        methods = [(n, r) for n, r in methods if r in method_filter]
        if not methods:
            raise GateFailure("method filter removed every method")

    fixture = build_smoke_fixture(workspace, methods)
    cells: list[dict] = []

    # ---- RULER and LongBench x every reading-time method + dense
    for benchmark in ("ruler", "longbench"):
        for method_key, registry_id in (
            [(r, r) for _n, r in methods] + [("dense", None)]
        ):
            config = _materialize(
                fixture, (benchmark, method_key), keep_all=registry_id is None
            )
            if registry_id is None:
                press_factory = lambda config_in: None  # noqa: E731
            else:
                press_factory = (
                    lambda config_in, rid=registry_id: _smoke_press(source, rid)
                )
            backend = HarnessRunBackend(
                pipeline_factory=build_dev_pipeline_factory(),
                dataset_loader=build_dev_dataset_loader(benchmark),
                press_factory=press_factory,
                harness_source=source,
                run_label=_RUN_LABEL,
            )
            run_dir = execute_ruler_longbench_run(
                config,
                fixture_root=fixture.root,
                workspace=workspace,
                run_name=f"{benchmark}-{method_key}",
                backend=backend,
            )
            recompute_metrics(run_dir, source)
            cells.append(
                {"benchmark": benchmark, "method": method_key, "status": "ok"}
            )

    # ---- needle benchmark x reading-time methods + engine-side H2O + dense
    prompt_tokens = _SMOKE_SETTINGS.prompt_token_count
    for method_key, registry_id in (
        [(r, r) for _n, r in methods]
        + [("h2o_engine", "h2o_engine"), ("dense", None)]
    ):
        config = _materialize(
            fixture, ("needle", method_key), keep_all=registry_id is None
        )
        if registry_id is None:
            backend = _needle_backend(None, None)
        elif registry_id == "h2o_engine":
            backend = _needle_backend(
                None,
                lambda config_in, case: H2OEngineRule(
                    kept_tokens=config_in["translated_budget"]["kept_tokens_per_kv_head"]
                ),
            )
        else:
            backend = _needle_backend(
                lambda config_in, rid=registry_id: _smoke_press(source, rid),
                None,
            )
        run_dir = execute_dev_run(
            config,
            fixture_root=fixture.root,
            workspace=workspace,
            run_name=f"needle-{method_key}",
            backend=backend,
        )
        cache = _needle_cache_check(
            run_dir, compressed=registry_id is not None, prompt_tokens=prompt_tokens
        )
        _needle_metrics_check(run_dir)
        cells.append(
            {"benchmark": "needle", "method": method_key, "status": "ok", **cache}
        )

    # ---- sabotage: the smoke must be able to fail
    sabotage: list[dict] = []

    def check(name: str, action: Callable[[], None],
              expected: type[BaseException], contains: str | None = None) -> None:
        expect_failure(name, action, expected, contains=contains)
        sabotage.append({"name": name, "caught": expected.__name__})

    def unknown_registry_id() -> None:
        official_press(source, "not-a-real-press", 0.5)

    check("unknown_press_registry_id_refused", unknown_registry_id,
          HarnessSourceError, "registry")

    def broken_press() -> None:
        class ExplodingPress:
            compression_ratio = 0.5

            def __call__(self, model):
                raise RuntimeError("planted press failure")

        config = _materialize(fixture, ("needle", methods[0][1]), keep_all=False)
        backend = _needle_backend(lambda config_in: ExplodingPress(), None)
        execute_dev_run(
            config,
            fixture_root=fixture.root,
            workspace=workspace,
            run_name="sabotage-exploding-press",
            backend=backend,
        )

    check("planted_press_failure_surfaces", broken_press, RuntimeError, "planted")

    def h2o_bad_budget() -> None:
        H2OEngineRule(kept_tokens=1)

    check("h2o_rejects_degenerate_budget", h2o_bad_budget, H2OEngineError)

    evidence = {
        "gate": "cpu-smoke",
        "workspace": str(workspace),
        "kvpress_source_commit": source.commit,
        "fixture_commit": fixture.commit,
        "methods_run": [registry_id for _name, registry_id in methods],
        "methods_skipped": skipped,
        "cells": cells,
        "cell_count": len(cells),
        "sabotage_checks": sabotage,
        "publication": "none",
        "done_marker": "absent",
        "wall_seconds": round(time.perf_counter() - started, 2),
    }
    return evidence


def main(argv=None) -> int:
    del argv
    evidence = run_smoke_gate()
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
