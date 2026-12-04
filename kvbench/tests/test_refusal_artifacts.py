"""Structured refusal artifacts for declared-unsupported method x model combos.

configs/methods.json declares, as data, the combinations upstream cannot support (FastKVzip x
meta-llama/Llama-3.1-8B-Instruct; DuoAttention x the two Qwen models). The needle launch
path pre-checks the declaration BEFORE any model/tokenizer load and, on a match, publishes a
structured refusal artifact set (config.json + refusal.json + log.txt) through the same
execute_backend contract as a real run -- so the cell is DONE and the table renders an
artifact-backed n/a row. These tests cover the declaration schema/validators, the matching, the
RefusalBackend, an end-to-end declared publish (no model load), and that undeclared combos are
untouched.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import kvbench.runner.backend as backend_module
from kvbench.launchers import core
from kvbench.launchers.core import LauncherError, launch
from kvbench.launchers.refusal import (
    REFUSAL_RESULT_ARTIFACTS,
    RefusalBackend,
    RefusalDeclarationError,
    refusal_declaration,
    validate_known_unsupported,
)
from kvbench.runner.backend import RunRequest, execute_backend
from kvbench.tests.factories import resolved_run_config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_METHODS = json.loads((_REPO_ROOT / "kvbench/configs/methods.json").read_text(encoding="utf-8"))["methods"]

_LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
_QWEN25 = "Qwen/Qwen2.5-7B-Instruct"
_QWEN3 = "Qwen/Qwen3-8B"


def _experiment(registry_id: str, repository_id: str) -> dict:
    return {"method": {"registry_id": registry_id}, "model": {"repository_id": repository_id}}


# --------------------------------------------------------------------------- #
# Declaration schema + the committed declarations
# --------------------------------------------------------------------------- #


def test_committed_known_unsupported_declarations_are_valid() -> None:
    validate_known_unsupported(_METHODS)


def test_fastkvzip_and_duo_declare_exactly_the_refused_combos() -> None:
    fast = {d["model_repository_id"] for d in _METHODS["FastKVzip"]["known_unsupported"]}
    duo = {d["model_repository_id"] for d in _METHODS["DuoAttention"]["known_unsupported"]}
    # The upstream gate set covers neither checkpoint.
    assert fast == {_LLAMA, _QWEN25}
    assert duo == {_QWEN25, _QWEN3}
    # the evidence cites the upstream cause, not a bench decision.
    assert "not released" in _METHODS["FastKVzip"]["known_unsupported"][0]["evidence"]
    assert all("PATTERNS_DICT" in d["evidence"] for d in _METHODS["DuoAttention"]["known_unsupported"])


@pytest.mark.parametrize(
    "declarations",
    [
        [{"model_repository_id": "m", "reason": "r"}],  # missing evidence
        [{"model_repository_id": "m", "reason": "r", "evidence": "e", "extra": "x"}],  # extra field
        [{"model_repository_id": "m", "reason": "", "evidence": "e"}],  # empty value
        [{"model_repository_id": " m ", "reason": "r", "evidence": "e"}],  # untrimmed value
        [{"model_repository_id": "m", "reason": "r", "evidence": "e"},
         {"model_repository_id": "m", "reason": "r2", "evidence": "e2"}],  # duplicate model
        [],  # empty list
        "not-a-list",  # wrong type
    ],
)
def test_sabotage_malformed_declaration_is_rejected(declarations) -> None:
    with pytest.raises(RefusalDeclarationError):
        validate_known_unsupported({"Method": {"registry_id": "x", "known_unsupported": declarations}})


# --------------------------------------------------------------------------- #
# Matching: only the declared combos refuse; everything else runs
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("registry_id", "repository_id", "refused"),
    [
        ("fastkvzip", _LLAMA, True),
        ("fastkvzip", _QWEN25, True),          # gates not released
        ("fastkvzip", _QWEN3, False),          # FastKVzip on Qwen3 has released gates
        ("duo_attention", _QWEN25, True),
        ("duo_attention", _QWEN3, True),
        ("duo_attention", _LLAMA, False),      # DuoAttention IS supported on the Llama arm
        ("snapkv", _QWEN3, False),             # a method with no declarations at all
    ],
)
def test_refusal_declaration_matches_only_declared_combos(registry_id, repository_id, refused) -> None:
    declaration = refusal_declaration(_experiment(registry_id, repository_id))
    assert (declaration is not None) is refused
    if declaration is not None:
        assert declaration["model_repository_id"] == repository_id
        assert declaration["reason"] and declaration["evidence"]


def test_malformed_experiment_resolves_to_no_refusal() -> None:
    assert refusal_declaration({}) is None
    assert refusal_declaration({"method": {}, "model": {}}) is None


# --------------------------------------------------------------------------- #
# RefusalBackend: writes exactly refusal.json + log.txt (not config.json/DONE)
# --------------------------------------------------------------------------- #


def _refusal_config() -> dict:
    config = resolved_run_config()
    config["experiment"]["method"]["registry_id"] = "fastkvzip"
    config["experiment"]["model"]["repository_id"] = _LLAMA
    config["expected_artifacts"] = list(REFUSAL_RESULT_ARTIFACTS)
    return config


def test_refusal_backend_writes_only_the_refusal_artifacts(tmp_path: Path) -> None:
    declaration = refusal_declaration(_experiment("fastkvzip", _LLAMA))
    backend = RefusalBackend(
        declaration=declaration, method_registry_id="fastkvzip", run_label="test-only-refusal"
    )
    result_dir = tmp_path / "run"
    result_dir.mkdir()
    request = RunRequest(config=_refusal_config(), result_dir=result_dir, staging_root=tmp_path)
    result = backend.run(request)
    assert result.metadata["status"] == "refused"
    assert (result_dir / "refusal.json").is_file()
    assert (result_dir / "log.txt").is_file()
    assert not (result_dir / "config.json").exists()  # the contract writes config.json, not the backend
    assert not (result_dir / "DONE").exists()
    payload = json.loads((result_dir / "refusal.json").read_text(encoding="utf-8"))
    assert payload["status"] == "refused"
    assert payload["method_registry_id"] == "fastkvzip"
    assert payload["model_repository_id"] == _LLAMA
    assert payload["reason"] == declaration["reason"]
    assert payload["evidence"] == declaration["evidence"]
    assert payload["started_utc"] and payload["completed_utc"]  # timestamps present


def test_refusal_backend_refuses_a_foreign_run_label() -> None:
    with pytest.raises(RefusalDeclarationError, match="run label"):
        RefusalBackend(
            declaration=refusal_declaration(_experiment("fastkvzip", _LLAMA)),
            method_registry_id="fastkvzip",
            run_label="production-launch",
        )


# --------------------------------------------------------------------------- #
# End-to-end: a declared combo publishes the refusal set through the contract,
# BEFORE any binding/tokenizer/model load; an undeclared combo is untouched.
# --------------------------------------------------------------------------- #


def _needle_declared_config() -> dict:
    config = resolved_run_config()
    config["experiment"]["benchmark"] = {
        "name": "needle", "dataset_manifest_key": "needle_corpus",
        "context_length_tokens": 4096, "depths": [0.5], "samples_per_cell": 1,
        "corpus_split": "train",
    }
    config["experiment"]["method"]["registry_id"] = "fastkvzip"
    config["experiment"]["method"]["attachment"] = "reading_time"
    config["experiment"]["model"]["repository_id"] = _LLAMA
    config["expected_artifacts"] = list(REFUSAL_RESULT_ARTIFACTS)
    return config


def test_declared_combo_publishes_refusal_set_end_to_end(tmp_path, monkeypatch) -> None:
    # No model/tokenizer load: if the refusal path ever reached the needle assembly this raises.
    def _forbidden(*args, **kwargs):
        raise AssertionError("a refused combo must not build the needle backend / load a model")

    monkeypatch.setattr(core, "assemble_needle_backend", _forbidden)
    # validate_run_config is exercised in its own tests; here we drive the launcher + contract.
    monkeypatch.setattr(backend_module, "validate_run_config", lambda *args, **kwargs: None)

    config = _needle_declared_config()
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps(config), encoding="utf-8")
    staging = tmp_path / "staging"

    evidence = launch(run_path, staging)
    assert evidence["status"] == "executed"
    assert evidence["metadata"]["status"] == "refused"
    result_dir = Path(evidence["result_dir"])
    assert {p.name for p in result_dir.iterdir()} == set(REFUSAL_RESULT_ARTIFACTS)
    payload = json.loads((result_dir / "refusal.json").read_text(encoding="utf-8"))
    assert payload["method_registry_id"] == "fastkvzip"
    assert payload["model_repository_id"] == _LLAMA
    assert "not released" in payload["evidence"]


def test_build_backend_refuses_declared_and_falls_through_for_undeclared() -> None:
    # Declared -> a RefusalBackend, decided before the benchmark dispatch (no binding/model).
    declared = _needle_declared_config()
    assert isinstance(core._build_backend(declared), RefusalBackend)

    # Undeclared -> NOT refused: it reaches the normal needle dispatch, which refuses the
    # test-only rule pair as an UNREGISTERED binding (proving the refusal pre-check let it pass).
    undeclared = _needle_declared_config()
    undeclared["experiment"]["method"]["registry_id"] = "snapkv"
    undeclared["experiment"]["model"]["repository_id"] = _QWEN3  # snapkv x Qwen is supported
    with pytest.raises(LauncherError, match="not yet registered"):
        core._build_backend(undeclared)


def test_supported_combos_are_never_refused() -> None:
    # DuoAttention on its supported Llama arm, and any method with no declarations, run normally
    # -> materialize keeps the benchmark's own artifact set and the launcher never refuses them.
    assert refusal_declaration(_experiment("duo_attention", _LLAMA)) is None
    assert refusal_declaration(_experiment("snapkv", _LLAMA)) is None


# --------------------------------------------------------------------------- #
# Materialize: a declared combo selects the refusal artifact set; the per-benchmark
# set is byte-unchanged for everything else (covered by test_launchers, restated here).
# --------------------------------------------------------------------------- #


def test_materialize_selects_the_refusal_set_for_a_declared_combo(tmp_path, monkeypatch) -> None:
    from kvbench.launchers import materialize
    from kvbench.gates.needle_engine import DevGateSettings, build_dev_fixture_repository

    settings = DevGateSettings(depths=(0.5,), samples_per_cell=1, max_new_tokens=3)
    fixture = build_dev_fixture_repository(tmp_path, settings, name="materialize-refusal")
    # Rewrite the fixture experiment into a declared-unsupported combo (FastKVzip x Llama), so
    # materialize reads an experiment that names a refused cell. The declarations come from the
    # launcher's own methods.json, not the fixture.
    exp_path = fixture.root / fixture.experiment_relative
    experiment = json.loads(exp_path.read_text(encoding="utf-8"))
    experiment["method"] = {**experiment["method"], "registry_id": "fastkvzip", "attachment": "reading_time"}
    experiment["model"] = {**experiment["model"], "repository_id": _LLAMA}
    exp_path.write_text(json.dumps(experiment, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    monkeypatch.setattr(materialize, "_REPO_ROOT", fixture.root)
    out = tmp_path / "runcfg.json"
    code = materialize.main(
        [
            "--experiment", fixture.experiment_relative,
            "--backend-identifier", "test-only-refusal",
            "--results-store-uri", "file:///kvbench-refusal-test/never-published",
            "--out", str(out),
        ]
    )
    assert code == 0
    config = json.loads(out.read_text(encoding="utf-8"))
    # The declared combo is materialized to the refusal set, NOT the needle jsonl set.
    assert config["expected_artifacts"] == list(REFUSAL_RESULT_ARTIFACTS)
    assert config["expected_artifacts"] != list(
        materialize._RESULT_ARTIFACTS_BY_BENCHMARK["needle"]
    )
