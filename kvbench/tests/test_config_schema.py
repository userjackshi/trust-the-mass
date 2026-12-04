from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

import kvbench.runner.config as config_module
from kvbench.runner.config import (
    ConfigError,
    compute_source_identity,
    load_committed_experiment,
    materialize_run_config,
    validate_experiment_spec,
    validate_run_config,
)
from kvbench.tests.factories import experiment_spec

REPO_ROOT = Path(__file__).resolve().parents[2]


def _staged_experiment(tmp_path: Path) -> tuple[Path, str]:
    """Write one registration and one experiment pinning it; no git repository."""
    repo = tmp_path / "repo"
    config_dir = repo / "kvbench" / "configs"
    registration_dir = config_dir / "registrations"
    registration_dir.mkdir(parents=True)
    registration = registration_dir / "test-only.json"
    registration.write_text('{"test_only":true}\n', encoding="utf-8")
    registration_sha256 = hashlib.sha256(registration.read_bytes()).hexdigest()
    relative_experiment = "kvbench/configs/longbench/test-only.json"
    experiment_path = repo / relative_experiment
    experiment_path.parent.mkdir()
    experiment_path.write_text(
        json.dumps(
            experiment_spec(registration_sha256=registration_sha256),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return repo, relative_experiment


def _materialize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, Path]:
    repo, experiment_path = _staged_experiment(tmp_path)
    source = {"commit": "a" * 40, "dirty": False, "content_sha256": "b" * 64}
    monkeypatch.setattr(config_module, "compute_source_identity", lambda unused: source)
    resolved = materialize_run_config(
        repo_root=repo,
        experiment_path=experiment_path,
        translated_budget={
            "mode": "absolute",
            "adapter_id": "test-only-direct-v1",
            "kept_tokens_per_kv_head": 17,
            "parameters": {},
        },
        backend={"identifier": "test-only-local", "parameters": {}},
        results_store_uri="durable://test-results/root",
        expected_artifacts=["config.json", "log.txt"],
    )
    return resolved, repo


@pytest.mark.parametrize("benchmark", ["longbench", "ruler", "needle"])
def test_each_benchmark_shape_is_explicit_and_valid(benchmark: str) -> None:
    validate_experiment_spec(experiment_spec(benchmark))


@pytest.mark.parametrize("benchmark", ["ruler", "needle"])
def test_extension_context_length_32768_validates(benchmark: str) -> None:
    """The 32k extension enters through the context-length enum."""
    candidate = experiment_spec(benchmark)
    candidate["benchmark"]["context_length_tokens"] = 32768
    validate_experiment_spec(candidate)


@pytest.mark.parametrize("benchmark", ["ruler", "needle"])
@pytest.mark.parametrize("length", [12288, 32769, 65536])
def test_any_positive_context_length_validates(benchmark: str, length: int) -> None:
    """Context lengths are not limited to the paper's grid."""
    candidate = experiment_spec(benchmark)
    candidate["benchmark"]["context_length_tokens"] = length
    validate_experiment_spec(candidate)


@pytest.mark.parametrize("benchmark", ["ruler", "needle"])
@pytest.mark.parametrize("length", [0, -4096, 4096.5, "4096"])
def test_sabotage_non_positive_or_non_integer_context_length_is_rejected(
    benchmark: str, length: object
) -> None:
    candidate = experiment_spec(benchmark)
    candidate["benchmark"]["context_length_tokens"] = length
    with pytest.raises(ConfigError):
        validate_experiment_spec(candidate)


def test_ruler_task_subset_and_custom_longbench_task_validate() -> None:
    ruler = experiment_spec("ruler")
    ruler["benchmark"]["task_sets"] = ["niah_single_1", "qa_1"]
    validate_experiment_spec(ruler)
    longbench = experiment_spec("longbench")
    longbench["benchmark"]["task_set"] = "lsht"
    validate_experiment_spec(longbench)


def test_extension_budget_256_validates() -> None:
    """The added T=256 point rides the existing integer budget bound
    (kept_tokens_per_kv_head minimum 1); no budget-schema change is required for it."""
    candidate = experiment_spec("needle")
    candidate["benchmark"]["context_length_tokens"] = 32768
    candidate["budget"]["kept_tokens_per_kv_head"] = 256
    validate_experiment_spec(candidate)


@pytest.mark.parametrize(
    ("path", "key"),
    [
        (("model",), "revision"),
        (("budget",), "kept_tokens_per_kv_head"),
        (("comparison", "query_visibility"), "question_visible_to_compressor"),
        (("seeds",), "method"),
    ],
)
def test_sabotage_missing_required_leaf_is_rejected(path: tuple[str, ...], key: str) -> None:
    candidate = experiment_spec()
    target = candidate
    for part in path:
        target = target[part]
    del target[key]

    with pytest.raises(ConfigError, match=key):
        validate_experiment_spec(candidate)


def test_sabotage_unknown_field_and_placeholder_are_rejected() -> None:
    extra = experiment_spec()
    extra["unexpected"] = True
    with pytest.raises(ConfigError, match="unexpected"):
        validate_experiment_spec(extra)

    placeholder = experiment_spec()
    placeholder["model"]["repository_id"] = "TBD"
    with pytest.raises(ConfigError, match="repository_id"):
        validate_experiment_spec(placeholder)


@pytest.mark.parametrize(
    "placeholder",
    ["tbd", " TODO ", "UNSET later", "TBD.value", "TODO/later", "UNSET(later)"],
)
def test_sabotage_normalized_placeholder_is_rejected(placeholder: str) -> None:
    candidate = experiment_spec()
    candidate["model"]["repository_id"] = placeholder
    with pytest.raises(ConfigError, match="placeholder|whitespace"):
        validate_experiment_spec(candidate)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_sabotage_non_finite_experiment_number_is_rejected(value: float) -> None:
    candidate = experiment_spec()
    candidate["generation"]["temperature"] = value
    with pytest.raises(ConfigError, match="finite"):
        validate_experiment_spec(candidate)


def test_uncompressed_reference_has_an_explicit_non_numeric_budget() -> None:
    reference = experiment_spec()
    reference["method"] = {
        "registry_id": "test-only-reference",
        "attachment": "none",
        "parameter_schema_id": "test-only-empty-v1",
        "parameters": {},
    }
    reference["budget"] = {"mode": "keep_all"}
    validate_experiment_spec(reference)


def test_sampling_has_one_authoritative_seed() -> None:
    duplicated = experiment_spec()
    duplicated["benchmark"]["sampling"]["seed"] = 999
    with pytest.raises(ConfigError, match="seed"):
        validate_experiment_spec(duplicated)


def test_materialization_copies_authoritative_version_and_dataset_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved, _ = _materialize(tmp_path, monkeypatch)
    versions = json.loads((REPO_ROOT / "kvbench/configs/versions.json").read_text())
    datasets = json.loads((REPO_ROOT / "kvbench/configs/datasets.json").read_text())
    assert resolved["versions"] == versions
    assert resolved["dataset"] == datasets["datasets"]["longbench_v1"]
    # 103 = 102 plus protobuf 7.35.1 (pinned after the masked-except tokenizer failures;
    # lock and manifest updated together).
    assert len(resolved["versions"]["resolved_packages"]) == 103


@pytest.mark.parametrize("target", ["versions", "dataset"])
def test_sabotage_swapped_provenance_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved[target] = deepcopy(resolved[target])
    resolved[target]["revision" if target == "dataset" else "schema_version"] = "bad"
    with pytest.raises(ConfigError, match=target):
        validate_run_config(resolved, repo_root=repo)


def test_sabotage_budget_translation_mismatch_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved["translated_budget"]["kept_tokens_per_kv_head"] = 999
    with pytest.raises(ConfigError, match="kept_tokens_per_kv_head"):
        validate_run_config(resolved, repo_root=repo)


def test_sabotage_secret_backend_parameter_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved["backend"]["parameters"]["access_token"] = "test-only"
    with pytest.raises(ConfigError, match="access_token"):
        validate_run_config(resolved, repo_root=repo)


def test_sabotage_credential_shaped_value_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved["backend"]["identifier"] = "h" + "f_" + "a" * 30
    with pytest.raises(ConfigError, match="credential-shaped"):
        validate_run_config(resolved, repo_root=repo)


def test_sabotage_private_key_marker_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved["backend"]["identifier"] = "-----BEGIN " + "RSA PRIVATE KEY-----"
    with pytest.raises(ConfigError, match="credential-shaped"):
        validate_run_config(resolved, repo_root=repo)


@pytest.mark.parametrize(
    ("artifacts", "message"),
    [
        (["log.txt"], "config.json"),
        (["config.json"], "log.txt"),
        (["config.json", "log.txt", "DONE"], "DONE"),
    ],
)
def test_sabotage_control_artifact_contract_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifacts: list[str],
    message: str,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved["expected_artifacts"] = artifacts
    with pytest.raises(ConfigError, match=message):
        validate_run_config(resolved, repo_root=repo)


def test_sabotage_runtime_placeholder_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved["backend"]["identifier"] = "TODO later"
    with pytest.raises(ConfigError, match="placeholder"):
        validate_run_config(resolved, repo_root=repo)


@pytest.mark.parametrize(
    "artifact",
    ["/tmp/escaped", "../escaped", "nested/../escaped", "nested\\escaped", "."],
)
def test_sabotage_escaping_artifact_path_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    artifact: str,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved["expected_artifacts"] = [artifact]
    with pytest.raises(ConfigError, match="expected_artifacts|expected artifact"):
        validate_run_config(resolved, repo_root=repo)


def test_experiment_loads_from_a_plain_directory_without_git(tmp_path: Path) -> None:
    repo, experiment_path = _staged_experiment(tmp_path)
    document = load_committed_experiment(repo, experiment_path)
    assert document.path == experiment_path
    assert document.sha256 == hashlib.sha256((repo / experiment_path).read_bytes()).hexdigest()


def test_sabotage_edited_registration_is_rejected(tmp_path: Path) -> None:
    repo, experiment_path = _staged_experiment(tmp_path)
    registration = repo / "kvbench/configs/registrations/test-only.json"
    registration.write_text('{"test_only":false}\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="registration SHA-256 mismatch"):
        load_committed_experiment(repo, experiment_path)


def test_sabotage_nonstandard_nan_in_committed_json_is_rejected(tmp_path: Path) -> None:
    repo, experiment_path = _staged_experiment(tmp_path)
    path = repo / experiment_path
    text = path.read_text(encoding="utf-8").replace('"temperature": 1.0', '"temperature": NaN')
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="non-standard JSON constant"):
        load_committed_experiment(repo, experiment_path)


def test_sabotage_registration_digest_mismatch_is_rejected(tmp_path: Path) -> None:
    repo, experiment_path = _staged_experiment(tmp_path)
    experiment = repo / experiment_path
    payload = json.loads(experiment.read_text(encoding="utf-8"))
    payload["registrations"][0]["sha256"] = "0" * 64
    payload["comparison"]["pass_fail_registration_sha256"] = "0" * 64
    experiment.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    with pytest.raises(ConfigError, match="registration SHA-256 mismatch"):
        load_committed_experiment(repo, experiment_path)


def test_sabotage_pass_fail_registration_mismatch_is_rejected() -> None:
    candidate = experiment_spec()
    candidate["comparison"]["pass_fail_registration_sha256"] = "0" * 64
    with pytest.raises(ConfigError, match="pass/fail registration"):
        validate_experiment_spec(candidate)


@pytest.mark.parametrize(
    "registration_path",
    [
        "/tmp/kvbench/configs/registration.json",
        "kvbench/configs/longbench/../registration.json",
        "kvbench\\configs\\registration.json",
    ],
)
def test_sabotage_noncanonical_registration_path_is_rejected(
    registration_path: str,
) -> None:
    candidate = experiment_spec(registration_path=registration_path)
    with pytest.raises(ConfigError, match="repository-relative"):
        validate_experiment_spec(candidate)


@pytest.mark.parametrize(
    ("attachment", "budget"),
    [
        ("reading_time", {"mode": "keep_all"}),
        (
            "none",
            {
                "mode": "absolute",
                "unit": "kept_tokens_per_kv_head",
                "kept_tokens_per_kv_head": 17,
                "translation_rule_id": "test-only-direct-v1",
            },
        ),
    ],
)
def test_sabotage_budget_attachment_contradiction_is_rejected(
    attachment: str,
    budget: dict,
) -> None:
    candidate = experiment_spec()
    candidate["method"]["attachment"] = attachment
    candidate["budget"] = budget
    with pytest.raises(ConfigError, match="attachment|keep_all"):
        validate_experiment_spec(candidate)


def test_source_identity_of_this_checkout_is_recorded() -> None:
    source = compute_source_identity(REPO_ROOT)
    assert len(source["content_sha256"]) == 64
    assert source["commit"] is None or len(source["commit"]) == 40
    assert source["dirty"] is None or isinstance(source["dirty"], bool)


def _write_minimal_kvbench(root: Path) -> None:
    (root / "kvbench" / "configs").mkdir(parents=True)
    (root / "kvbench" / "configs" / "a.json").write_text("{}\n", encoding="utf-8")


def test_source_identity_without_git_records_null_commit(tmp_path: Path) -> None:
    _write_minimal_kvbench(tmp_path)
    source = compute_source_identity(tmp_path)
    assert source["commit"] is None and source["dirty"] is None
    assert len(source["content_sha256"]) == 64


def test_source_identity_in_git_records_commit_and_dirty(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    _write_minimal_kvbench(tmp_path)
    git = ["git", "-c", "user.name=kvbench-test", "-c", "user.email=kvbench-test",
           "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run([*git, "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "fixture"], cwd=tmp_path, check=True)
    clean = compute_source_identity(tmp_path)
    assert clean["commit"] is not None and len(clean["commit"]) == 40
    assert clean["dirty"] is False
    (tmp_path / "kvbench" / "configs" / "b.json").write_text("{}\n", encoding="utf-8")
    assert compute_source_identity(tmp_path)["dirty"] is True


def test_content_hash_ignores_caches(tmp_path: Path) -> None:
    _write_minimal_kvbench(tmp_path)
    before = compute_source_identity(tmp_path)["content_sha256"]
    cache = tmp_path / "kvbench" / "configs" / "__pycache__"
    cache.mkdir()
    (cache / "x.cpython-312.pyc").write_bytes(b"\0")
    (tmp_path / "kvbench" / ".pytest_cache").mkdir()
    (tmp_path / "kvbench" / ".DS_Store").write_bytes(b"\0")
    assert compute_source_identity(tmp_path)["content_sha256"] == before
    (tmp_path / "kvbench" / "configs" / "a.json").write_text("{ }\n", encoding="utf-8")
    assert compute_source_identity(tmp_path)["content_sha256"] != before


def test_content_hash_ignores_every_output_folder(tmp_path: Path) -> None:
    _write_minimal_kvbench(tmp_path)
    before = compute_source_identity(tmp_path)["content_sha256"]
    for folder in ("out", "analysis/out", "analysis/throughput/out"):
        target = tmp_path / "kvbench" / folder
        target.mkdir(parents=True, exist_ok=True)
        (target / "table.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    assert compute_source_identity(tmp_path)["content_sha256"] == before
    # a file NAMED out is source, not an output folder
    (tmp_path / "kvbench" / "analysis" / "out.py").write_text("x = 1\n", encoding="utf-8")
    assert compute_source_identity(tmp_path)["content_sha256"] != before


def test_recorded_source_identity_is_provenance_not_a_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved["source"] = {"commit": None, "dirty": None, "content_sha256": "1" * 64}
    validate_run_config(resolved, repo_root=repo)


@pytest.mark.parametrize(
    "source",
    [
        {"commit": "0" * 39, "dirty": False, "content_sha256": "1" * 64},
        {"commit": "0" * 40, "dirty": "no", "content_sha256": "1" * 64},
        {"commit": None, "dirty": None, "content_sha256": "not-a-digest"},
        {"commit": None, "dirty": None},
    ],
)
def test_sabotage_malformed_source_identity_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: dict,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved["source"] = source
    with pytest.raises(ConfigError, match="source"):
        validate_run_config(resolved, repo_root=repo)


@pytest.mark.parametrize(
    "source_path",
    [
        "/tmp/kvbench/configs/longbench/test-only.json",
        "kvbench/configs/longbench/../longbench/test-only.json",
    ],
)
def test_sabotage_noncanonical_experiment_source_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_path: str,
) -> None:
    resolved, repo = _materialize(tmp_path, monkeypatch)
    resolved["experiment_source"]["path"] = source_path
    with pytest.raises(ConfigError, match="repository-relative"):
        validate_run_config(resolved, repo_root=repo)


def test_no_results_store_default_exists() -> None:
    parameter = inspect.signature(materialize_run_config).parameters["results_store_uri"]
    assert parameter.default is inspect.Parameter.empty


def test_source_identity_cannot_be_supplied_to_materializer() -> None:
    assert "source" not in inspect.signature(materialize_run_config).parameters
