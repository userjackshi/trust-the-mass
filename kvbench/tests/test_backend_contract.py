from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

import kvbench.runner.backend as backend_module
from kvbench.runner.backend import (
    BackendContractError,
    BackendResult,
    RunRequest,
    execute_backend,
)
from kvbench.runner.config import ConfigError
from kvbench.tests.factories import resolved_run_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def _request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunRequest:
    monkeypatch.setattr(backend_module, "validate_run_config", lambda *args, **kwargs: None)
    staging_root = tmp_path / "staging"
    result_dir = staging_root / "benchmark/model/method/budget/hash"
    result_dir.mkdir(parents=True)
    return RunRequest(
        config=resolved_run_config(),
        result_dir=result_dir,
        staging_root=staging_root,
    )


class RecordingBackend:
    def __init__(self) -> None:
        self.seen_config: Mapping | None = None

    def run(self, request: RunRequest) -> BackendResult:
        self.seen_config = request.config
        (request.result_dir / "log.txt").write_text("test-only\n", encoding="utf-8")
        return BackendResult(result_dir=request.result_dir, metadata={"status": "ok"})


def test_backend_receives_one_config_and_returns_exact_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = RecordingBackend()
    request = _request(tmp_path, monkeypatch)
    result = execute_backend(backend, request, repo_root=REPO_ROOT)
    assert backend.seen_config is not None
    assert backend.seen_config is not request.config
    assert backend.seen_config["schema_version"] == request.config["schema_version"]
    assert (
        backend.seen_config["experiment"]["seeds"]["method"]
        == request.config["experiment"]["seeds"]["method"]
    )
    assert result.result_dir == request.result_dir
    assert (request.result_dir / "config.json").is_file()


class WrongPathBackend:
    def run(self, request: RunRequest) -> BackendResult:
        return BackendResult(result_dir=request.result_dir.parent, metadata={})


class EscapingBackend:
    def run(self, request: RunRequest) -> BackendResult:
        (request.staging_root / "another-run.txt").write_text("bad\n", encoding="utf-8")
        return BackendResult(result_dir=request.result_dir, metadata={})


class MutatingBackend:
    def run(self, request: RunRequest) -> BackendResult:
        request.config["experiment"]["seeds"]["method"] = 999
        return BackendResult(result_dir=request.result_dir, metadata={})


class MutateRestoreBackend:
    def run(self, request: RunRequest) -> BackendResult:
        original = request.config["experiment"]["seeds"]["method"]
        request.config["experiment"]["seeds"]["method"] = 999
        request.config["experiment"]["seeds"]["method"] = original
        return BackendResult(result_dir=request.result_dir, metadata={})


class PrematureDoneBackend:
    def run(self, request: RunRequest) -> BackendResult:
        (request.result_dir / "DONE").write_text("bad\n", encoding="utf-8")
        return BackendResult(result_dir=request.result_dir, metadata={})


class ExistingSiblingBackend:
    def run(self, request: RunRequest) -> BackendResult:
        (request.staging_root / "existing.txt").write_text("changed\n", encoding="utf-8")
        return BackendResult(result_dir=request.result_dir, metadata={})


class ReservedConfigBackend:
    def run(self, request: RunRequest) -> BackendResult:
        (request.result_dir / "config.json").write_text("tampered\n", encoding="utf-8")
        return BackendResult(result_dir=request.result_dir, metadata={})


class RaisingEscapeBackend:
    def run(self, request: RunRequest) -> BackendResult:
        (request.staging_root / "another-run.txt").write_text("bad\n", encoding="utf-8")
        (request.result_dir / "DONE").write_text("bad\n", encoding="utf-8")
        raise RuntimeError("test-only backend failure")


class ModeMutationBackend:
    def run(self, request: RunRequest) -> BackendResult:
        request.staging_root.chmod(0o700)
        return BackendResult(result_dir=request.result_dir, metadata={})


class SecretMetadataBackend:
    def run(self, request: RunRequest) -> BackendResult:
        (request.result_dir / "log.txt").write_text("test-only\n", encoding="utf-8")
        return BackendResult(
            result_dir=request.result_dir,
            metadata={"access_token": "test-only"},
        )


class SecretLogBackend:
    def run(self, request: RunRequest) -> BackendResult:
        value = "h" + "f_" + "a" * 30
        (request.result_dir / "log.txt").write_text(value, encoding="utf-8")
        return BackendResult(result_dir=request.result_dir, metadata={})


class BuiltinDictMutationBackend:
    def run(self, request: RunRequest) -> BackendResult:
        dict.__setitem__(request.config, "schema_version", 999)
        return BackendResult(result_dir=request.result_dir, metadata={})


class BackingMappingMutationBackend:
    def run(self, request: RunRequest) -> BackendResult:
        request.config._data["schema_version"] = 999
        return BackendResult(result_dir=request.result_dir, metadata={})


class CapturedConfigMutationBackend:
    def __init__(self, captured: dict) -> None:
        self.captured = captured

    def run(self, request: RunRequest) -> BackendResult:
        self.captured["experiment"]["seeds"]["method"] = 999
        (request.result_dir / "log.txt").write_text("test-only\n", encoding="utf-8")
        return BackendResult(result_dir=request.result_dir, metadata={})


@pytest.mark.parametrize("backend", [WrongPathBackend(), EscapingBackend()])
def test_sabotage_backend_path_escape_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: object,
) -> None:
    request = _request(tmp_path, monkeypatch)
    with pytest.raises(BackendContractError, match="result directory|outside"):
        execute_backend(backend, request, repo_root=REPO_ROOT)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "backend",
    [
        MutatingBackend(),
        MutateRestoreBackend(),
        BuiltinDictMutationBackend(),
        BackingMappingMutationBackend(),
    ],
)
def test_sabotage_backend_config_mutation_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: object,
) -> None:
    request = _request(tmp_path, monkeypatch)
    original = request.config["experiment"]["seeds"]["method"]
    with pytest.raises(BackendContractError, match="mutat|read-only"):
        execute_backend(backend, request, repo_root=REPO_ROOT)  # type: ignore[arg-type]
    assert request.config["experiment"]["seeds"]["method"] == original


def test_sabotage_backend_cannot_write_done(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path, monkeypatch)
    with pytest.raises(BackendContractError, match="DONE"):
        execute_backend(PrematureDoneBackend(), request, repo_root=REPO_ROOT)
    assert not (request.result_dir / "DONE").exists()


def test_sabotage_existing_sibling_modification_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path, monkeypatch)
    (request.staging_root / "existing.txt").write_text("before\n", encoding="utf-8")
    with pytest.raises(BackendContractError, match="outside"):
        execute_backend(ExistingSiblingBackend(), request, repo_root=REPO_ROOT)


def test_sabotage_backend_reserved_config_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path, monkeypatch)
    with pytest.raises(BackendContractError, match="config.json"):
        execute_backend(ReservedConfigBackend(), request, repo_root=REPO_ROOT)
    assert not (request.result_dir / "config.json").exists()


def test_sabotage_postconditions_run_after_backend_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path, monkeypatch)
    with pytest.raises(BackendContractError, match="outside|DONE"):
        execute_backend(RaisingEscapeBackend(), request, repo_root=REPO_ROOT)
    assert not (request.result_dir / "DONE").exists()


def test_sabotage_staging_mode_mutation_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path, monkeypatch)
    request.staging_root.chmod(0o755)
    with pytest.raises(BackendContractError, match="staging root"):
        execute_backend(ModeMutationBackend(), request, repo_root=REPO_ROOT)


def test_sabotage_secret_metadata_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path, monkeypatch)
    with pytest.raises(BackendContractError, match="credential|secret"):
        execute_backend(SecretMetadataBackend(), request, repo_root=REPO_ROOT)


def test_sabotage_secret_result_artifact_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path, monkeypatch)
    with pytest.raises(BackendContractError, match="secret-bearing"):
        execute_backend(SecretLogBackend(), request, repo_root=REPO_ROOT)
    assert not (request.result_dir / "log.txt").exists()


def test_sabotage_captured_caller_config_mutation_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path, monkeypatch)
    backend = CapturedConfigMutationBackend(request.config)  # type: ignore[arg-type]
    original = request.config["experiment"]["seeds"]["method"]
    with pytest.raises(BackendContractError, match="read-only|caller-owned"):
        execute_backend(backend, request, repo_root=REPO_ROOT)
    assert request.config["experiment"]["seeds"]["method"] == original
    assert not (request.result_dir / "config.json").exists()


def test_run_request_takes_an_immutable_configuration_snapshot(
    tmp_path: Path,
) -> None:
    source = resolved_run_config()
    staging_root = tmp_path / "staging"
    result_dir = staging_root / "result"
    result_dir.mkdir(parents=True)
    request = RunRequest(config=source, result_dir=result_dir, staging_root=staging_root)
    source["experiment"]["seeds"]["method"] = 999
    assert request.config["experiment"]["seeds"]["method"] == 104
    with pytest.raises(BackendContractError, match="read-only"):
        request.config["experiment"]["seeds"]["method"] = 999


def test_sabotage_invalid_run_config_is_rejected_before_backend(tmp_path: Path) -> None:
    staging_root = tmp_path / "staging"
    result_dir = staging_root / "result"
    result_dir.mkdir(parents=True)
    request = RunRequest(config={}, result_dir=result_dir, staging_root=staging_root)
    backend = RecordingBackend()
    with pytest.raises(ConfigError):
        execute_backend(backend, request, repo_root=REPO_ROOT)
    assert backend.seen_config is None


# --------------------------------------------------------------------------- #
# Content artifacts and the credential-shape heuristics
# --------------------------------------------------------------------------- #


def test_content_artifact_with_credential_shaped_text_survives(tmp_path):
    """Code-benchmark predictions legitimately contain credential-SHAPED strings
    (LCC completions emit hf_-shaped literals); the shape
    heuristic must not destroy them."""
    from kvbench.runner.backend import _purge_secret_artifacts

    artifact = tmp_path / "predictions.csv"
    artifact.write_text('id,prediction\n0,"token = \'hf_' + "A" * 24 + '\'"\n')
    violations = _purge_secret_artifacts(tmp_path, (b"real-environment-secret-value",))
    assert violations == []
    assert artifact.is_file()


def test_content_artifact_with_real_environment_secret_is_still_removed(tmp_path):
    from kvbench.runner.backend import _purge_secret_artifacts

    artifact = tmp_path / "predictions.csv"
    artifact.write_text("id,prediction\n0,leaked real-environment-secret-value here\n")
    violations = _purge_secret_artifacts(tmp_path, (b"real-environment-secret-value",))
    assert violations == ["removed secret-bearing result artifact: predictions.csv"]
    assert not artifact.exists()


def test_non_content_artifact_keeps_the_shape_heuristics(tmp_path):
    from kvbench.runner.backend import _purge_secret_artifacts

    artifact = tmp_path / "log.txt"
    artifact.write_text("loaded with token hf_" + "B" * 24 + "\n")
    violations = _purge_secret_artifacts(tmp_path, ())
    assert violations == ["removed secret-bearing result artifact: log.txt"]
    assert not artifact.exists()
