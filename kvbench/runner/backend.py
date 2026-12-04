"""Provider-neutral execution backend contract."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterator, Mapping, Protocol, Sequence, runtime_checkable

from kvbench.runner.config import validate_run_config
from kvbench.runner.identity import canonical_json_bytes
from kvbench.runner.secrets import (
    SecretMaterialError,
    environment_secret_values,
    reject_file_secret_material,
    reject_secret_material,
)


class BackendContractError(RuntimeError):
    """Raised when a backend violates the observable execution contract."""


@dataclass(frozen=True)
class RunRequest:
    """One resolved configuration, exact result folder, and isolated staging root."""

    config: Mapping[str, Any]
    result_dir: Path
    staging_root: Path

    def __post_init__(self) -> None:
        snapshot = json.loads(canonical_json_bytes(self.config).decode("utf-8"))
        object.__setattr__(self, "config", _read_only(snapshot))


@dataclass(frozen=True)
class BackendResult:
    """Execution result returned before validation and durable publication."""

    result_dir: Path
    metadata: Mapping[str, Any]


@runtime_checkable
class Backend(Protocol):
    """Small execution seam shared by local fixtures and future launchers."""

    def run(self, request: RunRequest) -> BackendResult:
        """Execute one request and return the exact requested result directory."""
        ...


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _outside_snapshot(staging_root: Path, result_dir: Path) -> dict[str, tuple[str, str, str]]:
    snapshot: dict[str, tuple[str, str, str]] = {}
    for path in sorted(staging_root.rglob("*")):
        if path == result_dir or result_dir in path.parents:
            continue
        relative = path.relative_to(staging_root).as_posix()
        mode = f"{path.lstat().st_mode & 0o777:o}"
        if path.is_symlink():
            snapshot[relative] = ("symlink", mode, str(path.readlink()))
        elif path.is_dir():
            snapshot[relative] = ("directory", mode, "")
        elif path.is_file():
            snapshot[relative] = ("file", mode, _file_sha256(path))
        else:
            snapshot[relative] = ("other", mode, "")
    return snapshot


class _ReadOnlyMapping(Mapping[str, Any]):
    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, Any]) -> None:
        object.__setattr__(self, "_data", MappingProxyType(dict(data)))

    def __setattr__(self, name: str, value: Any) -> None:
        del name, value
        raise BackendContractError("backend attempted to mutate the read-only run configuration")

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def _reject(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise BackendContractError("backend attempted to mutate the read-only run configuration")

    __setitem__ = _reject
    __delitem__ = _reject
    clear = _reject
    pop = _reject
    popitem = _reject
    setdefault = _reject
    update = _reject
    __ior__ = _reject


class _ReadOnlySequence(Sequence[Any]):
    __slots__ = ("_values",)

    def __init__(self, values: Sequence[Any]) -> None:
        object.__setattr__(self, "_values", tuple(values))

    def __setattr__(self, name: str, value: Any) -> None:
        del name, value
        raise BackendContractError("backend attempted to mutate the read-only run configuration")

    def __getitem__(self, index: int | slice) -> Any:
        return self._values[index]

    def __len__(self) -> int:
        return len(self._values)

    def _reject(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise BackendContractError("backend attempted to mutate the read-only run configuration")

    __setitem__ = _reject
    __delitem__ = _reject
    append = _reject
    clear = _reject
    extend = _reject
    insert = _reject
    pop = _reject
    remove = _reject
    reverse = _reject
    sort = _reject
    __iadd__ = _reject
    __imul__ = _reject


def _read_only(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _ReadOnlyMapping({key: _read_only(child) for key, child in value.items()})
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return _ReadOnlySequence([_read_only(child) for child in value])
    return value


def _quarantine_reserved(path: Path) -> None:
    if not path.exists() and not path.is_symlink():
        return
    rejected = path.with_name(path.name + ".rejected")
    if rejected.exists() or rejected.is_symlink():
        raise BackendContractError(f"cannot quarantine forged control artifact: {path.name}")
    path.replace(rejected)


# Model-generated benchmark content: the shape heuristics do not apply (code benchmarks
# generate credential-shaped text legitimately), the
# environment-secret byte check always does (runner/secrets.reject_file_secret_material).
_CONTENT_ARTIFACT_NAMES = {"predictions.csv", "predictions.jsonl", "cases.jsonl"}


def _is_content_artifact(path: Path) -> bool:
    return path.name in _CONTENT_ARTIFACT_NAMES


def _purge_secret_artifacts(result_dir: Path, secret_values: Sequence[bytes]) -> list[str]:
    violations: list[str] = []
    for path in sorted(result_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        try:
            reject_file_secret_material(
                path, secret_values, content_artifact=_is_content_artifact(path)
            )
        except SecretMaterialError:
            relative = path.relative_to(result_dir).as_posix()
            try:
                path.unlink()
            except OSError as exc:
                violations.append(
                    f"could not remove secret-bearing result artifact {relative}: {exc}"
                )
            else:
                violations.append(f"removed secret-bearing result artifact: {relative}")
    return violations


def _assert_result_artifacts(
    result_dir: Path,
    expected: list[str],
    secret_values: Sequence[bytes],
) -> None:
    for relative in expected:
        if relative == "config.json":
            continue
        path = result_dir / relative
        if not path.is_file() or path.is_symlink():
            raise BackendContractError(f"backend did not write required artifact: {relative}")
    for path in result_dir.rglob("*"):
        if path.is_symlink():
            raise BackendContractError(
                f"backend result contains a forbidden symlink: {path.relative_to(result_dir)}"
            )
        if path.is_file():
            try:
                reject_file_secret_material(
                    path, secret_values, content_artifact=_is_content_artifact(path)
                )
            except SecretMaterialError as exc:
                raise BackendContractError(str(exc)) from exc


def execute_backend(
    backend: Backend,
    request: RunRequest,
    *,
    repo_root: Path,
) -> BackendResult:
    """Execute in a fresh staging root and enforce every observable postcondition."""
    config_bytes = canonical_json_bytes(request.config)
    config_snapshot = json.loads(config_bytes.decode("utf-8"))
    validate_run_config(config_snapshot, repo_root=repo_root)
    secret_values = environment_secret_values(os.environ)
    staging_root = request.staging_root.resolve()
    result_dir = request.result_dir.resolve()
    if request.staging_root.is_symlink() or request.result_dir.is_symlink():
        raise BackendContractError("staging_root and result_dir must not be symlinks")
    if not staging_root.is_dir():
        raise BackendContractError(f"staging root does not exist: {staging_root}")
    if not result_dir.is_dir():
        raise BackendContractError(f"result directory does not exist: {result_dir}")
    try:
        relative_result = result_dir.relative_to(staging_root)
    except ValueError as exc:
        raise BackendContractError("result directory is outside the isolated staging root") from exc
    if not relative_result.parts:
        raise BackendContractError("result directory must be below the isolated staging root")
    if any(result_dir.iterdir()):
        raise BackendContractError("result directory must be empty before backend execution")

    before_outside = _outside_snapshot(staging_root, result_dir)
    staging_stat = staging_root.lstat()
    result_stat = result_dir.lstat()
    staging_identity = (staging_stat.st_dev, staging_stat.st_ino, staging_stat.st_mode & 0o777)
    result_identity = (result_stat.st_dev, result_stat.st_ino, result_stat.st_mode & 0o777)
    private_request = RunRequest(
        config=_read_only(config_snapshot),
        result_dir=result_dir,
        staging_root=staging_root,
    )
    result: BackendResult | None = None
    backend_error: BaseException | None = None
    try:
        result = backend.run(private_request)
    except BaseException as exc:
        backend_error = exc

    violations: list[str] = []
    try:
        if canonical_json_bytes(private_request.config) != config_bytes:
            violations.append("backend mutated its private run-configuration view")
    except Exception as exc:
        violations.append(f"backend made its private run-configuration view invalid: {exc}")
    try:
        if canonical_json_bytes(request.config) != config_bytes:
            violations.append("backend mutated the caller-owned run configuration")
    except Exception as exc:
        violations.append(f"backend made the caller-owned run configuration invalid: {exc}")
    if staging_root.is_symlink() or not staging_root.is_dir():
        violations.append("backend replaced the isolated staging root")
    else:
        after_staging_stat = staging_root.lstat()
        after_staging_identity = (
            after_staging_stat.st_dev,
            after_staging_stat.st_ino,
            after_staging_stat.st_mode & 0o777,
        )
        if after_staging_identity != staging_identity:
            violations.append("backend replaced the isolated staging root")
    if result_dir.is_symlink() or not result_dir.is_dir():
        violations.append("backend replaced the result directory")
    else:
        after_result_stat = result_dir.lstat()
        after_result_identity = (
            after_result_stat.st_dev,
            after_result_stat.st_ino,
            after_result_stat.st_mode & 0o777,
        )
        if after_result_identity != result_identity:
            violations.append("backend replaced the result directory")
    try:
        after_outside = _outside_snapshot(staging_root, result_dir)
    except Exception as exc:
        violations.append(f"could not audit isolated staging root after execution: {exc}")
    else:
        if before_outside != after_outside:
            violations.append("backend changed data outside the result directory")

    config_path = result_dir / "config.json"
    done_path = result_dir / "DONE"
    if config_path.exists() or config_path.is_symlink():
        violations.append("backend wrote reserved control artifact config.json")
    if done_path.exists() or done_path.is_symlink():
        violations.append("backend wrote DONE before verified publication")
    if result is not None:
        returned = result.result_dir
        if returned != result_dir:
            violations.append(
                f"backend returned a different result directory: {returned} != {result_dir}"
            )
        try:
            canonical_json_bytes(result.metadata)
            reject_secret_material(result.metadata, "$.backend_metadata")
        except (TypeError, ValueError, SecretMaterialError) as exc:
            violations.append(f"backend metadata contains secret or non-JSON material: {exc}")

    violations.extend(_purge_secret_artifacts(result_dir, secret_values))

    for reserved in (config_path, done_path):
        try:
            _quarantine_reserved(reserved)
        except BackendContractError as exc:
            violations.append(str(exc))

    if isinstance(backend_error, BackendContractError):
        violations.append(str(backend_error))
    elif isinstance(backend_error, TypeError):
        violations.append(
            f"backend failed while using the read-only configuration: {backend_error}"
        )
    if violations:
        raise BackendContractError("; ".join(dict.fromkeys(violations))) from backend_error
    if backend_error is not None:
        raise backend_error
    if result is None:
        raise BackendContractError("backend returned no result")

    expected_artifacts = list(config_snapshot["expected_artifacts"])
    _assert_result_artifacts(result_dir, expected_artifacts, secret_values)
    with config_path.open("xb") as handle:
        handle.write(config_bytes)
    return result
