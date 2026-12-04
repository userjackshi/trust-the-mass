"""Strict experiment validation and resolved run-configuration materialization."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator

from kvbench.runner.identity import IdentityError, canonical_json_bytes
from kvbench.runner.secrets import SecretMaterialError, reject_secret_material
from kvbench.runner.storage import StorageURIError, validate_results_store_uri

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
_PLACEHOLDER = re.compile(r"^(?:tbd|todo|unset)(?:$|[^A-Za-z0-9])", re.IGNORECASE)


class ConfigError(ValueError):
    """Raised when a configuration is incomplete, ambiguous, or contains unknown fields."""


@dataclass(frozen=True)
class ExperimentDocument:
    """A validated experiment file, its repository-relative path, and its SHA-256."""

    data: dict[str, Any]
    path: str
    sha256: str


def _load_schema(name: str) -> dict[str, Any]:
    path = _CONFIG_DIR / name
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_nonstandard_constant,
        )
    except (OSError, ValueError) as exc:
        raise ConfigError(f"could not load schema {path}: {exc}") from exc


def _load_json(path: Path) -> dict[str, Any]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"could not load JSON file {path}: {exc}") from exc
    return _load_json_bytes(payload, str(path))


def _load_json_bytes(payload: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            payload.decode("utf-8"),
            parse_constant=_reject_nonstandard_constant,
        )
    except (UnicodeDecodeError, ValueError) as exc:
        raise ConfigError(f"could not load JSON file {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ConfigError(f"JSON file must contain an object: {label}")
    return value


def _reject_nonstandard_constant(value: str) -> Any:
    raise ValueError(f"non-standard JSON constant is forbidden: {value}")


def _reject_placeholders(value: Any, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            _reject_placeholders(child, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            _reject_placeholders(child, f"{path}[{index}]")
    elif isinstance(value, str):
        if value != value.strip():
            raise ConfigError(f"leading or trailing whitespace is forbidden at {path}")
        if _PLACEHOLDER.match(value):
            raise ConfigError(f"placeholder value is forbidden at {path}")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _git_output(repo_root: Path, arguments: Sequence[str]) -> bytes | None:
    """Run one read-only git query; None when git or a work tree is unavailable."""
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=repo_root,
            check=False,
            capture_output=True,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


# Caches and editor or OS litter never change what ran, so the content hash skips them.
_CONTENT_HASH_SKIP_DIRS = frozenset(
    {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints"}
)
_CONTENT_HASH_SKIP_FILES = frozenset({".DS_Store"})


def _source_content_sha256(repo_root: Path) -> str:
    kvbench_root = repo_root.resolve() / "kvbench"
    if not kvbench_root.is_dir():
        raise ConfigError(f"source root does not exist: {kvbench_root}")
    digest = hashlib.sha256(b"kvbench-source-v1\0")
    for path in sorted(kvbench_root.rglob("*")):
        relative = path.relative_to(kvbench_root)
        if "out" in relative.parts[:-1]:
            continue  # output folders (kvbench/analysis/out and any other out/) never ran
        if (
            any(part in _CONTENT_HASH_SKIP_DIRS for part in relative.parts)
            or path.name in _CONTENT_HASH_SKIP_FILES
            or path.suffix == ".pyc"
        ):
            continue
        if path.is_symlink():
            kind = b"symlink"
            payload = os.fsencode(os.readlink(path))
        elif path.is_file():
            kind = b"file"
            payload = path.read_bytes()
        else:
            continue
        relative_bytes = relative.as_posix().encode("utf-8")
        mode = path.lstat().st_mode & 0o777
        for field in (relative_bytes, kind, str(mode).encode("ascii"), payload):
            digest.update(len(field).to_bytes(8, "big"))
            digest.update(field)
    return digest.hexdigest()


def compute_source_identity(repo_root: Path) -> dict[str, Any]:
    """Record which kvbench source produced a run; nothing here refuses a run.

    The content hash of every file under kvbench/ (every out/ folder and caches excluded) is
    always recorded. When repo_root is the top level of a git work tree with a commit, the HEAD
    commit and whether kvbench/ has uncommitted changes are recorded as well; in a plain
    copy of the release both are null.
    """
    root = repo_root.resolve()
    commit: str | None = None
    dirty: bool | None = None
    toplevel = _git_output(root, ["rev-parse", "--show-toplevel"])
    if toplevel is not None and Path(toplevel.decode("utf-8").strip()).resolve() == root:
        head = _git_output(root, ["rev-parse", "--verify", "HEAD^{commit}"])
        candidate = head.decode("ascii", errors="replace").strip() if head else ""
        if _is_full_hex(candidate, 40):
            commit = candidate
            status = _git_output(
                root,
                ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--", "kvbench"],
            )
            dirty = None if status is None else bool(status)
    return {
        "commit": commit,
        "dirty": dirty,
        "content_sha256": _source_content_sha256(root),
    }


def _is_full_hex(value: str, length: int) -> bool:
    """Return whether a value is one lowercase hexadecimal identifier of exact length."""
    return len(value) == length and all(character in "0123456789abcdef" for character in value)


def _validate_source_record(source: Any) -> None:
    """A recorded source identity must be well formed; it is not compared to the tree."""
    if not isinstance(source, Mapping) or set(source) != {"commit", "dirty", "content_sha256"}:
        raise ConfigError("source must record exactly commit, dirty and content_sha256")
    commit = source["commit"]
    if commit is not None and not (isinstance(commit, str) and _is_full_hex(commit, 40)):
        raise ConfigError("source.commit must be a full SHA-1 identifier or null")
    if source["dirty"] is not None and not isinstance(source["dirty"], bool):
        raise ConfigError("source.dirty must be a boolean or null")
    digest = source["content_sha256"]
    if not (isinstance(digest, str) and _is_full_hex(digest, 64)):
        raise ConfigError("source.content_sha256 must be a SHA-256 hex digest")


def _relative_config_path(repo_root: Path, candidate: str | Path) -> tuple[Path, str]:
    root = repo_root.resolve()
    absolute = Path(candidate)
    if not absolute.is_absolute():
        absolute = root / absolute
    absolute = absolute.resolve()
    config_root = (root / "kvbench" / "configs").resolve()
    try:
        absolute.relative_to(config_root)
        relative = absolute.relative_to(root).as_posix()
    except ValueError as exc:
        raise ConfigError(f"configuration path is outside kvbench/configs: {absolute}") from exc
    if absolute.suffix != ".json":
        raise ConfigError(f"configuration path must end in .json: {relative}")
    return absolute, relative


def _read_config_bytes(path: Path, relative: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"could not read configuration input {relative}: {exc}") from exc


def load_committed_experiment(
    repo_root: Path,
    experiment_path: str | Path,
) -> ExperimentDocument:
    """Load an experiment file and verify the registration files it pins by SHA-256.

    The files are read from the working tree; git is not consulted. (The name is kept
    from the development tree, where inputs also had to be committed.)
    """
    path, relative = _relative_config_path(repo_root, experiment_path)
    if not path.is_file():
        raise ConfigError(f"experiment file does not exist: {relative}")
    experiment_bytes = _read_config_bytes(path, relative)
    experiment = _load_json_bytes(experiment_bytes, relative)
    validate_experiment_spec(experiment)
    for registration in experiment["registrations"]:
        registration_path, registration_relative = _relative_config_path(
            repo_root,
            registration["path"],
        )
        if not registration_path.is_file():
            raise ConfigError(f"registration file does not exist: {registration_relative}")
        registration_bytes = _read_config_bytes(registration_path, registration_relative)
        actual = _sha256_bytes(registration_bytes)
        if actual != registration["sha256"]:
            raise ConfigError(
                f"registration SHA-256 mismatch for {registration_relative}: "
                f"{actual} != {registration['sha256']}"
            )
    return ExperimentDocument(
        data=experiment,
        path=relative,
        sha256=_sha256_bytes(experiment_bytes),
    )


def _best_error(error: Any) -> Any:
    current = error
    while current.context:
        current = max(
            current.context,
            key=lambda child: (len(list(child.absolute_path)), -len(child.context)),
        )
    return current


def _format_path(error: Any) -> str:
    parts = [str(part) for part in error.absolute_path]
    return ".".join(parts) if parts else "$"


def _validate(instance: Mapping[str, Any], schema_name: str) -> None:
    validator = Draft202012Validator(_load_schema(schema_name))
    errors = sorted(validator.iter_errors(instance), key=lambda item: list(item.absolute_path))
    if errors:
        error = _best_error(errors[0])
        raise ConfigError(f"{_format_path(error)}: {error.message}")


def validate_experiment_spec(experiment: Mapping[str, Any]) -> None:
    """Validate a complete committed experiment specification without defaults."""
    try:
        canonical_json_bytes(experiment)
    except IdentityError as exc:
        raise ConfigError(str(exc)) from exc
    _reject_placeholders(experiment)
    budget = experiment.get("budget")
    if isinstance(budget, Mapping):
        mode = budget.get("mode")
        expected_budget_keys = {
            "mode",
            "unit",
            "kept_tokens_per_kv_head",
            "translation_rule_id",
        }
        if mode == "absolute" and set(budget) != expected_budget_keys:
            missing = sorted(expected_budget_keys - set(budget))
            unknown = sorted(set(budget) - expected_budget_keys)
            detail = missing[0] if missing else unknown[0]
            raise ConfigError(f"budget.{detail}: missing or unknown absolute-budget field")
        if mode == "keep_all" and set(budget) != {"mode"}:
            extra = sorted(set(budget) - {"mode"})[0]
            raise ConfigError(f"budget.{extra}: keep_all accepts no numeric budget fields")
    benchmark = experiment.get("benchmark")
    if isinstance(benchmark, Mapping):
        sampling_field = {
            "longbench": "sampling",
            "ruler": "samples_per_task",
        }.get(benchmark.get("name"))
        if sampling_field is not None:
            sampling = benchmark.get(sampling_field)
            if isinstance(sampling, Mapping) and "seed" in sampling:
                raise ConfigError(
                    f"benchmark.{sampling_field}.seed duplicates seeds.dataset_sampling"
                )
    _validate(experiment, "experiment.schema.json")
    mode = experiment["budget"]["mode"]
    attachment = experiment["method"]["attachment"]
    if (mode == "keep_all") != (attachment == "none"):
        raise ConfigError("method.attachment must be none if and only if budget.mode is keep_all")
    registrations = experiment["registrations"]
    for index, registration in enumerate(registrations):
        _validate_repo_relative_config_reference(
            registration["path"],
            f"registrations[{index}].path",
        )
    registration_ids = [registration["id"] for registration in registrations]
    if len(registration_ids) != len(set(registration_ids)):
        raise ConfigError("registrations.id values must be unique")
    comparison = experiment["comparison"]
    matches = [
        registration
        for registration in registrations
        if registration["id"] == comparison["pass_fail_registration_id"]
    ]
    if len(matches) != 1:
        raise ConfigError("pass/fail registration id must select exactly one registration")
    if matches[0]["sha256"] != comparison["pass_fail_registration_sha256"]:
        raise ConfigError("pass/fail registration SHA-256 disagrees with its registration")


def _authoritative_manifests(
    experiment: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    versions = _load_json(_CONFIG_DIR / "versions.json")
    datasets = _load_json(_CONFIG_DIR / "datasets.json")
    key = experiment["benchmark"]["dataset_manifest_key"]
    try:
        dataset = datasets["datasets"][key]
    except KeyError as exc:
        raise ConfigError(f"benchmark.dataset_manifest_key is not registered: {key}") from exc
    return deepcopy(versions), deepcopy(dataset)


def _validate_translated_budget(
    experiment_budget: Mapping[str, Any],
    translated_budget: Mapping[str, Any],
) -> None:
    mode = experiment_budget["mode"]
    if translated_budget.get("mode") == "per_layer":
        # The per-layer seam: an absolute per-head budget the
        # translation rule shapes into one rectangle per layer (uniform within a
        # layer). The realized rectangle totals depend on the allocation, so only the
        # adapter identity is cross-checked here; the vector shape is schema-validated.
        if mode != "absolute":
            raise ConfigError(
                "a per_layer translated budget requires an absolute experiment budget"
            )
        if translated_budget.get("adapter_id") != experiment_budget["translation_rule_id"]:
            raise ConfigError("translated_budget.adapter_id disagrees with translation_rule_id")
        return
    if translated_budget.get("mode") != mode:
        raise ConfigError("translated_budget.mode disagrees with experiment budget")
    if mode == "absolute":
        if translated_budget.get("adapter_id") != experiment_budget["translation_rule_id"]:
            raise ConfigError("translated_budget.adapter_id disagrees with translation_rule_id")
        if (
            translated_budget.get("kept_tokens_per_kv_head")
            != experiment_budget["kept_tokens_per_kv_head"]
        ):
            raise ConfigError(
                "translated_budget.kept_tokens_per_kv_head disagrees with experiment budget"
            )


def _validate_expected_artifacts(artifacts: Sequence[Any]) -> None:
    for artifact in artifacts:
        path = PurePosixPath(artifact)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in artifact
            or artifact == "."
            or path.as_posix() != artifact
        ):
            raise ConfigError(f"expected artifact must be a normalized relative path: {artifact}")
        if path.parts[0] in {"config.json", "DONE"} and len(path.parts) > 1:
            raise ConfigError(f"expected artifact nests under a reserved control path: {artifact}")


def _validate_repo_relative_config_reference(value: str, path: str) -> None:
    reference = PurePosixPath(value)
    if (
        reference.is_absolute()
        or ".." in reference.parts
        or "\\" in value
        or reference.as_posix() != value
        or len(reference.parts) < 3
        or reference.parts[:2] != ("kvbench", "configs")
        or reference.suffix != ".json"
    ):
        raise ConfigError(f"{path} must be a normalized repository-relative JSON path")


def validate_run_config(config: Mapping[str, Any], *, repo_root: Path) -> None:
    """Validate a resolved configuration and its embedded experiment."""
    try:
        canonical_json_bytes(config)
    except IdentityError as exc:
        raise ConfigError(str(exc)) from exc
    _reject_placeholders(config)
    _validate(config, "run.schema.json")
    experiment = config.get("experiment")
    if not isinstance(experiment, Mapping):
        raise ConfigError("experiment: must be an object")
    validate_experiment_spec(experiment)
    expected_versions, expected_dataset = _authoritative_manifests(experiment)
    if config.get("versions") != expected_versions:
        raise ConfigError("versions must exactly copy configs/versions.json")
    if config.get("dataset") != expected_dataset:
        key = experiment["benchmark"]["dataset_manifest_key"]
        raise ConfigError(f"dataset must exactly copy manifest entry {key}")
    translated_budget = config.get("translated_budget")
    if not isinstance(translated_budget, Mapping):
        raise ConfigError("translated_budget: must be an object")
    _validate_translated_budget(experiment["budget"], translated_budget)
    artifacts = config.get("expected_artifacts")
    if not isinstance(artifacts, Sequence) or isinstance(artifacts, (str, bytes, bytearray)):
        raise ConfigError("expected_artifacts: must be an array")
    _validate_expected_artifacts(artifacts)
    if "config.json" not in artifacts:
        raise ConfigError("expected_artifacts must include config.json")
    if "log.txt" not in artifacts:
        raise ConfigError("expected_artifacts must include log.txt")
    if "DONE" in artifacts:
        raise ConfigError("expected_artifacts must not assign DONE to the backend")
    try:
        reject_secret_material(config)
    except SecretMaterialError as exc:
        raise ConfigError(str(exc)) from exc
    # The source identity recorded at materialization is provenance, not a gate: it is
    # checked for shape only, so editing or copying the tree never blocks a run.
    _validate_source_record(config.get("source"))
    source_record = config.get("experiment_source")
    if not isinstance(source_record, Mapping):
        raise ConfigError("experiment_source: must be an object")
    _validate_repo_relative_config_reference(
        source_record["path"],
        "experiment_source.path",
    )
    document = load_committed_experiment(repo_root, source_record["path"])
    if (
        source_record["path"] != document.path
        or source_record.get("sha256") != document.sha256
        or experiment != document.data
    ):
        raise ConfigError(
            "experiment and experiment_source must match the experiment file on disk; "
            "re-run kvbench.launchers.materialize"
        )
    try:
        validate_results_store_uri(config["results_store_uri"])
    except (KeyError, StorageURIError) as exc:
        raise ConfigError(f"results_store_uri: {exc}") from exc


def materialize_run_config(
    *,
    repo_root: Path,
    experiment_path: str | Path,
    translated_budget: Mapping[str, Any],
    backend: Mapping[str, Any],
    results_store_uri: str,
    expected_artifacts: Sequence[str],
) -> dict[str, Any]:
    """Materialize every required runtime input into one immutable-by-convention payload."""
    document = load_committed_experiment(repo_root, experiment_path)
    experiment = document.data
    versions, dataset = _authoritative_manifests(experiment)
    try:
        validate_results_store_uri(results_store_uri)
    except StorageURIError as exc:
        raise ConfigError(f"results_store_uri: {exc}") from exc
    source = compute_source_identity(repo_root)
    resolved = {
        "schema_version": 1,
        "experiment": deepcopy(dict(experiment)),
        "experiment_source": {
            "path": document.path,
            "sha256": document.sha256,
        },
        "dataset": deepcopy(dict(dataset)),
        "versions": deepcopy(dict(versions)),
        "translated_budget": deepcopy(dict(translated_budget)),
        "source": deepcopy(dict(source)),
        "backend": deepcopy(dict(backend)),
        "results_store_uri": results_store_uri,
        "expected_artifacts": list(expected_artifacts),
    }
    validate_run_config(resolved, repo_root=repo_root)
    return resolved
