"""Environment checks: repository layout, secret hygiene, dataset and version manifests,
and (on the Linux x86_64 + CUDA 12.6 machines the lock targets) the installed runtime.

Run from the repository root: python -B -m kvbench.gates.environment
No git repository, branch, or clean working tree is required."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from kvbench.gates.harness import GateFailure, expect_failure

_REQUIRED_DIRS = (
    "presses",
    "engine",
    "runner",
    "configs",
    "launchers",
    "tables",
    "gates",
    "tests",
    "configs/longbench",
    "configs/ruler",
    "configs/needle",
)
_KVPRESS_COMMIT = "6d965557a5b9f0201a2301b23c454473dd681d0d"
_KVPRESS_DISTRIBUTION_SHA256 = (
    "db80711b99810c64e02a73dba191ad1e923a950cebc975304750200806d51209"
)
# Digest of the paper's dataset records: for each benchmark source its repository,
# revision and the (path, sha256, size_bytes) of every artifact the paper's runs read,
# plus the provenance record (see _paper_dataset_view). Tiers, task sets or datasets a
# user adds to configs/datasets.json are not covered, so the manifest can grow while the
# paper's inputs stay pinned. The RULER 32768 tier is among the pinned artifacts.
_PAPER_DATASET_SHA256 = "fd23de99489ea6b83e99bcc2fcbfc18010d2ac9c023403bf377e413daf7b9a10"
_LONG_TASKS = (
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "gov_report",
    "qmsum",
    "multi_news",
    "trec",
    "triviaqa",
    "samsum",
    "passage_count",
    "passage_retrieval_en",
    "lcc",
    "repobench-p",
)
_RULER_TASKS = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
)
_DATASET_IDENTITIES = {
    "longbench_v1": (
        "Xnhyacinth/LongBench",
        "2e9ade51ebf45d98942056c0716234f9d5d257d5",
    ),
    "ruler": (
        "simonjegou/ruler",
        "24adceac8a0e6532936e8d721cd9e9084d2e4686",
    ),
    "needle_corpus": (
        "alessiodevoto/paul_graham_essays",
        "43e65341c5f16ed179e3bc14f91c9104b5c98399",
    ),
}
_PAPER_ARTIFACT_PATHS = {
    "longbench_v1": frozenset(f"{task}/test-00000-of-00001.parquet" for task in _LONG_TASKS),
    "ruler": frozenset(
        f"{length}/test-00000-of-00001.parquet" for length in ("4096", "8192", "16384", "32768")
    ),
    "needle_corpus": frozenset(
        ("data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet")
    ),
}
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_EXACT_VERSION = re.compile(r"^[0-9]+(?:\.[0-9]+)+(?:[A-Za-z0-9.+-]*)$")
_TOKEN_PATTERN = re.compile("h" + r"f_[A-Za-z0-9]{20,}")
_PRIVATE_KEY_PATTERN = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_layout(kvbench_root: Path) -> None:
    """Require the root README and the expected directories with their READMEs."""
    if not (kvbench_root / "README.md").is_file():
        raise GateFailure("missing README: README.md")
    for relative in _REQUIRED_DIRS:
        directory = kvbench_root / relative
        if not directory.is_dir():
            raise GateFailure(f"missing directory: {relative}")
        readme = directory / "README.md"
        if not readme.is_file():
            raise GateFailure(f"missing README: {relative}/README.md")


def assert_no_owned_symlinks(kvbench_root: Path) -> None:
    """Keep the implementation source boundary self-contained."""
    for path in sorted(kvbench_root.rglob("*")):
        if path.is_symlink():
            raise GateFailure(f"symlink is forbidden inside kvbench: {path}")


def _owned_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        yield path


def scan_for_secrets(root: Path) -> None:
    """Reject credential-shaped values in implementation-owned text files."""
    for path in _owned_files(root):
        text = path.read_bytes().decode("utf-8", errors="ignore")
        if _TOKEN_PATTERN.search(text) or _PRIVATE_KEY_PATTERN.search(text):
            raise GateFailure(f"credential-shaped value found in {path}")


def _paper_dataset_view(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The part of the manifest the paper's runs depend on (see _PAPER_DATASET_SHA256)."""
    view: dict[str, Any] = {"provenance": manifest["provenance"]}
    for key, paths in sorted(_PAPER_ARTIFACT_PATHS.items()):
        entry = manifest["datasets"][key]
        view[key] = {
            "repository_id": entry["repository_id"],
            "revision": entry["revision"],
            "artifacts": sorted(
                [item["path"], item["sha256"], item["size_bytes"]]
                for item in entry["artifacts"]
                if item["path"] in paths
            ),
        }
    return view


def validate_dataset_manifest(manifest: Mapping[str, Any]) -> None:
    """Require immutable dataset revisions, content-addressed artifacts, and the
    paper's artifacts unchanged; added tiers, task sets and datasets are allowed."""
    if set(manifest) != {"schema_version", "datasets", "provenance"}:
        raise GateFailure("dataset manifest has missing or unknown top-level fields")
    if manifest["schema_version"] != 1 or not isinstance(manifest["datasets"], Mapping):
        raise GateFailure("dataset manifest schema_version or datasets is invalid")
    expected = {"longbench_v1", "ruler", "needle_corpus"}
    if not expected <= set(manifest["datasets"]):
        raise GateFailure("dataset manifest must contain the three benchmark sources")
    for key, entry in manifest["datasets"].items():
        if not isinstance(entry, Mapping):
            raise GateFailure(f"dataset entry {key} must be an object")
        revision = entry.get("revision")
        if not isinstance(revision, str) or not _HEX40.fullmatch(revision):
            raise GateFailure(f"dataset {key} requires a full immutable revision")
        repository_id = entry.get("repository_id")
        if key in _DATASET_IDENTITIES:
            expected_repository, expected_revision = _DATASET_IDENTITIES[key]
            if repository_id != expected_repository or revision != expected_revision:
                raise GateFailure(f"dataset {key} identity disagrees with its registered pin")
        elif not isinstance(repository_id, str) or not repository_id:
            raise GateFailure(f"dataset {key} requires a repository_id")
        artifacts = entry.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            raise GateFailure(f"dataset {key} requires artifact records")
        seen: set[str] = set()
        for artifact in artifacts:
            if not isinstance(artifact, Mapping):
                raise GateFailure(f"dataset {key} artifact must be an object")
            if set(artifact) != {"path", "sha256", "size_bytes"}:
                raise GateFailure(f"dataset {key} artifact fields are incomplete or unknown")
            path = artifact["path"]
            if not isinstance(path, str) or not path or path in seen:
                raise GateFailure(f"dataset {key} artifact path is invalid or duplicated")
            seen.add(path)
            digest = artifact["sha256"]
            if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
                raise GateFailure(f"dataset {key} artifact SHA-256 is invalid")
            if not isinstance(artifact["size_bytes"], int) or artifact["size_bytes"] <= 0:
                raise GateFailure(f"dataset {key} artifact size is invalid")
    longbench = manifest["datasets"]["longbench_v1"]
    if set(longbench) != {
        "repository_id",
        "revision",
        "runtime_role",
        "configurations",
        "split",
        "artifacts",
    }:
        raise GateFailure("LongBench dataset fields are incomplete or unknown")
    if not set(_LONG_TASKS) <= set(longbench["configurations"]) or longbench["split"] != "test":
        raise GateFailure("LongBench configurations or split disagree with the pinned benchmark")
    if not _PAPER_ARTIFACT_PATHS["longbench_v1"] <= {
        item["path"] for item in longbench["artifacts"]
    }:
        raise GateFailure("LongBench artifacts do not cover the pinned task sets")
    ruler = manifest["datasets"]["ruler"]
    if set(ruler) != {
        "repository_id",
        "revision",
        "runtime_role",
        "configurations",
        "task_sets",
        "split",
        "artifacts",
    }:
        raise GateFailure("RULER dataset fields are incomplete or unknown")
    # The 32768 tier was generated by the authors with the pinned repository's
    # convention; the Hub does not serve it, and it is not distributed.
    if not {"4096", "8192", "16384", "32768"} <= set(ruler["configurations"]):
        raise GateFailure("RULER configurations disagree with the pinned benchmark")
    if not set(_RULER_TASKS) <= set(ruler["task_sets"]) or ruler["split"] != "test":
        raise GateFailure("RULER task sets or split disagree with the pinned benchmark")
    if not _PAPER_ARTIFACT_PATHS["ruler"] <= {item["path"] for item in ruler["artifacts"]}:
        raise GateFailure("RULER artifacts do not cover the pinned lengths")
    needle = manifest["datasets"]["needle_corpus"]
    if set(needle) != {
        "repository_id",
        "revision",
        "runtime_role",
        "configuration",
        "available_splits",
        "artifacts",
    }:
        raise GateFailure("needle corpus fields are incomplete or unknown")
    if needle["configuration"] != "data" or tuple(needle["available_splits"]) != (
        "train",
        "test",
    ):
        raise GateFailure("needle corpus configuration or splits are invalid")
    if not _PAPER_ARTIFACT_PATHS["needle_corpus"] <= {
        item["path"] for item in needle["artifacts"]
    }:
        raise GateFailure("needle corpus artifacts do not cover both available splits")
    provenance = manifest["provenance"]
    if not isinstance(provenance, Mapping) or set(provenance) != {
        "runtime_boundary",
        "kvpress_release",
        "kvpress_commit",
        "conversion_history",
    }:
        raise GateFailure("dataset provenance record is incomplete or unknown")
    if provenance["kvpress_release"] != "v0.5.4" or provenance["kvpress_commit"] != _KVPRESS_COMMIT:
        raise GateFailure("dataset provenance disagrees with the pinned harness")
    canonical = json.dumps(
        _paper_dataset_view(manifest),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if hashlib.sha256(canonical).hexdigest() != _PAPER_DATASET_SHA256:
        raise GateFailure("dataset manifest content disagrees with the registered artifact pins")


def assert_staging_verifier_bites() -> None:
    """Sabotage-prove the dataset staging verifier: a staged tree with one
    flipped byte, one truncated artifact, or one traversal path must refuse.
    Runs entirely on in-temp fixture bytes; no network, no repo writes."""
    import hashlib as _hashlib
    import tempfile as _tempfile

    from kvbench.runner.datasets import (
        DatasetFetchError,
        stage_dataset,
        verify_dataset,
    )

    payload = b"environment staging sabotage fixture\n" * 32
    manifest = {
        "fixture": {
            "repository_id": "test-only/fixture",
            "revision": "a" * 40,
            "runtime_role": "test_only_fixture",
            "artifacts": [
                {
                    "path": "part.bin",
                    "sha256": _hashlib.sha256(payload).hexdigest(),
                    "size_bytes": len(payload),
                }
            ],
        }
    }

    def downloader(_repo, _rev, _path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)

    with _tempfile.TemporaryDirectory(prefix="kvbench-environment-staging-") as name:
        root = Path(name)
        stage_dataset("fixture", root, manifest=manifest, downloader=downloader)
        verify_dataset("fixture", root, manifest=manifest)
        target = root / "fixture" / "part.bin"
        flipped = bytearray(payload)
        flipped[0] ^= 0xFF
        target.write_bytes(bytes(flipped))
        expect_failure(
            "flipped-byte artifact passed digest verification",
            lambda: verify_dataset("fixture", root, manifest=manifest),
            DatasetFetchError,
            contains="digest",
        )
        target.write_bytes(payload[:-1])
        expect_failure(
            "truncated artifact passed size verification",
            lambda: verify_dataset("fixture", root, manifest=manifest),
            DatasetFetchError,
            contains="bytes, manifest pins",
        )
        hostile = {
            "fixture": {
                **manifest["fixture"],
                "artifacts": [dict(manifest["fixture"]["artifacts"][0],
                                   path="../escape.bin")],
            }
        }
        expect_failure(
            "traversal artifact path was accepted",
            lambda: stage_dataset("fixture", root, manifest=hostile,
                                  downloader=downloader),
            DatasetFetchError,
            contains="normalized relative",
        )


def _parse_project_pins(pyproject_path: Path) -> dict[str, str]:
    project = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))["project"]
    pins: dict[str, str] = {}
    for requirement in project["dependencies"]:
        if "==" not in requirement:
            raise GateFailure(f"dependency is not exact: {requirement}")
        name_part, version = requirement.split("==", 1)
        name = name_part.split("[", 1)[0].lower().replace("_", "-")
        pins[name] = version
    return pins


def _normalize_package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_lock_pins(lock_text: str) -> dict[str, str]:
    return {
        _normalize_package_name(name): version
        for name, version in re.findall(
            r"(?m)^([a-z0-9][a-z0-9._-]*)==([^ \\\n]+)",
            lock_text,
        )
    }


def validate_version_manifest(
    repo_root: Path,
    *,
    manifest_path: Path | None = None,
    check_runtime: bool = True,
) -> None:
    """Verify versions.json against pyproject.toml and requirements.lock, then (unless
    check_runtime is False) against the running interpreter and installed packages.

    The runtime half is meant for the Linux x86_64 + CUDA 12.6 machines the lock
    targets: every locked package must be installed at its locked version (extra
    packages are fine), the interpreter must be the locked CPython minor version, and
    `uv pip check` runs when uv is on PATH.
    """
    path = manifest_path or repo_root / "kvbench" / "configs" / "versions.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema_version",
        "python",
        "direct_packages",
        "resolved_packages",
        "tools",
        "kvpress_source",
        "lockfile",
    }
    if set(manifest) != required or manifest["schema_version"] != 1:
        raise GateFailure("version manifest has missing or unknown top-level fields")
    python_pin = manifest["python"]
    if set(python_pin) != {"implementation", "version"}:
        raise GateFailure("python version record is incomplete or unknown")
    if python_pin["implementation"] != "CPython":
        raise GateFailure("only the pinned CPython runtime is registered")
    python_file = (repo_root / "kvbench" / ".python-version").read_text(encoding="utf-8").strip()
    if python_file != python_pin["version"]:
        raise GateFailure(".python-version disagrees with versions.json")

    packages = manifest["direct_packages"]
    if not isinstance(packages, Mapping) or not packages:
        raise GateFailure("direct_packages must be a nonempty object")
    project_pins = _parse_project_pins(repo_root / "kvbench" / "pyproject.toml")
    normalized_manifest = {_normalize_package_name(key): value for key, value in packages.items()}
    if normalized_manifest != project_pins:
        differing = sorted(
            name
            for name in set(normalized_manifest) | set(project_pins)
            if normalized_manifest.get(name) != project_pins.get(name)
        )
        raise GateFailure(
            f"{differing[0]} pin disagrees between pyproject and versions.json"
        )
    for name, expected in normalized_manifest.items():
        if not isinstance(expected, str) or not _EXACT_VERSION.fullmatch(expected):
            raise GateFailure(f"{name} does not have an exact version")

    tools = manifest["tools"]
    if set(tools) != {"uv"}:
        raise GateFailure("tools record must name exactly uv")
    source = manifest["kvpress_source"]
    if set(source) != {
        "release",
        "commit",
        "distribution_sha256",
        "evaluation_delivery",
        "evaluation_path",
    }:
        raise GateFailure("kvpress source identity is incomplete or unknown")
    if source["release"] != "v0.5.4" or source["commit"] != _KVPRESS_COMMIT:
        raise GateFailure("kvpress source release or commit is invalid")
    if source["distribution_sha256"] != _KVPRESS_DISTRIBUTION_SHA256:
        raise GateFailure("kvpress distribution SHA-256 is invalid")
    if (
        source["evaluation_delivery"] != "detached_source_checkout"
        or source["evaluation_path"] != "evaluation"
    ):
        raise GateFailure("kvpress evaluator delivery record is invalid")

    lock = manifest["lockfile"]
    if set(lock) != {"path", "sha256"} or lock["path"] != "kvbench/requirements.lock":
        raise GateFailure("lockfile record is incomplete or points elsewhere")
    lock_path = repo_root / lock["path"]
    if _sha256(lock_path) != lock["sha256"]:
        raise GateFailure("requirements.lock SHA-256 disagrees with versions.json")
    lock_text = lock_path.read_text(encoding="utf-8")
    if f"sha256:{_KVPRESS_DISTRIBUTION_SHA256}" not in lock_text:
        raise GateFailure("kvpress distribution SHA-256 is absent from requirements.lock")
    resolved = manifest["resolved_packages"]
    if not isinstance(resolved, Mapping) or not resolved:
        raise GateFailure("resolved_packages must be a nonempty object")
    normalized_resolved = {
        _normalize_package_name(key): value for key, value in resolved.items()
    }
    lock_pins = _parse_lock_pins(lock_text)
    if normalized_resolved != lock_pins:
        differing = sorted(
            name
            for name in set(normalized_resolved) | set(lock_pins)
            if normalized_resolved.get(name) != lock_pins.get(name)
        )
        raise GateFailure(
            f"{differing[0]} pin disagrees between requirements.lock and versions.json"
        )
    for name, version in normalized_manifest.items():
        # A direct pin is realized in the lock as the platform build actually
        # resolved, which on the Linux GPU fleet carries a PEP 440 local-version
        # label (the cu126-channel wheel torch==2.11.0+cu126). Accept the declared
        # base version optionally followed by a "+local" segment; a different base
        # version, or a missing pin, still fails.
        pattern = re.compile(
            rf"(?m)^{re.escape(name)}=={re.escape(version)}(?:\+[0-9A-Za-z.]+)?(?:\s|\\|$)"
        )
        if pattern.search(lock_text) is None:
            raise GateFailure(f"requirements.lock does not contain {name}=={version}")

    if not check_runtime:
        return
    pinned_minor = ".".join(python_pin["version"].split(".")[:2])
    running_minor = ".".join(platform.python_version().split(".")[:2])
    if running_minor != pinned_minor:
        raise GateFailure(
            f"python runtime is {platform.python_version()}, expected {python_pin['version']}"
        )
    # Scan the environment's real site-packages directory, not sys.path: importing
    # pkg_resources (jieba does, via the official scorers) appends setuptools'
    # vendored distributions to sys.path, and those must not be mistaken for
    # installed packages when comparing against the lock.
    site_packages = sysconfig.get_paths()["purelib"]
    installed = {
        _normalize_package_name(distribution.metadata["Name"]): distribution.version
        for distribution in importlib.metadata.distributions(path=[site_packages])
        if distribution.metadata.get("Name")
    }
    differing = sorted(
        name for name, version in normalized_resolved.items() if installed.get(name) != version
    )
    if differing:
        name = differing[0]
        raise GateFailure(
            f"{name} runtime is {installed.get(name)!r}, expected "
            f"{normalized_resolved.get(name)!r}"
        )
    if shutil.which("uv") is not None:
        compatible = subprocess.run(
            ["uv", "pip", "check", "--python", sys.executable],
            check=False,
            capture_output=True,
            text=True,
        )
        if compatible.returncode != 0:
            raise GateFailure(
                f"installed dependency check failed: {compatible.stdout}{compatible.stderr}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the repository-level environment checks without launching an experiment."""
    import argparse

    parser = argparse.ArgumentParser(description="kvbench setup check (CPU, seconds).")
    parser.add_argument(
        "--skip-runtime",
        action="store_true",
        help="check the repository and manifests only, not the installed packages "
        "(for machines other than the Linux x86_64 + CUDA 12.6 targets of the lock)",
    )
    arguments = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    try:
        validate_layout(repo_root / "kvbench")
        assert_no_owned_symlinks(repo_root / "kvbench")
        scan_for_secrets(repo_root / "kvbench")
        dataset_manifest = json.loads(
            (repo_root / "kvbench" / "configs" / "datasets.json").read_text(encoding="utf-8")
        )
        validate_dataset_manifest(dataset_manifest)
        assert_staging_verifier_bites()
        validate_version_manifest(repo_root, check_runtime=not arguments.skip_runtime)
    except GateFailure as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print("environment checks passed" + (" (runtime not checked)" if arguments.skip_runtime else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
