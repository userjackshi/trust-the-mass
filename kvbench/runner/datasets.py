"""Dataset staging with digest verification against configs/datasets.json.

Every benchmark dataset the runner may touch is registered in
configs/datasets.json with a pinned repository revision and a full artifact
list (path, sha256, size_bytes). This module stages those artifacts into a
local data root and refuses to hand over any tree whose bytes disagree with
the committed manifest: a mismatched artifact is deleted, named, and the
staging fails. A successful pass writes VERIFICATION.json beside each
dataset's artifacts; the run-time dataset factory must require that receipt
and never read an unreceipted tree.

An artifact the Hub does not serve at the pinned revision is recorded under
"not_staged" in the receipt instead of failing the whole dataset. This is the
case for the RULER 32768 tier: the authors generated it with the convention of
the pinned RULER repository, and it is not distributed. Cells that need a
not-staged artifact fail when their data is loaded, naming the expected path
and SHA-256; a verified copy placed at that path is picked up by restaging.

The downloader is injectable so gates and tests can exercise every refusal
path without network access; the default downloader resolves artifacts from
the pinned revision on the Hugging Face hub and raises ArtifactNotOnHubError
when the hub reports that the file does not exist there.

Command line:
    python -m kvbench.runner.datasets [--data-root <dir>] [--only KEY ...]
                                      [--verify-only]
--data-root defaults to $KVBENCH_DATA_ROOT, else <repository root>/data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
_RECEIPT_NAME = "VERIFICATION.json"
_FULL_HEX_40 = re.compile(r"^[0-9a-f]{40}$")
_FULL_HEX_64 = re.compile(r"^[0-9a-f]{64}$")

Downloader = Callable[[str, str, str, Path], None]
"""(repository_id, revision, artifact_path, destination_file) -> None."""


class DatasetFetchError(RuntimeError):
    """A dataset artifact could not be staged and verified."""


class ArtifactNotOnHubError(Exception):
    """Raised by a downloader when the pinned revision does not contain the file."""


def load_manifest() -> dict[str, Any]:
    payload = json.loads(
        (_CONFIG_DIR / "datasets.json").read_text(encoding="utf-8")
    )
    return payload["datasets"]


def _require_safe_relative(path_text: str, label: str) -> PurePosixPath:
    path = PurePosixPath(path_text)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in path_text
        or path_text == "."
        or path.as_posix() != path_text
    ):
        raise DatasetFetchError(
            f"{label}: artifact path must be a normalized relative path, "
            f"got {path_text!r}"
        )
    return path


def _validated_entry(key: str, entry: Mapping[str, Any]) -> Mapping[str, Any]:
    repository = entry.get("repository_id")
    revision = entry.get("revision")
    artifacts = entry.get("artifacts")
    if not isinstance(repository, str) or not repository:
        raise DatasetFetchError(f"{key}: manifest entry has no repository_id")
    if not isinstance(revision, str) or not _FULL_HEX_40.match(revision):
        raise DatasetFetchError(
            f"{key}: manifest revision must be a full 40-hex commit, "
            f"got {revision!r}"
        )
    if not isinstance(artifacts, Sequence) or not artifacts:
        raise DatasetFetchError(f"{key}: manifest entry lists no artifacts")
    for artifact in artifacts:
        _require_safe_relative(str(artifact.get("path", "")), key)
        digest = artifact.get("sha256")
        size = artifact.get("size_bytes")
        if not isinstance(digest, str) or not _FULL_HEX_64.match(digest):
            raise DatasetFetchError(
                f"{key}: artifact {artifact.get('path')!r} has no full sha256"
            )
        if not isinstance(size, int) or size <= 0:
            raise DatasetFetchError(
                f"{key}: artifact {artifact.get('path')!r} has no positive "
                f"size_bytes"
            )
    return entry


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_artifact(
    key: str, root: Path, artifact: Mapping[str, Any]
) -> dict[str, Any]:
    relative = _require_safe_relative(str(artifact["path"]), key)
    target = root / key / relative
    if not target.is_file():
        raise DatasetFetchError(f"{key}: artifact missing on disk: {relative}")
    size = target.stat().st_size
    if size != artifact["size_bytes"]:
        raise DatasetFetchError(
            f"{key}: artifact {relative} has {size} bytes, manifest pins "
            f"{artifact['size_bytes']}"
        )
    digest = _sha256_file(target)
    if digest != artifact["sha256"]:
        raise DatasetFetchError(
            f"{key}: artifact {relative} digest {digest} disagrees with the "
            f"committed manifest ({artifact['sha256']})"
        )
    return {
        "path": str(relative),
        "sha256": digest,
        "size_bytes": size,
    }


def _default_downloader(
    repository_id: str, revision: str, artifact_path: str, destination: Path
) -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        fetched = hf_hub_download(
            repo_id=repository_id,
            filename=artifact_path,
            revision=revision,
            repo_type="dataset",
        )
    except EntryNotFoundError as exc:
        raise ArtifactNotOnHubError(
            f"{repository_id}@{revision} has no file {artifact_path}"
        ) from exc
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(fetched, "rb") as source, tempfile.NamedTemporaryFile(
        dir=destination.parent, delete=False
    ) as sink:
        for block in iter(lambda: source.read(1 << 20), b""):
            sink.write(block)
        sink.flush()
        os.fsync(sink.fileno())
        staged = Path(sink.name)
    os.replace(staged, destination)


def verify_dataset(
    key: str,
    root: Path,
    *,
    manifest: Mapping[str, Any] | None = None,
    allow_missing: bool | frozenset[str] = False,
) -> dict[str, Any]:
    """Verify one staged dataset against the committed manifest; no receipts
    are consulted, every byte is re-hashed.

    With allow_missing (True for any artifact, or a set of artifact paths), an
    artifact absent from disk is listed under "not_staged" (path, sha256,
    size_bytes) instead of failing; an artifact that is present must still
    verify. Without missing artifacts the record is identical to the strict one."""
    entries = load_manifest() if manifest is None else manifest
    try:
        entry = _validated_entry(key, entries[key])
    except KeyError as exc:
        raise DatasetFetchError(f"dataset key is not registered: {key}") from exc
    verified = []
    not_staged = []
    for artifact in entry["artifacts"]:
        relative = _require_safe_relative(str(artifact["path"]), key)
        tolerated = allow_missing is True or (
            bool(allow_missing) and str(relative) in allow_missing
        )
        if tolerated and not (root / key / relative).exists():
            not_staged.append(
                {
                    "path": str(relative),
                    "sha256": artifact["sha256"],
                    "size_bytes": artifact["size_bytes"],
                }
            )
            continue
        verified.append(_verify_artifact(key, root, artifact))
    evidence = {
        "dataset": key,
        "repository_id": entry["repository_id"],
        "revision": entry["revision"],
        "artifacts": verified,
        "total_bytes": sum(item["size_bytes"] for item in verified),
    }
    if not_staged:
        evidence["not_staged"] = not_staged
    return evidence


def stage_dataset(
    key: str,
    root: Path,
    *,
    manifest: Mapping[str, Any] | None = None,
    downloader: Downloader | None = None,
) -> dict[str, Any]:
    """Stage one dataset: download what is absent or wrong, re-verify every
    artifact, and write the VERIFICATION.json receipt only on a full pass."""
    entries = load_manifest() if manifest is None else manifest
    try:
        entry = _validated_entry(key, entries[key])
    except KeyError as exc:
        raise DatasetFetchError(f"dataset key is not registered: {key}") from exc
    fetch = _default_downloader if downloader is None else downloader
    receipt = root / key / _RECEIPT_NAME
    receipt.unlink(missing_ok=True)
    for artifact in entry["artifacts"]:
        relative = _require_safe_relative(str(artifact["path"]), key)
        target = root / key / relative
        needs_fetch = True
        if target.is_file():
            try:
                _verify_artifact(key, root, artifact)
                needs_fetch = False
            except DatasetFetchError:
                target.unlink()
        if needs_fetch:
            try:
                fetch(entry["repository_id"], entry["revision"], str(relative), target)
            except ArtifactNotOnHubError:
                # Not served at the pinned revision (the RULER 32768 tier): record it
                # as not staged in the receipt and keep staging the rest.
                target.unlink(missing_ok=True)
                continue
            except DatasetFetchError:
                raise
            except Exception as exc:  # noqa: BLE001 -- network, authentication, disk
                raise DatasetFetchError(
                    f"{key}: could not download {relative} from {entry['repository_id']} "
                    f"at revision {entry['revision']}: {type(exc).__name__}: {exc}"
                ) from exc
            try:
                _verify_artifact(key, root, artifact)
            except DatasetFetchError:
                target.unlink(missing_ok=True)
                raise
    evidence = verify_dataset(key, root, manifest=entries, allow_missing=True)
    payload = json.dumps(evidence, indent=2, sort_keys=True) + "\n"
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=receipt.parent, delete=False, encoding="utf-8"
    ) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        staged = Path(handle.name)
    os.replace(staged, receipt)
    return evidence


def require_receipted_dataset(key: str, root: Path) -> Path:
    """Run-time guard for the dataset factory: the tree must carry a receipt
    that re-verifies against the committed manifest."""
    receipt = root / key / _RECEIPT_NAME
    if not receipt.is_file():
        raise DatasetFetchError(
            f"{key}: no {_RECEIPT_NAME} receipt under {root / key}; stage the "
            f"dataset with python -m kvbench.runner.datasets first"
        )
    recorded = json.loads(receipt.read_text(encoding="utf-8"))
    live = verify_dataset(key, root, allow_missing=True)
    if recorded != live:
        raise DatasetFetchError(
            f"{key}: staged tree disagrees with its receipt; restage the dataset"
        )
    return root / key


def not_staged_message(key: str, root: Path, artifact: Mapping[str, Any]) -> str:
    """The error text for a cell whose data is a not-staged artifact."""
    target = Path(root) / key / str(artifact["path"])
    return (
        f"{key}/{artifact['path']} is not staged: the Hugging Face Hub does not serve it at "
        f"the pinned revision (the RULER 32768 tier was generated by the authors and is not "
        f"distributed). Place a file with sha256 {artifact['sha256']} "
        f"({artifact['size_bytes']} bytes) at {target}, then rerun "
        f"python -B -m kvbench.runner.datasets --data-root {root} --only {key}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage and digest-verify the registered benchmark datasets."
    )
    parser.add_argument("--data-root", default=None,
                        help="directory that receives one subtree per dataset key "
                             "(default: $KVBENCH_DATA_ROOT, else <repository root>/data)")
    parser.add_argument("--only", action="append", default=None, metavar="KEY",
                        help="restrict to this dataset key (repeatable)")
    parser.add_argument("--verify-only", action="store_true",
                        help="re-hash existing trees; never download")
    arguments = parser.parse_args(argv)
    if arguments.data_root is not None:
        root = Path(arguments.data_root)
    elif os.environ.get("KVBENCH_DATA_ROOT"):
        root = Path(os.environ["KVBENCH_DATA_ROOT"])
    else:
        root = Path(__file__).resolve().parents[2] / "data"
    manifest = load_manifest()
    keys = arguments.only or sorted(manifest)
    unknown = sorted(set(keys) - set(manifest))
    if unknown:
        print(f"unregistered dataset keys: {unknown}", file=sys.stderr)
        return 2
    evidence = []
    for key in keys:
        try:
            if arguments.verify_only:
                # Only artifacts the receipt recorded as not staged may be absent.
                receipt = root / key / _RECEIPT_NAME
                recorded = (
                    json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
                )
                absent = frozenset(item["path"] for item in recorded.get("not_staged", []))
                record = verify_dataset(key, root, manifest=manifest, allow_missing=absent)
            else:
                record = stage_dataset(key, root, manifest=manifest)
        except DatasetFetchError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 1
        evidence.append(record)
        for artifact in record.get("not_staged", []):
            print(f"NOTE: {not_staged_message(key, root, artifact)}", file=sys.stderr)
    print(json.dumps({"data_root": str(root), "datasets": evidence}, indent=2,
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
