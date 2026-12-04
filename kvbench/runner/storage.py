"""Credential-free durable result-store contract."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit

_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*$")


class StorageURIError(ValueError):
    """Raised when a result-store URI is implicit, relative, or credential-bearing."""


def validate_results_store_uri(uri: str) -> str:
    """Validate an explicit absolute URI without embedded credential material."""
    if not isinstance(uri, str) or not uri or uri.strip() != uri or any(ch.isspace() for ch in uri):
        raise StorageURIError("results_store_uri must be a nonempty URI without whitespace")
    try:
        parsed = urlsplit(uri)
    except ValueError as exc:
        raise StorageURIError(f"results_store_uri is malformed: {exc}") from exc
    if not parsed.scheme or not _SCHEME.fullmatch(parsed.scheme):
        raise StorageURIError("results_store_uri must include a valid URI scheme")
    try:
        if parsed.username is not None or parsed.password is not None:
            raise StorageURIError("results_store_uri must not contain user information")
    except ValueError as exc:
        raise StorageURIError(f"results_store_uri is malformed: {exc}") from exc
    if parsed.query or parsed.fragment:
        raise StorageURIError("results_store_uri must not contain a query or fragment")
    if parsed.scheme == "file":
        if parsed.netloc or not parsed.path.startswith("/"):
            raise StorageURIError("a file result-store URI must name an absolute local path")
    elif not parsed.netloc and not parsed.path.startswith("/"):
        raise StorageURIError("results_store_uri must be absolute")
    return uri


@dataclass(frozen=True)
class PublicationReceipt:
    """Verified durable-publication result returned to the runner."""

    destination_uri: str
    content_sha256: str
    verified: bool


@runtime_checkable
class ResultStore(Protocol):
    """Publication seam; implementations never decide whether to write DONE."""

    def publish_and_verify(
        self,
        result_dir: Path,
        destination_uri: str,
    ) -> PublicationReceipt:
        """Publish a result directory and verify the durable copy."""
        ...
