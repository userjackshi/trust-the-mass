"""Credential-material rejection shared by configuration and backend boundaries."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_TOKEN_PATTERN = re.compile("h" + r"f_[A-Za-z0-9]{20,}")
_PRIVATE_KEY_PATTERN = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
_SECRET_KEY_PARTS = {
    "credential",
    "credentials",
    "password",
    "passwd",
    "secret",
    "token",
}
_SECRET_KEY_NAMES = {
    "api_key",
    "access_key",
    "client_secret",
    "private_key",
}


class SecretMaterialError(ValueError):
    """Raised when a JSON-like payload contains secret-bearing material."""


def reject_secret_material(value: Any, path: str = "$") -> None:
    """Reject secret-shaped keys and values anywhere in a JSON-like payload."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_")
            parts = set(normalized.split("_"))
            if normalized in _SECRET_KEY_NAMES or parts & _SECRET_KEY_PARTS:
                raise SecretMaterialError(f"secret-bearing field is forbidden at {path}.{key}")
            reject_secret_material(child, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            reject_secret_material(child, f"{path}[{index}]")
    elif isinstance(value, str):
        if _TOKEN_PATTERN.search(value) or _PRIVATE_KEY_PATTERN.search(value):
            raise SecretMaterialError(f"credential-shaped value is forbidden at {path}")


def environment_secret_values(environment: Mapping[str, str]) -> tuple[bytes, ...]:
    """Collect nontrivial secret values without returning their names or logging them."""
    values: set[bytes] = set()
    for key, value in environment.items():
        normalized = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
        parts = set(normalized.split("_"))
        if (
            normalized in _SECRET_KEY_NAMES or parts & _SECRET_KEY_PARTS
        ) and len(value) >= 12:
            values.add(value.encode("utf-8"))
    return tuple(sorted(values))


def reject_file_secret_material(
    path: Path, secret_values: Sequence[bytes], *, content_artifact: bool = False
) -> None:
    """Reject credential-shaped or environment-secret bytes in one result artifact.

    ``content_artifact=True`` marks a file whose payload IS model-generated benchmark
    content (predictions and cases). Code benchmarks legitimately generate
    credential-SHAPED text -- LCC completions emit ``hf_...``-shaped literals and PEM
    headers because such strings pervade code corpora (the shape heuristic would destroy
    such predictions) -- so content artifacts skip the
    SHAPE heuristics only. The ACTUAL environment-secret byte check runs on every file
    unconditionally: a real secret can never legitimately appear anywhere, content
    included, and the harness never passes environment values into prompts, so
    narrowing the heuristic does not widen real exposure.
    """
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise SecretMaterialError(f"could not inspect result artifact {path}: {exc}") from exc
    if not content_artifact:
        text = payload.decode("utf-8", errors="ignore")
        if _TOKEN_PATTERN.search(text) or _PRIVATE_KEY_PATTERN.search(text):
            raise SecretMaterialError(
                f"credential-shaped value is forbidden in result artifact {path}"
            )
    if any(secret and secret in payload for secret in secret_values):
        raise SecretMaterialError(f"environment secret is forbidden in result artifact {path}")
