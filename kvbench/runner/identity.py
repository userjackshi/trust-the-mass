"""Canonical run identity derived from the complete resolved configuration."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any


class IdentityError(ValueError):
    """Raised when a configuration cannot have a stable canonical identity."""


def _assert_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise IdentityError(f"configuration numbers must be finite at {path}")
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise IdentityError(f"configuration object key must be a string at {path}")
            _assert_finite(child, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            _assert_finite(child, f"{path}[{index}]")


def _plain_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json_value(child) for key, child in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_plain_json_value(child) for child in value]
    return value


def canonical_json_bytes(config: Mapping[str, Any]) -> bytes:
    """Serialize a configuration without path or key-order dependence."""
    _assert_finite(config)
    try:
        payload = json.dumps(
            _plain_json_value(config),
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as exc:
        raise IdentityError(f"configuration is not canonical JSON: {exc}") from exc
    return payload.encode("utf-8")


def config_hash(config: Mapping[str, Any]) -> str:
    """Return the SHA-256 identity of the full canonical configuration."""
    return hashlib.sha256(canonical_json_bytes(config)).hexdigest()
