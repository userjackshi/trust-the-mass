"""Operational launch inputs resolved from environment variables.

Operational values name machines, folders, and devices; they are never
scientific and are NEVER hashed into run identity: the resolved run
configuration carries no trace of them, so the same configuration produces the
same run identity on every host. Each value is validated at launch; a malformed
value stops the launcher before any model, dataset, or press is touched.

Variables:
    KVBENCH_DATA_ROOT   existing directory holding receipted datasets
                        (default: <repository root>/data)
    KVBENCH_DEVICE      "cuda" or "cpu" (default: cuda when torch sees a GPU, else cpu)
    KVBENCH_HF_HOME     optional; existing directory for the model weight cache
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

_DEVICES = ("cuda", "cpu")
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = _REPO_ROOT / "data"


def default_device() -> str:
    """cuda when torch sees a GPU, else cpu."""
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a pinned dependency
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class OperationalEnvironmentError(RuntimeError):
    """Raised when a required operational environment variable is missing or invalid."""


@dataclass(frozen=True)
class OperationalEnvironment:
    """Validated operational inputs for one launched run."""

    data_root: Path
    device: str
    hf_home: Path | None


def _existing_directory(raw: str, name: str) -> Path:
    if not raw or raw != raw.strip():
        raise OperationalEnvironmentError(
            f"{name} must be a nonempty path without surrounding whitespace"
        )
    path = Path(raw)
    if not path.is_absolute():
        raise OperationalEnvironmentError(f"{name} must be an absolute path: {raw!r}")
    if not path.is_dir():
        raise OperationalEnvironmentError(f"{name} is not an existing directory: {raw!r}")
    return path


def resolve_operational(
    environment: Mapping[str, str] | None = None,
) -> OperationalEnvironment:
    """Resolve and validate every operational input from the environment."""
    source = os.environ if environment is None else environment
    data_root_raw = source.get("KVBENCH_DATA_ROOT")
    if data_root_raw is None:
        if not DEFAULT_DATA_ROOT.is_dir():
            raise OperationalEnvironmentError(
                f"KVBENCH_DATA_ROOT is not set and the default {DEFAULT_DATA_ROOT} does not "
                "exist; stage the datasets first: python -B -m kvbench.runner.datasets"
            )
        data_root = DEFAULT_DATA_ROOT
    else:
        data_root = _existing_directory(data_root_raw, "KVBENCH_DATA_ROOT")
    device = source.get("KVBENCH_DEVICE")
    if device is None:
        device = default_device()
    if device not in _DEVICES:
        raise OperationalEnvironmentError(
            f"KVBENCH_DEVICE must be one of {list(_DEVICES)}, got {device!r}"
        )
    hf_home_raw = source.get("KVBENCH_HF_HOME")
    hf_home = (
        None
        if hf_home_raw is None
        else _existing_directory(hf_home_raw, "KVBENCH_HF_HOME")
    )
    return OperationalEnvironment(data_root=data_root, device=device, hf_home=hf_home)
