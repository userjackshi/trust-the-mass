"""Data-driven structured refusals for method x model combinations upstream cannot support.

Some roster methods cannot attach to some checkpoints for reasons that are
UPSTREAM facts, not bench decisions: FastKVzip's released per-model gate artifacts do not cover
meta-llama/Llama-3.1-8B-Instruct, and DuoAttention's pinned attention-pattern table (PATTERNS_DICT)
has no entry for the Qwen models. Rather than let such a cell crash at model attach and
be inferred from a stack trace, each method entry in configs/methods.json DECLARES its unsupported
combinations as data -- a generic optional ``known_unsupported`` list of
``{model_repository_id, reason, evidence}`` -- and the needle launch path pre-checks the
declaration BEFORE any model or tokenizer load. A matched cell publishes a STRUCTURED REFUSAL
artifact set (config.json + refusal.json + log.txt) through the same execute_backend contract as
a real run, so the cell is DONE and the table layer renders an artifact-backed n/a row.

No method logic lives in launcher code: the launcher reads the declaration and echoes it. Adding
or removing a refused combo is a one-line edit of the declaration in configs/methods.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from kvbench.runner.backend import BackendResult, RunRequest
from kvbench.runner.harness_backend import PRODUCTION_RUN_LABEL
from kvbench.runner.identity import canonical_json_bytes, config_hash

_REPO_ROOT = Path(__file__).resolve().parents[2]
_METHODS_MANIFEST = _REPO_ROOT / "kvbench" / "configs" / "methods.json"

# The refusal artifact set: the same contract-written config.json, the declaration echoed into
# refusal.json, and the mandatory log.txt. Named exactly like the per-benchmark sets in
# materialize.py so it is enforced byte-for-byte by the backend contract.
REFUSAL_RESULT_ARTIFACTS = ("config.json", "refusal.json", "log.txt")

_DECLARATION_FIELDS = ("model_repository_id", "reason", "evidence")


class RefusalDeclarationError(ValueError):
    """Raised when a known_unsupported declaration is malformed."""


def validate_known_unsupported(methods: Mapping[str, Any]) -> None:
    """Validate every method entry's optional known_unsupported list (schema + uniqueness).

    Each declaration is exactly ``{model_repository_id, reason, evidence}`` with non-empty,
    stripped string values; model ids are unique within a method. Absent field -> nothing to
    validate. Raised errors name the offending method for a committed-manifest test.
    """
    for name, entry in methods.items():
        if not isinstance(entry, Mapping) or "known_unsupported" not in entry:
            continue
        declarations = entry["known_unsupported"]
        if not isinstance(declarations, list) or not declarations:
            raise RefusalDeclarationError(
                f"{name}.known_unsupported must be a non-empty list when present"
            )
        seen: set[str] = set()
        for index, declaration in enumerate(declarations):
            if not isinstance(declaration, Mapping) or set(declaration) != set(_DECLARATION_FIELDS):
                raise RefusalDeclarationError(
                    f"{name}.known_unsupported[{index}] must have exactly the fields "
                    f"{sorted(_DECLARATION_FIELDS)}"
                )
            for key in _DECLARATION_FIELDS:
                value = declaration[key]
                if not isinstance(value, str) or not value or value != value.strip():
                    raise RefusalDeclarationError(
                        f"{name}.known_unsupported[{index}].{key} must be a non-empty trimmed string"
                    )
            model_id = declaration["model_repository_id"]
            if model_id in seen:
                raise RefusalDeclarationError(
                    f"{name}.known_unsupported declares {model_id!r} twice"
                )
            seen.add(model_id)


def _load_methods(manifest_path: Path | None = None) -> dict[str, Any]:
    path = manifest_path or _METHODS_MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    methods = manifest["methods"]
    validate_known_unsupported(methods)
    return methods


def _declarations_by_registry_id(manifest_path: Path | None = None) -> dict[str, list[dict]]:
    """registry_id -> its known_unsupported declarations (empty for entries without the field)."""
    out: dict[str, list[dict]] = {}
    for entry in _load_methods(manifest_path).values():
        registry_id = entry.get("registry_id")
        if not isinstance(registry_id, str):
            continue
        out[registry_id] = [dict(d) for d in entry.get("known_unsupported", [])]
    return out


def refusal_declaration(
    experiment: Mapping[str, Any], *, manifest_path: Path | None = None
) -> dict[str, str] | None:
    """The declaration matching this experiment's (method registry_id, model repository_id), or
    None. None means SUPPORTED (run normally); a dict means the launcher must refuse this cell.

    Method-blind: the match is purely (registry_id, model_repository_id) against the committed
    declarations. A malformed experiment (missing method/model) resolves to None so downstream
    validation raises the precise error instead of this pre-check masking it.
    """
    method = experiment.get("method") if isinstance(experiment, Mapping) else None
    model = experiment.get("model") if isinstance(experiment, Mapping) else None
    if not isinstance(method, Mapping) or not isinstance(model, Mapping):
        return None
    registry_id = method.get("registry_id")
    repository_id = model.get("repository_id")
    if not isinstance(registry_id, str) or not isinstance(repository_id, str):
        return None
    for declaration in _declarations_by_registry_id(manifest_path).get(registry_id, []):
        if declaration.get("model_repository_id") == repository_id:
            return dict(declaration)
    return None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class RefusalBackend:
    """Publish a structured refusal without loading any model or tokenizer.

    Constructed by the launcher when refusal_declaration matched (core.py _build_backend), and run
    through the SAME execute_backend contract as a real backend: it writes refusal.json (the
    declaration echoed with timestamps and run provenance) and the mandatory log.txt, and the
    contract writes config.json and enforces the artifact set. It never touches the model factory.
    """

    declaration: Mapping[str, str]
    method_registry_id: str
    run_label: str
    now: Callable[[], str] = field(default=_utc_now_iso)

    def __post_init__(self) -> None:
        if not self.run_label.startswith("test-only-") and self.run_label != PRODUCTION_RUN_LABEL:
            raise RefusalDeclarationError(
                "a refusal requires a test-only run label or the launcher production "
                f"label {PRODUCTION_RUN_LABEL!r}"
            )
        if set(self.declaration) != set(_DECLARATION_FIELDS):
            raise RefusalDeclarationError(
                f"a refusal declaration must have exactly {sorted(_DECLARATION_FIELDS)}"
            )

    def run(self, request: RunRequest) -> BackendResult:
        config = json.loads(canonical_json_bytes(request.config).decode("utf-8"))
        started = self.now()
        payload = {
            "status": "refused",
            "config_hash": config_hash(request.config),
            "run_label": self.run_label,
            "source_commit": config["source"]["commit"],
            "method_registry_id": self.method_registry_id,
            "model_repository_id": self.declaration["model_repository_id"],
            "reason": self.declaration["reason"],
            "evidence": self.declaration["evidence"],
            "declared_in": "kvbench/configs/methods.json:known_unsupported",
            "started_utc": started,
            "completed_utc": self.now(),
        }
        with (request.result_dir / "refusal.json").open("xb") as handle:
            handle.write(canonical_json_bytes(payload))
            handle.write(b"\n")
        (request.result_dir / "log.txt").write_text(
            f"{self.run_label} refused {self.method_registry_id} x "
            f"{self.declaration['model_repository_id']}: {self.declaration['reason']}\n",
            encoding="utf-8",
        )
        return BackendResult(
            result_dir=request.result_dir,
            metadata={
                "status": "refused",
                "method_registry_id": self.method_registry_id,
                "model_repository_id": self.declaration["model_repository_id"],
            },
        )
