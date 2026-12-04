"""Registration-record validation.

A registration record freezes the comparison rules for a grid of runs. This
module validates one record against configs/registrations/registration.schema.json
and enforces the cross-checks the schema cannot see:

- the translation rule must name an existing committed binding document
  (configs/bindings/<rule_id>.json), and a FROZEN registration refuses a
  binding that is still merely proposed;
- a frozen registration must carry at least two signatures;
- every method must exist in configs/methods.json, and when a FROZEN record
  has a hidden query-visibility condition, the required kvzip_class_arm must
  name a methods.json entry of method_class query_agnostic_sota and appear in
  the registration's own methods list (an arm that is not run cannot be compared with).
  A draft that names a kvzip_class_arm is checked the same way.

Draft records pass with a proposed binding, no signatures and no KVzip-class arm,
so a user can register an experiment of their own; the stricter checks apply once a
record is frozen. Structural errors refuse in every status.

Command line:
    python -m kvbench.runner.registration_check <registration.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator

from kvbench.runner.binding import (
    APPROVED_STATUS,
    BindingError,
    load_binding,
)

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
_SCHEMA_PATH = _CONFIG_DIR / "registrations" / "registration.schema.json"
_METHODS_PATH = _CONFIG_DIR / "methods.json"
_FENCE_CLASS = "query_agnostic_sota"


class RegistrationCheckError(ValueError):
    """Raised when a registration record is structurally or referentially invalid."""


def _load_schema() -> dict[str, Any]:
    try:
        return json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RegistrationCheckError(
            f"could not load registration schema {_SCHEMA_PATH}: {exc}"
        ) from exc


def _load_methods(methods_path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(methods_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RegistrationCheckError(
            f"could not load methods manifest {methods_path}: {exc}"
        ) from exc
    return manifest["methods"]


def _validate_schema(document: Mapping[str, Any]) -> None:
    validator = Draft202012Validator(_load_schema())
    errors = sorted(
        validator.iter_errors(document), key=lambda item: list(item.absolute_path)
    )
    if errors:
        error = errors[0]
        location = ".".join(str(part) for part in error.absolute_path) or "$"
        raise RegistrationCheckError(f"{location}: {error.message}")


def check_registration(
    document: Mapping[str, Any],
    *,
    bindings_dir: Path | None = None,
    methods_path: Path | None = None,
) -> dict[str, Any]:
    """Validate one registration record; return an evidence dict or refuse."""
    if not isinstance(document, Mapping):
        raise RegistrationCheckError("registration record must be a JSON object")
    _validate_schema(document)
    status = document["status"]
    frozen = status == "frozen"

    try:
        binding = load_binding(document["translation_rule_id"], bindings_dir=bindings_dir)
    except BindingError as exc:
        raise RegistrationCheckError(f"translation_rule_id: {exc}") from exc
    if frozen and binding.status != APPROVED_STATUS:
        raise RegistrationCheckError(
            f"a frozen registration requires an approved binding document; "
            f"{binding.rule_id!r} has status {binding.status!r}"
        )

    signatures = document["signatures"]
    if frozen and len(signatures) < 2:
        raise RegistrationCheckError(
            "a frozen registration requires at least two signatures"
        )

    roster = _load_methods(_METHODS_PATH if methods_path is None else methods_path)
    unknown = sorted(set(document["methods"]) - set(roster))
    if unknown:
        raise RegistrationCheckError(
            f"methods not present in configs/methods.json: {unknown}"
        )

    hidden = any(condition is False for condition in document["query_visibility_conditions"])
    hidden_question_check: dict[str, Any] = {"hidden_condition_present": hidden}
    arm = document.get("kvzip_class_arm")
    if hidden and arm is not None:
        entry = roster.get(arm)
        if entry is None:
            raise RegistrationCheckError(
                f"kvzip_class_arm {arm!r} is not a configs/methods.json entry"
            )
        if entry.get("method_class") != _FENCE_CLASS:
            raise RegistrationCheckError(
                f"kvzip_class_arm {arm!r} has method_class "
                f"{entry.get('method_class')!r}, required {_FENCE_CLASS!r}"
            )
        if arm not in document["methods"]:
            raise RegistrationCheckError(
                f"kvzip_class_arm {arm!r} must appear in the registration's methods list"
            )
        hidden_question_check["kvzip_class_arm"] = arm

    return {
        "registration_id": document["registration_id"],
        "status": status,
        "binding_rule_id": binding.rule_id,
        "binding_status": binding.status,
        "signature_count": len(signatures),
        "method_count": len(document["methods"]),
        "hidden_question_check": hidden_question_check,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate one committed registration record."
    )
    parser.add_argument("registration", help="path to a registration JSON document")
    arguments = parser.parse_args(argv)
    path = Path(arguments.registration)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        evidence = check_registration(document)
    except (OSError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
