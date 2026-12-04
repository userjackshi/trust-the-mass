"""Budget-to-press binding seam.

The bench budget unit is absolute kept tokens per KV head; every kvpress press
takes a compression ratio and, for some presses, constructor fields such as the
observation window. The translation between the two is scientific, so it never
lives in code: it lives in a committed binding document under
configs/bindings/<rule_id>.json, marked proposed until it is approved before
the runs it governs. This module loads and validates
those documents and applies one to one unmodified registry press object per
context, setting only attributes the press already exposes (parameterization
only; the unmodified-kvpress rule stays intact).

Document shape (strict, no unknown fields):
    rule_id            matches the file stem
    status             proposed
                       or approved
    ratio_form         exact_kept_plus_half_over_prompt or global_ratio
    press_parameters   registry_id -> {field: scalar or
                       {"form": "snapkv_window_of_budget", "cap": <int>}}
    provenance         nonempty string recording where the values come from
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
_BINDINGS_DIR = _CONFIG_DIR / "bindings"

PROPOSED_STATUS = "proposed"
APPROVED_STATUS = "approved"
_STATUSES = (PROPOSED_STATUS, APPROVED_STATUS)
_RATIO_FORMS = ("exact_kept_plus_half_over_prompt", "global_ratio")
_WINDOW_FORM = "snapkv_window_of_budget"


class BindingError(ValueError):
    """Raised when a binding document or its application is invalid."""


@dataclass(frozen=True)
class BindingRule:
    """One validated committed budget-to-press binding document."""

    rule_id: str
    status: str
    ratio_form: str
    press_parameters: Mapping[str, Mapping[str, Any]]
    provenance: str


def _require_nonempty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise BindingError(f"{label} must be a nonempty string without surrounding whitespace")
    return value


def _validated_field_value(value: Any, label: str) -> Any:
    if isinstance(value, Mapping):
        if set(value) != {"form", "cap"}:
            raise BindingError(f"{label}: a form value carries exactly 'form' and 'cap'")
        if value["form"] != _WINDOW_FORM:
            raise BindingError(f"{label}: unknown binding form {value['form']!r}")
        cap = value["cap"]
        if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
            raise BindingError(f"{label}: form cap must be a positive integer")
        return value
    if isinstance(value, bool) or isinstance(value, (int, float, str)):
        return value
    raise BindingError(f"{label}: field value must be a JSON scalar or a named form object")


def _validated_document(document: Any, label: str) -> BindingRule:
    if not isinstance(document, Mapping):
        raise BindingError(f"{label}: binding document must be a JSON object")
    expected_keys = {"rule_id", "status", "ratio_form", "press_parameters", "provenance"}
    if set(document) != expected_keys:
        missing = sorted(expected_keys - set(document))
        unknown = sorted(set(document) - expected_keys)
        detail = f"missing {missing}" if missing else f"unknown {unknown}"
        raise BindingError(f"{label}: binding document fields are invalid ({detail})")
    rule_id = _require_nonempty_string(document["rule_id"], f"{label}: rule_id")
    status = document["status"]
    if status not in _STATUSES:
        raise BindingError(f"{label}: status must be one of {list(_STATUSES)}, got {status!r}")
    ratio_form = document["ratio_form"]
    if ratio_form not in _RATIO_FORMS:
        raise BindingError(
            f"{label}: ratio_form must be one of {list(_RATIO_FORMS)}, got {ratio_form!r}"
        )
    press_parameters = document["press_parameters"]
    if not isinstance(press_parameters, Mapping):
        raise BindingError(f"{label}: press_parameters must be an object")
    validated: dict[str, dict[str, Any]] = {}
    for registry_id, fields in press_parameters.items():
        _require_nonempty_string(registry_id, f"{label}: press_parameters key")
        if not isinstance(fields, Mapping):
            raise BindingError(f"{label}: press_parameters[{registry_id!r}] must be an object")
        entry: dict[str, Any] = {}
        for field_name, field_value in fields.items():
            _require_nonempty_string(
                field_name, f"{label}: press_parameters[{registry_id!r}] field name"
            )
            entry[field_name] = _validated_field_value(
                field_value, f"{label}: press_parameters[{registry_id!r}][{field_name!r}]"
            )
        validated[registry_id] = entry
    provenance = _require_nonempty_string(document["provenance"], f"{label}: provenance")
    return BindingRule(
        rule_id=rule_id,
        status=status,
        ratio_form=ratio_form,
        press_parameters=validated,
        provenance=provenance,
    )


def load_binding(rule_id: str, *, bindings_dir: Path | None = None) -> BindingRule:
    """Load and validate one committed binding document by its rule identifier."""
    _require_nonempty_string(rule_id, "rule_id")
    directory = _BINDINGS_DIR if bindings_dir is None else Path(bindings_dir)
    path = directory / f"{rule_id}.json"
    if not path.is_file():
        raise BindingError(f"binding document does not exist: {path}")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise BindingError(f"binding document is not valid JSON: {path}: {exc}") from exc
    rule = _validated_document(document, str(path))
    if rule.rule_id != rule_id:
        raise BindingError(
            f"binding document rule_id {rule.rule_id!r} disagrees with its file stem {rule_id!r}"
        )
    return rule


def window_of_budget(kept_per_head: int, cap: int) -> int:
    """The committed precedent observation-window form: w(s) = max(1, min(cap, s // 2))."""
    if not isinstance(kept_per_head, int) or isinstance(kept_per_head, bool) or kept_per_head < 1:
        raise BindingError("kept_per_head must be a positive integer")
    if not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
        raise BindingError("window cap must be a positive integer")
    return max(1, min(cap, kept_per_head // 2))


def ratio_for(rule: BindingRule, kept_per_head: int, prompt_tokens: int) -> float:
    """Translate the absolute per-head budget into the press compression ratio."""
    if not isinstance(kept_per_head, int) or isinstance(kept_per_head, bool) or kept_per_head < 1:
        raise BindingError("kept_per_head must be a positive integer")
    if not isinstance(prompt_tokens, int) or isinstance(prompt_tokens, bool) or prompt_tokens < 1:
        raise BindingError("prompt_tokens must be a positive integer")
    if prompt_tokens <= kept_per_head:
        raise BindingError(
            f"prompt_tokens ({prompt_tokens}) must exceed kept_per_head ({kept_per_head}); "
            "a budget at or above the prompt length is a keep-all run, not a compression"
        )
    if rule.ratio_form == "exact_kept_plus_half_over_prompt":
        # The pinned ScorerPress keeps int(prompt * (1 - ratio)) tokens, so this
        # form makes the truncation land exactly on kept_per_head:
        # int(prompt * (kept + 0.5) / prompt) = kept for every prompt > kept.
        return 1.0 - (kept_per_head + 0.5) / prompt_tokens
    if rule.ratio_form == "global_ratio":
        return 1.0 - kept_per_head / prompt_tokens
    raise BindingError(f"unimplemented ratio_form: {rule.ratio_form!r}")


def _resolve_field_target(press: Any, field_name: str) -> Any:
    """Find the object that already carries a bound constructor field.

    The pinned registry composes some presses as unmodified wrappers exposing
    their wrapped scorer at `.press` (CriticalKVPress, AdaKVPress); a field like
    window_size lives on the inner scorer there. Setting a field the object does
    not already carry would silently create a dead attribute, so absence on the
    whole chain is a refusal, never a setattr.
    """
    target = press
    seen: set[int] = set()
    while id(target) not in seen:
        seen.add(id(target))
        if hasattr(target, field_name):
            return target
        target = getattr(target, "press", None)
        if target is None:
            break
    raise BindingError(
        f"press object {type(press).__name__} does not expose bound field {field_name!r}; "
        "the binding may only parameterize existing unmodified-kvpress attributes"
    )


def apply_binding(
    rule: BindingRule,
    press: Any,
    registry_id: str,
    kept_per_head: int,
    prompt_tokens: int,
) -> dict[str, Any]:
    """Apply one binding to one unmodified press object; return evidence."""
    _require_nonempty_string(registry_id, "registry_id")
    if press is None:
        raise BindingError("cannot bind a budget to an absent press object")
    ratio = ratio_for(rule, kept_per_head, prompt_tokens)
    # Mirror runner/harness.py official_press: a press exposing a head
    # compression ratio (the DuoAttention convention, whose compression_ratio
    # is a post-forward property) is configured through that attribute.
    if hasattr(press, "head_compression_ratio"):
        ratio_attribute = "head_compression_ratio"
    elif hasattr(press, "compression_ratio"):
        ratio_attribute = "compression_ratio"
    else:
        raise BindingError(
            f"press object {type(press).__name__} exposes neither compression_ratio "
            "nor head_compression_ratio"
        )
    setattr(press, ratio_attribute, ratio)
    bound_fields: dict[str, dict[str, Any]] = {}
    for field_name, field_value in rule.press_parameters.get(registry_id, {}).items():
        if isinstance(field_value, Mapping):
            resolved = window_of_budget(kept_per_head, field_value["cap"])
        else:
            resolved = field_value
        target = _resolve_field_target(press, field_name)
        setattr(target, field_name, resolved)
        bound_fields[field_name] = {
            "target": type(target).__name__,
            "value": resolved,
        }
    return {
        "rule_id": rule.rule_id,
        "ratio_form": rule.ratio_form,
        "registry_id": registry_id,
        "kept_tokens_per_kv_head": kept_per_head,
        "prompt_tokens": prompt_tokens,
        "ratio_attribute": ratio_attribute,
        "ratio": ratio,
        "bound_fields": bound_fields,
    }
