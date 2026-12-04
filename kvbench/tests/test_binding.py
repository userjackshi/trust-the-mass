from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvbench.runner.binding import (
    APPROVED_STATUS,
    PROPOSED_STATUS,
    BindingError,
    BindingRule,
    apply_binding,
    load_binding,
    ratio_for,
    window_of_budget,
)

_COMMITTED_RULE_ID = "perhead-exact-snapkv-window-v2"


def _rule(
    *,
    ratio_form: str = "exact_kept_plus_half_over_prompt",
    press_parameters: dict | None = None,
) -> BindingRule:
    return BindingRule(
        rule_id="test-only-binding-v1",
        status=PROPOSED_STATUS,
        ratio_form=ratio_form,
        press_parameters=press_parameters or {},
        provenance="test-only fixture values, not a registration",
    )


class _RatioOnlyPress:
    compression_ratio = 0.0


class _HeadRatioPress:
    head_compression_ratio = 0.0


# --------------------------------------------------------------------------- #
# Ratio arithmetic
# --------------------------------------------------------------------------- #


def test_exact_ratio_arithmetic_is_kept_plus_half_over_prompt() -> None:
    rule = _rule()
    assert ratio_for(rule, 8, 100) == 1.0 - 8.5 / 100
    assert ratio_for(rule, 64, 4096) == 1.0 - 64.5 / 4096
    # The pinned ScorerPress keeps int(prompt * (1 - ratio)); the exact form
    # must land the truncation exactly on the budget.
    for kept, prompt in ((8, 9), (8, 100), (64, 4096), (32, 33), (129, 16384)):
        assert int(prompt * (1.0 - ratio_for(rule, kept, prompt))) == kept


def test_global_ratio_form_is_plain_ratio() -> None:
    rule = _rule(ratio_form="global_ratio")
    assert ratio_for(rule, 64, 4096) == 1.0 - 64 / 4096


def test_prompt_not_exceeding_kept_is_refused() -> None:
    rule = _rule()
    with pytest.raises(BindingError, match="must exceed"):
        ratio_for(rule, 8, 8)
    with pytest.raises(BindingError, match="must exceed"):
        ratio_for(rule, 8, 7)
    with pytest.raises(BindingError, match="positive integer"):
        ratio_for(rule, 0, 100)


def test_window_form_values_and_cap() -> None:
    assert window_of_budget(64, 32) == 32
    assert window_of_budget(32, 32) == 16
    assert window_of_budget(8, 32) == 4
    assert window_of_budget(128, 32) == 32  # the cap binds
    assert window_of_budget(1, 32) == 1  # the floor binds


# --------------------------------------------------------------------------- #
# Committed binding document
# --------------------------------------------------------------------------- #


def test_committed_binding_document_loads_and_is_approved() -> None:
    # The committed binding was approved before the paper's runs; its status is the
    # terminal approved value.
    rule = load_binding(_COMMITTED_RULE_ID)
    assert rule.rule_id == _COMMITTED_RULE_ID
    assert rule.status == APPROVED_STATUS
    assert rule.ratio_form == "exact_kept_plus_half_over_prompt"
    assert set(rule.press_parameters) == {"snapkv", "pyramidkv", "critical_snapkv"}
    for registry_id, fields in rule.press_parameters.items():
        assert set(fields) == {"window_size"}, registry_id
        assert fields["window_size"] == {"form": "snapkv_window_of_budget", "cap": 32}
        # kernel_size is deliberately absent: the registry default stays part
        # of the pinned baseline identity.
        assert "kernel_size" not in fields
    assert "SnapKV window rule" in rule.provenance


def _write_document(tmp_path: Path, document: dict) -> Path:
    path = tmp_path / f"{document.get('rule_id', 'broken')}.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _document(**overrides) -> dict:
    document = {
        "rule_id": "test-only-doc-v1",
        "status": PROPOSED_STATUS,
        "ratio_form": "exact_kept_plus_half_over_prompt",
        "press_parameters": {},
        "provenance": "test-only fixture",
    }
    document.update(overrides)
    return document


def test_structurally_invalid_documents_are_refused(tmp_path: Path) -> None:
    _write_document(tmp_path, _document(status="signed_off"))
    with pytest.raises(BindingError, match="status"):
        load_binding("test-only-doc-v1", bindings_dir=tmp_path)

    _write_document(tmp_path, _document(ratio_form="whatever"))
    with pytest.raises(BindingError, match="ratio_form"):
        load_binding("test-only-doc-v1", bindings_dir=tmp_path)

    document = _document()
    del document["provenance"]
    _write_document(tmp_path, document)
    with pytest.raises(BindingError, match="provenance"):
        load_binding("test-only-doc-v1", bindings_dir=tmp_path)

    _write_document(
        tmp_path,
        _document(press_parameters={"snapkv": {"window_size": {"form": "unknown", "cap": 4}}}),
    )
    with pytest.raises(BindingError, match="unknown binding form"):
        load_binding("test-only-doc-v1", bindings_dir=tmp_path)

    with pytest.raises(BindingError, match="does not exist"):
        load_binding("never-committed", bindings_dir=tmp_path)


def test_rule_id_must_match_file_stem(tmp_path: Path) -> None:
    path = tmp_path / "other-name.json"
    path.write_text(json.dumps(_document()), encoding="utf-8")
    with pytest.raises(BindingError, match="file stem"):
        load_binding("other-name", bindings_dir=tmp_path)


def test_approved_status_is_accepted(tmp_path: Path) -> None:
    _write_document(tmp_path, _document(status=APPROVED_STATUS))
    rule = load_binding("test-only-doc-v1", bindings_dir=tmp_path)
    assert rule.status == APPROVED_STATUS


# --------------------------------------------------------------------------- #
# Application to press objects
# --------------------------------------------------------------------------- #


def test_apply_binding_sets_ratio_and_existing_fields_on_real_presses() -> None:
    from kvpress import CriticalKVPress, PyramidKVPress, SnapKVPress

    rule = load_binding(_COMMITTED_RULE_ID)
    snapkv = SnapKVPress()
    evidence = apply_binding(rule, snapkv, "snapkv", 64, 4096)
    assert snapkv.compression_ratio == 1.0 - 64.5 / 4096
    assert snapkv.window_size == 32
    assert snapkv.kernel_size == 5  # untouched registry default
    assert evidence["ratio_attribute"] == "compression_ratio"
    assert evidence["bound_fields"]["window_size"]["value"] == 32

    pyramidkv = PyramidKVPress()
    apply_binding(rule, pyramidkv, "pyramidkv", 8, 100)
    assert pyramidkv.window_size == 4

    critical = CriticalKVPress(SnapKVPress())
    evidence = apply_binding(rule, critical, "critical_snapkv", 32, 4096)
    # The wrapper delegates its ratio and holds the window on the wrapped
    # scorer; the binding must land where the pinned code reads it.
    assert critical.press.compression_ratio == 1.0 - 32.5 / 4096
    assert critical.press.window_size == 16
    assert evidence["bound_fields"]["window_size"]["target"] == "SnapKVPress"


def test_apply_binding_prefers_head_compression_ratio_when_exposed() -> None:
    press = _HeadRatioPress()
    rule = _rule()
    evidence = apply_binding(rule, press, "any", 8, 100)
    assert evidence["ratio_attribute"] == "head_compression_ratio"
    assert press.head_compression_ratio == 1.0 - 8.5 / 100


def test_unknown_press_attribute_is_refused_without_partial_state() -> None:
    press = _RatioOnlyPress()
    rule = _rule(press_parameters={"knorm": {"definitely_absent": 3}})
    with pytest.raises(BindingError, match="definitely_absent"):
        apply_binding(rule, press, "knorm", 8, 100)
    assert not hasattr(press, "definitely_absent")


def test_press_without_any_ratio_attribute_is_refused() -> None:
    class Bare:
        pass

    with pytest.raises(BindingError, match="neither"):
        apply_binding(_rule(), Bare(), "any", 8, 100)
    with pytest.raises(BindingError, match="absent press"):
        apply_binding(_rule(), None, "any", 8, 100)


def test_uncovered_registry_id_binds_ratio_only() -> None:
    press = _RatioOnlyPress()
    evidence = apply_binding(load_binding(_COMMITTED_RULE_ID), press, "knorm", 8, 100)
    assert press.compression_ratio == 1.0 - 8.5 / 100
    assert evidence["bound_fields"] == {}
