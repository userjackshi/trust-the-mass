from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvbench.configs.generate import GenerateError, build_documents, build_parser
from kvbench.runner.binding import APPROVED_STATUS, PROPOSED_STATUS
from kvbench.runner.registration_check import (
    RegistrationCheckError,
    check_registration,
)

_REGISTRATION_DIR = (
    Path(__file__).resolve().parents[1] / "configs" / "registrations"
)


def _draft_registration(**overrides) -> dict:
    """Inline test-only draft example; values are fixtures, not registrations."""
    document = {
        "schema_version": 1,
        "registration_id": "test-only-draft-registration-v1",
        "status": "draft",
        "signatures": [],
        "benchmarks": ["ruler", "longbench"],
        "models": ["test-only/model-a", "test-only/model-b"],
        "budgets_kept_tokens_per_kv_head": [64, 128, 256],
        "query_visibility_conditions": [True],
        "sampling_rule_id": "test-only-sampling-rule-v1",
        "translation_rule_id": "perhead-exact-snapkv-window-v2",
        "methods": ["SnapKV", "KNorm", "TOVA"],
    }
    document.update(overrides)
    return document


def _approved_bindings_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "bindings"
    directory.mkdir()
    (directory / "test-only-approved-v1.json").write_text(
        json.dumps(
            {
                "rule_id": "test-only-approved-v1",
                "status": APPROVED_STATUS,
                "ratio_form": "exact_kept_plus_half_over_prompt",
                "press_parameters": {},
                "provenance": "test-only fixture",
            }
        ),
        encoding="utf-8",
    )
    return directory


def _proposed_bindings_dir(tmp_path: Path) -> Path:
    # The committed binding is approved, so the "frozen over a proposed
    # binding is refused" gate needs an inline proposed fixture of its own.
    directory = tmp_path / "bindings"
    directory.mkdir()
    (directory / "test-only-proposed-v1.json").write_text(
        json.dumps(
            {
                "rule_id": "test-only-proposed-v1",
                "status": PROPOSED_STATUS,
                "ratio_form": "exact_kept_plus_half_over_prompt",
                "press_parameters": {},
                "provenance": "test-only fixture",
            }
        ),
        encoding="utf-8",
    )
    return directory


def test_schema_accepts_a_draft_over_the_committed_approved_binding() -> None:
    evidence = check_registration(_draft_registration())
    assert evidence["status"] == "draft"
    assert evidence["binding_rule_id"] == "perhead-exact-snapkv-window-v2"
    assert evidence["binding_status"] == APPROVED_STATUS
    assert evidence["hidden_question_check"] == {"hidden_condition_present": False}


def test_frozen_without_signatures_is_refused(tmp_path: Path) -> None:
    bindings = _approved_bindings_dir(tmp_path)
    document = _draft_registration(
        status="frozen",
        signatures=[],
        translation_rule_id="test-only-approved-v1",
    )
    with pytest.raises(RegistrationCheckError, match="minItems|non-empty|too short"):
        check_registration(document, bindings_dir=bindings)
    document["signatures"] = ["signer-one"]
    with pytest.raises(RegistrationCheckError, match="too short|at least two"):
        check_registration(document, bindings_dir=bindings)


def test_frozen_with_a_proposed_binding_is_refused(tmp_path: Path) -> None:
    bindings = _proposed_bindings_dir(tmp_path)
    document = _draft_registration(
        status="frozen",
        signatures=["signer-one", "signer-two"],
        translation_rule_id="test-only-proposed-v1",
    )
    with pytest.raises(RegistrationCheckError, match="approved"):
        check_registration(document, bindings_dir=bindings)


def test_frozen_with_approved_binding_and_signatures_passes(
    tmp_path: Path,
) -> None:
    bindings = _approved_bindings_dir(tmp_path)
    document = _draft_registration(
        status="frozen",
        signatures=["signer-one", "signer-two"],
        translation_rule_id="test-only-approved-v1",
    )
    evidence = check_registration(document, bindings_dir=bindings)
    assert evidence["status"] == "frozen"
    assert evidence["binding_status"] == APPROVED_STATUS
    assert evidence["signature_count"] == 2


def test_draft_with_hidden_visibility_needs_no_kvzip_arm() -> None:
    document = _draft_registration(query_visibility_conditions=[True, False])
    evidence = check_registration(document)
    assert evidence["hidden_question_check"] == {"hidden_condition_present": True}


def test_frozen_hidden_visibility_without_kvzip_arm_is_refused(tmp_path: Path) -> None:
    bindings = _approved_bindings_dir(tmp_path)
    document = _draft_registration(
        status="frozen",
        signatures=["signer-one", "signer-two"],
        translation_rule_id="test-only-approved-v1",
        query_visibility_conditions=[True, False],
    )
    with pytest.raises(RegistrationCheckError, match="kvzip_class_arm"):
        check_registration(document, bindings_dir=bindings)


def test_hidden_visibility_with_a_kvzip_class_arm_passes() -> None:
    document = _draft_registration(
        query_visibility_conditions=[True, False],
        methods=["SnapKV", "KNorm", "KVzip"],
        kvzip_class_arm="KVzip",
    )
    evidence = check_registration(document)
    assert evidence["hidden_question_check"] == {
        "hidden_condition_present": True,
        "kvzip_class_arm": "KVzip",
    }


def test_unknown_or_wrong_class_fence_method_is_refused() -> None:
    document = _draft_registration(
        query_visibility_conditions=[False],
        methods=["SnapKV", "KNorm"],
        kvzip_class_arm="NotARealMethod",
    )
    with pytest.raises(RegistrationCheckError, match="not a configs/methods.json entry"):
        check_registration(document)
    document["kvzip_class_arm"] = "SnapKV"
    with pytest.raises(RegistrationCheckError, match="method_class"):
        check_registration(document)
    document["kvzip_class_arm"] = "KVzip"
    with pytest.raises(RegistrationCheckError, match="methods list"):
        check_registration(document)


def test_unknown_method_names_are_refused() -> None:
    document = _draft_registration(methods=["SnapKV", "NotARealMethod"])
    with pytest.raises(RegistrationCheckError, match="not present in configs/methods.json"):
        check_registration(document)


def test_missing_binding_document_is_refused_even_for_drafts() -> None:
    document = _draft_registration(translation_rule_id="never-committed-rule")
    with pytest.raises(RegistrationCheckError, match="does not exist"):
        check_registration(document)


def test_unknown_fields_are_refused() -> None:
    document = _draft_registration(surprise_field=1)
    with pytest.raises(RegistrationCheckError, match="surprise_field"):
        check_registration(document)


def test_addendum_block_with_all_composition_fields_validates() -> None:
    """The optional addendum block carries the extended lengths, the
    length-scoped budget addition, per-model applicability, recorded refusals, deferrals, the
    needle-workload binding, and citations -- all backward-compatible optional fields."""
    document = _draft_registration(
        query_visibility_conditions=[False],
        methods=["SnapKV", "KVzip", "ContourKVEngineDocBoundary", "ContourKVEngine"],
        kvzip_class_arm="KVzip",
        addendum={
            "parent_registration_id": "test-only-parent-v1",
            "context_lengths_tokens": [4096, 8192, 16384, 32768],
            "additional_budget_points": [
                {
                    "kept_tokens_per_kv_head": 256,
                    "context_lengths_tokens": [32768],
                    "note": "T=256 at 32k only",
                }
            ],
            "method_applicability": [
                {"method": "ContourKVEngineDocBoundary", "models": ["test-only/model-a", "test-only/model-b"]},
                {"method": "SnapKV", "models": ["test-only/model-a"], "note": "example"},
            ],
            "recorded_refusals": [
                {"method": "KVzip", "models": ["test-only/model-b"], "reason": "no upstream scorer"}
            ],
            "deferrals": [
                {"scope": "H2O", "reason": "attentions infeasible", "recovery_path": "streaming rewrite"}
            ],
            "needle_workload_registration_id": "needle-rules-v1",
            "citations": ["test-only citation"],
        },
    )
    evidence = check_registration(document)
    assert evidence["status"] == "draft"
    assert evidence["method_count"] == 4


def test_addendum_unknown_subfield_is_refused() -> None:
    document = _draft_registration(addendum={"surprise_subfield": 1})
    with pytest.raises(RegistrationCheckError, match="surprise_subfield"):
        check_registration(document)


# --------------------------------------------------------------------------- #
# Generator wiring
# --------------------------------------------------------------------------- #


@pytest.fixture()
def _registration_path():
    _REGISTRATION_DIR.mkdir(parents=True, exist_ok=True)
    path = _REGISTRATION_DIR / "pytest-tmp-registration-check.json"
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def _generator_arguments(registration_file: Path):
    return build_parser().parse_args(
        [
            "--benchmark", "ruler",
            "--model", "test-only/model",
            "--model-revision", "1" * 40,
            "--tokenizer", "test-only/tokenizer",
            "--tokenizer-revision", "2" * 40,
            "--dtype", "float32",
            "--methods", "KNorm",
            "--budgets", "64",
            "--translation-rule", "test-only-direct-v1",
            "--max-new-tokens", "32",
            "--question-visible", "true",
            "--scoring-rule", "official-harness-scorer-v1",
            "--prompt-rule", "official-harness-prompt-v1",
            "--answer-length-rule", "official-per-row-limits-v1",
            "--seeds", "11", "12", "13", "14",
            "--registration", str(registration_file),
            "--out-dir", "kvbench/configs/ruler/test-only-model",
            "--context-lengths", "4096",
            "--samples-per-task", "500",
        ]
    )


def test_generator_accepts_a_digest_only_test_fixture(
    _registration_path: Path,
) -> None:
    _registration_path.write_text('{"test_only_registration": true}\n', encoding="utf-8")
    documents = build_documents(_generator_arguments(_registration_path))
    assert len(documents) == 1


def test_generator_accepts_a_valid_draft_registration_record(
    _registration_path: Path,
) -> None:
    _registration_path.write_text(
        json.dumps(_draft_registration()) + "\n", encoding="utf-8"
    )
    documents = build_documents(_generator_arguments(_registration_path))
    assert len(documents) == 1


def test_generator_refuses_a_structurally_invalid_registration_record(
    _registration_path: Path,
) -> None:
    document = _draft_registration()
    del document["sampling_rule_id"]
    _registration_path.write_text(json.dumps(document) + "\n", encoding="utf-8")
    with pytest.raises(GenerateError, match="registration record"):
        build_documents(_generator_arguments(_registration_path))
