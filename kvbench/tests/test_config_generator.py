from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvbench.configs.generate import (
    GenerateError,
    build_documents,
    build_parser,
)

_REGISTRATION_DIR = (
    Path(__file__).resolve().parents[1] / "configs" / "registrations"
)


@pytest.fixture()
def registration_file():
    _REGISTRATION_DIR.mkdir(parents=True, exist_ok=True)
    path = _REGISTRATION_DIR / "pytest-tmp-registration.json"
    path.write_text('{"test_only_registration": true}\n', encoding="utf-8")
    try:
        yield path
    finally:
        path.unlink()


def _arguments(registration_file: Path, *extra: str):
    return build_parser().parse_args(
        [
            "--benchmark", "ruler",
            "--model", "test-only/model",
            "--model-revision", "1" * 40,
            "--tokenizer", "test-only/tokenizer",
            "--tokenizer-revision", "2" * 40,
            "--dtype", "float32",
            "--methods", "KNorm", "TOVA", "H2O",
            "--budgets", "64", "128",
            "--translation-rule", "test-only-direct-v1",
            "--max-new-tokens", "32",
            "--question-visible", "true",
            "--scoring-rule", "official-harness-scorer-v1",
            "--prompt-rule", "official-harness-prompt-v1",
            "--answer-length-rule", "official-per-row-limits-v1",
            "--seeds", "11", "12", "13", "14",
            "--registration", str(registration_file),
            "--out-dir", "kvbench/configs/ruler/test-only-model",
            "--context-lengths", "4096", "8192",
            "--samples-per-task", "500",
            *extra,
        ]
    )


def test_generates_validated_grid_without_engine_methods_on_ruler(
    registration_file: Path,
) -> None:
    documents = build_documents(_arguments(registration_file))
    # H2O is generation-time and RULER runs through the kvpress pipeline, so the grid is
    # 2 reading-time methods x 2 budgets x 2 lengths = 8 documents.
    assert len(documents) == 8
    stems = {stem for stem, _document in documents}
    assert "knorm__s64__len4096" in stems and "tova__s128__len8192" in stems
    for _stem, document in documents:
        assert document["benchmark"]["task_sets"][:2] == ["niah_single_1", "niah_single_2"]
        assert len(document["benchmark"]["task_sets"]) == 13
        assert document["registrations"][0]["sha256"] == __import__("hashlib").sha256(
            registration_file.read_bytes()
        ).hexdigest()
        assert "_method_name" not in document


def test_unknown_method_and_missing_scientific_value_are_refused(
    registration_file: Path,
) -> None:
    with pytest.raises(GenerateError, match="unknown method"):
        arguments = _arguments(registration_file)
        arguments.methods = ["NotAMethod"]
        build_documents(arguments)
    with pytest.raises(GenerateError, match="samples-per-task"):
        arguments = _arguments(registration_file)
        arguments.samples_per_task = None
        build_documents(arguments)


def test_hidden_query_grid_without_kvzip_class_arm_builds_with_a_warning(
    registration_file: Path, capsys
) -> None:
    """The paper's grids carried a KVzip-class arm; a user's grid need not."""
    arguments = _arguments(registration_file)
    arguments.question_visible = False
    documents = build_documents(arguments)
    assert len(documents) == 8
    assert "KVzip-class" in capsys.readouterr().err


def test_ruler_task_subset_is_generated(registration_file: Path) -> None:
    arguments = _arguments(registration_file, "--task-sets", "niah_single_1", "qa_2")
    for _stem, document in build_documents(arguments):
        assert document["benchmark"]["task_sets"] == ["niah_single_1", "qa_2"]


def test_hidden_query_grid_with_kvzip_class_arm_builds(
    registration_file: Path,
) -> None:
    arguments = _arguments(registration_file)
    arguments.question_visible = False
    arguments.methods = ["KNorm", "TOVA", "KVzip"]
    documents = build_documents(arguments)
    # 3 reading-time methods x 2 budgets x 2 lengths = 12 documents.
    assert len(documents) == 12
    registry_ids = {document["method"]["registry_id"] for _stem, document in documents}
    assert "kvzip" in registry_ids
    for _stem, document in documents:
        visibility = document["comparison"]["query_visibility"]
        assert visibility["question_visible_to_compressor"] is False


def test_hidden_query_grid_defers_sota_fence_to_registration_record_arm(
    registration_file: Path,
) -> None:
    """A decode-time ContourKV sub-grid (generation-time forms) emits
    no SOTA method itself, but its registration names a kvzip_class_arm, so the grid carries
    the KVzip-class arm and the per-invocation check defers to the registration record."""
    registration_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "registration_id": "test-only-addendum-v1",
                "status": "draft",
                "signatures": [],
                "benchmarks": ["ruler", "needle"],
                "models": ["test-only/model"],
                "budgets_kept_tokens_per_kv_head": [64, 128],
                "query_visibility_conditions": [False],
                "sampling_rule_id": "test-only-sampling-v1",
                "translation_rule_id": "perhead-exact-snapkv-window-v2",
                "methods": ["KNorm", "TOVA", "KVzip"],
                "kvzip_class_arm": "KVzip",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    arguments = _arguments(registration_file)
    arguments.question_visible = False
    arguments.methods = ["KNorm", "TOVA"]  # neither is a query-agnostic SOTA method
    documents = build_documents(arguments)
    # 2 reading-time non-SOTA methods x 2 budgets x 2 lengths = 8 documents.
    assert len(documents) == 8
    registry_ids = {document["method"]["registry_id"] for _stem, document in documents}
    assert "kvzip" not in registry_ids
    for _stem, document in documents:
        assert (
            document["comparison"]["query_visibility"]["question_visible_to_compressor"]
            is False
        )


def test_generated_documents_round_trip_as_canonical_json(
    registration_file: Path,
) -> None:
    for _stem, document in build_documents(_arguments(registration_file)):
        payload = json.dumps(document, indent=2, sort_keys=True)
        assert json.loads(payload) == document
