"""Test-only configuration factories with intentionally non-registration values."""

from __future__ import annotations

from copy import deepcopy

LONG_TASKS = (
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "gov_report",
    "qmsum",
    "multi_news",
    "trec",
    "triviaqa",
    "samsum",
    "passage_count",
    "passage_retrieval_en",
    "lcc",
    "repobench-p",
)

RULER_TASKS = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
)


def experiment_spec(
    benchmark_name: str = "longbench",
    *,
    registration_id: str = "test-only-pass-v1",
    registration_path: str = "kvbench/configs/registrations/test-only.json",
    registration_sha256: str | None = None,
) -> dict:
    """Return a complete schema fixture whose values are not registrations."""
    benchmark: dict
    if benchmark_name == "longbench":
        benchmark = {
            "name": "longbench",
            "dataset_manifest_key": "longbench_v1",
            "task_set": LONG_TASKS[0],
            "sampling": {"mode": "count", "count": 3},
        }
    elif benchmark_name == "ruler":
        benchmark = {
            "name": "ruler",
            "dataset_manifest_key": "ruler",
            "context_length_tokens": 4096,
            "task_sets": list(RULER_TASKS),
            "samples_per_task": {"mode": "count", "count": 2},
        }
    elif benchmark_name == "needle":
        benchmark = {
            "name": "needle",
            "dataset_manifest_key": "needle_corpus",
            "context_length_tokens": 4096,
            "depths": [0.17, 0.83],
            "samples_per_cell": 2,
            "corpus_split": "train",
        }
    else:
        raise ValueError(f"unknown test benchmark: {benchmark_name}")

    resolved_registration_sha256 = registration_sha256 or "4" * 64
    return {
        "schema_version": 1,
        "benchmark": benchmark,
        "model": {
            "repository_id": "test-only/model",
            "revision": "1" * 40,
            "tokenizer_repository_id": "test-only/tokenizer",
            "tokenizer_revision": "2" * 40,
            "dtype": "float32",
            "trust_remote_code": False,
        },
        "method": {
            "registry_id": "test-only-method",
            "attachment": "reading_time",
            "parameter_schema_id": "test-only-empty-v1",
            "parameters": {},
        },
        "budget": {
            "mode": "absolute",
            "unit": "kept_tokens_per_kv_head",
            "kept_tokens_per_kv_head": 17,
            "translation_rule_id": "test-only-direct-v1",
        },
        "comparison": {
            "query_visibility": {
                "source": "official_native",
                "question_visible_to_compressor": False,
            },
            "scoring_rule_id": "test-only-score-v1",
            "prompt_rule_id": "test-only-prompt-v1",
            "answer_length_rule_id": "test-only-answer-v1",
            "pass_fail_registration_id": registration_id,
            "pass_fail_registration_sha256": resolved_registration_sha256,
        },
        "generation": {
            "do_sample": False,
            "max_new_tokens": 7,
            "temperature": 1.0,
            "top_p": 1.0,
            "num_beams": 1,
        },
        "seeds": {
            "dataset_sampling": 101,
            "document_generation": 102,
            "model_generation": 103,
            "method": 104,
        },
        "registrations": [
            {
                "id": registration_id,
                "path": registration_path,
                "sha256": resolved_registration_sha256,
            }
        ],
    }


def dataset_entry(key: str = "longbench_v1") -> dict:
    """Return a copied dataset-manifest entry for materialization tests."""
    entries = {
        "longbench_v1": {
            "repository_id": "test-only/dataset",
            "revision": "5" * 40,
            "artifacts": [
                {
                    "path": "task/test.parquet",
                    "sha256": "6" * 64,
                    "size_bytes": 123,
                }
            ],
        },
        "ruler": {
            "repository_id": "test-only/dataset",
            "revision": "5" * 40,
            "artifacts": [
                {
                    "path": "4096/test.parquet",
                    "sha256": "6" * 64,
                    "size_bytes": 123,
                }
            ],
        },
        "needle_corpus": {
            "repository_id": "test-only/dataset",
            "revision": "5" * 40,
            "artifacts": [
                {
                    "path": "data/train.parquet",
                    "sha256": "6" * 64,
                    "size_bytes": 123,
                }
            ],
        },
    }
    return deepcopy(entries[key])


def version_manifest() -> dict:
    """Return a minimal copied manifest for materialization tests."""
    return {
        "schema_version": 1,
        "python": {"implementation": "CPython", "version": "3.12.6"},
        "direct_packages": {"kvpress": "0.5.4", "numpy": "2.5.0"},
        "tools": {"uv": "0.11.13"},
        "kvpress_source": {
            "release": "v0.5.4",
            "commit": "6d965557a5b9f0201a2301b23c454473dd681d0d",
            "distribution_sha256": "7" * 64,
        },
        "lockfile": {"path": "kvbench/requirements.lock", "sha256": "8" * 64},
    }


def resolved_run_config() -> dict:
    """Return a complete test-only resolved run configuration."""
    return {
        "schema_version": 1,
        "experiment": experiment_spec(),
        "experiment_source": {
            "path": "kvbench/configs/longbench/test-only.json",
            "sha256": "9" * 64,
        },
        "dataset": dataset_entry(),
        "versions": version_manifest(),
        "translated_budget": {
            "mode": "absolute",
            "adapter_id": "test-only-direct-v1",
            "kept_tokens_per_kv_head": 17,
            "parameters": {},
        },
        "source": {
            "commit": "a" * 40,
            "dirty": True,
            "content_sha256": "b" * 64,
        },
        "backend": {"identifier": "test-only-local", "parameters": {}},
        "results_store_uri": "durable://test-results/root",
        "expected_artifacts": ["config.json", "log.txt"],
    }
