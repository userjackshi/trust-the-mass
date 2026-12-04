"""Experiment-file generator: the configuration surface of the bench.

One invocation writes one schema-valid experiment file per
(method, budget, task set or length) cell for one model and one benchmark, into the
model-separated subtree (configs/<benchmark>/<model directory>/...). This is how a whole comparison grid is
configured in minutes while every scientific value stays explicit:

- No scientific default exists here. Sample sizes, budgets, depths, lengths, task
  sets, query visibility, seeds, and the registration file are REQUIRED arguments;
  omitting any of them is an error, never a silent choice (comparison rules are fixed
  before any outcome run).
- Methods come from configs/methods.json by their names ("all" expands
  to every reading-time entry; generation-time and reading-time attachments are
  wired automatically). Unknown names are refused.
- Every produced document is validated with the production validator
  (validate_experiment_spec) before it is written; the registration file's SHA-256
  is computed from its bytes.

Examples (from the repository root; every value shown is a choice, not a default):

  python -B -m kvbench.configs.generate \
      --benchmark ruler --model Qwen/Qwen2.5-7B-Instruct \
      --model-revision <40-hex> --tokenizer Qwen/Qwen2.5-7B-Instruct \
      --tokenizer-revision <40-hex> --dtype bfloat16 \
      --methods all --budgets 64 128 256 \
      --context-lengths 4096 8192 16384 --samples-per-task 500 \
      --max-new-tokens 128 --question-visible false \
      --seeds 11 12 13 14 \
      --registration kvbench/configs/registrations/<file>.json \
      --out-dir kvbench/configs/ruler/qwen2.5-7b-instruct

  python -B -m kvbench.configs.generate \
      --benchmark longbench --model meta-llama/Llama-3.1-8B-Instruct ... \
      --task-sets narrativeqa qasper ... --sample-count 150 ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from kvbench.runner.config import ConfigError, validate_experiment_spec


def _warn(message: str) -> None:
    print(f"WARNING: {message}", file=sys.stderr)

_CONFIG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CONFIG_DIR.parents[1]

LONGBENCH_TASK_SETS = (
    "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique",
    "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum",
    "passage_count", "passage_retrieval_en", "lcc", "repobench-p",
)
RULER_TASK_SETS = (
    "niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
    "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "niah_multiquery",
    "vt", "cwe", "fwe", "qa_1", "qa_2",
)


class GenerateError(ValueError):
    """Raised on any missing, unknown, or invalid generator input."""


def _load_methods() -> dict:
    return json.loads((_CONFIG_DIR / "methods.json").read_text(encoding="utf-8"))[
        "methods"
    ]


def _select_methods(names: list[str]) -> dict:
    roster = _load_methods()
    if names == ["all"]:
        return dict(sorted(roster.items()))
    selected = {}
    for name in names:
        if name not in roster:
            raise GenerateError(
                f"unknown method {name!r}; roster: {sorted(roster)} (see methods.json)"
            )
        selected[name] = roster[name]
    return selected


def _registration_block(path_argument: str) -> dict:
    path = Path(path_argument)
    absolute = path if path.is_absolute() else _REPO_ROOT / path
    if not absolute.is_file():
        raise GenerateError(f"registration file does not exist: {path_argument}")
    relative = absolute.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    payload = absolute.read_bytes()
    _check_registration_record(payload, relative)
    digest = hashlib.sha256(payload).hexdigest()
    return {"id": absolute.stem, "path": relative, "sha256": digest}


def _check_registration_record(payload: bytes, relative: str) -> None:
    """Validate a registration-record file before it is referenced.

    Draft-tolerant: only documents that parse as JSON objects and carry a
    registration_id are records under registration.schema.json (drafts pass,
    structural errors refuse); anything else, including the digest-only test
    fixtures, is referenced by its digest alone.
    """
    from kvbench.runner.registration_check import (
        RegistrationCheckError,
        check_registration,
    )

    try:
        document = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return
    if not isinstance(document, dict) or "registration_id" not in document:
        return
    try:
        check_registration(document)
    except RegistrationCheckError as exc:
        raise GenerateError(f"registration record {relative} is invalid: {exc}") from exc


def _registration_names_sota_arm(path_argument: str) -> bool:
    """Whether the referenced registration record names a query-agnostic SOTA arm.

    A frozen hidden-query GRID must carry a KVzip-class arm. The registration record is the authoritative grid definition, and
    registration_check.py already refuses a hidden-condition record whose kvzip_class_arm
    is not a methods.json query_agnostic_sota present in the record's own methods list. So a
    grid whose registration names such an arm carries the arm even when one generation
    invocation emits none of the SOTA methods itself -- e.g. a generation-time ContourKV
    arm added at a length whose SOTA arms already exist under the parent registration. Non-record registration files
    (digest-only test fixtures) name no arm and leave the per-invocation check in force.
    """
    path = Path(path_argument)
    absolute = path if path.is_absolute() else _REPO_ROOT / path
    try:
        document = json.loads(absolute.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    if not isinstance(document, dict):
        return False
    arm = document.get("kvzip_class_arm")
    if not isinstance(arm, str) or not arm:
        return False
    entry = _load_methods().get(arm)
    return bool(entry) and entry.get("method_class") == "query_agnostic_sota"


def _bool(value: str) -> bool:
    if value.lower() in ("true", "yes", "1"):
        return True
    if value.lower() in ("false", "no", "0"):
        return False
    raise GenerateError(f"expected true or false, got {value!r}")


def _base_document(arguments, registration: dict, method_entry: dict,
                   method_name: str, budget: int) -> dict:
    attachment = method_entry["attachment"]
    return {
        "schema_version": 1,
        "model": {
            "repository_id": arguments.model,
            "revision": arguments.model_revision,
            "tokenizer_repository_id": arguments.tokenizer,
            "tokenizer_revision": arguments.tokenizer_revision,
            "dtype": arguments.dtype,
            "trust_remote_code": False,
        },
        "method": {
            "registry_id": method_entry["registry_id"],
            "attachment": attachment,
            "parameter_schema_id": "registered-empty-v1",
            "parameters": {},
        },
        "budget": {
            "mode": "absolute",
            "unit": "kept_tokens_per_kv_head",
            "kept_tokens_per_kv_head": budget,
            "translation_rule_id": arguments.translation_rule,
        },
        "comparison": {
            "query_visibility": {
                "source": "official_native",
                "question_visible_to_compressor": arguments.question_visible,
            },
            "scoring_rule_id": arguments.scoring_rule,
            "prompt_rule_id": arguments.prompt_rule,
            "answer_length_rule_id": arguments.answer_length_rule,
            "pass_fail_registration_id": registration["id"],
            "pass_fail_registration_sha256": registration["sha256"],
        },
        "generation": {
            "do_sample": False,
            "max_new_tokens": arguments.max_new_tokens,
            "temperature": 1.0,
            "top_p": 1.0,
            "num_beams": 1,
        },
        "seeds": {
            "dataset_sampling": arguments.seeds[0],
            "document_generation": arguments.seeds[1],
            "model_generation": arguments.seeds[2],
            "method": arguments.seeds[3],
        },
        "registrations": [dict(registration)],
        "_method_name": method_name,
    }


def _benchmark_cells(arguments) -> list[dict]:
    if arguments.benchmark == "longbench":
        if not arguments.task_sets:
            raise GenerateError("longbench requires --task-sets (16 sets or a subset)")
        unknown = sorted(set(arguments.task_sets) - set(LONGBENCH_TASK_SETS))
        if unknown:
            _warn(
                f"LongBench task sets {unknown} are not in configs/datasets.json; add "
                "their artifacts there before running these cells"
            )
        if arguments.sample_count is None:
            raise GenerateError("longbench requires --sample-count (or freeze full runs "
                                "by passing the per-set size explicitly)")
        return [
            {
                "name": "longbench",
                "dataset_manifest_key": "longbench_v1",
                "task_set": task_set,
                "sampling": {"mode": "count", "count": arguments.sample_count},
                "_cell": task_set,
            }
            for task_set in arguments.task_sets
        ]
    if arguments.benchmark == "ruler":
        if not arguments.context_lengths:
            raise GenerateError("ruler requires --context-lengths")
        if arguments.samples_per_task is None:
            raise GenerateError("ruler requires --samples-per-task")
        task_sets = list(arguments.task_sets) if arguments.task_sets else list(RULER_TASK_SETS)
        unknown = sorted(set(task_sets) - set(RULER_TASK_SETS))
        if unknown:
            _warn(f"RULER task sets {unknown} are not in the pinned RULER dataset")
        return [
            {
                "name": "ruler",
                "dataset_manifest_key": "ruler",
                "context_length_tokens": length,
                "task_sets": task_sets,
                "samples_per_task": {
                    "mode": "count",
                    "count": arguments.samples_per_task,
                },
                "_cell": f"len{length}",
            }
            for length in arguments.context_lengths
        ]
    if arguments.benchmark == "needle":
        if not arguments.context_lengths:
            raise GenerateError("needle requires --context-lengths")
        if not arguments.depths:
            raise GenerateError("needle requires --depths")
        if arguments.samples_per_cell is None:
            raise GenerateError("needle requires --samples-per-cell")
        return [
            {
                "name": "needle",
                "dataset_manifest_key": "needle_corpus",
                "context_length_tokens": length,
                "depths": list(arguments.depths),
                "samples_per_cell": arguments.samples_per_cell,
                "corpus_split": "train",
                "_cell": f"len{length}",
            }
            for length in arguments.context_lengths
        ]
    raise GenerateError(f"unknown benchmark {arguments.benchmark!r}")


def build_documents(arguments) -> list[tuple[str, dict]]:
    """Build and validate every experiment document; return (file stem, document)."""
    registration = _registration_block(arguments.registration)
    methods = _select_methods(arguments.methods)
    if (
        not arguments.question_visible
        and not any(
            entry.get("method_class") == "query_agnostic_sota"
            for entry in methods.values()
        )
        and not _registration_names_sota_arm(arguments.registration)
    ):
        # The paper's grids carry a KVzip-class arm in every hidden-question grid; that
        # rule binds frozen registrations (runner/registration_check.py). Here it is
        # advice only, so a grid of the user's own choosing always generates.
        _warn(
            "hidden-question grid without a query-agnostic (KVzip-class) arm: the "
            "paper's grids carried one so that every method is compared with a "
            "method that does not need the question"
        )
    documents: list[tuple[str, dict]] = []
    for method_name, entry in methods.items():
        if entry["attachment"] == "generation_time" and arguments.benchmark != "needle":
            continue  # engine-side methods run only where the engine runs (needle)
        for budget in arguments.budgets:
            for benchmark_block in _benchmark_cells(arguments):
                cell = benchmark_block.pop("_cell")
                document = _base_document(
                    arguments, registration, entry, method_name, budget
                )
                document["benchmark"] = benchmark_block
                document.pop("_method_name")
                try:
                    validate_experiment_spec(document)
                except ConfigError as exc:
                    raise GenerateError(
                        f"generated document failed validation "
                        f"({method_name}, s={budget}, {cell}): {exc}"
                    ) from exc
                stem = f"{entry['registry_id']}__s{budget}__{cell}".replace("/", "-")
                documents.append((stem, document))
    return documents


def generate(arguments) -> list[Path]:
    out_dir = Path(arguments.out_dir)
    out_absolute = out_dir if out_dir.is_absolute() else _REPO_ROOT / out_dir
    try:
        out_absolute.resolve().relative_to((_REPO_ROOT / "kvbench" / "configs").resolve())
    except ValueError as exc:
        raise GenerateError("--out-dir must lie inside kvbench/configs") from exc
    written: list[Path] = []
    for stem, document in build_documents(arguments):
        path = out_absolute / f"{stem}.json"
        if path.exists() and not arguments.overwrite:
            raise GenerateError(
                f"refusing to overwrite existing experiment file: {path}"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        written.append(path)
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--benchmark", required=True,
                        choices=("longbench", "ruler", "needle"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--tokenizer-revision", required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--methods", required=True, nargs="+",
                        help='method names from methods.json, or "all"')
    parser.add_argument("--budgets", required=True, nargs="+", type=int)
    parser.add_argument("--translation-rule", required=True,
                        help="the absolute-budget binding rule identifier")
    parser.add_argument("--max-new-tokens", required=True, type=int)
    parser.add_argument("--question-visible", required=True, type=_bool)
    parser.add_argument("--scoring-rule", required=True)
    parser.add_argument("--prompt-rule", required=True)
    parser.add_argument("--answer-length-rule", required=True)
    parser.add_argument("--seeds", required=True, nargs=4, type=int,
                        metavar=("DATASET", "DOCUMENT", "GENERATION", "METHOD"))
    parser.add_argument("--registration", required=True,
                        help="path to the committed pass/fail registration file")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--task-sets", nargs="+", default=None)
    parser.add_argument("--sample-count", type=int, default=None)
    parser.add_argument("--context-lengths", nargs="+", type=int, default=None)
    parser.add_argument("--samples-per-task", type=int, default=None)
    parser.add_argument("--depths", nargs="+", type=float, default=None)
    parser.add_argument("--samples-per-cell", type=int, default=None)
    return parser


def main(argv=None) -> int:
    arguments = build_parser().parse_args(argv)
    for path in generate(arguments):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
