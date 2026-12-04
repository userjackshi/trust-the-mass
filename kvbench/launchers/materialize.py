"""Materialize one experiment file into a run-configuration file.

The bridge between the configuration surface and the launcher: it reads an
experiment document (its pinned registration digests verified by
load_committed_experiment), fills the runtime blocks from explicit arguments,
validates the whole payload with the production validator, and writes one
run-configuration JSON for kvbench.launchers.core. Nothing scientific is
chosen here: the translated budget restates the experiment's own budget under
its own translation_rule_id, and every operational value is a required
argument.

Run from the repository root:

    python -B -m kvbench.launchers.materialize \
        --experiment kvbench/configs/<benchmark>/<model>/<file>.json \
        --backend-identifier launcher-harness-v1 \
        --results-store-uri file:///<absolute results path> \
        --out <run config path to write>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kvbench.launchers.refusal import REFUSAL_RESULT_ARTIFACTS, refusal_declaration
from kvbench.runner.config import ConfigError, materialize_run_config

_REPO_ROOT = Path(__file__).resolve().parents[2]

# The result-artifact set is per-benchmark: it is hashed into config identity and enforced
# byte-for-byte by the backend contract (runner/backend.py execute_backend), so it must name
# exactly what the benchmark's backend writes. The kvpress pipeline (ruler, longbench) writes
# the kvpress pipeline CSV family; the NEEDLE engine writes its own jsonl family
# (kvbench/engine/backend.py NeedleBackend.run: cases/predictions/cache_metrics/timing .jsonl
# plus metrics.json and log.txt). config.json is written by the contract for every benchmark
# and log.txt is mandatory (runner/config.py validate_run_config), so both sets carry them.
_WRAPPED_RESULT_ARTIFACTS = ("config.json", "metrics.json", "predictions.csv", "log.txt")
_NEEDLE_RESULT_ARTIFACTS = (
    "config.json",
    "cases.jsonl",
    "predictions.jsonl",
    "cache_metrics.jsonl",
    "metrics.json",
    "timing.jsonl",
    "log.txt",
)
_RESULT_ARTIFACTS_BY_BENCHMARK = {
    "ruler": _WRAPPED_RESULT_ARTIFACTS,
    "longbench": _WRAPPED_RESULT_ARTIFACTS,
    "needle": _NEEDLE_RESULT_ARTIFACTS,
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Materialize an experiment file into a run configuration."
    )
    parser.add_argument("--experiment", required=True,
                        help="repository-relative experiment JSON path (kvbench/configs/...)")
    parser.add_argument("--backend-identifier", required=True,
                        help="backend identifier recorded in the run configuration")
    parser.add_argument("--results-store-uri", required=True,
                        help="durable results store URI (validated, never guessed)")
    parser.add_argument("--out", required=True,
                        help="path that receives the run-configuration JSON")
    arguments = parser.parse_args(argv)
    experiment = json.loads(
        (_REPO_ROOT / arguments.experiment).read_text(encoding="utf-8")
    )
    budget = experiment["budget"]
    benchmark_name = experiment["benchmark"]["name"]
    expected_artifacts = _RESULT_ARTIFACTS_BY_BENCHMARK.get(benchmark_name)
    if expected_artifacts is None:
        print(
            f"REFUSED: no result-artifact set is declared for benchmark {benchmark_name!r}",
            file=sys.stderr,
        )
        return 1
    # A method x model combination the method declares unsupported
    # (configs/methods.json known_unsupported) is materialized to the STRUCTURED REFUSAL artifact
    # set instead of the benchmark's run artifacts; the launcher's RefusalBackend writes exactly
    # this set, so the contract is satisfied and the cell is DONE as an artifact-backed n/a row.
    if refusal_declaration(experiment) is not None:
        expected_artifacts = REFUSAL_RESULT_ARTIFACTS
    try:
        config = materialize_run_config(
            repo_root=_REPO_ROOT,
            experiment_path=arguments.experiment,
            translated_budget={
                "mode": budget["mode"],
                "adapter_id": budget["translation_rule_id"],
                "kept_tokens_per_kv_head": budget["kept_tokens_per_kv_head"],
                "parameters": {},
            },
            backend={"identifier": arguments.backend_identifier, "parameters": {}},
            results_store_uri=arguments.results_store_uri,
            expected_artifacts=list(expected_artifacts),
        )
    except ConfigError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    out = Path(arguments.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n",
                   encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
