"""Provider-neutral single-run launcher.

One resolved run configuration in, one self-contained run folder out, executed through the same execute_backend contract as every gate, so all
observable postconditions hold on a real launch exactly as they do in the CPU
gates. The launcher stages nothing: datasets must already be receipted under
KVBENCH_DATA_ROOT (kvbench/runner/datasets.py), the pinned harness checkout
must verify, and the experiment file on disk must match the run configuration
or validation refuses. Operational inputs come only from the environment
(kvbench/runner/environment.py) and are never hashed into run identity.

Run from the repository root:

    python -B -m kvbench.launchers.core --run-config <path> --result-dir <dir>

--run-config is a resolved run-configuration JSON file (the output of
materialize_run_config saved to disk). --result-dir is the writable staging
root that receives the canonical run folder
<benchmark>/<model>/<method>/<budget>/<confighash>; the launcher creates the
folder, refuses partial debris, and treats an existing completed folder as a no-op. The DONE marker stays absent here: it
belongs to verified durable publication (kvbench/runner/storage.py).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from kvbench.runner.backend import RunRequest, execute_backend
from kvbench.runner.binding import load_binding
from kvbench.runner.environment import resolve_operational
from kvbench.runner.factories import (
    make_dataset_loader,
    make_pipeline_factory,
    make_press_binder,
    make_press_factory,
)
from kvbench.launchers.needle_binding import (
    assemble_needle_backend,
    missing_binding_message,
    resolve_needle_binding,
)
from kvbench.launchers.refusal import RefusalBackend, refusal_declaration
from kvbench.launchers import needle_registration  # noqa: F401  (binds needle-rules-v1)
from kvbench.runner.harness import verify_harness_source
from kvbench.runner.harness_backend import PRODUCTION_RUN_LABEL, HarnessRunBackend
from kvbench.runner.identity import config_hash

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WRAPPED_BENCHMARKS = ("longbench", "ruler")


class LauncherError(RuntimeError):
    """Raised when a launch input is missing, inconsistent, or premature."""


def _load_run_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise LauncherError(f"run configuration file does not exist: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise LauncherError(f"run configuration is not valid JSON: {path}: {exc}") from exc
    if not isinstance(config, dict):
        raise LauncherError(f"run configuration must be a JSON object: {path}")
    return config


def run_folder_relative(config: Mapping[str, Any]) -> Path:
    """The canonical run folder below the staging root."""
    experiment = config["experiment"]
    budget = experiment["budget"]
    budget_part = (
        "keep_all"
        if budget["mode"] == "keep_all"
        else f"s{int(budget['kept_tokens_per_kv_head'])}"
    )
    return Path(
        experiment["benchmark"]["name"],
        experiment["model"]["repository_id"].replace("/", "--"),
        experiment["method"]["registry_id"],
        budget_part,
        config_hash(config),
    )


def _wrapped_backend(config: Mapping[str, Any]) -> HarnessRunBackend:
    experiment = config["experiment"]
    attachment = experiment["method"]["attachment"]
    operational = resolve_operational()
    checkout = Path(
        os.environ.get("KVBENCH_KVPRESS_SOURCE", str(_REPO_ROOT.parent / "kvpress-src"))
    )
    source = verify_harness_source(checkout)
    if attachment == "reading_time":
        press_factory = make_press_factory(source)
        # The committed binding document named by the experiment's translation
        # rule is the only source of the budget-to-press translation; a rule
        # without a committed document refuses here, before any model load.
        binder = make_press_binder(load_binding(experiment["budget"]["translation_rule_id"]))
    elif attachment == "none":
        press_factory = lambda config_in: None  # noqa: E731  (keep-all reference)
        binder = None
    else:
        raise LauncherError(
            "generation-time methods run only on the needle benchmark; "
            "RULER and LongBench cannot attach "
            f"{attachment!r}"
        )
    return HarnessRunBackend(
        pipeline_factory=make_pipeline_factory(operational),
        dataset_loader=make_dataset_loader(operational.data_root),
        press_factory=press_factory,
        harness_source=source,
        run_label=PRODUCTION_RUN_LABEL,
        press_binder=binder,
    )


def _build_backend(config: Mapping[str, Any]):
    """Dispatch on the benchmark name, as the smoke gate (gates/smoke.py) does."""
    experiment = config["experiment"]
    # A method x model combination the method declares unsupported (configs/methods.json
    # known_unsupported) publishes a STRUCTURED REFUSAL instead of running -- decided here, BEFORE
    # any binding resolution, tokenizer, or model load. Keyed purely off the committed declaration;
    # no method logic lives in the launcher, and the config's expected_artifacts (set by the
    # materializer to the refusal set) is what the RefusalBackend writes.
    declaration = refusal_declaration(experiment)
    if declaration is not None:
        return RefusalBackend(
            declaration=declaration,
            method_registry_id=experiment["method"]["registry_id"],
            run_label=PRODUCTION_RUN_LABEL,
        )
    name = experiment["benchmark"]["name"]
    if name in _WRAPPED_BENCHMARKS:
        return _wrapped_backend(config)
    if name == "needle":
        # The needle benchmark runs through the engine backend
        # (kvbench/engine/backend.py). Its six scientific rules (corpus, fact,
        # question, depth, prompt, scoring) are bound by a registration:
        # launchers/needle_registration.py (imported at module top) binds the
        # registered needle-rules-v1 implementations to the rule-id pair the
        # experiment files carry, and the dispatch resolves through the registry, so
        # a foreign or unknown rule pair refuses here -- before any tokenizer or
        # model load.
        binding = resolve_needle_binding(config)
        if binding is None:
            raise LauncherError(missing_binding_message(config))
        return assemble_needle_backend(config, binding, resolve_operational())
    raise LauncherError(f"unknown benchmark name: {name!r}")


def _launch_claim_path(staging_root: Path, config: Mapping[str, Any]) -> Path:
    """The preemption-restart claim file for one run, keyed by config hash.

    It lives in the staging root -- OUTSIDE the canonical result folder -- as a dotfile
    named for the run's config hash. That location is deliberate: the backend contract
    (kvbench/runner/backend.py execute_backend) requires the result folder to be empty
    before execution, scans only the result folder for reserved control artifacts
    (config.json/DONE) and for the expected-artifact set, so nothing inside the result
    folder can be ignored; a claim placed there would break the contract. In the staging
    root the reserved-artifact and expected-artifact checks (both result-folder scoped)
    never see it, and the purity snapshot -- which compares the staging tree outside the
    result folder before and after execution -- sees it UNCHANGED (the launcher writes it
    before execution and the backend never touches it), so it is never a violation.
    """
    return staging_root / f".launch_claim-{config_hash(config)}.json"


def _read_claim_job_id(claim_path: Path) -> str | None:
    """Return the slurm job id recorded in the claim, or None if absent/unreadable."""
    try:
        claim = json.loads(claim_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    job_id = claim.get("slurm_job_id") if isinstance(claim, dict) else None
    return job_id if isinstance(job_id, str) and job_id else None


def _stamp_launch_claim(claim_path: Path, job_id: str) -> None:
    """Record which slurm job owns this run folder, so a requeue of the same job can wipe
    its own partial debris and restart while a foreign job still refuses."""
    claim_path.write_text(
        json.dumps(
            {
                "slurm_job_id": job_id,
                "stamped_at": datetime.now(timezone.utc).isoformat(),
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def launch(run_config_path: Path, staging_root: Path) -> dict[str, Any]:
    """Execute one run; return evidence, or a no-op record for a finished run."""
    config = _load_run_config(run_config_path)
    try:
        relative = run_folder_relative(config)
    except (KeyError, TypeError, ValueError) as exc:
        raise LauncherError(f"run configuration lacks the run-folder fields: {exc}") from exc
    staging_root = staging_root.resolve()
    staging_root.mkdir(parents=True, exist_ok=True)
    result_dir = staging_root / relative
    if (result_dir / "config.json").is_file():
        # Resumability: a finished configuration is a no-op, and a changed
        # configuration hashes to a different folder by construction. This short-circuits
        # before any claim logic, so a completed folder is always a no-op.
        return {
            "status": "already-complete",
            "result_dir": str(result_dir),
            "config_hash": config_hash(config),
        }
    # Preemption-safe restart: a slurm preemption requeues the job under the SAME
    # job id and re-runs the same sbatch script. That relaunch may wipe its OWN partial debris
    # and restart from scratch; foreign or unclaimed debris still refuses (the concurrent-
    # duplicate protection). SLURM_JOB_ID absent == no claim semantics == prior behavior.
    job_id = os.environ.get("SLURM_JOB_ID") or None
    claim_path = _launch_claim_path(staging_root, config)
    requeue_wipe: dict[str, Any] | None = None
    if result_dir.exists() and any(result_dir.iterdir()):
        if job_id is not None and _read_claim_job_id(claim_path) == job_id:
            shutil.rmtree(result_dir)
            requeue_wipe = {"slurm_job_id": job_id, "wiped_result_dir": str(result_dir)}
        else:
            raise LauncherError(
                f"run folder holds partial debris without config.json: {result_dir}; "
                "remove it before relaunching"
            )
    backend = _build_backend(config)
    result_dir.mkdir(parents=True, exist_ok=True)
    if job_id is not None:
        # Stamp the claim before execution (and before execute_backend takes its purity
        # snapshot), so a subsequent requeue of this same job recognizes its own debris.
        _stamp_launch_claim(claim_path, job_id)
    request = RunRequest(config=config, result_dir=result_dir, staging_root=staging_root)
    result = execute_backend(backend, request, repo_root=_REPO_ROOT)
    evidence: dict[str, Any] = {
        "status": "executed",
        "result_dir": str(result.result_dir),
        "config_hash": config_hash(config),
        "metadata": dict(result.metadata),
        "done_marker": "absent until publication verifies",
    }
    if requeue_wipe is not None:
        evidence["requeue_wipe"] = requeue_wipe
    return evidence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-config", required=True,
                        help="resolved run-configuration JSON file")
    parser.add_argument("--result-dir", required=True,
                        help="writable staging root receiving the canonical run folder")
    return parser


def main(argv=None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        evidence = launch(Path(arguments.run_config), Path(arguments.result_dir))
    except LauncherError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
