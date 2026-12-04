"""sbatch script emitter for one launched run under a slurm scheduler.

Emits (prints) a complete sbatch script and never submits it: submission stays
a deliberate user action. Nothing about a site is encoded here: partition,
account, virtual environment and paths are arguments, and the ones a cluster does
not need can be left out. The script exports the KVBENCH_* operational variables
it is given and invokes the provider-neutral single-run entry point
(kvbench/launchers/core.py).

    python -B -m kvbench.launchers.slurm \
        --run-config <path> --result-dir <dir> --gpus 1 --time 08:00:00 \
        [--mem <size>] [--partition <name>] [--account <name>] [--venv <dir>] \
        [--data-root <dir>] [--device cuda] \
        [--hf-home <dir>] [--kvpress-source <dir>] > job.sbatch
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


class SlurmEmitError(RuntimeError):
    """Raised when an emitter argument is empty or malformed."""


def _require_nonempty(value: str, name: str) -> str:
    if not value or value != value.strip():
        raise SlurmEmitError(f"--{name} must be a nonempty value without surrounding whitespace")
    return value


def build_script(arguments: argparse.Namespace) -> str:
    """Render the complete sbatch script for one run."""
    for name in ("run_config", "result_dir", "time", "device"):
        _require_nonempty(str(getattr(arguments, name)), name.replace("_", "-"))
    for name in ("partition", "account", "venv", "data_root", "mem"):
        if getattr(arguments, name) is not None:
            _require_nonempty(str(getattr(arguments, name)), name.replace("_", "-"))
    if arguments.gpus < 1:
        raise SlurmEmitError("--gpus must be a positive integer")
    job_name = "kvbench-" + Path(arguments.run_config).stem
    lines = ["#!/bin/bash", f"#SBATCH --job-name={shlex.quote(job_name)}"]
    if arguments.partition is not None:
        lines.append(f"#SBATCH --partition={shlex.quote(arguments.partition)}")
    lines += [
        f"#SBATCH --gres=gpu:{arguments.gpus}",
        f"#SBATCH --time={shlex.quote(arguments.time)}",
    ]
    if arguments.mem is not None:
        lines.append(f"#SBATCH --mem={shlex.quote(arguments.mem)}")
    if arguments.account is not None:
        lines.append(f"#SBATCH --account={shlex.quote(arguments.account)}")
    lines.append("set -euo pipefail")
    if arguments.venv is not None:
        lines.append(f"source {shlex.quote(str(Path(arguments.venv) / 'bin' / 'activate'))}")
    if arguments.data_root is not None:
        lines.append(f"export KVBENCH_DATA_ROOT={shlex.quote(arguments.data_root)}")
    lines.append(f"export KVBENCH_DEVICE={shlex.quote(arguments.device)}")
    if arguments.hf_home is not None:
        lines.append(f"export KVBENCH_HF_HOME={shlex.quote(arguments.hf_home)}")
    if arguments.kvpress_source is not None:
        lines.append(
            f"export KVBENCH_KVPRESS_SOURCE={shlex.quote(arguments.kvpress_source)}"
        )
    lines += [
        "export PYTHONDONTWRITEBYTECODE=1",
        f"cd {shlex.quote(str(_REPO_ROOT))}",
        "exec python -B -m kvbench.launchers.core \\",
        f"    --run-config {shlex.quote(arguments.run_config)} \\",
        f"    --result-dir {shlex.quote(arguments.result_dir)}",
    ]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-config", required=True,
                        help="resolved run-configuration JSON file")
    parser.add_argument("--result-dir", required=True,
                        help="writable staging root for the run folder")
    parser.add_argument("--partition", default=None,
                        help="scheduler partition (omitted from the script when not given)")
    parser.add_argument("--gpus", type=int, default=1, help="gpu count for the job (default 1)")
    parser.add_argument("--time", required=True, help="scheduler time limit")
    parser.add_argument("--mem", default=None,
                        help="host memory for the job, e.g. 96G (omitted when not given)")
    parser.add_argument("--account", default=None,
                        help="scheduler account (omitted from the script when not given)")
    parser.add_argument("--venv", default=None,
                        help="virtual environment directory to activate, if any")
    parser.add_argument("--data-root", default=None,
                        help="exported as KVBENCH_DATA_ROOT when provided")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"),
                        help="exported as KVBENCH_DEVICE (default cuda)")
    parser.add_argument("--hf-home", default=None,
                        help="exported as KVBENCH_HF_HOME when provided")
    parser.add_argument("--kvpress-source", default=None,
                        help="exported as KVBENCH_KVPRESS_SOURCE when provided")
    return parser


def main(argv=None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        script = build_script(arguments)
    except SlurmEmitError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    sys.stdout.write(script)
    return 0


if __name__ == "__main__":
    sys.exit(main())
