"""Filesystem anchors for the measurement suite (code/ <-> siblings).

    measurement/
      code/     drivers, analyzers, figure scripts, tests (this module's directory)
      config/   the task-context thresholds that analyze_task_contexts.py reads (task_context_gates.json)
      data/     the fixed text corpus (data/diverse)
      runs/     raw run material written by the GPU capture scripts (RUNS.md)
      out/      everything the analyzers and figure scripts write (CSV, JSON, SVG/PNG)

Defaults are anchored on ``__file__``, so every script resolves them the same way from any working
directory. Overrides, highest precedence first:

  * global flags, accepted by every script: ``--runs-dir DIR`` and ``--out-root DIR``
    (consumed here, before the script's own argument parser runs);
  * environment variables ``MEASUREMENT_RUNS``, ``MEASUREMENT_OUT``, ``MEASUREMENT_DATA``,
    ``MEASUREMENT_CONFIG``.

``RESULTS`` is the analyzers' name for the output directory; it equals ``OUT``, and a ``results/<file>``
path in a comment or figure label refers to ``out/<file>``. Analyzers that read another
analyzer's output (e.g. absolute_bounds reads dropped_mass_auc.csv) read it from ``OUT``, so RUNS.md gives the order.
"""

from __future__ import annotations

import argparse
import os
import sys


def _take_global_dir_flags() -> "dict[str, str]":
    """Remove ``--runs-dir``/``--out-root`` (and their ``=`` forms) from sys.argv; return their values."""
    if not any(a.split("=", 1)[0] in ("--runs-dir", "--out-root") for a in sys.argv[1:]):
        return {}
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--runs-dir", default=None)
    pre.add_argument("--out-root", default=None)
    known, rest = pre.parse_known_args(sys.argv[1:])
    sys.argv[1:] = rest
    return {k: v for k, v in vars(known).items() if v}


def _dir(flag_value, env_name: str, default: str) -> str:
    value = flag_value or os.environ.get(env_name)
    return os.path.abspath(os.path.expanduser(value)) if value else default


_FLAGS = _take_global_dir_flags()

CODE = os.path.dirname(os.path.abspath(__file__))                          # .../measurement/code
ROOT = os.path.dirname(CODE)                                               # .../measurement
REPO = os.path.dirname(ROOT)                                               # repo root
RUNS = _dir(_FLAGS.get("runs_dir"), "MEASUREMENT_RUNS", os.path.join(ROOT, "runs"))
OUT = _dir(_FLAGS.get("out_root"), "MEASUREMENT_OUT", os.path.join(ROOT, "out"))
DATA = _dir(None, "MEASUREMENT_DATA", os.path.join(ROOT, "data"))
CONFIG = _dir(None, "MEASUREMENT_CONFIG", os.path.join(ROOT, "config"))
RESULTS = OUT                                                              # analyzer outputs (see above)
FIGURES = OUT                                                              # figure outputs


def _script_is_running() -> bool:
    """True when a script in code/ is the main program; importing this module (tests, tools) is not."""
    main_file = getattr(sys.modules.get("__main__"), "__file__", None) or ""
    return bool(main_file) and os.path.dirname(os.path.abspath(main_file)) == CODE


if _script_is_running():                 # analyzers open their default outputs directly under OUT
    try:
        os.makedirs(OUT, exist_ok=True)
    except OSError:
        pass

__all__ = ["CODE", "ROOT", "REPO", "RUNS", "OUT", "DATA", "CONFIG", "RESULTS", "FIGURES"]
