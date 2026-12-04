"""Run selection for the analyzers whose default input is the paper's fixed list of runs.

Those analyzers (enumeration_bracket, ceiling, absolute_bounds, solver_substitution, budget_allocation, document_intervals, win_margin, grouped_query, analyze_task_contexts, deployed_budget_caps, high_budget_anchor) name their runs
explicitly -- never a glob, because runs/heads_diverse reports a grid model's id and would be
mistaken for that model's prose run. Each keeps the paper's list, in the paper's order, as its
default; this module adds two generalizations on top:

* ``present(rows, label)`` drops the rows whose run files are absent under ``paths.RUNS`` (one
  warning per dropped family on stderr), so an analyzer runs on whatever subset has been
  captured. On the paper's runs nothing is dropped and the output is unchanged.
* ``override(specs, defaults)`` replaces the list with ``MODEL=PATH[,PATH...]`` entries, for new
  models or other captures. String fields after the first are filled from the PATHs in order;
  boolean fields (the long-context ``is_large`` flag) are inherited from the default row of the same
  model, else False.
"""

from __future__ import annotations

import os
import sys
from typing import Sequence, Tuple

import paths


def _exists(rel: str) -> bool:
    p = rel if os.path.isabs(rel) else os.path.join(paths.RUNS, rel)
    cands = [p, p + ".gz"] + ([p[:-3]] if p.endswith(".gz") else [])
    return any(os.path.exists(c) for c in cands)


def present(rows: Sequence[tuple], label: str) -> Tuple[tuple, ...]:
    keep = []
    for row in rows:
        missing = [x for x in row[1:] if isinstance(x, str) and not _exists(x)]
        if missing:
            print(f"[{label}] skipping {row[0]}: not under {paths.RUNS}: {', '.join(missing)}",
                  file=sys.stderr)
        else:
            keep.append(tuple(row))
    if not keep:
        raise SystemExit(f"[{label}] none of the default runs exist under {paths.RUNS}; capture "
                         f"them first (RUNS.md) or pass --runs MODEL=PATH")
    return tuple(keep)


def override(specs: Sequence[str], defaults: Sequence[tuple]) -> Tuple[tuple, ...]:
    template = defaults[0]
    by_model = {row[0]: row for row in defaults}
    n_paths = sum(1 for x in template[1:] if not isinstance(x, bool))
    out = []
    for spec in specs:
        model, sep, rest = spec.partition("=")
        parts = [x for x in rest.split(",") if x] if sep else []
        if not model or len(parts) != n_paths:
            raise SystemExit(f"--runs entry {spec!r}: expected MODEL=" +
                             ",".join(["PATH"] * n_paths) + " (paths relative to the runs dir)")
        base, it, row = by_model.get(model), iter(parts), [model]
        for i, proto in enumerate(template[1:], start=1):
            row.append((base[i] if base is not None else False) if isinstance(proto, bool) else next(it))
        out.append(tuple(row))
    return tuple(out)


__all__ = ["present", "override"]
