"""Cache bytes of the CompressKV press against uniform eviction at the same budget.

The rule: realized bytes must equal the byte total of uniform eviction at the same s, since
CompressKV's per-layer budgets sum to s * n_layers by construction.

Reads the meter_cache_bytes.py rows for the CompressKV press and checks, per
(model, condition, context, budget):

    sum_l realized_tokens_l  ==  s * n_layers
    sum_l realized_bytes_l   ==  s * n_layers * (bytes per token per layer)

where the per-token byte rate comes from that context's own dense row, so the
comparison is against the measured cache geometry rather than an assumed one.

One documented regime is NOT a violation and is counted separately: upstream's own early
return (snapkv_utils.py:53-54) leaves a layer UNCOMPRESSED when the context is shorter than
that layer's budget, so a context shorter than max(budget) realizes MORE than s * n_layers
by upstream's own rule. Those rows are reported as `early_return_regime`, with the exact
excess, and never silently folded into the pass count.

Input: ../cache_bytes/<model>__compresskv.jsonl, written by
``meter_cache_bytes.py --model <model> --arms dense,compresskv_port --tag compresskv``.

    KVBENCH_COMPRESSKV_SRC=/path/to/CompressKV python -B \
        kvbench/analysis/compresskv_eval/cache_bytes_check.py
Writes results/cache_bytes_check.json next to this file.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
TREE = Path(os.environ.get("KVBENCH_TREE", _HERE.parents[2]))
METERING = _HERE.parent / "cache_bytes"
ARM = "compresskv_port"
MODEL_REPOS = {
    "llama-3.1-8b-instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
}


def main() -> int:
    sys.path.insert(0, str(TREE))
    from kvbench.presses.compresskv_port import layer_budgets, load_calibration

    budgets_by = {}
    for model, repo in MODEL_REPOS.items():
        calibration = load_calibration(repo)  # scores/ of $KVBENCH_COMPRESSKV_SRC
        for s in (32, 128):
            budgets_by[(model, s)] = layer_budgets(s, calibration)

    rows: list[dict] = []
    for model in MODEL_REPOS:
        path = METERING / f"{model}__compresskv.jsonl"
        if not path.is_file():
            print(f"MISSING {path}")
            continue
        with path.open() as handle:
            for line in handle:
                rows.append(json.loads(line))

    dense = {
        (r["model"], r["bench"], r["condition"], r["context_index"]): r
        for r in rows
        if r["method"] == "dense"
    }
    checks: list[dict] = []
    for row in rows:
        if row["method"] != ARM:
            continue
        model, s = row["model"], int(row["budget"])
        budgets = budgets_by[(model, s)]
        n_layers = len(budgets)
        anchor = dense[(model, row["bench"], row["condition"], row["context_index"])]
        # measured per-layer bytes per token, from this context's own dense row
        rate = sum(
            (layer["key_bytes"] + layer["value_bytes"]) / layer["tokens"]
            for layer in anchor["layers"]
        ) / n_layers
        expected_tokens = s * n_layers
        realized_tokens = int(sum(row["tokens_per_layer"]))
        expected_bytes = int(round(expected_tokens * rate))
        realized_bytes = int(row["total_bytes"])
        ctx = int(row["context_tokens"])
        early = ctx < max(budgets)
        per_layer_expected = [min(int(b), ctx) for b in budgets]
        shape_exact = list(row["tokens_per_layer"]) == per_layer_expected
        checks.append(
            {
                "model": model,
                "bench": row["bench"],
                "condition": row["condition"],
                "task": row["task"],
                "context_index": row["context_index"],
                "context_tokens": ctx,
                "budget_s": s,
                "n_layers": n_layers,
                "expected_tokens": expected_tokens,
                "realized_tokens": realized_tokens,
                "token_delta": realized_tokens - expected_tokens,
                "expected_bytes": expected_bytes,
                "realized_bytes": realized_bytes,
                "byte_delta": realized_bytes - expected_bytes,
                "dense_bytes": int(anchor["total_bytes"]),
                "per_layer_shape_matches_upstream_budgets": shape_exact,
                "early_return_regime": early,
                "violation": (not early)
                and (realized_tokens != expected_tokens or realized_bytes != expected_bytes),
            }
        )

    checked = len(checks)
    early = sum(1 for c in checks if c["early_return_regime"])
    violations = [c for c in checks if c["violation"]]
    shape_bad = [c for c in checks if not c["per_layer_shape_matches_upstream_budgets"]]

    print("=" * 78)
    print("COMPRESSKV CACHE BYTES -- rule: realized bytes ==")
    print("uniform-eviction byte total at the same s (s * n_layers tokens per KV head)")
    print("=" * 78)
    print(f"rows checked                         : {checked}")
    print(f"rows in upstream's early-return regime: {early}")
    print(f"VIOLATIONS                           : {len(violations)}")
    print(f"per-layer shape != upstream budgets  : {len(shape_bad)}")
    print("")
    by_cell: dict[tuple, list] = {}
    for check in checks:
        by_cell.setdefault((check["model"], check["bench"], check["budget_s"]), []).append(check)
    print(
        "%-22s %-10s %-4s %5s  %-22s %-22s %s"
        % ("model", "bench", "s", "rows", "realized/expected tokens", "realized/expected bytes", "max|delta|")
    )
    for key in sorted(by_cell):
        group = by_cell[key]
        tok = {(c["realized_tokens"], c["expected_tokens"]) for c in group}
        byt = {(c["realized_bytes"], c["expected_bytes"]) for c in group}
        print(
            "%-22s %-10s %-4d %5d  %-22s %-22s %d"
            % (
                key[0],
                key[1],
                key[2],
                len(group),
                "/".join(str(x) for x in sorted(tok)[0]) if len(tok) == 1 else f"{len(tok)} distinct",
                "/".join(str(x) for x in sorted(byt)[0]) if len(byt) == 1 else f"{len(byt)} distinct",
                max(abs(c["byte_delta"]) for c in group),
            )
        )
    if violations:
        print("")
        print("VIOLATION ROWS:")
        for check in violations:
            print("  " + json.dumps(check, sort_keys=True))
    print("")
    print("VERDICT: %s" % ("PASS -- no violations" if not violations and not shape_bad else "FAIL"))
    out = _HERE / "results" / "cache_bytes_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "rule": "realized bytes == uniform-eviction byte total at the same s",
                "rows_checked": checked,
                "early_return_regime_rows": early,
                "violations": violations,
                "shape_mismatches": shape_bad,
                "checks": checks,
                "verdict": "PASS" if not violations and not shape_bad else "FAIL",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print("results -> %s" % out)
    return 0 if not violations and not shape_bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
