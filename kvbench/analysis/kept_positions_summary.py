"""Summarize the kept-position JSONLs of kept_positions.py.

    python -B kvbench/analysis/kept_positions_summary.py --model qwen3-8b

Prints, per (arm, condition, budget): the recency fractions, the positional decile
profile, the answer-span coverage, and the pairwise jaccard matrix; then a FINDINGS
block contrasting compactor against contourkv_enforced -- where their keeps differ
positionally, who covers the RULER answer spans at 4096 vs 16384, and how much of the
identical byte budget each spends inside the recency window.

Aggregation: every statistic is a mean over CONTEXTS (the resampling unit), reported
with a percentile bootstrap 95% interval over contexts when at least three are present.
Statistic reductions are the probe's own (kept_positions.py header): recency and
decile are per-(layer, KV head) means; answer coverage is the per-layer union.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "kept_positions"
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20260728
CONDITION_ORDER = ("len4096", "len8192", "len16384", "len32768")


def load_rows(paths: list[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in paths:
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def boot_ci(values: list[float]) -> tuple[float, float, float, int]:
    """(mean, lo, hi, n) with a percentile bootstrap over the context axis."""
    array = np.asarray([v for v in values if v is not None], dtype=np.float64)
    if array.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mean = float(array.mean())
    if array.size < 3:
        return mean, float("nan"), float("nan"), int(array.size)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, array.size, size=(BOOTSTRAP_RESAMPLES, array.size))
    means = array[draws].mean(axis=1)
    return mean, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), int(array.size)


def fmt(values: list[float], scale: float = 1.0, digits: int = 1, width: int = 18) -> str:
    """Fixed-width 'mean [lo,hi]' cell so the tables stay aligned."""
    mean, lo, hi, n = boot_ci(values)
    if n == 0:
        text = "--"
    elif n < 3:
        text = f"{mean * scale:.{digits}f} (n<3)"
    else:
        text = f"{mean * scale:.{digits}f} [{lo * scale:.{digits}f},{hi * scale:.{digits}f}]"
    return text.rjust(width)


def condition_key(name: str) -> tuple:
    return (CONDITION_ORDER.index(name) if name in CONDITION_ORDER else 99, name)


def group(rows: list[dict], *keys) -> dict:
    buckets: dict = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in keys)].append(row)
    return buckets


def series(rows: list[dict], field: str) -> list[float]:
    return [row[field] for row in rows if row.get(field) is not None]


def deciles(rows: list[dict], field: str = "decile_profile") -> np.ndarray | None:
    stacks = [row[field] for row in rows if row.get(field)]
    if not stacks:
        return None
    return np.asarray(stacks, dtype=np.float64).mean(axis=0)


def bar(fraction: float, width: int = 12) -> str:
    filled = int(round(min(max(fraction, 0.0), 1.0) * width))
    return "#" * filled + "." * (width - filled)


# --------------------------------------------------------------------------- #


def print_inventory(rows: list[dict]) -> None:
    models = sorted({r["model"] for r in rows})
    conditions = sorted({r["condition"] for r in rows}, key=condition_key)
    budgets = sorted({r["budget"] for r in rows})
    arms = sorted({r["method"] for r in rows})
    tasks = sorted({r["task"] for r in rows})
    contexts = sorted({(r["condition"], r["context_index"]) for r in rows})
    print("=" * 96)
    print("SELECTION-ANATOMY PROBE")
    print("=" * 96)
    print(f"models      : {', '.join(models)}")
    print(f"conditions  : {', '.join(conditions)}")
    print(f"budgets     : {', '.join(str(b) for b in budgets)}")
    print(f"arms        : {', '.join(arms)}")
    print(f"contexts    : {len(contexts)} ({len(contexts) // max(len(conditions), 1)} per condition)")
    print(f"tasks       : {', '.join(tasks)}")
    print(f"rows        : {len(rows)}")
    verbatim = {r["task"] for r in rows if r.get("answer_tokens")}
    print(f"answer-span : {', '.join(sorted(verbatim)) if verbatim else '(none)'}")


def print_anatomy(rows: list[dict], arms: list[str]) -> None:
    print()
    print("-" * 96)
    print("SELECTION ANATOMY  (mean over contexts [95% bootstrap CI]; % of the physical budget)")
    print("  last16/last64 = share of each cell's kept slots inside the final 16/64 context tokens")
    print("  uniq/s        = distinct positions kept per layer / per-head budget (1 = every KV head")
    print("                  keeps the same positions, n_kv = the heads keep disjoint positions)")
    print("-" * 96)
    header = (
        f"{'condition':>10} {'s':>4} {'arm':>22} {'ctx tok':>8} "
        f"{'last16 %':>18} {'last64 %':>18} {'uniq/s':>8}"
    )
    print(header)
    for (condition, budget), bucket in sorted(
        group(rows, "condition", "budget").items(), key=lambda kv: (condition_key(kv[0][0]), kv[0][1])
    ):
        for arm in arms:
            arm_rows = [r for r in bucket if r["method"] == arm]
            if not arm_rows:
                continue
            tokens = int(np.mean([r["context_tokens"] for r in arm_rows]))
            print(
                f"{condition:>10} {budget:>4} {arm:>22} {tokens:>8} "
                f"{fmt(series(arm_rows, 'recency16_mean'), 100.0)} "
                f"{fmt(series(arm_rows, 'recency64_mean'), 100.0)} "
                f"{np.mean(series(arm_rows, 'union_over_budget_mean')):>8.2f}"
            )
        print()


def print_profiles(rows: list[dict], arms: list[str]) -> None:
    print("-" * 96)
    print("POSITIONAL PROFILE  (fraction of kept positions per context decile, mean over cells)")
    print("-" * 96)
    for (condition, budget), bucket in sorted(
        group(rows, "condition", "budget").items(), key=lambda kv: (condition_key(kv[0][0]), kv[0][1])
    ):
        print(f"  {condition} s{budget}")
        print(f"    {'arm':>22} " + " ".join(f"d{i}".rjust(6) for i in range(10)))
        for arm in arms:
            arm_rows = [r for r in bucket if r["method"] == arm]
            profile = deciles(arm_rows)
            if profile is None:
                continue
            print(f"    {arm:>22} " + " ".join(f"{v * 100:6.2f}" for v in profile))
        for arm in arms:
            arm_rows = [r for r in bucket if r["method"] == arm]
            profile = deciles(arm_rows)
            if profile is None:
                continue
            print(f"    {arm:>22} " + " ".join(bar(v, 5).rjust(6) for v in profile))
        print()


def print_answer_coverage(rows: list[dict], arms: list[str]) -> None:
    print("-" * 96)
    print("ANSWER-SPAN COVERAGE  (verbatim-answer RULER tasks; per-layer union, then per cell)")
    print("-" * 96)
    covered = [r for r in rows if r.get("answer_tokens")]
    if not covered:
        print("  (no verbatim-answer rows in this file)")
        print()
        return
    print(
        f"{'condition':>10} {'s':>4} {'arm':>22} {'layer mean %':>18} "
        f"{'layer min %':>18} {'cell mean %':>18} {'n ctx':>6}"
    )
    for (condition, budget), bucket in sorted(
        group(covered, "condition", "budget").items(),
        key=lambda kv: (condition_key(kv[0][0]), kv[0][1]),
    ):
        for arm in arms:
            arm_rows = [r for r in bucket if r["method"] == arm]
            if not arm_rows:
                continue
            print(
                f"{condition:>10} {budget:>4} {arm:>22} "
                f"{fmt(series(arm_rows, 'coverage_layer_mean'), 100.0)} "
                f"{fmt(series(arm_rows, 'coverage_layer_min'), 100.0)} "
                f"{fmt(series(arm_rows, 'coverage_cell_mean'), 100.0)} {len(arm_rows):>6}"
            )
        print()


def print_jaccard(rows: list[dict], arms: list[str]) -> None:
    print("-" * 96)
    print("PAIRWISE JACCARD OF KEPT SETS  (per-layer union / head-aligned, mean over layers)")
    print("-" * 96)
    for (condition, budget), bucket in sorted(
        group(rows, "condition", "budget").items(), key=lambda kv: (condition_key(kv[0][0]), kv[0][1])
    ):
        print(f"  {condition} s{budget}")
        print(f"    {'':>22} " + " ".join(a[:20].rjust(20) for a in arms))
        for arm in arms:
            cells = []
            for other in arms:
                if other == arm:
                    cells.append("        1.00 / 1.00".rjust(20))
                    continue
                union = [
                    r["jaccard"][other]["jaccard_union"]
                    for r in bucket
                    if r["method"] == arm and r.get("jaccard", {}).get(other, {}).get("jaccard_union") is not None
                ]
                head = [
                    r["jaccard"][other]["jaccard_head"]
                    for r in bucket
                    if r["method"] == arm and r.get("jaccard", {}).get(other, {}).get("jaccard_head") is not None
                ]
                if not union:
                    cells.append("          --".rjust(20))
                else:
                    cells.append(
                        f"{np.mean(union):.2f} / {np.mean(head):.2f}".rjust(20)
                        if head
                        else f"{np.mean(union):.2f} /   --".rjust(20)
                    )
            print(f"    {arm:>22} " + " ".join(cells))
        print()


def print_contourkv_allocation(rows: list[dict]) -> None:
    contourkv_rows = [r for r in rows if r.get("alloc_variant")]
    if not contourkv_rows:
        return
    print("-" * 96)
    print("ContourKVEnforced ALLOCATION  (real grants vs rectangle top-up padding)")
    print("-" * 96)
    print(
        f"{'condition':>10} {'s':>4} {'arm':>22} {'granted/cell':>14} {'at cap %':>10} "
        f"{'top-up % of budget':>20}"
    )
    for (condition, budget, arm), bucket in sorted(
        group(contourkv_rows, "condition", "budget", "method").items(),
        key=lambda kv: (condition_key(kv[0][0]), kv[0][1], kv[0][2]),
    ):
        print(
            f"{condition:>10} {budget:>4} {arm:>22} "
            f"{np.mean(series(bucket, 'alloc_per_cell_mean')):>14.2f} "
            f"{np.mean(series(bucket, 'alloc_at_cap_fraction')) * 100:>10.1f} "
            f"{np.mean(series(bucket, 'topup_fraction_of_budget')) * 100:>20.2f}"
        )
    print()


# --------------------------------------------------------------------------- #


def _delta(left: list[float], right: list[float]) -> tuple[float, float, float, int]:
    """Paired mean difference (left - right) with a bootstrap CI over contexts."""
    pairs = [(a, b) for a, b in zip(left, right) if a is not None and b is not None]
    if not pairs:
        return float("nan"), float("nan"), float("nan"), 0
    diffs = np.asarray([a - b for a, b in pairs], dtype=np.float64)
    mean = float(diffs.mean())
    if diffs.size < 3:
        return mean, float("nan"), float("nan"), int(diffs.size)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, diffs.size, size=(BOOTSTRAP_RESAMPLES, diffs.size))
    means = diffs[draws].mean(axis=1)
    return mean, float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), int(diffs.size)


def _paired(bucket: list[dict], left_arm: str, right_arm: str, field: str) -> tuple[list, list]:
    """Align two arms' values on the same (context_index, task)."""
    left = {(r["context_index"], r["task"]): r.get(field) for r in bucket if r["method"] == left_arm}
    right = {(r["context_index"], r["task"]): r.get(field) for r in bucket if r["method"] == right_arm}
    keys = sorted(set(left) & set(right))
    return [left[k] for k in keys], [right[k] for k in keys]


def print_findings(rows: list[dict], left_arm: str, right_arm: str) -> None:
    print("=" * 96)
    print(f"FINDINGS -- {left_arm} vs {right_arm}")
    print("=" * 96)
    present = {r["method"] for r in rows}
    if left_arm not in present or right_arm not in present:
        print(f"  (need both {left_arm} and {right_arm} in the file; have {sorted(present)})")
        return

    print()
    print(f"[1] RECENCY SPEND -- how much of the identical byte budget sits in the tail")
    print(f"    positive = {left_arm} spends MORE there than {right_arm}")
    print(f"    {'condition':>10} {'s':>4} {'window':>8} {'delta % of budget':>26} "
          f"{'slots of s':>12}")
    for (condition, budget), bucket in sorted(
        group(rows, "condition", "budget").items(), key=lambda kv: (condition_key(kv[0][0]), kv[0][1])
    ):
        for window in (16, 64):
            left, right = _paired(bucket, left_arm, right_arm, f"recency{window}_mean")
            mean, lo, hi, n = _delta(left, right)
            if n == 0:
                continue
            interval = f"[{lo * 100:+.1f},{hi * 100:+.1f}]" if n >= 3 else "(n<3)"
            print(
                f"    {condition:>10} {budget:>4} {'last' + str(window):>8} "
                f"{mean * 100:>+10.1f} {interval:>15} {mean * budget:>+12.1f}"
            )
    print()

    print("[2] POSITIONAL DIFFERENCE -- decile-by-decile keep share")
    print(f"    positive = {left_arm} puts MORE of its budget in that decile")
    for (condition, budget), bucket in sorted(
        group(rows, "condition", "budget").items(), key=lambda kv: (condition_key(kv[0][0]), kv[0][1])
    ):
        left_profile = deciles([r for r in bucket if r["method"] == left_arm])
        right_profile = deciles([r for r in bucket if r["method"] == right_arm])
        if left_profile is None or right_profile is None:
            continue
        diff = (left_profile - right_profile) * 100
        order = np.argsort(-np.abs(diff))[:3]
        top = ", ".join(f"d{i} {diff[i]:+.1f}pp" for i in order)
        body_left = float(left_profile[1:9].sum()) * 100
        body_right = float(right_profile[1:9].sum()) * 100
        print(
            f"    {condition:>10} s{budget:<4} body(d1-d8) {body_left:5.1f}% vs {body_right:5.1f}% "
            f"({body_left - body_right:+.1f}pp)   largest gaps: {top}"
        )
    print()

    print("[3] ANSWER-SPAN COVERAGE -- who actually keeps the gold tokens")
    print(f"    positive = {left_arm} covers MORE of the answer span")
    covered = [r for r in rows if r.get("answer_tokens")]
    if not covered:
        print("    (no verbatim-answer rows)")
    else:
        print(f"    {'condition':>10} {'s':>4} {left_arm[:20]:>21} {right_arm[:20]:>21} "
              f"{'delta pp':>10} {'95% CI':>18} {'n ctx':>6}")
        for (condition, budget), bucket in sorted(
            group(covered, "condition", "budget").items(),
            key=lambda kv: (condition_key(kv[0][0]), kv[0][1]),
        ):
            left, right = _paired(bucket, left_arm, right_arm, "coverage_layer_mean")
            mean, lo, hi, n = _delta(left, right)
            if n == 0:
                continue
            interval = f"[{lo * 100:+.1f},{hi * 100:+.1f}]" if n >= 3 else "(n<3)"
            print(
                f"    {condition:>10} {budget:>4} {np.mean(left) * 100:>20.1f}% "
                f"{np.mean(right) * 100:>20.1f}% {mean * 100:>+10.1f} {interval:>18} {n:>6}"
            )
        print()
        print("    per task (layer-mean coverage, all conditions/budgets pooled):")
        for task in sorted({r["task"] for r in covered}):
            task_rows = [r for r in covered if r["task"] == task]
            left = series([r for r in task_rows if r["method"] == left_arm], "coverage_layer_mean")
            right = series([r for r in task_rows if r["method"] == right_arm], "coverage_layer_mean")
            if not left or not right:
                continue
            print(
                f"      {task:>18}: {left_arm[:12]} {np.mean(left) * 100:5.1f}%  "
                f"{right_arm[:12]} {np.mean(right) * 100:5.1f}%  "
                f"({(np.mean(left) - np.mean(right)) * 100:+.1f}pp, n={len(left)})"
            )
    print()

    print("[4] SHORT vs LONG -- does the coverage gap move with context length")
    if covered:
        for budget in sorted({r["budget"] for r in covered}):
            line = []
            for condition in sorted({r["condition"] for r in covered}, key=condition_key):
                bucket = [
                    r for r in covered if r["condition"] == condition and r["budget"] == budget
                ]
                left, right = _paired(bucket, left_arm, right_arm, "coverage_layer_mean")
                mean, _lo, _hi, n = _delta(left, right)
                if n:
                    line.append(f"{condition} {mean * 100:+.1f}pp (n={n})")
            if line:
                print(f"    s{budget}: " + "   ".join(line))
    print()

    print("[5] AGREEMENT -- how different are the kept sets at all")
    for (condition, budget), bucket in sorted(
        group(rows, "condition", "budget").items(), key=lambda kv: (condition_key(kv[0][0]), kv[0][1])
    ):
        values = [
            r["jaccard"][right_arm]["jaccard_union"]
            for r in bucket
            if r["method"] == left_arm and r.get("jaccard", {}).get(right_arm, {}).get("jaccard_union") is not None
        ]
        if values:
            print(
                f"    {condition:>10} s{budget:<4} jaccard(union) = {np.mean(values):.3f}  "
                f"-> the two arms disagree on {100 * (1 - np.mean(values)):.0f}% of the kept union"
            )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=None, help="restrict to one model's rows")
    parser.add_argument("--jsonl", nargs="*", default=None, help="explicit JSONL paths")
    parser.add_argument("--dir", default=str(OUT_DIR), help="probe output directory")
    parser.add_argument("--left", default="compactor", help="FINDINGS left arm")
    parser.add_argument("--right", default="contourkv_enforced", help="FINDINGS right arm")
    args = parser.parse_args()

    if args.jsonl:
        paths = [Path(p) for p in args.jsonl]
    else:
        directory = Path(args.dir)
        paths = sorted(directory.glob(f"{args.model}*.jsonl" if args.model else "*.jsonl"))
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise SystemExit(f"no probe JSONL found (looked in {args.dir})")
    rows = load_rows(paths)
    if args.model:
        rows = [r for r in rows if r["model"] == args.model]
    if not rows:
        raise SystemExit("no rows after filtering")

    arms = sorted({r["method"] for r in rows}, key=lambda a: (a.startswith("contourkv"), a))
    print(f"read {len(paths)} file(s): {', '.join(p.name for p in paths)}")
    print_inventory(rows)
    print_anatomy(rows, arms)
    print_profiles(rows, arms)
    print_answer_coverage(rows, arms)
    print_jaccard(rows, arms)
    print_contourkv_allocation(rows)
    print_findings(rows, args.left, args.right)


if __name__ == "__main__":
    main()
