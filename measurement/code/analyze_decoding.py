"""Analysis of the decoding task -- task-level eviction verdict. Pure stdlib.

Merges one or more ``decode.json`` run files and emits:
  * ``decoding.csv``          -- (family, task, method, s, n, metric, score, lo95, hi95, dscore_vs_topmass_
                            evict) with an EXAMPLE-level bootstrap (2000 resamples, random.Random(0));
                            ``dscore`` is the paired per-example mean(method - topmass_evict) at the same
                            budget, and its CI decides the task-visibility check below.
  * ``decoding_depth.csv``    -- passkey needle EM by depth bin (family, method, s, depth, em, n).
  * ``decoding_budgets.json`` -- the pre-registered text-task budget rule per family: s1 = smallest sweep
                            budget with the best eviction method's needle EM >= 0.5 x dense EM; s2 =
                            min(4*s1, 64); default {16, 64} if the passkey sweep is non-discriminative.

Task-visibility check (pre-registered, printed): the dropped-mass criterion is TASK-VISIBLE iff
``(targeted_bal - topmass_evict)`` has a bootstrap CI strictly > 0 on at least one task x one budget
for at least one of the 1B families where the flat-cell switch lowered held-out loss (Qwen2.5-1.5B /
Llama-3.2-1B / OLMo-2-0425-1B); the Qwen3-1.7B contrast is reported either way. (s=0 dense-equivalence
is abort-level and pinned by tests/test_decode_eviction.py.)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import os
import paths

PRIMARY = {"passkey": "em", "triviaqa": "f1", "samsum": "rougeL"}
GO_FAMILIES = ("qwen2.5", "llama-3.2", "olmo-2")     # 1B families where the flat-cell switch lowered loss
STOP_FAMILIES = ("qwen3",)                            # the reported Qwen3 contrast


def _family(model: str) -> str:
    return model.split("/")[-1]


def _is_go(family: str) -> bool:
    f = family.lower()
    return any(g in f for g in GO_FAMILIES)


def _boot_ci(vals: List[float], B: int = 2000, seed: int = 0) -> Tuple[float, float]:
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = []
    for _ in range(B):
        acc = 0.0
        for _ in range(n):
            acc += vals[rng.randrange(n)]
        means.append(acc / n)
    means.sort()
    return means[int(0.025 * B)], means[int(0.975 * B)]


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def load_runs(paths: List[str]) -> List[dict]:
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append(json.load(f))
    return runs


def analyze(runs: List[dict], boot: int = 2000, seed: int = 0):
    """-> (rows, depth_rows, budgets, gate_hits). One row per (family, task, method, s) at the task's
    primary metric; dscore/CI is paired vs topmass_evict at the same budget."""
    rows: List[dict] = []
    depth_rows: List[dict] = []
    budgets: Dict[str, dict] = {}
    gate_hits: List[dict] = []

    for run in runs:
        rep = run["report"]
        family = _family(rep["model"])
        task = rep["task"]
        metric = PRIMARY[task]
        recs = run["records"]
        # metric[method][s][example] = score
        table: Dict[str, Dict[int, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
        for r in recs:
            table[r["arm"]][int(r["s"])][int(r["example"])] = float(r[metric])

        tm = table.get("topmass_evict", {})
        for method in sorted(table):
            for s in sorted(table[method]):
                by_ex = table[method][s]
                vals = [by_ex[e] for e in sorted(by_ex)]
                lo, hi = _boot_ci(vals, boot, seed)
                # paired dscore vs topmass_evict at the same budget
                dscore = float("nan")
                d_lo = d_hi = float("nan")
                if method != "topmass_evict" and s in tm:
                    shared = sorted(set(by_ex) & set(tm[s]))
                    diffs = [by_ex[e] - tm[s][e] for e in shared]
                    dscore = _mean(diffs)
                    d_lo, d_hi = _boot_ci(diffs, boot, seed)
                rows.append({
                    "family": family, "task": task, "arm": method, "s": s, "n": len(vals),
                    "metric": metric, "score": _mean(vals), "lo95": lo, "hi95": hi,
                    "dscore_vs_topmass_evict": dscore, "dscore_lo95": d_lo, "dscore_hi95": d_hi})
                # task-visibility check: targeted_bal beats topmass_evict, CI > 0, on a GO_FAMILIES family
                if (method == "targeted_bal" and math.isfinite(d_lo) and d_lo > 0 and _is_go(family)):
                    gate_hits.append({"family": family, "task": task, "s": s, "dscore": dscore,
                                      "dscore_lo95": d_lo})

        # passkey depth table (EM by depth bin)
        if task == "passkey":
            dtab: Dict[Tuple[str, int, float], List[float]] = defaultdict(list)
            for r in recs:
                if r.get("depth") is not None:
                    dtab[(r["arm"], int(r["s"]), float(r["depth"]))].append(float(r["em"]))
            for (method, s, depth), ems in sorted(dtab.items()):
                depth_rows.append({"family": family, "task": task, "arm": method, "s": s,
                                   "depth": depth, "em": _mean(ems), "n": len(ems)})
            budgets[family] = _budget_rule(table)

    return rows, depth_rows, budgets, gate_hits


def _budget_rule(table: Dict[str, Dict[int, Dict[int, float]]]) -> dict:
    """s1 = smallest sweep budget with the best eviction method's mean needle EM >= 0.5 x dense EM;
    s2 = min(4*s1, 64); default {16, 64} if non-discriminative (dense EM ~ 0 or no budget qualifies).
    ``table`` here holds the passkey primary metric (== EM)."""
    dense_em = _mean(list(table.get("dense", {}).get(0, {}).values())) if table.get("dense") else 0.0
    evict_methods = [a for a in table if a not in ("dense",)]
    sweep = sorted({s for a in evict_methods for s in table[a] if s > 0})
    thresh = 0.5 * dense_em
    s1 = None
    if math.isfinite(dense_em) and dense_em > 0:
        for s in sweep:
            best = max((_mean(list(table[a][s].values())) for a in evict_methods if s in table[a]),
                       default=0.0)
            if best >= thresh:
                s1 = s
                break
    if s1 is None:
        return {"s1": None, "s2": None, "budgets": [16, 64], "dense_em": dense_em,
                "discriminative": False}
    s2 = min(4 * s1, 64)
    bs = sorted({s1, s2})
    return {"s1": s1, "s2": s2, "budgets": bs, "dense_em": dense_em, "discriminative": True}


def _write_csv(path: str, rows: List[dict], cols: List[str]) -> None:
    import csv

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="decode.json paths or globs (e.g. 'runs/decode_*/decode.json')")
    ap.add_argument("--out-csv", default=os.path.join(paths.RESULTS, "decoding.csv"))
    ap.add_argument("--out-depth-csv", default=os.path.join(paths.RESULTS, "decoding_depth.csv"))
    ap.add_argument("--out-budgets", default=os.path.join(paths.RESULTS, "decoding_budgets.json"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    run_paths: List[str] = []
    for pat in args.runs:
        run_paths.extend(sorted(glob.glob(pat)) or ([pat] if pat.endswith(".json") else []))
    if not run_paths:
        raise SystemExit(f"no run files matched {args.runs}")
    runs = load_runs(run_paths)
    rows, depth_rows, budgets, gate_hits = analyze(runs, args.bootstrap, args.seed)

    _write_csv(args.out_csv, rows,
               ["family", "task", "arm", "s", "n", "metric", "score", "lo95", "hi95",
                "dscore_vs_topmass_evict", "dscore_lo95", "dscore_hi95"])
    _write_csv(args.out_depth_csv, depth_rows, ["family", "task", "arm", "s", "depth", "em", "n"])
    with open(args.out_budgets, "w") as f:
        json.dump(budgets, f, indent=2)

    # ---- task-visibility check ----
    print(f"wrote {args.out_csv} ({len(rows)} rows), {args.out_depth_csv} ({len(depth_rows)} rows), "
          f"{args.out_budgets}", flush=True)
    print("\n=== budget rule (passkey -> text-task budgets) ===", flush=True)
    for fam, b in budgets.items():
        print(f"  {fam:20s} s1={b['s1']} s2={b['s2']} budgets={b['budgets']} "
              f"dense_em={b['dense_em']:.3f} discriminative={b['discriminative']}", flush=True)
    print("\n=== task-visibility check (targeted_bal - topmass_evict CI > 0 on >=1 task x budget, "
          "on a Qwen2.5 / Llama-3.2 / OLMo-2 family) ===", flush=True)
    if gate_hits:
        print(f"  VISIBLE: {len(gate_hits)} (family, task, budget) cell(s) with CI>0:", flush=True)
        for h in gate_hits:
            print(f"    {h['family']} {h['task']} s={h['s']}: dscore={h['dscore']:.4f} "
                  f"(lo95={h['dscore_lo95']:.4f} > 0)", flush=True)
    else:
        print("  NOT VISIBLE: no (task, budget) cell on those families has targeted_bal - topmass_evict "
              "CI strictly > 0 (report the point estimates and the Qwen3 contrast).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
