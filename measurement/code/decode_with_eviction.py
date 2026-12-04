"""Task-level eviction driver for the decoding tasks.

Runs real greedy autoregressive generation under decode-time KV eviction (``decode_eviction``) on two
base-model tasks -- passkey retrieval and LongBench ``triviaqa`` / ``samsum`` -- at a matched budget
sweep, and scores EM / token-F1 / ROUGE-L per example. The question answered here: does the paper's
dropped-mass criterion translate into a *task-visible* win for the balancing selector deployed as a
decode-time eviction rule (``targeted_bal``) over the incumbent (``topmass_evict`` == TOVA), where the
map (Figure 3) says it should (flat cells)?

Methods (always incl. the dense s=0 ceiling): ``topmass_evict`` (TOVA cache-faithful, the incumbent),
``best_method`` (resolved from analyze_selector_loss's hybrid check to one of h2o / snapkv / quest), ``targeted_bal`` (balancing on
the task-context self-map's flat cells, top-mass elsewhere). Budgets sweep {8,16,32,64}.

PRE-REGISTERED text-task budget rule (computed by analyze_decoding.py -> decoding_budgets.json):
  s1 = the smallest sweep budget at which the best run's needle EM >= 0.5 x the dense EM;
  s2 = min(4 * s1, 64);   if the sweep is non-discriminative, default to {16, 64}.

Task-visibility check (pre-registered; computed by analyze_decoding.py): the criterion is task-visible
iff (targeted_bal - topmass_evict) has a CI strictly > 0 on at least ONE task x ONE budget for at least
one of the 1B families where the flat-cell switch lowered held-out loss (Qwen2.5-1.5B / Llama-3.2-1B /
OLMo-2-0425-1B); the Qwen3 contrast is reported either way; s=0 dense-equivalence is abort-level
(asserted by tests/test_decode_eviction.py).

Preempt-safe: checkpoints per (example, method, budget) unit to ``<out>/ckpt_decode.pkl`` and resumes; on
SIGUSR1/SIGTERM (a scheduler time-limit/preemption signal) it checkpoints and exits 64; rerun the same command to resume.
``<out>/decode.json`` + ``<out>/DONE`` are written only on completion. Metrics are pure-python
(EM / token-F1 / LCS ROUGE-L), computed in-driver so the record JSON is analysis-ready.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import signal
import string
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import torch

import hub
from task_data import build_passkey, load_longbench_subset
from decode_eviction import _DECODE, build_task_self_map, generate_with_eviction

CKPT_EVERY = 8                              # checkpoint every N (example,method,budget) units
EXIT_REQUEUE = 64
BEST_METHOD_ALIAS = {"snapkv": "snapkv_r"}  # --best-method names -> decode_with_eviction method names

_STOP = {"flag": False}


def _request_stop(signum, frame):
    _STOP["flag"] = True


# ---------------------------------------------------------------------------
# Pure-python task metrics (EM / token-F1 / ROUGE-L(LCS)) -- SQuAD-style normalisation
# ---------------------------------------------------------------------------


_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = {c: " " for c in string.punctuation}
_PUNCT_TAB = str.maketrans(_PUNCT)


def _normalize(s: str) -> str:
    s = s.lower().translate(_PUNCT_TAB)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def _lcs_len(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def _f1(pred: str, golds: Sequence[str]) -> float:
    pt = _normalize(pred).split()
    best = 0.0
    for g in golds:
        gt = _normalize(g).split()
        if not pt or not gt:
            continue
        same = sum((Counter(pt) & Counter(gt)).values())
        if same == 0:
            continue
        prec, rec = same / len(pt), same / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def _rougeL(pred: str, golds: Sequence[str]) -> float:
    pt = _normalize(pred).split()
    best = 0.0
    for g in golds:
        gt = _normalize(g).split()
        if not pt or not gt:
            continue
        l = _lcs_len(pt, gt)
        if l == 0:
            continue
        prec, rec = l / len(pt), l / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def _em(pred: str, golds: Sequence[str]) -> float:
    p = _normalize(pred)
    return float(any(p == _normalize(g) for g in golds))


def _passkey_em(pred: str, answer: str) -> float:
    """Needle found iff the 5-digit key appears among the generated digit-runs (or as a substring)."""
    return float(answer in re.findall(r"\d+", pred) or answer in pred)


def score(task: str, pred: str, golds: Sequence[str]) -> Dict[str, float]:
    if task == "passkey":
        em = _passkey_em(pred, golds[0])
    else:
        em = _em(pred, golds)
    return {"em": em, "f1": _f1(pred, golds), "rougeL": _rougeL(pred, golds)}


def _first_line(text: str) -> str:
    """Answer = the generated text up to the first newline (the '\\n' stop convention)."""
    return text.split("\n", 1)[0].strip()


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


PASSKEY_LENGTHS: Tuple[int, ...] = (2048, 3968)     # passkey haystack lengths (--passkey-lengths)
LONGBENCH_MAX_CTX = 3584                             # LongBench prompt cap, middle-truncated (--max-ctx)


def _load_task(task: str, tok, n: int, max_new: int) -> List[Dict]:
    if task == "passkey":
        return build_passkey(tok, n=n, max_new=max_new, lengths=PASSKEY_LENGTHS)
    return load_longbench_subset(task, tok, n=n, max_ctx=LONGBENCH_MAX_CTX)


def _golds(task: str, ex: Dict) -> List[str]:
    return [ex["answer"]] if task == "passkey" else ex["answers"]


def _units(methods: List[str], budgets: List[int]) -> List[Tuple[str, int]]:
    """The (method, budget) grid. Always prepend the dense s=0 ceiling. Non-dense methods sweep budgets."""
    units: List[Tuple[str, int]] = [("dense", 0)]
    for method in methods:
        units += [(method, s) for s in budgets]
    return units


def run(args) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = hub.device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, **hub.rev())
    model = AutoModelForCausalLM.from_pretrained(
        args.model, **hub.rev(), dtype=dtype, attn_implementation="eager").to(dev).eval()

    # resolve methods: "best_method" -> the --best-method choice; dense is added by _units.
    methods: List[str] = []
    for a in args.methods.split():
        if a == "best_method":
            bm = BEST_METHOD_ALIAS.get(args.best_method, args.best_method)
            methods.append(bm)
        else:
            methods.append(a)
    budgets = [int(x) for x in args.budgets.split()]
    data = _load_task(args.task, tok, args.n_examples, args.max_new_tokens)
    units = _units(methods, budgets)

    # task-context self-map for targeted_bal (flat cells: median dropped mass at s=8 > thresh).
    flat_cells: Dict[int, set] = {}
    if "targeted_bal" in methods:
        flat_cells = build_task_self_map(
            model, [ex["ids"] for ex in data[:8]], s=args.map_budget, thresh=args.flat_thresh,
            min_ctx=args.min_ctx, stride=args.map_stride)
    n_flat = sum(len(v) for v in flat_cells.values())
    # needle-survival instrumentation is passkey-only (the needle span is a passkey construct).
    track_needle = bool(args.track_needle) and args.task == "passkey"
    if args.track_needle and args.task != "passkey":
        print(f"=== --track-needle ignored: needle survival is passkey-only (task={args.task}) ===",
              flush=True)
    print(f"=== decoding task {args.task} {args.model}: {len(data)} ex, methods={methods}, budgets={budgets}, "
          f"flat_cells={n_flat}, max_new={args.max_new_tokens}, dev={dev}/{dtype}, "
          f"track_needle={track_needle}, job={os.environ.get('SLURM_JOB_ID','NA')} ===", flush=True)

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt_decode.pkl")
    records: List[Dict] = []
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            records = pickle.load(f)
        print(f"=== resumed: {len(records)} records ===", flush=True)
    done = {(r["example"], r["arm"], r["s"]) for r in records}

    def _save():
        tmp = ckpt_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(records, f)
        os.replace(tmp, ckpt_path)

    # ---- dense pilot (pre-registered): the checkpoint must do the task at all (dense >= 0.05) ----
    pilot = _pilot(model, tok, args.task, data, args.max_new_tokens)
    if args.task != "passkey" and not args.force and pilot["max_metric"] < 0.05:
        print(f"=== PILOT FALLBACK: dense {args.task} scores {pilot} < 0.05 on "
              f"{pilot['n']} examples. This base checkpoint cannot do {args.task}; run passkey "
              f"only, or use an instruction-tuned checkpoint. "
              f"(pass --force to run anyway.) ===", flush=True)
        _write_report(args, methods, budgets, flat_cells, n_flat, records, pilot, pilot_failed=True)
        return 0

    n_done = 0
    for ex_i, ex in enumerate(data):
        ids = ex["ids"]
        golds = _golds(args.task, ex)
        for (method, s) in units:
            if (ex_i, method, s) in done:
                continue
            gen_method = "topmass_evict" if method == "dense" else method
            gen_ids = generate_with_eviction(
                model, ids, gen_method, s, args.max_new_tokens,
                flat_cells=flat_cells if method == "targeted_bal" else None,
                snap_kernel=args.snap_kernel, snap_pool=args.snap_pool,
                eos_token_id=tok.eos_token_id,
                # needle survival: track for EVERY method using the SAME targeted_bal self-map for the
                # flat/non-flat split (split_cells); it never affects eviction (read-only over alive).
                needle_span=ex.get("needle_span") if track_needle else None,
                split_cells=flat_cells if track_needle else None)
            text = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
            pred = _first_line(text)
            sc = score(args.task, pred, golds)
            rec = {
                "task": args.task, "example": ex_i, "arm": method, "s": int(s),
                "em": sc["em"], "f1": sc["f1"], "rougeL": sc["rougeL"],
                "depth": ex.get("depth"), "length": int(ex.get("length", ids.numel())),
                "gen": pred[:200], "answer": golds[0][:120]}
            if track_needle and _DECODE.last_needle is not None:
                rec.update(_DECODE.last_needle)                        # 6 needle-survival floats in [0,1]
            records.append(rec)
            done.add((ex_i, method, s))
            n_done += 1
            if n_done % CKPT_EVERY == 0:
                _save()
            if _STOP["flag"]:
                _save()
                print(f"=== signal: checkpointed {len(records)} records; exit {EXIT_REQUEUE} ===",
                      flush=True)
                return EXIT_REQUEUE
        _save()
        if (ex_i + 1) % 10 == 0:
            print(f"  {ex_i + 1}/{len(data)} examples done ({len(records)} records)", flush=True)

    if dev == "cuda":
        print(f"=== peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB ===",
              flush=True)
    _write_report(args, methods, budgets, flat_cells, n_flat, records, pilot, pilot_failed=False)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return 0


@torch.no_grad()
def _pilot(model, tok, task: str, data: List[Dict], max_new: int, k: int = 10) -> Dict:
    """Dense (s=0) point scores on the first ``k`` examples -- the check that the checkpoint can do the
    task at all."""
    ems, f1s, rls = [], [], []
    for ex in data[:k]:
        gen = generate_with_eviction(model, ex["ids"], "topmass_evict", 0, max_new,
                                     eos_token_id=tok.eos_token_id)
        pred = _first_line(tok.decode(gen[0].tolist(), skip_special_tokens=True))
        sc = score(task, pred, _golds(task, ex))
        ems.append(sc["em"]); f1s.append(sc["f1"]); rls.append(sc["rougeL"])
    n = max(1, len(ems))
    em, f1, rl = sum(ems) / n, sum(f1s) / n, sum(rls) / n
    return {"n": len(ems), "dense_em": em, "dense_f1": f1, "dense_rougeL": rl,
            "max_metric": max(em, f1, rl)}


def _write_report(args, methods, budgets, flat_cells, n_flat, records, pilot, pilot_failed: bool) -> None:
    report = {
        "model": args.model, "task": args.task, "arms": methods, "budgets": budgets,
        "best_method": args.best_method, "max_new_tokens": args.max_new_tokens,
        "n_examples": args.n_examples, "n_records": len(records), "n_flat_cells": n_flat,
        "flat_thresh": args.flat_thresh, "map_budget": args.map_budget, "min_ctx": args.min_ctx,
        "snap_kernel": args.snap_kernel, "snap_pool": args.snap_pool,
        "track_needle": bool(args.track_needle) and args.task == "passkey",
        "pilot": pilot, "pilot_failed": pilot_failed,
    }
    with open(os.path.join(args.out, "decode.json"), "w") as f:
        json.dump({"report": report, "records": records}, f, indent=2)
    # console point summary: mean metric per (method, budget)
    by: Dict[Tuple[str, int], List[float]] = {}
    prim = "em" if args.task == "passkey" else ("rougeL" if args.task == "samsum" else "f1")
    for r in records:
        by.setdefault((r["arm"], r["s"]), []).append(r[prim])
    print(f"\n=== decoding task {args.task} point summary ({prim}) ===", flush=True)
    for (method, s) in sorted(by, key=lambda k: (k[0], k[1])):
        v = by[(method, s)]
        print(f"  {method:14s} s={s:>3}  {prim}={sum(v)/len(v):.3f}  n={len(v)}", flush=True)
    open(os.path.join(args.out, "DONE"), "w").close()
    print(f"wrote {args.out}/decode.json  ({len(records)} records)"
          + ("  [PILOT FAILED]" if pilot_failed else ""), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--task", default="passkey", choices=["passkey", "triviaqa", "samsum"])
    ap.add_argument("--methods", default="topmass_evict best_method targeted_bal")
    ap.add_argument("--best-method", default="h2o",
                    help="what best_method runs (from analyze_selector_loss's hybrid check): "
                         "h2o | snapkv | quest")
    ap.add_argument("--budgets", default="8 16 32 64")
    ap.add_argument("--n-examples", type=int, default=90)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--min-ctx", type=int, default=64)
    ap.add_argument("--map-budget", type=int, default=8, help="self-map dropped-mass budget")
    ap.add_argument("--map-stride", type=int, default=64)
    ap.add_argument("--flat-thresh", type=float, default=0.25)
    ap.add_argument("--snap-kernel", type=int, default=7)
    ap.add_argument("--snap-pool", default="max", choices=["max", "avg"])
    ap.add_argument("--force", action="store_true", help="run even if the dense pilot scores < 0.05")
    ap.add_argument("--track-needle", action="store_true",
                    help="passkey only: record per-example needle-token survival at prefill/final, "
                         "split by the targeted_bal self-map's flat vs non-flat cells")
    ap.add_argument("--out", required=True)
    ap.add_argument("--passkey-lengths", default="2048 3968",
                    help="passkey context lengths in tokens (space-separated)")
    ap.add_argument("--max-ctx", type=int, default=3584,
                    help="LongBench prompt cap in tokens (middle truncation)")
    hub.add_args(ap)
    args = ap.parse_args(argv)
    hub.configure(args)
    global PASSKEY_LENGTHS, LONGBENCH_MAX_CTX
    PASSKEY_LENGTHS = tuple(int(x) for x in args.passkey_lengths.split())
    LONGBENCH_MAX_CTX = int(args.max_ctx)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
