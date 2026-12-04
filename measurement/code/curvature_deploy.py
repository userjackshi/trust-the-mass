"""DEPLOY driver of the curvature ("conversion") predictor -- does a per-cell predictor recover more of the
all-cell balancing gain than the map's flat cells? On Qwen2.5-1.5B the map recovers 94% of the all-cell
gain and the random set 66%; on Qwen3-1.7B the random set recovers 77% and the map 15% (App. E, Figure 5).

Measures held-out continuation cross-entropy (nats) under DIFFERENT (layer, head) cell-sets, every
one of them run through the SAME existing held-out-loss ``targeted`` selector (balancing on the given cells,
top-mass everywhere else). There is ZERO new selector code: each method is just a different
``SparseCfg.flat_cells`` fed to ``sparse_attn`` -- so unlike probe_deploy this driver needs NO wrapper
around ``build_selection_mask`` (it uses ``patch_eager`` alone). The cell-sets come from the
conversion-predictor artifact ``runs/curvature_<tag>/curvature_pred.json`` (consumed BY PATH only -- we
never import curvature_capture / curvature_predict), whose ``groups`` map each method name to a ranked cell list:

  * ``map_targeted``   -- the flat cells of the map (Figure 3): 94% of the all-cell gain on Qwen2.5-1.5B,
                          15% on Qwen3-1.7B (App. E, Figure 5).
  * ``grad_matched``   -- the predictor-ranked top-N cells, N matched to map_targeted's count.
  * ``grad_thresh``    -- the predictor cells above a score threshold.
  * ``random_matched`` -- a random N-cell control (the null the predictor must beat).
  * ``global``         -- the global-balancing reference (the gain ceiling); deployed as the held-out-loss
                          ``balancing`` selector (balances EVERY head), s = 8 only.

Method -> selector map: ``dense`` -> "dense" (s=0, budget-free ceiling, bit-identical to unpatched);
``topmass`` -> "topmass" at every budget (the incumbent 0-line); ``global`` -> "balancing" at s=8;
every OTHER method name -> "targeted" with ``flat_cells`` = that group's cells, at every budget. A method
name that is neither dense/topmass/global nor a group in the pred JSON is an error.

Eval docs = ``capture.load_wikitext_chunks(tok, seq_len, 56)`` -- the first 56 wikitext chunks at the
run's ``--seq-len`` (default 2048 = EXACTLY the docs the held-out loss run scores, ``runs/loss_<tag>/loss.json``, so
the measured ΔCE is comparable to the held-out loss run cell for cell). The held-out 3B families run capture AND deploy
at ``--seq-len 1024`` self-consistently (the exact group-field double-backward needs more than 80 GB at
N=2048 at 3B/36-layer scale). Chunk-space disjointness vs the capture's train slice [64:88] holds at
ANY seq_len L: chunks [0:56] span raw tokens 0..56*L while [64:88] spans 64*L..88*L, so the eval docs
never overlap the predictor's training text as long as both sides use the same L. Preempt-safe:
checkpoints per (method, budget, example) unit to ``<out>/ckpt_curvature_deploy.pkl`` (atomic os.replace) and
resumes; SIGUSR1/SIGTERM -> checkpoint + exit 64 so the job can be resubmitted. On completion writes
``<out>/curvature_deploy.json`` (loss.json schema + report.methods / report.cellsets /
report.pred_path) and the ``DONE_DEPLOY`` marker. The verdict (scatter, control) is
computed by ``analyze_curvature.py``, not here.

Usage: python code/curvature_deploy.py --model M --pred runs/curvature_<tag>/curvature_pred.json --out OUT \
           [--budgets 8 16] [--methods map_targeted,grad_matched,...] [--seq-len 2048] [--smoke]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import signal
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import torch

import hub
from measure_loss import _forward_loss                     # torch-only, safe: the scored-CE forward
from sparse_attn import _SPARSE, SparseCfg, patch_eager
from probe_config import model_tag

EXIT_REQUEUE = 64
MIN_CTX = 256
GLOBAL_BUDGET = 8                                        # the balancing reference runs at s=8 only
# method names that do NOT come from a pred group (mapped to a fixed selector below):
_NONGROUP_SELECTOR = {"dense": "dense", "topmass": "topmass", "global": "balancing"}

_STOP = {"flag": False}


def _request_stop(signum, frame):
    _STOP["flag"] = True


# ---------------------------------------------------------------------------
# Pred-artifact parsing (by path only -- never import curvature_capture / curvature_predict)
# ---------------------------------------------------------------------------


def _parse_cells(raw) -> Dict[int, Set[int]]:
    """A group's cell list ``[[layer, head], ...]`` -> the ``{int(layer): {int(head), ...}}`` sparse
    map ``SparseCfg.flat_cells`` / the ``targeted`` selector expects (JSON coerces ints to ints, but
    be defensive)."""
    out: Dict[int, Set[int]] = defaultdict(set)
    for pair in (raw or []):
        li, h = int(pair[0]), int(pair[1])
        out[li].add(h)
    return dict(out)


def _load_pred(pred_path: str) -> Tuple[dict, dict, str]:
    """Load ``curvature_pred.json`` -> (groups, capture_share_pred?, model). Groups is a dict
    ``{method: {cells, n_cells, pred_dce8, pred_dce16, ...}}``."""
    with open(pred_path) as f:
        pred = json.load(f)
    groups = pred.get("groups", {}) or {}
    model = (pred.get("report", {}) or {}).get("model")
    return groups, pred, model


def _selector_for(method: str) -> str:
    """dense/topmass/global -> their fixed selector; every other (group) method -> the held-out-loss targeted
    balancing-on-flat-cells selector."""
    return _NONGROUP_SELECTOR.get(method, "targeted")


def _flat_cells_for(method: str, groups: Dict[str, dict]) -> Dict[int, Set[int]]:
    """The ``flat_cells`` for an method's SparseCfg. dense/topmass/global carry no explicit cell-set
    (balancing balances every head via the selector, it ignores flat_cells); a group method carries its
    ranked cells."""
    if method in _NONGROUP_SELECTOR:
        return {}
    return _parse_cells(groups[method]["cells"])


def _method_plan(methods: List[str], budgets: Tuple[int, ...],
              groups: Dict[str, dict]) -> List[Tuple[str, int]]:
    """(method, s) units: dense at s=0 (budget-free), topmass + every group method at each budget, global
    (the balancing reference) at s=8 only. Unknown method name -> ValueError."""
    units: List[Tuple[str, int]] = []
    for method in methods:
        if method == "dense":
            units.append((method, 0))
        elif method == "topmass":
            units += [(method, s) for s in budgets]
        elif method == "global":
            units.append((method, GLOBAL_BUDGET))
        elif method in groups:
            units += [(method, s) for s in budgets]
        else:
            raise ValueError(
                f"unknown method {method!r}; known methods: dense, topmass, global, or a pred group "
                f"{sorted(groups)}")
    return units


def _make_cfg(method: str, s: int, max_budget: int, groups: Dict[str, dict]) -> SparseCfg:
    """The SparseCfg for one (method, s) unit -- the held-out-loss deploy knobs, the method's selector, and the method's
    flat cell-set. dense's s=0 is budget-free, so it borrows max_budget (the selector returns early)."""
    budget = s if s > 0 else max_budget
    return SparseCfg(
        selector=_selector_for(method), s=budget, min_ctx=MIN_CTX, outlier_alpha=0.25, max_swaps=6,
        pool_c=8, pool_t=8, row_chunk=1024, flat_cells=_flat_cells_for(method, groups))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(model_id: str, pred_path: str, out: str, budgets: Tuple[int, ...],
        methods: List[str], smoke: bool = False, seq_len: int = 2048) -> int:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from capture import load_wikitext_chunks

    dev = hub.device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    mc = AutoConfig.from_pretrained(model_id, **hub.rev())
    Hq = mc.num_attention_heads
    n_layers = mc.num_hidden_layers
    tok = AutoTokenizer.from_pretrained(model_id, **hub.rev())
    model = AutoModelForCausalLM.from_pretrained(
        model_id, **hub.rev(), dtype=dtype, attn_implementation="eager").to(dev).eval()

    groups, pred_blob, pred_model = _load_pred(pred_path)
    if pred_model and pred_model != model_id:
        print(f"WARNING: --pred model {pred_model!r} != --model {model_id!r}; the cell-sets were "
              f"ranked on a different family.", flush=True)

    n_docs = 4 if smoke else 56
    if smoke:
        budgets = (GLOBAL_BUDGET,)
    seqs = load_wikitext_chunks(tok, seq_len, n_docs)     # chunks [0:n] at THIS seq_len (== the held-out loss run's
    #                                                       docs at the 2048 default; disjoint from
    #                                                       the capture slice [64:88] at any L)
    if not seqs:
        raise RuntimeError("no wikitext chunks captured; check seq_len / dataset access")

    units = _method_plan(methods, budgets, groups)              # validates method names up-front
    max_budget = max(budgets)
    n_total = n_layers * Hq
    # per-method flat set (the cells this method balances) -> the recon es flat/non-flat split in the report.
    flat_by_method: Dict[str, Set[Tuple[int, int]]] = {
        method: {(li, h) for li, hs in _flat_cells_for(method, groups).items() for h in hs}
        for (method, _) in units}
    cellsets = {method: int(groups.get(method, {}).get("n_cells", len(flat_by_method.get(method, set()))))
                for (method, _) in units}

    print(f"=== the curvature predictor deploy {model_id}: {len(seqs)}x{seq_len} tok, {n_layers} layers, Hq={Hq}, "
          f"methods={methods}, budgets={budgets}, pred={pred_path}, cellsets={cellsets}, "
          f"dev={dev}/{dtype}, job={os.environ.get('SLURM_JOB_ID', 'NA')}"
          f"{' [SMOKE]' if smoke else ''} ===", flush=True)

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    os.makedirs(out, exist_ok=True)
    ckpt_path = os.path.join(out, "ckpt_curvature_deploy.pkl")
    # results[(method, s, ex)] = {"nll": float, "ntok": int, "cells": {(l,h): [es_sum, es_cnt]}}
    results: Dict[Tuple[str, int, int], dict] = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            results = pickle.load(f)
        print(f"=== resumed: {len(results)} (method,budget,example) units done ===", flush=True)
    done = set(results.keys())

    def _save_ckpt():
        tmp = ckpt_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(results, f)
        os.replace(tmp, ckpt_path)

    with patch_eager(model):
        for ex, ids in enumerate(seqs):
            for (method, s) in units:
                if (method, s, ex) in done:
                    continue
                _SPARSE.cfg = _make_cfg(method, s, max_budget, groups)
                _SPARSE.reset()
                nll, ntok = _forward_loss(model, ids, dev, MIN_CTX)
                cells: Dict[Tuple[int, int], list] = {}
                for li in _SPARSE.es_sum:                     # per-head es for this doc (sparse methods)
                    ssum, scnt = _SPARSE.es_sum[li], _SPARSE.es_cnt[li]
                    for h in range(ssum.numel()):
                        c = float(scnt[h])
                        if c > 0:
                            cells[(li, int(h))] = [float(ssum[h]), c]
                results[(method, s, ex)] = {"nll": nll, "ntok": ntok, "cells": cells}
                done.add((method, s, ex))
                _save_ckpt()                               # checkpoint per unit (atomic replace)
                if _STOP["flag"]:
                    print(f"=== signal: checkpointed {len(results)} units; exit {EXIT_REQUEUE} for "
                          f"requeue ===", flush=True)
                    return EXIT_REQUEUE
            print(f"  example {ex} done ({len(results)} units)", flush=True)

    _SPARSE.cfg = None
    if dev == "cuda":
        print(f"=== peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB ===",
              flush=True)
    report = _aggregate_and_report(model_id, results, flat_by_method, cellsets, n_total, len(seqs),
                                   budgets, methods, pred_path, pred_blob.get("capture_share_pred"),
                                   seq_len=seq_len)
    with open(os.path.join(out, "curvature_deploy.json"), "w") as f:
        json.dump(report, f, indent=2)
    _print_summary(report)
    open(os.path.join(out, "DONE_DEPLOY"), "w").close()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return 0


def _aggregate_and_report(model_id, results, flat_by_method, cellsets, n_total, n_docs, budgets,
                          methods, pred_path, capture_share_pred, seq_len=2048) -> dict:
    """Pool the per-unit rows into the loss.json schema (ppl / recon / per_doc / per_cell). The
    reconstruction es is pooled per (layer, head) across docs and split flat vs non-flat by THIS METHOD's
    own cell-set (the cells it balances), so es_flat_mean is the es on the cells the method targeted."""
    ppl: Dict[str, Dict[str, dict]] = defaultdict(dict)
    recon: Dict[str, Dict[str, dict]] = defaultdict(dict)
    per_doc: List[dict] = []
    per_cell: List[dict] = []
    seen = sorted({(method, s) for (method, s, _) in results})

    for (method, s) in seen:
        rs = [(ex, results[(method, s, ex)]) for (a, ss, ex) in results if a == method and ss == s]
        nll_sum = sum(r["nll"] for _, r in rs)
        ntok = sum(r["ntok"] for _, r in rs)
        ce = nll_sum / ntok if ntok else float("nan")
        ppl[method][str(s)] = {"nll_sum": nll_sum, "n_tokens": ntok,
                            "ppl": math.exp(ce) if math.isfinite(ce) else float("nan"), "ce": ce}
        for ex, r in rs:
            per_doc.append({"example": ex, "arm": method, "s": s, "nll_sum": r["nll"],
                            "n_tokens": r["ntok"]})
        flat_set = flat_by_method.get(method, set())
        csum: Dict[Tuple[int, int], float] = defaultdict(float)
        ccnt: Dict[Tuple[int, int], float] = defaultdict(float)
        for _, r in rs:
            for (li, h), (es_s, es_c) in r["cells"].items():
                csum[(li, h)] += es_s
                ccnt[(li, h)] += es_c
        if ccnt:
            tot_s = sum(csum.values())
            tot_c = sum(ccnt.values())
            fs = sum(csum[c] for c in csum if c in flat_set)
            fc = sum(ccnt[c] for c in ccnt if c in flat_set)
            ps = tot_s - fs
            pc = tot_c - fc
            recon[method][str(s)] = {
                "es_mean": tot_s / tot_c if tot_c else float("nan"),
                "es_flat_mean": fs / fc if fc else float("nan"),
                "es_peaked_mean": ps / pc if pc else float("nan"),
                "n_cells": len(ccnt), "n": int(tot_c)}
            for (li, h) in sorted(ccnt):
                per_cell.append({"arm": method, "s": s, "layer": li, "head": h,
                                 "flat": int((li, h) in flat_set),
                                 "es_mean": csum[(li, h)] / ccnt[(li, h)], "n": int(ccnt[(li, h)])})

    return {
        "report": {
            "model": model_id, "tag": model_tag(model_id), "seq_len": seq_len, "content": "prose",
            "n_examples": n_docs, "min_ctx": MIN_CTX, "budgets": list(budgets), "arms": list(methods),
            "cellsets": cellsets, "pred_path": pred_path, "capture_share_pred": capture_share_pred,
            "n_total_cells": n_total, "verdict": "see analyze_curvature",
        },
        "ppl": {a: dict(v) for a, v in ppl.items()},
        "recon": {a: dict(v) for a, v in recon.items()},
        "per_doc": per_doc,
        "per_cell": per_cell,
    }


def _print_summary(report: dict) -> None:
    print("\n=== the curvature predictor deploy: held-out continuation CE (nats) / ppl at matched budget ===",
          flush=True)
    ppl = report["ppl"]
    tm = ppl.get("topmass", {})
    for method in report["report"]["arms"]:
        for s, d in sorted(ppl.get(method, {}).items(), key=lambda kv: int(kv[0])):
            ce_m = tm.get(s, {}).get("ce", float("nan"))
            dce = d["ce"] - ce_m if (method != "topmass" and math.isfinite(ce_m)) else float("nan")
            rc = report["recon"].get(method, {}).get(s, {})
            esf = rc.get("es_flat_mean", float("nan"))
            dtxt = f"{dce:+.4f}" if math.isfinite(dce) else "   --  "
            print(f"  {method:15s} s={s:>2}  ce={d['ce']:.4f}  ppl={d['ppl']:.3f}  "
                  f"dce={dtxt}  es_flat={esf:.4f}  n_tok={d['n_tokens']}", flush=True)
    rep = report["report"]
    print(f"\n  pred: {rep['pred_path']}  cellsets={rep['cellsets']}  "
          f"(pre-registered verdict: run analyze_curvature.py)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--pred", required=True,
                    help="conversion-predictor artifact (curvature_pred.json) with the per-method cell-sets")
    ap.add_argument("--out", required=True, help="output dir for curvature_deploy.json + DONE_DEPLOY")
    ap.add_argument("--budgets", type=int, nargs="+", default=[8, 16],
                    help="key budgets (dense s=0 and global s=8 are fixed regardless)")
    ap.add_argument("--methods", default="dense,topmass,map_targeted,grad_matched,grad_thresh,"
                                      "random_matched,global",
                    help="comma-separated method names (dense/topmass/global or pred-group names)")
    ap.add_argument("--seq-len", type=int, default=2048,
                    help="eval-chunk length; default 2048 = the held-out loss run docs. Use 1024 for the held-out "
                         "3B families (capture AND deploy at the same L; chunks [0:56] stay disjoint "
                         "from the capture slice [64:88] at any L)")
    ap.add_argument("--smoke", action="store_true", help="4 docs, budgets (8,) -- CPU/GPU smoke")
    hub.add_args(ap)
    args = ap.parse_args(argv)
    hub.configure(args)
    methods = [a for a in args.methods.split(",") if a]
    return run(args.model, args.pred, args.out, tuple(args.budgets), methods, smoke=args.smoke,
               seq_len=args.seq_len)


if __name__ == "__main__":
    raise SystemExit(main())
