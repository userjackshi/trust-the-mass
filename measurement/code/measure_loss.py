"""The held-out loss run -- driver.

Runs a frozen LM with attention restricted to a matched budget of ``s`` keys per query
(``sparse_attn.patch_eager``) under each selection rule, and measures **held-out continuation
perplexity** (next-token cross-entropy) plus per-head **reconstruction** ``es = ||mu - m_A||``. The
question: does the balancing selector -- which reaches the pool optimum ``ES_pool`` on the median
instance (§2, "Selection ceiling") -- lower downstream loss at matched budget when deployed on the
flat cells of the map (Figure 3)?

Methods (matched budget, selection-only through the same frozen operator):
  * ``dense``      -- ceiling (bit-identical to the unpatched model).
  * ``topmass``    -- the deployable incumbent (keep the s heaviest keys).
  * ``mass_vnorm`` -- top-(s-k) mass + top-k value-norm outliers (deployable heuristic).
  * ``balancing``  -- greedy swaps from top-mass (reads mu; a decode-time eviction / teacher rule).
  * ``targeted``   -- balancing on the map's flat cells, top-mass elsewhere (the primary run).

Pre-registered GO/STOP is computed by ``analyze_loss.py`` (document-bootstrap CIs); this driver emits
the raw per-(method, budget) perplexity/reconstruction, per-document nll (for the CIs), and per-cell es
(for the figures) to ``<out>/loss.json``, plus a point-estimate verdict.

Preempt-safe: checkpoints per (method, budget, example) unit to ``<out>/ckpt_deploy.pkl`` and resumes;
on SIGUSR1/SIGTERM (a scheduler time-limit/preemption signal) it checkpoints and exits 64 so the chain
resubmits. ``<out>/loss.json`` + ``<out>/DONE`` are written only on completion.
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
import torch.nn.functional as F

import hub
from capture import load_diverse_chunks, load_wikitext_chunks, query_rows
from config import DeployConfig
from sparse_attn import SparseCfg, _SPARSE, flat_cells_from_json, patch_eager

CKPT_EVERY = 2                              # checkpoint every N (method,budget,example) units (a preemption
                                            # can come before the job's time limit, so checkpoint often)
EXIT_REQUEUE = 64

# The selector-loss cache-faithful methods (batched sequential eviction) are the runtime-heaviest; --cf-docs caps
# their document count (0 = all docs) as the pre-registered overrun fallback.
CF_METHODS = {"tova_cf", "h2o_cf"}

_STOP = {"flag": False}


def _request_stop(signum, frame):
    _STOP["flag"] = True


def _units(cfg: DeployConfig) -> List[Tuple[str, int]]:
    """The (method, budget) units to run. dense is budget-independent (stored at s=0). The selector-loss runs'
    deployed-selector methods run at their own budget grids; unknown method -> ValueError."""
    per_method = {
        "dense": [0],
        "topmass": cfg.budgets,
        "mass_vnorm": cfg.budgets,
        "targeted": cfg.bal_budgets,
        "balancing": cfg.global_bal_budgets,
        "snapkv": cfg.method_budgets,
        "h2o": cfg.method_budgets,
        "quest": cfg.method_budgets,
        "streaming": cfg.method_budgets,
        "tova_cf": cfg.cf_budgets,
        "h2o_cf": cfg.cf_budgets,
        "hybrid_snapkv": cfg.hybrid_budgets,
        "hybrid_h2o": cfg.hybrid_budgets,
        "hybrid_quest": cfg.hybrid_budgets,
    }
    units: List[Tuple[str, int]] = []
    for method in cfg.methods:
        if method not in per_method:
            raise ValueError(f"unknown method {method!r}; known methods: {sorted(per_method)}")
        units += [(method, s) for s in per_method[method]]
    return units


@torch.no_grad()
def _forward_loss(model, ids: torch.Tensor, dev: str, min_ctx: int,
                  chunk: int = 512) -> Tuple[float, int]:
    """Next-token cross-entropy (summed, nats) over scored positions t >= min_ctx, and #tokens.
    Position t predicts token t+1, so it is scored iff t >= min_ctx. The sum is accumulated over
    position chunks (each cast to f32): the same statistic up to f32 summation order, but the
    peak transient is ~chunk x vocab instead of N x vocab -- at a 152k vocab and N=4096 the
    all-at-once f32 logits + log-softmax (~6.7 GiB) would not fit a 24 GB card beside the 7B
    weights."""
    out = model(input_ids=ids.unsqueeze(0).to(dev), use_cache=False)
    logits = out.logits[0]                                      # (N, vocab), model dtype
    N = logits.shape[0]
    tg = ids[1:].to(logits.device)                              # (N-1,): tokens 1..N-1
    lo = min(min_ctx, N - 1)
    nll, ntok = 0.0, 0
    for a in range(lo, N - 1, chunk):                           # scored positions lo .. N-2
        b = min(a + chunk, N - 1)
        nll += float(F.cross_entropy(logits[a:b].float(), tg[a:b], reduction="sum"))
        ntok += b - a
    return nll, ntok


@torch.no_grad()
def _build_self_map(model, seqs, cfg, dev) -> Dict[int, Set[int]]:
    """Self-derived flat-cell map at the *deploy* context (the reconciliatory run): a dense forward
    over the first ``map_docs`` documents, recording dropped mass at ``flat_budget`` per (layer,head);
    a cell is flat iff its median dropped mass exceeds ``flat_thresh``. No oracle, no external map --
    context-matched by construction, so no measurement/deploy context mismatch to over-flag on."""
    n = min(cfg.map_docs, len(seqs))
    _SPARSE.cfg = SparseCfg(selector="dense", build_map=True, min_ctx=cfg.min_ctx,
                         flat_budget=cfg.flat_budget, flat_thresh=cfg.flat_thresh,
                         map_stride=cfg.map_stride)
    _SPARSE.reset()
    with patch_eager(model):
        for ids in seqs[:n]:
            model(input_ids=ids.unsqueeze(0).to(dev), use_cache=False)
    flat = _SPARSE.self_derived_flat_cells(cfg.flat_thresh)
    _SPARSE.reset()
    _SPARSE.cfg = None
    print(f"=== self-derived map: {sum(len(v) for v in flat.values())} flat cells from {n} docs "
          f"@ {cfg.seq_len} ctx (flat_budget={cfg.flat_budget}, thresh={cfg.flat_thresh}) ===",
          flush=True)
    return flat


def run(cfg: DeployConfig, out: str) -> int:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dev = hub.device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    mc = AutoConfig.from_pretrained(cfg.model, **hub.rev())
    Hq = mc.num_attention_heads
    n_layers = mc.num_hidden_layers
    tok = AutoTokenizer.from_pretrained(cfg.model, **hub.rev())
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, **hub.rev(), dtype=dtype, attn_implementation="eager").to(dev).eval()

    loader = load_diverse_chunks if cfg.content == "diverse" else load_wikitext_chunks
    seqs = loader(tok, cfg.seq_len, cfg.n_examples)
    if not seqs:
        raise RuntimeError("no chunks captured; check seq_len / dataset access")

    flat_cells: Dict[int, Set[int]] = {}
    if cfg.self_map:                                           # reconciliatory: context-matched map
        flat_cells = _build_self_map(model, seqs, cfg, dev)
        map_source = "self-derived@deploy-ctx"
    elif cfg.cell_map and os.path.exists(cfg.cell_map):
        flat_cells = flat_cells_from_json(cfg.cell_map, cfg.flat_budget, cfg.flat_thresh)
        map_source = f"external:{os.path.basename(os.path.dirname(cfg.cell_map))}"
    else:
        map_source = "none"
    n_flat = sum(len(v) for v in flat_cells.values())
    n_total = n_layers * Hq

    units = _units(cfg)
    print(f"=== held-out loss deploy {cfg.model}: {len(seqs)}x{cfg.seq_len} tok, {n_layers} layers, Hq={Hq}, "
          f"methods={cfg.methods}, budgets={cfg.budgets} (bal {cfg.bal_budgets}, global-bal "
          f"{cfg.global_bal_budgets}), map={map_source} flat cells {n_flat}/{n_total}, "
          f"dev={dev}/{dtype}, job={os.environ.get('SLURM_JOB_ID','NA')} ===", flush=True)

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    os.makedirs(out, exist_ok=True)
    ckpt_path = os.path.join(out, "ckpt_deploy.pkl")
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

    n_done = 0
    with patch_eager(model):
        for ex, ids in enumerate(seqs):
            for (method, s) in units:
                if (method, s, ex) in done:
                    continue
                if method in CF_METHODS and cfg.cf_docs > 0 and ex >= cfg.cf_docs:
                    continue                                    # cf overrun fallback: cap cf-method docs
                budget = s if s > 0 else max(cfg.budgets)       # dense: budget irrelevant
                _SPARSE.cfg = SparseCfg(
                    selector=method, s=budget, min_ctx=cfg.min_ctx, outlier_alpha=cfg.outlier_alpha,
                    max_swaps=cfg.max_swaps, pool_c=cfg.pool_c, pool_t=cfg.pool_t,
                    row_chunk=cfg.row_chunk, flat_cells=flat_cells,
                    snap_kernel=cfg.snap_kernel, snap_pool=cfg.snap_pool,
                    h2o_recent_frac=cfg.h2o_recent_frac)
                _SPARSE.reset()
                nll, ntok = _forward_loss(model, ids, dev, cfg.min_ctx)
                cells: Dict[Tuple[int, int], list] = {}
                for li in _SPARSE.es_sum:                          # per-head es for this doc (sparse methods)
                    ssum, scnt = _SPARSE.es_sum[li], _SPARSE.es_cnt[li]
                    for h in range(ssum.numel()):
                        c = float(scnt[h])
                        if c > 0:
                            cells[(li, int(h))] = [float(ssum[h]), c]
                results[(method, s, ex)] = {"nll": nll, "ntok": ntok, "cells": cells}
                done.add((method, s, ex))
                n_done += 1
                if n_done % CKPT_EVERY == 0:
                    _save_ckpt()
                if _STOP["flag"]:
                    _save_ckpt()
                    print(f"=== signal: checkpointed {len(results)} units; exit {EXIT_REQUEUE} "
                          f"for requeue ===", flush=True)
                    return EXIT_REQUEUE
            _save_ckpt()
            print(f"  example {ex} done ({len(results)} units)", flush=True)

    if dev == "cuda":
        print(f"=== peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB ===",
              flush=True)
    report = _aggregate_and_report(cfg, results, flat_cells, n_flat, n_total, len(seqs), units)
    with open(os.path.join(out, "loss.json"), "w") as f:
        json.dump(report, f, indent=2)
    _print_summary(report)
    open(os.path.join(out, "DONE"), "w").close()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return 0


def _aggregate_and_report(cfg, results, flat_cells, n_flat, n_total, n_docs, units) -> dict:
    flat_set = {(li, h) for li, hs in flat_cells.items() for h in hs}

    ppl: Dict[str, Dict[str, dict]] = defaultdict(dict)
    recon: Dict[str, Dict[str, dict]] = defaultdict(dict)
    per_doc: List[dict] = []
    per_cell: List[dict] = []
    seen_methods_s = sorted({(method, s) for (method, s, _) in results})

    for (method, s) in seen_methods_s:
        rs = [(ex, results[(method, s, ex)]) for (a, ss, ex) in results if a == method and ss == s]
        nll_sum = sum(r["nll"] for _, r in rs)
        ntok = sum(r["ntok"] for _, r in rs)
        ce = nll_sum / ntok if ntok else float("nan")
        ppl[method][str(s)] = {"nll_sum": nll_sum, "n_tokens": ntok,
                            "ppl": math.exp(ce) if math.isfinite(ce) else float("nan"), "ce": ce}
        for ex, r in rs:
            per_doc.append({"example": ex, "arm": method, "s": s, "nll_sum": r["nll"],
                            "n_tokens": r["ntok"]})
        # reconstruction: pool per-cell es sums/counts across docs
        csum: Dict[Tuple[int, int], float] = defaultdict(float)
        ccnt: Dict[Tuple[int, int], float] = defaultdict(float)
        for _, r in rs:
            for (li, h), (es_s, es_c) in r["cells"].items():
                csum[(li, h)] += es_s
                ccnt[(li, h)] += es_c
        if ccnt:
            tot_s = sum(csum.values()); tot_c = sum(ccnt.values())
            fs = sum(csum[c] for c in csum if c in flat_set)
            fc = sum(ccnt[c] for c in ccnt if c in flat_set)
            ps = tot_s - fs; pc = tot_c - fc
            recon[method][str(s)] = {
                "es_mean": tot_s / tot_c if tot_c else float("nan"),
                "es_flat_mean": fs / fc if fc else float("nan"),
                "es_peaked_mean": ps / pc if pc else float("nan"),
                "n_cells": len(ccnt), "n": int(tot_c)}
            for (li, h) in sorted(ccnt):
                per_cell.append({"arm": method, "s": s, "layer": li, "head": h,
                                 "flat": int((li, h) in flat_set),
                                 "es_mean": csum[(li, h)] / ccnt[(li, h)], "n": int(ccnt[(li, h)])})

    verdict = _point_verdict(cfg, ppl, recon)
    return {
        "report": {
            "model": cfg.model, "seq_len": cfg.seq_len, "content": cfg.content,
            "n_examples": n_docs, "min_ctx": cfg.min_ctx, "budgets": cfg.budgets,
            "bal_budgets": cfg.bal_budgets, "global_bal_budgets": cfg.global_bal_budgets,
            "method_budgets": cfg.method_budgets, "cf_budgets": cfg.cf_budgets,
            "hybrid_budgets": cfg.hybrid_budgets, "snap_kernel": cfg.snap_kernel,
            "snap_pool": cfg.snap_pool, "h2o_recent_frac": cfg.h2o_recent_frac, "cf_docs": cfg.cf_docs,
            "arms": cfg.methods, "cell_map": cfg.cell_map, "self_map": cfg.self_map,
            "map_docs": cfg.map_docs, "map_stride": cfg.map_stride, "flat_budget": cfg.flat_budget,
            "flat_thresh": cfg.flat_thresh, "n_flat_cells": n_flat, "n_total_cells": n_total,
            "outlier_alpha": cfg.outlier_alpha, "max_swaps": cfg.max_swaps, "pool_c": cfg.pool_c,
            "pool_t": cfg.pool_t, "primary_budget": cfg.primary_budget,
            "go_min_margin_ce": cfg.go_min_margin_ce, "verdict": verdict,
        },
        "ppl": {a: dict(v) for a, v in ppl.items()},
        "recon": {a: dict(v) for a, v in recon.items()},
        "per_doc": per_doc,
        "per_cell": per_cell,
    }


def _point_verdict(cfg, ppl, recon) -> dict:
    """Point-estimate GO/STOP (analyze_loss.py adds the document-bootstrap CI, the authoritative call).
    At s*, targeted vs top-mass on continuation CE; the mechanism precondition is a flat-cell recon
    drop."""
    s = str(cfg.primary_budget)

    def _ce(method):
        return ppl.get(method, {}).get(s, {}).get("ce", float("nan"))

    def _ppl(method):
        return ppl.get(method, {}).get(s, {}).get("ppl", float("nan"))

    dce = _ce("targeted") - _ce("topmass")
    es_flat_t = recon.get("targeted", {}).get(s, {}).get("es_flat_mean", float("nan"))
    es_flat_m = recon.get("topmass", {}).get(s, {}).get("es_flat_mean", float("nan"))
    des_flat = es_flat_t - es_flat_m
    precondition = math.isfinite(des_flat) and math.isfinite(es_flat_m) and \
        des_flat <= -0.10 * es_flat_m
    go = (math.isfinite(dce) and dce < -cfg.go_min_margin_ce
          and _ppl("targeted") < _ppl("mass_vnorm") and precondition)
    return {
        "call_point": "LOSS-GO?" if go else "LOSS-STOP?",
        "primary_s": cfg.primary_budget,
        "dce_targeted_vs_mass": dce, "ppl_targeted": _ppl("targeted"),
        "ppl_topmass": _ppl("topmass"), "ppl_mass_vnorm": _ppl("mass_vnorm"),
        "des_flat_targeted_vs_mass": des_flat, "mechanism_precondition": bool(precondition),
        "note": "point estimate only; analyze_loss.py computes the document-bootstrap CI verdict.",
    }


def _print_summary(report: dict) -> None:
    print("\n=== held-out perplexity (nats CE / ppl) at matched budget ===", flush=True)
    for method, by_s in report["ppl"].items():
        for s, d in sorted(by_s.items(), key=lambda kv: int(kv[0])):
            rc = report["recon"].get(method, {}).get(s, {})
            esf = rc.get("es_flat_mean", float("nan"))
            print(f"  {method:11s} s={s:>2}  ce={d['ce']:.4f}  ppl={d['ppl']:.3f}  "
                  f"es_flat={esf:.4f}  n_tok={d['n_tokens']}", flush=True)
    v = report["report"]["verdict"]
    print(f"\nPOINT VERDICT: {v['call_point']}  dce(targeted-mass, s={v['primary_s']})="
          f"{v['dce_targeted_vs_mass']:.4f}  precondition={v['mechanism_precondition']}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--n-examples", type=int, default=56)
    ap.add_argument("--content", default="prose", choices=["prose", "diverse"])
    ap.add_argument("--min-ctx", type=int, default=256)
    ap.add_argument("--budgets", default="8 16 32")
    ap.add_argument("--bal-budgets", default="8 16")
    ap.add_argument("--global-bal-budgets", default="8")
    ap.add_argument("--method-budgets", default="8 16 32",
                    help="selector-loss budget grid for snapkv/h2o/quest/streaming")
    ap.add_argument("--cf-budgets", default="8", help="selector-loss budget grid for tova_cf/h2o_cf")
    ap.add_argument("--hybrid-budgets", default="8", help="selector-loss budget grid for hybrid_<base>")
    ap.add_argument("--snap-kernel", type=int, default=7, help="SnapKV pooling kernel")
    ap.add_argument("--snap-pool", default="max", choices=["max", "avg"], help="SnapKV pooling mode")
    ap.add_argument("--cf-docs", type=int, default=0,
                    help="cap the document count for the cf methods only (0 = all docs); overrun fallback")
    ap.add_argument("--methods", default="dense topmass mass_vnorm targeted balancing")
    ap.add_argument("--cell-map", default="")
    ap.add_argument("--self-map", action="store_true",
                    help="derive the flat-cell map at the deploy context (reconciliatory run); "
                         "ignores --cell-map")
    ap.add_argument("--map-docs", type=int, default=16)
    ap.add_argument("--map-stride", type=int, default=64)
    ap.add_argument("--flat-budget", type=int, default=8)
    ap.add_argument("--flat-thresh", type=float, default=0.25)
    ap.add_argument("--max-swaps", type=int, default=6)
    ap.add_argument("--row-chunk", type=int, default=1024)
    ap.add_argument("--primary-budget", type=int, default=8)
    ap.add_argument("--out", required=True)
    hub.add_args(ap)
    args = ap.parse_args(argv)
    hub.configure(args)

    cfg = DeployConfig(
        model=args.model, seq_len=args.seq_len, n_examples=args.n_examples, content=args.content,
        min_ctx=args.min_ctx, budgets=[int(x) for x in args.budgets.split()],
        bal_budgets=[int(x) for x in args.bal_budgets.split()],
        global_bal_budgets=[int(x) for x in args.global_bal_budgets.split()],
        method_budgets=[int(x) for x in args.method_budgets.split()],
        cf_budgets=[int(x) for x in args.cf_budgets.split()],
        hybrid_budgets=[int(x) for x in args.hybrid_budgets.split()],
        snap_kernel=args.snap_kernel, snap_pool=args.snap_pool, cf_docs=args.cf_docs,
        methods=args.methods.split(), cell_map=args.cell_map, self_map=args.self_map,
        map_docs=args.map_docs, map_stride=args.map_stride, flat_budget=args.flat_budget,
        flat_thresh=args.flat_thresh, max_swaps=args.max_swaps, row_chunk=args.row_chunk,
        primary_budget=args.primary_budget)
    return run(cfg, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
