"""The prefill-probe deploy driver -- does the prefill-legal probe recover the balancing gain downstream?

Runs a frozen LM with attention restricted to a matched budget of ``s`` keys per query (through the
same operator-faithful ``sparse_attn`` monkeypatch the held-out loss run uses) and measures held-out continuation
cross-entropy under two NEW prefill-legal methods on top of the held-out loss run's methods:

  * ``probe``          -- the learned indexer (probe_model.MultiHeadProbe) selects top-s keys on EVERY
                          (layer, head), reading only (q, k, positions, scaling) -- deployable at
                          prefill (never touches mu / P).
  * ``probe_targeted`` -- top-mass everywhere, but the probe REPLACES the rows on the map's flat
                          cells (the prefill analogue of ``targeted``, whose balancing teacher reads
                          mu and is therefore decode-time only).

Integration is a RUNTIME monkeypatch of ``sparse_attn.build_selection_mask`` (``probe_patch_selection_
mask``): ``sparse_eager_attention_forward`` resolves ``build_selection_mask`` as a *module global on
every forward* (a bare name in the function body, looked up in the module
namespace at call time), so rebinding that one symbol intercepts the mask for the two probe methods
while every other selector is delegated to the ORIGINAL captured fresh at context-enter -- so any
other selectors in ``build_selection_mask`` (the deployed-selector methods included) keep working under this
patch. The forward operator itself (the masked renormalized ``m_A``, the scaling, the float32
softmax, the GQA expansion, the es reconstruction accumulators ``_SPARSE.es_sum``/``_SPARSE.es_cnt``) is
NEVER touched -- ``patch_eager`` (default fn ``sparse_eager_attention_forward``) is
reused verbatim, so the dense run stays bit-identical to the unpatched model (tests/test_probe_deploy).

Consumes the Stage-1..3 build artifacts (probe_data.py / probe_train.py / probe_offline.py) in ``<data>/`` (``meta.json`` ->
flat_cells + softmax scaling; ``probe.pt`` -> ``probe_model.load_probe``; ``probe_offline.json`` for
provenance) BY PATH only -- it never imports probe_data / probe_train / probe_offline. Eval docs are the
first 56 wikitext chunks (``capture.load_wikitext_chunks(tok, 2048, 56)``), the SAME docs the held-out loss run scores;
these are DISJOINT from the probe's train/heldout docs [64:120] (probe_config train_slice/heldout_
slice), so the downstream CE never sees a training document.

Preempt-safe: checkpoints per (method, budget, example) unit to ``<out>/ckpt_probe_deploy.pkl`` (atomic
os.replace) and resumes; SIGUSR1/SIGTERM -> checkpoint + exit 64 so the job can be resubmitted. On completion
writes ``<out>/probe_deploy.json`` (schema mirrors loss.json) + ``<out>/DEPLOY_DONE``. The
pre-registered PROBE-GO / PROBE-STOP verdict (the 25% bar of App. C) is computed by ``analyze_probe.py``
(doc-bootstrap CIs), not here.

Usage: python code/probe_deploy.py --model M --data DATA_DIR --out OUT [--smoke]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import signal
from collections import defaultdict
from contextlib import contextmanager
from typing import Dict, List, Optional, Set, Tuple

import torch

import hub
import sparse_attn
import probe_model
from measure_loss import _forward_loss                     # torch-only, safe: the scored-CE forward
from sparse_attn import _SPARSE, SparseCfg, _scatter_keep, _topmass_mask, patch_eager
from probe_config import model_tag

EXIT_REQUEUE = 64
PROBE_METHODS = ("probe", "probe_targeted")
# report/summary method order: dense (ceiling), the held-out loss run's prefill incumbents, the two probe methods, the
# decode-time balancing teacher (upper bound).
METHODS_ORDER = ["dense", "topmass", "mass_vnorm", "targeted", "probe_targeted", "probe", "balancing"]
MAP_SOURCE = "probe-train-selfmap@2048"
SEQ_LEN = 2048                                   # --seq-len
N_DOCS = 56                                      # --n-examples (eval docs; same as the held-out loss run)
DEPLOY_BUDGETS: Tuple[int, ...] = (8, 16)        # --budgets
MIN_CTX = 256

_STOP = {"flag": False}


def _request_stop(signum, frame):
    _STOP["flag"] = True


# ---------------------------------------------------------------------------
# Module-global probe state + the build_selection_mask wrapper (the prefill-legal methods)
# ---------------------------------------------------------------------------


class _ProbeState:
    """Holds the loaded probe, the softmax scaling it rescales the model logit by, the flat-cell map
    (layer -> {flat head}), and the ORIGINAL build_selection_mask captured under the patch context."""

    def __init__(self) -> None:
        self.probe: Optional["probe_model.MultiHeadProbe"] = None
        self.scaling: Optional[float] = None
        self.flat_cells: Dict[int, Set[int]] = {}
        # calibration (probe_tune.json): lambda-shrinkage toward the model ranking + the probe-effective
        # cell map. lam=1.0 / probe_cells={} == the uncalibrated behaviour (raw probe on flat).
        self.lam: float = 1.0
        self.probe_cells: Dict[int, Set[int]] = {}
        self.orig = None


_PROBE = _ProbeState()


@torch.no_grad()
def _probe_build_selection_mask(P, V, mu, layer_idx, cfg, keepable, query=None, key=None):
    """Drop-in for ``sparse_attn.build_selection_mask`` that adds the two probe methods and delegates
    every other selector to the captured original (so the held-out loss and deployed-selector methods are untouched).

    ``probe``          -- probe top-s on all heads (M starts empty, probe fills every head).
    ``probe_targeted`` -- top-mass seed everywhere, probe top-s REPLACES the flat cells' rows.
    The probe scores from (query, key) -- the same post-RoPE/post-QK-norm, GQA-expanded tensors the
    forward passes to ``build_selection_mask`` -- and never reads mu or P, so it is prefill-legal."""
    if cfg.selector not in PROBE_METHODS:
        return _PROBE.orig(P, V, mu, layer_idx, cfg, keepable, query=query, key=key)
    assert _PROBE.probe is not None and query is not None and key is not None, (
        "probe methods require a configured probe and the forward's post-RoPE query/key tensors")
    B, Hq, N, _ = P.shape
    s = min(cfg.s, N)
    if cfg.selector == "probe_targeted":
        M = _topmass_mask(P, s, keepable)                # top-mass everywhere ...
        # the calibrated probe-effective map REPLACES the flat map for the probe run when present
        # (it is a refinement WITHIN flat by construction); fall back to flat_cells when uncalibrated.
        cellmap = _PROBE.probe_cells if _PROBE.probe_cells else _PROBE.flat_cells
        heads = sorted(cellmap.get(int(layer_idx), set()))
        if not heads:                                    # no probe cell in this layer -> pure top-mass
            return M
    else:                                                # "probe": probe selects on every head
        M = torch.zeros((B, Hq, N, N), dtype=torch.bool, device=P.device)
        heads = list(range(Hq))
    # lambda-shrinkage toward the model's own ranking: S_lambda = (1-lam)*logit + lam*probe_score,
    # where logit = scaling*<q,k> (the exact quantity a fresh probe scores). lam=1 -> raw probe;
    # lam=0 -> top-mass ranking (dense at full budget either way, so this is irrelevant at s>=N).
    logits = _PROBE.scaling * (query.float() @ key.float().transpose(-2, -1))   # (B,Hq,N,N) f32
    probe_score = _PROBE.probe.score_layer(int(layer_idx), query, key, _PROBE.scaling)  # (B,Hq,N,N) f32
    S = (1.0 - _PROBE.lam) * logits + _PROBE.lam * probe_score
    hi = torch.tensor(heads, device=P.device, dtype=torch.long)
    Sh = S[:, hi].masked_fill(~keepable[:, hi], float("-inf"))            # rank over causal-valid keys
    idx = Sh.topk(s, dim=-1).indices                                     # (B,|heads|,N,s)
    Mh = _scatter_keep((B, len(heads), N, N), idx, P.device) & keepable[:, hi]
    M[:, hi] = Mh                                        # ... probe REPLACES those heads' rows
    return M


@contextmanager
def probe_patch_selection_mask():
    """Rebind ``sparse_attn.build_selection_mask`` to the probe-aware wrapper, capturing the original
    FRESH at enter (so it composes with any other patch of the same symbol) and restoring it on exit --
    even on exception. Works because ``sparse_eager_attention_forward`` resolves ``build_selection_mask``
    through the module global on every forward."""
    _PROBE.orig = sparse_attn.build_selection_mask
    sparse_attn.build_selection_mask = _probe_build_selection_mask
    try:
        yield
    finally:
        sparse_attn.build_selection_mask = _PROBE.orig
        _PROBE.orig = None


# ---------------------------------------------------------------------------
# Build-artifact loading (by path only -- never import the Stage 1-3 modules)
# ---------------------------------------------------------------------------


def _parse_flat_cells(raw) -> Dict[int, Set[int]]:
    """meta.json stores the flat-cell map as {layer: [head, ...]} (JSON coerces keys to str, sets to
    lists). Reconstruct the ``{int(layer): set(int(head))}`` sparse_attn/SparseCfg expects."""
    out: Dict[int, Set[int]] = {}
    if not raw:
        return out
    items = raw.items() if isinstance(raw, dict) else raw
    for k, v in items:
        out[int(k)] = {int(h) for h in v}
    return out


def _model_scaling(model) -> Optional[float]:
    """The softmax scaling the model's attention uses (== head_dim**-0.5 for these families), read
    off the first attention module -- the cross-check against meta.json's scaling."""
    try:
        return float(model.model.layers[0].self_attn.scaling)
    except Exception:
        for m in model.modules():
            if hasattr(m, "scaling") and hasattr(m, "num_key_value_groups"):
                try:
                    return float(m.scaling)
                except Exception:
                    pass
    return None


def _load_calibration(data_dir: str) -> Optional[dict]:
    """Load ``<data>/probe_tune.json`` (if present) into ``_PROBE.lam`` / ``_PROBE.probe_cells`` and return
    the provenance dict ``{"lambda":…, "n_probe_cells":…}`` for the report; None if absent.

    A null lambda_star means the calibration found no usable shrinkage (verdict STOP); we REFUSE to
    deploy it (a null-lambda tune file is a STOP verdict, not a lam=1.0 fallback) unless the file's
    verdict is GO. Absent file -> keep the uncalibrated behaviour (lam=1.0, no probe_cells)."""
    tune_path = os.path.join(data_dir, "probe_tune.json")
    if not os.path.exists(tune_path):
        _PROBE.lam = 1.0
        _PROBE.probe_cells = {}
        return None
    with open(tune_path) as f:
        tune = json.load(f)
    lam = tune.get("lambda_star")
    verdict = tune.get("verdict")
    if lam is None and verdict != "PROBE-TUNE-GO":
        raise RuntimeError(
            f"{tune_path} has lambda_star=null (verdict={verdict}): the calibration found no usable "
            f"lambda -> refuse to deploy. Rerun probe_tune.py, or remove the file to fall back to the "
            f"raw probe (lam=1.0).")
    _PROBE.lam = float(lam) if lam is not None else 1.0
    _PROBE.probe_cells = _parse_flat_cells(tune.get("probe_cells"))
    n_probe = sum(len(v) for v in _PROBE.probe_cells.values())
    print(f"=== the prefill probe calibration: lambda={_PROBE.lam:g}, probe_cells={n_probe} "
          f"(source {tune_path}, verdict {verdict}) ===", flush=True)
    return {"lambda": _PROBE.lam, "n_probe_cells": n_probe}


def _load_artifacts(data_dir: str, model, dev: str) -> Tuple[Dict[int, Set[int]], float, str, str,
                                                             Optional[dict]]:
    """Load meta.json (flat_cells + scaling), probe.pt, and (if present) probe_tune.json into ``_PROBE``;
    return (flat_cells, scaling, probe_path, offline_path, tune_report). Cross-checks the meta scaling
    against the live model's attention scaling and warns (does not abort) on mismatch."""
    meta_path = os.path.join(data_dir, "meta.json")
    probe_path = os.path.join(data_dir, "probe.pt")
    offline_path = os.path.join(data_dir, "probe_offline.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"missing {meta_path} (Stage-1/2 build artifact)")
    if not os.path.exists(probe_path):
        raise FileNotFoundError(f"missing {probe_path} (Stage-2 probe checkpoint)")
    with open(meta_path) as f:
        meta = json.load(f)
    flat_cells = _parse_flat_cells(meta.get("flat_cells"))

    probe, _ = probe_model.load_probe(probe_path, dev)      # returns f32 eval grad-free on dev
    _PROBE.probe = probe
    tune_report = _load_calibration(data_dir)

    ms = _model_scaling(model)
    scaling = meta.get("scaling")
    if scaling is None:
        if ms is None:
            raise RuntimeError("meta.json has no 'scaling' and the model exposes no attention "
                               "scaling attribute to fall back on")
        print(f"WARNING: meta.json has no 'scaling'; falling back to the model attribute {ms}",
              flush=True)
        scaling = ms
    else:
        scaling = float(scaling)
        if ms is not None and not math.isclose(scaling, ms, rel_tol=1e-3, abs_tol=1e-6):
            print(f"WARNING: meta scaling {scaling} != model.self_attn.scaling {ms} "
                  f"(rel>1e-3); using the meta value the probe was trained with", flush=True)
    _PROBE.scaling = scaling
    _PROBE.flat_cells = flat_cells
    return flat_cells, scaling, probe_path, offline_path, tune_report


# ---------------------------------------------------------------------------
# Units + driver
# ---------------------------------------------------------------------------


def _units(budgets: Tuple[int, ...]) -> List[Tuple[str, int]]:
    """(method, s) units: dense at s=0 (budget-free, mirrors measure_loss), the prefill methods + probe methods
    at every budget, balancing (the decode-time teacher) only at s=8."""
    per_method = {
        "dense": [0],
        "topmass": list(budgets),
        "mass_vnorm": list(budgets),
        "targeted": list(budgets),
        "probe_targeted": list(budgets),
        "probe": list(budgets),
        "balancing": [8],
    }
    units: List[Tuple[str, int]] = []
    for method in METHODS_ORDER:
        units += [(method, s) for s in per_method[method]]
    return units


def run(model_id: str, data_dir: str, out: str, smoke: bool = False) -> int:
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

    n_docs = 4 if smoke else N_DOCS
    budgets: Tuple[int, ...] = (8,) if smoke else DEPLOY_BUDGETS
    seqs = load_wikitext_chunks(tok, SEQ_LEN, n_docs)     # first n docs -- disjoint from train [64:120]
    if not seqs:
        raise RuntimeError("no wikitext chunks captured; check seq_len / dataset access")

    flat_cells, scaling, probe_path, offline_path, tune_report = _load_artifacts(data_dir, model, dev)
    n_flat = sum(len(v) for v in flat_cells.values())
    n_total = n_layers * Hq
    flat_frac = (n_flat / n_total) if n_total else float("nan")

    units = _units(budgets)
    max_budget = max(budgets)
    cal_txt = (f"lam={_PROBE.lam:g} probe_cells={tune_report['n_probe_cells']}" if tune_report
               else "uncalibrated (lam=1.0)")
    print(f"=== the prefill probe deploy {model_id}: {len(seqs)}x{SEQ_LEN} tok, {n_layers} layers, Hq={Hq}, "
          f"methods={METHODS_ORDER}, budgets={budgets}, map={MAP_SOURCE} flat {n_flat}/{n_total} "
          f"(frac={flat_frac:.4f}), cal[{cal_txt}], scaling={scaling:.6g}, probe={probe_path}, "
          f"dev={dev}/{dtype}, job={os.environ.get('SLURM_JOB_ID', 'NA')}"
          f"{' [SMOKE]' if smoke else ''} ===", flush=True)

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    os.makedirs(out, exist_ok=True)
    ckpt_path = os.path.join(out, "ckpt_probe_deploy.pkl")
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

    with probe_patch_selection_mask(), patch_eager(model):
        for ex, ids in enumerate(seqs):
            for (method, s) in units:
                if (method, s, ex) in done:
                    continue
                budget = s if s > 0 else max_budget           # dense: budget irrelevant (returns early)
                _SPARSE.cfg = SparseCfg(
                    selector=method, s=budget, min_ctx=MIN_CTX, outlier_alpha=0.25, max_swaps=6,
                    pool_c=8, pool_t=8, row_chunk=1024, flat_cells=flat_cells)
                _SPARSE.reset()
                nll, ntok = _forward_loss(model, ids, dev, MIN_CTX)
                cells: Dict[Tuple[int, int], list] = {}
                for li in _SPARSE.es_sum:                         # per-head es for this doc (sparse methods)
                    ssum, scnt = _SPARSE.es_sum[li], _SPARSE.es_cnt[li]
                    for h in range(ssum.numel()):
                        c = float(scnt[h])
                        if c > 0:
                            cells[(li, int(h))] = [float(ssum[h]), c]
                results[(method, s, ex)] = {"nll": nll, "ntok": ntok, "cells": cells}
                done.add((method, s, ex))
                _save_ckpt()                                   # checkpoint per unit (atomic replace)
                if _STOP["flag"]:
                    print(f"=== signal: checkpointed {len(results)} units; exit {EXIT_REQUEUE} for "
                          f"requeue ===", flush=True)
                    return EXIT_REQUEUE
            print(f"  example {ex} done ({len(results)} units)", flush=True)

    _SPARSE.cfg = None
    if dev == "cuda":
        print(f"=== peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB ===",
              flush=True)
    report = _aggregate_and_report(model_id, results, flat_cells, n_flat, n_total, flat_frac,
                                   len(seqs), budgets, probe_path, offline_path, tune_report)
    with open(os.path.join(out, "probe_deploy.json"), "w") as f:
        json.dump(report, f, indent=2)
    _print_summary(report)
    open(os.path.join(out, "DEPLOY_DONE"), "w").close()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return 0


def _aggregate_and_report(model_id, results, flat_cells, n_flat, n_total, flat_frac, n_docs,
                          budgets, probe_path, offline_path, tune_report=None) -> dict:
    """Pool the per-unit rows into the loss.json-shaped report (ppl / recon / per_doc /
    per_cell). Reconstruction es is pooled per (layer, head) across docs and split flat vs non-flat
    (es_flat_mean / es_peaked_mean) by the flat-cell map, exactly as measure_loss._aggregate_and_report
    does."""
    flat_set = {(li, h) for li, hs in flat_cells.items() for h in hs}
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
            "model": model_id, "tag": model_tag(model_id), "seq_len": SEQ_LEN, "content": "prose",
            "n_examples": n_docs, "min_ctx": MIN_CTX, "budgets": list(budgets), "arms": METHODS_ORDER,
            "map_source": MAP_SOURCE, "probe": probe_path, "offline": offline_path,
            "flat_frac": flat_frac, "n_flat_cells": n_flat, "n_total_cells": n_total,
            "tune": tune_report,                         # {lambda, n_probe_cells} or null (uncalibrated)
            "verdict": "see analyze_probe",
        },
        "ppl": {a: dict(v) for a, v in ppl.items()},
        "recon": {a: dict(v) for a, v in recon.items()},
        "per_doc": per_doc,
        "per_cell": per_cell,
    }


def _print_summary(report: dict) -> None:
    print("\n=== the prefill probe deploy: held-out continuation CE (nats) / ppl at matched budget ===", flush=True)
    for method in METHODS_ORDER:
        by_s = report["ppl"].get(method, {})
        for s, d in sorted(by_s.items(), key=lambda kv: int(kv[0])):
            rc = report["recon"].get(method, {}).get(s, {})
            esf = rc.get("es_flat_mean", float("nan"))
            print(f"  {method:14s} s={s:>2}  ce={d['ce']:.4f}  ppl={d['ppl']:.3f}  "
                  f"es_flat={esf:.4f}  n_tok={d['n_tokens']}", flush=True)
    rep = report["report"]
    print(f"\n  map: {rep['map_source']}  flat_frac={rep['flat_frac']:.4f}  "
          f"(PROBE-GO / PROBE-STOP verdict: run analyze_probe.py)", flush=True)


def main(argv=None):
    global SEQ_LEN, N_DOCS, DEPLOY_BUDGETS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--data", required=True, help="build-artifact dir (meta.json, probe.pt, "
                                                  "probe_offline.json); default runs/probe_<tag>")
    ap.add_argument("--out", required=True, help="output dir for probe_deploy.json + DEPLOY_DONE")
    ap.add_argument("--smoke", action="store_true", help="4 docs, budgets (8,) -- CPU/GPU smoke")
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN, help="eval context length")
    ap.add_argument("--n-examples", type=int, default=N_DOCS, help="eval documents")
    ap.add_argument("--budgets", type=int, nargs="+", default=list(DEPLOY_BUDGETS), help="key budgets")
    hub.add_args(ap)
    args = ap.parse_args(argv)
    hub.configure(args)
    SEQ_LEN, N_DOCS, DEPLOY_BUDGETS = int(args.seq_len), int(args.n_examples), tuple(args.budgets)
    return run(args.model, args.data, args.out, smoke=args.smoke)


if __name__ == "__main__":
    raise SystemExit(main())
