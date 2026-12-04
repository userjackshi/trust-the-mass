"""The selector audit -- offline audit of the deployed selectors.

Re-runs the deterministic dense measurement capture per family, and for every already-captured instance
(query row ``i``: ``p = P[i,:i+1]``, ``v = V[:i+1]``, budget ``s``) scores each field method's
subset rule with the SAME ES oracle used for the dropped-mass measurement -- testing whether the dropped
mass predicts each method's failure locus a priori and tracks the gap ``es(A_method)/ES``
-- cheaply, with NO new forward beyond the measurement capture and no GPU beyond it.

Two captures per example (both eager): forward A = ``capture_qk_eff`` (effective post-RoPE/post-QK-norm
q rows + keys for Quest), forward B = ``capture_heads`` (dense P via output_attentions + V). Per
(layer, head): the captured q/K are hard-verified against the dense attention row (``verify_qk_row``
< 4e-3 or abort), then each method becomes a subset (``eviction_rules``) and ``evaluate_selectors`` emits one
SLIM record per (row, budget). Records carry only es values + the dropped-mass scalars; all ratios
(es_method/ES, headroom AUC, allocator comparisons) are computed at analysis time (analyze_selectors).

AUC GATE (pre-registered; verdict computed downstream by analyze_selectors, text recorded here):
  The dropped-mass prediction holds iff pooled AUC(dropped_mass -> es_method >= 1.11*ES) >= 0.70
  for >= 3 of 4 mass-based methods (SnapKV, H2O, TOVA-cf, Quest) on >= 3 of 4 families, AND StreamingLLM's AUC is not within
  0.05 of the weakest passing mass-based method (the positional control must fail the test informatively).
  The es_method/ES distribution is descriptive. Any qk-verify diff >= 4e-3 is an ABORT.

Both readings are recorded: *per-query adaptation* (es_snapkv, es_h2o, es_quest --
an upper bound on each method, conservative for each claim) and *cache-faithful* (es_snapkv_cf,
es_h2o_cf, es_tova_cf -- one kept set serves all future queries, the harder uniform-over-queries
reading), so the two bracket each method.

Preempt-safe (clones ``measure_heads.py``): checkpoints per (example,layer,head) unit to
``<out>/ckpt_records.pkl`` (records + the running qk-max / tova-identity aux), resumes from it, exits
64 on SIGUSR1/SIGTERM so the job can be resubmitted, and writes ``<out>/selectors.json`` (``{report, records}``)
+ ``<out>/DONE`` only on completion. CPU math is unit-tested in tests/test_eviction_rules.py and the
capture/driver-inner-loop in tests/test_audit_selectors.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import signal
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

import hub
from capture import capture_heads, capture_qk_eff, load_wikitext_chunks, query_rows, verify_qk_row
from eviction_rules import (
    build_method_subsets, evaluate_selectors, h2o_prefix, sequential_evict, tova_pq_subset,
)
from metrics import topmass_subset
from best_subset import OracleConfig

CKPT_EVERY = 4                              # checkpoint every N (example,layer,head) units
EXIT_REQUEUE = 64                           # driver -> caller: "interrupted, rerun to resume"
QK_ABORT = 4e-3                             # hard RuntimeError if any qk-verify diff reaches this
TOVA_IDENTITY_SAMPLES = 100                 # instances on which tova_pq == topmass is asserted

_STOP = {"flag": False}


def _request_stop(signum, frame):           # SIGUSR1/SIGTERM from a scheduler time-limit/preemption signal
    _STOP["flag"] = True


def _parse_layers(spec: str, n_layers: int) -> Tuple[int, ...]:
    """'all' | 'a:b' | 'a-b' (range) | 'a,b,c' (list) | 'a' -> tuple of valid layer indices."""
    if spec == "all":
        layers = tuple(range(n_layers))
    elif "," in spec:
        layers = tuple(int(x) for x in spec.split(","))
    elif ":" in spec or "-" in spec:
        sep = ":" if ":" in spec else "-"
        a, b = (int(x) for x in spec.split(sep))
        layers = tuple(range(a, b))
    else:
        layers = (int(spec),)
    return tuple(l for l in layers if 0 <= l < n_layers)


# ---------------------------------------------------------------------------
# Per-(layer, head) inner loop -- the unit exercised by tests/test_audit_selectors.py
# ---------------------------------------------------------------------------


def evaluate_head(P: Tensor, V: Tensor, K_head: Tensor, q_rows_h: Tensor, scaling: float,
                  rows: List[int], budgets: List[int], oracle_cfg: OracleConfig, *,
                  example: int, layer: int, head: int, kernel: int, pool: str, model_dtype,
                  compute_cf: bool = True, qk_thresh: float = QK_ABORT
                  ) -> Tuple[List[dict], float]:
    """All SLIM records for one (layer, head) -> (records, max_qk_diff). Verifies the captured q/K
    against the dense attention row per sampled row (hard RuntimeError at diff >= qk_thresh), then
    precomputes h2o_prefix + (if compute_cf) the sequential_evict kept sets, and evaluates every
    (row, budget) via build_method_subsets + evaluate_selectors. Budgets with s >= i+1 are skipped
    (measure_heads precedent); es_snapkv_cf is omitted for the first sampled row (no previous kept set).

    P (N,N) cpu; V (N,d) cpu; K_head (N,hd) the captured post-RoPE/post-norm keys of this q-head's
    kv-head; q_rows_h (R,hd) the captured post-RoPE/post-norm queries; scaling the attention scale."""
    max_diff = 0.0
    for r_idx, i in enumerate(rows):
        diff = verify_qk_row(P[i, : i + 1], q_rows_h[r_idx], K_head, i, scaling, model_dtype)
        if diff >= qk_thresh:
            raise RuntimeError(
                f"the selector audit ABORT: qk-verify diff {diff:.3e} >= {qk_thresh} at example {example} layer "
                f"{layer} head {head} row {i}; the captured q/K disagree with the model's attention.")
        max_diff = max(max_diff, diff)

    h2o_cum = h2o_prefix(P)
    seq: Dict[Tuple[int, str], Dict[int, Tensor]] = {}
    if compute_cf:
        for s in budgets:
            seq[(s, "tova")] = sequential_evict(P, s, "tova", rows)
            seq[(s, "h2o")] = sequential_evict(P, s, "h2o", rows, r_recent=s // 2)

    recs: List[dict] = []
    snap_prev: Dict[int, Optional[Tensor]] = {s: None for s in budgets}
    for r_idx, i in enumerate(rows):
        p = P[i, : i + 1]
        v = V[: i + 1]
        colmass_i = h2o_cum[i]
        for s in budgets:
            if s >= p.numel():
                continue
            tova_cf = seq[(s, "tova")][i] if compute_cf else None
            h2o_cf = seq[(s, "h2o")][i] if compute_cf else None
            snap_cf = snap_prev[s] if compute_cf else None
            subsets = build_method_subsets(P, i, s, q_rows_h[r_idx], K_head, colmass_i,
                                           tova_cf, h2o_cf, snap_cf, kernel=kernel, pool=pool)
            rec = evaluate_selectors(p, v, s, oracle_cfg, subsets)
            rec.update(example=int(example), layer=int(layer), head=int(head), row=int(i))
            recs.append(rec)
            snap_prev[s] = subsets["snapkv"]
    return recs, max_diff


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(args) -> int:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dev = hub.device()
    budgets = [int(x) for x in args.budgets.split()]
    oracle_cfg = OracleConfig(pool_extra=args.pool_extra, exact_cap=args.exact_cap)

    mc = AutoConfig.from_pretrained(args.model, **hub.rev())
    Hq, Hkv = mc.num_attention_heads, mc.num_key_value_heads
    hd = getattr(mc, "head_dim", mc.hidden_size // Hq)
    rep = Hq // Hkv
    layers = _parse_layers(args.layers, mc.num_hidden_layers)
    family = getattr(mc, "model_type", type(mc).__name__)
    tok = AutoTokenizer.from_pretrained(args.model, **hub.rev())
    model = AutoModelForCausalLM.from_pretrained(
        args.model, **hub.rev(), dtype=torch.bfloat16, attn_implementation="eager").to(dev).eval()
    model_dtype = next(model.parameters()).dtype

    seqs = load_wikitext_chunks(tok, args.seq_len, args.n_examples)
    if not seqs:
        raise RuntimeError("no wikitext chunks captured; check seq_len / dataset access")
    print(f"=== selector audit {args.model} ({family}): {len(seqs)} x {args.seq_len} tok, layers "
          f"{layers[0]}-{layers[-1]} ({len(layers)}), Hq={Hq} Hkv={Hkv} hd={hd}, budgets={budgets}, "
          f"rows/head={args.rows_per_head}, snap={args.snap_pool}/k{args.snap_kernel}, "
          f"cf={not args.no_cf}, job={os.environ.get('SLURM_JOB_ID','NA')} ===", flush=True)

    # ---- resumable record collection (checkpoint per (example,layer,head) unit) ----
    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    os.makedirs(args.out, exist_ok=True)
    ckpt_path = os.path.join(args.out, "ckpt_records.pkl")
    records: List[dict] = []
    aux = {"qk_max": 0.0, "tova_ok": True, "tova_checked": 0}
    done = set()
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            blob = pickle.load(f)
        records, aux = blob["records"], blob["aux"]
        done = {(r["example"], r["layer"], r["head"]) for r in records}
        print(f"=== resumed: {len(records)} records, {len(done)} units, qk_max={aux['qk_max']:.2e} ===",
              flush=True)

    def _save_ckpt():
        tmp = ckpt_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"records": records, "aux": aux}, f)
        os.replace(tmp, ckpt_path)                              # atomic

    n_units_ex = len(layers) * Hq
    units = 0
    for ex, ids in enumerate(seqs):
        if sum(1 for (e, _, _) in done if e == ex) >= n_units_ex:
            continue                                            # whole example done; skip its forwards
        rows_ex = query_rows(ids.numel(), args.rows_per_head, args.min_ctx)
        qk = capture_qk_eff(model, ids, layers, Hq=Hq, Hkv=Hkv, hd=hd, device=dev, rows=rows_ex)
        for li, h, P, V, _K in capture_heads(model, ids, layers, Hq=Hq, Hkv=Hkv, hd=hd,
                                             device=dev, want_keys=False):
            if (ex, li, h) in done:
                continue
            q_rows_l, K_eff_l, scaling = qk[li]
            P_cpu = P.float().cpu()
            V_cpu = V.float().cpu()
            K_head = K_eff_l[:, h // rep, :]                    # (N,hd) captured post-RoPE keys
            q_rows_h = q_rows_l[:, h, :]                        # (R,hd) captured post-RoPE queries
            recs, qkd = evaluate_head(P_cpu, V_cpu, K_head, q_rows_h, scaling, rows_ex, budgets,
                                      oracle_cfg, example=ex, layer=li, head=h,
                                      kernel=args.snap_kernel, pool=args.snap_pool,
                                      model_dtype=model_dtype, compute_cf=not args.no_cf)
            records.extend(recs)
            aux["qk_max"] = max(aux["qk_max"], qkd)
            if aux["tova_checked"] < TOVA_IDENTITY_SAMPLES:     # sample the TOVA-pq == top-mass identity
                for i in rows_ex[:1]:
                    for s in budgets:
                        if s < i + 1 and aux["tova_checked"] < TOVA_IDENTITY_SAMPLES:
                            p = P_cpu[i, : i + 1]
                            if not torch.equal(tova_pq_subset(p, s), topmass_subset(p, s)):
                                aux["tova_ok"] = False
                            aux["tova_checked"] += 1
            done.add((ex, li, h))
            units += 1
            if units % CKPT_EVERY == 0:
                _save_ckpt()
            if _STOP["flag"]:
                _save_ckpt()
                print(f"=== signal: checkpointed {len(records)} records ({len(done)} units); "
                      f"exit {EXIT_REQUEUE} ===", flush=True)
                return EXIT_REQUEUE
        _save_ckpt()
        print(f"  example {ex} done ({len(records)} records, qk_max={aux['qk_max']:.2e})", flush=True)

    # ---- report (AUC-gate text + audit metadata; verdict/AUC computed by analyze_selectors) ----
    auc_gate = ("The dropped-mass prediction holds iff pooled AUC(dropped_mass -> es_method >= 1.11*ES) "
                ">= 0.70 for >= 3 of 4 mass-based methods (snapkv, h2o, tova_cf, quest) on >= 3 of 4 "
                "families, AND StreamingLLM's AUC is not within 0.05 of the weakest passing mass-based "
                "method. The es_method/ES distribution is descriptive. Any qk-verify diff >= 4e-3 is an abort.")
    report = {
        "model": args.model, "family": family, "seq_len": args.seq_len, "examples": len(seqs),
        "content": "prose", "layers": list(layers), "budgets": budgets,
        "rows_per_head": args.rows_per_head, "min_ctx": args.min_ctx, "cf": not args.no_cf,
        "n_instances": len(records),
        "auc_gate": auc_gate,
        "tova_pq_identity": {"checked": aux["tova_checked"], "all_equal": bool(aux["tova_ok"]),
                             "note": "TOVA per-query keeps top-s current attention == topmass_subset(p,s)"},
        "qk_verify": {"family": family, "max_abs_diff": float(aux["qk_max"]), "threshold": QK_ABORT,
                      "note": "hard RuntimeError if any per-row diff >= threshold"},
        "hyperparams": {
            "snapkv_window": "w(s)=max(1,min(32,s//2))",
            "snapkv_pool": args.snap_pool, "snapkv_kernel": args.snap_kernel,
            "snapkv_pool_note": "released SnapKV default is avgpool/k5; pre-registered choice is max/k7",
            "h2o_split": "heavy:recent=1:1, r=floor(s/2)",
            "quest_page": "page(s)=max(2,s//4), n=s//page; corner-bound + exact-logit trim to s",
            "quest_p16_budgets": [16, 32],
            "streaming_sinks": "n_sink(s)=min(4,s//2)",
        },
        "oracle": {"pool_extra": oracle_cfg.pool_extra, "exact_cap": oracle_cfg.exact_cap,
                   "win_tol": oracle_cfg.win_tol, "max_swaps": oracle_cfg.max_swaps},
    }

    if not aux["tova_ok"]:
        raise RuntimeError("the selector audit ABORT: TOVA per-query != topmass on a sampled instance (identity broken).")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "selectors.json"), "w") as f:
        json.dump({"report": report, "records": records}, f, indent=2)
    print(f"\nwrote {args.out}/selectors.json  ({len(records)} instances)  qk_max="
          f"{aux['qk_max']:.2e}  tova_id_ok={aux['tova_ok']} ({aux['tova_checked']} checked)", flush=True)
    open(os.path.join(args.out, "DONE"), "w").close()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--n-examples", type=int, default=3)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--budgets", default="4 8 16 32")
    ap.add_argument("--rows-per-head", type=int, default=6)
    ap.add_argument("--min-ctx", type=int, default=256)
    ap.add_argument("--pool-extra", type=int, default=24)
    ap.add_argument("--exact-cap", type=int, default=200_000)
    ap.add_argument("--snap-kernel", type=int, default=7)
    ap.add_argument("--snap-pool", default="max", choices=["max", "avg"])
    ap.add_argument("--no-cf", action="store_true",
                    help="skip the cache-faithful methods (es_snapkv_cf/es_h2o_cf/es_tova_cf)")
    ap.add_argument("--out", required=True)
    hub.add_args(ap)
    args = ap.parse_args(argv)
    hub.configure(args)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
