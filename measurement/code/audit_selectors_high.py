"""High-budget selector audit -- de-saturated method-headroom audit at NATIVE budgets (a follow-on to audit_selectors.py).

Motivation (from the selector audit result). At the per-query budgets ``s <= 32`` the binary headroom label
"method leaves >= 11% headroom over pool-ES" SATURATES: every deployed rule leaves headroom on
~75-99% of instances, so the label's base rate is degenerate and its AUC is uninformative (pooled
0.49-0.64, mass rules and the positional control alike). This driver re-tests the dropped-mass prediction's BINARY
form in the regime that admits it -- the methods' NATIVE deployment budgets ``s in {64,128,256}``,
where top-mass no longer trivially wins, so the headroom fraction can de-saturate.

At native budgets the exact-ES oracle is combinatorially infeasible (``C(s+c, s)`` at ``s=256`` admits
essentially no challengers under the 200k cap, so a pool-ES would be a near-empty search), so the high-budget selector audit
drops the ES oracle entirely and compares each method against the two DEPLOYABLE references:
  * **es_mass** -- top-mass, the deployed incumbent (TOVA per-query == top-mass), exact.
  * **es_bal**  -- the balancing subset (``candidate_pool`` + ``balancing_subset``, pool_extra 24,
                   max_swaps capped at 8). This is a HEURISTIC reference: a bounded-swap greedy over a
                   finite pool, so ``es_bal >= the true balancing optimum`` -- it is one-sided the
                   WRONG way. Hence the label "method leaves headroom over es_bal" (``es_method >=
                   1.11*es_bal``) is CONSERVATIVE: a higher threshold than 1.11x the true optimum, so
                   the headroom-vs-bal fraction is if anything under-reported, never inflated.

Method subsets come from the selector library (``eviction_rules.build_method_subsets``), with two native-budget notes:
  * **SnapKV** window ``w(s) = max(1, min(32, s//2)) = 32`` at all three budgets -- i.e. the CANONICAL
    SnapKV observation window (32) that the released LongBench numbers use, not a shrunken proxy.
  * **Quest** at its adapted page ``max(2, s//4)`` (16 / 32 / 64 at s = 64/128/256) AND the canonical
    ``quest_p16`` (page 16) at ALL THREE budgets. At ``s <= 32`` the selector audit could only run page 16
    at ``s in {16,32}``; at native budgets page 16 is squarely IN-REGIME (a page holds a fraction of
    the budget, as Quest intends), so ``quest_p16`` is the paper-faithful Quest here and is recorded
    for every budget. (At ``s=64`` the adapted page IS 16, so ``quest`` == ``quest_p16`` there.)
  * cache-faithful sims (``tova_cf`` / ``h2o_cf`` / ``snapkv_cf``) are fine at these budgets.

SLIM record (no ES / nonmass_wins / es_exact -- there is no oracle): {example, layer, head, row, s, N,
es_mass, es_bal, dropped_mass, es_snapkv, es_snapkv_cf?, es_h2o, es_h2o_cf, es_tova_cf, es_quest,
es_quest_p16, es_quest_oracle, es_streaming}. ``es_snapkv_cf`` is omitted at the first sampled row
(staleness needs a previous kept set), exactly as the selector audit.

PRE-REGISTERED report text (high-budget AUC check; verdict computed downstream by analyze_selectors_high):
  the dropped-mass prediction's binary AUC form, tested in the regime that admits it: labels = es_method >= 1.11*es_mass
  (vs the deployable incumbent) and >= 1.11*es_bal (vs the cheap optimum); expectation: frac_headroom
  de-saturates and AUC(dropped_mass -> headroom-vs-mass) >= 0.70 for the mass-anchored rules would
  support the dropped-mass prediction's original form; reported either way.

Preempt-safe (clones ``audit_selectors.py``): two captures per example (forward A = ``capture_qk_eff`` for
Quest's effective q/K, forward B = ``capture_heads`` for dense P/V), a per-row qk-verify with a hard
abort at ``>= 4e-3``, checkpoints per (example,layer,head) unit to ``<out>/ckpt_records.pkl``, resumes
from it, exits 64 on SIGUSR1/SIGTERM so the job can be resubmitted, and writes ``<out>/selectors_high.json``
(``{report, records}``) + ``<out>/DONE`` only on completion.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import signal
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

import hub
from capture import capture_heads, capture_qk_eff, load_wikitext_chunks, query_rows, verify_qk_row
from eviction_rules import (
    build_method_subsets, h2o_prefix, quest_corners, quest_subset, sequential_evict, tova_pq_subset,
)
from metrics import dropped_mass, es, mean_mu, topmass_subset
from best_subset import balancing_subset, candidate_pool

CKPT_EVERY = 4                              # checkpoint every N (example,layer,head) units
EXIT_REQUEUE = 64                           # driver -> caller: "interrupted, rerun to resume"
QK_ABORT = 4e-3                             # hard RuntimeError if any qk-verify diff reaches this
TOVA_IDENTITY_SAMPLES = 100                 # instances on which tova_pq == topmass is asserted
QUEST_P16_PAGE = 16                         # canonical Quest page size, recorded at every native budget

REPORT_TEXT = (
    "the dropped-mass prediction's binary AUC form, tested in the regime that admits it: labels = es_method >= "
    "1.11*es_mass (vs the deployable incumbent) and >= 1.11*es_bal (vs the cheap optimum); "
    "expectation: frac_headroom de-saturates and AUC(dropped_mass -> headroom-vs-mass) >= 0.70 for "
    "the mass-anchored rules would support the dropped-mass prediction's original form; reported either way.")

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
# Per-instance no-oracle evaluation (SLIM record) -- top-mass + balancing references only
# ---------------------------------------------------------------------------


def evaluate_selectors_high(p: Tensor, v: Tensor, s: int, pool_extra: int, max_swaps: int,
                    subsets: Dict[str, Optional[Tensor]]) -> Dict[str, float]:
    """One SLIM the high-budget selector audit record for instance (p, v) at native budget s. NO ES oracle (infeasible here):
    the references are the two DEPLOYABLE selectors.

    es_mass = es(A*) (exact, the deployed incumbent); es_bal = es(balancing subset) over
    ``candidate_pool(.., n_chall=min(pool_extra, N-s))`` with ``balancing_subset(.., max_swaps)`` -- a
    HEURISTIC reference, one-sided the WRONG way (bounded swaps over a finite pool => es_bal >= the true
    balancing optimum), so downstream "headroom vs bal" is conservative. Then es_<name> = es(p, v,
    A_name, mu) for each non-None method subset (the SAME es() as the references, so ratios are
    internally consistent). Fields: s, N, es_mass, es_bal, dropped_mass, es_snapkv, [es_snapkv_cf],
    es_h2o, es_h2o_cf, es_tova_cf, es_quest, es_quest_p16, es_quest_oracle, es_streaming."""
    p = p.double()
    v = v.double()
    mu = mean_mu(p, v)
    N = int(p.numel())
    Astar = topmass_subset(p, s)
    es_mass = es(p, v, Astar, mu)
    n_chall = min(int(pool_extra), max(0, N - int(s)))
    pool_bal = candidate_pool(p, v, s, mu, n_chall)
    _A_bal, es_bal, _n = balancing_subset(p, v, s, mu, pool_bal, int(max_swaps))
    rec: Dict[str, float] = {
        "s": int(s),
        "N": N,
        "es_mass": es_mass,
        "es_bal": es_bal,
        "dropped_mass": dropped_mass(p, Astar),
    }
    for name, A in subsets.items():
        if A is None:
            continue
        rec["es_" + name] = es(p, v, A.to(torch.long), mu)
    return rec


# ---------------------------------------------------------------------------
# Per-(layer, head) inner loop -- the unit exercised by tests/test_audit_selectors_high.py
# ---------------------------------------------------------------------------


def evaluate_head(P: Tensor, V: Tensor, K_head: Tensor, q_rows_h: Tensor, scaling: float,
                  rows: List[int], budgets: List[int], *, pool_extra: int, max_swaps: int,
                  example: int, layer: int, head: int, kernel: int, pool: str, model_dtype,
                  compute_cf: bool = True, qk_thresh: float = QK_ABORT
                  ) -> Tuple[List[dict], float]:
    """All SLIM records for one (layer, head) -> (records, max_qk_diff). Verifies the captured q/K
    against the dense attention row per sampled row (hard RuntimeError at diff >= qk_thresh), then
    precomputes h2o_prefix + (if compute_cf) the sequential_evict kept sets, and evaluates every
    (row, budget) via build_method_subsets (+ quest_p16 at EVERY budget) + evaluate_selectors_high. Budgets
    with s >= i+1 are skipped (measure_heads precedent); es_snapkv_cf is omitted for the first sampled
    row (no previous kept set).

    P (N,N) cpu; V (N,d) cpu; K_head (N,hd) the captured post-RoPE/post-norm keys of this q-head's
    kv-head; q_rows_h (R,hd) the captured post-RoPE/post-norm queries; scaling the attention scale."""
    max_diff = 0.0
    for r_idx, i in enumerate(rows):
        diff = verify_qk_row(P[i, : i + 1], q_rows_h[r_idx], K_head, i, scaling, model_dtype)
        if diff >= qk_thresh:
            raise RuntimeError(
                f"the high-budget selector audit ABORT: qk-verify diff {diff:.3e} >= {qk_thresh} at example {example} layer "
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
            # quest_p16 (canonical page 16) at EVERY native budget -- in-regime here, unlike the selector audit,
            # which only ran it at s in {16,32}; overwrite build_method_subsets' None.
            corners16 = quest_corners(K_head[: i + 1], QUEST_P16_PAGE)
            subsets["quest_p16"] = quest_subset(q_rows_h[r_idx], corners16, K_head, i, s, QUEST_P16_PAGE)
            rec = evaluate_selectors_high(p, v, s, pool_extra, max_swaps, subsets)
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
    print(f"=== high-budget selector audit {args.model} ({family}): {len(seqs)} x {args.seq_len} tok, layers "
          f"{layers[0]}-{layers[-1]} ({len(layers)}), Hq={Hq} Hkv={Hkv} hd={hd}, budgets={budgets}, "
          f"rows/head={args.rows_per_head}, snap={args.snap_pool}/k{args.snap_kernel} w=32, "
          f"pool_extra={args.pool_extra} max_swaps={args.max_swaps}, cf={not args.no_cf}, "
          f"job={os.environ.get('SLURM_JOB_ID','NA')} ===", flush=True)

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
                                      pool_extra=args.pool_extra, max_swaps=args.max_swaps,
                                      example=ex, layer=li, head=h, kernel=args.snap_kernel,
                                      pool=args.snap_pool, model_dtype=model_dtype,
                                      compute_cf=not args.no_cf)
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

    # ---- report (pre-registered text + audit metadata; AUC/verdict computed by analyze_selectors_high) ----
    report = {
        "model": args.model, "family": family, "seq_len": args.seq_len, "examples": len(seqs),
        "content": "prose", "layers": list(layers), "budgets": budgets,
        "rows_per_head": args.rows_per_head, "min_ctx": args.min_ctx, "cf": not args.no_cf,
        "n_instances": len(records),
        "references": {"es_mass": "top-mass (deployed incumbent; exact)",
                       "es_bal": "balancing subset (candidate_pool + balancing_subset)"},
        "report_text": REPORT_TEXT,
        "es_bal_note": ("heuristic reference: bounded max_swaps over a finite pool => es_bal >= the "
                        "true balancing optimum (one-sided the WRONG way), so 'headroom vs bal' "
                        "(es_method >= 1.11*es_bal) is CONSERVATIVE / under-reports headroom."),
        "tova_pq_identity": {"checked": aux["tova_checked"], "all_equal": bool(aux["tova_ok"]),
                             "note": "TOVA per-query keeps top-s current attention == topmass_subset(p,s)"},
        "qk_verify": {"family": family, "max_abs_diff": float(aux["qk_max"]), "threshold": QK_ABORT,
                      "note": "hard RuntimeError if any per-row diff >= threshold"},
        "hyperparams": {
            "snapkv_window": "w(s)=max(1,min(32,s//2))=32 at s in {64,128,256} (canonical SnapKV window)",
            "snapkv_pool": args.snap_pool, "snapkv_kernel": args.snap_kernel,
            "snapkv_pool_note": "released SnapKV default is avgpool/k5; pre-registered choice is max/k7",
            "h2o_split": "heavy:recent=1:1, r=floor(s/2)",
            "quest_page": "adapted page(s)=max(2,s//4)=16/32/64 at s=64/128/256; corner-bound + exact trim",
            "quest_p16": "canonical page 16 recorded at EVERY native budget (in-regime here)",
            "streaming_sinks": "n_sink(s)=min(4,s//2)=4",
        },
        "oracle": {"pool_extra": args.pool_extra, "max_swaps": args.max_swaps,
                   "note": "no ES oracle at native budgets (combinatorially infeasible); es_bal is the "
                           "cheap optimum reference"},
    }

    if not aux["tova_ok"]:
        raise RuntimeError("the high-budget selector audit ABORT: TOVA per-query != topmass on a sampled instance (identity broken).")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "selectors_high.json"), "w") as f:
        json.dump({"report": report, "records": records}, f, indent=2)
    print(f"\nwrote {args.out}/selectors_high.json  ({len(records)} instances)  qk_max="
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
    ap.add_argument("--budgets", default="64 128 256")
    ap.add_argument("--rows-per-head", type=int, default=6)
    ap.add_argument("--min-ctx", type=int, default=256)
    ap.add_argument("--pool-extra", type=int, default=24)
    ap.add_argument("--max-swaps", type=int, default=8,
                    help="balancing-subset swap cap (es_bal is a heuristic reference; one-sided high)")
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
