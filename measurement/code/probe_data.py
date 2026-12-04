"""The prefill probe -- Stage 1: capture prefill-legal instances + the balancing teacher labels (GPU).

For a frozen causal LM this records, per (document, layer), the tensors a prefill-deployable probe
needs (``capture.capture_qk_eff``: the effective post-RoPE/post-QK-norm query rows ``q_rows`` and keys
``K_eff`` the model's attention actually consumes, plus the softmax ``scaling``) together with the
*decode-time-only* balancing teacher it is distilled toward. The teacher is the held-out loss run's deploy **balancing
method** (``best_subset.balancing_subset`` / ``sparse_attn._apply_balancing_``): for every (head, query
row) instance ``p = P[i,:i+1]``, ``v = V[:i+1]`` it greedily swaps from the top-mass seed to reduce
``es = ||mu - m_A||`` over the deploy pool. es math is float64 (upcast like ``best_subset`` does).

Data split (all from ``capture.load_wikitext_chunks(n=load_n=120)``; ProbeConfig):
  * train docs    = wikitext chunks [train_slice)   = [64:112]  (probe fit)
  * held-out docs = wikitext chunks [heldout_slice) = [112:120] (probe select / offline check)
Both are DISJOINT from the held-out loss run's deploy eval docs [0:56] (``config.DeployConfig.n_examples``), so the
downstream CE evaluation never sees a training document -- that disjointness is the point.

Shard layout (one ``<out>/data/doc{ex:03d}_layer{li:02d}.pt`` per (doc, layer), atomic tmp+os.replace):
  V is stored in **kv-head geometry** ``(N, Hkv, hd)`` -- ``capture_heads`` yields V per QUERY head
  GQA-expanded (head h reads kv-head ``h // rep``), so the ``rep`` query heads in a group share one
  value vector; we keep only the distinct kv-head vectors (taken at heads ``h % rep == 0``), matching
  ``K_eff``'s ``(N, Hkv, hd)`` geometry and cutting storage by ``rep``. Downstream reconstructs
  ``v`` for query head h as ``V[:, h // rep, :]`` and slices ``[:i+1]`` per instance.

Preempt-safe (mirrors ``measure_heads.py``): checkpoints per (doc, layer) unit to
``<out>/ckpt_probe_data.pkl`` and resumes (skipping shards already on disk); on SIGUSR1/SIGTERM (the
scheduler time-limit/preemption signal) it finishes the current unit, checkpoints, and exits 64 so the chain
resubmits and resumes. ``<out>/meta.json`` is (re)written at checkpoints; ``<out>/DATA_DONE`` + the
completed ``meta.json`` (with the flat-cell map, as in Figure 3, derived from the train shards) are
written only on completion.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import signal
import statistics
import time
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

import hub
from capture import capture_heads, capture_qk_eff, load_wikitext_chunks, query_rows, verify_qk_row
from metrics import dropped_mass, es, mean_mu, topmass_subset
from best_subset import balancing_subset
from probe_config import ProbeConfig, model_tag

CKPT_EVERY = 4                              # checkpoint every N (doc, layer) units (preempt-resilient)
EXIT_REQUEUE = 64                           # driver -> caller: "interrupted, rerun to resume"
QK_ABORT = 4e-3                             # hard RuntimeError if any qk-verify diff reaches this
                                            # (mirrors audit_selectors.QK_ABORT, the bf16-safe precedent)

_STOP = {"flag": False}


def _request_stop(signum, frame):           # SIGUSR1/SIGTERM from a scheduler time-limit/preemption signal
    _STOP["flag"] = True


# ---------------------------------------------------------------------------
# Teacher: the deploy balancing subset (pool matches sparse_attn._apply_balancing_)
# ---------------------------------------------------------------------------


def teacher_pool(p: Tensor, v: Tensor, s: int, pool_c: int, pool_t: int) -> Tensor:
    """The deploy balancing pool for one instance -> sorted unique key indices.

    EXACTLY ``sparse_attn._apply_balancing_``'s pool: the mass part is the top-
    ``(s + pool_c)`` keys by attention mass (NOT top-s), unioned with the top-``pool_t`` keys by value
    norm ``||v_j||``. ``torch.unique`` matches ``balancing_subset``'s ``set(pool.tolist())``; the
    ``min(., n)`` guards tiny instances (none exist at min_ctx=256). A*_s (top-s mass) is a subset of
    the top-(s+pool_c) mass part, so the seed is always in the pool."""
    n = p.numel()
    massidx = torch.topk(p, min(s + pool_c, n)).indices          # top-(s+pool_c) mass (pool_m in deploy)
    devidx = torch.topk(v.norm(dim=-1), min(pool_t, n)).indices  # top-pool_t value-norm
    return torch.unique(torch.cat([massidx, devidx]))


def compute_teacher(p: Tensor, v: Tensor, s: int, pool_c: int, pool_t: int, max_swaps: int) -> dict:
    """Balancing teacher + top-mass baseline for one (p, v) instance, all in float64 -> flat dict.

    Upcasts to double (like ``best_subset.evaluate_instance``) so mu / es / the swap objective match the
    held-out loss run's balancing method bit-for-bit. Returns the balancing subset A_bal (size s), its es and swap count,
    the top-mass subset A*_s, es(A*), and the dropped mass at A* (the statistic of the map, Figure 3)."""
    p = p.double()
    v = v.double()
    mu = mean_mu(p, v)
    A_star = topmass_subset(p, s)
    es_mass = es(p, v, A_star, mu)
    dm = dropped_mass(p, A_star)
    pool = teacher_pool(p, v, s, pool_c, pool_t)
    A_bal, es_bal, n_swaps = balancing_subset(p, v, s, mu, pool, max_swaps)
    return {
        "A_bal": A_bal.long().cpu(), "es_bal": float(es_bal), "n_swaps": int(n_swaps),
        "A_star": A_star.long().cpu(), "es_mass": float(es_mass), "dropped_mass": float(dm),
    }


# ---------------------------------------------------------------------------
# Flat-cell map (as in Figure 3) from the finished shards -- the deploy targeting mask
# ---------------------------------------------------------------------------


def flat_cells_from_dropped(dm_by_cell: Dict[Tuple[int, int], List[float]],
                            thresh: float) -> Dict[int, set]:
    """(layer, head) -> flat iff median dropped mass over its instances > ``thresh`` (dropped_mass_map /
    ``sparse_attn.flat_cells_from_run`` convention) -> {layer: {flat head idx}}."""
    out: Dict[int, set] = {}
    for (li, h), vals in dm_by_cell.items():
        if vals and statistics.median(vals) > thresh:
            out.setdefault(int(li), set()).add(int(h))
    return out


def _scan_shards(data_dir: str, train_docs: List[int], flat_thresh: float
                 ) -> Tuple[Dict[str, list], Dict[str, float], int]:
    """One pass over the shards -> (flat_cells{str(layer):[heads]}, scaling_by_layer, n_instances).

    The flat map is built from TRAIN-doc instances only (the held-out docs never inform the map)."""
    dm_by_cell: Dict[Tuple[int, int], List[float]] = {}
    scaling_by_layer: Dict[str, float] = {}
    n_instances = 0
    train_set = set(train_docs)
    for fn in sorted(os.listdir(data_dir)):
        if not fn.endswith(".pt"):
            continue
        sh = torch.load(os.path.join(data_dir, fn), map_location="cpu", weights_only=False)
        li = int(sh["layer"])
        scaling_by_layer[str(li)] = float(sh["scaling"])
        dm = sh["dropped_mass"]                                  # (Hq, R)
        n_instances += int(dm.numel())
        if int(sh["example"]) in train_set:
            for h in range(dm.shape[0]):
                dm_by_cell.setdefault((li, h), []).extend(dm[h].tolist())
    flat = flat_cells_from_dropped(dm_by_cell, flat_thresh)
    flat_cells = {str(li): sorted(hs) for li, hs in sorted(flat.items())}
    return flat_cells, scaling_by_layer, n_instances


# ---------------------------------------------------------------------------
# Per-layer shard assembly
# ---------------------------------------------------------------------------


def build_shard(ex: int, li: int, P_rows: Tensor, V_kv: Tensor,
                qk_li: Tuple[Tensor, Tensor, float], rows: List[int], cfg: ProbeConfig,
                rep: int) -> dict:
    """Assemble one (doc, layer) shard: the probe inputs (q_rows/K_eff/scaling), the per-instance
    softmax rows P_rows (Hq,R,N, zero past i), the kv-geometry values V, and the balancing-teacher
    labels for every (head, row). ``P_rows``/``V_kv`` are already on CPU."""
    q_rows_l, K_eff_l, scaling = qk_li
    Hq, R, N = P_rows.shape
    s = cfg.budget_s
    teacher_idx = torch.zeros(Hq, R, s, dtype=torch.long)
    topmass_idx = torch.zeros(Hq, R, s, dtype=torch.long)
    es_mass = torch.zeros(Hq, R, dtype=torch.float32)
    es_bal = torch.zeros(Hq, R, dtype=torch.float32)
    n_swaps = torch.zeros(Hq, R, dtype=torch.long)
    dm = torch.zeros(Hq, R, dtype=torch.float32)
    for h in range(Hq):
        kv = h // rep
        for r_idx, i in enumerate(rows):
            p = P_rows[h, r_idx, : i + 1]
            v = V_kv[: i + 1, kv, :]
            t = compute_teacher(p, v, s, cfg.pool_c, cfg.pool_t, cfg.max_swaps)
            teacher_idx[h, r_idx] = t["A_bal"]
            topmass_idx[h, r_idx] = t["A_star"]
            es_mass[h, r_idx] = t["es_mass"]
            es_bal[h, r_idx] = t["es_bal"]
            n_swaps[h, r_idx] = t["n_swaps"]
            dm[h, r_idx] = t["dropped_mass"]
    return {
        "example": int(ex), "layer": int(li), "seq_len": int(N), "scaling": float(scaling),
        "rows": torch.tensor(rows, dtype=torch.long),
        "q_rows": q_rows_l.float().cpu().contiguous(),          # (R,Hq,hd)
        "K_eff": K_eff_l.float().cpu().contiguous(),            # (N,Hkv,hd)
        "V": V_kv.float().cpu().contiguous(),                   # (N,Hkv,hd) kv-head geometry
        "P_rows": P_rows.float().cpu().contiguous(),            # (Hq,R,N) zero past i
        "teacher_idx": teacher_idx, "topmass_idx": topmass_idx,
        "es_mass": es_mass, "es_bal": es_bal, "n_swaps": n_swaps, "dropped_mass": dm,
    }


def save_shard(path: str, shard: dict) -> None:
    """Atomic shard write (tmp + os.replace), so a preempt mid-write never leaves a torn shard."""
    tmp = path + ".tmp"
    torch.save(shard, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Doc / config resolution
# ---------------------------------------------------------------------------


def resolve_docs(cfg: ProbeConfig, smoke: bool, train_lo: Optional[int], train_hi: Optional[int],
                 heldout_lo: Optional[int], heldout_hi: Optional[int]
                 ) -> Tuple[List[int], List[int]]:
    """(train_docs, heldout_docs) as chunk-id lists. --smoke -> first 2 train, first 1 held-out."""
    tlo = cfg.train_slice[0] if train_lo is None else train_lo
    thi = cfg.train_slice[1] if train_hi is None else train_hi
    hlo = cfg.heldout_slice[0] if heldout_lo is None else heldout_lo
    hhi = cfg.heldout_slice[1] if heldout_hi is None else heldout_hi
    train_docs = list(range(tlo, thi))
    heldout_docs = list(range(hlo, hhi))
    if smoke:
        train_docs = train_docs[:2]
        heldout_docs = heldout_docs[:1]
    return train_docs, heldout_docs


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(cfg: ProbeConfig, out: str, smoke: bool, train_docs: List[int], heldout_docs: List[int],
        rows_per_head: int) -> int:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    dev = hub.device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    mc = AutoConfig.from_pretrained(cfg.model, **hub.rev())
    Hq, Hkv = mc.num_attention_heads, mc.num_key_value_heads
    hd = getattr(mc, "head_dim", mc.hidden_size // Hq)
    rep = Hq // Hkv
    L = mc.num_hidden_layers
    layers = tuple(range(L))
    tok = AutoTokenizer.from_pretrained(cfg.model, **hub.rev())
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, **hub.rev(), dtype=dtype, attn_implementation="eager").to(dev).eval()
    model_dtype = next(model.parameters()).dtype

    seqs = load_wikitext_chunks(tok, cfg.seq_len, n=cfg.load_n)
    if not seqs:
        raise RuntimeError("no wikitext chunks captured; check seq_len / dataset access")
    all_docs = [d for d in (train_docs + heldout_docs) if d < len(seqs)]
    missing = [d for d in (train_docs + heldout_docs) if d >= len(seqs)]
    if missing:
        print(f"WARNING: {len(missing)} requested docs >= available chunks ({len(seqs)}): {missing}; "
              f"skipping them (raise load_n / lower seq_len).", flush=True)
    print(f"=== the prefill probe data {cfg.model}: {len(seqs)} chunks x {cfg.seq_len} tok, L={L} Hq={Hq} Hkv={Hkv} "
          f"hd={hd} rep={rep}, train={train_docs} heldout={heldout_docs}, rows/head={rows_per_head}, "
          f"s={cfg.budget_s}, smoke={smoke}, dev={dev}/{dtype}, "
          f"job={os.environ.get('SLURM_JOB_ID','NA')} ===", flush=True)

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    data_dir = os.path.join(out, "data")
    os.makedirs(data_dir, exist_ok=True)
    ckpt_path = os.path.join(out, "ckpt_probe_data.pkl")
    done: set = set()
    qk_max = 0.0
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            blob = pickle.load(f)
        done = {tuple(u) for u in blob["done"]}
        qk_max = float(blob.get("qk_max", 0.0))
        print(f"=== resumed: {len(done)} (doc,layer) units done, qk_max={qk_max:.2e} ===", flush=True)

    def _save_ckpt():
        tmp = ckpt_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"done": sorted(done), "qk_max": qk_max}, f)
        os.replace(tmp, ckpt_path)

    def _write_meta(flat_cells=None, scaling_by_layer=None, n_instances=None, elapsed=None):
        scal = scaling_by_layer or {}
        one_scaling = float(next(iter(scal.values()))) if scal else float(hd ** -0.5)
        meta = {
            "model": cfg.model, "tag": model_tag(cfg.model),
            "dims": {"L": int(L), "Hq": int(Hq), "Hkv": int(Hkv), "hd": int(hd), "rep": int(rep)},
            "seq_len": int(cfg.seq_len), "scaling": one_scaling,
            "scaling_by_layer": scal if len(set(scal.values())) > 1 else {},
            "min_ctx": int(cfg.min_ctx), "rows_per_head": int(rows_per_head),
            "budget_s": int(cfg.budget_s),
            "teacher": {"pool_c": int(cfg.pool_c), "pool_t": int(cfg.pool_t),
                        "max_swaps": int(cfg.max_swaps), "dtype": "float64"},
            "train_docs": list(train_docs), "heldout_docs": list(heldout_docs),
            "flat_budget": int(cfg.flat_budget), "flat_thresh": float(cfg.flat_thresh),
            "flat_cells": flat_cells if flat_cells is not None else {},
            "qk_verify_max": float(qk_max), "qk_abort": QK_ABORT,
            "n_instances": int(n_instances) if n_instances is not None else 0,
            "smoke": bool(smoke), "n_units_done": len(done),
            "elapsed": float(elapsed) if elapsed is not None else float(time.time() - t0),
        }
        tmp = os.path.join(out, "meta.json.tmp")
        with open(tmp, "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp, os.path.join(out, "meta.json"))

    units = 0
    for ex in all_docs:
        if all((ex, li) in done for li in layers):
            continue                                            # whole doc done; skip its forwards
        ids = seqs[ex]
        N = ids.numel()
        rows = query_rows(N, rows_per_head, cfg.min_ctx)
        rows_dev = torch.tensor(rows, dtype=torch.long, device=dev)
        colmask = (torch.arange(N, device=dev).unsqueeze(0) <= rows_dev.unsqueeze(1)).float()  # (R,N)
        qk = capture_qk_eff(model, ids, layers, Hq=Hq, Hkv=Hkv, hd=hd, device=dev, rows=rows)
        Pbuf: Dict[int, Tensor] = {}
        Vbuf: Dict[int, Tensor] = {}
        for li, h, P, V, _K in capture_heads(model, ids, layers, Hq=Hq, Hkv=Hkv, hd=hd,
                                             device=dev, want_keys=False):
            if (ex, li) in done:
                continue
            if li not in Pbuf:
                Pbuf[li] = torch.zeros(Hq, len(rows), N, dtype=torch.float32)
                Vbuf[li] = torch.zeros(N, Hkv, hd, dtype=torch.float32)
            Pbuf[li][h] = (P[rows_dev, :].float() * colmask).cpu()   # (R,N) zero past i
            if h % rep == 0:                                        # one value vector per kv-head group
                Vbuf[li][:, h // rep, :] = V.float().cpu()
            if h == 0:                                              # faithfulness on head 0, first row
                q_i = qk[li][0][0, 0, :]                            # q_rows[row0, head0]
                K_head0 = qk[li][1][:, 0, :]                        # kv-head 0 (head0's kv = 0)
                diff = verify_qk_row(P[rows[0], : rows[0] + 1].float().cpu(), q_i, K_head0,
                                     rows[0], qk[li][2], model_dtype)
                if diff >= QK_ABORT:
                    raise RuntimeError(
                        f"the prefill probe ABORT: qk-verify diff {diff:.3e} >= {QK_ABORT} at doc {ex} layer {li} "
                        f"row {rows[0]}; captured q/K disagree with the model's attention.")
                qk_max = max(qk_max, diff)
            if h == Hq - 1:                                         # layer complete -> shard it
                shard = build_shard(ex, li, Pbuf.pop(li), Vbuf.pop(li), qk[li], rows, cfg, rep)
                save_shard(os.path.join(data_dir, f"doc{ex:03d}_layer{li:02d}.pt"), shard)
                done.add((ex, li))
                units += 1
                if units % CKPT_EVERY == 0:
                    _save_ckpt(); _write_meta()
                if _STOP["flag"]:
                    _save_ckpt(); _write_meta()
                    print(f"=== signal: checkpointed {len(done)} units; exit {EXIT_REQUEUE} ===",
                          flush=True)
                    return EXIT_REQUEUE
        _save_ckpt()
        print(f"  doc {ex} done ({len(done)} units, qk_max={qk_max:.2e})", flush=True)

    # ---- completion: flat-cell map + stats from the shards ----
    flat_cells, scaling_by_layer, n_instances = _scan_shards(data_dir, train_docs, cfg.flat_thresh)
    n_flat = sum(len(v) for v in flat_cells.values())
    _write_meta(flat_cells=flat_cells, scaling_by_layer=scaling_by_layer, n_instances=n_instances,
                elapsed=time.time() - t0)
    if dev == "cuda":
        print(f"=== peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB ===",
              flush=True)
    print(f"=== the prefill probe data DONE: {n_instances} instances, {n_flat} flat cells, qk_max={qk_max:.2e}, "
          f"wrote {out}/meta.json + {len(done)} shards ===", flush=True)
    open(os.path.join(out, "DATA_DONE"), "w").close()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=ProbeConfig.model)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--rows-per-head", type=int, default=None)
    ap.add_argument("--train-lo", type=int, default=None)
    ap.add_argument("--train-hi", type=int, default=None)
    ap.add_argument("--heldout-lo", type=int, default=None)
    ap.add_argument("--heldout-hi", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None,
                    help="teacher budget s (default ProbeConfig.budget_s = 8)")
    hub.add_args(ap)
    args = ap.parse_args(argv)
    hub.configure(args)

    cfg = ProbeConfig(model=args.model)
    if args.seq_len is not None:
        cfg.seq_len = args.seq_len
    if args.budget is not None:
        cfg.budget_s = args.budget
    rows_per_head = 4 if args.smoke else (args.rows_per_head if args.rows_per_head is not None
                                          else cfg.rows_per_head)
    train_docs, heldout_docs = resolve_docs(cfg, args.smoke, args.train_lo, args.train_hi,
                                            args.heldout_lo, args.heldout_hi)
    os.makedirs(args.out, exist_ok=True)
    return run(cfg, args.out, args.smoke, train_docs, heldout_docs, rows_per_head)


if __name__ == "__main__":
    raise SystemExit(main())
