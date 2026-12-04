#!/usr/bin/env python
"""Cost-accounting microbenchmark (App. B.6, "Cost") -- wall-clock per-layer cost of the sparse-attention
selectors deployed in the held-out loss run, relative to the dense eager attention forward.

Times four per-layer components on synthetic tensors shaped like the deploy setting (d_head=128,
H=12 query heads, s=8, one sequence B=1), for N in {2048, 4096, 16384}:

  (i)   dense        -- the eager attention forward (matmul Q K^T + additive causal mask +
                        float32 softmax + matmul P V). The baseline everything is relative to;
                        this is exactly what ``sparse_attn.sparse_eager_attention_forward`` runs on
                        the ``dense`` method (and it is the *unavoidable* cost every method pays -- every
                        selector runs AFTER this softmax P exists).
  (ii)  topmass_mask -- ``sparse_attn._topmass_mask(P, s, keepable)``: topk(s) over the key dim +
                        scatter into the (B,Hq,N,N) keep-mask. The deployed incumbent selector.
  (iii) balancing    -- ``sparse_attn._apply_balancing_(...)``, the REAL deployed code path (not a
                        reimplementation), lifted across all (head x query-row) at the deployed
                        config (max_swaps=6, pool_c=8, pool_t=8, row_chunk=1024). Run on all H
                        heads == the ``balancing`` method; the ``targeted`` method restricts it to the
                        map's flat cells (~0.4-0.55 of cells; scale by that fraction).
  (iv)  criterion    -- the dropped-mass criterion m_bar_s = 1 - sum_{j in A*} p_j, computed as the
                        retained-mass sum over the top-s indices the topmass selector already picks:
                        ``P.gather(-1, idx).sum(-1)`` (s adds/row) then ``1 - .``. This is the O(s)
                        marginal of ``sparse_attn._SparseState.record_dropped_mass`` beyond the topk
                        the selector already pays (that topk is folded into component ii). The O(N)
                        in "O(N) per row" is the already-paid softmax row (component i); the
                        criterion's own increment is O(s).

Faithfulness to deployment: ``sparse_eager_attention_forward`` computes the dense forward in the model
dtype (bf16 on GPU), then casts ``Pf=P.float(), Vf=V.float()`` and ``mu=matmul(Pf,Vf)`` and builds
every selection mask in **float32**. So here the dense baseline uses the model dtype (bf16 on GPU,
float32 on CPU -- bf16 matmul is not accelerated in the stock CPU build, so not sensible there) and
components ii-iv operate on float32 tensors on BOTH hardwares, exactly as deployed. ``mu`` (a full
dense P@V, needed only by balancing) is precomputed OUTSIDE the timed region because component (iii)
times ``_apply_balancing_`` alone as asked; the balancing METHOD additionally pays that mu-matmul
(~ one of the dense forward's two matmuls) -- reported separately as ``mu_matmul`` for context.

Median of >= --reps timed reps after >= --warmups warmups; ``torch.cuda.synchronize`` around GPU
timings. Reps/warmups are reduced (never below 5/1) when a single rep is slow, to bound wall-time;
the ACTUAL counts are recorded per row (deterministic compute -> a 5-rep median is stable). No N is
skipped. Writes/append rows (hardware, N, component, median_ms_per_layer, ratio_to_dense, ...) to
--out CSV; the CPU run and the GPU run both append to the same file.

Usage:
  python code/cost_benchmark.py --device cpu  --threads 16 --out out/cost.csv
  python code/cost_benchmark.py --device cuda            --out out/cost.csv     # GPU timings
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import statistics
import time
from typing import Callable, List, Tuple

import torch

import sparse_attn as sa
import paths


# ---------------------------------------------------------------------------
# hardware / setup helpers
# ---------------------------------------------------------------------------


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown-cpu"


def hardware_label(device: str) -> str:
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    return cpu_model()


def synth(N: int, H: int, d: int, dtype: torch.dtype, device: str, seed: int = 0):
    """Q, K, V shaped (1, H, N, d) in ``dtype`` on ``device`` (generated on CPU for determinism)."""
    g = torch.Generator().manual_seed(seed)
    Q = torch.randn(1, H, N, d, generator=g)
    K = torch.randn(1, H, N, d, generator=g)
    V = torch.randn(1, H, N, d, generator=g)
    to = dict(device=device, dtype=dtype)
    return Q.to(**to), K.to(**to), V.to(**to)


def additive_causal(N: int, device: str, dtype: torch.dtype) -> torch.Tensor:
    """(1,1,N,N) additive mask: 0 on/below the diagonal, -inf above (matches the library's mask)."""
    am = torch.zeros(N, N, device=device, dtype=dtype)
    am.masked_fill_(torch.triu(torch.ones(N, N, dtype=torch.bool, device=device), 1), float("-inf"))
    return am[None, None]


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# the dense forward baseline (mirrors sparse_eager_attention_forward's dense path)
# ---------------------------------------------------------------------------


def dense_forward(Q, K, V, scaling, am):
    aw = torch.matmul(Q, K.transpose(2, 3)) * scaling
    aw = aw + am
    P = torch.softmax(aw, dim=-1, dtype=torch.float32).to(Q.dtype)
    O = torch.matmul(P, V)
    return O, P


# ---------------------------------------------------------------------------
# timing loop with adaptive rep count (bounded wall time; honest n_reps recorded)
# ---------------------------------------------------------------------------


def timeit(fn: Callable[[], None], device: str, warmups: int, reps: int,
           wall_budget_s: float) -> Tuple[float, int, int, List[float]]:
    """Median wall-ms of ``fn`` over adaptively-chosen reps. One probe rep sets the per-rep estimate;
    reps/warmups are trimmed so ``n_reps * est <= wall_budget_s`` (floor 5 reps / 1 warmup)."""
    fn(); sync(device)                                            # prime caches / autotune
    t0 = time.perf_counter(); fn(); sync(device)
    est = max(time.perf_counter() - t0, 1e-9)
    n_reps = max(5, min(reps, int(wall_budget_s / est)))
    n_warm = warmups if est < 0.5 else max(1, min(warmups, int((0.25 * wall_budget_s) / est)))
    for _ in range(n_warm):
        fn(); sync(device)
    ts: List[float] = []
    for _ in range(n_reps):
        t0 = time.perf_counter(); fn(); sync(device)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts) * 1000.0, n_reps, n_warm, ts


# ---------------------------------------------------------------------------
# per-N benchmark
# ---------------------------------------------------------------------------


def bench_N(N: int, H: int, d: int, s: int, device: str, model_dtype: torch.dtype,
            reps: int, warmups: int, wall_budget_s: float, log) -> List[dict]:
    scaling = d ** -0.5
    am = additive_causal(N, device, model_dtype)
    Q, K, V = synth(N, H, d, model_dtype, device)

    # ---- (i) dense forward (baseline), model dtype -------------------------
    def f_dense():
        O, P = dense_forward(Q, K, V, scaling, am)
        return O, P
    med_dense, nr, nw, _ = timeit(f_dense, device, warmups, reps, wall_budget_s)

    # ---- precompute the float32 tensors the deployed selectors receive -----
    _, P = dense_forward(Q, K, V, scaling, am)
    Pf = P.float()
    Vf = V.float()
    keepable = torch.tril(torch.ones(N, N, dtype=torch.bool, device=device))[None, None].expand(1, H, N, N)
    mu = torch.matmul(Pf, Vf)                                     # dense output O_i (float32); balancing input

    # mu-matmul cost (context: the extra dense-sized matmul the balancing run pays before masking)
    def f_mu():
        return torch.matmul(Pf, Vf)
    med_mu, nr_mu, nw_mu, _ = timeit(f_mu, device, warmups, reps, wall_budget_s)

    # ---- (ii) top-mass mask build (float32 Pf), the deployed incumbent -----
    def f_topmass():
        return sa._topmass_mask(Pf, s, keepable)
    med_top, nr_t, nw_t, _ = timeit(f_topmass, device, warmups, reps, wall_budget_s)

    # ---- (iv) criterion: retained-mass sum over the top-s indices (O(s)) ---
    idx = Pf.topk(s, dim=-1).indices                             # the top-mass selection (= the mask)
    def f_crit():
        retained = Pf.gather(-1, idx).sum(-1)
        return 1.0 - retained
    med_crit, nr_c, nw_c, _ = timeit(f_crit, device, warmups, reps, wall_budget_s)

    # ---- (iii) balancing mask build via the REAL _apply_balancing_ ---------
    cfg = sa.SparseCfg(selector="balancing", s=s, max_swaps=6, pool_c=8, pool_t=8, row_chunk=1024)
    M = sa._topmass_mask(Pf, s, keepable)                        # seed = top-mass (reused; _apply_ is
    heads = list(range(H))                                       # deterministic and does not read M)
    def f_bal():
        sa._apply_balancing_(M, Pf, Vf, mu, 0, cfg, keepable, heads)
    med_bal, nr_b, nw_b, _ = timeit(f_bal, device, warmups, reps, wall_budget_s)

    dt = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}
    rows = [
        dict(component="dense",        dtype=dt[model_dtype], median_ms=med_dense, n_reps=nr,   n_warm=nw),
        dict(component="topmass_mask", dtype="fp32",          median_ms=med_top,   n_reps=nr_t, n_warm=nw_t),
        dict(component="balancing_mask", dtype="fp32",        median_ms=med_bal,   n_reps=nr_b, n_warm=nw_b),
        dict(component="criterion",    dtype="fp32",          median_ms=med_crit,  n_reps=nr_c, n_warm=nw_c),
        dict(component="mu_matmul",    dtype="fp32",          median_ms=med_mu,    n_reps=nr_mu, n_warm=nw_mu),
    ]
    for r in rows:
        r["N"] = N
        r["ratio_to_dense"] = r["median_ms"] / med_dense
        line = (f"  N={N:6d}  {r['component']:14s} {r['dtype']:4s}  "
                f"{r['median_ms']:10.3f} ms/layer  ratio={r['ratio_to_dense']:8.4f}  "
                f"(reps={r['n_reps']}, warm={r['n_warm']})")
        print(line); log.write(line + "\n"); log.flush()
    del Q, K, V, P, Pf, Vf, keepable, mu, M, am, idx
    if device == "cuda":
        torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--threads", type=int, default=16, help="torch CPU threads (reported)")
    ap.add_argument("--ns", type=int, nargs="+", default=[2048, 4096, 16384])
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-head", type=int, default=128)
    ap.add_argument("--budget", type=int, default=8, help="s")
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warmups", type=int, default=5)
    ap.add_argument("--wall-budget", type=float, default=90.0,
                    help="per-component wall-time budget (s) that caps the adaptive rep count")
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "cost.csv"))
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda but CUDA is not available")
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
    model_dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    hw = hardware_label(args.device)
    threads = args.threads if args.device == "cpu" else torch.cuda.device_count()

    logpath = args.log or os.path.join(
        os.environ.get("COST_LOGDIR", "."), f"cost_benchmark_{args.device}.log")
    os.makedirs(os.path.dirname(logpath) or ".", exist_ok=True)
    log = open(logpath, "a")
    hdr = (f"=== costbench device={args.device} hw='{hw}' dtype={model_dtype} "
           f"threads/gpus={threads} H={args.heads} d={args.d_head} s={args.budget} "
           f"ns={args.ns} reps={args.reps} warm={args.warmups} torch={torch.__version__} "
           f"{time.strftime('%Y-%m-%dT%H:%M:%S')} ===")
    print(hdr); log.write(hdr + "\n"); log.flush()

    all_rows: List[dict] = []
    for N in args.ns:
        rows = bench_N(N, args.heads, args.d_head, args.budget, args.device, model_dtype,
                       args.reps, args.warmups, args.wall_budget, log)
        for r in rows:
            r["hardware"] = hw
            r["threads_or_gpus"] = threads
            all_rows.append(r)

    fields = ["hardware", "N", "component", "median_ms_per_layer", "ratio_to_dense",
              "dtype", "n_reps", "n_warmups", "threads_or_gpus"]
    exists = os.path.exists(args.out)
    with open(args.out, "a", newline="") as fh:
        w = csv.writer(fh)
        if not exists:
            w.writerow(fields)
        for r in all_rows:
            w.writerow([r["hardware"], r["N"], r["component"], f"{r['median_ms']:.6f}",
                        f"{r['ratio_to_dense']:.6f}", r["dtype"], r["n_reps"], r["n_warm"],
                        r["threads_or_gpus"]])
    print(f"\nwrote {len(all_rows)} rows to {args.out} (append; header={'new' if not exists else 'kept'})")
    log.write(f"wrote {len(all_rows)} rows to {args.out}\n"); log.close()


if __name__ == "__main__":
    main()
