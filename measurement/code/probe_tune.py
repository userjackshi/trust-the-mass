"""Prefill probe -- CALIBRATION: lambda-shrinkage toward the model ranking + a per-cell probe map.

A distilled probe can recover real teacher swaps in its *ranking* and still reconstruct flat cells
worse than top-mass (median es_probe/es_mass > 1): when the trained ``w_logit`` drifts off the
model-logit anchor, the raw probe's key deviations OVERSHOOT top-mass. This stage corrects that
WITHOUT retraining, by two knobs chosen on held-out data (App. E):

  * lambda-interpolation toward the model's own ranking. The deployed score becomes
        S_lambda = (1 - lambda) * logit  +  lambda * probe_score,     logit = scaling * <q, k>
    (exactly the quantity a fresh probe scores; see probe_model docstring). lambda=0 reproduces top-mass
    exactly; lambda=1 is the raw probe. A middling lambda keeps the probe's swap ranking while
    shrinking its overshoot back toward the model.
  * a per-(layer,head) probe-effective map: the cells where the lambda-shrunk probe actually
    reconstructs flat cells at least as well as top-mass. The deploy probe method reads THIS map (a
    refinement WITHIN the flat cells of the map, Figure 3) instead of the raw flat map.

Split discipline (no leakage): the held-out docs (meta ``heldout_docs``) are halved by sorted id --
TUNE = first half, GATE = second half. lambda* and the cell map are chosen on TUNE only; the gate
check is measured on the DISJOINT GATE split. The training docs are NOT reused (the probe was fit on
them, so their es ratios are optimistically biased), and the deploy eval docs [0:56] are never
touched. No probe weights change.

lambda selection (TUNE, flat cells only): among lambda with median ratio < 1.0 AND swap-recall >= 0.05
pick lambda* = argmin MEAN ratio, tie-break to the SMALLEST lambda; if none qualify -> lambda*=null,
verdict STOP. Probe-effective cell (TUNE, at lambda*): a flat cell with >= min_cell_n tune instances
whose median instance ratio < 1.0. Gate check (GATE, restricted to probe-effective cells at
lambda*): median ratio < 1.0 AND pooled swap-recall over gate flat instances >= 0.05 AND
n_instances >= 200.

Writes ``<out>/probe_tune.json`` (grid sweep, lambda*, probe-cell map, gate check, verdict) which
probe_deploy consumes by path. CPU is enough (it only scores the held-out shards); GPU is used if free.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import defaultdict
from typing import Dict, List, Tuple

import torch

import hub
from metrics import es, mean_mu
from probe_model import load_probe
from probe_train import instance_valid_of, recall_counts, topk_valid

GATE_MIN_N = 200                                         # min GATE instances on probe cells to trust the median
SWAP_FLOOR = 0.05                                        # swap-recall must clear this (== offline gate floor)
DEFAULT_GRID = "0,0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.75,1.0"


# ---------------------------------------------------------------------------
# Small stats helpers (drop NaN, mirror probe_offline._median)
# ---------------------------------------------------------------------------


def _median(xs: List[float]) -> float:
    vals = [float(x) for x in xs if x == x]
    return statistics.median(vals) if vals else float("nan")


def _mean(xs: List[float]) -> float:
    vals = [float(x) for x in xs if x == x]
    return statistics.fmean(vals) if vals else float("nan")


def _lkey(lam: float) -> str:
    """JSON-stable key for a grid lambda (0.0 -> '0', 0.25 -> '0.25')."""
    return f"{lam:g}"


def parse_grid(raw: str) -> List[float]:
    return [float(x) for x in raw.split(",") if x.strip() != ""]


def _shard_paths(data_dir: str, docs: List[int]) -> List[str]:
    docset = {int(d) for d in docs}
    return [os.path.join(data_dir, fn) for fn in sorted(os.listdir(data_dir))
            if fn.endswith(".pt") and int(fn[3:6]) in docset]


# ---------------------------------------------------------------------------
# Per-shard scoring: logit (fresh-probe first term) + probe_score, in one GQA expand
# ---------------------------------------------------------------------------


def score_shard_both(probe, shard: dict, rep: int, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(logits (R,Hq,N), probe_score (R,Hq,N), rows (R,)) for one shard.

    ``logits`` is scaling * <q_row, k_j> built exactly like ``score_rows``' first term with
    w_logit=1 (the quantity a FRESH probe scores == the model's rescaled attention logit).
    ``probe_score`` is the loaded probe's ``score_rows`` output. Both share one GQA expansion."""
    q_rows = shard["q_rows"].to(device)                              # (R,Hq,hd)
    K_exp = shard["K_eff"].to(device).repeat_interleave(rep, dim=1)  # (N,Hkv,hd) -> (N,Hq,hd)
    rows = shard["rows"].to(device)
    scaling = float(shard["scaling"])
    layer = int(shard["layer"])
    probe_score = probe.score_rows(layer, q_rows, K_exp, scaling, rows)          # (R,Hq,N) f32
    logits = scaling * torch.einsum("rhd,nhd->rhn", q_rows.float(), K_exp.float())  # (R,Hq,N) f32
    return logits, probe_score, rows


# ---------------------------------------------------------------------------
# Accumulation over a split's shards
# ---------------------------------------------------------------------------


def accumulate_split(probe, shard_paths: List[str], flat_cells: Dict[int, set], grid: List[float],
                     rep: int, s: int, device, split: str,
                     cell_ratios: Dict[tuple, list], swap_counts: Dict[tuple, list]) -> None:
    """Fill ``cell_ratios[(split, gi, (layer,head))] -> [ratio]`` and
    ``swap_counts[(split, gi)] -> [swap_num, swap_den]`` (pooled over FLAT instances) for one split.

    For each shard we compute logit/probe_score ONCE, then for each lambda form S_lambda, take
    A_lambda = top-s over the causal-valid keys, pool the flat-cell swap counts, and (per FLAT cell,
    per instance) record ratio = es(p, v, A_lambda, mu) / es_mass in f64. p/v/mu are computed once per
    instance. Non-flat cells are never read by the verdict or JSON, so they are skipped for speed."""
    for path in shard_paths:
        shard = torch.load(path, map_location="cpu", weights_only=False)
        layer = int(shard["layer"])
        flat_heads = flat_cells.get(layer, set())
        if not flat_heads:
            continue                                                 # no flat cell on this layer
        logits, probe_score, rows = score_shard_both(probe, shard, rep, device)
        Hq = logits.shape[1]
        iv = instance_valid_of(rows, s)                              # (R,) device
        iv_cpu = iv.cpu()
        rows_l = rows.tolist()
        teacher = shard["teacher_idx"].to(device)                    # (Hq,R,s)
        topmass = shard["topmass_idx"].to(device)                    # (Hq,R,s)
        es_mass = shard["es_mass"]                                   # (Hq,R) cpu f32
        P_rows = shard["P_rows"]                                     # (Hq,R,N) cpu
        V = shard["V"]                                               # (N,Hkv,hd) cpu
        flat_h = sorted(h for h in range(Hq) if h in flat_heads)
        hi = torch.tensor(flat_h, device=device, dtype=torch.long)

        # A_lambda for every grid point (indices on cpu for f64 es); pooled flat swap counts per lambda
        A_by_lam: List[torch.Tensor] = []
        for gi, lam in enumerate(grid):
            S = (1.0 - lam) * logits + lam * probe_score             # (R,Hq,N)
            A_lam = topk_valid(S, rows, s)                           # (R,Hq,s) device
            A_by_lam.append(A_lam.cpu())
            sn, sd, _, _ = recall_counts(A_lam[:, hi, :], teacher[hi], topmass[hi], iv)
            c = swap_counts[(split, gi)]
            c[0] += sn
            c[1] += sd

        # per-(flat cell, instance) es ratios -- p/v/mu computed ONCE per instance (offline pattern)
        for h in flat_h:
            kv = h // rep
            cell = (layer, h)
            for r_idx, i in enumerate(rows_l):
                if not bool(iv_cpu[r_idx]):
                    continue
                em = float(es_mass[h, r_idx])
                if em <= 1e-12:
                    continue                                         # ratio undefined; skip
                p = P_rows[h, r_idx, : i + 1].double()
                v = V[: i + 1, kv, :].double()
                mu = mean_mu(p, v)
                for gi, _lam in enumerate(grid):
                    A = A_by_lam[gi][r_idx, h]
                    ratio = es(p, v, A, mu) / em
                    cell_ratios[(split, gi, cell)].append(ratio)


# ---------------------------------------------------------------------------
# Selection logic (pure -- unit-tested on synthetic accumulators)
# ---------------------------------------------------------------------------


def flat_ratio_list(cell_ratios: Dict[tuple, list], split: str, gi: int,
                    flat_cell_list: List[tuple]) -> List[float]:
    out: List[float] = []
    for cell in flat_cell_list:
        out.extend(cell_ratios.get((split, gi, cell), []))
    return out


def build_sweep(cell_ratios, swap_counts, grid, flat_cell_list) -> Dict[str, dict]:
    sweep: Dict[str, dict] = {}
    for gi, lam in enumerate(grid):
        tr = flat_ratio_list(cell_ratios, "tune", gi, flat_cell_list)
        gr = flat_ratio_list(cell_ratios, "gate", gi, flat_cell_list)
        tsn, tsd = swap_counts.get(("tune", gi), [0, 0])
        sweep[_lkey(lam)] = {
            "tune_flat_median": _median(tr), "tune_flat_mean": _mean(tr),
            "tune_swap_recall": (tsn / tsd if tsd else 0.0),
            "gate_flat_median": _median(gr), "gate_flat_mean": _mean(gr),
        }
    return sweep


def select_lambda(cell_ratios, swap_counts, grid, flat_cell_list):
    """(lambda*, gi*) = argmin MEAN tune-flat ratio among lambda with median<1 and swap-recall>=floor;
    tie-break to the smallest lambda. (None, None) if nothing qualifies."""
    qualified = []
    for gi, lam in enumerate(grid):
        tr = flat_ratio_list(cell_ratios, "tune", gi, flat_cell_list)
        med = _median(tr)
        tsn, tsd = swap_counts.get(("tune", gi), [0, 0])
        sr = tsn / tsd if tsd else 0.0
        if med == med and med < 1.0 and sr >= SWAP_FLOOR:
            qualified.append((_mean(tr), lam, gi))
    if not qualified:
        return None, None
    qualified.sort(key=lambda t: (t[0], t[1]))                       # min mean, then smallest lambda
    return qualified[0][1], qualified[0][2]


def probe_cell_map(cell_ratios, gi_star, flat_cell_list, min_cell_n) -> Dict[int, List[int]]:
    """Flat cells whose TUNE median ratio at lambda* is < 1.0 with >= min_cell_n tune instances."""
    out: Dict[int, List[int]] = defaultdict(list)
    for (layer, head) in flat_cell_list:
        rs = cell_ratios.get(("tune", gi_star, (layer, head)), [])
        if len(rs) >= min_cell_n and _median(rs) < 1.0:
            out[layer].append(head)
    return {l: sorted(hs) for l, hs in out.items()}


def heldout_gate_check(cell_ratios, swap_counts, gi_star, probe_cells: Dict[int, List[int]]) -> dict:
    """Re-gate on GATE, restricted to probe-effective cells at lambda*."""
    probe_cell_list = [(l, h) for l, hs in probe_cells.items() for h in hs]
    ratios: List[float] = []
    for cell in probe_cell_list:
        ratios.extend(cell_ratios.get(("gate", gi_star, cell), []))
    gsn, gsd = swap_counts.get(("gate", gi_star), [0, 0])
    swap_recall = gsn / gsd if gsd else 0.0
    med = _median(ratios)
    mean = _mean(ratios)
    n = len(ratios)
    cond_med = (med == med) and med < 1.0
    cond_swap = swap_recall >= SWAP_FLOOR
    cond_n = n >= GATE_MIN_N
    go = cond_med and cond_swap and cond_n
    reason = (
        f"GATE probe-cell median ratio = {med:.3f} ({'<' if cond_med else '>='} 1.0), "
        f"gate flat swap-recall = {swap_recall:.3f} ({'>=' if cond_swap else '<'} {SWAP_FLOOR}), "
        f"n_instances = {n} ({'>=' if cond_n else '<'} {GATE_MIN_N}): "
        + ("all pass -> the lambda-shrunk probe reconstructs the probe-effective flat cells at least "
           "as well as top-mass on the disjoint gate split AND recovers real teacher swaps -> GO."
           if go else
           "gate not met -> STOP (calibrated probe does not beat top-mass on the held-out gate cells, "
           "swap-recall collapsed, or too few gate instances)."))
    return {"median_ratio": med, "mean_ratio": mean, "swap_recall": swap_recall, "n_instances": n,
            "gate": "GO" if go else "STOP", "reason": reason}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(out: str, grid: List[float], min_cell_n: int) -> int:
    device = hub.device()
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    dims = meta["dims"]
    rep = int(dims["rep"])
    s = int(meta["budget_s"])
    flat_cells = {int(k): {int(h) for h in v} for k, v in meta.get("flat_cells", {}).items()}
    flat_cell_list = [(l, h) for l, hs in flat_cells.items() for h in sorted(hs)]
    n_flat_cells = len(flat_cell_list)

    probe, _pmeta = load_probe(os.path.join(out, "probe.pt"), device)
    data_dir = os.path.join(out, "data")

    heldout = sorted(int(d) for d in meta["heldout_docs"])
    half = len(heldout) // 2
    tune_docs, gate_docs = heldout[:half], heldout[half:]
    tune_paths = _shard_paths(data_dir, tune_docs)
    gate_paths = _shard_paths(data_dir, gate_docs)
    if not tune_paths or not gate_paths:
        raise RuntimeError(f"missing tune/gate shards under {data_dir} "
                           f"(tune docs {tune_docs}, gate docs {gate_docs})")

    print(f"=== the prefill probe tune {meta['model']}: heldout {heldout} -> TUNE {tune_docs} / GATE {gate_docs}, "
          f"{len(tune_paths)}/{len(gate_paths)} shards, s={s}, flat_cells={n_flat_cells}, "
          f"grid={grid}, min_cell_n={min_cell_n}, dev={device} ===", flush=True)

    cell_ratios: Dict[tuple, list] = defaultdict(list)
    swap_counts: Dict[tuple, list] = defaultdict(lambda: [0, 0])
    with torch.no_grad():
        accumulate_split(probe, tune_paths, flat_cells, grid, rep, s, device, "tune",
                         cell_ratios, swap_counts)
        accumulate_split(probe, gate_paths, flat_cells, grid, rep, s, device, "gate",
                         cell_ratios, swap_counts)

    sweep = build_sweep(cell_ratios, swap_counts, grid, flat_cell_list)
    lam_star, gi_star = select_lambda(cell_ratios, swap_counts, grid, flat_cell_list)

    if lam_star is None:
        probe_cells: Dict[int, List[int]] = {}
        gate = {"median_ratio": float("nan"), "mean_ratio": float("nan"), "swap_recall": 0.0,
                "n_instances": 0, "gate": "STOP",
                "reason": (f"no lambda in the grid had TUNE flat median ratio < 1.0 with swap-recall "
                           f">= {SWAP_FLOOR}; the shrunk probe never beats top-mass on flat cells.")}
    else:
        probe_cells = probe_cell_map(cell_ratios, gi_star, flat_cell_list, min_cell_n)
        gate = heldout_gate_check(cell_ratios, swap_counts, gi_star, probe_cells)

    n_probe_cells = sum(len(v) for v in probe_cells.values())
    verdict = "PROBE-TUNE-GO" if gate["gate"] == "GO" else "PROBE-TUNE-STOP"

    report = {
        "report": {"model": meta["model"], "tag": meta.get("tag"), "tune_docs": tune_docs,
                   "gate_docs": gate_docs, "grid": grid, "min_cell_n": int(min_cell_n)},
        "sweep": sweep,
        "lambda_star": lam_star,
        "probe_cells": {str(l): hs for l, hs in sorted(probe_cells.items())},
        "n_probe_cells": n_probe_cells, "n_flat_cells": n_flat_cells,
        "gate": gate,
        "verdict": verdict,
    }
    with open(os.path.join(out, "probe_tune.json"), "w") as f:
        json.dump(report, f, indent=2)

    _print_sweep(report, grid)
    return 0


def _print_sweep(report: dict, grid: List[float]) -> None:
    sweep = report["sweep"]
    lam_star = report["lambda_star"]
    print(f"\n=== the prefill probe tune sweep ({report['report']['model']}) ===", flush=True)
    print(f"{'lambda':>7} {'tune_med':>9} {'tune_mean':>9} {'tune_swap':>9} "
          f"{'gate_med':>9} {'gate_mean':>9}", flush=True)
    for lam in grid:
        d = sweep[_lkey(lam)]
        star = " *" if (lam_star is not None and abs(lam - lam_star) < 1e-12) else "  "
        print(f"{_lkey(lam):>7} {d['tune_flat_median']:>9.3f} {d['tune_flat_mean']:>9.3f} "
              f"{d['tune_swap_recall']:>9.3f} {d['gate_flat_median']:>9.3f} "
              f"{d['gate_flat_mean']:>9.3f}{star}", flush=True)
    g = report["gate"]
    lam_txt = "null" if lam_star is None else _lkey(lam_star)
    print(f"\n  lambda* = {lam_txt}   probe_cells = {report['n_probe_cells']}/"
          f"{report['n_flat_cells']} flat", flush=True)
    print(f"  GATE: median={g['median_ratio']:.3f}  mean={g['mean_ratio']:.3f}  "
          f"swap_recall={g['swap_recall']:.3f}  n={g['n_instances']}  -> {g['gate']}", flush=True)
    print(f"  VERDICT: {report['verdict']}  ({g['reason']})", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="build-artifact dir (meta.json, probe.pt, data/)")
    ap.add_argument("--grid", default=DEFAULT_GRID, help="comma-separated lambda grid")
    ap.add_argument("--min-cell-n", type=int, default=24,
                    help="min TUNE instances for a cell to be probe-effective")
    hub.add_args(ap, revision=False)
    args = ap.parse_args(argv)
    hub.configure(args)
    return run(args.out, parse_grid(args.grid), args.min_cell_n)


if __name__ == "__main__":
    raise SystemExit(main())
