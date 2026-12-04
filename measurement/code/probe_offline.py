"""The prefill probe -- Stage 3: offline evaluation + the pre-registered offline check (same GPU job).

Loads the distilled probe (``<out>/probe.pt``) and, on the HELD-OUT shards only, measures the
reconstruction ``es = ||mu - m_A||`` of the probe's prefill-legal key set A_probe against the top-mass
incumbent and the balancing teacher's ceiling -- separately on the map's FLAT cells
(where dropping mass is cheap, so a smarter subset can help) and the NON-FLAT cells (where top-mass is
already near-optimal). es is recomputed in float64 (``metrics.es`` with mu from ``mean_mu``).

At s=8 the stored teacher (es_mass, es_bal) is available, so we report the probe's gain over top-mass
AND the teacher's own ceiling over top-mass (win_frac_flat_mass_baseline). At s=16 there is no captured
teacher, so the s=16 block is probe-vs-top-mass only (es_mass recomputed at 16), noted in the JSON.

Pre-registered check (s=8, flat cells; the JSON ``gate`` field): GO iff the median es_probe/es_mass on
flat cells is below ``offline_gate_ratio`` (1.0 -- the probe reconstructs flat cells at least as well as
top-mass) AND swap-recall on the held-out set is >= 0.05 (materially above the top-mass-collapse floor
of 0). The overall ``<out>/DONE`` marker is written on completion REGARDLESS of the verdict (DONE means
"build finished"; the GO/STOP value is recorded in the JSON, and probe_deploy.py does not read it)
and the driver exits 0.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import torch

import hub
from metrics import es, mean_mu, topmass_subset
from probe_config import ProbeConfig
from probe_model import load_probe
from probe_train import (instance_valid_of, recall_counts, score_shard, topk_valid, valid_mask_of)


def _median(xs: List[float]) -> float:
    import statistics
    vals = [float(x) for x in xs if x == x]                      # drop NaN
    return statistics.median(vals) if vals else float("nan")


def _shard_paths(data_dir: str, docs: List[int]) -> List[str]:
    docset = set(docs)
    return [os.path.join(data_dir, fn) for fn in sorted(os.listdir(data_dir))
            if fn.endswith(".pt") and int(fn[3:6]) in docset]


def run(out: str) -> int:
    device = hub.device()
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    cfg = ProbeConfig(model=meta["model"])
    rep = meta["dims"]["rep"]
    flat_cells = {int(k): set(v) for k, v in meta.get("flat_cells", {}).items()}
    probe, _pmeta = load_probe(os.path.join(out, "probe.pt"), device)
    data_dir = os.path.join(out, "data")
    heldout_paths = _shard_paths(data_dir, meta["heldout_docs"])
    if not heldout_paths:
        raise RuntimeError(f"no held-out shards under {data_dir}")

    budgets = list(cfg.deploy_budgets)                           # (8, 16)
    # per-budget accumulators (flat/non-flat ratios + win flags)
    acc: Dict[int, Dict[str, list]] = {
        b: {"flat_mass": [], "peaked_mass": [], "flat_bal": [], "flat_win": [],
            "flat_bal_win": []} for b in budgets}
    n_instances = n_flat = n_peaked = 0
    sn = sd = rn = rd = 0                                        # pooled swap/recall counts at s=budget_s
    s8 = int(meta["budget_s"])

    with torch.no_grad():
        for path in heldout_paths:
            shard = torch.load(path, map_location="cpu", weights_only=False)
            li = int(shard["layer"])
            flat_heads = flat_cells.get(li, set())
            scores, rows = score_shard(probe, shard, rep, device)
            N = scores.shape[-1]
            iv = instance_valid_of(rows, s8)
            # swap-recall / recall at the primary budget s8, pooled over the held-out set
            c = recall_counts(topk_valid(scores, rows, s8), shard["teacher_idx"].to(device),
                              shard["topmass_idx"].to(device), iv)
            sn += c[0]; sd += c[1]; rn += c[2]; rd += c[3]
            A_probe = {b: topk_valid(scores, rows, b).cpu() for b in budgets}
            P_rows = shard["P_rows"]; V = shard["V"]; rows_l = shard["rows"].tolist()
            es_mass8 = shard["es_mass"]; es_bal8 = shard["es_bal"]
            Hq, R = es_mass8.shape
            for h in range(Hq):
                is_flat = h in flat_heads
                kv = h // rep
                for r_idx, i in enumerate(rows_l):
                    if not bool(iv[r_idx]):
                        continue
                    p = P_rows[h, r_idx, : i + 1].double()
                    v = V[: i + 1, kv, :].double()
                    mu = mean_mu(p, v)
                    n_instances += 1
                    n_flat += int(is_flat); n_peaked += int(not is_flat)
                    for b in budgets:
                        if i + 1 <= b:
                            continue                            # fewer valid keys than the budget:
                            # top-b would include masked keys (never happens at min_ctx=256)
                        A = A_probe[b][r_idx, h]
                        es_probe = es(p, v, A, mu)
                        if b == s8:
                            em = float(es_mass8[h, r_idx]); eb = float(es_bal8[h, r_idx])
                        else:
                            em = es(p, v, topmass_subset(p, b), mu); eb = float("nan")
                        if em <= 1e-12:
                            continue                            # ratio undefined; skip this instance
                        ratio = es_probe / em
                        win = es_probe <= 0.9 * em
                        if is_flat:
                            acc[b]["flat_mass"].append(ratio)
                            acc[b]["flat_win"].append(float(win))
                            if b == s8:
                                acc[b]["flat_bal"].append(es_probe / eb if eb > 1e-12 else float("nan"))
                                acc[b]["flat_bal_win"].append(float(eb <= 0.9 * em))
                        else:
                            acc[b]["peaked_mass"].append(ratio)

    swap_recall_heldout = sn / sd if sd else 0.0
    recall_at_s = rn / rd if rd else 0.0

    # ---- assemble by_budget + the pre-registered gate ----
    by_budget: Dict[str, dict] = {}
    a8 = acc[s8]
    flat_mass_med8 = _median(a8["flat_mass"])
    gate_go = (flat_mass_med8 == flat_mass_med8 and flat_mass_med8 < cfg.offline_gate_ratio
               and swap_recall_heldout >= 0.05)
    reason = (f"es_probe/es_mass flat median = {flat_mass_med8:.3f} "
              f"({'<' if flat_mass_med8 < cfg.offline_gate_ratio else '>='} {cfg.offline_gate_ratio}), "
              f"swap_recall_heldout = {swap_recall_heldout:.3f} "
              f"({'>=' if swap_recall_heldout >= 0.05 else '<'} 0.05): "
              + ("both pass -> the prefill probe reconstructs flat cells at least as well as top-mass "
                 "AND recovers real teacher swaps -> GO." if gate_go else
                 "gate not met -> STOP (probe does not beat top-mass on flat cells, or swap-recall has "
                 "collapsed to the top-mass baseline)."))
    by_budget[str(s8)] = {
        "swap_recall_heldout": swap_recall_heldout, "recall_at_s": recall_at_s,
        "es_probe_over_mass_flat_median": flat_mass_med8,
        "es_probe_over_mass_peaked_median": _median(a8["peaked_mass"]),
        "es_probe_over_bal_flat_median": _median(a8["flat_bal"]),
        "win_frac_flat": (sum(a8["flat_win"]) / len(a8["flat_win"])) if a8["flat_win"] else float("nan"),
        "win_frac_flat_mass_baseline": (sum(a8["flat_bal_win"]) / len(a8["flat_bal_win"]))
                                        if a8["flat_bal_win"] else float("nan"),
        "gate": "GO" if gate_go else "STOP", "reason": reason,
    }
    for b in budgets:
        if b == s8:
            continue
        ab = acc[b]
        by_budget[str(b)] = {
            "es_probe_over_mass_flat_median": _median(ab["flat_mass"]),
            "es_probe_over_mass_peaked_median": _median(ab["peaked_mass"]),
            "win_frac_flat": (sum(ab["flat_win"]) / len(ab["flat_win"])) if ab["flat_win"]
                             else float("nan"),
            "note": "no captured teacher at this budget; probe-vs-top-mass only (es_mass recomputed).",
        }

    report = {
        "report": {"model": meta["model"], "tag": meta["tag"], "n_heldout_instances": n_instances,
                   "n_flat": n_flat, "n_peaked": n_peaked, "probe": "probe.pt"},
        "by_budget": by_budget,
        "verdict": "PROBE-OFFLINE-GO" if gate_go else "PROBE-OFFLINE-STOP",
    }
    with open(os.path.join(out, "probe_offline.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"=== the prefill probe offline: {n_instances} heldout instances "
          f"({n_flat} flat / {n_peaked} non-flat)",
          flush=True)
    print(f"  s={s8}: es_probe/mass flat_med={flat_mass_med8:.3f}  swap_recall={swap_recall_heldout:.3f}"
          f"  recall@s={recall_at_s:.3f}  win_frac_flat="
          f"{by_budget[str(s8)]['win_frac_flat']:.3f}", flush=True)
    print(f"VERDICT: {report['verdict']}  ({reason})", flush=True)
    open(os.path.join(out, "DONE"), "w").close()                # build-complete marker (gate separate)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    hub.add_args(ap, revision=False)
    args = ap.parse_args(argv)
    hub.configure(args)
    return run(args.out)


if __name__ == "__main__":
    raise SystemExit(main())
