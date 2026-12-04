"""Prefill probe -- Stage 2: distil the probe toward the balancing teacher (same GPU job).

Trains ``probe_model.MultiHeadProbe`` by masked listwise cross-entropy against the balancing subset
labels captured in Stage 1 (``probe_data.py``). Shard-as-batch: one (doc, layer) shard is one optimiser
step -- the probe scores its sampled query rows against the GQA-expanded keys and is pushed to rank
the teacher's kept keys at the top.

The loss up-weights the keys the balancing teacher **swapped in** beyond top-mass (``swap_weight``),
because those are the only signal that distinguishes the target from the trivial top-mass baseline.

CRITICAL METRIC -- swap-recall@s: the fraction of teacher keys NOT already in top-mass that the probe
recovers in its top-s. A probe that merely reproduces top-mass has swap-recall ~= 0 and is USELESS
(it adds nothing over the deployable incumbent). recall@s (|A_probe cap A_bal|/s) is the coarser
"how much of the teacher set" number; swap-recall is the one the offline gate keys on.

Preempt-safe (mirrors ``measure_heads.py``): checkpoints (probe + optimiser + epoch) per epoch to
``<out>/ckpt_probe_train.pkl`` and resumes; SIGUSR1/SIGTERM -> checkpoint + exit 64 so the job can be
resubmitted. On completion writes ``<out>/probe.pt`` (``save_probe``), ``<out>/probe_train.json`` (per-epoch
loss / swap-recall / recall), and the ``<out>/TRAIN_DONE`` marker.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from typing import Dict, List, Tuple

import torch
from torch import Tensor

import hub
from probe_config import ProbeConfig
from probe_model import MultiHeadProbe, save_probe

EXIT_REQUEUE = 64

_STOP = {"flag": False}


def _request_stop(signum, frame):
    _STOP["flag"] = True


# ---------------------------------------------------------------------------
# Optimiser: weight decay on the bilinear factors (U, V) ONLY
# ---------------------------------------------------------------------------


def build_optimizer(probe: MultiHeadProbe, cfg: ProbeConfig) -> torch.optim.Optimizer:
    """AdamW with weight_decay on U, V only; w_logit / dist_bias / sink_bias get wd=0 (a fresh probe
    must be able to keep w_logit=1 and the biases at 0 without decay pulling them off the identity)."""
    return torch.optim.AdamW(
        [
            {"params": [probe.U, probe.V], "weight_decay": cfg.weight_decay},
            {"params": [probe.w_logit, probe.dist_bias, probe.sink_bias], "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )


# ---------------------------------------------------------------------------
# Masks, targets, loss, selection metrics (importable, unit-tested on CPU)
# ---------------------------------------------------------------------------


def valid_mask_of(rows: Tensor, N: int) -> Tensor:
    """(R, N) bool: key j is causal-valid for query row r iff j <= rows[r]."""
    j = torch.arange(N, device=rows.device)
    return j.unsqueeze(0) <= rows.unsqueeze(1)


def instance_valid_of(rows: Tensor, s: int) -> Tensor:
    """(R,) bool: an instance is trainable iff it has more valid keys than the budget (i+1 > s).
    None exist at min_ctx=256 (i >= 256 >> s), but the guard keeps the loss well-defined."""
    return (rows + 1) > s


def build_target(teacher_idx: Tensor, topmass_idx: Tensor, N: int, swap_weight: float) -> Tensor:
    """Per-instance distillation target -> (R, Hq, N), rows summing to 1 over valid keys.

    teacher_idx / topmass_idx are (Hq, R, s). Each teacher (balancing) key gets weight 1 if it is also
    a top-mass key, ``swap_weight`` if it is a swapped-in key (in A_bal but not A*); all other keys 0.
    Teacher keys are causal-valid by construction, so the target is 0 on every future key j > i."""
    Hq, R, s = teacher_idx.shape
    tea = teacher_idx.permute(1, 0, 2)                            # (R,Hq,s)
    top = topmass_idx.permute(1, 0, 2)                            # (R,Hq,s)
    in_top = (tea.unsqueeze(-1) == top.unsqueeze(-2)).any(-1)     # (R,Hq,s) teacher key in top-mass?
    w = torch.where(in_top, torch.ones(1, device=tea.device),
                    torch.full((1,), float(swap_weight), device=tea.device)).float()  # (R,Hq,s)
    target = torch.zeros(R, Hq, N, device=teacher_idx.device)
    target.scatter_add_(-1, tea, w)                              # A_bal keys are distinct -> no double count
    return target / target.sum(-1, keepdim=True).clamp_min(1e-30)


def listwise_ce_loss(scores: Tensor, target: Tensor, valid_mask: Tensor,
                     instance_valid: Tensor) -> Tensor:
    """Masked listwise cross-entropy -Sigma_j t_j log softmax(scores)_j, softmax over valid keys only,
    meaned over the shard's trainable instances. scores/target (R,Hq,N); valid_mask (R,N);
    instance_valid (R,). Invalid keys are masked to -inf before the softmax; their 0*(-inf) target
    contribution is zeroed so the loss is always finite."""
    vm = valid_mask.unsqueeze(1)                                 # (R,1,N)
    masked = scores.masked_fill(~vm, float("-inf"))
    logp = torch.log_softmax(masked, dim=-1)
    contrib = (target * logp).masked_fill(~vm, 0.0)              # kill 0*(-inf) NaN on future keys
    per_inst = -contrib.sum(-1)                                  # (R,Hq)
    sel = per_inst[instance_valid]                              # (n_valid_rows, Hq)
    if sel.numel() == 0:
        return (scores.sum() * 0.0)                             # degenerate shard: 0 loss, graph kept
    return sel.mean()


def topk_valid(scores: Tensor, rows: Tensor, s: int) -> Tensor:
    """Probe's kept set: top-s scores over the causal-valid keys -> (R, Hq, s) indices."""
    R, Hq, N = scores.shape
    masked = scores.masked_fill(~valid_mask_of(rows, N).unsqueeze(1), float("-inf"))
    return masked.topk(min(int(s), N), dim=-1).indices


def recall_counts(A_probe: Tensor, teacher_idx: Tensor, topmass_idx: Tensor,
                  instance_valid: Tensor = None) -> Tuple[int, int, int, int]:
    """Pooled numerators/denominators -> (swap_num, swap_den, rec_num, rec_den).

    swap-recall = swap_num/swap_den = (recovered teacher keys that are NOT in top-mass) / (all such
    swap keys). recall@s = rec_num/rec_den = (recovered teacher keys) / (s per instance). Pooling the
    counts across shards (rather than averaging ratios) makes the aggregate a true fraction and robust
    to instances with zero swaps. A_probe (R,Hq,s_probe); teacher_idx/topmass_idx (Hq,R,s)."""
    A = A_probe
    tea = teacher_idx.permute(1, 0, 2)                            # (R,Hq,s)
    top = topmass_idx.permute(1, 0, 2)                            # (R,Hq,s)
    R, Hq, s = tea.shape
    if instance_valid is None:
        instance_valid = torch.ones(R, dtype=torch.bool, device=tea.device)
    inst = instance_valid.view(R, 1, 1)
    tea_in_probe = (tea.unsqueeze(-1) == A.unsqueeze(-2)).any(-1) & inst   # (R,Hq,s)
    is_swap = (~(tea.unsqueeze(-1) == top.unsqueeze(-2)).any(-1)) & inst   # (R,Hq,s)
    swap_num = int((tea_in_probe & is_swap).sum())
    swap_den = int(is_swap.sum())
    rec_num = int(tea_in_probe.sum())
    rec_den = int(instance_valid.sum()) * Hq * s
    return swap_num, swap_den, rec_num, rec_den


def pooled_recall(A_probe: Tensor, teacher_idx: Tensor, topmass_idx: Tensor,
                  instance_valid: Tensor = None) -> Tuple[float, float]:
    """(swap_recall, recall_at_s) from ``recall_counts``; 0.0 where a denominator is empty."""
    sn, sd, rn, rd = recall_counts(A_probe, teacher_idx, topmass_idx, instance_valid)
    return (sn / sd if sd else 0.0), (rn / rd if rd else 0.0)


# ---------------------------------------------------------------------------
# Shard scoring
# ---------------------------------------------------------------------------


def score_shard(probe: MultiHeadProbe, shard: dict, rep: int, device) -> Tuple[Tensor, Tensor]:
    """(scores (R,Hq,N), rows (R,)) for one shard: GQA-expand K to query heads and run score_rows."""
    q_rows = shard["q_rows"].to(device)                          # (R,Hq,hd)
    K_exp = shard["K_eff"].to(device).repeat_interleave(rep, dim=1)  # (N,Hkv,hd)->(N,Hq,hd)
    rows = shard["rows"].to(device)
    scores = probe.score_rows(int(shard["layer"]), q_rows, K_exp, float(shard["scaling"]), rows)
    return scores, rows


def _shard_paths(data_dir: str, docs: List[int]) -> List[str]:
    docset = set(docs)
    out = []
    for fn in sorted(os.listdir(data_dir)):
        if fn.endswith(".pt") and int(fn[3:6]) in docset:
            out.append(os.path.join(data_dir, fn))
    return out


@torch.no_grad()
def eval_selection(probe: MultiHeadProbe, shard_paths: List[str], rep: int, s: int,
                   device) -> Tuple[float, float]:
    """(swap_recall, recall_at_s) over the given shards, pooling counts across shards."""
    sn = sd = rn = rd = 0
    for path in shard_paths:
        shard = torch.load(path, map_location="cpu", weights_only=False)
        scores, rows = score_shard(probe, shard, rep, device)
        iv = instance_valid_of(rows, s)
        A_probe = topk_valid(scores, rows, s)
        c = recall_counts(A_probe, shard["teacher_idx"].to(device),
                          shard["topmass_idx"].to(device), iv)
        sn += c[0]; sd += c[1]; rn += c[2]; rd += c[3]
    return (sn / sd if sd else 0.0), (rn / rd if rd else 0.0)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(out: str, smoke: bool) -> int:
    t0 = time.time()
    with open(os.path.join(out, "meta.json")) as f:
        meta = json.load(f)
    dims = meta["dims"]
    L, Hq, hd, rep = dims["L"], dims["Hq"], dims["hd"], dims["rep"]
    s = int(meta["budget_s"])
    cfg = ProbeConfig(model=meta["model"])
    epochs = 2 if smoke else cfg.epochs
    swap_weight = cfg.swap_weight
    device = hub.device()
    data_dir = os.path.join(out, "data")
    train_paths = _shard_paths(data_dir, meta["train_docs"])
    heldout_paths = _shard_paths(data_dir, meta["heldout_docs"])
    if not train_paths:
        raise RuntimeError(f"no train shards under {data_dir}; run probe_data.py first")

    probe = MultiHeadProbe(L, Hq, hd, rank=cfg.rank, n_dist_buckets=cfg.n_dist_buckets,
                           n_sink=cfg.n_sink)
    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    ckpt_path = os.path.join(out, "ckpt_probe_train.pkl")
    start_epoch = 0
    per_epoch: List[dict] = []
    if os.path.exists(ckpt_path):
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        probe.load_state_dict(blob["probe"])
        start_epoch = int(blob["epoch"])
        per_epoch = blob.get("per_epoch", [])
    probe = probe.to(device)
    opt = build_optimizer(probe, cfg)
    if os.path.exists(ckpt_path):
        opt.load_state_dict(blob["opt"])

    print(f"=== the prefill probe train {meta['model']}: L={L} Hq={Hq} hd={hd} rep={rep} s={s}, "
          f"{len(train_paths)} train / {len(heldout_paths)} heldout shards, epochs={epochs} "
          f"(from {start_epoch}), swap_weight={swap_weight}, dev={device}, "
          f"job={os.environ.get('SLURM_JOB_ID','NA')} ===", flush=True)

    def _save_ckpt(next_epoch: int):
        tmp = ckpt_path + ".tmp"
        torch.save({"probe": probe.state_dict(), "opt": opt.state_dict(),
                    "epoch": next_epoch, "per_epoch": per_epoch}, tmp)
        os.replace(tmp, ckpt_path)

    for epoch in range(start_epoch, epochs):
        g = torch.Generator().manual_seed(1234 + epoch)
        order = torch.randperm(len(train_paths), generator=g).tolist()
        probe.train()
        loss_sum, n_steps = 0.0, 0
        sn = sd = rn = rd = 0                                    # pooled train swap/recall counts
        for idx in order:
            shard = torch.load(train_paths[idx], map_location="cpu", weights_only=False)
            scores, rows = score_shard(probe, shard, rep, device)
            N = scores.shape[-1]
            tea = shard["teacher_idx"].to(device)
            top = shard["topmass_idx"].to(device)
            iv = instance_valid_of(rows, s)
            target = build_target(tea, top, N, swap_weight)
            loss = listwise_ce_loss(scores, target, valid_mask_of(rows, N), iv)
            with torch.no_grad():                               # train swap-recall (no extra forward)
                c = recall_counts(topk_valid(scores.detach(), rows, s), tea, top, iv)
                sn += c[0]; sd += c[1]; rn += c[2]; rd += c[3]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss); n_steps += 1
        swap_recall_train = sn / sd if sd else 0.0
        probe.eval()
        swap_recall_heldout, recall_heldout = eval_selection(probe, heldout_paths, rep, s, device)
        rec = {"epoch": epoch, "loss": loss_sum / max(n_steps, 1),
               "swap_recall_train": swap_recall_train,
               "swap_recall_heldout": swap_recall_heldout, "recall_at_s": recall_heldout,
               "elapsed": time.time() - t0}
        per_epoch.append(rec)
        _save_ckpt(epoch + 1)
        print(f"  epoch {epoch}: loss={rec['loss']:.4f}  swap_recall[train={swap_recall_train:.3f} "
              f"heldout={swap_recall_heldout:.3f}]  recall@s={recall_heldout:.3f}", flush=True)
        if _STOP["flag"]:
            print(f"=== signal: checkpointed through epoch {epoch}; exit {EXIT_REQUEUE} ===",
                  flush=True)
            return EXIT_REQUEUE

    final = per_epoch[-1] if per_epoch else {}
    save_probe(probe.cpu(), os.path.join(out, "probe.pt"),
               meta={"model": meta["model"], "budget_s": s, "epochs": epochs,
                     "final_swap_recall_heldout": final.get("swap_recall_heldout", float("nan")),
                     "final_recall_at_s": final.get("recall_at_s", float("nan"))})
    with open(os.path.join(out, "probe_train.json"), "w") as f:
        json.dump({"config": {"model": meta["model"], "epochs": epochs, "lr": cfg.lr,
                              "weight_decay": cfg.weight_decay, "swap_weight": swap_weight,
                              "rank": cfg.rank, "n_dist_buckets": cfg.n_dist_buckets,
                              "n_sink": cfg.n_sink, "budget_s": s, "smoke": smoke},
                   "per_epoch": per_epoch, "elapsed": time.time() - t0}, f, indent=2)
    print(f"=== the prefill probe train DONE: wrote {out}/probe.pt (swap_recall_heldout="
          f"{final.get('swap_recall_heldout', float('nan')):.3f}) ===", flush=True)
    open(os.path.join(out, "TRAIN_DONE"), "w").close()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    hub.add_args(ap, revision=False)
    args = ap.parse_args(argv)
    hub.configure(args)
    return run(args.out, args.smoke)


if __name__ == "__main__":
    raise SystemExit(main())
