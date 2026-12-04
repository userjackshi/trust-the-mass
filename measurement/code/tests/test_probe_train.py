"""CPU tests for the prefill probe Stage 2 (probe_train): the distillation loss, its masking, the selection
metrics, and the optimiser param groups.

Anchors: (1) the masked listwise-CE loss is finite and the target places ZERO mass on future keys
(j > i); (2) a few dozen gradient steps on one synthetic shard (teacher = top-mass with a planted
2-key swap) strictly lower the loss AND raise swap-recall above its collapsed init value of 0 -- the
whole point of the up-weighted-swap objective; (3) swap-recall / recall@s match a hand calculation
(pooled across instances); (4) weight decay lands on U, V only. torch is a hard dep (mirror
tests/test_best_subset.py)."""

import torch

from probe_config import ProbeConfig
from probe_model import MultiHeadProbe
from probe_train import (build_optimizer, build_target, instance_valid_of, listwise_ce_loss,
                       pooled_recall, recall_counts, score_shard, topk_valid, valid_mask_of)

torch.manual_seed(0)


# ---------------------------------------------------------------------------
# A synthetic tiny shard whose teacher is top-mass with a planted 2-key swap
# ---------------------------------------------------------------------------


def _synthetic_shard(seed=0):
    """L=1, Hq=2, Hkv=1, hd=4, N=32, R=3. Labels are built from a FRESH probe's ranking (which is
    exactly scaling*<q,k>, since a fresh probe has V=0): top-mass := the fresh top-s; teacher := drop
    the two weakest top-mass keys and add the next two (ranks s, s+1), a clean 2-key swap. So a fresh
    probe reproduces top-mass exactly -> initial swap-recall is 0 by construction."""
    torch.manual_seed(seed)
    L, Hq, Hkv, hd, N, R, s = 1, 2, 1, 4, 32, 3, 6
    rep = Hq // Hkv
    q_rows = torch.randn(R, Hq, hd)
    K_eff = torch.randn(N, Hkv, hd)
    rows = torch.tensor([20, 25, 30], dtype=torch.long)
    scaling = 0.5
    shard = {"layer": 0, "scaling": scaling, "rows": rows, "q_rows": q_rows, "K_eff": K_eff}

    fresh = MultiHeadProbe(L, Hq, hd, rank=hd, n_dist_buckets=6, n_sink=2)   # V=0 -> scores==scaled logits
    with torch.no_grad():
        scores = score_shard(fresh, shard, rep, "cpu")[0]        # (R,Hq,N)
    masked = scores.masked_fill(~valid_mask_of(rows, N).unsqueeze(1), float("-inf"))
    order = masked.argsort(dim=-1, descending=True)              # (R,Hq,N) ranks
    teacher = torch.zeros(Hq, R, s, dtype=torch.long)
    topmass = torch.zeros(Hq, R, s, dtype=torch.long)
    for h in range(Hq):
        for r in range(R):
            topmass[h, r] = order[r, h, :s]
            teacher[h, r] = torch.cat([order[r, h, : s - 2], order[r, h, s: s + 2]])   # 2-key swap
    shard["teacher_idx"] = teacher
    shard["topmass_idx"] = topmass
    return shard, rep, s, N


def test_loss_finite_and_target_masks_future():
    shard, rep, s, N = _synthetic_shard()
    rows = shard["rows"]
    target = build_target(shard["teacher_idx"], shard["topmass_idx"], N, swap_weight=4.0)
    # target sums to 1 per instance and is ZERO on every future key j > i
    assert torch.allclose(target.sum(-1), torch.ones_like(target.sum(-1)), atol=1e-6)
    for r_idx, i in enumerate(rows.tolist()):
        assert float(target[r_idx, :, i + 1:].abs().sum()) == 0.0
    # swapped keys carry more mass than kept top-mass keys (up-weighting is live)
    tea = shard["teacher_idx"].permute(1, 0, 2)
    top = shard["topmass_idx"].permute(1, 0, 2)
    is_swap = ~(tea.unsqueeze(-1) == top.unsqueeze(-2)).any(-1)  # (R,Hq,s)
    for r_idx in range(target.shape[0]):
        for h in range(target.shape[1]):
            sw = tea[r_idx, h][is_swap[r_idx, h]]
            kp = tea[r_idx, h][~is_swap[r_idx, h]]
            assert float(target[r_idx, h, sw].min()) > float(target[r_idx, h, kp].max())
    # the loss itself is finite (no 0*-inf NaN leaking from masked future keys)
    probe = MultiHeadProbe(1, 2, 4, rank=4, n_dist_buckets=6, n_sink=2)
    scores = score_shard(probe, shard, rep, "cpu")[0]
    loss = listwise_ce_loss(scores, target, valid_mask_of(rows, N), instance_valid_of(rows, s))
    assert torch.isfinite(loss)


def test_training_lowers_loss_and_raises_swap_recall():
    shard, rep, s, N = _synthetic_shard(seed=0)
    rows = shard["rows"]
    torch.manual_seed(0)
    probe = MultiHeadProbe(1, 2, 4, rank=4, n_dist_buckets=6, n_sink=2)
    cfg = ProbeConfig(lr=5e-2)
    opt = build_optimizer(probe, cfg)
    target = build_target(shard["teacher_idx"], shard["topmass_idx"], N, cfg.swap_weight)
    vmask = valid_mask_of(rows, N)
    iv = instance_valid_of(rows, s)

    def _metrics():
        with torch.no_grad():
            scores = score_shard(probe, shard, rep, "cpu")[0]
            loss = float(listwise_ce_loss(scores, target, vmask, iv))
            sr, _ = pooled_recall(topk_valid(scores, rows, s), shard["teacher_idx"],
                                  shard["topmass_idx"], iv)
        return loss, sr

    loss0, sr0 = _metrics()
    assert sr0 == 0.0                                            # fresh probe == top-mass -> no swaps
    for _ in range(60):
        scores = score_shard(probe, shard, rep, "cpu")[0]
        loss = listwise_ce_loss(scores, target, vmask, iv)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    loss1, sr1 = _metrics()
    assert loss1 < loss0                                         # loss strictly decreased
    assert sr1 > sr0                                            # swap-recall rose above the init floor


def test_selection_metrics_hand_case():
    # Two hand instances, s=3, pooled across them.
    #  r0: teacher [0,1,2], topmass [0,1,5] -> swap key {2}; A_probe [0,2,7]
    #      recovered swap {2}=1/1; recall |{0,2}|/3 = 2/3
    #  r1: teacher [3,4,6], topmass [3,4,9] -> swap key {6}; A_probe [3,9,10]
    #      recovered swap {} = 0/1;    recall |{3}|/3 = 1/3
    #  pooled swap-recall = 1/2; pooled recall@s = (2+1)/6 = 1/2
    teacher = torch.tensor([[[0, 1, 2], [3, 4, 6]]], dtype=torch.long)   # (Hq=1, R=2, s=3)
    topmass = torch.tensor([[[0, 1, 5], [3, 4, 9]]], dtype=torch.long)
    A_probe = torch.tensor([[[0, 2, 7]], [[3, 9, 10]]], dtype=torch.long)  # (R=2, Hq=1, s=3)
    iv = torch.tensor([True, True])
    sn, sd, rn, rd = recall_counts(A_probe, teacher, topmass, iv)
    assert (sn, sd, rn, rd) == (1, 2, 3, 6)
    sr, rec = pooled_recall(A_probe, teacher, topmass, iv)
    assert abs(sr - 0.5) < 1e-9 and abs(rec - 0.5) < 1e-9


def test_param_groups_weight_decay():
    probe = MultiHeadProbe(2, 3, 8, rank=4, n_dist_buckets=6, n_sink=2)
    cfg = ProbeConfig()
    opt = build_optimizer(probe, cfg)
    assert len(opt.param_groups) == 2
    g_decay, g_free = opt.param_groups
    assert g_decay["weight_decay"] == cfg.weight_decay and g_decay["weight_decay"] > 0
    assert g_free["weight_decay"] == 0.0
    assert any(p is probe.U for p in g_decay["params"])
    assert any(p is probe.V for p in g_decay["params"])
    free = {id(probe.w_logit), id(probe.dist_bias), id(probe.sink_bias)}
    assert {id(p) for p in g_free["params"]} == free
    # U, V are NOT in the no-decay group
    assert all(p is not probe.U and p is not probe.V for p in g_free["params"])
