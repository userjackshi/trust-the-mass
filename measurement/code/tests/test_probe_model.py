"""CPU tests for the prefill probe (MultiHeadProbe + save/load).

Anchors: (1) the torch full-grid score_layer matches the independent numpy reference
probe_score_numpy element-wise; (2) score_rows returns exactly the sampled rows of score_layer;
(3) a fresh probe (V=0, biases=0, w_logit=1) scores EXACTLY the model's rescaled attention logits,
so its top-s is the attention-logit top-s (== top-mass up to softmax monotonicity); (4) the caller's
GQA expansion convention (repeat_interleave: head h reads kv-head h//rep) is pinned; (5) save/load
round-trips state + meta and returns a grad-free probe; (6) the parameter count equals the derived
per-(layer,head) formula. torch is a hard dep here (mirror tests/test_best_subset.py).
"""

import numpy as np
import torch

from probe_model import MultiHeadProbe, load_probe, probe_score_numpy, save_probe

torch.manual_seed(0)


def _randomize_(probe: MultiHeadProbe) -> None:
    """Fill every parameter with random values so all four score terms are active (a fresh probe has
    V=0 and zero biases, which would mask most terms)."""
    with torch.no_grad():
        for p in probe.parameters():
            p.copy_(torch.randn_like(p))


def _head_params_np(probe: MultiHeadProbe, l: int, h: int):
    """Extract the (layer l, head h) params as float64 numpy for the reference scorer."""
    return (
        float(probe.w_logit[l, h]),
        probe.U[l, h].detach().numpy().astype(np.float64),
        probe.V[l, h].detach().numpy().astype(np.float64),
        probe.dist_bias[l, h].detach().numpy().astype(np.float64),
        float(probe.sink_bias[l, h]),
    )


def test_score_layer_matches_numpy_reference():
    L, Hq, hd, r, N = 2, 3, 4, 2, 5
    scaling = 0.5
    probe = MultiHeadProbe(L, Hq, hd, rank=r, n_dist_buckets=6, n_sink=2)
    _randomize_(probe)
    q = torch.randn(1, Hq, N, hd)
    k = torch.randn(1, Hq, N, hd)
    for l in range(L):
        S = probe.score_layer(l, q, k, scaling)                # (1,Hq,N,N)
        assert S.shape == (1, Hq, N, N) and S.dtype == torch.float32
        for h in range(Hq):
            w, U, V, db, sb = _head_params_np(probe, l, h)
            K_np = k[0, h].numpy().astype(np.float64)          # (N,hd)
            for i in range(N):
                q_i = q[0, h, i].numpy().astype(np.float64)    # (hd,)
                ref = probe_score_numpy(w, U, V, db, sb, q_i, K_np, scaling,
                                        row_pos=i, n_sink=probe.n_sink)
                assert np.allclose(S[0, h, i].detach().numpy(), ref, atol=1e-5)


def test_score_rows_equals_score_layer_rows():
    L, Hq, hd, r, N = 2, 3, 4, 2, 6
    scaling = 0.5
    rows = [2, 4]
    probe = MultiHeadProbe(L, Hq, hd, rank=r, n_dist_buckets=6, n_sink=2)
    _randomize_(probe)
    q_full = torch.randn(1, Hq, N, hd)
    k_full = torch.randn(1, Hq, N, hd)
    q_rows = q_full[0][:, rows, :].transpose(0, 1).contiguous()      # (R,Hq,hd)
    K = k_full[0].transpose(0, 1).contiguous()                       # (N,Hq,hd)
    row_pos = torch.tensor(rows, dtype=torch.long)
    for l in range(L):
        S_layer = probe.score_layer(l, q_full, k_full, scaling)      # (1,Hq,N,N)
        S_rows = probe.score_rows(l, q_rows, K, scaling, row_pos)    # (R,Hq,N)
        assert S_rows.shape == (len(rows), Hq, N)
        want = S_layer[0][:, rows, :].transpose(0, 1)                # (R,Hq,N)
        assert torch.allclose(S_rows, want, atol=1e-6)


def test_fresh_probe_equals_scaled_logits():
    L, Hq, hd, N = 2, 3, 4, 5
    scaling = 0.5
    probe = MultiHeadProbe(L, Hq, hd, rank=2, n_dist_buckets=6, n_sink=2)  # fresh: V=0, biases=0
    q = torch.randn(1, Hq, N, hd)
    k = torch.randn(1, Hq, N, hd)
    for l in range(L):
        S = probe.score_layer(l, q, k, scaling)
        expected = scaling * torch.matmul(q, k.transpose(-2, -1))    # model attention logits
        assert torch.allclose(S, expected, atol=1e-7, rtol=0.0)      # V=0 kills bilinear; biases 0
    # top-s of the fresh probe == top-s of the attention logits (scaling>0 preserves order)
    S0 = probe.score_layer(0, q, k, scaling)
    logits = torch.matmul(q, k.transpose(-2, -1))
    for h in range(Hq):
        for i in range(N):
            a = torch.topk(S0[0, h, i], 2).indices.sort().values
            b = torch.topk(logits[0, h, i], 2).indices.sort().values
            assert torch.equal(a, b)


def test_gqa_expansion_convention():
    L, Hkv, rep, hd, N, R = 2, 2, 3, 4, 6, 3
    Hq = Hkv * rep                                                   # 6 query heads
    scaling = 0.5
    probe = MultiHeadProbe(L, Hq, hd, rank=2, n_dist_buckets=6, n_sink=2)
    _randomize_(probe)
    K_eff = torch.randn(N, Hkv, hd)                                  # capture-native kv-head keys
    K_exp = K_eff.repeat_interleave(rep, dim=1)                      # (N,Hq,hd): head h <- kv h//rep
    q_rows = torch.randn(R, Hq, hd)
    row_pos = torch.tensor([1, 3, 5], dtype=torch.long)
    for l in range(L):
        S = probe.score_rows(l, q_rows, K_exp, scaling, row_pos)     # (R,Hq,N)
        for h in range(Hq):
            kv = h // rep
            assert torch.equal(K_exp[:, h], K_eff[:, kv])            # the pinned convention
            w, U, V, db, sb = _head_params_np(probe, l, h)
            K_head = K_eff[:, kv].numpy().astype(np.float64)         # (N,hd)
            for r_idx in range(R):
                q_i = q_rows[r_idx, h].numpy().astype(np.float64)
                ref = probe_score_numpy(w, U, V, db, sb, q_i, K_head, scaling,
                                        row_pos=int(row_pos[r_idx]), n_sink=probe.n_sink)
                assert np.allclose(S[r_idx, h].detach().numpy(), ref, atol=1e-5)


def test_save_load_roundtrip(tmp_path):
    probe = MultiHeadProbe(3, 4, 8, rank=2, n_dist_buckets=5, n_sink=3)
    _randomize_(probe)
    path = str(tmp_path / "probe.pt")
    meta = {"model": "Qwen/Qwen2.5-1.5B", "epoch": 7}
    save_probe(probe, path, meta)
    loaded, meta2 = load_probe(path, "cpu")
    # identical state dict tensors
    sd0, sd1 = probe.state_dict(), loaded.state_dict()
    assert set(sd0) == set(sd1)
    for kkey in sd0:
        assert torch.equal(sd0[kkey], sd1[kkey])
    # meta preserved (user meta + injected architecture dims)
    assert meta2["model"] == "Qwen/Qwen2.5-1.5B" and meta2["epoch"] == 7
    assert (meta2["n_layers"], meta2["n_heads"], meta2["head_dim"]) == (3, 4, 8)
    assert (meta2["rank"], meta2["n_dist_buckets"], meta2["n_sink"]) == (2, 5, 3)
    # loaded probe is grad-free
    assert all(not p.requires_grad for p in loaded.parameters())


def test_param_count_qwen_dims():
    L, Hq, hd, r, nb = 28, 12, 128, 16, 20                          # Qwen2.5-1.5B dims
    probe = MultiHeadProbe(L, Hq, hd, rank=r, n_dist_buckets=nb)     # n_sink default 4
    # per (layer,head): U (r*hd) + V (r*hd) + w_logit (1) + dist_bias (nb) + sink_bias (1)
    expected = L * Hq * (2 * r * hd + 1 + nb + 1)
    total = sum(p.numel() for p in probe.parameters())
    assert total == expected == 1_383_648
