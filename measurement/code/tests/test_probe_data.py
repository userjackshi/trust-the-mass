"""CPU tests for the prefill probe Stage 1 (probe_data): the balancing teacher, its pool, the shard I/O, the
flat-cell map, and the document split.

Anchors: (1) ``teacher_pool`` reproduces ``sparse_attn._apply_balancing_``'s pool EXACTLY -- the mass
part is the top-(s+pool_c) keys (NOT top-s) unioned with the top-pool_t value-norm keys, and it always
contains A*_s; (2) the balancing teacher never increases es, returns exactly s keys, and collapses to
top-mass on an already-balanced instance; (3) a shard round-trips through save/load preserving dtypes
and shapes; (4) the flat-cell map is the median-dropped-mass > thresh rule (strict >); (5) the train /
held-out / held-out-loss eval [0:56] document slices are pairwise disjoint. torch is a hard dep (mirror
tests/test_best_subset.py)."""

import torch

from metrics import es, mean_mu, topmass_subset
from probe_config import ProbeConfig
from probe_data import (build_shard, compute_teacher, flat_cells_from_dropped, resolve_docs,
                      save_shard, teacher_pool)

torch.manual_seed(0)


def _deploy_pool_ref(p, v, s, pool_c, pool_t):
    """Independent reimplementation of sparse_attn._apply_balancing_'s pool:
    top-(s+pool_c) mass UNION top-pool_t value-norm, via argsort (not topk) -> a set of indices."""
    n = p.numel()
    mass_order = torch.argsort(p, descending=True)
    mass = set(mass_order[: min(s + pool_c, n)].tolist())         # pool_m = s + pool_c mass keys
    vn_order = torch.argsort(v.norm(dim=-1), descending=True)
    dev = set(vn_order[: min(pool_t, n)].tolist())                # pool_t value-norm keys
    return mass | dev


def test_teacher_pool_matches_deploy_semantics():
    s, pool_c, pool_t = 8, 8, 8
    for _ in range(20):
        N, d = int(torch.randint(40, 120, (1,))), int(torch.randint(2, 16, (1,)))
        p = torch.rand(N, dtype=torch.float64); p /= p.sum()      # distinct values a.s. -> no ties
        v = torch.randn(N, d, dtype=torch.float64)
        pool = teacher_pool(p, v, s, pool_c, pool_t)
        assert set(pool.tolist()) == _deploy_pool_ref(p, v, s, pool_c, pool_t)
        # the mass part is top-(s+pool_c)=16, so A*_s (top-8) is always inside the pool
        assert set(topmass_subset(p, s).tolist()).issubset(set(pool.tolist()))
        # and the pool is sorted-unique (matches balancing_subset's set(pool.tolist()))
        assert torch.equal(pool, torch.unique(pool))


def test_teacher_reduces_es_and_sizes():
    # Planted instance where a subset other than top-mass wins (mirrors
    # test_best_subset.test_recovers_planted_nonmass_optimum): the top-2 mass pair misses mu, so the
    # balancing swap strictly lowers es.
    v = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-2.0, 0.0], [-2.0, 0.0]], dtype=torch.float64)
    p = torch.tensor([0.30, 0.30, 0.25, 0.15], dtype=torch.float64)
    s = 2
    t = compute_teacher(p, v, s, pool_c=8, pool_t=8, max_swaps=6)
    assert t["A_bal"].numel() == s and t["A_star"].numel() == s
    assert t["es_bal"] <= t["es_mass"] + 1e-12                    # balancing never increases es
    assert t["es_bal"] < t["es_mass"]                            # here it strictly wins
    assert t["n_swaps"] >= 1
    # es_mass / dropped_mass agree with the primitives
    mu = mean_mu(p.double(), v.double())
    assert abs(t["es_mass"] - es(p.double(), v.double(), topmass_subset(p, s), mu)) < 1e-9


def test_teacher_equals_topmass_when_balanced():
    # Symmetric instance: top-2 mass {0,1} already reconstructs mu=0 exactly (es_mass=0), so no swap
    # can improve -> the teacher IS top-mass, with zero swaps.
    v = torch.tensor([[1.0], [-1.0], [2.0], [-2.0]], dtype=torch.float64)
    p = torch.tensor([0.4, 0.4, 0.1, 0.1], dtype=torch.float64)
    t = compute_teacher(p, v, s=2, pool_c=8, pool_t=8, max_swaps=6)
    assert t["n_swaps"] == 0
    assert sorted(t["A_bal"].tolist()) == sorted(t["A_star"].tolist()) == [0, 1]
    assert t["es_mass"] < 1e-9 and t["es_bal"] < 1e-9


def test_shard_save_load_roundtrip(tmp_path):
    Hq, Hkv, hd, N, R, s = 4, 2, 8, 16, 3, 8
    rep = Hq // Hkv
    shard = {
        "example": 64, "layer": 5, "seq_len": N, "scaling": 0.125,
        "rows": torch.tensor([9, 12, 15], dtype=torch.long),
        "q_rows": torch.randn(R, Hq, hd, dtype=torch.float32),
        "K_eff": torch.randn(N, Hkv, hd, dtype=torch.float32),
        "V": torch.randn(N, Hkv, hd, dtype=torch.float32),
        "P_rows": torch.rand(Hq, R, N, dtype=torch.float32),
        "teacher_idx": torch.randint(0, N, (Hq, R, s), dtype=torch.long),
        "topmass_idx": torch.randint(0, N, (Hq, R, s), dtype=torch.long),
        "es_mass": torch.rand(Hq, R, dtype=torch.float32),
        "es_bal": torch.rand(Hq, R, dtype=torch.float32),
        "n_swaps": torch.randint(0, 6, (Hq, R), dtype=torch.long),
        "dropped_mass": torch.rand(Hq, R, dtype=torch.float32),
    }
    path = str(tmp_path / "doc064_layer05.pt")
    save_shard(path, shard)
    loaded = torch.load(path, weights_only=False)
    assert set(loaded) == set(shard)
    for k, val in shard.items():
        if torch.is_tensor(val):
            assert loaded[k].dtype == val.dtype and loaded[k].shape == val.shape
            assert torch.equal(loaded[k], val)
        else:
            assert loaded[k] == val


def test_build_shard_labels_and_shapes():
    # End-to-end assembly on synthetic P/V: shapes, dtypes, and that stored labels equal the teacher.
    torch.manual_seed(1)
    Hq, Hkv, hd, N, R, s = 4, 2, 4, 20, 2, 8
    rep = Hq // Hkv
    rows = [12, 17]
    cfg = ProbeConfig()
    P_rows = torch.zeros(Hq, R, N, dtype=torch.float32)          # causal: zero past i
    for h in range(Hq):
        for r_idx, i in enumerate(rows):
            row = torch.rand(i + 1)
            P_rows[h, r_idx, : i + 1] = row / row.sum()
    V_kv = torch.randn(N, Hkv, hd, dtype=torch.float32)
    qk_li = (torch.randn(R, Hq, hd), torch.randn(N, Hkv, hd), 0.25)
    shard = build_shard(64, 5, P_rows, V_kv, qk_li, rows, cfg, rep)
    assert shard["teacher_idx"].shape == (Hq, R, s) and shard["teacher_idx"].dtype == torch.long
    assert shard["P_rows"].shape == (Hq, R, N) and shard["V"].shape == (N, Hkv, hd)
    assert shard["es_mass"].shape == (Hq, R) and shard["n_swaps"].dtype == torch.long
    # recompute the teacher for one instance and check the stored labels match
    h, r_idx, i = 1, 0, rows[0]
    t = compute_teacher(P_rows[h, r_idx, : i + 1], V_kv[: i + 1, h // rep, :], s,
                        cfg.pool_c, cfg.pool_t, cfg.max_swaps)
    assert torch.equal(shard["teacher_idx"][h, r_idx], t["A_bal"])
    assert torch.equal(shard["topmass_idx"][h, r_idx], t["A_star"])
    assert abs(float(shard["es_mass"][h, r_idx]) - t["es_mass"]) < 1e-5


def test_flat_cells_median_rule():
    # median dropped mass STRICTLY above thresh -> flat. 0.25 exactly is NOT flat.
    dm = {
        (0, 0): [0.30, 0.40, 0.50],      # median 0.40 > 0.25 -> flat
        (0, 1): [0.10, 0.20, 0.24],      # median 0.20        -> non-flat
        (1, 0): [0.26, 0.90],            # median 0.58        -> flat
        (1, 1): [0.25, 0.25, 0.25],      # median 0.25 (== thresh, strict >) -> non-flat
    }
    flat = flat_cells_from_dropped(dm, thresh=0.25)
    assert flat == {0: {0}, 1: {0}}


def test_document_slices_disjoint():
    cfg = ProbeConfig()
    train, heldout = resolve_docs(cfg, smoke=False, train_lo=None, train_hi=None,
                                  heldout_lo=None, heldout_hi=None)
    deploy_eval = set(range(0, 56))                              # config.DeployConfig.n_examples
    assert train == list(range(64, 112)) and heldout == list(range(112, 120))
    assert set(train).isdisjoint(heldout)
    assert set(train).isdisjoint(deploy_eval) and set(heldout).isdisjoint(deploy_eval)
    # smoke narrows to the first 2 train / first 1 heldout, still disjoint from eval
    strain, sheldout = resolve_docs(cfg, smoke=True, train_lo=None, train_hi=None,
                                    heldout_lo=None, heldout_hi=None)
    assert strain == [64, 65] and sheldout == [112]
    assert set(strain).isdisjoint(sheldout) and set(strain).isdisjoint(deploy_eval)
