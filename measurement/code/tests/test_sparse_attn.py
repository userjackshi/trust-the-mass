"""Sparse-attention operator of the loss runs == m_A of §2, and == dense at full budget.

The held-out loss experiment (measure_loss.py) runs a frozen LM with attention restricted to a
budget of ``s`` keys per query, via ``sparse_attn.patch_eager``. A subtle error in the masking /
renormalise / GQA / mask handling would give plausible-looking but wrong perplexities. This file
pins faithfulness two ways: (1) the single-row operator equals ``metrics.conditional_mean``
(m_A), and (2) on a tiny random Qwen2 (built from config, CPU float32, no downloads) the patched
forward at full budget reproduces the unpatched logits. Plus selector sanity, the balancing
es-reduction, and patch restoration.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import sparse_attn  # noqa: E402
from sparse_attn import (  # noqa: E402
    SparseCfg, build_selection_mask, flat_cells_from_run, patch_eager, sparse_row_output,
)
from metrics import conditional_mean, es, mean_mu, topmass_subset  # noqa: E402

try:
    from transformers import AutoModelForCausalLM, Qwen2Config
except ImportError:  # pragma: no cover
    pytest.skip("transformers lacks Qwen2", allow_module_level=True)

N = 96
HQ, HKV, HD, LAYERS = 4, 2, 16, 3


# --------------------------------------------------------------------------- operator identity


def test_operator_identity_ex_bite_anchor():
    """sparse_row_output(p, v, A) == conditional_mean(p, v, A) on Example A.1's instance (m_A=0)."""
    v = torch.tensor([[-1.0], [1.0], [5.0]], dtype=torch.float64)
    p = torch.tensor([0.45, 0.45, 0.10], dtype=torch.float64)
    A = torch.tensor([0, 1])
    got = sparse_row_output(p, v, A)
    want = conditional_mean(p, v, A)
    assert torch.allclose(got, want, atol=1e-12)
    assert abs(float(got[0])) < 1e-12                          # m_{0,1} = 0


def test_operator_identity_random():
    torch.manual_seed(0)
    for _ in range(20):
        M, d = torch.randint(6, 40, (1,)).item(), torch.randint(1, 6, (1,)).item()
        p = torch.rand(M, dtype=torch.float64); p /= p.sum()
        v = torch.randn(M, d, dtype=torch.float64)
        s = torch.randint(2, M, (1,)).item()
        A = topmass_subset(p, s)
        assert torch.allclose(sparse_row_output(p, v, A), conditional_mean(p, v, A), atol=1e-12)


# --------------------------------------------------------------------------- selector masks


def _causal_instance():
    """A 1x1xNxN causal P whose LAST row plants an optimum other than top-mass, and the planted V/mu."""
    Nn = 4
    P = torch.zeros(1, 1, Nn, Nn, dtype=torch.float32)
    P[0, 0, 0, 0] = 1.0
    P[0, 0, 1, :2] = torch.tensor([0.5, 0.5])
    P[0, 0, 2, :3] = torch.tensor([0.3, 0.3, 0.4])
    P[0, 0, 3, :] = torch.tensor([0.30, 0.30, 0.25, 0.15])     # top-mass {0,1}; optimum {0,2}
    V = torch.tensor([[[[1.0, 1.0], [1.0, -1.0], [-2.0, 0.0], [-2.0, 0.0]]]], dtype=torch.float32)
    keepable = torch.tril(torch.ones(Nn, Nn, dtype=torch.bool))[None, None]
    mu = torch.matmul(P, V)
    return P, V, mu, keepable


def _es_row(mu_row, p_row, mask, V):
    pm = p_row * mask
    pm = pm / pm.sum().clamp_min(1e-30)
    m = (pm.unsqueeze(-1) * V).sum(0)
    return float((mu_row - m).norm())


def test_topmass_mask_matches_topmass_subset():
    P, V, mu, keepable = _causal_instance()
    M = build_selection_mask(P, V, mu, 0, SparseCfg(selector="topmass", s=2), keepable)
    row = M[0, 0, 3]
    assert set(row.nonzero().flatten().tolist()) == set(topmass_subset(P[0, 0, 3], 2).tolist())
    assert int(row.sum()) == 2


def test_massvnorm_mask_keeps_mass_and_norm():
    # s=2, alpha=0.5 -> k=1 outlier + 1 mass. Unambiguous: key 0 top mass, key 3 top value-norm.
    Nn = 4
    P = torch.zeros(1, 1, Nn, Nn, dtype=torch.float32)
    P[0, 0, 3, :] = torch.tensor([0.40, 0.30, 0.20, 0.10])     # distinct masses -> key 0 heaviest
    keepable = torch.tril(torch.ones(Nn, Nn, dtype=torch.bool))[None, None]
    V = torch.tensor([[[[0.1, 0.0], [0.1, 0.0], [0.1, 0.0], [9.0, 0.0]]]], dtype=torch.float32)
    mu = torch.matmul(P, V)
    M = build_selection_mask(P, V, mu, 0, SparseCfg(selector="mass_vnorm", s=2, outlier_alpha=0.5),
                             keepable)
    row3 = M[0, 0, 3]
    assert int(row3.sum()) == 2
    assert bool(row3[0])                                        # the mass winner (heaviest, key 0)
    assert bool(row3[3])                                        # the highest value-norm key (key 3)


def test_balancing_reduces_es_below_topmass():
    """The batched balancing swap finds a subset other than top-mass that beats it by >10% (planted)."""
    P, V, mu, keepable = _causal_instance()
    cfg = SparseCfg(selector="balancing", s=2, pool_c=8, pool_t=8, max_swaps=6)
    M = build_selection_mask(P, V, mu, 0, cfg, keepable)
    mu3, p3 = mu[0, 0, 3], P[0, 0, 3]
    es_bal = _es_row(mu3, p3, M[0, 0, 3].float(), V[0, 0])
    Mtm = build_selection_mask(P, V, mu, 0, SparseCfg(selector="topmass", s=2), keepable)
    es_mass = _es_row(mu3, p3, Mtm[0, 0, 3].float(), V[0, 0])
    assert es_bal <= 0.9 * es_mass                              # at least 10% below top-mass
    assert es_bal <= es_mass + 1e-9                             # es is non-increasing (monotone)


def test_targeted_only_touches_flat_heads():
    P, V, mu, keepable = _causal_instance()
    # flat_cells empty -> targeted == top-mass everywhere
    M_none = build_selection_mask(P, V, mu, 0, SparseCfg(selector="targeted", s=2), keepable)
    M_tm = build_selection_mask(P, V, mu, 0, SparseCfg(selector="topmass", s=2), keepable)
    assert torch.equal(M_none, M_tm)
    # flat head 0 present -> targeted == balancing on that head
    cfg = SparseCfg(selector="targeted", s=2, pool_c=8, pool_t=8, max_swaps=6, flat_cells={0: {0}})
    M_flat = build_selection_mask(P, V, mu, 0, cfg, keepable)
    M_bal = build_selection_mask(P, V, mu, 0,
                                 SparseCfg(selector="balancing", s=2, pool_c=8, pool_t=8), keepable)
    assert torch.equal(M_flat[0, 0, 3], M_bal[0, 0, 3])


# --------------------------------------------------------------------------- model-level faithfulness


def _tiny_eager():
    cfg = Qwen2Config(
        vocab_size=512, hidden_size=HQ * HD, intermediate_size=128,
        num_hidden_layers=LAYERS, num_attention_heads=HQ, num_key_value_heads=HKV,
        max_position_embeddings=256, rope_theta=10_000.0, attention_dropout=0.0,
        use_sliding_window=False, tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").float().eval()
    if hasattr(m, "set_attn_implementation"):
        m.set_attn_implementation("eager")
    return m


def _ids():
    torch.manual_seed(1)
    return torch.randint(0, 512, (N,))


def test_patched_dense_equals_unpatched():
    """Patched forward with the dense selector, and top-mass at full budget, reproduce the
    unpatched logits -- the operator == dense anchor (catches mask/scaling/GQA errors)."""
    m = _tiny_eager()
    ids = _ids().unsqueeze(0)
    with torch.no_grad():
        ref = m(input_ids=ids, use_cache=False).logits
    with patch_eager(m):
        sparse_attn._SPARSE.cfg = SparseCfg(selector="dense", s=8)
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            dense = m(input_ids=ids, use_cache=False).logits
        assert torch.allclose(dense, ref, atol=1e-5, rtol=1e-4)
        sparse_attn._SPARSE.cfg = SparseCfg(selector="topmass", s=N)   # budget >= context -> dense
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            full = m(input_ids=ids, use_cache=False).logits
        assert torch.allclose(full, ref, atol=1e-4, rtol=1e-4)
    sparse_attn._SPARSE.cfg = None


def test_sparse_changes_logits_and_records_es():
    """A small budget must actually change the logits and record positive reconstruction error."""
    m = _tiny_eager()
    ids = _ids().unsqueeze(0)
    with torch.no_grad():
        ref = m(input_ids=ids, use_cache=False).logits
    with patch_eager(m):
        sparse_attn._SPARSE.cfg = SparseCfg(selector="topmass", s=4, min_ctx=16)
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            sparse = m(input_ids=ids, use_cache=False).logits
        assert not torch.allclose(sparse, ref, atol=1e-3)      # sparsification bites
        cells = sparse_attn._SPARSE.per_cell_es()
        assert len(cells) == LAYERS * HQ
        assert max(cells.values()) > 0.0                        # some head loses mass
    sparse_attn._SPARSE.cfg = None


def test_patch_restores_global():
    m = _tiny_eager()
    import sys
    modname = type(m.model.layers[0].self_attn).__module__
    orig = sys.modules[modname].eager_attention_forward
    with patch_eager(m):
        assert sys.modules[modname].eager_attention_forward is sparse_attn.sparse_eager_attention_forward
    assert sys.modules[modname].eager_attention_forward is orig


# --------------------------------------------------------------------------- flat-cell map


def test_flat_cells_from_run():
    # cell (0,0) flat (median dropped_mass 0.4 > 0.25); cell (0,1) non-flat (0.1).
    run = {"records": [
        {"layer": 0, "head": 0, "s": 8, "dropped_mass": 0.35},
        {"layer": 0, "head": 0, "s": 8, "dropped_mass": 0.45},
        {"layer": 0, "head": 1, "s": 8, "dropped_mass": 0.05},
        {"layer": 0, "head": 1, "s": 8, "dropped_mass": 0.15},
        {"layer": 0, "head": 0, "s": 16, "dropped_mass": 0.05},   # wrong budget, ignored
    ]}
    flat = flat_cells_from_run(run, budget=8, thresh=0.25)
    assert flat == {0: {0}}


# --------------------------------------------------------------------------- self-derived map


def test_self_map_dropped_mass_classifies_flat_vs_nonflat():
    """The self-derived map (dropped mass at flat_budget, median > thresh) flags the flat head only:
    head 0 is non-flat (a spike), head 1 is flat (uniform)."""
    Nn = 16
    P = torch.zeros(1, 2, Nn, Nn)
    for i in range(Nn):
        P[0, 0, i, 0] = 0.95                                    # head 0: spike on key 0 -> low dropped mass
        if i > 0:
            P[0, 0, i, 1:i + 1] = 0.05 / i
        P[0, 1, i, :i + 1] = 1.0 / (i + 1)                     # head 1: uniform -> high dropped mass
    cfg = SparseCfg(build_map=True, min_ctx=8, flat_budget=2, flat_thresh=0.25, map_stride=1)
    sparse_attn._SPARSE.reset()
    sparse_attn._SPARSE.record_dropped_mass(0, P, cfg)
    flat = sparse_attn._SPARSE.self_derived_flat_cells(0.25)
    sparse_attn._SPARSE.reset()
    assert flat == {0: {1}}                                    # only the flat (uniform) head


def test_self_map_runs_on_model():
    """A build_map dense forward on the tiny model records every layer and yields a valid map."""
    m = _tiny_eager()
    ids = _ids().unsqueeze(0)
    with patch_eager(m):
        sparse_attn._SPARSE.cfg = SparseCfg(selector="dense", build_map=True, min_ctx=16,
                                         flat_budget=4, map_stride=8)
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            m(input_ids=ids, use_cache=False)
        assert set(sparse_attn._SPARSE.dm) == set(range(LAYERS))  # dropped mass recorded for all layers
        flat = sparse_attn._SPARSE.self_derived_flat_cells(0.25)
        for li, heads in flat.items():
            assert 0 <= li < LAYERS and all(0 <= h < HQ for h in heads)
    sparse_attn._SPARSE.cfg = None
