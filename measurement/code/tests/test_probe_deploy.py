"""CPU tests for the prefill probe deploy wrapper (probe_deploy.probe_patch_selection_mask + the probe methods).

The deploy driver adds two prefill-legal methods (``probe`` / ``probe_targeted``) by a RUNTIME
monkeypatch of ``sparse_attn.build_selection_mask`` -- a subtle error in the mask/head-scatter/scaling
threading would give plausible but wrong perplexities. This file pins the wrapper the way
tests/test_sparse_attn.py pins the operator:

  1. delegation      -- a non-probe selector under the patch == the ORIGINAL build_selection_mask
                        (bitwise), so the other selectors keep working.
  2. probe mask      -- boolean, exactly min(s, i+1) kept per valid query row, subset of keepable.
  3. probe_targeted  -- flat_cells={} == top-mass; flat_cells={0: all heads} == the probe mask (L0).
  4. FULL-BUDGET==DENSE -- patched "probe" forward at s>=N (fresh probe, true scaling) reproduces the
                        UNPATCHED logits: pins scaling threading + operator faithfulness in one test.
  5. fresh-probe==topmass -- at s=4 a fresh probe (V=0, biases=0, w_logit=1) ranks by the model's own
                        logit, so its mask equals the top-mass mask (random q/k => ties measure zero).
  6. restoration     -- the module global is the pre-patch object after the context, even on exception.

torch + transformers are hard deps here (mirror tests/test_sparse_attn.py). CPU float32, no downloads.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import sparse_attn  # noqa: E402
from sparse_attn import SparseCfg, _topmass_mask, patch_eager  # noqa: E402
from probe_model import MultiHeadProbe  # noqa: E402
from probe_deploy import _PROBE, _probe_build_selection_mask, probe_patch_selection_mask  # noqa: E402

try:
    from transformers import AutoModelForCausalLM, Qwen2Config
except ImportError:  # pragma: no cover
    pytest.skip("transformers lacks Qwen2", allow_module_level=True)

N = 96
HQ, HKV, HD, LAYERS = 4, 2, 16, 3


# --------------------------------------------------------------------------- fixtures / helpers


def _fresh_probe():
    """A fresh MultiHeadProbe sized to the tiny model: V=0, biases=0, w_logit=1 => score is exactly
    the model's rescaled attention logit (score_layer's designed-in init)."""
    torch.manual_seed(0)
    p = MultiHeadProbe(LAYERS, HQ, HD, rank=4, n_dist_buckets=6, n_sink=2)
    return p.eval().requires_grad_(False)


def _drifted_probe(seed=0):
    """A fresh probe whose w_logit / U / V are perturbed off the identity init -- the deployed state
    after distillation (w_logit drifted, V no longer 0). A large V drift makes the bilinear term
    dominate so the probe's top-s ranking clearly departs from the model's own logit ranking."""
    torch.manual_seed(seed)
    p = MultiHeadProbe(LAYERS, HQ, HD, rank=4, n_dist_buckets=6, n_sink=2)
    with torch.no_grad():
        p.w_logit.mul_(0.5 + torch.rand_like(p.w_logit))          # drift off 1.0 (some heads ~0.1)
        p.U.add_(torch.randn_like(p.U))
        p.V.add_(2.0 * torch.randn_like(p.V))                     # fresh V=0 -> now a strong bilinear
        p.dist_bias.add_(0.3 * torch.randn_like(p.dist_bias))
    return p.eval().requires_grad_(False)


def _synth(seed=0, scaling=None):
    """Random (q, k) and a causal softmax P consistent with scaling*<q,k>, plus V/mu/keepable."""
    torch.manual_seed(seed)
    if scaling is None:
        scaling = HD ** -0.5
    q = torch.randn(1, HQ, N, HD)
    k = torch.randn(1, HQ, N, HD)
    V = torch.randn(1, HQ, N, HD)
    keepable = torch.tril(torch.ones(N, N, dtype=torch.bool))[None, None].expand(1, HQ, N, N).contiguous()
    logits = scaling * torch.matmul(q, k.transpose(-2, -1))
    P = torch.softmax(logits.masked_fill(~keepable, float("-inf")), dim=-1)
    mu = torch.matmul(P, V)
    return q, k, P, V, mu, keepable, scaling


def _configure(scaling, flat_cells=None, lam=1.0, probe_cells=None, probe=None):
    _PROBE.probe = probe if probe is not None else _fresh_probe()
    _PROBE.scaling = scaling
    _PROBE.flat_cells = flat_cells or {}
    _PROBE.lam = lam                                                # reset calibration state per test
    _PROBE.probe_cells = probe_cells or {}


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


# --------------------------------------------------------------------------- 1. delegation


def test_wrapper_delegates_topmass_bitwise():
    """Under the patch, a 'topmass' cfg produces exactly the ORIGINAL build_selection_mask -- the
    wrapper must pass every non-probe selector straight through to the captured original."""
    q, k, P, V, mu, keepable, sc = _synth()
    _configure(sc)
    cfg = SparseCfg(selector="topmass", s=4)
    orig = sparse_attn.build_selection_mask
    M_orig = orig(P, V, mu, 0, cfg, keepable, query=q, key=k)
    with probe_patch_selection_mask():
        M_wr = sparse_attn.build_selection_mask(P, V, mu, 0, cfg, keepable, query=q, key=k)
    assert M_wr.dtype == torch.bool
    assert torch.equal(M_wr, M_orig)


def test_wrapper_delegates_mass_vnorm_bitwise():
    """A second non-probe selector (mass_vnorm) also delegates unchanged."""
    q, k, P, V, mu, keepable, sc = _synth(seed=3)
    _configure(sc)
    cfg = SparseCfg(selector="mass_vnorm", s=4, outlier_alpha=0.25)
    orig = sparse_attn.build_selection_mask
    M_orig = orig(P, V, mu, 0, cfg, keepable, query=q, key=k)
    with probe_patch_selection_mask():
        M_wr = sparse_attn.build_selection_mask(P, V, mu, 0, cfg, keepable, query=q, key=k)
    assert torch.equal(M_wr, M_orig)


# --------------------------------------------------------------------------- 2. probe mask props


def test_probe_mask_properties():
    """At s=4 the probe mask is boolean, keeps exactly min(s, i+1) keys per valid query row, and is a
    subset of keepable."""
    q, k, P, V, mu, keepable, sc = _synth(seed=1)
    _configure(sc)
    s = 4
    with probe_patch_selection_mask():
        M = sparse_attn.build_selection_mask(P, V, mu, 0, SparseCfg(selector="probe", s=s),
                                             keepable, query=q, key=k)
    assert M.dtype == torch.bool and M.shape == (1, HQ, N, N)
    for h in range(HQ):
        for i in range(N):
            assert int(M[0, h, i].sum()) == min(s, i + 1)                 # exactly min(s, i+1) kept
            assert int((M[0, h, i] & ~keepable[0, h, i]).sum()) == 0      # subset of keepable


# --------------------------------------------------------------------------- 3. probe_targeted


def test_probe_targeted_empty_flat_is_topmass():
    q, k, P, V, mu, keepable, sc = _synth(seed=2)
    _configure(sc, flat_cells={})
    with probe_patch_selection_mask():
        M_pt = sparse_attn.build_selection_mask(P, V, mu, 0, SparseCfg(selector="probe_targeted", s=4),
                                                keepable, query=q, key=k)
    assert torch.equal(M_pt, _topmass_mask(P, 4, keepable))               # no flat cell -> pure top-mass


def test_probe_targeted_all_flat_is_probe_mask():
    q, k, P, V, mu, keepable, sc = _synth(seed=2)
    _configure(sc, flat_cells={0: set(range(HQ))})                        # every head flat on layer 0
    with probe_patch_selection_mask():
        M_pt = sparse_attn.build_selection_mask(P, V, mu, 0, SparseCfg(selector="probe_targeted", s=4),
                                                keepable, query=q, key=k)
        M_pr = sparse_attn.build_selection_mask(P, V, mu, 0, SparseCfg(selector="probe", s=4),
                                                keepable, query=q, key=k)
    assert torch.equal(M_pt, M_pr)


# --------------------------------------------------------------------------- 3b. calibration (lam / cells)


def test_probe_lambda_zero_equals_topmass_even_with_drifted_probe():
    """lambda=0 shrinks the deployed score all the way back to the model's own logit: S_0 = logit, so
    the 'probe' mask reproduces top-mass BITWISE on every head even when the probe has drifted off the
    identity (its probe_score is multiplied by 0). This pins the (1-lam)*logit term / lam threading."""
    q, k, P, V, mu, keepable, sc = _synth(seed=11)
    _configure(sc, lam=0.0, probe=_drifted_probe(seed=3))
    with probe_patch_selection_mask():
        M_pr = sparse_attn.build_selection_mask(P, V, mu, 0, SparseCfg(selector="probe", s=4),
                                                keepable, query=q, key=k)
    assert torch.equal(M_pr, _topmass_mask(P, 4, keepable))       # S_0 == logit == top-mass ranking


def test_probe_cells_replace_flat_map_single_head():
    """probe_targeted at lam=1 with probe_cells={0:{0}} (a subset of flat_cells) replaces ONLY layer-0
    head-0 with the (drifted) probe; every other head keeps the top-mass seed. So the mask differs
    from full top-mass on head 0 alone -- the calibrated cell map refines within flat."""
    q, k, P, V, mu, keepable, sc = _synth(seed=5)
    # flat_cells has two heads on layer 0, but the calibrated probe_cells keeps only head 0
    _configure(sc, flat_cells={0: {0, 1}}, probe_cells={0: {0}}, probe=_drifted_probe(seed=1))
    M_top = _topmass_mask(P, 4, keepable)
    with probe_patch_selection_mask():
        M_pt = sparse_attn.build_selection_mask(P, V, mu, 0, SparseCfg(selector="probe_targeted", s=4),
                                                keepable, query=q, key=k)
    assert not torch.equal(M_pt[:, 0], M_top[:, 0])               # head 0: probe replaced top-mass
    for h in range(1, HQ):
        assert torch.equal(M_pt[:, h], M_top[:, h])               # every other head: still top-mass


# --------------------------------------------------------------------------- 4. full budget == dense


def test_probe_full_budget_equals_unpatched():
    """Patched 'probe' forward at s>=N (fresh probe, the model's true scaling) reproduces the
    UNPATCHED logits: pins scaling threading through the wrapper AND operator faithfulness."""
    m = _tiny_eager()
    ids = _ids().unsqueeze(0)
    scaling = float(m.model.layers[0].self_attn.scaling)
    _configure(scaling, flat_cells={})
    with torch.no_grad():
        ref = m(input_ids=ids, use_cache=False).logits
    with probe_patch_selection_mask(), patch_eager(m):
        sparse_attn._SPARSE.cfg = SparseCfg(selector="probe", s=N)           # budget >= context -> dense
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            full = m(input_ids=ids, use_cache=False).logits
        assert torch.allclose(full, ref, atol=1e-4, rtol=1e-4)
    sparse_attn._SPARSE.cfg = None


def test_probe_targeted_full_budget_equals_unpatched():
    """probe_targeted at s>=N on all-flat cells is likewise dense-faithful (the seed + replacement
    both keep every key at full budget)."""
    m = _tiny_eager()
    ids = _ids().unsqueeze(0)
    scaling = float(m.model.layers[0].self_attn.scaling)
    _configure(scaling, flat_cells={li: set(range(HQ)) for li in range(LAYERS)})
    with torch.no_grad():
        ref = m(input_ids=ids, use_cache=False).logits
    with probe_patch_selection_mask(), patch_eager(m):
        sparse_attn._SPARSE.cfg = SparseCfg(selector="probe_targeted", s=N,
                                         flat_cells={li: set(range(HQ)) for li in range(LAYERS)})
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            full = m(input_ids=ids, use_cache=False).logits
        assert torch.allclose(full, ref, atol=1e-4, rtol=1e-4)
    sparse_attn._SPARSE.cfg = None


# --------------------------------------------------------------------------- 5. fresh probe == topmass


def test_fresh_probe_mask_equals_topmass():
    """A fresh probe ranks by the model's own logit, so at s=4 its 'probe' mask equals the top-mass
    mask exactly (random q/k => softmax-monotone top-k with ties of measure zero)."""
    q, k, P, V, mu, keepable, sc = _synth(seed=7)
    _configure(sc)
    with probe_patch_selection_mask():
        M_pr = sparse_attn.build_selection_mask(P, V, mu, 0, SparseCfg(selector="probe", s=4),
                                                keepable, query=q, key=k)
    assert torch.equal(M_pr, _topmass_mask(P, 4, keepable))


def test_sparse_probe_changes_logits():
    """A small probe budget must actually change the logits (sparsification bites)."""
    m = _tiny_eager()
    ids = _ids().unsqueeze(0)
    _configure(float(m.model.layers[0].self_attn.scaling), flat_cells={})
    with torch.no_grad():
        ref = m(input_ids=ids, use_cache=False).logits
    with probe_patch_selection_mask(), patch_eager(m):
        sparse_attn._SPARSE.cfg = SparseCfg(selector="probe", s=4, min_ctx=16)
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            sparse = m(input_ids=ids, use_cache=False).logits
        assert not torch.allclose(sparse, ref, atol=1e-3)
        cells = sparse_attn._SPARSE.per_cell_es()
        assert len(cells) == LAYERS * HQ and max(cells.values()) > 0.0
    sparse_attn._SPARSE.cfg = None


# --------------------------------------------------------------------------- 6. restoration


def test_patch_restores_global_on_exception():
    orig = sparse_attn.build_selection_mask
    with pytest.raises(RuntimeError):
        with probe_patch_selection_mask():
            assert sparse_attn.build_selection_mask is _probe_build_selection_mask
            assert sparse_attn.build_selection_mask is not orig
            raise RuntimeError("boom")
    assert sparse_attn.build_selection_mask is orig
    assert _PROBE.orig is None
    with probe_patch_selection_mask():                                     # clean path restores too
        pass
    assert sparse_attn.build_selection_mask is orig
