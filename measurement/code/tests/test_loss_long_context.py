"""CPU tests for the long-context loss run's row-chunked forward (loss_long_context.longctx_eager_attention_forward).

The 16k deploy driver runs the held-out loss run's selection operator one query-row CHUNK at a time so the full
(B, Hq, N, N) attention never materialises. The claim is that this is MATHEMATICALLY EXACT -- the
chunked forward equals the un-chunked ``sparse_attn.sparse_eager_attention_forward`` under the same
SparseCfg. A subtle error in the chunk boundaries, the balancing position trap (row-index vs absolute
position), the es accumulation, or the self-map dropped-mass sampling would give plausible but wrong
16k perplexities. This file is the trust anchor (mirrors tests/test_sparse_attn.py / test_curvature_deploy.py), on a
tiny random Qwen2 (CPU float32, no downloads), with a small N and row_chunk=3 so ragged chunks and the
"rows < s keep all valid" edge are exercised:

  1. chunked DENSE == unpatched logits AND == heads_eager's dense path.
  2. chunked forward == sparse_eager_attention_forward under the SAME cfg, for topmass / mass_vnorm /
     balancing / targeted -- THE equivalence gate.
  3. balancing chunk-size invariance: row_chunk in {2, N} give identical logits.
  4. es accumulators match _SPARSE's per-cell es (rel 1e-4).
  5. self-map build_map dropped mass == a direct computation from the captured softmax P.
  6. ragged final chunk + rows<s keep-all handled (direct _topmass_mask_chunk / _balancing_chunk_).

torch + transformers are hard deps (mirror tests/test_sparse_attn.py). CPU float32.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import sparse_attn  # noqa: E402
from sparse_attn import SparseCfg, _repeat_kv, patch_eager  # noqa: E402
from loss_long_context import (  # noqa: E402
    _LONGCTX, _balancing_chunk_, _keepable_chunk, _topmass_mask_chunk, longctx_eager_attention_forward,
)

try:
    from transformers import AutoModelForCausalLM, Qwen2Config
except ImportError:  # pragma: no cover
    pytest.skip("transformers lacks Qwen2", allow_module_level=True)

N = 11                       # small + indivisible by row_chunk=3 -> ragged final chunk (3,3,3,2)
HQ, HKV, HD, LAYERS = 4, 2, 16, 3
MINCTX = 4
RC = 3                       # query-row chunk small enough to straddle every position boundary


# --------------------------------------------------------------------------- fixtures / helpers


def _tiny_eager():
    cfg = Qwen2Config(
        vocab_size=512, hidden_size=HQ * HD, intermediate_size=128,
        num_hidden_layers=LAYERS, num_attention_heads=HQ, num_key_value_heads=HKV,
        max_position_embeddings=64, rope_theta=10_000.0, attention_dropout=0.0,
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


def _sparse_cfg(selector, s, flat_cells=None):
    """The held-out loss run's SparseCfg, with the deploy knobs the long-context loss run mirrors (defaults except row_chunk, which is a
    memory-only knob that cannot change the result)."""
    return SparseCfg(selector=selector, s=s, min_ctx=MINCTX, outlier_alpha=0.25, max_swaps=6,
                     pool_c=8, pool_t=8, row_chunk=1024, flat_cells=flat_cells or {})


def _run_reference(m, ids, cfg):
    """Run the un-chunked ``sparse_eager_attention_forward`` and return (logits, per_cell_es)."""
    with patch_eager(m, sparse_attn.sparse_eager_attention_forward):
        sparse_attn._SPARSE.cfg = cfg
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            logits = m(input_ids=ids.unsqueeze(0), use_cache=False).logits
        es = sparse_attn._SPARSE.per_cell_es()
    sparse_attn._SPARSE.cfg = None
    return logits, es


def _run_chunked(m, ids, *, row_chunk=RC, **cfg):
    """Run the row-chunked ``longctx_eager_attention_forward`` and return (logits, per_cell_es)."""
    _LONGCTX.configure(row_chunk=row_chunk, **cfg)
    _LONGCTX.reset()
    with patch_eager(m, longctx_eager_attention_forward):
        with torch.no_grad():
            logits = m(input_ids=ids.unsqueeze(0), use_cache=False).logits
    return logits, _LONGCTX.per_cell_es()


def _longctx_kw(cfg: SparseCfg):
    """Mirror a SparseCfg into the _LONGCTX.configure kwargs (row_chunk supplied by the caller)."""
    return dict(selector=cfg.selector, s=cfg.s, min_ctx=cfg.min_ctx, outlier_alpha=cfg.outlier_alpha,
                max_swaps=cfg.max_swaps, pool_c=cfg.pool_c, pool_t=cfg.pool_t,
                flat_cells=cfg.flat_cells, build_map=False)


# --------------------------------------------------------------------------- 1. dense == unpatched


def test_chunked_dense_equals_unpatched_and_reference():
    """The row-chunked dense method reproduces the unpatched logits (the operator == dense anchor) and
    the un-chunked heads_eager dense path, catching chunk-boundary / GQA / mask errors."""
    m = _tiny_eager()
    ids = _ids()
    with torch.no_grad():
        ref = m(input_ids=ids.unsqueeze(0), use_cache=False).logits
    ref_sparse, _ = _run_reference(m, ids, _sparse_cfg("dense", 8))
    chunked, _ = _run_chunked(m, ids, **_longctx_kw(_sparse_cfg("dense", 8)))
    assert torch.allclose(chunked, ref, atol=1e-5, rtol=1e-4)
    assert torch.allclose(chunked, ref_sparse, atol=1e-5, rtol=1e-4)


# --------------------------------------------------------------------------- 2. equivalence gate


@pytest.mark.parametrize("selector,s,flat", [
    ("topmass", 4, None),
    ("mass_vnorm", 4, None),
    ("balancing", 4, None),
    ("targeted", 4, {0: {1, 2}, 1: {0}, 2: {3}}),        # a strict flat-cell subset
])
def test_chunked_equals_reference_forward(selector, s, flat):
    """THE gate: the row-chunked forward output == sparse_eager_attention_forward output under the SAME
    SparseCfg (a proper subset of heads for 'targeted'). Bit-for-bit up to f32 matmul reassociation."""
    m = _tiny_eager()
    ids = _ids()
    cfg = _sparse_cfg(selector, s, flat)
    ref, _ = _run_reference(m, ids, cfg)
    chunked, _ = _run_chunked(m, ids, **_longctx_kw(cfg))
    assert not torch.allclose(chunked, ref * 0)                       # sanity: not all-zero
    assert torch.allclose(chunked, ref, atol=1e-5, rtol=1e-4), \
        f"{selector}: max abs diff {float((chunked - ref).abs().max()):.2e}"


def test_targeted_bites_and_differs_from_topmass():
    """The 'targeted' method actually invokes the balancing swap on its flat cells (its logits differ
    from pure top-mass), so the equivalence gate above is testing a non-trivial path."""
    m = _tiny_eager()
    ids = _ids()
    flat = {0: {1, 2}, 1: {0}, 2: {3}}
    tm, _ = _run_chunked(m, ids, **_longctx_kw(_sparse_cfg("topmass", 4)))
    tg, _ = _run_chunked(m, ids, **_longctx_kw(_sparse_cfg("targeted", 4, flat)))
    assert not torch.allclose(tm, tg, atol=1e-4)                      # balancing on flat cells bites


# --------------------------------------------------------------------------- 3. chunk-size invariance


@pytest.mark.parametrize("selector,flat", [
    ("balancing", None),
    ("targeted", {0: {1, 2}, 1: {0}, 2: {3}}),
])
def test_balancing_chunk_size_invariance(selector, flat):
    """The balancing/targeted forward is invariant to row_chunk in {2, N}: each row's swap is
    independent of the chunk boundaries, so the concatenated per-row outputs (hence the logits) agree
    up to f32 GEMM reassociation (~1e-7 here) -- a position-trap bug would balance the wrong rows and
    shift outputs by O(0.1). The KEEP-MASK invariance is pinned BIT-for-bit in
    test_balancing_chunk_offset_matches_single_call below (torch.equal on the mask itself); the logits
    inherit only the matmul noise the operator itself has."""
    m = _tiny_eager()
    ids = _ids()
    kw = _longctx_kw(_sparse_cfg(selector, 4, flat))
    small, _ = _run_chunked(m, ids, row_chunk=2, **kw)
    whole, _ = _run_chunked(m, ids, row_chunk=N, **kw)
    diff = float((small - whole).abs().max())
    assert torch.allclose(small, whole, atol=1e-5, rtol=1e-4), \
        f"{selector}: row_chunk 2 vs N max abs diff {diff:.2e} (expect ~1e-7 GEMM noise, not O(0.1))"
    assert diff < 1e-4                                                # far below a wrong-rows bug


# --------------------------------------------------------------------------- 4. es accumulators match


@pytest.mark.parametrize("selector,flat", [
    ("topmass", None),
    ("balancing", None),
    ("targeted", {0: {1, 2}, 2: {3}}),
])
def test_es_accumulators_match_reference(selector, flat):
    """The chunked per-cell es (||mu - m_A|| over scored rows) matches the un-chunked _SPARSE's, up to
    the f32 summation-order difference (rel 1e-4)."""
    m = _tiny_eager()
    ids = _ids()
    cfg = _sparse_cfg(selector, 4, flat)
    _, es_ref = _run_reference(m, ids, cfg)
    _, es_chk = _run_chunked(m, ids, **_longctx_kw(cfg))
    assert set(es_ref) == set(es_chk) and len(es_ref) == LAYERS * HQ
    for cell in es_ref:
        a, b = es_ref[cell], es_chk[cell]
        assert abs(a - b) <= 1e-4 * max(1.0, abs(a)), f"cell {cell}: {a} vs {b}"


# --------------------------------------------------------------------------- 5. self-map dropped mass


def _capture_softmax_P(m, ids):
    """Capture the full softmax P per layer via a minimal eager forward (the independent ground truth
    for the dropped-mass check -- shares only the softmax with the driver, nothing else)."""
    capP = {}

    @torch.no_grad()
    def _cap(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        ks = _repeat_kv(key, module.num_key_value_groups)
        vs = _repeat_kv(value, module.num_key_value_groups)
        aw = torch.matmul(query, ks.transpose(2, 3)) * scaling
        if attention_mask is not None:
            aw = aw + attention_mask[..., : ks.shape[-2]]
        P = torch.softmax(aw, dim=-1, dtype=torch.float32)
        capP[int(module.layer_idx)] = P.clone()
        out = torch.matmul(P.to(query.dtype), vs).transpose(1, 2).contiguous()
        return out, None

    with patch_eager(m, _cap):
        with torch.no_grad():
            m(input_ids=ids.unsqueeze(0), use_cache=False)
    return capP


def test_self_map_dropped_mass_matches_direct_P():
    """The chunked build_map dropped mass (per layer/head/sampled-row) equals a direct computation
    from the captured softmax P: same sampled rows, same top-flat_budget mass complement."""
    m = _tiny_eager()
    ids = _ids()
    flat_budget, stride = 2, 1
    # -- chunked build_map pass --
    _LONGCTX.configure(selector="dense", build_map=True, min_ctx=MINCTX, flat_budget=flat_budget,
                   flat_thresh=0.25, map_stride=stride, row_chunk=RC, flat_cells={})
    _LONGCTX.reset()
    with patch_eager(m, longctx_eager_attention_forward):
        with torch.no_grad():
            m(input_ids=ids.unsqueeze(0), use_cache=False)
    dm_chunked = {li: torch.cat(chunks, dim=1) for li, chunks in _LONGCTX.dm.items()}   # (Hq, R)
    _LONGCTX.build_map = False

    # -- direct computation from the captured P --
    capP = _capture_softmax_P(m, ids)
    lo = min(MINCTX, N - 1)
    rows = torch.arange(lo, N, stride)
    assert set(dm_chunked) == set(capP) == set(range(LAYERS))
    for li, P in capP.items():
        Pr = P[0, :, rows, :]                                          # (Hq, R, N)
        kept = Pr.topk(flat_budget, dim=-1).values.sum(-1)            # (Hq, R)
        dm_direct = (1.0 - kept).clamp_min(0.0)
        # both index the same sampled rows in the same order -> exact match
        assert torch.allclose(dm_chunked[li], dm_direct, atol=1e-6), \
            f"layer {li}: max abs diff {float((dm_chunked[li] - dm_direct).abs().max()):.2e}"
    # the derived flat-cell map is also equal
    med_direct = {}
    for li, P in capP.items():
        Pr = P[0, :, rows, :]
        dm = (1.0 - Pr.topk(flat_budget, dim=-1).values.sum(-1)).clamp_min(0.0)
        for h in range(HQ):
            med_direct.setdefault(li, {})[h] = float(dm[h].median())
    flat_direct = {li: {h for h, v in hs.items() if v > 0.25} for li, hs in med_direct.items()}
    flat_direct = {li: hs for li, hs in flat_direct.items() if hs}
    assert _LONGCTX.self_derived_flat_cells(0.25) == flat_direct


# --------------------------------------------------------------------------- 6. ragged + rows<s keep-all


def _synth_chunk(lo, hi, n, seed=0):
    """A causal (1,1,C,N) softmax P slice for rows [lo:hi] + its keepable, plus per-key value norms."""
    torch.manual_seed(seed)
    q = torch.randn(1, 1, n, HD)
    k = torch.randn(1, 1, n, HD)
    keepable_full = torch.tril(torch.ones(n, n, dtype=torch.bool))[None, None]
    logits = (HD ** -0.5) * torch.matmul(q, k.transpose(-2, -1))
    P = torch.softmax(logits.masked_fill(~keepable_full, float("-inf")), dim=-1)
    P_c = P[:, :, lo:hi, :]
    keep_c = keepable_full[:, :, lo:hi, :]
    return P_c, keep_c


def test_topmass_chunk_rows_below_s_keep_all_valid():
    """_topmass_mask_chunk: a chunk row at absolute position i keeps min(s, i+1) keys -- rows with
    i < s keep ALL valid keys, rows with i >= s keep exactly s, and never a future key. Exercised on
    a ragged chunk that straddles the i == s boundary."""
    n, s = N, 5
    for lo in range(0, n, RC):                                        # every chunk, incl. the ragged tail
        hi = min(lo + RC, n)
        P_c, keep_c = _synth_chunk(lo, hi, n, seed=lo)
        M = _topmass_mask_chunk(P_c, s, keep_c)
        assert M.dtype == torch.bool and M.shape == (1, 1, hi - lo, n)
        for local in range(hi - lo):
            i = lo + local
            assert int(M[0, 0, local].sum()) == min(s, i + 1)         # exactly min(s, i+1) kept
            assert int((M[0, 0, local] & ~keep_c[0, 0, local]).sum()) == 0   # no future key


def test_balancing_chunk_offset_matches_single_call():
    """_balancing_chunk_ with a nonzero chunk offset scatters into the LOCAL rows but guards on the
    ABSOLUTE position: balancing a 2-row chunk at offset lo gives the same rows as balancing the whole
    sequence and slicing those rows out. Pins the position-trap fix directly."""
    n, s = N, 3
    torch.manual_seed(2)
    Vf = torch.randn(1, HQ, n, HD)
    vn_all = Vf.norm(dim=-1)
    P_full, keep_full = _synth_chunk(0, n, n, seed=3)                 # (1,1,N,N) for head 0 shape
    # broadcast the single-head synth P/keepable to HQ heads with independent value tensors
    P_full = P_full.expand(1, HQ, n, n).contiguous()
    keep_full = keep_full.expand(1, HQ, n, n).contiguous()
    mu_full = torch.matmul(P_full, Vf)
    heads = list(range(HQ))
    st = _LONGCTX
    st.configure(selector="balancing", s=s, pool_c=8, pool_t=8, max_swaps=6, row_chunk=1024)

    # whole-sequence balancing (single chunk, offset 0)
    M_whole = _topmass_mask_chunk(P_full, s, keep_full)
    _balancing_chunk_(M_whole, P_full, Vf, mu_full, keep_full, st, heads, 0, vn_all)

    # the same rows via a 2-row chunk at offset lo (local rows 0..1 map to positions lo..lo+1)
    for lo in (s, s + 1, n - 2):                                       # chunks past the i>=s boundary
        hi = min(lo + 2, n)
        P_c = P_full[:, :, lo:hi, :].contiguous()
        keep_c = keep_full[:, :, lo:hi, :].contiguous()
        mu_c = mu_full[:, :, lo:hi, :].contiguous()
        M_c = _topmass_mask_chunk(P_c, s, keep_c)
        _balancing_chunk_(M_c, P_c, Vf, mu_c, keep_c, st, heads, lo, vn_all)
        assert torch.equal(M_c, M_whole[:, :, lo:hi, :]), f"offset {lo}: chunk-local swap mismatch"
