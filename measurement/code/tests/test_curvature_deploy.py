"""CPU tests for the curvature deploy driver (curvature_deploy) -- unit/cell-set construction + operator
faithfulness.

curvature_deploy runs DIFFERENT (layer, head) cell-sets all through the EXISTING ``targeted`` selector of the held-out loss run,
with NO wrapper around ``build_selection_mask`` (unlike probe_deploy). So a bug can only live in the
pred-group -> ``SparseCfg`` mapping; this file pins it four ways:

  1. cell-set parse -- each group's ``[[l,h],...]`` -> ``{l:{h}}`` is exact, per method; dense/topmass ->
     their fixed selector with no cell-set; global -> the balancing selector.
  2. map_targeted == targeted -- a map_targeted unit's mask (and the tiny-model forward) is BITWISE
     the ``targeted`` selector of the held-out loss run with the same ``flat_cells`` (the whole point: zero new selector).
  3. dense == unpatched -- the dense unit reproduces the unpatched logits (operator faithfulness).
  4. unknown method -- an method that is neither dense/topmass/global nor a pred group errors.

torch + transformers are hard deps (mirror tests/test_sparse_attn.py / test_probe_deploy.py). CPU float32.
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import sparse_attn  # noqa: E402
from sparse_attn import SparseCfg, build_selection_mask, patch_eager  # noqa: E402
from curvature_deploy import (  # noqa: E402
    _method_plan, _flat_cells_for, _make_cfg, _parse_cells, _selector_for,
)

try:
    from transformers import AutoModelForCausalLM, Qwen2Config
except ImportError:  # pragma: no cover
    pytest.skip("transformers lacks Qwen2", allow_module_level=True)

N = 96
HQ, HKV, HD, LAYERS = 4, 2, 16, 3

# a synthetic pred JSON's groups: cells within the tiny model's (3 layers x 4 heads) range.
GROUPS = {
    "map_targeted": {"cells": [[0, 1], [2, 3]], "n_cells": 2, "pred_dce8": -0.05, "pred_dce16": -0.03},
    "grad_matched": {"cells": [[0, 0], [1, 2], [2, 1]], "n_cells": 3, "pred_dce8": -0.08,
                     "pred_dce16": -0.05},
    "random_matched": {"cells": [[1, 0]], "n_cells": 1, "pred_dce8": -0.01},
    "global": {"cells": [], "n_cells": 0, "pred_dce8": -0.10},
}


# --------------------------------------------------------------------------- fixtures / helpers


def _synth(seed=0):
    """Random (q, k) and a causal softmax P consistent with head_dim**-0.5 * <q,k>, plus V/mu."""
    torch.manual_seed(seed)
    scaling = HD ** -0.5
    q = torch.randn(1, HQ, N, HD)
    k = torch.randn(1, HQ, N, HD)
    V = torch.randn(1, HQ, N, HD)
    keepable = torch.tril(torch.ones(N, N, dtype=torch.bool))[None, None].expand(
        1, HQ, N, N).contiguous()
    logits = scaling * torch.matmul(q, k.transpose(-2, -1))
    P = torch.softmax(logits.masked_fill(~keepable, float("-inf")), dim=-1)
    mu = torch.matmul(P, V)
    return P, V, mu, keepable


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


def _targeted_ref(s, cells):
    """A hand-built targeted SparseCfg of the held-out loss run, with the SAME deploy knobs curvature_deploy._make_cfg uses."""
    return SparseCfg(selector="targeted", s=s, min_ctx=256, outlier_alpha=0.25, max_swaps=6,
                     pool_c=8, pool_t=8, row_chunk=1024, flat_cells=cells)


# --------------------------------------------------------------------------- 1. cell-set construction


def test_cellset_parse_per_method():
    """Each method's SparseCfg carries the right selector + the exact parsed cell-set."""
    assert _parse_cells([[0, 1], [2, 3]]) == {0: {1}, 2: {3}}
    assert _parse_cells([]) == {}

    cfg = _make_cfg("map_targeted", 8, 16, GROUPS)
    assert cfg.selector == "targeted" and cfg.s == 8
    assert cfg.flat_cells == {0: {1}, 2: {3}}

    cfg2 = _make_cfg("grad_matched", 16, 16, GROUPS)
    assert cfg2.selector == "targeted" and cfg2.s == 16
    assert cfg2.flat_cells == {0: {0}, 1: {2}, 2: {1}}

    # dense/topmass carry no cell-set; global -> the balancing selector (ignores flat_cells)
    dense = _make_cfg("dense", 0, 16, GROUPS)
    assert dense.selector == "dense" and dense.flat_cells == {} and dense.s == 16  # s=0 -> max_budget
    assert _make_cfg("topmass", 8, 16, GROUPS).selector == "topmass"
    gcfg = _make_cfg("global", 8, 16, GROUPS)
    assert gcfg.selector == "balancing" and gcfg.flat_cells == {}
    assert _selector_for("random_matched") == "targeted"
    assert _flat_cells_for("global", GROUPS) == {}


def test_method_plan_units_and_global_budget():
    """dense at s=0, topmass + group methods at every budget, global at s=8 only."""
    units = _method_plan(["dense", "topmass", "map_targeted", "global"], (8, 16), GROUPS)
    assert ("dense", 0) in units
    assert ("topmass", 8) in units and ("topmass", 16) in units
    assert ("map_targeted", 8) in units and ("map_targeted", 16) in units
    assert ("global", 8) in units and ("global", 16) not in units       # global s=8 only


# --------------------------------------------------------------------------- 2. map_targeted == targeted


def test_map_targeted_mask_equals_targeted_selector():
    """A map_targeted unit's keep-mask is BITWISE the targeted selector of the held-out loss run with the same flat_cells
    (the curvature deploy adds zero selector code; the cfg is literally a targeted cfg)."""
    P, V, mu, keepable = _synth(seed=2)
    cfg_curv = _make_cfg("map_targeted", 8, 8, GROUPS)
    assert cfg_curv.flat_cells == {0: {1}, 2: {3}}
    for layer_idx in range(LAYERS):
        M_curv = build_selection_mask(P, V, mu, layer_idx, cfg_curv, keepable)
        M_ref = build_selection_mask(P, V, mu, layer_idx, _targeted_ref(8, {0: {1}, 2: {3}}), keepable)
        assert torch.equal(M_curv, M_ref)


def test_map_targeted_forward_equals_targeted_selector():
    """On the tiny model, the map_targeted unit's patched forward is bitwise the targeted selector's
    (the real sparse_attn path, both cfgs identical => identical logits) and BITES vs dense."""
    m = _tiny_eager()
    ids = _ids().unsqueeze(0)
    with torch.no_grad():
        ref_dense = m(input_ids=ids, use_cache=False).logits
    with patch_eager(m):
        sparse_attn._SPARSE.cfg = _make_cfg("map_targeted", 4, 4, GROUPS)
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            a = m(input_ids=ids, use_cache=False).logits
        sparse_attn._SPARSE.cfg = _targeted_ref(4, {0: {1}, 2: {3}})
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            b = m(input_ids=ids, use_cache=False).logits
        assert torch.equal(a, b)                                        # same cfg -> same logits
        assert not torch.allclose(a, ref_dense, atol=1e-3)             # sparsification bites
    sparse_attn._SPARSE.cfg = None


# --------------------------------------------------------------------------- 3. dense == unpatched


def test_dense_unit_equals_unpatched():
    m = _tiny_eager()
    ids = _ids().unsqueeze(0)
    with torch.no_grad():
        ref = m(input_ids=ids, use_cache=False).logits
    with patch_eager(m):
        sparse_attn._SPARSE.cfg = _make_cfg("dense", 0, 8, GROUPS)
        sparse_attn._SPARSE.reset()
        with torch.no_grad():
            dense = m(input_ids=ids, use_cache=False).logits
        assert torch.allclose(dense, ref, atol=1e-5, rtol=1e-4)
    sparse_attn._SPARSE.cfg = None


# --------------------------------------------------------------------------- 4. unknown method errors


def test_unknown_method_errors():
    with pytest.raises(ValueError):
        _method_plan(["bogus_method"], (8,), GROUPS)
    # a group present in the pred JSON is fine; a typo is not
    _method_plan(["grad_matched"], (8,), GROUPS)
    with pytest.raises(ValueError):
        _method_plan(["grad_thresh"], (8,), GROUPS)      # not in this synthetic GROUPS


# --------------------------------------------------------------------------- 5. seq-len plumbing


def test_seq_len_cli_plumbed(monkeypatch):
    """--seq-len reaches run() (default 2048 = the document length of the held-out loss run when omitted). The held-out 3B families
    run capture AND deploy at N=1024 self-consistently; the eval chunks [0:56] stay disjoint from
    the capture slice [64:88] at any L."""
    import curvature_deploy as td
    calls = {}

    def fake_run(model, pred, out, budgets, methods, smoke=False, seq_len=None):
        calls.update(model=model, budgets=budgets, methods=methods, smoke=smoke, seq_len=seq_len)
        return 0

    monkeypatch.setattr(td, "run", fake_run)
    td.main(["--model", "M", "--pred", "p.json", "--out", "o", "--seq-len", "1024"])
    assert calls["seq_len"] == 1024
    td.main(["--model", "M", "--pred", "p.json", "--out", "o"])
    assert calls["seq_len"] == 2048                                 # matches the held-out loss run


def test_report_carries_seq_len():
    """report.seq_len records the run's actual context length (the analyze/scatter provenance)."""
    from curvature_deploy import _aggregate_and_report
    results = {("topmass", 8, 0): {"nll": 50.0, "ntok": 100, "cells": {(0, 1): [1.0, 2.0]}}}
    rep = _aggregate_and_report("Qwen/Qwen3-1.7B", results, {"topmass": set()}, {"topmass": 0},
                                12, 1, (8,), ["topmass"], "pred.json", 0.2, seq_len=1024)
    assert rep["report"]["seq_len"] == 1024
    assert rep["ppl"]["topmass"]["8"]["ce"] == 0.5                  # aggregation untouched
