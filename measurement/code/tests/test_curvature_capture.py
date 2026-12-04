"""CPU tests for curvature_capture (the scored-rows curvature estimator): the single-pass capture, the batched deploy
teacher, the exact totals, the mixed-field group predictions, and the memory tiers.

Anchors:
  1. FIRST-ORDER g CORRECTNESS: ``capture_g_and_hvp``'s diagnostic g_rows equal the o_proj
     ``register_full_backward_hook`` reference per (layer,head,row).
  2. RECORDER FAITHFULNESS: ``install_recorders`` + ``recompute_P`` reproduce the model's own
     ``output_attentions`` P (< 1e-5) -- the load-bearing measurement from the model to the teacher.
  3. BATCHED-VS-REFERENCE: ``build_deviation_fields``'s per-row m_mass/m_bal equal
     ``metrics.conditional_mean`` over the mask-row subsets (incl. rows i < s -> delta ~= 0), and
     M_bal rows are BITWISE the held-out-loss ``targeted`` selector's mask (the deploy run; pattern of
     tests/test_curvature_deploy.py) -- the teacher IS ``_apply_balancing_``.
  4. EXACT TOTALS: per-cell dce equals the direct Sigma_ALL-rows <g, Delta o> with NO scaling factor
     (v2's n_scored/R extrapolation is deleted); assemble passes it through at docs=1.
  5. FD QUADRATIC ATTRIBUTION: [CE(+eps d)-2CE(0)+CE(-eps d)]/eps^2 ~= Sigma_cells q_cell (5%;
     f64-CE FD reference -- the implementation's f32 log_softmax quantises CE VALUES, not derivatives).
  6. PER-CELL SUM IDENTITY: Sigma_cells <(H d)_c, d_c> == the full <H d, d> == gq totals, exactly.
  7. CKPT x DOUBLE-BACKWARD: ckpt(use_reentrant=False) g/d1/q/gq identical to the plain path.
  8. MIXED-FIELD GROUPS (control): pred(global) from the group path == Sigma_cells per-cell dce_pred2
     attributions (identity); pred(S) for a proper subset differs from the additive sum (cross-cell H
     off-diagonals) AND matches the finite-difference [T(delta_mix) - T(delta_mass)] within 5%.
  9. SHARED SAMPLER: capture-time random_s0/s1 cells (curvature_capture._resolve_group_cells) == the deployed
     random_matched cells (curvature_predict) -- one helper, identical draws.
 10. BF16-AMP TIER: per-cell q rank-faithful vs fp32 (Spearman >= 0.95, sign-consistent above median);
     ckpt+amp == plain+amp (the big-model production combination).
 11. V1/V2-CHECKPOINT REFUSAL + v3 round-trip (group accumulators included).
 12. UNITS/ASSEMBLY: v3 semantics -- per-doc means with NO n_scored factor; dce_pred2 identity;
     group_pred = (lin + quad) components against the mass_all baseline.

Tiny random-weight Qwen2 (GQA Hq=4, Hkv=2, hd=8, L=2, eager; float64 for FD/identity) from config --
real architecture code, no downloads, CPU (mirrors tests/test_audit_selectors.py)."""

import copy
import json
import pickle
import statistics

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from capture import capture_heads                                      # noqa: E402
from metrics import conditional_mean, mean_mu                      # noqa: E402
from sparse_attn import SparseCfg, build_selection_mask, _repeat_kv    # noqa: E402
import curvature_capture                                                       # noqa: E402
from curvature_capture import (CKPT_VERSION, _blank_state, _load_ckpt, _resolve_group_cells,   # noqa: E402
                       assemble_cells, assemble_group_pred, build_deviation_fields,
                       capture_g_and_hvp, install_recorders,
                       mean_ce, recompute_P)
from curvature_predict import build_prediction, random_cells                # noqa: E402

HQ, HKV, HD, L = 4, 2, 8, 2
HID = HQ * HD                                                          # 32
REP = HQ // HKV
N, MIN_CTX = 16, 4
ROWS = [6, 10, 13]                                                     # diagnostic g rows
R = len(ROWS)


def _model(dtype=torch.float64):
    from transformers import AutoModelForCausalLM, Qwen2Config
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=HID, intermediate_size=48, num_hidden_layers=L,
                      num_attention_heads=HQ, num_key_value_heads=HKV, max_position_embeddings=64,
                      attention_dropout=0.0, tie_word_embeddings=False, use_sliding_window=False)
    m = AutoModelForCausalLM.from_config(copy.deepcopy(cfg), attn_implementation="eager").eval()
    m = m.to(dtype)
    m.requires_grad_(False)
    return m


def _ids():
    torch.manual_seed(1)
    return torch.randint(0, 64, (N,))


def _dev_stash(nb=1, scale=0.05, seed=3):
    """Synthetic FULL-ROW stash {layer: (N,Hq,nb,2,hd) f32} (any field must satisfy the FD/identity
    properties -- no teacher needed for the graph tests)."""
    torch.manual_seed(seed)
    return {li: scale * torch.randn(N, HQ, nb, 2, HD, dtype=torch.float32) for li in range(L)}


def _mean_ce64(logits, ids, min_ctx):
    """FD-reference CE: identical scored-position semantics to curvature_capture.mean_ce but with an f64
    log_softmax (the implementation's f32 log_softmax quantises the CE VALUES to ~6e-8 rel; a second
    difference divides that by eps^2, while the analytic derivatives are exact to ~1e-7 rel)."""
    Nl = logits.shape[0]
    tg = ids[1:]
    lo = min(min_ctx, Nl - 1)
    ns = (Nl - 1) - lo
    lp = torch.log_softmax(logits[lo:Nl - 1].double(), dim=-1)
    return float((-lp[torch.arange(ns), tg[lo:Nl - 1]]).sum() / max(ns, 1))


def _ce_at(m, ids, delta_full, eps):
    """CE (f64 reference) with eps*delta injected at every o_proj input, ALL rows."""
    def _mk(li):
        def pre(mod, args):
            x = args[0].clone()
            x[0] += eps * delta_full[li]
            return (x,)
        return pre
    hh = [m.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li)) for li in range(L)]
    try:
        with torch.no_grad():
            out = m(input_ids=ids.unsqueeze(0), use_cache=False)
            return _mean_ce64(out.logits[0], ids, MIN_CTX)
    finally:
        for h in hh:
            h.remove()


# --------------------------------------------------------------------------- 1. g vs backward hook


def test_g_rows_match_backward_hook_reference():
    m, ids = _model(), _ids()
    dev = _dev_stash()
    g_rows, _, _, _, _ = capture_g_and_hvp(m, ids, ROWS, dev, MIN_CTX, L=L, Hq=HQ, hd=HD,
                                           device="cpu", use_ckpt=False)
    ref = {}
    rows_t = torch.tensor(ROWS)

    def _mk(li):
        def hook(mod, gi, go):
            ref[li] = gi[0][0].clone()
        return hook

    hooks = [m.model.layers[li].self_attn.o_proj.register_full_backward_hook(_mk(li)) for li in range(L)]
    try:
        emb = m.get_input_embeddings()(ids.unsqueeze(0)).detach().clone().requires_grad_(True)
        out = m(inputs_embeds=emb, use_cache=False, output_attentions=False)
        ce = mean_ce(out.logits[0], ids, MIN_CTX)
        torch.autograd.grad(ce, emb)
    finally:
        for h in hooks:
            h.remove()

    assert g_rows[0].abs().max() > 0
    for li in range(L):
        r = ref[li][rows_t].view(R, HQ, HD).float()
        assert g_rows[li].shape == (R, HQ, HD)
        assert torch.allclose(g_rows[li], r, atol=1e-6), li


# --------------------------------------------------------------------------- 2. recorder faithfulness


def test_recorder_recompute_matches_output_attentions():
    """install_recorders + recompute_P reproduce the model's own attention rows (< 1e-5)."""
    m, ids = _model(torch.float32), _ids()
    rec, restore = install_recorders(m, range(L))
    try:
        with torch.no_grad():
            m(input_ids=ids.unsqueeze(0), use_cache=False)
    finally:
        restore()
    dense = {(li, h): P for li, h, P, V, K in capture_heads(
        m, ids, tuple(range(L)), Hq=HQ, Hkv=HKV, hd=HD, device="cpu", want_keys=False)}
    worst = 0.0
    for li in range(L):
        P, _ = recompute_P(rec["q"][li].float(), rec["k"][li].float(), rec["keep"][li],
                           rec["scaling"][li], REP)
        for h in range(HQ):
            worst = max(worst, float((P[0, h] - dense[(li, h)]).abs().max()))
    assert worst < 1e-5, worst
    assert rec["v"][0].shape == (HKV, N, HD)                    # kv geometry recorded


# --------------------------------------------------------------------------- 3. batched vs reference


def test_deviation_fields_match_reference():
    """Per-row m_mass/m_bal from the batched path (f64 means) == conditional_mean over the mask
    subsets AT f64; rows i < s have delta = 0; M_bal is BITWISE the held-out-loss targeted selector; es_gain
    matches the stash. Uses field_rows='all' so rows below min_ctx carry values to check."""
    torch.manual_seed(5)
    Nn, s = 24, 3
    q = torch.randn(HQ, Nn, HD, dtype=torch.float32)
    k = torch.randn(HKV, Nn, HD, dtype=torch.float32)
    v = torch.randn(HKV, Nn, HD, dtype=torch.float32)
    keep = torch.tril(torch.ones(Nn, Nn, dtype=torch.bool))
    scaling = HD ** -0.5
    stash, es_gain, masks = build_deviation_fields(
        q, k, v, keep, scaling, REP, [s], min_ctx=MIN_CTX, pool_c=8, pool_t=8, max_swaps=6,
        field_rows="all", return_masks=True)
    assert stash.shape == (Nn, HQ, 1, 2, HD)
    P, keepable = recompute_P(q, k, keep, scaling, REP)
    M_mass, M_bal = masks[0]                                    # (Hq,N,N) bool each

    for h in (0, 3):
        v_h = v[h // REP].double()                              # (N,hd) kv geometry
        for i in (1, 8, 17):                                    # incl. i < s -> delta = 0
            p = P[0, h, i].double()                             # f32 values, f64 math == the builder
            mu = mean_mu(p, v_h)
            for method, M in ((0, M_mass), (1, M_bal)):
                A = M[h, i].nonzero(as_tuple=False).flatten()
                ref = (conditional_mean(p, v_h, A) - mu).float()
                got = stash[i, h, 0, method, :]
                assert torch.allclose(got, ref, atol=1e-6), (h, i, method)   # f64 teacher: tight
            if i < s:
                assert stash[i, h, 0, 0, :].abs().max() < 1e-6  # all valid keys kept
                assert stash[i, h, 0, 1, :].abs().max() < 1e-6

    # M_bal == the deploy targeted-method mask (balancing on the flagged head, top-mass elsewhere)
    V_exp = _repeat_kv(v[None].float(), REP)
    mu_all = torch.matmul(P, V_exp)
    for h in (1, 2):
        cfgt = SparseCfg(selector="targeted", s=s, min_ctx=MIN_CTX, pool_c=8, pool_t=8, max_swaps=6,
                         row_chunk=1024, flat_cells={0: {h}})
        M_t = build_selection_mask(P, V_exp, mu_all, 0, cfgt, keepable)
        assert torch.equal(M_t[0, h], M_bal[h])                 # flagged head: the balancing rows
        other = (h + 1) % HQ
        assert torch.equal(M_t[0, other], M_mass[other])        # unflagged head: top-mass rows

    # es_gain == scored-row mean of (||delta_mass|| - ||delta_bal||); balancing never increases es
    dm = stash[:, :, 0, 0, :].double().norm(dim=-1)             # (N,Hq)
    db = stash[:, :, 0, 1, :].double().norm(dim=-1)
    ref_gain = (dm[MIN_CTX:] - db[MIN_CTX:]).mean(0)            # (Hq,)
    assert torch.allclose(es_gain[:, 0], ref_gain, atol=1e-6)
    assert float(es_gain.min()) > -1e-6


def test_field_rows_scoping():
    """v2.2: under the default field_rows='scored' the stash rows i < min_ctx are EXACTLY zero (the
    estimator's stated scoping) and rows >= min_ctx equal the 'all' variant; es_gain unchanged."""
    torch.manual_seed(6)
    Nn, s = 24, 3
    q = torch.randn(HQ, Nn, HD, dtype=torch.float32)
    k = torch.randn(HKV, Nn, HD, dtype=torch.float32)
    v = torch.randn(HKV, Nn, HD, dtype=torch.float32)
    keep = torch.tril(torch.ones(Nn, Nn, dtype=torch.bool))
    kw = dict(min_ctx=MIN_CTX, pool_c=8, pool_t=8, max_swaps=6)
    st_all, eg_all = build_deviation_fields(q, k, v, keep, HD ** -0.5, REP, [s],
                                            field_rows="all", **kw)
    st_sco, eg_sco = build_deviation_fields(q, k, v, keep, HD ** -0.5, REP, [s], **kw)   # default
    assert st_sco[:MIN_CTX].abs().max() == 0.0                  # exactly zero below min_ctx
    assert st_all[s:MIN_CTX].abs().max() > 0                    # 'all' genuinely differs there
    assert torch.equal(st_sco[MIN_CTX:], st_all[MIN_CTX:])      # identical on the scored rows
    assert torch.equal(eg_sco, eg_all)                          # es_gain is scored-row-only anyway


# --------------------------------------------------------------------------- 4. exact totals


def test_exact_total_no_scaling():
    """Per-cell dce == the direct Sigma_ALL-rows <g, Delta o> -- no n_scored/R factor anywhere; the
    assemble path passes it through unchanged at docs=1."""
    m, ids = _model(), _ids()
    dev = _dev_stash()
    _, d1, _, _, _ = capture_g_and_hvp(m, ids, ROWS, dev, MIN_CTX, L=L, Hq=HQ, hd=HD,
                                       device="cpu", use_ckpt=False)
    ref = {}

    def _mk(li):
        def hook(mod, gi, go):
            ref[li] = gi[0][0].clone()                          # FULL (N, Hq*hd)
        return hook

    hooks = [m.model.layers[li].self_attn.o_proj.register_full_backward_hook(_mk(li)) for li in range(L)]
    try:
        emb = m.get_input_embeddings()(ids.unsqueeze(0)).detach().clone().requires_grad_(True)
        out = m(inputs_embeds=emb, use_cache=False, output_attentions=False)
        torch.autograd.grad(mean_ce(out.logits[0], ids, MIN_CTX), emb)
    finally:
        for h in hooks:
            h.remove()

    st = _blank_state()
    for li in range(L):
        g_full = ref[li].view(N, HQ, HD).double()
        for h in range(HQ):
            do = (dev[li][:, h, 0, 1, :] - dev[li][:, h, 0, 0, :]).double()
            direct = float((g_full[:, h, :] * do).sum())
            got = d1[(li, h)][0][1] - d1[(li, h)][0][0]
            assert abs(got - direct) <= 1e-9 * max(abs(direct), 1.0), (li, h)
            st["dce_sum"][(li, h)] = [got]
            st["doc_count"][(li, h)] = 1                        # one doc -> dce_pred == the raw total
    cells = assemble_cells(st, [8])
    for li in range(L):
        for h in range(HQ):
            got = d1[(li, h)][0][1] - d1[(li, h)][0][0]
            assert abs(cells[f"{li},{h}"]["dce_pred8"] - got) < 1e-15


# --------------------------------------------------------------------------- 5. FD quadratic


def test_finite_difference_quadratic_attribution():
    """[CE(+eps d) - 2CE(0) + CE(-eps d)]/eps^2 ~= Sigma_cells q_cell (rel < 5% at eps=1e-2)."""
    m, ids = _model(torch.float64), _ids()
    dev = _dev_stash()
    _, _, q, _, _ = capture_g_and_hvp(m, ids, ROWS, dev, MIN_CTX, L=L, Hq=HQ, hd=HD, device="cpu",
                                      use_ckpt=False)
    method = 1
    q_total = sum(q[(li, h)][0][method] for li in range(L) for h in range(HQ))
    assert abs(q_total) > 1e-8
    delta_full = {li: dev[li][:, :, 0, method, :].reshape(N, HQ * HD).double() for li in range(L)}
    eps = 1e-2
    fd = (_ce_at(m, ids, delta_full, eps) - 2.0 * _ce_at(m, ids, delta_full, 0.0)
          + _ce_at(m, ids, delta_full, -eps)) / eps ** 2
    rel = abs(fd - q_total) / max(abs(q_total), 1e-30)
    assert rel < 0.05, (fd, q_total, rel)


# --------------------------------------------------------------------------- 6. per-cell sum identity


def test_per_cell_sum_identity_and_gq():
    """Sigma_cells <(H d)_c, d_c> == the whole-vector <H d, d> (independent recompute) == the gq
    total the capture reports for that field (f64, tight)."""
    m, ids = _model(torch.float64), _ids()
    dev = _dev_stash()
    _, _, q, _, gq = capture_g_and_hvp(m, ids, ROWS, dev, MIN_CTX, L=L, Hq=HQ, hd=HD, device="cpu",
                                       use_ckpt=False)
    for method, field in ((0, "mass_all"), (1, "bal_all")):
        t_store = {}

        def _mk(li):
            def pre(mod, args):
                t = args[0].clone()
                t_store.setdefault(li, t)
                return (t,)
            return pre

        hooks = [m.model.layers[li].self_attn.o_proj.register_forward_pre_hook(_mk(li))
                 for li in range(L)]
        try:
            emb = m.get_input_embeddings()(ids.unsqueeze(0)).detach().clone().requires_grad_(True)
            out = m(inputs_embeds=emb, use_cache=False, output_attentions=False)
            ce = mean_ce(out.logits[0], ids, MIN_CTX)
            t_list = [t_store[li] for li in range(L)]
            g_list = torch.autograd.grad(ce, t_list, create_graph=True)
            delta = {li: dev[li][:, :, 0, method, :].reshape(N, HQ * HD).double() for li in range(L)}
            s = sum((g_list[li][0] * delta[li]).sum() for li in range(L))
            hvp = torch.autograd.grad(s, t_list)
        finally:
            for h in hooks:
                h.remove()
        full = sum(float((hvp[li][0].double() * delta[li]).sum()) for li in range(L))
        per_cell = sum(q[(li, h)][0][method] for li in range(L) for h in range(HQ))
        assert abs(full - per_cell) <= 1e-9 * max(abs(full), 1.0), (method, full, per_cell)
        assert abs(gq[field][0] - per_cell) <= 1e-9 * max(abs(per_cell), 1.0)


# --------------------------------------------------------------------------- 7. ckpt double-backward


def test_ckpt_double_backward_matches_plain():
    m, ids = _model(torch.float64), _ids()
    dev = _dev_stash(nb=2)                                      # 2 budgets x 2 fields = 4 HVPs
    g_p, d1_p, q_p, _, gq_p = capture_g_and_hvp(m, ids, ROWS, dev, MIN_CTX, L=L, Hq=HQ, hd=HD,
                                                device="cpu", use_ckpt=False)
    g_c, d1_c, q_c, _, gq_c = capture_g_and_hvp(m, ids, ROWS, dev, MIN_CTX, L=L, Hq=HQ, hd=HD,
                                                device="cpu", use_ckpt=True)
    assert not m.training
    for li in range(L):
        assert torch.allclose(g_c[li], g_p[li], atol=1e-9), li
        for h in range(HQ):
            for b in range(2):
                assert abs(d1_c[(li, h)][b][0] - d1_p[(li, h)][b][0]) < 1e-9
                for method in (0, 1):
                    a, b_ = q_c[(li, h)][b][method], q_p[(li, h)][b][method]
                    assert abs(a - b_) <= 1e-9 * max(abs(b_), 1.0), (li, h, b, method)
    for f in gq_p:
        for b in range(2):
            assert abs(gq_c[f][b] - gq_p[f][b]) <= 1e-9 * max(abs(gq_p[f][b]), 1.0)


# --------------------------------------------------------------------------- 8. mixed-field groups


def test_group_pred_identity_offdiagonal_and_fd():
    """(a) pred(global) via the group path == Sigma_cells per-cell dce_pred2 attributions (identity);
    (b) pred(S) for a proper subset != the additive per-cell sum (cross-cell H off-diagonals) and
    matches the FD reference [T(delta_mix) - T(delta_mass)] within 5%."""
    m, ids = _model(torch.float64), _ids()
    dev = _dev_stash()
    S = {(0, 1), (1, 2)}
    _, d1, q, _, gq = capture_g_and_hvp(m, ids, ROWS, dev, MIN_CTX, L=L, Hq=HQ, hd=HD, device="cpu",
                                        use_ckpt=False, group_cells={"mix_map": S})
    cells = [(li, h) for li in range(L) for h in range(HQ)]

    def lin(field):
        if field == "mass_all":
            return sum(d1[c][0][0] for c in cells)
        if field == "bal_all":
            return sum(d1[c][0][1] for c in cells)
        return sum(d1[c][0][1 if c in S else 0] for c in cells)

    def pred(field):
        return (lin(field) + 0.5 * gq[field][0]) - (lin("mass_all") + 0.5 * gq["mass_all"][0])

    # (a) global identity: the mixed-field path == the summed per-cell attributions
    per_cell_sum = sum((d1[c][0][1] - d1[c][0][0]) + 0.5 * (q[c][0][1] - q[c][0][0]) for c in cells)
    assert abs(pred("bal_all") - per_cell_sum) <= 1e-9 * max(abs(per_cell_sum), 1.0)

    # (b) subset: mixed != additive, and mixed == FD
    additive_S = sum((d1[c][0][1] - d1[c][0][0]) + 0.5 * (q[c][0][1] - q[c][0][0]) for c in S)
    pred_S = pred("mix_map")
    assert abs(pred_S - additive_S) > 1e-3 * max(abs(pred_S), 1e-12), \
        "no off-diagonal effect detected; the mixed-field machinery would be untestable here"

    sel = {li: torch.zeros(HQ, dtype=torch.bool) for li in range(L)}
    for (cl, ch) in S:
        sel[cl][ch] = True
    d_mix = {li: torch.where(sel[li][None, :, None], dev[li][:, :, 0, 1, :],
                             dev[li][:, :, 0, 0, :]).reshape(N, HQ * HD).double() for li in range(L)}
    d_mass = {li: dev[li][:, :, 0, 0, :].reshape(N, HQ * HD).double() for li in range(L)}
    eps = 1e-2

    def t_fd(delta):
        cp, c0, cm = (_ce_at(m, ids, delta, eps), _ce_at(m, ids, delta, 0.0),
                      _ce_at(m, ids, delta, -eps))
        return (cp - cm) / (2 * eps) + 0.5 * (cp - 2 * c0 + cm) / eps ** 2

    fd_pred = t_fd(d_mix) - t_fd(d_mass)
    rel = abs(fd_pred - pred_S) / max(abs(pred_S), 1e-30)
    assert rel < 0.05, (fd_pred, pred_S, rel)


# --------------------------------------------------------------------------- 9. shared sampler


def test_random_groups_match_predict_sampler(tmp_path):
    """Capture-time random_s0/s1 (from _resolve_group_cells) are drawn with THE same helper the
    deployed random_matched method uses -> identical cells for the same universe and |map|."""
    fp = tmp_path / "map.json"
    fp.write_text(json.dumps({"flat_cells": {"0": [0], "1": [3]}}))    # |map| = 2 in the L x Hq grid
    group_cells, path, k = _resolve_group_cells(str(fp), "unused_tag", L, HQ)
    assert k == 2 and group_cells["mix_map"] == {(0, 0), (1, 3)}
    universe = sorted((li, h) for li in range(L) for h in range(HQ))
    assert sorted(group_cells["mix_rand0"]) == random_cells(universe, k, 0)
    assert sorted(group_cells["mix_rand1"]) == random_cells(universe, k, 1)

    # the deployed random_matched method (predict, no group_pred) draws the SAME seed-0 cells
    cells_tbl = {c: {"dce_pred2_8": 0.0, "dce_pred8": 0.0} for c in universe}
    pred = build_prediction(cells_tbl, group_cells["mix_map"], t0=0.0005, seed=0)
    assert [tuple(c) for c in pred["groups"]["random_matched"]["cells"]] == \
        sorted(group_cells["mix_rand0"])


# --------------------------------------------------------------------------- 10. bf16-amp tier


def _spearman(x, y):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy)


def test_bf16_amp_rank_faithful_and_ckpt_identical():
    """bf16-autocast tier: per-cell q rank-faithful vs fp32 (Spearman >= 0.95, sign-consistent above
    the median |q|; NOISIER per cell -- population statistic); ckpt+amp == plain+amp."""
    m, ids = _model(torch.float32), _ids()
    dev = _dev_stash()
    _, _, q32, _, _ = capture_g_and_hvp(m, ids, ROWS, dev, MIN_CTX, L=L, Hq=HQ, hd=HD,
                                        device="cpu", use_ckpt=False, amp_bf16=False)
    _, _, qbf, _, _ = capture_g_and_hvp(m, ids, ROWS, dev, MIN_CTX, L=L, Hq=HQ, hd=HD,
                                        device="cpu", use_ckpt=False, amp_bf16=True)
    keys = [(li, h, method) for li in range(L) for h in range(HQ) for method in (0, 1)]
    a = [q32[(li, h)][0][method] for (li, h, method) in keys]
    b = [qbf[(li, h)][0][method] for (li, h, method) in keys]
    assert max(abs(x - y) for x, y in zip(a, b)) > 0.0          # amp actually changed the numbers
    assert _spearman(a, b) >= 0.95
    med = statistics.median(abs(v) for v in a)
    for v32, vbf in zip(a, b):
        if abs(v32) > med:
            assert (v32 > 0) == (vbf > 0)
    _, _, q_ck, _, _ = capture_g_and_hvp(m, ids, ROWS, dev, MIN_CTX, L=L, Hq=HQ, hd=HD,
                                         device="cpu", use_ckpt=True, amp_bf16=True)
    assert not m.training
    for (li, h, method) in keys:
        x, y = q_ck[(li, h)][0][method], qbf[(li, h)][0][method]
        assert abs(x - y) <= 1e-9 * max(abs(y), 1.0), (li, h, method)


# --------------------------------------------------------------------------- 11. ckpt schema


def test_old_checkpoints_refused_v4_roundtrips(tmp_path):
    p = str(tmp_path / "ckpt_curvature.pkl")
    for old in ({"phase": "A", "done": []},                     # v1-ish: no version key
                {"version": 2, "phase": "B", "phaseA_done": [], "phaseB_done": []},
                {"version": 3, "done": [64], "n_scored": 63}):  # v2.1-fullrow ckpt also refused
        with open(p, "wb") as f:
            pickle.dump(old, f)
        with pytest.raises(RuntimeError, match="delete"):
            _load_ckpt(p)

    st = _blank_state()
    st["done"] = {64}
    st["n_scored"] = 63
    st["n_docs"] = 1
    st["field_rows"] = "scored"
    st["dce_sum"][(0, 0)] = [0.5]
    st["group_lin"] = {"mass_all": [0.1], "bal_all": [0.2], "mix_map": [0.15]}
    st["group_quad"] = {"mass_all": [1.0], "bal_all": [2.0], "mix_map": [1.5]}
    st["group_cells"] = {"mix_map": [(0, 1), (1, 2)], "mix_rand0": [(0, 0)], "mix_rand1": [(1, 3)]}
    curvature_capture._save_ckpt(p, st)
    st2 = _load_ckpt(p)
    assert st2["done"] == {64} and st2["n_docs"] == 1
    assert st2["field_rows"] == "scored"                        # pinned across resume links
    assert st2["dce_sum"][(0, 0)] == [0.5]
    assert st2["group_lin"]["mix_map"] == [0.15] and st2["group_quad"]["bal_all"] == [2.0]
    assert st2["group_cells"]["mix_map"] == [(0, 1), (1, 2)]


# --------------------------------------------------------------------------- 12. units / assembly


def test_units_and_assembly_identities():
    """v3 semantics: per-doc means, NO n_scored factor; dce_pred2 identity in the JSON; group_pred =
    lin + quad components with the mass_all baseline subtracted."""
    st = _blank_state()
    st["n_scored"] = 100                                        # must NOT enter any column
    cell = (0, 0)
    st["dce_sum"][cell] = [0.01]
    st["q_mass_sum"][cell] = [0.002]
    st["q_bal_sum"][cell] = [0.006]
    st["es_gain_sum"][cell] = [0.5]
    st["gnorm_sum"][cell] = 1.0
    st["n_g_rows"][cell] = 32
    st["n_inst"][cell] = 24
    st["doc_count"][cell] = 2
    st["wo_norm"] = {cell: 3.0}
    rec = assemble_cells(st, [8])["0,0"]
    assert abs(rec["dce_pred8"] - 0.01 / 2) < 1e-15             # per-doc mean, nothing else
    assert abs(rec["q_mass8"] - 0.002 / 2) < 1e-15
    assert abs(rec["q_bal8"] - 0.006 / 2) < 1e-15
    assert abs(rec["dce_pred2_8"] - (rec["dce_pred8"] + 0.5 * (rec["q_bal8"] - rec["q_mass8"]))) \
        < 1e-18
    assert abs(rec["es_gain8"] - 0.25) < 1e-15
    assert abs(rec["g_norm"] - 1.0 / 32) < 1e-15 and rec["n_inst"] == 24

    st["n_docs"] = 2
    st["group_lin"] = {"mass_all": [0.2], "bal_all": [0.6], "mix_map": [0.4],
                       "mix_rand0": [0.3], "mix_rand1": [0.5]}
    st["group_quad"] = {"mass_all": [2.0], "bal_all": [6.0], "mix_map": [4.0],
                        "mix_rand0": [3.0], "mix_rand1": [5.0]}
    st["group_cells"] = {"mix_map": [(0, 1)], "mix_rand0": [(0, 2)], "mix_rand1": [(0, 3)]}
    gp = assemble_group_pred(st, [8])["8"]
    # per-doc means: lin_mass=0.1 quad_mass=1.0; map: lin=0.2 quad=2.0
    assert abs(gp["map_targeted"]["lin"] - (0.2 - 0.1)) < 1e-15
    assert abs(gp["map_targeted"]["quad"] - 0.5 * (2.0 - 1.0)) < 1e-15
    assert abs(gp["map_targeted"]["pred_dce"]
               - (gp["map_targeted"]["lin"] + gp["map_targeted"]["quad"])) < 1e-15
    assert gp["map_targeted"]["cells"] == [[0, 1]] and gp["map_targeted"]["n_cells"] == 1
    assert abs(gp["random_s0"]["pred_dce"] - ((0.15 - 0.1) + 0.5 * (1.5 - 1.0))) < 1e-15
    assert set(gp) == {"map_targeted", "random_s0", "random_s1", "global"}
