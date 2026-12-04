"""Curvature capture -- the SECOND-ORDER conversion predictor, SCORED-ROWS estimator (single GPU pass).

The deviation fields cover the SCORED rows (i >= min_ctx; ``--field-rows scored``, the default) and
every scored row enters the sums: full scored-row coverage, cross-row Hessian coupling within the
scored region, exact mixed-field group predictions, no row sampling. ``--field-rows all`` also keeps
the rows [s, min_ctx), as a diagnostic (on Qwen3-0.6B and Qwen3-1.7B their linear term, concentrated
in layers 0-5, gives wrong-signed group predictions). STATED SCOPING: the estimator predicts the
effect of sparsifying the scored region; deployment also perturbs rows [s, min_ctx), which reach the
scored region only through 20+ layers of nonlinearity, where the dense-point Taylor expansion
over-predicts harm the network absorbs, so their propagation paths are excluded:

    dce_pred{s}(l,h)   = mean over docs of  Sigma_{scored rows i} <g_i, Delta o_i>       (exact total;
                         g is d(mean scored CE)/do -- per-token basis -- so the raw sum IS the
                         per-token first-order dce: NO sampling extrapolation factor)
    dce_pred2_{s}(l,h) = dce_pred{s} + 1/2 ( q_bal{s} - q_mass{s} ),
    q_F{s}(l,h)        = mean over docs of  Sigma_{scored rows} <(H delta_F)_(l,h,i), delta_F(i,h)>

where, per layer l with the model's OWN post-RoPE/post-QK-norm q, k (and V, mask, scaling) recorded
from the SAME forward (the ``capture_qk_eff`` recorder pattern -- rebind the module-global
``eager_attention_forward``, record, delegate; NO ``output_attentions``: all-layer P would be ~19 GB
at 32-head models):

  * P_l = softmax(scaling * q @ k^T + causal/window mask) in f32, recomputed ONE LAYER AT A TIME
    between the forward and the backward (~0.5 GB transient at Hq=32, N=2048; freed per layer);
  * the deploy masks come from the EXISTING batched held-out-loss machinery imported from ``sparse_attn``:
    M_mass = ``_topmass_mask(P, s, keepable)``; M_bal = M_mass.clone() then ``_apply_balancing_``
    (selector="balancing", the deployed run, batched over all heads x rows >= s, row_chunk-bounded)
    -- this IS the balancing operator of the held-out loss run, so the teacher is deploy-faithful BY CONSTRUCTION;
  * the conditional MEANS are f64 (P, V_exp upcast; selection masks stay the deploy's f32 --
    insurance against catastrophic cancellation on massive-activation values feeding noise^T H noise
    into the quadratic terms): delta_set = normalize(Pd * M_set) @ Vd - Pd @ Vd per (row, head), then
    f32; rows i < s keep every valid key -> delta = 0 automatically, and under ``--field-rows
    scored`` (default) rows i < min_ctx are ZEROED in the estimator fields (deploy still perturbs
    them -- the stated scoping above). es_set(row) = ||delta_set(row)||; es_gain{s}(l,h) = mean over
    rows >= min_ctx of (es_mass - es_bal) [scored-row mean];
  * H delta_F via a double-backward HVP, with delta the (1, N, Hq*hd) scored-row field
    per layer (built layer-by-layer into the s-sum; the per-cell attribution decomposes the full
    quadratic form exactly, Sigma_cells q_F == delta_F^T H delta_F -- pinned by test).

MIXED FIELDS per candidate group: per-cell sums are not additive across cells, because cross-cell H
off-diagonals dominate (on Qwen3-1.7B the random set beats both selected sets, App. E, Figure 5).
A group S's prediction therefore uses its OWN deployed field
delta_mix(S) = delta_bal on cells in S, delta_mass elsewhere (exactly the "targeted-on-S" method vs
dense):

    pred_dce(S) = [<g, delta_mix(S)> + 1/2 delta_mix^T H delta_mix]
                - [<g, delta_mass>   + 1/2 delta_mass^T H delta_mass]

Fields per budget: mass_all (the top-mass reference), bal_all (= mix(all cells) = the global run),
mix(map) (the flat cells of the held-out loss run, loaded via ``--flat-from``; DEFAULT = ``runs/loss_<tag>/loss.json``
-- documented choice: the deploy panel's own map artifact), mix(rand0), mix(rand1) (two |map|-sized
random cell sets, seeds 0/1, drawn with ``curvature_predict.random_cells`` -- THE shared sampler, so the
deployed random_matched method cells equal the predicted random_s0 cells; pinned by test). One HVP per
(field, budget): 5 x nb backwards per doc. Since first order is additive, lin(S) is assembled exactly
from the per-cell <g, delta_set> dots; only the quadratic needs the per-field HVP. Group predictions
land in a top-level ``group_pred`` block of curvature_cells.json ({"<budget>": {name: {pred_dce, lin,
quad, n_cells, cells}}}); the PER-CELL attributions (rankings/ladder/diagnostics) still come from the
mass_all/bal_all fields exactly as before. Identity pinned by test: group_pred["global"] ==
Sigma_cells dce_pred2 attributions.

REMAINING approximations (echoed into the report):
  * the stated scoping above: rows [s, min_ctx) are deploy-perturbed but excluded from the estimator
    fields (``--field-rows all`` keeps them, as the full-row diagnostic);
  * H (and g) are evaluated at the DENSE operating point -- the Taylor expansion point;
  * the >=2560-hidden memory tier runs the graph under bf16 autocast (fp32 weights; ~half activation
    memory; per-cell q noisier -- rank-faithful, Spearman >= 0.95 pinned on the tiny model; hvp_path
    gets a "-bf16amp" suffix; ckpt+amp verified bit-identical to plain+amp);
  * teacher SELECTION is the f32 BATCHED deploy operator (``_apply_balancing_``: tol 1e-9 greedy
    swaps, exactly the deployed run) on THIS pass's recorded q/k/V; the conditional MEANS/deltas are
    f64 (then f32-stored). Under the amp tier the recorded q/k/V are bf16, upcast for the recompute.

Diagnostic g rows (a ``query_rows`` sample) are saved to ``<out>/g/doc{ex:03d}_layer
{li:02d}.pt``; the full g is used in-process and not persisted.

Pass order per doc: forward (o_proj input clones for the g/HVP graph + q/k/V/mask/scaling recorders,
which COMPOSE: the recorder wraps the attention math, the pre-hook wraps o_proj) -> per-layer
sequential deviation build (bounded memory) -> create_graph backward for g -> one HVP backward per
(method x budget) -> per-cell f64 dots. Gradient checkpointing (hidden >= 2048) recomputes re-fire both
the recorder (store-once: first forward wins) and the pre-hook (setdefault: original node stays
graph-authoritative) -- both verified bit-identical.

Preempt-safe (mirrors ``probe_data``): per-doc checkpoint to ``<out>/ckpt_curvature.pkl`` (atomic os.replace,
schema **version 4**: accumulators only -- the deviation stash lives and dies inside a doc; checkpoints
of any other schema are REFUSED with a delete instruction); SIGUSR1/SIGTERM -> finish doc, checkpoint, exit 64.
On completion writes ``<out>/curvature_cells.json`` (report.estimator = "v2.2-scoredrows"; per-cell keys
dce_pred2_{s}, dce_pred{s}, q_mass{s}, q_bal{s}, es_gain{s}, g_norm, wo_norm, n_inst --
which curvature_predict, analyze_curvature and curvature_deploy consume; identity dce_pred2_{s} == dce_pred{s} +
1/2(q_bal{s} - q_mass{s}) holds exactly in the JSON) + the ``DONE_CAPTURE`` marker.

Docs come from ``load_wikitext_chunks(tok, seq_len, 120)[docs_lo:docs_hi]`` -- the train slice of the
prefill probe (default [64:88]), disjoint from the evaluation docs [0:56] of the held-out loss runs, so the deploy
evaluates each prediction on documents the capture never saw.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import signal
import sys
import time
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
from torch import Tensor

import hub
from capture import load_wikitext_chunks, query_rows
from sparse_attn import SparseCfg, _apply_balancing_, _repeat_kv, _topmass_mask
from probe_config import ProbeConfig, model_tag
from curvature_predict import load_flat_map, random_cells            # THE shared map loader + group sampler

MIX_FIELDS = ("mix_map", "mix_rand0", "mix_rand1")              # mixed fields beyond mass_all/bal_all
FIELD_OUT = {"mix_map": "map_targeted", "mix_rand0": "random_s0",
             "mix_rand1": "random_s1", "bal_all": "global"}     # group_pred output names

EXIT_REQUEUE = 64                              # driver -> caller: "interrupted, rerun to resume"
CKPT_HIDDEN = 2048                             # gradient-checkpoint the backward at/above this hidden_size
AMP_HIDDEN = 2560                              # bf16-autocast graph at/above this hidden_size (memory
                                               # tier: the fp32 ckpt double-backward exceeds 80 GB at 4B)
CKPT_VERSION = 4                               # schema 4 = the scored-rows accumulators (+field_rows pin)
ESTIMATOR = "v2.2-scoredrows"
ROW_CHUNK = 1024                               # balancing rows per block (deploy default, memory knob)

_STOP = {"flag": False}


def _request_stop(signum, frame):             # SIGUSR1/SIGTERM from a scheduler time-limit/preemption signal
    _STOP["flag"] = True


# ---------------------------------------------------------------------------
# Scored-position mean CE (measure_loss._forward_loss semantics)
# ---------------------------------------------------------------------------


def mean_ce(logits: Tensor, ids: Tensor, min_ctx: int, chunk: int = 512) -> Tensor:
    """Mean next-token CE over scored positions t in [min_ctx, N-2] (t predicts t+1), a graph-connected
    scalar. EXACTLY ``measure_loss._forward_loss`` up to the /n_scored mean: position-chunked f32 log-
    softmax (peak transient ~chunk x vocab, not N x vocab), summed, divided by the scored-token count.
    """
    N = logits.shape[0]
    tg = ids[1:].to(logits.device)                              # (N-1,): token t+1 lives at tg[t]
    lo = min(min_ctx, N - 1)
    n_scored = (N - 1) - lo
    ce_sum = logits.new_zeros(())
    for a in range(lo, N - 1, chunk):                           # scored positions lo .. N-2
        b = min(a + chunk, N - 1)
        logp = torch.log_softmax(logits[a:b].float(), dim=-1)   # (b-a, vocab)
        rows = torch.arange(b - a, device=logits.device)
        ce_sum = ce_sum + (-logp[rows, tg[a:b]]).sum()
    return ce_sum / max(n_scored, 1)


def _o_proj(model, li: int):
    """Head (l,*)'s output projection: input == the concatenated per-head context, head-major slice
    [h*hd:(h+1)*hd] for head h (verified: the (B,N,Hq*hd) input's position axis == sequence)."""
    return model.model.layers[li].self_attn.o_proj


# ---------------------------------------------------------------------------
# Inline (q, k, V, mask, scaling) recorder -- the capture_qk_eff pattern
# ---------------------------------------------------------------------------


def install_recorders(model, layerset) -> Tuple[dict, Callable[[], None]]:
    """Rebind every modeling module's global ``eager_attention_forward`` to a store-once recorder that
    DELEGATES to the saved original (zero recompute; the capture_qk_eff pattern) -> (rec, restore).

    rec = {"q": {li: (Hq,N,hd)}, "k": {li: (Hkv,N,hd)}, "v": {li: (Hkv,N,hd)},
           "keep": {li: (N,N) bool}, "scaling": {li: float}} -- post-RoPE/post-QK-norm q & k, k/v in
    PRE-repeat_kv kv geometry, the model's OWN dtype/device, detached. ``keep`` is the boolean
    causal/window validity from the model's additive mask (finite == allowed; tril fallback when the
    mask is None), so sliding-window families (gemma-3 local layers) recompute the model's true P.
    Store-once => gradient-checkpoint recomputes re-fire harmlessly. Call ``restore()`` only after the
    LAST backward (checkpoint recomputes call eager_attention_forward during backward). ``scaling``
    is read from the kwargs (modern callers pass it by keyword) with ``module.scaling`` fallback."""
    rec: dict = {"q": {}, "k": {}, "v": {}, "keep": {}, "scaling": {}}
    modnames = set()
    for attn in (m for m in model.modules()
                 if hasattr(m, "num_key_value_groups") and hasattr(m, "layer_idx")):
        mod = sys.modules.get(type(attn).__module__)
        if mod is not None and hasattr(mod, "eager_attention_forward"):
            modnames.add(mod.__name__)
    if not modnames:
        raise RuntimeError("install_recorders found no modeling module with eager_attention_forward; "
                           "load the model with attn_implementation='eager'.")
    lset = set(int(x) for x in layerset)

    def _make(orig):
        def recorder(module, query, key, value, attention_mask, *args, **kwargs):
            li = int(getattr(module, "layer_idx", -1))
            if li in lset and li not in rec["q"]:
                N = query.shape[2]
                rec["q"][li] = query[0].detach()                          # (Hq,N,hd)
                rec["k"][li] = key[0].detach()                            # (Hkv,N,hd) pre-repeat
                rec["v"][li] = value[0].detach()                          # (Hkv,N,hd)
                if attention_mask is not None:
                    am = attention_mask[0, 0][:N, :N]
                    rec["keep"][li] = (am > torch.finfo(am.dtype).min / 2).clone()
                else:
                    rec["keep"][li] = torch.tril(
                        torch.ones(N, N, dtype=torch.bool, device=query.device))
                sc = kwargs.get("scaling", None)
                rec["scaling"][li] = float(sc if sc is not None else module.scaling)
            return orig(module, query, key, value, attention_mask, *args, **kwargs)
        return recorder

    saved = {}
    for name in modnames:
        mod = sys.modules[name]
        saved[name] = mod.eager_attention_forward
        mod.eager_attention_forward = _make(saved[name])

    def restore():
        for name, fn in saved.items():
            sys.modules[name].eager_attention_forward = fn

    return rec, restore


# ---------------------------------------------------------------------------
# Per-layer deviation fields via the batched deploy operator of the held-out loss run
# ---------------------------------------------------------------------------


def recompute_P(q: Tensor, k: Tensor, keep: Tensor, scaling: float, rep: int
                ) -> Tuple[Tensor, Tensor]:
    """The model's attention row distribution from the recorded effective q/k -> (P (1,Hq,N,N) f32,
    keepable (1,Hq,N,N) bool). scores in f32 with -inf outside ``keep`` (== the additive-mask softmax:
    exp(finfo.min) underflows to 0 exactly in f32). Faithfulness vs output_attentions is pinned by
    test (< 1e-5)."""
    Hq, N, hd = q.shape
    kf = _repeat_kv(k[None].float(), rep)                       # (1,Hq,N,hd)
    scores = torch.matmul(q[None].float(), kf.transpose(2, 3)) * scaling   # (1,Hq,N,N) f32
    scores = scores.masked_fill(~keep[None, None], float("-inf"))
    P = torch.softmax(scores, dim=-1)
    del scores
    keepable = keep[None, None].expand(1, Hq, N, N)
    return P, keepable


def build_deviation_fields(q: Tensor, k: Tensor, v: Tensor, keep: Tensor, scaling: float, rep: int,
                           budgets: List[int], *, min_ctx: int, pool_c: int, pool_t: int,
                           max_swaps: int, row_chunk: int = ROW_CHUNK, layer_idx: int = 0,
                           field_rows: str = "scored", return_masks: bool = False):
    """One layer -> (stash (N,Hq,nb,2,hd) f32 cpu [dim-3: 0=mass 1=bal], es_gain (Hq,nb) f64 cpu
    [, masks (M_mass, M_bal) (Hq,N,N) bool cpu per budget]).

    SELECTION is the deploy operator verbatim in f32: M_mass = ``_topmass_mask``; M_bal =
    M_mass.clone() refined in-place by ``_apply_balancing_`` (selector="balancing": all heads, every
    row i >= s, row_chunk-bounded) -- the balancing operator of the held-out loss run, batched, untouched. The conditional MEANS
    are computed in FLOAT64 (P, V_exp upcast; delta = normalize(Pd*M) @ Vd - Pd @ Vd, then stored
    f32) -- insurance against catastrophic cancellation on massive-activation values feeding
    noise^T H noise bias into the quadratic terms. Rows i < s keep every valid key so delta = 0
    automatically. es_gain = mean over rows >= min_ctx of (||delta_mass|| - ||delta_bal||) per
    (head, budget), from the f64 deltas.

    ``field_rows``: "scored" (DEFAULT, the scored-rows estimator) zeroes the stash rows i < min_ctx -- the
    estimator predicts the effect of sparsifying the SCORED region only, deliberately excluding the
    deploy-perturbed rows [s, min_ctx) whose influence reaches the scored CE through many layers of
    nonlinearity (Taylor-hostile at the dense point; with full-row fields the linear term flips the
    Qwen3 group signs, concentrated in layers 0-5). "all" keeps the full-row fields as a
    diagnostic. P is freed before returning (callers loop layers sequentially)."""
    Hq, N, hd = q.shape
    nb = len(budgets)
    P, keepable = recompute_P(q, k, keep, scaling, rep)
    V_exp = _repeat_kv(v[None].float(), rep)                    # (1,Hq,N,hd) f32 (selection operator)
    mu32 = torch.matmul(P, V_exp)                               # f32 mu for the balancing swaps
    Pd = P.double()
    Vd = V_exp.double()
    mud = torch.matmul(Pd, Vd)                                  # (1,Hq,N,hd) f64 dense output
    stash = torch.zeros(N, Hq, nb, 2, hd, dtype=torch.float32)
    es_gain = torch.zeros(Hq, nb, dtype=torch.float64)
    masks = []
    lo = min(min_ctx, N)
    for b_idx, s in enumerate(budgets):
        M_mass = _topmass_mask(P, s, keepable)
        M_bal = M_mass.clone()
        cfg = SparseCfg(selector="balancing", s=s, min_ctx=min_ctx, pool_c=pool_c, pool_t=pool_t,
                        max_swaps=max_swaps, row_chunk=row_chunk)
        _apply_balancing_(M_bal, P, V_exp, mu32, layer_idx, cfg, keepable, list(range(Hq)))
        es_row = {}
        for method, M in ((0, M_mass), (1, M_bal)):
            Pm = Pd * M                                          # f64 means on the f32-selected mask
            Pm = Pm / Pm.sum(dim=-1, keepdim=True).clamp_min(1e-30)       # forced weights p_j/p(A)
            delta = (torch.matmul(Pm, Vd) - mud)[0]                       # (Hq,N,hd) f64
            del Pm
            stash[:, :, b_idx, method, :] = delta.transpose(0, 1).float().cpu()
            es_row[method] = delta.norm(dim=-1)                              # (Hq,N) f64
            del delta
        if lo < N:
            es_gain[:, b_idx] = (es_row[0][:, lo:] - es_row[1][:, lo:]).mean(-1).cpu()
        if return_masks:
            masks.append((M_mass[0].cpu(), M_bal[0].cpu()))
        del M_mass, M_bal, es_row
    if field_rows == "scored":
        stash[:lo] = 0.0                                        # the scored-rows estimator scoping
    del P, keepable, mu32, Pd, Vd, mud, V_exp
    return (stash, es_gain, masks) if return_masks else (stash, es_gain)


# ---------------------------------------------------------------------------
# Single-pass core: forward (+recorders) -> per-layer deviations -> g -> HVPs -> exact per-cell dots
# ---------------------------------------------------------------------------


DevSource = Union[Dict[int, Tensor], Callable[[dict], Dict[int, Tensor]]]


def _field_delta(stash: Tensor, b_idx: int, field: str, sel: Optional[Tensor]) -> Tensor:
    """One layer's deviation field for ``field`` -> (N,Hq,hd) f32 cpu. mass_all/bal_all take the method
    slice; a mixed field takes delta_bal on the selected heads (bool (Hq,)) and delta_mass elsewhere --
    exactly the deployed targeted-on-S method's deviation from dense."""
    if field == "mass_all":
        return stash[:, :, b_idx, 0, :]
    if field == "bal_all":
        return stash[:, :, b_idx, 1, :]
    if sel is None or not bool(sel.any()):
        return stash[:, :, b_idx, 0, :]                         # empty selection == mass_all
    return torch.where(sel[None, :, None], stash[:, :, b_idx, 1, :], stash[:, :, b_idx, 0, :])


def capture_g_and_hvp(model, ids: Tensor, rows: List[int], dev_source: DevSource, min_ctx: int, *,
                      L: int, Hq: int, hd: int, device: str, use_ckpt: bool, amp_bf16: bool = False,
                      group_cells: Optional[Dict[str, set]] = None, chunk: int = 512):
    """One doc -> (g_rows {layer: (R,Hq,hd) f32 cpu -- the DIAGNOSTIC sampled rows},
                   d1  {(layer,head): [[<g,delta_mass>, <g,delta_bal>] per budget]}  (f64, ALL rows),
                   q   {(layer,head): [[q_mass, q_bal] per budget]} = per-cell <H delta, delta>,
                   gnorm {(layer,head): f64} = Sigma_ALL-rows ||g_i||,
                   gq  {field: [f64 per budget]} = the FULL quadratic form delta_F^T H delta_F per
                        field in mass_all / bal_all / the ``group_cells`` mixed fields).

    ``dev_source``: either {layer: full-row stash (N,Hq,nb,2,hd) f32} (tests / synthetic fields), or a
    CALLABLE invoked with the recorder dict AFTER the forward (graph alive; recompute under no_grad)
    that returns the same mapping -- the production path, which builds the deploy deviation fields
    layer-by-layer from the SAME forward's recorded q/k/V (single pass; no output_attentions).

    ``group_cells`` (the mixed fields per candidate group) maps a field name -> its cell set S; that field's HVP uses
    delta_mix(S) = delta_bal on S, delta_mass elsewhere. mass_all and bal_all always run; per-CELL q
    attributions come from those two (rankings/diagnostics), the mixed fields contribute their exact
    group totals only. An empty S degenerates to mass_all (no extra HVP; total copied).

    Graph mechanism (verified): o_proj forward-PRE-hook clones (setdefault: the original
    forward's node stays graph-authoritative under checkpoint recomputes); params requires_grad_
    (False), emb the only leaf; g = autograd.grad(ce, t_list, create_graph=True); ONE HVP backward per
    (field, budget) with retain_graph until the last. All sums are over EVERY row -- exact totals, no
    sampling factor. ``amp_bf16`` runs forward+CE under torch.autocast(bf16) (fp32 weights; ~half
    graph memory; per-cell q noisier, rank-faithful -- pinned). f64 accumulation for every dot."""
    R = len(rows)
    rows_t = torch.tensor(list(rows), dtype=torch.long, device=device)
    group_cells = group_cells or {}
    t_store: Dict[int, Tensor] = {}
    hooks = []

    def _make(li):
        def pre(module, args):
            t = args[0].clone()                                 # non-leaf graph tensor (emb is the leaf)
            t_store.setdefault(li, t)                           # keep the ORIGINAL forward's node only
            return (t,)
        return pre

    for li in range(L):
        hooks.append(_o_proj(model, li).register_forward_pre_hook(_make(li)))
    restore = None
    entered_train = False
    try:
        if callable(dev_source):
            rec, restore = install_recorders(model, range(L))
        if use_ckpt:
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            entered_train = True
        emb = model.get_input_embeddings()(ids.unsqueeze(0).to(device)).detach().clone()
        emb.requires_grad_(True)
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                            dtype=torch.bfloat16, enabled=amp_bf16):
            out = model(inputs_embeds=emb, use_cache=False, output_attentions=False)
            ce = mean_ce(out.logits[0], ids, min_ctx, chunk)

        if callable(dev_source):
            with torch.no_grad():                               # pure recompute; graph untouched
                dev_by_layer = dev_source(rec)
        else:
            dev_by_layer = dev_source
        nb = next(iter(dev_by_layer.values())).shape[2]
        # per-field per-layer head selections (bool (Hq,)) for the mixed fields
        sel_by_field: Dict[str, Dict[int, Tensor]] = {}
        for field, cs in group_cells.items():
            sel_by_field[field] = {}
            for li in range(L):
                sel = torch.zeros(Hq, dtype=torch.bool)
                for (cl, ch) in cs:
                    if int(cl) == li:
                        sel[int(ch)] = True
                sel_by_field[field][li] = sel
        q: Dict[Tuple[int, int], list] = {(li, h): [[0.0, 0.0] for _ in range(nb)]
                                          for li in range(L) for h in range(Hq)}
        d1: Dict[Tuple[int, int], list] = {}
        gnorm: Dict[Tuple[int, int], float] = {}
        fields = ["mass_all", "bal_all"] + [f for f in group_cells]
        gq: Dict[str, list] = {f: [0.0] * nb for f in fields}

        t_list = [t_store[li] for li in range(L)]
        g_list = torch.autograd.grad(ce, t_list, create_graph=True)
        g_rows = {li: g_list[li][0, rows_t].detach().view(R, Hq, hd).float().cpu()
                  for li in range(L)}
        # exact first-order dots (BOTH methods -> every field's lin is additive) + ||g||, f64 on CPU
        for li in range(L):
            g3 = g_list[li][0].detach().double().cpu().view(-1, Hq, hd)            # (N,Hq,hd)
            gn = g3.norm(dim=-1).sum(0)                                            # (Hq,)
            stash = dev_by_layer[li]
            for h in range(Hq):
                gnorm[(li, h)] = float(gn[h])
                d1[(li, h)] = []
                for b_idx in range(nb):
                    dm = float((g3[:, h, :] * stash[:, h, b_idx, 0, :].double()).sum())
                    db = float((g3[:, h, :] * stash[:, h, b_idx, 1, :].double()).sum())
                    d1[(li, h)].append([dm, db])
            del g3
        # HVPs: one backward per (budget, field); empty mixed fields reuse the mass_all total
        hvp_fields = ["mass_all", "bal_all"] + [
            f for f in group_cells if any(bool(s.any()) for s in sel_by_field[f].values())]
        combos = [(b_idx, field) for b_idx in range(nb) for field in hvp_fields]
        gdt = g_list[0].dtype
        for ci, (b_idx, field) in enumerate(combos):
            sel_l = sel_by_field.get(field, {})
            s_val = None
            for li in range(L):
                dl = _field_delta(dev_by_layer[li], b_idx, field, sel_l.get(li))
                d = dl.reshape(-1, Hq * hd).to(device=g_list[li].device, dtype=gdt)
                term = (g_list[li][0] * d).sum()
                s_val = term if s_val is None else s_val + term
            hvp_list = torch.autograd.grad(s_val, t_list, retain_graph=(ci < len(combos) - 1))
            total = 0.0
            for li in range(L):
                hv = hvp_list[li][0].detach().double().cpu().view(-1, Hq, hd)      # (N,Hq,hd) f64
                dd = _field_delta(dev_by_layer[li], b_idx, field, sel_l.get(li)).double()
                q_head = (hv * dd).sum(dim=(0, 2))                                 # (Hq,) Sigma_rows
                total += float(q_head.sum())
                if field in ("mass_all", "bal_all"):                               # per-cell attribution
                    method = 0 if field == "mass_all" else 1
                    for h in range(Hq):
                        q[(li, h)][b_idx][method] += float(q_head[h])
                del hv
            gq[field][b_idx] = total
            del hvp_list, s_val
        for field in group_cells:                               # empty mixed field == mass_all
            if field not in hvp_fields:
                gq[field] = list(gq["mass_all"])
        del g_list, t_list
    finally:
        for h in hooks:
            h.remove()
        if restore is not None:
            restore()                                           # AFTER the last backward (ckpt recompute)
        if entered_train:
            model.gradient_checkpointing_disable()
            model.eval()
        if device == "cuda":
            torch.cuda.empty_cache()
    return g_rows, d1, q, gnorm, gq


# ---------------------------------------------------------------------------
# Checkpoint I/O (schema v4: per-doc accumulators only; the stash never crosses a doc)
# ---------------------------------------------------------------------------


def _blank_state() -> dict:
    return {
        "version": CKPT_VERSION,
        "done": set(),                                          # docs fully processed
        "dce_sum": defaultdict(lambda: None),                   # (li,h) -> [Sigma_docs Sigma_rows<g,do>]
        "q_mass_sum": defaultdict(lambda: None),                # (li,h) -> [Sigma_docs q_mass] per b
        "q_bal_sum": defaultdict(lambda: None),                 # (li,h) -> [Sigma_docs q_bal] per b
        "es_gain_sum": defaultdict(lambda: None),               # (li,h) -> [Sigma_docs scored-row mean]
        "gnorm_sum": defaultdict(float),                        # (li,h) -> Sigma_docs Sigma_rows ||g||
        "n_g_rows": defaultdict(int),                           # (li,h) -> Sigma_docs N (g_norm divisor)
        "n_inst": defaultdict(int),                             # (li,h) -> Sigma_docs #(rows >= min_ctx)
        "doc_count": defaultdict(int),                          # (li,h) -> docs contributing
        "group_lin": {},                                        # field -> [Sigma_docs <g, delta_field>]
        "group_quad": {},                                       # field -> [Sigma_docs delta^T H delta]
        "group_cells": {},                                      # field -> sorted [(li,h)] (FIXED per run)
        "n_docs": 0,                                            # docs folded into the group accumulators
        "wo_norm": {},                                          # (li,h) -> ||W_o[:, h*hd:(h+1)*hd]||_F
        "n_scored": 0,                                          # CE scored-position count (report info)
        "field_rows": "scored",                                 # estimator row scope (pinned on resume)
    }


def _save_ckpt(path: str, st: dict) -> None:
    """Atomic pickle of the run state (small: accumulators only, no deviation stash)."""
    tmp = path + ".tmp"
    blob = {
        "version": CKPT_VERSION,
        "done": sorted(st["done"]),
        "dce_sum": {k: v for k, v in st["dce_sum"].items() if v is not None},
        "q_mass_sum": {k: v for k, v in st["q_mass_sum"].items() if v is not None},
        "q_bal_sum": {k: v for k, v in st["q_bal_sum"].items() if v is not None},
        "es_gain_sum": {k: v for k, v in st["es_gain_sum"].items() if v is not None},
        "gnorm_sum": dict(st["gnorm_sum"]), "n_g_rows": dict(st["n_g_rows"]),
        "n_inst": dict(st["n_inst"]), "doc_count": dict(st["doc_count"]),
        "group_lin": dict(st["group_lin"]), "group_quad": dict(st["group_quad"]),
        "group_cells": {f: [list(c) for c in cl] for f, cl in st["group_cells"].items()},
        "n_docs": st["n_docs"], "n_scored": st["n_scored"], "field_rows": st["field_rows"],
    }
    with open(tmp, "wb") as f:
        pickle.dump(blob, f)
    os.replace(tmp, path)


def _load_ckpt(path: str) -> dict:
    with open(path, "rb") as f:
        blob = pickle.load(f)
    ver = blob.get("version", 1)
    if ver != CKPT_VERSION:
        raise RuntimeError(
            f"{path} is checkpoint schema v{ver}, which does not hold the {ESTIMATOR} accumulators. "
            f"Resuming would silently mix estimators -- delete the "
            f"checkpoint (and the run dir's partial outputs) to restart: rm {path}")
    st = _blank_state()
    st["done"] = {int(x) for x in blob["done"]}
    st["n_scored"] = int(blob["n_scored"])
    st["n_docs"] = int(blob.get("n_docs", 0))
    for name in ("dce_sum", "q_mass_sum", "q_bal_sum", "es_gain_sum"):
        for k, v in blob[name].items():
            st[name][tuple(k)] = list(v)
    for k, v in blob["gnorm_sum"].items():
        st["gnorm_sum"][tuple(k)] = float(v)
    for name in ("n_g_rows", "n_inst", "doc_count"):
        for k, v in blob[name].items():
            st[name][tuple(k)] = int(v)
    st["group_lin"] = {f: list(v) for f, v in blob.get("group_lin", {}).items()}
    st["group_quad"] = {f: list(v) for f, v in blob.get("group_quad", {}).items()}
    st["group_cells"] = {f: [tuple(c) for c in cl] for f, cl in blob.get("group_cells", {}).items()}
    st["field_rows"] = str(blob.get("field_rows", "scored"))
    return st


# ---------------------------------------------------------------------------
# Per-doc driver step
# ---------------------------------------------------------------------------


def _pass_doc(model, ids: Tensor, rows: List[int], budgets: List[int], cfg: ProbeConfig,
              layers: Tuple[int, ...], *, Hq: int, hd: int, rep: int, device: str, use_ckpt: bool,
              amp_bf16: bool, field_rows: str, ex: int, g_dir: str, st: dict,
              group_cells: Dict[str, set]) -> None:
    """One doc, single pass: deviations from the same forward (dev factory), exact per-cell dots, the
    mixed-field group scalars (lin assembled additively from the per-method dots; quad from the per-field
    HVPs), and the diagnostic g rows."""
    L = len(layers)
    nb = len(budgets)
    N = ids.numel()
    es_hold: Dict[int, Tensor] = {}

    def dev_factory(rec: dict) -> Dict[int, Tensor]:
        out: Dict[int, Tensor] = {}
        for li in layers:                                       # sequential: one layer's P at a time
            stash, eg = build_deviation_fields(
                rec["q"].pop(li), rec["k"].pop(li), rec["v"].pop(li), rec["keep"].pop(li),
                rec["scaling"][li], rep, budgets, min_ctx=cfg.min_ctx, pool_c=cfg.pool_c,
                pool_t=cfg.pool_t, max_swaps=cfg.max_swaps, row_chunk=ROW_CHUNK, layer_idx=li,
                field_rows=field_rows)
            out[li] = stash
            es_hold[li] = eg
        if device == "cuda":
            torch.cuda.empty_cache()
        return out

    g_rows, d1, q, gnorm, gq = capture_g_and_hvp(
        model, ids, rows, dev_factory, cfg.min_ctx, L=L, Hq=Hq, hd=hd, device=device,
        use_ckpt=use_ckpt, amp_bf16=amp_bf16, group_cells=group_cells)

    n_es_rows = N - min(cfg.min_ctx, N)
    for li in layers:
        torch.save({"rows": torch.tensor(list(rows), dtype=torch.long), "g": g_rows[li]},
                   os.path.join(g_dir, f"doc{ex:03d}_layer{li:02d}.pt"))
        eg = es_hold[li]                                        # (Hq,nb) f64
        for h in range(Hq):
            cell = (li, h)
            for name in ("dce_sum", "q_mass_sum", "q_bal_sum", "es_gain_sum"):
                if st[name][cell] is None:
                    st[name][cell] = [0.0] * nb
            for b_idx in range(nb):
                st["dce_sum"][cell][b_idx] += d1[(li, h)][b_idx][1] - d1[(li, h)][b_idx][0]
                st["q_mass_sum"][cell][b_idx] += q[(li, h)][b_idx][0]
                st["q_bal_sum"][cell][b_idx] += q[(li, h)][b_idx][1]
                st["es_gain_sum"][cell][b_idx] += float(eg[h, b_idx])
            st["gnorm_sum"][cell] += gnorm[(li, h)]
            st["n_g_rows"][cell] += N
            st["n_inst"][cell] += n_es_rows
            st["doc_count"][cell] += 1
    # group scalars: lin(field) is additive over cells (first order), quad(field) is the field's HVP
    all_cells = [(li, h) for li in layers for h in range(Hq)]
    for field in gq:
        if field not in st["group_lin"]:
            st["group_lin"][field] = [0.0] * nb
            st["group_quad"][field] = [0.0] * nb
        cs = group_cells.get(field)
        for b_idx in range(nb):
            if field == "mass_all":
                lin = sum(d1[c][b_idx][0] for c in all_cells)
            elif field == "bal_all":
                lin = sum(d1[c][b_idx][1] for c in all_cells)
            else:
                lin = sum(d1[c][b_idx][1 if c in cs else 0] for c in all_cells)
            st["group_lin"][field][b_idx] += lin
            st["group_quad"][field][b_idx] += gq[field][b_idx]
    st["n_docs"] += 1


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def assemble_cells(st: dict, budgets: List[int]) -> Dict[str, dict]:
    """Per (l,h): dce_pred{s} = per-doc EXACT total Sigma_rows <g,Delta o> averaged over docs (no
    sampling factor); q_mass{s}/q_bal{s} the same for the quadratic forms; dce_pred2_{s} = dce_pred{s}
    + 1/2(q_bal{s} - q_mass{s}) -- the identity holds exactly in the JSON; es_gain{s} = mean over docs
    of the scored-row mean (es_mass - es_bal); g_norm = mean ||g_i|| over ALL rows x docs; wo_norm;
    n_inst = Sigma_docs #(rows >= min_ctx). Cells keyed '<l>,<h>'."""
    cells: Dict[str, dict] = {}
    for cell in sorted(st["dce_sum"]):
        li, h = cell
        docs = st["doc_count"].get(cell, 0)
        rec: Dict[str, float] = {}
        for b_idx, s in enumerate(budgets):
            first = st["dce_sum"][cell][b_idx] / docs if docs else 0.0
            qm_l = st["q_mass_sum"].get(cell)
            qb_l = st["q_bal_sum"].get(cell)
            qm = qm_l[b_idx] / docs if (qm_l is not None and docs) else 0.0
            qb = qb_l[b_idx] / docs if (qb_l is not None and docs) else 0.0
            rec[f"dce_pred{s}"] = first
            rec[f"q_mass{s}"] = qm
            rec[f"q_bal{s}"] = qb
            rec[f"dce_pred2_{s}"] = first + 0.5 * (qb - qm)
            eg = st["es_gain_sum"].get(cell)
            rec[f"es_gain{s}"] = (eg[b_idx] / docs) if (eg is not None and docs) else 0.0
        ngr = st["n_g_rows"].get(cell, 0)
        rec["g_norm"] = st["gnorm_sum"].get(cell, 0.0) / ngr if ngr else 0.0
        rec["wo_norm"] = float(st["wo_norm"].get(cell, 0.0))
        rec["n_inst"] = int(st["n_inst"].get(cell, 0))
        cells[f"{li},{h}"] = rec
    return cells


def assemble_group_pred(st: dict, budgets: List[int]) -> Dict[str, dict]:
    """The EXACT mixed-field group predictions -> {"<budget>": {name: {pred_dce, lin, quad, n_cells,
    cells}}} with pred_dce(S) = [lin(mix)+1/2 quad(mix)] - [lin(mass)+1/2 quad(mass)], every term the
    per-doc mean of the group's OWN field. The emitted ``lin`` / ``quad`` are the DIFFERENCE components
    (lin(S)-lin(mass), 1/2(quad(S)-quad(mass))), so pred_dce == lin + quad in the JSON."""
    docs = max(st["n_docs"], 1) if st["n_docs"] else 0
    out: Dict[str, dict] = {}
    if not docs or "mass_all" not in st["group_lin"]:
        return out
    for b_idx, s in enumerate(budgets):
        lin_mass = st["group_lin"]["mass_all"][b_idx] / docs
        quad_mass = st["group_quad"]["mass_all"][b_idx] / docs
        blk: Dict[str, dict] = {}
        for field, name in FIELD_OUT.items():
            if field not in st["group_lin"]:
                continue
            lin_f = st["group_lin"][field][b_idx] / docs
            quad_f = st["group_quad"][field][b_idx] / docs
            lin_c = lin_f - lin_mass
            quad_c = 0.5 * (quad_f - quad_mass)
            cl = st["group_cells"].get(field)
            blk[name] = {
                "pred_dce": lin_c + quad_c, "lin": lin_c, "quad": quad_c,
                "n_cells": (len(cl) if cl is not None else None),
                "cells": ([[int(a), int(b)] for (a, b) in cl] if cl is not None else None),
            }
        out[str(s)] = blk
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _resolve_group_cells(flat_from: str, tag: str, L: int, Hq: int
                         ) -> Tuple[Dict[str, set], str, int]:
    """The FIXED per-run mixed-field cell sets -> ({field: set}, resolved map path, |map|).

    Map source: ``--flat-from`` when given, else ``runs/loss_<tag>/loss.json`` (the held-out-loss deploy
    panel's own map artifact -- the documented default). Random groups: THE shared sampler
    ``curvature_predict.random_cells`` over the full (L x Hq) grid, size |map|, seeds 0 and 1, so the
    deployed random_matched method's cells equal the predicted random_s0 cells."""
    path = flat_from or os.path.join("runs", f"loss_{tag}", "loss.json")
    if not os.path.exists(path):
        raise RuntimeError(f"flat map not found at {path}; pass --flat-from (the loss.json of a held-out loss run, or "
                           f"a flat_cells JSON) -- the mixed-field groups need the map cells.")
    flat, _src = load_flat_map(path)
    universe = sorted((li, h) for li in range(L) for h in range(Hq))
    map_cells = sorted(set(flat) & set(universe))
    k = len(map_cells)
    return ({"mix_map": set(map_cells),
             "mix_rand0": set(random_cells(universe, k, 0)),
             "mix_rand1": set(random_cells(universe, k, 1))}, path, k)


def run(cfg: ProbeConfig, out: str, docs_lo: int, docs_hi: int, rows_per_head: int,
        budgets: List[int], smoke: bool, use_ckpt: Optional[bool],
        amp_bf16: Optional[bool] = None, flat_from: str = "",
        field_rows: str = "scored") -> int:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if field_rows not in ("scored", "all"):
        raise ValueError(f"--field-rows must be 'scored' or 'all', got {field_rows!r}")
    t0 = time.time()
    dev = hub.device()
    mc = AutoConfig.from_pretrained(cfg.model, **hub.rev())
    if getattr(mc, "attn_logit_softcapping", None):
        raise RuntimeError("recompute_P does not model attention-logit softcapping; the recorded-q/k "
                           "teacher would be silently wrong for this family.")
    Hq, Hkv = mc.num_attention_heads, mc.num_key_value_heads
    hd = getattr(mc, "head_dim", mc.hidden_size // Hq)
    rep = Hq // Hkv
    L = mc.num_hidden_layers
    layers = tuple(range(L))
    if use_ckpt is None:
        use_ckpt = int(getattr(mc, "hidden_size", 0)) >= CKPT_HIDDEN     # auto: big models checkpoint
    if amp_bf16 is None:
        amp_bf16 = int(getattr(mc, "hidden_size", 0)) >= AMP_HIDDEN      # auto: memory tier
    hvp_path = ("ckpt-fp32" if use_ckpt else "no-ckpt-fp32") + ("-bf16amp" if amp_bf16 else "")
    tok = AutoTokenizer.from_pretrained(cfg.model, **hub.rev())

    seqs = load_wikitext_chunks(tok, cfg.seq_len, n=cfg.load_n)
    if not seqs:
        raise RuntimeError("no wikitext chunks captured; check seq_len / dataset access")
    docs = [d for d in range(docs_lo, docs_hi) if d < len(seqs)]
    missing = [d for d in range(docs_lo, docs_hi) if d >= len(seqs)]
    if missing:
        print(f"WARNING: {len(missing)} requested docs >= available chunks ({len(seqs)}): {missing}; "
              f"skipping (raise load_n / lower seq_len).", flush=True)
    n_scored = cfg.seq_len - 1 - min(cfg.min_ctx, cfg.seq_len - 1)

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    os.makedirs(out, exist_ok=True)
    g_dir = os.path.join(out, "g")
    os.makedirs(g_dir, exist_ok=True)
    ckpt_path = os.path.join(out, "ckpt_curvature.pkl")
    ckpt_used = os.path.exists(ckpt_path)
    st = _load_ckpt(ckpt_path) if ckpt_used else _blank_state()          # other schema -> refusal
    st["n_scored"] = n_scored
    if ckpt_used:
        print(f"=== resumed (schema v{CKPT_VERSION}): {len(st['done'])} docs done ===", flush=True)
        if st["field_rows"] != field_rows:
            raise RuntimeError(f"resume field-rows mismatch: checkpoint ran --field-rows "
                               f"{st['field_rows']} but this run requests {field_rows}; resuming "
                               f"would mix estimators -- rm {ckpt_path} to restart.")
    st["field_rows"] = field_rows

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, **hub.rev(), dtype=torch.float32, attn_implementation="eager").to(dev)
    model.requires_grad_(False)
    model.eval()
    if use_ckpt and float(getattr(mc, "attention_dropout", 0.0) or 0.0) != 0.0:
        raise RuntimeError("gradient-checkpoint path uses model.train() but attention_dropout != 0; "
                           "dropout would desynchronise the recomputed backward. Pass --no-ckpt.")
    # wo_norm = ||o_proj.weight[:, h*hd:(h+1)*hd]||_F from the fp32 weights (once).
    st["wo_norm"] = {}
    for li in layers:
        W = _o_proj(model, li).weight.detach().float()          # (hidden, Hq*hd)
        for h in range(Hq):
            st["wo_norm"][(li, h)] = float(W[:, h * hd:(h + 1) * hd].norm())

    # ---- flat map from --flat-from (frozen; a resume must match the stored map) ----
    group_cells, map_path, n_map = _resolve_group_cells(flat_from, model_tag(cfg.model), L, Hq)
    if ckpt_used and st["group_cells"]:
        stored = {f: sorted(tuple(c) for c in cl) for f, cl in st["group_cells"].items()}
        fresh = {f: sorted(cs) for f, cs in group_cells.items()}
        if stored != fresh:
            raise RuntimeError(f"resume group-cell mismatch (map/seeds changed mid-run?): the "
                               f"checkpoint's mixed-field cells differ from the freshly resolved "
                               f"ones; rm {ckpt_path} to restart, or restore the original "
                               f"--flat-from.")
    st["group_cells"] = {f: sorted(cs) for f, cs in group_cells.items()}
    flat_cells_report: Dict[str, list] = {}
    for (li, h) in sorted(group_cells["mix_map"]):
        flat_cells_report.setdefault(str(li), []).append(int(h))

    print(f"=== curvature grad estimator={ESTIMATOR} {cfg.model}: docs {docs} x {cfg.seq_len} tok, L={L} "
          f"Hq={Hq} Hkv={Hkv} hd={hd} rep={rep}, diag rows/head={rows_per_head}, budgets={budgets}, "
          f"min_ctx={cfg.min_ctx}, n_scored={n_scored}, field_rows={field_rows}, "
          f"hvp_path={hvp_path}, map_source={map_path} (|map|={n_map}, group seeds 0/1), "
          f"smoke={smoke}, dev={dev}, job={os.environ.get('SLURM_JOB_ID','NA')} ===", flush=True)
    try:
        for ex in docs:
            if ex in st["done"]:
                continue
            ids = seqs[ex]
            rows = query_rows(ids.numel(), rows_per_head, cfg.min_ctx)   # diagnostic g rows only
            _pass_doc(model, ids, rows, budgets, cfg, layers, Hq=Hq, hd=hd, rep=rep, device=dev,
                      use_ckpt=use_ckpt, amp_bf16=amp_bf16, field_rows=field_rows, ex=ex,
                      g_dir=g_dir, st=st, group_cells=group_cells)
            st["done"].add(ex)
            _save_ckpt(ckpt_path, st)
            print(f"  doc {ex} done ({len(st['done'])}/{len(docs)})", flush=True)
            if _STOP["flag"]:
                print(f"=== signal: checkpointed; exit {EXIT_REQUEUE} ===", flush=True)
                return EXIT_REQUEUE
    finally:
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()

    # ---- completion: per-cell table + exact group predictions + report ----
    cells = assemble_cells(st, budgets)
    group_pred = assemble_group_pred(st, budgets)
    report = {
        "model": cfg.model, "tag": model_tag(cfg.model), "estimator": ESTIMATOR,
        "dims": {"L": int(L), "Hq": int(Hq), "Hkv": int(Hkv), "hd": int(hd), "rep": int(rep)},
        "seq_len": int(cfg.seq_len), "min_ctx": int(cfg.min_ctx), "n_scored": int(n_scored),
        "docs": list(docs), "docs_lo": int(docs_lo), "docs_hi": int(docs_hi),
        "rows_per_head": int(rows_per_head), "budgets": list(budgets),
        "teacher": {"pool_c": int(cfg.pool_c), "pool_t": int(cfg.pool_t),
                    "max_swaps": int(cfg.max_swaps), "row_chunk": ROW_CHUNK,
                    "impl": "sparse_attn._apply_balancing_ (batched f32 deploy operator, all rows)"},
        "flat_from": flat_from, "map_source": map_path, "n_map_cells": int(n_map),
        "flat_cells": flat_cells_report, "group_seeds": [0, 1], "field_rows": field_rows,
        "pass_dtype": "float32" + ("+bf16-autocast" if amp_bf16 else ""),
        "hvp_path": hvp_path, "use_ckpt": bool(use_ckpt),
        "ckpt_used": bool(ckpt_used), "ckpt_version": CKPT_VERSION,
        "smoke": bool(smoke), "n_cells": len(cells), "elapsed": float(time.time() - t0),
        "caveats": {
            "units": "dce_pred2/dce_pred are nats/token: g and H are derivatives of the mean scored "
                     "CE; the scored-row sums are EXACT totals (no sampling extrapolation).",
            "estimator_scope": "v2.2-scoredrows: deviation fields are nonzero only for rows i >= "
                               "min_ctx -- the estimator predicts the effect of sparsifying the "
                               "SCORED region, deliberately excluding the deploy-perturbed rows "
                               "[s, min_ctx): their influence reaches the scored CE only through "
                               "many layers of nonlinearity, where the dense-point Taylor "
                               "over-predicts harm the network absorbs (with full-row fields the linear "
                               "term flips the Qwen3 group signs, concentrated in layers 0-5). "
                               "Within the scored region: every row, cross-row coupling, exact group "
                               "fields (--field-rows all = the full-row diagnostic).",
            "remaining": "H and g at the DENSE operating point (Taylor point); bf16-autocast graph "
                         "on the >=2560-hidden tier (rank-faithful, noisier per cell); teacher "
                         "SELECTION = f32 BATCHED _apply_balancing_ (tol 1e-9; exactly the deployed "
                         "method) on this pass's recorded q/k/V, with the conditional MEANS/deltas in "
                         "f64 (guards catastrophic cancellation on massive-activation values) then "
                         "stored f32.",
            "es_gain_semantics": "es_gain = mean over rows >= min_ctx (scored rows), per doc then "
                                 "over docs.",
            "group_pred": "per-cell group sums are not additive (cross-cell H "
                          "off-diagonals dominate); group_pred carries the EXACT mixed-field "
                          "predictions (delta_bal on S, delta_mass elsewhere) for map_targeted / "
                          "random_s0 / random_s1 / global; per-cell attributions remain for "
                          "rankings/diagnostics only.",
        },
    }
    if dev == "cuda":
        print(f"=== peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB ===",
              flush=True)
    tmp = os.path.join(out, "curvature_cells.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"report": report, "group_pred": group_pred, "cells": cells}, f, indent=2)
    os.replace(tmp, os.path.join(out, "curvature_cells.json"))
    open(os.path.join(out, "DONE_CAPTURE"), "w").close()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"=== curvature grad DONE ({ESTIMATOR}): {len(cells)} cells, {len(docs)} docs, "
          f"hvp_path={hvp_path} -> {out}/curvature_cells.json ===", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=ProbeConfig.model)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs-lo", type=int, default=64)
    ap.add_argument("--docs-hi", type=int, default=88)
    ap.add_argument("--rows-per-head", type=int, default=16,
                    help="diagnostic g rows saved per doc (the estimator itself uses ALL rows)")
    ap.add_argument("--budgets", type=int, nargs="+", default=[8, 16])
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--ckpt", dest="ckpt", action="store_true", default=None,
                    help="force gradient-checkpointed backward (default: auto on hidden_size>=2048; "
                         "double-backward under use_reentrant=False is verified bit-identical)")
    ap.add_argument("--no-ckpt", dest="ckpt", action="store_false",
                    help="force the plain backward (no gradient checkpointing)")
    ap.add_argument("--pass-b-amp-bf16", dest="amp_bf16", action="store_true", default=None,
                    help="graph pass under torch.autocast(bf16), fp32 weights (memory tier; "
                         "default: auto on hidden_size>=2560). hvp_path gets a '-bf16amp' suffix.")
    ap.add_argument("--no-pass-b-amp-bf16", dest="amp_bf16", action="store_false",
                    help="force the fp32 graph (no bf16 autocast)")
    ap.add_argument("--flat-from", default="",
                    help="flat map for the mix(map) field + |map| (the loss.json of a held-out loss run, or a "
                         "flat_cells JSON); default: runs/loss_<tag>/loss.json")
    ap.add_argument("--field-rows", choices=["scored", "all"], default="scored",
                    help="deviation-field row scope: 'scored' (the estimator: delta=0 below "
                         "min_ctx) or 'all' (the full-row diagnostic)")
    ap.add_argument("--smoke", action="store_true")
    hub.add_args(ap)
    args = ap.parse_args(argv)
    hub.configure(args)

    cfg = ProbeConfig(model=args.model)
    if args.seq_len is not None:
        cfg.seq_len = args.seq_len
    docs_lo, docs_hi = args.docs_lo, args.docs_hi
    rows_per_head, budgets = args.rows_per_head, list(args.budgets)
    if args.smoke:                                              # smoke: docs [64:66], 4 rows, budget [8]
        docs_lo, docs_hi = 64, 66
        rows_per_head, budgets = 4, [8]
    os.makedirs(args.out, exist_ok=True)
    return run(cfg, args.out, docs_lo, docs_hi, rows_per_head, budgets, args.smoke, args.ckpt,
               args.amp_bf16, args.flat_from, args.field_rows)


if __name__ == "__main__":
    raise SystemExit(main())
