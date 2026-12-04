"""Long-context loss datum -- ONE long-context deployment measurement at 16,384 tokens (beyond the held-out loss runs' 4096 cap).

Measures held-out continuation cross-entropy (nats) at a matched budget of ``s`` keys per query, per
head, per layer, under the SAME selectors the held-out loss run deploys (dense / topmass / mass_vnorm / targeted /
balancing), but at N=16384 -- past the point where the standard patched forward is viable. The operator
of the held-out loss runs, ``sparse_attn.sparse_eager_attention_forward``, materialises the full (B, Hq, N, N)
attention (f32 P plus the float value tensor), ~30 GB per LAYER at 16k, which does not fit in an 80 GB H100
beside the 7B weights. The paper operator ``m_A`` and every deployed selector here are strictly ROW-WISE (each
query row's kept set and its renormalized output depend only on that row's attention weights, the
value tensor, and per-key value norms), so the forward can be computed one query-row CHUNK at a time
and concatenated -- mathematically EXACT, not an approximation.

``longctx_eager_attention_forward`` is the row-chunked drop-in for ``sparse_attn.patch_eager(model, fn)``:
it replicates ``sparse_eager_attention_forward``'s exact op sequence (GQA expand, scaled logits, the
library's additive causal mask, the float32 softmax, the masked renormalization) on a chunk of query
rows at a time (default 256), so the peak attention transient is (B, Hq, chunk, N) instead of
(B, Hq, N, N). The equivalence to the un-chunked operator of the held-out loss run is pinned bit-for-bit in
``tests/test_loss_long_context.py`` (chunked forward == ``sparse_eager_attention_forward`` under the same SparseCfg).

THE POSITION TRAP (why the balancing swap is REIMPLEMENTED chunk-locally, not reused).
``sparse_attn._apply_balancing_`` is the batched greedy swap that lifts
``best_subset.balancing_subset`` across all (head x query-row). Its internal grid is built from
``iota = arange(N); irows = iota[iota >= s]`` (inside ``_apply_balancing_``): it assumes the query-ROW index
equals the query POSITION, so a row is balanced iff ``row_index >= s``. That identity holds only for
the FIRST chunk (rows 0..C-1 == positions 0..C-1). For any later chunk the local row index r maps to
absolute position ``chunk_start + r``, so reusing ``_apply_balancing_`` on a chunk would (a) apply the
``i >= s`` keep-all guard against the wrong (local) index and (b) scatter results into the wrong rows.
We therefore reimplement the swap chunk-locally in ``_balancing_chunk_``: the grid math, pool
semantics (top-(s+pool_c) mass UNION top-pool_t value-norm), ``max_swaps`` budget, and the
``e_best < best_e - 1e-9`` tolerance are copied VERBATIM from ``_apply_balancing_`` (so the converged
subset per (b, head, position) is identical), but the ``i >= s`` guard uses the ABSOLUTE position
(``chunk_start + local_row``) while the mask/P/mu are indexed by the LOCAL row into the chunk tensors,
and value vectors / value-norms are indexed by the ABSOLUTE key axis (full N, unchanged). Because each
row's swap is independent, block size and chunk size do not change any result -- ``tests/test_loss_long_context.py``
pins chunk-size invariance (row_chunk in {2, N}).

The self-map (targeted method) is built AT the 16k run context, exactly as ``measure_loss._build_self_map``
does at 4096: a dense build-map forward records per-(layer,head) dropped mass at ``flat_budget`` on
sampled scored rows, and a cell is flat iff its median dropped mass exceeds ``flat_thresh``. No
external measurement JSON, no context mismatch.

Preempt-safe: checkpoints per (method, budget, example) unit to ``<out>/ckpt_loss_long.pkl`` (atomic
os.replace) and resumes; SIGUSR1/SIGTERM -> checkpoint + exit 64 so the job can be resubmitted. On completion
writes ``<out>/loss_long.json`` (the loss.json schema, so ``analyze_loss.py`` consumes it, plus
report.seq_len / report.row_chunk / report.map_source) + the ``<out>/DONE`` marker.

Usage: python code/loss_long_context.py --model Qwen/Qwen2.5-7B --out runs/loss_long_<tag> [--seq-len 16384]
           [--n-docs 12] [--budgets 8 16] [--row-chunk 256] [--smoke]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import signal
from collections import defaultdict
from types import SimpleNamespace
from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F

import hub
from capture import load_wikitext_chunks
from measure_loss import _forward_loss, _point_verdict     # torch-only, safe: the scored-CE forward
from sparse_attn import _repeat_kv, _scatter_keep, patch_eager

# Deploy knobs of the held-out loss run held fixed (mirror measure_loss / the loss_Qwen_Qwen2.5-7B run exactly).
MIN_CTX = 256
OUTLIER_ALPHA = 0.25
MAX_SWAPS = 6
POOL_C = 8
POOL_T = 8
FLAT_BUDGET = 8
FLAT_THRESH = 0.25
MAP_STRIDE = 64
MAP_DOCS_CAP = 8                                          # self-map dense pass over min(8, n_docs) docs
GO_MIN_MARGIN_CE = 0.002
EXIT_REQUEUE = 64

_STOP = {"flag": False}


def _request_stop(signum, frame):
    _STOP["flag"] = True


# ---------------------------------------------------------------------------
# Module-global state the row-chunked forward reads (mirrors sparse_attn._SPARSE)
# ---------------------------------------------------------------------------


class _LongCtxState:
    """Holds the active selector config + the per-(layer,head) reconstruction / dropped-mass
    accumulators the row-chunked forward writes. The driver ``configure(...)``s it and ``reset()``s
    before each (method, s) unit, then reads the es accumulators after -- exactly as measure_loss uses
    ``sparse_attn._SPARSE``."""

    def __init__(self) -> None:
        # -- cfg fields (defaults mirror sparse_attn.SparseCfg; row_chunk is the QUERY-row chunk) --
        self.selector: str = "dense"
        self.s: int = 8
        self.min_ctx: int = MIN_CTX
        self.outlier_alpha: float = OUTLIER_ALPHA
        self.max_swaps: int = MAX_SWAPS
        self.pool_c: int = POOL_C
        self.pool_t: int = POOL_T
        self.row_chunk: int = 256
        self.flat_cells: Dict[int, Set[int]] = {}
        self.build_map: bool = False
        self.flat_budget: int = FLAT_BUDGET
        self.flat_thresh: float = FLAT_THRESH
        self.map_stride: int = MAP_STRIDE
        # -- accumulators --
        self.es_sum: Dict[int, torch.Tensor] = {}        # layer -> (Hq,) running sum ||mu - m_A||
        self.es_cnt: Dict[int, torch.Tensor] = {}        # layer -> (Hq,) running count of scored rows
        self.dm: Dict[int, list] = {}                    # layer -> [(Hq, R) cpu] dropped-mass samples

    def configure(self, **kw) -> "_LongCtxState":
        for k, v in kw.items():
            setattr(self, k, v)
        return self

    def reset(self) -> None:
        self.es_sum = {}
        self.es_cnt = {}
        self.dm = {}

    @torch.no_grad()
    def accum_es_chunk(self, layer_idx: int, mu_c: torch.Tensor, o_c: torch.Tensor,
                       lo_abs: int, n_full: int) -> None:
        """Accumulate per-head es = ||mu - m_A|| over the SCORED rows of this chunk (absolute query
        position >= min_ctx). Chunk-partitioned analogue of ``_SparseState.record_es``: the union over
        chunks is the same scored set [min_ctx, N), summed per head (only the f32 addition ORDER
        differs, ~1e-6 -- tests/test_loss_long_context pins rel 1e-4 vs the un-chunked _SPARSE)."""
        mc = min(self.min_ctx, n_full)
        if mc >= n_full:
            return
        c = mu_c.shape[2]
        start_local = mc - lo_abs                        # first scored local row in this chunk
        if start_local >= c:
            return                                       # whole chunk is context (position < min_ctx)
        start_local = max(0, start_local)
        err = (mu_c - o_c).norm(dim=-1)                  # (B, Hq, C)
        seg = err[:, :, start_local:]                    # (B, Hq, C - start_local) scored rows
        sums = seg.sum(dim=(0, 2))                       # (Hq,)
        cnt = torch.full_like(sums, float(seg.shape[0] * seg.shape[2]))
        if layer_idx in self.es_sum:
            self.es_sum[layer_idx] += sums
            self.es_cnt[layer_idx] += cnt
        else:
            self.es_sum[layer_idx] = sums.clone()
            self.es_cnt[layer_idx] = cnt.clone()

    @torch.no_grad()
    def record_dropped_mass_chunk(self, layer_idx: int, pc: torch.Tensor, lo_abs: int,
                                  n_full: int) -> None:
        """Map-build: record dropped mass at ``flat_budget`` for the sampled scored rows of this chunk,
        per head. The absolute sampled rows are ``arange(min(min_ctx, N-1), N, map_stride)`` (exactly
        ``_SparseState.record_dropped_mass``'s set); this picks the members that fall in [lo_abs, lo_abs+C)
        so the union over chunks is that set. Dropped mass = 1 - sum of the top-``flat_budget`` weights
        (masked keys are ~0, so the top-s over the full key dim picks the s heaviest valid keys)."""
        b, hq, c, n = pc.shape
        lo = min(self.min_ctx, n_full - 1)
        stride = max(1, self.map_stride)
        lo_eff = max(lo, lo_abs)
        rem = (lo_eff - lo) % stride
        first = lo_eff if rem == 0 else lo_eff + (stride - rem)   # first sampled abs row >= lo_abs
        if first >= lo_abs + c:
            return
        abs_rows = torch.arange(first, lo_abs + c, stride, device=pc.device)
        local = abs_rows - lo_abs
        s = min(self.flat_budget, n)
        pr = pc[:, :, local, :]                          # (B, Hq, R, N)
        kept = pr.topk(s, dim=-1).values.sum(-1)         # (B, Hq, R)
        dm = (1.0 - kept).clamp_min(0.0)
        self.dm.setdefault(layer_idx, []).append(dm.permute(1, 0, 2).reshape(hq, -1).cpu())

    def per_cell_es(self) -> Dict[Tuple[int, int], float]:
        """(layer, head) -> mean es over scored rows (identical to ``_SparseState.per_cell_es``)."""
        out: Dict[Tuple[int, int], float] = {}
        for li in self.es_sum:
            s, c = self.es_sum[li], self.es_cnt[li]
            for h in range(s.numel()):
                cnt = float(c[h])
                if cnt > 0:
                    out[(li, int(h))] = float(s[h]) / cnt
        return out

    def self_derived_flat_cells(self, thresh: float) -> Dict[int, Set[int]]:
        """(layer -> {flat head idx}) from the recorded dropped mass: median over sampled rows >
        ``thresh`` (identical to ``_SparseState.self_derived_flat_cells``)."""
        out: Dict[int, Set[int]] = {}
        for li, chunks in self.dm.items():
            allv = torch.cat(chunks, dim=1)              # (Hq, total_rows)
            med = allv.median(dim=1).values              # (Hq,)
            flat = {int(h) for h in range(med.numel()) if float(med[h]) > thresh}
            if flat:
                out[li] = flat
        return out


_LONGCTX = _LongCtxState()


# ---------------------------------------------------------------------------
# Chunk-aware selector masks (row-wise, non-square (B,Hq,C,N); the reference _topmass_mask /
# _massvnorm_mask can't be reused because they read P.shape as square and clamp s to the ROW dim).
# ---------------------------------------------------------------------------


def _topmass_mask_chunk(p_c: torch.Tensor, s: int, keepable_c: torch.Tensor) -> torch.Tensor:
    """Row-wise top-``s`` keep-mask for a query-row chunk. == ``sparse_attn._topmass_mask`` on the
    chunk's rows: rows with fewer than s valid keys (position < s) keep all valid keys (the extra
    top-k picks land on masked keys and are dropped by ``& keepable``)."""
    b, hq, c, n = p_c.shape
    s = min(int(s), n)
    idx = p_c.topk(s, dim=-1).indices                    # (B, Hq, C, s)
    return _scatter_keep((b, hq, c, n), idx, p_c.device) & keepable_c


def _massvnorm_mask_chunk(p_c: torch.Tensor, vn: torch.Tensor, s: int, alpha: float,
                          keepable_c: torch.Tensor) -> torch.Tensor:
    """top-(s-k) mass UNION top-k value-norm (k = round(alpha*s)); == ``sparse_attn._massvnorm_mask``
    on the chunk's rows. ``vn`` is the (B, Hq, N) per-key value norm over ALL keys (query-independent),
    so slicing the query rows does not change it."""
    b, hq, c, n = p_c.shape
    s = min(int(s), n)
    k = max(0, min(int(round(alpha * s)), s - 1))
    if k == 0:
        return _topmass_mask_chunk(p_c, s, keepable_c)
    massidx = p_c.topk(s - k, dim=-1).indices            # (B, Hq, C, s-k)
    mm = _scatter_keep((b, hq, c, n), massidx, p_c.device)
    vn_bc = vn[:, :, None, :].expand(b, hq, c, n).clone()
    vn_bc.masked_fill_(mm | ~keepable_c, float("-inf"))  # exclude mass winners & future keys
    outidx = vn_bc.topk(k, dim=-1).indices               # (B, Hq, C, k)
    mv = _scatter_keep((b, hq, c, n), outidx, p_c.device)
    return (mm | mv) & keepable_c


@torch.no_grad()
def _balancing_chunk_(m_c: torch.Tensor, p_c: torch.Tensor, vf: torch.Tensor, mu_c: torch.Tensor,
                      keepable_c: torch.Tensor, st: "_LongCtxState", heads, lo_abs: int,
                      vn_all: torch.Tensor) -> None:
    """In-place chunk-local reimplementation of ``sparse_attn._apply_balancing_``. Overwrites the
    keep-mask rows of ``heads`` with the balancing subset, for every chunk row whose ABSOLUTE query
    position (``lo_abs + local_row``) is >= s.

    The swap grid, pool semantics, ``max_swaps`` budget and the ``e_best < best_e - 1e-9`` tolerance
    are copied verbatim from ``_apply_balancing_``, so the converged subset A per (b, head, position)
    is bit-identical to the un-chunked reference. The ONLY adaptation for the position trap: the
    ``>= s`` keep-all guard uses the ABSOLUTE position, and ``m_c`` / ``p_c`` / ``mu_c`` / ``keepable_c``
    are indexed by the LOCAL row into the (B, Hq, C, N) chunk tensors -- while the value vectors
    (``vf``) and value-norms (``vn_all``) are indexed by the ABSOLUTE key axis (full N, unchanged).
    Block size does not affect results (each row's swap is independent), so this is chunk-invariant."""
    b, hq, c, n = p_c.shape
    d = vf.shape[-1]
    s = min(st.s, n)
    if s >= n:
        return                                           # budget >= context: top-mass seed keeps all
    device = vf.device
    hrows = torch.tensor(sorted(heads), device=device, dtype=torch.long)
    local = torch.arange(c, device=device)
    abs_pos = lo_abs + local
    loc_rows = local[abs_pos >= s]                       # LOCAL rows whose ABSOLUTE position >= s
    if loc_rows.numel() == 0:
        return
    nh, ni = hrows.numel(), loc_rows.numel()
    bb = torch.arange(b, device=device)
    b_idx = bb.view(b, 1, 1).expand(b, nh, ni).reshape(-1)
    h_idx = hrows.view(1, nh, 1).expand(b, nh, ni).reshape(-1)
    i_idx = loc_rows.view(1, 1, ni).expand(b, nh, ni).reshape(-1)   # LOCAL row indices into the chunk
    r_total = b_idx.numel()
    pool_m = s + st.pool_c
    blk = max(1, int(st.row_chunk))                      # swap transient block (memory-only knob)
    for lo in range(0, r_total, blk):
        hi = min(lo + blk, r_total)
        bc, hc, ic = b_idx[lo:hi], h_idx[lo:hi], i_idx[lo:hi]   # ic = LOCAL row index
        rc = bc.numel()
        pr = p_c[bc, hc, ic, :]                          # (RC, N) attention row (LOCAL row index)
        keep_r = keepable_c[bc, hc, ic, :]               # (RC, N) causal-valid
        pr = pr.masked_fill(~keep_r, 0.0)
        muc = mu_c[bc, hc, ic, :]                        # (RC, d) (LOCAL row index)

        a = pr.topk(s, dim=-1).indices                   # (RC, s) seed = top-mass
        massidx = pr.topk(min(pool_m, n), dim=-1).indices
        vnr = vn_all[bc, hc, :].masked_fill(~keep_r, float("-inf"))   # ABSOLUTE key axis
        devidx = vnr.topk(min(st.pool_t, n), dim=-1).indices
        comb = torch.cat([massidx, devidx], dim=-1)      # (RC, Pcol) candidate pool (dups ok)
        pcol = comb.shape[-1]

        bh_b = bc[:, None]
        bh_h = hc[:, None]
        va = vf[bh_b, bh_h, a, :]                        # (RC, s, d) ABSOLUTE key axis
        vp = vf[bh_b, bh_h, comb, :]                     # (RC, Pcol, d)
        pa = pr.gather(1, a)                             # (RC, s)
        pp = pr.gather(1, comb)                          # (RC, Pcol)

        best_e = (muc - (pa.unsqueeze(-1) * va).sum(1) / pa.sum(1, keepdim=True).clamp_min(1e-30)
                  ).norm(dim=-1)                         # (RC,)
        active = torch.ones(rc, dtype=torch.bool, device=device)
        for _ in range(st.max_swaps):
            if not bool(active.any()):
                break
            in_a = (comb.unsqueeze(-1) == a.unsqueeze(1)).any(-1)     # (RC, Pcol) already kept?
            sv = (pa.unsqueeze(-1) * va).sum(1)          # (RC, d)
            sp = pa.sum(1)                               # (RC,)
            sv_rm = sv.unsqueeze(1) - pa.unsqueeze(-1) * va          # (RC, s, d) remove each kept key
            sp_rm = sp.unsqueeze(1) - pa                 # (RC, s)
            sv_new = sv_rm.unsqueeze(2) + (pp.unsqueeze(-1) * vp).unsqueeze(1)   # (RC, s, Pcol, d)
            sp_new = sp_rm.unsqueeze(2) + pp.unsqueeze(1)            # (RC, s, Pcol)
            e_new = (muc.view(rc, 1, 1, d) - sv_new / sp_new.clamp_min(1e-30).unsqueeze(-1)
                     ).norm(dim=-1)                      # (RC, s, Pcol)
            e_new = e_new.masked_fill(in_a.unsqueeze(1), float("inf"))
            flat = e_new.view(rc, -1).argmin(dim=-1)     # (RC,)
            rr = flat // pcol                            # kept slot to remove
            cc = flat % pcol                             # pool slot to add
            e_best = e_new.view(rc, -1).gather(1, flat.unsqueeze(1)).squeeze(1)
            improve = active & (e_best < best_e - 1e-9)
            if bool(improve.any()):
                ri = improve.nonzero(as_tuple=False).flatten()
                a[ri, rr[ri]] = comb[ri, cc[ri]]
                pa[ri, rr[ri]] = pp[ri, cc[ri]]
                va[ri, rr[ri], :] = vp[ri, cc[ri], :]
                best_e[ri] = e_best[ri]
            active = active & improve
            if not bool(active.any()):
                break
        m_c[bc, hc, ic, :] = False                       # overwrite the top-mass seed (LOCAL row)
        m_c[bc.unsqueeze(1), hc.unsqueeze(1), ic.unsqueeze(1), a] = True


def _keepable_chunk(attention_mask, b: int, hq: int, lo: int, hi: int, n: int,
                    device) -> torch.Tensor:
    """Boolean (B, Hq, C, N) of causally-valid (key <= query) positions for chunk rows [lo:hi]. From
    the additive mask when present (finite == allowed), else lower-triangular. == ``_keepable`` sliced
    to the chunk's query rows."""
    c = hi - lo
    if attention_mask is not None:
        am = attention_mask
        am_c = am[..., :, :n] if am.shape[-2] == 1 else am[..., lo:hi, :n]
        valid = am_c > (torch.finfo(am_c.dtype).min / 2)
        return valid.expand(b, hq, c, n)
    rows = torch.arange(lo, hi, device=device).view(c, 1)
    keys = torch.arange(n, device=device).view(1, n)
    return (keys <= rows)[None, None].expand(b, hq, c, n)


# ---------------------------------------------------------------------------
# The row-chunked eager attention (drop-in for patch_eager)
# ---------------------------------------------------------------------------


# Modified from Hugging Face transformers (Apache-2.0), eager_attention_forward.
@torch.no_grad()
def longctx_eager_attention_forward(module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                                attention_mask, scaling: float, dropout: float = 0.0, **kwargs):
    """Row-chunked drop-in for ``eager_attention_forward`` / ``sparse_eager_attention_forward``. Loops
    query-row chunks of ``_LONGCTX.row_chunk`` rows: per chunk it recomputes the exact scaled logits, the
    library's additive causal mask, and the float32 softmax, then returns the dense output (dense method)
    or the renormalized sparse output ``m_A`` for the active selector's budget-s subset -- so it is
    bit-identical to the un-chunked operator of the held-out loss run, one chunk at a time (peak (B,Hq,chunk,N), not
    (B,Hq,N,N)). Signature matches transformers 5.x exactly."""
    g = module.num_key_value_groups
    key_states = _repeat_kv(key, g)                      # (B, Hq, N, hd)
    value_states = _repeat_kv(value, g)                  # (B, Hq, N, hd)
    b, hq, n, _ = query.shape
    dtype = query.dtype
    device = query.device
    layer_idx = int(module.layer_idx)
    st = _LONGCTX
    sel = st.selector
    rc = max(1, int(st.row_chunk))

    vf = vn_all = heads_bal = None
    if sel != "dense":
        vf = value_states.float()                        # (B, Hq, N, hd), once per call
        if sel in ("mass_vnorm", "balancing", "targeted"):
            vn_all = vf.norm(dim=-1)                      # (B, Hq, N) per-key value norm, once per call
        if sel == "balancing":
            heads_bal = list(range(hq))
        elif sel == "targeted":
            heads_bal = sorted(st.flat_cells.get(layer_idx, set()))

    out_chunks = []
    for lo in range(0, n, rc):
        hi = min(lo + rc, n)
        q_c = query[:, :, lo:hi, :]                       # (B, Hq, C, hd)
        logits_c = torch.matmul(q_c, key_states.transpose(2, 3)) * scaling   # (B, Hq, C, N)
        if attention_mask is not None:
            am = attention_mask
            am_c = am[..., :, :n] if am.shape[-2] == 1 else am[..., lo:hi, :n]
            logits_c = logits_c + am_c
        p_c = torch.nn.functional.softmax(logits_c, dim=-1, dtype=torch.float32).to(dtype)
        del logits_c

        if sel == "dense":
            if st.build_map:
                st.record_dropped_mass_chunk(layer_idx, p_c.float(), lo, n)
            out_chunks.append(torch.matmul(p_c, value_states))               # (B, Hq, C, hd)
            del p_c
            continue

        pf_c = p_c.float()
        del p_c
        keepable_c = _keepable_chunk(attention_mask, b, hq, lo, hi, n, device)
        mu_c = torch.matmul(pf_c, vf)                    # (B, Hq, C, hd) dense output O_i
        if sel == "topmass":
            m_c = _topmass_mask_chunk(pf_c, st.s, keepable_c)
        elif sel == "mass_vnorm":
            m_c = _massvnorm_mask_chunk(pf_c, vn_all, st.s, st.outlier_alpha, keepable_c)
        elif sel in ("balancing", "targeted"):
            m_c = _topmass_mask_chunk(pf_c, st.s, keepable_c)                 # seed = top-mass
            if heads_bal:
                _balancing_chunk_(m_c, pf_c, vf, mu_c, keepable_c, st, heads_bal, lo, vn_all)
        else:
            raise ValueError(f"unknown selector {sel!r}")
        pm = pf_c * m_c
        del pf_c, m_c, keepable_c
        pm = pm / pm.sum(dim=-1, keepdim=True).clamp_min(1e-30)               # forced weights p_j/p(A)
        o_c = torch.matmul(pm, vf)                       # (B, Hq, C, hd) = m_A (paper operator)
        del pm
        st.accum_es_chunk(layer_idx, mu_c, o_c, lo, n)
        out_chunks.append(o_c.to(dtype))
        del mu_c, o_c

    attn_output = torch.cat(out_chunks, dim=2)           # (B, Hq, N, hd)
    attn_output = attn_output.transpose(1, 2).contiguous()   # (B, N, Hq, hd) -- as the original
    return attn_output, None


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _units(methods, budgets) -> List[Tuple[str, int]]:
    """(method, s) units: dense at s=0 (budget-free), topmass / mass_vnorm / targeted at every budget,
    balancing (the decode-time teacher) at min(budgets) only. Unknown method -> ValueError."""
    bmin = min(budgets)
    per_method = {
        "dense": [0],
        "topmass": list(budgets),
        "mass_vnorm": list(budgets),
        "targeted": list(budgets),
        "balancing": [bmin],
    }
    units: List[Tuple[str, int]] = []
    for method in methods:
        if method not in per_method:
            raise ValueError(f"unknown method {method!r}; known methods: {sorted(per_method)}")
        units += [(method, s) for s in per_method[method]]
    return units


@torch.no_grad()
def _build_self_map(model, seqs, dev, row_chunk, seq_len) -> Tuple[Dict[int, Set[int]], int]:
    """Self-derived flat-cell map at the 16k run context: a dense build-map forward over the first
    ``min(8, n_docs)`` documents, recording dropped mass at ``flat_budget`` per (layer,head); a cell is
    flat iff its median dropped mass exceeds ``flat_thresh``. Same rule as measure_loss._build_self_map,
    at the deploy context (row-chunked so it is viable at 16k)."""
    n = min(MAP_DOCS_CAP, len(seqs))
    _LONGCTX.configure(selector="dense", build_map=True, min_ctx=MIN_CTX, flat_budget=FLAT_BUDGET,
                   flat_thresh=FLAT_THRESH, map_stride=MAP_STRIDE, row_chunk=row_chunk, flat_cells={})
    _LONGCTX.reset()
    with patch_eager(model, longctx_eager_attention_forward):
        for ids in seqs[:n]:
            model(input_ids=ids.unsqueeze(0).to(dev), use_cache=False)
    flat = _LONGCTX.self_derived_flat_cells(FLAT_THRESH)
    _LONGCTX.reset()
    _LONGCTX.build_map = False
    print(f"=== self-derived map: {sum(len(v) for v in flat.values())} flat cells from {n} docs "
          f"@ {seq_len} ctx (flat_budget={FLAT_BUDGET}, thresh={FLAT_THRESH}) ===", flush=True)
    return flat, n


def run(model_id: str, out: str, seq_len: int, n_docs: int, budgets, methods: List[str],
        smoke: bool = False, row_chunk: int = 256) -> int:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dev = hub.device()
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    mc = AutoConfig.from_pretrained(model_id, **hub.rev())
    hq = mc.num_attention_heads
    n_layers = mc.num_hidden_layers
    tok = AutoTokenizer.from_pretrained(model_id, **hub.rev())
    model = AutoModelForCausalLM.from_pretrained(
        model_id, **hub.rev(), dtype=dtype, attn_implementation="eager").to(dev).eval()

    seqs = load_wikitext_chunks(tok, seq_len, n_docs)    # first n_docs wikitext chunks at seq_len
    assert len(seqs) >= n_docs, (
        f"wikitext-103 yielded only {len(seqs)} chunk(s) of {seq_len} tokens, but --n-docs={n_docs} "
        f"were requested; the corpus caps at ~{len(seqs)} chunks at this length -- lower --n-docs.")
    budgets = tuple(sorted({int(x) for x in budgets}))
    primary_budget = min(budgets)

    flat_cells, n_map = _build_self_map(model, seqs, dev, row_chunk, seq_len)
    map_source = f"self-map@{seq_len}"
    n_flat = sum(len(v) for v in flat_cells.values())
    n_total = n_layers * hq

    units = _units(methods, budgets)
    print(f"=== long-context loss deploy {model_id}: {len(seqs)}x{seq_len} tok, {n_layers} layers, Hq={hq}, "
          f"methods={methods}, budgets={budgets}, row_chunk={row_chunk}, map={map_source} flat "
          f"{n_flat}/{n_total} ({n_map} docs), dev={dev}/{dtype}, "
          f"job={os.environ.get('SLURM_JOB_ID', 'NA')}{' [SMOKE]' if smoke else ''} ===", flush=True)

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    os.makedirs(out, exist_ok=True)
    ckpt_path = os.path.join(out, "ckpt_loss_long.pkl")
    # results[(method, s, ex)] = {"nll": float, "ntok": int, "cells": {(l,h): [es_sum, es_cnt]}}
    results: Dict[Tuple[str, int, int], dict] = {}
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "rb") as f:
            results = pickle.load(f)
        print(f"=== resumed: {len(results)} (method,budget,example) units done ===", flush=True)
    done = set(results.keys())

    def _save_ckpt():
        tmp = ckpt_path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(results, f)
        os.replace(tmp, ckpt_path)

    with patch_eager(model, longctx_eager_attention_forward):
        for ex, ids in enumerate(seqs):
            for (method, s) in units:
                if (method, s, ex) in done:
                    continue
                budget = s if s > 0 else max(budgets)     # dense: budget irrelevant (returns early)
                _LONGCTX.configure(
                    selector=method, s=budget, min_ctx=MIN_CTX, outlier_alpha=OUTLIER_ALPHA,
                    max_swaps=MAX_SWAPS, pool_c=POOL_C, pool_t=POOL_T, row_chunk=row_chunk,
                    flat_cells=flat_cells, build_map=False, flat_budget=FLAT_BUDGET,
                    flat_thresh=FLAT_THRESH, map_stride=MAP_STRIDE)
                _LONGCTX.reset()
                nll, ntok = _forward_loss(model, ids, dev, MIN_CTX)
                cells: Dict[Tuple[int, int], list] = {}
                for li in _LONGCTX.es_sum:                    # per-head es for this doc (sparse methods)
                    ssum, scnt = _LONGCTX.es_sum[li], _LONGCTX.es_cnt[li]
                    for h in range(ssum.numel()):
                        c = float(scnt[h])
                        if c > 0:
                            cells[(li, int(h))] = [float(ssum[h]), c]
                results[(method, s, ex)] = {"nll": nll, "ntok": ntok, "cells": cells}
                done.add((method, s, ex))
                _save_ckpt()                              # checkpoint per unit (each 16k forward is costly)
                if _STOP["flag"]:
                    print(f"=== signal: checkpointed {len(results)} units; exit {EXIT_REQUEUE} for "
                          f"requeue ===", flush=True)
                    return EXIT_REQUEUE
            print(f"  example {ex} done ({len(results)} units)", flush=True)

    if dev == "cuda":
        print(f"=== peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB ===",
              flush=True)
    report = _aggregate_and_report(model_id, results, flat_cells, n_flat, n_total, len(seqs),
                                   budgets, methods, seq_len, row_chunk, map_source, primary_budget)
    with open(os.path.join(out, "loss_long.json"), "w") as f:
        json.dump(report, f, indent=2)
    _print_summary(report)
    open(os.path.join(out, "DONE"), "w").close()
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return 0


def _aggregate_and_report(model_id, results, flat_cells, n_flat, n_total, n_docs, budgets, methods,
                          seq_len, row_chunk, map_source, primary_budget) -> dict:
    """Pool the per-unit rows into the loss.json schema (report / ppl / recon / per_doc /
    per_cell) so ``analyze_loss.py`` and the loss figures consume it unchanged; report carries the
    extra seq_len / row_chunk / map_source provenance."""
    flat_set = {(li, h) for li, hs in flat_cells.items() for h in hs}
    ppl: Dict[str, Dict[str, dict]] = defaultdict(dict)
    recon: Dict[str, Dict[str, dict]] = defaultdict(dict)
    per_doc: List[dict] = []
    per_cell: List[dict] = []
    seen = sorted({(method, s) for (method, s, _) in results})

    for (method, s) in seen:
        rs = [(ex, results[(method, s, ex)]) for (a, ss, ex) in results if a == method and ss == s]
        nll_sum = sum(r["nll"] for _, r in rs)
        ntok = sum(r["ntok"] for _, r in rs)
        ce = nll_sum / ntok if ntok else float("nan")
        ppl[method][str(s)] = {"nll_sum": nll_sum, "n_tokens": ntok,
                            "ppl": math.exp(ce) if math.isfinite(ce) else float("nan"), "ce": ce}
        for ex, r in rs:
            per_doc.append({"example": ex, "arm": method, "s": s, "nll_sum": r["nll"],
                            "n_tokens": r["ntok"]})
        csum: Dict[Tuple[int, int], float] = defaultdict(float)
        ccnt: Dict[Tuple[int, int], float] = defaultdict(float)
        for _, r in rs:
            for (li, h), (es_s, es_c) in r["cells"].items():
                csum[(li, h)] += es_s
                ccnt[(li, h)] += es_c
        if ccnt:
            tot_s = sum(csum.values())
            tot_c = sum(ccnt.values())
            fs = sum(csum[c] for c in csum if c in flat_set)
            fc = sum(ccnt[c] for c in ccnt if c in flat_set)
            ps = tot_s - fs
            pc = tot_c - fc
            recon[method][str(s)] = {
                "es_mean": tot_s / tot_c if tot_c else float("nan"),
                "es_flat_mean": fs / fc if fc else float("nan"),
                "es_peaked_mean": ps / pc if pc else float("nan"),
                "n_cells": len(ccnt), "n": int(tot_c)}
            for (li, h) in sorted(ccnt):
                per_cell.append({"arm": method, "s": s, "layer": li, "head": h,
                                 "flat": int((li, h) in flat_set),
                                 "es_mean": csum[(li, h)] / ccnt[(li, h)], "n": int(ccnt[(li, h)])})

    verdict = _point_verdict(SimpleNamespace(primary_budget=primary_budget,
                                             go_min_margin_ce=GO_MIN_MARGIN_CE), ppl, recon)
    return {
        "report": {
            "model": model_id, "seq_len": seq_len, "row_chunk": row_chunk, "content": "prose",
            "n_examples": n_docs, "min_ctx": MIN_CTX, "budgets": list(budgets),
            "bal_budgets": [primary_budget], "global_bal_budgets": [primary_budget],
            "arms": list(methods), "cell_map": "", "self_map": True, "map_source": map_source,
            "map_docs": MAP_DOCS_CAP, "map_stride": MAP_STRIDE, "flat_budget": FLAT_BUDGET,
            "flat_thresh": FLAT_THRESH, "n_flat_cells": n_flat, "n_total_cells": n_total,
            "outlier_alpha": OUTLIER_ALPHA, "max_swaps": MAX_SWAPS, "pool_c": POOL_C, "pool_t": POOL_T,
            "primary_budget": primary_budget, "go_min_margin_ce": GO_MIN_MARGIN_CE, "verdict": verdict,
        },
        "ppl": {a: dict(v) for a, v in ppl.items()},
        "recon": {a: dict(v) for a, v in recon.items()},
        "per_doc": per_doc,
        "per_cell": per_cell,
    }


def _print_summary(report: dict) -> None:
    print("\n=== long-context deploy: held-out continuation CE (nats) / ppl at matched budget ===",
          flush=True)
    for method, by_s in report["ppl"].items():
        for s, d in sorted(by_s.items(), key=lambda kv: int(kv[0])):
            rc = report["recon"].get(method, {}).get(s, {})
            esf = rc.get("es_flat_mean", float("nan"))
            print(f"  {method:11s} s={s:>2}  ce={d['ce']:.4f}  ppl={d['ppl']:.3f}  "
                  f"es_flat={esf:.4f}  n_tok={d['n_tokens']}", flush=True)
    rep = report["report"]
    v = rep["verdict"]
    print(f"\n  seq_len={rep['seq_len']} row_chunk={rep['row_chunk']} map={rep['map_source']} "
          f"flat {rep['n_flat_cells']}/{rep['n_total_cells']}", flush=True)
    print(f"POINT VERDICT: {v['call_point']}  dce(targeted-mass, s={v['primary_s']})="
          f"{v['dce_targeted_vs_mass']:.4f}  precondition={v['mechanism_precondition']}  "
          f"(analyze_loss.py computes the document-bootstrap CI verdict)", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--out", required=True, help="output dir for loss_long.json + DONE")
    ap.add_argument("--seq-len", type=int, default=16384, help="held-out continuation context")
    ap.add_argument("--n-docs", type=int, default=12, help="wikitext chunks to score")
    ap.add_argument("--budgets", type=int, nargs="+", default=[8, 16], help="key-budget grid")
    ap.add_argument("--row-chunk", type=int, default=256, help="query rows per attention chunk")
    ap.add_argument("--methods", default="dense,topmass,mass_vnorm,targeted,balancing",
                    help="comma-separated selectors of the held-out loss run to run")
    ap.add_argument("--smoke", action="store_true",
                    help="reproduction control at the 4096-token context of the 7B held-out loss run: --seq-len 4096 "
                         "--n-docs 24")
    hub.add_args(ap)
    args = ap.parse_args(argv)
    hub.configure(args)
    seq_len, n_docs = args.seq_len, args.n_docs
    if args.smoke:
        seq_len, n_docs = 4096, 24
    methods = [a for a in args.methods.split(",") if a]
    return run(args.model, args.out, seq_len, n_docs, tuple(args.budgets), methods,
               smoke=args.smoke, row_chunk=args.row_chunk)


if __name__ == "__main__":
    raise SystemExit(main())
