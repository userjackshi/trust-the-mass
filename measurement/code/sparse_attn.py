"""The sparse-attention forward operator and its selectors, as deployed in the held-out loss runs.

This module makes a frozen transformer run with attention **restricted to a matched budget of
`s` keys per query, per head, per layer**, so we can measure held-out continuation perplexity
(and per-head reconstruction) under each deployable selection rule. It is the operator-faithful
realisation, *inside a live forward pass*, of the paper's forced-weight sparse operator
``m_A = sum_{j in A} (p_j / p(A)) v_j`` -- exactly
the quantity ``metrics.conditional_mean`` computes offline.

Mechanism (verified against transformers 5.12.1). ``Qwen2Attention.forward`` (and Llama/OLMo-2/
Qwen3's) dispatch attention via
``ALL_ATTENTION_FUNCTIONS.get_interface(config._attn_implementation, eager_attention_forward)``.
"eager" is *not* a registered key, so with ``attn_implementation="eager"`` the call resolves the
module-global ``eager_attention_forward`` name **fresh on every forward**. Rebinding that one
symbol (``patch_eager``) therefore intercepts every layer while keeping the library's exact
scaling, additive causal/sliding mask, and float32 softmax -- so the dense run is bit-identical to
the unpatched model (the faithfulness anchor, ``tests/test_sparse_attn.py``), and QK-norm / sliding-window
are handled upstream of the dispatch (no per-family code, unlike the ``capture=rows`` path which
must refuse QK-norm). We never touch ``output_attentions`` (broken in transformers v5), so this is
version-robust.

Selectors (methods), all at matched budget ``s``:
  * ``dense``      -- keep all keys (perplexity ceiling; O == mu, bit-identical to unpatched).
  * ``topmass``    -- keep the ``s`` highest-attention keys (the deployable incumbent).
  * ``mass_vnorm`` -- top-(s-k) mass + top-k value-norm ||v_j|| (the "massive-activations"
                      heuristic; prefill-deployable, needs no mu). k = round(outlier_alpha*s).
  * ``balancing``  -- greedy single swaps from top-mass that most reduce ``es``; reads mu (= the dense output), so it is a decode-time
                      eviction rule / teacher upper bound, not a free prefill selector.
  * ``targeted``   -- ``balancing`` on the map's flat cells, ``topmass`` elsewhere (operationalises
                      the map of Figure 3; dropped_mass_map.csv).

The batched balancing swap is the per-instance vectorised swap of ``best_subset.balancing_subset``
(its swap loop) lifted across all (head x query-row) at once, row-chunked to bound memory.
"""

from __future__ import annotations

import json
import statistics
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Optional, Set, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

# The selector-loss runs' deployed-selector forward masks reuse eviction_rules' pre-registered hyper-parameter rules
# verbatim (imported, never re-derived, so the forward masks and the selector audit's offline subsets agree by
# construction on w(s), page(s), n_sink(s)).
from eviction_rules import quest_page, snapkv_window, streaming_sinks


# ---------------------------------------------------------------------------
# Config + the process-global state the patched attention reads (mirrors measure_heads._STOP)
# ---------------------------------------------------------------------------


@dataclass
class SparseCfg:
    selector: str = "dense"                 # dense | topmass | mass_vnorm | balancing | targeted |
                                            # snapkv | h2o | quest | streaming | tova_cf | h2o_cf |
                                            # hybrid_<base> (base in snapkv|h2o|quest) -- the selector-loss run methods
    s: int = 8                              # key budget per query
    min_ctx: int = 256                      # only rows with query index >= this are *scored* (es/CE)
    outlier_alpha: float = 0.25             # mass_vnorm: k = round(alpha*s) value-norm outliers
    max_swaps: int = 6                      # balancing swap budget
    pool_c: int = 8                         # balancing pool: extra mass keys beyond A* (per row)
    pool_t: int = 8                         # balancing pool: top value-norm keys (per (layer,head))
    row_chunk: int = 1024                   # rows processed per balancing block (memory knob)
    # the selector-loss runs' deployed-selector knobs (mirror eviction_rules / audit_selectors defaults exactly):
    snap_kernel: int = 7                    # SnapKV pooling kernel (stride 1, same padding)
    snap_pool: str = "max"                  # SnapKV pooling mode: "max" (pre-registered) | "avg"
    h2o_recent_frac: float = 0.5            # H2O heavy:recent = 1:1 => r = floor(frac*s) recent keys
    hybrid_base: str = ""                   # hybrid_<base>: base mask (empty => parse from selector)
    flat_cells: Dict[int, Set[int]] = field(default_factory=dict)  # layer -> {flat head idx} (targeted)
    # self-derived flat map (build the map at the *deploy* context from the dense-method forward,
    # instead of reading an external measurement JSON at a different context -- the reconciliatory run):
    build_map: bool = False                 # dense pass records dropped mass instead of scoring
    flat_budget: int = 8                    # budget at which dropped mass defines "flat"
    flat_thresh: float = 0.25               # median dropped mass > this => flat cell
    map_stride: int = 64                    # sample every k-th scored row when building the map


class _SparseState:
    """Singleton holding the active SparseCfg and the per-(layer,head) reconstruction accumulators.
    ``measure_loss`` sets ``cfg`` and calls ``reset()`` before each (method, s) forward, then reads the
    es accumulators after."""

    def __init__(self) -> None:
        self.cfg: Optional[SparseCfg] = None
        self.es_sum: Dict[int, Tensor] = {}     # layer -> (Hq,) running sum of ||mu - m_A|| over scored rows
        self.es_cnt: Dict[int, Tensor] = {}     # layer -> (Hq,) running count
        self.dm: Dict[int, list] = {}           # layer -> [(Hq, R) cpu] dropped-mass samples (map-build)

    def reset(self) -> None:
        self.es_sum = {}
        self.es_cnt = {}
        self.dm = {}

    @torch.no_grad()
    def record_es(self, layer_idx: int, mu: Tensor, O: Tensor, min_ctx: int) -> None:
        """Accumulate per-head es = ||mu - m_A|| over scored rows (query index >= min_ctx)."""
        # mu, O: (B, Hq, N, hd). err over the value dim -> (B, Hq, N).
        err = (mu - O).norm(dim=-1)
        N = err.shape[-1]
        lo = min(min_ctx, N)
        if lo >= N:
            return
        seg = err[:, :, lo:]                                   # (B, Hq, N-lo)
        sums = seg.sum(dim=(0, 2))                             # (Hq,)
        cnt = torch.full_like(sums, float(seg.shape[0] * seg.shape[2]))
        if layer_idx in self.es_sum:
            self.es_sum[layer_idx] += sums
            self.es_cnt[layer_idx] += cnt
        else:
            self.es_sum[layer_idx] = sums.clone()
            self.es_cnt[layer_idx] = cnt.clone()

    def per_cell_es(self) -> Dict[Tuple[int, int], float]:
        """(layer, head) -> mean es over scored rows, for the per-cell held-out-loss read-out."""
        out: Dict[Tuple[int, int], float] = {}
        for li in self.es_sum:
            s, c = self.es_sum[li], self.es_cnt[li]
            for h in range(s.numel()):
                cnt = float(c[h])
                if cnt > 0:
                    out[(li, int(h))] = float(s[h]) / cnt
        return out

    @torch.no_grad()
    def record_dropped_mass(self, layer_idx: int, P: Tensor, cfg: "SparseCfg") -> None:
        """Map-build pass: record dropped mass at ``cfg.flat_budget`` for sampled scored rows, per
        head. Dropped mass = 1 - sum of the top-s attention weights (masked keys are ~0, so the
        top-s over the full key dim picks the s heaviest valid keys)."""
        B, Hq, N, _ = P.shape
        lo = min(cfg.min_ctx, N - 1)
        rows = torch.arange(lo, N, max(1, cfg.map_stride), device=P.device)
        if rows.numel() == 0:
            return
        s = min(cfg.flat_budget, N)
        Pr = P[:, :, rows, :]                                  # (B,Hq,R,N)
        kept = Pr.topk(s, dim=-1).values.sum(-1)               # (B,Hq,R)
        dm = (1.0 - kept).clamp_min(0.0)                       # dropped mass at flat_budget
        self.dm.setdefault(layer_idx, []).append(dm.permute(1, 0, 2).reshape(Hq, -1).cpu())

    def self_derived_flat_cells(self, thresh: float) -> Dict[int, Set[int]]:
        """(layer -> {flat head idx}) from the recorded dropped mass: a head is flat iff its median
        dropped mass over the sampled rows exceeds ``thresh`` (same rule as flat_cells_from_run, but
        computed at the deploy context)."""
        out: Dict[int, Set[int]] = {}
        for li, chunks in self.dm.items():
            allv = torch.cat(chunks, dim=1)                   # (Hq, total_rows)
            med = allv.median(dim=1).values                   # (Hq,)
            flat = {int(h) for h in range(med.numel()) if float(med[h]) > thresh}
            if flat:
                out[li] = flat
        return out


_SPARSE = _SparseState()


# ---------------------------------------------------------------------------
# The patched eager attention (drop-in for transformers' eager_attention_forward)
# ---------------------------------------------------------------------------


def _repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    """GQA expand (== transformers.repeat_kv): (B,Hkv,N,d) -> (B,Hkv*n_rep,N,d); head h reads
    kv-head h // n_rep."""
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


# Modified from Hugging Face transformers (Apache-2.0), eager_attention_forward.
@torch.no_grad()
def sparse_eager_attention_forward(module, query: Tensor, key: Tensor, value: Tensor,
                                attention_mask: Optional[Tensor], scaling: float,
                                dropout: float = 0.0, **kwargs):
    """Drop-in replacement for ``eager_attention_forward``: computes the exact eager softmax P,
    then returns the renormalized sparse output ``m_A`` for the budget-``s`` subset the active
    selector picks (dense -> O == mu, bit-identical). Signature matches transformers 5.x exactly."""
    g = module.num_key_value_groups
    key_states = _repeat_kv(key, g)                           # (B,Hq,N,d)
    value_states = _repeat_kv(value, g)                       # (B,Hq,N,d)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[..., : key_states.shape[-2]]
    P = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)

    cfg = _SPARSE.cfg
    if cfg is None or cfg.selector == "dense":
        if cfg is not None and cfg.build_map:                 # map-build: record dropped mass, run dense
            _SPARSE.record_dropped_mass(int(module.layer_idx), P.float(), cfg)
        # exact eager path: identical to the unpatched model (dropout p=0 in eval is identity)
        attn_output = torch.matmul(P, value_states).transpose(1, 2).contiguous()
        return attn_output, None

    Pf = P.float()
    del attn_weights, P                                       # dead past here; at 7B/4k each NxN
    Vf = value_states.float()                                 # tensor is ~1-2 GB, so free eagerly
    mu = torch.matmul(Pf, Vf)                                 # (B,Hq,N,d) dense output O_i
    keepable = _keepable(attention_mask, Pf)                  # (B,Hq,N,N) bool, key <= query
    # query / key_states are post-RoPE post-QK-norm and (key) GQA-expanded -- the same effective
    # tensors the selector audit captures. Passed as optional kwargs so the held-out loss methods are untouched (they ignore them);
    # only the query-aware Quest mask reads them (the selector-loss runs).
    M = build_selection_mask(Pf, Vf, mu, int(module.layer_idx), cfg, keepable,
                             query=query, key=key_states)
    Pm = Pf * M
    del Pf, M, keepable
    Pm = Pm / Pm.sum(dim=-1, keepdim=True).clamp_min(1e-30)   # forced weights p_j / p(A)
    O = torch.matmul(Pm, Vf)                                  # (B,Hq,N,d) = m_A (paper operator)
    del Pm
    _SPARSE.record_es(int(module.layer_idx), mu, O, cfg.min_ctx)
    attn_output = O.to(query.dtype).transpose(1, 2).contiguous()
    return attn_output, None


def _keepable(attention_mask: Optional[Tensor], P: Tensor) -> Tensor:
    """Boolean (B,Hq,N,N) of causally-valid (key <= query) positions. From the additive mask when
    present (finite entry == allowed), else lower-triangular."""
    B, Hq, N, _ = P.shape
    if attention_mask is not None:
        am = attention_mask[..., :N]
        valid = am > (torch.finfo(am.dtype).min / 2)          # finite (0) == allowed; min == masked
        return valid.expand(B, Hq, N, N)
    tri = torch.tril(torch.ones(N, N, dtype=torch.bool, device=P.device))
    return tri[None, None].expand(B, Hq, N, N)


# ---------------------------------------------------------------------------
# Selectors -> a boolean keep-mask M (B,Hq,N,N); every method masks to `keepable`
# ---------------------------------------------------------------------------


def _scatter_keep(shape, idx: Tensor, device) -> Tensor:
    """Bool mask of `shape` with True at the key indices `idx` (last dim), scattered along dim -1."""
    M = torch.zeros(shape, dtype=torch.bool, device=device)
    M.scatter_(-1, idx, True)
    return M


def _topmass_mask(P: Tensor, s: int, keepable: Tensor) -> Tensor:
    B, Hq, N, _ = P.shape
    s = min(s, N)
    idx = P.topk(s, dim=-1).indices                           # (B,Hq,N,s)
    return _scatter_keep((B, Hq, N, N), idx, P.device) & keepable


def _massvnorm_mask(P: Tensor, V: Tensor, s: int, alpha: float, keepable: Tensor) -> Tensor:
    """top-(s-k) mass UNION top-k value-norm ||v_j|| (query-independent), k = round(alpha*s)."""
    B, Hq, N, _ = P.shape
    s = min(s, N)
    k = max(0, min(int(round(alpha * s)), s - 1))
    if k == 0:
        return _topmass_mask(P, s, keepable)
    massidx = P.topk(s - k, dim=-1).indices                   # (B,Hq,N,s-k)
    Mm = _scatter_keep((B, Hq, N, N), massidx, P.device)
    vn = V.norm(dim=-1)                                        # (B,Hq,N) per-key value norm
    vn_bc = vn[:, :, None, :].expand(B, Hq, N, N).clone()
    vn_bc.masked_fill_(Mm | ~keepable, float("-inf"))         # exclude mass winners & future keys
                                                              # (in place: the clone is private)
    outidx = vn_bc.topk(k, dim=-1).indices                    # (B,Hq,N,k)
    Mv = _scatter_keep((B, Hq, N, N), outidx, P.device)
    return (Mm | Mv) & keepable


def build_selection_mask(P: Tensor, V: Tensor, mu: Tensor, layer_idx: int, cfg: SparseCfg,
                         keepable: Tensor, query: Optional[Tensor] = None,
                         key: Optional[Tensor] = None) -> Tensor:
    """Dispatch to the active selector -> (B,Hq,N,N) bool keep-mask.

    ``query`` / ``key`` (both (B,Hq,N,hd), post-RoPE post-QK-norm, key GQA-expanded) are threaded
    from the forward and read ONLY by the query-aware Quest mask; every other method ignores them, so
    the held-out loss run methods and their tests (which call this with 6 positional args) are unaffected."""
    s = cfg.s
    sel = cfg.selector
    if sel == "topmass":
        return _topmass_mask(P, s, keepable)
    if sel == "mass_vnorm":
        return _massvnorm_mask(P, V, s, cfg.outlier_alpha, keepable)
    if sel in ("balancing", "targeted"):
        M = _topmass_mask(P, s, keepable)                     # seed = top-mass everywhere
        if sel == "targeted":
            heads = sorted(cfg.flat_cells.get(layer_idx, set()))
        else:
            heads = list(range(P.shape[1]))
        if heads:
            _apply_balancing_(M, P, V, mu, layer_idx, cfg, keepable, heads)
        return M
    # -- the selector-loss run deployed-selector methods --------------------------------
    if sel in ("snapkv", "h2o", "quest", "streaming"):
        return _method_mask(sel, P, s, cfg, keepable, query, key)
    if sel == "tova_cf":
        return _seq_evict_mask(P, s, "tova", keepable)
    if sel == "h2o_cf":
        return _seq_evict_mask(P, s, "h2o", keepable, r_recent=int(s * cfg.h2o_recent_frac))
    if sel.startswith("hybrid_"):
        base = cfg.hybrid_base or sel.split("_", 1)[1]        # hybrid_snapkv -> snapkv, ...
        M = _method_mask(base, P, s, cfg, keepable, query, key)  # base subset everywhere
        heads = sorted(cfg.flat_cells.get(layer_idx, set()))    # then balancing on the flat cells
        if heads:
            _apply_balancing_(M, P, V, mu, layer_idx, cfg, keepable, heads)
        return M
    raise ValueError(f"unknown selector {cfg.selector!r}")


def _method_mask(base: str, P: Tensor, s: int, cfg: SparseCfg, keepable: Tensor,
                 query: Optional[Tensor], key: Optional[Tensor]) -> Tensor:
    """The per-query field-method masks (SnapKV / H2O / Quest / StreamingLLM), shared by the plain
    methods and the ``hybrid_<base>`` seed. Each is row-equal to the matching ``eviction_rules`` subset."""
    if base == "snapkv":
        return _snapkv_mask(P, s, cfg.snap_kernel, cfg.snap_pool, keepable)
    if base == "h2o":
        return _h2o_mask(P, s, cfg.h2o_recent_frac, keepable)
    if base == "streaming":
        return _streaming_mask(P, s, keepable)
    if base == "quest":
        if query is None or key is None:
            raise ValueError("quest mask requires the post-RoPE query & key tensors; call "
                             "build_selection_mask(..., query=query, key=key_states) as "
                             "sparse_eager_attention_forward does")
        return _quest_mask(query, key, P, s, quest_page(s), keepable)
    raise ValueError(f"unknown method base {base!r}")


# ---------------------------------------------------------------------------
# the selector-loss run per-query field-method masks -- forward analogues of eviction_rules' subset rules.
# All return (B,Hq,N,N) bool, ANDed with keepable, exactly s keys per row where feasible (|valid|>=s),
# and every row i is set-equal to the corresponding eviction_rules.<name>_subset(P_head, i, s, ...).
# ---------------------------------------------------------------------------


def _snapkv_mask(P: Tensor, s: int, kernel: int, pool: str, keepable: Tensor) -> Tensor:
    """SnapKV (arXiv:2404.14469): window {i-w+1..i} UNION top-(s-w) prefix keys j<=i-w by the pooled
    observation-window column-sum, w = snapkv_window(s) (imported).

    Two edge-behaviours make this row-equal to ``eviction_rules.snapkv_subset`` (not merely the same
    rule) on any random instance:
      (1) Pooling on the PREFIX SLICE ONLY. snapkv_subset pools ``P[start:i+1, :prefix_len]`` (length
          prefix_len), so the same-padding at the prefix's right edge is the pad value, NOT the window
          keys' column-sums. We mask the non-prefix columns (key > i-w) of the windowed column-sum to
          the pad value BEFORE one ``F.{max,avg}_pool1d`` over the key axis: -inf IS PyTorch's implicit
          max-pool padding, and 0 reproduces avg_pool's count_include_pad zero padding, so the pooled
          prefix scores equal snapkv_scores exactly.
      (2) Prefix-length top-k. Max-pool spreads a peak over the whole kernel width, so the pooled
          scores TIE across up to ``kernel`` positions; ``torch.topk``'s tie-break is tensor-length
          dependent (topk over a length-L vector picks different tied indices than over a padded row).
          snapkv_subset does ``topk(scores, n_extra)`` over the exact length-prefix_len vector, so we
          reproduce it with a per-row topk over ``pooled[:, :, i, :prefix_len]`` -- the identical
          input tensor, hence identical indices. (The pooling stays fully vectorised; only this cheap
          top-k loops over rows, the price of bit-exact agreement with the offline audit under ties.)"""
    B, Hq, N, _ = P.shape
    s = min(int(s), N)
    w = snapkv_window(s)
    device = P.device
    idx = torch.arange(N, device=device)
    qi, kj = idx.view(N, 1), idx.view(1, N)
    window = (kj <= qi) & (kj > qi - w)                       # (N,N) last w causal keys [i-w+1..i]
    prefix = (kj <= qi - w)                                   # (N,N) prefix keys j <= i-w
    prefix_bc = prefix.view(1, 1, N, N)
    # windowed column-sum over the last w rows: wsum[.,.,i,j] = sum_{t=max(0,i-w+1)}^{i} P[.,.,t,j]
    CS = P.cumsum(dim=-2)
    wsum = CS.clone()
    if w < N:
        wsum[:, :, w:, :] = CS[:, :, w:, :] - CS[:, :, :N - w, :]
    del CS
    is_max = pool == "max"
    if not is_max and pool != "avg":
        raise ValueError(f"snapkv pool must be 'max' or 'avg', got {pool!r}")
    pad_val = float("-inf") if is_max else 0.0
    masked = wsum.masked_fill(~prefix_bc, pad_val)
    del wsum
    pad = int(kernel) // 2
    x = masked.reshape(B * Hq * N, 1, N)
    if is_max:
        pooled = F.max_pool1d(x, kernel_size=int(kernel), stride=1, padding=pad)
    else:
        pooled = F.avg_pool1d(x, kernel_size=int(kernel), stride=1, padding=pad)
    pooled = pooled.reshape(B, Hq, N, -1)[..., :N]            # prefix scores (non-prefix ignored below)
    heavy = torch.zeros((B, Hq, N, N), dtype=torch.bool, device=device)
    k_heavy = max(0, s - w)                                   # w window keys are always kept; s-w heavy
    if k_heavy > 0:
        for i in range(w, N):                                # rows i<w have no prefix (window == all)
            prefix_len = i - w + 1                            # keys [0 .. i-w]
            n_extra = min(k_heavy, prefix_len)
            if n_extra <= 0:
                continue
            ti = pooled[:, :, i, :prefix_len].topk(n_extra, dim=-1).indices   # exact offline layout
            heavy[:, :, i, :].scatter_(-1, ti, True)
    return (heavy | window.view(1, 1, N, N)) & keepable


def _h2o_mask(P: Tensor, s: int, recent_frac: float, keepable: Tensor) -> Tensor:
    """H2O (arXiv:2306.14048): recent {i-r+1..i} UNION top-(s-r) accumulated column mass
    c_j = sum_{t<=i} P[t,j] over the non-recent prefix j<=i-r, r = floor(recent_frac*s) (default s//2).
    Row-equal to ``eviction_rules.h2o_subset(P.cumsum(0)[i], i, s)``."""
    B, Hq, N, _ = P.shape
    s = min(int(s), N)
    r = max(0, min(int(s * recent_frac), s))
    device = P.device
    idx = torch.arange(N, device=device)
    qi, kj = idx.view(N, 1), idx.view(1, N)
    recent = (kj <= qi) & (kj > qi - r)                       # last r causal keys [i-r+1..i]
    prefix = (kj <= qi - r)                                   # non-recent prefix keys j <= i-r
    k_heavy = max(0, s - r)
    if k_heavy > 0:
        colmass = P.cumsum(dim=-2)                            # colmass[.,.,i,j] = sum_{t<=i} P[.,.,t,j]
        scored = colmass.masked_fill(~prefix.view(1, 1, N, N), float("-inf"))
        heavy_idx = scored.topk(min(k_heavy, N), dim=-1).indices
        heavy = _scatter_keep((B, Hq, N, N), heavy_idx, device)
    else:
        heavy = torch.zeros((B, Hq, N, N), dtype=torch.bool, device=device)
    return (heavy | recent.view(1, 1, N, N)) & keepable


def _streaming_mask(P: Tensor, s: int, keepable: Tensor) -> Tensor:
    """StreamingLLM (arXiv:2309.17453): sinks {0..n_sink-1} UNION recency {i-(s-n_sink)+1..i},
    n_sink = streaming_sinks(s) (imported). The mass-free positional control; row-equal to
    ``eviction_rules.streaming_subset(i, s)`` for scored rows (i+1 > n_sink)."""
    B, Hq, N, _ = P.shape
    s = min(int(s), N)
    n_sink = streaming_sinks(s)
    n_rec = s - n_sink
    device = P.device
    idx = torch.arange(N, device=device)
    qi, kj = idx.view(N, 1), idx.view(1, N)
    sinks = (kj < n_sink)                                     # {0..n_sink-1}
    recent = (kj <= qi) & (kj > qi - n_rec) if n_rec > 0 else torch.zeros(N, N, dtype=torch.bool,
                                                                          device=device)
    return (sinks | recent).view(1, 1, N, N) & keepable


def _quest_mask(query: Tensor, key: Tensor, P: Tensor, s: int, page: int, keepable: Tensor) -> Tensor:
    """Quest (arXiv:2406.10774): page = quest_page(s) (imported); per-page corner-bound score
    sum_d max(q_d*min_d, q_d*max_d) over each page's key box; the page holding i is always selected;
    top-(n_sel-1) earlier full pages by score, one topped-up page when i's page is causally truncated;
    trimmed to exactly s by the per-key logit -- reproduced by P[i,j] (softmax is strictly monotone in
    the logit within a row, so top-k by P == top-k by q.k). Row-equal to ``eviction_rules.quest_subset``.

    Fully vectorised over rows: pages tile the key axis on a FIXED grid, so all pages strictly before
    i's page are full and causal (box == the offline causal box); i's own page is force-selected and
    the topped-up page is the next-ranked earlier page -- exactly the offline order. The corner bound
    uses the identity max(q_d*min_d, q_d*max_d) = relu(q_d)*max_d + min(q_d,0)*min_d, so page scores
    are two batched matmuls instead of an (N,n_pages,hd) materialisation."""
    B, Hq, N, hd = key.shape
    s = min(int(s), N)
    page = int(page)
    device = P.device
    q = query.float()
    K = key.float()
    n_pages = (N + page - 1) // page
    padlen = n_pages * page - N
    if padlen > 0:                                            # pad the last page (+/-inf: no effect)
        Kmin = torch.cat([K, torch.full((B, Hq, padlen, hd), float("inf"), device=device)], dim=2)
        Kmax = torch.cat([K, torch.full((B, Hq, padlen, hd), float("-inf"), device=device)], dim=2)
    else:
        Kmin = Kmax = K
    boxmin = Kmin.view(B, Hq, n_pages, page, hd).min(dim=3).values      # (B,Hq,n_pages,hd)
    boxmax = Kmax.view(B, Hq, n_pages, page, hd).max(dim=3).values
    qpos, qneg = q.clamp_min(0.0), q.clamp_max(0.0)
    page_scores = (torch.matmul(qpos, boxmax.transpose(-1, -2))
                   + torch.matmul(qneg, boxmin.transpose(-1, -2)))       # (B,Hq,N,n_pages)
    idx = torch.arange(N, device=device)
    page_of_i = idx // page                                              # (N,)
    n_sel = max(1, s // page)
    pg_ax = torch.arange(n_pages, device=device).view(1, 1, 1, n_pages)
    poi = page_of_i.view(1, 1, N, 1)
    cand = page_scores.masked_fill(pg_ax >= poi, float("-inf"))          # rank only earlier full pages
    k_top = min(n_sel, n_pages)
    top_scores, top_pages = cand.topk(k_top, dim=-1)                     # (B,Hq,N,k_top)
    topup = (idx % page) != (page - 1)                                   # i's page causally truncated
    k_other = (n_sel - 1) + topup.long()                                # (N,) in {n_sel-1, n_sel}
    sel_page = torch.zeros((B, Hq, N, n_pages), dtype=torch.bool, device=device)
    sel_page.scatter_(-1, poi.expand(B, Hq, N, 1), True)                 # force i's page
    for rank in range(k_top):
        active = (rank < k_other).view(1, 1, N) & torch.isfinite(top_scores[..., rank])
        sel_page.scatter_(-1, top_pages[..., rank:rank + 1],
                          active.unsqueeze(-1) | sel_page.gather(-1, top_pages[..., rank:rank + 1]))
    C = sel_page[..., idx // page] & keepable                           # keys of selected pages, causal
    scored = P.masked_fill(~C, float("-inf"))
    keep_idx = scored.topk(min(s, N), dim=-1).indices
    return _scatter_keep((B, Hq, N, N), keep_idx, device) & C


@torch.no_grad()
def _seq_evict_mask(P: Tensor, s: int, rule: str, keepable: Tensor,
                    r_recent: Optional[int] = None) -> Tensor:
    """Cache-faithful sequential eviction -- the forward analogue of ``eviction_rules.sequential_evict``
    (TOVA arXiv:2401.06104 / H2O arXiv:2306.14048). Row ``t`` of the mask = the survivor set that a
    query at position ``t`` attends to under the eviction rule, so the whole (B,Hq,N,N) mask pins the
    same "one kept set serves each query" reading the selector audit records offline.

    Batched across (B,Hq) with tensor state (an ``alive`` bool cache + an H2O accumulator); the ONLY
    python loop is over the query axis ``t`` (unavoidable -- eviction is causal-sequential). At step t
    key t is inserted; once the cache exceeds s one key is evicted:
      rule='tova': argmin of the RAW current row P[t, alive] (no recency protection);
      rule='h2o':  acc += the survivor-renormalised row t (exact per the softmax-restriction identity),
                   evict argmin acc among survivors EXCLUDING the r most recent (r = r_recent, def s//2).
    Ties break to the lowest key index (argmin), matching sequential_evict's ascending-survivor argmin.
    """
    B, Hq, N, _ = P.shape
    s = int(s)
    r = (s // 2 if r_recent is None else int(r_recent)) if rule == "h2o" else 0
    device = P.device
    Pf = P.float()
    alive = torch.zeros(B, Hq, N, dtype=torch.bool, device=device)
    acc = torch.zeros(B, Hq, N, dtype=torch.float32, device=device) if rule == "h2o" else None
    M = torch.zeros(B, Hq, N, N, dtype=torch.bool, device=device)
    tiny = torch.finfo(torch.float32).tiny
    for t in range(N):
        alive[:, :, t] = True                                          # insert key t
        if rule == "h2o":
            row = Pf[:, :, t, :].masked_fill(~alive, 0.0)              # survivor-renormalised row t
            acc += row / row.sum(dim=-1, keepdim=True).clamp_min(tiny)
        if t >= s:                                                     # cache is s+1 -> evict one
            if rule == "tova":
                scores = Pf[:, :, t, :].masked_fill(~alive, float("inf"))
            else:
                scores = acc.masked_fill(~alive, float("inf"))
                if r > 0:                                             # protect r most recent survivors
                    rcum = alive.flip(-1).to(torch.int32).cumsum(-1).flip(-1)  # #alive at index >= j
                    scores = scores.masked_fill(alive & (rcum <= r), float("inf"))
            evict = scores.argmin(dim=-1, keepdim=True)               # (B,Hq,1) lowest-index min
            alive.scatter_(-1, evict, False)
        M[:, :, t, :] = alive
    return M & keepable


# ---------------------------------------------------------------------------
# Batched balancing swap
# ---------------------------------------------------------------------------


@torch.no_grad()
def _apply_balancing_(M: Tensor, P: Tensor, V: Tensor, mu: Tensor, layer_idx: int, cfg: SparseCfg,
                      keepable: Tensor, heads) -> None:
    """In-place: overwrite the keep-mask rows of the given heads with the balancing subset, for
    every query row where sparsification is active (query index >= s). Mirrors the per-instance
    swap of best_subset.balancing_subset (its (remove kept r x add candidate c) grid and es
    objective) batched across all such (head, row), row-chunked to bound the (R,s,P,d) transient."""
    B, Hq, N, d = V.shape
    s = min(cfg.s, N)
    if s >= N:
        return
    device = V.device
    # rows to (re)compute: (b, h, i) with h in `heads` and i >= s (below that, all valid keys kept).
    hrows = torch.tensor(heads, device=device, dtype=torch.long)
    iota = torch.arange(N, device=device)
    irows = iota[iota >= s]                                    # (Ni,)
    if irows.numel() == 0:
        return
    bb = torch.arange(B, device=device)
    b_idx = bb.view(B, 1, 1).expand(B, hrows.numel(), irows.numel()).reshape(-1)
    h_idx = hrows.view(1, -1, 1).expand(B, hrows.numel(), irows.numel()).reshape(-1)
    i_idx = irows.view(1, 1, -1).expand(B, hrows.numel(), irows.numel()).reshape(-1)
    R = b_idx.numel()

    vn_all = V.norm(dim=-1)                                    # (B,Hq,N) per (b,h) value norms
    pool_m = s + cfg.pool_c                                    # mass keys in the pool (per row)
    for lo in range(0, R, cfg.row_chunk):
        hi = min(lo + cfg.row_chunk, R)
        bc, hc, ic = b_idx[lo:hi], h_idx[lo:hi], i_idx[lo:hi]  # (RC,)
        RC = bc.numel()
        Pr = P[bc, hc, ic, :]                                  # (RC,N) attention row
        keep_r = keepable[bc, hc, ic, :]                       # (RC,N) causal-valid
        Pr = Pr.masked_fill(~keep_r, 0.0)
        muc = mu[bc, hc, ic, :]                                # (RC,d)

        A = Pr.topk(s, dim=-1).indices                         # (RC,s) seed = top-mass
        massidx = Pr.topk(min(pool_m, N), dim=-1).indices      # (RC,pool_m) mass part of the pool
        vnr = vn_all[bc, hc, :].masked_fill(~keep_r, float("-inf"))
        devidx = vnr.topk(min(cfg.pool_t, N), dim=-1).indices  # (RC,pool_t) high value-norm part
        comb = torch.cat([massidx, devidx], dim=-1)            # (RC,Pc) candidate pool (dups ok)
        Pc = comb.shape[-1]

        # gather value vectors and masses for the kept set and the pool
        bh_b = bc[:, None]                                     # (RC,1) advanced-index helpers
        bh_h = hc[:, None]
        Va = V[bh_b, bh_h, A, :]                               # (RC,s,d)
        Vp = V[bh_b, bh_h, comb, :]                            # (RC,Pc,d)
        pa = Pr.gather(1, A)                                   # (RC,s)
        pp = Pr.gather(1, comb)                                # (RC,Pc)

        best_e = (muc - (pa.unsqueeze(-1) * Va).sum(1) / pa.sum(1, keepdim=True).clamp_min(1e-30)
                  ).norm(dim=-1)                               # (RC,)
        active = torch.ones(RC, dtype=torch.bool, device=device)
        for _ in range(cfg.max_swaps):
            if not bool(active.any()):
                break
            in_A = (comb.unsqueeze(-1) == A.unsqueeze(1)).any(-1)   # (RC,Pc) candidate already kept?
            Sv = (pa.unsqueeze(-1) * Va).sum(1)                # (RC,d)
            Sp = pa.sum(1)                                     # (RC,)
            Sv_rm = Sv.unsqueeze(1) - pa.unsqueeze(-1) * Va    # (RC,s,d) remove each kept key
            Sp_rm = Sp.unsqueeze(1) - pa                       # (RC,s)
            Sv_new = Sv_rm.unsqueeze(2) + (pp.unsqueeze(-1) * Vp).unsqueeze(1)   # (RC,s,Pc,d)
            Sp_new = Sp_rm.unsqueeze(2) + pp.unsqueeze(1)      # (RC,s,Pc)
            e_new = (muc.view(RC, 1, 1, d) - Sv_new / Sp_new.clamp_min(1e-30).unsqueeze(-1)
                     ).norm(dim=-1)                            # (RC,s,Pc)
            e_new = e_new.masked_fill(in_A.unsqueeze(1), float("inf"))  # can't add a kept key
            flat = e_new.view(RC, -1).argmin(dim=-1)           # (RC,)
            rr = flat // Pc                                    # kept slot to remove
            cc = flat % Pc                                     # pool slot to add
            e_best = e_new.view(RC, -1).gather(1, flat.unsqueeze(1)).squeeze(1)  # (RC,)
            improve = active & (e_best < best_e - 1e-9)
            if bool(improve.any()):
                ri = improve.nonzero(as_tuple=False).flatten()
                A[ri, rr[ri]] = comb[ri, cc[ri]]
                pa[ri, rr[ri]] = pp[ri, cc[ri]]
                Va[ri, rr[ri], :] = Vp[ri, cc[ri], :]
                best_e[ri] = e_best[ri]
            active = active & improve                          # freeze 1-swap-stable rows
            if not bool(active.any()):
                break
        # scatter the final subset back into M (overwrite the top-mass seed for these rows)
        M[bc, hc, ic, :] = False
        M[bc.unsqueeze(1), hc.unsqueeze(1), ic.unsqueeze(1), A] = True


# ---------------------------------------------------------------------------
# Single-row operator (test seam) + the flat-cell map + the patch context manager
# ---------------------------------------------------------------------------


def sparse_row_output(p_row: Tensor, V: Tensor, keep_idx: Tensor) -> Tensor:
    """The paper operator for one query row and a chosen key set: m_A = sum_{j in A}(p_j/p(A)) v_j.
    Pins that the forward's masked-renormalise equals ``metrics.conditional_mean`` (test seam)."""
    mask = torch.zeros(p_row.shape[-1], dtype=torch.bool, device=p_row.device)
    mask[keep_idx] = True
    pm = p_row * mask
    pm = pm / pm.sum().clamp_min(1e-30)
    return (pm.unsqueeze(-1) * V).sum(0)


def flat_cells_from_run(run: dict, budget: int, thresh: float) -> Dict[int, Set[int]]:
    """From a measurement run ({report, records}, e.g. a 3-document run), the flat cells of the map (Figure 3):
    (layer, head) with median dropped_mass at ``budget`` above ``thresh`` (same rule as
    fig_dropped_mass / dropped_mass_map.csv's frac_cells_headroom). -> {layer: {flat head idx}}."""
    by_cell: Dict[Tuple[int, int], list] = {}
    for r in run.get("records", []):
        if int(r.get("s", -1)) != int(budget):
            continue
        key = (int(r["layer"]), int(r["head"]))
        by_cell.setdefault(key, []).append(float(r["dropped_mass"]))
    flat: Dict[int, Set[int]] = {}
    for (li, h), vals in by_cell.items():
        if statistics.median(vals) > thresh:
            flat.setdefault(li, set()).add(h)
    return flat


def flat_cells_from_json(path: str, budget: int, thresh: float) -> Dict[int, Set[int]]:
    with open(path) as f:
        return flat_cells_from_run(json.load(f), budget, thresh)


def _attention_modules(model):
    """The self-attention submodules (they carry ``num_key_value_groups`` and ``layer_idx``)."""
    return [m for m in model.modules()
            if hasattr(m, "num_key_value_groups") and hasattr(m, "layer_idx")]


@contextmanager
def patch_eager(model, fn=sparse_eager_attention_forward):
    """Rebind the module-global ``eager_attention_forward`` in every modeling module the model's
    attention layers live in (qwen2 / llama / olmo2 / qwen3, ...) to ``fn``, restoring on exit.
    Requires the model to have been loaded with ``attn_implementation="eager"`` so the dispatch falls
    back to that global. Idempotent and per-family; ``_SPARSE.cfg`` selects the behaviour per forward.
    ``fn`` defaults to the held-out-loss / selector-loss prefill operator; the decoding task passes its decode-time eviction forward (the
    generalisation is why patch_eager takes ``fn``), leaving every existing caller unchanged."""
    modnames = set()
    for attn in _attention_modules(model):
        mod = sys.modules.get(type(attn).__module__)
        if mod is not None and hasattr(mod, "eager_attention_forward"):
            modnames.add(mod.__name__)
    if not modnames:
        raise RuntimeError("no modeling module with eager_attention_forward found; "
                           "load the model with attn_implementation='eager'")
    saved = {}
    try:
        for name in modnames:
            mod = sys.modules[name]
            saved[name] = mod.eager_attention_forward
            mod.eager_attention_forward = fn
        yield
    finally:
        for name, fn_orig in saved.items():
            sys.modules[name].eager_attention_forward = fn_orig


__all__ = [
    "SparseCfg", "sparse_eager_attention_forward", "build_selection_mask", "sparse_row_output",
    "flat_cells_from_run", "flat_cells_from_json", "patch_eager", "_SPARSE",
    "_method_mask", "_snapkv_mask", "_h2o_mask", "_quest_mask", "_streaming_mask",
    "_seq_evict_mask", "_apply_balancing_",
]
