"""The decoding task -- decode-time virtual-eviction engine (App. C "Causal eviction", Table 8).

The selector audit and the selector-loss run scored the field's KV-eviction methods *offline* (per captured attention row) and
*in a single dense forward*. The decoding task closes the loop: it runs **real autoregressive generation** with the
eviction rule applied **step by step at decode time**, so the paper's O(N) dropped-mass criterion is
finally read at the level a practitioner sees -- task accuracy (passkey retrieval, LongBench QA /
summarisation) under a matched KV budget ``s``.

MECHANISM (verified against transformers 5.12.1; the same dispatch anchor as ``sparse_attn``).
  ``{Qwen2,Llama,Olmo2,Qwen3}Attention.forward`` applies RoPE + QK-norm, calls
  ``past_key_values.update(key, value)`` -- so the DynamicCache stores **post-RoPE / post-QK-norm**
  keys -- and then dispatches attention through the module-global ``eager_attention_forward`` (because
  "eager" is not a registered interface key). ``sparse_attn.patch_eager(model, fn=...)`` rebinds that
  symbol; the decoding task passes ``decode_eager_attention_forward`` through patch_eager's ``fn`` argument.

  Eviction is **virtual**: the physical DynamicCache keeps growing (every key ever seen stays
  resident, so ``cache_position`` -> RoPE -> absolute positions are exactly the un-evicted model's),
  and a per-(layer, query-head) boolean ``alive`` cache marks which keys the head is *allowed* to
  attend. A dead key's pre-softmax logit is set to ``-inf``; by the softmax-restriction identity
  (``eviction_rules`` docstring: ``p_j / sum_{k in A} p_k = softmax(l|_A)_j``) the resulting row is
  EXACTLY the attention the model would produce attending only to the survivors -- no re-forward, no
  approximation. This is the SAME operator ``_seq_evict_mask`` pins offline, now driven online.

  Memory note: because eviction is virtual and per query-head, the decoding task measures the
  *accuracy* of each eviction rule at budget ``s`` but does NOT itself realise the memory saving (the
  cache is full-width; GQA query-heads sharing a kv-head may keep different survivors). ``quest`` is
  additionally flagged: it does no eviction at all (per-step page re-selection over the full resident
  cache), so its attention budget is ``s`` but its memory is unbounded.

PREFILL vs DECODE.
  * PREFILL (the first forward for a layer; ``Nq == Nkv == prompt length``): output is DENSE attention
    (no masking during prefill -- the prompt is read in full). At the end of the prefill forward each
    (layer, head) is compressed to ``s`` survivors by the method's rule evaluated at the final prompt row
    (top-mass / H2O accumulated column mass / SnapKV pooled window / balancing on flat cells).
  * DECODE (``Nq == 1``): the new key is always alive on arrival; the query attends over
    ``survivors u {new key}`` (s+1 residents), THEN one key is evicted back to ``s`` by the method rule.
    ``s == 0`` disables eviction (the dense ceiling method; bit-identical to the unpatched model).

METHOD RULES.
  * ``topmass_evict`` -- evict argmin of the current renormalised attention row over the survivors.
    This is *exactly* TOVA cache-faithful (``_seq_evict_mask(..., 'tova')``) run online -- ONE method, as
    the paper states (TOVA per-query == top-mass).
  * ``h2o``           -- accumulate the survivor-renormalised row into a per-key score; evict argmin of
    that score among survivors EXCLUDING the ``r = floor(s/2)`` most-recent survivors (heavy:recent =
    1:1). Reproduces ``_seq_evict_mask(..., 'h2o')`` / ``sequential_evict('h2o')`` step for step.
  * ``snapkv_r``      -- running SnapKV, the pre-registered minimal decode extension: pool (kernel 7,
    max) the summed attention of the last ``w = snapkv_window(s)`` rows; evict argmin pooled score
    among keys OUTSIDE the ``w`` most-recent (the SnapKV observation/protection window).
  * ``quest``         -- per-step page re-selection over the FULL resident cache by the per-dim
    corner bound (``sum_d max(q_d*min_d, q_d*max_d)``), trimmed to exactly ``s`` keys by the exact
    logit; NO eviction (memory unbounded -- flagged above).
  * ``targeted_bal``  -- flat cells (from a task-context self-map): drop the resident that minimises
    ``es = ||mu_res - m||`` w.r.t. ``mu_res`` = the renormalised attention output over the s+1
    residents at the current step (a deployable decode rule; mu over already-evicted keys is gone and
    we say so). Non-flat cells: ``topmass_evict``. Prefill compresses flat cells with the balancing
    selector (``best_subset.balancing_subset``) and non-flat cells with top-mass.

Everything is greedy/deterministic. State is keyed by ``module.layer_idx`` and reset per example.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

import torch
import torch.nn.functional as F
from torch import Tensor

# Pre-registered hyper-parameter rules -- imported verbatim from the selector audit's selector library so the
# decode rules and the offline audit agree by construction on w(s), page(s), n_sink(s).
from eviction_rules import quest_page, snapkv_window
# The tested balancing swap (single-instance) for the targeted_bal prefill compression of flat cells,
# and the patch context manager. We IMPORT (never edit) these run-stable modules.
from best_subset import balancing_subset
from sparse_attn import patch_eager

METHODS = ("topmass_evict", "h2o", "snapkv_r", "quest", "targeted_bal")
_EVICTS = {"topmass_evict", "h2o", "snapkv_r", "targeted_bal"}   # methods that persistently evict
_ALIAS = {"snapkv": "snapkv_r", "tova": "topmass_evict", "tova_cf": "topmass_evict"}


def _norm_method(method: str) -> str:
    return _ALIAS.get(method, method)


# ---------------------------------------------------------------------------
# GQA expand (== transformers.repeat_kv); local copy so this module is self-contained.
# ---------------------------------------------------------------------------


def _repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


# ---------------------------------------------------------------------------
# Pure eviction-index rules over (B, Hq, T) state -- the testable seam.
# Each returns a (B, Hq) LongTensor of the key index to evict; ties -> lowest index (argmin), matching
# ``_seq_evict_mask`` / ``sequential_evict``'s ascending-survivor argmin.
# ---------------------------------------------------------------------------


def _recent_cumcount(alive: Tensor) -> Tensor:
    """Number of alive keys at index >= j (per B,Hq). The r (or w) highest-index survivors are those
    with cumcount <= r -- the recency-protection primitive of ``_seq_evict_mask``."""
    return alive.flip(-1).to(torch.int32).cumsum(-1).flip(-1)


def evict_topmass_idx(p_row: Tensor, alive: Tensor) -> Tensor:
    """TOVA cache-faithful: evict argmin of the current renormalised row over survivors."""
    return p_row.masked_fill(~alive, float("inf")).argmin(dim=-1)


def evict_h2o_idx(acc: Tensor, alive: Tensor, r: int) -> Tensor:
    """H2O: evict argmin accumulated score among survivors, protecting the ``r`` most recent."""
    scores = acc.masked_fill(~alive, float("inf"))
    if r > 0:
        scores = scores.masked_fill(alive & (_recent_cumcount(alive) <= r), float("inf"))
    return scores.argmin(dim=-1)


def evict_snapkv_idx(pooled: Tensor, alive: Tensor, w: int) -> Tensor:
    """SnapKV-R: evict argmin pooled score among survivors OUTSIDE the ``w`` most-recent window.
    If every survivor is inside the window (cache <= w) fall back to argmin over all survivors."""
    window = alive & (_recent_cumcount(alive) <= max(1, int(w)))
    prefix = alive & ~window
    scores = pooled.masked_fill(~prefix, float("inf"))
    # rows with no prefix survivor would be all-inf -> argmin gives index 0; guard by falling back.
    no_prefix = ~prefix.any(dim=-1)                                     # (B,Hq)
    fallback = pooled.masked_fill(~alive, float("inf")).argmin(dim=-1)
    return torch.where(no_prefix, fallback, scores.argmin(dim=-1))


def evict_targeted_idx(p_row: Tensor, Vf: Tensor, alive: Tensor, mu_res: Tensor,
                       flat_mask: Tensor) -> Tensor:
    """targeted_bal: for flat heads drop the resident minimising ``es = ||mu_res - m_drop||`` where
    ``m_drop`` renormalises over the other residents (mu_res is the current renormalised output over
    the s+1 residents); for non-flat heads use ``topmass_evict``. Vectorised over the key axis (dead
    keys -> +inf, never dropped). ``p_row`` (B,Hq,T) f32 survivor-renormalised weights, ``Vf``
    (B,Hq,T,hd) f32 values, ``mu_res`` (B,Hq,hd) f32, ``flat_mask`` (B,Hq) bool."""
    Sp = p_row.sum(dim=-1, keepdim=True)                               # (B,Hq,1) ~ 1.0
    Sv = (p_row.unsqueeze(-1) * Vf).sum(dim=-2)                        # (B,Hq,hd) = mu_res * Sp
    Sp_j = (Sp - p_row).clamp_min(1e-30)                              # (B,Hq,T) mass after dropping j
    Sv_j = Sv.unsqueeze(-2) - p_row.unsqueeze(-1) * Vf                # (B,Hq,T,hd)
    m_j = Sv_j / Sp_j.unsqueeze(-1)                                    # (B,Hq,T,hd) mean without j
    es_j = (mu_res.unsqueeze(-2) - m_j).norm(dim=-1)                  # (B,Hq,T)
    drop_flat = es_j.masked_fill(~alive, float("inf")).argmin(dim=-1)
    drop_peak = p_row.masked_fill(~alive, float("inf")).argmin(dim=-1)
    return torch.where(flat_mask, drop_flat, drop_peak)


def _snapkv_pooled(wsum: Tensor, prefix: Tensor, kernel: int, pool: str) -> Tensor:
    """Pool (kernel, stride 1, same padding) the windowed column-sum over the key axis, with the
    non-prefix columns set to the pad value first (so the pad at the prefix edge is the pad value, not
    a window key's mass -- the exactness edge-case of ``_snapkv_mask``). ``wsum`` (B,Hq,T)."""
    is_max = pool == "max"
    if not is_max and pool != "avg":
        raise ValueError(f"snapkv pool must be 'max' or 'avg', got {pool!r}")
    pad_val = float("-inf") if is_max else 0.0
    B, Hq, T = wsum.shape
    masked = wsum.masked_fill(~prefix, pad_val).reshape(B * Hq, 1, T)
    pad = int(kernel) // 2
    if is_max:
        pooled = F.max_pool1d(masked, kernel_size=int(kernel), stride=1, padding=pad)
    else:
        pooled = F.avg_pool1d(masked, kernel_size=int(kernel), stride=1, padding=pad)
    return pooled.reshape(B, Hq, -1)[..., :T]


def quest_decode_mask(query: Tensor, key: Tensor, s: int, page: int) -> Tensor:
    """Per-step Quest key selection for a single decode query (Nq == 1) over the FULL resident cache.
    ``query`` (B,Hq,1,hd), ``key`` (B,Hq,T,hd) post-RoPE/post-QK-norm (GQA-expanded). Returns a
    (B,Hq,T) bool mask of the <= s selected keys. The page holding the current position (the last
    page) is always selected; the top ``s//page - 1`` other pages by the per-dim corner bound join it;
    the union is trimmed to exactly ``s`` by the exact logit q.k (softmax is monotone in the logit).
    At decode the query IS the last position, so every page is causal -- no truncation top-up."""
    B, Hq, T, hd = key.shape
    s = min(int(s), T)
    page = int(page)
    device = key.device
    q = query.float().squeeze(-2)                                     # (B,Hq,hd)
    K = key.float()
    n_pages = (T + page - 1) // page
    padlen = n_pages * page - T
    if padlen > 0:
        Kmin = torch.cat([K, torch.full((B, Hq, padlen, hd), float("inf"), device=device)], dim=2)
        Kmax = torch.cat([K, torch.full((B, Hq, padlen, hd), float("-inf"), device=device)], dim=2)
    else:
        Kmin = Kmax = K
    boxmin = Kmin.view(B, Hq, n_pages, page, hd).min(dim=3).values     # (B,Hq,n_pages,hd)
    boxmax = Kmax.view(B, Hq, n_pages, page, hd).max(dim=3).values
    qpos, qneg = q.clamp_min(0.0).unsqueeze(-2), q.clamp_max(0.0).unsqueeze(-2)   # (B,Hq,1,hd)
    page_scores = (torch.matmul(qpos, boxmax.transpose(-1, -2))
                   + torch.matmul(qneg, boxmin.transpose(-1, -2))).squeeze(-2)    # (B,Hq,n_pages)
    page_of_i = n_pages - 1
    n_sel = max(1, s // page)
    page_scores[..., page_of_i] = float("inf")                        # force the current page in
    k_top = min(n_sel, n_pages)
    sel_pages = page_scores.topk(k_top, dim=-1).indices               # (B,Hq,k_top)
    sel_page = torch.zeros((B, Hq, n_pages), dtype=torch.bool, device=device)
    sel_page.scatter_(-1, sel_pages, True)
    key_page = (torch.arange(T, device=device) // page)               # (T,)
    sel_key = sel_page[..., key_page]                                 # (B,Hq,T) keys of selected pages
    logit = (K * q.unsqueeze(-2)).sum(-1)                             # (B,Hq,T) exact logit q.k
    scored = logit.masked_fill(~sel_key, float("-inf"))
    keep = scored.topk(s, dim=-1).indices                            # exactly s (top selected keys)
    out = torch.zeros((B, Hq, T), dtype=torch.bool, device=device)
    out.scatter_(-1, keep, True)
    return out & sel_key                                              # drop any -inf top-ups


# ---------------------------------------------------------------------------
# Per-layer eviction state
# ---------------------------------------------------------------------------


@dataclass
class EvictState:
    """Per-layer decode state: the growing ``alive`` cache + the method accumulators. Created at the
    layer's prefill forward, mutated at each decode forward, reset per example by ``_DECODE.reset()``."""
    method: str
    s: int
    B: int
    Hq: int
    r: int = 0                                       # h2o recency protection
    w: int = 1                                        # snapkv window
    page: int = 2                                     # quest page size
    kernel: int = 7
    pool: str = "max"
    flat_heads: Optional[Tensor] = None              # (Hq,) bool, targeted_bal flat cells this layer
    initialized: bool = False
    count: int = 0                                    # #alive per cell (uniform across cells)
    alive: Optional[Tensor] = None                   # (B,Hq,T) bool, monotone
    acc: Optional[Tensor] = None                     # (B,Hq,T) f32, h2o accumulator
    buffer: Optional[Tensor] = None                  # (B,Hq,w,T) f32, snapkv-R last-w-rows attention

    @property
    def evicts(self) -> bool:
        return self.s > 0 and self.method in _EVICTS

    # -- prefill --------------------------------------------------------------

    @torch.no_grad()
    def prefill_compress(self, P: Tensor, Vf: Tensor, out_last: Tensor) -> None:
        """Compress each (layer, head) from the dense prefill to ``s`` survivors by the method rule at the
        final prompt row. ``P`` (B,Hq,L,L) f32 dense attention, ``Vf`` (B,Hq,L,hd) f32 values,
        ``out_last`` (B,Hq,hd) f32 dense output at the final row (= mu for targeted_bal)."""
        B, Hq, L, _ = P.shape
        device = P.device
        self.count = min(self.s, L) if self.s > 0 else L
        if self.s == 0 or self.method == "quest" or L <= self.s:
            # dense ceiling, quest (no eviction), or prompt already within budget -> keep everything.
            self.alive = torch.ones((B, Hq, L), dtype=torch.bool, device=device)
            self.count = L
        elif self.method == "topmass_evict":
            self.alive = _scatter_alive((B, Hq, L), P[:, :, -1, :].topk(self.s, dim=-1).indices, device)
        elif self.method == "h2o":
            self.acc = P.sum(dim=2)                                   # colmass = accumulated column mass
            self.alive = _h2o_prefill_alive(self.acc, self.s, self.r, L, device)
        elif self.method == "snapkv_r":
            self.alive = self._snapkv_prefill(P, L, device)
        elif self.method == "targeted_bal":
            self.alive = self._targeted_prefill(P, Vf, out_last, L, device)
        else:
            raise ValueError(f"unknown decode_with_eviction method {self.method!r}")
        if self.method == "h2o" and self.acc is None:                   # L <= s path: still need acc
            self.acc = P.sum(dim=2)
        if self.method == "snapkv_r" and self.buffer is None:           # seed the running window buffer
            self._seed_snapkv_buffer(P, L, device)
        self.initialized = True

    def _snapkv_prefill(self, P: Tensor, L: int, device) -> Tensor:
        B, Hq, _, _ = P.shape
        w = min(self.w, L)
        wsum = P[:, :, L - w:L, :].sum(dim=2)                         # (B,Hq,L) sum of last w rows
        idx = torch.arange(L, device=device)
        prefix = (idx < (L - w)).view(1, 1, L).expand(B, Hq, L)      # keys 0..L-w-1
        pooled = _snapkv_pooled(wsum, prefix, self.kernel, self.pool)
        alive = torch.zeros((B, Hq, L), dtype=torch.bool, device=device)
        alive[:, :, L - w:L] = True                                  # window always kept
        k_heavy = max(0, self.s - w)
        if k_heavy > 0 and (L - w) > 0:
            n_extra = min(k_heavy, L - w)
            heavy = pooled[:, :, :L - w].topk(n_extra, dim=-1).indices
            alive.scatter_(-1, heavy, True)
        self._seed_snapkv_buffer(P, L, device)
        return alive

    def _seed_snapkv_buffer(self, P: Tensor, L: int, device) -> None:
        B, Hq, _, _ = P.shape
        w = self.w
        buf = torch.zeros((B, Hq, w, L), dtype=torch.float32, device=device)
        take = min(w, L)
        buf[:, :, w - take:w, :] = P[:, :, L - take:L, :]            # last `take` rows into newest slots
        self.buffer = buf

    def _targeted_prefill(self, P: Tensor, Vf: Tensor, out_last: Tensor, L: int, device) -> Tensor:
        B, Hq, _, hd = P.shape
        alive = _scatter_alive((B, Hq, L), P[:, :, -1, :].topk(self.s, dim=-1).indices, device)
        flat = self.flat_heads
        if flat is None or not bool(flat.any()):
            return alive                                             # no flat cells -> pure top-mass
        vnorm = Vf.norm(dim=-1)                                      # (B,Hq,L) value norms
        prow = P[:, :, -1, :]                                        # (B,Hq,L) final-row attention
        pool_extra = min(self.s + 8, L)
        pool_vn = min(8, L)
        for b in range(B):
            for h in torch.nonzero(flat, as_tuple=False).flatten().tolist():
                p = prow[b, h].double()
                v = Vf[b, h].double()
                mu = out_last[b, h].double()
                mass = torch.topk(p, pool_extra).indices
                dev = torch.topk(vnorm[b, h], pool_vn).indices
                cand = torch.unique(torch.cat([mass, dev]))
                A, _es, _n = balancing_subset(p, v, self.s, mu, cand, max_swaps=8)
                alive[b, h] = False
                alive[b, h, A.to(torch.long)] = True
        return alive

    # -- decode ---------------------------------------------------------------

    @torch.no_grad()
    def grow(self, T: int) -> None:
        """Extend the state to the current cache length ``T``; new keys arrive alive."""
        cur = self.alive.shape[-1]
        if T <= cur:
            return
        pad = T - cur
        B, Hq = self.B, self.Hq
        dev = self.alive.device
        self.alive = torch.cat([self.alive, torch.ones((B, Hq, pad), dtype=torch.bool, device=dev)], -1)
        self.count += pad
        if self.acc is not None:
            self.acc = torch.cat([self.acc, torch.zeros((B, Hq, pad), dtype=torch.float32, device=dev)], -1)
        if self.buffer is not None:
            self.buffer = torch.cat(
                [self.buffer, torch.zeros((B, Hq, self.w, pad), dtype=torch.float32, device=dev)], -1)

    @torch.no_grad()
    def decode_evict(self, p_row: Tensor, Vf: Optional[Tensor] = None) -> None:
        """After the decode step's attention (p_row = softmax over alive, dead keys 0), update the
        method accumulators and, if the cache exceeds ``s``, evict one key per the method rule.
        ``p_row`` (B,Hq,T) f32; ``Vf`` (B,Hq,T,hd) f32 is read ONLY by targeted_bal (None otherwise)."""
        if self.method == "h2o":
            self.acc = self.acc + p_row                              # accumulate survivor-renorm row
        if self.method == "snapkv_r":
            self.buffer = torch.cat([self.buffer[:, :, 1:, :], p_row.unsqueeze(2)], dim=2)  # roll
        if self.count <= self.s:
            return                                                   # cache within budget: no eviction
        if self.method == "topmass_evict":
            evict = evict_topmass_idx(p_row, self.alive)
        elif self.method == "h2o":
            evict = evict_h2o_idx(self.acc, self.alive, self.r)
        elif self.method == "snapkv_r":
            wsum = self.buffer.sum(dim=2)                            # (B,Hq,T) last-w-rows column sum
            window = self.alive & (_recent_cumcount(self.alive) <= max(1, self.w))
            prefix = self.alive & ~window
            pooled = _snapkv_pooled(wsum, prefix, self.kernel, self.pool)
            evict = evict_snapkv_idx(pooled, self.alive, self.w)
        elif self.method == "targeted_bal":
            mu_res = (p_row.unsqueeze(-1) * Vf).sum(dim=-2)          # output over residents (Sp ~ 1)
            flat_mask = (self.flat_heads if self.flat_heads is not None
                         else torch.zeros(self.Hq, dtype=torch.bool, device=p_row.device))
            flat_mask = flat_mask.view(1, self.Hq).expand(self.B, self.Hq)
            evict = evict_targeted_idx(p_row, Vf, self.alive, mu_res, flat_mask)
        else:
            raise ValueError(f"unknown decode_with_eviction method {self.method!r}")
        self.alive.scatter_(-1, evict.unsqueeze(-1), False)
        self.count -= 1


def _scatter_alive(shape, idx: Tensor, device) -> Tensor:
    alive = torch.zeros(shape, dtype=torch.bool, device=device)
    alive.scatter_(-1, idx, True)
    return alive


def _h2o_prefill_alive(colmass: Tensor, s: int, r: int, L: int, device) -> Tensor:
    """H2O prefill subset at the final row: recent {L-r..L-1} u top-(s-r) accumulated column mass over
    the non-recent prefix. Row-equal to ``eviction_rules.h2o_subset(colmass, L-1, s)``."""
    B, Hq, _ = colmass.shape
    r = max(0, min(r, s))
    alive = torch.zeros((B, Hq, L), dtype=torch.bool, device=device)
    if r > 0:
        alive[:, :, max(0, L - r):L] = True                          # recent window
    k_heavy = max(0, s - r)
    prefix_len = L - r                                               # keys 0..L-r-1
    if k_heavy > 0 and prefix_len > 0:
        n_extra = min(k_heavy, prefix_len)
        heavy = colmass[:, :, :prefix_len].topk(n_extra, dim=-1).indices
        alive.scatter_(-1, heavy, True)
    return alive


# ---------------------------------------------------------------------------
# Needle-survival instrumentation (opt-in; read-only over the alive cache -- no eviction effect)
# ---------------------------------------------------------------------------


def _cell_needle_frac(alive: Tensor, needle_idx: Tensor) -> Tensor:
    """Fraction of the needle (passkey) tokens still alive, per query-head. ``alive`` (B,Hq,T) bool
    (B==1 in generation), ``needle_idx`` (K,) long positions -> (Hq,) f32 in [0,1]. Positions past the
    current cache length are ignored (never happens: the needle is in the prompt, T >= prompt length)."""
    idx = needle_idx.to(alive.device)
    idx = idx[idx < alive.shape[-1]]
    if idx.numel() == 0:
        return torch.ones(alive.shape[1], dtype=torch.float32, device=alive.device)
    return alive[0][:, idx].float().mean(dim=-1)                 # (Hq,)


def needle_survival_summary(prefill_frac: "Dict[int, Tensor]", final_frac: "Dict[int, Tensor]",
                            split_cells: Optional[Dict[int, Set[int]]]) -> Dict[str, float]:
    """Aggregate the per-(layer, head) needle-alive fractions into the per-example summary: the mean
    over ALL cells and the flat/non-flat split (flat = head in ``split_cells[layer]`` -- the targeted_bal
    self-map, applied to EVERY method). ``prefill_frac``/``final_frac`` map layer -> (Hq,) f32. All six
    values are floats in [0,1] (nan for a split with no cells, e.g. no flat cells)."""
    split_cells = split_cells or {}
    pa: List[float] = []
    fa: List[float] = []
    pf: List[float] = []
    ff: List[float] = []
    pp: List[float] = []
    fp: List[float] = []
    for li in prefill_frac:
        pre = prefill_frac[li]
        fin = final_frac.get(li)
        flat_heads = split_cells.get(li, set())
        for h in range(pre.numel()):
            pv = float(pre[h])
            fv = float(fin[h]) if fin is not None else float("nan")
            pa.append(pv)
            fa.append(fv)
            if int(h) in flat_heads:
                pf.append(pv)
                ff.append(fv)
            else:
                pp.append(pv)
                fp.append(fv)

    def _m(x: List[float]) -> float:
        return sum(x) / len(x) if x else float("nan")

    return {
        "needle_prefill_mean": _m(pa), "needle_final_mean": _m(fa),
        "needle_prefill_flat": _m(pf), "needle_prefill_peaked": _m(pp),
        "needle_final_flat": _m(ff), "needle_final_peaked": _m(fp),
    }


# ---------------------------------------------------------------------------
# Process-global config the patched attention reads (mirrors sparse_attn._SPARSE)
# ---------------------------------------------------------------------------


class _DecodeGlobal:
    """Holds the active run/budget/flat-cell map and the per-layer EvictState dict. ``generate_with_
    eviction`` configures it before each example and resets it after."""

    def __init__(self) -> None:
        self.method = "topmass_evict"
        self.s = 0
        self.flat_cells: Dict[int, Set[int]] = {}
        self.snap_kernel = 7
        self.snap_pool = "max"
        self.states: Dict[int, EvictState] = {}
        # --- opt-in needle-survival tracking (default None => zero behaviour change) ---
        self.needle_span: Optional[tuple] = None                 # (start, end) key-token positions
        self.split_cells: Dict[int, Set[int]] = {}               # flat-cell map for the flat/non-flat split
        self.last_needle: Optional[Dict[str, float]] = None      # last per-example summary (read by driver)

    def configure(self, method: str, s: int, flat_cells: Optional[Dict[int, Set[int]]] = None,
                  snap_kernel: int = 7, snap_pool: str = "max", *,
                  needle_span: Optional[tuple] = None,
                  split_cells: Optional[Dict[int, Set[int]]] = None) -> None:
        method = _norm_method(method)
        if method not in METHODS:
            raise ValueError(f"unknown decode_with_eviction method {method!r}; known: {METHODS} (+ s=0 dense)")
        self.method = method
        self.s = int(s)
        self.flat_cells = flat_cells or {}
        self.snap_kernel = int(snap_kernel)
        self.snap_pool = snap_pool
        self.states = {}
        self.needle_span = tuple(needle_span) if needle_span is not None else None
        self.split_cells = split_cells or {}

    def reset(self) -> None:
        self.states = {}                                         # last_needle intentionally kept: the
        # driver reads _DECODE.last_needle AFTER generate_with_eviction (which resets in its finally).

    def _new_state(self, layer_idx: int, B: int, Hq: int, device) -> EvictState:
        flat = None
        if self.method == "targeted_bal":
            heads = self.flat_cells.get(layer_idx, set())
            flat = torch.zeros(Hq, dtype=torch.bool, device=device)
            for h in heads:
                if 0 <= int(h) < Hq:
                    flat[int(h)] = True
        return EvictState(method=self.method, s=self.s, B=B, Hq=Hq,
                          r=self.s // 2, w=snapkv_window(self.s) if self.s > 0 else 1,
                          page=quest_page(self.s) if self.s > 0 else 2,
                          kernel=self.snap_kernel, pool=self.snap_pool, flat_heads=flat)


_DECODE = _DecodeGlobal()


# ---------------------------------------------------------------------------
# The patched eager attention (drop-in for transformers' eager_attention_forward)
# ---------------------------------------------------------------------------


# Modified from Hugging Face transformers (Apache-2.0), eager_attention_forward.
@torch.no_grad()
def decode_eager_attention_forward(module, query: Tensor, key: Tensor, value: Tensor,
                                attention_mask: Optional[Tensor], scaling: float,
                                dropout: float = 0.0, **kwargs):
    """Decode-time virtual-eviction forward. Signature-identical to transformers 5.x
    ``eager_attention_forward`` (``key``/``value`` arrive pre-repeat-kv). Prefill -> dense output +
    compress; decode -> attend over survivors u {new key}, then evict. ``s == 0`` -> dense (bit-
    identical to the unpatched model: the alive mask is all-True so no ``-inf`` is ever added)."""
    li = int(module.layer_idx)
    g = module.num_key_value_groups
    key_states = _repeat_kv(key, g)                                  # (B,Hq,T,hd)
    value_states = _repeat_kv(value, g)                              # (B,Hq,T,hd)
    B, Hq, T, hd = key_states.shape
    dtype = query.dtype

    logits = torch.matmul(query, key_states.transpose(2, 3)) * scaling    # (B,Hq,Nq,T)
    if attention_mask is not None:
        logits = logits + attention_mask[..., :T]

    st = _DECODE.states.get(li)
    if st is None or not st.initialized:
        # -------- PREFILL: dense output, then compress to s survivors ----------------------------
        P = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
        attn_output = torch.matmul(P.to(dtype), value_states)             # dense (no masking)
        st = _DECODE._new_state(li, B, Hq, query.device)
        Pf = P.float()
        Vf = value_states.float()
        st.prefill_compress(Pf, Vf, torch.matmul(Pf[:, :, -1, :].unsqueeze(-2), Vf).squeeze(-2))
        _DECODE.states[li] = st
        return attn_output.transpose(1, 2).contiguous(), None

    # -------- DECODE: attend over survivors u {new key}, then evict ------------------------------
    st.grow(T)
    if st.method == "quest" and st.s > 0:
        sel = quest_decode_mask(query, key_states, st.s, st.page)        # per-step page selection
        masked = logits.masked_fill(~sel.unsqueeze(2), float("-inf"))
        P = torch.nn.functional.softmax(masked, dim=-1, dtype=torch.float32)
        attn_output = torch.matmul(P.to(dtype), value_states)
        return attn_output.transpose(1, 2).contiguous(), None           # no eviction (memory unbounded)

    if st.evicts:
        masked = logits.masked_fill(~st.alive.unsqueeze(2), float("-inf"))   # dead keys -> -inf
    else:
        masked = logits                                                 # s==0 dense (alive all-True)
    P = torch.nn.functional.softmax(masked, dim=-1, dtype=torch.float32)
    attn_output = torch.matmul(P.to(dtype), value_states)
    if st.evicts:
        p_row = P[:, :, 0, :].float()                                   # (B,Hq,T) survivor-renorm row
        Vf = value_states.float() if st.method == "targeted_bal" else None  # only targeted_bal reads V
        st.decode_evict(p_row, Vf)
    return attn_output.transpose(1, 2).contiguous(), None


# ---------------------------------------------------------------------------
# Greedy generation under eviction + the task-context self-map
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_with_eviction(model, input_ids: Tensor, method: str, s: int, max_new_tokens: int, *,
                           flat_cells: Optional[Dict[int, Set[int]]] = None, snap_kernel: int = 7,
                           snap_pool: str = "max", eos_token_id: Optional[int] = None,
                           stop_token_ids: Optional[Sequence[int]] = None,
                           needle_span: Optional[tuple] = None,
                           split_cells: Optional[Dict[int, Set[int]]] = None) -> Tensor:
    """Greedy autoregressive generation with decode-time eviction. Deterministic (argmax). Uses a
    growing ``DynamicCache`` (the verified transformers 5.12.1 API: lazy ``DynamicCache()``, the model
    fills ``cache_position``/``position_ids`` from ``cache.get_seq_length()``), and
    ``patch_eager(model, decode_eager_attention_forward)``. Returns the generated tokens (B, n_gen).

    Opt-in needle-survival tracking (``needle_span=(start, end)``, default None => zero behaviour
    change): after prefill and after the last decode step, snapshot per (layer, head) the fraction of
    the needle tokens still alive, aggregate them (mean over cells + the flat/non-flat split over
    ``split_cells``), and stash the per-example summary on ``_DECODE.last_needle`` for the driver to read.
    The snapshots are READ-ONLY over the alive cache -- generation is byte-identical to the untracked
    run (the s=0 / s>=N dense-equivalence pins still hold)."""
    from transformers import DynamicCache

    device = next(model.parameters()).device
    ids = input_ids.to(device)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    stops = set(int(t) for t in (stop_token_ids or []))
    if eos_token_id is not None:
        stops.add(int(eos_token_id))
    _DECODE.configure(method, s, flat_cells, snap_kernel, snap_pool,
                   needle_span=needle_span, split_cells=split_cells)
    needle_idx = (torch.tensor(list(range(int(needle_span[0]), int(needle_span[1]))),
                               dtype=torch.long) if needle_span is not None else None)
    prefill_frac: Dict[int, Tensor] = {}
    summary: Optional[Dict[str, float]] = None
    gen: List[Tensor] = []
    try:
        with patch_eager(model, decode_eager_attention_forward):
            cache = DynamicCache()
            out = model(input_ids=ids, past_key_values=cache, use_cache=True)
            if needle_idx is not None:                                  # survival right after prefill
                prefill_frac = {li: _cell_needle_frac(st.alive, needle_idx)
                                for li, st in _DECODE.states.items()}
            next_logits = out.logits[:, -1, :]
            for _ in range(int(max_new_tokens)):
                tok = next_logits.argmax(dim=-1)                        # (B,)
                gen.append(tok)
                if stops and bool((tok.unsqueeze(-1) == torch.tensor(sorted(stops), device=device)
                                   ).any(dim=-1).all()):
                    break
                out = model(input_ids=tok.unsqueeze(-1), past_key_values=cache, use_cache=True)
                next_logits = out.logits[:, -1, :]
            if needle_idx is not None:                                  # survival after the last decode
                final_frac = {li: _cell_needle_frac(st.alive, needle_idx)
                              for li, st in _DECODE.states.items()}
                summary = needle_survival_summary(prefill_frac, final_frac, _DECODE.split_cells)
    finally:
        _DECODE.reset()
    _DECODE.last_needle = summary
    return torch.stack(gen, dim=1) if gen else torch.empty((ids.shape[0], 0), dtype=torch.long,
                                                            device=device)


class _MapRecorder:
    """Own dropped-mass recorder for the task-context self-map (we do not touch sparse_attn._SPARSE): a
    dense forward whose patched attention records, per (layer, head), the dropped mass at budget
    ``flat_budget`` for sampled query rows. A cell is flat iff its median dropped mass > ``thresh``."""

    def __init__(self, flat_budget: int, min_ctx: int, stride: int) -> None:
        self.flat_budget = int(flat_budget)
        self.min_ctx = int(min_ctx)
        self.stride = max(1, int(stride))
        self.dm: Dict[int, List[Tensor]] = {}

    @torch.no_grad()
    def forward(self, module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        g = module.num_key_value_groups
        key_states = _repeat_kv(key, g)
        value_states = _repeat_kv(value, g)
        logits = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            logits = logits + attention_mask[..., : key_states.shape[-2]]
        P = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)
        B, Hq, N, _ = P.shape
        lo = min(self.min_ctx, N - 1)
        rows = torch.arange(lo, N, self.stride, device=P.device)
        if rows.numel() > 0:
            s = min(self.flat_budget, N)
            kept = P[:, :, rows, :].topk(s, dim=-1).values.sum(-1)      # (B,Hq,R) retained mass
            dm = (1.0 - kept).clamp_min(0.0)
            self.dm.setdefault(int(module.layer_idx), []).append(dm.permute(1, 0, 2).reshape(Hq, -1).cpu())
        return torch.matmul(P.to(query.dtype), value_states).transpose(1, 2).contiguous(), None

    def flat_cells(self, thresh: float) -> Dict[int, Set[int]]:
        out: Dict[int, Set[int]] = {}
        for li, chunks in self.dm.items():
            med = torch.cat(chunks, dim=1).median(dim=1).values         # (Hq,)
            flat = {int(h) for h in range(med.numel()) if float(med[h]) > thresh}
            if flat:
                out[li] = flat
        return out


@torch.no_grad()
def build_task_self_map(model, prompts: Sequence[Tensor], s: int = 8, thresh: float = 0.25, *,
                        min_ctx: int = 64, stride: int = 32, max_prompts: int = 8
                        ) -> Dict[int, Set[int]]:
    """Flat-cell map at the TASK context: dense forwards over up to ``max_prompts`` task prompts,
    recording per-(layer, head) median dropped mass at budget ``s``; a cell is flat iff that median
    exceeds ``thresh`` (replicates ``measure_loss._build_self_map`` / ``_SparseState.record_dropped_mass``
    with our own recorder passed to ``patch_eager`` -- sparse_attn is never edited)."""
    device = next(model.parameters()).device
    rec = _MapRecorder(flat_budget=s, min_ctx=min_ctx, stride=stride)
    with patch_eager(model, rec.forward):
        for ids in list(prompts)[:max_prompts]:
            x = ids.to(device)
            if x.dim() == 1:
                x = x.unsqueeze(0)
            model(input_ids=x, use_cache=False)
    return rec.flat_cells(thresh)


__all__ = [
    "METHODS", "EvictState", "decode_eager_attention_forward", "generate_with_eviction",
    "build_task_self_map", "quest_decode_mask", "needle_survival_summary",
    "evict_topmass_idx", "evict_h2o_idx", "evict_snapkv_idx", "evict_targeted_idx",
    "_recent_cumcount", "_DECODE",
]
