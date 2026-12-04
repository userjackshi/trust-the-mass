"""ContourKV: the ContourKV allocation as a generation-time eviction rule.

This is the rule the paper runs as ``ContourKVEngine`` on the needle benchmark: the same
allocation the reading-time press applies, evaluated inside a generation engine
that owns the cache, so the budget is enforced physically and each layer may hold its own
rectangle. Its results are in the paper (Appendix D).

WHAT IT DOES

  At prefill, the rule scores every document key with the SnapKV-class observation-window rank
  (the last w(T) prompt rows, group summed over the GQA group, kernel-7 max pooled), computed
  from the post-rotary query and key tensors the host exposes. It then runs the ContourKV
  allocation (``press.floor_only_allocate``): each (layer, KV-head) cell keeps its recency
  floor, and the whole remaining budget flows through one global rank walk. The ragged result
  is rectangularized per layer by ``press.build_layer_selections``, so each layer realizes its
  own width and the host meters those widths as the per-layer budget.

  At decode, the compression keep is fixed. Every currently present key is kept, which means the
  compression rectangle plus the tokens generated since, so the rule never deletes during
  generation.

  The rank source is the window rank rather than the reconstruction rank for a structural
  reason: the reconstruction rank needs a model re-forward (the KVzip-class repeat pass), and a
  generation-time rule sees only its eviction context. The floor allocation structure is the
  same one the press runs.

WHAT A USER MUST KNOW BEFORE COMPARING THIS ARM TO A PRESS ARM

  A generation-time engine arm prefills the full prompt jointly and evicts only at prefill end,
  so the question block's KV states attended the uncompressed document before eviction. A
  reading-time press compresses the document and only then prefills the question. These are two
  different conditions, not two implementations of one condition. In the paper, moving this
  rule's eviction to the document boundary costs 87.6 points of needle hit rate on eight
  Llama-3.1-8B cells (Appendix D). Every comparison between this rule and a press arm carries
  that caveat. See ``docs/DESIGN.md``.

THE HOST INTERFACE, AND WHY ONLY THE INTERFACE IS SHIPPED

  The rule is duck-typed against a generation engine that owns cache allocation, physical
  eviction, byte metering and the post-rotary query capture. That engine is
  ``kvbench/engine/`` in this repository and it is not separable into a small module:
  the rule's seams (key exposure, query exposure, per-layer budget metering) are engine-wide
  contracts, and the engine also implements the metering that makes the results auditable. This
  package therefore ships the rule plus a documented description of the interface it needs, and
  not the engine. ``EvictionContext`` below is that description in code: it carries exactly the
  fields this rule reads, so a host can construct one, and the bench's own richer context
  satisfies the same duck type.

  A host that wants to run this rule must provide, per selection call:

    phase              "prefill" for the eviction at prefill end, "decode" for a decode step.
    cache_keys         one post-rotary key tensor per layer, shape (1, n_kv, n_keys, head_dim).
                       At prefill this must be the FULL pre-eviction key state.
    query_rows         one post-rotary query tensor per layer, shape (n_q_heads, n_rows,
                       head_dim), covering the rows produced since the previous selection.
                       Captured at the rotary embedding, so it works under any attention
                       implementation.
    attention_scaling  the per-layer softmax scaling the model attended with, or None to fall
                       back to head_dim ** -0.5.
    attention_softcap  the logit soft cap the model attended with, or None.

  and must honour, per call: the returned value is one sorted selection tensor per layer, of
  shape (1, n_kv, width), whose width IS the realized rectangle for that layer. The host is
  expected to gather the cache down to those indices, to meter the realized widths as the
  per-layer budget, and to leave ``cache_keys`` unmutated (the rule only reads it).

  The rule declares its needs the way the bench engine reads them:
  ``requires_attentions=False`` (no attention weights are needed, so the decode forward stays on
  the sdpa path), ``requires_keys=True``, ``requires_queries=True``,
  ``determines_layer_budget=True``.

RELATION TO KVBENCH

  kvbench runs this rule as ``kvbench/presses/contourkv_engine.py ContourKVEngineRule``, whose
  implementation version ``contourkv-engine-v1`` is the one ``identifier`` below reports. The
  bench class also carries the two controls of the paper's Appendix D, eviction at the
  document boundary and the window taken from document rows, which this package does not
  ship. ``snapkv_pool``, ``_attention_logits``, ``window_rank_scores`` and ``recency_window``
  are the bench bodies verbatim, and the allocation and realization come from
  ``contourkv.press``, which is where the bench takes them from as well.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch

from .press import build_layer_selections, floor_only_allocate

# The registry id and implementation version of the ContourKVEngine entry in
# kvbench/configs/methods.json.
REGISTRY_ID = "contourkv_engine"
IMPLEMENTATION_VERSION = "contourkv-engine-v1"

# SnapKV pooling for the window remainder rank: window 32, kernel 7, max pooling; fixed.
SNAP_KERNEL = 7
SNAP_POOL = "max"


class ContourKVEngineError(RuntimeError):
    """Raised when the ContourKV engine rule meets an unsupported context shape."""


# =========================================================================== #
# The host interface this rule needs, as a documented dataclass. The bench's own
# EvictionContext carries more fields (metrics, cache positions, grouped attentions,
# cache values); the rule reads only the ones below, so any object exposing them
# satisfies it.
# =========================================================================== #


@dataclass
class EvictionContext:
    """The read-only state a host hands the rule at each selection.

    ``cache_keys`` is a live view in the bench engine (cloning would double peak cache
    memory), so a host is expected to checksum it around the call rather than trust the
    rule; this rule only reads it.
    """

    phase: Literal["prefill", "decode"]
    cache_keys: Tuple[torch.Tensor, ...]
    query_rows: Tuple[torch.Tensor, ...]
    attention_scaling: Optional[Tuple[float, ...]] = None
    attention_softcap: Optional[float] = None


# =========================================================================== #
# The window rank (ported verbatim from kvbench/presses/contourkv_engine.py).
# =========================================================================== #


def recency_window(kept_tokens: int, n: int) -> List[int]:
    """SnapKV-convention recency floor = the last w(T) positions, w(T)=max(1,min(32,T//2)) capped
    to min(T, n); the window-rank rows and the floor the allocation keeps unconditionally. Equal
    by construction to ``press.recency_floor(kept_tokens, n)``."""
    n = int(n)
    if n <= 0:
        return []
    w = max(1, min(32, int(kept_tokens) // 2))
    w = min(w, int(kept_tokens), n)
    return list(range(max(0, n - w), n))


def _attention_logits(
    q: torch.Tensor, k: torch.Tensor, scaling: float, softcap: Optional[float], dtype
) -> torch.Tensor:
    """(R, N) fp32 model pre-softmax scores -- matmul + scaling in the model dtype, softcap in
    the model dtype, then fp32."""
    scores = torch.matmul(q.to(dtype), k.to(dtype).transpose(-1, -2)) * scaling
    if softcap is not None:
        scores = softcap * torch.tanh(scores / softcap)
    return scores.float()


def snapkv_pool(
    colsum: torch.Tensor, kernel: int = SNAP_KERNEL, pool: str = SNAP_POOL
) -> torch.Tensor:
    """SnapKV prefix pooling of a per-key score column: pool1d over the key axis, stride 1,
    same padding (kernel//2); ``pool`` in {"max","avg"}. ``colsum`` is the (already
    window-summed) per-key mass; kernel<=1 or empty -> identity."""
    colsum = colsum.float()
    kernel = int(kernel)
    if kernel <= 1 or colsum.numel() == 0:
        return colsum
    pad = kernel // 2
    x = colsum.view(1, 1, -1)
    if pool == "max":
        y = torch.nn.functional.max_pool1d(x, kernel_size=kernel, stride=1, padding=pad)
    elif pool == "avg":
        y = torch.nn.functional.avg_pool1d(x, kernel_size=kernel, stride=1, padding=pad)
    else:
        raise ContourKVEngineError(f"snap pool must be 'max' or 'avg', got {pool!r}")
    return y.view(-1)[: colsum.numel()]


def window_rank_scores(
    q_layer: torch.Tensor,
    k_layer: torch.Tensor,
    scaling: float,
    softcap: Optional[float],
    window: Sequence[int],
    n_kv: int,
    rep: int,
    kernel: int = SNAP_KERNEL,
    pool: str = SNAP_POOL,
) -> Dict[int, torch.Tensor]:
    """The SnapKV-pooled window-row attention per (kv, key), computed from the exposed
    post-rotary tensors (the repeat-pass-free rank; the reconstruction rank needs a model
    re-forward a generation-time rule cannot run). ``q_layer`` (Hq, n_keys, hd) post-rotary
    queries; ``k_layer`` (n_kv, n_keys, hd) post-rotary keys. For each kv head the last w(T)
    prompt rows attend causally to the keys (softmax over valid keys), group-SUMMED over the kv
    group and SUMMED over the window rows, then SnapKV-pooled (kernel/pool) -> a per-key
    importance (returns {kv: (n_keys,)}). This is the same body ``press.window_rank_scores``
    computes for the reading-time window arm."""
    window = list(window)
    w = len(window)
    n_keys = int(q_layer.shape[1])
    dtype = k_layer.dtype
    scores: Dict[int, torch.Tensor] = {}
    if w == 0:
        for kv in range(n_kv):
            scores[kv] = torch.zeros(n_keys)
        return scores
    device = q_layer.device
    win_pos = torch.tensor(window, dtype=torch.long, device=device)
    col = torch.arange(n_keys, device=device)
    causal = col.view(1, -1) <= win_pos.view(-1, 1)                # (w, n_keys) valid keys per row
    for kv in range(n_kv):
        qg = q_layer[kv * rep: kv * rep + rep][:, window, :].float()  # (rep, w, hd)
        k = k_layer[kv]                                            # (n_keys, hd)
        logits = _attention_logits(
            qg.reshape(rep * w, int(qg.shape[-1])), k, scaling, softcap, dtype
        ).view(rep, w, n_keys)
        logits = logits.masked_fill(~causal.view(1, w, n_keys), float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        wsum = attn.sum(dim=(0, 1))                               # (n_keys,) group + window-row mass
        scores[kv] = snapkv_pool(wsum, kernel, pool).float().cpu()  # SnapKV-pooled window rank
    return scores


# =========================================================================== #
# The rule.
# =========================================================================== #


@dataclass
class ContourKVEngineRule:
    """Stateful per-case ContourKV eviction rule; construct one instance per case.

    ``kept_tokens`` is the per-(layer, KV-head) budget base_s. ``doc_len`` is the number of
    leading prompt positions treated as the document; the default of -1 means the whole prompt
    is the document axis, which is what the bench passes when a case carries no explicit
    document length.

    The physical keep is the ContourKV allocation over the window rank, rectangularized
    per layer, so realized bytes are the summed per-layer rectangles and the host meters them
    directly. ``per_layer_rectangle`` and ``alloc_diag`` are filled at prefill and are the
    honest disclosure of what was kept.
    """

    kept_tokens: int
    doc_len: int = -1
    identifier: str = field(default=IMPLEMENTATION_VERSION, init=False)
    # No attention weights are needed (the base keep is derived from post-rotary q/k), which
    # keeps the decode forward on the sdpa path; a ragged per-layer cache cannot be decoded
    # under a single global eager mask.
    requires_attentions: bool = field(default=False, init=False)
    requires_keys: bool = field(default=True, init=False)
    requires_queries: bool = field(default=True, init=False)
    determines_layer_budget: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        if (
            isinstance(self.kept_tokens, bool)
            or not isinstance(self.kept_tokens, int)
            or self.kept_tokens < 2
        ):
            raise ContourKVEngineError("kept_tokens must be an integer of at least 2")
        self._doc_len: int = int(self.doc_len)
        self._n_kv: int = 0
        # allocation diagnostics (honest disclosure of the base keep).
        self.alloc_diag: Optional[dict] = None
        self.per_layer_rectangle: Optional[Tuple[int, ...]] = None

    # ------------------------------------------------------------- selection
    def select(self, context) -> List[torch.Tensor]:
        if context.cache_keys is None:
            raise ContourKVEngineError(
                "the ContourKV engine rule requires cache keys (requires_keys)"
            )
        if context.query_rows is None:
            raise ContourKVEngineError(
                "the ContourKV engine rule requires query rows (requires_queries)"
            )
        if context.phase == "prefill":
            return self._select_prefill(context)
        return self._select_decode(context)

    def _select_prefill(self, context) -> List[torch.Tensor]:
        """Base-keep the prompt: recency floors plus a global window-rank remainder,
        rectangularized per layer."""
        n_layers = len(context.cache_keys)
        first_keys = context.cache_keys[0]                             # (1, n_kv, n_keys, hd)
        if first_keys.ndim != 4 or first_keys.shape[0] != 1:
            raise ContourKVEngineError("cache keys must be (1, kv, keys, hd)")
        n_kv, n_keys = int(first_keys.shape[1]), int(first_keys.shape[2])
        self._n_kv = n_kv
        if self._doc_len <= 0 or self._doc_len > n_keys:
            self._doc_len = n_keys  # no explicit document length -> the whole prompt is the axis
        # 1. window-rank score over the prompt = the SnapKV window-row attention (the
        #    repeat-pass-free rank), computed from the exposed post-rotary q/k.
        score_window = recency_window(self.kept_tokens, n_keys)
        score_by_cell: Dict[Tuple[int, int], torch.Tensor] = {}
        for layer in range(n_layers):
            q_layer = context.query_rows[layer]                        # (Hq, n_keys, hd)
            k_layer = context.cache_keys[layer][0]                     # (n_kv, n_keys, hd)
            hq = int(q_layer.shape[0])
            rep = max(1, hq // n_kv)
            scaling = (
                float(context.attention_scaling[layer])
                if context.attention_scaling is not None
                else float(k_layer.shape[-1]) ** -0.5
            )
            per_kv = window_rank_scores(
                q_layer, k_layer, scaling, context.attention_softcap, score_window, n_kv, rep
            )
            for kv in range(n_kv):
                score_by_cell[(layer, kv)] = per_kv[kv]
        # 2. the ContourKV allocation (recency floors + global remainder) over the prompt.
        n_cells = n_layers * n_kv
        total_budget = int(self.kept_tokens) * n_cells
        assign, diag = floor_only_allocate(score_by_cell, self.kept_tokens, total_budget)
        self.alloc_diag = {k: diag[k] for k in ("floor_total", "remainder", "granted", "variant")}
        # 3. physical rectangle selections (rectangularized per layer) -- the host's
        #    determines_layer_budget seam meters the realized rectangle from these widths.
        selections, shaped = build_layer_selections(assign, score_by_cell, n_layers, n_kv, n_keys)
        self.per_layer_rectangle = tuple(shaped.per_layer_rectangle)
        return selections

    def _select_decode(self, context) -> List[torch.Tensor]:
        """The compression keep is fixed, so keep every currently-present key (the compression
        rectangle plus the appended generated tokens)."""
        selections: List[torch.Tensor] = []
        for layer_keys in context.cache_keys:
            if layer_keys.ndim != 4 or layer_keys.shape[0] != 1:
                raise ContourKVEngineError("cache keys must be (1, kv, keys, hd)")
            n_kv, n_keys = int(layer_keys.shape[1]), int(layer_keys.shape[2])
            selections.append(
                torch.arange(n_keys, device=layer_keys.device)
                .reshape(1, 1, -1)
                .expand(1, n_kv, -1)
                .clone()
                .to(dtype=torch.long)
            )
        return selections

    # ------------------------------------------------------------- reporting
    def case_record(self) -> Dict[str, Any]:
        """The per-case record a host may log."""
        return {
            "registry_id": REGISTRY_ID,
            "implementation_version": self.identifier,
            "kept_tokens_per_kv_head": int(self.kept_tokens),
            "alloc_diag": self.alloc_diag,
            "per_layer_rectangle": self.per_layer_rectangle,
        }

    def telemetry(self) -> Dict[str, Any]:
        """Per-case disclosure: the base keep, its allocation diagnostics, and the realized
        per-layer rectangle the host should have metered."""
        return {
            "base_keep": "ContourKV allocation (window rank, no repeat pass)",
            "alloc_diag": self.alloc_diag,
            "per_layer_rectangle": self.per_layer_rectangle,
            "n_kv_heads": int(self._n_kv),
            "doc_len": int(self._doc_len),
        }
