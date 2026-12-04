"""ContourKV as a generation-time rule for the kvbench engine.

THE ALLOCATION. The physical keep is ContourKV's floor-only allocation: each
(layer, KV-head) cell keeps its recency floor recency_floor(T, n) (w(T)=max(1,min(32,T//2))
capped to min(T, n)), and all remaining budget T*n_cells is granted by one GLOBAL remainder rule
over a per-(cell, key) rank. This is the same code as the reading-time press
(kvbench/presses/contourkv.py floor_only_allocate / build_layer_selections, rectangularized per
layer via runner/budget_shape.py), so the rule and the press share one allocation.

RANK SOURCE. The press ranks the remainder by KVzip's reconstruction score, which needs a
second forward pass over the model. A generation-time rule sees only its EvictionContext at
eviction and cannot re-run the model, so this rule ranks by the SnapKV-pooled window-row
attention -- the attention of the last w(T) prompt rows, computed from the post-rotary q/k the
engine exposes. The floor-only structure (recency floors + global remainder + per-layer
rectangle) is unchanged; only the rank source differs.

REALIZATION. The floor-only allocation is non-uniform across cells, so the physical keep is
rectangularized per layer (build_layer_selections / rectangularize_layer_budgets) and realized
through the engine's determines_layer_budget seam: the rule returns per-layer selections whose
widths ARE the realized rectangle, and the engine meters those real per-layer bytes. At decode
the compression keep is fixed: each step keeps every currently present key (the compression keep
plus the appended generated tokens).

The engine calls ``select`` at prefill and every decode step, one instance per generated case,
in the same duck-typed pattern as ``h2o.py``. The queries are the model's post-rotary rows
(captured at the rotary embedding) and the keys are the cache's post-rotary keys.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from kvbench.presses.contourkv import (
    build_layer_selections,
    floor_only_allocate,
)


class ContourKVEngineError(RuntimeError):
    """Raised when the ContourKV engine rule meets an unsupported context shape."""


# SnapKV pooling for the "window" remainder rank (window 32, kernel 7, max pooling). Fixed.
SNAP_KERNEL = 7
SNAP_POOL = "max"

# One-shot guard for the document-window rule's stderr announcement (see _record_window_diag):
# a cell runs 90 cases in one process and one line of evidence is wanted, not ninety. It is
# only ever read or written when that rule is declared, so the default path never touches it.
_WINDOW_DIAG_ANNOUNCED = False


def recency_window(kept_tokens: int, n: int) -> List[int]:
    """SnapKV-convention recency floor = the last w(T) positions, w(T)=max(1,min(32,T//2)) capped
    to min(T, n); the floor the allocation keeps and the rows of the window rank."""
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
    """SnapKV prefix pooling of a per-key score column (the same pooling as
    measurement/code/eviction_rules.py snapkv_scores): pool1d over the key axis, stride 1,
    same padding (kernel//2); ``pool`` in {"max","avg"}. ``colsum`` is the (already window-summed)
    per-key mass; kernel<=1 or empty -> identity."""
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
    """The "window" rank source: the SnapKV-pooled window-row attention
    per (kv, key), computed from the exposed post-rotary tensors (the rank that needs no
    repeat pass; the reconstruction score needs a model re-forward a generation-time rule
    cannot run). ``q_layer`` (Hq, n_keys, hd) post-rotary queries; ``k_layer`` (n_kv, n_keys,
    hd) post-rotary keys. For each kv head the last w(T) prompt rows attend causally to the keys
    (softmax over valid keys), group-SUMMED over the kv group and SUMMED over the window rows,
    then SnapKV-pooled (kernel/pool) -> a per-key importance (returns {kv: (n_keys,)})."""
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
# The generation-time rule (duck-typed engine protocol).
# =========================================================================== #


@dataclass
class ContourKVEngineRule:
    """Stateful per-case ContourKV engine rule; construct one instance per case.

    The physical keep is the floor-only allocation: per-cell recency floors + a global
    window-rank remainder, rectangularized per layer and realized through the engine
    determines_layer_budget seam. ``doc_len`` is the number of leading prompt positions treated
    as the document; the default of -1 means the whole prompt, which is what the needle dispatch
    passes.

    ``evict_at_document_boundary`` (off by default) changes WHEN the rule is called, never what
    it computes: the engine fires the prefill selection at the end of the document, so the axis
    the rule reads IS the document (n_keys == doc_len), the window rows are the last w(T)
    DOCUMENT rows, and the question is prefilled afterwards against the compressed cache.

    ``window_document_rows_only`` (off by default) separates the two things that moving the
    eviction to the document boundary changes at once -- the question block's attention to the
    UNCOMPRESSED document, and the question rows inside the scoring window -- and removes the
    SECOND alone, so it is mutually exclusive with the boundary form. The event stays at the end
    of the joint prompt, so the question block has still attended the uncompressed document, and
    the only thing that moves is WHICH QUERY ROWS the window rank is taken at: the last w(T)
    DOCUMENT rows, positions [doc_len - w, doc_len), instead of the last w(T) rows of the
    prompt, whose tail is question rows. Selection, allocation, floors, rank source and every
    constant are the same code reading the same axis. Consequence, recorded because it is one: the
    scored axis is still the joint prompt, and the window rank is a causal attention mass, so
    document-row queries put ZERO mass on the question keys that follow them. Question keys
    therefore rank at the bottom and survive only through the recency floor (the last w(T)
    PROMPT positions, untouched) and the SnapKV pooling that spreads document mass three
    positions past the boundary. The count that survives is recorded per case in
    ``window_diag`` and announced once per process, so the arm's own artifacts carry it.
    """

    kept_tokens: int
    doc_len: int = -1
    # evict_at_document_boundary=True moves the compression EVENT to the end of the document
    # (the engine's evicts_at_document_boundary seam), so the question is prefilled against the
    # already-compressed cache exactly as a reading-time press's question is. Nothing in the
    # selection changes: the window rows, the floor_only allocation and the rank are the same
    # code, and at that seam they simply see document rows and document positions only.
    evict_at_document_boundary: bool = False
    # window_document_rows_only=True keeps the eviction event at the end of the JOINT prompt and
    # takes the window rank's QUERY ROWS from the last w(T) DOCUMENT rows, [doc_len - w,
    # doc_len). It is the ranking half of evict_at_document_boundary taken alone, so the two are
    # mutually exclusive. The scored axis is still the whole prompt and the floors are still
    # the prompt's last w(T) positions.
    window_document_rows_only: bool = False
    # The document length the restricted window is taken at, supplied per case by the needle
    # dispatch (the eviction context carries no document length, and ``doc_len`` is NOT it: the
    # needle dispatch leaves doc_len unset, so it resolves to the whole prompt, and reusing it
    # here would silently take the window at the PROMPT tail). Unset is fatal at selection,
    # never inert.
    window_document_length: int = -1
    # The keep is computed from the post-rotary q/k the key and query seams expose, so no
    # attention weights are needed; that keeps the decode forward on the sdpa path a global
    # causal mask supports (a ragged per-layer cache breaks the eager mask).
    requires_attentions: bool = field(default=False, init=False)
    requires_keys: bool = field(default=True, init=False)
    requires_queries: bool = field(default=True, init=False)
    determines_layer_budget: bool = field(default=True, init=False)

    @property
    def identifier(self) -> str:
        # Each registered form reports its own implementation version, exactly as the
        # reading-time press family does. The boundary form is its own version because it runs
        # a DIFFERENT sequence -- the compression event precedes the question -- not merely a
        # different constant.
        if self.evict_at_document_boundary:
            return "contourkv-engine-doc-boundary-v1"
        if self.window_document_rows_only:
            return "contourkv-engine-doc-window-v1"
        return "contourkv-engine-v1"

    @property
    def evicts_at_document_boundary(self) -> bool:
        """Engine declaration: fire the prefill eviction at the end of the document."""
        return bool(self.evict_at_document_boundary)

    @property
    def requires_perlayer_masks(self) -> bool:
        """Engine declaration: the question forward meets a cache that is ragged ACROSS
        layers (the floor_only rectangle per layer), so it needs the per-layer masks. Only
        the boundary form has a multi-token forward after compression; the joint-prefill form
        decodes one token at a time and never needs them."""
        return bool(self.evict_at_document_boundary)

    def __post_init__(self) -> None:
        if (
            isinstance(self.kept_tokens, bool)
            or not isinstance(self.kept_tokens, int)
            or self.kept_tokens < 2
        ):
            raise ContourKVEngineError("kept_tokens must be an integer of at least 2")
        if not isinstance(self.evict_at_document_boundary, bool):
            raise ContourKVEngineError("evict_at_document_boundary must be a boolean")
        if not isinstance(self.window_document_rows_only, bool):
            raise ContourKVEngineError("window_document_rows_only must be a boolean")
        if (
            isinstance(self.window_document_length, bool)
            or not isinstance(self.window_document_length, int)
        ):
            raise ContourKVEngineError("window_document_length must be an integer")
        if self.window_document_rows_only and self.evict_at_document_boundary:
            raise ContourKVEngineError(
                "window_document_rows_only is the ranking half of "
                "evict_at_document_boundary taken alone; declaring both would measure the "
                "boundary arm twice, so they are mutually exclusive"
            )
        self._doc_len: int = int(self.doc_len)
        self._n_kv: int = 0
        # floor_only allocation diagnostics (the keep, recorded per case).
        self.alloc_diag: Optional[dict] = None
        # the restricted window's own evidence, None unless that rule is declared.
        self.window_diag: Optional[dict] = None
        self.per_layer_rectangle: Optional[Tuple[int, ...]] = None

    # ------------------------------------------------------------- selection
    def select(self, context) -> List[torch.Tensor]:
        if context.cache_keys is None:
            raise ContourKVEngineError("the ContourKV engine rule requires cache keys (requires_keys)")
        if context.query_rows is None:
            raise ContourKVEngineError(
                "the ContourKV engine rule requires query rows (requires_queries)"
            )
        if context.phase == "prefill":
            return self._select_prefill(context)
        return self._select_decode(context)

    def _select_prefill(self, context) -> List[torch.Tensor]:
        """Keep the prompt via floor_only (recency floors + global window-rank remainder,
        rectangularized per layer)."""
        n_layers = len(context.cache_keys)
        first_keys = context.cache_keys[0]                             # (1, n_kv, n_keys, hd)
        if first_keys.ndim != 4 or first_keys.shape[0] != 1:
            raise ContourKVEngineError("cache keys must be (1, kv, keys, hd)")
        n_kv, n_keys = int(first_keys.shape[1]), int(first_keys.shape[2])
        self._n_kv = n_kv
        if self._doc_len <= 0 or self._doc_len > n_keys:
            self._doc_len = n_keys  # no explicit document length -> the whole prompt is the axis
        # 1. window-rank score over the prompt = the SnapKV window-row attention (the rank
        #    that needs no repeat pass), computed from the exposed post-rotary q/k.
        #    THE WINDOW AXIS is the one thing window_document_rows_only moves: the window rows
        #    are the last w(T) rows of this axis, the whole scored axis by default (n_keys -- at
        #    a joint-prefill event that is the prompt, whose tail is QUESTION rows) and the
        #    DOCUMENT, rows [D - w, D), when that rule is declared. The scored axis itself, the
        #    floors, the allocation and every constant are untouched either way. D is the
        #    dispatch-supplied window_document_length and NOT self._doc_len, which the needle
        #    dispatch leaves resolved to the whole prompt; an unset or degenerate length
        #    REFUSES here rather than taking the window at the prompt tail.
        window_axis = n_keys
        if self.window_document_rows_only:
            window_axis = int(self.window_document_length)
            if not 0 < window_axis < n_keys:
                raise ContourKVEngineError(
                    "window_document_rows_only needs the case's document length, strictly "
                    f"inside the scored axis; got {self.window_document_length} for "
                    f"{n_keys} keys"
                )
        score_window = recency_window(self.kept_tokens, window_axis)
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
        # 2. floor-only allocation (recency floors + global remainder) over the prompt.
        n_cells = n_layers * n_kv
        total_budget = int(self.kept_tokens) * n_cells
        assign, diag = floor_only_allocate(score_by_cell, self.kept_tokens, total_budget)
        self.alloc_diag = {k: diag[k] for k in ("floor_total", "remainder", "granted", "variant")}
        if self.window_document_rows_only:
            self._record_window_diag(score_window, n_keys, assign)
        # 3. physical rectangle selections (rectangularized per layer) -- the engine
        #    determines_layer_budget seam meters the realized rectangle from these widths.
        selections, shaped = build_layer_selections(assign, score_by_cell, n_layers, n_kv, n_keys)
        self.per_layer_rectangle = tuple(shaped.per_layer_rectangle)
        return selections

    def _record_window_diag(
        self, window: Sequence[int], n_keys: int, assign: Mapping
    ) -> None:
        """The restricted window's own evidence, recorded per case and announced once.

        The rule claims two things and this records both, so a real run shows them rather
        than asserting them: the window rows actually taken (which must be the document tail,
        not the prompt tail) against the axis they were taken from, and the consequence --
        how many of the question rows the joint-prefill cache holds survive a selection whose
        window cannot see them. The announcement goes to stderr once per process, so one line
        lands in a cell's job log and 90 do not; it is emitted only when the rule is declared,
        so the default path prints nothing.
        """
        document_length = int(self.window_document_length)
        rows = [int(p) for p in window]
        kept_question = [
            int(p) for p in assign.get((0, 0), ()) if int(p) >= document_length
        ]
        self.window_diag = {
            "window_first_row": rows[0] if rows else None,
            "window_last_row": rows[-1] if rows else None,
            "window_width": len(rows),
            "window_is_document_tail": bool(rows) and rows[-1] == document_length - 1,
            "scored_axis_n_keys": int(n_keys),
            "window_document_length": document_length,
            "question_rows": int(n_keys) - document_length,
            "question_rows_kept_cell00": len(kept_question),
        }
        global _WINDOW_DIAG_ANNOUNCED
        if not _WINDOW_DIAG_ANNOUNCED:
            _WINDOW_DIAG_ANNOUNCED = True
            fields = " ".join(f"{k}={v}" for k, v in sorted(self.window_diag.items()))
            print(f"[{self.identifier}] window_diag {fields}", file=sys.stderr, flush=True)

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
    def telemetry(self) -> Dict[str, Any]:
        """Per-case disclosure: the keep, its allocation diagnostics, and the realized
        per-layer rectangle the engine should have metered."""
        return {
            "base_keep": "ContourKV allocation (window rank, no repeat pass)",
            "alloc_diag": self.alloc_diag,
            "per_layer_rectangle": self.per_layer_rectangle,
            "n_kv_heads": int(self._n_kv),
            "doc_len": int(self._doc_len),
            # None on every arm but the document-window one.
            "window_diag": self.window_diag,
        }
