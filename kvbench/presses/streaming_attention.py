"""Streaming recompute of the model's grouped attention from the post-rotary q/k seams.

Method-blind: given the per-layer post-rotary query rows and cache keys the engine's
``requires_queries`` / ``requires_keys`` seams expose (engine/generation.py), plus the scaling
and tanh soft-cap the model attended with, these functions reproduce the SAME grouped-attention
statistic the eager ``output_attentions`` path produced -- WITHOUT ever materializing a per-layer
``(rows x keys)`` attention map.

WHY. A rule that read ``context.grouped_attentions`` set
``requires_attentions=True``, which forces the eager attention implementation and holds every
layer's full fp32 attention map: ~69 GB at 4096 on an 8B checkpoint, ~6 TiB at 32768 on a 14B --
the map quadruples per length doubling, so it is infeasible on an H100 at every length of the
paper beyond 4096. Such a rule can instead declare ``requires_keys`` + ``requires_queries`` and stream
the same numbers here, so it runs on the sdpa decode path with no attention maps at all.

TWO statistics, matching the two reads an accumulated-/live-attention rule makes:

  ``grouped_causal_column_mass(q_rows, keys)`` == ``grouped[0].float().sum(dim=1)`` -- the prefill
      accumulated column mass, the SUM over all (causally-masked) prompt query rows of the
      group-summed softmax attention per key. It is BLOCKED over the query rows: each block forms
      its ``(rep, block, n_keys)`` logits, soft-caps, applies the causal mask, softmaxes over the
      keys, group-sums (over the KV group's query heads) and row-sums into a per-key float32
      accumulator, then frees the block -- so peak memory is ``O(block x n_keys)`` per KV head,
      never ``O(n_keys^2)``.

  ``grouped_live_row(q_rows, keys)`` == ``grouped[0, :, -1, :].float()`` -- the decode live
      attention row, the group-summed softmax of the LAST query row over every key (a single
      decode query sees the whole cache, so there is no causal mask).

EQUIVALENCE. Both equal the eager grouped statistic in exact arithmetic; the only
difference is float re-association of the matmul/softmax, so accumulation is FORCED to float32 and
the equivalence is anchored on the CPU fixture in ``tests/test_streaming_attention.py`` against an
``output_attentions`` forward: the scores agree to a small float32 tolerance and the topk / argmin
/ argmax KEEPS the rules draw from them are bitwise-identical to the eager path.
"""

from __future__ import annotations

from typing import Optional

import torch


class StreamingAttentionError(RuntimeError):
    """Raised when the streaming recompute meets an unsupported q/k shape."""


# Peak memory is O(block_rows x n_keys) per KV head; 256 keeps the transient far below the full
# (n_keys x n_keys) map at every length of the paper while staying a single contiguous block.
DEFAULT_BLOCK_ROWS = 256


def _rep(query_rows: torch.Tensor, n_kv: int) -> int:
    if query_rows.ndim != 3:
        raise StreamingAttentionError("query rows must be (query_heads, rows, head_dim)")
    hq = int(query_rows.shape[0])
    if n_kv < 1 or hq < 1 or hq % n_kv != 0:
        raise StreamingAttentionError(
            f"query-head count {hq} must be a positive multiple of kv-head count {n_kv}"
        )
    return hq // n_kv


def _keys_2d(keys: torch.Tensor) -> torch.Tensor:
    """Accept the engine's (1, n_kv, n_keys, hd) cache-key tensor or an already-squeezed
    (n_kv, n_keys, hd); return (n_kv, n_keys, hd)."""
    if keys.ndim == 4 and keys.shape[0] == 1:
        return keys[0]
    if keys.ndim == 3:
        return keys
    raise StreamingAttentionError("keys must be (1, kv, keys, hd) or (kv, keys, hd)")


def _softcap(logits: torch.Tensor, softcap: Optional[float]) -> torch.Tensor:
    """The model's tanh soft-cap (sc * tanh(logits / sc)); identity when None. Monotone, so it
    is applied to the pre-softmax logits exactly as eager attention applies it."""
    if softcap is None:
        return logits
    sc = float(softcap)
    return sc * torch.tanh(logits / sc)


def grouped_causal_column_mass(
    query_rows: torch.Tensor,
    keys: torch.Tensor,
    scaling: float,
    softcap: Optional[float] = None,
    *,
    block_rows: int = DEFAULT_BLOCK_ROWS,
) -> torch.Tensor:
    """(n_kv, n_keys) float32 accumulated column mass, streaming/blocked over the query rows.

    Equals ``grouped[0].float().sum(dim=1)`` for the eager grouped attention: for each KV head,
    the sum over every causally-masked query row of the group-summed softmax attention on each
    key. ``query_rows`` is ``(Hq, R, hd)`` post-rotary queries (prefill: R == n_keys, the whole
    prompt); ``keys`` is the cache-key tensor ``(1, n_kv, n_keys, hd)`` or ``(n_kv, n_keys, hd)``.
    Query row ``j`` attends to keys ``0..j`` (row ``j`` = absolute prompt position ``j``).
    """
    k32 = _keys_2d(keys).float()
    n_kv, n_keys = int(k32.shape[0]), int(k32.shape[1])
    rep = _rep(query_rows, n_kv)
    rows = int(query_rows.shape[1])
    step = max(1, int(block_rows))
    device = k32.device
    scale = float(scaling)
    key_pos = torch.arange(n_keys, device=device)
    acc = torch.zeros((n_kv, n_keys), dtype=torch.float32, device=device)
    for kv in range(n_kv):
        qg = query_rows[kv * rep: kv * rep + rep].to(device=device, dtype=torch.float32)
        kk = k32[kv].transpose(0, 1)  # (hd, n_keys)
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            logits = torch.matmul(qg[:, start:stop, :], kk) * scale  # (rep, b, n_keys)
            logits = _softcap(logits, softcap)
            row_pos = torch.arange(start, stop, device=device)
            causal = key_pos.view(1, -1) <= row_pos.view(-1, 1)  # (b, n_keys)
            logits = logits.masked_fill(~causal.unsqueeze(0), float("-inf"))
            attn = torch.softmax(logits, dim=-1)  # (rep, b, n_keys) float32
            acc[kv] += attn.sum(dim=(0, 1))  # group-vote (over rep) + row-sum (over the block)
            del logits, attn
    return acc


def grouped_live_row(
    query_rows: torch.Tensor,
    keys: torch.Tensor,
    scaling: float,
    softcap: Optional[float] = None,
) -> torch.Tensor:
    """(n_kv, n_keys) float32 live attention row = group-summed softmax of the LAST query row.

    Equals ``grouped[0, :, -1, :].float()`` for the eager grouped attention. A single decode
    query sees the whole cache, so there is no causal mask. ``query_rows`` is ``(Hq, R, hd)``
    (the last row is used); ``keys`` is ``(1, n_kv, n_keys, hd)`` or ``(n_kv, n_keys, hd)``.
    """
    k32 = _keys_2d(keys).float()
    n_kv, n_keys = int(k32.shape[0]), int(k32.shape[1])
    rep = _rep(query_rows, n_kv)
    device = k32.device
    scale = float(scaling)
    last = query_rows[:, -1, :].to(device=device, dtype=torch.float32)  # (Hq, hd)
    out = torch.zeros((n_kv, n_keys), dtype=torch.float32, device=device)
    for kv in range(n_kv):
        qg = last[kv * rep: kv * rep + rep]  # (rep, hd)
        logits = torch.matmul(qg, k32[kv].transpose(0, 1)) * scale  # (rep, n_keys)
        logits = _softcap(logits, softcap)
        attn = torch.softmax(logits, dim=-1)  # (rep, n_keys) float32
        out[kv] = attn.sum(dim=0)  # group-vote over the KV group
    return out


def layer_scaling(context, layer: int, head_dim: int) -> float:
    """The per-layer attention scaling the model attended with, from the query seam; falls back
    to ``head_dim ** -0.5`` when the seam did not carry it (the pinned default)."""
    scaling = getattr(context, "attention_scaling", None)
    if scaling is not None:
        return float(scaling[layer])
    return float(head_dim) ** -0.5
