"""H2O as a generation-time eviction rule for the kvbench engine.

H2O (arXiv:2306.14048) evicts by accumulated attention during generation, so it is
not among the pinned reading-time presses and is the one baseline implemented here.
Convention ported from the reference in measurement/ (verified by a test against a
straight-line replica of that convention):

- Prefill: keep the r most recent keys plus the top (s - r) keys by accumulated
  column mass over the prompt rows, r = s // 2 (heavy:recent = 1:1)
  (measurement/code/eviction_rules.py h2o_subset; decode_eviction.py _h2o_prefill_alive).
- Decode: add the new key, add the step's survivor-renormalised attention row to the
  accumulator, and if the cache exceeds s evict the minimum-accumulated survivor
  outside the r most recent (eviction_rules.py sequential_evict, rule "h2o"; the
  survivor-renormalisation identity documented there makes the simulation exact).

STREAMING STATISTIC. The two attention reads -- the prefill accumulated column mass and the
decode live attention row -- are computed STREAMING from the post-rotary query and key seams
(requires_keys + requires_queries; engine/generation.py) by
kvbench/presses/streaming_attention.py, NOT from a materialized attention map. Reading the map
would need requires_attentions=True, which forces the eager implementation and holds every
layer's full fp32 attention map (~69 GB at 4096 tokens on an 8B model, ~6 TiB at 32768 on a
14B; the map quadruples per length doubling, infeasible on an H100 beyond 4096). The streaming
recompute equals the eager grouped statistic in exact arithmetic (checked on the CPU fixture in
tests/test_streaming_attention.py + tests/test_h2o_engine.py: scores agree to a small float32
tolerance, the topk / argmin / argmax KEEPS are bitwise-identical), so the rule declares
requires_attentions=False and runs on the sdpa decode path. The selection convention
(h2o_prefill_keep, the accumulator grow + argmin eviction) reads only the score. The physical
keep stays UNIFORM per layer (recent r + top-(s-r) at prefill; s survivors at decode), so the
cache is never ragged and sdpa is safe.

Physical grouped-query form: the streaming recompute emits group-summed attention per KV
head; the accumulator lives per KV head on those rows. The decode row IS the
softmax over the compacted cache the model attended, so no renormalisation is needed beyond
the group-vote; scale factors do not change argmin/topk outcomes.

This is a baseline implementation inside the bench, not the method under study.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import torch

from kvbench.presses.streaming_attention import (
    grouped_causal_column_mass,
    grouped_live_row,
    layer_scaling,
)


class H2OEngineError(RuntimeError):
    """Raised when the H2O rule meets an unsupported context shape."""


def h2o_prefill_keep(accumulated: torch.Tensor, s: int) -> torch.Tensor:
    """Prefill kept set for one head: recent r plus top-(s - r) accumulated prefix.

    accumulated: (n_keys,) accumulated column mass over the prompt rows. All index
    tensors are created on accumulated.device so the rule runs unchanged on any
    deployment device. Returns sorted unique indices, exactly s when feasible.
    """
    device = accumulated.device
    n_keys = accumulated.numel()
    s = min(int(s), n_keys)
    r = s // 2
    recent = (
        torch.arange(n_keys - r, n_keys, device=device)
        if r > 0
        else torch.arange(0, 0, device=device)
    )
    prefix_len = n_keys - r
    n_heavy = s - r
    if n_heavy <= 0 or prefix_len <= 0:
        return recent.sort().values
    heavy = torch.topk(accumulated[:prefix_len], min(n_heavy, prefix_len)).indices
    return torch.unique(torch.cat([heavy, recent])).sort().values


@dataclass
class H2OEngineRule:
    """Stateful per-case H2O rule; construct one instance per generated case."""

    kept_tokens: int
    identifier: str = field(default="h2o-engine-v2", init=False)
    # The accumulated-attention statistic is recomputed STREAMING from the post-rotary q/k
    # seams, so no attention map is needed: the rule runs on the sdpa decode path.
    requires_attentions: bool = field(default=False, init=False)
    requires_keys: bool = field(default=True, init=False)
    requires_queries: bool = field(default=True, init=False)
    requires_values: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if (
            isinstance(self.kept_tokens, bool)
            or not isinstance(self.kept_tokens, int)
            or self.kept_tokens < 2
        ):
            raise H2OEngineError("kept_tokens must be an integer of at least 2")
        # layer -> (batch=1, kv_heads, positions) accumulated mass aligned with the
        # CURRENT compacted cache order; the engine's position ledger governs order.
        self._accumulated: Dict[int, torch.Tensor] = {}

    def select(self, context) -> List[torch.Tensor]:
        if context.cache_keys is None or context.query_rows is None:
            raise H2OEngineError(
                "the H2O rule requires the key and query seams (requires_keys/requires_queries)"
            )
        selections: List[torch.Tensor] = []
        for layer, keys in enumerate(context.cache_keys):
            if keys.ndim != 4 or keys.shape[0] != 1:
                raise H2OEngineError("cache keys must be (1, kv, keys, hd)")
            q_rows = context.query_rows[layer]
            scaling = layer_scaling(context, layer, int(keys.shape[-1]))
            softcap = context.attention_softcap
            if context.phase == "prefill":
                # (kv, keys) accumulated column mass == grouped[0].float().sum(dim=1), streaming.
                accumulated = grouped_causal_column_mass(q_rows, keys, scaling, softcap)
                selections.append(self._apply_prefill(layer, accumulated))
            else:
                # (kv, keys) live survivor row == grouped[0, :, -1, :].float(), streaming.
                row = grouped_live_row(q_rows, keys, scaling, softcap)
                selections.append(self._apply_decode(layer, row))
        return selections

    # ------------------------------------------------------------- selection convention
    # The two methods below are the committed H2O convention UNCHANGED; they take the per-key
    # statistic (column mass at prefill, live row at decode) and are the exact selection logic
    # the reference test drives with both the eager and the streaming statistic to show the keeps match.

    def _apply_prefill(self, layer: int, accumulated: torch.Tensor) -> torch.Tensor:
        """Recent r + top-(s - r) accumulated; snapshot the kept accumulator (kv, s)."""
        s = self.kept_tokens
        n_kv, n_keys = int(accumulated.shape[0]), int(accumulated.shape[1])
        kept_rows = [h2o_prefill_keep(accumulated[kv], s) for kv in range(n_kv)]
        width = min(s, n_keys)
        kept = torch.stack([row[:width] for row in kept_rows])
        gathered = torch.gather(accumulated, 1, kept)
        self._accumulated[layer] = gathered.unsqueeze(0)
        return kept.unsqueeze(0).to(dtype=torch.long)

    def _apply_decode(self, layer: int, row: torch.Tensor) -> torch.Tensor:
        """Extend the accumulator by this survivor row and evict the argmin outside recent r."""
        s = self.kept_tokens
        r = s // 2
        n_kv, n_keys = int(row.shape[0]), int(row.shape[1])
        device = row.device
        stored = self._accumulated.get(layer)
        if stored is None or stored.shape[2] != n_keys - 1:
            raise H2OEngineError("H2O accumulator is out of step with the cache")
        grown = torch.cat(
            [stored[0], torch.zeros(n_kv, 1, dtype=torch.float32, device=device)],
            dim=1,
        )
        grown = grown + row
        if n_keys <= s:
            self._accumulated[layer] = grown.unsqueeze(0)
            return (
                torch.arange(n_keys, device=device)
                .reshape(1, 1, -1)
                .expand(1, n_kv, -1)
                .clone()
            )
        scores = grown.clone()
        if r > 0:
            scores[:, -r:] = float("inf")
        victims = scores.argmin(dim=1)  # (kv,)
        kept_rows = []
        new_accumulated = []
        for kv in range(n_kv):
            keep_mask = torch.ones(n_keys, dtype=torch.bool, device=device)
            keep_mask[victims[kv]] = False
            kept = torch.nonzero(keep_mask, as_tuple=False).flatten()
            kept_rows.append(kept)
            new_accumulated.append(grown[kv][kept])
        self._accumulated[layer] = torch.stack(new_accumulated).unsqueeze(0)
        return torch.stack(kept_rows).unsqueeze(0).to(dtype=torch.long)
