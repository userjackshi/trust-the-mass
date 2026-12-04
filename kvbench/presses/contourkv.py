# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: ContourKVPress subclasses KVzipPress (presses/kvzip_press.py); the window-score
# attachment follows BasePress.__call__ and BasePress.forward_hook (presses/base_press.py), and
# _window_rank_by_cell recomputes the window queries as SnapKVPress.compute_window_attention
# does (presses/snapkv_press.py). See NOTICE.
"""ContourKV as a kvpress press: a recency floor in every cell, the rest by one global rank.

Each (layer, KV-head) cell keeps a recency floor unconditionally, and the entire remaining
budget is handed to a single GLOBAL rank walk over the not-yet-kept keys, so budget flows across
cells by rank rather than by a per-cell quota. The importance score is either KVzip's
context-reconstruction score from a second forward pass, which this press inherits by
subclassing kvpress's KVzipPress (kvpress 0.5.4 KVzipPress.score_kvzip), or the SnapKV-pooled
observation-window score, which runs no repeat pass and resolves no tokenizer. Nothing about
the score is modified; only the allocator and the physical realization are. The
reconstruction score therefore keeps KVzip's attention sinks: KVzipPress.prepare scores the
first ``n_sink`` = 4 context positions 1.0, the top of the score range, and the repeat pass
rescores only the positions after the chat-template prefix, so the sinks inside that prefix
lead the rank walk and every cell keeps them on top of its recency floor (at every budget
s >= 8).

FORMS (the ``identifier`` property reports which one a press is):

  contourkv-v1
      One rectangle shared by every layer, wide enough for the widest cell, so the budget is
      not enforced. Construction: ContourKVPress(kept_tokens_per_kv_head=s).
  contourkv-enforced-v1  (rectangle_cap=True)
      The same global rank walk under a hard per-cell capacity of base_s
      (remainder_fill_capped), realized as the base_s rectangle, so realized bytes equal
      uniform eviction at the same budget.
  contourkv-perlayer-v1  (per_layer=True, which ranks by the window score)
      One rectangle per layer: the allocator spends a realized-rectangle budget
      (sum over layers of R_l == base_s * n_layers), so bytes stay at the uniform-eviction
      point while layers differ in width.
  contourkv-window-v1, contourkv-enforced-window-v1  (score_source="window")
      The first two forms ranked by the window score instead of the reconstruction score.

ALLOCATION. Let T be the per-(layer, KV-head) budget base_s and n the number of document keys
in a cell. Every cell first keeps ``recency_floor(T, n)``, the last w positions of the
document with w(T) = max(1, min(32, T // 2)) capped to min(T, n). The floors are summed and
subtracted from the total budget base_s * n_layers * n_kv. The remainder is granted by one
walk of the global order (score descending, then cell, then position) over positions no cell
has kept yet: ``remainder_fill`` for the unenforced form, ``remainder_fill_capped`` for the
enforced form (a grant to a cell already holding base_s positions is skipped and the walk
continues), and ``_perlayer_water_fill`` for the per-layer form (a grant below the layer's
rectangle is free, a grant at it buys one rectangle increment of n_kv tokens, and the walk
stops when the rectangle budget is exactly spent). ``floor_only_reference`` and
``perlayer_rectangle_reference`` are pure-Python references for the tensor allocators the
press runs (``floor_only_allocate``, ``perlayer_rectangle_allocate``), and the two are
checked against each other for exact agreement.

PHYSICAL REALIZATION. The allocation differs per (layer, KV-head), and a physical cache layer
is rectangular, so build_layer_selections rectangularizes it (rectangularize_layer_budgets in
budget_shape.py) and tops every cell short of its rectangle up with its own next-best keys:
the allocation is never reduced, and the padding is charged as real bytes. The unenforced and
enforced forms realize one rectangle for all layers, because after a query-agnostic press
compresses the document the model prefills the question in a separate multi-token forward
whose causal mask transformers builds once from layer 0's cache length; a cache whose layers
differ in width breaks that shared mask (an SDPA size mismatch on dimension 3). The per-layer
form declares ``requires_perlayer_masks`` instead, and the host opens the per-layer mask scope
(perlayer_masks.perlayer_question_masks) around the question forwards.

The reconstruction form resolves the loaded model's tokenizer for the KVzip repeat pass
exactly as kvpress's KVzipPress does, so like KVzip it cannot run on a random-weight fixture
model and is checked on real checkpoints; the allocators are tested directly on synthetic
inputs and hand-computed examples.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from kvbench.runner.budget_shape import rectangularize_layer_budgets

Cell = Tuple[int, int]


class ContourKVError(RuntimeError):
    """Raised when the ContourKV press meets a misconfiguration or unsupported shape."""


# =========================================================================== #
# Recency floor and the global rank order (pure Python).
# =========================================================================== #


def window_size(T: int) -> int:
    """w(T) = max(1, min(32, T // 2)) -- SnapKV observation window before the n cap.

    The same window as measurement/code/eviction_rules.py snapkv_window. Pinned values:
    w(256)=32, w(512)=32, w(64)=32, w(16)=8.
    """
    return max(1, min(32, int(T) // 2))


def recency_floor(T: int, n: int) -> List[int]:
    """The last w(T) doc positions, w capped to min(T, n).

    Returns sorted positions [max(0, n - w), n). n <= 0 yields the empty floor.
    """
    n = int(n)
    if n <= 0:
        return []
    w = window_size(T)
    w = min(w, int(T), n)  # capped to the budget and to the number of keys
    return list(range(max(0, n - w), n))


def presort_cell_scores(score_by_cell: Dict[Cell, Sequence[float]]) -> List[Tuple[float, Cell, int]]:
    """Global rank order (-score, cell, pos) over every (cell, key).

    Descending score, ties broken by cell then position.
    Accepts per-cell score sequences (python lists or 1D tensors); tensors are read
    through ``.tolist()`` so the ordering is over python floats exactly as the
    reference driver's.
    """
    entries: List[Tuple[float, Cell, int]] = []
    for cell in score_by_cell:
        row = score_by_cell[cell]
        values = row.tolist() if hasattr(row, "tolist") else list(row)
        for pos, value in enumerate(values):
            entries.append((float(value), cell, int(pos)))
    entries.sort(key=lambda item: (-item[0], item[1], item[2]))
    return entries


def remainder_fill(
    g_sorted: Sequence[Tuple[float, Cell, int]],
    kept_sets: Dict[Cell, set],
    remainder: int,
) -> List[Tuple[Cell, int]]:
    """Top-R (score desc, then cell, then pos) not-yet-kept (cell, pos).

    The GLOBAL rank rule restricted to the keys not already kept. Returns at most R
    additions.
    """
    additions: List[Tuple[Cell, int]] = []
    remainder = int(remainder)
    for _value, cell, pos in g_sorted:
        if len(additions) >= remainder:
            break
        if int(pos) in kept_sets.get(cell, ()):
            continue
        additions.append((cell, int(pos)))
    return additions


def remainder_fill_capped(
    g_sorted: Sequence[Tuple[float, Cell, int]],
    kept_sets: Dict[Cell, set],
    remainder: int,
    cell_cap: int,
    granted_by_cell: Dict[Cell, int],
) -> List[Tuple[Cell, int]]:
    """remainder_fill under a hard per-cell capacity (the enforced form).

    The SAME global rank walk as remainder_fill, with one added rule: a grant to a
    cell already holding ``cell_cap`` kept positions is SKIPPED and the walk
    continues, so the budget flows to the next-ranked position of an under-capacity
    cell. With cell_cap == T (the nominal per-head budget) every cell's kept count
    is bounded by T, hence the physical rectangle is bounded by T, hence realized
    bytes equal the uniform-eviction point by construction. ``granted_by_cell``
    carries the caller's view of current per-cell kept counts and is updated in
    place as grants land.
    """
    additions: List[Tuple[Cell, int]] = []
    remainder = int(remainder)
    cap = int(cell_cap)
    for _value, cell, pos in g_sorted:
        if len(additions) >= remainder:
            break
        if granted_by_cell.get(cell, 0) >= cap:
            continue
        if int(pos) in kept_sets.get(cell, ()):
            continue
        additions.append((cell, int(pos)))
        granted_by_cell[cell] = granted_by_cell.get(cell, 0) + 1
    return additions


def floor_only_reference(
    cell_ids: Sequence[Cell],
    n_by_cell: Dict[Cell, int],
    T: int,
    total_budget: int,
    g_sorted: Sequence[Tuple[float, Cell, int]],
    cell_cap: Optional[int] = None,
) -> Tuple[Dict[Cell, List[int]], dict]:
    """Pure-Python reference for the floor-only allocation.

    Each (layer, KV-head) cell keeps EXACTLY its recency_floor(T, n); ALL remaining
    budget (total_budget minus the summed floors) is granted by the SAME global
    remainder rule the full allocator uses -- remainder_fill over ``g_sorted``, or
    remainder_fill_capped under ``cell_cap``. The diag records no water-fill grants and no
    demotions (granted 0, n_demoted 0). The floor and remainder indices line up with the
    tensor path's because both index the same [0, n) key axis.
    """
    kept: Dict[Cell, set] = {}
    floors: Dict[Cell, List[int]] = {}
    for cell in cell_ids:
        floor = recency_floor(T, int(n_by_cell[cell]))
        floors[cell] = floor
        kept[cell] = set(floor)
    floor_total = sum(len(floors[cell]) for cell in cell_ids)
    remainder = int(total_budget) - floor_total
    if remainder <= 0:
        additions: List[Tuple[Cell, int]] = []
    elif cell_cap is None:
        additions = remainder_fill(g_sorted, kept, remainder)
    else:
        granted = {cell: len(kept[cell]) for cell in cell_ids}
        additions = remainder_fill_capped(g_sorted, kept, remainder, cell_cap, granted)
    for cell, pos in additions:
        kept[cell].add(pos)
    assign = {cell: sorted(kept[cell]) for cell in cell_ids}
    diag = {
        "budgets": [len(assign[cell]) for cell in cell_ids],
        "floor_total": floor_total,
        "remainder": len(additions),
        "granted": 0,
        "n_demoted": 0,
        "variant": "floor_only" if cell_cap is None else "floor_only_capped",
    }
    return assign, diag


def _perlayer_water_fill(
    cell_ids: Sequence[Cell],
    floors: Dict[Cell, List[int]],
    T: int,
    n_layers: int,
    n_kv: int,
    g_sorted: Sequence[Tuple[float, Cell, int]],
) -> Tuple[Dict[Cell, set], List[int], List[Tuple[Cell, int]]]:
    """The per-layer realized-rectangle water fill, shared by the reference and the tensor twin.

    Both callers compute the recency floors their own way (python range vs torch.arange)
    and hand them in; from there the rule is one walk of the SAME global rank order, so
    the two paths cannot drift.

    THE RULE (quotable form). Let ``R_l`` be layer l's rectangle and ``c[l,kv]`` the cell's
    kept count. Start every layer at its floor width ``R_l = max_kv |floor(l,kv)|`` (with a
    shared context length that is ``min(w(T), n)``) and every cell at its own floor. Walk
    the global rank order ``(-score, cell, pos)``; skip a position already kept; then

      * a grant to a cell BELOW its layer's rectangle is FREE (the layer already pays for
        that width);
      * a grant to a cell AT its layer's rectangle costs ONE rectangle increment -- one
        layer-row, i.e. ``n_kv`` tokens of realized cache -- and is funded greedily by the
        rank of the score that demands it;

    and STOP the walk the moment ``sum_l R_l == T * n_layers``. Realization
    (build_layer_selections, uniform_across_layers=False) tops each within-layer shortfall
    up to ``R_l`` by that cell's own next-best keys, so realized bytes are exactly
    ``T * n_layers * n_kv`` tokens -- the same matched-memory point the enforced form
    realizes, spent per LAYER instead of uniformly.

    Every unkept entry the walk visits grants (free or funded) while budget remains, so
    ``c[l,kv] = |floor| + (visited non-floor entries of that cell)`` and
    ``R_l = max_kv c[l,kv]``; with ``T < n`` the budget is therefore always spent exactly,
    and ``R_l`` can never exceed ``n`` (a cell holding all n positions has no entry left to
    demand with). Both postconditions are asserted rather than assumed.
    """
    kept: Dict[Cell, set] = {cell: set(floors[cell]) for cell in cell_ids}
    counts: Dict[Cell, int] = {cell: len(floors[cell]) for cell in cell_ids}
    rectangles = [
        max((counts[(layer, kv)] for kv in range(n_kv)), default=0) for layer in range(n_layers)
    ]
    target = int(T) * int(n_layers)
    budget = target - sum(rectangles)
    if budget < 0:
        raise ContourKVError(
            f"the recency floors already realize {sum(rectangles)} rectangle tokens, above "
            f"the per-layer budget {target}"
        )
    additions: List[Tuple[Cell, int]] = []
    for _value, cell, pos in g_sorted:
        if budget <= 0:
            break
        layer = int(cell[0])
        pos = int(pos)
        if pos in kept[cell]:
            continue
        if counts[cell] >= rectangles[layer]:
            rectangles[layer] += 1
            budget -= 1
        kept[cell].add(pos)
        counts[cell] += 1
        additions.append((cell, pos))
        if budget <= 0:
            break
    if budget != 0:
        raise ContourKVError(
            f"the per-layer rectangle budget was not spendable: {budget} of {target} "
            "rectangle tokens remain (the score order ran out of grantable positions)"
        )
    if sum(rectangles) != target:
        raise ContourKVError(
            f"realized rectangles sum to {sum(rectangles)}, not the budget {target}"
        )
    return kept, rectangles, additions


def perlayer_rectangle_reference(
    cell_ids: Sequence[Cell],
    n_by_cell: Dict[Cell, int],
    T: int,
    n_layers: int,
    n_kv: int,
    g_sorted: Sequence[Tuple[float, Cell, int]],
) -> Tuple[Dict[Cell, List[int]], List[int], dict]:
    """Pure-Python reference for the per-layer realized-rectangle allocation.

    Mirrors the floor_only_reference pattern: recency floors first,
    then the SAME global rank walk over ``g_sorted`` -- but the budget it spends is the
    REALIZED RECTANGLE (sum_l R_l == T * n_layers) rather than the ragged per-cell keep,
    so the physical cache the realization builds is matched-memory by construction while
    the layers stay free to differ. See ``_perlayer_water_fill`` for the exact rule.

    Returns ``({cell: sorted kept positions}, [R_0 .. R_{L-1}], diag)``.
    """
    floors: Dict[Cell, List[int]] = {
        cell: recency_floor(T, int(n_by_cell[cell])) for cell in cell_ids
    }
    kept, rectangles, additions = _perlayer_water_fill(
        cell_ids, floors, T, n_layers, n_kv, g_sorted
    )
    assign = {cell: sorted(kept[cell]) for cell in cell_ids}
    floor_total = sum(len(floors[cell]) for cell in cell_ids)
    diag = {
        "budgets": [len(assign[cell]) for cell in cell_ids],
        "floor_total": floor_total,
        "remainder": len(additions),
        "granted": 0,
        "n_demoted": 0,
        "variant": "floor_only_perlayer",
        "per_layer_rectangle": list(rectangles),
        "rectangle_total": sum(rectangles),
    }
    return assign, rectangles, diag


# =========================================================================== #
# Tensor allocation path the press uses (independently mirrors the reference).
# =========================================================================== #


def floor_only_allocate(
    score_by_cell: Dict[Cell, torch.Tensor],
    T: int,
    total_budget: int,
    cell_cap: Optional[int] = None,
) -> Tuple[Dict[Cell, List[int]], dict]:
    """The floor-only allocation over per-cell scores (the path the press runs).

    ``score_by_cell`` maps each (layer, KV-head) cell to a 1D importance-score tensor
    over its doc keys (the KVzip repeat-pass scores or the window scores). Floors are
    computed with a torch index range; the global remainder uses the shared rank order.
    Returns the SAME {cell: sorted kept positions} structure and diag as
    floor_only_reference, and is checked against it for exact agreement by the tests.
    This is the seam the kept-position probe (kvbench/analysis/kept_positions.py) hooks.
    """
    cell_ids = list(score_by_cell.keys())
    floors = _tensor_floors(score_by_cell, T)
    kept: Dict[Cell, set] = {cell: set(floors[cell]) for cell in cell_ids}
    floor_total = sum(len(floors[cell]) for cell in cell_ids)
    g_sorted = presort_cell_scores(score_by_cell)
    remainder = int(total_budget) - floor_total
    if remainder <= 0:
        additions: List[Tuple[Cell, int]] = []
    elif cell_cap is None:
        additions = remainder_fill(g_sorted, kept, remainder)
    else:
        granted = {cell: len(kept[cell]) for cell in cell_ids}
        additions = remainder_fill_capped(g_sorted, kept, remainder, cell_cap, granted)
    for cell, pos in additions:
        kept[cell].add(pos)
    assign = {cell: sorted(kept[cell]) for cell in cell_ids}
    diag = {
        "budgets": [len(assign[cell]) for cell in cell_ids],
        "floor_total": floor_total,
        "remainder": len(additions),
        "granted": 0,
        "n_demoted": 0,
        "variant": "floor_only" if cell_cap is None else "floor_only_capped",
    }
    return assign, diag


def _cell_key_count(row) -> int:
    """The number of doc keys a per-cell score row carries (tensor or list)."""
    return int(row.numel()) if hasattr(row, "numel") else len(row)


def _tensor_floors(
    score_by_cell: Dict[Cell, torch.Tensor],
    T: int,
) -> Dict[Cell, List[int]]:
    """The recency floors on the tensor path (the floor_only_allocate index range)."""
    floors: Dict[Cell, List[int]] = {}
    for cell in score_by_cell:
        n = _cell_key_count(score_by_cell[cell])
        w = window_size(T)
        w = min(w, int(T), n)
        if n <= 0 or w <= 0:
            floors[cell] = []
        else:
            floors[cell] = torch.arange(max(0, n - w), n, dtype=torch.long).tolist()
    return floors


def perlayer_rectangle_allocate(
    score_by_cell: Dict[Cell, torch.Tensor],
    T: int,
    n_layers: int,
    n_kv: int,
) -> Tuple[Dict[Cell, List[int]], List[int], dict]:
    """The per-layer realized-rectangle allocation over per-cell scores (the path the press runs).

    The tensor twin of ``perlayer_rectangle_reference``: floors from a torch index range,
    the global rank order from ``presort_cell_scores``, and the SAME water fill. Returns
    the same ``({cell: sorted kept positions}, [R_l], diag)`` structure, and is checked
    against the reference for exact agreement by the tests.
    """
    cell_ids = list(score_by_cell.keys())
    floors = _tensor_floors(score_by_cell, T)
    g_sorted = presort_cell_scores(score_by_cell)
    kept, rectangles, additions = _perlayer_water_fill(
        cell_ids, floors, T, n_layers, n_kv, g_sorted
    )
    assign = {cell: sorted(kept[cell]) for cell in cell_ids}
    floor_total = sum(len(floors[cell]) for cell in cell_ids)
    diag = {
        "budgets": [len(assign[cell]) for cell in cell_ids],
        "floor_total": floor_total,
        "remainder": len(additions),
        "granted": 0,
        "n_demoted": 0,
        "variant": "floor_only_perlayer",
        "per_layer_rectangle": list(rectangles),
        "rectangle_total": sum(rectangles),
    }
    return assign, rectangles, diag


def build_layer_selections(
    assign: Dict[Cell, List[int]],
    score_by_cell: Dict[Cell, torch.Tensor],
    n_layers: int,
    n_kv: int,
    n_keys: int,
    *,
    device: Optional[torch.device] = None,
    uniform_across_layers: bool = False,
    forced_rectangle: Optional[int] = None,
) -> Tuple[List[torch.Tensor], object]:
    """Rectangularize the ragged floor_only assignment for physical eviction.

    A physical cache layer is rectangular, so every KV head in a layer is raised to a
    per-head-maximum rectangle via rectangularize_layer_budgets. A head with
    fewer kept keys than the rectangle tops up with its own next-best keys not already
    kept. Returns
    (per-layer selection tensors of shape (1, n_kv, rectangle) with sorted
    strictly-increasing indices, the RectangularizedBudget accounting). Bytes are
    charged at the realized rectangle (the padding is real memory). The
    per-cell floor_only kept set (``assign``) is never dropped -- every selection is a
    superset of its cell's kept set -- so the allocation is untouched; only the physical
    rectangle the kept indices are padded to changes.

    ``uniform_across_layers`` selects WHICH rectangle:

      * False (default) -- each layer gets ITS OWN per-head-maximum rectangle, so layers
        can differ in width. This is the generation-time engine realization: the
        ragged keep is metered at its real per-layer bytes and the only post-eviction
        forwards are single-token decodes, which build no explicit causal mask, so ragged
        layer widths are harmless on the sdpa path.
      * True -- EVERY layer is raised to the SAME width, the maximum per-layer rectangle
        (a global rectangle). The reading-time press requires this: a query-agnostic
        compression is followed by a SEPARATE multi-token question prefill whose causal
        mask transformers builds ONCE from a single layer's cache length (create_causal_mask
        reads layer 0 via get_mask_sizes: kv_length = layer0.keys.shape[-2] + query_length).
        A cache that is ragged ACROSS LAYERS makes that one shared mask mismatch every layer
        whose width differs from layer 0 -- an sdpa KV-length mismatch (for example mask
        [1, 1, 37, 73] vs scores [1, 32, 37, 85], 73 = 36 + 37 from layer 0, 85 = 48 + 37
        from a wider layer). A globally uniform
        rectangle keeps get_mask_sizes(layer 0) equal to every layer's width, so the shared
        mask serves them all.
    """
    device = device or torch.device("cpu")
    ragged = [[len(assign[(layer, kv)]) for kv in range(n_kv)] for layer in range(n_layers)]
    shaped = rectangularize_layer_budgets(ragged)
    if forced_rectangle is not None:
        # Enforced realization: the rectangle IS the nominal per-head budget,
        # uniform across layers and heads, so realized bytes equal the uniform-eviction
        # point by construction. Legal only when the allocation already respects the cap
        # (a capped allocate); shortfall cells top up to the rectangle below, exactly as
        # any other rectangle is filled.
        widest = max(shaped.per_layer_rectangle)
        if widest > int(forced_rectangle):
            raise ContourKVError(
                f"forced rectangle {forced_rectangle} is narrower than an allocated cell "
                f"({widest}); the allocation must be capped before realization"
            )
        shaped = rectangularize_layer_budgets(
            [[int(forced_rectangle)] * n_kv for _ in range(n_layers)]
        )
    elif uniform_across_layers:
        # Re-account at the single global rectangle so the returned accounting matches the
        # realized (uniform) cache; the per-cell kept set is unchanged and the extra width is
        # the rectangle padding, charged at real bytes.
        global_rectangle = max(shaped.per_layer_rectangle)
        shaped = rectangularize_layer_budgets([[global_rectangle] * n_kv for _ in range(n_layers)])
    selections: List[torch.Tensor] = []
    for layer in range(n_layers):
        rectangle = shaped.per_layer_rectangle[layer]
        if rectangle > n_keys:
            raise ContourKVError(
                f"layer {layer} rectangle {rectangle} exceeds the {n_keys} available keys"
            )
        rows: List[torch.Tensor] = []
        for kv in range(n_kv):
            cell = (layer, kv)
            kept = list(assign[cell])
            shortfall = rectangle - len(kept)
            if shortfall > 0:
                kept_set = set(kept)
                row = score_by_cell[cell]
                values = row.tolist() if hasattr(row, "tolist") else list(row)
                # the head's own next-best keys by (-score, pos), skipping kept
                order = sorted(range(len(values)), key=lambda p: (-values[p], p))
                for pos in order:
                    if shortfall <= 0:
                        break
                    if pos in kept_set:
                        continue
                    kept.append(pos)
                    kept_set.add(pos)
                    shortfall -= 1
            if len(kept) != rectangle:
                raise ContourKVError(
                    f"cell {cell} could not fill the layer rectangle {rectangle}"
                )
            rows.append(torch.tensor(sorted(kept), dtype=torch.long, device=device))
        selections.append(torch.stack(rows).unsqueeze(0))
    return selections, shaped


# =========================================================================== #
# The "window" rank source: SnapKV-pooled observation-window attention. The same body
# as the engine rule's (contourkv_engine.py snapkv_pool / _attention_logits /
# window_rank_scores), and the tests cross-check the two bodies for EXACT agreement on
# synthetic tensors.
# =========================================================================== #

# SnapKV pooling: window 32, kernel 7, max pooling, fixed exactly as the engine rule fixes
# them.
SNAP_KERNEL = 7
SNAP_POOL = "max"


def snapkv_pool(
    colsum: torch.Tensor, kernel: int = SNAP_KERNEL, pool: str = SNAP_POOL
) -> torch.Tensor:
    """SnapKV prefix pooling of a per-key score column -- the same pooling as
    measurement/code/eviction_rules.py snapkv_scores: pool1d over the key axis, stride 1, same padding (kernel//2); ``pool`` in
    {"max","avg"}. ``colsum`` is the (already window-summed) per-key mass; kernel <= 1 or
    an empty column is the identity."""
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
        raise ContourKVError(f"snap pool must be 'max' or 'avg', got {pool!r}")
    return y.view(-1)[: colsum.numel()]


def _attention_logits(
    q: torch.Tensor, k: torch.Tensor, scaling: float, softcap: Optional[float], dtype
) -> torch.Tensor:
    """(R, N) fp32 model pre-softmax scores -- matmul + scaling in the model dtype, softcap
    in the model dtype, then fp32."""
    scores = torch.matmul(q.to(dtype), k.to(dtype).transpose(-1, -2)) * scaling
    if softcap is not None:
        scores = softcap * torch.tanh(scores / softcap)
    return scores.float()


def window_rank_scores_from_rows(
    q_window: torch.Tensor,
    k_layer: torch.Tensor,
    scaling: float,
    softcap: Optional[float],
    window: Sequence[int],
    n_kv: int,
    rep: int,
    kernel: int = SNAP_KERNEL,
    pool: str = SNAP_POOL,
) -> Dict[int, torch.Tensor]:
    """The window rank computed from the window rows ALREADY selected.

    ``q_window`` (Hq, w, hd) are the post-rotary query rows at the ``window`` positions and
    ``k_layer`` (n_kv, n_keys, hd) the post-rotary keys. For each KV head the w rows attend
    causally to the keys (softmax over the valid keys), group-SUMMED over the KV group and
    SUMMED over the window rows, then
    SnapKV-pooled -> a per-key importance ``{kv: (n_keys,)}``.

    ``window_rank_scores`` is exactly this on a full (Hq, n_keys, hd) query block; the
    reading-time press recomputes only the w window rows it needs, so it calls this form.
    """
    window = list(window)
    w = len(window)
    n_keys = int(k_layer.shape[1])
    dtype = k_layer.dtype
    scores: Dict[int, torch.Tensor] = {}
    if w == 0:
        for kv in range(n_kv):
            scores[kv] = torch.zeros(n_keys)
        return scores
    device = q_window.device
    win_pos = torch.tensor(window, dtype=torch.long, device=device)
    col = torch.arange(n_keys, device=device)
    causal = col.view(1, -1) <= win_pos.view(-1, 1)                # (w, n_keys) valid keys per row
    for kv in range(n_kv):
        qg = q_window[kv * rep: kv * rep + rep].float()            # (rep, w, hd)
        k = k_layer[kv]                                            # (n_keys, hd)
        logits = _attention_logits(
            qg.reshape(rep * w, int(qg.shape[-1])), k, scaling, softcap, dtype
        ).view(rep, w, n_keys)
        logits = logits.masked_fill(~causal.view(1, w, n_keys), float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        wsum = attn.sum(dim=(0, 1))                               # (n_keys,) group + window mass
        scores[kv] = snapkv_pool(wsum, kernel, pool).float()      # SnapKV-pooled window rank
    return scores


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
    """The "window" rank source: the SnapKV-pooled observation-window attention per
    (kv, key), computed from the post-rotary tensors, with no repeat pass. ``q_layer``
    (Hq, n_keys, hd) post-rotary queries; ``k_layer`` (n_kv, n_keys, hd) post-rotary keys.

    This is the SAME body the engine rule uses (contourkv_engine.window_rank_scores, the
    rank source of ContourKVEngine), reproduced here so the
    reading-time press can carry the engine form's rank without importing the engine zone
    (which imports THIS module).
    """
    return window_rank_scores_from_rows(
        q_layer[:, list(window), :], k_layer, scaling, softcap, window, n_kv, rep, kernel, pool
    )


# =========================================================================== #
# The reading-time press (kvpress press protocol): KVzip or window scoring, the floor-only
# allocator, physical eviction to the realized rectangle.
# =========================================================================== #

try:  # the reading-time form is a kvpress subclass; the pure core above needs no kvpress
    from transformers.models.llama.modeling_llama import rotate_half

    from kvpress.presses.kvzip_press import KVzipPress
    from kvpress.utils import extract_keys_and_values, get_prerope_query_states

    _KVPRESS_AVAILABLE = True
except Exception:  # pragma: no cover - kvpress is a hard bench dependency in practice
    _KVPRESS_AVAILABLE = False


if _KVPRESS_AVAILABLE:

    @dataclass
    class ContourKVPress(KVzipPress):
        """The floor-only allocation over KVzip's reconstruction score (or the window score).

        Subclasses the roster kvzip press so the reconstruction score is byte-for-byte the
        SAME context-reconstruction (repeat-pass) score, attention sinks included; only the
        ALLOCATOR is replaced. ``kept_tokens_per_kv_head`` is the per-head budget (base_s);
        the total budget handed to the allocator is base_s * n_cells. After the score pass
        fills ``self.score_val``, the press evicts each layer to its realized rectangle. The
        reconstruction repeat pass resolves the model tokenizer, so like KVzip that form runs
        only on real checkpoints; the window score needs no tokenizer.
        """

        kept_tokens_per_kv_head: int = 0
        # Budget enforcement, off by default. When True the remainder fill is capped at base_s
        # per (layer, KV-head) cell (remainder_fill_capped) and the physical realization is
        # forced to the base_s rectangle, so realized bytes equal the uniform-eviction point
        # by construction; the walk order is unchanged (the same global rank walk funds cells
        # until each hits capacity).
        rectangle_cap: bool = False
        # Per-layer rectangles, off by default. When True the allocator spends a
        # REALIZED-RECTANGLE budget -- sum_l R_l == base_s * n_layers with R_l the layer's own
        # rectangle -- so realized bytes still equal the uniform-eviction point while the
        # layers are free to differ, as they are in the engine form. The realized cache is
        # then ragged ACROSS layers, which the reading-time question prefill can only survive
        # under the per-layer mask scope (perlayer_masks); the press declares that need
        # through ``requires_perlayer_masks`` and the pipeline/engine seams read the
        # declaration method-blindly. Mutually exclusive with rectangle_cap (two different
        # answers to the same realization question), and ranked by the window score.
        per_layer: bool = False
        # The RANK SOURCE for the allocator:
        #   "reconstruction" -- KVzip's repeat-pass context-reconstruction score; inherits
        #       KVzipPress.__call__, hence the repeat pass and its tokenizer.
        #   "window" -- the SnapKV-pooled observation-window attention (w(T) rows, kernel-7
        #       max pool, GQA group sum), the rank of the engine form. With "window" the press
        #       runs NO repeat pass and resolves NO tokenizer, so it runs on the CPU fixture.
        # None (the default) resolves to "reconstruction", or to "window" when per_layer is
        # set, the only score the per-layer form runs on.
        score_source: Optional[str] = None

        @property
        def identifier(self) -> str:
            # Each form is its own implementation version (ContourKV, ContourKVEnforced,
            # ContourKVPerLayer in methods.json).
            if self.per_layer:
                return "contourkv-perlayer-v1"
            # The window score gets its own identifier, so its results are never labelled
            # as the reconstruction-scored forms.
            suffix = "-window" if self.score_source == "window" else ""
            if self.rectangle_cap:
                return f"contourkv-enforced{suffix}-v1"
            return f"contourkv{suffix}-v1"

        def __post_init__(self) -> None:
            super().__post_init__()
            if (
                isinstance(self.kept_tokens_per_kv_head, bool)
                or not isinstance(self.kept_tokens_per_kv_head, int)
                or self.kept_tokens_per_kv_head < 1
            ):
                raise ContourKVError("kept_tokens_per_kv_head must be an integer of at least 1")
            if not isinstance(self.rectangle_cap, bool):
                raise ContourKVError("rectangle_cap must be a boolean flag")
            if not isinstance(self.per_layer, bool):
                raise ContourKVError("per_layer must be a boolean flag")
            if self.per_layer and self.rectangle_cap:
                raise ContourKVError(
                    "per_layer and rectangle_cap are mutually exclusive: they are two "
                    "different realizations of the same matched-memory budget (one "
                    "rectangle per layer vs one base_s rectangle everywhere)"
                )
            if self.score_source is None:
                self.score_source = "window" if self.per_layer else "reconstruction"
            if self.score_source not in ("reconstruction", "window"):
                raise ContourKVError(
                    f"score_source must be 'reconstruction' or 'window', got "
                    f"{self.score_source!r}"
                )
            if self.per_layer and self.score_source != "window":
                raise ValueError(
                    "per_layer=True ranks by the window score only; leave score_source unset "
                    "or pass score_source='window'"
                )
            # Declared capability, read method-blindly by runner/harness_backend (the
            # kvpress pipeline) and engine/generation (the needle case) to open the
            # per-layer mask scope. A plain attribute, False unless per_layer.
            self.requires_perlayer_masks = bool(self.per_layer)

        # ------------------------------------------- attachment (rank-source split)
        @contextmanager
        def __call__(self, model):
            """Attach the press. ``score_source='reconstruction'`` is the inherited KVzip
            attachment verbatim (tokenizer + repeat pass + compress_post); the
            ``'window'`` rank needs neither, so it takes its own attachment below."""
            if self.score_source == "window":
                with self._window_rank_attachment(model):
                    yield
                return
            with super().__call__(model):
                yield

        @contextmanager
        def _window_rank_attachment(self, model):
            """The repeat-pass-free attachment for the ``window`` rank.

            Structurally the BasePress attachment (kvpress base_press.py __call__): one
            forward hook per attention module for the duration of the context prefill,
            removed on exit, then the press's own ``compress_post``. The hook computes the
            SnapKV-pooled observation-window score for that layer from the tensors the
            prefill already produced -- no reconstruction repeat pass, no
            ``AutoTokenizer.from_pretrained``, hence no repository id and no CPU-fixture
            exclusion. The kvzip trigger convention (compress only when the ratio is
            positive) does NOT apply here: this press's budget is base_s and
            ``compress_post`` is its own trigger (it returns early when ctx <= base_s).
            """
            language_model = (
                model.model.language_model if hasattr(model.model, "language_model") else model.model
            )
            # per-context state: a press instance is entered once per example, so a stale
            # score tensor from the previous context must never reach this one's allocator
            self.score_val = None
            self._cache = None
            hooks = []
            try:
                for layer in language_model.layers:
                    hooks.append(
                        layer.self_attn.register_forward_hook(
                            self._window_rank_hook, with_kwargs=True
                        )
                    )
                yield
            finally:
                for hook in hooks:
                    hook.remove()
            try:
                self.compress_post(model)
            finally:
                # the same release KVzipPress.__call__ performs after its own compression:
                # a press instance is entered once per EXAMPLE, so neither the scored
                # tensor nor the compressed cache may outlive the context that made them
                self._reset_internal_parameters()

        def _window_rank_hook(self, module, input, kwargs, output):
            """Score one layer's doc keys by the ``window`` rank during the prefill."""
            hidden_states = kwargs["hidden_states"]
            cache = kwargs["past_key_values"]
            q_len = int(hidden_states.shape[1])
            # BasePress convention: prefill only; a decode step inside the context is a
            # no-op (base_press.py forward_hook).
            if int(kwargs["cache_position"][-1]) > q_len:
                return output
            layer_idx = int(module.layer_idx)
            keys, _values = extract_keys_and_values(cache, layer_idx)
            bsz, n_kv, n_keys, _head_dim = keys.shape
            if bsz != 1:
                raise ContourKVError("the ContourKV press supports batch size 1 only")
            self._cache = cache
            if self.score_val is None or int(self.score_val.shape[-1]) != n_keys:
                # (re)size to the CURRENT key axis. A one-shot context prefill allocates
                # once; a chunked prefill rescores the whole axis per chunk, the window
                # always being the cache's own tail, and the last chunk stands.
                n_layers = int(module.config.num_hidden_layers)
                self.score_val = torch.zeros(
                    (n_layers, 1, n_kv, n_keys), dtype=torch.float32, device=keys.device
                )
            per_kv = self._window_rank_by_cell(
                module, hidden_states, keys, kwargs["position_embeddings"]
            )
            for kv in range(n_kv):
                self.score_val[layer_idx, 0, kv, :] = per_kv[kv].to(self.score_val.device)
            return output

        def _window_rank_by_cell(
            self, module, hidden_states, keys, position_embeddings
        ) -> Dict[int, torch.Tensor]:
            """(kv -> (n_keys,)) ``window``-rank scores for one layer.

            The observation window is the last w(base_s) prompt positions (recency_floor,
            the SAME rows the floor keeps). The post-rotary query rows are recomputed the
            kvpress SnapKV way -- pre-RoPE q_proj on the window hidden states, RoPE applied
            at the window's own (cos, sin) -- and the keys are the cache's post-rotary keys,
            so both operands are the post-rotary tensors the engine rule reads off its q/k
            seams. The reduction is then ``window_rank_scores_from_rows`` verbatim.
            """
            bsz, n_kv, n_keys, head_dim = keys.shape
            window = recency_floor(int(self.kept_tokens_per_kv_head), n_keys)
            # the window rows are the cache's TAIL, so they are rows of THIS forward only
            # while w <= q_len; a shorter forward (a chunked prefill's last chunk) narrows
            # the window to the rows it actually carries rather than scoring wrong rows
            window = window[-int(hidden_states.shape[1]):] if window else window
            w = len(window)
            if w == 0:
                return {kv: torch.zeros(n_keys, device=keys.device) for kv in range(n_kv)}
            num_heads = int(module.config.num_attention_heads)
            rep = max(1, num_heads // n_kv)
            cos, sin = position_embeddings
            cos, sin = cos[:, -w:], sin[:, -w:]
            q = get_prerope_query_states(module, hidden_states[:, -w:])  # (1, Hq, w, hd)
            q = (q * cos.unsqueeze(1)) + (rotate_half(q) * sin.unsqueeze(1))
            scaling = float(getattr(module, "scaling", None) or float(head_dim) ** -0.5)
            softcap = getattr(module.config, "attn_logit_softcapping", None)
            softcap = None if softcap in (None, 0, 0.0) else float(softcap)
            return window_rank_scores_from_rows(
                q[0], keys[0], scaling, softcap, window, n_kv, rep
            )

        # ------------------------------------------------------- allocation
        def compress_post(self, model):
            """Replace the KVzip global-topk allocation with the floor-only allocation and
            evict each layer physically to its realized rectangle (real bytes)."""
            if self.score_val is None:
                return
            n_layer, bsz, n_kv, ctx = self.score_val.shape
            if bsz != 1:
                raise ContourKVError("the ContourKV press supports batch size 1 only")
            base_s = int(self.kept_tokens_per_kv_head)
            if ctx <= base_s:
                return
            score_by_cell: Dict[Cell, torch.Tensor] = {
                (layer, kv): self.score_val[layer, 0, kv, :ctx].float()
                for layer in range(n_layer)
                for kv in range(n_kv)
            }
            total_budget = base_s * n_layer * n_kv
            if self.per_layer:
                # Per-layer: spend the REALIZED-RECTANGLE budget (sum_l R_l == base_s * n_layer)
                # instead of the ragged per-cell budget, so each layer gets its own width.
                assign, rectangles, _diag = perlayer_rectangle_allocate(
                    score_by_cell, base_s, n_layer, n_kv
                )
                # Per-layer realization (uniform_across_layers=False): every layer takes its
                # OWN per-head-maximum rectangle -- which the allocation made equal to R_l --
                # and the existing top-up convention fills the within-layer shortfall with the
                # cell's own next-best keys. The resulting cache is ragged ACROSS layers, which
                # only the per-layer mask scope can prefill a question against; the press
                # declares that need through requires_perlayer_masks.
                selections, _shaped = build_layer_selections(
                    assign,
                    score_by_cell,
                    n_layer,
                    n_kv,
                    ctx,
                    device=self.score_val.device,
                    uniform_across_layers=False,
                )
                realized = [int(selection.shape[-1]) for selection in selections]
                if realized != list(rectangles) or sum(realized) != base_s * n_layer:
                    raise ContourKVError(
                        f"per-layer realization {realized} does not match the allocated "
                        f"rectangles {list(rectangles)} at the budget {base_s * n_layer}"
                    )
            else:
                assign, _diag = floor_only_allocate(
                    score_by_cell,
                    base_s,
                    total_budget,
                    cell_cap=base_s if self.rectangle_cap else None,
                )
                # The reading-time press evicts the DOCUMENT cache and the model then prefills
                # the question in a separate multi-token forward whose causal mask is built once
                # from layer 0 (create_causal_mask / get_mask_sizes). A per-layer-ragged cache
                # mismatches that shared mask, so this realization is uniform
                # ACROSS layers.
                selections, _shaped = build_layer_selections(
                    assign,
                    score_by_cell,
                    n_layer,
                    n_kv,
                    ctx,
                    device=self.score_val.device,
                    uniform_across_layers=True,
                    forced_rectangle=base_s if self.rectangle_cap else None,
                )
            for layer_idx, selection in enumerate(selections):
                cache_layer = self._cache.layers[layer_idx]
                keys, values = cache_layer.keys, cache_layer.values
                index = selection.to(keys.device)
                gather_k = index.unsqueeze(-1).expand(1, n_kv, index.shape[-1], keys.shape[-1])
                gather_v = index.unsqueeze(-1).expand(1, n_kv, index.shape[-1], values.shape[-1])
                cache_layer.keys = torch.gather(keys, 2, gather_k).contiguous()
                cache_layer.values = torch.gather(values, 2, gather_v).contiguous()
