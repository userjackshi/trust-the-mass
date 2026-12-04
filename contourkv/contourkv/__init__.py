"""ContourKV: training-free KV-cache eviction from a recency floor and one global rank threshold.

ContourKV is the allocation rule deployed in "Trust the Mass: Forced Weights in KV-Cache
Eviction" (Shi and Gu, 2026, arXiv:2608.25230). It uses one importance score ``r`` and one
threshold ``tau`` shared by every layer and head. Each (layer, KV-head) cell keeps a recency
floor ``F`` of its last positions unconditionally plus every key outside the floor whose score
clears the threshold, where ``tau`` is set so that the cache averages ``s`` entries per cell.
Budget therefore flows across cells by rank instead of by a per-cell quota. With
``rectangle_cap=True`` the budget is enforced instead: every cell keeps exactly ``s`` entries,
its floor and its own highest-ranked keys. The score is either KVzip's context-reconstruction
score, which the reading-time press inherits unmodified by subclassing the kvpress KVzip press
so that the two methods differ only in the allocation, or SnapKV's observation-window score,
which needs no second pass and is the score a generation-time rule can compute for itself.
Nothing is trained, and no model weight is touched.

The package ships that rule in the two attachments the paper measured, a reading-time press
family conforming to the kvpress press protocol (``contourkv.press``) and a generation-time
eviction rule conforming to an engine protocol documented in ``contourkv.engine_rule``, plus
the strict per-layer mask facility (``contourkv.perlayer_masks``) that makes a cache ragged
across layers usable at reading time and the pure rectangle accounting
(``contourkv.budget_shape``) that turns a ragged allocation into the rectangles a physical
cache can hold. Results are in the paper (Appendix D).

The user-facing names are ``ContourKVPress`` and ``ContourKVEngineRule``; the identifier
strings they report (``contourkv-enforced-v1`` and its siblings) match the method versions in
kvbench/configs/methods.json.
"""

from __future__ import annotations

__version__ = "0.1.0"

from . import press as _press
from .budget_shape import (
    BudgetShapeError,
    LayerRectangle,
    RectangularizedBudget,
    rectangularize_layer_budgets,
)
from .engine_rule import (
    IMPLEMENTATION_VERSION as ENGINE_IMPLEMENTATION_VERSION,
)
from .engine_rule import (
    REGISTRY_ID as ENGINE_REGISTRY_ID,
)
from .engine_rule import (
    EvictionContext,
    ContourKVEngineError,
    ContourKVEngineRule,
)
from .perlayer_masks import (
    PerLayerMaskError,
    PerLayerMaskStats,
    build_question_mask,
    perlayer_question_masks,
)
from .press import (
    SNAP_KERNEL,
    SNAP_POOL,
    ContourKVError,
    build_layer_selections,
    floor_only_allocate,
    floor_only_reference,
    perlayer_rectangle_allocate,
    perlayer_rectangle_reference,
    presort_cell_scores,
    recency_floor,
    remainder_fill,
    remainder_fill_capped,
    snapkv_pool,
    window_rank_scores,
    window_rank_scores_from_rows,
    window_size,
)

# The reading-time press subclasses the kvpress KVzip press, so it exists only when kvpress is
# installed. Everything else in the package, including the whole allocator and the mask
# facility, imports torch alone. ``ContourKVPress`` is None without kvpress rather than an
# ImportError at package import, so an allocator-only or engine-only user is not blocked.
ContourKVPress = getattr(_press, "ContourKVPress", None)
KVPRESS_AVAILABLE = bool(getattr(_press, "_KVPRESS_AVAILABLE", False))

__all__ = [
    "__version__",
    # reading-time press
    "ContourKVPress",
    "KVPRESS_AVAILABLE",
    "ContourKVError",
    # allocation
    "recency_floor",
    "window_size",
    "presort_cell_scores",
    "remainder_fill",
    "remainder_fill_capped",
    "floor_only_allocate",
    "floor_only_reference",
    "perlayer_rectangle_allocate",
    "perlayer_rectangle_reference",
    "build_layer_selections",
    # window rank
    "window_rank_scores",
    "window_rank_scores_from_rows",
    "snapkv_pool",
    "SNAP_KERNEL",
    "SNAP_POOL",
    # generation-time rule
    "ContourKVEngineRule",
    "ContourKVEngineError",
    "EvictionContext",
    "ENGINE_REGISTRY_ID",
    "ENGINE_IMPLEMENTATION_VERSION",
    # per-layer masks
    "perlayer_question_masks",
    "build_question_mask",
    "PerLayerMaskError",
    "PerLayerMaskStats",
    # rectangle accounting
    "rectangularize_layer_budgets",
    "RectangularizedBudget",
    "LayerRectangle",
    "BudgetShapeError",
]
