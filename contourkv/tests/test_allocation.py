"""CPU-only smoke gates for the ContourKV allocation.

These are the invariants a deployment depends on, checked on synthetic per-cell scores with no
model, no kvpress and no GPU. They are deliberately small and fast; the exhaustive gates for
this allocator are kvbench/tests/test_contourkv_press.py in this repository, and the 66
strict-mask gates ship beside this file.

  A. BUDGET EXACTNESS of the capped walk: with rectangle_cap the total kept is exactly
     base_s * n_layers * n_kv and every cell holds exactly base_s, which is what puts realized
     bytes at the uniform-eviction point.
  B. FLOOR CONTAINMENT: every cell keeps its recency floor in every form (uncapped, capped,
     per-layer), including under a fully tied score field, and the uncapped walk is one
     global score threshold over the keys outside the floors.
  C. PER-LAYER RECTANGLE EXACTNESS: the per-layer walk spends sum over layers of R_l ==
     base_s * n_layers exactly, and the realization widths equal those rectangles.
  D. REALIZATION NEVER DROPS AN ALLOCATED KEY: each layer selection is a sorted, strictly
     increasing superset of every cell's kept set.
  E. DETERMINISM: repeated calls agree exactly, and the pure stdlib reference agrees with the
     tensor path it mirrors.
"""

from __future__ import annotations

import torch

from contourkv import (
    build_layer_selections,
    floor_only_allocate,
    floor_only_reference,
    perlayer_rectangle_allocate,
    perlayer_rectangle_reference,
    presort_cell_scores,
    recency_floor,
    remainder_fill_capped,
    window_size,
)

N_LAYERS, N_KV, N_KEYS = 3, 4, 64
BASE_S = 16


def _scores(seed: int = 0, n_keys: int = N_KEYS, heavy_tail: bool = False):
    """A synthetic per-cell score field. ``heavy_tail`` concentrates mass on one cell, which is
    the shape that makes an uncapped realization pad every layer to one hot cell's width."""
    generator = torch.Generator().manual_seed(seed)
    scores = {}
    for layer in range(N_LAYERS):
        for kv in range(N_KV):
            row = torch.rand(n_keys, generator=generator)
            if heavy_tail and (layer, kv) == (1, 2):
                row = row + 10.0
            scores[(layer, kv)] = row
    return scores


def _cells(scores):
    return list(scores.keys())


# --------------------------------------------------------------------------- A


def test_capped_walk_spends_the_budget_exactly():
    scores = _scores(seed=1)
    total = BASE_S * N_LAYERS * N_KV
    assign, diag = floor_only_allocate(scores, BASE_S, total, cell_cap=BASE_S)
    assert sum(len(v) for v in assign.values()) == total
    assert all(len(v) == BASE_S for v in assign.values())
    assert diag["variant"] == "floor_only_capped"


def test_capped_walk_holds_the_cap_under_a_heavy_tail():
    """One dominant cell cannot take the whole budget once the cap is on. Uncapped, the same
    field concentrates and the realized rectangle follows the hottest cell."""
    scores = _scores(seed=2, heavy_tail=True)
    total = BASE_S * N_LAYERS * N_KV
    capped, _ = floor_only_allocate(scores, BASE_S, total, cell_cap=BASE_S)
    uncapped, _ = floor_only_allocate(scores, BASE_S, total)
    assert max(len(v) for v in capped.values()) == BASE_S
    assert len(uncapped[(1, 2)]) > BASE_S
    # both allocations spend the same total budget; only its shape differs
    assert sum(len(v) for v in uncapped.values()) == total


def test_remainder_fill_capped_skips_full_cells():
    cells = [(0, 0), (0, 1)]
    g_sorted = [(9.0, (0, 0), p) for p in range(10)] + [(1.0, (0, 1), p) for p in range(10)]
    kept = {cell: set() for cell in cells}
    granted = {cell: 0 for cell in cells}
    additions = remainder_fill_capped(g_sorted, kept, remainder=6, cell_cap=3, granted_by_cell=granted)
    assert len(additions) == 6
    assert granted == {(0, 0): 3, (0, 1): 3}


# --------------------------------------------------------------------------- B


def test_floor_is_contained_in_every_form():
    scores = _scores(seed=3)
    total = BASE_S * N_LAYERS * N_KV
    floors = {cell: set(recency_floor(BASE_S, N_KEYS)) for cell in _cells(scores)}
    assert all(len(f) == min(window_size(BASE_S), BASE_S, N_KEYS) for f in floors.values())

    uncapped, _ = floor_only_allocate(scores, BASE_S, total)
    capped, _ = floor_only_allocate(scores, BASE_S, total, cell_cap=BASE_S)
    perlayer, _rect, _diag = perlayer_rectangle_allocate(scores, BASE_S, N_LAYERS, N_KV)

    for cell, floor in floors.items():
        assert floor <= set(uncapped[cell])
        assert floor <= set(capped[cell])
        assert floor <= set(perlayer[cell])


def test_uncapped_walk_is_one_global_threshold():
    """Outside the floors, the uncapped walk keeps exactly the keys whose score clears one
    threshold shared by every cell: every kept key outranks every dropped key."""
    scores = _scores(seed=4)
    total = BASE_S * N_LAYERS * N_KV
    assign, diag = floor_only_allocate(scores, BASE_S, total)
    floor = set(recency_floor(BASE_S, N_KEYS))
    granted, dropped = [], []
    for cell, row in scores.items():
        kept = set(assign[cell])
        for pos, value in enumerate(row.tolist()):
            if pos in floor:
                continue
            (granted if pos in kept else dropped).append(value)
    assert len(granted) == diag["remainder"] == total - diag["floor_total"]
    assert min(granted) > max(dropped)


def test_floor_survives_a_fully_tied_score_field():
    scores = {cell: torch.zeros(N_KEYS) for cell in _scores(seed=5)}
    total = BASE_S * N_LAYERS * N_KV
    assign, _ = floor_only_allocate(scores, BASE_S, total, cell_cap=BASE_S)
    floor = set(recency_floor(BASE_S, N_KEYS))
    assert all(floor <= set(v) for v in assign.values())
    assert all(len(v) == BASE_S for v in assign.values())


# --------------------------------------------------------------------------- C


def test_perlayer_rectangles_are_exact():
    scores = _scores(seed=6)
    assign, rectangles, diag = perlayer_rectangle_allocate(scores, BASE_S, N_LAYERS, N_KV)
    assert sum(rectangles) == BASE_S * N_LAYERS == diag["rectangle_total"]
    for layer in range(N_LAYERS):
        widest = max(len(assign[(layer, kv)]) for kv in range(N_KV))
        assert widest == rectangles[layer]
    selections, _shaped = build_layer_selections(
        assign, scores, N_LAYERS, N_KV, N_KEYS, uniform_across_layers=False
    )
    assert [int(s.shape[-1]) for s in selections] == list(rectangles)


def test_capped_realization_is_the_uniform_rectangle():
    scores = _scores(seed=7, heavy_tail=True)
    total = BASE_S * N_LAYERS * N_KV
    assign, _ = floor_only_allocate(scores, BASE_S, total, cell_cap=BASE_S)
    selections, shaped = build_layer_selections(
        assign, scores, N_LAYERS, N_KV, N_KEYS,
        uniform_across_layers=True, forced_rectangle=BASE_S,
    )
    assert [int(s.shape[-1]) for s in selections] == [BASE_S] * N_LAYERS
    assert shaped.rectangular_total == BASE_S * N_LAYERS * N_KV


# --------------------------------------------------------------------------- D


def test_realization_is_a_sorted_superset_of_the_allocation():
    scores = _scores(seed=8)
    total = BASE_S * N_LAYERS * N_KV
    assign, _ = floor_only_allocate(scores, BASE_S, total)
    selections, _shaped = build_layer_selections(
        assign, scores, N_LAYERS, N_KV, N_KEYS, uniform_across_layers=True
    )
    for layer, selection in enumerate(selections):
        assert selection.shape[:2] == (1, N_KV)
        for kv in range(N_KV):
            row = selection[0, kv].tolist()
            assert row == sorted(row)
            assert len(set(row)) == len(row)
            assert set(assign[(layer, kv)]) <= set(row)


# --------------------------------------------------------------------------- E


def test_allocation_is_deterministic():
    total = BASE_S * N_LAYERS * N_KV
    first, _ = floor_only_allocate(_scores(seed=9), BASE_S, total, cell_cap=BASE_S)
    second, _ = floor_only_allocate(_scores(seed=9), BASE_S, total, cell_cap=BASE_S)
    assert first == second
    a, _r1, _d1 = perlayer_rectangle_allocate(_scores(seed=9), BASE_S, N_LAYERS, N_KV)
    b, _r2, _d2 = perlayer_rectangle_allocate(_scores(seed=9), BASE_S, N_LAYERS, N_KV)
    assert a == b


def test_pure_reference_matches_the_tensor_path():
    scores = _scores(seed=10)
    cells = _cells(scores)
    n_by_cell = {cell: N_KEYS for cell in cells}
    total = BASE_S * N_LAYERS * N_KV
    g_sorted = presort_cell_scores(scores)

    for cap in (None, BASE_S):
        tensor_assign, tensor_diag = floor_only_allocate(scores, BASE_S, total, cell_cap=cap)
        ref_assign, ref_diag = floor_only_reference(
            cells, n_by_cell, BASE_S, total, g_sorted, cell_cap=cap
        )
        assert tensor_assign == ref_assign
        assert tensor_diag == ref_diag

    tensor_assign, tensor_rect, tensor_diag = perlayer_rectangle_allocate(
        scores, BASE_S, N_LAYERS, N_KV
    )
    ref_assign, ref_rect, ref_diag = perlayer_rectangle_reference(
        cells, n_by_cell, BASE_S, N_LAYERS, N_KV, g_sorted
    )
    assert tensor_assign == ref_assign
    assert tensor_rect == ref_rect
    assert tensor_diag == ref_diag
