"""Verification gate for the ContourKV press.

Anything implemented in the bench ships with a verification gate against its reference
before it may appear in any table. This gate checks, on CPU with no downloads:

  * the embedded pure floor_only reference against hand-computed fixtures (the recency
    floors, the global remainder order, and ties);
  * the press's tensor allocation path against the pure reference for EXACT agreement
    on synthetic per-cell scores, uncapped, capped and per layer;
  * sabotage checks proving each comparison can fail (a broken allocator diverges from
    the reference);
  * the w(T) formula pinned at w(256)=32, w(512)=32, w(64)=32, w(16)=8;
  * the per-layer rectangularization used for physical realization, and the press forms
    end to end on a tiny GQA model;
  * KVzip's attention sinks, which the reconstruction-scored forms keep in every cell.
"""

from __future__ import annotations

import random

import pytest
import torch

from kvbench.presses.contourkv import (
    ContourKVError,
    build_layer_selections,
    floor_only_allocate,
    floor_only_reference,
    recency_floor,
    remainder_fill,
    window_size,
)


# --------------------------------------------------------------------------- #
# w(T) window and recency floor: pinned committed values
# --------------------------------------------------------------------------- #


def test_window_size_pinned_committed_values() -> None:
    assert window_size(256) == 32
    assert window_size(512) == 32
    assert window_size(64) == 32
    assert window_size(16) == 8
    # boundaries of the max(1, min(32, T//2)) form
    assert window_size(1) == 1
    assert window_size(2) == 1
    assert window_size(63) == 31


def test_recency_floor_hand_computed() -> None:
    assert recency_floor(64, 100) == list(range(68, 100))  # w=32, last 32 positions
    assert recency_floor(16, 10) == [2, 3, 4, 5, 6, 7, 8, 9]  # w=min(8,16,10)=8
    assert recency_floor(4, 100) == [98, 99]  # w=min(2,4,100)=2
    assert recency_floor(64, 20) == list(range(0, 20))  # w capped to n=20
    assert recency_floor(64, 0) == []  # no keys -> empty floor


# --------------------------------------------------------------------------- #
# Pure floor_only reference: hand-computed fixtures (floors, remainder, ties)
# --------------------------------------------------------------------------- #

_A = (0, 0)
_B = (0, 1)
# scores chosen so the global (-score, cell, pos) order and the tie handling are
# hand-traceable; positions 4 of each cell are the recency floors and must be SKIPPED
# by the remainder even though 0.8 (A4) and 0.7 (B4) rank high.
_SCORES = {
    _A: [0.9, 0.1, 0.5, 0.2, 0.8],
    _B: [0.3, 0.95, 0.5, 0.5, 0.7],
}
_N_BY_CELL = {_A: 5, _B: 5}


def _independent_g_sorted(scores):
    """Build the global rank order the test's own way (independent of the module)."""
    entries = []
    for cell, row in scores.items():
        for pos, value in enumerate(row):
            entries.append((float(value), cell, int(pos)))
    entries.sort(key=lambda item: (-item[0], item[1], item[2]))
    return entries


def test_pure_reference_small_budget_floor_plus_two() -> None:
    g_sorted = _independent_g_sorted(_SCORES)
    # T=2 -> w=1 -> floor is [4] per cell; base_s=2, total_budget=4, remainder=2.
    assign, diag = floor_only_reference([_A, _B], _N_BY_CELL, T=2, total_budget=4, g_sorted=g_sorted)
    assert assign[_A] == [0, 4]  # floor 4 + top remainder A0 (0.9)
    assert assign[_B] == [1, 4]  # floor 4 + top remainder B1 (0.95)
    assert diag["floor_total"] == 2
    assert diag["remainder"] == 2
    assert diag["granted"] == 0
    assert diag["n_demoted"] == 0
    assert diag["variant"] == "floor_only"


def test_pure_reference_larger_budget_ties_and_skip_kept() -> None:
    g_sorted = _independent_g_sorted(_SCORES)
    # T=4 -> w=2 -> floor is [3, 4] per cell; base_s=4, total_budget=8, remainder=4.
    # A4/B4/B3 (floors) must be skipped; the 0.5 tie resolves A2 before B2 (cell then
    # pos), and B3 -- though it scores 0.5 -- is already a floor and is skipped.
    assign, diag = floor_only_reference([_A, _B], _N_BY_CELL, T=4, total_budget=8, g_sorted=g_sorted)
    assert assign[_A] == [0, 2, 3, 4]  # floor {3,4} + A0(0.9) + A2(0.5)
    assert assign[_B] == [1, 2, 3, 4]  # floor {3,4} + B1(0.95) + B2(0.5)
    assert diag["remainder"] == 4
    assert sum(diag["budgets"]) == 8


def test_remainder_fill_respects_ties_and_kept() -> None:
    g_sorted = _independent_g_sorted(_SCORES)
    kept = {_A: {4}, _B: {4}}
    # take exactly the tie block: B1(0.95), A0(0.9) already ahead; ask for enough to
    # reach the 0.5 tie and confirm A2 precedes B2 precedes B3.
    additions = remainder_fill(g_sorted, kept, remainder=5)
    assert additions == [(_B, 1), (_A, 0), (_A, 2), (_B, 2), (_B, 3)]


# --------------------------------------------------------------------------- #
# Tensor allocation path vs the pure reference: exact agreement
# --------------------------------------------------------------------------- #


def _random_scores(n_layers, n_kv, n_keys, seed, *, round_to=None):
    generator = random.Random(seed)
    scores = {}
    for layer in range(n_layers):
        for kv in range(n_kv):
            row = [generator.random() for _ in range(n_keys)]
            if round_to is not None:  # force ties to exercise the tie tiebreak
                row = [round(value, round_to) for value in row]
            scores[(layer, kv)] = row
    return scores


@pytest.mark.parametrize("seed", [1, 7, 19, 101, 257])
@pytest.mark.parametrize("round_to", [None, 1])
def test_tensor_path_matches_pure_reference(seed: int, round_to) -> None:
    n_layers, n_kv, n_keys = 3, 2, 24
    scores = _random_scores(n_layers, n_kv, n_keys, seed, round_to=round_to)
    cell_ids = list(scores.keys())
    n_by_cell = {cell: n_keys for cell in cell_ids}
    g_sorted = _independent_g_sorted(scores)
    for base_s in (2, 4, 8, 16):
        total_budget = base_s * len(cell_ids)
        reference, ref_diag = floor_only_reference(cell_ids, n_by_cell, base_s, total_budget, g_sorted)
        score_tensors = {cell: torch.tensor(scores[cell], dtype=torch.float32) for cell in cell_ids}
        tensor_assign, tensor_diag = floor_only_allocate(score_tensors, base_s, total_budget)
        assert tensor_assign == reference, f"mismatch at seed={seed} base_s={base_s} round={round_to}"
        assert tensor_diag == ref_diag
        # floor_only invariants: no water-fill grant, no dedup demotion
        assert tensor_diag["granted"] == 0 and tensor_diag["n_demoted"] == 0
        # the total kept never exceeds the budget and never drops a floor
        assert sum(tensor_diag["budgets"]) <= total_budget


def test_tensor_path_floor_dominates_when_budget_is_all_floor() -> None:
    # base_s small enough that the floors already fill the budget: remainder 0.
    scores = _random_scores(2, 2, 10, seed=3)
    score_tensors = {cell: torch.tensor(row, dtype=torch.float32) for cell, row in scores.items()}
    assign, diag = floor_only_allocate(score_tensors, T=2, total_budget=1 * 4)
    assert diag["remainder"] == 0
    for cell, kept in assign.items():
        assert kept == recency_floor(2, 10)  # exactly the floor, nothing added


def test_sabotage_broken_allocator_diverges_from_reference() -> None:
    """A floor-skipping allocator must disagree with the reference on some input, so
    the exact-agreement test above is not vacuous."""
    scores = _random_scores(2, 2, 16, seed=5)
    cell_ids = list(scores.keys())
    n_by_cell = {cell: 16 for cell in cell_ids}
    g_sorted = _independent_g_sorted(scores)
    base_s, total_budget = 4, 4 * len(cell_ids)
    reference, _ = floor_only_reference(cell_ids, n_by_cell, base_s, total_budget, g_sorted)

    # broken variant: pure global top-k (KVzip allocation) with NO recency floor.
    broken = {cell: [] for cell in cell_ids}
    for _value, cell, pos in g_sorted:
        if sum(len(v) for v in broken.values()) >= total_budget:
            break
        broken[cell].append(pos)
    broken = {cell: sorted(v) for cell, v in broken.items()}
    assert broken != reference, "the broken allocator coincided with the reference; test is vacuous"


# --------------------------------------------------------------------------- #
# Per-layer rectangularization for physical realization
# --------------------------------------------------------------------------- #


def test_build_layer_selections_rectangularizes_and_tops_up() -> None:
    n_layers, n_kv, n_keys = 1, 2, 6
    assign = {(0, 0): [4], (0, 1): [1, 3, 5]}
    # head 0 keeps just its floor {4}; head 1 keeps 3 -> layer rectangle is 3.
    scores = {
        (0, 0): torch.tensor([0.9, 0.1, 0.8, 0.2, 0.0, 0.05]),  # next-best not-kept: 0,2
        (0, 1): torch.tensor([0.3, 0.9, 0.2, 0.8, 0.1, 0.7]),
    }
    selections, shaped = build_layer_selections(assign, scores, n_layers, n_kv, n_keys)
    assert shaped.per_layer_rectangle == (3,)
    layer0 = selections[0]
    assert tuple(layer0.shape) == (1, 2, 3)
    assert layer0[0, 0].tolist() == [0, 2, 4]  # floor 4 topped up by 0 and 2
    assert layer0[0, 1].tolist() == [1, 3, 5]  # already at the rectangle
    # every head's selection is a superset of its floor_only kept set, strictly sorted
    for kv in range(n_kv):
        kept_set = set(assign[(0, kv)])
        row = layer0[0, kv].tolist()
        assert kept_set.issubset(set(row))
        assert row == sorted(row) and len(set(row)) == len(row)


def test_build_layer_selections_rejects_rectangle_beyond_keys() -> None:
    assign = {(0, 0): [0, 1, 2, 3], (0, 1): [0]}
    scores = {(0, 0): torch.zeros(3), (0, 1): torch.zeros(3)}
    with pytest.raises(ContourKVError, match="exceeds"):
        build_layer_selections(assign, scores, n_layers=1, n_kv=2, n_keys=3)


def test_build_layer_selections_uniform_mode_is_globally_rectangular() -> None:
    """The reading-time realization: every layer is raised to the SAME global rectangle,
    not just its own per-head maximum, so the cache is uniform ACROSS layers.
    The default (per-layer) mode leaves layers ragged; the per-cell floor_only kept set is
    preserved in BOTH modes -- the extra width is padding only."""
    # layer 0 keeps 3 per head, layer 1 keeps 1 per head: genuinely ragged across layers.
    assign = {(0, 0): [1, 3, 5], (0, 1): [0, 2, 4], (1, 0): [5], (1, 1): [3]}
    scores = {
        (0, 0): torch.tensor([0.1, 0.9, 0.2, 0.8, 0.3, 0.7]),
        (0, 1): torch.tensor([0.9, 0.1, 0.8, 0.2, 0.7, 0.3]),
        (1, 0): torch.tensor([0.5, 0.4, 0.3, 0.2, 0.1, 0.05]),  # next-best not-kept: 0, 1
        (1, 1): torch.tensor([0.05, 0.1, 0.2, 0.3, 0.4, 0.5]),  # next-best not-kept: 5, 4
    }
    # default per-layer mode: rectangles differ across layers (this is the pre-fix shape that
    # made the shared question-prefill mask mismatch and crash sdpa).
    sel_pl, shaped_pl = build_layer_selections(assign, scores, 2, 2, 6)
    assert shaped_pl.per_layer_rectangle == (3, 1)
    assert [s.shape[-1] for s in sel_pl] == [3, 1]

    # uniform mode: every layer raised to the global maximum (3), uniform across layers.
    sel_u, shaped_u = build_layer_selections(assign, scores, 2, 2, 6, uniform_across_layers=True)
    assert shaped_u.per_layer_rectangle == (3, 3)
    assert [tuple(s.shape) for s in sel_u] == [(1, 2, 3), (1, 2, 3)]
    # layer 1 topped up by its own next-best reconstruction keys, floor kept:
    assert sel_u[1][0, 0].tolist() == [0, 1, 5]  # kept 5 + next-best 0, 1
    assert sel_u[1][0, 1].tolist() == [3, 4, 5]  # kept 3 + next-best 4, 5
    # allocation untouched: every selection is a sorted, unique superset of its kept set.
    for layer in range(2):
        for kv in range(2):
            row = sel_u[layer][0, kv].tolist()
            assert set(assign[(layer, kv)]).issubset(set(row))
            assert row == sorted(row) and len(set(row)) == len(row)


def _gqa_llama(n_layers: int = 2):
    """A tiny real GQA model mirroring Llama-3.1-8B's 32 query / 8 KV head geometry."""
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=128,
            num_hidden_layers=n_layers,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=4,
            max_position_embeddings=4096,
            eos_token_id=None,
            pad_token_id=0,
            attention_dropout=0.0,
        )
        config._attn_implementation = "sdpa"
        return LlamaForCausalLM(config).eval()


def test_contourkv_press_realizes_a_decodable_uniform_cache() -> None:
    """Regression: on the real GQA (32 q / 8 KV) architecture, a cache ragged ACROSS layers
    crashes the shared-mask question prefill, and the
    patched press evicts to a globally uniform rectangle the model can decode with."""
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover - kvpress is a hard bench dependency
        pytest.skip("kvpress not importable in this environment")
    from transformers import DynamicCache

    from kvbench.presses.contourkv import ContourKVPress

    n_layer, n_kv, n_q, ctx, base_s = 2, 8, 32, 48, 8
    model = _gqa_llama(n_layer)
    config = model.config

    def prefill_document() -> DynamicCache:
        document = torch.randint(0, config.vocab_size, (1, ctx))
        cache = DynamicCache(config=config)
        with torch.inference_mode():
            model(input_ids=document, past_key_values=cache, use_cache=True)
        return cache

    def question_prefill(cache: DynamicCache):
        # The engine drives the query-agnostic question as a SEPARATE forward at the document's
        # trailing positions (generation.py _prefill); q_len > 1 forces an explicit causal mask.
        question = torch.randint(0, config.vocab_size, (1, n_q))
        positions = torch.arange(ctx, ctx + n_q, dtype=torch.long)
        with torch.inference_mode():
            return model(
                input_ids=question,
                past_key_values=cache,
                use_cache=True,
                cache_position=positions,
                position_ids=positions.unsqueeze(0),
            )

    # (1) The DEFECT geometry: a cache ragged across layers (the pre-fix per-layer realization)
    # crashes on dim 3 -- the mask is sized from layer 0 but a wider layer's scores disagree.
    ragged = prefill_document()
    for layer_index, keep in enumerate((6, 18)):
        layer = ragged.layers[layer_index]
        layer.keys = layer.keys[:, :, :keep, :].contiguous()
        layer.values = layer.values[:, :, :keep, :].contiguous()
    with pytest.raises(RuntimeError, match="non-singleton dimension 3"):
        question_prefill(ragged)

    # (2) The FIX: craft scores whose floor_only allocation is genuinely ragged per layer
    # (layer 0 wins the global remainder, layer 1 stays at its floor), then run the real press.
    score = torch.zeros(n_layer, 1, n_kv, ctx)
    for kv in range(n_kv):
        for position in range(8):
            score[0, 0, kv, position] = 8 - position
    score_by_cell = {
        (layer, kv): score[layer, 0, kv, :ctx].float()
        for layer in range(n_layer)
        for kv in range(n_kv)
    }
    assign, _ = floor_only_allocate(score_by_cell, base_s, base_s * n_layer * n_kv)
    _sel, shaped = build_layer_selections(assign, score_by_cell, n_layer, n_kv, ctx)
    assert len(set(shaped.per_layer_rectangle)) > 1  # the input is genuinely ragged (non-vacuous)

    cache = prefill_document()
    press = ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=base_s)
    press._cache = cache
    press.score_val = score.to(model.dtype)
    press.compress_post(model)  # reads only the score tensor and the cache

    lengths = [cache.layers[i].keys.shape[2] for i in range(n_layer)]
    assert len(set(lengths)) == 1  # uniform across layers -- the shared mask now serves them all
    assert lengths[0] == max(shaped.per_layer_rectangle)  # the global rectangle
    # the floor_only kept set survives inside every realized cell (allocation untouched).
    uniform_sel, _ = build_layer_selections(
        assign, score_by_cell, n_layer, n_kv, ctx, uniform_across_layers=True
    )
    for layer in range(n_layer):
        for kv in range(n_kv):
            assert set(assign[(layer, kv)]).issubset(set(uniform_sel[layer][0, kv].tolist()))
    # the question prefill that crashed on a ragged cache now decodes.
    output = question_prefill(cache)
    assert tuple(output.logits.shape) == (1, n_q, config.vocab_size)


# --------------------------------------------------------------------------- #
# The reading-time press class: construction contract (structural)
# --------------------------------------------------------------------------- #


def test_contourkv_press_construction_contract() -> None:
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover - kvpress is a hard bench dependency
        pytest.skip("kvpress not importable in this environment")
    from kvbench.presses.contourkv import ContourKVPress

    press = ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=32)
    assert press.identifier == "contourkv-v1"
    assert press.kept_tokens_per_kv_head == 32
    with pytest.raises(ContourKVError, match="at least 1"):
        ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=0)


# --------------------------------------------------------------------------- #
# Budget enforcement: capped remainder, capped allocate, forced rectangle
# --------------------------------------------------------------------------- #

_HOT = (0, 0)
_COLD = (0, 1)
# scores concentrated on one cell so the uncapped remainder piles onto it -- the
# over-wide rectangle in miniature; position 4 of each cell is the recency floor.
_CAP_SCORES = {
    _HOT: [0.9, 0.85, 0.8, 0.75, 0.01],
    _COLD: [0.3, 0.2, 0.1, 0.05, 0.02],
}
_CAP_N = {_HOT: 5, _COLD: 5}


def test_capped_reference_hand_computed_redistributes_the_hot_cell() -> None:
    g_sorted = _independent_g_sorted(_CAP_SCORES)
    # T=3 -> w(3)=1: floors are position 4 of each cell; budget 6, remainder 4.
    uncapped, udiag = floor_only_reference(
        [_HOT, _COLD], _CAP_N, T=3, total_budget=6, g_sorted=g_sorted
    )
    assert uncapped[_HOT] == [0, 1, 2, 3, 4]  # the hot cell swallowed the remainder
    assert uncapped[_COLD] == [4]
    assert udiag["variant"] == "floor_only"
    capped, cdiag = floor_only_reference(
        [_HOT, _COLD], _CAP_N, T=3, total_budget=6, g_sorted=g_sorted, cell_cap=3
    )
    # same global rank walk, but the hot cell stops at capacity and the budget
    # flows to the cold cell's own best keys
    assert capped[_HOT] == [0, 1, 4]
    assert capped[_COLD] == [0, 1, 4]
    assert cdiag["variant"] == "floor_only_capped"
    assert max(len(kept) for kept in capped.values()) <= 3
    assert sum(len(kept) for kept in capped.values()) == 6


@pytest.mark.parametrize("seed", [1, 7, 19, 101, 257])
@pytest.mark.parametrize("round_to", [None, 1])
def test_capped_tensor_path_matches_reference(seed: int, round_to) -> None:
    n_layers, n_kv, n_keys = 3, 2, 24
    scores = _random_scores(n_layers, n_kv, n_keys, seed, round_to=round_to)
    cell_ids = list(scores.keys())
    n_by_cell = {cell: n_keys for cell in cell_ids}
    g_sorted = _independent_g_sorted(scores)
    for base_s in (2, 4, 8, 16):
        total_budget = base_s * len(cell_ids)
        reference, ref_diag = floor_only_reference(
            cell_ids, n_by_cell, base_s, total_budget, g_sorted, cell_cap=base_s
        )
        score_tensors = {
            cell: torch.tensor(scores[cell], dtype=torch.float32) for cell in cell_ids
        }
        tensor_assign, tensor_diag = floor_only_allocate(
            score_tensors, base_s, total_budget, cell_cap=base_s
        )
        assert tensor_assign == reference
        assert tensor_diag == ref_diag
        # the enforcement invariants: no cell above cap, total within budget,
        # and (with n_keys >= base_s everywhere) the budget is spent exactly
        assert max(len(kept) for kept in tensor_assign.values()) <= base_s
        assert sum(len(kept) for kept in tensor_assign.values()) == total_budget


def test_capped_walk_is_the_same_rank_order_with_capacity_skips() -> None:
    scores = _random_scores(2, 2, 12, seed=5)
    g_sorted = _independent_g_sorted(scores)
    cell_ids = list(scores.keys())
    base_s = 4
    reference, _ = floor_only_reference(
        cell_ids, {c: 12 for c in cell_ids}, base_s, base_s * len(cell_ids), g_sorted,
        cell_cap=base_s,
    )
    # independent in-test simulation of the capped walk
    from kvbench.presses.contourkv import recency_floor

    kept = {c: set(recency_floor(base_s, 12)) for c in cell_ids}
    remainder = base_s * len(cell_ids) - sum(len(v) for v in kept.values())
    grants = 0
    for _value, cell, pos in g_sorted:
        if grants >= remainder:
            break
        if len(kept[cell]) >= base_s or pos in kept[cell]:
            continue
        kept[cell].add(pos)
        grants += 1
    assert {c: sorted(v) for c, v in kept.items()} == reference


def test_build_layer_selections_forced_rectangle_realizes_base_s() -> None:
    scores = _random_scores(2, 2, 16, seed=11)
    tensors = {c: torch.tensor(v, dtype=torch.float32) for c, v in scores.items()}
    base_s = 4
    assign, _ = floor_only_allocate(tensors, base_s, base_s * 4, cell_cap=base_s)
    selections, shaped = build_layer_selections(
        assign, tensors, 2, 2, 16, uniform_across_layers=True, forced_rectangle=base_s
    )
    assert [sel.shape for sel in selections] == [(1, 2, base_s)] * 2
    assert set(shaped.per_layer_rectangle) == {base_s}
    for layer in range(2):
        for kv in range(2):
            kept = set(assign[(layer, kv)])
            realized = set(selections[layer][0, kv].tolist())
            assert kept <= realized and len(realized) == base_s


def test_build_layer_selections_forced_rectangle_rejects_uncapped_allocation() -> None:
    g_scores = {c: torch.tensor(v, dtype=torch.float32) for c, v in _CAP_SCORES.items()}
    assign, _ = floor_only_allocate(g_scores, 3, 6)  # uncapped: hot cell holds 5
    with pytest.raises(ContourKVError):
        build_layer_selections(
            assign, g_scores, 1, 2, 5, uniform_across_layers=True, forced_rectangle=3
        )


def test_rectangle_cap_flag_is_validated_and_off_by_default() -> None:
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover
        pytest.skip("kvpress not importable in this environment")
    from kvbench.presses.contourkv import ContourKVPress

    base = ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=8)
    assert base.rectangle_cap is False
    assert base.identifier == "contourkv-v1"
    capped = ContourKVPress(
        compression_ratio=0.5, kept_tokens_per_kv_head=8, rectangle_cap=True
    )
    assert capped.identifier == "contourkv-enforced-v1"
    with pytest.raises(ContourKVError):
        ContourKVPress(
            compression_ratio=0.5, kept_tokens_per_kv_head=8, rectangle_cap=1
        )


# --------------------------------------------------------------------------- #
# Per-layer rectangles: the realized-rectangle water fill, the "window" rank source,
# and the ragged-cache realization the strict mask scope decodes.
# --------------------------------------------------------------------------- #

from kvbench.presses.contourkv import (  # noqa: E402  (per-layer block, kept together)
    SNAP_KERNEL,
    SNAP_POOL,
    perlayer_rectangle_allocate,
    perlayer_rectangle_reference,
    presort_cell_scores,
    snapkv_pool,
    window_rank_scores,
)

_PL_LAYERS, _PL_KV, _PL_KEYS = 3, 2, 24


def _perlayer_random_scores(n_layers, n_kv, n_keys, seed, *, round_to=None):
    """Per-layer biased random scores: the bias makes the rectangles genuinely differ
    across layers (a uniform field would water-fill almost evenly and the invariants
    would be vacuous)."""
    generator = random.Random(seed)
    scores = {}
    for layer in range(n_layers):
        bias = 0.35 * ((layer * 7 + seed) % (n_layers + 1))
        for kv in range(n_kv):
            row = [bias + generator.random() for _ in range(n_keys)]
            if round_to is not None:  # force ties to exercise the tie tiebreak
                row = [round(value, round_to) for value in row]
            scores[(layer, kv)] = row
    return scores


def test_perlayer_reference_hand_computed_water_fill() -> None:
    """Two layers, one KV head each, five keys, T=3. w(3)=1 so every cell's floor is {4}
    and every layer starts at rectangle 1; the budget is 3*2 = 6, so 4 increments are for
    sale. Walking the global order:

        0.90 L0:0 -> L0 is at its rectangle -> buys width (R = [2, 1], 3 left)
        0.85 L0:1 -> at its rectangle again  -> buys width (R = [3, 1], 2 left)
        0.80 L1:0 -> L1 is at its rectangle  -> buys width (R = [3, 2], 1 left)
        0.70 L0:2 -> at its rectangle        -> buys the LAST width (R = [4, 2], 0 left)

    and the walk STOPS there: 0.60 L0:3 and everything below never lands, and the layers
    end up with genuinely different widths bought strictly in score order.
    """
    hot, cold = (0, 0), (1, 0)
    scores = {hot: [0.9, 0.85, 0.7, 0.6, 0.01], cold: [0.8, 0.5, 0.4, 0.3, 0.02]}
    g_sorted = _independent_g_sorted(scores)
    assign, rectangles, diag = perlayer_rectangle_reference(
        [hot, cold], {hot: 5, cold: 5}, T=3, n_layers=2, n_kv=1, g_sorted=g_sorted
    )
    assert rectangles == [4, 2]
    assert sum(rectangles) == 3 * 2          # exactly the per-layer budget
    assert assign[hot] == [0, 1, 2, 4]       # floor {4} + the three widths it bought
    assert assign[cold] == [0, 4]            # floor {4} + its one width
    assert diag["variant"] == "floor_only_perlayer"
    assert diag["per_layer_rectangle"] == [4, 2]
    assert diag["rectangle_total"] == 6
    assert diag["granted"] == 0 and diag["n_demoted"] == 0


def test_perlayer_free_grant_below_the_rectangle_costs_nothing() -> None:
    """One layer, two heads, four keys, T=3 -> floors {3}, R_0 starts at 1, budget 2.

        0.90 kv0:0 -> kv0 is AT R_0=1  -> buys width (R_0 = 2, 1 left)
        0.85 kv1:0 -> kv1 is BELOW R_0 -> FREE, no width bought (1 left)
        0.80 kv1:1 -> now AT R_0=2     -> buys the last width (R_0 = 3, 0 left)

    The free grant is the whole point of charging per LAYER: a second head can take its
    best key inside width the layer has already paid for."""
    hot, cold = (0, 0), (0, 1)
    scores = {hot: [0.9, 0.5, 0.4, 0.01], cold: [0.85, 0.8, 0.3, 0.02]}
    g_sorted = _independent_g_sorted(scores)
    assign, rectangles, diag = perlayer_rectangle_reference(
        [hot, cold], {hot: 4, cold: 4}, T=3, n_layers=1, n_kv=2, g_sorted=g_sorted
    )
    assert rectangles == [3]
    assert assign[hot] == [0, 3]        # floor {3} + the width it bought at 0.90
    assert assign[cold] == [0, 1, 3]    # floor {3} + one FREE grant + one bought width
    # three grants were made but only two cost rectangle width
    assert diag["remainder"] == 3
    assert diag["rectangle_total"] == 3


def test_perlayer_refuses_when_the_budget_cannot_be_spent() -> None:
    """A postcondition, not an assumption: with T >= n the floors already hold every key,
    no entry can demand width, and the budget cannot be spent exactly. The allocator says
    so rather than silently realizing a smaller cache than it was charged for. (The press
    never reaches this: compress_post returns early when ctx <= base_s.)"""
    cell = (0, 0)
    scores = {cell: [0.5] * 4}
    g_sorted = _independent_g_sorted(scores)
    with pytest.raises(ContourKVError, match="not spendable"):
        perlayer_rectangle_reference(
            [cell], {cell: 4}, T=8, n_layers=1, n_kv=1, g_sorted=g_sorted
        )


@pytest.mark.parametrize("seed", [1, 7, 19, 101, 257])
@pytest.mark.parametrize("round_to", [None, 1])
def test_perlayer_tensor_path_matches_pure_reference(seed: int, round_to) -> None:
    scores = _perlayer_random_scores(_PL_LAYERS, _PL_KV, _PL_KEYS, seed, round_to=round_to)
    cell_ids = list(scores.keys())
    n_by_cell = {cell: _PL_KEYS for cell in cell_ids}
    g_sorted = _independent_g_sorted(scores)
    score_tensors = {cell: torch.tensor(scores[cell], dtype=torch.float32) for cell in cell_ids}
    for base_s in (2, 4, 8, 16):
        reference, ref_rect, ref_diag = perlayer_rectangle_reference(
            cell_ids, n_by_cell, base_s, _PL_LAYERS, _PL_KV, g_sorted
        )
        tensor_assign, tensor_rect, tensor_diag = perlayer_rectangle_allocate(
            score_tensors, base_s, _PL_LAYERS, _PL_KV
        )
        assert tensor_assign == reference, f"seed={seed} base_s={base_s} round={round_to}"
        assert tensor_rect == ref_rect
        assert tensor_diag == ref_diag
        # THE invariant this arm is built on: realized rectangles hit the matched-memory
        # budget exactly, so realized bytes are base_s * n_layers * n_kv tokens.
        assert sum(tensor_rect) == base_s * _PL_LAYERS
        # every layer keeps at least its floor width min(w(T), n)
        floor_width = min(window_size(base_s), base_s, _PL_KEYS)
        assert all(rect >= floor_width for rect in tensor_rect)
        assert all(rect <= _PL_KEYS for rect in tensor_rect)


@pytest.mark.parametrize("seed", [1, 7, 19])
def test_perlayer_rectangles_are_ragged_across_layers(seed: int) -> None:
    """Non-vacuousness for the whole arm: on these scores the water fill really does hand
    different widths to different layers (a uniform vector would make the mask scope, and
    the per-layer form itself, pointless)."""
    scores = _perlayer_random_scores(_PL_LAYERS, _PL_KV, _PL_KEYS, seed)
    tensors = {cell: torch.tensor(row, dtype=torch.float32) for cell, row in scores.items()}
    _assign, rectangles, _diag = perlayer_rectangle_allocate(tensors, 8, _PL_LAYERS, _PL_KV)
    assert len(set(rectangles)) > 1


@pytest.mark.parametrize("seed", [1, 7, 19, 101])
def test_perlayer_rectangles_are_monotone_in_base_s(seed: int) -> None:
    """Raising base_s never SHRINKS a layer's rectangle on the same scores: a bigger budget
    is the same greedy walk run longer (and a wider floor only starts it higher)."""
    scores = _perlayer_random_scores(_PL_LAYERS, _PL_KV, _PL_KEYS, seed)
    tensors = {cell: torch.tensor(row, dtype=torch.float32) for cell, row in scores.items()}
    previous = None
    for base_s in range(1, 17):
        _assign, rectangles, _diag = perlayer_rectangle_allocate(
            tensors, base_s, _PL_LAYERS, _PL_KV
        )
        if previous is not None:
            assert all(
                new >= old for new, old in zip(rectangles, previous)
            ), f"base_s={base_s} shrank a rectangle: {previous} -> {rectangles}"
        previous = rectangles


def test_perlayer_realization_widths_are_the_allocated_rectangles() -> None:
    """The realization seam: build_layer_selections(uniform_across_layers=False) reads each
    layer's own per-head maximum, which the allocation MADE equal to R_l, and tops the
    within-layer shortfall up with the cell's own next-best keys."""
    scores = _perlayer_random_scores(_PL_LAYERS, _PL_KV, _PL_KEYS, 19)
    tensors = {cell: torch.tensor(row, dtype=torch.float32) for cell, row in scores.items()}
    base_s = 8
    assign, rectangles, _diag = perlayer_rectangle_allocate(tensors, base_s, _PL_LAYERS, _PL_KV)
    selections, shaped = build_layer_selections(
        assign, tensors, _PL_LAYERS, _PL_KV, _PL_KEYS, uniform_across_layers=False
    )
    assert list(shaped.per_layer_rectangle) == rectangles
    assert [int(s.shape[-1]) for s in selections] == rectangles
    assert sum(int(s.shape[-1]) for s in selections) == base_s * _PL_LAYERS
    for layer in range(_PL_LAYERS):
        for kv in range(_PL_KV):
            row = selections[layer][0, kv].tolist()
            assert set(assign[(layer, kv)]).issubset(set(row))  # allocation untouched
            assert row == sorted(row) and len(set(row)) == len(row)


# ---- the "window" rank source ---------------------------------------------- #


def test_window_rank_scores_match_the_committed_engine_implementation() -> None:
    """Cross-check: the press's window rank is the SAME body the engine rule runs
    (kvbench/presses/contourkv_engine.window_rank_scores). The engine module imports
    FROM the press module, so the port cannot be replaced by an import; this gate is what
    keeps the two bodies from drifting."""
    from kvbench.presses import contourkv_engine as engine_rule

    assert SNAP_KERNEL == engine_rule.SNAP_KERNEL == 7
    assert SNAP_POOL == engine_rule.SNAP_POOL == "max"
    generator = torch.Generator().manual_seed(20260728)
    for n_kv, rep, n_keys, head_dim in ((2, 4, 24, 6), (3, 1, 17, 8), (1, 8, 9, 4)):
        hq = n_kv * rep
        q_layer = torch.randn(hq, n_keys, head_dim, generator=generator)
        k_layer = torch.randn(n_kv, n_keys, head_dim, generator=generator)
        for kept_tokens, softcap in ((8, None), (16, 30.0), (4, None)):
            window = recency_floor(kept_tokens, n_keys)
            assert window == engine_rule.recency_window(kept_tokens, n_keys)
            scaling = float(head_dim) ** -0.5
            ported = window_rank_scores(q_layer, k_layer, scaling, softcap, window, n_kv, rep)
            engine = engine_rule.window_rank_scores(
                q_layer, k_layer, scaling, softcap, window, n_kv, rep
            )
            for kv in range(n_kv):
                assert torch.equal(ported[kv], engine[kv]), (n_kv, rep, kept_tokens, softcap)


def test_snapkv_pool_hand_computed_and_kernel_is_load_bearing() -> None:
    """kernel-7 same-padded max pool over the key axis (c8_selectors.snapkv_scores)."""
    column = torch.tensor([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    pooled = snapkv_pool(column, kernel=3, pool="max")
    assert pooled.tolist() == [0.0, 5.0, 5.0, 5.0, 0.0, 0.0, 1.0, 1.0]
    # kernel 7 spreads the spike over its whole neighbourhood; the identity does not.
    assert snapkv_pool(column, kernel=7, pool="max")[0].item() == 5.0
    assert torch.equal(snapkv_pool(column, kernel=1), column)
    assert snapkv_pool(column, kernel=3, pool="avg")[2].item() == pytest.approx(5.0 / 3.0)
    with pytest.raises(ContourKVError, match="max"):
        snapkv_pool(column, kernel=3, pool="median")


# ---- press construction contract ------------------------------------------ #


def test_per_layer_flag_is_validated_and_off_by_default() -> None:
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover
        pytest.skip("kvpress not importable in this environment")
    from kvbench.presses.contourkv import ContourKVPress

    base = ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=8)
    assert base.per_layer is False
    assert base.score_source == "reconstruction"
    assert base.requires_perlayer_masks is False  # no scope for the uniform forms
    arm = ContourKVPress(
        compression_ratio=0.5,
        kept_tokens_per_kv_head=8,
        per_layer=True,
        score_source="window",
    )
    assert arm.identifier == "contourkv-perlayer-v1"
    assert arm.requires_perlayer_masks is True
    with pytest.raises(ContourKVError, match="per_layer must be a boolean"):
        ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=8, per_layer=1)
    with pytest.raises(ContourKVError, match="mutually exclusive"):
        ContourKVPress(
            compression_ratio=0.5,
            kept_tokens_per_kv_head=8,
            per_layer=True,
            rectangle_cap=True,
        )
    with pytest.raises(ContourKVError, match="score_source"):
        ContourKVPress(
            compression_ratio=0.5, kept_tokens_per_kv_head=8, score_source="recon"
        )


# ---- CPU end to end on the tiny GQA fixture -------------------------------- #


def _perlayer_press_scores(n_layer, n_kv, ctx, seed=20260758):
    """Hand-supplied per-cell scores with a per-layer bias, so the water fill produces
    genuinely different rectangles (the press state is built directly, bypassing the
    kvzip scoring path exactly as the other press tests do)."""
    generator = torch.Generator().manual_seed(seed)
    score = torch.rand(n_layer, 1, n_kv, ctx, generator=generator)
    for layer in range(n_layer):
        score[layer] += 0.4 * ((layer * 5) % (n_layer + 1))
    return score


def test_contourkv_perlayer_press_realizes_ragged_rectangles_and_decodes_under_the_scope() -> None:
    """ContourKVPerLayer end to end on the real GQA (32 q / 8 KV) geometry:

      (1) compress_post realizes a cache that is RAGGED ACROSS LAYERS, with each layer's
          width exactly the reference R_l and the total exactly base_s * n_layers;
      (2) the multi-token question forward the engine drives -- which crashes on a ragged
          cache without help -- runs under runner/perlayer_masks and, with 8 greedy tokens
          after it, is TOKEN-IDENTICAL to the sequential single-token reference.
    """
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover - kvpress is a hard bench dependency
        pytest.skip("kvpress not importable in this environment")
    from transformers import DynamicCache

    from kvbench.presses.contourkv import ContourKVPress
    from kvbench.runner.perlayer_masks import perlayer_question_masks
    from kvbench.tests.test_perlayer_masks import (
        clone_cache,
        multitoken_then_greedy,
        sequential_reference,
    )

    n_layer, n_kv, n_q, ctx, base_s, n_new = 4, 8, 12, 64, 12, 8
    model = _gqa_llama(n_layer)
    config = model.config
    score = _perlayer_press_scores(n_layer, n_kv, ctx)
    score_by_cell = {
        (layer, kv): score[layer, 0, kv, :ctx].float()
        for layer in range(n_layer)
        for kv in range(n_kv)
    }
    expected_assign, expected_rectangles, _diag = perlayer_rectangle_allocate(
        score_by_cell, base_s, n_layer, n_kv
    )
    assert len(set(expected_rectangles)) > 1  # genuinely ragged (non-vacuous)
    assert sum(expected_rectangles) == base_s * n_layer

    def prefill_document() -> DynamicCache:
        document = torch.randint(0, config.vocab_size, (1, ctx))
        cache = DynamicCache(config=config)
        with torch.inference_mode():
            model(input_ids=document, past_key_values=cache, use_cache=True)
        return cache

    cache = prefill_document()
    press = ContourKVPress(
        compression_ratio=0.5,
        kept_tokens_per_kv_head=base_s,
        per_layer=True,
    )
    press._cache = cache
    press.score_val = score.to(model.dtype)
    press.compress_post(model)  # reads only the score tensor and the cache

    widths = [int(cache.layers[i].keys.shape[2]) for i in range(n_layer)]
    assert widths == expected_rectangles          # per-layer rectangles, as allocated
    assert sum(widths) == base_s * n_layer        # matched memory, exactly
    assert len(set(widths)) > 1                   # ragged ACROSS layers
    for layer in range(n_layer):
        for kv in range(n_kv):
            assert len(expected_assign[(layer, kv)]) <= widths[layer]

    # (2) the question forward + greedy decode. Without the scope this is the ragged-mask
    # crash; under it the answer must equal the single-token reference exactly.
    question = torch.randint(0, config.vocab_size, (1, n_q))
    with pytest.raises(RuntimeError, match="non-singleton dimension 3"):
        with torch.inference_mode():
            positions = torch.arange(ctx, ctx + n_q, dtype=torch.long)
            model(
                input_ids=question,
                past_key_values=clone_cache(cache, config),
                use_cache=True,
                cache_position=positions,
                position_ids=positions.unsqueeze(0),
            )
    reference_tokens, reference_logits = sequential_reference(
        model, clone_cache(cache, config), question, ctx, n_new
    )
    with perlayer_question_masks(model) as stats:
        patched_tokens, patched_logits = multitoken_then_greedy(
            model, clone_cache(cache, config), question, ctx, n_new
        )
    assert patched_tokens == reference_tokens
    assert (patched_logits - reference_logits).abs().max().item() < 1e-4
    assert stats.forwards == 1 and stats.replaced == n_layer and stats.saw_ragged


def test_per_layer_false_still_realizes_the_uniform_rectangle() -> None:
    """Inertness: with per_layer=False the press takes the uniform branch untouched --
    one global rectangle, every layer the same width -- on the SAME hand-supplied scores
    that make the per-layer branch ragged."""
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover
        pytest.skip("kvpress not importable in this environment")
    from transformers import DynamicCache

    from kvbench.presses.contourkv import ContourKVPress

    n_layer, n_kv, ctx, base_s = 4, 8, 64, 12
    model = _gqa_llama(n_layer)
    score = _perlayer_press_scores(n_layer, n_kv, ctx)
    cache = DynamicCache(config=model.config)
    with torch.inference_mode():
        model(
            input_ids=torch.randint(0, model.config.vocab_size, (1, ctx)),
            past_key_values=cache,
            use_cache=True,
        )
    press = ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=base_s)
    assert press.requires_perlayer_masks is False
    press._cache = cache
    press.score_val = score.to(model.dtype)
    press.compress_post(model)
    widths = [int(cache.layers[i].keys.shape[2]) for i in range(n_layer)]
    assert len(set(widths)) == 1  # one global rectangle


def test_window_score_source_runs_on_the_fixture_with_no_tokenizer() -> None:
    """The rank-source switch, exercised through the REAL attachment on the tiny GQA model.

    ``score_source='window'`` takes its own attachment: no reconstruction repeat pass and
    no ``AutoTokenizer.from_pretrained``, so the arm runs on a fixture model with no
    repository id (which is precisely what keeps the reconstruction-scored ContourKV arms
    out of the CPU smoke check). The scores it lands are the window rank recomputed from the
    prefill's own tensors, and the realization is the per-layer rectangle set.
    """
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover
        pytest.skip("kvpress not importable in this environment")
    from transformers import DynamicCache

    from kvbench.presses.contourkv import ContourKVPress

    n_layer, n_kv, ctx, base_s = 4, 8, 96, 12
    model = _gqa_llama(n_layer)
    # no repository id at all: a tokenizer resolution would raise, not silently succeed
    model.config._name_or_path = ""
    press = ContourKVPress(
        compression_ratio=0.5,
        kept_tokens_per_kv_head=base_s,
        per_layer=True,
        score_source="window",
    )
    document = torch.randint(0, model.config.vocab_size, (1, ctx))
    cache = DynamicCache(config=model.config)
    with torch.inference_mode():
        with press(model):
            model.model(input_ids=document, past_key_values=cache)
            scored = press.score_val  # populated by the prefill, released at context exit
            assert scored is not None
            assert tuple(scored.shape) == (n_layer, 1, n_kv, ctx)

    widths = [int(cache.layers[i].keys.shape[2]) for i in range(n_layer)]
    assert sum(widths) == base_s * n_layer
    assert len(set(widths)) > 1  # the real window scores produce ragged rectangles
    # the attachment releases its per-example state, as the kvzip attachment does
    assert press.score_val is None and press._cache is None
    # the attachment leaves no hooks behind
    for layer in model.model.layers:
        assert len(layer.self_attn._forward_hooks) == 0


def test_window_score_source_lands_the_engine_rule_score_on_a_real_model() -> None:
    """The scores the press lands ARE the ContourKVEngine arm's window rank.

    The cross-check is independent of the press's own code path: layer 0's post-rotary
    query block is re-derived here from the model's own modules (embedding ->
    input_layernorm -> q_proj -> the model's rotary embedding), the cache's post-rotary
    keys are read off the cache, and the COMMITTED ENGINE implementation
    (contourkv_engine.window_rank_scores) is evaluated on those operands. The press's
    score_val must equal it exactly -- the same statistic, the same window rows, the same
    RoPE.
    """
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover
        pytest.skip("kvpress not importable in this environment")
    from transformers import DynamicCache
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    from kvbench.presses import contourkv_engine as engine_rule
    from kvbench.presses.contourkv import ContourKVPress

    n_layer, n_kv, ctx, base_s = 2, 8, 48, 12
    model = _gqa_llama(n_layer)
    press = ContourKVPress(
        compression_ratio=0.5,
        kept_tokens_per_kv_head=base_s,
        per_layer=True,
        score_source="window",
    )
    document = torch.randint(0, model.config.vocab_size, (1, ctx))
    cache = DynamicCache(config=model.config)
    with torch.inference_mode():
        with press(model):
            model.model(input_ids=document, past_key_values=cache)
            landed = press.score_val.clone()

        # ---- independent re-derivation of layer 0's post-rotary queries -----
        decoder = model.model
        layer = decoder.layers[0]
        attention = layer.self_attn
        hidden = layer.input_layernorm(decoder.embed_tokens(document))
        head_dim = int(model.config.head_dim)
        heads = int(model.config.num_attention_heads)
        queries = attention.q_proj(hidden).view(1, ctx, heads, head_dim).transpose(1, 2)
        positions = torch.arange(ctx).unsqueeze(0)
        cos, sin = decoder.rotary_emb(hidden, positions)
        queries, _ = apply_rotary_pos_emb(queries, queries, cos, sin)

    # the press has already evicted `cache`, so re-run the document prefill uncompressed
    # to recover the FULL post-rotary key block it scored
    reference_cache = DynamicCache(config=model.config)
    with torch.inference_mode():
        model(input_ids=document, past_key_values=reference_cache, use_cache=True)
    keys = reference_cache.layers[0].keys

    window = recency_floor(base_s, ctx)
    rep = heads // n_kv
    expected = engine_rule.window_rank_scores(
        queries[0], keys[0], float(attention.scaling), None, window, n_kv, rep
    )
    for kv in range(n_kv):
        assert torch.equal(landed[0, 0, kv, :], expected[kv].to(landed.device)), kv


# --------------------------------------------------------------------------- #
# The rank source: reconstruction for the unenforced and enforced forms, the window score
# for the per-layer form. The allocator reads only the score tensor, so the two scores
# share one allocation; KVzip's reconstruction score carries its attention sinks.
# --------------------------------------------------------------------------- #


def _kvzip_shaped_scores(n_layer, n_kv, ctx, *, n_sink=4, seed=20260759):
    """A score_val tensor shaped the way the KVzip repeat pass leaves it (kvpress 0.5.4
    KVzipPress.prepare / score_kvzip): (n_layer, 1, n_kv, ctx), the per-key max of the
    reconstruction attention in [0, 1), with the first ``n_sink`` positions of EVERY cell
    pinned to exactly 1.0. That sink plateau is a block of exact ties at the very top of
    the global rank order, which the window rank never produces -- so it also exercises
    the (score, cell, pos) tiebreak."""
    generator = torch.Generator().manual_seed(seed)
    score = torch.rand(n_layer, 1, n_kv, ctx, generator=generator) * 0.9
    for layer in range(n_layer):
        score[layer] += 0.03 * ((layer * 3) % (n_layer + 1))
    score[..., :n_sink] = 1.0
    return score


def test_per_layer_defaults_to_the_window_score_and_refuses_reconstruction() -> None:
    """per_layer=True runs on the window score: left unset, score_source resolves to
    "window", and an explicit reconstruction score is refused rather than run."""
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover
        pytest.skip("kvpress not importable in this environment")
    from kvbench.presses.contourkv import ContourKVPress

    implicit = ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=8, per_layer=True)
    explicit = ContourKVPress(
        compression_ratio=0.5,
        kept_tokens_per_kv_head=8,
        per_layer=True,
        score_source="window",
    )
    for press in (implicit, explicit):
        assert press.score_source == "window"
        assert press.identifier == "contourkv-perlayer-v1"
        assert press.requires_perlayer_masks is True
    assert implicit == explicit
    with pytest.raises(ValueError, match="window score"):
        ContourKVPress(
            compression_ratio=0.5,
            kept_tokens_per_kv_head=8,
            per_layer=True,
            score_source="reconstruction",
        )
    # the uniform forms keep reconstruction as their default score
    for kwargs, identifier in (({}, "contourkv-v1"), ({"rectangle_cap": True}, "contourkv-enforced-v1")):
        press = ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=8, **kwargs)
        assert press.score_source == "reconstruction"
        assert press.identifier == identifier
    # the mutual-exclusion guard still fires before the score check
    with pytest.raises(ContourKVError, match="mutually exclusive"):
        ContourKVPress(
            compression_ratio=0.5,
            kept_tokens_per_kv_head=8,
            per_layer=True,
            rectangle_cap=True,
        )


@pytest.mark.parametrize("cell_cap", [None, "base_s"])
@pytest.mark.parametrize("base_s", [8, 16])
def test_reconstruction_forms_keep_the_kvzip_sinks_in_every_cell(cell_cap, base_s) -> None:
    """KVzipPress scores its four attention sinks 1.0, the top of the score range, so on a
    KVzip-shaped score field the unenforced and the enforced allocations keep them in every
    cell on top of the recency floor, and the tensor path still agrees with the reference."""
    n_layer, n_kv, ctx, n_sink = 3, 2, 40, 4
    score = _kvzip_shaped_scores(n_layer, n_kv, ctx, n_sink=n_sink)
    tensors = {
        (layer, kv): score[layer, 0, kv, :].float()
        for layer in range(n_layer)
        for kv in range(n_kv)
    }
    cap = base_s if cell_cap == "base_s" else None
    total = base_s * n_layer * n_kv
    assign, diag = floor_only_allocate(tensors, base_s, total, cell_cap=cap)
    cell_ids = list(tensors)
    reference, ref_diag = floor_only_reference(
        cell_ids,
        {cell: ctx for cell in cell_ids},
        base_s,
        total,
        _independent_g_sorted({cell: tensors[cell].tolist() for cell in cell_ids}),
        cell_cap=cap,
    )
    assert assign == reference and diag == ref_diag
    floor = set(recency_floor(base_s, ctx))
    for cell in cell_ids:
        kept = set(assign[cell])
        assert set(range(n_sink)) <= kept, cell
        assert floor <= kept, cell
        if cap is not None:
            assert len(kept) == base_s


def test_allocation_is_rank_source_agnostic() -> None:
    """compress_post reads only the score TENSOR, so the enforced form realizes the identical
    cache under either score_source.

    Two presses differing ONLY in score_source are handed the SAME hand-supplied
    reconstruction-shaped score_val and the SAME prefilled document cache; the realized
    caches must be byte-identical, not merely equal in width. The contrast leg makes it
    non-vacuous: a genuinely DIFFERENT score field moves the realization, so the equality is
    the allocator's source-blindness rather than a degenerate fixture.
    """
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover
        pytest.skip("kvpress not importable in this environment")
    from transformers import DynamicCache

    from kvbench.presses.contourkv import ContourKVPress
    from kvbench.tests.test_perlayer_masks import clone_cache

    n_layer, n_kv, ctx, base_s = 4, 8, 64, 12
    model = _gqa_llama(n_layer)
    config = model.config
    document = torch.randint(0, config.vocab_size, (1, ctx))
    prefilled = DynamicCache(config=config)
    with torch.inference_mode():
        model(input_ids=document, past_key_values=prefilled, use_cache=True)

    def realize(source: str, field: torch.Tensor) -> list:
        press = ContourKVPress(
            compression_ratio=0.5,
            kept_tokens_per_kv_head=base_s,
            rectangle_cap=True,
            score_source=source,
        )
        cache = clone_cache(prefilled, config)
        press._cache = cache
        press.score_val = field.to(model.dtype)
        press.compress_post(model)  # reads only the score tensor and the cache
        return [
            (cache.layers[i].keys.clone(), cache.layers[i].values.clone())
            for i in range(n_layer)
        ]

    score = _kvzip_shaped_scores(n_layer, n_kv, ctx)
    recon = realize("reconstruction", score)
    window = realize("window", score)
    widths = [int(keys.shape[2]) for keys, _values in recon]
    assert widths == [base_s] * n_layer  # the enforced rectangle, every layer
    for layer, ((r_keys, r_values), (w_keys, w_values)) in enumerate(zip(recon, window)):
        assert torch.equal(r_keys, w_keys), layer
        assert torch.equal(r_values, w_values), layer

    # NON-VACUOUS: a different score field realizes a different cache.
    other = _kvzip_shaped_scores(n_layer, n_kv, ctx, seed=20260760)
    shifted = realize("reconstruction", other)
    assert any(not torch.equal(a, b) for (a, _), (b, _) in zip(shifted, recon))


def test_reconstruction_form_pays_the_repeat_pass_the_window_form_does_not() -> None:
    """The one behavioural difference between the two scores, and the reason the
    reconstruction-scored forms are checked on real checkpoints only.

    ``score_source='reconstruction'`` inherits the KVzip attachment, which resolves the
    loaded model's tokenizer by repository id BEFORE it prefills; a fixture model has no
    repository id, so entering the press raises -- exactly the condition that keeps
    ContourKV / ContourKVEnforced out of the CPU smoke check. The per-layer window form
    takes its own repeat-pass-free attachment on the SAME model and enters cleanly.
    """
    from kvbench.presses.contourkv import _KVPRESS_AVAILABLE

    if not _KVPRESS_AVAILABLE:  # pragma: no cover
        pytest.skip("kvpress not importable in this environment")
    from kvbench.presses.contourkv import ContourKVPress

    model = _gqa_llama(2)
    model.config._name_or_path = ""  # no repository id, as on every fixture model
    for kwargs in ({}, {"rectangle_cap": True}):
        recon = ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=8, **kwargs)
        assert recon.score_source == "reconstruction"
        # the pinned transformers refuses the empty repository id at the tokenizer
        # resolution KVzipPress.__call__ performs before it patches anything on the model
        with pytest.raises(OSError, match="Repo id"):
            with recon(model):  # pragma: no branch - the enter itself raises
                pass
        for layer in model.model.layers:
            assert len(layer.self_attn._forward_hooks) == 0  # nothing was attached

    window = ContourKVPress(compression_ratio=0.5, kept_tokens_per_kv_head=8, per_layer=True)
    with window(model):  # no tokenizer, no repeat pass: it enters on the fixture
        pass
    for layer in model.model.layers:
        assert len(layer.self_attn._forward_hooks) == 0  # and leaves no hooks behind


def test_window_score_forms_have_their_own_identifiers() -> None:
    # The window score outside the per-layer form must not report the reconstruction
    # forms' identifiers; the shipped forms keep theirs.
    from kvbench.presses.contourkv import ContourKVPress

    assert ContourKVPress(kept_tokens_per_kv_head=8).identifier == "contourkv-v1"
    assert ContourKVPress(kept_tokens_per_kv_head=8, rectangle_cap=True).identifier == "contourkv-enforced-v1"
    assert ContourKVPress(kept_tokens_per_kv_head=8, per_layer=True).identifier == "contourkv-perlayer-v1"
    assert ContourKVPress(kept_tokens_per_kv_head=8, score_source="window").identifier == "contourkv-window-v1"
    assert (
        ContourKVPress(kept_tokens_per_kv_head=8, rectangle_cap=True, score_source="window").identifier
        == "contourkv-enforced-window-v1"
    )
