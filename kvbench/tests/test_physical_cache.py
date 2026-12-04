from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from kvbench.engine.cache import (
    PhysicalCacheError,
    apply_physical_eviction,
    assert_compact_cache,
    inspect_cache,
)


@dataclass
class FakeLayer:
    keys: torch.Tensor
    values: torch.Tensor


@dataclass
class FakeCache:
    layers: list[FakeLayer]


def _cache() -> FakeCache:
    keys = torch.arange(1 * 2 * 6 * 3, dtype=torch.float32).reshape(1, 2, 6, 3)
    values = (1000 + torch.arange(1 * 2 * 6 * 2, dtype=torch.float32)).reshape(1, 2, 6, 2)
    return FakeCache([FakeLayer(keys=keys, values=values)])


def test_physical_eviction_gathers_each_kv_head_into_compact_storage() -> None:
    cache = _cache()
    original_keys = cache.layers[0].keys.clone()
    original_values = cache.layers[0].values.clone()
    indices = torch.tensor([[[0, 2, 5], [1, 3, 4]]], dtype=torch.long)
    record = apply_physical_eviction(cache, (indices,), kept_tokens_per_kv_head=3)

    expected_keys = torch.stack((original_keys[0, 0, [0, 2, 5]], original_keys[0, 1, [1, 3, 4]])).unsqueeze(0)
    expected_values = torch.stack((original_values[0, 0, [0, 2, 5]], original_values[0, 1, [1, 3, 4]])).unsqueeze(0)
    assert torch.equal(cache.layers[0].keys, expected_keys)
    assert torch.equal(cache.layers[0].values, expected_values)
    assert record.after.total_logical_bytes < record.before.total_logical_bytes
    assert record.after.total_backing_storage_bytes == record.after.total_logical_bytes
    assert record.after.layers[0].tokens == 3


def test_sabotage_query_head_sized_selection_is_rejected() -> None:
    cache = _cache()
    wrong_heads = torch.zeros((1, 4, 3), dtype=torch.long)
    with pytest.raises(PhysicalCacheError, match="key-value heads"):
        apply_physical_eviction(cache, (wrong_heads,), kept_tokens_per_kv_head=3)


def test_sabotage_unsorted_or_duplicate_selection_is_rejected() -> None:
    cache = _cache()
    duplicate = torch.tensor([[[0, 0, 2], [1, 3, 4]]], dtype=torch.long)
    with pytest.raises(PhysicalCacheError, match="strictly increasing"):
        apply_physical_eviction(cache, (duplicate,), kept_tokens_per_kv_head=3)


def test_sabotage_slice_view_is_not_counted_as_physical_deletion() -> None:
    cache = _cache()
    cache.layers[0].keys = cache.layers[0].keys[:, :, :3, :]
    cache.layers[0].values = cache.layers[0].values[:, :, :3, :]
    metrics = inspect_cache(cache)
    assert metrics.total_backing_storage_bytes > metrics.total_logical_bytes
    with pytest.raises(PhysicalCacheError, match="backing storage"):
        assert_compact_cache(cache)

