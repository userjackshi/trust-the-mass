"""Physical mutation and backing-storage accounting for rectangular KV caches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch


class PhysicalCacheError(ValueError):
    """Raised when a cache is malformed or an eviction is not physically compact."""


@dataclass(frozen=True)
class CacheLayerMetrics:
    """Shape and byte accounting for one key-value cache layer."""

    layer_index: int
    batch_size: int
    kv_heads: int
    tokens: int
    key_head_dim: int
    value_head_dim: int
    logical_bytes: int
    backing_storage_bytes: int

    def to_record(self) -> dict[str, int]:
        return {
            "backing_storage_bytes": self.backing_storage_bytes,
            "batch_size": self.batch_size,
            "key_head_dim": self.key_head_dim,
            "kv_heads": self.kv_heads,
            "layer_index": self.layer_index,
            "logical_bytes": self.logical_bytes,
            "tokens": self.tokens,
            "value_head_dim": self.value_head_dim,
        }


@dataclass(frozen=True)
class CacheMetrics:
    """Aggregate physical and logical bytes for all cache layers."""

    layers: tuple[CacheLayerMetrics, ...]
    total_logical_bytes: int
    total_backing_storage_bytes: int

    def to_record(self) -> dict[str, Any]:
        return {
            "layers": [layer.to_record() for layer in self.layers],
            "total_backing_storage_bytes": self.total_backing_storage_bytes,
            "total_logical_bytes": self.total_logical_bytes,
        }


@dataclass(frozen=True)
class EvictionRecord:
    """Cache accounting immediately before and after one physical deletion.

    kept_tokens_per_kv_head is the uniform per-KV-head count for the scalar path. The
    per-layer path (a ragged allocation realized as one rectangle per layer) instead
    sets per_layer_kept_tokens to the realized
    per-layer rectangle vector; kept_tokens_per_kv_head then carries the largest layer
    rectangle for a single-scalar summary. The scalar path never sets the vector.
    """

    before: CacheMetrics
    after: CacheMetrics
    kept_tokens_per_kv_head: int
    per_layer_kept_tokens: tuple[int, ...] | None = None


def _cache_layers(cache: Any) -> Sequence[Any]:
    layers = getattr(cache, "layers", None)
    if not isinstance(layers, Sequence) or not layers:
        raise PhysicalCacheError("cache must expose a nonempty layers sequence")
    return layers


def _layer_tensors(layer: Any, layer_index: int) -> tuple[torch.Tensor, torch.Tensor]:
    keys = getattr(layer, "keys", None)
    values = getattr(layer, "values", None)
    if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
        raise PhysicalCacheError(f"cache layer {layer_index} must expose key and value tensors")
    if keys.ndim != 4 or values.ndim != 4:
        raise PhysicalCacheError(f"cache layer {layer_index} tensors must have rank four")
    if keys.shape[:3] != values.shape[:3]:
        raise PhysicalCacheError(f"cache layer {layer_index} key and value shapes disagree")
    if keys.shape[0] < 1 or keys.shape[1] < 1 or keys.shape[2] < 1:
        raise PhysicalCacheError(f"cache layer {layer_index} must be initialized and nonempty")
    if keys.device != values.device:
        raise PhysicalCacheError(f"cache layer {layer_index} key and value devices disagree")
    return keys, values


def _logical_bytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _storage_identity(tensor: torch.Tensor) -> tuple[str, int, int]:
    storage = tensor.untyped_storage()
    return str(tensor.device), storage.data_ptr(), storage.nbytes()


def inspect_cache(cache: Any) -> CacheMetrics:
    """Measure visible tensor bytes and unique backing storage bytes."""
    layer_metrics: list[CacheLayerMetrics] = []
    all_storage: dict[tuple[str, int], int] = {}
    total_logical = 0
    for layer_index, layer in enumerate(_cache_layers(cache)):
        keys, values = _layer_tensors(layer, layer_index)
        layer_logical = _logical_bytes(keys) + _logical_bytes(values)
        layer_storage: dict[tuple[str, int], int] = {}
        for tensor in (keys, values):
            device, pointer, size = _storage_identity(tensor)
            layer_storage[(device, pointer)] = max(size, layer_storage.get((device, pointer), 0))
            all_storage[(device, pointer)] = max(size, all_storage.get((device, pointer), 0))
        layer_metrics.append(
            CacheLayerMetrics(
                layer_index=layer_index,
                batch_size=keys.shape[0],
                kv_heads=keys.shape[1],
                tokens=keys.shape[2],
                key_head_dim=keys.shape[3],
                value_head_dim=values.shape[3],
                logical_bytes=layer_logical,
                backing_storage_bytes=sum(layer_storage.values()),
            )
        )
        total_logical += layer_logical
    return CacheMetrics(
        layers=tuple(layer_metrics),
        total_logical_bytes=total_logical,
        total_backing_storage_bytes=sum(all_storage.values()),
    )


def assert_compact_cache(cache: Any) -> None:
    """Reject tensor views whose logical shape retains a larger allocation."""
    for layer_index, layer in enumerate(_cache_layers(cache)):
        keys, values = _layer_tensors(layer, layer_index)
        for name, tensor in (("keys", keys), ("values", values)):
            storage_bytes = tensor.untyped_storage().nbytes()
            logical_bytes = _logical_bytes(tensor)
            if storage_bytes != logical_bytes:
                raise PhysicalCacheError(
                    f"cache layer {layer_index} {name} backing storage is not compact: "
                    f"{storage_bytes} != {logical_bytes}"
                )


def _validate_selection(
    selection: torch.Tensor,
    *,
    keys: torch.Tensor,
    layer_index: int,
    kept_tokens_per_kv_head: int,
) -> None:
    expected_shape = (keys.shape[0], keys.shape[1], kept_tokens_per_kv_head)
    if tuple(selection.shape) != expected_shape:
        raise PhysicalCacheError(
            f"layer {layer_index} selection must match batch and key-value heads with shape "
            f"{expected_shape}, got {tuple(selection.shape)}"
        )
    if selection.dtype not in (torch.int32, torch.int64):
        raise PhysicalCacheError(f"layer {layer_index} selection indices must be integers")
    if selection.numel() == 0:
        raise PhysicalCacheError(f"layer {layer_index} selection must not be empty")
    normalized = selection.to(device="cpu", dtype=torch.long)
    if int(normalized.min()) < 0 or int(normalized.max()) >= keys.shape[2]:
        raise PhysicalCacheError(f"layer {layer_index} selection index is outside cache range")
    if kept_tokens_per_kv_head > 1 and not torch.all(normalized[..., 1:] > normalized[..., :-1]):
        raise PhysicalCacheError(
            f"layer {layer_index} selection indices must be strictly increasing"
        )


def _gather_tokens(tensor: torch.Tensor, selection: torch.Tensor) -> torch.Tensor:
    indices = selection.to(device=tensor.device, dtype=torch.long).unsqueeze(-1)
    expanded = indices.expand(*indices.shape[:-1], tensor.shape[-1])
    return torch.gather(tensor, dim=2, index=expanded).contiguous()


def apply_physical_eviction(
    cache: Any,
    selections: Sequence[torch.Tensor],
    *,
    kept_tokens_per_kv_head: int | None = None,
    per_layer_kept_tokens: Sequence[int] | None = None,
) -> EvictionRecord:
    """Gather one sorted selection per layer into new paired compact tensors.

    The mutation follows the public cache-layer tensor convention kvpress 0.5.4 uses in
    BasePress.forward_hook (kvpress/presses/base_press.py). Selection is deliberately separate
    from this function so the engine does not know method identities or scoring rules.

    Exactly one budget shape is supplied. kept_tokens_per_kv_head enforces a UNIFORM
    kept count across every layer (the scalar contract).
    per_layer_kept_tokens (the per-layer seam) enforces one
    rectangle PER layer -- uniform within a layer, ragged between layers -- so a ragged
    per-(layer, KV-head) allocation rectangularized by runner/budget_shape.py can be
    realized and metered at its true per-layer rectangles. Bytes are always the real
    compact backing-storage bytes of the realized rectangle; the per-layer
    path asserts each layer holds exactly its rectangle, an assertion as strict as the
    scalar uniform-count check.
    """
    if per_layer_kept_tokens is None:
        # Scalar path: the original uniform-kept-count contract, unchanged. The per-layer
        # code below is never constructed here.
        if isinstance(kept_tokens_per_kv_head, bool) or not isinstance(
            kept_tokens_per_kv_head, int
        ):
            raise PhysicalCacheError("kept_tokens_per_kv_head must be an integer")
        if kept_tokens_per_kv_head < 1:
            raise PhysicalCacheError("kept_tokens_per_kv_head must be positive")
        layers = _cache_layers(cache)
        if len(selections) != len(layers):
            raise PhysicalCacheError("one selection tensor is required for every cache layer")
        before = inspect_cache(cache)
        replacements: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_index, (layer, selection) in enumerate(zip(layers, selections, strict=True)):
            keys, values = _layer_tensors(layer, layer_index)
            _validate_selection(
                selection,
                keys=keys,
                layer_index=layer_index,
                kept_tokens_per_kv_head=kept_tokens_per_kv_head,
            )
            replacements.append((_gather_tokens(keys, selection), _gather_tokens(values, selection)))
        for layer, (keys, values) in zip(layers, replacements, strict=True):
            layer.keys = keys
            layer.values = values
        assert_compact_cache(cache)
        after = inspect_cache(cache)
        if any(layer.tokens != kept_tokens_per_kv_head for layer in after.layers):
            raise PhysicalCacheError("physical eviction did not enforce the uniform kept count")
        return EvictionRecord(
            before=before,
            after=after,
            kept_tokens_per_kv_head=kept_tokens_per_kv_head,
        )

    # Per-layer path: one rectangle per layer (uniform within a layer, ragged between).
    if kept_tokens_per_kv_head is not None:
        raise PhysicalCacheError(
            "supply either kept_tokens_per_kv_head or per_layer_kept_tokens, not both"
        )
    layers = _cache_layers(cache)
    rectangles = _validated_per_layer_rectangles(per_layer_kept_tokens, len(layers))
    if len(selections) != len(layers):
        raise PhysicalCacheError("one selection tensor is required for every cache layer")
    before = inspect_cache(cache)
    replacements = []
    for layer_index, (layer, selection) in enumerate(zip(layers, selections, strict=True)):
        keys, values = _layer_tensors(layer, layer_index)
        _validate_selection(
            selection,
            keys=keys,
            layer_index=layer_index,
            kept_tokens_per_kv_head=rectangles[layer_index],
        )
        replacements.append((_gather_tokens(keys, selection), _gather_tokens(values, selection)))
    for layer, (keys, values) in zip(layers, replacements, strict=True):
        layer.keys = keys
        layer.values = values
    assert_compact_cache(cache)
    after = inspect_cache(cache)
    for layer_index, layer in enumerate(after.layers):
        if layer.tokens != rectangles[layer_index]:
            raise PhysicalCacheError(
                "physical eviction did not enforce the per-layer rectangle at "
                f"layer {layer_index}"
            )
    return EvictionRecord(
        before=before,
        after=after,
        kept_tokens_per_kv_head=max(rectangles),
        per_layer_kept_tokens=tuple(rectangles),
    )


def _validated_per_layer_rectangles(
    per_layer_kept_tokens: Sequence[int],
    layer_count: int,
) -> list[int]:
    """Validate a per-layer rectangle vector: one positive integer per cache layer."""
    if isinstance(per_layer_kept_tokens, (str, bytes, bytearray)) or not isinstance(
        per_layer_kept_tokens, Sequence
    ):
        raise PhysicalCacheError("per_layer_kept_tokens must be a sequence of integers")
    rectangles = list(per_layer_kept_tokens)
    if len(rectangles) != layer_count:
        raise PhysicalCacheError(
            "per_layer_kept_tokens must have one entry for every cache layer"
        )
    for layer_index, value in enumerate(rectangles):
        if isinstance(value, bool) or not isinstance(value, int):
            raise PhysicalCacheError(
                f"per_layer_kept_tokens[{layer_index}] must be an integer"
            )
        if value < 1:
            raise PhysicalCacheError(
                f"per_layer_kept_tokens[{layer_index}] must be positive"
            )
    return rectangles

