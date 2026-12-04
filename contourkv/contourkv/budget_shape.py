"""Budget-shape rule: rectangularize a ragged per-(layer, KV-head) budget.

The needle-grid engine is rectangular by construction. Every
physical eviction keeps a UNIFORM token count per KV head, and the memory a run
reports is the real backing-storage bytes of that rectangle, not a logical or
masked count (kvbench/engine/cache.py: eviction gathers into compact paired
tensors and asserts storage bytes equal logical bytes). An allocation that hands a
DIFFERENT budget to each (layer, KV head) -- a ragged budget -- therefore cannot be
realized directly; a rule must first turn it into a per-layer rectangle.

This module implements the per-layer rectangularization rule:
every head in a layer is raised to that layer's maximum per-head budget, and memory
is accounted at the realized rectangle -- never at the smaller ragged keep. Charging
the ragged keep while physically occupying the rectangle is exactly the logical /
masked accounting the real-byte principle forbids (kvbench/configs/methods.json records the
same principle for Ada-KV: masking entries does not reduce peak memory, so its
measured needle savings are zero by construction).

The rule is method-blind: it consumes a plain nonnegative integer budget vector and
knows nothing about how the vector was produced. The arithmetic is exact integers
and imports no tensor runtime. The bridge to the engine's real-byte meter is a
single per-(head, token) byte constant -- key_head_dim + value_head_dim times the
element size, identical across every layer and head of a standard cache -- so the
kept-token overhead this module reports equals the byte overhead exactly. The one
value it cannot honor on its own is the engine's floor of one kept token per head
(kvbench/engine/cache.py rejects a zero budget); a zero rectangle is reported here as a
zero, and flooring it to a realizable rectangle is a realization concern, not part
of this pure accounting.

The same module as ``kvbench/runner/budget_shape.py`` in this repository. It is vendored into
this package because ``press.build_layer_selections`` calls it to turn the ragged
per-cell allocation into the per-layer rectangles a physical cache can hold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


class BudgetShapeError(ValueError):
    """Raised when a ragged budget vector cannot be rectangularized."""


@dataclass(frozen=True)
class LayerRectangle:
    """Per-layer rectangularization accounting, in kept-token units."""

    layer_index: int
    head_count: int
    rectangle: int
    logical_kept: int
    rectangular_kept: int
    padding: int

    def to_record(self) -> dict[str, int]:
        return {
            "head_count": self.head_count,
            "layer_index": self.layer_index,
            "logical_kept": self.logical_kept,
            "padding": self.padding,
            "rectangle": self.rectangle,
            "rectangular_kept": self.rectangular_kept,
        }


@dataclass(frozen=True)
class RectangularizedBudget:
    """A ragged budget's per-layer rectangles and its exact accounting.

    Every total is a kept-token count; padding_overhead_fraction is the only
    non-integer field. It is the padded tax relative to the useful ragged payload,
    (rectangular_total - logical_total) / logical_total, and equals the byte
    overhead exactly under a uniform per-(head, token) byte constant. The raw totals
    are retained so a caller preferring the fraction of the rectangle that is padding
    can derive it without re-running the rule.
    """

    per_layer_rectangle: tuple[int, ...]
    logical_total: int
    rectangular_total: int
    padding_overhead_fraction: float
    per_layer: tuple[LayerRectangle, ...]

    def to_record(self) -> dict[str, Any]:
        return {
            "logical_total": self.logical_total,
            "padding_overhead_fraction": self.padding_overhead_fraction,
            "per_layer": [layer.to_record() for layer in self.per_layer],
            "rectangular_total": self.rectangular_total,
        }


def _validated_layers(budgets: Sequence[Sequence[int]]) -> list[list[int]]:
    if isinstance(budgets, (str, bytes, bytearray)) or not isinstance(budgets, Sequence):
        raise BudgetShapeError("budget vector must be a sequence of per-layer sequences")
    if len(budgets) == 0:
        raise BudgetShapeError("budget vector must contain at least one layer")
    validated: list[list[int]] = []
    for layer_index, heads in enumerate(budgets):
        if isinstance(heads, (str, bytes, bytearray)) or not isinstance(heads, Sequence):
            raise BudgetShapeError(
                f"budget layer {layer_index} must be a sequence of per-head budgets"
            )
        if len(heads) == 0:
            raise BudgetShapeError(f"budget layer {layer_index} has no heads")
        row: list[int] = []
        for head_index, value in enumerate(heads):
            if isinstance(value, bool) or not isinstance(value, int):
                raise BudgetShapeError(
                    f"budget[{layer_index}][{head_index}] must be an integer"
                )
            if value < 0:
                raise BudgetShapeError(
                    f"budget[{layer_index}][{head_index}] must be nonnegative"
                )
            row.append(value)
        validated.append(row)
    return validated


def rectangularize_layer_budgets(
    budgets: Sequence[Sequence[int]],
) -> RectangularizedBudget:
    """Raise every head in each layer to its layer maximum; account at the rectangle.

    budgets[layer][head] is the ragged nonnegative kept-token budget for one KV head.
    Returns the per-layer rectangle (the layerwise maximum) and the exact accounting
    {logical_total, rectangular_total, padding_overhead_fraction, per_layer}, all in
    kept-token units. A zero-budget head is permitted; a layer whose heads are all
    zero yields a zero rectangle (the engine's floor of one kept token per head is a
    realization concern of kvbench/engine/cache.py, not of this pure accounting).
    """
    layers = _validated_layers(budgets)
    per_layer: list[LayerRectangle] = []
    per_layer_rectangle: list[int] = []
    logical_total = 0
    rectangular_total = 0
    for layer_index, heads in enumerate(layers):
        rectangle = max(heads)
        head_count = len(heads)
        logical_kept = sum(heads)
        rectangular_kept = head_count * rectangle
        # Inverse check: the rectangle must dominate every head budget in the layer
        # and be achieved by at least one head (the layerwise maximum). Both hold by
        # construction here; verifying them keeps the postcondition honest against any
        # future change to how the rectangle is chosen.
        if any(value > rectangle for value in heads):
            raise BudgetShapeError(
                f"layer {layer_index} rectangle {rectangle} does not dominate every head"
            )
        if not any(value == rectangle for value in heads):
            raise BudgetShapeError(
                f"layer {layer_index} rectangle {rectangle} is not a realized head budget"
            )
        if rectangular_kept < logical_kept:
            raise BudgetShapeError(
                f"layer {layer_index} rectangular kept {rectangular_kept} is below the "
                f"ragged kept {logical_kept}"
            )
        per_layer_rectangle.append(rectangle)
        per_layer.append(
            LayerRectangle(
                layer_index=layer_index,
                head_count=head_count,
                rectangle=rectangle,
                logical_kept=logical_kept,
                rectangular_kept=rectangular_kept,
                padding=rectangular_kept - logical_kept,
            )
        )
        logical_total += logical_kept
        rectangular_total += rectangular_kept
    fraction = (
        (rectangular_total - logical_total) / logical_total if logical_total > 0 else 0.0
    )
    return RectangularizedBudget(
        per_layer_rectangle=tuple(per_layer_rectangle),
        logical_total=logical_total,
        rectangular_total=rectangular_total,
        padding_overhead_fraction=fraction,
        per_layer=tuple(per_layer),
    )
