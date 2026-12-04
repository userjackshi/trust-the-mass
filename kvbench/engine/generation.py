"""Deterministic method-blind prefill and autoregressive cache engine."""

from __future__ import annotations

import sys
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Literal, Protocol, Sequence

import torch
from transformers import DynamicCache

from kvbench.engine.cache import (
    CacheMetrics,
    EvictionRecord,
    PhysicalCacheError,
    apply_physical_eviction,
    inspect_cache,
)
from kvbench.engine.gqa import sum_query_head_votes
from kvbench.engine.metering import (
    Clock,
    DeviceMemoryObservation,
    PeakMemoryMeter,
    RawTimingEvents,
)
from kvbench.engine.needle import NeedleCase


class GenerationEngineError(RuntimeError):
    """Raised when a model or attached eviction rule violates the engine contract."""


@dataclass(frozen=True)
class EvictionContext:
    """Read-only-by-convention state from which an attached rule selects survivors.

    cache_values carries the per-layer cache value tensors, provided only when the
    attached rule declares requires_values; value-aware selection rules read them and
    must never mutate them. cache_keys is the exact key analogue, provided only when the
    rule declares requires_keys: the per-layer post-rotary key tensors, and at prefill it
    is the full pre-eviction key state -- every prompt key, before this eviction gathers
    the kept subset -- so a rule may snapshot the keys it needs (the kept/dropped
    partition is exactly the rule's own selection over these tensors). query_rows carries
    the model's post-rotary query rows produced by the forward(s) since the previous
    selection (per layer), and attention_scaling / attention_softcap the scaling and
    logit soft-cap the model attended with; all three are provided only when the rule
    declares requires_queries, and together they let a query-aware rule turn q, k, and
    those scalars into the model's own attention logits. Unlike the other fields,
    cache_values and cache_keys are live views (cloning would double peak cache memory),
    so the engine checksums those tensors around every selection and fails the run on any
    in-place edit.
    """

    phase: Literal["prefill", "decode"]
    step_index: int
    absolute_position: int
    cache_metrics: CacheMetrics
    cache_positions: tuple[torch.Tensor, ...]
    grouped_attentions: tuple[torch.Tensor, ...] | None
    cache_values: tuple[torch.Tensor, ...] | None = None
    cache_keys: tuple[torch.Tensor, ...] | None = None
    query_rows: tuple[torch.Tensor, ...] | None = None
    attention_scaling: tuple[float, ...] | None = None
    attention_softcap: float | None = None


class GenerationEvictionRule(Protocol):
    """Method attachment that selects indices but cannot mutate cache tensors.

    Optional attribute requires_values: a rule that sets it to True receives the
    per-layer cache value tensors in EvictionContext.cache_values. Optional attribute
    requires_keys: the symmetric key seam -- the per-layer post-rotary key tensors in
    EvictionContext.cache_keys. Optional attribute requires_queries: the per-layer
    post-rotary query rows in EvictionContext.query_rows plus the scaling/soft-cap the
    model used (attention_scaling / attention_softcap); it is captured at the rotary
    embedding, so it works under any attention implementation (a rule realizing a ragged
    per-layer cache can therefore run on the sdpa path). Optional attribute
    determines_layer_budget: a rule whose ragged per-(layer, KV-head) allocation is only
    known after it runs sets this True and returns per-layer selections whose widths ARE
    the realized rectangle; the engine meters those widths as the per-layer budget
    instead of a caller-declared vector.

    Optional attribute evicts_at_document_boundary: a rule that sets it True has its PREFILL
    eviction fired at the end of the DOCUMENT rather than at the end of the joint prompt, and
    the engine then prefills the question as its own forward against the compressed cache,
    growing the position ledger with the question's own absolute offsets. The selection is
    therefore taken over document rows and document positions alone. Off by default: a rule
    that does not declare it has document and question prefilled together. A rule whose
    realised cache is ragged ACROSS layers must also declare requires_perlayer_masks, because
    that question forward is then a MULTI-token forward over a ragged cache
    (runner/perlayer_masks).
    """

    identifier: str
    requires_attentions: bool

    def select(self, context: EvictionContext) -> Sequence[torch.Tensor]:
        """Return one sorted rectangular key-value-head selection per layer."""
        ...


PrefillAttachment = Callable[[Any], AbstractContextManager[Any]]


@dataclass(frozen=True)
class CacheEvent:
    """One physical eviction and its generation coordinates.

    per_layer_kept_tokens is set only for a per-layer eviction (the per-layer seam); the
    scalar uniform-count path leaves it None and records kept_tokens_per_kv_head instead.
    """

    phase: Literal["prefill", "decode"]
    step_index: int
    absolute_position: int
    before: CacheMetrics
    after: CacheMetrics
    kept_tokens_per_kv_head: int
    per_layer_kept_tokens: tuple[int, ...] | None = None

    @classmethod
    def from_record(
        cls,
        *,
        phase: Literal["prefill", "decode"],
        step_index: int,
        absolute_position: int,
        record: EvictionRecord,
    ) -> "CacheEvent":
        return cls(
            phase=phase,
            step_index=step_index,
            absolute_position=absolute_position,
            before=record.before,
            after=record.after,
            kept_tokens_per_kv_head=record.kept_tokens_per_kv_head,
            per_layer_kept_tokens=record.per_layer_kept_tokens,
        )

    def to_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "absolute_position": self.absolute_position,
            "after": self.after.to_record(),
            "before": self.before.to_record(),
            "phase": self.phase,
            "step_index": self.step_index,
        }
        if self.per_layer_kept_tokens is None:
            record["kept_tokens_per_kv_head"] = self.kept_tokens_per_kv_head
        else:
            record["per_layer_kept_tokens"] = list(self.per_layer_kept_tokens)
        return record


@dataclass(frozen=True)
class GenerationResult:
    """Deterministic answer data plus isolated nondeterministic observations."""

    generated_token_ids: tuple[int, ...]
    cache_events: tuple[CacheEvent, ...]
    final_cache: CacheMetrics
    timing: RawTimingEvents
    device_memory: DeviceMemoryObservation


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration) as exc:
        raise GenerationEngineError("model must expose at least one parameter") from exc


def _text_config(model: Any) -> Any:
    config = getattr(model, "config", None)
    if config is None:
        raise GenerationEngineError("model must expose a configuration")
    getter = getattr(config, "get_text_config", None)
    return getter(decoder=True) if callable(getter) else config


def _forward(
    model: Any,
    *,
    input_ids: torch.Tensor,
    cache: Any,
    cache_position: torch.Tensor | None,
    requires_attentions: bool,
) -> Any:
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "past_key_values": cache,
        "use_cache": True,
        "output_attentions": requires_attentions,
    }
    if cache_position is not None:
        kwargs["cache_position"] = cache_position
        kwargs["position_ids"] = cache_position.unsqueeze(0)
    output = model(**kwargs)
    if not hasattr(output, "logits") or not hasattr(output, "past_key_values"):
        raise GenerationEngineError("model output lacks logits or key-value cache")
    return output


def _perlayer_mask_scope(
    model: Any,
    attachment: PrefillAttachment | None,
    rule: GenerationEvictionRule | None = None,
) -> AbstractContextManager[Any]:
    """The runner/perlayer_masks scope for one case, or an inert nullcontext.

    Method-blind and declaration-driven, exactly as the engine reads ``requires_attentions``
    / ``requires_keys`` off an eviction rule: an attachment that leaves the cache with a
    DIFFERENT kept width per layer marks itself with the plain boolean
    ``requires_perlayer_masks``, and only then is the scope opened. The SAME declaration is
    read off an eviction rule, because a rule that compresses at the document boundary
    leaves exactly the same state for the question forward to meet. Every attachment and
    every rule without the attribute -- and the dense reference, which has neither -- gets
    ``nullcontext()``, which changes nothing.

    WHY THE WHOLE CASE and not just the question forward: when the question is hidden from
    the attachment the engine prefills it as a SEPARATE multi-token forward at the
    document's own offsets, AFTER the attachment context has closed, so no attachment-scoped
    seam can reach it. The scope spans prefill and decode instead; the document prefill and
    any forwards the attachment itself drives are contiguous and are recognised by the
    scope's analytic fast path (passed through untouched), and single-token decodes under
    sdpa are already correct per layer. Teardown is the context exit, before the peak-memory
    meter is read.
    """
    if not (
        getattr(attachment, "requires_perlayer_masks", False)
        or getattr(rule, "requires_perlayer_masks", False)
    ):
        return nullcontext()
    from kvbench.runner.perlayer_masks import perlayer_question_masks

    return perlayer_question_masks(model)


def _prefill(
    model: Any,
    *,
    case: NeedleCase,
    cache: Any,
    device: torch.device,
    attachment: PrefillAttachment | None,
    query_visible_to_attachment: bool,
    requires_attentions: bool,
) -> Any:
    if attachment is None or query_visible_to_attachment:
        prompt = torch.tensor([case.prompt_token_ids], dtype=torch.long, device=device)
        context = attachment(model) if attachment is not None else nullcontext()
        with context:
            return _forward(
                model,
                input_ids=prompt,
                cache=cache,
                cache_position=None,
                requires_attentions=requires_attentions,
            )
    document = torch.tensor([case.document_token_ids], dtype=torch.long, device=device)
    with attachment(model):
        _forward(
            model,
            input_ids=document,
            cache=cache,
            cache_position=None,
            requires_attentions=False,
        )
    return _prefill_question(
        model,
        case=case,
        cache=cache,
        device=device,
        requires_attentions=requires_attentions,
    )


def _prefill_document(
    model: Any,
    *,
    case: NeedleCase,
    cache: Any,
    device: torch.device,
    requires_attentions: bool,
) -> Any:
    """Prefill the document block alone, at its own contiguous offsets.

    The first half of a case whose eviction event fires at the DOCUMENT boundary: the
    forward that fills the cache with document keys and nothing else, so the selection that
    follows can only see document rows and document positions.
    """
    document = torch.tensor([case.document_token_ids], dtype=torch.long, device=device)
    return _forward(
        model,
        input_ids=document,
        cache=cache,
        cache_position=None,
        requires_attentions=requires_attentions,
    )


def _prefill_question(
    model: Any,
    *,
    case: NeedleCase,
    cache: Any,
    device: torch.device,
    requires_attentions: bool,
) -> Any:
    """Prefill the question block as its own forward at the document's absolute offsets.

    ONE definition of the question forward, shared by both ways a case can already be
    compressed when the question is read: an attachment that compressed inside the document
    forward, and an eviction rule whose event fired at the document boundary. The question
    meets the compressed cache identically in both, which is what makes the two comparable.
    """
    question = torch.tensor([case.question_token_ids], dtype=torch.long, device=device)
    positions = torch.arange(
        len(case.document_token_ids),
        len(case.prompt_token_ids),
        dtype=torch.long,
        device=device,
    )
    return _forward(
        model,
        input_ids=question,
        cache=cache,
        cache_position=positions,
        requires_attentions=requires_attentions,
    )


def _initial_position_ledger(cache: Any, prompt_token_count: int) -> tuple[torch.Tensor, ...]:
    metrics = inspect_cache(cache)
    if any(layer.tokens != prompt_token_count for layer in metrics.layers):
        raise GenerationEngineError(
            "generation-time eviction after reading-time compression requires an explicit "
            "retained-position adapter"
        )
    ledgers = []
    for layer in metrics.layers:
        positions = torch.arange(prompt_token_count, dtype=torch.long)
        ledgers.append(positions.reshape(1, 1, -1).expand(layer.batch_size, layer.kv_heads, -1).clone())
    return tuple(ledgers)


def _append_position(
    ledgers: Sequence[torch.Tensor],
    *,
    absolute_position: int,
) -> tuple[torch.Tensor, ...]:
    appended = []
    for positions in ledgers:
        value = torch.full(
            (*positions.shape[:2], 1),
            absolute_position,
            dtype=torch.long,
            device=positions.device,
        )
        appended.append(torch.cat((positions, value), dim=-1))
    return tuple(appended)


def _append_positions(
    ledgers: Sequence[torch.Tensor],
    *,
    absolute_positions: Sequence[int],
) -> tuple[torch.Tensor, ...]:
    """The block form of _append_position: grow every ledger by a run of positions.

    Used once per case, for the question block appended to a cache that a boundary eviction
    has already compressed; the appended positions are the question's own absolute offsets,
    so the ledger stays the exact RoPE position of every row the cache holds.
    """
    block = list(absolute_positions)
    appended = []
    for positions in ledgers:
        values = torch.tensor(block, dtype=positions.dtype, device=positions.device)
        values = values.reshape(1, 1, -1).expand(*positions.shape[:2], len(block))
        appended.append(torch.cat((positions, values), dim=-1))
    return tuple(appended)


def _select_positions(
    ledgers: Sequence[torch.Tensor],
    selections: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    selected = []
    for positions, indices in zip(ledgers, selections, strict=True):
        selected.append(torch.gather(positions, 2, indices.to(positions.device, dtype=torch.long)))
    return tuple(selected)


def _group_attentions(output: Any, *, num_kv_heads: int) -> tuple[torch.Tensor, ...]:
    attentions = getattr(output, "attentions", None)
    if not isinstance(attentions, tuple) or not attentions:
        raise GenerationEngineError(
            "attached eviction rule requested attentions but the model returned none"
        )
    grouped = []
    for layer_index, value in enumerate(attentions):
        if not isinstance(value, torch.Tensor):
            raise GenerationEngineError(f"attention layer {layer_index} is not a tensor")
        grouped.append(sum_query_head_votes(value, num_kv_heads=num_kv_heads))
    return tuple(grouped)


class _PostRoPEQueryCapture:
    """Method-blind capture of the model's post-rotary query rows for the query seam.

    A rule that declares requires_queries needs the post-rotary (post-RoPE) query rows
    the model actually attended with -- the same tensors it forms attention logits from.
    Those rows are internal to the attention forward and are never stored in the cache
    (only keys and values are), so this temporarily rebinds each modeling module's
    apply_rotary_pos_emb to a recorder that records the detached post-rotary query rows in
    layer call order, then returns the original result unchanged -- it never touches the
    tensors, so the forward is byte-identical. Rotary is applied BEFORE the attention-
    implementation dispatch, so the capture works under every implementation (eager, sdpa,
    flash), which lets a rule realizing a ragged per-layer cache run on the sdpa path a
    global causal mask supports. The per-layer scaling is read from the attention modules.
    harvest() groups the calls since the previous harvest by layer (one rotary call per
    layer per forward, concatenated across forwards) and clears the buffer; a model with no
    rotary records nothing and the engine fails the run rather than exposing pre-rotary
    tensors.
    """

    def __init__(self, model: Any) -> None:
        homes: list[Any] = []
        seen: set[str] = set()
        scaling: dict[int, float] = {}
        for module in model.modules():
            layer = getattr(module, "layer_idx", None)
            factor = getattr(module, "scaling", None)
            if isinstance(layer, int) and factor is not None and hasattr(module, "num_key_value_groups"):
                scaling[layer] = float(factor)
            home = sys.modules.get(type(module).__module__)
            if home is None or not hasattr(home, "apply_rotary_pos_emb"):
                continue
            if home.__name__ in seen:
                continue
            seen.add(home.__name__)
            homes.append(home)
        self._homes = homes
        self._scaling_by_layer = [scaling[layer] for layer in sorted(scaling)]
        self._num_layers = len(self._scaling_by_layer)
        self._saved: dict[str, Any] = {}
        self._calls: list[torch.Tensor] = []

    def __enter__(self) -> "_PostRoPEQueryCapture":
        for home in self._homes:
            self._saved[home.__name__] = home.apply_rotary_pos_emb
            home.apply_rotary_pos_emb = self._make(self._saved[home.__name__])
        return self

    def __exit__(self, *exception: Any) -> None:
        for home in self._homes:
            if home.__name__ in self._saved:
                home.apply_rotary_pos_emb = self._saved[home.__name__]
        self._saved.clear()

    def _make(self, original: Callable[..., Any]) -> Callable[..., Any]:
        def recorder(query, key, *args, **kwargs):
            rotated = original(query, key, *args, **kwargs)
            self._calls.append(rotated[0][0].detach())  # (Hq, rows, hd) post-rotary query
            return rotated

        return recorder

    def harvest(self) -> tuple[tuple[torch.Tensor, ...] | None, tuple[float, ...] | None]:
        if not self._calls or self._num_layers < 1:
            self._calls = []
            return None, None
        n = self._num_layers
        # one rotary call per layer per forward, in layer order; group by layer and
        # concatenate across any forwards that ran since the previous harvest.
        by_layer: list[list[torch.Tensor]] = [[] for _ in range(n)]
        for index, rows in enumerate(self._calls):
            by_layer[index % n].append(rows)
        rows_by_layer = tuple(torch.cat(by_layer[layer], dim=1) for layer in range(n))
        scaling = tuple(self._scaling_by_layer[layer] for layer in range(n))
        self._calls = []
        return rows_by_layer, scaling


def _evict(
    *,
    cache: Any,
    output: Any,
    rule: GenerationEvictionRule,
    kept_tokens_per_kv_head: int | None,
    per_layer_kept_tokens: Sequence[int] | None,
    ledgers: Sequence[torch.Tensor],
    phase: Literal["prefill", "decode"],
    step_index: int,
    absolute_position: int,
    num_kv_heads: int,
    query_rows: tuple[torch.Tensor, ...] | None = None,
    attention_scaling: tuple[float, ...] | None = None,
    attention_softcap: float | None = None,
    derive_layer_budget: bool = False,
) -> tuple[CacheEvent, tuple[torch.Tensor, ...]]:
    grouped = (
        _group_attentions(output, num_kv_heads=num_kv_heads)
        if rule.requires_attentions
        else None
    )
    values = (
        tuple(layer.values for layer in cache.layers)
        if bool(getattr(rule, "requires_values", False))
        else None
    )
    keys = (
        tuple(layer.keys for layer in cache.layers)
        if bool(getattr(rule, "requires_keys", False))
        else None
    )
    # The value and key seams hand the rule live tensors (cloning would double peak cache
    # memory), so mutation is DETECTED instead of prevented: a float64 checksum per layer
    # before and after selection catches any in-place edit.
    value_checksums = (
        tuple(float(tensor.to(torch.float64).sum()) for tensor in values)
        if values is not None
        else None
    )
    key_checksums = (
        tuple(float(tensor.to(torch.float64).sum()) for tensor in keys)
        if keys is not None
        else None
    )
    context = EvictionContext(
        phase=phase,
        step_index=step_index,
        absolute_position=absolute_position,
        cache_metrics=inspect_cache(cache),
        cache_positions=tuple(value.clone() for value in ledgers),
        grouped_attentions=grouped,
        cache_values=values,
        cache_keys=keys,
        query_rows=query_rows,
        attention_scaling=attention_scaling,
        attention_softcap=attention_softcap,
    )
    selections = tuple(rule.select(context))
    if values is not None and value_checksums is not None:
        after = tuple(float(tensor.to(torch.float64).sum()) for tensor in values)
        if after != value_checksums:
            raise GenerationEngineError(
                "the selection rule mutated the cache value tensors"
            )
    if keys is not None and key_checksums is not None:
        after_keys = tuple(float(tensor.to(torch.float64).sum()) for tensor in keys)
        if after_keys != key_checksums:
            raise GenerationEngineError(
                "the selection rule mutated the cache key tensors"
            )
    try:
        if derive_layer_budget:
            # A rule that determines its own ragged allocation (e.g. a per-cell floor plus a
            # global remainder) returns per-layer selections whose widths ARE the realized
            # rectangle; the engine measures those widths and meters the real per-layer bytes,
            # rather than the caller pre-declaring a rectangle it cannot know before
            # the data-dependent selection runs. Method-blind: only the tensor widths are read.
            derived = [int(selection.shape[-1]) for selection in selections]
            record = apply_physical_eviction(
                cache,
                selections,
                per_layer_kept_tokens=derived,
            )
        elif per_layer_kept_tokens is not None:
            record = apply_physical_eviction(
                cache,
                selections,
                per_layer_kept_tokens=per_layer_kept_tokens,
            )
        else:
            record = apply_physical_eviction(
                cache,
                selections,
                kept_tokens_per_kv_head=kept_tokens_per_kv_head,
            )
    except PhysicalCacheError as exc:
        raise GenerationEngineError(f"eviction rule returned an invalid selection: {exc}") from exc
    selected_ledgers = _select_positions(ledgers, selections)
    return (
        CacheEvent.from_record(
            phase=phase,
            step_index=step_index,
            absolute_position=absolute_position,
            record=record,
        ),
        selected_ledgers,
    )


def generate_case(
    *,
    model: Any,
    case: NeedleCase,
    max_new_tokens: int,
    generation_seed: int,
    query_visible_to_attachment: bool,
    eviction_rule: GenerationEvictionRule | None,
    kept_tokens_per_kv_head: int | None,
    per_layer_kept_tokens: Sequence[int] | None = None,
    clock: Clock,
    peak_memory_meter: PeakMemoryMeter,
    required_device_type: str,
    prefill_attachment: PrefillAttachment | None = None,
    eos_token_id: int | None = None,
) -> GenerationResult:
    """Run one resolved case without inspecting method names or defining score semantics."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise GenerationEngineError("max_new_tokens must be a positive integer")
    if isinstance(generation_seed, bool) or not isinstance(generation_seed, int) or generation_seed < 0:
        raise GenerationEngineError("generation_seed must be a nonnegative integer")
    if not isinstance(query_visible_to_attachment, bool):
        raise GenerationEngineError("query visibility must be explicit")
    if not required_device_type:
        raise GenerationEngineError("required_device_type must be explicit")
    if kept_tokens_per_kv_head is not None and per_layer_kept_tokens is not None:
        raise GenerationEngineError(
            "supply either a uniform or a per-layer kept-token budget, not both"
        )
    budget_supplied = kept_tokens_per_kv_head is not None or per_layer_kept_tokens is not None
    if (eviction_rule is None) != (not budget_supplied):
        raise GenerationEngineError(
            "eviction rule and a kept-token budget must be supplied together"
        )
    if eviction_rule is not None:
        if not getattr(eviction_rule, "identifier", ""):
            raise GenerationEngineError("eviction rule must expose a nonempty identifier")
        if not isinstance(getattr(eviction_rule, "requires_attentions", None), bool):
            raise GenerationEngineError("eviction rule must declare whether it needs attentions")
    # The boundary seam (off by default, declaration-driven exactly like the key and query
    # seams): a rule that declares evicts_at_document_boundary has its prefill eviction fired
    # at the END OF THE DOCUMENT instead of the end of the joint prompt, and the question is
    # then prefilled as its own forward against the compressed cache. A rule that does not
    # declare it never reaches the branch.
    document_boundary = bool(
        eviction_rule is not None
        and getattr(eviction_rule, "evicts_at_document_boundary", False)
    )
    if document_boundary and prefill_attachment is not None:
        raise GenerationEngineError(
            "a boundary-eviction rule and a prefill attachment cannot both compress one case"
        )

    device = _model_device(model)
    if device.type != required_device_type:
        raise GenerationEngineError(
            f"model is on {device.type}, required device is {required_device_type}"
        )
    text_config = _text_config(model)
    num_kv_heads = getattr(text_config, "num_key_value_heads", None)
    if not isinstance(num_kv_heads, int) or num_kv_heads < 1:
        raise GenerationEngineError("model config lacks a positive key-value-head count")
    maximum = getattr(text_config, "max_position_embeddings", None)
    required_positions = len(case.prompt_token_ids) + max_new_tokens
    if isinstance(maximum, int) and required_positions > maximum:
        raise GenerationEngineError(
            f"case requires {required_positions} positions but model supports {maximum}"
        )

    model.eval()
    cache = DynamicCache(config=model.config)
    cache_events: list[CacheEvent] = []
    requires_attentions = bool(eviction_rule and eviction_rule.requires_attentions)
    requires_keys = bool(eviction_rule and getattr(eviction_rule, "requires_keys", False))
    requires_queries = bool(eviction_rule and getattr(eviction_rule, "requires_queries", False))
    derive_layer_budget = bool(
        eviction_rule and getattr(eviction_rule, "determines_layer_budget", False)
    )
    attention_softcap: float | None = None
    if requires_queries:
        raw_softcap = getattr(text_config, "attn_logit_softcapping", None)
        attention_softcap = None if raw_softcap in (None, 0, 0.0) else float(raw_softcap)
    query_capture = _PostRoPEQueryCapture(model) if requires_queries else None
    capture_manager: AbstractContextManager[Any] = (
        query_capture if query_capture is not None else nullcontext()
    )
    peak_memory_meter.start(device)
    started_ns = clock.now_ns()
    try:
        with (
            torch.random.fork_rng(devices=[]),
            torch.inference_mode(),
            capture_manager,
            _perlayer_mask_scope(model, prefill_attachment, eviction_rule),
        ):
            torch.manual_seed(generation_seed)
            # The compressed prefix the eviction acts on: the document alone under the
            # boundary seam, the whole prompt otherwise (the unchanged default).
            compressed_token_count = (
                len(case.document_token_ids)
                if document_boundary
                else len(case.prompt_token_ids)
            )
            output = (
                _prefill_document(
                    model,
                    case=case,
                    cache=cache,
                    device=device,
                    requires_attentions=requires_attentions,
                )
                if document_boundary
                else _prefill(
                    model,
                    case=case,
                    cache=cache,
                    device=device,
                    attachment=prefill_attachment,
                    query_visible_to_attachment=query_visible_to_attachment,
                    requires_attentions=requires_attentions,
                )
            )
            prefill_model_completed_ns = clock.now_ns()
            ledgers: tuple[torch.Tensor, ...] = ()
            if eviction_rule is not None:
                ledgers = _initial_position_ledger(cache, compressed_token_count)
                prefill_queries, prefill_scaling = (
                    query_capture.harvest() if query_capture is not None else (None, None)
                )
                if requires_queries and prefill_queries is None:
                    raise GenerationEngineError(
                        "attached rule requested post-rotary queries but the model exposed "
                        "none; the model must apply rotary position embeddings"
                    )
                event, ledgers = _evict(
                    cache=cache,
                    output=output,
                    rule=eviction_rule,
                    kept_tokens_per_kv_head=kept_tokens_per_kv_head,  # type: ignore[arg-type]
                    per_layer_kept_tokens=per_layer_kept_tokens,
                    ledgers=ledgers,
                    phase="prefill",
                    step_index=0,
                    absolute_position=compressed_token_count - 1,
                    num_kv_heads=num_kv_heads,
                    query_rows=prefill_queries,
                    attention_scaling=prefill_scaling,
                    attention_softcap=attention_softcap,
                    derive_layer_budget=derive_layer_budget,
                )
                cache_events.append(event)
            first_eviction_completed_ns = clock.now_ns()
            if document_boundary:
                # The question is read AFTER the eviction, so it attends the compressed
                # cache; its rows are appended to the ledger at their own absolute offsets
                # and the answer is decoded from this forward's final logits.
                output = _prefill_question(
                    model,
                    case=case,
                    cache=cache,
                    device=device,
                    requires_attentions=requires_attentions,
                )
                ledgers = _append_positions(
                    ledgers,
                    absolute_positions=range(
                        len(case.document_token_ids), len(case.prompt_token_ids)
                    ),
                )
            first_token = int(output.logits[0, -1].argmax(dim=-1).item())
            generated = [first_token]
            first_token_ready_ns = clock.now_ns()

            while len(generated) < max_new_tokens and generated[-1] != eos_token_id:
                absolute_position = len(case.prompt_token_ids) + len(generated) - 1
                token = torch.tensor([[generated[-1]]], dtype=torch.long, device=device)
                position = torch.tensor([absolute_position], dtype=torch.long, device=device)
                output = _forward(
                    model,
                    input_ids=token,
                    cache=cache,
                    cache_position=position,
                    requires_attentions=requires_attentions,
                )
                if eviction_rule is not None:
                    ledgers = _append_position(ledgers, absolute_position=absolute_position)
                    step_queries, step_scaling = (
                        query_capture.harvest() if query_capture is not None else (None, None)
                    )
                    if requires_queries and step_queries is None:
                        raise GenerationEngineError(
                            "attached rule requested post-rotary queries but the model exposed "
                            "none; eager attention is required for the query seam"
                        )
                    event, ledgers = _evict(
                        cache=cache,
                        output=output,
                        rule=eviction_rule,
                        kept_tokens_per_kv_head=kept_tokens_per_kv_head,  # type: ignore[arg-type]
                        per_layer_kept_tokens=per_layer_kept_tokens,
                        ledgers=ledgers,
                        phase="decode",
                        step_index=len(generated),
                        absolute_position=absolute_position,
                        num_kv_heads=num_kv_heads,
                        query_rows=step_queries,
                        attention_scaling=step_scaling,
                        attention_softcap=attention_softcap,
                        derive_layer_budget=derive_layer_budget,
                    )
                    cache_events.append(event)
                generated.append(int(output.logits[0, -1].argmax(dim=-1).item()))
            completed_ns = clock.now_ns()
    finally:
        device_memory = peak_memory_meter.finish()

    timing = RawTimingEvents(
        started_ns=started_ns,
        prefill_model_completed_ns=prefill_model_completed_ns,
        first_eviction_completed_ns=first_eviction_completed_ns,
        first_token_ready_ns=first_token_ready_ns,
        completed_ns=completed_ns,
        generated_token_count=len(generated),
    )
    return GenerationResult(
        generated_token_ids=tuple(generated),
        cache_events=tuple(cache_events),
        final_cache=inspect_cache(cache),
        timing=timing,
        device_memory=device_memory,
    )

