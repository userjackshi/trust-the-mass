# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: rendered_context and the prefill replay follow kvpress pipeline.py
# (preprocess, _forward). See NOTICE.
"""Kept-position probe: which token positions each method keeps, and where.

Replays the RULER and LongBench cells' own contexts, prefill only, through the same
construction path the launcher uses (factories, budget binding, the pinned pipeline's
preprocessing and prefill), and records the kept position set per (layer, KV head) for each
method. Reads no outcome metric; writes one JSONL row per (method, condition, budget,
context) to analysis/kept_positions/<model>.jsonl.

It compares where methods with the same byte budget spend it (the recency window against
the body), how their position deciles differ, and which of them cover the RULER answer
spans, for example Compactor against ContourKVEnforced at short contexts.

==============================================================================
RUNBOOK
==============================================================================

From the repository root on one GPU, with KVBENCH_DATA_ROOT, KVBENCH_DEVICE and
KVBENCH_KVPRESS_SOURCE set as for any kvbench run. One invocation per model;
--n-contexts 13 covers all nine answer-verbatim RULER tasks (the default 6 covers four):

    PYTHONPATH=. python -B kvbench/analysis/kept_positions.py \
        --model qwen3-8b --n-contexts 13

QUICK CHECK FIRST (2 contexts, one condition, one budget; about 10 min, checks the three
capture seams against the physical cache on the real checkpoint before the full run):

    PYTHONPATH=. python -B kvbench/analysis/kept_positions.py \
        --model qwen3-8b --n-contexts 2 --conditions ruler:len4096 --budgets 32 --tag quick

READ THE RESULT (writes nothing; prints the comparison):

    python -B kvbench/analysis/kept_positions_summary.py --model qwen3-8b

CPU SELF-TEST (no GPU, no checkpoints; checks the capture machinery itself):

    PYTHONPATH=. python -B kvbench/analysis/kept_positions.py --selftest

Cost: the ContourKV methods are KVzip-scored, with a second forward pass the paper
measured at 8.7 to 13.6 times a dense prefill (Llama-3.1-8B and Qwen2.5-7B at 4,096 and
16,384 tokens), so they dominate wall time.

==============================================================================
WHAT IS HOOKED (capture seams; the pinned wheel stays byte-identical on disk)
==============================================================================

snapkv, compactor -- BOTH are plain ScorerPress subclasses in kvpress 0.5.4
    (evaluate_registry PRESS_REGISTRY: "snapkv" -> SnapKVPress(),
    "compactor" -> CompactorPress(); neither is wrapped in AdaKV/Composed/Critical).
    Selection is therefore ScorerPress.compress: scores (B, H_kv, S) ->
    scores.topk(int(S * (1 - compression_ratio)), dim=-1).indices -> gather.
    It is PER KV HEAD, not per layer: each KV head gets its own index set of the
    same size. CompactorPress is not a scorer of its own -- it BLENDS two child
    ScorerPresses (LeverageScorePress on pre-RoPE keys, NonCausalAttnPress on
    chunked non-causal attention), pads sink_size_start=8 head / sink_size_end=4
    tail positions with the running max, and hands the blend back to the SAME
    ScorerPress.compress topk. Crucially LeverageScorePress draws a fresh Gaussian
    sketch (torch.randn) per call, so its score is STOCHASTIC and may never be
    recomputed: the probe patches type(press).score to STASH the one tensor the
    press actually produced, patches type(press).compress to call the ORIGINAL
    compress unchanged, then recomputes topk from the stashed tensor and PROVES
    the recomputation by asserting keys.gather(2, idx) is bitwise equal to the
    keys the original compress returned. Both patches are in-memory, on the press's
    own class only (never on ScorerPress, which would also intercept Compactor's
    child presses), and are removed on context exit.

contourkv_enforced -- kvbench's own press
    (kvbench/presses/contourkv.py ContourKVPress with rectangle_cap, the
    ContourKVEnforced entry of methods.json). Selection is not a topk: compress_post runs
    floor_only_allocate (per-(layer, KV head) recency floor + a GLOBAL kvzip-rank
    remainder walk capped at base_s per cell) and then build_layer_selections, which
    rectangularizes to the forced base_s rectangle, topping short cells up with their
    own next-best kvzip keys. The probe patches the two MODULE-LEVEL functions in
    kvbench.presses.contourkv -- floor_only_allocate (records the ALLOCATED
    per-cell sets and the floor/remainder diag) and build_layer_selections (records
    the PHYSICAL per-layer (1, n_kv, rectangle) index tensors) -- each wrapping the
    original and returning its value unchanged. The physical selection is the primary
    kept set (it is what survives in the cache); the allocated set is reported
    alongside so rectangle top-up padding can be separated from real grants.

VALIDATION (hard assert, every arm, every prefill): the captured index tensor's
layer count, per-layer KV-head count, and per-head length must equal the realized
DynamicCache shapes read exactly as meter_cache_bytes.cache_layer_sizes reads them; indices
must be in [0, context_tokens) and duplicate-free per head. A capture that disagrees
with the physical cache is a bug and stops the run.

REDUCTIONS (which statistic uses which):
  * recency_fraction, positional_profile   -> PER (layer, KV head), then averaged
        over heads and layers. This measures how the budget is spent:
        every head holds exactly the same number of slots, so the mean over cells is
        the fraction of the physical budget sitting in that region. A per-layer
        union variant is reported alongside (recency_*_union, decile_*_union).
  * answer_span_coverage                   -> PER LAYER UNION over KV heads (the
        answer token is recoverable at that layer if ANY KV head kept it), reported
        as mean/min over layers; the stricter per-cell mean is also reported.
  * jaccard                                -> BOTH: jaccard_union (per-layer union
        sets, mean over layers) and jaccard_head (per (layer, head), mean over cells).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import DynamicCache

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
TREE = Path(os.environ.get("KVBENCH_TREE", _REPO))
KVPRESS_SRC = Path(os.environ.get("KVBENCH_KVPRESS_SOURCE", _REPO.parent / "kvpress-src"))
OUT_DIR = _HERE / "kept_positions"

DEFAULT_ARMS = ["snapkv", "compactor", "contourkv_enforced"]
DEFAULT_CONDITIONS = "ruler:len4096,ruler:len8192,ruler:len16384"
DEFAULT_BUDGETS = "32,128"

# RULER tasks whose gold answer appears VERBATIM in the context. qa_*/cwe/fwe are
# excluded: qa_* answers are extracted spans of a SQuAD/HotpotQA passage embedded in the context that
# need not be literal, and cwe/fwe answers are aggregate word statistics.
VERBATIM_ANSWER_TASKS = ("niah_", "vt")

RECENCY_WINDOWS = (16, 64)
N_DECILES = 10
# Whitespace a chat template may trim off the raw context before the answer-span map
# refuses to proceed (locate_context_span). On the paper's RULER contexts: at most 3
# characters (RULER vt carries one leading space and two trailing newlines).
MAX_CONTEXT_TRIM_CHARS = 64

_MISSING = object()


# --------------------------------------------------------------------------- #
# Same as meter_cache_bytes.py: cache shapes, experiment files, context sampling
# --------------------------------------------------------------------------- #


def cache_layer_sizes(cache) -> list[dict]:
    """Per-layer key/value shapes and bytes, tolerant of DynamicCache layouts.

    The same function as meter_cache_bytes.py, so the probe reads the realized cache the
    same way the byte meter does.
    """
    layers = []
    if hasattr(cache, "layers") and cache.layers:
        pairs = [(l.keys, l.values) for l in cache.layers]
    else:
        pairs = list(zip(cache.key_cache, cache.value_cache))
    for keys, values in pairs:
        layers.append(
            {
                "tokens": int(keys.shape[-2]),
                "kv_heads": int(keys.shape[1]),
                "key_bytes": int(keys.numel() * keys.element_size()),
                "value_bytes": int(values.numel() * values.element_size()),
            }
        )
    return layers


def committed_experiment(bench: str, model: str, stem: str) -> dict:
    path = TREE / "kvbench/configs" / bench / model / f"{stem}.json"
    return {"experiment": json.loads(path.read_text())}


def contexts_for(loader, cfg, bench: str) -> list[tuple[str, str, list[str]]]:
    """The cells' own contexts: the first row per task of the sampled frame
    (meter_cache_bytes.contexts_for, extended to carry the official answer strings)."""
    from kvbench.runner.harness_backend import HarnessRunBackend

    frame = loader(cfg)
    frame = HarnessRunBackend._restrict_tasks(frame, cfg["experiment"]["benchmark"])
    frame = HarnessRunBackend._apply_sampling(frame, cfg["experiment"]["benchmark"])
    if bench == "ruler":
        rows = frame.groupby("task", sort=True, group_keys=False).head(1)
    else:
        rows = frame.head(5)
    seen: set[str] = set()
    out: list[tuple[str, str, list[str]]] = []
    for _, row in rows.iterrows():
        if row["context"] in seen:
            continue
        seen.add(row["context"])
        answers = [str(a) for a in list(row["answer"])] if "answer" in row.index else []
        out.append((str(row["task"]), row["context"], answers))
    return out


def rendered_context(tokenizer, context: str) -> str:
    """The EXACT string the pinned pipeline preprocess tokenizes (kvpress 0.5.4
    pipeline.py preprocess): the chat template applied with the separator split when
    a template exists, otherwise the bos token prefix. Truncation is applied by the
    caller on the token axis, exactly as preprocess does."""
    if getattr(tokenizer, "chat_template", None) is None:
        return (getattr(tokenizer, "bos_token", "") or "") + context
    separator = "#" * (len(context) + 10)
    templated = tokenizer.apply_chat_template(
        [{"role": "user", "content": context + separator}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    return templated.split(separator)[0]


# --------------------------------------------------------------------------- #
# Capture seams
# --------------------------------------------------------------------------- #


def _patch(cls, name, replacement):
    original = cls.__dict__.get(name, _MISSING)
    setattr(cls, name, replacement)
    return original


def _unpatch(cls, name, original):
    if original is _MISSING:
        delattr(cls, name)
    else:
        setattr(cls, name, original)


@contextlib.contextmanager
def scorer_press_capture(press):
    """Record the per-(layer, KV head) kept index set of a ScorerPress arm.

    Patches type(press).score to stash the ONE score tensor the press produced (it
    may not be recomputed: Compactor's leverage half draws a fresh Gaussian sketch
    per call) and type(press).compress to call the ORIGINAL compress unchanged, then
    recompute topk from the stashed tensor and PROVE the recomputation by asserting
    the resulting gather is bitwise equal to the keys the original returned.
    """
    from kvpress.presses.scorer_press import ScorerPress

    if not isinstance(press, ScorerPress):
        raise TypeError(
            f"{type(press).__name__} is not a ScorerPress; this seam captures the "
            "scores -> topk selection only"
        )
    cls = type(press)
    record: dict[int, torch.Tensor] = {}
    stash: dict[int, torch.Tensor] = {}
    base_score = cls.score
    base_compress = cls.compress

    def score_wrapper(self, module, hidden_states, keys, values, attentions, kwargs):
        scores = base_score(self, module, hidden_states, keys, values, attentions, kwargs)
        stash[int(module.layer_idx)] = scores
        return scores

    def compress_wrapper(self, module, hidden_states, keys, values, attentions, kwargs):
        layer_idx = int(module.layer_idx)
        stash.pop(layer_idx, None)
        k_len = int(keys.shape[2])
        n_kv = int(keys.shape[1])
        out_keys, out_values = base_compress(
            self, module, hidden_states, keys, values, attentions, kwargs
        )
        ratio = float(getattr(self, "compression_ratio", 0.0))
        if ratio == 0:
            # ScorerPress.compress short-circuits before scoring: everything is kept.
            indices = torch.arange(k_len, device=keys.device).unsqueeze(0).expand(n_kv, k_len)
        else:
            scores = stash.pop(layer_idx, None)
            if scores is None:
                raise AssertionError(
                    f"layer {layer_idx}: compress ran without reaching the patched score; "
                    "the selection seam is wrong for this press"
                )
            n_kept = int(k_len * (1 - ratio))
            indices = scores.topk(n_kept, dim=-1).indices[0]  # (n_kv, n_kept)
            gather = indices.unsqueeze(0).unsqueeze(-1).expand(
                1, n_kv, indices.shape[-1], keys.shape[-1]
            )
            if not torch.equal(keys.gather(2, gather), out_keys):
                raise AssertionError(
                    f"layer {layer_idx}: recomputed topk does not reproduce the press's own "
                    "compressed keys bitwise; the captured index set is NOT the kept set"
                )
        record[layer_idx] = indices.detach().to("cpu").clone()
        return out_keys, out_values

    original_score = _patch(cls, "score", score_wrapper)
    original_compress = _patch(cls, "compress", compress_wrapper)
    try:
        yield record
    finally:
        _unpatch(cls, "score", original_score)
        _unpatch(cls, "compress", original_compress)
        stash.clear()


@contextlib.contextmanager
def contourkv_press_capture():
    """Record the ContourKV press's ALLOCATED per-cell sets and its PHYSICAL per-layer
    selections, by wrapping the two module-level functions compress_post calls."""
    import kvbench.presses.contourkv as contourkv

    captured: dict = {"selections": None, "assign": None, "diag": None, "calls": 0}
    original_selections = contourkv.build_layer_selections
    original_allocate = contourkv.floor_only_allocate

    def allocate_wrapper(*args, **kwargs):
        assign, diag = original_allocate(*args, **kwargs)
        captured["assign"] = {cell: list(positions) for cell, positions in assign.items()}
        captured["diag"] = dict(diag)
        return assign, diag

    def selections_wrapper(*args, **kwargs):
        selections, shaped = original_selections(*args, **kwargs)
        captured["selections"] = [s.detach().to("cpu").clone() for s in selections]
        captured["calls"] += 1
        return selections, shaped

    contourkv.floor_only_allocate = allocate_wrapper
    contourkv.build_layer_selections = selections_wrapper
    try:
        yield captured
    finally:
        contourkv.floor_only_allocate = original_allocate
        contourkv.build_layer_selections = original_selections


def kept_from_scorer_record(record: dict[int, torch.Tensor]) -> list[np.ndarray]:
    if not record:
        raise AssertionError("the scorer capture recorded no layer at all")
    layers = sorted(record)
    if layers != list(range(len(layers))):
        raise AssertionError(f"scorer capture layer indices are not contiguous: {layers}")
    return [record[i].numpy().astype(np.int64) for i in layers]


def kept_from_contourkv_capture(captured: dict) -> list[np.ndarray]:
    selections = captured.get("selections")
    if selections is None:
        raise AssertionError(
            "the ContourKV capture recorded no selections: compress_post never reached "
            "build_layer_selections (score_val None, or context <= per-head budget)"
        )
    if captured["calls"] != 1:
        raise AssertionError(
            f"expected exactly one build_layer_selections call per prefill, got "
            f"{captured['calls']}"
        )
    return [s[0].numpy().astype(np.int64) for s in selections]


def validate_capture(kept: list[np.ndarray], cache, n_ctx: int, label: str) -> None:
    """Hard gate: the captured index sets must agree with the physical cache."""
    layers = cache_layer_sizes(cache)
    if len(kept) != len(layers):
        raise AssertionError(
            f"{label}: captured {len(kept)} layers, cache realized {len(layers)}"
        )
    for index, (rows, info) in enumerate(zip(kept, layers)):
        if rows.ndim != 2:
            raise AssertionError(f"{label}: layer {index} capture is not (n_kv, k)")
        if int(rows.shape[0]) != info["kv_heads"]:
            raise AssertionError(
                f"{label}: layer {index} captured {rows.shape[0]} KV heads, cache has "
                f"{info['kv_heads']}"
            )
        if int(rows.shape[1]) != info["tokens"]:
            raise AssertionError(
                f"{label}: layer {index} captured {rows.shape[1]} kept positions, cache "
                f"realized {info['tokens']} tokens"
            )
        if rows.size and (int(rows.min()) < 0 or int(rows.max()) >= n_ctx):
            raise AssertionError(
                f"{label}: layer {index} captured a position outside [0, {n_ctx})"
            )
        for head in range(rows.shape[0]):
            row = rows[head]
            if np.unique(row).size != row.size:
                raise AssertionError(
                    f"{label}: layer {index} head {head} captured duplicate positions"
                )


# --------------------------------------------------------------------------- #
# Anatomy
# --------------------------------------------------------------------------- #


def _decile_counts(positions: np.ndarray, n_ctx: int) -> np.ndarray:
    deciles = np.minimum((positions * N_DECILES) // max(n_ctx, 1), N_DECILES - 1)
    return np.bincount(deciles, minlength=N_DECILES).astype(np.float64)


def selection_anatomy(kept: list[np.ndarray], n_ctx: int) -> dict:
    """Per-(layer, head) and per-layer-union positional anatomy of a kept set."""
    per_cell_recency: dict[int, list[float]] = {w: [] for w in RECENCY_WINDOWS}
    per_layer_recency: dict[int, list[float]] = {w: [] for w in RECENCY_WINDOWS}
    cell_deciles: list[np.ndarray] = []
    layer_deciles: list[np.ndarray] = []
    union_sizes: list[int] = []
    for rows in kept:
        union = np.unique(rows)
        union_sizes.append(int(union.size))
        for window in RECENCY_WINDOWS:
            threshold = n_ctx - window
            for head in range(rows.shape[0]):
                row = rows[head]
                per_cell_recency[window].append(float((row >= threshold).mean()))
            per_layer_recency[window].append(float((union >= threshold).mean()))
        for head in range(rows.shape[0]):
            row = rows[head]
            cell_deciles.append(_decile_counts(row, n_ctx) / max(row.size, 1))
        layer_deciles.append(_decile_counts(union, n_ctx) / max(union.size, 1))
    record = {
        "n_layers": len(kept),
        "n_kv_heads": int(kept[0].shape[0]) if kept else 0,
        "kept_per_layer": [int(rows.shape[1]) for rows in kept],
        "kept_per_layer_union": union_sizes,
        "union_over_budget_mean": (
            float(np.mean([u / max(int(rows.shape[1]), 1) for u, rows in zip(union_sizes, kept)]))
            if kept
            else None
        ),
        "decile_profile": [round(v, 6) for v in np.mean(cell_deciles, axis=0).tolist()],
        "decile_profile_union": [round(v, 6) for v in np.mean(layer_deciles, axis=0).tolist()],
    }
    for window in RECENCY_WINDOWS:
        # _mean is the PER-CELL reduction (mean over (layer, KV head)) -- the fraction of
        # the physical budget spent in the window. _union_* are the per-layer union sets.
        record[f"recency{window}_mean"] = round(float(np.mean(per_cell_recency[window])), 6)
        record[f"recency{window}_cell_min"] = round(float(np.min(per_cell_recency[window])), 6)
        record[f"recency{window}_union_mean"] = round(
            float(np.mean(per_layer_recency[window])), 6
        )
        record[f"recency{window}_union_min"] = round(
            float(np.min(per_layer_recency[window])), 6
        )
    return record


def answer_span_coverage(kept: list[np.ndarray], answer_tokens: np.ndarray) -> dict:
    """Fraction of the answer-span token indices the arm keeps, per layer union (the
    answer is recoverable at that layer if ANY KV head kept the token) and per cell."""
    if answer_tokens.size == 0:
        return {"answer_tokens": 0}
    per_layer: list[float] = []
    per_cell: list[float] = []
    for rows in kept:
        union = np.unique(rows)
        per_layer.append(float(np.isin(answer_tokens, union).mean()))
        for head in range(rows.shape[0]):
            per_cell.append(float(np.isin(answer_tokens, rows[head]).mean()))
    return {
        "answer_tokens": int(answer_tokens.size),
        "coverage_layer_mean": round(float(np.mean(per_layer)), 6),
        "coverage_layer_min": round(float(np.min(per_layer)), 6),
        "coverage_layer_max": round(float(np.max(per_layer)), 6),
        "coverage_cell_mean": round(float(np.mean(per_cell)), 6),
        "coverage_cell_min": round(float(np.min(per_cell)), 6),
    }


def pairwise_jaccard(left: list[np.ndarray], right: list[np.ndarray]) -> dict:
    """Mean-over-layers jaccard on the per-layer union sets, and mean-over-cells
    jaccard on the head-aligned per-(layer, head) sets."""
    if len(left) != len(right):
        return {"jaccard_union": None, "jaccard_head": None}
    union_scores: list[float] = []
    head_scores: list[float] = []
    for a_rows, b_rows in zip(left, right):
        a_union, b_union = np.unique(a_rows), np.unique(b_rows)
        inter = np.intersect1d(a_union, b_union, assume_unique=True).size
        outer = a_union.size + b_union.size - inter
        union_scores.append(inter / outer if outer else 0.0)
        if a_rows.shape[0] == b_rows.shape[0]:
            for head in range(a_rows.shape[0]):
                a_head = np.unique(a_rows[head])
                b_head = np.unique(b_rows[head])
                hit = np.intersect1d(a_head, b_head, assume_unique=True).size
                total = a_head.size + b_head.size - hit
                head_scores.append(hit / total if total else 0.0)
    return {
        "jaccard_union": round(float(np.mean(union_scores)), 6),
        "jaccard_head": round(float(np.mean(head_scores)), 6) if head_scores else None,
    }


def contourkv_allocation_summary(captured: dict, n_ctx: int, rectangle: int) -> dict:
    """Split ContourKVEnforced's physical rectangle into real grants vs top-up padding."""
    assign = captured.get("assign")
    if not assign:
        return {}
    sizes = np.array([len(v) for v in assign.values()], dtype=np.float64)
    rows = [np.asarray(v, dtype=np.int64) for v in assign.values() if len(v)]
    allocated = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
    diag = captured.get("diag") or {}
    return {
        "alloc_variant": diag.get("variant"),
        "alloc_floor_total": diag.get("floor_total"),
        "alloc_remainder": diag.get("remainder"),
        "alloc_cells": int(sizes.size),
        "alloc_per_cell_mean": round(float(sizes.mean()), 4),
        "alloc_per_cell_min": int(sizes.min()),
        "alloc_per_cell_max": int(sizes.max()),
        "alloc_at_cap_fraction": round(float((sizes >= rectangle).mean()), 6),
        "topup_fraction_of_budget": round(
            float(1.0 - sizes.mean() / max(rectangle, 1)), 6
        ),
        "alloc_decile_profile": (
            [round(v, 6) for v in (_decile_counts(allocated, n_ctx) / allocated.size).tolist()]
            if allocated.size
            else None
        ),
    }


# --------------------------------------------------------------------------- #
# Answer spans
# --------------------------------------------------------------------------- #


def locate_context_span(context_str: str, context: str) -> tuple[int, int, int]:
    """Locate the raw context INSIDE the preprocessed string; (start, end, trim_chars).

    Chat templates differ in how they interpolate the user content, so the preprocessed
    string may NOT end with the raw context: the Qwen templates interpolate it verbatim,
    while Llama 3.1's applies ``| trim`` and therefore carries a whitespace-trimmed form
    (so it fails on RULER vt, the one context that begins with a space). All
    three keep the raw context's TRAILING whitespace, so the content is not the string's
    tail either. ``context.strip()`` survives every one of these templates verbatim, so
    it is what we locate -- with rfind, since the content occurs once and a template
    prefix must never be allowed to win the match.

    Guards, in order: the stripped context must be present at all (a template that
    escapes or normalises the content fails here rather than silently misaligning the
    char->token map); nothing but whitespace may follow the located span (so the span is
    the content tail and not an earlier accidental match); and the discarded surround must
    be a plausible whitespace trim rather than dropped content. Only whitespace can ever
    be discarded -- that is what strip() means -- so the third guard is a tripwire on the
    DATA (a future corpus that pads its contexts), not a proof about the template.
    """
    needle = context.strip()
    start = context_str.rfind(needle)
    if start < 0:
        raise AssertionError(
            "the preprocessed context is not the raw context modulo surrounding "
            "whitespace: the chat template altered the content, so the answer-span "
            "char->token map cannot be trusted"
        )
    end = start + len(needle)
    if context_str[end:].strip():
        raise AssertionError(
            "non-whitespace text follows the located raw context inside the preprocessed "
            f"string ({context_str[end:][:40]!r}); the located span is not the content tail"
        )
    trimmed = len(context) - len(needle)
    if trimmed > MAX_CONTEXT_TRIM_CHARS:
        raise AssertionError(
            f"the raw context carries {trimmed} characters of surrounding whitespace "
            f"(more than {MAX_CONTEXT_TRIM_CHARS}); refusing to assume that is all "
            "template trim"
        )
    return start, end, trimmed


def answer_token_indices(tokenizer, context: str, answers, context_ids) -> tuple[np.ndarray, dict]:
    """Token indices of every verbatim occurrence of every answer string.

    Locates the raw context inside the SAME preprocessed string the pipeline tokenizes
    (locate_context_span), then finds each answer with str.find (all occurrences) IN THAT
    LOCATED SPAN, so no raw-context char offset is ever shifted across a template
    boundary; the char spans become token indices via return_offsets_mapping. The offset
    tokenization is asserted to reproduce the pipeline's context_ids exactly.
    """
    diagnostics: dict = {"answers": len(answers)}
    if not answers:
        return np.zeros(0, dtype=np.int64), {**diagnostics, "answer_span_status": "no_answers"}
    if not getattr(tokenizer, "is_fast", False):
        return np.zeros(0, dtype=np.int64), {
            **diagnostics,
            "answer_span_status": "tokenizer_not_fast",
        }
    context_str = rendered_context(tokenizer, context)
    encoded = tokenizer(context_str, return_offsets_mapping=True, add_special_tokens=False)
    ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    n_tokens = int(context_ids.shape[1])
    pipeline_ids = [int(v) for v in context_ids[0].tolist()]
    if [int(v) for v in ids[:n_tokens]] != pipeline_ids:
        raise AssertionError(
            "offset-mapping tokenization disagrees with the pipeline's context_ids; the "
            "answer-span char->token map would be wrong"
        )
    offsets = offsets[:n_tokens]
    context_start, context_end, trimmed = locate_context_span(context_str, context)
    span_text = context_str[context_start:context_end]
    spans: list[tuple[int, int]] = []
    missing: list[str] = []
    for answer in answers:
        if not answer:
            continue
        found = 0
        start = 0
        while True:
            hit = span_text.find(answer, start)
            if hit < 0:
                break
            spans.append((context_start + hit, context_start + hit + len(answer)))
            found += 1
            start = hit + 1
        if found == 0:
            missing.append(answer)
    token_ids: set[int] = set()
    for span_start, span_end in spans:
        for index, (char_start, char_end) in enumerate(offsets):
            if char_end > span_start and char_start < span_end:
                token_ids.add(index)
    diagnostics.update(
        {
            "answer_span_status": "ok",
            "answer_occurrences": len(spans),
            "answers_not_found": len(missing),
            "answer_truncated_out": bool(spans and not token_ids),
            "answer_span_trim_chars": trimmed,
        }
    )
    return np.array(sorted(token_ids), dtype=np.int64), diagnostics


def is_verbatim_answer_task(task: str) -> bool:
    return any(task == name or task.startswith(name) for name in VERBATIM_ANSWER_TASKS)


# --------------------------------------------------------------------------- #
# Prefill
# --------------------------------------------------------------------------- #


def prefill(pipe, press, context: str):
    """The pinned pipeline's own preprocess + prefill form (meter_cache_bytes.meter_context)."""
    tokenizer = pipe.tokenizer
    max_ctx = min(tokenizer.model_max_length, int(1e10))
    inputs = pipe.preprocess(context, questions=[""], answer_prefix="", max_context_length=max_ctx)
    context_ids = inputs["context_ids"].to(pipe.model.device)
    cache = DynamicCache()
    manager = press(pipe.model) if press is not None else contextlib.nullcontext()
    started = time.time()
    with torch.no_grad(), manager:
        pipe.model.model(input_ids=context_ids, past_key_values=cache)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return context_ids, cache, round(time.time() - started, 2)


def free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    global TREE
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=None, help="committed config model directory")
    parser.add_argument("--tree", default=str(TREE), help="repository root whose kvbench/configs define the cells")
    parser.add_argument("--conditions", default=DEFAULT_CONDITIONS, help="bench:stem comma list")
    parser.add_argument("--budgets", default=DEFAULT_BUDGETS, help="comma list of per-head budgets")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS), help="comma list of registry ids")
    parser.add_argument("--n-contexts", type=int, default=6, help="first N per-task-first contexts")
    parser.add_argument("--tag", default="", help="output filename suffix")
    parser.add_argument("--selftest", action="store_true", help="CPU capture self-test, then exit")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.model:
        parser.error("--model is required unless --selftest is given")

    TREE = Path(args.tree)

    from kvbench.runner.binding import load_binding
    from kvbench.runner.environment import resolve_operational
    from kvbench.runner.factories import (
        make_dataset_loader,
        make_pipeline_factory,
        make_press_binder,
        make_press_factory,
    )
    from kvbench.runner.harness import verify_harness_source

    conditions = []
    for token in args.conditions.split(","):
        token = token.strip()
        if not token:
            continue
        bench, _, stem = token.partition(":")
        if not stem:
            parser.error(f"condition {token!r} must be of the form bench:stem")
        conditions.append((bench, stem))
    budgets = [int(v) for v in args.budgets.split(",") if v.strip()]
    arms = [v.strip() for v in args.arms.split(",") if v.strip()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"__{args.tag}" if args.tag else ""
    out_path = OUT_DIR / f"{args.model}{suffix}.jsonl"
    sink = out_path.open("w")

    operational = resolve_operational()
    source = verify_harness_source(KVPRESS_SRC)
    press_factory = make_press_factory(source)
    loader = make_dataset_loader(operational.data_root)
    pipeline_factory = make_pipeline_factory(operational)

    pipe = None
    binder_cache: dict[str, object] = {}
    for bench, stem_suffix in conditions:
        base_cfg = None
        for arm in arms:
            for budget in budgets:
                path = TREE / "kvbench/configs" / bench / args.model / f"{arm}__s{budget}__{stem_suffix}.json"
                if path.is_file():
                    base_cfg = committed_experiment(bench, args.model, path.stem)
                    break
            if base_cfg is not None:
                break
        if base_cfg is None:
            print(f"[probe] no committed config for {bench}/{stem_suffix}; skipping", flush=True)
            continue
        if pipe is None:
            print(f"[probe] loading model via the pipeline factory ({args.model})", flush=True)
            pipe = pipeline_factory(base_cfg)
        contexts = contexts_for(loader, base_cfg, bench)[: args.n_contexts]
        print(f"[probe] {bench}/{stem_suffix}: {len(contexts)} contexts", flush=True)

        for context_index, (task, context, answers) in enumerate(contexts):
            wants_answers = is_verbatim_answer_task(task)
            answer_tokens = np.zeros(0, dtype=np.int64)
            answer_diagnostics: dict = {"answer_span_status": "task_excluded"}
            for budget in budgets:
                cell_rows: list[dict] = []
                cell_kept: dict[str, list[np.ndarray]] = {}
                for arm in arms:
                    stem = f"{arm}__s{budget}__{stem_suffix}"
                    cfg_path = TREE / "kvbench/configs" / bench / args.model / f"{stem}.json"
                    if not cfg_path.is_file():
                        continue  # no cell for this method and model
                    cfg = committed_experiment(bench, args.model, stem)
                    press = press_factory(cfg)
                    rule_id = cfg["experiment"]["budget"]["translation_rule_id"]
                    if rule_id not in binder_cache:
                        binder_cache[rule_id] = make_press_binder(load_binding(rule_id))
                    binder_cache[rule_id](cfg, press, context, pipe.tokenizer)
                    ratio = getattr(press, "compression_ratio", None)

                    is_contourkv = arm.startswith("contourkv")
                    if is_contourkv:
                        with contourkv_press_capture() as captured:
                            context_ids, cache, seconds = prefill(pipe, press, context)
                        kept = kept_from_contourkv_capture(captured)
                    else:
                        with scorer_press_capture(press) as record:
                            context_ids, cache, seconds = prefill(pipe, press, context)
                        kept = kept_from_scorer_record(record)
                        captured = {}

                    n_ctx = int(context_ids.shape[1])
                    validate_capture(kept, cache, n_ctx, f"{arm}/s{budget}/{stem_suffix}/c{context_index}")
                    layers = cache_layer_sizes(cache)

                    if wants_answers and answer_diagnostics.get("answer_span_status") in (
                        None,
                        "task_excluded",
                    ):
                        answer_tokens, answer_diagnostics = answer_token_indices(
                            pipe.tokenizer, context, answers, context_ids
                        )

                    row = {
                        "model": args.model,
                        "bench": bench,
                        "condition": stem_suffix,
                        "task": task,
                        "context_index": context_index,
                        "budget": budget,
                        "method": arm,
                        "context_tokens": n_ctx,
                        "bound_compression_ratio": ratio,
                        "prefill_seconds": seconds,
                        "realized_total_bytes": sum(
                            l["key_bytes"] + l["value_bytes"] for l in layers
                        ),
                        **selection_anatomy(kept, n_ctx),
                        **answer_diagnostics,
                        **answer_span_coverage(kept, answer_tokens),
                    }
                    if is_contourkv:
                        row.update(
                            contourkv_allocation_summary(
                                captured, n_ctx, int(kept[0].shape[1]) if kept else 0
                            )
                        )
                    cell_rows.append(row)
                    cell_kept[arm] = kept
                    del cache, context_ids, press, captured
                    free_gpu()

                for row in cell_rows:
                    jaccard: dict[str, dict] = {}
                    for other, other_kept in cell_kept.items():
                        if other == row["method"]:
                            continue
                        jaccard[other] = pairwise_jaccard(cell_kept[row["method"]], other_kept)
                    row["jaccard"] = jaccard
                    sink.write(json.dumps(row) + "\n")
                sink.flush()
                print(
                    f"[probe]   {stem_suffix} ctx{context_index} ({task}) s{budget}: "
                    f"{len(cell_rows)} arms captured",
                    flush=True,
                )
                cell_kept.clear()
    sink.close()
    print(f"[probe] DONE -> {out_path}", flush=True)


# --------------------------------------------------------------------------- #
# CPU self-test (--selftest): validates the capture machinery with no checkpoints
# --------------------------------------------------------------------------- #


def _gqa_llama(n_layers: int = 2):
    """A tiny real GQA model mirroring Llama-3.1-8B's 32 query / 8 KV head geometry
    (the kvbench/tests/test_contourkv_press.py _gqa_llama fixture pattern)."""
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


def selftest() -> None:
    """Random-weight GQA model + the venv's SnapKV press on a random 128-token input.

    snapkv runs fine on random weights; compactor and contourkv_enforced resolve a
    real checkpoint's tokenizer (kvzip repeat pass / leverage sketch on real keys) and
    are deliberately NOT self-tested -- validate_capture covers them at GPU time.
    """
    from kvpress.presses.snapkv_press import SnapKVPress

    from kvbench.runner.binding import ratio_for, BindingRule, window_of_budget

    n_layers, n_ctx, budget = 2, 128, 32
    model = _gqa_llama(n_layers)
    rule = BindingRule(
        rule_id="selftest",
        status="approved",
        ratio_form="exact_kept_plus_half_over_prompt",
        press_parameters={},
        provenance="selftest",
    )
    ratio = ratio_for(rule, budget, n_ctx)
    press = SnapKVPress(compression_ratio=ratio, window_size=window_of_budget(budget, 32))
    print(f"[selftest] snapkv ratio={ratio:.6f} window={press.window_size} budget={budget}")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        input_ids = torch.randint(0, model.config.vocab_size, (1, n_ctx))
    cache = DynamicCache()
    with scorer_press_capture(press) as record:
        with torch.no_grad(), press(model):
            model.model(input_ids=input_ids, past_key_values=cache)
    kept = kept_from_scorer_record(record)
    validate_capture(kept, cache, n_ctx, "selftest/snapkv")
    sizes = cache_layer_sizes(cache)
    print(f"[selftest] cache tokens per layer {[l['tokens'] for l in sizes]}")
    print(f"[selftest] capture shapes {[tuple(k.shape) for k in kept]}")
    assert all(int(k.shape[1]) == budget for k in kept), "the binding must land on budget"
    assert len(kept) == n_layers

    # The patches must be gone after the context manager.
    assert "compress" not in SnapKVPress.__dict__, "compress patch leaked onto the class"
    assert SnapKVPress.__dict__["score"].__name__ == "score", "score patch leaked"

    # SnapKV's observation window is padded with max(score)+1, so every head must keep
    # the last window_size positions -- a property check on the captured index sets.
    window = press.window_size
    for layer_index, rows in enumerate(kept):
        for head in range(rows.shape[0]):
            tail = set(range(n_ctx - window, n_ctx))
            assert tail.issubset(set(rows[head].tolist())), (
                f"layer {layer_index} head {head} dropped part of the observation window"
            )
    print(f"[selftest] observation window (last {window}) kept by every KV head: OK")

    # Anatomy must run and be internally consistent.
    anatomy = selection_anatomy(kept, n_ctx)
    assert abs(sum(anatomy["decile_profile"]) - 1.0) < 1e-6
    assert 0.0 <= anatomy["recency64_mean"] <= 1.0
    same = pairwise_jaccard(kept, kept)
    assert same["jaccard_union"] == 1.0 and same["jaccard_head"] == 1.0
    print(
        f"[selftest] anatomy recency16={anatomy['recency16_mean']} "
        f"recency64={anatomy['recency64_mean']} deciles={anatomy['decile_profile']}"
    )

    # Answer-span char->token mapping on a hand-computed toy.
    offsets = [(0, 3), (3, 7), (7, 10), (10, 14)]
    hits = {i for i, (s, e) in enumerate(offsets) if e > 4 and s < 9}
    assert hits == {1, 2}, hits
    print("[selftest] char-span -> token-index overlap rule: OK")

    # Template robustness of the raw-context locator, on the TWO real template shapes.
    raw = " Memorize and track the chain. VAR X = 91055 ZZQUQ is the answer.\n\n"
    verbatim = "<|im_start|>user\n" + raw  # Qwen: content interpolated as-is
    trimming = "<|begin_of_text|>header\n\n" + raw.strip() + raw[len(raw.rstrip()):]  # Llama: | trim
    located = {}
    for label, rendered in (("verbatim", verbatim), ("trimming", trimming)):
        start, end, trim = locate_context_span(rendered, raw)
        text = rendered[start:end]
        assert text == raw.strip(), label
        assert not rendered[end:].strip(), label
        located[label] = (start, text.find("ZZQUQ"), trim)
        print(f"[selftest] locate_context_span/{label}: start={start} trim_chars={trim}")
    assert located["verbatim"][1] == located["trimming"][1], (
        "the answer offset inside the located span must not depend on the template"
    )
    assert located["verbatim"][2] == located["trimming"][2] == 3, located
    # Strict-generalization check: on a verbatim template the located span reproduces the
    # OLD end-anchored arithmetic exactly for any answer that is not itself whitespace.
    old_delta = len(verbatim) - len(raw)
    assert old_delta + raw.find("ZZQUQ") == located["verbatim"][0] + located["verbatim"][1], (
        "the fix changed the char span a verbatim template would have produced"
    )
    print("[selftest] verbatim-template spans identical to the pre-fix arithmetic: OK")

    for label, rendered in (
        ("altered content", "<|im_start|>user\n" + raw.strip().replace("ZZQUQ", "Z_QUQ")),
        ("trailing content", "<|im_start|>user\n" + raw.strip() + "\nassistant says"),
    ):
        try:
            locate_context_span(rendered, raw)
        except AssertionError:
            print(f"[selftest] sabotage ({label}) correctly rejected by the locator")
        else:  # pragma: no cover
            raise AssertionError(f"locate_context_span accepted {label}")

    # Sabotage: the validation gate must be able to FAIL.
    broken = [k.copy() for k in kept]
    broken[0] = broken[0][:, :-1]
    try:
        validate_capture(broken, cache, n_ctx, "selftest/sabotage")
    except AssertionError:
        print("[selftest] sabotage (short capture) correctly rejected")
    else:  # pragma: no cover
        raise AssertionError("validate_capture accepted a capture the cache contradicts")
    broken = [k.copy() for k in kept]
    broken[0][0, 0] = n_ctx + 5
    try:
        validate_capture(broken, cache, n_ctx, "selftest/sabotage")
    except AssertionError:
        print("[selftest] sabotage (out-of-range index) correctly rejected")
    else:  # pragma: no cover
        raise AssertionError("validate_capture accepted an out-of-range index")

    # Sabotage: the bitwise topk reproduction check must be able to FAIL.
    class _WrongScoreSnapKV(SnapKVPress):
        pass

    wrong = _WrongScoreSnapKV(compression_ratio=ratio, window_size=press.window_size)
    original_score = _WrongScoreSnapKV.score

    def perturbed(self, module, hidden_states, keys, values, attentions, kwargs):
        scores = original_score(self, module, hidden_states, keys, values, attentions, kwargs)
        return scores.flip(-1)  # the press selects on this; our stash sees the same

    _WrongScoreSnapKV.score = perturbed
    caught = False
    try:
        with scorer_press_capture(wrong):
            # Patch the stash AFTER the capture wrapper so the two disagree.
            saboteur = _WrongScoreSnapKV.score

            def desynced(self, module, hidden_states, keys, values, attentions, kwargs):
                return saboteur(self, module, hidden_states, keys, values, attentions, kwargs).flip(-1)

            _WrongScoreSnapKV.score = desynced
            cache2 = DynamicCache()
            with torch.no_grad(), wrong(model):
                model.model(input_ids=input_ids, past_key_values=cache2)
    except AssertionError as error:
        caught = "bitwise" in str(error)
    if not caught:  # pragma: no cover
        raise AssertionError("the topk reproduction check did not fire on desynced scores")
    print("[selftest] sabotage (desynced scores) correctly rejected by the bitwise check")

    print("[selftest] ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
