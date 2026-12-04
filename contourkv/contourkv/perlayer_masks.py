"""In-process per-layer attention masks for a RAGGED-across-layers KV cache.

Like the bench's other library-compatibility shims this repairs a library-integration
constraint at the pinned versions from BENCH code only: it registers torch forward
pre-hooks on a loaded model inside a scope and removes them on exit. Nothing in the
installed ``transformers`` wheel, the lock, or the venv is modified, and outside the
scope the model is byte-for-byte the model it was.

THE CONSTRAINT
--------------
``transformers`` 5.2.0 builds ONE causal mask per model forward. ``LlamaModel.forward``
(modeling_llama.py:409) calls ``create_causal_mask(...)``, which resolves the mask
geometry through ``_preprocess_mask_arguments(..., layer_idx=0)`` ->
``past_key_values.get_mask_sizes(cache_position, 0)`` (masking_utils.py:883-890, 805).
Only LAYER 0 is consulted. The single ``(batch, 1, q_len, kv_len_layer0)`` mask is then
handed to every decoder layer (modeling_llama.py:421-431). Qwen2/Qwen3 do the same with
a dict keyed by ``layer_types`` (``full_attention`` / ``sliding_attention``), so a
per-LAYER width is still not representable.

Consequently a cache whose layers hold DIFFERENT kept widths -- the per-layer rectangles
the engine's per-layer realization produces and ContourKVPerLayer brings to the press
path -- makes SDPA fail on dim 3 as soon as the question is prefilled as a separate
multi-token forward::

    RuntimeError: The size of tensor a (18) must match the size of tensor b (30)
                  at non-singleton dimension 3

Single-token decoding under SDPA never trips this because ``_ignore_causal_mask_sdpa``
(masking_utils.py:263-272) returns True when ``query_length == 1``, so no explicit mask
is built at all and every layer attends over its own ``key.shape[-2]``. That escape
hatch is SDPA-ONLY: ``eager_mask`` (masking_utils.py:534) takes no
``allow_is_causal_skip`` argument and always materialises a float mask, so under
``attn_implementation="eager"`` -- which the needle path selects for eviction rules that
read attention weights (``launchers/needle_methods.needle_attn_implementation``) -- even
a single-token decode dies on a ragged cache::

    RuntimeError: The size of tensor a (13) must match the size of tensor b (7)
                  at non-singleton dimension 3    # q_len == 1

There is also a SILENT variant. If layer 0's kept width happens to be 0 (generally
``kv_length == q_len``), ``_ignore_causal_mask_sdpa`` returns None for the whole forward
and ``sdpa_attention_forward`` falls back to ``is_causal=True``, which torch aligns
TOP-LEFT (see below). Wider layers then attend to the wrong rectangle with no error at
all. The scope closes that case too.

THE SEMANTICS THAT MAKE A REPAIR POSSIBLE
-----------------------------------------
Every cached position is strictly in the past of every question token, so the correct
mask for layer L is

    [ all True over that layer's kv_length - q_len cache columns | tril over q_len ]

i.e. bottom-right aligned causal, computed PER LAYER.

WHY THIS SEAM (decoder-layer forward pre-hook)
----------------------------------------------
* It is downstream of ``create_causal_mask`` and upstream of the attention call, so the
  repair is independent of the attention implementation (sdpa AND eager).
* ``LlamaDecoderLayer`` / ``Qwen2DecoderLayer`` / ``Qwen3DecoderLayer`` are all invoked
  with ``attention_mask=``, ``past_key_values=`` and ``cache_position=`` as KEYWORD
  arguments from their model forward, so one hook body serves all four architectures
  of the paper.
* The layer index is known at the hook, so the per-layer width comes from
  ``past_key_values.get_mask_sizes(cache_position, layer_idx)`` -- the very API
  ``create_causal_mask`` calls with a hardcoded 0. This reuses transformers' own sizing
  contract instead of guessing.
* Nothing global is mutated: no entry of ``ALL_ATTENTION_FUNCTIONS``, no module
  attribute of ``transformers``. Teardown is ``handle.remove()``, exact by construction.
* ``GradientCheckpointingLayer.__call__`` falls through to ``nn.Module.__call__``
  outside training (modeling_layers.py), so the hooks fire normally.

WHY NOT ``is_causal`` (the rejected candidate design)
-----------------------------------------------------
Rejected on measurement, not on taste. With torch 2.11.0,
``F.scaled_dot_product_attention(..., is_causal=True)`` on a non-square problem
(q_len=4, kv_len=7) is TOP-LEFT aligned: it reproduces "query i attends kv 0..i"
bit-exactly (max|diff| = 0.0 vs a top-left mask, 1.68 vs a bottom-right mask).
Bottom-right is what a compressed-cache question prefill needs, so forcing
``is_causal`` would silently hide almost the whole cache. The measurement is pinned as a
gate (tests/test_perlayer_masks.py, gate G0).

SCOPE / ASSUMPTIONS (enforced, never assumed silently)
------------------------------------------------------
* full-attention layers only. A layer whose ``attention_type`` is ``sliding_attention``
  needs a windowed mask with a nonzero ``kv_offset``, which "all cache visible" does not
  model -> ``PerLayerMaskError``. All four checkpoints of the paper resolve to
  ``layer_types == ['full_attention']`` (Llama-3.1-8B-Instruct has no ``sliding_window``;
  Qwen2.5-7B-Instruct and Qwen3-8B/14B carry ``use_sliding_window: false``, which
  Qwen2Config/Qwen3Config normalise to ``sliding_window=None``).
* no padded batch. A 2D ``attention_mask`` containing zeros cannot be recovered from the
  already-collapsed 4D mask, so it is rejected up front.
* ``kv_offset == 0``, i.e. the cache exposes its whole width to the query block.

The same module as ``kvbench/runner/perlayer_masks.py`` in this repository. Its 66 CPU gates
ship beside it as ``tests/test_perlayer_masks.py``.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch


class PerLayerMaskError(RuntimeError):
    """The scope cannot express a correct mask for this configuration."""


# --------------------------------------------------------------------------- #
# The mask itself
# --------------------------------------------------------------------------- #


def build_question_mask(
    past_len: int,
    q_len: int,
    *,
    batch_size: int = 1,
    boolean: bool = True,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """The correct question-prefill mask for ONE layer: every cached position visible,
    causal among the query tokens (bottom-right alignment).

    Shape ``(batch_size, 1, q_len, past_len + q_len)``, matching what ``sdpa_mask`` /
    ``eager_mask`` return. ``boolean=True`` gives the sdpa convention (True = attend);
    ``boolean=False`` gives the eager convention (0 = attend, ``dtype.min`` = masked).
    """
    kv_len = past_len + q_len
    keep = torch.ones(q_len, kv_len, dtype=torch.bool, device=device)
    keep[:, past_len:] = torch.ones(q_len, q_len, dtype=torch.bool, device=device).tril()
    keep = keep.view(1, 1, q_len, kv_len)
    if boolean:
        return keep.expand(batch_size, -1, q_len, kv_len)
    floatmask = torch.zeros(1, 1, q_len, kv_len, dtype=dtype, device=device)
    floatmask.masked_fill_(~keep, torch.finfo(dtype).min)
    return floatmask.expand(batch_size, -1, q_len, kv_len)


# --------------------------------------------------------------------------- #
# Bookkeeping handed to the caller
# --------------------------------------------------------------------------- #


@dataclass
class PerLayerMaskStats:
    """Diagnostics for one ``perlayer_question_masks`` scope, so a gate can prove the
    repair actually fired (a green identity assertion must not be vacuous)."""

    mode: str
    forwards: int = 0            # MULTI-TOKEN forwards the scope inspected
    replaced: int = 0            # (layer, multi-token forward) pairs rewritten
    decode_replaced: int = 0     # (layer, single-token step) pairs rewritten (eager only)
    passthrough: int = 0         # (layer, forward) pairs left byte-identical
    widths: list[list[int]] = field(default_factory=list)  # per-forward kv widths

    @property
    def saw_ragged(self) -> bool:
        return any(len(set(row)) > 1 for row in self.widths)


# --------------------------------------------------------------------------- #
# Model plumbing
# --------------------------------------------------------------------------- #


def _decoder_and_layers(model):
    decoder = model.get_decoder() if hasattr(model, "get_decoder") else model
    layers = getattr(decoder, "layers", None)
    if layers is None:
        raise PerLayerMaskError(
            f"{type(model).__name__}: could not locate `.layers` on the decoder "
            f"({type(decoder).__name__}); the scope only supports decoder stacks that "
            "expose a `layers` ModuleList (Llama/Qwen2/Qwen3 do)."
        )
    return decoder, layers


def _is_aligned(cache_position: torch.Tensor, kv_length: int, q_len: int) -> bool:
    """True when ``cache_position`` is the contiguous run ``kv_length - q_len ...
    kv_length - 1``, i.e. the query block sits immediately after a cache that was never
    compressed. In that case transformers' own mask already IS the bottom-right causal
    mask and there is nothing to do."""
    if int(cache_position[0]) != kv_length - q_len:
        return False
    expected = torch.arange(
        kv_length - q_len, kv_length, device=cache_position.device, dtype=cache_position.dtype
    )
    return bool(torch.equal(cache_position, expected))


def _mask_from_call(args, kwargs):
    """Return ``(mask, slot)`` where slot is 'kwargs', an int arg position, or None."""
    if "attention_mask" in kwargs:
        return kwargs["attention_mask"], "kwargs"
    if len(args) > 1:  # (hidden_states, attention_mask, ...) positional form
        return args[1], 1
    return None, None


class _Shim:
    def __init__(self, model, mode: str, allow_padding: bool):
        self.model = model
        self.mode = mode
        self.allow_padding = allow_padding
        self.stats = PerLayerMaskStats(mode=mode)
        self._handles = []
        self._forward_widths: list[int] | None = None
        self._forward_pending = False

    # -- decoder-level guard: the 2D mask is only visible here ---------------- #
    def _decoder_pre_hook(self, module, args, kwargs):
        mask = kwargs.get("attention_mask")
        if mask is None and args:
            mask = (
                args[0]
                if isinstance(args[0], torch.Tensor) and args[0].dtype == torch.long
                else None
            )
        if (
            not self.allow_padding
            and isinstance(mask, torch.Tensor)
            and mask.ndim == 2
            and not bool(mask.all())
        ):
            raise PerLayerMaskError(
                "a 2D attention_mask with padding was supplied. The padding pattern is "
                "not recoverable from the collapsed 4D mask, so a per-layer rebuild "
                "would silently drop it. Use batch_size=1 / unpadded inputs, or pass "
                "allow_padding=True if you have verified the cache carries no padding."
            )
        # a fresh forward begins; the width row is opened by the first layer that
        # actually reports a multi-token block (single-token decodes are not counted)
        self._forward_widths = None
        self._forward_pending = True
        return None

    # -- per-layer rewrite ---------------------------------------------------- #
    def _layer_pre_hook(self, layer_idx, module, args, kwargs):
        hidden = args[0] if args else kwargs.get("hidden_states")
        if hidden is None:
            return None
        q_len = int(hidden.shape[1])
        mask, slot = _mask_from_call(args, kwargs)

        if mask is None and q_len == 1:
            # SDPA decode: transformers skipped mask construction entirely and
            # `sdpa_attention_forward` sets is_causal=False, so every layer attends over
            # its own kv. Already correct per layer; the fastest thing is to do nothing.
            return None

        cache = kwargs.get("past_key_values")
        cache_position = kwargs.get("cache_position")
        if cache is None or cache_position is None:
            return None

        if mask is not None and not isinstance(mask, torch.Tensor):
            raise PerLayerMaskError(
                f"layer {layer_idx}: attention_mask is a {type(mask).__name__} "
                "(flex_attention BlockMask?); the scope only rebuilds dense sdpa/eager "
                "masks."
            )

        attention_type = getattr(module, "attention_type", "full_attention")
        if attention_type != "full_attention":
            raise PerLayerMaskError(
                f"layer {layer_idx}: attention_type={attention_type!r}. Sliding-window "
                "layers need a windowed mask with a nonzero kv_offset, which "
                "'all cache visible' does not model."
            )

        kv_length, kv_offset = cache.get_mask_sizes(cache_position, layer_idx)
        kv_length, kv_offset = int(kv_length), int(kv_offset)
        if kv_offset != 0:
            raise PerLayerMaskError(
                f"layer {layer_idx}: kv_offset={kv_offset} != 0; the cache does not "
                "expose its full width to the query block."
            )

        if mask is None and kv_length == q_len:
            # No cache for this layer: transformers relies on `is_causal=True` over a
            # SQUARE problem, where top-left and bottom-right coincide. Correct as is.
            self.stats.passthrough += 1
            return None

        if (
            not self.allow_padding
            and mask is not None
            and mask.shape[-1] == kv_length
            and mask.shape[-2] == q_len
            and _is_aligned(cache_position, kv_length, q_len)
        ):
            # ANALYTIC passthrough. transformers' `causal_mask_function` is
            # `kv_idx <= q_idx` over `kv_arange = 0..kv_length-1` and
            # `q_idx = cache_position`, so its mask equals ours exactly when
            # `cache_position` is the contiguous run starting at `kv_length - q_len`.
            # That is the ordinary uncompressed forward (including the document prefill
            # itself and the KVzip-class reconstruction repeat pass, which re-forwards
            # against the still-uncompressed cache), and recognising it arithmetically
            # avoids materialising and comparing a q_len x kv_len mask per layer on the
            # hot path.
            self.stats.passthrough += 1
            return None

        if q_len > 1:
            if self._forward_pending:
                self._forward_widths = []
                self.stats.widths.append(self._forward_widths)
                self.stats.forwards += 1
                self._forward_pending = False
            if self._forward_widths is not None:
                self._forward_widths.append(kv_length)

        if self.mode == "ragged_only" and mask is not None and mask.shape[-1] == kv_length:
            # Byte-identical wherever the shared mask already has the right WIDTH.
            self.stats.passthrough += 1
            return None

        boolean = (
            mask.dtype == torch.bool
            if mask is not None
            else getattr(self.model.config, "_attn_implementation", "sdpa") != "eager"
        )
        dtype = mask.dtype if (mask is not None and mask.dtype != torch.bool) else hidden.dtype
        correct = build_question_mask(
            kv_length - q_len,
            q_len,
            batch_size=int(hidden.shape[0]),
            boolean=boolean,
            dtype=dtype,
            device=hidden.device,
        )

        if mask is not None and mask.shape == correct.shape and torch.equal(mask, correct):
            # transformers already produced exactly this mask -> hand the ORIGINAL
            # object straight through, so the forward is bit-for-bit unchanged.
            self.stats.passthrough += 1
            return None

        if q_len > 1:
            self.stats.replaced += 1
        else:
            self.stats.decode_replaced += 1
        if slot == "kwargs" or slot is None:
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = correct
        else:
            args = list(args)
            args[slot] = correct
            args = tuple(args)
        return args, kwargs

    # -- install / remove ----------------------------------------------------- #
    def install(self):
        decoder, layers = _decoder_and_layers(self.model)
        self._handles.append(
            decoder.register_forward_pre_hook(self._decoder_pre_hook, with_kwargs=True)
        )
        for idx, layer in enumerate(layers):
            layer_idx = getattr(getattr(layer, "self_attn", None), "layer_idx", idx)
            self._handles.append(
                layer.register_forward_pre_hook(
                    lambda module, args, kwargs, _i=layer_idx: self._layer_pre_hook(
                        _i, module, args, kwargs
                    ),
                    with_kwargs=True,
                )
            )

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def perlayer_question_masks(model, *, mode: str = "strict", allow_padding: bool = False):
    """Scope in which every decoder layer receives the mask that is correct FOR IT.

    ``mode='strict'`` (default)
        Every multi-token forward gets the per-layer "all cache visible + causal among
        the query tokens" mask. This both (i) unblocks ragged caches and (ii) restores
        causality inside the query block, which transformers loses on ANY compressed
        cache: ``DynamicLayer.get_mask_sizes`` reports ``kv_offset = 0`` while
        ``cache_position`` still carries the document's original offsets, so
        ``causal_mask_function`` (``kv_idx <= q_idx``) is vacuously true everywhere and
        the shared mask comes out all-True. Where transformers' mask is already correct
        (an uncompressed, contiguous cache) the scope detects bitwise equality and
        forwards the original tensor object untouched.

    ``mode='ragged_only'``
        Rewrite only layers whose kv width disagrees with the shared mask. Provably
        byte-identical on any uniform cache (the mask object is passed through), but it
        does NOT repair the query-block causality described above.

    Single-token decode steps are safe in both modes. Under SDPA transformers hands the
    layers no mask at all for ``q_len == 1``, which is already right per layer, and the
    hook returns immediately. Under ``attn_implementation="eager"`` a mask IS built even
    for ``q_len == 1`` (there is no ``allow_is_causal_skip`` in ``eager_mask``) and it is
    sized from layer 0, so decoding on a ragged cache crashes without this scope; those
    rewrites are counted separately in ``stats.decode_replaced``.

    Yields a ``PerLayerMaskStats`` for non-vacuousness assertions. Fully inert outside
    the scope: the only state is torch forward pre-hooks, removed on exit even if the
    body raises.
    """
    if mode not in ("strict", "ragged_only"):
        raise PerLayerMaskError(f"unknown mode {mode!r}; expected 'strict' or 'ragged_only'")
    shim = _Shim(model, mode, allow_padding)
    shim.install()
    try:
        yield shim.stats
    finally:
        shim.remove()
