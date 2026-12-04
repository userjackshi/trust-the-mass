"""CPU gates for ``runner/perlayer_masks.perlayer_question_masks``.

The scope exists so a cache that is RAGGED ACROSS LAYERS -- the per-layer rectangles the
engine's per-layer realization produces and ContourKVPerLayer brings to the press path --
can be prefilled with a multi-token question, which the single shared causal mask
transformers builds from layer 0 cannot serve.

Gate map
--------
G0  the rejected-design measurement is pinned: torch's ``is_causal`` is TOP-LEFT aligned
    on a non-square problem, so it cannot express "all cache + causal among queries".
G1  the DEFECT: an unpatched ragged multi-token question prefill crashes.
G2  the REPAIR: patched question prefill + 8 greedy tokens == the sequential single-token
    reference, TOKEN-IDENTICAL, over 5 seeds x 2 ragged patterns (layer 0 narrowest and
    layer 0 widest), on Llama and on Qwen3 -- in BOTH call conventions (explicit
    ``cache_position`` at document offsets, which is what engine/generation._prefill
    passes, and the kvpress pipeline's ``position_ids``-only shape).
G2b the eager attention path, which the needle dispatch selects for attention-reading
    eviction rules: there even the single-token DECODE crashes on a ragged cache.
G3  INERTNESS: on a uniform cache the scope does not perturb the forward; a from-scratch
    document prefill is recognised arithmetically and passes straight through.
G4  TEARDOWN: the context leaves no hooks and the unpatched behaviour returns exactly.
G5  SABOTAGE: the identity in G2 is not vacuous -- a wrong (top-left, or shared-all-True)
    mask measurably diverges.
G6  GUARD RAILS: sliding-window layers and padded 2D masks are refused, not silently
    mis-masked.

The tiny GQA fixtures mirror ``tests/test_contourkv_press._gqa_llama`` (Llama-3.1-8B's
32 query / 8 KV head geometry) with Qwen2 and Qwen3 twins, whose model forwards build a
DICT of masks keyed by ``layer_types`` rather than one tensor.
"""

from __future__ import annotations

import contextlib
import functools
import random

import pytest
import torch

from kvbench.runner.perlayer_masks import (
    PerLayerMaskError,
    build_question_mask,
    perlayer_question_masks,
)

CTX, N_Q, N_NEW, N_LAYERS = 48, 12, 8, 4

# layer 0 NARROWEST, and layer 0 WIDEST
RAGGED_PATTERNS = {
    "layer0_narrowest": (6, 12, 18, 24),
    "layer0_widest": (24, 18, 12, 6),
}
UNIFORM = (12,) * N_LAYERS


# --------------------------------------------------------------------------- #
# Fixtures: tiny real GQA models (mirroring tests/test_contourkv_press._gqa_llama)
# --------------------------------------------------------------------------- #


def gqa_llama(n_layers: int = 2, seed: int = 0):
    """A tiny real GQA model mirroring Llama-3.1-8B's 32 query / 8 KV head geometry."""
    from transformers import LlamaConfig, LlamaForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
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


def gqa_qwen2(n_layers: int = 2, seed: int = 0):
    """The Qwen2.5 family twin (Qwen2Model also builds a dict keyed by ``layer_types``)."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        config = Qwen2Config(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=128,
            num_hidden_layers=n_layers,
            num_attention_heads=32,
            num_key_value_heads=8,
            max_position_embeddings=4096,
            eos_token_id=None,
            pad_token_id=0,
            attention_dropout=0.0,
            use_sliding_window=False,
            sliding_window=None,
        )
        config._attn_implementation = "sdpa"
        return Qwen2ForCausalLM(config).eval()


def gqa_qwen3(n_layers: int = 2, seed: int = 0, **overrides):
    """The same geometry on Qwen3, whose model forward builds a dict of masks keyed by
    ``layer_types`` instead of a single tensor."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    settings = {
        "vocab_size": 64,
        "hidden_size": 128,
        "intermediate_size": 128,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 4,
        "max_position_embeddings": 4096,
        "eos_token_id": None,
        "pad_token_id": 0,
        "attention_dropout": 0.0,
        "use_sliding_window": False,
        "sliding_window": None,
    }
    settings.update(overrides)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        config = Qwen3Config(**settings)
        config._attn_implementation = "sdpa"
        return Qwen3ForCausalLM(config).eval()


# --------------------------------------------------------------------------- #
# Cache helpers and the two forward paths
# --------------------------------------------------------------------------- #


def prefill_document(model, n_tokens: int, seed: int = 0):
    """Prefill a random document and return (cache, document_ids)."""
    from transformers import DynamicCache

    generator = torch.Generator().manual_seed(seed)
    document = torch.randint(0, model.config.vocab_size, (1, n_tokens), generator=generator)
    cache = DynamicCache(config=model.config)
    with torch.no_grad():
        model(input_ids=document, past_key_values=cache, use_cache=True)
    return cache, document


def clone_cache(cache, config):
    """Deep copy so the sequential reference and the multi-token path start equal."""
    from transformers import DynamicCache

    fresh = DynamicCache(config=config)
    for layer_idx, layer in enumerate(cache.layers):
        fresh.update(layer.keys.clone(), layer.values.clone(), layer_idx, {})
    return fresh


def gather_layers(cache, widths, seed: int = 0):
    """PHYSICALLY gather each layer's cache down to ``widths[layer]`` kept positions.

    The kept positions are an arbitrary sorted subset (not a prefix), which is what a
    per-layer compression rectangle actually produces.
    """
    generator = random.Random(seed)
    for layer_idx, width in enumerate(widths):
        layer = cache.layers[layer_idx]
        n_positions = layer.keys.shape[2]
        if width > n_positions:
            raise ValueError(f"layer {layer_idx}: width {width} > {n_positions} cached")
        kept = sorted(generator.sample(range(n_positions), width))
        index = torch.tensor(kept, dtype=torch.long, device=layer.keys.device)
        layer.keys = layer.keys.index_select(2, index).contiguous()
        layer.values = layer.values.index_select(2, index).contiguous()
    return cache


def layer_widths(cache):
    return [int(layer.keys.shape[2]) for layer in cache.layers]


# CALL CONVENTIONS. Two shapes occur in the bench; both ride the `cache_position=`
# keyword of the helpers below.
#
#   cache_position=True  -- the caller passes `cache_position` explicitly at the
#     DOCUMENT's original offsets. engine/generation._prefill does exactly this for the
#     query-agnostic question forward. transformers then ranges `kv_arange` over
#     0..kv_length-1 against `q_idx >= ctx`, so `causal_mask_function` is vacuously true
#     and the shared mask comes out ALL-TRUE.
#   cache_position=False -- the caller passes only `position_ids` (the pinned
#     `KVPressTextGenerationPipeline.generate_answer` does this). `LlamaModel.forward`
#     then derives `cache_position = arange(q_len) + past_key_values.get_seq_length()`,
#     i.e. from LAYER 0's compressed length, which makes the shared mask correct FOR
#     LAYER 0 and wrong (crashing) for every other width.
#
# The scope installs the same "all cache visible + causal among the query tokens" mask
# either way, so both conventions converge on the same, correct, answer.


def _step(model, cache, token_id: int, position: int, *, cache_position: bool = True):
    positions = torch.tensor([position], dtype=torch.long)
    extra = {"cache_position": positions} if cache_position else {}
    with torch.no_grad():
        return model(
            input_ids=torch.tensor([[int(token_id)]], dtype=torch.long),
            past_key_values=cache,
            use_cache=True,
            position_ids=positions.unsqueeze(0),
            **extra,
        )


def sequential_reference(
    model, cache, question_ids, start_position: int, n_new: int = 8, *, cache_position: bool = True
):
    """GROUND TRUTH. Feed the question ONE TOKEN AT A TIME (q_len == 1 -> transformers
    builds no explicit mask at all under sdpa), then greedily decode ``n_new`` tokens the
    same way. Returns (generated_ids, question_last_logits)."""
    position = start_position
    output = None
    for token_id in question_ids[0].tolist():
        output = _step(model, cache, token_id, position, cache_position=cache_position)
        position += 1
    question_logits = output.logits[:, -1, :].clone()

    generated = []
    logits = question_logits
    for _ in range(n_new):
        next_id = int(logits.argmax(-1))
        generated.append(next_id)
        output = _step(model, cache, next_id, position, cache_position=cache_position)
        position += 1
        logits = output.logits[:, -1, :]
    return generated, question_logits


def question_prefill(model, cache, question_ids, start_position: int, *, cache_position: bool = True):
    """The engine's real shape: the question is a SEPARATE multi-token forward at the
    document's trailing positions, reusing the compressed cache."""
    n_q = question_ids.shape[1]
    positions = torch.arange(start_position, start_position + n_q, dtype=torch.long)
    extra = {"cache_position": positions} if cache_position else {}
    with torch.no_grad():
        return model(
            input_ids=question_ids,
            past_key_values=cache,
            use_cache=True,
            position_ids=positions.unsqueeze(0),
            **extra,
        )


def multitoken_then_greedy(
    model, cache, question_ids, start_position: int, n_new: int = 8, *, cache_position: bool = True
):
    """The engine path: one multi-token question forward, then single-token greedy decode."""
    output = question_prefill(
        model, cache, question_ids, start_position, cache_position=cache_position
    )
    question_logits = output.logits[:, -1, :].clone()
    position = start_position + question_ids.shape[1]

    generated = []
    logits = question_logits
    for _ in range(n_new):
        next_id = int(logits.argmax(-1))
        generated.append(next_id)
        output = _step(model, cache, next_id, position, cache_position=cache_position)
        position += 1
        logits = output.logits[:, -1, :]
    return generated, question_logits


def alignment_probe(q_len: int = 4, kv_len: int = 7, dim: int = 8, seed: int = 0):
    """Measure which alignment ``F.scaled_dot_product_attention(is_causal=True)`` uses on
    a non-square problem. Returns (diff_vs_top_left, diff_vs_bottom_right)."""
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(1, 1, q_len, dim, dtype=torch.float64, generator=generator)
    k = torch.randn(1, 1, kv_len, dim, dtype=torch.float64, generator=generator)
    v = torch.randn(1, 1, kv_len, dim, dtype=torch.float64, generator=generator)
    past = kv_len - q_len

    top_left = torch.zeros(q_len, kv_len, dtype=torch.bool)
    bottom_right = torch.zeros(q_len, kv_len, dtype=torch.bool)
    for i in range(q_len):
        top_left[i, : i + 1] = True
        bottom_right[i, : past + i + 1] = True

    reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    out_tl = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=top_left.view(1, 1, q_len, kv_len)
    )
    out_br = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=bottom_right.view(1, 1, q_len, kv_len)
    )
    return (reference - out_tl).abs().max().item(), (reference - out_br).abs().max().item()


# --------------------------------------------------------------------------- #
# Memoised fixture models / document caches (keeps the gate fast)
# --------------------------------------------------------------------------- #


@functools.lru_cache(maxsize=None)
def _model(family: str):
    builder = {
        "llama": gqa_llama,
        "llama_eager": gqa_llama,
        "qwen2": gqa_qwen2,
        "qwen3": gqa_qwen3,
    }[family]
    model = builder(n_layers=N_LAYERS)
    if family.endswith("_eager"):
        # the needle dispatch selects eager for eviction rules that read attention
        # weights (launchers/needle_methods.needle_attn_implementation)
        model.config._attn_implementation = "eager"
    return model


@functools.lru_cache(maxsize=None)
def _document_cache(family: str, seed: int):
    model = _model(family)
    cache, _ = prefill_document(model, CTX, seed=seed)
    return cache


def _question(model, seed: int):
    generator = torch.Generator().manual_seed(1000 + seed)
    return torch.randint(0, model.config.vocab_size, (1, N_Q), generator=generator)


def _cache(family: str, widths, seed: int):
    """A fresh cache for one run: prefill CTX tokens, then physically gather ``widths``."""
    model = _model(family)
    base = clone_cache(_document_cache(family, seed), model.config)
    return gather_layers(base, widths, seed=seed)


_FAMILIES = ("llama", "llama_eager", "qwen2", "qwen3")
_SEEDS = (0, 1, 2, 3, 4, 6, 8, 9)


@pytest.fixture(scope="module", autouse=True)
def _warm_document_caches():
    """Build every document prefill up front. ``_document_cache`` is memoised, so a lazy
    first call could otherwise land INSIDE a ``perlayer_question_masks`` scope and pollute
    that scope's stats with the document forward -- making the gates order-dependent."""
    for family in _FAMILIES:
        for seed in _SEEDS:
            _document_cache(family, seed)


# --------------------------------------------------------------------------- #
# G0  the rejected design: what does torch's is_causal actually mean here?
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("q_len,kv_len", [(4, 7), (12, 30), (3, 3)])
def test_torch_is_causal_alignment_is_top_left(q_len: int, kv_len: int) -> None:
    """"Force the sdpa no-mask path with is_causal semantics per layer" is only correct
    if torch aligns ``is_causal`` BOTTOM-RIGHT for q_len < kv_len. It does not: on torch
    2.11.0 ``is_causal=True`` reproduces the TOP-LEFT mask bit-exactly, i.e. query i sees
    only kv 0..i, which would hide almost the entire compressed cache."""
    diff_top_left, diff_bottom_right = alignment_probe(q_len=q_len, kv_len=kv_len)
    assert diff_top_left == 0.0, "is_causal did not match the TOP-LEFT mask"
    if kv_len > q_len:
        # non-square: the two alignments genuinely differ, so the check can fail
        assert diff_bottom_right > 1e-3
    else:  # square: the two alignments coincide, hence transformers' q_len == kv_len skip
        assert diff_bottom_right == 0.0


def test_build_question_mask_hand_computed() -> None:
    """The mask the scope installs: every cached column visible, tril over the query block."""
    mask = build_question_mask(past_len=3, q_len=4)
    assert tuple(mask.shape) == (1, 1, 4, 7)
    expected = torch.tensor(
        [
            [1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(mask[0, 0], expected)
    # eager (float) convention
    floatmask = build_question_mask(past_len=3, q_len=4, boolean=False, dtype=torch.float32)
    assert floatmask.dtype == torch.float32
    assert torch.equal(floatmask[0, 0] == 0.0, expected)
    assert float(floatmask[0, 0, 0, -1]) == torch.finfo(torch.float32).min
    # a zero-width cache degenerates to the plain square causal mask
    assert torch.equal(build_question_mask(0, 3)[0, 0], torch.ones(3, 3, dtype=torch.bool).tril())


# --------------------------------------------------------------------------- #
# G1  the defect
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("pattern", sorted(RAGGED_PATTERNS))
def test_unpatched_ragged_multitoken_forward_crashes(family: str, pattern: str) -> None:
    """One mask, sized from layer 0, cannot serve layers of different kept widths."""
    model = _model(family)
    widths = RAGGED_PATTERNS[pattern]
    cache = _cache(family, widths, seed=0)
    assert layer_widths(cache) == list(widths)
    with pytest.raises(RuntimeError, match="non-singleton dimension 3"):
        question_prefill(model, cache, _question(model, 0), CTX)


def test_unpatched_ragged_single_token_decode_does_not_crash() -> None:
    """The generation-time engine survives ragged caches because ``_ignore_causal_mask_sdpa``
    returns True for query_length == 1 and no explicit mask is built at all. This is why
    the failure only ever shows up on the question prefill -- and why the needle decode
    loop needs nothing extra on the sdpa path."""
    model = _model("llama")
    cache = _cache("llama", RAGGED_PATTERNS["layer0_narrowest"], seed=0)
    tokens, _ = sequential_reference(model, cache, _question(model, 0), CTX, N_NEW)
    assert len(tokens) == N_NEW


# --------------------------------------------------------------------------- #
# G2  the repair: token identity against the sequential single-token reference
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("pattern", sorted(RAGGED_PATTERNS))
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_patched_ragged_matches_sequential_reference(family: str, pattern: str, seed: int) -> None:
    model = _model(family)
    widths = RAGGED_PATTERNS[pattern]
    question = _question(model, seed)

    reference_tokens, reference_logits = sequential_reference(
        model, _cache(family, widths, seed), question, CTX, N_NEW
    )
    with perlayer_question_masks(model) as stats:
        patched_tokens, patched_logits = multitoken_then_greedy(
            model, _cache(family, widths, seed), question, CTX, N_NEW
        )

    assert patched_tokens == reference_tokens
    # float reassociation only: one 12-token matmul vs twelve 1-token matmuls
    assert (patched_logits - reference_logits).abs().max().item() < 1e-4
    # non-vacuous: the scope really did rewrite every layer of the one multi-token forward
    assert stats.forwards == 1
    assert stats.replaced == N_LAYERS
    assert stats.widths == [[width + N_Q for width in widths]]
    assert stats.saw_ragged


@pytest.mark.parametrize("pattern", sorted(RAGGED_PATTERNS))
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_patched_ragged_matches_reference_in_the_kvpress_call_convention(
    pattern: str, seed: int
) -> None:
    """The kvpress-pipeline call shape. ``KVPressTextGenerationPipeline.generate_answer``
    passes ``position_ids`` (document offsets, for RoPE) but NO ``cache_position``, so
    ``LlamaModel.forward`` derives ``cache_position`` from ``past_key_values.get_seq_length()``
    -- LAYER 0's compressed length. The shared mask is then accidentally correct for
    layer 0 and crashes on every other width; the scope rebuilds the rest."""
    model = _model("llama")
    widths = RAGGED_PATTERNS[pattern]
    question = _question(model, seed)

    with pytest.raises(RuntimeError, match="non-singleton dimension 3"):
        question_prefill(
            model, _cache("llama", widths, seed), question, CTX, cache_position=False
        )

    reference_tokens, reference_logits = sequential_reference(
        model, _cache("llama", widths, seed), question, CTX, N_NEW, cache_position=False
    )
    with perlayer_question_masks(model) as stats:
        patched_tokens, patched_logits = multitoken_then_greedy(
            model, _cache("llama", widths, seed), question, CTX, N_NEW, cache_position=False
        )
    assert patched_tokens == reference_tokens
    assert (patched_logits - reference_logits).abs().max().item() < 1e-4
    # layer 0 is the one transformers sized the mask from, so it is already right and
    # the analytic fast path lets it through; the other N-1 layers are rebuilt.
    assert stats.replaced == N_LAYERS - 1
    assert stats.passthrough == 1


def test_both_call_conventions_agree_under_the_scope() -> None:
    """The two conventions disagree WITHOUT the scope (one is all-True, the other is
    layer-0-correct); under the scope they land on the same tokens, because the installed
    mask depends only on each layer's own kv width."""
    model = _model("llama")
    widths = RAGGED_PATTERNS["layer0_narrowest"]
    question = _question(model, 8)
    with perlayer_question_masks(model):
        with_cache_position, _ = multitoken_then_greedy(
            model, _cache("llama", widths, 8), question, CTX, N_NEW, cache_position=True
        )
        without_cache_position, _ = multitoken_then_greedy(
            model, _cache("llama", widths, 8), question, CTX, N_NEW, cache_position=False
        )
    assert with_cache_position == without_cache_position


def test_patched_ragged_decode_steps_are_left_alone() -> None:
    """The 8 greedy steps after the question must not be touched: q_len == 1 already
    takes the no-mask path, per layer, and that is correct."""
    model = _model("llama")
    widths = RAGGED_PATTERNS["layer0_narrowest"]
    with perlayer_question_masks(model) as stats:
        multitoken_then_greedy(model, _cache("llama", widths, 0), _question(model, 0), CTX, N_NEW)
    # 1 question forward + 8 decode forwards entered the model, but only the multi-token
    # one is ever inspected/rewritten
    assert stats.forwards == 1
    assert stats.replaced == N_LAYERS
    assert stats.passthrough == 0


@pytest.mark.parametrize("family", ["llama", "qwen2", "qwen3"])
def test_family_smoke_all_masking_paths(family: str) -> None:
    """Llama passes ONE tensor to every decoder layer; Qwen2/Qwen3 pass
    ``causal_mask_mapping[layer.attention_type]`` from a dict. Both land in the same
    decoder-layer ``attention_mask=`` kwarg, so one hook body covers all three families
    (and Qwen3-14B, being dense full-attention, is the same code path as Qwen3-8B)."""
    model = _model(family)
    widths = RAGGED_PATTERNS["layer0_widest"]
    question = _question(model, 9)
    reference, _ = sequential_reference(model, _cache(family, widths, 9), question, CTX, N_NEW)
    with perlayer_question_masks(model):
        patched, _ = multitoken_then_greedy(model, _cache(family, widths, 9), question, CTX, N_NEW)
    assert patched == reference


# --------------------------------------------------------------------------- #
# G2b  the eager attention path (the needle dispatch selects it for attention rules)
# --------------------------------------------------------------------------- #


def test_eager_single_token_decode_also_crashes_on_a_ragged_cache() -> None:
    """The "single-token decode is safe" escape hatch is SDPA-ONLY. ``eager_mask`` takes
    no ``allow_is_causal_skip``, so a mask is materialised even for q_len == 1 -- sized
    from layer 0 -- and the ragged cache kills the DECODE too, not just the question
    prefill."""
    model = _model("llama_eager")
    cache = _cache("llama_eager", RAGGED_PATTERNS["layer0_narrowest"], seed=0)
    with pytest.raises(RuntimeError, match="non-singleton dimension 3"):
        sequential_reference(model, cache, _question(model, 0), CTX, N_NEW)


@pytest.mark.parametrize("pattern", sorted(RAGGED_PATTERNS))
def test_eager_patched_ragged_matches_patched_sequential_reference(pattern: str) -> None:
    """Under eager BOTH paths need the scope (the reference cannot even run without it),
    so the identity is: patched multi-token == patched sequential single-token."""
    model = _model("llama_eager")
    widths = RAGGED_PATTERNS[pattern]
    question = _question(model, 1)

    with perlayer_question_masks(model) as reference_stats:
        reference_tokens, reference_logits = sequential_reference(
            model, _cache("llama_eager", widths, 1), question, CTX, N_NEW
        )
    with perlayer_question_masks(model) as patched_stats:
        patched_tokens, patched_logits = multitoken_then_greedy(
            model, _cache("llama_eager", widths, 1), question, CTX, N_NEW
        )

    assert patched_tokens == reference_tokens
    assert (patched_logits - reference_logits).abs().max().item() < 1e-4
    # the reference path is entirely single-token: every rewrite lands in decode_replaced
    assert reference_stats.forwards == 0
    assert reference_stats.replaced == 0
    assert reference_stats.decode_replaced > 0
    # the patched path rewrites the one multi-token forward plus each decode step
    assert patched_stats.forwards == 1
    assert patched_stats.replaced == N_LAYERS
    assert patched_stats.decode_replaced > 0


def test_eager_mask_convention_is_float_not_bool() -> None:
    """The rebuilt mask must follow the consumer's convention: eager ADDS the mask to the
    scores, so it needs 0 / dtype.min floats, not booleans."""
    model = _model("llama_eager")
    seen = {}

    def spy(module, args, kwargs):
        seen["mask"] = kwargs["attention_mask"]
        return None

    with perlayer_question_masks(model):
        # registered INSIDE the context so it runs after the scope's own pre-hook
        # (torch fires forward pre-hooks in registration order, threading kwargs through)
        handle = model.get_decoder().layers[-1].register_forward_pre_hook(spy, with_kwargs=True)
        try:
            question_prefill(
                model,
                _cache("llama_eager", RAGGED_PATTERNS["layer0_narrowest"], 0),
                _question(model, 0),
                CTX,
            )
        finally:
            handle.remove()
    mask = seen["mask"]
    assert mask.dtype is not torch.bool and mask.is_floating_point()
    assert float(mask.max()) == 0.0
    assert float(mask.min()) == torch.finfo(mask.dtype).min
    assert mask.shape[-1] == RAGGED_PATTERNS["layer0_narrowest"][-1] + N_Q


# --------------------------------------------------------------------------- #
# G3  inertness on a uniform cache
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_patched_uniform_cache_is_byte_identical_ragged_only(family: str) -> None:
    """``mode='ragged_only'`` rewrites a layer only when the shared mask's WIDTH disagrees
    with it, so on a uniform cache the original mask object is passed through untouched:
    max abs logit diff is exactly 0."""
    model = _model(family)
    question = _question(model, 3)
    unpatched = question_prefill(model, _cache(family, UNIFORM, 3), question, CTX).logits
    with perlayer_question_masks(model, mode="ragged_only") as stats:
        patched = question_prefill(model, _cache(family, UNIFORM, 3), question, CTX).logits
    assert stats.replaced == 0
    assert stats.passthrough == N_LAYERS
    assert (unpatched - patched).abs().max().item() == 0.0
    assert torch.equal(unpatched, patched)


@pytest.mark.parametrize("family", ["llama", "llama_eager", "qwen3"])
def test_document_prefill_under_the_scope_is_a_passthrough(family: str) -> None:
    """The scope is cheap and safe to leave open around a WHOLE reading-time pipeline
    call: a from-scratch document prefill has a contiguous ``cache_position`` starting at
    ``kv_length - q_len``, which the scope recognises arithmetically (no q_len x kv_len
    mask is built or compared) and passes through untouched. The same arithmetic covers
    the KVzip-class reconstruction repeat pass, which re-forwards against the still
    uncompressed cache."""
    model = _model(family)
    generator = torch.Generator().manual_seed(77)
    document = torch.randint(0, model.config.vocab_size, (1, CTX), generator=generator)

    from transformers import DynamicCache

    with torch.no_grad():
        unpatched = model(
            input_ids=document, past_key_values=DynamicCache(config=model.config), use_cache=True
        ).logits
    with perlayer_question_masks(model) as stats:
        with torch.no_grad():
            patched = model(
                input_ids=document,
                past_key_values=DynamicCache(config=model.config),
                use_cache=True,
            ).logits
    assert stats.replaced == 0 and stats.decode_replaced == 0
    assert stats.passthrough == N_LAYERS
    assert torch.equal(unpatched, patched)


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_patched_uniform_contiguous_cache_is_bitwise_passthrough(family: str) -> None:
    """Stronger inertness for the DEFAULT (``strict``) mode: wherever transformers' own
    mask is already correct -- an uncompressed cache whose width lines up with
    ``cache_position`` -- the scope recognises bitwise equality and hands the ORIGINAL
    mask tensor through. Zero replacements, bit-identical logits."""
    model = _model(family)
    question = _question(model, 3)
    contiguous = functools.partial(clone_cache, _document_cache(family, 3), model.config)
    unpatched = question_prefill(model, contiguous(), question, CTX).logits
    with perlayer_question_masks(model) as stats:
        patched = question_prefill(model, contiguous(), question, CTX).logits
    assert stats.replaced == 0
    assert stats.passthrough == N_LAYERS
    assert (unpatched - patched).abs().max().item() == 0.0
    assert torch.equal(unpatched, patched)


# --------------------------------------------------------------------------- #
# G4  teardown
# --------------------------------------------------------------------------- #


def test_context_exits_cleanly_and_unpatched_behaviour_returns() -> None:
    model = _model("llama")
    decoder = model.get_decoder()
    before = [len(decoder._forward_pre_hooks)] + [
        len(layer._forward_pre_hooks) for layer in decoder.layers
    ]
    question = _question(model, 6)

    uniform_before = question_prefill(model, _cache("llama", UNIFORM, 6), question, CTX).logits

    with perlayer_question_masks(model):
        during = [len(decoder._forward_pre_hooks)] + [
            len(layer._forward_pre_hooks) for layer in decoder.layers
        ]
        question_prefill(model, _cache("llama", RAGGED_PATTERNS["layer0_widest"], 6), question, CTX)
    after = [len(decoder._forward_pre_hooks)] + [
        len(layer._forward_pre_hooks) for layer in decoder.layers
    ]

    assert during == [count + 1 for count in before]
    assert after == before
    # a second UNPATCHED call behaves exactly as before: same crash, same logits
    with pytest.raises(RuntimeError, match="non-singleton dimension 3"):
        question_prefill(model, _cache("llama", RAGGED_PATTERNS["layer0_widest"], 6), question, CTX)
    uniform_after = question_prefill(model, _cache("llama", UNIFORM, 6), question, CTX).logits
    assert torch.equal(uniform_before, uniform_after)


def test_context_removes_hooks_even_when_the_body_raises() -> None:
    model = _model("llama")
    decoder = model.get_decoder()
    before = len(decoder._forward_pre_hooks)
    with pytest.raises(ZeroDivisionError):
        with perlayer_question_masks(model):
            1 / 0
    assert len(decoder._forward_pre_hooks) == before


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(PerLayerMaskError, match="unknown mode"):
        with perlayer_question_masks(_model("llama"), mode="whatever"):
            pass


# --------------------------------------------------------------------------- #
# G5  sabotage
# --------------------------------------------------------------------------- #


def test_shared_mask_on_a_compressed_cache_is_all_true() -> None:
    """WHY the scope rewrites EVERY layer and not only the mismatching ones.

    ``DynamicLayer.get_mask_sizes`` reports ``kv_offset = 0``, but ``cache_position``
    still carries the document's original offsets (48..59 here). ``causal_mask_function``
    is ``kv_idx <= q_idx``, so with a compressed cache (kv_idx <= 23 vs q_idx >= 48) it is
    vacuously true and transformers hands out an ALL-TRUE mask: the question block attends
    to itself bidirectionally. That is wrong on a UNIFORM cache too, which is why
    ``mode='ragged_only'`` is not the default."""
    from transformers.masking_utils import create_causal_mask

    model = _model("llama")
    cache = _cache("llama", UNIFORM, 3)
    cache_position = torch.arange(CTX, CTX + N_Q)
    mask = create_causal_mask(
        config=model.config,
        inputs_embeds=torch.zeros(1, N_Q, model.config.hidden_size),
        attention_mask=None,
        cache_position=cache_position,
        past_key_values=cache,
        position_ids=cache_position.unsqueeze(0),
    )
    assert tuple(mask.shape) == (1, 1, N_Q, UNIFORM[0] + N_Q)
    assert bool(mask.all())  # bidirectional inside the question block
    correct = build_question_mask(UNIFORM[0], N_Q)
    assert not torch.equal(mask, correct.expand_as(mask))


def test_strict_mode_repairs_query_block_causality_on_a_uniform_cache() -> None:
    """The consequence of the previous gate, measured end to end: on a uniform COMPRESSED
    cache the unpatched forward is measurably off the sequential reference, and ``strict``
    brings it back to float noise."""
    model = _model("llama")
    question = _question(model, 3)
    _, reference_logits = sequential_reference(
        model, _cache("llama", UNIFORM, 3), question, CTX, N_NEW
    )
    _, unpatched_logits = multitoken_then_greedy(
        model, _cache("llama", UNIFORM, 3), question, CTX, N_NEW
    )
    with perlayer_question_masks(model):
        _, patched_logits = multitoken_then_greedy(
            model, _cache("llama", UNIFORM, 3), question, CTX, N_NEW
        )
    assert (unpatched_logits - reference_logits).abs().max().item() > 1e-3
    assert (patched_logits - reference_logits).abs().max().item() < 1e-4


@pytest.mark.parametrize("pattern", sorted(RAGGED_PATTERNS))
def test_ragged_only_mode_unblocks_but_does_not_match_the_reference(pattern: str) -> None:
    """Sabotage for G2: a scope that only fixes the WIDTH (and leaves layer 0 on the shared
    all-True mask) runs without crashing yet lands measurably away from the sequential
    reference. So "no crash" is not the same as "correct", and G2 is not vacuous."""
    model = _model("llama")
    widths = RAGGED_PATTERNS[pattern]
    question = _question(model, 2)
    _, reference_logits = sequential_reference(
        model, _cache("llama", widths, 2), question, CTX, N_NEW
    )
    with perlayer_question_masks(model, mode="ragged_only") as stats:
        _, logits = multitoken_then_greedy(model, _cache("llama", widths, 2), question, CTX, N_NEW)
    assert stats.replaced == N_LAYERS - 1  # layer 0's width already matched
    assert stats.passthrough == 1
    assert (logits - reference_logits).abs().max().item() > 1e-3


def test_sabotage_top_left_alignment_diverges_from_the_reference() -> None:
    """The rejected design's failure mode, measured on the model: installing per-layer
    TOP-LEFT masks (what ``is_causal=True`` would give) instead of bottom-right ones runs
    fine and is badly wrong -- so bottom-right alignment is load-bearing, not cosmetic."""
    model = _model("llama")
    widths = RAGGED_PATTERNS["layer0_narrowest"]
    question = _question(model, 4)
    _, reference_logits = sequential_reference(
        model, _cache("llama", widths, 4), question, CTX, N_NEW
    )

    @contextlib.contextmanager
    def top_left_masks(model):
        handles = []

        def hook(layer_idx, module, args, kwargs):
            hidden = args[0]
            q_len = hidden.shape[1]
            if q_len == 1:
                return None
            kv_length, _ = kwargs["past_key_values"].get_mask_sizes(
                kwargs["cache_position"], layer_idx
            )
            mask = torch.ones(q_len, int(kv_length), dtype=torch.bool).tril()  # TOP-LEFT
            kwargs = dict(kwargs)
            kwargs["attention_mask"] = mask.view(1, 1, q_len, int(kv_length))
            return args, kwargs

        for idx, layer in enumerate(model.get_decoder().layers):
            handles.append(
                layer.register_forward_pre_hook(
                    lambda m, a, k, _i=idx: hook(_i, m, a, k), with_kwargs=True
                )
            )
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    with top_left_masks(model):
        _, sabotaged_logits = multitoken_then_greedy(
            model, _cache("llama", widths, 4), question, CTX, N_NEW
        )
    assert (sabotaged_logits - reference_logits).abs().max().item() > 1e-3


# --------------------------------------------------------------------------- #
# G6  guard rails
# --------------------------------------------------------------------------- #


def test_sliding_window_layers_are_refused() -> None:
    """"All cache positions visible" is only the right mask for FULL attention layers. A
    sliding layer gets a windowed ``kv_length`` and a nonzero ``kv_offset``, so the scope
    refuses rather than silently over-attending. All four checkpoints of the paper resolve to
    ``layer_types == ['full_attention']``, so this branch never fires on them."""
    model = gqa_qwen3(n_layers=2, use_sliding_window=True, sliding_window=8, max_window_layers=0)
    assert "sliding_attention" in model.config.layer_types
    cache, _ = prefill_document(model, CTX, seed=0)
    question = _question(model, 0)
    with pytest.raises(PerLayerMaskError, match="sliding_attention"):
        with perlayer_question_masks(model):
            question_prefill(model, cache, question, CTX)


def test_padded_2d_attention_mask_is_refused() -> None:
    """A padded batch cannot be reconstructed from the already-collapsed 4D mask."""
    model = _model("llama")
    cache = _cache("llama", UNIFORM, 0)
    question = _question(model, 0)
    padding = torch.ones(1, UNIFORM[0] + N_Q, dtype=torch.long)
    padding[0, 0] = 0
    cache_position = torch.arange(CTX, CTX + N_Q)
    with pytest.raises(PerLayerMaskError, match="padding"):
        with perlayer_question_masks(model):
            with torch.no_grad():
                model(
                    input_ids=question,
                    attention_mask=padding,
                    past_key_values=cache,
                    use_cache=True,
                    cache_position=cache_position,
                    position_ids=cache_position.unsqueeze(0),
                )


def test_unpadded_2d_attention_mask_is_accepted() -> None:
    """An all-ones 2D mask carries no information and must not trip the guard."""
    model = _model("llama")
    question = _question(model, 0)
    cache_position = torch.arange(CTX, CTX + N_Q)
    widths = RAGGED_PATTERNS["layer0_narrowest"]
    with perlayer_question_masks(model) as stats:
        with torch.no_grad():
            model(
                input_ids=question,
                attention_mask=torch.ones(1, widths[0] + N_Q, dtype=torch.long),
                past_key_values=_cache("llama", widths, 0),
                use_cache=True,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
            )
    assert stats.replaced == N_LAYERS
