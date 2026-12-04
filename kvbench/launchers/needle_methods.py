"""Method-blind attachment dispatch for the needle engine backend.

assemble_needle_backend builds the engine attachment for EVERY roster method by
reading configs/methods.json only -- registry_id, implementation, attachment -- and
routing each to its COMMITTED constructor. No method algorithm lives here; the launcher
never learns what a press does, only which committed builder its family maps to:

  reading_time + kvpress       -> runner.factories.make_press_factory (the OFFICIAL
                                  registry press; the kvzap config shim engages on
                                  this path exactly as it does for RULER and LongBench),
                                  then the committed budget-to-press binding applied at
                                  the needle document length.
  reading_time + kvbench_press -> the committed kvbench press (contourkv), bound the
                                  same way (KVzip ratio form; base_s is authoritative).
  generation_time + kvbench_engine -> the committed engine GenerationEvictionRule, by
                                  registry_id (_ENGINE_RULE_BUILDERS).
  none                         -> a dense reference run (no attachment).

A registry_id with no builder refuses here with a clear message rather than running dense.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from kvbench.engine.generation import GenerationEvictionRule
from kvbench.runner.binding import apply_binding, load_binding, ratio_for
from kvbench.runner.factories import make_press_factory
from kvbench.runner.harness import HarnessSource, verify_harness_source

_REPO_ROOT = Path(__file__).resolve().parents[2]
_METHODS_MANIFEST = _REPO_ROOT / "kvbench" / "configs" / "methods.json"

AttachmentFactory = Callable[[Mapping[str, Any]], Any]
EvictionRuleFactory = Callable[[Mapping[str, Any], Any], GenerationEvictionRule]


class NeedleMethodError(RuntimeError):
    """Raised when a config names a method with no committed needle construction path."""


def _roster() -> dict[str, dict]:
    manifest = json.loads(_METHODS_MANIFEST.read_text(encoding="utf-8"))
    roster: dict[str, dict] = {}
    for entry in manifest["methods"].values():
        registry_id = entry["registry_id"]
        if registry_id in roster:
            raise NeedleMethodError(
                f"methods.json declares registry_id {registry_id!r} twice; the dispatch key"
                " must be unique"
            )
        roster[registry_id] = entry
    return roster


# Generation-time engine rules: registry_id -> (kept_tokens, **declared config) ->
# GenerationEvictionRule. The entry's engine_rule_config rides through opaquely, so the
# launcher stays method-blind. The rule classes are imported lazily so the launcher never
# imports the presses zone unless a generation-time method is actually launched.
def _h2o_rule(kept_tokens: int, **_config: Any) -> GenerationEvictionRule:
    from kvbench.presses.h2o import H2OEngineRule

    return H2OEngineRule(kept_tokens=kept_tokens)


def _contourkv_engine_rule(kept_tokens: int, **config: Any) -> GenerationEvictionRule:
    from kvbench.presses.contourkv_engine import ContourKVEngineRule

    return ContourKVEngineRule(kept_tokens=kept_tokens, **config)


_ENGINE_RULE_BUILDERS: dict[str, Callable[..., GenerationEvictionRule]] = {
    "h2o_engine": _h2o_rule,
    "contourkv_engine": _contourkv_engine_rule,
    # The SAME rule class once more, differentiated only by its methods.json
    # engine_rule_config (eviction at the document boundary): the press-condition control for
    # the ContourKVEngine arm, whose event fires at joint prefill end.
    "contourkv_engine_doc_boundary": _contourkv_engine_rule,
    # And once more, differentiated only by its methods.json engine_rule_config (the scoring
    # window restricted to DOCUMENT rows): the decomposition arm for that control, whose event
    # still fires at joint prefill end.
    "contourkv_engine_doc_window": _contourkv_engine_rule,
}


def _default_checkout() -> Path:
    return Path(
        os.environ.get("KVBENCH_KVPRESS_SOURCE", str(_REPO_ROOT.parent / "kvpress-src"))
    )


def _contourkv_press(
    compression_ratio: float, kept_tokens: int, **press_config: Any
) -> Any:
    """Build the committed kvbench contourkv press (importing, never editing, the
    presses zone). Its repeat pass resolves the loaded model's tokenizer, so like kvzip it
    is fixture-excluded and exercised only on real checkpoints (configs/methods.json).
    ``press_config`` is the methods.json entry's opaque constructor block (rectangle_cap
    for ContourKVEnforced); entries without one pass nothing and construct the press with
    its defaults."""
    from kvbench.presses.contourkv import ContourKVPress
    from kvbench.runner.compat import apply_kvzip_tokenizer_memo_shim

    # The press subclasses the roster kvzip press and inherits its per-example tokenizer
    # load; the RULER/LongBench factory installs this memoization and the needle path must too
    # (without it, Qwen2.5 ContourKV needle cells fail in the tokenizer load).
    apply_kvzip_tokenizer_memo_shim()
    return ContourKVPress(
        compression_ratio=compression_ratio,
        kept_tokens_per_kv_head=kept_tokens,
        **press_config,
    )


def _compresskv_port_press(
    compression_ratio: float, kept_tokens: int, **press_config: Any
) -> Any:
    """Build the CompressKV competitor port (importing, never editing, the presses zone).

    A COMPETITOR PORT, not a bench method (configs/methods.json CompressKV): it asserts a
    supported checkpoint repository id and loads THAT checkpoint's shipped calibration
    before it will compress, so like DuoAttention it is fixture-excluded and exercised only
    on the two eligible real checkpoints. It has no free parameters, so ``press_config`` is
    empty in the roster and is threaded only to keep this builder the same shape as the
    ContourKV one.
    """
    from kvbench.presses.compresskv_port import CompressKVPortPress

    return CompressKVPortPress(
        compression_ratio=compression_ratio,
        kept_tokens_per_kv_head=kept_tokens,
        **press_config,
    )


# registry_id -> committed kvbench reading-time press builder for the NEEDLE dispatch: the
# mirror of runner/factories._READING_TIME_KVBENCH_PRESS_BUILDERS on the RULER/LongBench path. It
# is an EXPLICIT map rather than a default, so a newly rostered kvbench press can never be
# silently constructed as some OTHER press; an unlisted id refuses with a clear message.
_KVBENCH_PRESS_BUILDERS: dict[str, Any] = {
    "contourkv": _contourkv_press,
    "contourkv_enforced": _contourkv_press,
    "contourkv_perlayer": _contourkv_press,
    "compresskv_port": _compresskv_port_press,
}


@contextmanager
def _press_with_checkpoint_alias(model: Any, press: Any, checkpoint_alias: str) -> Iterator[Any]:
    """Attach ``press`` while the model presents ``checkpoint_alias`` as its checkpoint id.

    Some pinned presses key per-checkpoint artifacts on the LOADED model's
    config.name_or_path: DuoAttention asserts membership in PATTERNS_DICT and downloads the
    matching attention pattern at attach (kvpress duo_attention_press.py load_attention_pattern,
    read via base_press.__call__ -> post_init_from_model). The model is loaded under its own
    repository id, which is a Hub alias of the id the press asserts
    (meta-llama/Llama-3.1-8B-Instruct <-> meta-llama/Meta-Llama-3.1-8B-Instruct, weights-
    identical at the same revision sha). So the alias is presented for the whole attachment
    context and restored afterwards. Method-blind: this fires for ANY entry that declares
    press_checkpoint_alias, with no per-method logic here.
    """
    config = model.config
    saved = config.name_or_path
    config.name_or_path = checkpoint_alias
    try:
        with press(model) as entered:
            yield entered
    finally:
        config.name_or_path = saved


def _reading_time_attachment(
    config: Mapping[str, Any], entry: Mapping[str, Any], source: HarnessSource
) -> AttachmentFactory:
    binding_rule = load_binding(config["experiment"]["budget"]["translation_rule_id"])
    context_length = int(config["experiment"]["benchmark"]["context_length_tokens"])
    implementation = entry["implementation"]
    registry_id = entry["registry_id"]
    # Generic, method-blind: an entry may declare the checkpoint id its press keys artifacts
    # on when that differs from the loaded model's repository id (DuoAttention). Absent
    # -- every other roster method -- the attachment is byte-unchanged.
    checkpoint_alias = entry.get("press_checkpoint_alias")
    official_factory = make_press_factory(source) if implementation == "kvpress" else None

    def attachment_factory(effective_config: Mapping[str, Any]) -> Any:
        budget = effective_config["experiment"]["budget"]
        kept = int(budget["kept_tokens_per_kv_head"]) if budget["mode"] == "absolute" else None
        if official_factory is not None:
            press = official_factory(effective_config)
            if kept is not None:
                apply_binding(binding_rule, press, registry_id, kept, context_length)
        elif implementation == "kvbench_press":
            if kept is None:
                raise NeedleMethodError("a kvbench needle press requires an absolute budget")
            builder = _KVBENCH_PRESS_BUILDERS.get(registry_id)
            if builder is None:
                raise NeedleMethodError(
                    f"kvbench reading-time press {registry_id!r} has no committed needle "
                    "builder; add it to _KVBENCH_PRESS_BUILDERS rather than letting the "
                    "dispatch construct some other press for it"
                )
            press = builder(
                ratio_for(binding_rule, kept, context_length),
                kept,
                **dict(entry.get("press_config", {})),
            )
        else:
            raise NeedleMethodError(
                f"reading-time method {registry_id!r} has unsupported implementation "
                f"{implementation!r}"
            )
        if checkpoint_alias is None:
            attachment = lambda model: press(model)  # noqa: E731
        else:
            attachment = lambda model: _press_with_checkpoint_alias(  # noqa: E731
                model, press, checkpoint_alias
            )
        # Generic, method-blind capability handoff: a press that realizes a cache
        # ragged ACROSS layers declares requires_perlayer_masks, and the attachment carries
        # that declaration to the engine, which opens the runner/perlayer_masks scope for
        # the case (engine/generation._perlayer_mask_scope). The engine's query-agnostic
        # question prefill is a SEPARATE forward AFTER this attachment context closes, so
        # the declaration -- not the context -- is what can reach it. A press without the
        # attribute marks False and the attachment is byte-unchanged.
        attachment.requires_perlayer_masks = bool(
            getattr(press, "requires_perlayer_masks", False)
        )
        return attachment

    return attachment_factory


def build_method_attachment(
    config: Mapping[str, Any],
    *,
    harness_source: HarnessSource | None = None,
) -> tuple[AttachmentFactory | None, EvictionRuleFactory | None]:
    """Return (prefill_attachment_factory, eviction_rule_factory) for this config's method.

    Exactly one is non-None for a compressing method; a dense method returns (None, None).
    Reading-time methods need the verified pinned checkout (harness_source); it is verified
    here unless the caller supplies one (the CPU fixture passes its own).
    """
    method = config["experiment"]["method"]
    registry_id = method["registry_id"]
    roster = _roster()
    if registry_id not in roster:
        # A dense reference run carries no roster method and no attachment; anything else
        # naming an off-roster method is a refusal, never a silent dense fallback.
        if method.get("attachment") == "none":
            return None, None
        raise NeedleMethodError(
            f"method registry_id {registry_id!r} is absent from configs/methods.json"
        )
    entry = roster[registry_id]
    attachment = entry["attachment"]
    implementation = entry["implementation"]

    if attachment == "none":
        return None, None

    if attachment == "generation_time":
        if implementation != "kvbench_engine" or registry_id not in _ENGINE_RULE_BUILDERS:
            raise NeedleMethodError(
                f"generation-time method {registry_id!r} has no committed engine-rule mapping"
            )
        builder = _ENGINE_RULE_BUILDERS[registry_id]
        rule_config = dict(entry.get("engine_rule_config", {}))
        # Generic, method-blind per-case handoff: the engine's EvictionContext carries no
        # document length, so an entry whose rule needs one NAMES ITS OWN constructor field
        # here and the dispatch fills that field from the case. No method name appears in this
        # branch, an entry without the declaration builds exactly as before, and the
        # case-free construction (needle_attn_implementation, which sizes the model's
        # attention implementation before any case exists) passes nothing, so the field keeps
        # its own default and a rule that requires it refuses at selection rather than
        # silently running on a substitute.
        document_length_key = entry.get("engine_rule_document_length_key")

        def eviction_rule_factory(effective_config: Mapping[str, Any], case: Any) -> Any:
            config = dict(rule_config)
            if document_length_key is not None and case is not None:
                config[str(document_length_key)] = len(case.document_token_ids)
            return builder(
                int(effective_config["translated_budget"]["kept_tokens_per_kv_head"]),
                **config,
            )

        return None, eviction_rule_factory

    if attachment == "reading_time":
        source = harness_source or verify_harness_source(_default_checkout())
        return _reading_time_attachment(config, entry, source), None

    raise NeedleMethodError(f"method {registry_id!r} has unknown attachment {attachment!r}")


def needle_attn_implementation(
    config: Mapping[str, Any], eviction_rule_factory: EvictionRuleFactory | None
) -> str:
    """Choose the model attention implementation this config's method needs, method-blindly.

    Keyed off the CONSTRUCTED generation-time rule's own requires_attentions attribute, never
    the method name. Every roster generation-time rule streams its statistic from the post-rotary
    q/k seams (requires_attentions=False: h2o_engine recomputes its accumulated attention
    statistic streaming, and contourkv_engine reads the q/k seams directly), so all of them
    run on "sdpa" -- their
    (possibly ragged) per-(layer, KV-head) cache decodes only under sdpa's global causal mask,
    and the requires_queries capture is taken at the rotary embedding so it works under sdpa. The
    "eager" branch is kept method-blind for ANY rule that still declares requires_attentions=True:
    sdpa returns no attention probabilities, so the engine would fail such a rule
    (engine/generation.py _group_attentions raises "requested attentions but the model returned
    none"). Reading-time presses and the dense reference carry no rule and take the RULER/LongBench
    "sdpa" default.
    """
    if eviction_rule_factory is None:
        return "sdpa"
    # requires_attentions is a class-level flag of the stateless rule dataclass, independent of
    # the case, so a case-free construction reads it faithfully; this is the same construction
    # the backend performs per case, done once at assembly to size the model.
    rule = eviction_rule_factory(config, None)
    requires_attentions = getattr(rule, "requires_attentions", None)
    if not isinstance(requires_attentions, bool):
        raise NeedleMethodError(
            "constructed generation-time rule does not declare a boolean requires_attentions"
        )
    return "eager" if requires_attentions else "sdpa"
