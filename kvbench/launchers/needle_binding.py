"""Needle rule-binding registry: the gate between rule ids and rule implementations.

The needle launch path resolves its scientific rule implementations through this
registry. The single committed registration (launchers/needle_registration.py,
imported by kvbench.launchers.core) binds the needle-rules-v1 implementations to the
rule-id pair every needle experiment file carries; any foreign or unknown rule
pair resolves to no binding and the launcher refuses it, naming the missing
registration. Tests scope
a binding with `active_needle_binding(...)`, which restores the prior state after.

A binding maps the (prompt_rule_id, scoring_rule_id) pair a config carries to the
implementations of the six NeedleRuleIds plus the derivable decode/timing rules;
assemble_needle_backend then adds the derivable infrastructure (the tokenizer, the
make_pipeline_factory model, the reading-time press attachment) and constructs the real
engine backend under the launcher production run label.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

from kvbench.engine.backend import (
    ModelFactory,
    NeedleBackend,
    NeedleScoreRule,
    TokenDecoder,
    WorkloadFactory,
)
from kvbench.engine.metering import PerfCounterClock, TimingRule, TorchPeakMemoryMeter
from kvbench.launchers.needle_methods import (
    build_method_attachment,
    needle_attn_implementation,
)
from kvbench.runner.environment import OperationalEnvironment
from kvbench.runner.factories import make_pipeline_factory
from kvbench.runner.harness_backend import PRODUCTION_RUN_LABEL


class NeedleBindingError(RuntimeError):
    """Raised when a needle run is unbound or a bound config is internally inconsistent."""


@dataclass(frozen=True)
class NeedleRuleBinding:
    """One registered mapping from needle rule ids to their implementations."""

    registration_id: str
    prompt_rule_id: str
    scoring_rule_id: str
    answer_length_rule_id: str
    # (tokenizer, data_root) -> WorkloadFactory; (tokenizer) -> score rule / decoder;
    # () -> timing rule. The tokenizer and data root are operational, injected here.
    build_workload_factory: Callable[[Any, Path], WorkloadFactory]
    build_score_rule: Callable[[Any], NeedleScoreRule]
    build_decoder: Callable[[Any], TokenDecoder]
    build_timing_rule: Callable[[], TimingRule]

    @property
    def key(self) -> tuple[str, str]:
        return (self.prompt_rule_id, self.scoring_rule_id)


_REGISTRY: dict[tuple[str, str], NeedleRuleBinding] = {}


def register_needle_binding(binding: NeedleRuleBinding) -> None:
    """Activate one binding. The single committed call site is
    launchers/needle_registration.py. A second binding for the
    same rule pair is a registration error."""
    if binding.key in _REGISTRY and _REGISTRY[binding.key] is not binding:
        raise NeedleBindingError(f"a needle binding is already registered for {binding.key}")
    _REGISTRY[binding.key] = binding


def clear_needle_bindings() -> None:
    """Remove every binding. For test isolation only."""
    _REGISTRY.clear()


def registered_binding_keys() -> tuple[tuple[str, str], ...]:
    return tuple(sorted(_REGISTRY))


@contextmanager
def active_needle_binding(binding: NeedleRuleBinding) -> Iterator[NeedleRuleBinding]:
    """Make EXACTLY this binding active for the duration of a block, then restore the
    prior state (test scoping; the production registration is restored afterwards)."""
    previous = dict(_REGISTRY)
    _REGISTRY.clear()
    register_needle_binding(binding)
    try:
        yield binding
    finally:
        _REGISTRY.clear()
        _REGISTRY.update(previous)


def _needle_rule_ids(config: Mapping[str, Any]) -> tuple[str, str]:
    comparison = config["experiment"]["comparison"]
    return (comparison["prompt_rule_id"], comparison["scoring_rule_id"])


def resolve_needle_binding(config: Mapping[str, Any]) -> NeedleRuleBinding | None:
    """Return the binding registered for this config's rule pair, or None.

    None is the refusal signal: an unregistered rule pair (the current committed state
    for every config) and an unknown or garbage pair alike resolve to None, so the
    launcher refuses both with equal force.
    """
    return _REGISTRY.get(_needle_rule_ids(config))


def missing_binding_message(config: Mapping[str, Any]) -> str:
    prompt_rule_id, scoring_rule_id = _needle_rule_ids(config)
    return (
        "needle workload rules are not yet registered: no production binding is "
        f"registered for prompt_rule_id={prompt_rule_id!r} scoring_rule_id="
        f"{scoring_rule_id!r} (needle rule implementations are bound by a registration: "
        "add a register_needle_binding(...) call and its registration record)"
    )


def _validate_bound_conventions(config: Mapping[str, Any], binding: NeedleRuleBinding) -> None:
    """The committed decode conventions the binding stands behind (fixed_8, greedy)."""
    comparison = config["experiment"]["comparison"]
    generation = config["experiment"]["generation"]
    if comparison.get("answer_length_rule_id") != binding.answer_length_rule_id:
        raise NeedleBindingError(
            f"answer-length rule {comparison.get('answer_length_rule_id')!r} is not the "
            f"bound {binding.answer_length_rule_id!r}"
        )
    if generation.get("do_sample") is not False or generation.get("num_beams") != 1:
        raise NeedleBindingError("the bound needle decode is greedy single-beam")
    if int(generation.get("max_new_tokens", 0)) != 8:
        raise NeedleBindingError("fixed_8 requires generation.max_new_tokens == 8")


def load_needle_tokenizer(config: Mapping[str, Any], operational: OperationalEnvironment) -> Any:
    """Load ONLY the tokenizer (no model weights) for workload construction and decode."""
    model_block = config["experiment"]["model"]
    if model_block["trust_remote_code"]:
        raise NeedleBindingError("trust_remote_code must be false for needle tokenization")
    from transformers import AutoTokenizer

    cache_kwargs: dict[str, Any] = {}
    if operational.hf_home is not None:
        cache_kwargs["cache_dir"] = str(operational.hf_home)
    return AutoTokenizer.from_pretrained(
        model_block["tokenizer_repository_id"],
        revision=model_block["tokenizer_revision"],
        trust_remote_code=False,
        **cache_kwargs,
    )


def _make_model_factory(
    operational: OperationalEnvironment, attn_implementation: str
) -> ModelFactory:
    """The engine wants a raw model; make_pipeline_factory builds the pinned pipeline.

    ``attn_implementation`` is chosen method-blindly from the constructed rule
    (needle_attn_implementation): eager for a rule that reads attention weights, sdpa
    otherwise (the RULER and LongBench default)."""
    pipeline_factory = make_pipeline_factory(
        operational, attn_implementation=attn_implementation
    )

    def factory(config: Mapping[str, Any]) -> Any:
        return pipeline_factory(config).model

    return factory


def assemble_needle_backend(
    config: Mapping[str, Any],
    binding: NeedleRuleBinding,
    operational: OperationalEnvironment,
) -> NeedleBackend:
    """Construct the real engine backend from a resolved binding and operational inputs.

    The scientific rules come from the resolved binding; the method attachment (press or
    generation-time rule) comes from the method-blind dispatch in needle_methods, which
    handles every roster family from configs/methods.json.
    """
    _validate_bound_conventions(config, binding)
    tokenizer = load_needle_tokenizer(config, operational)
    prefill_attachment_factory, eviction_rule_factory = build_method_attachment(config)
    # The model's attention implementation is chosen from the CONSTRUCTED rule's own
    # requires_attentions flag (method-blind): a rule that reads attention weights needs
    # eager, every other needle method (and the RULER/LongBench default) keeps sdpa.
    attn_implementation = needle_attn_implementation(config, eviction_rule_factory)
    return NeedleBackend(
        workload_factory=binding.build_workload_factory(tokenizer, operational.data_root),
        model_factory=_make_model_factory(operational, attn_implementation),
        eviction_rule_factory=eviction_rule_factory,
        score_rule=binding.build_score_rule(tokenizer),
        decoder=binding.build_decoder(tokenizer),
        timing_rule=binding.build_timing_rule(),
        clock_factory=PerfCounterClock,
        peak_memory_meter_factory=TorchPeakMemoryMeter,
        required_device_type=operational.device,
        run_label=PRODUCTION_RUN_LABEL,
        prefill_attachment_factory=prefill_attachment_factory,
    )
