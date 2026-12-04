"""The needle launcher's rule binding and the needle workload construction.

Two things are checked here. First, the BINDING: importing the launcher registers exactly the
needle-rules-v1 implementations for the rule ids every needle experiment file carries; a
cleared registry refuses every production needle run and names the missing registration, and
an unknown rule pair refuses even while the binding is registered. Second, the WORKLOAD: under
that binding, a full needle cell builds correctly on the real staged corpus (no model),
deterministically to the byte.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kvbench.engine.backend import NeedleBackend
from kvbench.launchers import core, needle_registration
from kvbench.launchers.core import LauncherError
from kvbench.launchers.needle_binding import (
    active_needle_binding,
    assemble_needle_backend,
    clear_needle_bindings,
    resolve_needle_binding,
)
from kvbench.launchers.needle_rules_v1 import (
    DECODER_ID,
    SCORING_RULE_ID,
    TIMING_RULE_ID,
    build_needle_cases,
    v1_binding,
)
from kvbench.runner.environment import OperationalEnvironment
from kvbench.runner.harness_backend import PRODUCTION_RUN_LABEL

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DATA_ROOT = Path(os.environ.get("KVBENCH_DATA_ROOT", Path(__file__).resolve().parents[2] / "data"))
# KVBENCH_HF_HOME is the cache_dir the launcher hands from_pretrained; without it the launcher
# uses the default Hugging Face cache, whose models sit under hub/.
_HF_HOME = Path(os.environ["KVBENCH_HF_HOME"]) if os.environ.get("KVBENCH_HF_HOME") else None
_MODEL_CACHE = (
    _HF_HOME if _HF_HOME is not None else Path.home() / ".cache" / "huggingface" / "hub"
)
_NEEDLE_EXPERIMENT = (
    _REPO_ROOT
    / "kvbench/configs/needle/llama-3.1-8b-instruct/contourkv__s64__len4096.json"
)


def _staged() -> bool:
    return (
        (_DATA_ROOT / "needle_corpus" / "VERIFICATION.json").is_file()
        and (_DATA_ROOT / "ruler" / "VERIFICATION.json").is_file()
        and (_MODEL_CACHE / "models--meta-llama--Llama-3.1-8B-Instruct").is_dir()
    )


_needs_corpus = pytest.mark.skipif(
    not _staged(),
    reason="needs staged needle_corpus + ruler and the cached Llama-3.1-8B tokenizer",
)


def _operational() -> OperationalEnvironment:
    return OperationalEnvironment(data_root=_DATA_ROOT, device="cpu", hf_home=_HF_HOME)


def _needle_config() -> dict:
    return {"experiment": json.loads(_NEEDLE_EXPERIMENT.read_text(encoding="utf-8"))}


@pytest.fixture(autouse=True)
def _isolated_registry():
    """No binding leaks between tests; each test starts from the launcher's own state
    (exactly the production needle-rules-v1 registration, nothing else)."""
    clear_needle_bindings()
    needle_registration.register_production_rules()
    yield
    clear_needle_bindings()
    needle_registration.register_production_rules()


@pytest.fixture(scope="module")
def tokenizer():
    from kvbench.launchers.needle_binding import load_needle_tokenizer

    return load_needle_tokenizer(_needle_config(), _operational())


# --------------------------------------------------------------------------- #
# The binding: the registered rule pair is bound at launcher import; everything
# else still refuses, and the launcher still refuses when nothing is bound.
# --------------------------------------------------------------------------- #


def test_registration_binds_the_rule_pair_at_launcher_import():
    # Importing kvbench.launchers.core runs needle_registration (the single activation),
    # so the tree resolves the registered rule pair.
    config = _needle_config()
    binding = resolve_needle_binding(config)
    assert binding is not None
    assert binding.registration_id == "needle-rules-v1"


def test_gate_still_refuses_when_the_registry_is_cleared():
    # An unbound registry refuses the rule pair.
    from kvbench.launchers import needle_binding as nb

    config = _needle_config()
    previous = dict(nb._REGISTRY)
    try:
        clear_needle_bindings()
        assert resolve_needle_binding(config) is None
        with pytest.raises(LauncherError, match="not yet registered"):
            core._build_backend(config)
    finally:
        nb._REGISTRY.clear()
        nb._REGISTRY.update(previous)


def test_v1_binding_module_registers_nothing_on_its_own():
    # Constructing the binding object must NOT activate it: with the registry
    # cleared, v1_binding() leaves the rule pair unbound (activation lives only
    # in needle_registration).
    from kvbench.launchers import needle_binding as nb

    config = _needle_config()
    previous = dict(nb._REGISTRY)
    try:
        clear_needle_bindings()
        v1_binding()
        assert resolve_needle_binding(config) is None
    finally:
        nb._REGISTRY.clear()
        nb._REGISTRY.update(previous)


def test_unknown_rule_pair_refuses_even_with_the_registration_active():
    config = _needle_config()
    config["experiment"]["comparison"]["scoring_rule_id"] = "garbage_scoring_rule"
    # The registered binding serves only its own rule pair; a foreign pair is unbound.
    assert resolve_needle_binding(config) is None
    with pytest.raises(LauncherError, match="not yet registered"):
        core._build_backend(config)


# --------------------------------------------------------------------------- #
# The needle workload: a full cell on the real staged corpus (no model)
# --------------------------------------------------------------------------- #


@_needs_corpus
def test_v1_binding_builds_a_full_needle_cell(tokenizer):
    config = _needle_config()
    benchmark = config["experiment"]["benchmark"]
    with active_needle_binding(v1_binding()):
        binding = resolve_needle_binding(config)
        assert binding is not None
        workload = binding.build_workload_factory(tokenizer, _DATA_ROOT)
        cases = tuple(workload(config))

    expected = len(benchmark["depths"]) * benchmark["samples_per_cell"]
    assert len(cases) == expected == 90

    context_length = benchmark["context_length_tokens"]
    assert {len(case.document_token_ids) for case in cases} == {context_length}

    assert sorted({case.requested_depth for case in cases}) == sorted(benchmark["depths"])
    for case in cases:
        end = case.needle_start_token + len(case.needle_token_ids)
        assert case.document_token_ids[case.needle_start_token : end] == case.needle_token_ids

    numbers = [tokenizer.decode(list(case.answer_token_ids)).strip() for case in cases]
    assert len(set(numbers)) == len(cases)
    assert all(number.isdigit() and len(number) == 7 for number in numbers)
    assert len({case.case_id for case in cases}) == len(cases)


@_needs_corpus
def test_needle_workload_is_deterministic_byte_for_byte(tokenizer):
    config = _needle_config()
    first = build_needle_cases(config, tokenizer, _DATA_ROOT)
    second = build_needle_cases(config, tokenizer, _DATA_ROOT)
    assert first == second
    assert [case.case_id for case in first] == [case.case_id for case in second]
    assert [case.document_sha256 for case in first] == [case.document_sha256 for case in second]


@_needs_corpus
def test_assemble_builds_a_production_backend_without_a_model():
    # A dense (no-attachment) config keeps assemble off the press/source path, so this
    # proves the full production construction -- label accepted, rules wired -- with the
    # tokenizer only and no model weights loaded.
    config = _needle_config()
    config["experiment"]["method"] = {
        "registry_id": "no_compression",
        "attachment": "none",
        "parameter_schema_id": "registered-empty-v1",
        "parameters": {},
    }
    with active_needle_binding(v1_binding()):
        binding = resolve_needle_binding(config)
        backend = assemble_needle_backend(config, binding, _operational())
    assert isinstance(backend, NeedleBackend)
    assert backend.run_label == PRODUCTION_RUN_LABEL
    assert backend.prefill_attachment_factory is None
    assert backend.score_rule.identifier == SCORING_RULE_ID
    assert backend.decoder.identifier == DECODER_ID
    assert backend.timing_rule.identifier == TIMING_RULE_ID
    assert backend.required_device_type == "cpu"
