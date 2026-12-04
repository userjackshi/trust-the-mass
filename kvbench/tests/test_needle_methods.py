"""Fixture coverage for the method-blind needle attachment dispatch (needle_methods).

Every roster method is routed by build_method_attachment off configs/methods.json.
These tests prove it on the CPU fixture of the needle-engine and smoke gates -- a tiny
random-weight model, no downloads, no real checkpoints:

  * every roster method maps to the correct attachment kind (construction only);
  * each fixture-RUNNABLE reading-time press and each generation-time engine rule
    assembles a production-labelled backend and executes ONE needle case end to end;
  * the kvzap config shim engages on the dispatch path exactly as it does for the
    RULER and LongBench;
  * the fixture-UNSATISFIABLE methods are the same set the smoke gate documents (asserted,
    not executed -- executing them would download or need a real checkpoint tokenizer).

The tiny fixture model precludes the real 8B workload and tokenizer, so the executed cases
use the needle-engine gate's CPU fixture workload and rules; the code under test is the
production attachment dispatch, wired into a backend under the launcher production label.
"""

from __future__ import annotations


import os

import json
from pathlib import Path
from typing import Any

import pytest

from kvbench.engine.backend import NeedleBackend
from kvbench.engine.generation import GenerationEngineError
from kvbench.engine.metering import PerfCounterClock, TorchPeakMemoryMeter
from kvbench.gates.needle_engine import (
    DevGateSettings,
    _DevExactTokenScorer,
    _DevIntegerDecoder,
    _DevTimingRule,
    _dev_model_factory,
    _dev_workload_factory,
)
from kvbench.gates.smoke import load_roster, smoke_methods
import kvbench.launchers.needle_methods as needle_methods
from kvbench.launchers.needle_methods import (
    build_method_attachment,
    needle_attn_implementation,
)
from kvbench.runner.backend import RunRequest
from kvbench.runner.harness import HarnessSourceError, verify_harness_source
from kvbench.runner.harness_backend import PRODUCTION_RUN_LABEL

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CHECKOUT = Path(os.environ.get("KVBENCH_KVPRESS_SOURCE", _REPO_ROOT.parent / "kvpress-src"))

RUNNABLE_READING_TIME = [registry_id for _name, registry_id in smoke_methods()[0]]
DOCUMENTED_SKIPS = {entry["method"] for entry in smoke_methods()[1]}


class _FakeSource:
    """Stand-in for a verified checkout; construction never dereferences it."""

    commit = "0" * 40


@pytest.fixture(scope="module")
def real_source():
    try:
        return verify_harness_source(_CHECKOUT)
    except HarnessSourceError as exc:  # pragma: no cover - environment guard
        pytest.skip(f"pinned kvpress checkout unavailable: {exc}")


def _settings() -> DevGateSettings:
    return DevGateSettings(
        context_length_tokens=128,
        depths=(0.5,),
        samples_per_cell=1,
        kept_tokens_per_kv_head=16,
        max_new_tokens=4,
    )


def _fixture_config(settings: DevGateSettings, registry_id: str, attachment: str) -> dict:
    return {
        "schema_version": 1,
        "experiment": {
            "schema_version": 1,
            "benchmark": {
                "name": "needle",
                "dataset_manifest_key": "needle_corpus",
                "context_length_tokens": settings.context_length_tokens,
                "depths": list(settings.depths),
                "samples_per_cell": settings.samples_per_cell,
                "corpus_split": "train",
            },
            "model": {
                "repository_id": "test-only/model",
                "revision": "1" * 40,
                "tokenizer_repository_id": "test-only/tokenizer",
                "tokenizer_revision": "2" * 40,
                "dtype": "float32",
                "trust_remote_code": False,
            },
            "method": {
                "registry_id": registry_id,
                "attachment": attachment,
                "parameter_schema_id": "test-only-empty-v1",
                "parameters": {},
            },
            "budget": {
                "mode": "absolute",
                "unit": "kept_tokens_per_kv_head",
                "kept_tokens_per_kv_head": settings.kept_tokens_per_kv_head,
                "translation_rule_id": "perhead-exact-snapkv-window-v2",
            },
            "comparison": {
                "query_visibility": {
                    "source": "official_native",
                    "question_visible_to_compressor": True,
                },
                "scoring_rule_id": _DevExactTokenScorer.identifier,
                "prompt_rule_id": "test-only-prompt-v1",
                "answer_length_rule_id": "test-only-answer-v1",
                "pass_fail_registration_id": "test-only-methods-v1",
                "pass_fail_registration_sha256": "a" * 64,
            },
            "generation": {
                "do_sample": False,
                "max_new_tokens": settings.max_new_tokens,
                "temperature": 1.0,
                "top_p": 1.0,
                "num_beams": 1,
            },
            "seeds": {
                "dataset_sampling": 1,
                "document_generation": 2,
                "model_generation": 3,
                "method": 4,
            },
            "registrations": [
                {
                    "id": "test-only-methods-v1",
                    "path": "kvbench/configs/registrations/test-only.json",
                    "sha256": "a" * 64,
                }
            ],
        },
        "translated_budget": {
            "mode": "absolute",
            "adapter_id": "perhead-exact-snapkv-window-v2",
            "kept_tokens_per_kv_head": settings.kept_tokens_per_kv_head,
            "parameters": {},
        },
        "source": {"commit": "b" * 40, "dirty": True, "content_sha256": "c" * 64},
    }


def _fixture_backend(
    settings: DevGateSettings,
    attachment: str,
    prefill_attachment_factory: Any,
    eviction_rule_factory: Any,
    *,
    attn: str | None = None,
) -> NeedleBackend:
    if attn is None:
        attn = "eager" if attachment == "generation_time" else "sdpa"
    return NeedleBackend(
        workload_factory=_dev_workload_factory(settings),
        model_factory=_dev_model_factory(settings, attn),
        eviction_rule_factory=eviction_rule_factory,
        score_rule=_DevExactTokenScorer(),
        decoder=_DevIntegerDecoder(),
        timing_rule=_DevTimingRule(),
        clock_factory=PerfCounterClock,
        peak_memory_meter_factory=TorchPeakMemoryMeter,
        required_device_type="cpu",
        run_label=PRODUCTION_RUN_LABEL,
        prefill_attachment_factory=prefill_attachment_factory,
    )


def _run_one_case(backend: NeedleBackend, config: dict, tmp_path: Path):
    result_dir = tmp_path / "run"
    result_dir.mkdir()
    request = RunRequest(config=config, result_dir=result_dir, staging_root=tmp_path)
    return backend.run(request)


# --------------------------------------------------------------------------- #
# Construction: every roster method maps to the correct attachment kind
# --------------------------------------------------------------------------- #


def test_dispatch_maps_every_roster_method_to_the_right_attachment_kind():
    settings = _settings()
    for entry in load_roster().values():
        config = _fixture_config(settings, entry["registry_id"], entry["attachment"])
        attach, evict = build_method_attachment(config, harness_source=_FakeSource())
        if entry["attachment"] == "generation_time":
            assert attach is None and evict is not None, entry["registry_id"]
        else:
            assert attach is not None and evict is None, entry["registry_id"]


def test_engine_rule_config_rides_the_dispatch_method_blindly():
    # The engine-rule entries share one rule class; the entry's declared engine_rule_config
    # is what distinguishes them at construction.
    settings = _settings()
    for registry_id, boundary in (
        ("contourkv_engine", False),
        ("contourkv_engine_doc_boundary", True),
    ):
        config = _fixture_config(settings, registry_id, "generation_time")
        attach, evict = build_method_attachment(config, harness_source=_FakeSource())
        assert attach is None and evict is not None, registry_id
        rule = evict({"translated_budget": {"kept_tokens_per_kv_head": 8}}, None)
        assert rule.kept_tokens == 8, registry_id
        assert rule.evict_at_document_boundary is boundary, registry_id


def test_dense_method_needs_no_attachment():
    settings = _settings()
    config = _fixture_config(settings, "no_compression", "none")
    assert build_method_attachment(config, harness_source=_FakeSource()) == (None, None)


def test_documented_fixture_exclusions_match_the_smoke_gate_and_still_construct():
    # The unsatisfiable set is exactly the smoke gate's; the dispatch still builds an attachment
    # factory for each (method-blind), so only their EXECUTION is fixture-excluded.
    assert DOCUMENTED_SKIPS >= {
        # COMPETITOR PORT (not a bench method): CompressKV asserts a supported checkpoint
        # repository id and loads THAT checkpoint's shipped calibration artifacts before it
        # will compress, so no fixture model can satisfy it -- structurally the DuoAttention
        # exclusion. Its algorithm is verified against UPSTREAM ITSELF by the bitwise
        # fidelity gate rather than against a random-weight fixture.
        "CompressKV",
        "DuoAttention",
        "ExpectedAttention",
        "KVzip",
        "ContourKV",
        "ContourKVEnforced",
        "FastKVzip",
        "KVzap",
        "Ada-KV",
    }
    roster = load_roster()
    for name in DOCUMENTED_SKIPS:
        entry = roster[name]
        config = _fixture_config(_settings(), entry["registry_id"], entry["attachment"])
        attach, evict = build_method_attachment(config, harness_source=_FakeSource())
        assert attach is not None and evict is None, name


# --------------------------------------------------------------------------- #
# Execution: one needle case end to end on the fixture model
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("registry_id", RUNNABLE_READING_TIME)
def test_runnable_reading_time_method_executes_one_case(registry_id, real_source, tmp_path):
    settings = _settings()
    config = _fixture_config(settings, registry_id, "reading_time")
    attach, evict = build_method_attachment(config, harness_source=real_source)
    assert attach is not None and evict is None
    backend = _fixture_backend(settings, "reading_time", attach, evict)
    result = _run_one_case(backend, config, tmp_path)
    assert (result.result_dir / "predictions.jsonl").is_file()
    assert (result.result_dir / "cache_metrics.jsonl").is_file()
    assert result.metadata["document_count"] == 1


@pytest.mark.parametrize("registry_id", ["h2o_engine"])
def test_generation_time_rule_executes_one_case(registry_id, tmp_path):
    settings = _settings()
    config = _fixture_config(settings, registry_id, "generation_time")
    attach, evict = build_method_attachment(config)
    assert attach is None and evict is not None
    # h2o_engine streams its statistic from q/k, so the dispatch
    # runs them on sdpa (no attention map); execute one case end to end on that path.
    attn = needle_attn_implementation(config, evict)
    assert attn == "sdpa"
    backend = _fixture_backend(settings, "generation_time", attach, evict, attn=attn)
    result = _run_one_case(backend, config, tmp_path)
    assert (result.result_dir / "predictions.jsonl").is_file()
    assert (result.result_dir / "cache_metrics.jsonl").is_file()
    assert result.metadata["document_count"] == 1


def test_kvzap_config_shim_engages_through_the_dispatch(real_source):
    # The kvzap shim is idempotent; reset the flag, drive the dispatch's attachment
    # factory, and assert it re-engaged. The per-model scorer download that follows in
    # official_press may fail on the fixture -- the shim runs BEFORE it, so we tolerate
    # that and only assert the shim's process-state effect.
    from kvpress.presses.kvzap_press import KVzapConfig

    KVzapConfig.has_no_defaults_at_init = False
    config = _fixture_config(_settings(), "kvzap_mlp_head", "reading_time")
    attach, _evict = build_method_attachment(config, harness_source=real_source)
    try:
        attach(config)
    except Exception:  # noqa: BLE001 - download/construction may fail after the shim ran
        pass
    assert KVzapConfig.has_no_defaults_at_init is True


# --------------------------------------------------------------------------- #
# Attention-implementation dispatch (DEFECT B): keyed off the constructed rule's
# requires_attentions flag, never the method name. A needle model built on sdpa returns
# no attention weights, so a rule that reads them would fail.
# --------------------------------------------------------------------------- #


def test_needle_attn_implementation_is_keyed_off_requires_attentions():
    settings = _settings()
    # EVERY roster generation rule streams its statistic from q/k (requires_attentions=False)
    # and keeps sdpa: their (possibly ragged) per-layer cache decodes only under sdpa's global
    # causal mask, and they must NOT be forced to eager.
    for registry_id in (
        "h2o_engine",
        "contourkv_engine",
    ):
        config = _fixture_config(settings, registry_id, "generation_time")
        _attach, evict = build_method_attachment(config, harness_source=_FakeSource())
        assert needle_attn_implementation(config, evict) == "sdpa", registry_id
    # The "eager" branch stays method-blind for ANY rule that still declares
    # requires_attentions=True (a future attention-reading rule): a synthetic one routes to eager.
    class _AttentionReadingRule:
        requires_attentions = True

    config = _fixture_config(settings, "h2o_engine", "generation_time")
    assert needle_attn_implementation(config, lambda cfg, case: _AttentionReadingRule()) == "eager"
    # Reading-time presses and the dense reference carry no rule -> the RULER/LongBench sdpa default.
    for registry_id, attachment in (("knorm", "reading_time"), ("no_compression", "none")):
        config = _fixture_config(settings, registry_id, attachment)
        _attach, evict = build_method_attachment(config, harness_source=_FakeSource())
        assert needle_attn_implementation(config, evict) == "sdpa", registry_id


def test_requires_attentions_rule_fails_on_sdpa_and_dispatch_fixes_it(tmp_path):
    # The failure: a requires_attentions generation-time rule on an sdpa model asks for
    # attention weights the model does not return (engine/generation.py _group_attentions).
    # No roster rule reads attentions, so a SYNTHETIC
    # attention-reading rule keeps the dispatch + engine contract covered: reproduce the failure
    # on sdpa, then show the dispatch's eager choice runs the same case to completion.
    from kvbench.gates.needle_engine import _DevGroupSummedTopMassRule

    settings = _settings()
    config = _fixture_config(settings, "h2o_engine", "generation_time")

    def rule_factory(effective_config, case):
        return _DevGroupSummedTopMassRule(
            int(effective_config["translated_budget"]["kept_tokens_per_kv_head"])
        )

    (tmp_path / "sdpa").mkdir()
    sdpa_backend = _fixture_backend(settings, "generation_time", None, rule_factory, attn="sdpa")
    with pytest.raises(GenerationEngineError, match="returned none"):
        _run_one_case(sdpa_backend, config, tmp_path / "sdpa")

    impl = needle_attn_implementation(config, rule_factory)
    assert impl == "eager"
    (tmp_path / "fixed").mkdir()
    fixed_backend = _fixture_backend(settings, "generation_time", None, rule_factory, attn=impl)
    result = _run_one_case(fixed_backend, config, tmp_path / "fixed")
    assert (result.result_dir / "predictions.jsonl").is_file()
    assert result.metadata["document_count"] == 1


def test_needle_engine_writes_exactly_the_materialized_needle_set(tmp_path):
    # DEFECT A ground truth: the per-benchmark needle artifact set the materializer declares
    # must name EXACTLY what the engine writes. Run one case and diff the result dir; the set
    # is those files plus config.json, which the backend contract (not the backend) writes.
    from kvbench.launchers import materialize

    settings = _settings()
    config = _fixture_config(settings, "h2o_engine", "generation_time")
    attach, evict = build_method_attachment(config)
    backend = _fixture_backend(settings, "generation_time", attach, evict)
    result = _run_one_case(backend, config, tmp_path)

    written = {path.name for path in result.result_dir.iterdir()}
    assert "config.json" not in written  # reserved control artifact; the contract writes it
    assert set(materialize._RESULT_ARTIFACTS_BY_BENCHMARK["needle"]) == written | {"config.json"}


def test_press_checkpoint_alias_rides_the_dispatch_method_blindly(tmp_path, monkeypatch):
    # DEFECT D: a reading-time entry that declares press_checkpoint_alias attaches its press
    # while the loaded model presents the alias id (DuoAttention keys PATTERNS_DICT on
    # config.name_or_path); it is restored afterwards. An entry WITHOUT the field is unchanged.
    # Method-blind: keyed off the entry field, never the registry id. A fake press records what
    # id it saw at attach, so no real checkpoint/download is touched.
    import types
    from contextlib import contextmanager

    seen: list[str] = []

    class _RecordingPress:
        compression_ratio = 0.0

        @contextmanager
        def __call__(self, model):
            seen.append(model.config.name_or_path)
            yield

    def _fake_press_factory(source):
        def factory(effective_config):
            return _RecordingPress()

        return factory

    monkeypatch.setattr(needle_methods, "make_press_factory", _fake_press_factory)
    base_config = _fixture_config(_settings(), "fixture-aliased-press", "reading_time")

    def attach_and_return_restored(entry: dict) -> str:
        factory = needle_methods._reading_time_attachment(base_config, entry, _FakeSource())
        model = types.SimpleNamespace(
            config=types.SimpleNamespace(name_or_path="test-only/model-real-id")
        )
        with factory(base_config)(model):
            pass
        return model.config.name_or_path

    aliased = {
        "registry_id": "fixture-aliased-press",
        "implementation": "kvpress",
        "attachment": "reading_time",
        "press_checkpoint_alias": "alias/asserted-checkpoint-id",
    }
    restored = attach_and_return_restored(aliased)
    assert seen[-1] == "alias/asserted-checkpoint-id"  # the press saw the alias at attach
    assert restored == "test-only/model-real-id"  # and the loaded id is restored afterwards

    plain = {
        "registry_id": "fixture-aliased-press",
        "implementation": "kvpress",
        "attachment": "reading_time",
    }
    attach_and_return_restored(plain)
    assert seen[-1] == "test-only/model-real-id"  # no field -> the attachment is unchanged


# --------------------------------------------------------------------------- #
# A press that realizes a cache ragged ACROSS layers declares
# requires_perlayer_masks; the attachment carries the declaration and the engine
# opens the runner/perlayer_masks scope for the case -- for that arm and no other.
# --------------------------------------------------------------------------- #


def _query_agnostic_config(settings: DevGateSettings, registry_id: str) -> dict:
    """The PRODUCTION needle shape for a query-agnostic press: the press reads the
    DOCUMENT only, and the engine then prefills the question as a SEPARATE multi-token
    forward at the document's own offsets (engine/generation._prefill branch 2). Every
    committed needle ContourKV config carries question_visible_to_compressor=false; the
    shared fixture config above carries true, which never reaches that forward."""
    config = _fixture_config(settings, registry_id, "reading_time")
    config["experiment"]["comparison"]["query_visibility"][
        "question_visible_to_compressor"
    ] = False
    return config


def test_reading_time_attachments_declare_the_perlayer_scope_only_when_the_press_does(
    real_source,
):
    settings = _settings()
    roster = load_roster()
    per_layer = roster["ContourKVPerLayer"]
    factory = needle_methods._reading_time_attachment(
        _query_agnostic_config(settings, per_layer["registry_id"]), per_layer, real_source
    )
    attachment = factory(_query_agnostic_config(settings, per_layer["registry_id"]))
    assert attachment.requires_perlayer_masks is True

    # every other reading-time entry declares False (the engine then takes nullcontext)
    for name in ("ContourKV", "ContourKVEnforced", "SnapKV"):
        entry = roster[name]
        config = _query_agnostic_config(settings, entry["registry_id"])
        other = needle_methods._reading_time_attachment(config, entry, real_source)(config)
        assert other.requires_perlayer_masks is False, name


def test_engine_opens_no_perlayer_scope_without_the_declaration():
    """Byte-identity contract for every other method: an attachment that does not
    declare the need (and the dense reference, which has no attachment at all) gets an
    inert nullcontext, so the engine never touches the model."""
    import contextlib

    from kvbench.engine.generation import _perlayer_mask_scope

    class _Sentinel:
        def __getattr__(self, name):
            raise AssertionError(f"the engine touched the model ({name})")

    assert isinstance(_perlayer_mask_scope(_Sentinel(), None), contextlib.nullcontext)
    assert isinstance(
        _perlayer_mask_scope(_Sentinel(), lambda model: None), contextlib.nullcontext
    )

    def declared_false(model):
        return None

    declared_false.requires_perlayer_masks = False
    assert isinstance(
        _perlayer_mask_scope(_Sentinel(), declared_false), contextlib.nullcontext
    )


def test_perlayer_press_executes_a_query_agnostic_needle_case(real_source, tmp_path):
    """The production needle shape end to end: the per-layer press compresses the document
    to per-layer rectangles, and the engine's SEPARATE multi-token question forward -- the
    one that crashes on a ragged cache -- runs under the declared scope.

    The sabotage leg proves the scope is load-bearing rather than decorative: the SAME case
    with the declaration stripped from the attachment reproduces the ragged-mask crash.
    """
    settings = _settings()
    config = _query_agnostic_config(settings, "contourkv_perlayer")
    attach, evict = build_method_attachment(config, harness_source=real_source)
    assert attach is not None and evict is None

    (tmp_path / "sabotage").mkdir()

    def undeclared(effective_config):
        attachment = attach(effective_config)
        attachment.requires_perlayer_masks = False  # the engine behaviour without the declaration
        return attachment

    sabotage_backend = _fixture_backend(settings, "reading_time", undeclared, None)
    with pytest.raises(RuntimeError, match="non-singleton dimension 3"):
        _run_one_case(sabotage_backend, config, tmp_path / "sabotage")

    (tmp_path / "declared").mkdir()
    backend = _fixture_backend(settings, "reading_time", attach, None)
    result = _run_one_case(backend, config, tmp_path / "declared")
    assert (result.result_dir / "predictions.jsonl").is_file()
    assert result.metadata["document_count"] == 1

    # the metered cache really is ragged ACROSS layers (the whole point of the arm) and
    # every layer sits far below the uncompressed prompt
    rows = [
        json.loads(line)
        for line in (result.result_dir / "cache_metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert rows
    for row in rows:
        record = row.get("final") or row.get("after")
        tokens = [layer["tokens"] for layer in record["layers"]]
        assert len(set(tokens)) > 1, f"the realized cache was not ragged: {tokens}"
        assert max(tokens) < settings.context_length_tokens
