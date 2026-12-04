from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import pytest

from kvbench.runner.binding import load_binding
from kvbench.runner.datasets import DatasetFetchError, stage_dataset
from kvbench.runner.environment import OperationalEnvironment
from kvbench.runner.factories import (
    FactoryError,
    _prompt_token_count,
    make_dataset_loader,
    make_pipeline_factory,
    make_press_binder,
    make_press_factory,
)

_CHECKOUT = Path(os.environ.get("KVBENCH_KVPRESS_SOURCE", Path(__file__).resolve().parents[3] / "kvpress-src"))

requires_checkout = pytest.mark.skipif(
    not (_CHECKOUT / "evaluation" / "evaluate.py").is_file() or shutil.which("git") is None,
    reason="needs the pinned kvpress checkout, and git to verify it (see kvbench/README.md)",
)


def _benchmark_config(benchmark: dict) -> dict:
    return {"experiment": {"benchmark": benchmark}}


# --------------------------------------------------------------------------- #
# Dataset loader
# --------------------------------------------------------------------------- #


def test_dataset_loader_refuses_unreceipted_tree(tmp_path: Path) -> None:
    loader = make_dataset_loader(tmp_path)
    config = _benchmark_config(
        {
            "name": "ruler",
            "dataset_manifest_key": "ruler",
            "context_length_tokens": 4096,
        }
    )
    with pytest.raises(DatasetFetchError, match="no VERIFICATION.json"):
        loader(config)


def _staged_fixture_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stage a receipted test-only tree with one parquet per RULER length."""
    root = tmp_path / "fixture_ruler"
    frames = {
        "4096/test-00000-of-00001.parquet": pd.DataFrame(
            {
                "context": ["short context one", "short context two"],
                "question": ["q1", "q2"],
                "answer_prefix": ["", ""],
                "answer": [["a1"], ["a2"]],
                "task": ["niah_single_1", "qa_1"],
                "max_new_tokens": [6, 6],
            }
        ),
        "8192/test-00000-of-00001.parquet": pd.DataFrame(
            {
                "context": ["long context marker"],
                "question": ["q3"],
                "answer_prefix": [""],
                "answer": [["a3"]],
                "task": ["niah_single_1"],
                "max_new_tokens": [6],
            }
        ),
    }
    artifacts = []
    for relative, frame in frames.items():
        target = root / "ruler" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(target)
        payload = target.read_bytes()
        artifacts.append(
            {
                "path": relative,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "size_bytes": len(payload),
            }
        )
    manifest = {
        "ruler": {
            "repository_id": "test-only/ruler-fixture",
            "revision": "a" * 40,
            "runtime_role": "test_only_fixture",
            "artifacts": artifacts,
        }
    }

    def refuse_download(*arguments: Any) -> None:
        raise AssertionError("staged fixture must not download")

    stage_dataset("ruler", root, manifest=manifest, downloader=refuse_download)
    monkeypatch.setattr("kvbench.runner.datasets.load_manifest", lambda: manifest)
    return root


def test_dataset_loader_reads_only_the_configured_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _staged_fixture_tree(tmp_path, monkeypatch)
    loader = make_dataset_loader(root)
    frame = loader(
        _benchmark_config(
            {
                "name": "ruler",
                "dataset_manifest_key": "ruler",
                "context_length_tokens": 4096,
            }
        )
    )
    assert len(frame) == 2
    assert "long context marker" not in set(frame["context"])
    for column in ("context", "question", "answer_prefix", "max_new_tokens",
                   "answer", "task"):
        assert column in frame.columns


def test_dataset_loader_refuses_a_cell_without_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _staged_fixture_tree(tmp_path, monkeypatch)
    loader = make_dataset_loader(root)
    with pytest.raises(FactoryError, match="16384"):
        loader(
            _benchmark_config(
                {
                    "name": "ruler",
                    "dataset_manifest_key": "ruler",
                    "context_length_tokens": 16384,
                }
            )
        )


def test_dataset_loader_serves_ruler_and_longbench_only() -> None:
    loader = make_dataset_loader(Path("/nonexistent"))
    with pytest.raises(FactoryError, match="RULER and LongBench only"):
        loader(
            _benchmark_config(
                {"name": "needle", "dataset_manifest_key": "needle_corpus"}
            )
        )


# --------------------------------------------------------------------------- #
# Pipeline and press factories (validation paths only; no model loads)
# --------------------------------------------------------------------------- #


def _operational(tmp_path: Path) -> OperationalEnvironment:
    return OperationalEnvironment(data_root=tmp_path, device="cpu", hf_home=None)


def test_pipeline_factory_refuses_remote_code(tmp_path: Path) -> None:
    factory = make_pipeline_factory(_operational(tmp_path))
    config = {
        "experiment": {
            "model": {
                "repository_id": "test-only/model",
                "revision": "1" * 40,
                "tokenizer_repository_id": "test-only/tokenizer",
                "tokenizer_revision": "2" * 40,
                "dtype": "float32",
                "trust_remote_code": True,
            }
        }
    }
    with pytest.raises(FactoryError, match="trust_remote_code"):
        factory(config)


def test_pipeline_factory_refuses_unknown_dtype(tmp_path: Path) -> None:
    factory = make_pipeline_factory(_operational(tmp_path))
    config = {
        "experiment": {
            "model": {
                "repository_id": "test-only/model",
                "revision": "1" * 40,
                "tokenizer_repository_id": "test-only/tokenizer",
                "tokenizer_revision": "2" * 40,
                "dtype": "float64",
                "trust_remote_code": False,
            }
        }
    }
    with pytest.raises(FactoryError, match="dtype"):
        factory(config)


def test_press_factory_refuses_non_reading_time_attachments() -> None:
    factory = make_press_factory(harness_source=None)  # type: ignore[arg-type]
    config = {
        "experiment": {
            "method": {"registry_id": "h2o_engine", "attachment": "generation_time"}
        }
    }
    with pytest.raises(FactoryError, match="reading-time"):
        factory(config)


# --------------------------------------------------------------------------- #
# Prompt token count mirrors the pinned pipeline preprocess
# --------------------------------------------------------------------------- #


@requires_checkout
def test_prompt_token_count_matches_template_free_convention() -> None:
    from kvbench.gates.ruler_longbench import build_dev_tokenizer

    tokenizer = build_dev_tokenizer()
    context = "grass river stone cloud maple otter amber wind"
    expected = len(
        tokenizer.encode(tokenizer.bos_token + context, add_special_tokens=False)
    )
    assert _prompt_token_count(context, tokenizer) == expected


# --------------------------------------------------------------------------- #
# Per-context press binding through a fixture harness run
# --------------------------------------------------------------------------- #


@requires_checkout
def test_press_binder_applies_exact_per_context_ratio(tmp_path: Path) -> None:
    """Two grouped contexts of different lengths each receive ratio
    1 - (s + 0.5) / n from their own prompt token count (fixture budget s=8)."""
    from kvbench.gates.ruler_longbench import (
        build_dev_dataset_loader,
        build_dev_pipeline_factory,
        build_dev_press_factory,
        build_dev_tokenizer,
        build_ruler_longbench_fixture,
        execute_ruler_longbench_run,
        materialize_ruler_longbench_config,
    )
    from kvbench.runner.harness import verify_harness_source
    from kvbench.runner.harness_backend import HarnessRunBackend

    source = verify_harness_source(_CHECKOUT)
    fixture = build_ruler_longbench_fixture(tmp_path)
    config = materialize_ruler_longbench_config(fixture, "longbench")
    production_binder = make_press_binder(load_binding("perhead-exact-snapkv-window-v2"))
    recorded: list[tuple[str, float]] = []

    def spy_binder(
        config_in: Mapping[str, Any], press: Any, context: str, tokenizer: Any
    ) -> None:
        production_binder(config_in, press, context, tokenizer)
        recorded.append((context, press.compression_ratio))

    backend = HarnessRunBackend(
        pipeline_factory=build_dev_pipeline_factory(),
        dataset_loader=build_dev_dataset_loader("longbench"),
        press_factory=build_dev_press_factory(),
        harness_source=source,
        run_label="test-only-binder-wiring-v1",
        press_binder=spy_binder,
    )
    execute_ruler_longbench_run(
        config,
        fixture_root=fixture.root,
        workspace=tmp_path,
        run_name="binder-run",
        backend=backend,
    )

    assert len(recorded) == 2
    tokenizer = build_dev_tokenizer()
    lengths = set()
    for context, ratio in recorded:
        prompt_tokens = len(
            tokenizer.encode(tokenizer.bos_token + context, add_special_tokens=False)
        )
        lengths.add(prompt_tokens)
        assert ratio == 1.0 - (8 + 0.5) / prompt_tokens
    assert len(lengths) == 2, "the two grouped contexts must differ in length"


def test_press_binder_refuses_keep_all_budgets() -> None:
    binder = make_press_binder(load_binding("perhead-exact-snapkv-window-v2"))
    config = {
        "experiment": {
            "budget": {"mode": "keep_all"},
            "method": {"registry_id": "knorm"},
        }
    }
    with pytest.raises(FactoryError, match="absolute"):
        binder(config, object(), "context", None)


# --------------------------------------------------------------------------- #
# The RULER/LongBench kvbench-press construction seam (methods.json implementation
# "kvbench_press"): the entry is routed to its committed constructor with the
# entry's opaque press_config applied as constructor keywords, seeded by the run's
# absolute per-head budget, and bound by the SAME translation rule the official
# presses get. The official (kvpress) construction path stays byte-unchanged.
# --------------------------------------------------------------------------- #


def _reading_time_config(registry_id: str, kept: int = 8) -> dict:
    return {
        "experiment": {
            "method": {"registry_id": registry_id, "attachment": "reading_time"},
            "budget": {"mode": "absolute", "kept_tokens_per_kv_head": kept},
        }
    }


def test_kvbench_press_entry_routes_to_committed_constructor_with_press_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # contourkv_enforced (implementation kvbench_press) builds its committed class with
    # the entry's opaque press_config as constructor kwargs; the official registry is never
    # consulted.
    from kvbench.presses.contourkv import ContourKVPress

    monkeypatch.setattr(
        "kvbench.runner.factories.official_press",
        lambda *a, **k: pytest.fail("official_press must not run for a kvbench press"),
    )
    factory = make_press_factory(harness_source=None)  # type: ignore[arg-type]
    press = factory(_reading_time_config("contourkv_enforced", kept=8))

    assert isinstance(press, ContourKVPress)
    assert press.rectangle_cap is True
    assert press.identifier == "contourkv-enforced-v1"
    assert press.kept_tokens_per_kv_head == 8
    # Construction ratio is the inert placeholder; the binder sets the real per-context one.
    assert press.compression_ratio == 0.0


def test_kvbench_press_contourkv_base_arm_builds_the_unenforced_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kvbench.presses.contourkv import ContourKVPress

    monkeypatch.setattr(
        "kvbench.runner.factories.official_press",
        lambda *a, **k: pytest.fail("official_press must not run for a kvbench press"),
    )
    factory = make_press_factory(harness_source=None)  # type: ignore[arg-type]
    press = factory(_reading_time_config("contourkv", kept=16))
    assert isinstance(press, ContourKVPress)
    # base arm: no press_config -> the dataclass defaults, the unenforced reconstruction form
    assert press.rectangle_cap is False and press.per_layer is False
    assert press.score_source == "reconstruction"
    assert press.identifier == "contourkv-v1"
    assert press.kept_tokens_per_kv_head == 16


def test_official_press_construction_is_byte_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # For an official (kvpress) method the factory still returns exactly
    # official_press(source, registry_id, placeholder); no kvbench builder is used.
    from kvbench.runner.factories import _PLACEHOLDER_RATIO

    recorded: list = []
    sentinel = object()

    def spy(source, registry_id, ratio):
        recorded.append((source, registry_id, ratio))
        return sentinel

    monkeypatch.setattr("kvbench.runner.factories.official_press", spy)
    factory = make_press_factory(harness_source="SRC")  # type: ignore[arg-type]
    result = factory(_reading_time_config("knorm"))
    assert result is sentinel
    assert recorded == [("SRC", "knorm", _PLACEHOLDER_RATIO)]


def test_kvbench_press_requires_an_absolute_budget() -> None:
    factory = make_press_factory(harness_source=None)  # type: ignore[arg-type]
    config = {
        "experiment": {
            "method": {"registry_id": "contourkv_enforced", "attachment": "reading_time"},
            "budget": {"mode": "keep_all"},
        }
    }
    with pytest.raises(FactoryError, match="absolute budget"):
        factory(config)


def test_kvbench_press_takes_the_same_compression_ratio_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The committed translation rule's compression-ratio binding -- the SAME apply_binding
    # the RULER/LongBench press binder runs for every official press -- applies to the constructed
    # kvbench press: it sets compression_ratio to 1 - (s + 0.5)/n on the ContourKV press.
    from kvbench.runner.binding import apply_binding

    monkeypatch.setattr(
        "kvbench.runner.factories.official_press",
        lambda *a, **k: pytest.fail("official_press must not run for a kvbench press"),
    )
    factory = make_press_factory(harness_source=None)  # type: ignore[arg-type]
    press = factory(_reading_time_config("contourkv_enforced", kept=8))
    evidence = apply_binding(
        load_binding("perhead-exact-snapkv-window-v2"), press, "contourkv_enforced", 8, 4096
    )
    assert evidence["ratio_attribute"] == "compression_ratio"
    assert press.compression_ratio == 1.0 - (8 + 0.5) / 4096


# --------------------------------------------------------------------------- #
# The per-layer form rides the SAME construction seam, and the RULER/LongBench
# pipeline opens the runner/perlayer_masks scope for it -- and for nothing else.
# --------------------------------------------------------------------------- #


def test_perlayer_entry_routes_to_the_committed_constructor_with_its_press_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cache-bytes meter and the RULER/LongBench launcher both build the press through
    make_press_factory, so press_config {"per_layer": true, "score_source": "window"}
    must ride through as constructor keywords with no launcher branch."""
    from kvbench.presses.contourkv import ContourKVPress

    monkeypatch.setattr(
        "kvbench.runner.factories.official_press",
        lambda *a, **k: pytest.fail("official_press must not run for a kvbench press"),
    )
    factory = make_press_factory(harness_source=None)  # type: ignore[arg-type]
    press = factory(_reading_time_config("contourkv_perlayer", kept=32))

    assert isinstance(press, ContourKVPress)
    assert press.per_layer is True
    assert press.score_source == "window"
    assert press.rectangle_cap is False
    assert press.kept_tokens_per_kv_head == 32
    assert press.identifier == "contourkv-perlayer-v1"
    assert press.requires_perlayer_masks is True
    assert press.compression_ratio == 0.0  # the inert placeholder, as for every arm


def test_perlayer_mask_scope_is_not_entered_without_the_declaration() -> None:
    """The RULER/LongBench seam is declaration-driven: a press with no requires_perlayer_masks
    attribute (every official registry press among them) gets a nullcontext, so its
    pipeline call is unchanged."""
    import contextlib
    import types

    from kvbench.runner.harness_backend import perlayer_mask_scope

    class _Sentinel:
        def __getattr__(self, name):  # any attribute access on the model is a failure
            raise AssertionError(f"the scope touched the model ({name})")

    pipe = types.SimpleNamespace(model=_Sentinel())

    class _PlainPress:
        compression_ratio = 0.5

    assert isinstance(perlayer_mask_scope(pipe, _PlainPress()), contextlib.nullcontext)
    assert isinstance(perlayer_mask_scope(pipe, None), contextlib.nullcontext)

    class _DeclaredFalse:
        requires_perlayer_masks = False

    assert isinstance(perlayer_mask_scope(pipe, _DeclaredFalse()), contextlib.nullcontext)


def test_perlayer_mask_scope_installs_the_strict_scope_when_declared() -> None:
    """And when a press DOES declare it, the scope is the committed strict-mode one, on
    the pipeline's own model, with exact teardown."""
    import types

    from kvbench.runner.harness_backend import perlayer_mask_scope
    from kvbench.tests.test_perlayer_masks import gqa_llama

    model = gqa_llama(n_layers=2)
    pipe = types.SimpleNamespace(model=model)

    class _DeclaringPress:
        requires_perlayer_masks = True

    before = len(model.get_decoder()._forward_pre_hooks)
    with perlayer_mask_scope(pipe, _DeclaringPress()) as stats:
        assert stats.mode == "strict"
        assert len(model.get_decoder()._forward_pre_hooks) == before + 1
    assert len(model.get_decoder()._forward_pre_hooks) == before


@requires_checkout
def test_perlayer_press_runs_a_ruler_longbench_cell_under_the_scope(tmp_path: Path) -> None:
    """End to end through the RULER/LongBench backend on the CPU fixture: the per-layer press
    compresses each context, the backend opens the strict scope around that context's
    pipeline call, and every question is answered. Without the scope the pipeline's
    multi-token question forward dies on the ragged cache."""
    from kvbench.gates.ruler_longbench import (
        build_dev_dataset_loader,
        build_dev_pipeline_factory,
        build_ruler_longbench_fixture,
        execute_ruler_longbench_run,
        materialize_ruler_longbench_config,
    )
    from kvbench.runner import harness_backend as backend_module
    from kvbench.runner.harness import verify_harness_source
    from kvbench.runner.harness_backend import HarnessRunBackend

    source = verify_harness_source(_CHECKOUT)
    fixture = build_ruler_longbench_fixture(tmp_path)
    config = materialize_ruler_longbench_config(fixture, "longbench")

    import contextlib

    entered: list = []
    real_scope = backend_module.perlayer_mask_scope

    @contextlib.contextmanager
    def spy_scope(pipe, press):
        with real_scope(pipe, press) as stats:
            entered.append(stats)
            yield stats

    backend_module.perlayer_mask_scope = spy_scope
    try:
        backend = HarnessRunBackend(
            pipeline_factory=build_dev_pipeline_factory(),
            dataset_loader=build_dev_dataset_loader("longbench"),
            press_factory=lambda config_in: make_press_factory(source)(
                _reading_time_config("contourkv_perlayer", kept=4)
            ),
            harness_source=source,
            run_label="test-only-perlayer-pipeline-v1",
        )
        run_dir = execute_ruler_longbench_run(
            config,
            fixture_root=fixture.root,
            workspace=tmp_path,
            run_name="perlayer-run",
            backend=backend,
        )
    finally:
        backend_module.perlayer_mask_scope = real_scope

    assert entered, "the strict scope was never opened for the per-layer arm"
    assert all(stats is not None and stats.mode == "strict" for stats in entered)
    # NON-VACUOUS: every context's question forward really met a cache ragged ACROSS
    # layers and had per-layer masks rebuilt. (In the pipeline's position_ids-only call
    # convention transformers sizes the shared mask from layer 0, so layer 0 itself rides
    # the analytic fast path and only the OTHER layers are rewritten -- a nonzero
    # `replaced` is exactly the evidence that a layer's width disagreed with layer 0's.)
    assert all(stats.forwards > 0 and stats.replaced > 0 for stats in entered)
    predictions = pd.read_csv(run_dir / "predictions.csv")
    assert len(predictions) > 0
    assert predictions["predicted_answer"].notna().all()


def test_dataset_loader_names_a_not_staged_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kvbench.runner.datasets import ArtifactNotOnHubError

    root = tmp_path / "fixture_ruler"
    frame = pd.DataFrame(
        {
            "context": ["short context"],
            "question": ["q1"],
            "answer_prefix": [""],
            "answer": [["a1"]],
            "task": ["niah_single_1"],
            "max_new_tokens": [6],
        }
    )
    target = root / "ruler" / "4096" / "test-00000-of-00001.parquet"
    target.parent.mkdir(parents=True)
    frame.to_parquet(target)
    payload = target.read_bytes()
    manifest = {
        "ruler": {
            "repository_id": "test-only/ruler-fixture",
            "revision": "a" * 40,
            "runtime_role": "test_only_fixture",
            "artifacts": [
                {
                    "path": "4096/test-00000-of-00001.parquet",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "size_bytes": len(payload),
                },
                {"path": "32768/test-00000-of-00001.parquet", "sha256": "b" * 64, "size_bytes": 7},
            ],
        }
    }

    def hub_without_32768(*arguments: Any) -> None:
        raise ArtifactNotOnHubError("not served at the pinned revision")

    stage_dataset("ruler", root, manifest=manifest, downloader=hub_without_32768)
    monkeypatch.setattr("kvbench.runner.datasets.load_manifest", lambda: manifest)
    loader = make_dataset_loader(root)
    short = _benchmark_config(
        {"name": "ruler", "dataset_manifest_key": "ruler", "context_length_tokens": 4096}
    )
    assert len(loader(short)) == 1
    long = _benchmark_config(
        {"name": "ruler", "dataset_manifest_key": "ruler", "context_length_tokens": 32768}
    )
    with pytest.raises(FactoryError, match="b" * 64):
        loader(long)
