"""Regression tests for engine, transform, scorer and device-placement defects."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest
import torch

from kvbench.engine.generation import GenerationEngineError
from kvbench.presses.h2o import h2o_prefill_keep
from kvbench.tests.test_value_seam import ValueAwareKeepRecent, _run

_CHECKOUT = Path(os.environ.get("KVBENCH_KVPRESS_SOURCE", Path(__file__).resolve().parents[3] / "kvpress-src"))

requires_checkout = pytest.mark.skipif(
    not (_CHECKOUT / "evaluation" / "evaluate.py").is_file() or shutil.which("git") is None,
    reason="needs the pinned kvpress checkout, and git to verify it (see kvbench/README.md)",
)

requires_mps = pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="no non-CPU device available on this machine",
)


class MutatingRule(ValueAwareKeepRecent):
    """Value-aware rule with a planted in-place edit; the engine must refuse it."""

    identifier = "test-only-mutating-rule-v1"

    def select(self, context):
        context.cache_values[0].mul_(0.5)
        return super().select(context)


def test_engine_detects_cache_value_mutation() -> None:
    with pytest.raises(GenerationEngineError, match="mutated the cache value"):
        _run(MutatingRule(kept=8))


def test_query_aware_transform_reaches_the_compressor() -> None:
    """question_visible_to_compressor=True must apply the official query-aware
    transform: the question joins the context the press reads and the question
    field is blanked (the flag was once ignored)."""
    from kvbench.gates.ruler_longbench import build_dev_dataset_loader
    from kvbench.runner.harness import HarnessSource
    from kvbench.runner.harness_backend import HarnessRunBackend
    from kvbench.runner.identity import canonical_json_bytes
    from kvbench.tests.factories import experiment_spec, resolved_run_config

    calls: list[dict] = []

    class SpyPipeline:
        def __call__(self, context, *, questions, answer_prefix, press, max_new_tokens):
            calls.append({"context": context, "questions": list(questions)})
            return {"answers": ["ok"] * len(questions)}

    config = resolved_run_config()
    config["experiment"] = experiment_spec("ruler")
    config["experiment"]["comparison"]["query_visibility"][
        "question_visible_to_compressor"
    ] = True
    config["experiment"]["generation"]["max_new_tokens"] = 64
    config = json.loads(canonical_json_bytes(config).decode("utf-8"))

    backend = HarnessRunBackend(
        pipeline_factory=lambda config_in: SpyPipeline(),
        dataset_loader=build_dev_dataset_loader("ruler"),
        press_factory=lambda config_in: None,
        harness_source=HarnessSource(root=_CHECKOUT, commit="0" * 40),
        run_label="test-only-query-aware-spy-v1",
    )

    class Request:
        pass

    request = Request()
    request.config = config
    request.result_dir = None

    # Drive only the data-preparation part by calling run() against a temp dir.
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        request.result_dir = Path(scratch)
        try:
            backend.run(request)
        except Exception:
            # Scoring needs the real checkout; the spy only proves the transform.
            pass
    assert calls, "the pipeline was never invoked"
    for call in calls:
        assert call["questions"] == [""] * len(call["questions"])
        assert call["context"].rstrip().endswith("?")


@requires_checkout
def test_recompute_metrics_round_trips_classification_all_classes(tmp_path: Path) -> None:
    """A LongBench classification run (trec-style all_classes list) must be exactly
    recomputable from predictions.csv (the list column once reached
    the scorer as its string repr)."""
    from kvbench.gates.ruler_longbench import recompute_metrics
    from kvbench.runner.harness import official_scorer, verify_harness_source

    source = verify_harness_source(_CHECKOUT)
    frame = pd.DataFrame(
        {
            "task": ["trec", "trec"],
            "question": ["q1", "q2"],
            "predicted_answer": ["Location", "Numeric value"],
            "answers": [["Location"], ["Human being"]],
            "all_classes": [
                ["Location", "Numeric value", "Human being"],
                ["Location", "Numeric value", "Human being"],
            ],
        }
    )
    scorer = official_scorer(source, "longbench")
    score = scorer(frame.copy())
    frame.to_csv(tmp_path / "predictions.csv", index=False)
    metrics = {
        "benchmark": "longbench",
        "row_count": 2,
        "scores": {"trec": score},
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    recompute_metrics(tmp_path, source)


@requires_mps
def test_h2o_prefill_keep_runs_on_a_non_cpu_device() -> None:
    """Device hygiene (CPU-created index tensors crashed or crashed the process on non-CPU
    devices): the H2O prefill keep stays on the device of its statistic."""
    device = torch.device("mps")
    accumulated = torch.rand(30, device=device)
    kept = h2o_prefill_keep(accumulated, 6)
    assert kept.device.type == "mps" and kept.numel() == 6
