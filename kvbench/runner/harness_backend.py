# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: HarnessRunBackend.run follows kvpress evaluation/evaluate.py (question joined to
# the context when visible, per-context generation, per-row answer limits). See NOTICE.
"""Backend for the benchmarks run through the kvpress pipeline, LongBench and RULER.

One resolved run configuration in, one self-contained result folder out, through the
same execute_backend contract as every other run. The official conventions are
preserved exactly: the kvpress text-generation pipeline runs the model with the press
attached while reading, per-context grouping and the per-row official answer-length
limits govern generation, and the OFFICIAL scorer from the verified pinned checkout
computes every reported score. This backend never chooses a scientific value: every
scientific input arrives resolved inside the configuration, and the model, dataset,
and press arrive through injected factories so the same backend body serves both the
CPU gate fixtures and the real launcher factories (kvbench/runner/factories.py).

Integrity property enforced at write time: the metrics artifact must be exactly
recomputable from the predictions artifact by the official scorer; the RULER and
LongBench gate (gates/ruler_longbench.py) re-derives it independently and a mismatch is a
hard failure, so a hand-edited metrics file can never survive.
"""

from __future__ import annotations

import json
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import pandas as pd

from kvbench.runner.backend import BackendResult, RunRequest
from kvbench.runner.harness import HarnessSource, official_scorer
from kvbench.runner.identity import canonical_json_bytes, config_hash

HARNESS_ENGINE_VERSION = "harness-runner-v1"

# The one production run label, minted by kvbench/launchers/core.py. Everything
# else must carry a test-only label so no development run can masquerade as a
# launched result.
PRODUCTION_RUN_LABEL = "launcher-core-v1"

_REQUIRED_COLUMNS = {
    "longbench": ("context", "question", "answer_prefix", "max_new_tokens",
                  "answers", "all_classes", "task"),
    "ruler": ("context", "question", "answer_prefix", "max_new_tokens",
              "answer", "task"),
}


class HarnessBackendError(RuntimeError):
    """Raised when resolved inputs violate the RULER and LongBench backend contract."""


PipelineFactory = Callable[[Mapping[str, Any]], Any]
DatasetLoader = Callable[[Mapping[str, Any]], pd.DataFrame]
PressFactory = Callable[[Mapping[str, Any]], Any]
# (config, press, context_text, tokenizer) -> None, invoked once per grouped
# context BEFORE the pipeline call so a binding can set per-context exact
# press parameters from the context's own prompt token count.
PressBinder = Callable[[Mapping[str, Any], Any, str, Any], None]


def perlayer_mask_scope(pipe: Any, press: Any) -> AbstractContextManager[Any]:
    """The runner/perlayer_masks scope for one pipeline call, or an inert nullcontext.

    Method-blind and declaration-driven: a press that realizes a cache
    ragged ACROSS layers declares the plain boolean ``requires_perlayer_masks``, and only
    then is the scope opened. The pinned pipeline prefills each QUESTION as a separate
    multi-token forward AFTER the press context has exited (kvpress pipeline.py _forward ->
    generate_answer), so the ragged cache reaches a causal mask transformers sized from
    layer 0 alone; the scope rebuilds the per-layer mask for that forward. Every press
    without the attribute -- every official registry press among them -- gets
    ``nullcontext()`` and the call is byte-identical.
    """
    if not getattr(press, "requires_perlayer_masks", False):
        return nullcontext()
    from kvbench.runner.perlayer_masks import perlayer_question_masks

    return perlayer_question_masks(pipe.model)


def sample_per_task(frame: pd.DataFrame, count: int) -> pd.DataFrame:
    """Deterministic development sampling: first `count` rows per task in dataset
    order. A registration fixes the production sampling rule; this named rule exists so
    development runs are reproducible and disclosed.
    """
    if count < 1:
        raise HarnessBackendError("sample count must be positive")
    return (
        frame.groupby("task", sort=True, group_keys=False)
        .head(count)
        .reset_index(drop=True)
    )


@dataclass(frozen=True)
class HarnessRunBackend:
    """Execute one RULER or LongBench run from a resolved configuration."""

    pipeline_factory: PipelineFactory
    dataset_loader: DatasetLoader
    press_factory: PressFactory
    harness_source: HarnessSource
    run_label: str
    press_binder: PressBinder | None = None

    def __post_init__(self) -> None:
        if not self.run_label.startswith("test-only-") and (
            self.run_label != PRODUCTION_RUN_LABEL
        ):
            raise HarnessBackendError(
                "harness runs require a test-only run label or the launcher "
                f"production label {PRODUCTION_RUN_LABEL!r}"
            )

    def run(self, request: RunRequest) -> BackendResult:
        config = json.loads(canonical_json_bytes(request.config).decode("utf-8"))
        experiment = config["experiment"]
        benchmark = experiment["benchmark"]
        name = benchmark["name"]
        if name not in _REQUIRED_COLUMNS:
            raise HarnessBackendError(f"unsupported kvpress-pipeline benchmark: {name!r}")

        frame = self.dataset_loader(config)
        missing = [c for c in _REQUIRED_COLUMNS[name] if c not in frame.columns]
        if missing:
            raise HarnessBackendError(f"dataset lacks official columns: {missing}")

        frame = self._restrict_tasks(frame, benchmark)
        frame = self._apply_sampling(frame, benchmark)
        if frame.empty:
            raise HarnessBackendError("no rows remain after task selection and sampling")

        query_visibility = experiment["comparison"]["query_visibility"]
        if query_visibility["question_visible_to_compressor"]:
            # Official query-aware convention (checkout evaluation/evaluate.py,
            # _load_and_prepare_dataset): the question joins the context BEFORE the
            # press reads, and the question field is blanked for generation. The
            # configured visibility flag governs; it is never ignored.
            frame = frame.copy()
            frame["context"] = frame["context"] + frame["question"]
            frame["question"] = ""

        cap = experiment["generation"]["max_new_tokens"]
        official_limits = frame["max_new_tokens"].astype(int)
        if int(official_limits.max()) > cap:
            raise HarnessBackendError(
                "config generation.max_new_tokens must envelope the official per-row "
                f"answer limits (config {cap} < official {int(official_limits.max())})"
            )

        pipe = self.pipeline_factory(config)
        press = self.press_factory(config)
        frame = frame.copy()
        frame["predicted_answer"] = None
        grouped = frame.groupby("context", sort=True)
        for context, group in grouped:
            prefixes = group["answer_prefix"].unique()
            if len(prefixes) != 1:
                raise HarnessBackendError("inconsistent answer_prefix within a context")
            if self.press_binder is not None:
                # Per-context exactness seam: the binder may set the press ratio
                # and bound fields from this context's own prompt token count.
                # With no binder the behaviour is byte-identical to the
                # binder-free backend.
                self.press_binder(config, press, context, pipe.tokenizer)
            with perlayer_mask_scope(pipe, press):
                output = pipe(
                    context,
                    questions=group["question"].tolist(),
                    answer_prefix=prefixes[0],
                    press=press,
                    max_new_tokens=int(group["max_new_tokens"].iloc[0]),
                )
            frame.loc[group.index, "predicted_answer"] = output["answers"]

        frame = frame.sort_values(["task", "question"], kind="stable").reset_index(
            drop=True
        )
        scorer = official_scorer(self.harness_source, name)
        if name == "longbench":
            scores = {benchmark["task_set"]: scorer(frame)}
        else:
            scores = scorer(frame.copy())

        identity = config_hash(config)
        press_ratio = getattr(press, "compression_ratio", None) if press is not None else None
        provenance = {
            "config_hash": identity,
            "harness_version": HARNESS_ENGINE_VERSION,
            "kvpress_source_commit": self.harness_source.commit,
            "run_label": self.run_label,
            "source_commit": config["source"]["commit"],
        }
        predictions_path = request.result_dir / "predictions.csv"
        columns = [c for c in frame.columns if c != "context"] + ["context"]
        frame[columns].to_csv(predictions_path, index=False)
        metrics = {
            **provenance,
            "benchmark": name,
            "press_compression_ratio": press_ratio,
            "question_visible_to_compressor": bool(
                query_visibility["question_visible_to_compressor"]
            ),
            "row_count": int(len(frame)),
            "rows_per_task": {
                str(task): int(n) for task, n in frame["task"].value_counts().items()
            },
            "sampling_rule": "test-only-head-per-task-v1",
            "scores": scores,
        }
        (request.result_dir / "metrics.json").write_bytes(
            canonical_json_bytes(metrics) + b"\n"
        )
        (request.result_dir / "log.txt").write_text(
            f"{self.run_label} scored {len(frame)} rows on {name}\n", encoding="utf-8"
        )
        return BackendResult(
            result_dir=request.result_dir,
            metadata={
                "benchmark": name,
                "harness_version": HARNESS_ENGINE_VERSION,
                "row_count": int(len(frame)),
                "run_label": self.run_label,
            },
        )

    @staticmethod
    def _restrict_tasks(frame: pd.DataFrame, benchmark: Mapping[str, Any]) -> pd.DataFrame:
        if benchmark["name"] == "longbench":
            selected = frame[frame["task"] == benchmark["task_set"]]
            if selected.empty:
                raise HarnessBackendError(
                    f"task set {benchmark['task_set']!r} absent from the dataset"
                )
            return selected
        tasks = list(benchmark["task_sets"])
        selected = frame[frame["task"].isin(tasks)]
        present = set(selected["task"].unique())
        missing = sorted(set(tasks) - present)
        if missing:
            raise HarnessBackendError(f"configured RULER tasks absent: {missing}")
        return selected

    @staticmethod
    def _apply_sampling(frame: pd.DataFrame, benchmark: Mapping[str, Any]) -> pd.DataFrame:
        sampling = (
            benchmark["sampling"]
            if benchmark["name"] == "longbench"
            else benchmark["samples_per_task"]
        )
        if sampling["mode"] != "count":
            raise HarnessBackendError(
                f"unsupported development sampling mode: {sampling['mode']!r}"
            )
        return sample_per_task(frame, int(sampling["count"]))
