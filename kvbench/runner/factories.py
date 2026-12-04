# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: _prompt_token_count follows kvpress pipeline.py preprocess (chat template,
# separator split, bos prefix, max-length cap). See NOTICE.
"""Production factories for the RULER and LongBench backend (the kvpress pipeline).

These are the real counterparts of the CPU gate fixtures: the dataset loader
reads only receipted, digest-verified staged artifacts; the pipeline factory
builds the pinned model and tokenizer revisions from the resolved configuration
with no remote code; the press factory returns the unmodified official registry
press; and the press binder applies the committed budget-to-press binding per
context using that context's own prompt token count. No scientific value
originates here: budgets, revisions, dtypes, and binding rules all arrive from
the committed configuration and binding documents.

Secret hygiene: any access token stays in the environment where
the hub client reads it directly; no factory accepts, stores, or logs a
credential, and the backend contract scrubs result artifacts regardless.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from kvbench.runner.binding import BindingRule, apply_binding
from kvbench.runner.compat import (
    apply_compactor_cholesky_fallback_shim,
    apply_kvzap_config_shim,
    apply_kvzip_tokenizer_memo_shim,
    apply_missing_head_dim_config_shim,
)
from kvbench.runner.datasets import not_staged_message, require_receipted_dataset
from kvbench.runner.environment import OperationalEnvironment
from kvbench.runner.harness import HarnessSource, official_press
from kvbench.runner.harness_backend import (
    DatasetLoader,
    PipelineFactory,
    PressBinder,
    PressFactory,
)

_RECEIPT_NAME = "VERIFICATION.json"
# The registry object receives its real per-context ratio from the press
# binder; construction uses this inert placeholder, never a scientific value.
_PLACEHOLDER_RATIO = 0.0
# The committed method roster (configs/methods.json). The RULER/LongBench press factory
# reads it to learn a reading-time method's implementation family and its opaque
# press_config, exactly as the needle dispatch reads it (launchers/needle_methods.py
# _roster): the resolved experiment method block carries only registry_id and
# attachment (experiment.schema.json), so the implementation and the generic
# press_config ride here, keyed off registry_id alone.
_METHODS_MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "methods.json"


class FactoryError(RuntimeError):
    """Raised when a production factory receives an invalid resolved input."""


def _artifact_prefix(benchmark: Mapping[str, Any]) -> str:
    """The staged-artifact subtree for one RULER or LongBench cell.

    The pinned artifact layout (configs/datasets.json) is one parquet subtree
    per RULER context length and per LongBench task set; the cell fields of the
    committed experiment select the subtree deterministically.
    """
    name = benchmark["name"]
    if name == "ruler":
        return f"{int(benchmark['context_length_tokens'])}/"
    if name == "longbench":
        return f"{benchmark['task_set']}/"
    raise FactoryError(f"dataset loader serves RULER and LongBench only, got {name!r}")


def make_dataset_loader(data_root: Path) -> DatasetLoader:
    """Loader reading the receipted parquet artifacts for one configured cell."""

    def loader(config: Mapping[str, Any]) -> pd.DataFrame:
        benchmark = config["experiment"]["benchmark"]
        prefix = _artifact_prefix(benchmark)
        key = benchmark["dataset_manifest_key"]
        tree = require_receipted_dataset(key, Path(data_root))
        receipt = json.loads((tree / _RECEIPT_NAME).read_text(encoding="utf-8"))
        paths = sorted(
            artifact["path"]
            for artifact in receipt["artifacts"]
            if artifact["path"].startswith(prefix)
        )
        if not paths:
            missing = [
                artifact
                for artifact in receipt.get("not_staged", [])
                if artifact["path"].startswith(prefix)
            ]
            if missing:
                raise FactoryError(not_staged_message(key, Path(data_root), missing[0]))
            raise FactoryError(
                f"no receipted artifact under {key}/{prefix} matches the configured cell"
            )
        frames = [pd.read_parquet(tree / path) for path in paths]
        return pd.concat(frames, ignore_index=True) if len(frames) > 1 else (
            frames[0].reset_index(drop=True)
        )

    return loader


def make_pipeline_factory(
    operational: OperationalEnvironment, *, attn_implementation: str = "sdpa"
) -> PipelineFactory:
    """Factory building the kvpress text-generation pipeline at pinned revisions.

    ``attn_implementation`` selects the loaded model's attention kernel. It defaults to
    ``"sdpa"`` -- the reading-time kvpress generation convention and the RULER/LongBench
    value, so the RULER/LongBench launch path (launchers/core.py) is unchanged. The needle
    launch path overrides it per method: a generation-time eviction rule that reads the
    model's attention weights (requires_attentions) needs ``"eager"``, since sdpa returns no
    attention probabilities; the choice is made method-blindly in the needle assemble path
    (launchers/needle_methods.needle_attn_implementation) and threaded through here.
    """

    def factory(config: Mapping[str, Any]) -> Any:
        model_block = config["experiment"]["model"]
        if model_block["trust_remote_code"]:
            raise FactoryError(
                "trust_remote_code must be false: the bench never executes "
                "repository-supplied model code"
            )
        import torch

        dtypes = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if model_block["dtype"] not in dtypes:
            raise FactoryError(f"unsupported model dtype: {model_block['dtype']!r}")
        import kvpress  # noqa: F401  (registers the kv-press-text-generation task)
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        cache_kwargs: dict[str, Any] = {}
        if operational.hf_home is not None:
            cache_kwargs["cache_dir"] = str(operational.hf_home)
        tokenizer = AutoTokenizer.from_pretrained(
            model_block["tokenizer_repository_id"],
            revision=model_block["tokenizer_revision"],
            trust_remote_code=False,
            **cache_kwargs,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_block["repository_id"],
            revision=model_block["revision"],
            dtype=dtypes[model_block["dtype"]],
            attn_implementation=attn_implementation,
            trust_remote_code=False,
            **cache_kwargs,
        ).eval()
        # Qwen2-class configs compute head_dim implicitly while pinned roster
        # presses read config.head_dim unguarded; store the model's true value.
        apply_missing_head_dim_config_shim(model.config)
        return pipeline(
            "kv-press-text-generation",
            model=model,
            tokenizer=tokenizer,
            device=operational.device,
        )

    return factory


def _contourkv_press(kept_tokens_per_kv_head: int, **press_config: Any) -> Any:
    """Construct the committed kvbench contourkv press (importing, never editing,
    the presses zone). ``press_config`` rides through opaquely as constructor keywords
    (e.g. ContourKV's rectangle_cap), so the factory stays method-blind;
    the construction-time ratio is the SAME inert placeholder the official presses get,
    with the real per-context ratio applied afterwards by the shared press binder. Like
    the roster kvzip press it resolves the loaded model's tokenizer when it runs, so it is
    fixture-excluded and exercised only on real checkpoints (configs/methods.json)."""
    from kvbench.presses.contourkv import ContourKVPress

    # The committed press subclasses the roster kvzip press and inherits its per-example
    # tokenizer load; install the tokenizer memoization before the press can reach it.
    apply_kvzip_tokenizer_memo_shim()
    return ContourKVPress(
        compression_ratio=_PLACEHOLDER_RATIO,
        kept_tokens_per_kv_head=kept_tokens_per_kv_head,
        **press_config,
    )


def _compresskv_port_press(kept_tokens_per_kv_head: int, **press_config: Any) -> Any:
    """Construct the CompressKV competitor port (importing, never editing, the presses zone).

    A COMPETITOR PORT, not a bench method: kvbench/presses/compresskv_port.py runs
    upstream's own selection and budget allocator from the user's copy of CompressKV
    (KVBENCH_COMPRESSKV_SRC), and it has no free parameters, so
    ``press_config`` is empty in the roster and rides through only to keep this constructor
    the same shape as every other one. The construction-time ratio is the SAME inert
    placeholder the official presses get; the port's budget is the run's absolute per-head
    budget, and the shared binder applies the translation-rule ratio afterwards exactly as
    it does for every other arm (the port records the bound ratio and never reads it).
    Ineligible checkpoints refuse at ATTACH (configs/methods.json known_unsupported).
    """
    from kvbench.presses.compresskv_port import CompressKVPortPress

    return CompressKVPortPress(
        compression_ratio=_PLACEHOLDER_RATIO,
        kept_tokens_per_kv_head=kept_tokens_per_kv_head,
        **press_config,
    )


# registry_id -> committed kvbench reading-time press constructor. This declared map is
# the ONLY place a kvbench-press registry_id is named on the RULER/LongBench construction path;
# the dispatch is otherwise keyed off the methods.json implementation field, mirroring the
# needle dispatch's registry_id -> constructor map (launchers/needle_methods.py
# _ENGINE_RULE_BUILDERS). The ContourKV forms share one constructor; their methods.json
# press_config differentiates them.
_READING_TIME_KVBENCH_PRESS_BUILDERS: dict[str, Any] = {
    "contourkv": _contourkv_press,
    "contourkv_enforced": _contourkv_press,
    "contourkv_perlayer": _contourkv_press,
    # CompressKV runs upstream's own code from the user's copy; it enters through the same
    # declared map as every kvbench press, so the launcher stays method-blind.
    "compresskv_port": _compresskv_port_press,
}


def kvbench_press_builder(registry_id: str) -> Any | None:
    """The committed constructor for a reading-time kvbench press, or None if the
    registry_id is not one (it then takes the official pinned-registry path).

    The declared map above is the single place a kvbench-press registry_id is named on a
    construction path; this accessor lets the CPU smoke gate build the same committed
    press the production factory builds, from the same map, without duplicating it.
    """
    return _READING_TIME_KVBENCH_PRESS_BUILDERS.get(registry_id)


def _reading_time_method_entry(registry_id: str) -> Mapping[str, Any] | None:
    """The committed methods.json entry for a reading-time registry_id, or None if the id
    is absent from the roster (an off-roster id takes the official path unchanged, where
    the pinned registry itself refuses an unknown identifier)."""
    manifest = json.loads(_METHODS_MANIFEST.read_text(encoding="utf-8"))
    for entry in manifest["methods"].values():
        if entry.get("registry_id") == registry_id:
            return entry
    return None


def make_press_factory(harness_source: HarnessSource) -> PressFactory:
    """Factory constructing one reading-time press for RULER and LongBench.

    An official kvpress method returns the unmodified official registry press, untouched
    (the default, and every existing method): the construction-time ratio is an inert
    placeholder and the real per-context ratio and any bound constructor fields are applied
    by the press binder. The lone documented exception is the kvzap family, where the
    config-lifecycle shim (runner/compat.py) sets one transformers serialization metadata
    flag in process memory so the pinned press can attach at all; the press algorithm, its
    scores, and its eviction remain untouched and the pinned wheel stays byte-identical on
    disk.

    A committed kvbench method (methods.json implementation ``kvbench_press``, which is NOT
    in the pinned registry) instead constructs its committed press class from the
    registry_id -> constructor map, keyed only off methods.json fields: the entry's opaque
    press_config rides through as constructor keywords and the run's absolute per-head
    budget seeds the allocator. The construction-time ratio is the SAME inert placeholder,
    and the SAME press binder then applies the SAME translation-rule compression-ratio
    binding per context -- so the official-press path is byte-unchanged for every existing
    method and the kvbench arms are bound exactly the way the official arms are.
    """

    def factory(config: Mapping[str, Any]) -> Any:
        method = config["experiment"]["method"]
        if method["attachment"] != "reading_time":
            raise FactoryError(
                "the press factory serves reading-time methods only, got "
                f"{method['attachment']!r}"
            )
        registry_id = method["registry_id"]
        entry = _reading_time_method_entry(registry_id)
        if entry is not None and entry.get("implementation") == "kvbench_press":
            # A committed kvbench press (absent from the pinned registry). Build its
            # committed class from the declared registry_id -> constructor map, passing the
            # entry's opaque press_config as constructor keywords and the run's absolute
            # per-head budget; the shared press binder applies the translation-rule
            # compression-ratio binding per context afterwards, exactly as for the official
            # presses. The official path below is never reached, so it stays byte-unchanged.
            builder = _READING_TIME_KVBENCH_PRESS_BUILDERS.get(registry_id)
            if builder is None:
                raise FactoryError(
                    f"reading-time kvbench press {registry_id!r} has no committed builder"
                )
            budget = config["experiment"]["budget"]
            if budget.get("mode") != "absolute":
                raise FactoryError(
                    "a kvbench reading-time press requires an absolute budget"
                )
            return builder(
                int(budget["kept_tokens_per_kv_head"]), **dict(entry.get("press_config", {}))
            )
        if registry_id == "kvzip":
            # The roster kvzip press reloads its tokenizer per example; memoize
            # the load in process memory (runner/compat.apply_kvzip_tokenizer_memo_shim).
            apply_kvzip_tokenizer_memo_shim()
        if registry_id == "compactor":
            # The pinned leverage-score Cholesky ladder is absolute-scale and
            # exhausts on massive-activation Gram matrices; install the disclosed
            # float64 scale-relative fallback (bitwise no-op wherever the pin succeeds).
            apply_compactor_cholesky_fallback_shim()
        if registry_id.startswith("kvzap"):
            # Repair the KVzapConfig
            # config lifecycle in process memory before the kvzap scorer is
            # constructed or attached. Config-serialization metadata only; the
            # press algorithm is untouched and the pinned wheel is unmodified
            # (see runner/compat.apply_kvzap_config_shim).
            apply_kvzap_config_shim()
        return official_press(harness_source, registry_id, _PLACEHOLDER_RATIO)

    return factory


def _prompt_token_count(context_text: str, tokenizer: Any) -> int:
    """Count the context tokens exactly as the pinned pipeline preprocess does.

    Mirrors the pinned checkout kvpress/pipeline.py preprocess: chat template
    applied with the separator split when available, otherwise the bos token
    prefix, then encode without special tokens, then the model-length cap. The
    press compresses exactly this many prefill tokens, so the binding ratio
    computed from this count is per-context exact.
    """
    if getattr(tokenizer, "chat_template", None) is None:
        bos_token = getattr(tokenizer, "bos_token", "") or ""
        rendered = bos_token + context_text
    else:
        separator = "#" * (len(context_text) + 10)
        templated = tokenizer.apply_chat_template(
            [{"role": "user", "content": context_text + separator}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        rendered = templated.split(separator)[0]
    token_ids = tokenizer.encode(rendered, add_special_tokens=False)
    count = len(token_ids)
    cap = min(int(getattr(tokenizer, "model_max_length", int(1e10))), int(1e10))
    return min(count, cap)


def make_press_binder(binding_rule: BindingRule) -> PressBinder:
    """Binder applying the committed budget-to-press binding once per context."""

    def binder(
        config: Mapping[str, Any], press: Any, context_text: str, tokenizer: Any
    ) -> None:
        budget = config["experiment"]["budget"]
        if budget["mode"] != "absolute":
            raise FactoryError(
                f"press binding requires an absolute budget, got {budget['mode']!r}"
            )
        apply_binding(
            binding_rule,
            press,
            config["experiment"]["method"]["registry_id"],
            int(budget["kept_tokens_per_kv_head"]),
            _prompt_token_count(context_text, tokenizer),
        )

    return binder
