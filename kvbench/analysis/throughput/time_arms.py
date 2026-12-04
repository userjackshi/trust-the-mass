# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: timed_run follows kvpress pipeline.py KVPressTextGenerationPipeline._forward and
# generate_answer op for op, with clocks around each region. See NOTICE.
"""Wall time, decoding throughput and cache bytes per method.

It reads no benchmark answer, computes no score and writes no prediction: every number it
produces is a cost (wall time, tokens/s, cache bytes).

Each method is constructed exactly as the RULER cells construct it: the cell's experiment
file (kvbench/configs/ruler/<model>/<arm>__s128__len<N>.json) goes into the press factory
(registry_id -> constructor map, methods.json press_config passed through unchanged), and
the press binder then applies the translation rule's compression ratio from this context's
own prompt token count. No press is instantiated by hand and no setting is changed here; the
dense method is press=None, the same reference meter_cache_bytes.py uses.

TIMED FORM. The pinned kvpress pipeline drives generation in three phases (pipeline.py
_forward -> generate_answer): a single-shot context prefill inside the press context
manager, then each question as a separate multi-token forward, then single-token greedy
decoding. Those three phases are timed separately here, with torch.cuda.synchronize()
immediately before and after every region and the region-A sync placed AFTER the press
context manager exits, so a press that does its scoring at exit (the KVzip-class repeat
pass) pays for it inside the measurement rather than outside it.

    (GPU)    python -B time_arms.py --model llama-3.1-8b-instruct [--arms dense,snapkv,...]
    (no GPU) python -B time_arms.py --table
Writes results__<model>.json and throughput_table.md next to this file. The
compresskv_port arm needs KVBENCH_COMPRESSKV_SRC (see the kvbench README).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[2]
TREE = Path(os.environ.get("KVBENCH_TREE", _REPO))
KVPRESS_SRC = Path(os.environ.get("KVBENCH_KVPRESS_SOURCE", _REPO.parent / "kvpress-src"))
OUT_DIR = _HERE

# The timed methods.
ARMS = ["dense", "snapkv", "contourkv_enforced", "compresskv_port"]
ARM_LABELS = {
    "dense": "Dense (no press)",
    "snapkv": "SnapKV",
    "contourkv_enforced": "ContourKVEnforced",
    "compresskv_port": "CompressKV (port)",
}
CONTEXT_LENGTHS = [4096, 16384]
BUDGET_S = 128
RULER_TASK = "niah_single_1"
WARMUPS = 2
REPEATS = 5
# Total generated = 64 greedy tokens: token 1 from the question-prefill forward (region B),
# tokens 2..64 from DECODE_STEPS single-token forwards (region C).
DECODE_STEPS = 63
GENERATED_TOKENS = DECODE_STEPS + 1

MODELS = ["llama-3.1-8b-instruct", "qwen2.5-7b-instruct"]


# --------------------------------------------------------------------------------------
# measurement


def cache_layer_sizes(cache) -> list[dict]:
    """Per-layer key/value shapes and bytes (the same accounting as meter_cache_bytes.py)."""
    layers = []
    if hasattr(cache, "layers") and cache.layers:
        pairs = [(layer.keys, layer.values) for layer in cache.layers]
    else:
        pairs = list(zip(cache.key_cache, cache.value_cache))
    for keys, values in pairs:
        layers.append(
            {
                "tokens": int(keys.shape[-2]),
                "kv_heads": int(keys.shape[1]),
                "key_bytes": int(keys.numel() * keys.element_size()),
                "value_bytes": int(values.numel() * values.element_size()),
            }
        )
    return layers


def timed_run(pipe, press, context_ids, question_ids, decode_steps: int) -> dict:
    """One full (context prefill | question prefill | decode) sequence, timed.

    Mirrors kvpress pipeline.py _forward and generate_answer op-for-op, with the pinned
    KeyRerotation/Finch context-length convention preserved, and with synchronised clocks
    around each of the three regions.
    """
    import torch
    from transformers import DynamicCache

    from kvbench.runner.harness_backend import perlayer_mask_scope

    model = pipe.model
    device = model.device
    context_ids = context_ids.to(device)
    question_ids = question_ids.to(device)
    context_length = int(context_ids.shape[1])

    cache = DynamicCache()
    torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad(), perlayer_mask_scope(pipe, press) as mask_stats:
        # ---- region A: context prefill under the press (incl. any repeat pass at exit)
        torch.cuda.synchronize(device)
        a0 = time.perf_counter_ns()
        with (press(model) if press is not None else contextlib.nullcontext()):
            model.model(input_ids=context_ids, past_key_values=cache)
        torch.cuda.synchronize(device)
        a1 = time.perf_counter_ns()

        layers = cache_layer_sizes(cache)

        # The pinned pipeline's context-length convention for the question positions.
        from kvpress.presses.finch_press import FinchPress
        from kvpress.presses.key_rerotation_press import KeyRerotationPress

        position_base = context_length
        if isinstance(press, KeyRerotationPress) or (
            isinstance(press, FinchPress) and press.rerotate_keys
        ):
            position_base = int(cache.get_seq_length())

        position_ids = torch.arange(
            position_base, position_base + question_ids.shape[1], device=device
        ).unsqueeze(0)

        # ---- region B: question prefill through to the first token (TTFT)
        torch.cuda.synchronize(device)
        b0 = time.perf_counter_ns()
        outputs = model(
            input_ids=question_ids,
            past_key_values=cache,
            position_ids=position_ids,
            num_logits_to_keep=1,
        )
        next_id = outputs.logits[0, -1].argmax()
        torch.cuda.synchronize(device)
        b1 = time.perf_counter_ns()

        # ---- region C: single-token greedy decoding, EOS stop DISABLED (fixed step count)
        step_positions = position_ids[:, -1:] + 1
        torch.cuda.synchronize(device)
        c0 = time.perf_counter_ns()
        for step in range(decode_steps):
            outputs = model(
                input_ids=next_id.unsqueeze(0).unsqueeze(0),
                past_key_values=cache,
                position_ids=step_positions + step,
            )
            next_id = outputs.logits[0, -1].argmax()
        torch.cuda.synchronize(device)
        c1 = time.perf_counter_ns()

    peak_bytes = int(torch.cuda.max_memory_allocated(device))
    prefill_s = (a1 - a0) / 1e9
    ttft_s = (b1 - b0) / 1e9
    decode_s = (c1 - c0) / 1e9
    record = {
        "context_prefill_seconds": prefill_s,
        "question_prefill_ttft_seconds": ttft_s,
        "end_to_end_first_token_seconds": prefill_s + ttft_s,
        "decode_seconds": decode_s,
        "decode_steps": decode_steps,
        "decode_tokens_per_second": decode_steps / decode_s if decode_s > 0 else None,
        "generated_tokens_total": decode_steps + 1,
        "cache_bytes": sum(l["key_bytes"] + l["value_bytes"] for l in layers),
        "cache_tokens_total": sum(l["tokens"] for l in layers),
        "cache_tokens_per_layer": [l["tokens"] for l in layers],
        "peak_allocated_bytes": peak_bytes,
    }
    if mask_stats is not None:
        record["mask_scope"] = {
            "forwards": int(mask_stats.forwards),
            "replaced": int(mask_stats.replaced),
            "decode_replaced": int(mask_stats.decode_replaced),
            "passthrough": int(mask_stats.passthrough),
            "saw_ragged": bool(mask_stats.saw_ragged),
        }
    del cache
    return record


# --------------------------------------------------------------------------------------
# driver


def committed_config(model_dir: str, arm: str, length: int) -> dict:
    """The committed cell for this arm, verbatim; dense borrows SnapKV's model/benchmark
    block (it has no press and therefore no method of its own to register)."""
    stem = "snapkv" if arm == "dense" else arm
    path = TREE / "kvbench/configs/ruler" / model_dir / f"{stem}__s{BUDGET_S}__len{length}.json"
    return {"experiment": json.loads(path.read_text(encoding="utf-8"))}


def pick_context(loader, cfg: dict) -> tuple[str, str, str]:
    """The timed context: RULER task niah_single_1, first row in dataset order, from the
    staged parquet tree (the loader verifies the staging receipt)."""
    from kvbench.runner.harness_backend import HarnessRunBackend

    benchmark = cfg["experiment"]["benchmark"]
    frame = loader(cfg)
    frame = HarnessRunBackend._restrict_tasks(frame, benchmark)
    frame = HarnessRunBackend._apply_sampling(frame, benchmark)
    rows = frame[frame["task"] == RULER_TASK]
    if rows.empty:
        raise RuntimeError(f"task {RULER_TASK!r} absent from the corpus")
    row = rows.iloc[0]
    context, question = str(row["context"]), str(row["question"])
    if cfg["experiment"]["comparison"]["query_visibility"]["question_visible_to_compressor"]:
        # Honour the configured visibility flag exactly as harness_backend does. Every
        # committed cell used here sets it false, so this branch is inert in practice.
        context, question = context + question, ""
    return context, question, str(row["answer_prefix"])


def summarise(repeats: list[dict]) -> dict:
    """Median plus min-max spread over the measured (non-warmup) repeats."""
    measured = [r for r in repeats if not r["warmup"] and r.get("ok", True)]
    if not measured:
        return {}
    keys = [
        "context_prefill_seconds",
        "question_prefill_ttft_seconds",
        "end_to_end_first_token_seconds",
        "decode_seconds",
        "decode_tokens_per_second",
        "peak_allocated_bytes",
    ]
    out: dict = {"n_measured": len(measured)}
    for key in keys:
        values = [r[key] for r in measured if r.get(key) is not None]
        if not values:
            continue
        out[key] = {
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }
    # Cache bytes are deterministic given (model, context, arm); assert rather than average.
    byte_values = sorted({r["cache_bytes"] for r in measured})
    out["cache_bytes"] = byte_values[0] if len(byte_values) == 1 else byte_values
    out["cache_bytes_stable_across_repeats"] = len(byte_values) == 1
    return out


def run_model(model_dir: str) -> Path:
    sys.path.insert(0, str(TREE))
    import torch

    from kvbench.runner.binding import load_binding
    from kvbench.runner.environment import resolve_operational
    from kvbench.runner.factories import (
        make_dataset_loader,
        make_pipeline_factory,
        make_press_binder,
        make_press_factory,
    )
    from kvbench.runner.harness import verify_harness_source

    operational = resolve_operational()
    source = verify_harness_source(KVPRESS_SRC)
    press_factory = make_press_factory(source)
    pipeline_factory = make_pipeline_factory(operational)
    loader = make_dataset_loader(operational.data_root)

    reference = committed_config(model_dir, "snapkv", CONTEXT_LENGTHS[0])
    model_block = reference["experiment"]["model"]
    print(f"[timing] loading {model_block['repository_id']} @ {model_block['revision'][:8]}",
          flush=True)
    pipe = pipeline_factory(reference)
    device = pipe.model.device
    print(f"[timing] model on {device}; gpu={torch.cuda.get_device_name(device)}", flush=True)

    import kvpress
    import transformers

    result: dict = {
        "model_dir": model_dir,
        "model_repository_id": model_block["repository_id"],
        "model_revision": model_block["revision"],
        "dtype": model_block["dtype"],
        "protocol": {
            "purpose": "systems cost; cost metrics, not quality claims",
            "budget_kept_tokens_per_kv_head": BUDGET_S,
            "arms": ARMS,
            "context_lengths_nominal": CONTEXT_LENGTHS,
            "ruler_task": RULER_TASK,
            "warmups": WARMUPS,
            "measured_repeats": REPEATS,
            "generated_tokens_total": GENERATED_TOKENS,
            "decode_steps_timed": DECODE_STEPS,
            "eos_stop": "disabled (fixed step count so every arm decodes identical work)",
            "statistic": "median of the measured repeats, with min-max spread",
        },
        "environment": {
            "gpu": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "kvpress": getattr(kvpress, "__version__", "0.5.4"),
            "python": platform.python_version(),
            "kvpress_source_commit": source.commit,
            "tree": str(TREE),
        },
        "cells": [],
    }

    binder_cache: dict[str, object] = {}
    for length in CONTEXT_LENGTHS:
        cfg_ref = committed_config(model_dir, "snapkv", length)
        context, question, answer_prefix = pick_context(loader, cfg_ref)
        max_ctx = min(pipe.tokenizer.model_max_length, int(1e10))
        pre0 = time.perf_counter_ns()
        inputs = pipe.preprocess(
            context, questions=[question], answer_prefix=answer_prefix,
            max_context_length=max_ctx,
        )
        preprocess_s = (time.perf_counter_ns() - pre0) / 1e9
        context_ids = inputs["context_ids"]
        question_ids = inputs["questions_ids"][0]
        realized = int(context_ids.shape[1])
        print(f"[timing] len{length}: realized context tokens = {realized}, "
              f"question tokens = {int(question_ids.shape[1])}", flush=True)

        for arm in ARMS:
            cfg = committed_config(model_dir, arm, length)
            press = None
            bound_ratio = None
            press_extra: dict = {}
            if arm != "dense":
                press = press_factory(cfg)
                rule_id = cfg["experiment"]["budget"]["translation_rule_id"]
                if rule_id not in binder_cache:
                    binder_cache[rule_id] = make_press_binder(load_binding(rule_id))
                binder_cache[rule_id](cfg, press, context, pipe.tokenizer)
                bound_ratio = getattr(press, "compression_ratio", None)
                press_extra = {
                    "press_class": type(press).__name__,
                    "requires_perlayer_masks": bool(
                        getattr(press, "requires_perlayer_masks", False)
                    ),
                }
                identifier = getattr(press, "identifier", None)
                if identifier is not None:
                    press_extra["identifier"] = identifier

            cell = {
                "context_length_nominal": length,
                "realized_context_tokens": realized,
                "question_tokens": int(question_ids.shape[1]),
                "preprocess_seconds": preprocess_s,
                "arm": arm,
                "arm_label": ARM_LABELS[arm],
                "bound_compression_ratio": bound_ratio,
                "config_path": str(
                    TREE / "kvbench/configs/ruler" / model_dir
                    / f"{'snapkv' if arm == 'dense' else arm}__s{BUDGET_S}__len{length}.json"
                ),
                **press_extra,
                "repeats": [],
            }

            for index in range(WARMUPS + REPEATS):
                warmup = index < WARMUPS
                try:
                    record = timed_run(pipe, press, context_ids, question_ids, DECODE_STEPS)
                    record.update({"index": index, "warmup": warmup, "ok": True})
                except torch.cuda.OutOfMemoryError as exc:
                    cell["oom"] = True
                    cell["oom_detail"] = str(exc)[:400]
                    cell["repeats"].append(
                        {"index": index, "warmup": warmup, "ok": False, "error": "OutOfMemoryError"}
                    )
                    print(f"[timing] OOM: len{length}/{arm} at repeat {index} -- cell DROPPED",
                          flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()
                    break
                cell["repeats"].append(record)
                tag = "warm" if warmup else "meas"
                print(
                    f"[timing] len{length}/{arm} [{tag} {index}] "
                    f"prefill={record['context_prefill_seconds']:.3f}s "
                    f"ttft={record['question_prefill_ttft_seconds']:.3f}s "
                    f"decode={record['decode_tokens_per_second']:.1f}tok/s "
                    f"cache={record['cache_bytes'] / 2**20:.1f}MiB",
                    flush=True,
                )
            if "mask_scope" in (cell["repeats"][-1] if cell["repeats"] else {}):
                cell["mask_scope_last_repeat"] = cell["repeats"][-1]["mask_scope"]
            for attribute in ("budget_record", "calibration_record"):
                value = getattr(press, attribute, None)
                if value is not None:
                    cell[attribute] = value
            cell["summary"] = summarise(cell["repeats"])
            result["cells"].append(cell)

            del press
            gc.collect()
            torch.cuda.empty_cache()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"results__{model_dir}.json"
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[timing] DONE -> {out_path}", flush=True)
    print("NO score was computed and no prediction was persisted.", flush=True)
    return out_path


# --------------------------------------------------------------------------------------
# table


def _fmt(value, digits=2, unit=""):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{unit}"


def _spread(entry, digits=2):
    if entry is None:
        return "n/a"
    return f"{entry['median']:.{digits}f} [{entry['min']:.{digits}f}-{entry['max']:.{digits}f}]"


def build_table() -> Path:
    lines: list[str] = []
    lines.append("# Throughput and systems cost at s=128")
    lines.append("")
    lines.append("Cost metrics only: nothing here is a quality claim.")
    lines.append("")
    lines.append(
        "Every cell is the MEDIAN of 5 measured repeats after 2 warmups, "
        "with the min-max spread in brackets. `torch.cuda.synchronize()` brackets every "
        "timed region; the context-prefill sync is taken AFTER the press context manager "
        "exits, so a press that scores at exit pays inside the measurement. "
        "Total generated = 64 greedy tokens (1 at question prefill, 63 decode steps, "
        "EOS stop disabled). RULER `niah_single_1`, first row in dataset order."
    )
    lines.append("")

    payloads = []
    for model_dir in MODELS:
        path = OUT_DIR / f"results__{model_dir}.json"
        if path.is_file():
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            lines.append(f"**MISSING**: `{path.name}` was not produced.")
            lines.append("")

    for payload in payloads:
        env = payload["environment"]
        lines.append(f"## {payload['model_repository_id']}")
        lines.append("")
        lines.append(
            f"`{payload['dtype']}` on {env['gpu']}; torch {env['torch']}, "
            f"transformers {env['transformers']}, kvpress {env['kvpress']}."
        )
        lines.append("")
        for length in CONTEXT_LENGTHS:
            cells = [c for c in payload["cells"] if c["context_length_nominal"] == length]
            if not cells:
                continue
            realized = cells[0]["realized_context_tokens"]
            lines.append(f"### RULER context, nominal {length} tokens "
                         f"(realized {realized} prompt tokens)")
            lines.append("")
            lines.append(
                "| Arm | Context prefill (s) | Question TTFT (s) | First token, end-to-end (s) "
                "| Decode (tok/s) | Cache (MiB) | Cache vs dense | Peak alloc (GiB) |"
            )
            lines.append("|---|---|---|---|---|---|---|---|")
            dense_bytes = None
            for cell in cells:
                if cell["arm"] == "dense" and cell.get("summary"):
                    dense_bytes = cell["summary"].get("cache_bytes")
            for cell in cells:
                summary = cell.get("summary") or {}
                if cell.get("oom"):
                    lines.append(
                        f"| {cell['arm_label']} | OOM -- cell dropped (reported, not shrunk) "
                        "| -- | -- | -- | -- | -- | -- |"
                    )
                    continue
                if not summary:
                    lines.append(f"| {cell['arm_label']} | no measured repeat | -- | -- | -- | -- | -- | -- |")
                    continue
                cache_bytes = summary.get("cache_bytes")
                cache_mib = (
                    f"{cache_bytes / 2**20:.1f}" if isinstance(cache_bytes, int) else str(cache_bytes)
                )
                if isinstance(cache_bytes, int) and dense_bytes:
                    ratio = f"{cache_bytes / dense_bytes * 100:.1f}%"
                else:
                    ratio = "1.00x (reference)" if cell["arm"] == "dense" else "n/a"
                peak = summary.get("peak_allocated_bytes")
                peak_gib = f"{peak['median'] / 2**30:.1f}" if peak else "n/a"
                lines.append(
                    f"| {cell['arm_label']} "
                    f"| {_spread(summary.get('context_prefill_seconds'), 3)} "
                    f"| {_spread(summary.get('question_prefill_ttft_seconds'), 3)} "
                    f"| {_spread(summary.get('end_to_end_first_token_seconds'), 3)} "
                    f"| {_spread(summary.get('decode_tokens_per_second'), 1)} "
                    f"| {cache_mib} "
                    f"| {ratio} "
                    f"| {peak_gib} |"
                )
            lines.append("")

        # Warmup-vs-measured contrast: shows first-use costs separately.
        lines.append("#### First-use (warmup) contrast -- context prefill, seconds")
        lines.append("")
        lines.append("| Context | Arm | warmup 0 | warmup 1 | measured median |")
        lines.append("|---|---|---|---|---|")
        for cell in payload["cells"]:
            warm = [r for r in cell["repeats"] if r["warmup"] and r.get("ok")]
            summary = cell.get("summary") or {}
            entry = summary.get("context_prefill_seconds")
            lines.append(
                f"| {cell['context_length_nominal']} | {cell['arm_label']} "
                f"| {_fmt(warm[0]['context_prefill_seconds'], 3) if len(warm) > 0 else 'n/a'} "
                f"| {_fmt(warm[1]['context_prefill_seconds'], 3) if len(warm) > 1 else 'n/a'} "
                f"| {_fmt(entry['median'], 3) if entry else 'n/a'} |"
            )
        lines.append("")

    # Repeats whose spread exceeds 5% of the median, derived from the same repeats.
    lines.append("## Spread")
    lines.append("")
    wide: list[str] = []
    for payload in payloads:
        for cell in payload["cells"]:
            summary = cell.get("summary") or {}
            for key, label in (
                ("context_prefill_seconds", "context prefill"),
                ("decode_tokens_per_second", "decode tok/s"),
            ):
                entry = summary.get(key)
                if not entry or not entry["median"]:
                    continue
                relative = (entry["max"] - entry["min"]) / entry["median"]
                if relative > 0.05:
                    wide.append(
                        f"- {payload['model_repository_id']}, {cell['context_length_nominal']}, "
                        f"{cell['arm_label']}, {label}: median {entry['median']:.3f}, "
                        f"min {entry['min']:.3f}, max {entry['max']:.3f} "
                        f"({relative * 100:.0f}% of median)"
                    )
    lines.extend(wide if wide else ["- none: every cell's min-max spread is within 5% of its median"])
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append(
        "Generated by `kvbench/analysis/throughput/time_arms.py --table` from "
        "`results__<model>.json`; every raw repeat, warmups included, is in those files."
    )
    lines.append("")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "throughput_table.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[timing] table -> {path}")
    return path


def main() -> int:
    global ARMS
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help=f"one of {MODELS}")
    parser.add_argument("--table", action="store_true", help="rebuild throughput_table.md only")
    parser.add_argument("--arms", default=None,
                        help=f"comma list of arms to time (default: {','.join(ARMS)})")
    args = parser.parse_args()
    if args.arms:
        ARMS = args.arms.split(",")
    if args.table:
        build_table()
        return 0
    if args.model is None:
        parser.error("--model is required unless --table is given")
    run_model(args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
