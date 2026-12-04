# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: meter_context replays the context prefill of kvpress pipeline.py
# KVPressTextGenerationPipeline._forward. See NOTICE.
"""Measure the cache bytes that RULER and LongBench cells realize.

Replays the cells' own contexts, prefill only, through the same construction path the
launcher uses (factories, budget binding, the pinned pipeline's preprocessing and prefill),
and records the per-layer KV bytes of every method and of the dense cache. Reads no outcome
metric; writes one JSONL row per (condition, method, context).

Run from the repository root on one GPU, with the usual KVBENCH_* variables set:
    PYTHONPATH=. python -B kvbench/analysis/meter_cache_bytes.py --model qwen3-8b
Writes cache_bytes/<model>.jsonl next to this file; benchmark_bytes.py turns those files
into out/benchmark_bytes.csv.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import time
from pathlib import Path

import torch
from transformers import DynamicCache

from kvbench.runner.environment import resolve_operational
from kvbench.runner.factories import (
    make_dataset_loader,
    make_pipeline_factory,
    make_press_binder,
    make_press_factory,
)
from kvbench.runner.binding import load_binding
from kvbench.runner.harness import verify_harness_source
from kvbench.runner.harness_backend import HarnessRunBackend

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
TREE = Path(os.environ.get("KVBENCH_TREE", _REPO))
KVPRESS_SRC = Path(os.environ.get("KVBENCH_KVPRESS_SOURCE", _REPO.parent / "kvpress-src"))
OUT_DIR = _HERE / "cache_bytes"

DEFAULT_ARMS = ["contourkv", "snapkv", "kvzip", "compactor"]
RULER_LENGTHS = [4096, 8192, 16384, 32768]
LB_SETS = ["narrativeqa", "gov_report", "trec"]
BUDGETS = [32, 128]


def cache_layer_sizes(cache) -> list[dict]:
    """Per-layer key/value shapes and bytes, tolerant of DynamicCache layouts."""
    layers = []
    if hasattr(cache, "layers") and cache.layers:
        pairs = [(l.keys, l.values) for l in cache.layers]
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


def meter_context(pipe, press, context: str) -> dict:
    tok = pipe.tokenizer
    max_ctx = min(tok.model_max_length, int(1e10))
    inputs = pipe.preprocess(context, questions=[""], answer_prefix="", max_context_length=max_ctx)
    context_ids = inputs["context_ids"].to(pipe.model.device)
    cache = DynamicCache()
    manager = press(pipe.model) if press is not None else contextlib.nullcontext()
    t0 = time.time()
    with torch.no_grad(), manager:
        pipe.model.model(input_ids=context_ids, past_key_values=cache)
    torch.cuda.synchronize()
    layers = cache_layer_sizes(cache)
    record = {
        "context_tokens": int(context_ids.shape[1]),
        "layers": layers,
        "total_bytes": sum(l["key_bytes"] + l["value_bytes"] for l in layers),
        "tokens_per_layer": [l["tokens"] for l in layers],
        "prefill_seconds": round(time.time() - t0, 2),
    }
    del cache, context_ids
    gc.collect()
    torch.cuda.empty_cache()
    return record


def committed_experiment(bench: str, model: str, stem: str) -> dict:
    path = TREE / "kvbench/configs" / bench / model / f"{stem}.json"
    return {"experiment": json.loads(path.read_text())}


def contexts_for(loader, cfg, bench: str) -> list[str]:
    frame = loader(cfg)
    frame = HarnessRunBackend._restrict_tasks(frame, cfg["experiment"]["benchmark"])
    frame = HarnessRunBackend._apply_sampling(frame, cfg["experiment"]["benchmark"])
    if bench == "ruler":
        rows = frame.groupby("task", sort=True, group_keys=False).head(1)
    else:
        rows = frame.head(5)
    seen, out = set(), []
    for _, row in rows.iterrows():
        if row["context"] not in seen:
            seen.add(row["context"])
            out.append((str(row["task"]), row["context"]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--quick", action="store_true",
                        help="two contexts of RULER at 4,096 tokens, s=32 only")
    parser.add_argument("--arms", default=None,
                        help="comma-separated registry ids; default contourkv,snapkv,kvzip,compactor")
    parser.add_argument("--tree", default=None,
                        help="repository root whose kvbench/configs define the cells")
    parser.add_argument("--tag", default="", help="output filename suffix")
    args = parser.parse_args()
    global TREE
    if args.tree:
        TREE = Path(args.tree)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"__{args.tag}" if args.tag else ("__quick" if args.quick else "")
    out_path = OUT_DIR / f"{args.model}{suffix}.jsonl"
    sink = out_path.open("w")

    operational = resolve_operational()
    source = verify_harness_source(KVPRESS_SRC)
    press_factory = make_press_factory(source)
    loader = make_dataset_loader(operational.data_root)
    pipeline_factory = make_pipeline_factory(operational)

    conditions: list[tuple[str, str]] = []  # (bench, stem-suffix)
    arm_list = args.arms.split(",") if args.arms else DEFAULT_ARMS
    if args.quick:
        conditions = [("ruler", "len4096")]
        arms, budgets = (arm_list if args.arms else ["snapkv", "contourkv"]), [32]
        n_ctx_cap = 2
    else:
        conditions = [("ruler", f"len{n}") for n in RULER_LENGTHS] + [
            ("longbench", s) for s in LB_SETS
        ]
        arms, budgets = arm_list, BUDGETS
        n_ctx_cap = None

    pipe = None
    binder_cache: dict[str, object] = {}
    for bench, suffix in conditions:
        base_stem = f"snapkv__s32__{suffix}"
        cfg_any = committed_experiment(bench, args.model, base_stem)
        if pipe is None:
            print(f"[cache bytes] loading model via pipeline factory ({args.model})", flush=True)
            pipe = pipeline_factory(cfg_any)
        ctxs = contexts_for(loader, cfg_any, bench)
        if n_ctx_cap:
            ctxs = ctxs[:n_ctx_cap]
        print(f"[cache bytes] {bench}/{suffix}: {len(ctxs)} contexts", flush=True)
        for ci, (task, context) in enumerate(ctxs):
            dense = meter_context(pipe, None, context)
            sink.write(json.dumps({
                "model": args.model, "bench": bench, "condition": suffix,
                "task": task, "context_index": ci, "budget": None,
                "method": "dense", **dense}) + "\n")
            sink.flush()
            for budget in budgets:
                for arm in arms:
                    stem = f"{arm}__s{budget}__{suffix}"
                    cfg_path = TREE / "kvbench/configs" / bench / args.model / f"{stem}.json"
                    if not cfg_path.is_file():
                        continue  # no cell for this method and model
                    cfg = committed_experiment(bench, args.model, stem)
                    press = press_factory(cfg)
                    rule_id = cfg["experiment"]["budget"]["translation_rule_id"]
                    if rule_id not in binder_cache:
                        binder_cache[rule_id] = make_press_binder(load_binding(rule_id))
                    binder_cache[rule_id](cfg, press, context, pipe.tokenizer)
                    rec = meter_context(pipe, press, context)
                    ratio = getattr(press, "compression_ratio", None)
                    sink.write(json.dumps({
                        "model": args.model, "bench": bench, "condition": suffix,
                        "task": task, "context_index": ci, "budget": budget,
                        "method": arm, "bound_compression_ratio": ratio,
                        "dense_total_bytes": dense["total_bytes"], **rec}) + "\n")
                    sink.flush()
                    del press
                    gc.collect()
                    torch.cuda.empty_cache()
    sink.close()
    print(f"[cache bytes] DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
