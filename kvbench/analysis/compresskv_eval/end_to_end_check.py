"""End-to-end check of the CompressKV press: does a cache that differs across layers run
through the benchmark pipeline?

Not a scoring run: it reads no benchmark answer, computes no score and writes no prediction.
It runs the sequence the benchmark pipeline performs around a compressed cache, on a real
checkpoint, and checks that it completes:

  1. build the press through the factory from one of the CompressKV cells
     (registry_id -> constructor map, then the press binder),
  2. compress a real RULER context with it (the pipeline's single-shot context prefill),
  3. prefill a short question as a SEPARATE multi-token forward inside
     runner/perlayer_masks.perlayer_question_masks -- the scope the press asks for by
     declaring requires_perlayer_masks -- and decode a few greedy tokens,
  4. report the per-layer cache widths, the mask-scope statistics (which show the per-layer
     masks were actually rebuilt), and the realized token total against s * n_layers.

ContourKVPerLayer runs caches that differ across layers through the same scope; this check
covers the shapes CompressKV's layer budgets produce.

    (GPU, from the repository root, KVBENCH_* and KVBENCH_COMPRESSKV_SRC set)
    PYTHONPATH=. python -B kvbench/analysis/compresskv_eval/end_to_end_check.py \
        --model llama-3.1-8b-instruct
Writes results/end_to_end__<model>.json next to this file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
TREE = Path(os.environ.get("KVBENCH_TREE", _HERE.parents[2]))
KVPRESS_SRC = Path(os.environ.get("KVBENCH_KVPRESS_SOURCE", TREE.parent / "kvpress-src"))
DATA_ROOT = Path(os.environ.get("KVBENCH_DATA_ROOT", TREE / "data"))
OUT = _HERE / "results"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--budgets", default="32,128")
    args = parser.parse_args()

    sys.path.insert(0, str(TREE))
    import pandas as pd

    from kvbench.runner.binding import load_binding
    from kvbench.runner.environment import resolve_operational
    from kvbench.runner.factories import (
        make_pipeline_factory,
        make_press_binder,
        make_press_factory,
    )
    from kvbench.runner.harness import verify_harness_source
    from kvbench.runner.harness_backend import perlayer_mask_scope
    from kvbench.runner.perlayer_masks import perlayer_question_masks  # noqa: F401 (the scope used below)

    operational = resolve_operational()
    source = verify_harness_source(KVPRESS_SRC)
    press_factory = make_press_factory(source)
    pipeline_factory = make_pipeline_factory(operational)

    frame = pd.read_parquet(DATA_ROOT / "ruler" / "4096" / "test-00000-of-00001.parquet")
    row = frame.iloc[0]
    context, question = str(row["context"]), str(row["question"])

    records = []
    pipe = None
    for budget in [int(b) for b in args.budgets.split(",")]:
        stem = f"compresskv_port__s{budget}__len4096.json"
        cfg = {
            "experiment": json.loads(
                (TREE / "kvbench/configs/ruler" / args.model / stem).read_text()
            )
        }
        if pipe is None:
            pipe = pipeline_factory(cfg)
        press = press_factory(cfg)
        binder = make_press_binder(
            load_binding(cfg["experiment"]["budget"]["translation_rule_id"])
        )
        binder(cfg, press, context, pipe.tokenizer)
        with torch.no_grad(), perlayer_mask_scope(pipe, press) as stats:
            output = pipe(
                context,
                questions=[question],
                answer_prefix="",
                press=press,
                max_new_tokens=8,
            )
        widths = press.budget_record["per_layer_budget"]
        records.append(
            {
                "model": args.model,
                "budget_s": budget,
                "identifier": press.identifier,
                "requires_perlayer_masks": bool(press.requires_perlayer_masks),
                "per_layer_budget": widths,
                "per_layer_budget_sum": int(sum(widths)),
                "uniform_eviction_tokens": int(budget * len(widths)),
                "ragged_across_layers": len(set(widths)) > 1,
                "mask_scope_forwards": int(stats.forwards),
                "mask_scope_replaced": int(stats.replaced),
                "mask_scope_decode_replaced": int(stats.decode_replaced),
                "mask_scope_passthrough": int(stats.passthrough),
                "mask_scope_saw_ragged": bool(stats.saw_ragged),
                "generated_token_count": len(
                    pipe.tokenizer.encode(output["answers"][0], add_special_tokens=False)
                ),
                "calibration": press.calibration_record,
            }
        )
        print(json.dumps(records[-1], sort_keys=True), flush=True)
        del press
        torch.cuda.empty_cache()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"end_to_end__{args.model}.json"
    path.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"results -> {path}")
    print("NO score was computed and no prediction was persisted.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
