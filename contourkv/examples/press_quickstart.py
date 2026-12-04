"""Minimal runnable example: the ContourKV capped press on a small Hugging Face model.

Run it yourself; it is not executed for you, because it downloads a checkpoint.

    python examples/press_quickstart.py --model Qwen/Qwen2.5-0.5B-Instruct --budget 128

What it shows

  1. Building the budget-enforced press (``rectangle_cap=True``), which is the form whose
     realized bytes sit at the uniform-eviction point by construction.
  2. The budget translation a host must perform. The press allocates by an absolute per-head
     budget ``kept_tokens_per_kv_head``, while the kvpress pipeline triggers a press by
     ``compression_ratio``. Both must be set, and the ratio is a per-context quantity.
  3. Reading what the press reports about itself: its identifier, its per-head budget, the
     bound ratio, and whether it needs the per-layer mask scope.
  4. The per-layer form, which ranks by the window score and needs the strict per-layer mask
     scope around any forward that meets the compressed cache.

Requirements: ``kvpress`` and ``transformers`` (see README.md for the validated pins), plus a
checkpoint the pinned kvpress supports. The reconstruction rank runs a context reconstruction
repeat pass, which the paper measured at 8.7x to 13.6x a dense prefill on Llama-3.1-8B and
Qwen2.5-7B at 4,096 and 16,384 tokens; that cost is inherited from the KVzip-class score and is
not specific to ContourKV. Pass ``--score window`` to run the repeat-pass-free rank instead.
"""

from __future__ import annotations

import argparse
import sys

_IMPORT_HELP = (
    "This example needs kvpress, transformers and torch installed in the same environment,\n"
    "and the contourkv package importable. From the folder that contains the package:\n"
    "    pip install torch transformers kvpress\n"
    "    PYTHONPATH=. python examples/press_quickstart.py --model <hf-model-id>\n"
    "The allocator, the engine rule and the mask facility import torch alone; only this\n"
    "example and the reading-time press need kvpress."
)

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    import kvpress  # noqa: F401  (registers the kv-press-text-generation pipeline)
except ImportError as exc:  # pragma: no cover - environment guard
    print(f"missing dependency: {exc}\n\n{_IMPORT_HELP}", file=sys.stderr)
    raise SystemExit(1)

try:
    from contourkv import ContourKVPress, perlayer_question_masks
except ImportError as exc:  # pragma: no cover - environment guard
    print(f"cannot import contourkv: {exc}\n\n{_IMPORT_HELP}", file=sys.stderr)
    raise SystemExit(1)

if ContourKVPress is None:  # pragma: no cover - environment guard
    print(
        "contourkv imported, but the reading-time press is unavailable because kvpress is not\n"
        "installed in this environment.\n\n" + _IMPORT_HELP,
        file=sys.stderr,
    )
    raise SystemExit(1)


CONTEXT = (
    "The maintenance log for pump station 7 records the following. On 3 March the seal was "
    "replaced. On 11 March the impeller was rebalanced. The calibration constant for the flow "
    "meter was set to 0.834 on 12 March and has not changed since. On 20 March the controller "
    "firmware was updated. On 2 April the inlet strainer was cleaned. "
) * 40
QUESTION = "What is the calibration constant for the flow meter?"


def compression_ratio_for(kept_per_head: int, prompt_tokens: int) -> float:
    """The budget translation the paper uses, so the pipeline's own truncation lands exactly
    on ``kept_per_head``: ratio = 1 - (kept + 0.5) / prompt_tokens. The pinned kvpress scorer
    keeps int(prompt * (1 - ratio)) tokens, and the half token is what makes that integer land
    on the budget for every prompt longer than the budget.

    The ratio matters for one reason only: it is what makes the pipeline decide a press should
    run at all. The kept set itself comes from ``kept_tokens_per_kv_head``.
    """
    if prompt_tokens <= kept_per_head:
        raise ValueError(
            f"prompt_tokens ({prompt_tokens}) must exceed kept_per_head ({kept_per_head}); "
            "a budget at or above the prompt length is a keep-all run, not a compression"
        )
    return 1.0 - (kept_per_head + 0.5) / prompt_tokens


def build_press(
    budget: int,
    prompt_tokens: int,
    *,
    per_layer: bool = False,
    score_source: str = "reconstruction",
):
    """The budget-enforced press, or the per-layer realization at the same byte total.

    ``score_source`` is ``"reconstruction"`` (KVzip's score, the form the paper's benchmark
    tables ran) or ``"window"`` (SnapKV's score, no repeat pass). The per-layer form always
    ranks by the window score, so ``score_source`` applies to the enforced form only.
    """
    if per_layer:
        press = ContourKVPress(kept_tokens_per_kv_head=budget, per_layer=True)
    else:
        press = ContourKVPress(
            kept_tokens_per_kv_head=budget,
            rectangle_cap=True,      # realized bytes at the uniform-eviction point
            score_source=score_source,
        )
    press.compression_ratio = compression_ratio_for(budget, prompt_tokens)
    return press


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="any checkpoint the pinned kvpress supports (Llama, Qwen2, Qwen3 families).",
    )
    parser.add_argument("--budget", type=int, default=128, help="kept tokens per KV head.")
    parser.add_argument(
        "--per-layer",
        action="store_true",
        help="run the per-layer realization inside the strict mask scope.",
    )
    parser.add_argument(
        "--score",
        choices=("reconstruction", "window"),
        default=None,
        help="importance score of the enforced form: KVzip's reconstruction score (default) "
        "or SnapKV's window score (runs no repeat pass). --per-layer always uses the window "
        "score.",
    )
    args = parser.parse_args()
    if args.per_layer and args.score == "reconstruction":
        parser.error("--per-layer ranks by the window score only")
    score_source = args.score or "reconstruction"

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt_tokens = int(tokenizer(CONTEXT, return_tensors="pt").input_ids.shape[-1])
    press = build_press(
        args.budget, prompt_tokens, per_layer=args.per_layer, score_source=score_source
    )

    print(f"model                : {args.model}")
    print(f"prompt tokens        : {prompt_tokens}")
    print(f"identifier           : {press.identifier}")
    print(f"kept per KV head     : {press.kept_tokens_per_kv_head}")
    print(f"compression ratio    : {press.compression_ratio:.6f}")
    print(f"per-layer masks      : {press.requires_perlayer_masks}")

    # Built the way the paper's runs built it: model and tokenizer explicitly, then the pipeline
    # over both. The attention implementation is sdpa, which is what a compressed cache needs
    # at decode time.
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="sdpa",
    ).eval()
    pipe = pipeline(
        "kv-press-text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1,
    )

    # A press that declares requires_perlayer_masks realizes a cache that is ragged across
    # layers, and the question prefill must run inside the strict scope or it crashes on the
    # single shared causal mask. The declaration is read method-blindly, which is how a host
    # stays free of any per-method special casing.
    if getattr(press, "requires_perlayer_masks", False):
        with perlayer_question_masks(pipe.model, mode="strict") as stats:
            answer = pipe(CONTEXT, question=QUESTION, press=press)["answer"]
        print(f"mask scope           : {stats.replaced} rewrites, ragged={stats.saw_ragged}")
    else:
        answer = pipe(CONTEXT, question=QUESTION, press=press)["answer"]

    print(f"answer               : {answer.strip()[:200]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
