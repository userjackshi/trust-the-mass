# Verification

Two separate things need proving about a compressor: that the cache it leaves behind is the
size it claims, in bytes the device holds, and that the code does what its description says.

## 1. Bytes, not ratios

A press that masks entries holds the cache it started with, and a press whose allocation is
realized as one rectangle holds the rectangle; both can report a compression ratio the device
does not hold. Memory here is the backing bytes of the realized cache, padding included: for the
capped press every layer holds exactly `base_s` tokens per KV head, and for the per-layer press
the widths differ and sum to `base_s * n_layers`. The paper's measurement is in Appendix D
(`kvbench/analysis/meter_cache_bytes.py` replays the contexts).

## 2. Tests

* `tests/test_perlayer_masks.py`: 66 CPU tests for the mask facility, covering the defect (an
  unpatched ragged multi-token question prefill crashes), the repair (patched prefill plus 8
  greedy tokens is token-identical to the sequential single-token reference over 5 seeds and 2
  ragged patterns, on Llama and Qwen3, in both call conventions), the eager path, inertness on
  uniform caches, teardown, a sabotage check (a wrong mask measurably diverges) and the guard rails
  (sliding-window layers and padded 2D masks are refused).
* `tests/test_allocation.py`: 11 CPU tests. A pure stdlib reference (`floor_only_reference`,
  `perlayer_rectangle_reference`) and the tensor path the press runs (`floor_only_allocate`,
  `perlayer_rectangle_allocate`) implement the rule separately and must agree exactly; plus
  budget exactness of the capped walk, floor containment in every form including a fully tied
  score field, the uncapped walk as one global threshold, per-layer rectangle exactness,
  realization as a sorted superset, determinism.

```
python -m pytest tests -q      # torch, pytest, transformers; no GPU, no kvpress, no model
```

Not covered here: end-to-end quality (the paper's tables), the reconstruction-rank path (it
resolves a real tokenizer; kvbench checks it on real checkpoints), and a full generation-time
eviction (the engine host is `kvbench/engine/`).

## 3. Re-verify the budget on your own model

For the capped press every layer must hold exactly `base_s` tokens per KV head; for the
per-layer press the widths may differ and must sum to `base_s * n_layers`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from contourkv import ContourKVPress

MODEL = "<your-hf-model-id>"
BUDGET = 128

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="sdpa").eval()

ids = tokenizer(open("some_long_document.txt").read(), return_tensors="pt").input_ids
prompt_tokens = int(ids.shape[-1])

press = ContourKVPress(kept_tokens_per_kv_head=BUDGET, rectangle_cap=True)
press.compression_ratio = 1.0 - (BUDGET + 0.5) / prompt_tokens   # the pipeline's trigger only

cache = DynamicCache()
with torch.no_grad(), press(model):   # no_grad outside the press: the press finishes its work on exit
    model(input_ids=ids.to(model.device), past_key_values=cache, use_cache=True)

widths = [int(layer.keys.shape[-2]) for layer in cache.layers]
bytes_held = sum(
    layer.keys.numel() * layer.keys.element_size()
    + layer.values.numel() * layer.values.element_size()
    for layer in cache.layers
)
print("prompt tokens    :", prompt_tokens)
print("per-layer widths :", widths)
print("realized bytes   :", bytes_held)
assert all(w == BUDGET for w in widths), "capped press must realize exactly base_s per layer"
```

Measure the document cache after compression and before the question is prefilled; charge the
padding (`keys.shape[-2]` is the realized rectangle); compare against an arm that enforces its
budget at the same budget (SnapKV at the same `kept_tokens_per_kv_head` is the
uniform-eviction point). For the per-layer press construct
`ContourKVPress(kept_tokens_per_kv_head=BUDGET, per_layer=True, score_source="window")`,
assert `sum(widths) == BUDGET * len(widths)`, and run any later multi-token forward inside
`contourkv.perlayer_question_masks`.
