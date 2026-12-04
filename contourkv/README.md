<h1 align="center">ContourKV</h1>

<p align="center"><strong>Training-free KV-cache eviction from a recency window and one global rank</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.25230"><img src="https://img.shields.io/badge/Paper-arxiv-b31b1b.svg" alt="Paper" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="Apache-2.0 license" /></a>
</p>

ContourKV keeps a recency window in every (layer, KV-head) cell and spends the rest of the budget on the highest-ranked keys across all cells, under one importance score and one global threshold; `rectangle_cap=True` enforces the budget instead, so every head keeps exactly its share. It is the eviction rule evaluated in [Trust the Mass](https://arxiv.org/abs/2608.25230) (Shi and Gu, 2026).

## Method

Here $s$ is the per-head budget, `kept_tokens_per_kv_head` (the $k$ of the top-level README). Each cell keeps its last $w = \max(1, \min(32, \lfloor s/2 \rfloor))$ positions plus every other key whose score $r$ clears a threshold $\tau$, set so that the cache averages $s$ entries per cell. $r$ is KVzip's context-reconstruction score or SnapKV's observation-window score. With the reconstruction score, every cell also keeps KVzipPress's attention sinks (the first context positions, four at most, which KVzip scores 1.0) on top of its recency window. With `rectangle_cap=True`, every head keeps exactly $s$ entries in every layer, so realized bytes equal SnapKV's at the same budget.

## Installation

```bash
pip install -e .            # allocator, engine rule, mask code: torch only
pip install -e ".[press]"   # adds kvpress==0.5.4 and transformers==5.2.0 for the press
```

## Usage

```python
from contourkv import ContourKVPress

press = ContourKVPress(kept_tokens_per_kv_head=128, rectangle_cap=True)
# kvpress decides whether a press runs from compression_ratio; the kept set comes from the budget.
press.compression_ratio = 1.0 - (128 + 0.5) / prompt_tokens
answer = pipe(context, question=question, press=press)["answer"]   # kvpress "kv-press-text-generation" pipeline
```

[`examples/press_quickstart.py`](examples/press_quickstart.py) is a complete script, including the per-layer form.

## Forms

| Paper row | Construction | Identifier | Score | Realized memory |
|---|---|---|---|---|
| budget enforced (benchmark setting) | `ContourKVPress(kept_tokens_per_kv_head=s, rectangle_cap=True)` | `contourkv-enforced-v1` | reconstruction | exactly $s$ per head, every layer |
| budget not enforced | `ContourKVPress(kept_tokens_per_kv_head=s)` | `contourkv-v1` | reconstruction | one rectangle at the widest cell; $3.5$ to $84\%$ of dense |
| budget enforced (retrieval setting) | `ContourKVEngineRule(kept_tokens=s)` in a host engine | `contourkv-engine-v1` | window | one rectangle per layer; $0.6\times$ to $1.5\times$ SnapKV |
| equal-memory reallocation by the window score | `ContourKVPress(kept_tokens_per_kv_head=s, per_layer=True)` | `contourkv-perlayer-v1` | window | one rectangle per layer, summing to $s \times$ layers |

Start from the first row. The per-layer form needs `contourkv.perlayer_question_masks` for the question prefill, and the engine rule ships with its host interface (`EvictionContext`) but without the engine. Knobs: [docs/DESIGN.md](docs/DESIGN.md).

## Results

Win/tie/loss over paired conditions on Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Qwen3-8B and Qwen3-14B, RULER and LongBench, 4,096 to 32,768 tokens (paper, Table 9).

| Opponent | Holds | Not enforced | Enforced |
|---|---|---|---|
| KVzip | full cache | 146/9/2 | 93/45/22 |
| ExpectedAttention | full cache | 142/15/0 | 61/80/19 |
| FastKVzip | full cache | 74/3/0 | 57/23/0 |
| SnapKV | budget | 137/19/1 | 56/91/13 |
| Compactor | budget | 136/20/1 | 24/96/40 |
| KVzap | budget | 76/2/1 | 38/28/14 |

Enforcing the budget on the same ranking costs $14.1$ (LongBench, $s=32$) to $62.2$ (RULER, $s=128$) points, and the reconstruction score costs $8.7$ to $13.6\times$ a dense prefill (Llama-3.1-8B and Qwen2.5-7B at 4,096 and 16,384 tokens). Retrieval results are in the paper, Appendix D.

## Tests

```bash
pip install -e ".[test]"
python -m pytest tests -q      # 77 CPU tests: 66 mask, 11 allocation; no GPU, no model
```

To measure realized cache bytes on your own model, see [docs/VERIFICATION.md](docs/VERIFICATION.md).

## Requirements

Validated with `kvpress` 0.5.4, `transformers` 5.2.0, `torch` 2.11.0 (cu126), `accelerate` 1.14.0 and Python 3.12. The mask code depends on the causal-mask construction of `transformers` 5.2.0; re-run the mask tests before changing that pin. Without `kvpress`, `contourkv` still imports and `ContourKVPress` is `None`.

## Provenance

`contourkv/press.py` has the same code as `kvbench/presses/contourkv.py`, which ran every ContourKV row on RULER and LongBench (one import path differs). The retrieval rows ran `kvbench/presses/contourkv_engine.py`; `ContourKVEngineRule` in `contourkv/engine_rule.py` is the same rule without that file's two document-boundary controls, and selects the same keys.

## Repository layout

- `contourkv/press.py`: `ContourKVPress`, the kvpress press (the three press forms above)
- `contourkv/engine_rule.py`: `ContourKVEngineRule`, the generation-time rule, and its host interface `EvictionContext`
- `contourkv/budget_shape.py`: turns a ragged per-cell budget into the uniform per-head count that physical eviction keeps
- `contourkv/perlayer_masks.py`: question-prefill masks for caches that are ragged across layers
- `examples/press_quickstart.py`: a complete script with a kvpress pipeline
- `docs/`: `DESIGN.md` (knobs and the per-layer walk), `VERIFICATION.md` (measuring realized cache bytes)
- `tests/`: the 77 CPU tests

## Citation

```bibtex
@article{shi2026trustthemass,
  title   = {Trust the Mass: Forced Weights in {KV}-Cache Eviction},
  author  = {Shi, Jack and Gu, Jerry},
  journal = {arXiv preprint arXiv:2608.25230},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.25230}
}
```

Released under the [Apache-2.0 license](LICENSE). The press subclasses `kvpress`'s `KVzipPress`; `kvpress` is a separate NVIDIA project under Apache-2.0 and is not vendored.
