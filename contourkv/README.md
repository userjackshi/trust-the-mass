<h1 align="center">ContourKV</h1>

<p align="center"><strong>Training-free KV-cache eviction from a recency window and one global rank</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.25230"><img src="https://img.shields.io/badge/Paper-arxiv-b31b1b.svg" alt="Paper" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="Apache-2.0 license" /></a>
</p>

ContourKV keeps a recency window in every (layer, KV-head) cell and fills the rest of the budget with the highest-ranked keys across all cells. With `rectangle_cap=True`, every head keeps exactly its budget. It is the eviction rule evaluated in [Trust the Mass](https://arxiv.org/abs/2608.25230).

## Method

Let $s$ be the per-head budget (`kept_tokens_per_kv_head`). Each cell keeps its last $w = \max(1, \min(32, \lfloor s/2 \rfloor))$ positions plus every other key whose score $r$ clears a global threshold $\tau$, set so that the cache averages $s$ entries per cell. $r$ is KVzip's context-reconstruction score, which also keeps KVzip's attention sinks, or SnapKV's observation-window score. With `rectangle_cap=True`, every head keeps exactly $s$ entries in every layer.

## Installation

```bash
pip install -e .            # allocator, engine rule and mask code (torch only)
pip install -e ".[press]"   # adds kvpress and transformers for the press
```

## Usage

```python
from contourkv import ContourKVPress

press = ContourKVPress(kept_tokens_per_kv_head=128, rectangle_cap=True)
press.compression_ratio = 1.0 - (128 + 0.5) / prompt_tokens   # kvpress runs a press from its compression ratio
answer = pipe(context, question=question, press=press)["answer"]   # kvpress "kv-press-text-generation" pipeline
```

[`examples/press_quickstart.py`](examples/press_quickstart.py) is a complete script, including the per-layer form.

## Forms

| Paper row | Construction | Identifier | Score | Memory |
|---|---|---|---|---|
| budget enforced | `ContourKVPress(kept_tokens_per_kv_head=s, rectangle_cap=True)` | `contourkv-enforced-v1` | reconstruction | exactly $s$ per head |
| budget not enforced | `ContourKVPress(kept_tokens_per_kv_head=s)` | `contourkv-v1` | reconstruction | padded to the widest cell |
| retrieval | `ContourKVEngineRule(kept_tokens=s)` in a host engine | `contourkv-engine-v1` | window | one width per layer |
| per-layer reallocation | `ContourKVPress(kept_tokens_per_kv_head=s, per_layer=True)` | `contourkv-perlayer-v1` | window | one width per layer, same total |

Start from the first row. The per-layer form needs `contourkv.perlayer_question_masks` for the question prefill, and the engine rule ships with its host interface (`EvictionContext`) but not the engine. Knobs are in [docs/DESIGN.md](docs/DESIGN.md).

## Results

Wins, ties and losses against each baseline on RULER and LongBench (paper, Table 9):

| Baseline | Holds | Not enforced | Enforced |
|---|---|---|---|
| KVzip | full cache | 146/9/2 | 93/45/22 |
| ExpectedAttention | full cache | 142/15/0 | 61/80/19 |
| FastKVzip | full cache | 74/3/0 | 57/23/0 |
| SnapKV | budget | 137/19/1 | 56/91/13 |
| Compactor | budget | 136/20/1 | 24/96/40 |
| KVzap | budget | 76/2/1 | 38/28/14 |

## Tests

```bash
pip install -e ".[test]"
python -m pytest tests -q
```

The mask code is written against transformers 5.2.0; rerun the tests before changing that pin. [docs/VERIFICATION.md](docs/VERIFICATION.md) shows how to measure the cache memory on your own model.

## Provenance

`contourkv/press.py` is the press that ran the paper's RULER and LongBench rows (`kvbench/presses/contourkv.py`), and `ContourKVEngineRule` selects the same keys as the retrieval runs.

## Repository layout

- `contourkv/press.py`: `ContourKVPress`, the kvpress press
- `contourkv/engine_rule.py`: `ContourKVEngineRule`, the generation-time rule, and its host interface `EvictionContext`
- `contourkv/budget_shape.py`: turns a ragged per-cell budget into the per-head count that eviction keeps
- `contourkv/perlayer_masks.py`: question-prefill masks for caches that differ across layers
- `examples/`: a complete script with a kvpress pipeline
- `docs/`: design notes and memory measurement
- `tests/`: CPU tests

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

Released under the [Apache-2.0 license](LICENSE). The press subclasses kvpress's `KVzipPress`; kvpress is not vendored.
