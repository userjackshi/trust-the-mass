<h1 align="center">Trust the Mass</h1>

<p align="center"><strong>Forced Weights in KV-Cache Eviction</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.25230"><img src="https://img.shields.io/badge/Paper-arxiv-b31b1b.svg" alt="Paper" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="Apache-2.0 license" /></a>
</p>

Every deployed KV-cache-eviction rule and every top-k sparse-attention rule keeps a subset of the keys, discards the rest, and renormalizes the attention weights over the kept set. Identifying the exact best subset under that constraint, we find that keeping the largest weights is already near-optimal, since the best subset we find closes only a median 2 to 5% of the remaining gap to full attention. We evaluate deployed eviction methods in KVPress and find that methods with non-uniform per-head budgets apply attention masks over the full cache because dense cache tensors require equal length across heads. Truncating each head to the target budget lowers benchmark scores by 14 to 62 points, and computing token importance with the question in context accounts for 87.6 points in retrieval accuracy. We propose ContourKV, a training-free rule that applies KVzip's score under a physically enforced budget. It beats KVzip in 93 of 160 benchmark runs across RULER and LongBench while using 28 to 1078 times less memory, and ties Compactor, the strongest baseline at equal memory.

<p align="center">
  <img src="assets/overview.png" width="85%" alt="An attention row over ten tokens, and the same row after keeping the four largest weights and renormalizing them" />
</p>

## Highlights

### Top-k is near-optimal

The best subset we find removes only a small share of top-k's error, while deployed eviction rules sit far above it.

<p align="center">
  <img src="assets/topk_near_optimal.png" width="85%" alt="Share of top-k's error that the best subset removes at each budget, and error relative to the best subset for top-k and for deployed rules" />
</p>

### Masked is not freed

In kvpress, methods that give each head a different budget keep the whole KV cache.

<p align="center">
  <img src="assets/masked_not_freed.png" width="80%" alt="A KV cache with the same budget per head, gathered into k slots per head, next to head-wise budgets stored as a mask over the full cache" />
</p>

### Enforced budgets

With its budget enforced, ContourKV beats KVzip while holding far less memory, and roughly ties Compactor at equal memory.

<p align="center">
  <img src="assets/enforced_budget_wtl.png" width="85%" alt="Wins, ties and losses of budget-enforced ContourKV against KVzip, SnapKV and Compactor" />
</p>

## Installation

```bash
git clone https://github.com/userjackshi/trust-the-mass.git && cd trust-the-mass
pip install "torch==2.11.*" "transformers==5.12.1" numpy datasets scipy pytest   # measurement/
pip install -e "./contourkv[press,test]"                                         # contourkv/
```

Use a separate environment for each folder; kvbench pins its own (see [kvbench/README.md](kvbench/README.md)).

## Quick check

```bash
(cd measurement && python -m pytest -q proof_checks code/tests)
python -B -m pytest -q -c kvbench/pytest.ini kvbench/tests
python -m pytest -q contourkv/tests
```

## Measurement (§2)

[measurement/RUNS.md](measurement/RUNS.md) lists every run and the result it reproduces.

```bash
cd measurement
python code/measure_heads.py --model <model> --revision <revision> --n-examples 20 --group-eval --gzip-out --out runs/heads20_<tag>
python code/audit_selectors.py --model <model> --revision <revision> --out runs/selectors_<tag>
python code/ceiling.py                          # top-k vs the best subset
python code/analyze_selectors.py --runs <runs>  # deployed selectors
python code/fig_ceiling.py --compact            # Fig. 1
```

## Benchmark (§3)

Each paper cell is one config under `kvbench/configs/`. [kvbench/README.md](kvbench/README.md) covers setup, SLURM and CompressKV.

```bash
python -B -m kvbench.runner.datasets
cell=ruler/llama-3.1-8b-instruct/snapkv__s128__len4096   # <benchmark>/<model>/<cell>
configs=$PWD/run-configs
python -B -m kvbench.launchers.materialize --experiment kvbench/configs/$cell.json \
  --backend-identifier launcher-harness-v1 --results-store-uri file://$KVBENCH_RUNS --out $configs/$cell.json
python -B -m kvbench.launchers.core --run-config $configs/$cell.json --result-dir $KVBENCH_RUNS/$cell
```

## ContourKV

```python
from contourkv import ContourKVPress

press = ContourKVPress(kept_tokens_per_kv_head=128, rectangle_cap=True)   # exactly k entries per head
```

See [contourkv/README.md](contourkv/README.md) for the full pipeline call.

## Repository layout

- `measurement/`: best-subset search, deployed-selector audit, figures and the App. A proof checks
- `kvbench/`: the benchmark harness, its configs and the table scripts
- `contourkv/`: ContourKV as a standalone package
- `assets/`: README figures

## Citation

```bibtex
@article{shi2026trustthemass,
  title   = {Trust the Mass: Forced Weights in {KV}-Cache Eviction},
  author  = {Shi, Jack and Gu, Jerry},
  journal = {arXiv preprint arXiv:2608.25230},
  year    = {2026}
}
```

Released under the [Apache-2.0 license](LICENSE); third-party notices are in [NOTICE](NOTICE).
