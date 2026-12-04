<h1 align="center">Trust the Mass</h1>

<p align="center"><strong>Forced Weights in KV-Cache Eviction</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.25230"><img src="https://img.shields.io/badge/Paper-arxiv-b31b1b.svg" alt="Paper" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="Apache-2.0 license" /></a>
</p>

Evicting tokens from the KV cache renormalizes attention over the tokens that remain, so an eviction rule only chooses which tokens to keep. For each query, keeping the k tokens with the largest attention weights is near-optimal, so reported gaps between eviction methods also reflect how well they predict future attention, memory that is masked but never freed, whether the question was visible when tokens were scored, and compute. This repository contains the measurement code, the benchmark harness, and ContourKV.

<p align="center">
  <img src="assets/overview.png" width="85%" alt="An attention row over ten tokens, and the same row after keeping the four largest weights and renormalizing them" />
</p>

## Highlights

### Top-k is near-optimal

The best subset of the same size removes a median of only 2–5% of top-k's error (a lower bound, over 220,656 attention rows per budget from eight models), while deployed eviction rules reach a median 1.4–2.0× the best subset's error (k = 8, three of four main models).

<p align="center">
  <img src="assets/topk_near_optimal.png" width="85%" alt="Share of top-k's error that the best subset removes at k = 4, 8, 16 and 32, and error relative to the best subset for top-k and for deployed rules at k = 8" />
</p>

### Masked is not freed

kvpress stores head-wise budgets as a mask, so KVzip, Ada-KV, DuoAttention, ExpectedAttention and FastKVzip keep 100% of the KV cache, against 0.09–3.6% for methods with the same budget per head.

<p align="center">
  <img src="assets/masked_not_freed.png" width="80%" alt="A KV cache with the same budget per head, gathered into k slots per head, next to head-wise budgets stored as a mask over the full cache" />
</p>

### Enforced budgets

With its budget enforced, ContourKV beats KVzip in 93 of 160 RULER and LongBench runs while holding 28–1078× less KV cache than KVzip in kvpress, and roughly ties Compactor at equal memory.

<p align="center">
  <img src="assets/enforced_budget_wtl.png" width="85%" alt="Wins, ties and losses of budget-enforced ContourKV against KVzip (93, 45, 22), SnapKV (56, 91, 13) and Compactor (24, 96, 40)" />
</p>

## Contents

| Folder | Reproduces | Compute |
|---|---|---|
| [`measurement/`](measurement/) | §2, App. A–C, E: top-k vs the best subset on frozen attention rows, and deployed selectors | one 80 GB GPU per model to capture; CPU to analyze |
| [`kvbench/`](kvbench/) | §3, App. D: RULER, LongBench and needle retrieval with measured KV-cache bytes, win/tie/loss tables | ~600 GPU-hours to rerun every cell; CPU for the checks |
| [`contourkv/`](contourkv/) | ContourKV as a pip-installable kvpress press | CPU tests; GPU to use |

No run outputs or result tables are included; the commands below regenerate them, except the RULER cells at 32,768 tokens (see [Benchmark](#benchmark-3)).

## Installation

```bash
git clone https://github.com/userjackshi/trust-the-mass.git && cd trust-the-mass
pip install "torch==2.11.*" "transformers==5.12.1" numpy datasets scipy pytest   # measurement/ (add pyscipopt for the full-key solver)
pip install -e "./contourkv[press,test]"                     # contourkv/
```

Use one environment per folder: contourkv and kvbench pin transformers 5.2.0, and kvbench pins its full environment (Linux x86_64, CUDA 12.6, Python 3.12.6; see [kvbench/README.md](kvbench/README.md#installation)). Llama and Gemma checkpoints are gated, so run `hf auth login` first.

## Quick check

Each suite runs on CPU, in its folder's environment, in a few minutes:

```bash
(cd measurement && python -m pytest -q proof_checks code/tests)
python -B -m pytest -q -c kvbench/pytest.ini kvbench/tests
python -m pytest -q contourkv/tests
```

## Measurement (§2)

Capture attention rows on a GPU, then analyze on CPU. [measurement/RUNS.md](measurement/RUNS.md) lists every run with its pinned model revision and the paper item each output reproduces.

```bash
cd measurement
python code/measure_heads.py --model <model> --revision <revision> --n-examples 20 --group-eval --gzip-out --out runs/heads20_<tag>
python code/audit_selectors.py --model <model> --revision <revision> --out runs/selectors_<tag>
python code/ceiling.py                          # top-k vs the best subset (Fig. 1)
python code/analyze_selectors.py --runs <runs>  # deployed selectors
python code/fig_ceiling.py --compact            # Fig. 1
```

## Benchmark (§3)

Each paper cell is one config under `kvbench/configs/<benchmark>/<model>/`, and each run gets its own folder, so cells can run in parallel. Stage the data, run cells, then rebuild the tables; [kvbench/README.md](kvbench/README.md) has the setup, a CPU-only setup check, SLURM launch and the CompressKV instructions.

```bash
python -B -m kvbench.runner.datasets
cell=ruler/llama-3.1-8b-instruct/snapkv__s128__len4096   # <benchmark>/<model>/<cell>
configs=$PWD/run-configs
python -B -m kvbench.launchers.materialize --experiment kvbench/configs/$cell.json \
  --backend-identifier launcher-harness-v1 --results-store-uri file://$KVBENCH_RUNS --out $configs/$cell.json
python -B -m kvbench.launchers.core --run-config $configs/$cell.json --result-dir $KVBENCH_RUNS/$cell
```

RULER at 32,768 tokens was generated by the authors and is not distributed, so those cells stop with the expected file name and SHA-256. Comparisons use a cluster bootstrap over documents (B = 1000), and a run is a win or a loss when the 95% interval of the score difference excludes zero.

## ContourKV

```python
from contourkv import ContourKVPress

press = ContourKVPress(kept_tokens_per_kv_head=128, rectangle_cap=True)   # exactly k entries per head
```

See [contourkv/README.md](contourkv/README.md) for the kvpress pipeline call and the other forms.

## Repository layout

- `measurement/code/`: capture scripts, the best-subset search (exact over a candidate set of keys), analyzers, figure scripts and tests
- `measurement/proof_checks/`: exact-arithmetic checks of App. A
- `kvbench/runner/`, `kvbench/launchers/`: experiment validation, budget binding, dataset staging, and the materialize, run and SLURM commands
- `kvbench/engine/`: the needle engine, with per-KV-head eviction and byte metering
- `kvbench/presses/`: ContourKV and its generation-time form as run for the paper, H2O, and the CompressKV port
- `kvbench/configs/`: pins, schemas, registrations and one file per paper cell
- `kvbench/analysis/`: the estimator and the table scripts
- `contourkv/`: the standalone package

kvbench installs kvpress 0.5.4, reads kvpress's evaluation code from a checkout at a pinned commit, and includes no kvpress files; adapted passages are listed in [NOTICE](NOTICE). CompressKV ships no license, so the port loads its code from your own copy.


## Citation

```bibtex
@article{shi2026trustthemass,
  title   = {Trust the Mass: Forced Weights in {KV}-Cache Eviction},
  author  = {Shi, Jack and Gu, Jerry},
  journal = {arXiv preprint arXiv:2608.25230},
  year    = {2026}
}
```

Released under the [Apache-2.0 license](LICENSE). Third-party notices, including the CC BY-SA text in `measurement/data/diverse/`, are in [NOTICE](NOTICE).
