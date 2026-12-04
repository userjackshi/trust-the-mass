# measurement

Best-subset search on frozen attention heads, exact over a candidate set of keys (§2, App. B), from §2 and Apps. A–C and E of [arXiv:2608.25230](https://arxiv.org/abs/2608.25230). For each head and query, it compares the top-k keys with the best subset of the same size under renormalized attention. It also scores the selectors that deployed eviction methods use (SnapKV, H2O, TOVA, Quest, StreamingLLM) against both.

## Installation

```bash
pip install "torch==2.11.*" "transformers==5.12.1" numpy datasets scipy pytest   # add pyscipopt for the full-key solver
```

Requires Python 3.10 or newer; verified with torch 2.11 and transformers 5.12.1. The Llama and Gemma checkpoints are gated, so run `hf auth login` first.

## Quick check

The App. A proof checks and the unit tests run on CPU in about 30 s:

```bash
cd measurement
python -m pytest -q proof_checks code/tests
```

## Capture

Each GPU run writes `runs/<dir>/`. [RUNS.md](RUNS.md) lists every run with its flags and pinned revision.

```bash
python code/measure_heads.py --model <model> --revision <revision> --device <cuda|mps|cpu> \
  --n-examples 20 --group-eval --gzip-out --out runs/heads20_<tag>   # <tag>: model id with / replaced by _
```

## Analyze

The analyzers run on CPU: each reads `runs/` and writes `out/`. RUNS.md gives the run order and the paper item behind each output.

```bash
python code/ceiling.py               # §2 selection ceiling: top-k vs the best subset
python code/analyze_selectors.py     # §2 and App. C: deployed selectors
python code/dropped_mass_auc.py --budget 8 --runs <runs> --out-csv out/dropped_mass_auc_s8.csv   # §2 dropped mass (AUC)
```

## Figures

```bash
python code/fig_ceiling.py --compact   # Fig. 1
python code/fig_ceiling.py             # App. B: ceiling across 10 models
```

## Repository layout

- `code/`: capture scripts (`measure_*`, `audit_*`, `probe_*`, `curvature_*`), analyzers, figure scripts (`fig_*`) and unit tests (`code/tests/`)
- `proof_checks/`: exact-arithmetic checks of App. A
- `config/`: the registered task-context gates that `analyze_task_contexts.py` reads
- `data/diverse/`: text inputs from WikiText-103 and French Wikipedia (CC BY-SA)
- `RUNS.md`: every command, revision and output
- `runs/`, `out/`: created when you run the pipeline
