# measurement

For each attention head and query, this code compares keeping the top-k keys with the best subset of the same size under renormalized attention, searched exactly over a candidate set of keys. It also scores the selectors that deployed eviction methods use (SnapKV, H2O, TOVA, Quest, StreamingLLM) against both. It reproduces §2 and Apps. A–C and E of the [paper](https://arxiv.org/abs/2608.25230).

## Installation

```bash
pip install "torch==2.11.*" "transformers==5.12.1" numpy datasets scipy pytest   # add pyscipopt for the full-key solver
```

Llama and Gemma checkpoints are gated on Hugging Face, so run `hf auth login` first.

## Quick check

```bash
cd measurement
python -m pytest -q proof_checks code/tests
```

## Capture

Each GPU run writes `runs/<dir>/`; [RUNS.md](RUNS.md) lists every run with its flags and model revision.

```bash
python code/measure_heads.py --model <model> --revision <revision> --device <cuda|mps|cpu> \
  --n-examples 20 --group-eval --gzip-out --out runs/heads20_<tag>   # <tag>: model id with / replaced by _
```

## Analyze

Each analyzer reads `runs/` and writes `out/`; RUNS.md gives the order and the paper result behind each output.

```bash
python code/ceiling.py               # top-k vs the best subset (§2)
python code/analyze_selectors.py     # deployed selectors (§2, App. C)
python code/dropped_mass_auc.py --budget 8 --runs <runs> --out-csv out/dropped_mass_auc_s8.csv   # dropped mass (§2)
```

## Figures

```bash
python code/fig_ceiling.py --compact   # Fig. 1
python code/fig_ceiling.py             # App. B: all models
```

## Repository layout

- `code/`: capture scripts (`measure_*`, `audit_*`, `probe_*`, `curvature_*`), analyzers, figure scripts (`fig_*`) and tests (`code/tests/`)
- `proof_checks/`: exact-arithmetic checks of App. A
- `config/`: the task-context gates that `analyze_task_contexts.py` reads
- `data/diverse/`: text inputs from WikiText-103 and French Wikipedia (CC BY-SA)
- `RUNS.md`: every command, revision and output
