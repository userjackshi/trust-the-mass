# kvbench

kvbench measures how KV-cache eviction changes long-context accuracy and memory. It runs
eviction methods on RULER and LongBench through NVIDIA kvpress's pipeline and official scorers,
and on a needle-retrieval benchmark through an engine that evicts per KV head and meters the
bytes the cache holds. Each cell is one experiment file with pinned model, tokenizer and data
revisions, and the budget is k, the number of tokens kept per KV head.

## Installation

Linux x86_64 with CUDA 12.6 and [uv](https://github.com/astral-sh/uv); kvpress's evaluation
code comes from a checkout at the pinned commit.

```bash
uv venv --python 3.12.6 .venv && source .venv/bin/activate
uv pip sync --index-strategy unsafe-best-match kvbench/requirements.lock
git clone https://github.com/NVIDIA/kvpress ../kvpress-src
git -C ../kvpress-src checkout 6d965557a5b9f0201a2301b23c454473dd681d0d
export KVBENCH_DATA_ROOT=$PWD/data KVBENCH_RUNS=$PWD/runs   # KVBENCH_DEVICE defaults to cuda when available
```

Set `KVBENCH_KVPRESS_SOURCE` when the checkout is not at `../kvpress-src`, and `KVBENCH_HF_HOME`
to a folder to use it as the Hugging Face cache for model and tokenizer downloads.

## Setup check

Runs on CPU in about a minute; tests that need the kvpress checkout (and git to verify it),
staged data or the lock's platform skip without them. No git repository is needed.

```bash
python -B -m pytest -q -c kvbench/pytest.ini kvbench/tests
```

On a machine the lock does not target (macOS, or Linux without CUDA), install what the tests
import instead of syncing the lock:

```bash
uv venv --python 3.12.6 .venv && source .venv/bin/activate
uv pip install torch==2.11.0 transformers==5.2.0 kvpress==0.5.4 numpy==2.5.0 pandas==2.3.3 jsonschema==4.25.1 pytest==7.4.4
```

## Data

Stages LongBench, RULER and the needle corpus at pinned revisions and checks every file's
SHA-256. RULER at 32,768 tokens is not distributed: 32K cells stop with the expected file and
SHA-256 until that file is placed under `$KVBENCH_DATA_ROOT/ruler/32768/` and staging is rerun.

```bash
python -B -m kvbench.runner.datasets
```

## Running a benchmark cell

Each cell of the paper is one file under `configs/<benchmark>/<model>/`. `materialize` resolves
it to a run configuration, `core` runs it, and `slurm` prints an sbatch script instead
(`--partition`, `--account` and `--mem` are optional). Keep run configurations outside
`$KVBENCH_RUNS` and give every cell its own folder under it, so jobs running side by side never
write into each other's staging folder.

```bash
cell=ruler/llama-3.1-8b-instruct/snapkv__s128__len4096   # <benchmark>/<model>/<cell>
configs=$PWD/run-configs
python -B -m kvbench.launchers.materialize --experiment kvbench/configs/$cell.json \
  --backend-identifier launcher-harness-v1 --results-store-uri file://$KVBENCH_RUNS --out $configs/$cell.json
python -B -m kvbench.launchers.core --run-config $configs/$cell.json --result-dir $KVBENCH_RUNS/$cell
python -B -m kvbench.launchers.slurm --run-config $configs/$cell.json --result-dir $KVBENCH_RUNS/$cell \
  --time 08:00:00 --mem 96G > $configs/$cell.sbatch
```

The paper's jobs each had one 80 GB H100, eight CPU cores and about 96 GB of host memory.

## Your own experiment

`generate` writes cells for any models, methods, budgets and lengths from a registration such as
the draft in `configs/examples/` (`ContourKVEnforced` is ContourKV with its budget enforced).
Every file under `kvbench/` counts toward the source hash recorded with each run, so generate
your cells before you materialize them.

```bash
python -B -m kvbench.configs.generate --benchmark ruler \
  --model <hf id> --model-revision <commit> --tokenizer <hf id> --tokenizer-revision <commit> \
  --dtype bfloat16 --methods SnapKV ContourKVEnforced --budgets 64 128 \
  --context-lengths 4096 8192 --samples-per-task 100 --question-visible false \
  --translation-rule perhead-exact-snapkv-window-v2 --max-new-tokens 128 \
  --scoring-rule official-harness-scorer-v1 --prompt-rule official-harness-prompt-v1 \
  --answer-length-rule official-per-row-limits-v1 --seeds 1 2 3 4 \
  --registration kvbench/configs/examples/my-experiment-v1.json --out-dir kvbench/configs/mine
```

Any press in kvpress's `PRESS_REGISTRY` becomes a method with one entry in `configs/methods.json`:

```json
"MyPress": {"attachment": "reading_time", "implementation": "kvpress", "implementation_version": "0.5.4",
            "registry_id": "<PRESS_REGISTRY key>", "mapping_status": "direct_registry_presence"}
```

## CompressKV

CompressKV has no license, so none of its code is included: the port runs upstream's own code
from your copy of commit 4838455a, and refuses any file whose SHA-256 differs from upstream's at
that commit. The paper's CompressKV cells ran an independent reimplementation; this release runs
upstream's own code instead, checked to select the same positions
(`analysis/compresskv_eval/fidelity_gate.py`). It supports the two models in the paper,
Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct.

```bash
curl -L https://codeload.github.com/TUDa-HWAI/CompressKV/tar.gz/4838455a7b0d32e130b96953a7487703d3af4ca4 | tar -xz -C ..
export KVBENCH_COMPRESSKV_SRC=$(cd .. && pwd)/CompressKV-4838455a7b0d32e130b96953a7487703d3af4ca4
```

## Rebuilding the tables

The analysis scripts read the run folders under `$KVBENCH_RUNS` and write the paper's tables to
`kvbench/analysis/out/`. Cells without a run are listed in `out/missing_cells.csv` and skipped,
so the tables can be rebuilt from part of the grid. The RULER and LongBench runs record no
bytes, so `benchmark_bytes.py` needs `meter_cache_bytes.py` to replay their contexts first, on
one GPU per model. Comparisons use a cluster bootstrap over documents (B = 1000, seed
20260710), and a cell is a win or a loss when the 95% interval of the difference excludes zero.

```bash
PYTHONPATH=. python -B kvbench/analysis/meter_cache_bytes.py --model <model>   # one GPU, once per model
cd kvbench/analysis
python -B build_index.py && python -B needle_tables.py && python -B benchmark_tables.py
python -B needle_bytes.py && python -B win_tie_loss.py && python -B benchmark_bytes.py
python -B enforced_tables.py && python -B perlayer_tables.py && python -B compresskv_tables.py
python -B question_visibility_boundary.py && python -B question_visibility_window.py
```

## Repository layout

- `runner/`: experiment validation, run configs, budget binding, dataset staging, kvpress shims
- `engine/`: the needle engine: case construction, per-KV-head eviction, byte and time metering
- `launchers/`: `materialize`, `core` and `slurm`, and the needle benchmark's rules
- `presses/`: ContourKV, its generation-time form, H2O and the CompressKV port
- `configs/`: methods, version and data pins, schemas, registrations, one file per paper cell, examples
- `analysis/`: the estimator, the table scripts and the GPU instruments for cache bytes, timing and kept positions
- `tables/`: per-run score tables from a results store
- `gates/`, `tests/`: setup checks and the CPU test suite

Code adapted from kvpress is marked in its files and listed in `NOTICE`.
