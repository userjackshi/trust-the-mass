# kvbench

kvbench runs KV-cache eviction methods on RULER and LongBench through NVIDIA kvpress's pipeline and official scorers, and on needle retrieval through an engine that evicts per KV head and measures the memory the cache holds. Each benchmark cell is one experiment file with pinned model and data revisions; the budget k is the number of tokens kept per KV head.

## Installation

Needs Linux with CUDA and [uv](https://github.com/astral-sh/uv).

```bash
uv venv --python 3.12.6 .venv && source .venv/bin/activate
uv pip sync --index-strategy unsafe-best-match kvbench/requirements.lock
git clone https://github.com/NVIDIA/kvpress ../kvpress-src
git -C ../kvpress-src checkout 6d965557a5b9f0201a2301b23c454473dd681d0d
export KVBENCH_DATA_ROOT=$PWD/data KVBENCH_RUNS=$PWD/runs
```

`KVBENCH_KVPRESS_SOURCE` points to the kvpress checkout if it is not at `../kvpress-src`, and `KVBENCH_HF_HOME` sets the Hugging Face cache.

## Setup check

```bash
python -B -m pytest -q -c kvbench/pytest.ini kvbench/tests
```

On a machine without CUDA, install the test dependencies instead of the lock:

```bash
uv pip install torch==2.11.0 transformers==5.2.0 kvpress==0.5.4 numpy==2.5.0 pandas==2.3.3 jsonschema==4.25.1 pytest==7.4.4
```

## Data

Downloads LongBench, RULER and the needle corpus at pinned revisions and checks their hashes. RULER at 32K tokens is not distributed; place it under `$KVBENCH_DATA_ROOT/ruler/32768/` to run those cells.

```bash
python -B -m kvbench.runner.datasets
```

## Running a benchmark cell

`materialize` resolves a cell, `core` runs it, and `slurm` writes an sbatch script for it. Give each cell its own run folder.

```bash
cell=ruler/llama-3.1-8b-instruct/snapkv__s128__len4096   # <benchmark>/<model>/<cell>
configs=$PWD/run-configs
python -B -m kvbench.launchers.materialize --experiment kvbench/configs/$cell.json \
  --backend-identifier launcher-harness-v1 --results-store-uri file://$KVBENCH_RUNS --out $configs/$cell.json
python -B -m kvbench.launchers.core --run-config $configs/$cell.json --result-dir $KVBENCH_RUNS/$cell
python -B -m kvbench.launchers.slurm --run-config $configs/$cell.json --result-dir $KVBENCH_RUNS/$cell \
  --time <hh:mm:ss> > $configs/$cell.sbatch
```

## Your own experiment

`generate` writes cells for any models, methods, budgets and lengths from a registration, such as the draft in `configs/examples/`.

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

CompressKV has no license, so its code is not included: the port runs upstream's code from your own download and checks every file against its hash. The paper's cells ran a reimplementation that selects the same tokens.

```bash
curl -L https://codeload.github.com/TUDa-HWAI/CompressKV/tar.gz/4838455a7b0d32e130b96953a7487703d3af4ca4 | tar -xz -C ..
export KVBENCH_COMPRESSKV_SRC=$(cd .. && pwd)/CompressKV-4838455a7b0d32e130b96953a7487703d3af4ca4
```

## Rebuilding the tables

The analysis scripts read the runs under `$KVBENCH_RUNS` and write the paper's tables to `kvbench/analysis/out/`; cells without a run are skipped. `meter_cache_bytes.py` measures cache memory for the RULER and LongBench cells and needs a GPU.

```bash
PYTHONPATH=. python -B kvbench/analysis/meter_cache_bytes.py --model <model>
cd kvbench/analysis
python -B build_index.py && python -B needle_tables.py && python -B benchmark_tables.py
python -B needle_bytes.py && python -B win_tie_loss.py && python -B benchmark_bytes.py
python -B enforced_tables.py && python -B perlayer_tables.py && python -B compresskv_tables.py
python -B question_visibility_boundary.py && python -B question_visibility_window.py
```

## Repository layout

- `runner/`: experiment validation, run configs, budget binding, dataset staging, kvpress shims
- `engine/`: the needle engine, with per-KV-head eviction and memory metering
- `launchers/`: `materialize`, `core` and `slurm`, and the needle benchmark's rules
- `presses/`: ContourKV, its generation-time form, H2O and the CompressKV port
- `configs/`: methods, pins, schemas, registrations, one file per paper cell, examples
- `analysis/`: the estimator, the table scripts and the GPU measurement scripts
- `tables/`: per-run score tables from a results store
- `gates/`, `tests/`: setup checks and the CPU test suite
