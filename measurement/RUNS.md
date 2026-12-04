# RUNS

This file lists every capture, analyzer and figure behind §2 and Apps. B, C and E. Run everything from `measurement/`. Captures write to `runs/`; analyzers and figures write to `out/`.

## Setup

- **Requirements.** Python 3.10 or newer with `torch numpy transformers datasets`, verified with torch 2.11 and transformers 5.12.1. Add `scipy pytest` for the checks and `pyscipopt` for the full-key solver.
- **Gated models.** The Llama and Gemma checkpoints are gated, so run `hf auth login` first.
- **Interrupted captures.** A capture that exits with code 64 was interrupted by SIGUSR1/SIGTERM and has saved a checkpoint. Rerun the same command to resume. A run is complete when its marker exists in `<out>/`: `DONE` (`measure_heads`, `audit_selectors`, `audit_selectors_high`, `measure_loss`, `loss_long_context`, `decode_with_eviction`, `merge_shards`, `probe_offline`), `DATA_DONE` (`probe_data`), `TRAIN_DONE` (`probe_train`), `DEPLOY_DONE` (`probe_deploy`), `DONE_CAPTURE` (`curvature_capture`) or `DONE_DEPLOY` (`curvature_deploy`).

Every script that imports `code/paths.py` accepts the two flags below; `analyze_loss`, `analyze_probe`, `curvature_predict`, `dropped_mass_auc`, `probe_offline`, `probe_train` and `probe_tune` take explicit paths instead.

| Flag | Environment variable | Default |
|---|---|---|
| `--runs-dir DIR` | `MEASUREMENT_RUNS` | `measurement/runs` |
| `--out-root DIR` | `MEASUREMENT_OUT` | `measurement/out` |
| | `MEASUREMENT_DATA`, `MEASUREMENT_CONFIG` | `measurement/data`, `measurement/config` |

The capture scripts (`measure_heads`, `audit_selectors`, `audit_selectors_high`, `measure_loss`, `loss_long_context`, `decode_with_eviction`, `probe_data`, `probe_deploy`, `curvature_capture`, `curvature_deploy`) take `--model`, `--revision`, `--device` and `--out`; all but `decode_with_eviction` take `--seq-len`, and all but `probe_data` take `--budgets`. Their defaults are the paper's values.

| Flag | Meaning |
|---|---|
| `--model` | Model to capture |
| `--revision` | Hub revision of the model |
| `--device {auto,cuda,mps,cpu}` | `auto` picks cuda if available, else cpu; `mps` is opt-in and untested |
| `--seq-len` | Context length in tokens |
| `--budgets` | Budget sizes to evaluate |
| `--out` | Output run directory |

## Revisions

These are the model commits the runs used. Every capture command below passes the model's commit with `--revision $(rev $M)`.

| Model | `--revision` |
|---|---|
| Qwen/Qwen2.5-1.5B | `8faed761d45a263340a0528343f099c05c9a4323` |
| meta-llama/Llama-3.2-1B | `4e20de362430cd3b72f300e6b0f18e50e7166e08` |
| allenai/OLMo-2-0425-1B | `a1847dff35000b4271fa70afc5db10fd29fedbdf` |
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` |
| Qwen/Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Qwen/Qwen3-4B | `1cfa9a7208912126459214e8b04321603b3df60c` |
| google/gemma-2-2b | `c5ebcd40d208330abc697524c919956e692655cf` |
| google/gemma-3-1b-pt | `fcf18a2a879aab110ca39f8bffbccd5d49d8eb29` |
| Qwen/Qwen2.5-7B | `d149729398750b98c0af14eb82c78cfe92750796` |
| Qwen/Qwen3-14B | `40c069824f4251a91eefaf281ebe4c544efd3e18` |

The loaders pin these dataset revisions by default (`capture.py` and `task_contexts.py` for wikitext, `task_data.py` for LongBench):

| Dataset | Revision |
|---|---|
| `Salesforce/wikitext` (wikitext-103-raw-v1, test split) | `b08601e04326c79dfdd32d625aee71d232d685c3` |
| `THUDM/LongBench` (`data.zip`) | `5e628be450b7e67fb7ae6e201bd6d8f7056f7672` |

`code/build_diverse_corpus.py` rebuilds `data/diverse/` from pinned revisions and checks each file against its sha256 below; it does not overwrite a shipped file that differs unless `--force`. When `code.txt` is missing, `capture.load_diverse_chunks` stops with a message naming this script.

| File | sha256 | Shipped |
|---|---|---|
| `prose.txt` | `abc085e17ff651aade9a3f7726c7ad2ec00b4c562498d952ec7744736d263b63` | yes |
| `multi.txt` | `03f988e0d6db4ca06e7ecf010a77ba0ce6fb4e54b834567861b5dfdda0c504d3` | yes |
| `code.txt` | `8b616f466c29671dbbd31e7b5a79f5fcfe1ec07e8cc58b1daa8bdc75843d61af` | no; the content-diversity run needs it |

## Architectures

No script checks model names. Support depends on the attention implementation:

| Path | Supported | Refused |
|---|---|---|
| `measure_heads.py --capture dense` (default) | any Hugging Face causal LM with eager attention and `output_attentions` | |
| `measure_heads.py --capture rows` | Llama/Qwen2-style attention; Qwen3-style per-head QK-norm | other QK-norm forms (e.g. OLMo-2), sliding-window layers, attention dropout |
| `measure_loss`, `decode_with_eviction`, `probe_deploy`, `curvature_*`, `loss_long_context` | modeling modules that define `eager_attention_forward` (Llama, Qwen2, Qwen3, OLMo-2, Gemma 2/3) | |
| `curvature_capture` | as above | attention-logit softcapping |

When a model is refused, the error message names the reason.

## Captures (GPU)

```bash
tag() { echo "$1" | tr '/' '_'; }
rev() { case "$1" in                   # the commits in the Revisions table
  Qwen/Qwen2.5-1.5B) echo 8faed761d45a263340a0528343f099c05c9a4323 ;;
  meta-llama/Llama-3.2-1B) echo 4e20de362430cd3b72f300e6b0f18e50e7166e08 ;;
  allenai/OLMo-2-0425-1B) echo a1847dff35000b4271fa70afc5db10fd29fedbdf ;;
  Qwen/Qwen3-0.6B) echo c1899de289a04d12100db370d81485cdf75e47ca ;;
  Qwen/Qwen3-1.7B) echo 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e ;;
  Qwen/Qwen3-4B) echo 1cfa9a7208912126459214e8b04321603b3df60c ;;
  google/gemma-2-2b) echo c5ebcd40d208330abc697524c919956e692655cf ;;
  google/gemma-3-1b-pt) echo fcf18a2a879aab110ca39f8bffbccd5d49d8eb29 ;;
  Qwen/Qwen2.5-7B) echo d149729398750b98c0af14eb82c78cfe92750796 ;;
  Qwen/Qwen3-14B) echo 40c069824f4251a91eefaf281ebe4c544efd3e18 ;;
  *) echo "no pinned revision for $1" >&2; return 1 ;;
esac; }
MAIN4="Qwen/Qwen2.5-1.5B meta-llama/Llama-3.2-1B allenai/OLMo-2-0425-1B Qwen/Qwen3-1.7B"
MORE4="Qwen/Qwen3-0.6B Qwen/Qwen3-4B google/gemma-2-2b google/gemma-3-1b-pt"
Q15=Qwen/Qwen2.5-1.5B

# Best-subset search over the candidate set, 3 documents, 4,096 tokens
for M in $MAIN4 $MORE4; do python code/measure_heads.py --model $M --revision $(rev $M) --out runs/heads_$(tag $M); done

# The same search, 20 documents, with grouped-query (shared-KV) records
for M in $MAIN4; do
  python code/measure_heads.py --model $M --revision $(rev $M) --n-examples 20 --group-eval --gzip-out --out runs/heads20_$(tag $M)
done

# Qwen2.5-7B at 16,384 tokens; Qwen3-14B, 20 documents captured in 5 shards and merged
python code/measure_heads.py --model Qwen/Qwen2.5-7B --revision $(rev Qwen/Qwen2.5-7B) --seq-len 16384 --capture rows --out runs/heads_Qwen_Qwen2.5-7B
for k in 0 1 2 3 4; do
  python code/measure_heads.py --model Qwen/Qwen3-14B --revision $(rev Qwen/Qwen3-14B) --capture rows --n-examples 4 --doc-offset $((4*k)) \
    --group-eval --gzip-out --out runs/heads20_Qwen_Qwen3-14B_shard$k
done
python code/merge_shards.py --out runs/heads20_Qwen_Qwen3-14B --shards runs/heads20_Qwen_Qwen3-14B_shard{0,1,2,3,4} --expect-docs 20 --gzip

# Content diversity: prose, code and French (Qwen2.5-1.5B)
python code/build_diverse_corpus.py
python code/measure_heads.py --model $Q15 --revision $(rev $Q15) --content diverse --n-examples 9 --out runs/heads_diverse

# Task-structured contexts: needle, multi-hop and QA documents
for M in $MAIN4 google/gemma-3-1b-pt; do
  python code/measure_heads.py --model $M --revision $(rev $M) --content taskctx --n-examples 6 --pool-extra 48 --gzip-out --out runs/heads_taskctx_$(tag $M)
done

# Candidate-set size sweep (Qwen2.5-1.5B, s=32)
for CAP in 200000 1000000 5000000; do
  python code/measure_heads.py --model $Q15 --revision $(rev $Q15) --n-examples 2 --layers 0,1,2,13,14,26,27 --budgets 32 --rows-per-head 4 \
    --pool-extra 48 --exact-cap $CAP --out runs/pool_cap$CAP
done

# Deployed selectors scored against the exact search, s in {4,8,16,32} and s in {64,128,256}
for M in $MAIN4; do python code/audit_selectors.py --model $M --revision $(rev $M) --out runs/selectors_$(tag $M); done
for M in Qwen/Qwen2.5-1.5B allenai/OLMo-2-0425-1B; do python code/audit_selectors_high.py --model $M --revision $(rev $M) --out runs/selectors_high_$(tag $M); done

# Held-out cross-entropy with top-k, value-norm and balancing selection
for M in $MAIN4 Qwen/Qwen3-0.6B Qwen/Qwen3-4B google/gemma-3-1b-pt; do
  python code/measure_loss.py --model $M --revision $(rev $M) --self-map --out runs/loss_$(tag $M)
done
python code/measure_loss.py --model Qwen/Qwen2.5-7B --revision $(rev Qwen/Qwen2.5-7B) --seq-len 4096 --n-examples 24 --self-map --row-chunk 512 --out runs/loss_Qwen_Qwen2.5-7B
python code/loss_long_context.py --model Qwen/Qwen2.5-7B --revision $(rev Qwen/Qwen2.5-7B) --out runs/loss_long_Qwen_Qwen2.5-7B           # 16,384 tokens

# Held-out cross-entropy of the deployed selectors and hybrids
for M in $MAIN4; do
  python code/measure_loss.py --model $M --revision $(rev $M) --self-map --budgets 8 \
    --methods "topmass snapkv h2o quest streaming tova_cf h2o_cf hybrid_snapkv hybrid_h2o hybrid_quest" --out runs/selector_loss_$(tag $M)
done

# Generation with eviction during decoding: passkey, LongBench TriviaQA and SAMSum
PK="topmass_evict h2o snapkv_r targeted_bal"
for M in $MAIN4 Qwen/Qwen3-0.6B Qwen/Qwen3-4B google/gemma-3-1b-pt; do
  python code/decode_with_eviction.py --model $M --revision $(rev $M) --task passkey --methods "$PK" --out runs/decode_passkey_$(tag $M)
done
for M in Qwen/Qwen2.5-1.5B meta-llama/Llama-3.2-1B; do
  python code/decode_with_eviction.py --model $M --revision $(rev $M) --task passkey --methods "$PK" --budgets "128 256" --out runs/decode_hi_passkey_$(tag $M)
done
for T in triviaqa samsum; do
  for M in Qwen/Qwen2.5-1.5B Qwen/Qwen3-1.7B; do
    python code/decode_with_eviction.py --model $M --revision $(rev $M) --task $T --n-examples 100 --max-new-tokens 64 --budgets "16 64" --out runs/decode_${T}_$(tag $M)
  done
  python code/decode_with_eviction.py --model $Q15 --revision $(rev $Q15) --task $T --n-examples 100 --max-new-tokens 64 --budgets "128 256" --out runs/decode_hi_${T}_Qwen_Qwen2.5-1.5B
done

# App. E prefill probe: capture, train, offline check, calibration, deployment
for M in Qwen/Qwen2.5-1.5B meta-llama/Llama-3.2-1B; do D=runs/probe_$(tag $M)
  python code/probe_data.py --model $M --revision $(rev $M) --out $D && python code/probe_train.py --out $D && python code/probe_offline.py --out $D && \
  python code/probe_tune.py --out $D && python code/probe_deploy.py --model $M --revision $(rev $M) --data $D --out $D
done

# App. E curvature prediction (shares of the loss gain) and the control (Figure 5)
for M in $MAIN4 Qwen/Qwen3-0.6B google/gemma-3-1b-pt; do D=runs/curvature_$(tag $M); C=runs/loss_$(tag $M)/loss.json
  python code/curvature_capture.py --model $M --revision $(rev $M) --flat-from $C --out $D
  python code/curvature_predict.py --cells $D/curvature_cells.json --flat-from $C --out $D/curvature_pred.json
done
for M in Qwen/Qwen3-1.7B Qwen/Qwen2.5-1.5B; do D=runs/curvature_$(tag $M)
  python code/curvature_deploy.py --model $M --revision $(rev $M) --pred $D/curvature_pred.json --methods dense,topmass,map_targeted,grad_matched,random_matched,global --out $D
done

# App. B full-key solver: sample instances, dump them (GPU), solve (CPU, pyscipopt), aggregate
python code/full_key_solver.py manifest
for M in $MAIN4; do python code/measure_heads.py --model $M --revision $(rev $M) --dump-manifest out/solver_manifest.csv --dump-out runs/solver_dump; done
for k in $(seq 0 7); do python code/full_key_solver.py solve --task $k --ntasks 8; done
python code/full_key_solver.py aggregate

# App. B selection cost (wall-clock)
python code/cost_benchmark.py --device cpu --out out/cost.csv
python code/cost_benchmark.py --device cuda --out out/cost_gpu.csv
```

## Analyzers (CPU)

Run these after the captures, in table order: later rows read earlier outputs from `out/`. The run lists (`MAIN4_20`, `ALL8`, and the others) are defined after the table.

| Command | Writes to `out/` | Paper |
|---|---|---|
| `ceiling.py` | `ceiling.csv` | §2 selection ceiling, Fig. 1; App. B ceiling across 10 models |
| `dropped_mass_auc.py --out-csv out/dropped_mass_auc.csv --runs ALL10` | `dropped_mass_auc.csv` | §2 dropped mass; Table 1 (App. B.1) |
| `dropped_mass_auc.py --budget 8 --out-csv out/dropped_mass_auc_s8.csv --runs ALL8` | `dropped_mass_auc_s8.csv` | §2 AUC at s=8 |
| `dropped_mass_auc.py --out-csv out/dropped_mass_auc_large.csv --runs LARGE2` (repeat with `--budget 8` for the `_s8` file) | `dropped_mass_auc_large*.csv` | 7B and 14B rows |
| `fig_dropped_mass.py --runs MAIN4_20 LARGE2 --out-dir out` | `dropped_mass_by_budget.csv`, `dropped_mass_map.csv` | dropped mass by budget (its figures are diagnostic, not in the paper) |
| `document_intervals.py --runs MAIN4_DIRS Qwen/Qwen2.5-7B=heads_Qwen_Qwen2.5-7B` | `document_intervals.csv`, `document_intervals_rho.csv` | Table 1: document intervals |
| `absolute_bounds.py` | `absolute_bounds.csv` | App. B absolute forms |
| `win_margin.py --misocp out/solver_misocp.csv --runs MAIN4_DIRS` | `win_margin.csv`, `win_margin_stability.csv` | App. B win-margin sensitivity |
| `enumeration_bracket.py` | `enumeration_bracket.csv` | App. B enumeration coverage |
| `pool_sweep.py` | `pool_sweep.csv` | App. B candidate-set sweep |
| `fig_head_map.py --out-dir out` | `head_map.csv`, `head_map_stability.csv` | Figure 3 (App. B.5): the map |
| `content_diversity.py --out-csv out/content_diversity.csv --out-ci-csv out/content_diversity_ci.csv` | `content_diversity*.csv` | App. B content-diversity table |
| `grouped_query.py` | `grouped_query.csv` | App. B shared-KV groups |
| `analyze_task_contexts.py` | `task_contexts*.csv` | App. B task-structured contexts |
| `solver_substitution.py` | `solver_substitution.csv` | App. B solver substitution (caps below 0.12) |
| `deployed_budget_caps.py` | `deployed_budget_caps.csv` | App. B deployed-budget caps |
| `analyze_selectors.py --runs SEL4` | `selectors.csv`, `selector_allocation.csv`, `selectors_gate.json` | §2 deployed selectors; App. C small budgets |
| `budget_allocation.py --runs MAIN4_DIRS` | `budget_allocation*.csv` | App. B cross-head allocation |
| `analyze_selectors_high.py` | `selectors_high.csv` | App. C, s=128 and 256 |
| `high_budget_anchor.py` | `high_budget_anchor.csv` | App. B anchor table |
| `analyze_loss.py --runs 'runs/loss_*/loss.json' --out-csv out/loss.csv --out-ci-csv out/loss_ci.csv --out-verdict-csv out/loss_verdict.csv` | `loss*.csv` | App. C held-out loss table |
| `fig_penalty.py` | `penalty_table.csv`, `penalty_scaling.csv` | App. B per-budget table, penalty |
| `analyze_loss.py --run runs/loss_long_Qwen_Qwen2.5-7B/loss_long.json --out-csv out/loss_long.csv --out-ci-csv out/loss_long_ci.csv --out-verdict-csv out/loss_long_verdict.csv` | `loss_long*.csv` | App. C held-out loss: at 16,384 tokens the gap doubles and the flat-cell switch recovers 63% of it |
| `analyze_selector_loss.py --out-csv out/selector_loss.csv --out-ci-csv out/selector_loss_ci.csv` | `selector_loss*.csv` | App. C deployed selectors in loss |
| `analyze_decoding.py --runs DECODE --out-csv out/decoding.csv --out-depth-csv out/decoding_depth.csv --out-budgets out/decoding_budgets.json` | `decoding*` | App. C causal one-cache table |
| `analyze_probe.py --runs 'runs/probe_*/probe_deploy.json' --offline-glob 'runs/probe_*/probe_offline.json' --out-csv out/probe.csv --out-ci-csv out/probe_ci.csv --out-verdict-csv out/probe_verdict.csv` | `probe*.csv` | App. E prefill probe |
| `analyze_curvature.py --scatter --out-csv out/curvature_scatter.csv` | `curvature_scatter.csv` | App. E: predicted against measured shares of the loss gain (map_targeted over global at s=8), 0.86 to 0.95 against 0.88 to 0.98 on Qwen2.5-1.5B, Llama-3.2-1B, OLMo-2-1B and gemma-3-1b-pt |
| `analyze_curvature.py --control --deploy runs/curvature_Qwen_Qwen3-1.7B/curvature_deploy.json --out-csv out/curvature_control.csv` (and Qwen_Qwen2.5-1.5B, to `curvature_control2.csv`) | `curvature_control*.csv` | App. E control (Figure 5): on Qwen2.5-1.5B the map recovers 94% of the all-cell gain and the random set 66%; on Qwen3-1.7B the random set recovers 77% and the map 15% |

**Run lists**

| Name | Contents |
|---|---|
| `MAIN4_20` | `runs/heads20_<m>/heads.json` for `<m>` in `Qwen_Qwen2.5-1.5B meta-llama_Llama-3.2-1B allenai_OLMo-2-0425-1B Qwen_Qwen3-1.7B` |
| `ALL8` | `MAIN4_20` plus `runs/heads_<m>/heads.json` for `<m>` in `Qwen_Qwen3-0.6B Qwen_Qwen3-4B google_gemma-2-2b google_gemma-3-1b-pt` |
| `LARGE2` | `runs/heads_Qwen_Qwen2.5-7B/heads.json runs/heads20_Qwen_Qwen3-14B/heads.json` |
| `ALL10` | `ALL8` plus `LARGE2` |
| `MAIN4_DIRS` | `<model>=heads20_<tag>` for the four main models (paths relative to `runs/`), e.g. `Qwen/Qwen2.5-1.5B=heads20_Qwen_Qwen2.5-1.5B` |
| `SEL4` | `runs/selectors_<m>/selectors.json` for `<m>` in `Qwen_Qwen2.5-1.5B meta-llama_Llama-3.2-1B allenai_OLMo-2-0425-1B Qwen_Qwen3-1.7B` (this order sets the row order) |
| `DECODE` | `runs/decode_<x>/decode.json`, for `<x>` in the order below; the order sets the bootstrap draws |

`DECODE` order: `passkey_allenai_OLMo-2-0425-1B passkey_google_gemma-3-1b-pt passkey_meta-llama_Llama-3.2-1B passkey_Qwen_Qwen2.5-1.5B passkey_Qwen_Qwen3-0.6B passkey_Qwen_Qwen3-1.7B passkey_Qwen_Qwen3-4B hi_passkey_meta-llama_Llama-3.2-1B hi_passkey_Qwen_Qwen2.5-1.5B hi_triviaqa_Qwen_Qwen2.5-1.5B triviaqa_Qwen_Qwen2.5-1.5B triviaqa_Qwen_Qwen3-1.7B hi_samsum_Qwen_Qwen2.5-1.5B samsum_Qwen_Qwen2.5-1.5B samsum_Qwen_Qwen3-1.7B`.

## Figures

| Command | Writes to `out/` | Paper |
|---|---|---|
| `fig_ceiling.py --compact` | `ceiling_compact.{svg,png}` | Fig. 1 |
| `fig_ceiling.py` | `ceiling_grid.{svg,png}` | App. B, ceiling across 10 models |
| `fig_head_map.py` | `head_map.svg`, written with its table | Figure 3 (App. B.5) |
| `fig_dropped_mass.py`, `fig_penalty.py`, `fig_absolute_bounds.py` | `dropped_mass_*.svg`, `penalty_*.svg`, `absolute_bounds.svg` | diagnostic figures, not in the paper (labelled so); their tables feed App. B |
| `fig_selectors.py --runs SEL4 --out-dir out` | `selectors_audit.svg`, `selectors_roc.csv` | Figure 4 (App. C) |

`fig_ceiling`, `fig_penalty` and `fig_absolute_bounds` also write PNGs (ImageMagick or rsvg-convert) and take `--no-png` for SVG only; the other figure scripts write SVG.

## Other models

| Case | How it works |
|---|---|
| Missing runs | `ceiling`, `absolute_bounds`, `enumeration_bracket`, `solver_substitution`, `budget_allocation`, `document_intervals`, `win_margin`, `grouped_query`, `analyze_task_contexts`, `deployed_budget_caps` and `high_budget_anchor` skip a default model whose run is missing. |
| New models | The same analyzers take `--runs MODEL=RUNFILE ...`. For `deployed_budget_caps` the format is `LABEL=HI,LO,HEADS`. |
| Figures | `fig_dropped_mass`, `fig_head_map` and `fig_penalty` take `--models A,B,...`. `fig_ceiling` draws one panel per model in its CSV. |

## Not reproducible from the captures alone

| Output | Why |
|---|---|
| `solver_misocp.csv` | It depends on solver time limits (120 s per solve, 600 s per instance), so a rerun can close a different set of instances. `solver_substitution` and `win_margin --misocp` read it. |
| `cost*.csv` | They are wall-clock timings. |
