# analysis-plan-v1, addendum: cache bytes of the RULER and LongBench cells

The needle engine meters the bytes the cache holds, but the RULER and LongBench pipeline records
none. This addendum, fixed before the measurement, adds them; it reads no outcome metric and
changes no score.

## Measurement

Prefill-only replay of the cells' own contexts through the launcher's construction path
(`kvbench/analysis/meter_cache_bytes.py`): the same factories, translation-rule binding and
pinned kvpress checkout. The context is preprocessed by the pinned pipeline's own `preprocess`
(chat template, generation prompt, no special tokens, default maximum context length) and
prefilled by its own call form (`model.model(input_ids=context_ids,
past_key_values=DynamicCache())` under `press(model)`). After prefill the per-layer key and value
shapes and byte sizes are recorded. Questions and answers never enter the measurement.

## Sample (deterministic, no draws)

- Cells: every (model x RULER length x budget) and (model x LongBench task in narrativeqa,
  gov_report, trec x budget), budgets 32 and 128, the four models of the paper.
- Contexts: per RULER cell the first row of each of the 13 tasks of the sampled frame; per
  LongBench cell the first 5 rows.
- Methods: ContourKV, SnapKV, KVzip and Compactor, plus one dense (no press) reference per
  context.

## Use

Per (model, condition, method): mean realized bytes, fraction of the dense cache, and ratio to
SnapKV at the same condition (`kvbench/analysis/benchmark_bytes.py`). The RULER and LongBench
win/tie/loss tables are stated at matched memory if ContourKV's realized bytes match the evicting
methods, and with the measured ratios beside them otherwise. No score is recomputed.
