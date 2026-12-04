# analysis-plan-v1: how the paper's tables are read

Fixed before any outcome was read. It covers needle-v1, needle-extended-v1 and benchmarks-v1,
and every later registration that reuses their dataset seeds; `kvbench/analysis/` implements it.

## 1. Pairing

Pairing follows document seeds, and seeds follow registrations.

- Within needle-v1 (seeds 20260722-20260725) every method saw identical documents per cell, so
  every contrast is document-paired.
- Within needle-extended-v1 (seeds 20260726-20260729) the cells at 16,384 and 32,768 tokens, on
  Qwen3-14B and at T=256 pair with each other.
- Across registrations at the same nominal condition (needle-extended-v1 at 4,096 and 8,192
  tokens against needle-v1) the documents differ, so those contrasts are unpaired and reported
  as such.
- benchmarks-v1 uses one seed set and the first rows of each task, so every method sees the same
  rows.

## 2. Estimator

- Same documents: per-document paired differences; CI by document-level cluster bootstrap,
  B=1000, seed 20260710.
- Different documents (same benchmark, model, length and budget): two-sample bootstrap that
  resamples documents within each registration's cell, difference of cell means, B=1000, seed
  20260710, flagged unpaired.
- Aggregates: the mean over cells within one stratum, CI by cluster bootstrap over cells; an
  aggregate never mixes strata, and per-task and per-depth values are reported beside any mean.

A contrast is a win or a loss when its 95% interval excludes zero; one whose difference is below
0.05 is marked sub-noise-floor.

## 3. Strata

- Needle: the needle-v1 and needle-extended-v1 cells (one benchmark, one engine, the scoring rule
  of needle-rules-v1), in the same tables, with the unpaired flag where rule 1 requires it.
- RULER and LongBench (benchmarks-v1): their own sampling rule, beside the needle tables; examples
  are never pooled across strata.
- The summary across strata counts CI-clean wins, ties and losses per method pair, with each
  entry's per-stratum evidence attached.

## 4. Costs and refusals

- Costs compare realized cache bytes from the metering records (per-layer rectangles and global
  rectangles), never nominal budgets.
- Refusals (`refusal.json`) appear as n/a rows citing their declaration. When a method's
  `implementation_version` changes, only the runs of the latest version are read.
