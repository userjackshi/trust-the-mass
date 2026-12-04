"""Config for the prefill probe: the prefill-legal indexer distilled to the balancing target.

This is the **prefill probe** experiment. The balancing selector
(``best_subset.balancing_subset`` / ``sparse_attn._apply_balancing_``) beats top-mass downstream but
reads mu (the dense output O_i) -- it is decode-time only. The prefill probe asks whether a *cheap,
prefill-legal* probe on (q, k, positions) can be distilled toward the balancing subset and keep the
downstream gain.

Data split (all from ``capture.load_wikitext_chunks(n=load_n)``):
  * train docs      = wikitext chunks [train_slice)  = [64:112]
  * held-out docs   = wikitext chunks [heldout_slice)= [112:120]
  * both DISJOINT from the held-out loss run's deploy eval docs [0:56] (config.DeployConfig.n_examples), so the
    downstream CE evaluation never sees a training document.

Teacher = the **balancing selector** deployed in the held-out loss run: for each (layer, head, query row) the subset is the
top-mass seed refined by ``max_swaps`` greedy es-reducing swaps over the pool
(top-(budget_s + pool_c) mass) union (top-pool_t value-norm), exactly mirroring
``sparse_attn._apply_balancing_`` (and ``config.DeployConfig`` pool_c / pool_t / max_swaps).

Pre-registered verdict (called at s = budget_s = 8):
  PROBE-GO iff  ΔCE(probe_targeted vs topmass) doc-bootstrap 95% CI upper < -go_min_margin_ce
         AND  ΔCE(probe_targeted) / ΔCE(targeted) >= gain_share_min
  i.e. the prefill probe must (a) beat top-mass by a real margin and (b) recover at least
  ``gain_share_min`` of the decode-time balancing selector's gain over top-mass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class ProbeConfig:
    model: str = "Qwen/Qwen2.5-1.5B"
    seq_len: int = 2048                                  # capture / deploy context length
    load_n: int = 120                                    # wikitext chunks to load (train + heldout live inside)
    train_slice: Tuple[int, int] = (64, 112)             # [start:stop) train docs, disjoint from the held-out loss run [0:56]
    heldout_slice: Tuple[int, int] = (112, 120)          # [start:stop) held-out docs (early-stop / probe select)
    rows_per_head: int = 16                              # query positions sampled per (layer, head) for distil
    min_ctx: int = 256                                   # skip rows with causal context < this
    budget_s: int = 8                                    # s: kept keys per query (the primary verdict budget)
    pool_c: int = 8                                      # teacher pool: extra mass keys beyond top-s
    pool_t: int = 8                                      # teacher pool: top value-norm keys
    max_swaps: int = 6                                   # teacher: greedy es-reducing swap budget
    outlier_alpha: float = 0.25                          # mass_vnorm control: k = round(alpha*s) value-norm keys
    flat_budget: int = 8                                 # compressibility-map budget (flat-cell selection)
    flat_thresh: float = 0.25                            # flat iff median dropped_mass > this (dropped_mass_map convention)
    rank: int = 16                                       # probe low-rank bilinear rank r
    n_dist_buckets: int = 20                             # log2 distance buckets for the positional bias
    n_sink: int = 4                                      # first n_sink keys get the learned sink bias
    lr: float = 1e-3                                     # AdamW learning rate
    weight_decay: float = 1e-2                           # AdamW weight decay
    epochs: int = 8                                      # distillation epochs
    batch_rows: int = 512                                # (layer, head, row) instances per optimiser step
    swap_weight: float = 4.0                             # up-weight of teacher-swapped keys in the distil loss
    deploy_budgets: Tuple[int, ...] = (8, 16)            # budgets at which the deployed probe is CE-evaluated
    offline_gate_ratio: float = 1.0                      # offline GO iff probe recovers >= this * (best offline method)
    go_min_margin_ce: float = 0.002                      # GO iff dce_hi95 < -this (nats/token), mirrors DeployConfig
    gain_share_min: float = 0.25                        # GO also needs ΔCE(probe)/ΔCE(targeted) >= this


def model_tag(model: str) -> str:
    """Filesystem-safe tag for a HF model id (mirrors the run_*.sh / runs/ naming: '/' -> '_')."""
    return model.replace("/", "_")


__all__ = ["ProbeConfig", "model_tag"]
