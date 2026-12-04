"""Config for the forced-weight measurement experiment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from best_subset import OracleConfig


@dataclass
class HeadsConfig:
    model: str = "Qwen/Qwen2.5-1.5B"
    seq_len: int = 4096
    n_examples: int = 3                                  # # wikitext chunks
    layers: str = "all"                                  # "all" | "a-b" | "a,b,c"
    budgets: List[int] = field(default_factory=lambda: [4, 8, 16, 32])       # the budget grid of §2
    rows_per_head: int = 6                               # query positions sampled per head
    min_ctx: int = 256                                   # skip rows with context < this
    want_keys: bool = True                               # also capture K (enables the leverage run)
    content: str = "prose"                               # "prose" (wikitext) | "diverse" (prose+code+multi, the content-diversity run)
    capture: str = "dense"                               # "dense" (eager output_attentions, the 3-document runs' path) |
                                                         # "rows" (sampled-row recompute; required at long N, the large-model run)
    oracle: OracleConfig = field(default_factory=OracleConfig)
    # pre-registered verdict thresholds:
    kappa_hold: float = 1.30                             # top-mass near-optimal if p99 kappa <= this ...
    nonmass_frac_hold: float = 0.05                      # ... and < this fraction have ES <= win_tol * es(A*)


@dataclass
class DeployConfig:
    """The held-out loss run: does a cheap selector beat top-mass on downstream perplexity at
    matched budget?"""
    model: str = "Qwen/Qwen2.5-1.5B"
    seq_len: int = 2048                                  # held-out continuation context
    n_examples: int = 56                                 # docs -> ~1e5 scored tokens at seq_len 2048
    content: str = "prose"                               # "prose" (wikitext) | "diverse" (the content-diversity run corpus)
    min_ctx: int = 256                                   # only score tokens at query index >= this
    budgets: List[int] = field(default_factory=lambda: [8, 16, 32])       # topmass / mass_vnorm methods
    bal_budgets: List[int] = field(default_factory=lambda: [8, 16])       # targeted (map) method
    global_bal_budgets: List[int] = field(default_factory=lambda: [8])    # global-balancing stress
    methods: List[str] = field(default_factory=lambda:
                            ["dense", "topmass", "mass_vnorm", "targeted", "balancing"])
    # the selector-loss runs' deployed-selector methods (merged with the held-out loss runs' dense/mass_vnorm/
    # targeted/balancing at analysis time -- those are NOT rerun here):
    method_budgets: List[int] = field(default_factory=lambda: [8, 16, 32])  # snapkv/h2o/quest/streaming
    cf_budgets: List[int] = field(default_factory=lambda: [8])            # tova_cf/h2o_cf (cache-faithful)
    hybrid_budgets: List[int] = field(default_factory=lambda: [8])        # hybrid_<base> methods
    snap_kernel: int = 7                                 # SnapKV pooling kernel (stride 1, same pad)
    snap_pool: str = "max"                               # SnapKV pooling mode: "max" | "avg"
    h2o_recent_frac: float = 0.5                         # H2O heavy:recent 1:1 -> r = floor(frac*s)
    cf_docs: int = 0                                     # 0 = all docs; >0 = cap docs for cf methods only
    cell_map: str = ""                                   # external measurement JSON for the flat-cell map
    self_map: bool = False                               # reconciliatory: derive the map at deploy ctx
    map_docs: int = 16                                   # docs for the self-map dense build pass
    map_stride: int = 64                                 # sample every k-th scored row when map-building
    flat_budget: int = 8                                 # map budget; flat iff median dropped_mass > thresh
    flat_thresh: float = 0.25                            # matches dropped_mass_map.csv frac_cells_headroom
    outlier_alpha: float = 0.25                          # mass_vnorm: k = round(alpha*s) value-norm keys
    max_swaps: int = 6                                   # balancing swap budget
    pool_c: int = 8                                      # balancing pool: extra mass keys
    pool_t: int = 8                                      # balancing pool: top value-norm keys
    row_chunk: int = 1024                                # balancing rows per block (memory knob)
    # pre-registered GO/STOP:
    primary_budget: int = 8                              # s* at which the verdict is called
    go_min_margin_ce: float = 0.002                      # GO iff dce_hi95 < -this (nats/token)


__all__ = ["HeadsConfig", "DeployConfig"]
