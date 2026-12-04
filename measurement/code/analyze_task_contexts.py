"""Task-structured-context analyzer (App. B.5, "Task-structured contexts"): re-reduces the finished
retrieval-context captures at (family x context-class x row-class x budget), scores the three
REGISTERED gates from ``config/task_context_gates.json`` verbatim, and re-derives the map (Figure 3) on
retrieval contexts against the map of record. No new captures, no model loads: it reads the
``runs/heads_taskctx_<sanitized_model>/heads.json[.gz]`` measurement runs through ``jsonio.load_json`` and
re-reduces their per-instance scalars, exactly as ceiling.py, absolute_bounds.py, document_intervals.py and win_margin.py do.

THE OBJECT. The pooled ceiling (ceiling.py; §2, "Selection ceiling") says most of the top-mass->dense gap is
UNCLOSABLE at size s on natural prose. Reconstruction headroom could instead concentrate on the
retrieval-CRITICAL rows that value-aware selection targets, which prose under-samples. The task-context
capture has three task-structured context classes (needle / multihop / natqa) with 6 background rows matched to the
3-document prose runs plus 2 designated retrieval rows per doc; this analyzer measures whether the ceiling still
holds there.

ESTIMATORS (reused; import where clean, mirror where not):
  * closable share  = 1 - ES/es_mass          (ceiling.py's per-instance closable fraction; 0 when es_mass<=0).
  * recovery_bal    = (es_mass - es_bal)/(es_mass - ES)  (ceiling.py's balancing recovery of the CLOSABLE gap;
                      defined only when the closable gap es_mass - ES > 0).
  * win (the absolute_bounds / document_intervals / win_margin recompute, NOT the recorded nonmass_wins flag):
                      win = 1 iff es_mass > 0 and ES <= WIN_TOL*es_mass   (WIN_TOL = 0.90).
  * auc_m           = AUC(dropped_mass -> win)  via dropped_mass_auc.auc (imported; the dropped-mass AUC).
  * needle anatomy  = the capture-time n_needle_keys / needle_in_mass / needle_in_aes fields.

REGISTERED GATES (config/task_context_gates.json is the source of the constants -- LOADED, never inlined here;
the directions and thresholds are read from it so a perturbed copy flips the verdict):
  * retrieval_closable_share  pooled median closable share per budget over the retrieval contexts (ALL task-context rows), <= 0.09.
  * retrieval_tail_ratio      per budget: q90 closable on retrieval rows / q90 on background rows, <= 2.0.
  * needle_dropped_by_mass    at s=8: fraction of retrieval rows with needle_in_mass==0 AND needle_in_aes>=1, <= 0.05.
  * family_auc                per family: AUC(dropped_mass -> win) over all that family's records, >= 0.70.
"retrieval CONTEXTS" (the whole task-context capture) and "retrieval ROWS" (row_class == retrieval) are the
registration's own two scopes and are kept distinct here.

THE MAP (Figure 3) ON RETRIEVAL CONTEXTS (task_contexts_map.csv). Per (family, layer, head), the median dropped
mass over the task-context capture at s=8 and its flat/non-flat label (Definition 2.2: flat iff median dropped mass >
FLAT_THRESH = 0.25, the fig_head_map/fig_dropped_mass convention). The MAP OF RECORD is the family's
3-document prose per-cell map (fig_head_map.py builds out/head_map.csv from these runs by default; the per-
cell values are recomputed from the same runs, following fig_head_map.prose_agreement). Per family:
the flat/non-flat label-agreement rate and the Spearman rank correlation of the cell orderings -- the head map's
stability statistics, nothing more.

PROVENANCE (explicit paths -- NEVER glob runs/heads_*: a glob also matches runs/heads_diverse, whose report.model is a grid model). The five task-context
families are the task_context_gates.json protocol families. --runs overrides with
'model=rundir' pairs. Determinism: BASE_SEED=20260710; content-addressed (layer,head)-cluster
bootstrap seeds (BASE_SEED<<16)^crc32(scope_key), B=1000, no wall-clock. Float format %.6g. Pure
stdlib (no numpy/torch/pandas): runs on any CPU.

Usage:
    python code/analyze_task_contexts.py                                  # writes task_contexts.csv + task_contexts_gates.csv + task_contexts_map.csv
    python code/analyze_task_contexts.py --emit-gates-only                # quick verdict pass (gates CSV only)
    python code/analyze_task_contexts.py --runs Qwen/Qwen2.5-1.5B=heads_taskctx_Qwen_Qwen2.5-1.5B ...
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import paths
import provenance
import jsonio
# Estimator/seed/quantile logic of record -- imported so the bootstrap + median match the ceiling panel and
# the dropped-mass AUC + Spearman match the dropped-mass tables (§2, Table 1); all stdlib-pure, no import-time side effects.
from ceiling import BASE_SEED, _ci, _median_sorted, _seed, quantile
from dropped_mass_auc import auc as _xm_auc, spearman as _xm_spearman

# --------------------------------------------------------------------------- registered constants
SEED_NAMESPACE = "b16"                                 # fixed seed namespace of the published intervals; changing it changes every interval
WIN_TOL = 0.90                                         # dropped_mass_auc default: win iff ES <= 0.9*es_mass
BUDGETS = (4, 8, 16, 32)                                # enumeration budgets of record
S8 = 8                                                  # the single-budget scope + map budget
FLAT_THRESH = 0.25                                     # fig_head_map/fig_dropped_mass flat-cell convention (dm > this)
N_BOOT = 1000                                           # cluster-bootstrap replicates (ceiling/dropped_mass_auc default)
CI_LO, CI_HI = 0.025, 0.975                             # 95% percentile CI
CLASSES = ("needle", "multihop", "natqa")               # taskctx context classes (ctx_class)
ROW_CLASSES = ("retrieval", "background")               # designated vs prose-matched background rows (row_class)
NEEDLE_CLASSES = ("needle", "multihop")                 # classes where the drop/keep frac is defined

GATES_PATH = os.path.join(paths.CONFIG, "task_context_gates.json")

# The five task-context families (task_context_gates.json protocol), model -> run JSON relative to paths.RUNS. Explicit
# paths only. The run dir is heads_taskctx_<model with '/' -> '_'>.
PROVENANCE: Tuple[Tuple[str, str], ...] = (
    ("Qwen/Qwen2.5-1.5B",       "heads_taskctx_Qwen_Qwen2.5-1.5B/heads.json"),
    ("meta-llama/Llama-3.2-1B", "heads_taskctx_meta-llama_Llama-3.2-1B/heads.json"),
    ("Qwen/Qwen3-1.7B",         "heads_taskctx_Qwen_Qwen3-1.7B/heads.json"),
    ("allenai/OLMo-2-0425-1B",  "heads_taskctx_allenai_OLMo-2-0425-1B/heads.json"),
    ("google/gemma-3-1b-pt",    "heads_taskctx_google_gemma-3-1b-pt/heads.json"),
)
# The map of record: the 3-document PROSE runs of the same families (the default head_map.csv
# source), model -> run JSON relative to paths.RUNS. Absent -> the family's map comparison is skipped.
PROSE_PROVENANCE: Dict[str, str] = {
    "Qwen/Qwen2.5-1.5B":       "heads_Qwen_Qwen2.5-1.5B/heads.json",
    "meta-llama/Llama-3.2-1B": "heads_meta-llama_Llama-3.2-1B/heads.json",
    "Qwen/Qwen3-1.7B":         "heads_Qwen_Qwen3-1.7B/heads.json",
    "allenai/OLMo-2-0425-1B":  "heads_allenai_OLMo-2-0425-1B/heads.json",
    "google/gemma-3-1b-pt":    "heads_google_gemma-3-1b-pt/heads.json",
}

TASK_CONTEXT_COLS = [
    "family", "ctx_class", "row_class", "s", "n",
    "med_closable", "closable_lo95", "closable_hi95",
    "q90_closable", "q99_closable", "med_recovery_bal",
    "auc_m", "auc_lo95", "auc_hi95", "winrate",
    "n_needle_rows", "frac_needle_drop_oracle_keep",
]
GATE_COLS = ["gate", "scope", "n", "value", "threshold", "verdict"]
MAP_COLS = [
    "family", "layer", "head", "n", "med_dm_retr", "flat_retr", "med_dm_prose", "flat_prose",
    "cell_agree", "family_label_agreement", "family_spearman_cellorder", "family_n_cells",
]


# --------------------------------------------------------------------------- numeric helpers
def _short(model: str) -> str:
    """Family label = the trailing path component."""
    return model.split("/")[-1]


def _median(xs: Sequence[float]) -> float:
    return quantile(xs, 0.5)


def _fmt(x) -> str:
    """ceiling CSV float format: %.6g, explicit inf/nan, passthrough str/int/bool, ''=None."""
    if isinstance(x, bool):
        return str(int(x))
    if isinstance(x, int):
        return str(x)
    if isinstance(x, str):
        return x
    if x is None:
        return ""
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        if not math.isfinite(x):
            return "inf" if x > 0 else "-inf"
        return "%.6g" % x
    return str(x)


def _write_csv(path: str, cols: Sequence[str], rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(list(cols))
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in cols])


# --------------------------------------------------------------------------- instance loading
def instance_from_record(r: dict) -> dict:
    """Per-instance reduction of one task-context measurement record (recorded scalars only). closable /
    recovery are ceiling.py's; win is the absolute_bounds recompute (NOT the recorded nonmass_wins). The needle
    anatomy fields are carried through when present (None otherwise)."""
    es_mass = float(r["es_mass"])
    ES = float(r["ES"])
    es_bal = float(r.get("es_bal", es_mass))
    closable = (1.0 - ES / es_mass) if es_mass > 0.0 else 0.0
    gap = es_mass - ES
    recovery = ((es_mass - es_bal) / gap) if gap > 0.0 else None
    win = 1 if (es_mass > 0.0 and ES <= WIN_TOL * es_mass) else 0
    return {
        "s": int(r["s"]), "layer": int(r["layer"]), "head": int(r["head"]),
        "ctx_class": r.get("ctx_class"), "row_class": r.get("row_class"),
        "dropped_mass": float(r["dropped_mass"]),
        "closable": closable, "recovery": recovery, "win": win,
        "n_needle_keys": (int(r["n_needle_keys"]) if r.get("n_needle_keys") is not None else None),
        "needle_in_mass": (int(r["needle_in_mass"]) if r.get("needle_in_mass") is not None else None),
        "needle_in_aes": (int(r["needle_in_aes"]) if r.get("needle_in_aes") is not None else None),
    }


def load_family(path: str, expected_model: str) -> List[dict]:
    """Per-instance scalars at every budget in BUDGETS from one task-context heads.json[.gz]. Provenance
    is asserted (report.model == expected_model; report.content == 'taskctx'), else the merge would
    silently mis-join a prose run. Tagged with the family label."""
    blob = jsonio.load_json(path)
    rep = blob.get("report", {}) or {}
    if rep.get("model") != expected_model:
        raise SystemExit(f"provenance mismatch: {path} reports model {rep.get('model')!r}, "
                         f"expected {expected_model!r} (explicit paths only)")
    if rep.get("content") != "taskctx":
        raise SystemExit(f"provenance mismatch: {path} content={rep.get('content')!r} (expected "
                         f"'taskctx'; this is not a task-context retrieval run)")
    fam = _short(expected_model)
    out: List[dict] = []
    for r in blob.get("records", []):
        if r.get("s") in BUDGETS:
            inst = instance_from_record(r)
            inst["family"] = fam
            out.append(inst)
    return out


def load_prose_cell_map(path: str, expected_model: str, budget: int) -> Dict[Tuple[int, int], float]:
    """Median dropped mass per (layer, head) at ``budget`` from a 3-document prose run -- the map of
    record (recomputed from the same run that head_map.csv is built from by default). Provenance asserted."""
    blob = jsonio.load_json(path)
    rep = blob.get("report", {}) or {}
    if rep.get("model") != expected_model:
        raise SystemExit(f"provenance mismatch (map of record): {path} reports {rep.get('model')!r}, "
                         f"expected {expected_model!r}")
    cells: Dict[Tuple[int, int], List[float]] = {}
    for r in blob.get("records", []):
        if r.get("s") == budget and isinstance(r.get("dropped_mass"), (int, float)):
            cells.setdefault((int(r["layer"]), int(r["head"])), []).append(float(r["dropped_mass"]))
    return {k: _median(v) for k, v in cells.items() if v}


# --------------------------------------------------------------------------- cluster bootstrap
def _clusters(insts: List[dict]) -> Tuple[List[List[float]], List[List[Tuple[float, int]]]]:
    """(layer,head) cells -> (per-cell closable lists, per-cell (dropped_mass, win) lists), first-seen
    order. The two share the cell partition so a single resample scores both metrics (paired)."""
    idx: Dict[Tuple[int, int], int] = {}
    clo: List[List[float]] = []
    sco: List[List[Tuple[float, int]]] = []
    for r in insts:
        key = (r["layer"], r["head"])
        j = idx.get(key)
        if j is None:
            j = idx[key] = len(clo)
            clo.append([])
            sco.append([])
        clo[j].append(r["closable"])
        sco[j].append((r["dropped_mass"], r["win"]))
    return clo, sco


def bootstrap_cis(insts: List[dict], scope_key: str, nboot: int
                  ) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Paired (layer,head)-cluster bootstrap: resample whole cells ONCE per replicate (content-addressed
    stream) and recompute BOTH the median closable share and AUC(dropped_mass -> win) on the SAME
    resample. Returns (closable_ci, auc_ci). Single-class AUC draws are dropped for the AUC metric only."""
    clo, sco = _clusters(insts)
    k = len(clo)
    nan = (float("nan"), float("nan"))
    if k < 2:
        return nan, nan
    rng = random.Random(_seed(scope_key))
    d_med: List[float] = []
    d_auc: List[float] = []
    for _ in range(nboot):
        idx = rng.choices(range(k), k=k)                   # one resample, reused for both metrics
        cl = sorted(x for j in idx for x in clo[j])
        if cl:
            d_med.append(_median_sorted(cl))
        pairs = [pr for j in idx for pr in sco[j]]
        a = _xm_auc([p[0] for p in pairs], [p[1] for p in pairs])
        if isinstance(a, float) and math.isfinite(a):
            d_auc.append(a)
    return _ci(d_med, nboot), _ci(d_auc, nboot)


# --------------------------------------------------------------------------- analyze_task_contexts rows
def _frac_drop_keep(insts: List[dict]) -> Optional[float]:
    """Fraction of instances (with needle anatomy) whose needle is DROPPED by top-mass but KEPT by the
    oracle: needle_in_mass==0 AND needle_in_aes>=1. None when no instance carries anatomy."""
    have = [r for r in insts if r["needle_in_mass"] is not None and r["needle_in_aes"] is not None]
    if not have:
        return None
    return sum(1 for r in have if r["needle_in_mass"] == 0 and r["needle_in_aes"] >= 1) / len(have)


def task_context_row(family: str, ctx_class: str, row_class: str, s: int, insts: List[dict],
                nboot: int) -> dict:
    """One (family, ctx_class, row_class, s) row: counts, closable median/quantiles with a cluster-
    bootstrap 95% CI, balancing recovery, the dropped-mass AUC with its CI, the win rate, and the
    needle-drop/oracle-keep frequency (retrieval rows of needle/multihop only; empty otherwise)."""
    n = len(insts)
    closable = [r["closable"] for r in insts]
    recov = [r["recovery"] for r in insts if r["recovery"] is not None]
    auc_m = _xm_auc([r["dropped_mass"] for r in insts], [r["win"] for r in insts])
    winrate = (sum(r["win"] for r in insts) / n) if n else float("nan")
    n_needle_rows = sum(1 for r in insts if r["n_needle_keys"] is not None and r["n_needle_keys"] > 0)
    frac = (_frac_drop_keep(insts)
            if (row_class == "retrieval" and ctx_class in NEEDLE_CLASSES) else None)
    clo_ci, auc_ci = bootstrap_cis(insts, f"{SEED_NAMESPACE}|{family}|{ctx_class}|{row_class}|s{s}", nboot)
    return {
        "family": family, "ctx_class": ctx_class, "row_class": row_class, "s": int(s), "n": n,
        "med_closable": _median(closable), "closable_lo95": clo_ci[0], "closable_hi95": clo_ci[1],
        "q90_closable": quantile(closable, 0.90), "q99_closable": quantile(closable, 0.99),
        "med_recovery_bal": (_median(recov) if recov else float("nan")),
        "auc_m": auc_m, "auc_lo95": auc_ci[0], "auc_hi95": auc_ci[1], "winrate": winrate,
        "n_needle_rows": n_needle_rows, "frac_needle_drop_oracle_keep": frac,
    }


def task_context_rows(all_insts: List[dict], nboot: int) -> List[dict]:
    """The full (family x ctx_class x row_class x s) grid, over the combinations actually present."""
    fams = sorted({r["family"] for r in all_insts})
    rows: List[dict] = []
    for fam in fams:
        fi = [r for r in all_insts if r["family"] == fam]
        for ctx in CLASSES:
            ci = [r for r in fi if r["ctx_class"] == ctx]
            for rc in ROW_CLASSES:
                for s in BUDGETS:
                    grp = [r for r in ci if r["row_class"] == rc and r["s"] == s]
                    if grp:
                        rows.append(task_context_row(fam, ctx, rc, s, grp, nboot))
    return rows


# --------------------------------------------------------------------------- gates (loaded, not inlined)
def load_gates(path: str) -> dict:
    """The registered gate constants (config/task_context_gates.json). Loaded, never inlined -- the thresholds
    and directions that the verdicts use come from HERE."""
    with open(path) as f:
        return json.load(f)


def _pass(value: float, threshold: float, direction: str) -> str:
    """PASS/FAIL for ``value <direction> threshold`` (nan value -> FAIL, never a silent pass)."""
    if not (isinstance(value, (int, float)) and math.isfinite(value)):
        return "FAIL"
    if direction == "<=":
        return "PASS" if value <= threshold else "FAIL"
    if direction == ">=":
        return "PASS" if value >= threshold else "FAIL"
    raise ValueError(f"unknown gate direction {direction!r}")


def gate_rows(all_insts: List[dict], gates: dict) -> List[dict]:
    """The task_contexts_gates.csv rows, EXACTLY as task_context_gates.json specifies (thresholds/directions read from the
    loaded ``gates`` dict). One row per gate per (budget or family) the gate demands."""
    g1 = gates["gates"]["retrieval_closable_share"]
    g2 = gates["gates"]["retrieval_vs_background"]
    g3 = gates["gates"]["family_auc"]
    rows: List[dict] = []

    # retrieval_closable_share: pooled median closable share per budget over the retrieval CONTEXTS (all task-context rows).
    for s in BUDGETS:
        grp = [r for r in all_insts if r["s"] == s]
        val = _median([r["closable"] for r in grp]) if grp else float("nan")
        rows.append({"gate": "retrieval_closable_share", "scope": f"s={s}", "n": len(grp), "value": val,
                     "threshold": g1["threshold"], "verdict": _pass(val, g1["threshold"], g1["direction"])})

    # retrieval_tail_ratio: per budget, q90 closable on retrieval ROWS / q90 on background ROWS.
    for s in BUDGETS:
        retr = [r["closable"] for r in all_insts if r["s"] == s and r["row_class"] == "retrieval"]
        bg = [r["closable"] for r in all_insts if r["s"] == s and r["row_class"] == "background"]
        q_r = quantile(retr, 0.90)
        q_b = quantile(bg, 0.90)
        if q_b > 0.0:
            ratio = q_r / q_b
        else:
            ratio = float("inf") if q_r > 0.0 else 0.0     # heavier retrieval tail with a flat bg = breach
        rows.append({"gate": "retrieval_tail_ratio", "scope": f"s={s}", "n": len(retr), "value": ratio,
                     "threshold": g2["threshold_a"],
                     "verdict": _pass(ratio, g2["threshold_a"], g2["direction_a"])})

    # needle_dropped_by_mass: at s=8, fraction of retrieval ROWS with needle_in_mass==0 AND needle_in_aes>=1.
    retr8 = [r for r in all_insts if r["s"] == S8 and r["row_class"] == "retrieval"
             and r["needle_in_mass"] is not None and r["needle_in_aes"] is not None]
    val = (sum(1 for r in retr8 if r["needle_in_mass"] == 0 and r["needle_in_aes"] >= 1) / len(retr8)
           if retr8 else float("nan"))
    rows.append({"gate": "needle_dropped_by_mass", "scope": "s=8", "n": len(retr8), "value": val,
                 "threshold": g2["threshold_b"], "verdict": _pass(val, g2["threshold_b"], g2["direction_b"])})

    # family_auc: per family, AUC(dropped_mass -> win) over all that family's records.
    for fam in sorted({r["family"] for r in all_insts}):
        fi = [r for r in all_insts if r["family"] == fam]
        val = _xm_auc([r["dropped_mass"] for r in fi], [r["win"] for r in fi])
        rows.append({"gate": "family_auc", "scope": f"family={fam}", "n": len(fi), "value": val,
                     "threshold": g3["threshold"], "verdict": _pass(val, g3["threshold"], g3["direction"])})
    return rows


# --------------------------------------------------------------------------- map rows
def map_rows(all_insts: List[dict], prose_maps: Dict[str, Dict[Tuple[int, int], float]]) -> List[dict]:
    """Per (family, layer, head) the median dropped mass over the task-context capture at s=8 + the flat/non-flat
    label, joined to the family's 3-document prose map of record; per family the label-agreement rate and Spearman
    rank correlation of the cell orderings (the head map's stability statistics)."""
    rows: List[dict] = []
    for fam in sorted({r["family"] for r in all_insts}):
        s8 = [r for r in all_insts if r["family"] == fam and r["s"] == S8]
        cells: Dict[Tuple[int, int], List[float]] = {}
        for r in s8:
            cells.setdefault((r["layer"], r["head"]), []).append(r["dropped_mass"])
        retr_map = {k: _median(v) for k, v in cells.items() if v}
        prose_map = prose_maps.get(fam)                              # None when the 3-document prose run is absent
        shared = sorted(set(retr_map) & set(prose_map)) if prose_map else []
        if shared:
            agree = sum(1 for k in shared
                        if (retr_map[k] > FLAT_THRESH) == (prose_map[k] > FLAT_THRESH)) / len(shared)
            rho = _xm_spearman([retr_map[k] for k in shared], [prose_map[k] for k in shared])
            n_cells = len(shared)
        else:
            agree, rho, n_cells = None, None, (len(retr_map) if not prose_map else 0)
        for (layer, head) in sorted(retr_map):
            dm = retr_map[(layer, head)]
            prose_v = prose_map.get((layer, head)) if prose_map else None
            rows.append({
                "family": fam, "layer": layer, "head": head,
                "n": sum(1 for r in s8 if r["layer"] == layer and r["head"] == head),
                "med_dm_retr": dm, "flat_retr": int(dm > FLAT_THRESH),
                "med_dm_prose": prose_v, "flat_prose": (int(prose_v > FLAT_THRESH) if prose_v is not None else None),
                "cell_agree": (int((dm > FLAT_THRESH) == (prose_v > FLAT_THRESH)) if prose_v is not None else None),
                "family_label_agreement": agree, "family_spearman_cellorder": rho,
                "family_n_cells": n_cells,
            })
    return rows


# --------------------------------------------------------------------------- driver
def _resolve(rel: str) -> str:
    """Absolute run-JSON path: ``rel`` absolute or relative to paths.RUNS, a run dir or a JSON file
    (jsonio resolves the .gz sibling)."""
    p = rel if os.path.isabs(rel) else os.path.join(paths.RUNS, rel)
    if os.path.isdir(p):
        p = os.path.join(p, "heads.json")
    return p


def _parse_runs(items: Sequence[str]) -> Tuple[Tuple[str, str], ...]:
    """--runs 'model=rundir' (or 'model=path.json[.gz]') pairs."""
    out: List[Tuple[str, str]] = []
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--runs entry must be model=path, got {it!r}")
        model, path = it.split("=", 1)
        if not model or not path:
            raise SystemExit(f"--runs entry must be model=path, got {it!r}")
        out.append((model, path))
    return tuple(out)


def _exists(path: str) -> bool:
    return os.path.exists(path) or os.path.exists(path + ".gz")


def load_all(prov: Sequence[Tuple[str, str]]) -> Tuple[List[dict], List[Tuple[str, str, str, int]]]:
    """Load every present task-context family (streamed file-by-file); absent runs are skipped with a note (so a
    partial capture still yields a verdict). Returns (all_instances, meta)."""
    all_insts: List[dict] = []
    meta: List[Tuple[str, str, str, int]] = []
    for model, rel in prov:
        path = _resolve(rel)
        if not _exists(path):
            print(f"[analyze_task_contexts] run absent, skipping: {path}")
            continue
        insts = load_family(path, model)
        all_insts.extend(insts)
        meta.append((_short(model), model, path, len(insts)))
    return all_insts, meta


def build(prov: Sequence[Tuple[str, str]], prose_prov: Dict[str, str], nboot: int, emit_gates_only: bool
          ) -> Tuple[List[dict], List[dict], List[dict], List[Tuple[str, str, str, int]], dict]:
    """Load the task-context families, then assemble the gate rows (always) and -- unless emit_gates_only -- the
    per-cell taskctx grid and the map rows (loading the 3-document prose map of record per family)."""
    all_insts, meta = load_all(prov)
    gates = load_gates(GATES_PATH)
    grows = gate_rows(all_insts, gates)
    if emit_gates_only:
        return [], grows, [], meta, gates
    trows = task_context_rows(all_insts, nboot)
    prose_maps: Dict[str, Dict[Tuple[int, int], float]] = {}
    for fam_model, rel in prose_prov.items():
        fam = _short(fam_model)
        if fam not in {m[0] for m in meta}:                # only families we actually loaded
            continue
        path = _resolve(rel)
        if _exists(path):
            prose_maps[fam] = load_prose_cell_map(path, fam_model, S8)
        else:
            print(f"[analyze_task_contexts] 3-document prose map of record absent for {fam}, comparison skipped: {path}")
    mrows = map_rows(all_insts, prose_maps)
    return trows, grows, mrows, meta, gates


def report(trows: List[dict], grows: List[dict], mrows: List[dict],
           meta: List[Tuple[str, str, str, int]]) -> None:
    print("=== task-structured-context panel -- acceptance report ===")
    print("-- provenance (explicit paths; five task-context families) --")
    for fam, model, path, n in meta:
        print(f"  {fam:16s} n_records={n:<9} {path}")
    if not meta:
        print("  (no task-context runs present yet -- capture them as in RUNS.md; verdicts are vacuous)")
    print(f"  cluster bootstrap: nboot={N_BOOT}, seed=(BASE_SEED<<16)^crc32(scope_key), "
          f"BASE_SEED={BASE_SEED}; win_tol={WIN_TOL}, flat_thresh={FLAT_THRESH}")

    print("-- REGISTERED GATE VERDICTS (config/task_context_gates.json; per-scope n reported) --")
    print(f"  {'gate':>6} {'scope':>22} {'n':>9} {'value':>12} {'thr':>8}  verdict")
    for r in grows:
        print(f"  {r['gate']:>6} {r['scope']:>22} {r['n']:>9} {r['value']:>12.4g} "
              f"{r['threshold']:>8.4g}  {r['verdict']}")
    n_fail = sum(1 for r in grows if r["verdict"] == "FAIL")
    print(f"  -> {len(grows) - n_fail}/{len(grows)} gate rows PASS "
          f"({'all PASS' if n_fail == 0 else f'{n_fail} FAIL -- a scoped workload-conditional finding'})")

    if trows:
        print("-- closable share by class x row (retrieval vs background; s=8) --")
        print(f"  {'family':16s} {'class':>9} {'row':>10} {'n':>7} {'med_clo':>9} {'q90':>7} "
              f"{'auc_m':>7} {'win%':>6} {'drop/keep':>9}")
        for r in trows:
            if r["s"] != S8:
                continue
            fk = r["frac_needle_drop_oracle_keep"]
            fk_s = "   --" if fk is None else f"{fk:>9.3f}"
            print(f"  {r['family']:16s} {r['ctx_class']:>9} {r['row_class']:>10} {r['n']:>7} "
                  f"{r['med_closable']:>9.4f} {r['q90_closable']:>7.3f} {r['auc_m']:>7.3f} "
                  f"{r['winrate'] * 100:>5.1f}% {fk_s}")
    if mrows:
        print("-- the map on retrieval contexts vs the map of record (per family: label agreement + rank corr) --")
        seen = set()
        for r in mrows:
            if r["family"] in seen:
                continue
            seen.add(r["family"])
            agr = r["family_label_agreement"]
            rho = r["family_spearman_cellorder"]
            agr_s = "  --" if agr is None else f"{agr:.3f}"
            rho_s = "  --" if rho is None else f"{rho:+.3f}"
            print(f"  {r['family']:16s} cells={r['family_n_cells']:<5} label_agreement={agr_s} "
                  f"spearman_cellorder={rho_s}")
    print("=== report end ===")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Task-structured-context analyzer (the module "
                                             "docstring is the spec of record).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "task_contexts.csv"))
    ap.add_argument("--out-gates", default=os.path.join(paths.RESULTS, "task_contexts_gates.csv"))
    ap.add_argument("--out-map", default=os.path.join(paths.RESULTS, "task_contexts_map.csv"))
    ap.add_argument("--nboot", type=int, default=N_BOOT, help="cluster-bootstrap replicates")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="override provenance with 'model=rundir' (or 'model=path.json[.gz]') pairs")
    ap.add_argument("--emit-gates-only", action="store_true",
                    help="quick verdict pass: write task_contexts_gates.csv only (skip the grid + map)")
    args = ap.parse_args(argv)

    prov = _parse_runs(args.runs) if args.runs else provenance.present(PROVENANCE, "analyze_task_contexts")
    trows, grows, mrows, meta, _gates = build(prov, PROSE_PROVENANCE, args.nboot, args.emit_gates_only)

    _write_csv(args.out_gates, GATE_COLS, grows)
    if not args.emit_gates_only:
        _write_csv(args.out, TASK_CONTEXT_COLS, trows)
        _write_csv(args.out_map, MAP_COLS, mrows)
    report(trows, grows, mrows, meta)
    print(f"wrote {args.out_gates} ({len(grows)} rows, {len(GATE_COLS)} cols)")
    if not args.emit_gates_only:
        print(f"wrote {args.out} ({len(trows)} rows, {len(TASK_CONTEXT_COLS)} cols)")
        print(f"wrote {args.out_map} ({len(mrows)} rows, {len(MAP_COLS)} cols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
