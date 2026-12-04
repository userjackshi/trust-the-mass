"""Win-margin AUC threshold-sensitivity analyzer: how AUC(dropped_mass -> win) moves as the win
MARGIN kappahat >= 1/win_tol is swept (a win is an instance where a subset other than top-mass wins
by that margin), and whether the cross-family AUC ORDERING is margin-stable. No new captures, no
model loads: it reads the finished ``runs/heads_<tag>/heads.json`` measurement runs (the cross-model
grid + the 7B large-model run) through ``jsonio.load_json`` (transparent .gz) and re-reduces their
per-instance scalars.

THE QUESTION. Every AUC(m_bar_s -> win) in the paper fixes the win margin at the
pool-oracle default win_tol = 0.90: a win requires ES <= 0.90*es_mass, i.e. a headroom of
kappahat = es_mass/ES >= 1/0.90 ~ 1.11 (a >=10% margin). The question is whether that AUC -- and
the cross-family ORDERING it induces -- is an artefact of that one margin. We re-score the SAME
dropped-mass AUC(dropped_mass -> win) across a margin grid

    win_tol      1.00   0.95   0.90   0.85   0.80   0.70
    kappa_thresh 1.00   1.05   1.11   1.18   1.25   1.43   (= 1/win_tol, the required headroom)

per (family, budget s), each with a (layer,head)-cluster bootstrap 95% CI, and, with --misocp (the
out/solver_misocp.csv of ``full_key_solver.py aggregate``), against the MISOCP-certified feasible
optimum es_misocp_hi (source="misocp").

WIN LABEL (dropped_mass_auc convention; the consistency gate's calibration):
  win      = 1  iff  es_mass > 0  and  ES            <= win_tol * es_mass     (source="records")
  win_cert = 1  iff  es_mass > 0  and  es_misocp_hi  <= win_tol * es_mass     (source="misocp")
This is dropped_mass_auc.summarize_model's recomputed label, NOT the recorded ``nonmass_wins`` field (which
diverges from it on 2 Qwen2.5-1.5B rows at the win_tol boundary and would fail the gate). The score is
always dropped_mass (the O(N) predictor of §2 "Dropped mass"), and the AUC is the exact Mann-Whitney
dropped_mass_auc.auc (imported, so the gate is bit-for-bit).

CONSISTENCY GATE (hard). At (win_tol=0.90, s=8, source=records) the AUC(dropped_mass -> win) here
reproduces ``out/dropped_mass_auc_s8.csv`` (dropped_mass_auc.py --budget 8) auc_droppedmass_headroom to
<= 1e-3 for every of-record family. If it ever disagrees the filter here differs from dropped_mass_auc and
is fixed HERE, never in dropped_mass_auc_s8.csv; main() prints MISMATCH and STOPs (nonzero exit).

DEGENERACY (the saturated boundary). At win_tol=1.00 the label saturates: since ES is the size-s pool optimum,
ES <= es_mass always, so win = 1 for every es_mass>0 instance -- a single-class column with no AUC.
Any (family, s, win_tol, source) whose label is single-class (n_win in {0, n}) reports an EMPTY auc
(and auc_lo95/auc_hi95) with degenerate=1; the counts n/n_win/winrate are still reported.

ORDERING STABILITY (win_margin_stability.csv). At each (s, win_tol) the four HEADLINE families
{Qwen2.5-1.5B, Llama-3.2-1B, Qwen3-1.7B, OLMo-2-0425-1B} are ranked by their records-source AUC
(descending; degenerate families are unrankable and dropped from the ordering). The exact Kendall-tau
(tau-b, ties-aware; n<=4, stdlib) between that ordering and the ordering at win_tol=0.90 measures
margin-stability of the family ordering; it is computed over the families non-degenerate in BOTH
columns (tau = empty when fewer than two remain, e.g. the saturated win_tol=1.00 column).

PROVENANCE (explicit paths -- NEVER glob runs/heads_*: runs/heads_diverse reports the SAME model key
'Qwen/Qwen2.5-1.5B' as the prose run and would collide with it). The eight
of-record families are the enumeration_bracket / ceiling / absolute_bounds / dropped_mass_auc grid verbatim; the ninth is the 7B large-model run
(Qwen2.5-7B, is_large=True). Budgets {4,8,16,32}. Determinism: BASE_SEED=20260710; content-addressed
bootstrap seeds (BASE_SEED<<16)^crc32(scope_key), no wall-clock. Float format %.6g.
Pure stdlib (no numpy/torch/pandas): re-runs on any CPU machine.

Usage:
    python code/win_margin.py                                    # writes out/win_margin.csv + win_margin_stability.csv
    python code/win_margin.py --nboot 1000
    python code/win_margin.py --misocp out/solver_misocp.csv    # appends the MISOCP-relabelled rows
    python code/win_margin.py --runs Qwen/Qwen2.5-1.5B=heads20_Qwen_Qwen2.5-1.5B
        # reads runs/heads20_<tag>/heads.json instead, <tag> = model id with / replaced by _
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import zlib
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import paths
import provenance
import jsonio
# Import dropped_mass_auc's exact Mann-Whitney AUC so the consistency gate is bit-for-bit identical to the
# dropped-mass tables (§2, Table 1). dropped_mass_auc is stdlib-pure (no numpy) and has no import-time side effects.
from dropped_mass_auc import auc as _xm_auc

# --------------------------------------------------------------------------- registered constants
BASE_SEED = 20260710                                   # fixed base (shared across the suite)
SEED_NAMESPACE = "b14"                                 # fixed seed namespace of the published intervals; changing it changes every interval
BUDGETS = (4, 8, 16, 32)                                # the budget grid of §2
WIN_TOLS = (1.00, 0.95, 0.90, 0.85, 0.80, 0.70)        # the margin grid (kappa_thresh = 1/win_tol)
REF_TOL = 0.90                                          # dropped_mass_auc default; the stability reference column
N_BOOT = 1000                                           # cluster-bootstrap replicates (dropped_mass_auc default)
CI_LO, CI_HI = 0.025, 0.975                             # 95% percentile CI

# The four HEADLINE families whose AUC ordering the stability panel tracks (full model keys; the
# stability CSV uses their short names). Order here is only the tie-break fallback for equal AUC.
HEADLINE: Tuple[str, ...] = (
    "Qwen/Qwen2.5-1.5B",
    "meta-llama/Llama-3.2-1B",
    "Qwen/Qwen3-1.7B",
    "allenai/OLMo-2-0425-1B",
)

# The cross-model grid of record, model -> (run JSON relative to paths.RUNS, is_large). Copied VERBATIM
# from ceiling / absolute_bounds PROVENANCE (the dropped_mass_auc grid); the ninth is the 7B large-model run.
# Explicit paths only -- see the module docstring hazard note (heads_diverse would collide with Qwen2.5-1.5B).
PROVENANCE: Tuple[Tuple[str, str, bool], ...] = (
    ("Qwen/Qwen2.5-1.5B",       "heads_Qwen_Qwen2.5-1.5B/heads.json",       False),
    ("meta-llama/Llama-3.2-1B", "heads_meta-llama_Llama-3.2-1B/heads.json", False),
    ("allenai/OLMo-2-0425-1B",  "heads_allenai_OLMo-2-0425-1B/heads.json",  False),
    ("Qwen/Qwen3-1.7B",         "heads_Qwen_Qwen3-1.7B/heads.json",         False),
    ("Qwen/Qwen3-0.6B",         "heads_Qwen_Qwen3-0.6B/heads.json",         False),
    ("Qwen/Qwen3-4B",           "heads_Qwen_Qwen3-4B/heads.json",           False),
    ("google/gemma-2-2b",       "heads_google_gemma-2-2b/heads.json",       False),
    ("google/gemma-3-1b-pt",    "heads_google_gemma-3-1b-pt/heads.json",    False),
    ("Qwen/Qwen2.5-7B",         "heads_Qwen_Qwen2.5-7B/heads.json",         True),   # 7B large-model run
)

MARGIN_COLS = ["family", "is_large", "s", "win_tol", "kappa_thresh", "source",
               "n", "n_win", "winrate", "degenerate", "auc", "auc_lo95", "auc_hi95"]
STAB_COLS = ["s", "win_tol", "kendall_tau_vs_090", "ordering"]


# --------------------------------------------------------------------------- seed / numeric helpers
def _short(model: str) -> str:
    """Family label = the trailing path component."""
    return model.split("/")[-1]


def _seed(scope_key: str) -> int:
    """Content-addressed per-stream RNG seed: crc32(scope_key) mixed into BASE_SEED<<16."""
    return (BASE_SEED << 16) ^ zlib.crc32(scope_key.encode())


def _tol_tag(win_tol: float) -> str:
    """Stable string form of a win_tol for scope keys (fixed 2 decimals -> no %g drift across runs)."""
    return f"{win_tol:.2f}"


def _boot_key(source: str, family: str, s: int, win_tol: float) -> str:
    """The win_margin bootstrap scope key -- one seed per (family, s, win_tol) within a source namespace."""
    return f"{SEED_NAMESPACE}|{source}|{family}|s{int(s)}|t{_tol_tag(win_tol)}"


def _quantile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile over the finite values of xs."""
    ys = sorted(float(x) for x in xs if x is not None and math.isfinite(x))
    if not ys:
        return float("nan")
    pos = q * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def _fmt(x) -> str:
    """CSV float format: %.6g, explicit inf/nan, passthrough str/int/bool, ''=None."""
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


# --------------------------------------------------------------------------- instance loading
def load_records(path: str, expected_model: str) -> List[dict]:
    """Per-instance win-margin scalars at every budget in BUDGETS from one heads.json (recorded scalars
    only -- no model load, no recompute of es/ES/dropped_mass). Keeps the full instance identity
    (example, layer, head, row, s) so the MISOCP run can join on it. Provenance is asserted: the file's
    report.model must equal the expected model key (else the merge silently mis-joins, e.g. on
    heads_diverse, which reports Qwen/Qwen2.5-1.5B). Reads through jsonio.load_json (transparent .gz for
    the 20-document runs)."""
    blob = jsonio.load_json(path)
    rep = blob.get("report", {}) or {}
    if rep.get("model") != expected_model:
        raise SystemExit(f"provenance mismatch: {path} reports model {rep.get('model')!r}, "
                         f"expected {expected_model!r} (a colliding run such as heads_diverse? "
                         f"explicit paths only)")
    out: List[dict] = []
    for r in blob.get("records", []):
        s = r.get("s")
        if s not in BUDGETS:
            continue
        out.append({
            "s": int(s), "example": int(r["example"]), "layer": int(r["layer"]),
            "head": int(r["head"]), "row": int(r["row"]),
            "dropped_mass": float(r["dropped_mass"]),
            "es_mass": float(r["es_mass"]), "ES": float(r["ES"]),
        })
    return out


def _inst_key(family: str, r: dict) -> Tuple:
    """Global instance identity for the MISOCP join: (family, example, layer, head, row, s). Unique
    per record within a family (audit_selectors's (example,layer,head,row,s) key + the family label)."""
    return (family, r["example"], r["layer"], r["head"], r["row"], r["s"])


# --------------------------------------------------------------------------- labels
def _win_label(r: dict, win_tol: float) -> int:
    """records source: win (a subset other than top-mass wins) iff es_mass>0 and the size-s POOL
    optimum ES <= win_tol*es_mass."""
    return 1 if (r["es_mass"] > 0.0 and r["ES"] <= win_tol * r["es_mass"]) else 0


def _cert_label(r: dict, win_tol: float) -> int:
    """misocp source: certified win iff es_mass>0 and the MISOCP feasible optimum es_misocp_hi <=
    win_tol*es_mass (es_misocp_hi is a certified UPPER bound on the true size-s optimum)."""
    return 1 if (r["es_mass"] > 0.0 and r["es_misocp_hi"] <= win_tol * r["es_mass"]) else 0


# --------------------------------------------------------------------------- cluster bootstrap
def _auc_boot_ci(clusters: List[List[Tuple[float, int]]], scope_key: str,
                 nboot: int) -> Tuple[float, float]:
    """Head-cluster bootstrap 95% CI for AUC(score -> label) (reimplements analyze_selectors._auc_boot_ci
    with a content-addressed seed): instances within a (layer,head) cluster are correlated, so resample
    whole clusters with replacement, pool their (score,label) pairs, recompute the Mann-Whitney AUC
    (dropped_mass_auc.auc), and take a percentile interval.
    Single-class resamples give a non-finite AUC and are dropped; too few valid replicates -> nan."""
    K = len(clusters)
    if K < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(_seed(scope_key))
    aucs: List[float] = []
    for _ in range(nboot):
        scores: List[float] = []
        labels: List[int] = []
        for _k in range(K):
            for sc, lb in clusters[rng.randrange(K)]:
                scores.append(sc)
                labels.append(lb)
        a = _xm_auc(scores, labels)
        if isinstance(a, float) and math.isfinite(a):
            aucs.append(a)
    if len(aucs) < max(20, nboot // 10):
        return (float("nan"), float("nan"))
    return (_quantile(aucs, CI_LO), _quantile(aucs, CI_HI))


# --------------------------------------------------------------------------- row assembly
def margin_row(family: str, is_large: bool, s: int, win_tol: float, source: str,
               insts: List[dict], labeler: Callable[[dict, float], int], nboot: int) -> dict:
    """One win_margin.csv row for (family, s, win_tol, source): the win counts and, unless the label
    is single-class, AUC(dropped_mass -> label) with a (layer,head)-cluster bootstrap 95% CI. A
    single-class column (n_win in {0, n}, or an empty subsample) is DEGENERATE: auc/auc_lo95/auc_hi95
    are left empty and degenerate=1; the counts are still reported."""
    n = len(insts)
    labels = [labeler(r, win_tol) for r in insts]
    n_win = sum(labels)
    winrate = (n_win / n) if n else None
    degenerate = (n == 0 or n_win == 0 or n_win == n)

    auc = lo = hi = None
    if not degenerate:
        scores = [r["dropped_mass"] for r in insts]
        auc = _xm_auc(scores, labels)
        clusters: Dict[Tuple[int, int], List[Tuple[float, int]]] = {}
        for r, lab in zip(insts, labels):
            clusters.setdefault((r["layer"], r["head"]), []).append((r["dropped_mass"], lab))
        lo, hi = _auc_boot_ci(list(clusters.values()), _boot_key(source, family, s, win_tol), nboot)

    return {
        "family": family, "is_large": int(bool(is_large)), "s": int(s),
        "win_tol": float(win_tol), "kappa_thresh": 1.0 / win_tol, "source": source,
        "n": n, "n_win": n_win, "winrate": winrate, "degenerate": int(degenerate),
        "auc": auc, "auc_lo95": lo, "auc_hi95": hi,
    }


# --------------------------------------------------------------------------- Kendall-tau (tau-b)
def _tie_pair_sum(vals: Sequence[float]) -> int:
    """sum over tie groups of t*(t-1)/2 -- the tau-b tie correction for one axis."""
    counts: Dict[float, int] = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    return sum(t * (t - 1) // 2 for t in counts.values() if t > 1)


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Exact Kendall tau-b between two aligned score vectors (higher = better rank).

    A pair (i,j) is CONCORDANT if x and y agree on its sign, DISCORDANT if they disagree, and a TIE if
    either difference is zero (ties are excluded from the numerator and corrected in the tau-b
    denominator). tau_b = (n_c - n_d) / sqrt((n0 - n1)(n0 - n2)), n0 = C(n,2), n1/n2 = per-axis tie-pair
    sums. On distinct values (the real AUC grid) n1=n2=0 so this reduces to tau-a = (n_c - n_d)/C(n,2)
    -- e.g. a single adjacent swap in n=4 gives (5-1)/6 = 0.667. nan when fewer than two items or an
    all-tie axis leaves the denominator zero."""
    n = len(x)
    if n < 2:
        return float("nan")
    n_c = n_d = 0
    for i in range(n):
        xi, yi = x[i], y[i]
        for j in range(i + 1, n):
            dx = xi - x[j]
            dy = yi - y[j]
            if dx == 0.0 or dy == 0.0:
                continue
            if (dx > 0.0) == (dy > 0.0):
                n_c += 1
            else:
                n_d += 1
    n0 = n * (n - 1) // 2
    d1 = n0 - _tie_pair_sum(x)
    d2 = n0 - _tie_pair_sum(y)
    denom = math.sqrt(d1 * d2)
    return (n_c - n_d) / denom if denom > 0 else float("nan")


def stability_rows(auc_index: Dict[Tuple[str, int, float], Optional[float]]) -> List[dict]:
    """The win_margin_stability.csv rows: at each (s, win_tol) rank the four HEADLINE families by records-source
    AUC (descending; degenerate/None families dropped) and take Kendall-tau vs the win_tol=0.90 ordering
    over the families non-degenerate in BOTH columns. ``auc_index`` is {(short_family, s, win_tol): auc
    or None}."""
    fams = [_short(m) for m in HEADLINE]
    rows: List[dict] = []
    for s in BUDGETS:
        ref = {f: auc_index.get((f, s, REF_TOL)) for f in fams}
        for win_tol in WIN_TOLS:
            cur = {f: auc_index.get((f, s, win_tol)) for f in fams}
            rankable = [f for f in fams if cur[f] is not None]
            # ordering at this margin: best AUC first, family-name tie-break for determinism
            order = sorted(rankable, key=lambda f: (-cur[f], f))
            common = [f for f in order if ref[f] is not None]
            if len(common) >= 2:
                tau = kendall_tau([cur[f] for f in common], [ref[f] for f in common])
            else:
                tau = None                                       # saturated column: nothing to compare
            rows.append({"s": int(s), "win_tol": float(win_tol),
                         "kendall_tau_vs_090": tau, "ordering": ">".join(order)})
    return rows


# --------------------------------------------------------------------------- MISOCP join
def load_misocp(path: str) -> Dict[Tuple, float]:
    """{(family, example, layer, head, row, s): es_misocp_hi} from the MISOCP run's CSV. The family key
    is the row's ``family`` short name (falling back to short(model)); model and family denote the same
    identity (family = short(model)). The CSV is out/solver_misocp.csv from ``full_key_solver.py
    aggregate``."""
    out: Dict[Tuple, float] = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            raw = (row.get("family") or "").strip() or row["model"]
            fam = _short(raw)                                    # accept short OR full family/model
            key = (fam, int(row["example"]), int(row["layer"]), int(row["head"]),
                   int(row["row"]), int(row["s"]))
            out[key] = float(row["es_misocp_hi"])
    return out


# --------------------------------------------------------------------------- driver
def _resolve_runs(runs: Sequence[Tuple[str, str, bool]],
                  overrides: Dict[str, str]) -> List[Tuple[str, str, bool]]:
    """Apply --runs model=rundir overrides: swap a model's relpath to ``<rundir>/heads.json`` (e.g. a
    20-document run, runs/heads20_<tag>/; jsonio resolves the .gz form). is_large is preserved."""
    resolved: List[Tuple[str, str, bool]] = []
    for model, rel, is_large in runs:
        if model in overrides:
            rel = os.path.join(overrides[model], "heads.json")
        resolved.append((model, rel, is_large))
    return resolved


def build(runs: Sequence[Tuple[str, str, bool]], nboot: int,
          misocp_map: Optional[Dict[Tuple, float]] = None
          ) -> Tuple[List[dict], List[dict], Dict]:
    """Load every run family-by-family (one raw blob resident at a time), assemble the records-source
    margin grid (and, if misocp_map is given, the MISOCP-relabelled grid on the joined subsample), then
    the stability rows from the records AUC index. Returns (margin_rows, stability_rows, meta)."""
    margin: List[dict] = []
    auc_index: Dict[Tuple[str, int, float], Optional[float]] = {}
    meta_models: List[dict] = []
    misocp_cov: Dict[Tuple[str, int], Tuple[int, int]] = {}          # (family,s) -> (matched, total)
    for model, rel, is_large in runs:
        pth = rel if os.path.isabs(rel) else os.path.join(paths.RUNS, rel)
        family = _short(model)
        insts = load_records(pth, model)
        by_s = {s: [r for r in insts if r["s"] == s] for s in BUDGETS}
        for s in BUDGETS:
            for win_tol in WIN_TOLS:
                row = margin_row(family, is_large, s, win_tol, "records", by_s[s], _win_label, nboot)
                margin.append(row)
                auc_index[(family, s, win_tol)] = row["auc"]
        if misocp_map is not None:
            for s in BUDGETS:
                joined: List[dict] = []
                for r in by_s[s]:
                    hi = misocp_map.get(_inst_key(family, r))
                    if hi is not None:
                        joined.append(dict(r, es_misocp_hi=hi))
                misocp_cov[(family, s)] = (len(joined), len(by_s[s]))
                for win_tol in WIN_TOLS:
                    margin.append(margin_row(family, is_large, s, win_tol, "misocp",
                                             joined, _cert_label, nboot))
        meta_models.append({"model": model, "family": family, "is_large": is_large, "path": pth,
                            "n_by_s": {s: len(by_s[s]) for s in BUDGETS}})
    stability = stability_rows(auc_index)
    return margin, stability, {"models": meta_models, "nboot": nboot,
                               "misocp": misocp_map is not None, "misocp_cov": misocp_cov,
                               "auc_index": auc_index}


def write_csv(path: str, cols: Sequence[str], rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(list(cols))
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in cols])


# --------------------------------------------------------------------------- gate + report
def check_gate(auc_index: Dict[Tuple[str, int, float], Optional[float]],
               recorded_s8: Dict[str, float]) -> Tuple[bool, List[Tuple[str, float, float, float, bool]]]:
    """Consistency gate: records-source AUC at (s=8, win_tol=0.90) vs dropped_mass_auc_s8.csv
    auc_droppedmass_headroom, per of-record family present there (<= 1e-3). Returns (ok, per-family
    [(family, got, want, delta, ok)])."""
    out: List[Tuple[str, float, float, float, bool]] = []
    ok_all = True
    for family, want in recorded_s8.items():
        got = auc_index.get((family, 8, 0.90))
        if got is None:
            continue                                             # family not in this run set
        d = abs(got - want)
        ok = d <= 1e-3
        ok_all = ok_all and ok
        out.append((family, got, want, d, ok))
    return ok_all, out


def report(margin: List[dict], stability: List[dict], meta: Dict,
           recorded_s8: Optional[Dict[str, float]]) -> None:
    """Printed acceptance report: provenance, the s=8/0.90 gate deltas, the AUC margin
    surface for the headline families, and the ordering-stability readout."""
    print("=== win-margin AUC threshold-sensitivity -- acceptance report ===")
    print("-- provenance (explicit paths; heads_diverse deliberately excluded) --")
    for m in meta["models"]:
        large = "  [large-model run]" if m["is_large"] else ""
        print(f"  {m['family']:16s} n(s4/8/16/32)="
              f"{'/'.join(str(m['n_by_s'][s]) for s in BUDGETS):<24} {m['path']}{large}")
    print(f"  margin grid win_tol={list(WIN_TOLS)}  (kappa_thresh=1/win_tol)")
    print(f"  cluster bootstrap: nboot={meta['nboot']}, seed=(BASE_SEED<<16)^crc32(scope_key), "
          f"BASE_SEED={BASE_SEED}")

    ai = meta["auc_index"]
    if recorded_s8:
        ok, per = check_gate(ai, recorded_s8)
        print("-- consistency gate: AUC(dropped_mass->win) at (s=8, win_tol=0.90) vs dropped_mass_auc_s8.csv --")
        for family, got, want, d, okf in sorted(per):
            print(f"  {family:16s} got={got:.4f} expected={want:.4f} d={d:.2e} "
                  f"{'OK' if okf else 'MISMATCH'}")
        print(f"  gate: {'PASS' if ok else 'FAIL'} ({len(per)} families checked, all <= 1e-3)")

    head = [_short(m) for m in HEADLINE]
    print("-- AUC(dropped_mass->win) margin surface, headline families (records source; DEGEN=saturated) --")
    print(f"  {'s':>3} {'win_tol':>7} " + " ".join(f"{h[:12]:>12}" for h in head))
    for s in BUDGETS:
        for win_tol in WIN_TOLS:
            cells = []
            for h in head:
                v = ai.get((h, s, win_tol))
                cells.append("       DEGEN" if v is None else f"{v:>12.4f}")
            print(f"  {s:>3} {win_tol:>7.2f} " + " ".join(cells))

    print("-- ordering stability vs win_tol=0.90 (Kendall tau-b over the headline families) --")
    for s in BUDGETS:
        srows = [r for r in stability if r["s"] == s]
        print(f"  s={s}:")
        for r in srows:
            tau = r["kendall_tau_vs_090"]
            tau_s = "  --  " if tau is None else f"{tau:+.3f}"
            print(f"    win_tol={r['win_tol']:.2f}  tau={tau_s}  ordering: {r['ordering']}")
    if meta.get("misocp"):
        print("-- MISOCP join coverage (matched/total per family, s) --")
        for (family, s), (matched, total) in sorted(meta["misocp_cov"].items()):
            print(f"  {family:16s} s={s:<3} matched {matched}/{total}")
    print("=== report end ===")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Win-margin AUC threshold-sensitivity analyzer (the module "
                                             "docstring is the spec of record).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "win_margin.csv"),
                    help="records+misocp margin grid CSV")
    ap.add_argument("--out-stability", default=os.path.join(paths.RESULTS, "win_margin_stability.csv"),
                    help="ordering-stability CSV")
    ap.add_argument("--nboot", type=int, default=N_BOOT, help="cluster-bootstrap replicates")
    ap.add_argument("--misocp", default=None,
                    help="MISOCP solver CSV (es_misocp_hi + manifest keys; full_key_solver.py aggregate); "
                         "appends source=misocp rows")
    ap.add_argument("--runs", nargs="+", default=(), metavar="MODEL=RUNDIR",
                    help="override a model's run dir (e.g. Qwen/Qwen2.5-1.5B=heads20_Qwen_Qwen2.5-1.5B)")
    ap.add_argument("--dropped-mass-auc-s8", default=os.path.join(paths.RESULTS, "dropped_mass_auc_s8.csv"),
                    help="consistency-gate reference (auc_droppedmass_headroom at s=8)")
    args = ap.parse_args(argv)

    overrides: Dict[str, str] = {}
    for spec in args.runs:
        if "=" not in spec:
            raise SystemExit(f"--runs entry {spec!r} must be MODEL=RUNDIR")
        model, rundir = spec.split("=", 1)
        overrides[model] = rundir
    runs = list(provenance.present(_resolve_runs(PROVENANCE, overrides), "win_margin"))

    misocp_map = None
    if args.misocp:
        if os.path.exists(args.misocp):
            misocp_map = load_misocp(args.misocp)
        else:
            print(f"[win_margin] --misocp {args.misocp} not found; skipping the MISOCP rows "
                  f"(records grid still written).")

    recorded_s8: Optional[Dict[str, float]] = None
    if os.path.exists(args.dropped_mass_auc_s8):
        with open(args.dropped_mass_auc_s8) as f:
            recorded_s8 = {_short(row["model"]): float(row["auc_droppedmass_headroom"])
                            for row in csv.DictReader(f)}

    margin, stability, meta = build(runs, args.nboot, misocp_map)
    report(margin, stability, meta, recorded_s8)

    if recorded_s8:
        ok, _ = check_gate(meta["auc_index"], recorded_s8)
        if not ok:
            print("[win_margin] CONSISTENCY GATE FAILED -- records AUC at (s=8, win_tol=0.90) disagrees with "
                  "dropped_mass_auc_s8.csv by > 1e-3. NOT writing CSVs; fix the filter here, never "
                  "dropped_mass_auc_s8.csv.")
            return 1

    write_csv(args.out, MARGIN_COLS, margin)
    write_csv(args.out_stability, STAB_COLS, stability)
    print(f"wrote {args.out} ({len(margin)} rows, {len(MARGIN_COLS)} cols)")
    print(f"wrote {args.out_stability} ({len(stability)} rows, {len(STAB_COLS)} cols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
