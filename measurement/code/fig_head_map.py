"""The map (Figure 3, App. B.5) -- per-(layer, head) dropped mass AND kappa, stable across inputs.

The dropped-mass figures (``dropped_mass_map.svg``) render the O(N) offline predictor -- median
dropped mass per (layer, head) cell. Figure 3 adds the two things that map alone does not show:
whether this cheap precompute predicts where the top-mass rule is suboptimal, and whether the map
is a property of the operator, computable once, offline. This module renders both on one figure
(``head_map.svg``):

  * the **kappa overlay** -- beside each family's dropped-mass map, the same grid coloured by the
    per-cell median oracle gap ``kappa_hat = es(A*)/ES_pool``. The claim becomes visible cell by
    cell: flat cells (median dropped mass > ``flat_thresh``) should carry the kappa tail, non-flat
    cells should sit at kappa ~ 1. ``ES_pool`` is exact over the candidate pool, so
    ``kappa_hat <= kappa`` -- hot cells are certainly real, cool cells are suggestive (the same
    one-sided reading as the dropped-mass tables of §2 and Table 1).
  * the **input-stability strip** -- the map recomputed per content type (prose / code /
    multilingual) from the content-diversity run (example i has type TYPES[i % 3], as in content_diversity.py):
    the compute-once-offline claim holds iff the flat/non-flat classification of cells survives a
    content shift. The strip reports the unanimity fraction, the pairwise rank correlation of the
    cell medians, and (as an independent-documents replication) the agreement between the content-diversity run's prose
    map and the 3-document run's map of the same model.

Pre-registered statistics (fixed before the numbers were computed):
cell = median over its sampled rows at ``--budget`` (default s=8, as in Figure 3); flat iff
median dropped mass > ``--flat-thresh`` (default 0.25, the dropped_mass_map.csv convention); kappa-hot iff
median kappa_hat >= 1/``--win-tol`` (default 0.90 -> 1.11, the instance threshold of §2 --
no new threshold is introduced). Numbers of record: ``head_map.csv`` (per-family kappa-coincidence
summary) and ``head_map_stability.csv`` (per-content and cross-content stability).

Pure stdlib (no torch/numpy/matplotlib), reusing the fig_dropped_mass SVG toolkit, so the figure
regenerates anywhere from the ``runs/`` captures.

Usage:
    python code/fig_head_map.py --runs 'runs/heads_*/heads.json' --out-dir out \
        --out-map-csv out/head_map.csv --out-stability-csv out/head_map_stability.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import paths
from fig_dropped_mass import select_families  # noqa: E402
from fig_dropped_mass import (  # noqa: F401  (the shared toolkit; private names deliberate, shared with the other figure scripts)
    FAMILIES, _Svg, _avg_ranks, _finite, _grid, _ramp, auc, cell_dropped_mass, load_runs, quantile,
)

TYPES = ("prose", "code", "multi")                     # example i -> TYPES[i % 3] (content_diversity.py)
# The labels carry combining marks (m̄s, κ̂). Generic "sans-serif" resolves, under ImageMagick's
# built-in SVG renderer, to a face that drops them (the accents vanish); name a Helvetica-metric
# face that carries them first, so the figure rasterises the same everywhere.
FONT_STACK = "'Liberation Sans',Helvetica,Arial,sans-serif"
# Blues ramp for the kappa overlay (kept visually distinct from the OrRd dropped-mass ramp);
# t = (kappa_hat - 1) / (KAPPA_SAT - 1), clipped.
_KRAMP = ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#084594"]
KAPPA_SAT = 2.0


def _kramp(t: float) -> str:
    t = 0.0 if not math.isfinite(t) else max(0.0, min(1.0, t))
    seg = t * (len(_KRAMP) - 1)
    i = min(int(seg), len(_KRAMP) - 2)
    f = seg - i
    a, b = _KRAMP[i], _KRAMP[i + 1]
    ch = lambda h, k: int(h[1 + 2 * k:3 + 2 * k], 16)
    return "#{:02x}{:02x}{:02x}".format(
        round(ch(a, 0) + (ch(b, 0) - ch(a, 0)) * f),
        round(ch(a, 1) + (ch(b, 1) - ch(a, 1)) * f),
        round(ch(a, 2) + (ch(b, 2) - ch(a, 2)) * f))


# --------------------------------------------------------------------------- statistics

def cell_median(records: List[dict], budget: int, field: str) -> Dict[Tuple[int, int], float]:
    """Median of ``field`` per (layer, head) cell at one budget (same clustering as the map)."""
    buckets: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    for r in records:
        v = r.get(field, float("nan"))
        if r.get("s") == budget and isinstance(v, (int, float)) and math.isfinite(v):
            buckets[(r["layer"], r["head"])].append(v)
    return {k: st.median(v) for k, v in buckets.items() if v}


def spearman(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Spearman rank correlation (Pearson on average ranks; ties handled)."""
    pairs = [(x, y) for x, y in zip(xs, ys)
             if all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y))]
    if len(pairs) < 2:
        return float("nan")
    rx = _avg_ranks([p[0] for p in pairs])
    ry = _avg_ranks([p[1] for p in pairs])
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return num / (dx * dy) if dx > 0 and dy > 0 else float("nan")


def split_diverse(records: List[dict]) -> Dict[str, List[dict]]:
    """The content-diversity run -> {content: records}, content = TYPES[example % 3] (load_diverse_chunks)."""
    out: Dict[str, List[dict]] = {t: [] for t in TYPES}
    for r in records:
        out[TYPES[r["example"] % 3]].append(r)
    return out


def load_diverse(patterns: Sequence[str]) -> Optional[dict]:
    """The first blob with report.content == 'diverse' among the given paths/globs (else None)."""
    paths: List[str] = []
    for pat in patterns:
        paths.extend(sorted(glob.glob(pat)) or ([pat] if os.path.exists(pat) else []))
    for path in paths:
        with open(path) as f:
            blob = json.load(f)
        if (blob.get("report", {}) or {}).get("content") == "diverse":
            return blob
    return None


def coincidence_stats(records: List[dict], budget: int, flat_thr: float,
                      hot_thr: float) -> Optional[dict]:
    """Per-family kappa-coincidence summary: do the flat cells carry the kappa tail?

    Returns n_cells, frac_flat, per-class median kappa_hat, per-class kappa-hot fractions
    (hot iff median kappa_hat >= hot_thr), the cell-level AUC(median dropped mass -> hot),
    and median kappa_bal on the flat cells (the balancing subset should close them).
    """
    dm = cell_dropped_mass(records, budget)
    kp = cell_median(records, budget, "kappa")
    kb = cell_median(records, budget, "kappa_bal")
    cells = sorted(set(dm) & set(kp))
    if not cells:
        return None
    flat = [c for c in cells if dm[c] > flat_thr]
    peak = [c for c in cells if dm[c] <= flat_thr]
    hot = {c: int(kp[c] >= hot_thr) for c in cells}

    def _med(vals: List[float]) -> float:
        return st.median(vals) if vals else float("nan")

    return dict(
        n_cells=len(cells),
        frac_flat=len(flat) / len(cells),
        med_kappa_flat=_med([kp[c] for c in flat]),
        med_kappa_peaked=_med([kp[c] for c in peak]),
        frac_hot_flat=(sum(hot[c] for c in flat) / len(flat)) if flat else float("nan"),
        frac_hot_peaked=(sum(hot[c] for c in peak) / len(peak)) if peak else float("nan"),
        cell_auc=auc([dm[c] for c in cells], [hot[c] for c in cells]),
        med_kappabal_flat=_med([kb[c] for c in flat if c in kb]),
    )


def stability_stats(div_records: List[dict], budget: int, flat_thr: float,
                    prose_records: Optional[List[dict]] = None) -> Optional[dict]:
    """Cross-input stability of the map on the content-diversity run (one model, three content types).

    Returns per-content maps and flat fractions, the flat/non-flat unanimity fraction over the
    cells present in all three contents, pairwise Spearman of the cell medians, and (when the
    same model's 3-document run records are given) the classification agreement between the content-diversity run's prose map
    and the 3-document run's map -- independent documents, same content type.
    """
    by_ct = split_diverse(div_records)
    maps = {ct: cell_dropped_mass(rs, budget) for ct, rs in by_ct.items()}
    common = sorted(set.intersection(*[set(m) for m in maps.values()])) if all(maps.values()) else []
    if not common:
        return None
    flips = [c for c in common if len({maps[ct][c] > flat_thr for ct in TYPES}) > 1]
    unanimous = 1.0 - len(flips) / len(common)
    # descriptive (not pre-registered): how far the non-unanimous cells sit from the threshold
    flip_dist = (st.median([min(abs(maps[ct][c] - flat_thr) for ct in TYPES) for c in flips])
                 if flips else 0.0)
    pair_rho = {}
    for i in range(len(TYPES)):
        for j in range(i + 1, len(TYPES)):
            a, b = TYPES[i], TYPES[j]
            pair_rho[f"{a}-{b}"] = spearman([maps[a][c] for c in common],
                                            [maps[b][c] for c in common])
    prose_agree = float("nan")
    if prose_records:
        prose_map = cell_dropped_mass(prose_records, budget)
        shared = sorted(set(prose_map) & set(maps["prose"]))
        if shared:
            prose_agree = sum(1 for c in shared
                           if (prose_map[c] > flat_thr) == (maps["prose"][c] > flat_thr)) / len(shared)
    return dict(
        maps=maps, n_cells=len(common), unanimity=unanimous, pair_rho=pair_rho,
        flip_median_dist_to_thresh=flip_dist,
        frac_flat={ct: sum(1 for c in maps[ct] if maps[ct][c] > flat_thr) / len(maps[ct])
                   for ct in TYPES},
        prose_agreement=prose_agree,
    )


# --------------------------------------------------------------------------- the figure

def _heat(svg: _Svg, cmap: Dict[Tuple[int, int], float], px: float, py: float, pw: float,
          ph: float, colour, n_layers: int, n_heads: int) -> None:
    cw, chh = pw / n_heads, ph / n_layers
    for (layer, head), v in cmap.items():
        svg.rect(px + head * cw, py + layer * chh, cw + 0.6, chh + 0.6, fill=colour(v))
    svg.rect(px, py, pw, ph, fill="none", stroke="#888", sw=1.0)


def draw_head_map(by_model: Dict[str, List[dict]], diverse: Optional[dict], budget: int,
               flat_thr: float, hot_thr: float) -> _Svg:
    """The composite map (Figure 3): per family the dropped-mass map twinned with its kappa
    overlay; below, the input-stability strip (per-content maps + the agreement numbers)."""
    PW, PH, TG = 180, 158, 12                              # one heatmap, twin inner gap
    TWIN = 2 * PW + TG
    X0, Y0, GX, GY = 64, 74, 64, 70
    # families with no records at this budget get no slot at all (a re-run may carry a family that
    # was never captured -- an empty panel would otherwise be laid out for it)
    fams = [f for f in FAMILIES
            if by_model.get(f[0]) and cell_dropped_mass(by_model[f[0]], budget)]
    pos, gw, gh = _grid(len(fams), 2, X0, Y0, TWIN, PH, GX, GY)
    W = X0 + gw + X0

    div_stats = None
    if diverse is not None:
        model = (diverse.get("report", {}) or {}).get("model")
        div_stats = stability_stats(diverse["records"], budget, flat_thr,
                                    prose_records=by_model.get(model))
    strip_y = Y0 + gh + 46
    SPW, SPH = 150, 120
    bars_y = strip_y + 26 + SPH + 34
    H = int(bars_y + 13 + 34)
    svg = _Svg(W, H)

    svg.text(W / 2, 22, f"Dropped mass and κ̂ agree cell by cell"
                        f"   (s = {budget})", size=14, anchor="middle", weight="bold")
    svg.text(W / 2, 39, "left of each pair: median m̄s · "
                        "right: median κ̂ (exact over the candidate set, κ̂ ≤ κ)",
             size=10, anchor="middle", fill="#888")

    for (fid, label, qk, colour), (px, py) in zip(fams, pos):
        recs = by_model[fid]
        svg.text(px, py - 8, f"{label}  ({'QK-norm' if qk else 'no QK-norm'})",
                 size=11, weight="bold", fill=colour)
        n_layers = max(r["layer"] for r in recs) + 1
        n_heads = max(r["head"] for r in recs) + 1
        dm = cell_dropped_mass(recs, budget)
        kp = cell_median(recs, budget, "kappa")
        _heat(svg, dm, px, py, PW, PH, _ramp, n_layers, n_heads)
        _heat(svg, kp, px + PW + TG, py, PW, PH,
              lambda v: _kramp((v - 1.0) / (KAPPA_SAT - 1.0)), n_layers, n_heads)
        svg.text(px + PW / 2, py + PH + 13, "m̄s", size=9.5, anchor="middle", fill="#666")
        svg.text(px + PW + TG + PW / 2, py + PH + 13, "κ̂", size=9.5, anchor="middle",
                 fill="#666")

    # ---- input-stability strip (the content-diversity run) ----
    svg.text(X0, strip_y - 14, "The same map per content type"
                               " (content-diverse run)", size=12, anchor="start", weight="bold")
    if div_stats is None:
        svg.text(X0, strip_y + 16, "no diverse run supplied (--diverse-runs)", size=10,
                 fill="#888")
    else:
        recs0 = diverse["records"]
        n_layers = max(r["layer"] for r in recs0) + 1
        n_heads = max(r["head"] for r in recs0) + 1
        for i, ct in enumerate(TYPES):
            sx = X0 + i * (SPW + 34)
            _heat(svg, div_stats["maps"][ct], sx, strip_y + 12, SPW, SPH, _ramp,
                  n_layers, n_heads)
            svg.text(sx + SPW / 2, strip_y + 12 + SPH + 13,
                     f"{ct}  (flat {100 * div_stats['frac_flat'][ct]:.0f}%)",
                     size=9.5, anchor="middle", fill="#444")
        tx = X0 + 3 * (SPW + 34) + 12
        model = (diverse.get("report", {}) or {}).get("model", "")
        rho = div_stats["pair_rho"]
        lines = [
            f"model: {model.split('/')[-1]}, {div_stats['n_cells']} cells",
            f"flat/non-flat unanimous across contents: {100 * div_stats['unanimity']:.1f}%",
            "rank correlation of cell medians:",
            "   " + " · ".join(f"{k} {v:.2f}" for k, v in sorted(rho.items())),
            f"flips sit at the threshold (median |m̄s - {flat_thr:g}|"
            f" = {div_stats['flip_median_dist_to_thresh']:.3f})",
            f"fresh-document prose vs the base map: "
            f"{100 * div_stats['prose_agreement']:.1f}% agree",
        ]
        for i, ln in enumerate(lines):
            svg.text(tx, strip_y + 30 + 18 * i, ln, size=10.5, fill="#333")

    # ---- the two colour bars ----
    bw, bh = 210, 13
    for (bx, ramp, lo, hi, title) in (
            (W / 2 - bw - 40, _ramp, "0 · not flat", f"> {flat_thr:g} · flat",
             "median m̄s"),
            (W / 2 + 40, lambda t: _kramp(t), "κ̂ = 1", f"κ̂ ≥ {KAPPA_SAT:g}",
             "median κ̂")):
        svg.text(bx + bw / 2, bars_y - 6, title, size=10.5, anchor="middle", fill="#333",
                 weight="bold")
        for i in range(int(bw)):
            svg.rect(bx + i, bars_y, 1.4, bh, fill=ramp(i / (bw - 1)))
        svg.rect(bx, bars_y, bw, bh, fill="none", stroke="#888", sw=1.0)
        svg.text(bx, bars_y + bh + 13, lo, size=9.5, anchor="end", fill="#666")
        svg.text(bx + bw, bars_y + bh + 13, hi, size=9.5, anchor="start", fill="#666")
    return svg


# --------------------------------------------------------------------------- CSVs of record

def write_head_map_csvs(by_model: Dict[str, List[dict]], diverse: Optional[dict], budget: int,
                  flat_thr: float, hot_thr: float, out_map_csv: Optional[str],
                  out_stability_csv: Optional[str]) -> Tuple[List[dict], Optional[dict]]:
    import csv
    rows: List[dict] = []
    for fid, label, qk, _ in FAMILIES:
        recs = by_model.get(fid)
        if not recs:
            continue
        cs = coincidence_stats(recs, budget, flat_thr, hot_thr)
        if cs is None:
            continue
        rows.append(dict(family=label, qk_norm=int(qk), s=budget, n_cells=cs["n_cells"],
                         frac_flat=round(cs["frac_flat"], 4),
                         med_kappa_flat=round(cs["med_kappa_flat"], 4),
                         med_kappa_peaked=round(cs["med_kappa_peaked"], 4),
                         frac_hot_flat=round(cs["frac_hot_flat"], 4),
                         frac_hot_peaked=round(cs["frac_hot_peaked"], 4),
                         cell_auc=round(cs["cell_auc"], 4),
                         med_kappabal_flat=round(cs["med_kappabal_flat"], 4)))
    if out_map_csv and rows:
        cols = ["family", "qk_norm", "s", "n_cells", "frac_flat", "med_kappa_flat",
                "med_kappa_peaked", "frac_hot_flat", "frac_hot_peaked", "cell_auc",
                "med_kappabal_flat"]
        with open(out_map_csv, "w", newline="\n") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(cols)
            for r in rows:
                wr.writerow([r[c] for c in cols])
        print(f"wrote {out_map_csv}")

    div_stats = None
    if diverse is not None:
        model = (diverse.get("report", {}) or {}).get("model")
        div_stats = stability_stats(diverse["records"], budget, flat_thr,
                                    prose_records=by_model.get(model))
    if out_stability_csv and div_stats is not None:
        model = (diverse.get("report", {}) or {}).get("model", "")
        srows = [("n_cells", "all", div_stats["n_cells"]),
                 ("unanimity", "prose-code-multi", round(div_stats["unanimity"], 4))]
        srows += [("frac_flat", ct, round(div_stats["frac_flat"][ct], 4)) for ct in TYPES]
        srows += [("spearman", k, round(v, 4)) for k, v in sorted(div_stats["pair_rho"].items())]
        srows += [("prose_agreement", "prose", round(div_stats["prose_agreement"], 4)),
                  ("flip_median_dist_to_thresh", "descriptive",
                   round(div_stats["flip_median_dist_to_thresh"], 4))]
        with open(out_stability_csv, "w", newline="\n") as f:
            wr = csv.writer(f, lineterminator="\n")
            wr.writerow(["model", "s", "flat_thresh", "metric", "key", "value"])
            for m, k, v in srows:
                wr.writerow([model.split("/")[-1], budget, flat_thr, m, k, v])
        print(f"wrote {out_stability_csv}")
    return rows, div_stats


# --------------------------------------------------------------------------- driver

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[os.path.join(paths.RUNS, "heads_*/heads.json")],
                    help="measurement JSONs/globs: the family runs (diverse skipped by load_runs)")
    ap.add_argument("--diverse-runs", nargs="+", default=[os.path.join(paths.RUNS, "heads_diverse/heads.json")],
                    help="the content-diversity run (content=diverse) for the stability strip")
    ap.add_argument("--out-dir", default=paths.FIGURES)
    ap.add_argument("--out-map-csv", default=os.path.join(paths.RESULTS, "head_map.csv"))
    ap.add_argument("--out-stability-csv", default=os.path.join(paths.RESULTS, "head_map_stability.csv"))
    ap.add_argument("--budget", type=int, default=8, help="the map budget (s=8 in Figure 3)")
    ap.add_argument("--flat-thresh", type=float, default=0.25, help="flat iff median dm > this")
    ap.add_argument("--win-tol", type=float, default=0.90,
                    help="kappa-hot iff median kappa_hat >= 1/win_tol (the kappa_hat threshold of §2: 0.90 -> 1.11)")
    ap.add_argument("--models", default=None,
                    help="comma-separated model ids to include, in order (default: the paper's "
                         "family table); see fig_dropped_mass.select_families")
    args = ap.parse_args(argv)
    select_families(args.models)
    hot_thr = 1.0 / args.win_tol

    by_model = load_runs(args.runs, args.win_tol)
    if not by_model:
        raise SystemExit("no known-family runs matched --runs")
    diverse = load_diverse(args.diverse_runs)
    os.makedirs(args.out_dir, exist_ok=True)

    rows, div_stats = write_head_map_csvs(by_model, diverse, args.budget, args.flat_thresh, hot_thr,
                                    args.out_map_csv, args.out_stability_csv)
    print(f"\n{'family':14} {'cells':>6} {'flat':>6} {'kmed flat':>10} {'kmed peak':>10} "
          f"{'hot|flat':>9} {'hot|peak':>9} {'cellAUC':>8} {'kbal|flat':>10}")
    for r in rows:
        print(f"{r['family']:14} {r['n_cells']:>6} {r['frac_flat']:>6.2f} "
              f"{r['med_kappa_flat']:>10.3f} {r['med_kappa_peaked']:>10.3f} "
              f"{r['frac_hot_flat']:>9.2f} {r['frac_hot_peaked']:>9.2f} "
              f"{r['cell_auc']:>8.3f} {r['med_kappabal_flat']:>10.3f}")
    if div_stats:
        print(f"\nstability: unanimity {div_stats['unanimity']:.3f}, "
              f"rho {', '.join(f'{k}={v:.3f}' for k, v in sorted(div_stats['pair_rho'].items()))}, "
              f"3-document prose agreement {div_stats['prose_agreement']:.3f}")

    svg = draw_head_map(by_model, diverse, args.budget, args.flat_thresh, hot_thr)
    path = os.path.join(args.out_dir, "head_map.svg")
    with open(path, "w") as f:
        f.write(svg.render().replace('font-family="sans-serif"', f'font-family="{FONT_STACK}"'))
    print(f"wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
