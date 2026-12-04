"""Selector-study figure: the deployed-selector headroom panel (Figure 4, App. C; the dropped-mass prediction of
analyze_selectors) -- pure stdlib, no torch/numpy/matplotlib, reusing the fig_dropped_mass SVG toolkit and the
analyze_selectors stat kernels so the figure agrees with selectors.csv / selectors_gate.json cell-for-cell.

One self-contained SVG (``selectors_audit.svg``), two panels:

  * **Panel A** -- ROC curves at s=8 on Qwen2.5-1.5B. The O(N) dropped mass is the shared predictor;
    each mass-based method's headroom label (es_method >= 1.11*ES) gives one coloured ROC, the
    "certificate" row ROC (dropped mass -> es_mass >= 1.11*ES, i.e. TOVA-pq / top-mass identity) is drawn black,
    StreamingLLM (the positional control) dashed grey, and the chance diagonal light.
  * **Panel B** -- AUC dot-plot. Rows = certificate, snapkv, h2o, tova_cf, quest, streaming; one
    marker per family at its pooled-over-budgets AUC with a head-cluster-bootstrap 95% whisker; a
    grey 0.76-0.85 band (the dropped-mass AUC's cross-family range) and the dashed 0.5 chance line are
    the two references each row is read against (App. C reports where the rows fall).

The plotted AUC numbers (Panel B) are also written to ``selectors_roc.csv`` (family, method, s, auc,
auc_lo95, auc_hi95; s='pooled') so the paper can cite exact values.

Usage:
    python code/fig_selectors.py --runs 'runs/selectors_*/selectors.json' --out-dir out
    # svg -> pdf for LaTeX (needs librsvg):
    #   rsvg-convert -f pdf -o selectors_audit.pdf selectors_audit.svg
"""

from __future__ import annotations

import argparse
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from fig_dropped_mass import FAMILIES, _Panel, _Svg, auc, roc_curve
import paths

from analyze_selectors import (
    _auc_boot_ci, _es_value, _finite, family_label, load_selector_runs,
)

# Figure rows / colours. "certificate" == the TOVA-per-query top-mass identity (es_method := es_mass,
# label = es_mass >= 1.11*ES). StreamingLLM is the mass-free positional control (dashed grey).
FIG_METHODS: List[Tuple[str, str, bool]] = [        # (label, es-field, identity/certificate?)
    ("certificate", "es_mass",      True),
    ("snapkv",      "es_snapkv",    False),
    ("h2o",         "es_h2o",       False),
    ("tova_cf",     "es_tova_cf",   False),
    ("quest",       "es_quest",     False),
    ("streaming",   "es_streaming", False),
]
METHOD_COLOR = {
    "certificate": "#000000", "snapkv": "#1f77b4", "h2o": "#d62728",
    "tova_cf": "#2ca02c", "quest": "#9467bd", "streaming": "#888888",
}
_FAMILY_COLOR = {label: colour for _fid, label, _qk, colour in FAMILIES}
DISPLAY = {"certificate": "certificate", "snapkv": "SnapKV", "h2o": "H2O",      # row labels of Figure 4
           "tova_cf": "TOVA (cache-faithful)", "quest": "Quest", "streaming": "StreamingLLM"}
BAND_LO, BAND_HI = 0.76, 0.85                       # dropped-mass cross-family AUC band (grey)


def _clusters(records: List[dict], es_field: str, identity: bool, win_tol: float
              ) -> "Dict[Tuple[int, int], List[Tuple[float, int]]]":
    """(layer, head) -> [(dropped_mass, headroom_label)] over the ES>0 records (label = es_method >=
    (1/win_tol)*ES; the certificate/identity row uses es_mass so its label is es_mass >= (1/win_tol)*ES)."""
    thr = 1.0 / win_tol
    out: Dict[Tuple[int, int], List[Tuple[float, int]]] = defaultdict(list)
    for r in records:
        es = _es_value(r, es_field, identity)
        ES, dm = r.get("ES"), r.get("dropped_mass")
        if es is None or not (_finite(ES) and ES > 0) or not _finite(dm):
            continue
        out[(r["layer"], r["head"])].append((dm, 1 if es >= thr * ES else 0))
    return out


def _pairs_at(records: List[dict], es_field: str, identity: bool, win_tol: float, budget: Optional[int]
              ) -> "Tuple[List[float], List[int]]":
    """Flat (scores, labels) at one budget (or pooled over budgets when budget is None)."""
    scores: List[float] = []
    labels: List[int] = []
    for (_lh), prs in _clusters([r for r in records if budget is None or r.get("s") == budget],
                                es_field, identity, win_tol).items():
        for dm, lab in prs:
            scores.append(dm)
            labels.append(lab)
    return scores, labels


# --------------------------------------------------------------------------- Panel A: ROC at s=8

def _panel_roc(svg: _Svg, records: List[dict], fam_label: str, win_tol: float, budget: int,
               px: float, py: float, pw: float, ph: float) -> None:
    p = _Panel(svg, px, py, pw, ph, (0.0, 1.0), (0.0, 1.0))
    p.frame()
    p.xticks([0, 0.25, 0.5, 0.75, 1.0], fmt=lambda v: f"{v:g}", label="false-positive rate")
    p.yticks([0, 0.25, 0.5, 0.75, 1.0], fmt=lambda v: f"{v:g}", label="true-positive rate")
    svg.line(p.x(0), p.y(0), p.x(1), p.y(1), stroke="#ccc", sw=1.0, dash="4,4")     # chance
    svg.text(px + pw / 2, py - 30, f"A. ROC at s={budget} — {fam_label}",
             size=12, anchor="middle", weight="bold")
    lx, ly0 = p.x(0.40), p.y(0.34)
    svg.rect(lx - 8, ly0 - 14, 185, 6 + len(FIG_METHODS) * 15, fill="white", opacity=0.8)
    for i, (label, es_field, identity) in enumerate(FIG_METHODS):
        sc, lb = _pairs_at(records, es_field, identity, win_tol, budget)
        if not sc:
            continue
        a = auc(sc, lb)
        colour = METHOD_COLOR[label]
        dash = "5,3" if label == "streaming" else None
        sw = 2.4 if label == "certificate" else 1.8
        svg.polyline([(p.x(f), p.y(t)) for f, t in roc_curve(sc, lb)], stroke=colour, sw=sw, dash=dash)
        y = ly0 + i * 15
        svg.line(lx, y, lx + 20, y, stroke=colour, sw=2.2, dash=dash)
        svg.text(lx + 25, y + 4, f"{DISPLAY[label]}: {a:.2f}" if math.isfinite(a) else f"{DISPLAY[label]}: --",
                 size=9.5, fill="#222")


# --------------------------------------------------------------------------- Panel B: AUC dot-plot

def _panel_dots(svg: _Svg, by_model: Dict[str, List[dict]], win_tol: float, n_boot: int,
                px: float, py: float, pw: float, ph: float) -> List[dict]:
    x0, x1 = 0.4, 1.0
    p = _Panel(svg, px, py, pw, ph, (x0, x1), (0.0, 1.0))
    svg.rect(p.x(BAND_LO), py, p.x(BAND_HI) - p.x(BAND_LO), ph, fill="#eeeeee")     # dropped-mass AUC band
    p.frame()
    p.xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], fmt=lambda v: f"{v:g}", label="AUC (pooled over s)")
    svg.line(p.x(0.5), py, p.x(0.5), py + ph, stroke="#bbb", sw=1.0, dash="3,3")    # chance
    svg.text(px + pw / 2, py - 30, "B. Excess AUC by family",
             size=12, anchor="middle", weight="bold")

    fams = list(by_model)
    n_rows = len(FIG_METHODS)
    row_h = ph / n_rows
    rows_csv: List[dict] = []
    for ri, (label, es_field, identity) in enumerate(FIG_METHODS):
        yc = py + (ri + 0.5) * row_h
        svg.text(px - 8, yc + 4, DISPLAY[label], size=10.5, anchor="end", weight="bold",
                 fill=METHOD_COLOR[label])
        svg.line(px, py + (ri + 1) * row_h, px + pw, py + (ri + 1) * row_h, stroke="#eee", sw=0.6)
        for fi, mid in enumerate(fams):
            clusters = _clusters(by_model[mid], es_field, identity, win_tol)   # pooled over s
            sc = [d for prs in clusters.values() for d, _ in prs]
            lb = [l for prs in clusters.values() for _, l in prs]
            a = auc(sc, lb)
            if not math.isfinite(a):
                continue
            lo, hi = _auc_boot_ci(list(clusters.values()), n_boot)
            colour = _FAMILY_COLOR.get(family_label(mid), "#333")
            yj = yc + (fi - (len(fams) - 1) / 2.0) * min(9.0, row_h / (len(fams) + 1))
            if math.isfinite(lo) and math.isfinite(hi):
                svg.line(p.x(max(x0, lo)), yj, p.x(min(x1, hi)), yj, stroke=colour, sw=1.4)
            svg.parts.append(f'<circle cx="{p.x(min(x1, max(x0, a))):.2f}" cy="{yj:.2f}" r="3.1" '
                             f'fill="{colour}" stroke="#fff" stroke-width="0.6"/>')
            rows_csv.append(dict(family=family_label(mid), method=label, s="pooled",
                                 auc=round(a, 4),
                                 auc_lo95=round(lo, 4) if math.isfinite(lo) else float("nan"),
                                 auc_hi95=round(hi, 4) if math.isfinite(hi) else float("nan")))
    # family legend under the panel (clear of the x-axis title), two entries per row
    ly = py + ph + 52
    for fi, mid in enumerate(fams):
        lab = family_label(mid)
        x = px + (fi % 2) * (pw / 2)
        y = ly + (fi // 2) * 16
        svg.parts.append(f'<circle cx="{x + 5:.2f}" cy="{y:.2f}" r="4" '
                         f'fill="{_FAMILY_COLOR.get(lab, "#333")}"/>')
        svg.text(x + 13, y + 4, lab, size=9.5, fill="#222")
    ly += 16 * max(0, (len(fams) + 1) // 2 - 1)
    svg.text(px, ly + 18, f"grey band: dropped-mass AUC range {BAND_LO:g}-{BAND_HI:g}; dashed: chance",
             size=9, fill="#888")
    return rows_csv


# --------------------------------------------------------------------------- assembly

def fig_method_headroom(by_model: Dict[str, List[dict]], win_tol: float, budget: int, n_boot: int
                        ) -> "Tuple[_Svg, List[dict]]":
    W, H = 830, 490
    svg = _Svg(W, H)
    svg.text(W / 2, 22, "Dropped mass predicts each eviction rule's excess",
             size=14, anchor="middle", weight="bold")
    panel_a_model = "Qwen/Qwen2.5-1.5B" if "Qwen/Qwen2.5-1.5B" in by_model else next(iter(by_model))
    _panel_roc(svg, by_model[panel_a_model], family_label(panel_a_model), win_tol, budget,
               px=58, py=84, pw=300, ph=300)
    csv_rows = _panel_dots(svg, by_model, win_tol, n_boot, px=512, py=84, pw=270, ph=300)
    return svg, csv_rows


def _write_roc_csv(path: str, rows: List[dict]) -> None:
    import csv
    cols = ["family", "method", "s", "auc", "auc_lo95", "auc_hi95"]
    with open(path, "w", newline="\n") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(cols)
        for r in rows:
            wr.writerow([r[c] for c in cols])
    print(f"wrote {path}  ({len(rows)} rows)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[os.path.join(paths.RUNS, "selectors_*/selectors.json")],
                    help="selectors.json paths or globs (one per family)")
    ap.add_argument("--out-dir", default=paths.FIGURES)
    ap.add_argument("--out-csv", default=os.path.join(paths.RESULTS, "selectors_roc.csv"), help="the plotted AUC numbers of record")
    ap.add_argument("--win-tol", type=float, default=0.90)
    ap.add_argument("--budget", type=int, default=8, help="the Panel-A ROC budget (s=8, as in Figure 4)")
    ap.add_argument("--boot", type=int, default=2000, help="head-cluster bootstrap resamples")
    args = ap.parse_args(argv)

    by_model = load_selector_runs(args.runs)
    if not by_model:
        raise SystemExit("no selectors.json matched --runs")
    os.makedirs(args.out_dir, exist_ok=True)
    svg, csv_rows = fig_method_headroom(by_model, args.win_tol, args.budget, args.boot)
    path = os.path.join(args.out_dir, "selectors_audit.svg")
    with open(path, "w") as f:
        f.write(svg.render())
    print(f"wrote {path}")
    _write_roc_csv(args.out_csv, csv_rows)


if __name__ == "__main__":
    raise SystemExit(main())
