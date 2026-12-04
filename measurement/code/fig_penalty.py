"""Penalty diagnostic figures, not in the paper: the scaling of the App. B.3 penalty with the dropped
mass, and a three-panel overview.

Pure stdlib, no torch/numpy/matplotlib -- exactly like ``fig_dropped_mass.py`` (which this module
imports from, so every convention -- the ``_Svg`` builder, the ``_Panel`` axis maps, the OrRd
``_ramp``, the ROC/AUC math, the ``load_runs`` selection of the four headline families + the 7B large-model run,
the font/colour style -- is *literally the same code*, not a re-implementation). The figures
regenerate on any CPU machine with no GPU and no plotting stack, from the
``runs/heads_*/heads.json`` records only.

Two figures:

  1. ``penalty_scaling.{svg,png}`` -- penalty vs m-bar_s sqrt(s). Per instance x = dropped_mass * sqrt(s)
     ( = the O(N) dropped mass m-bar_s times sqrt(budget), the quantity median pi_hat
     grows with in App. B.3) and y = the per-instance penalty estimate ``pi`` (the record field).
     x is binned per family (all four budgets pooled, equal-count bins); median y per bin is one
     line+markers per family, budget-agnostic. A dashed straight guide -- a linear
     reference in m-bar_s sqrt(s), anchored at small x, NOT a fit -- overlays it.
     Numbers behind it -> ``penalty_scaling.csv``.  A family x budget provenance table ->
     ``penalty_table.csv`` (its Qwen2.5-1.5B rows must reproduce the med pi_hat / geo / lev
     columns of Table 5, or the script STOPs).

  2. ``penalty_overview.{svg,png}`` -- the overview figure, one row of three panels:
       A  "Forced weights != free weights"  -- Example A.1's instance v=(-1,1,5), p=(.45,.45,.10),
          mu=0.5: free weights on {v1,v2} hit mu exactly (EF=0) while every renormalised 2-subset
          misses (m_A in {0, 1/11, 19/11}; best miss ES = 9/22 > 0).
       B  "Dropped-mass ROC"  -- ROC of dropped mass -> the label kappahat > 1.11 at s=8, five
          families, with the -r_eff spectral control dashed (the exact fig_dropped_mass ROC
          computation).
       C  "The map"  -- Qwen2.5-1.5B median dropped mass per (layer,head) at s=8,
          pale = non-flat, dark = flat (compact dropped_mass_map).
Usage:
    python code/fig_penalty.py                       # writes CSVs + SVGs + PNGs (rsvg-convert / convert)
    python code/fig_penalty.py --no-png              # SVG only
Guarded by ``tests/test_fig_penalty.py`` (CPU-only).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import subprocess
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

# Reuse fig_dropped_mass wholesale -- same SVG builder, axis maps, ramp, ROC/AUC math, quantile,
# the (layer,head) median dropped-mass map, and the family/budget/colour tables and run loader.
import paths
from fig_dropped_mass import select_families  # noqa: E402
from fig_dropped_mass import (  # noqa: F401  (re-exported for the tests)
    FAMILIES, BUDGETS, BUDGET_COLOUR,
    _Svg, _Panel, _grid, _ramp,
    auc, roc_curve, quantile, cell_dropped_mass, load_runs,
)

WIN_TOL = 0.90                       # win (kappahat > 1.11) iff ES <= WIN_TOL*es_mass, as fig_dropped_mass
N_BINS = 16                          # equal-count bins for the scaling panel
ROC_BUDGET = 8                       # s=8, the main budget of §2, for panels B and C

# Table 5 (App. B.5), which the Qwen2.5-1.5B provenance slice must reproduce (else STOP), at s=4/8/16/32.
# (med_pi to 2dp, med_geo_over_mass to 2dp, med_lev_over_mass to 1dp.)
KNOWN_QWEN15B = {4: (1.07, 1.40, 6.8), 8: (1.16, 1.73, 9.7),
                 16: (1.39, 1.96, 13.8), 32: (1.79, 2.06, 20.3)}


# --------------------------------------------------------------------------- record schema helpers
# pi  = record["pi"]            -- per-instance penalty estimate (the y of the scaling panel)
# geo = record["fw_over_mass"]  -- Frank-Wolfe / free-weight subset es ratio to top-mass
# lev = record["lev_over_mass"] -- ridge-leverage es ratio to top-mass
# x   = record["dropped_mass"] * sqrt(record["s"])   -- dropped mass times sqrt(budget), m-bar_s * sqrt(s)

def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def _q(vals: Sequence[float], q: float) -> float:
    """q-quantile of a (possibly unsorted) sequence, finite values only (fig_dropped_mass's `quantile`)."""
    s = sorted(v for v in vals if _finite(v))
    return quantile(s, q) if s else float("nan")


def family_pairs(records: List[dict]) -> List[Tuple[float, float]]:
    """The (x = dropped_mass*sqrt(s), y = pi) pairs of a family, finite only -- the binning input."""
    out: List[Tuple[float, float]] = []
    for r in records:
        dm, s, pi = r.get("dropped_mass"), r.get("s"), r.get("pi")
        if _finite(dm) and _finite(s) and _finite(pi) and s > 0:
            out.append((dm * math.sqrt(s), pi))
    return out


def equal_count_bins(pairs: List[Tuple[float, float]], k: int) -> List[dict]:
    """Deterministic equal-count binning of (x, y) pairs by x.

    Sorts by (x, y); splits into k contiguous groups of near-equal count via the standard
    ``lo = b*n//k, hi = (b+1)*n//k`` partition (sum of counts == n exactly). Each bin reports its
    x range, the count, and the median / p90 of y within it. Empty groups (n < k) are skipped.
    """
    pts = sorted(pairs, key=lambda t: (t[0], t[1]))
    n = len(pts)
    bins: List[dict] = []
    for b in range(k):
        lo, hi = b * n // k, (b + 1) * n // k
        if lo >= hi:
            continue
        chunk = pts[lo:hi]
        xs = [p[0] for p in chunk]
        ys = sorted(p[1] for p in chunk)
        bins.append(dict(
            bin_lo=xs[0], bin_hi=xs[-1], x_med=quantile(xs, 0.5), n=len(chunk),
            med_pi=quantile(ys, 0.5), p90_pi=quantile(ys, 0.9),
        ))
    return bins


def scaling_series(by_model: Dict[str, List[dict]], k: int = N_BINS) -> "Dict[str, List[dict]]":
    """{model_id: equal-count bins} for every present family (four headline families + the 7B run)."""
    out: Dict[str, List[dict]] = {}
    for fid, *_ in FAMILIES:
        recs = by_model.get(fid)
        if recs:
            out[fid] = equal_count_bins(family_pairs(recs), k)
    return out


def pooled_guide(by_model: Dict[str, List[dict]], k: int = N_BINS) -> Tuple[float, float, float]:
    """The linear reference in m-bar_s * sqrt(s): (x_anchor, y_anchor, slope).

    NOT a fit. Pool every family's (x, pi) pairs, bin them equal-count, then anchor at the first
    bin whose median pi reaches the pi=1 penalty floor (skipping the degenerate small-dropped-mass
    dip where pi < 1) and take the slope to the top (largest m-bar sqrt(s)) bin -- i.e. the average
    linear growth rate of the median penalty across the observed range, pinned at small x.
    """
    pooled: List[Tuple[float, float]] = []
    for fid, *_ in FAMILIES:
        recs = by_model.get(fid)
        if recs:
            pooled.extend(family_pairs(recs))
    bins = equal_count_bins(pooled, k)
    if len(bins) < 2:
        return (0.0, 1.0, 0.0)
    anchor = next((b for b in bins if b["med_pi"] >= 1.0), bins[0])
    top = bins[-1]
    dx = top["x_med"] - anchor["x_med"]
    slope = (top["med_pi"] - anchor["med_pi"]) / dx if dx else 0.0
    return (anchor["x_med"], anchor["med_pi"], slope)


# --------------------------------------------------------------------------- SVG label helper

def _mbar_label(svg: _Svg, x: float, y: float, size: float = 10.0, fill: str = "#333",
                weight: str = "bold", anchor: str = "start", tail: str = "") -> float:
    """Draw ``m̄√s`` + ``tail`` with a hand-drawn overbar over the m (the combining macron and
    unicode subscripts do not rasterise in this SVG->PNG path). Returns the total advance width;
    ``anchor`` in {start, end, middle} left/right/centre-aligns the whole token."""
    w_m, w_post = size * 0.83, size * 0.95
    w_tail = size * 0.55 * len(tail)
    total = w_m + w_post + w_tail
    if anchor == "end":
        x -= total
    elif anchor == "middle":
        x -= total / 2.0
    svg.text(x, y, "m", size=size, anchor="start", fill=fill, weight=weight)
    svg.line(x + size * 0.06, y - size * 0.80, x + w_m - size * 0.06, y - size * 0.80,
             stroke=fill, sw=max(0.9, size * 0.09))
    svg.text(x + w_m, y, "√s" + tail, size=size, anchor="start", fill=fill, weight=weight)
    return total


# --------------------------------------------------------------------------- Panel-A worked instance

def panel_a_worked() -> dict:
    """The v=(-1,1,5), p=(.45,.45,.10) instance. Everything computed (asserted by the test)."""
    v = [-1.0, 1.0, 5.0]
    p = [0.45, 0.45, 0.10]
    mu = sum(pi * vi for pi, vi in zip(p, v))                     # 0.45*-1+0.45*1+0.10*5 = 0.5
    subsets = [(0, 1), (0, 2), (1, 2)]
    m_a = []
    for i, j in subsets:                                          # renormalised 2-subset means
        pa = p[i] + p[j]
        m_a.append((p[i] * v[i] + p[j] * v[j]) / pa)              # -> 0, 1/11, 19/11
    es = min(abs(mu - m) for m in m_a)                            # best renorm miss = 9/22
    ef = 0.0                                                      # free weights on {v1,v2} hit mu
    return dict(v=v, p=p, mu=mu, subsets=subsets, m_a=m_a, mA=m_a, ES=es, EF=ef)


# =========================================================================== DELIVERABLE 1: scaling

def fig_scaling(by_model: Dict[str, List[dict]], k: int = N_BINS) -> _Svg:
    """Median per-instance penalty pi vs x = dropped_mass*sqrt(s), one line per family, + guide."""
    W, H = 780, 560
    svg = _Svg(W, H)
    svg.text(W / 2, 24, "Median penalty π increases with dropped mass × √budget",
             size=14, anchor="middle", weight="bold")
    svg.text(W / 2, 41, "per-instance π (penalty of the renormalised top-mass subset); "
             "budget-agnostic — all s∈{4,8,16,32} pooled per family", size=10,
             anchor="middle", fill="#888")

    series = scaling_series(by_model, k)
    all_x = [b["x_med"] for bins in series.values() for b in bins]
    all_y = [b["med_pi"] for bins in series.values() for b in bins]
    if not all_x:
        return svg
    xmax = max(all_x) * 1.06
    ymax = max(1.2, max(all_y) * 1.10)

    px, py, pw, ph = 66, 62, W - 66 - 24, H - 62 - 92
    p = _Panel(svg, px, py, pw, ph, (0.0, xmax), (0.0, ymax))
    p.frame()
    xt = [t for t in (0, 1, 2, 3, 4, 5) if t <= xmax]
    yt = [t for t in (0, 1, 2, 3, 4, 5) if t <= ymax]
    p.xticks(xt, fmt=lambda v: f"{v:g}", label="dropped mass × √budget")
    p.yticks(yt, fmt=lambda v: f"{v:g}", label="median penalty π")

    # pi = 1 (no-penalty) reference
    svg.line(px, p.y(1.0), px + pw, p.y(1.0), stroke="#ccc", sw=1.0, dash="2,3")
    svg.text(px + pw - 3, p.y(1.0) - 4, "π = 1  (no penalty)", size=9, anchor="end", fill="#aaa")

    # linear reference guide in m-bar*sqrt(s) (dashed, anchored at small x; not a fit)
    xa, ya, slope = pooled_guide(by_model, k)
    gx0, gx1 = xa, xmax
    gy_end = ya + slope * (gx1 - gx0)
    svg.line(p.x(gx0), p.y(ya), p.x(gx1), p.y(gy_end), stroke="#333", sw=2.0, dash="7,4")
    # (the legend labels the dashed guide "m̄√s linear guide")

    # one line + markers per family (solid; colour = family)
    for fid, label, qk, colour in FAMILIES:
        bins = series.get(fid)
        if not bins:
            continue
        pts = [(p.x(b["x_med"]), p.y(b["med_pi"])) for b in bins]
        svg.polyline(pts, stroke=colour, sw=2.0)
        for b in bins:
            svg.parts.append(f'<circle cx="{p.x(b["x_med"]):.2f}" cy="{p.y(b["med_pi"]):.2f}" '
                             f'r="2.6" fill="{colour}"/>')

    # legend (families + the guide) upper-left, clear of the curves (pi grows with x), on a translucent card
    present = [(fid, lab, qk, col) for fid, lab, qk, col in FAMILIES if series.get(fid)]
    lx, ly0 = px + 20, py + 12
    svg.rect(lx - 10, ly0 - 14, 196, 18 * (len(present) + 1) + 8, fill="white", opacity=0.80,
             stroke="#ddd", sw=0.6)
    for i, (fid, lab, qk, col) in enumerate(present):
        y = ly0 + i * 18
        svg.line(lx, y, lx + 22, y, stroke=col, sw=2.4)
        svg.parts.append(f'<circle cx="{lx + 11:.2f}" cy="{y:.2f}" r="2.6" fill="{col}"/>')
        svg.text(lx + 28, y + 4, lab, size=10)
    yg = ly0 + len(present) * 18
    svg.line(lx, yg, lx + 22, yg, stroke="#333", sw=2.0, dash="7,4")
    _mbar_label(svg, lx + 28, yg + 4, size=10, fill="#333", weight="normal", tail=" linear guide")

    svg.text(W / 2, H - 12, "guide is linear in dropped mass × √budget, anchored at small "
             "x — not a fit; the tail rises above it (super-linear)", size=9, anchor="middle",
             fill="#888")
    svg.diagnostic_note()
    return svg


# =========================================================================== DELIVERABLE 2: overview

def _panel_title(svg: _Svg, x0: float, y0: float, letter: str, title: str, colour: str = "#222"):
    svg.text(x0, y0 + 15, f"{letter}", size=13, anchor="start", weight="bold", fill=colour)
    svg.text(x0 + 15, y0 + 15, f"  {title}", size=12, anchor="start", weight="bold")


def draw_panel_a(svg: _Svg, x0: float, y0: float, w: float, h: float):
    """Schematic: forced (renormalised) weights miss mu; free weights hit it (EF=0)."""
    _panel_title(svg, x0, y0, "A", "Forced weights ≠ free weights")
    c = panel_a_worked()
    v, p, mu, m_a = c["v"], c["p"], c["mu"], c["m_a"]

    inl, inr = 26, 20
    ax0, ax1 = x0 + inl, x0 + w - inr
    vmin, vmax = -1.7, 5.4
    xof = lambda val: ax0 + (val - vmin) / (vmax - vmin) * (ax1 - ax0)

    y_free = y0 + h * 0.30                    # upper track: free-weight fit
    y_line = y0 + h * 0.56                    # the value number line
    y_ren = y0 + h * 0.80                     # lower track: renormalised 2-subset means

    # number line + integer ticks
    svg.line(ax0, y_line, ax1, y_line, stroke="#888", sw=1.2)
    for tv in range(-1, 6):
        svg.line(xof(tv), y_line - 3, xof(tv), y_line + 3, stroke="#bbb", sw=1.0)
        svg.text(xof(tv), y_line + 15, str(tv), size=8.5, anchor="middle", fill="#999")

    # the three support points, sized by probability mass
    for idx, (vi, pi) in enumerate(zip(v, p)):
        r = 4.0 + 26.0 * pi
        svg.parts.append(f'<circle cx="{xof(vi):.2f}" cy="{y_line:.2f}" r="{r:.2f}" '
                         f'fill="#4C78A8" opacity="0.85" stroke="#fff" stroke-width="0.8"/>')
        svg.text(xof(vi), y_line - r - 4, f"v{idx + 1}", size=9, anchor="middle", fill="#4C78A8")
    svg.text(xof(2.0), y_line + 27, "bigger disc = larger mass", size=8, anchor="middle", fill="#aaa")

    # mu target: green vertical guide through all tracks
    svg.line(xof(mu), y_free - 12, xof(mu), y_ren + 6, stroke="#2ca02c", sw=1.4, dash="3,2")
    svg.parts.append(f'<circle cx="{xof(mu):.2f}" cy="{y_free:.2f}" r="4.2" fill="#2ca02c"/>')
    svg.text(xof(mu) + 8, y_free - 6, "μ = 0.5", size=9.5, anchor="start",
             weight="bold", fill="#2ca02c")
    svg.text(xof(mu) + 8, y_free + 7, "free weights on {v1,v2}", size=8, anchor="start", fill="#555")
    svg.text(xof(mu) + 8, y_free + 17, "→ hit μ exactly  (EF = 0)", size=8, anchor="start",
             fill="#2ca02c")

    # renormalised 2-subset means: red crosses, best-miss (ES) highlighted
    best = min(range(len(m_a)), key=lambda i: abs(mu - m_a[i]))
    for i, m in enumerate(m_a):
        xx = xof(m)
        col = "#d62728"
        d = 4.2
        svg.line(xx - d, y_ren - d, xx + d, y_ren + d, stroke=col, sw=1.8)
        svg.line(xx - d, y_ren + d, xx + d, y_ren - d, stroke=col, sw=1.8)
    # label the three m_A values
    svg.text(ax0, y_ren - 12, "renormalised 2-subsets → m_A ∈ {0, 1/11, 19/11}  (all miss)",
             size=8.5, anchor="start", fill="#d62728")
    # ES bracket from mu to the nearest cross
    xb = xof(m_a[best])
    svg.line(xof(mu), y_ren + 12, xb, y_ren + 12, stroke="#d62728", sw=1.0, dash="2,2")
    svg.text((xof(mu) + xb) / 2, y_ren + 22, "ES = 9/22 > 0", size=8.5, anchor="middle",
             fill="#d62728", weight="bold")


def draw_panel_b(svg: _Svg, by_model: Dict[str, List[dict]], x0: float, y0: float,
                 w: float, h: float, budget: int = ROC_BUDGET):
    """Compact ROC of dropped mass -> the win label (kappahat > 1.11) at s=budget (+ dashed -r_eff
    control)."""
    _panel_title(svg, x0, y0, "B", f"Dropped-mass ROC  (s={budget})")
    side = min(w - 52, h - 88)
    px = x0 + 42
    py = y0 + 42
    p = _Panel(svg, px, py, side, side, (0.0, 1.0), (0.0, 1.0))
    p.frame()
    p.xticks([0, 0.5, 1.0], fmt=lambda v: f"{v:g}")
    p.yticks([0, 0.5, 1.0], fmt=lambda v: f"{v:g}")
    svg.line(p.x(0), p.y(0), p.x(1), p.y(1), stroke="#ccc", sw=1.0, dash="4,4")   # chance
    svg.text(px + side / 2, py + side + 28, "false-positive rate", size=9.5, anchor="middle",
             fill="#444")
    svg.text(px - 26, py + side / 2, "true-positive rate", size=9.5, anchor="middle",
             fill="#444", angle=-90)

    present = [(fid, lab, col) for fid, lab, qk, col in FAMILIES if by_model.get(fid)]
    n_leg = len(present) + 1
    lh = 15.0
    lyt = py + side - n_leg * lh - 4
    lx = px + side * 0.34
    svg.rect(lx - 6, lyt - 11, side * 0.66, n_leg * lh + 8, fill="white", opacity=0.82)
    for i, (fid, label, colour) in enumerate(present):
        rs = [r for r in by_model[fid] if r.get("s") == budget]
        dm = [r.get("dropped_mass", float("nan")) for r in rs]
        rf = [-r.get("r_eff", float("nan")) for r in rs]        # spectral control (negated)
        win = [r["_win"] for r in rs]
        svg.polyline([(p.x(f), p.y(t)) for f, t in roc_curve(dm, win)], stroke=colour, sw=1.7)
        svg.polyline([(p.x(f), p.y(t)) for f, t in roc_curve(rf, win)], stroke=colour, sw=0.9,
                     dash="3,3")
        y = lyt + i * lh
        svg.line(lx, y, lx + 16, y, stroke=colour, sw=2.0)
        svg.text(lx + 20, y + 3.5, f"{label}: AUC {auc(dm, win):.2f}", size=8.5)
    y = lyt + len(present) * lh
    svg.line(lx, y, lx + 16, y, stroke="#888", sw=0.9, dash="3,3")
    svg.text(lx + 20, y + 3.5, "dashed: −r_eff control", size=8.5, fill="#666")


def draw_panel_c(svg: _Svg, by_model: Dict[str, List[dict]], x0: float, y0: float,
                 w: float, h: float, budget: int = ROC_BUDGET,
                 family: str = "Qwen/Qwen2.5-1.5B"):
    """Compact (layer x head) median dropped-mass heat grid for one family (the map, Figure 3)."""
    label = next((lab for fid, lab, *_ in FAMILIES if fid == family), family)
    _panel_title(svg, x0, y0, "C", "The map")
    svg.text(x0 + 15, y0 + 27, f"  {label}, s={budget}  (row=layer, col=head)", size=9,
             anchor="start", fill="#888")
    recs = by_model.get(family)
    gx0 = x0 + 30
    gy0 = y0 + 34
    gw = w - 44
    gh = h - 34 - 40
    if not recs:
        return
    n_layers = max(r["layer"] for r in recs) + 1
    n_heads = max(r["head"] for r in recs) + 1
    cmap = cell_dropped_mass(recs, budget)
    cw = gw / n_heads
    chh = gh / n_layers
    for (layer, head), val in cmap.items():
        svg.rect(gx0 + head * cw, gy0 + layer * chh, cw + 0.5, chh + 0.5, fill=_ramp(val))
    svg.rect(gx0, gy0, gw, gh, fill="none", stroke="#888", sw=1.0)
    svg.text(gx0 - 4, gy0 + 6, "0", size=8, anchor="end", fill="#999")
    svg.text(gx0 - 4, gy0 + gh, str(n_layers - 1), size=8, anchor="end", fill="#999")
    svg.text(gx0 + gw / 2, gy0 + gh + 12, f"head 0..{n_heads - 1}", size=8.5, anchor="middle",
             fill="#888")
    # slim colour bar
    bx, by, bw, bh = gx0, gy0 + gh + 20, gw, 8
    steps = 60
    for j in range(steps):
        svg.rect(bx + j * bw / steps, by, bw / steps + 0.6, bh, fill=_ramp(j / (steps - 1)))
    svg.rect(bx, by, bw, bh, fill="none", stroke="#888", sw=0.8)
    svg.text(bx, by + bh + 10, "non-flat", size=8, anchor="start", fill="#777")
    svg.text(bx + bw, by + bh + 10, "flat", size=8, anchor="end", fill="#777")


def fig_overview(by_model: Dict[str, List[dict]], budget: int = ROC_BUDGET) -> _Svg:
    """Overview figure: one row, three panels (A schematic, B ROC, C map)."""
    W, H = 1054, 360
    svg = _Svg(W, H)
    mx, gap = 14, 14
    pw = (W - 2 * mx - 2 * gap) / 3.0
    y0 = 6
    ph = H - 12
    xs = [mx + i * (pw + gap) for i in range(3)]
    # faint separators between panels
    for i in range(1, 3):
        sx = xs[i] - gap / 2
        svg.line(sx, y0 + 6, sx, y0 + ph - 6, stroke="#eee", sw=1.0)
    draw_panel_a(svg, xs[0], y0, pw, ph)
    draw_panel_b(svg, by_model, xs[1], y0, pw, ph, budget)
    draw_panel_c(svg, by_model, xs[2], y0, pw, ph, budget)
    svg.diagnostic_note()
    return svg


# =========================================================================== CSVs + provenance gate

def build_table_rows(by_model: Dict[str, List[dict]]) -> List[dict]:
    """family x budget provenance slice: n, med/p99 pi, med geo (fw_over_mass), med lev (lev_over_mass)."""
    rows: List[dict] = []
    for fid, label, qk, _ in FAMILIES:
        recs = by_model.get(fid)
        if not recs:
            continue
        for s in BUDGETS:
            rs = [r for r in recs if r.get("s") == s]
            if not rs:
                continue
            pis = [r.get("pi") for r in rs]
            geo = [r.get("fw_over_mass") for r in rs]
            lev = [r.get("lev_over_mass") for r in rs]
            rows.append(dict(
                family=label, budget=s, n=len(rs),
                med_pi=_q(pis, 0.5), p99_pi=_q(pis, 0.99),
                med_geo_over_mass=_q(geo, 0.5), med_lev_over_mass=_q(lev, 0.5),
            ))
    return rows


def check_gate(rows: List[dict]) -> Optional[str]:
    """Return an error string if the Qwen2.5-1.5B slice does not reproduce the known table."""
    got = {r["budget"]: r for r in rows if r["family"] == "Qwen2.5-1.5B"}
    for s, (epi, ego, elev) in KNOWN_QWEN15B.items():
        if s not in got:
            return f"Qwen2.5-1.5B s={s} missing from table"
        r = got[s]
        g = (round(r["med_pi"], 2), round(r["med_geo_over_mass"], 2), round(r["med_lev_over_mass"], 1))
        if g != (epi, ego, elev):
            return (f"Qwen2.5-1.5B s={s}: got med_pi/geo/lev = {g}, expected {(epi, ego, elev)}")
    return None


def write_scaling_csv(by_model: Dict[str, List[dict]], path: str, k: int = N_BINS):
    series = scaling_series(by_model, k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["family", "bin_lo", "bin_hi", "n", "med_pi", "p90_pi"])
        for fid, label, *_ in FAMILIES:
            for b in series.get(fid, []):
                wr.writerow([label, round(b["bin_lo"], 5), round(b["bin_hi"], 5), b["n"],
                             round(b["med_pi"], 5), round(b["p90_pi"], 5)])
    print(f"wrote {path}")


def write_table_csv(rows: List[dict], path: str):
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        cols = ["family", "budget", "n", "med_pi", "p99_pi", "med_geo_over_mass", "med_lev_over_mass"]
        wr.writerow(cols)
        for r in rows:
            wr.writerow([r["family"], r["budget"], r["n"], round(r["med_pi"], 4),
                         round(r["p99_pi"], 4), round(r["med_geo_over_mass"], 4),
                         round(r["med_lev_over_mass"], 4)])
    print(f"wrote {path}")


# --------------------------------------------------------------------------- SVG -> PNG

def render_png(svg_path: str, density: int = 150) -> Optional[str]:
    """Rasterise an SVG to PNG next to it: rsvg-convert if present, else ImageMagick convert."""
    png_path = os.path.splitext(svg_path)[0] + ".png"
    if shutil.which("rsvg-convert"):
        cmd = ["rsvg-convert", "-f", "png", "-o", png_path, svg_path]
    elif shutil.which("convert"):
        cmd = ["convert", "-density", str(density), "-background", "white", svg_path, png_path]
    else:
        print(f"  (no rsvg-convert / convert; skipped PNG for {os.path.basename(svg_path)})")
        return None
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        print(f"wrote {png_path}")
        return png_path
    except (subprocess.CalledProcessError, OSError) as e:
        print(f"  PNG render failed for {os.path.basename(svg_path)}: {e}")
        return None


# --------------------------------------------------------------------------- driver

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+",
                    default=[os.path.join(paths.RUNS, "heads_*", "heads.json")])
    ap.add_argument("--fig-dir", default=paths.FIGURES)
    ap.add_argument("--out-scaling-csv", default=os.path.join(paths.RESULTS, "penalty_scaling.csv"))
    ap.add_argument("--out-table-csv", default=os.path.join(paths.RESULTS, "penalty_table.csv"))
    ap.add_argument("--budget", type=int, default=ROC_BUDGET)
    ap.add_argument("--bins", type=int, default=N_BINS)
    ap.add_argument("--no-png", action="store_true", help="write SVG only")
    ap.add_argument("--models", default=None,
                    help="comma-separated model ids to include, in order (default: the paper's "
                         "family table); see fig_dropped_mass.select_families")
    args = ap.parse_args(argv)
    select_families(args.models)

    by_model = load_runs(args.runs, WIN_TOL)
    if not by_model:
        raise SystemExit(f"no known-family runs matched {args.runs}")
    present = [lab for fid, lab, *_ in FAMILIES if fid in by_model]
    print(f"loaded {len(present)} families: {', '.join(present)}")

    # provenance table + gate -- STOP before writing if Qwen2.5-1.5B doesn't reproduce the table
    rows = build_table_rows(by_model)
    err = check_gate(rows)
    if err:
        raise SystemExit("fig_penalty STOP (provenance gate failed): " + err)
    print("provenance gate PASS: Qwen2.5-1.5B reproduces med_pi/geo/lev at s=4/8/16/32")
    write_table_csv(rows, args.out_table_csv)
    write_scaling_csv(by_model, args.out_scaling_csv, args.bins)

    fig_dir = os.path.abspath(args.fig_dir)
    os.makedirs(fig_dir, exist_ok=True)
    figs = {
        "penalty_scaling.svg": fig_scaling(by_model, args.bins),
        "penalty_overview.svg": fig_overview(by_model, args.budget),
    }
    written = []
    for name, svg in figs.items():
        path = os.path.join(fig_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg.render())
        print(f"wrote {path}")
        written.append(path)
    if not args.no_png:
        for path in written:
            render_png(path)

    # console findings
    xa, ya, slope = pooled_guide(by_model, args.bins)
    print(f"\nguide: anchor (x={xa:.3f}, π={ya:.3f}), slope={slope:.3f}  "
          f"[m̄√s linear reference, not a fit]")
    print(f"\n{'family':13} {'bins':>5} {'n(binned)':>9} {'π@small-x':>9} {'π@large-x':>9}")
    series = scaling_series(by_model, args.bins)
    for fid, lab, *_ in FAMILIES:
        bins = series.get(fid)
        if not bins:
            continue
        print(f"{lab:13} {len(bins):>5} {sum(b['n'] for b in bins):>9} "
              f"{bins[0]['med_pi']:>9.3f} {bins[-1]['med_pi']:>9.3f}")
    print("\noverview panels: A worked instance | B dropped-mass ROC | C the map")


if __name__ == "__main__":
    raise SystemExit(main())
