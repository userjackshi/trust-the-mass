"""The dropped-mass figures: four figures of the dropped-mass measurement -- pure Python, no torch/numpy/matplotlib.

Reads the finished per-family ``heads.json`` runs (the FAMILIES models below) and renders as figures what
the paper reports as tables (§2 "Dropped mass" and Table 1, App. B.1). Each figure is emitted
as a self-contained **SVG** (vector, dependency-free, includable in LaTeX after an svg->pdf
pass) and every number behind it is written to ``dropped_mass_by_budget.csv`` / ``dropped_mass_map.csv`` so the prose can cite
exact values. Four figures, one per part of the dropped-mass prediction of §2:

  1. kappa DISTRIBUTION by budget (``dropped_mass_kappa_ccdf.svg``). Per family, the CCDF P[kappa > x] of the
     top-mass gap kappa = es(A*)/ES for each budget s in {4,8,16,32}. Shows the mass at kappa~1 (top-mass
     optimal on non-flat heads) and the heavy right tail (the headroom minority), and how both move
     with the budget. Win threshold kappa=1/0.9 marked.
  2. LAYER PROFILE of the win rate (``dropped_mass_depth_profile.svg``). The rate of instances where a
     subset other than top-mass wins (kappa_hat > 1.11) vs normalised depth (decile), one line per family:
     the edge-layer U for the no-QK-norm families and its dissolution under QK-normalisation (the
     edge/interior pattern of Table 1).
  3. ROC of the dropped mass (``dropped_mass_roc.svg``). ROC of the O(N) dropped mass bar-m_s
     as a predictor of the win label, per family, AUC in the legend; the spectral control -r_eff,
     which does not outperform bar-m_s (App. B.6, "Absolute forms"), is drawn dashed. bar-m_s is the
     predictor of §2 ("Dropped mass").
  4. THE MAP (``dropped_mass_map.svg``). Per family a (layer x head) heatmap of the median dropped mass
     bar-m_s -- which cells are non-flat (pale = low bar-m_s) and which are flat and retain headroom for
     a balancing selector (dark = high bar-m_s). Figure 3 (App. B.5, drawn by fig_head_map.py) pairs this
     map with kappa_hat.

Pure stdlib on purpose (like ``dropped_mass_auc.py`` / ``content_diversity.py``): the figures regenerate on any
machine with no GPU, no conda env, and no plotting stack. The win label and the AUC are computed by
the *same* code as ``dropped_mass_auc.py`` so the figures agree with the dropped-mass tables (§2, Table 1).

Usage:
    python code/fig_dropped_mass.py --runs 'runs/heads_*/heads.json' --out-dir out --out-csv out/dropped_mass_by_budget.csv
    # convert to PDF for LaTeX inclusion (needs librsvg or inkscape):
    #   for f in out/dropped_mass_*.svg; do rsvg-convert -f pdf -o "${f%.svg}.pdf" "$f"; done
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import paths
from jsonio import load_json  # transparent .gz (the 20-document runs are heads.json.gz)

# id -> (short label, has QK-norm, colour). Order follows Table 1 (App. B.1): the four main models, then
# the two larger models (Qwen2.5-7B at 16,384 tokens and Qwen3-14B). Table 1's four additional
# 4,096-token models are not drawn by default (add them with --models). The four main models read
# the 20-document runs (heads20_*).
FAMILIES: List[Tuple[str, str, bool, str]] = [
    ("Qwen/Qwen2.5-1.5B",      "Qwen2.5-1.5B", False, "#1f77b4"),
    ("meta-llama/Llama-3.2-1B", "Llama-3.2-1B", False, "#d62728"),
    ("Qwen/Qwen3-1.7B",        "Qwen3-1.7B",   True,  "#2ca02c"),
    ("allenai/OLMo-2-0425-1B", "OLMo-2-1B",    True,  "#9467bd"),
    ("Qwen/Qwen2.5-7B",        "Qwen2.5-7B",   False, "#ff7f0e"),  # large-model run: 16,384-token context
    ("Qwen/Qwen3-14B",         "Qwen3-14B",    True,  "#8c564b"),  # large-model run: 14B, 20-doc prose
]
# Colours for families outside FAMILIES (--models); the six FAMILIES rows keep theirs.
_EXTRA_COLOURS = ["#17becf", "#bcbd22", "#e377c2", "#7f7f7f", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896"]


def select_families(models: Optional[str]) -> None:
    """``--models A,B,...``: draw/tabulate these model ids, in this order, instead of the six FAMILIES rows.
    A FAMILIES model keeps its label, QK-norm flag and colour; any other model gets its repository name
    as label, a spare colour, and QK-norm False (add a FAMILIES row to set it). No-op when None."""
    if not models:
        return
    table = {f[0]: f for f in FAMILIES}
    chosen = []
    for i, m in enumerate(x.strip() for x in models.split(",") if x.strip()):
        chosen.append(table.get(m) or (m, m.split("/")[-1], False,
                                       _EXTRA_COLOURS[i % len(_EXTRA_COLOURS)]))
    FAMILIES[:] = chosen


BUDGETS = [4, 8, 16, 32]
# budget colours, small budget (cool) -> large budget (warm)
BUDGET_COLOUR = {4: "#4575b4", 8: "#74add1", 16: "#f46d43", 32: "#d73027"}
# sequential ramp (ColorBrewer OrRd) for the dropped-mass heatmap: light = non-flat,
# dark = flat/headroom.
_RAMP = ["#fff7ec", "#fee8c8", "#fdd49e", "#fdbb84", "#fc8d59", "#ef6548", "#d7301f", "#990000"]


# --------------------------------------------------------------------------- stat helpers
# (auc/rank identical to dropped_mass_auc.py so figures match the dropped-mass tables, §2 and Table 1)

def _finite(xs: Sequence[float]) -> List[float]:
    return [x for x in xs if isinstance(x, (int, float)) and math.isfinite(x)]


def _avg_ranks(xs: List[float]) -> List[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """ROC-AUC via the Mann-Whitney rank-sum (higher score => more likely positive)."""
    pairs = [(s, l) for s, l in zip(scores, labels) if isinstance(s, (int, float)) and math.isfinite(s)]
    pos = [s for s, l in pairs if l == 1]
    neg = [s for s, l in pairs if l == 0]
    if not pos or not neg:
        return float("nan")
    ranks = _avg_ranks([s for s, _ in pairs])
    sum_pos = sum(r for r, (_, l) in zip(ranks, pairs) if l == 1)
    return (sum_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def roc_curve(scores: Sequence[float], labels: Sequence[int]) -> List[Tuple[float, float]]:
    """(fpr, tpr) points sweeping the score threshold high->low, ties grouped. Starts at (0,0)."""
    data = [(s, l) for s, l in zip(scores, labels) if isinstance(s, (int, float)) and math.isfinite(s)]
    n_pos = sum(l for _, l in data)
    n_neg = len(data) - n_pos
    if n_pos == 0 or n_neg == 0:
        return []
    data.sort(key=lambda t: -t[0])
    pts = [(0.0, 0.0)]
    tp = fp = 0
    i = 0
    while i < len(data):
        thr = data[i][0]
        while i < len(data) and data[i][0] == thr:          # consume the whole tie block
            if data[i][1] == 1:
                tp += 1
            else:
                fp += 1
            i += 1
        pts.append((fp / n_neg, tp / n_pos))
    return pts


def quantile(sorted_xs: List[float], q: float) -> float:
    """Linear-interpolated q-quantile of an already-sorted list."""
    if not sorted_xs:
        return float("nan")
    if len(sorted_xs) == 1:
        return sorted_xs[0]
    pos = q * (len(sorted_xs) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def ccdf(xs: List[float], grid: List[float]) -> List[float]:
    """P[X > t] for each t in grid, evaluated on the finite values of xs (empirical survival)."""
    vals = sorted(_finite(xs))
    n = len(vals)
    if n == 0:
        return [float("nan")] * len(grid)
    out = []
    for t in grid:
        # count of vals strictly > t via bisection
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if vals[mid] <= t:
                lo = mid + 1
            else:
                hi = mid
        out.append((n - lo) / n)
    return out


# --------------------------------------------------------------------------- data

def load_runs(patterns: Sequence[str], win_tol: float) -> "Dict[str, List[dict]]":
    """Return {model_id: records} for the known families only (skip content=diverse and unknowns).

    Recomputes the win label from ES/es_mass exactly as dropped_mass_auc.py does, so a figure
    win is the win of §2: ES_pool <= 0.9*es(A*_s), i.e. kappa_hat >= 1.11.
    """
    known = {fid for fid, *_ in FAMILIES}
    paths: List[str] = []
    for pat in patterns:
        matched = sorted(glob.glob(pat))
        if matched:
            paths.extend(matched)
        elif os.path.exists(pat) or os.path.exists(pat + ".gz"):
            paths.append(pat)                            # explicit path; jsonio resolves the .gz sibling
    by_model: Dict[str, List[dict]] = {}
    for path in paths:
        blob = load_json(path)                           # transparent gzip (the 20-document runs are .gz)
        rep = blob.get("report", {}) or {}
        model = rep.get("model")
        if rep.get("content") == "diverse" or model not in known or model in by_model:
            continue                                         # one prose run per family (the first match)
        recs = blob["records"]
        for r in recs:
            r["_win"] = 1 if (r["es_mass"] > 0 and r["ES"] <= win_tol * r["es_mass"]) else 0
        by_model[model] = recs
    return by_model


def cell_dropped_mass(records: List[dict], budget: int) -> "Dict[Tuple[int, int], float]":
    """Median dropped mass per (layer, head) cluster at one budget -- the map."""
    buckets: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    for r in records:
        if r.get("s") == budget and math.isfinite(r.get("dropped_mass", float("nan"))):
            buckets[(r["layer"], r["head"])].append(r["dropped_mass"])
    return {k: st.median(v) for k, v in buckets.items() if v}


def depth_profile(records: List[dict], n_dec: int = 10) -> List[float]:
    """Win rate (kappa_hat > 1.11) by normalised-depth decile (0 = first layers .. 9 = last)."""
    n_layers = max(r["layer"] for r in records) + 1
    dec: Dict[int, List[int]] = defaultdict(list)
    for r in records:
        d = min(n_dec - 1, int(n_dec * r["layer"] / max(n_layers, 1)))
        dec[d].append(r["_win"])
    return [sum(dec[d]) / len(dec[d]) if dec.get(d) else float("nan") for d in range(n_dec)]


# --------------------------------------------------------------------------- SVG primitives

def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _f(x: float) -> str:
    return f"{x:.2f}"


class _Svg:
    """A minimal absolute-coordinate SVG builder (stdlib only)."""

    def __init__(self, w: float, h: float):
        self.w, self.h = w, h
        self.parts: List[str] = []

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1.0, opacity=1.0):
        self.parts.append(
            f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(w)}" height="{_f(h)}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}"/>')

    def line(self, x1, y1, x2, y2, stroke="#222", sw=1.0, dash: Optional[str] = None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def polyline(self, pts: Sequence[Tuple[float, float]], stroke="#222", sw=1.5,
                 fill="none", dash: Optional[str] = None):
        if not pts:
            return
        d = f' stroke-dasharray="{dash}"' if dash else ""
        pstr = " ".join(f"{_f(x)},{_f(y)}" for x, y in pts)
        self.parts.append(
            f'<polyline points="{pstr}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def text(self, x, y, s, size=11, anchor="start", fill="#222", weight="normal", angle=None):
        tr = f' transform="rotate({angle} {_f(x)} {_f(y)})"' if angle is not None else ""
        self.parts.append(
            f'<text x="{_f(x)}" y="{_f(y)}" font-family="sans-serif" font-size="{size}" '
            f'text-anchor="{anchor}" fill="{fill}" font-weight="{weight}"{tr}>{_esc(str(s))}</text>')

    def diagnostic_note(self, text: str = "diagnostic figure, not in the paper") -> "_Svg":
        """Grow the canvas by a 16 px strip and write ``text`` there, clear of every drawn element."""
        y = self.h + 12
        self.h += 16
        self.text(self.w - 8, y, text, size=9, anchor="end", fill="#999")
        return self

    def render(self) -> str:
        body = "\n".join(self.parts)
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{_f(self.w)}" height="{_f(self.h)}" '
                f'viewBox="0 0 {_f(self.w)} {_f(self.h)}" font-family="sans-serif">\n'
                f'<rect width="{_f(self.w)}" height="{_f(self.h)}" fill="white"/>\n{body}\n</svg>\n')


class _Panel:
    """A rectangular plotting area (top-left px,py; size pw x ph) with linear data->pixel maps."""

    def __init__(self, svg: _Svg, px, py, pw, ph, xlim, ylim):
        self.s, self.px, self.py, self.pw, self.ph = svg, px, py, pw, ph
        self.x0, self.x1 = xlim
        self.y0, self.y1 = ylim

    def x(self, v):
        return self.px + (v - self.x0) / (self.x1 - self.x0) * self.pw

    def y(self, v):
        return self.py + self.ph - (v - self.y0) / (self.y1 - self.y0) * self.ph

    def frame(self):
        self.s.rect(self.px, self.py, self.pw, self.ph, fill="none", stroke="#888", sw=1.0)

    def xticks(self, vals, fmt=lambda v: f"{v:g}", size=10, label=None):
        for v in vals:
            xp = self.x(v)
            self.s.line(xp, self.py + self.ph, xp, self.py + self.ph + 4, stroke="#888")
            self.s.text(xp, self.py + self.ph + 15, fmt(v), size=size, anchor="middle", fill="#444")
        if label:
            self.s.text(self.px + self.pw / 2, self.py + self.ph + 33, label, size=11, anchor="middle")

    def yticks(self, vals, fmt=lambda v: f"{v:g}", size=10, label=None):
        for v in vals:
            yp = self.y(v)
            self.s.line(self.px - 4, yp, self.px, yp, stroke="#888")
            self.s.text(self.px - 7, yp + 3.5, fmt(v), size=size, anchor="end", fill="#444")
        if label:
            # horizontal y-axis title above the axis (portable: no rotate() text)
            self.s.text(self.px - 2, self.py - 9, label, size=11, anchor="start", fill="#222")


def _ramp(t: float) -> str:
    """Interpolate the OrRd ramp at t in [0,1] (hex)."""
    t = 0.0 if not math.isfinite(t) else max(0.0, min(1.0, t))
    seg = t * (len(_RAMP) - 1)
    i = min(int(seg), len(_RAMP) - 2)
    f = seg - i
    a, b = _RAMP[i], _RAMP[i + 1]
    ch = lambda h, k: int(h[1 + 2 * k:3 + 2 * k], 16)
    r = round(ch(a, 0) + (ch(b, 0) - ch(a, 0)) * f)
    g = round(ch(a, 1) + (ch(b, 1) - ch(a, 1)) * f)
    bl = round(ch(a, 2) + (ch(b, 2) - ch(a, 2)) * f)
    return f"#{r:02x}{g:02x}{bl:02x}"


def _grid(n: int, ncols: int, x0: float, y0: float, pw: float, ph: float,
          gx: float, gy: float) -> "Tuple[List[Tuple[float, float]], float, float]":
    """Row-major top-left (px, py) for n panels of size pw x ph on an ncols grid.

    A partial final row is centred under the full rows above it, so 5 families read as
    ``2 + 2 + 1 (centred)`` rather than ragged-left. Returns the positions plus the total
    (width, height) the grid spans from (x0, y0), so the caller can size the canvas.
    """
    nrows = math.ceil(n / ncols)
    span_w = ncols * pw + (ncols - 1) * gx
    pos: List[Tuple[float, float]] = []
    for i in range(n):
        r, c = divmod(i, ncols)
        row_n = ncols if r < nrows - 1 else (n - r * ncols)     # panels on this row
        row_w = row_n * pw + (row_n - 1) * gx
        offx = (span_w - row_w) / 2.0                            # centre a short last row
        pos.append((x0 + offx + c * (pw + gx), y0 + r * (ph + gy)))
    grid_w = span_w
    grid_h = nrows * ph + (nrows - 1) * gy
    return pos, grid_w, grid_h


# --------------------------------------------------------------------------- figures

def fig_kappa_ccdf(by_model: Dict[str, List[dict]], win_tol: float) -> _Svg:
    """Small-multiples grid: CCDF of kappa per budget, one panel per family.

    A row-major grid (2 columns) sized to len(FAMILIES) -- the four headline families plus the
    large-model cross-scale runs, two per row (a short last row is centred). Canvas grows with the family count."""
    X0, Y0, PW, PH, GX, GY = 62, 62, 268, 196, 62, 64
    pos, gw, gh = _grid(len(FAMILIES), 2, X0, Y0, PW, PH, GX, GY)
    W = X0 + gw + X0
    H = Y0 + gh + 33 + 30                                     # + last-row x-label + legend row
    svg = _Svg(W, H)
    svg.text(W / 2, 22, "Top-mass gap κ by budget — CCDF P[κ > x] per family",
             size=14, anchor="middle", weight="bold")
    win_thr = 1.0 / win_tol                                  # kappa above which a subset other than top-mass wins
    svg.text(W / 2, 39, "vertical dashed line: κ̂ = %.2f, above which a subset other than top-mass wins" % win_thr,
             size=10, anchor="middle", fill="#888")
    xmax = 2.5
    grid = [1.0 + 1.5 * i / 120 for i in range(121)]         # x in [1, 2.5]
    for (fid, label, qk, colour), (px, py) in zip(FAMILIES, pos):
        recs = by_model.get(fid)
        p = _Panel(svg, px, py, PW, PH, (1.0, xmax), (0.0, 1.0))
        svg.text(px, py - 6, f"{label}  ({'QK-norm' if qk else 'no QK-norm'})",
                 size=11, weight="bold", fill=colour)
        p.frame()
        p.xticks([1.0, 1.5, 2.0, 2.5], fmt=lambda v: f"{v:g}", label="κ")
        p.yticks([0, 0.25, 0.5, 0.75, 1.0], fmt=lambda v: f"{v:g}")
        svg.line(p.x(win_thr), py, p.x(win_thr), py + PH, stroke="#bbb", sw=1.0, dash="3,3")
        if not recs:
            continue
        for s in BUDGETS:
            ks = [r["kappa"] for r in recs if r.get("s") == s]
            ys = ccdf(ks, grid)
            pts = [(p.x(t), p.y(y)) for t, y in zip(grid, ys) if math.isfinite(y)]
            svg.polyline(pts, stroke=BUDGET_COLOUR[s], sw=1.6)
    # shared budget legend, centred on its own row below the panels
    ly = H - 14
    lx = W / 2 - 128
    svg.text(lx, ly + 4, "budget  s :", size=11, anchor="start", weight="bold")
    for i, s in enumerate(BUDGETS):
        x = lx + 68 + i * 52
        svg.line(x, ly, x + 20, ly, stroke=BUDGET_COLOUR[s], sw=2.6)
        svg.text(x + 24, ly + 4, str(s), size=11)
    svg.diagnostic_note()
    return svg


def fig_depth_profile(by_model: Dict[str, List[dict]]) -> _Svg:
    """Single panel: win rate vs normalised-depth decile, one line per family."""
    W, H = 660, 430
    svg = _Svg(W, H)
    svg.text(W / 2, 24, "Rate at which a subset other than top-mass wins, by layer depth",
             size=14, anchor="middle", weight="bold")
    px, py, pw, ph = 70, 50, 520, 300
    ymax = 0.7
    p = _Panel(svg, px, py, pw, ph, (0, 9), (0.0, ymax))
    # edge zones (first 8% + last 15% of depth, the edge zones of Table 1, App. B.1) shaded
    svg.rect(p.x(0) , py, p.x(0.72) - p.x(0), ph, fill="#f3f6fb")   # ~first 8% of 10 deciles
    svg.rect(p.x(8.5), py, p.x(9) - p.x(8.5), ph, fill="#f3f6fb")
    p.frame()
    p.xticks(range(10), fmt=lambda v: str(int(v)), label="normalised depth (decile: 0 = first .. 9 = last)")
    p.yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], fmt=lambda v: f"{int(v*100)}%",
             label="win rate (κ̂ above threshold)")
    svg.text(p.x(0.35), py + 12, "edge", size=9, anchor="middle", fill="#8aa")
    svg.text(p.x(8.75), py + 12, "edge", size=9, anchor="middle", fill="#8aa")
    for fid, label, qk, colour in FAMILIES:
        recs = by_model.get(fid)
        if not recs:
            continue
        prof = depth_profile(recs)
        pts = [(p.x(d), p.y(v)) for d, v in enumerate(prof) if math.isfinite(v)]
        svg.polyline(pts, stroke=colour, sw=2.2, dash=("5,3" if qk else None))
        for d, v in enumerate(prof):
            if math.isfinite(v):
                svg.parts.append(f'<circle cx="{_f(p.x(d))}" cy="{_f(p.y(v))}" r="2.4" fill="{colour}"/>')
    # legend
    ly = py + 8
    for i, (fid, label, qk, colour) in enumerate(FAMILIES):
        x, y = px + pw - 150, ly + i * 18
        svg.line(x, y, x + 22, y, stroke=colour, sw=2.4, dash=("5,3" if qk else None))
        svg.text(x + 27, y + 4, label, size=10)
    svg.diagnostic_note()
    return svg


def fig_roc(by_model: Dict[str, List[dict]], budget: int) -> _Svg:
    """Single square panel: ROC of dropped mass (solid) and the -r_eff control (dashed) per family."""
    W, H = 480, 486
    svg = _Svg(W, H)
    svg.text(W / 2, 22, f"Dropped-mass ROC: another subset wins  (s = {budget})",
             size=14, anchor="middle", weight="bold")
    px, py, pw, ph = 62, 44, 360, 360
    p = _Panel(svg, px, py, pw, ph, (0.0, 1.0), (0.0, 1.0))
    p.frame()
    p.xticks([0, 0.25, 0.5, 0.75, 1.0], fmt=lambda v: f"{v:g}", label="false-positive rate")
    p.yticks([0, 0.25, 0.5, 0.75, 1.0], fmt=lambda v: f"{v:g}", label="true-positive rate")
    svg.line(p.x(0), p.y(0), p.x(1), p.y(1), stroke="#ccc", sw=1.0, dash="4,4")     # chance
    # legend box in the lower-right (empty for the solid curves), on a translucent background
    lx, lyt = p.x(0.44), p.y(0.35)
    svg.rect(lx - 8, lyt - 14, 186, 4 + len(FAMILIES) * 17 + 8, fill="white", opacity=0.78)
    for i, (fid, label, qk, colour) in enumerate(FAMILIES):
        recs = by_model.get(fid)
        if not recs:
            continue
        rs = [r for r in recs if r.get("s") == budget]
        dm = [r.get("dropped_mass", float("nan")) for r in rs]
        rf = [-r.get("r_eff", float("nan")) for r in rs]     # spectral control (negated: low r_eff = headroom)
        lab = [r["_win"] for r in rs]
        a_dm = auc(dm, lab)
        svg.polyline([(p.x(f), p.y(t)) for f, t in roc_curve(dm, lab)], stroke=colour, sw=2.0)
        svg.polyline([(p.x(f), p.y(t)) for f, t in roc_curve(rf, lab)], stroke=colour, sw=1.0, dash="3,3")
        y = lyt + i * 17
        svg.line(lx, y, lx + 22, y, stroke=colour, sw=2.2)
        svg.text(lx + 27, y + 4, f"{label}: AUC {a_dm:.2f}", size=10.5)
    svg.text(W / 2, H - 10,
             "solid = dropped mass  ·  dashed = −r_eff spectral control",
             size=9.5, anchor="middle", fill="#888")
    svg.diagnostic_note()
    return svg


def fig_compressibility(by_model: Dict[str, List[dict]], budget: int) -> _Svg:
    """Heatmap grid: median dropped mass per (layer x head), one per family (the map).

    Row-major grid (2 columns) sized to len(FAMILIES): the four headline families plus the large-model
    cross-scale runs (Qwen2.5-7B is 28x28), two per row (a short last row is centred)."""
    X0, Y0, PW, PH, GX, GY = 78, 74, 250, 210, 150, 102
    pos, gw, gh = _grid(len(FAMILIES), 2, X0, Y0, PW, PH, GX, GY)
    W = X0 + gw + X0
    bw, bh = 260, 13
    by = Y0 + gh + 15 + 34                                    # colour bar below grid + head labels
    H = int(by + bh + 30)
    svg = _Svg(W, H)
    svg.text(W / 2, 22, f"The map: median dropped mass per (layer, head)   (s = {budget})",
             size=14, anchor="middle", weight="bold")
    svg.text(W / 2, 39, "rows = layers (0 = first, at top) · columns = heads", size=10,
             anchor="middle", fill="#888")
    for (fid, label, qk, colour), (px, py) in zip(FAMILIES, pos):
        recs = by_model.get(fid)
        svg.text(px, py - 8, f"{label}  ({'QK-norm' if qk else 'no QK-norm'})",
                 size=11, weight="bold", fill=colour)
        if not recs:
            continue
        n_layers = max(r["layer"] for r in recs) + 1
        n_heads = max(r["head"] for r in recs) + 1
        cmap = cell_dropped_mass(recs, budget)
        cw = PW / n_heads
        chh = PH / n_layers
        for (layer, head), v in cmap.items():
            x = px + head * cw
            y = py + layer * chh                            # layer 0 (first) at top
            svg.rect(x, y, cw + 0.6, chh + 0.6, fill=_ramp(v))
        svg.rect(px, py, PW, PH, fill="none", stroke="#888", sw=1.0)
        svg.text(px + PW / 2, py + PH + 15, f"head (0..{n_heads - 1})", size=10, anchor="middle", fill="#444")
    # colour bar, centred on its own row well below the panels
    bx = (W - bw) / 2
    svg.text(W / 2, by - 6, "median dropped mass per (layer, head) cell",
             size=10.5, anchor="middle", fill="#333", weight="bold")
    for i in range(int(bw)):
        svg.rect(bx + i, by, 1.4, bh, fill=_ramp(i / (bw - 1)))
    svg.rect(bx, by, bw, bh, fill="none", stroke="#888", sw=1.0)
    svg.text(bx, by + bh + 13, "0 · non-flat", size=9.5, anchor="end", fill="#666")
    svg.text(bx + bw, by + bh + 13, "high · flat", size=9.5, anchor="start", fill="#666")
    svg.diagnostic_note()
    return svg


# --------------------------------------------------------------------------- CSV of the numbers

def write_csvs(by_model: Dict[str, List[dict]], out_csv: Optional[str], out_map_csv: Optional[str],
               roc_budget: int) -> List[dict]:
    """Per (family, budget): kappa quantiles, win rate, dropped-mass AUC, spectral-control AUC.
    Returns the rows (also used for the console table)."""
    rows: List[dict] = []
    for fid, label, qk, _ in FAMILIES:
        recs = by_model.get(fid)
        if not recs:
            continue
        for s in BUDGETS:
            rs = [r for r in recs if r.get("s") == s]
            if not rs:
                continue
            kap = sorted(_finite([r["kappa"] for r in rs]))
            dm = [r.get("dropped_mass", float("nan")) for r in rs]
            rf = [-r.get("r_eff", float("nan")) for r in rs]
            lab = [r["_win"] for r in rs]
            rows.append(dict(
                family=label, qk_norm=int(qk), s=s, n=len(rs),
                kappa_med=round(quantile(kap, 0.50), 4),
                kappa_p90=round(quantile(kap, 0.90), 4),
                kappa_p99=round(quantile(kap, 0.99), 4),
                nonmass_win=round(sum(lab) / len(lab), 4),
                auc_droppedmass=round(auc(dm, lab), 4),
                auc_neg_reff=round(auc(rf, lab), 4),
            ))
    if out_csv:
        import csv
        cols = ["family", "qk_norm", "s", "n", "kappa_med", "kappa_p90", "kappa_p99",
                "nonmass_win", "auc_droppedmass", "auc_neg_reff"]
        with open(out_csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(cols)
            for r in rows:
                wr.writerow([r[c] for c in cols])
        print(f"wrote {out_csv}")

    # map summary at the ROC budget: what fraction of each family's cells is flat (headroom)?
    map_rows = []
    for fid, label, qk, _ in FAMILIES:
        recs = by_model.get(fid)
        if not recs:
            continue
        cmap = cell_dropped_mass(recs, roc_budget)
        vals = sorted(cmap.values())
        if not vals:
            continue
        frac_head = sum(1 for v in vals if v > 0.25) / len(vals)     # flat cells: bar-m_s > 0.25
        map_rows.append(dict(
            family=label, qk_norm=int(qk), s=roc_budget, n_cells=len(vals),
            cell_dm_min=round(vals[0], 4), cell_dm_med=round(quantile(vals, 0.5), 4),
            cell_dm_max=round(vals[-1], 4), frac_cells_headroom=round(frac_head, 4)))
    if out_map_csv and map_rows:
        import csv
        cols = ["family", "qk_norm", "s", "n_cells", "cell_dm_min", "cell_dm_med",
                "cell_dm_max", "frac_cells_headroom"]
        with open(out_map_csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(cols)
            for r in map_rows:
                wr.writerow([r[c] for c in cols])
        print(f"wrote {out_map_csv}")
    return rows


# --------------------------------------------------------------------------- driver

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=[os.path.join(paths.RUNS, "heads_*/heads.json")],
                    help="heads.json paths or globs (FAMILIES models only; diverse/unknown skipped)")
    ap.add_argument("--out-dir", default=paths.FIGURES, help="directory for the SVG figures (default: out/)")
    ap.add_argument("--out-csv", default=os.path.join(paths.RESULTS, "dropped_mass_by_budget.csv"), help="per (family,budget) kappa/AUC table")
    ap.add_argument("--out-map-csv", default=os.path.join(paths.RESULTS, "dropped_mass_map.csv"), help="map summary: flat-cell share")
    ap.add_argument("--win-tol", type=float, default=0.90, help="win (a subset other than top-mass wins) iff ES <= win_tol*es_mass")
    ap.add_argument("--roc-budget", type=int, default=8, help="budget for the ROC and the map (Table 1 and Figure 3 use s=8)")
    ap.add_argument("--models", default=None,
                    help="comma-separated model ids to include, in order (default: the six "
                         "FAMILIES rows); see fig_dropped_mass.select_families")
    args = ap.parse_args(argv)
    select_families(args.models)

    by_model = load_runs(args.runs, args.win_tol)
    if not by_model:
        raise SystemExit("no known-family runs matched --runs")
    os.makedirs(args.out_dir, exist_ok=True)

    figs = {
        "dropped_mass_kappa_ccdf.svg": fig_kappa_ccdf(by_model, args.win_tol),
        "dropped_mass_depth_profile.svg": fig_depth_profile(by_model),
        "dropped_mass_roc.svg": fig_roc(by_model, args.roc_budget),
        "dropped_mass_map.svg": fig_compressibility(by_model, args.roc_budget),
    }
    for name, svg in figs.items():
        path = os.path.join(args.out_dir, name)
        with open(path, "w") as f:
            f.write(svg.render())
        print(f"wrote {path}")

    rows = write_csvs(by_model, args.out_csv, args.out_map_csv, args.roc_budget)

    # console findings table (so running fig_dropped_mass.py reports numbers, like dropped_mass_auc.py / content_diversity.py)
    present = [(fid, lab) for fid, lab, *_ in FAMILIES if fid in by_model]
    print(f"\ndropped-mass figures over {len(present)} families: " + ", ".join(lab for _, lab in present))
    print(f"\n{'family':13} {'s':>3} {'n':>6} {'med kap':>8} {'p90':>6} {'p99':>6} "
          f"{'win%':>6} {'AUC(mbar)':>9} {'AUC(-reff)':>10}")
    for r in rows:
        print(f"{r['family']:13} {r['s']:>3} {r['n']:>6} {r['kappa_med']:>8.3f} "
              f"{r['kappa_p90']:>6.3f} {r['kappa_p99']:>6.3f} {r['nonmass_win']*100:>5.1f}% "
              f"{r['auc_droppedmass']:>9.3f} {r['auc_neg_reff']:>10.3f}")
    print("\nfigures: kappa CCDF by budget, depth profile, dropped-mass ROC, the map.")
    print("for LaTeX, convert with: for f in %s/dropped_mass_*.svg; do rsvg-convert -f pdf -o \"${f%%.svg}.pdf\" \"$f\"; done"
          % args.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
