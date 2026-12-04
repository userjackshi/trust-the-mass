"""Ceiling figure: the oracle-ceiling panel (``ceiling_grid.{svg,png}``), Figure 2 (App. B.5); ``--compact`` gives Figure 1.

Reads ``out/ceiling.csv`` (ceiling.py). One small-multiple per family (the eight
of-record families + the two large-model runs, visually marked) plus a POOLED panel.
Per budget s in {4,8,16,32} it draws the top-mass -> dense reconstruction gap NORMALISED so the
top-mass residual == 1 and dense == 0, decomposed into:

  * the UNCLOSABLE remainder  ES/es_mass = 1 - med closure_oracle  (the big lower block: the exact
    size-s optimum over the candidate set, ES_pool of Definition 2.2, cannot get the residual below
    this -- unclosable by any size-s subset of the candidate set);
  * the CLOSABLE cap  [floor, 1] = med closure_oracle  (the only part of the gap to dense a
    size-s subset of the candidate set can remove);
  * the BALANCING level  es_bal/es_mass = 1 - med closure_bal, drawn beside the oracle floor with
    its 95% CI whisker -- it sits ON the floor (balancing attains the pool optimum on the median).

The figure's reading: the remainder of the gap to dense is unclosable at size s within the candidate
set (ES_pool, Definition 2.2), and balancing sits on the closable floor -- so a "% of the gap
recovered" claim must be read against the closable cap, not against dense. CI whiskers are the
cluster-bootstrap 95% CIs from the CSV.

``--compact`` emits the PAPER variant (``ceiling_compact``): the same bars, but a single row
of three panels -- POOLED, the reference family Qwen2.5-1.5B, and OLMo-2-1B (the largest cap in the
CSV, so the across-family range is visible) -- with no title/subtitle/footer (the LaTeX caption
carries them) and larger type, sized for a 3.25 in column.

Pure stdlib -- the SAME _Svg / _Panel builder as fig_dropped_mass and the other figure scripts; SVG + PNG
(the PNG needs ImageMagick ``convert``, via fig_penalty.render_png). Writes to
--fig-dir (default paths.FIGURES). ES is the EXACT POOL optimum ES_pool >= ES_true, so the drawn
closable cap is a LOWER bound and the unclosable block a per-pool statement (bounded by the candidate-set sweep, App. B.2).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
from typing import Dict, List, Optional, Tuple

import paths
from fig_dropped_mass import _Svg, _Panel
from fig_penalty import render_png

BUDGETS = [4, 8, 16, 32]

# Explicit font stack so the ĉ / A* / arrow glyphs resolve to a real face in the renderer
# (generic "sans-serif" hits a fallback with no combining-circumflex coverage -> tofu).
FONT_STACK = "'Liberation Sans','DejaVu Sans',Helvetica,Arial,sans-serif"

# panel order: POOLED first, then the eight of-record families, the two large-model runs last (marked).
# (csv_family_key, display_label, is_large, is_pooled)
PANELS: List[Tuple[str, str, bool, bool]] = [
    ("POOLED",          "POOLED (8 families)", False, True),
    ("Qwen2.5-1.5B",    "Qwen2.5-1.5B",        False, False),
    ("Llama-3.2-1B",    "Llama-3.2-1B",        False, False),
    ("OLMo-2-0425-1B",  "OLMo-2-1B",           False, False),
    ("Qwen3-1.7B",      "Qwen3-1.7B",          False, False),
    ("Qwen3-0.6B",      "Qwen3-0.6B",          False, False),
    ("Qwen3-4B",        "Qwen3-4B",            False, False),
    ("gemma-2-2b",      "gemma-2-2b",          False, False),
    ("gemma-3-1b-pt",   "gemma-3-1b-pt",       False, False),
    ("Qwen2.5-7B",      "Qwen2.5-7B",          True,  False),
    ("Qwen3-14B",       "Qwen3-14B",           True,  False),
]
NCOLS = 6

# --compact paper variant: the POOLED panel + the two ends of the cap range that matter --
# Qwen2.5-1.5B (the reference family, cap ~1-4%) and OLMo-2-1B (the largest cap in the CSV, ~18%).
COMPACT_PANELS: List[Tuple[str, str, bool, bool]] = [
    ("POOLED",          "POOLED (8 families)", False, True),
    ("Qwen2.5-1.5B",    "Qwen2.5-1.5B",        False, False),
    ("OLMo-2-0425-1B",  "OLMo-2-1B",           False, False),
]
# compact type scale, in px on a ~640 px canvas printed 3.25 in wide (1 px = 0.366 pt).
FS_HEAD, FS_TICK, FS_AXIS, FS_LEG, FS_REF = 17.0, 14.0, 14.0, 14.0, 12.0

COL_UNCLOS = "#c3ccd7"    # unclosable remainder block (ES/es_mass) -- muted slate
COL_CLOS = "#fdae61"        # closable cap (med closure_oracle) -- OrRd headroom accent (fig_dropped_mass convention)
COL_FLOOR = "#1f4e79"       # exact-oracle floor line (ES/es_mass)
COL_BAL = "#2ca02c"         # balancing level (es_bal/es_mass) -- on the floor is good (green)
COL_POOLED = "#10345c"      # POOLED panel title
COL_LARGE = "#d17400"          # large-model run title / marker


def _read(path: str) -> List[Dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _num(row: Dict[str, str], key: str) -> Optional[float]:
    v = row.get(key)
    if v in (None, "", "nan", "NaN", "inf", "-inf"):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _cells_by_family(rows: List[Dict[str, str]]) -> Dict[Tuple[str, int], Dict[str, str]]:
    out: Dict[Tuple[str, int], Dict[str, str]] = {}
    for r in rows:
        s = _num(r, "s")
        if s is not None:
            out[(r.get("family", ""), int(round(s)))] = r
    return out


def _decomp(row: Dict[str, str]) -> Optional[dict]:
    """Per (family,s) draw quantities in residual/top-mass units (dense=0, top-mass=1):
    floor = 1 - med closure_oracle (with CI); bal = 1 - med closure_bal (with CI)."""
    co = _num(row, "med_closure_oracle")
    cb = _num(row, "med_closure_bal")
    if co is None or cb is None:
        return None
    co_lo, co_hi = _num(row, "closure_oracle_lo95"), _num(row, "closure_oracle_hi95")
    cb_lo, cb_hi = _num(row, "closure_bal_lo95"), _num(row, "closure_bal_hi95")
    floor = 1.0 - co
    bal = 1.0 - cb
    # CI on the closure flips to a CI on the residual level: [1 - hi, 1 - lo]
    floor_lo = (1.0 - co_hi) if co_hi is not None else floor
    floor_hi = (1.0 - co_lo) if co_lo is not None else floor
    bal_lo = (1.0 - cb_hi) if cb_hi is not None else bal
    bal_hi = (1.0 - cb_lo) if cb_lo is not None else bal
    return dict(floor=floor, floor_lo=floor_lo, floor_hi=floor_hi,
                bal=bal, bal_lo=bal_lo, bal_hi=bal_hi,
                closure_oracle=co, closure_bal=cb,
                recovery=_num(row, "med_recovery_closable"), win=_num(row, "win_rate"))


def _draw_bars(svg: _Svg, p: _Panel, cells: Dict[Tuple[str, int], Dict[str, str]],
               family: str, k: float = 1.0) -> None:
    """The per-budget marks themselves -- shared by the full grid and the compact paper variant so
    both read off identical geometry. ``k`` scales stroke widths / marker sizes only."""
    hw = 0.34                                             # bar half-width in budget-slot units
    for i, s in enumerate(BUDGETS):
        row = cells.get((family, s))
        d = _decomp(row) if row else None
        xc = i + 0.5
        x0, x1 = p.x(xc - hw), p.x(xc + hw)
        if d is None:
            svg.text(p.x(xc), p.y(0.5), "n/a", size=8 * k, anchor="middle", fill="#bbb")
            continue
        yb, yt = p.y(0.0), p.y(1.0)
        yf = p.y(max(0.0, min(1.0, d["floor"])))
        # unclosable remainder block [0, floor]
        svg.rect(x0, yf, x1 - x0, yb - yf, fill=COL_UNCLOS, stroke="#8a97a6", sw=0.5 * k)
        # closable cap [floor, 1]
        svg.rect(x0, yt, x1 - x0, yf - yt, fill=COL_CLOS, stroke="#c67f2e", sw=0.5 * k, opacity=0.92)
        # exact-oracle floor line + CI whisker (left half of the bar)
        svg.line(x0, yf, x1, yf, stroke=COL_FLOOR, sw=1.6 * k)
        xw = p.x(xc - hw * 0.42)
        svg.line(xw, p.y(d["floor_lo"]), xw, p.y(d["floor_hi"]), stroke=COL_FLOOR, sw=1.2 * k)
        svg.line(xw - 2 * k, p.y(d["floor_lo"]), xw + 2 * k, p.y(d["floor_lo"]),
                 stroke=COL_FLOOR, sw=1.2 * k)
        svg.line(xw - 2 * k, p.y(d["floor_hi"]), xw + 2 * k, p.y(d["floor_hi"]),
                 stroke=COL_FLOOR, sw=1.2 * k)
        # balancing level marker + CI whisker (right half of the bar)
        xb = p.x(xc + hw * 0.42)
        yl = p.y(max(0.0, min(1.0, d["bal"])))
        svg.line(xb - 4.5 * k, yl, xb + 4.5 * k, yl, stroke=COL_BAL, sw=1.8 * k)
        svg.line(xb, p.y(d["bal_lo"]), xb, p.y(d["bal_hi"]), stroke=COL_BAL, sw=1.1 * k)
        svg.parts.append(f'<circle cx="{xb:.2f}" cy="{yl:.2f}" r="{1.8 * k:.2f}" fill="{COL_BAL}"/>')


def draw_panel(svg: _Svg, px: float, py: float, pw: float, ph: float,
               cells: Dict[Tuple[str, int], Dict[str, str]], family: str, label: str,
               is_large: bool, is_pooled: bool, show_yaxis: bool) -> None:
    """One family's decomposition small-multiple: a normalised gap bar per budget."""
    title_col = COL_POOLED if is_pooled else (COL_LARGE if is_large else "#222")
    suffix = "   [16k ctx]" if family == "Qwen2.5-7B" else ""
    svg.text(px, py - 7, f"{label}{suffix}", size=11,
             weight=("bold" if (is_pooled or is_large) else "bold"), fill=title_col)

    p = _Panel(svg, px, py, pw, ph, (0.0, len(BUDGETS)), (0.0, 1.06))
    # top-mass (=1) reference + dense (=0) baseline
    svg.line(px, p.y(1.0), px + pw, p.y(1.0), stroke="#999", sw=1.0, dash="4,3")
    p.frame()
    p.xticks([i + 0.5 for i in range(len(BUDGETS))], fmt=lambda v: str(BUDGETS[int(v)]),
             label="budget s")
    p.yticks([0, 0.25, 0.5, 0.75, 1.0],
             fmt=(lambda v: f"{v:g}") if show_yaxis else (lambda v: ""))
    if show_yaxis:                                       # rotated y-title, clear of the panel title
        svg.text(px - 42, py + ph / 2, "residual / top-mass", size=9.5, anchor="middle",
                 fill="#555", angle=-90)
    svg.text(px + 3, p.y(1.0) - 4, "top-mass", size=7.5, anchor="start", fill="#999")
    _draw_bars(svg, p, cells, family)


def draw_panel_compact(svg: _Svg, px: float, py: float, pw: float, ph: float,
                       cells: Dict[Tuple[str, int], Dict[str, str]], family: str, label: str,
                       is_pooled: bool, show_yaxis: bool) -> None:
    """Compact (paper-column) version of draw_panel: same bars, bigger type, hand-rolled axes.

    Axis chrome is drawn here rather than via _Panel.xticks/_Panel.yticks because those hard-code
    the tick/label offsets for the 10 px screen scale; at the compact type scale the labels would
    collide with the frame."""
    svg.text(px, py - 10, label, size=FS_HEAD, weight="bold",
             fill=(COL_POOLED if is_pooled else "#222"))

    p = _Panel(svg, px, py, pw, ph, (0.0, len(BUDGETS)), (0.0, 1.12))
    svg.line(px, p.y(1.0), px + pw, p.y(1.0), stroke="#999", sw=1.2, dash="4,3")
    p.frame()
    for i, s in enumerate(BUDGETS):                       # budget ticks + labels
        xp = p.x(i + 0.5)
        svg.line(xp, py + ph, xp, py + ph + 4.5, stroke="#888", sw=1.0)
        svg.text(xp, py + ph + 18, str(s), size=FS_TICK, anchor="middle", fill="#333")
    svg.text(px + pw / 2, py + ph + 37, "budget s", size=FS_AXIS, anchor="middle", fill="#222")
    for v in (0.0, 0.25, 0.5, 0.75, 1.0):                 # ticks at 5, labels at 3 (space)
        yp, lab = p.y(v), (v in (0.0, 0.5, 1.0))
        svg.line(px - (5.5 if lab else 3.0), yp, px, yp, stroke="#888", sw=1.0)
        if show_yaxis and lab:
            svg.text(px - 9, yp + FS_TICK * 0.35, f"{v:g}", size=FS_TICK, anchor="end", fill="#333")
    svg.text(px + 4, p.y(1.0) - 5, "top-mass", size=FS_REF, anchor="start", fill="#8f8f8f")
    _draw_bars(svg, p, cells, family, k=1.25)


def draw_legend(svg: _Svg, x: float, y: float, w: float) -> None:
    """Shared decomposition legend on its own strip below the grid."""
    svg.rect(x, y, w, 40, fill="#fbfcfd", stroke="#e2e6ea", sw=0.8)
    cx = x + 16
    cy = y + 15
    # unclosable swatch
    svg.rect(cx, cy - 8, 22, 12, fill=COL_UNCLOS, stroke="#8a97a6", sw=0.5)
    svg.text(cx + 28, cy, "remainder to dense  ES_pool/es(A*)  (cannot be closed by any candidate subset)",
             size=9, fill="#333")
    # closable swatch
    cy2 = y + 31
    svg.rect(cx, cy2 - 8, 22, 12, fill=COL_CLOS, stroke="#c67f2e", sw=0.5)
    svg.text(cx + 28, cy2, "cap  ĉ = 1 - ES_pool/es(A*)  (median, exact over the candidate set)",
             size=9, fill="#333")
    # floor + balancing keys (right column)
    rx = x + w * 0.60
    svg.line(rx, cy - 3, rx + 20, cy - 3, stroke=COL_FLOOR, sw=1.6)
    svg.text(rx + 26, cy, "candidate-set optimum (95% CI whisker)", size=9, fill="#333")
    svg.line(rx + 4, cy2 - 3, rx + 16, cy2 - 3, stroke=COL_BAL, sw=1.8)
    svg.parts.append(f'<circle cx="{rx + 10:.2f}" cy="{cy2 - 3:.2f}" r="1.8" fill="{COL_BAL}"/>')
    svg.text(rx + 26, cy2, "balancing level  es(A_bal)/es(A*)", size=9, fill="#333")


LEGEND_H = 50


def draw_legend_compact(svg: _Svg, x: float, y: float, w: float) -> None:
    """Four keys in 2 rows x 2 columns; the parenthetical glosses move to the LaTeX caption."""
    svg.rect(x, y, w, LEGEND_H, fill="#fbfcfd", stroke="#e2e6ea", sw=0.8)
    r1, r2 = y + 19, y + 39
    c1, c2 = x + 13, x + w * 0.52
    sw_w, sw_h = 26.0, 14.0
    # left column: the two stacked blocks
    svg.rect(c1, r1 - 10, sw_w, sw_h, fill=COL_UNCLOS, stroke="#8a97a6", sw=0.7)
    svg.text(c1 + sw_w + 8, r1, "remainder to dense  ES_pool/es(A*)", size=FS_LEG, fill="#333")
    svg.rect(c1, r2 - 10, sw_w, sw_h, fill=COL_CLOS, stroke="#c67f2e", sw=0.7)
    svg.text(c1 + sw_w + 8, r2, "cap  ĉ = 1 - ES_pool/es(A*)", size=FS_LEG, fill="#333")
    # right column: the two level marks
    svg.line(c2, r1 - 4, c2 + sw_w, r1 - 4, stroke=COL_FLOOR, sw=2.1)
    svg.text(c2 + sw_w + 8, r1, "candidate-set optimum (95% CI)", size=FS_LEG, fill="#333")
    svg.line(c2 + 3, r2 - 4, c2 + sw_w - 3, r2 - 4, stroke=COL_BAL, sw=2.3)
    svg.parts.append(f'<circle cx="{c2 + sw_w / 2:.2f}" cy="{r2 - 4:.2f}" r="2.3" fill="{COL_BAL}"/>')
    svg.text(c2 + sw_w + 8, r2, "balancing  es(A_bal)/es(A*)", size=FS_LEG, fill="#333")


def build_compact(csv_path: str) -> _Svg:
    """Single-row, three-panel paper variant: no title/subtitle/footer, larger type, ~640 px wide
    (printed 3.25 in => 1 px ~ 0.366 pt, so the tick/legend type lands at ~5.1 pt and the panel
    headers at ~6.2 pt)."""
    rows = _read(csv_path)
    cells = _cells_by_family(rows)

    X0, Y0, PW, PH, GX = 36, 32, 180, 158, 26
    n = len(COMPACT_PANELS)
    grid_w = n * PW + (n - 1) * GX
    W = X0 + grid_w + 13
    legend_y = Y0 + PH + 48                               # clear the tick labels + "budget s"
    H = legend_y + LEGEND_H + 8

    svg = _Svg(W, H)
    for idx, (fam, label, _is_large, is_pooled) in enumerate(COMPACT_PANELS):
        px = X0 + idx * (PW + GX)
        draw_panel_compact(svg, px, Y0, PW, PH, cells, fam, label, is_pooled,
                           show_yaxis=(idx == 0))
    draw_legend_compact(svg, X0, legend_y, grid_w)
    return svg


def write_svg(svg: _Svg, path: str) -> str:
    """Render with the explicit FONT_STACK substituted for the generic family (symbol coverage)."""
    with open(path, "w") as f:
        f.write(svg.render().replace('font-family="sans-serif"', f'font-family="{FONT_STACK}"'))
    print(f"wrote {path}")
    return path


def render_png_to(svg_path: str, png_path: str, density: int = 240) -> Optional[str]:
    """Rasterise to an EXPLICIT png path (fig_penalty.render_png only writes beside the SVG)."""
    cmd = ["convert", "-density", str(density), "-background", "white", svg_path, png_path]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except (subprocess.CalledProcessError, OSError) as e:
        print(f"  PNG render failed for {os.path.basename(svg_path)}: {e}")
        return None
    print(f"wrote {png_path}")
    return png_path


def build(csv_path: str) -> _Svg:
    rows = _read(csv_path)
    cells = _cells_by_family(rows)

    X0, Y0, PW, PH, GX, GY = 62, 80, 210, 188, 30, 74
    nrows = math.ceil(len(PANELS) / NCOLS)
    W = X0 + NCOLS * PW + (NCOLS - 1) * GX + 24
    grid_h = nrows * PH + (nrows - 1) * GY
    legend_y = Y0 + grid_h + 50                           # clear the bottom row's "budget s" x-labels
    H = legend_y + 40 + 26                                # legend strip (40) + bottom caption room

    svg = _Svg(W, H)
    svg.text(20, 26, "Balancing recovers the closable share ĉ in every family and budget",
             size=14, weight="bold")
    svg.text(20, 45, "Per family and budget, the residual is normalized so that top-mass sits "
                     "at 1 and dense at 0. The cap is the share found by exact enumeration "
                     "over the candidate set, and the block below it is the remainder that "
                     "cannot be closed by any candidate subset.",
             size=9.5, fill="#888")

    for idx, (fam, label, is_large, is_pooled) in enumerate(PANELS):
        r, c = divmod(idx, NCOLS)
        px = X0 + c * (PW + GX)
        py = Y0 + r * (PH + GY)
        draw_panel(svg, px, py, PW, PH, cells, fam, label, is_large, is_pooled, show_yaxis=(c == 0))

    draw_legend(svg, X0, legend_y, NCOLS * PW + (NCOLS - 1) * GX)
    svg.text(20, H - 8, "Since ES_pool >= ES, the cap is a lower bound on the share a subset "
                        "can close, and the balancing selector searches the same candidate set. "
                        "Cluster-bootstrap 95% CIs, seed 20260710.",
             size=8.5, fill="#999")
    return svg


def _extend_panels(csv_path: str) -> None:
    """Append a panel for every family in the CSV that PANELS does not list (a run added with
    ``ceiling.py --runs``); on the paper's CSV every family is listed and nothing changes."""
    if not os.path.exists(csv_path):
        return
    known = {fam for fam, *_ in PANELS}
    with open(csv_path) as f:
        fams = list(dict.fromkeys(row["family"] for row in csv.DictReader(f)))
    for fam in fams:
        if fam not in known:
            PANELS.append((fam, fam, False, False))
            known.add(fam)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=os.path.join(paths.RESULTS, "ceiling.csv"))
    ap.add_argument("--fig-dir", default=paths.FIGURES)
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--compact", action="store_true",
                    help="three-panel single-row paper variant (ceiling_compact)")
    ap.add_argument("--svg-out", default=None,
                    help="explicit SVG path (default <fig-dir>/<name>.svg)")
    ap.add_argument("--png-out", default=None,
                    help="explicit PNG path (default beside the SVG)")
    ap.add_argument("--density", type=int, default=None,
                    help="ImageMagick -density (default 150; 240 for --compact)")
    args = ap.parse_args(argv)

    os.makedirs(args.fig_dir, exist_ok=True)
    _extend_panels(args.csv)
    if args.compact:
        svg, name, density = build_compact(args.csv), "ceiling_compact", args.density or 240
    else:
        svg, name, density = build(args.csv), "ceiling_grid", args.density or 150
    out = args.svg_out or os.path.join(args.fig_dir, name + ".svg")
    write_svg(svg, out)
    if not args.no_png:
        if args.png_out:
            render_png_to(out, args.png_out, density)
        else:
            render_png(out, density)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
