"""Absolute-bound diagnostic figure, not in the paper (``absolute_bounds.{svg,png}``). The numbers
it plots are reported in §2 "Dropped mass" and App. B.6 "Absolute forms".

Reads ``out/absolute_bounds.csv`` (absolute_bounds.py) and renders the separation between absolute bounds and
the optimality gap, at the focal budget s=8. Pure
stdlib -- the SAME _Svg / _Panel builder as fig_dropped_mass; SVG + PNG (ImageMagick via
fig_penalty.render_png). Two panels:

  LEFT  -- Spearman rho per family. Each published absolute form (abs_diam solid, abs_var dashed)
           is ranked against the top-mass error es_mass (left column) and against the gap kappahat
           (right column); the dropped mass bar_m_s against kappahat is drawn as the reference.
           §2 and App. B.6 report rho up to 0.98 against es_mass, falling to 0.21 to 0.70 against
           kappahat (0.48 to 0.73 for bar_m_s).
  RIGHT -- AUC for the label kappahat > 1.11 of {bar_m, abs_diam, abs_var} with 95% cluster-bootstrap
           CI whiskers, per family, bar_m_s on top. App. B.6 reports both absolute forms below
           bar_m_s on every model.

A small inset quotes the small-mass separation (bar_m <= 0.1 and kappahat >= 2, pooled over
families): the diameter bound is small while the gap exceeds 2, as in Example A.2, on measured heads.

Usage:
    python code/fig_absolute_bounds.py                         # writes out/absolute_bounds.{svg,png}
    python code/fig_absolute_bounds.py --fig-dir /tmp/scratch --no-png
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import paths
from fig_dropped_mass import _Svg, _Panel
from fig_penalty import render_png

FOCAL_S = 8
# score/form colours (shared across panels for one reading)
COL_MBAR = "#2ca02c"      # dropped mass bar_m_s (the one-pass predictor)
COL_DIAM = "#1f77b4"      # abs_diam = 2 D bar_m  (diameter/radius form)
COL_VAR = "#d62728"       # abs_var  = sqrt(bar_m/(1-bar_m)) sigma  (variance refinement)
COL_REF = "#888888"       # reference / chance / grid


def _num(v) -> Optional[float]:
    if v in (None, "", "nan", "NaN"):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path) as f:
        return list(csv.DictReader(f))


def _families(rows: List[Dict[str, str]]) -> List[Tuple[str, bool]]:
    """Real families in CSV (provenance) order, with is_large flag (the POOLED aggregate is skipped;
    it feeds the small-mass note, not a family panel)."""
    out: "OrderedDict[str, bool]" = OrderedDict()
    for r in rows:
        if r["family"] not in out and r["family"] != "POOLED":
            out[r["family"]] = (r.get("is_large") == "1")
    return list(out.items())


def _at(rows, family, kind, s, metric) -> Optional[Dict[str, str]]:
    for r in rows:
        if (r["family"] == family and r["kind"] == kind
                and r["metric"] == metric and (s is None or r["s"] == str(s))):
            return r
    return None


# --------------------------------------------------------------------------- LEFT: rho panel
def draw_collapse(svg: _Svg, px, py, pw, ph, rows, fams) -> None:
    svg.text(px, py - 34, "The absolute bound ranks its own error, not the gap",
             size=12.5, weight="bold")
    svg.text(px, py - 19, f"Spearman ρ at s={FOCAL_S}: each form vs es_mass (own error) → vs κ̂ (the "
             "optimality gap)", size=10, fill="#555")
    ylo, yhi = -0.25, 1.0
    p = _Panel(svg, px, py, pw, ph, (0.0, 1.0), (ylo, yhi))
    p.frame()
    p.yticks([-0.25, 0, 0.25, 0.5, 0.75, 1.0], fmt=lambda v: f"{v:g}")
    # the two x-anchors (own error | the gap)
    x_own, x_gap = 0.16, 0.84
    svg.line(p.x(0), p.y(0), p.x(1), p.y(0), stroke=COL_REF, sw=0.8, dash="3,3")   # rho=0
    for xa, lab in ((x_own, "vs es_mass"), (x_gap, "vs κ̂")):
        svg.line(p.x(xa), py, p.x(xa), py + ph, stroke="#ddd", sw=0.8)
        svg.text(p.x(xa), py + ph + 15, lab, size=10.5, anchor="middle", fill="#333")
    svg.text(p.x(x_own), py + ph + 28, "the error the bound covers", size=8.5, anchor="middle", fill="#999")
    svg.text(p.x(x_gap), py + ph + 28, "the optimality gap", size=8.5, anchor="middle", fill="#999")

    def seg(m_own, m_gap, colour, dash):
        y0 = _num(_at(rows, fam, "corr", FOCAL_S, m_own)["value"]) if _at(rows, fam, "corr", FOCAL_S, m_own) else None
        y1 = _num(_at(rows, fam, "corr", FOCAL_S, m_gap)["value"]) if _at(rows, fam, "corr", FOCAL_S, m_gap) else None
        if y0 is None or y1 is None:
            return
        svg.polyline([(p.x(x_own), p.y(y0)), (p.x(x_gap), p.y(y1))], stroke=colour, sw=1.3,
                     dash=dash)
        svg.parts.append(f'<circle cx="{p.x(x_own):.2f}" cy="{p.y(y0):.2f}" r="2.6" fill="{colour}"/>')
        svg.parts.append(f'<circle cx="{p.x(x_gap):.2f}" cy="{p.y(y1):.2f}" r="2.6" fill="none" '
                         f'stroke="{colour}" stroke-width="1.2"/>')

    for fam, _large in fams:
        seg("rho_absdiam_esmass", "rho_absdiam_kappahat", COL_DIAM, None)
        seg("rho_absvar_esmass", "rho_absvar_kappahat", COL_VAR, "4,2")
        # bar_m reference: only the gap side (there is no "own error" anchor for the mass itself)
        rg = _at(rows, fam, "corr", FOCAL_S, "rho_mbar_kappahat")
        if rg and _num(rg["value"]) is not None:
            svg.parts.append(f'<circle cx="{p.x(x_gap):.2f}" cy="{p.y(_num(rg["value"])):.2f}" '
                             f'r="1.8" fill="{COL_MBAR}"/>')
    # legend
    lx, ly = px + 10, py + 12
    svg.rect(lx - 6, ly - 11, 176, 52, fill="white", opacity=0.82, stroke="#ddd", sw=0.6)
    svg.line(lx, ly, lx + 20, ly, stroke=COL_DIAM, sw=1.6)
    svg.text(lx + 25, ly + 4, "abs_diam = 2 D m̄", size=9)
    svg.line(lx, ly + 15, lx + 20, ly + 15, stroke=COL_VAR, sw=1.6, dash="4,2")
    svg.text(lx + 25, ly + 19, "abs_var = √(m̄/(1−m̄)) σ", size=9)
    svg.parts.append(f'<circle cx="{lx + 10:.2f}" cy="{ly + 30:.2f}" r="1.8" fill="{COL_MBAR}"/>')
    svg.text(lx + 25, ly + 34, "m̄ vs κ̂ (reference)", size=9)


# --------------------------------------------------------------------------- RIGHT: AUC head-to-head
def draw_auc(svg: _Svg, px, py, pw, ph, rows, fams) -> None:
    svg.text(px, py - 34, "…and it is a worse win classifier than the dropped mass m̄",
             size=12.5, weight="bold")
    svg.text(px, py - 19, f"AUC(κ̂ > 1.11) at s={FOCAL_S}, 95% cluster-bootstrap CI; m̄ on top",
             size=10, fill="#555")
    xlo, xhi = 0.30, 0.95
    nf = len(fams)
    p = _Panel(svg, px, py, pw, ph, (xlo, xhi), (-0.6, nf - 0.4))
    p.frame()
    p.xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], fmt=lambda v: f"{v:g}", label="AUC( m̄ / abs_diam / abs_var → win )")
    svg.line(p.x(0.5), py, p.x(0.5), py + ph, stroke=COL_REF, sw=1.0, dash="4,3")   # chance
    svg.text(p.x(0.5), py + 10, "chance", size=8.5, anchor="middle", fill="#999")
    series = (("auc_mbar_win", COL_MBAR, +0.24), ("auc_absdiam_win", COL_DIAM, 0.0),
              ("auc_absvar_win", COL_VAR, -0.24))
    for i, (fam, large) in enumerate(fams):
        yc = nf - 1 - i                                   # first family at top
        svg.line(p.x(xlo), p.y(yc), p.x(xhi), p.y(yc), stroke="#f0f0f0", sw=0.6)
        svg.text(px - 6, p.y(yc) + 3, fam + (" *" if large else ""), size=9, anchor="end", fill="#333")
        for metric, colour, dy in series:
            r = _at(rows, fam, "corr", FOCAL_S, metric)
            v = _num(r["value"]) if r else None
            if v is None:
                continue
            y = p.y(yc + dy)
            lo, hi = _num(r["lo95"]), _num(r["hi95"])
            if lo is not None and hi is not None:
                svg.line(p.x(max(xlo, lo)), y, p.x(min(xhi, hi)), y, stroke=colour, sw=1.2)
            svg.parts.append(f'<circle cx="{p.x(min(max(v, xlo), xhi)):.2f}" cy="{y:.2f}" r="2.7" '
                             f'fill="{colour}"/>')
    # legend in the empty lower-left region (every AUC is > 0.5, so the left third is clear)
    lx, ly = px + 10, py + ph - 52
    svg.rect(lx - 6, ly - 11, 122, 52, fill="white", opacity=0.82, stroke="#ddd", sw=0.6)
    for j, (name, colour) in enumerate((("bare mass m̄", COL_MBAR), ("abs_diam", COL_DIAM),
                                        ("abs_var", COL_VAR))):
        yy = ly + j * 15
        svg.parts.append(f'<circle cx="{lx + 8:.2f}" cy="{yy:.2f}" r="2.7" fill="{colour}"/>')
        svg.line(lx + 2, yy, lx + 14, yy, stroke=colour, sw=1.2)
        svg.text(lx + 22, yy + 4, name, size=9)


# --------------------------------------------------------------------------- small-mass annotation
def draw_smallmass_note(svg: _Svg, x, y, w, rows) -> None:
    """Quote the POOLED small-mass row (bar_m <= 0.1 and kappahat >= 2): the diameter bound is small
    while the gap exceeds 2, as in Example A.2, on measured heads."""
    d = {r["metric"]: r for r in rows if r["family"] == "POOLED"
         and r["kind"] == "smallmass" and r["s"] == str(FOCAL_S)}
    svg.rect(x, y, w, 46, fill="#fff8f0", stroke="#e8c9a0", sw=0.8)
    svg.text(x + 8, y + 15, "Small-mass separation  (m̄ ≤ 0.1  ∧  κ̂ ≥ 2, s=%d, "
             "pooled over families):" % FOCAL_S, size=9.5, weight="bold", fill="#8a5a20")
    if d:
        n = d["med_esmass"]["n"]
        esm = _num(d["med_esmass"]["value"])
        adm = _num(d["med_absdiam"]["value"])
        kap = _num(d["med_kappahat"]["value"])
        svg.text(x + 8, y + 30, f"{n} measured heads: med es_mass {esm:.2g} — a negligible error the "
                 f"diameter bound certifies (med 2Dm̄ {adm:.2g}) — while med κ̂ {kap:.2g} exceeds 2.",
                 size=9, fill="#6a4010")
        svg.text(x + 8, y + 42, "The absolute bound survives; only the ratio κ̂, the optimality gap, "
                 "diverges (Example A.2 on real heads).", size=8.5, fill="#8a6a40")
    else:
        svg.text(x + 8, y + 30, "no pooled small-mass rows at this handle.", size=9, fill="#6a4010")


# --------------------------------------------------------------------------- build
def build(csv_path: str) -> _Svg:
    rows = read_csv(csv_path)
    fams = _families(rows)
    X0, Y0 = 60, 96
    PW_L, PW_R, PH, GX = 340, 400, 300, 96
    W = X0 + PW_L + GX + PW_R + 30
    H = Y0 + PH + 50 + 64
    svg = _Svg(W, H)
    svg.text(20, 26, "Absolute bounds are prior art; the optimality gap is the object",
             size=14, weight="bold")
    svg.text(20, 45, "The published absolute bounds (tvtopk/CAOTE line) rank the mass set's own "
             "error, not the gap κ̂ = es_mass/ES — the separation, measured. Provenance: "
             "out/absolute_bounds.csv", size=9.5, fill="#888")
    draw_collapse(svg, X0, Y0, PW_L, PH, rows, fams)
    draw_auc(svg, X0 + PW_L + GX, Y0, PW_R, PH, rows, fams)
    draw_smallmass_note(svg, X0, Y0 + PH + 50, PW_L + GX + PW_R, rows)
    if any(large for _f, large in fams):
        svg.text(W - 30, H - 6, "* Qwen2.5-7B: large-model cross-scale run", size=8, anchor="end", fill="#999")
    svg.diagnostic_note()
    return svg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Absolute-bound diagnostic figure, not in the paper "
                                             "(reads absolute_bounds.py output).")
    ap.add_argument("--csv", default=os.path.join(paths.RESULTS, "absolute_bounds.csv"))
    ap.add_argument("--fig-dir", default=paths.FIGURES)
    ap.add_argument("--no-png", action="store_true", help="write SVG only")
    args = ap.parse_args(argv)
    svg = build(args.csv)
    os.makedirs(args.fig_dir, exist_ok=True)
    out = os.path.join(args.fig_dir, "absolute_bounds.svg")
    with open(out, "w", encoding="utf-8") as f:
        f.write(svg.render())
    print(f"wrote {out}")
    if not args.no_png:
        render_png(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
