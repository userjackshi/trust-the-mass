"""Prefill-probe analysis: does the prefill-legal probe recover the decode-time balancing gain?

Reads the prefill probe deploy runs (``probe_deploy.json``: per-(method, budget) CE/ppl + per-document nll for the
CIs) and computes the **pre-registered verdict** (PROBE-GO / PROBE-STOP) with **document-bootstrap** 95% CIs
(paired across methods, the same mechanics as ``analyze_loss.boot_ci``). Pure stdlib (no torch/numpy), so it
runs on any CPU; writes the canonical ``probe.csv`` / ``probe_ci.csv`` / ``probe_verdict.csv`` with
a leading ``family`` column.

Pre-registered verdict, called at the primary budget s = 8 on ``probe_targeted`` vs the top-mass
incumbent (probe_config):
  * dce(method, s)  = ce(method, s) - ce(topmass, s)                          (nats/token; < 0 == better)
  * frac_gain    = dce(probe_targeted, 8) / dce(targeted, 8)            (share of the balancing gain
                   the prefill probe recovers; NA if targeted did not itself beat top-mass)
  * frac_gap(method)= (ce(topmass,8) - ce(method,8)) / (ce(topmass,8) - ce(dense))   (share of the full
                   top-mass -> dense gap the method closes at budget 8; dense is keyed at s=0)
  * PROBE-GO  iff  dce_hi95(probe_targeted, 8) < -margin  AND  frac_gain >= gain_share_min
  * PROBE-STOP otherwise (the reason names the failing clause).
When ``--offline-glob`` matches, the family's ``probe_offline.json`` swap_recall and its s=8 offline
check result (``gate``) are merged into the verdict row for provenance.

Usage: python code/analyze_probe.py --runs 'runs/probe_*/probe_deploy.json' \
           [--offline-glob 'runs/probe_*/probe_offline.json'] \
           --out-csv out/probe.csv --out-ci-csv out/probe_ci.csv --out-verdict-csv out/probe_verdict.csv \
           [--primary Qwen/Qwen2.5-1.5B] [--gain-share-min 0.25] [--margin 0.002]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
from collections import defaultdict

PRIMARY_S = 8                                            # the pre-registered verdict budget
METHOD_ORDER = ["dense", "topmass", "mass_vnorm", "targeted", "probe_targeted", "probe", "balancing"]


def _pct(xs, q):
    """The analyze_loss percentile: index int(q*n) into the sorted values (no interpolation)."""
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _short(model: str) -> str:
    return model.split("/")[-1]


def _rnd(x, n=5):
    return round(x, n) if isinstance(x, (int, float)) and math.isfinite(x) else ""


def _dense_ce(ppl) -> float:
    """ce of the dense ceiling (keyed at s=0 like measure_loss -- read the single dense sub-entry)."""
    return next(iter(ppl.get("dense", {}).values()), {}).get("ce", float("nan"))


def analyze_one(blob: dict, offline: dict, primary_short: str, gain_share_min: float,
                margin: float, boot: int):
    """Per-run tables, CIs, and the prefill probe verdict. Returns (csv_rows, ci_rows, verdict_row) with a
    leading family column, and prints the console table + verdict."""
    rep = blob["report"]
    fam = _short(rep["model"])
    is_primary = int(fam == primary_short)
    ppl = blob["ppl"]

    by_doc = defaultdict(dict)                            # (method, str(s)) -> {ex: (nll, ntok)}
    for d in blob["per_doc"]:
        by_doc[(d["arm"], str(d["s"]))][d["example"]] = (d["nll_sum"], d["n_tokens"])
    exes = sorted({d["example"] for d in blob["per_doc"]})

    def ce_of(method, s, exlist):
        tn = tt = 0.0
        tab = by_doc.get((method, str(s)), {})
        for ex in exlist:
            if ex in tab:
                tn += tab[ex][0]
                tt += tab[ex][1]
        return tn / tt if tt else float("nan")

    def boot_ci(fn):
        rng = random.Random(0)                           # fresh stream per call: every CI draws the
        vals = []                                        # SAME document resamples, so it is paired
        for _ in range(boot):                            # across methods and reproducible (== analyze_loss).
            pk = [rng.choice(exes) for _ in exes]
            v = fn(pk)
            if v == v:
                vals.append(v)
        return _pct(vals, 0.025), _pct(vals, 0.975)

    def ce_pt(method, s):
        return ppl.get(method, {}).get(str(s), {}).get("ce", float("nan"))

    def ppl_pt(method, s):
        return ppl.get(method, {}).get(str(s), {}).get("ppl", float("nan"))

    ce_dense = _dense_ce(ppl)

    def frac_gap(method, s):
        ce_m = ce_pt("topmass", s)
        denom = ce_m - ce_dense
        if not (math.isfinite(ce_m) and math.isfinite(ce_dense)) or abs(denom) < 1e-12:
            return float("nan")
        return (ce_m - ce_pt(method, s)) / denom

    # ---- per (method, s) table + CIs ----
    methods_s = sorted({(a, s) for a in ppl for s in ppl[a]}, key=lambda t: (t[0], int(t[1])))
    print(f"\n===== {fam} =====  seq_len={rep.get('seq_len')}, docs={rep.get('n_examples')}, "
          f"flat_frac={rep.get('flat_frac')}, primary={'yes' if is_primary else 'no'}")
    print(f"{'method':15} {'s':>3} {'ce':>8} {'ppl':>9} {'dCE_vs_mass':>12} {'frac_gap':>9}")
    csv_rows, ci_rows = [], []
    for (method, s) in methods_s:
        d = ppl[method][str(s)]
        dce = ce_pt(method, s) - ce_pt("topmass", s) if method != "dense" else float("nan")
        fg = frac_gap(method, s) if method != "dense" else float("nan")
        print(f"{method:15} {s:>3} {d['ce']:>8.4f} {d['ppl']:>9.3f} "
              f"{dce:>12.4f} {fg:>9.4f}" if math.isfinite(dce) else
              f"{method:15} {s:>3} {d['ce']:>8.4f} {d['ppl']:>9.3f} {'--':>12} {'--':>9}")
        csv_rows.append([fam, method, s, _rnd(d["ce"]), _rnd(d["ppl"], 4), _rnd(dce), _rnd(fg, 4)])
        if method != "dense":
            dlo, dhi = boot_ci(lambda pk, a=method, ss=s: ce_of(a, ss, pk) - ce_of("topmass", ss, pk))
            ci_rows.append([fam, method, s, _rnd(dce), _rnd(dlo), _rnd(dhi)])

    # ---- pre-registered PROBE-GO / PROBE-STOP verdict at s = 8 on probe_targeted ----
    dce_pt = ce_pt("probe_targeted", PRIMARY_S) - ce_pt("topmass", PRIMARY_S)
    dce_tg = ce_pt("targeted", PRIMARY_S) - ce_pt("topmass", PRIMARY_S)
    dlo, dhi = boot_ci(lambda pk: ce_of("probe_targeted", PRIMARY_S, pk)
                       - ce_of("topmass", PRIMARY_S, pk))
    # frac_gain: share of the balancing gain recovered; NA unless targeted itself beat top-mass.
    frac_gain = (dce_pt / dce_tg) if (math.isfinite(dce_tg) and dce_tg < 0) else "NA"
    fg_pt = frac_gap("probe_targeted", PRIMARY_S)
    fg_tg = frac_gap("targeted", PRIMARY_S)

    clause_a = math.isfinite(dhi) and dhi < -margin
    clause_b = (frac_gain != "NA") and (frac_gain >= gain_share_min)
    if clause_a and clause_b:
        verdict = "PROBE-GO"
        reason = (f"probe_targeted beats top-mass at s={PRIMARY_S} (dce={dce_pt:.4f} nats, "
                  f"hi95={dhi:.4f} < -{margin}) and recovers frac_gain={frac_gain:.2f} of the "
                  f"balancing gain (>= {gain_share_min}).")
    else:
        verdict = "PROBE-STOP"
        fails = []
        if not clause_a:
            fails.append(f"dce_hi95(probe_targeted,{PRIMARY_S})={dhi:.4f} not < -{margin}")
        if not clause_b:
            ft = frac_gain if frac_gain == "NA" else f"{frac_gain:.2f}"
            why = "targeted did not beat top-mass (dce>=0)" if frac_gain == "NA" else \
                  f"< gain_share_min {gain_share_min}"
            fails.append(f"frac_gain={ft} ({why})")
        reason = ("STOP: " + "; ".join(fails) + ". The prefill probe does not recover the "
                  "decode-time balancing gain at matched budget.")

    off_gate, swap_recall = "", ""
    if offline:
        off_gate = _offline_gate(offline, PRIMARY_S)
        swap_recall = _offline_swap_recall(offline, PRIMARY_S)

    ft_cell = frac_gain if frac_gain == "NA" else _rnd(frac_gain, 4)
    print(f"  dce(probe_targeted-topmass, s={PRIMARY_S}) = {dce_pt:.4f} nats  95% CI "
          f"[{dlo:.4f}, {dhi:.4f}]   dce(targeted)={dce_tg:.4f}   frac_gain={ft_cell}")
    print(f"  VERDICT: {verdict} -- {reason}")
    verdict_row = [fam, is_primary, verdict, _rnd(dce_pt), _rnd(dlo), _rnd(dhi), _rnd(dce_tg),
                   ft_cell, _rnd(fg_pt, 4), _rnd(fg_tg, 4), swap_recall, off_gate, reason]
    return csv_rows, ci_rows, verdict_row


def _offline_by_budget(offline: dict):
    """probe_offline.json stores per-budget stats either at top level or under 'report'. Return the by_budget dict (str-keyed) or {}."""
    if not isinstance(offline, dict):
        return {}
    if isinstance(offline.get("by_budget"), dict):
        return offline["by_budget"]
    rep = offline.get("report", {})
    return rep.get("by_budget", {}) if isinstance(rep, dict) else {}


def _offline_gate(offline: dict, s: int):
    bb = _offline_by_budget(offline).get(str(s), {})
    return bb.get("gate", offline.get("gate", "")) if isinstance(bb, dict) else ""


def _offline_swap_recall(offline: dict, s: int):
    bb = _offline_by_budget(offline).get(str(s), {})
    if isinstance(bb, dict):
        for k in ("swap_recall_heldout", "swap_recall"):   # probe_offline.py emits the _heldout name
            if k in bb:
                return _rnd(bb[k], 4)
    if "swap_recall" in offline:
        return _rnd(offline["swap_recall"], 4)
    return ""


def _load_offline(paths):
    """{family_short: blob} and {dirname: blob} for merging offline provenance onto the deploy runs."""
    by_fam, by_dir = {}, {}
    for p in paths:
        try:
            with open(p) as f:
                blob = json.load(f)
        except (OSError, ValueError):
            continue
        by_dir[os.path.dirname(os.path.abspath(p))] = blob
        model = (blob.get("report", {}) or {}).get("model") or blob.get("model")
        if model:
            by_fam[_short(model)] = blob
    return by_fam, by_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="glob of probe_deploy.json (cross-family)")
    ap.add_argument("--offline-glob", default=None, help="glob of probe_offline.json (merged provenance)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--primary", default="Qwen/Qwen2.5-1.5B", help="the reference family, listed first (primary=1)")
    ap.add_argument("--gain-share-min", type=float, default=0.25)
    ap.add_argument("--margin", type=float, default=0.002)
    ap.add_argument("--keep-smoke", action="store_true", help="do not skip paths containing 'smoke'")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--out-ci-csv", default=None)
    ap.add_argument("--out-verdict-csv", default=None)
    args = ap.parse_args(argv)

    paths = sorted(glob.glob(args.runs))
    if not args.keep_smoke:
        paths = [p for p in paths if "smoke" not in p]
    if not paths:
        raise SystemExit(f"no probe_deploy.json matched {args.runs!r} (after smoke skip)")

    off_paths = sorted(glob.glob(args.offline_glob)) if args.offline_glob else []
    off_by_fam, off_by_dir = _load_offline(off_paths)
    primary_short = _short(args.primary)

    all_csv, all_ci, all_verdict = [], [], []
    for p in paths:
        with open(p) as f:
            blob = json.load(f)
        fam = _short(blob["report"]["model"])
        offline = off_by_dir.get(os.path.dirname(os.path.abspath(p))) or off_by_fam.get(fam)
        csv_rows, ci_rows, verdict_row = analyze_one(
            blob, offline, primary_short, args.gain_share_min, args.margin, args.boot)
        all_csv += csv_rows
        all_ci += ci_rows
        all_verdict.append(verdict_row)

    all_verdict.sort(key=lambda v: (0 if v[1] == 1 else 1, v[0]))    # primary family first

    print("\n===== the prefill probe cross-family verdict =====")
    print(f"{'family':20} {'pri':>3} {'call':9} {'dce(pt,8)':>10} {'ci95':>20} "
          f"{'d(tg,8)':>9} {'gain':>7} {'off':>4}")
    for v in all_verdict:
        ci = f"[{v[4]:+.4f},{v[5]:+.4f}]" if isinstance(v[4], (int, float)) else "[--,--]"
        gain = v[7] if isinstance(v[7], str) else f"{v[7]:.2f}"
        dtg = f"{v[6]:+.4f}" if isinstance(v[6], (int, float)) else "--"
        dpt = f"{v[3]:+.4f}" if isinstance(v[3], (int, float)) else "--"
        print(f"{v[0]:20} {v[1]:>3} {v[2]:9} {dpt:>10} {ci:>20} {dtg:>9} {gain:>7} {v[11]:>4}")

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "arm", "s", "ce", "ppl", "dce", "frac_gap"])
            w.writerows(all_csv)
        print(f"wrote {args.out_csv}")
    if args.out_ci_csv:
        with open(args.out_ci_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "arm", "s", "dce", "dce_lo95", "dce_hi95"])
            w.writerows(all_ci)
        print(f"wrote {args.out_ci_csv}")
    if args.out_verdict_csv:
        with open(args.out_verdict_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "primary", "verdict", "dce_probe_targeted", "dce_lo", "dce_hi",
                        "dce_targeted", "frac_gain", "frac_gap_probe_targeted", "frac_gap_targeted",
                        "swap_recall", "offline_gate", "reason"])
            w.writerows(all_verdict)
        print(f"wrote {args.out_verdict_csv}")
    return all_verdict


if __name__ == "__main__":
    main()
