"""Curvature "conversion predictor" analysis: does the per-cell predictor's ΔCE track the measured
ΔCE, and does a predictor-ranked cell-set recover the global-balancing gain the flat map does not?

Two modes, all pure stdlib (json/csv/math/random/glob/argparse) -- no torch/numpy -- so they
run on any CPU. Both modes print a compact table.

  (a) --scatter   : predicted vs MEASURED ΔCE, one point per (family, group, s). The measured ΔCE
                    is ce(method, s) - ce(topmass, s) from the held-out loss dev runs (map_targeted<->targeted,
                    global<->balancing) plus, optionally, from extra curvature_deploy.json runs (each method
                    vs its own group's prediction). Scatter check: Spearman rank corr >= 0.8 AND 100%
                    sign agreement on the points with |measured| > 0.01.
  (b) --control   : per-method ΔCE(s=8) + doc-bootstrap CI from ONE curvature_deploy.json, and the capture
                    ratios ΔCE(method)/ΔCE(global). Control check: grad_matched ratio >= control_min AND
                    random_matched ratio < grad_matched ratio - 0.2 AND the map ratio reproduces its
                    held-out-loss reference (--map-ref-ratio) within 0.15.

Usage:
  python code/analyze_curvature.py --scatter  --pred-glob 'runs/curvature_*/curvature_pred.json' \
      --measured-glob 'runs/loss_*/loss.json' [--extra-measured 'runs/curvature_*/curvature_deploy.json'] \
      --out-csv out/curvature_scatter.csv
  python code/analyze_curvature.py --control  --deploy runs/curvature_<tag>/curvature_deploy.json --map-ref-ratio 0.15 --out-csv out/curvature_control.csv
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
import paths

BOOT = 2000
PRIMARY_S = 8
# the fixed held-out-loss selector each pred group is measured against in --scatter (selectors of the held-out loss runs' loss.json):
LOSS_MEASURED_METHOD = {"map_targeted": "targeted", "global": "balancing"}


# --------------------------------------------------------------------------- small stats (stdlib)


def _short(model: str) -> str:
    return model.split("/")[-1] if model else ""


def _pct(xs, q):
    """analyze_loss percentile: index int(q*n) into the sorted values (no interpolation)."""
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _rnd(x, n=5):
    return round(x, n) if isinstance(x, (int, float)) and math.isfinite(x) else ""


def _avg_ranks(xs):
    """Average (fractional) ranks with tie handling -- like fig_dropped_mass._avg_ranks."""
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


def _pearson(xs, ys):
    n = len(xs)
    if n < 2:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return float("nan")
    return sxy / math.sqrt(sxx * syy)


def _spearman(xs, ys):
    """Spearman rank correlation = Pearson on the average ranks (stdlib)."""
    if len(xs) < 2:
        return float("nan")
    return _pearson(_avg_ranks(list(xs)), _avg_ranks(list(ys)))


def _sign(x):
    return (x > 0) - (x < 0)


# --------------------------------------------------------------------------- deploy-blob CE helpers


def _ce_pt(blob, method, s):
    d = blob.get("ppl", {}).get(method, {}).get(str(s))
    return d["ce"] if d else float("nan")


def _dce_pt(blob, method, s):
    """Measured ΔCE point estimate = ce(method, s) - ce(topmass, s) (dense keyed at s=0; mirror
    analyze_loss -- topmass is always looked up at the SAME budget s)."""
    return _ce_pt(blob, method, s) - _ce_pt(blob, "topmass", s)


def _by_doc(blob):
    by = defaultdict(dict)                                # (method, str(s)) -> {ex: (nll, ntok)}
    for d in blob.get("per_doc", []):
        by[(d["arm"], str(d["s"]))][d["example"]] = (d["nll_sum"], d["n_tokens"])
    exes = sorted({d["example"] for d in blob.get("per_doc", [])})
    return by, exes


def _dce_ci(blob, method, s, boot=BOOT):
    """Paired document-bootstrap 95% CI on ce(method, s) - ce(topmass, s) -- the analyze_loss.boot_ci
    mechanics (fresh Random(0) per call, so the resample stream is identical/paired across methods)."""
    by, exes = _by_doc(blob)
    if not exes:
        return float("nan"), float("nan")

    def ce(a, exl):
        tn = tt = 0.0
        tab = by.get((a, str(s)), {})
        for ex in exl:
            if ex in tab:
                tn += tab[ex][0]
                tt += tab[ex][1]
        return tn / tt if tt else float("nan")

    rng = random.Random(0)
    vals = []
    for _ in range(boot):
        pk = [rng.choice(exes) for _ in exes]
        v = ce(method, pk) - ce("topmass", pk)
        if v == v:
            vals.append(v)
    return _pct(vals, 0.025), _pct(vals, 0.975)


# --------------------------------------------------------------------------- loaders


def _load_by_tag(pattern, key):
    """{family_short: blob} for the first run of each family matching the glob (report.model tag)."""
    out = {}
    for p in sorted(glob.glob(pattern) if pattern else []):
        try:
            with open(p) as f:
                blob = json.load(f)
        except (OSError, ValueError):
            continue
        fam = _short((blob.get("report", {}) or {}).get("model"))
        if fam and fam not in out:
            blob["_path"] = p
            out[fam] = blob
    return out


def _pred_dce(group, s):
    """The predictor's ΔCE for a group at budget s (pred_dce8 / pred_dce16)."""
    return group.get(f"pred_dce{int(s)}")


# --------------------------------------------------------------------------- (a) scatter check


def run_scatter(args):
    preds = _load_by_tag(args.pred_glob, "pred")
    measured = _load_by_tag(args.measured_glob, "loss")
    extra = _load_by_tag(args.extra_measured, "curvature") if args.extra_measured else {}
    if not preds:
        raise SystemExit(f"no curvature_pred.json matched {args.pred_glob!r}")

    # rows: (family, group, s, pred, measured, n_cells) plus optional measured-CI provenance.
    rows = []
    ci_rows = []
    for fam, pred in sorted(preds.items()):
        groups = pred.get("groups", {}) or {}
        loss_tab = measured.get(fam)
        if loss_tab:
            for group, method in LOSS_MEASURED_METHOD.items():
                g = groups.get(group)
                if not g:
                    continue
                budgets = [PRIMARY_S] if group == "global" else [PRIMARY_S, 16]
                for s in budgets:
                    pv = _pred_dce(g, s)
                    mv = _dce_pt(loss_tab, method, s)
                    if pv is None or not math.isfinite(mv):
                        continue
                    rows.append((fam, group, s, float(pv), float(mv),
                                 int(g.get("n_cells", 0))))
        ex = extra.get(fam)
        if ex:
            ex_methods = [a for a in (ex.get("report", {}) or {}).get("arms", []) if a in groups]
            for method in ex_methods:
                g = groups[method]
                budgets = [PRIMARY_S] if method == "global" else [PRIMARY_S, 16]
                for s in budgets:
                    pv = _pred_dce(g, s)
                    mv = _dce_pt(ex, method, s)
                    if pv is None or not math.isfinite(mv):
                        continue
                    rows.append((fam, method, s, float(pv), float(mv), int(g.get("n_cells", 0))))
                    lo, hi = _dce_ci(ex, method, s, args.boot)
                    ci_rows.append((fam, method, s, float(mv), lo, hi))

    if not rows:
        raise SystemExit("no scatter points -- check the pred/measured globs share a family tag")

    preds_v = [r[3] for r in rows]
    meas_v = [r[4] for r in rows]
    spearman = _spearman(preds_v, meas_v)
    pearson = _pearson(preds_v, meas_v)
    qual = [(p, m) for p, m in zip(preds_v, meas_v) if abs(m) > args.sign_eps]
    sign_agree = sum(1 for p, m in qual if _sign(p) == _sign(m))
    n_qual = len(qual)
    gate = "GO" if (math.isfinite(spearman) and spearman >= args.spearman_min
                    and n_qual > 0 and sign_agree == n_qual) else "NO-GO"

    print(f"\n===== curvature predictor scatter check: predicted vs measured ΔCE ({len(rows)} points, "
          f"{len(preds)} families) =====")
    print(f"{'family':16} {'group':14} {'s':>3} {'pred':>9} {'measured':>9} {'n_cells':>7}")
    for (fam, group, s, pv, mv, nc) in rows:
        print(f"{fam:16} {group:14} {s:>3} {pv:>9.4f} {mv:>9.4f} {nc:>7}")
    for (fam, method, s, mv, lo, hi) in ci_rows:
        print(f"   CI  {fam:12} {method:14} s={s:<3} measured ΔCE={mv:+.4f}  95% [{lo:+.4f}, {hi:+.4f}]")
    print(f"\n  Spearman={spearman:.4f}  Pearson={pearson:.4f}  "
          f"sign-agree={sign_agree}/{n_qual} (|measured|>{args.sign_eps})")
    print(f"  scatter check: {gate}  (need Spearman>={args.spearman_min} AND sign-agree 100%)")

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "group", "s", "pred", "measured", "n_cells"])
            for (fam, group, s, pv, mv, nc) in rows:
                w.writerow([fam, group, s, _rnd(pv), _rnd(mv), nc])
        print(f"wrote {args.out_csv}")

    return {"rows": rows, "ci_rows": ci_rows, "spearman": spearman, "pearson": pearson,
            "sign_agree": sign_agree, "n_qual": n_qual, "gate": gate}


# --------------------------------------------------------------------------- (b) control check


def run_control(args):
    with open(args.deploy) as f:
        dep = json.load(f)
    fam = _short((dep.get("report", {}) or {}).get("model"))
    methods = (dep.get("report", {}) or {}).get("arms", list(dep.get("ppl", {})))
    s = PRIMARY_S

    dce_global = _dce_pt(dep, "global", s)
    rows = []                                            # (family, method, s, dce, lo, hi, ratio)
    ratios = {}
    order = [a for a in ["dense", "map_targeted", "grad_matched", "grad_thresh",
                         "random_matched", "global"] if a in methods]
    for a in methods:                                       # keep any extra methods too
        if a not in order:
            order.append(a)
    for method in order:
        if method == "dense":
            dce = _ce_pt(dep, "dense", 0) - _ce_pt(dep, "topmass", s)
            rows.append((fam, method, s, dce, float("nan"), float("nan"), float("nan")))
            continue
        if str(s) not in dep.get("ppl", {}).get(method, {}):
            continue
        dce = _dce_pt(dep, method, s)
        lo, hi = _dce_ci(dep, method, s, args.boot)
        if method == "global":
            ratio = 1.0                                  # the gain ceiling: ratio to itself
        elif method == "topmass" or not (math.isfinite(dce_global) and abs(dce_global) > 1e-12):
            ratio = float("nan")                         # topmass is the 0-baseline (no capture ratio)
        else:
            ratio = dce / dce_global                     # capture share of the global-balancing gain
        rows.append((fam, method, s, dce, lo, hi, ratio))
        if method in ("map_targeted", "grad_matched", "random_matched"):
            ratios[method] = ratio

    r_grad = ratios.get("grad_matched", float("nan"))
    r_rand = ratios.get("random_matched", float("nan"))
    r_map = ratios.get("map_targeted", float("nan"))
    map_ref = args.map_ref_ratio
    clause_grad = math.isfinite(r_grad) and r_grad >= args.control_min
    clause_rand = math.isfinite(r_rand) and math.isfinite(r_grad) and r_rand < r_grad - 0.2
    clause_map = (map_ref is not None and math.isfinite(r_map)
                  and abs(r_map - map_ref) <= 0.15)
    gate = "GO" if (clause_grad and clause_rand and clause_map) else "NO-GO"

    print(f"\n===== curvature predictor control check ({fam}): ΔCE(s={s}) + capture ratio vs global =====")
    print(f"{'method':16} {'dce':>9} {'ci95':>22} {'ratio/global':>12}")
    for (fm, method, ss, dce, lo, hi, ratio) in rows:
        ci = f"[{lo:+.4f},{hi:+.4f}]" if math.isfinite(lo) else "[   --  ,   --  ]"
        rt = f"{ratio:>12.3f}" if math.isfinite(ratio) else f"{'--':>12}"
        print(f"{method:16} {dce:>9.4f} {ci:>22} {rt}")
    print(f"\n  ratios: map={_rnd(r_map,3)} grad={_rnd(r_grad,3)} rand={_rnd(r_rand,3)}  "
          f"map_ref={map_ref}")
    print(f"  control check: {gate}  [grad>={args.control_min}:{clause_grad}  "
          f"rand<grad-0.2:{clause_rand}  |map-ref|<=0.15:{clause_map}]")

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "arm", "s", "dce", "dce_lo95", "dce_hi95", "ratio_vs_global"])
            for (fm, method, ss, dce, lo, hi, ratio) in rows:
                w.writerow([fm, method, ss, _rnd(dce), _rnd(lo), _rnd(hi), _rnd(ratio, 4)])
        print(f"wrote {args.out_csv}")

    return {"rows": rows, "ratios": {"map_targeted": r_map, "grad_matched": r_grad,
                                     "random_matched": r_rand}, "map_ref": map_ref,
            "clauses": {"grad": clause_grad, "rand": clause_rand, "map": clause_map}, "gate": gate}


# --------------------------------------------------------------------------- driver


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scatter", action="store_true", help="scatter check: predicted vs measured ΔCE")
    mode.add_argument("--control", action="store_true", help="control check: capture ratios from one deploy")
    # scatter inputs
    ap.add_argument("--pred-glob", default=os.path.join(paths.RUNS, "curvature_*/curvature_pred.json"))
    ap.add_argument("--measured-glob", default=os.path.join(paths.RUNS, "loss_*/loss.json"))
    ap.add_argument("--extra-measured", default=None, help="glob of curvature_deploy.json (extra points)")
    ap.add_argument("--spearman-min", type=float, default=0.8)
    ap.add_argument("--sign-eps", type=float, default=0.01, help="|measured| threshold to qualify")
    # control inputs
    ap.add_argument("--deploy", default=None, help="one curvature_deploy.json")
    ap.add_argument("--control-min", type=float, default=0.60, help="grad_matched capture-ratio floor")
    ap.add_argument("--map-ref-ratio", type=float, default=None,
                    help="map capture ratio from the held-out loss run that the control's map selector must reproduce within 0.15")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--out-csv", default=None)
    args = ap.parse_args(argv)

    if args.scatter:
        return run_scatter(args)
    if args.control:
        if not args.deploy:
            raise SystemExit("--control needs --deploy runs/curvature_<tag>/curvature_deploy.json")
        return run_control(args)


if __name__ == "__main__":
    main()
