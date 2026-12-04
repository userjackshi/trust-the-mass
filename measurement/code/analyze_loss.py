"""Held-out loss analysis (App. C, Table 7): do the cheap selectors beat top-mass on downstream perplexity at matched budget?

Reads the held-out loss runs (``loss.json``: per-(method, budget) perplexity + reconstruction,
per-document nll for CIs, per-cell es for the figures) and computes the **pre-registered verdict**
(LOSS-GO / LOSS-STOP) with **document-bootstrap** 95% CIs (the documents are the independent input unit,
as in the content-diversity run).

Pure stdlib (no torch), so it runs on any CPU. Accepts one run (--run) or a glob of runs
(--runs) and writes the canonical cross-family provenance loss.csv / loss_ci.csv / loss_verdict.csv (a
``family`` column, as in dropped_mass_by_budget.csv).

Verdict (mirrors measure_heads's TOPMASS-NEAR-OPTIMAL / NONMASS-WINS call), at the primary budget s* on the targeted run vs the
top-mass incumbent. dce = ce_targeted - ce_topmass (nats/token), doc-bootstrap 95% CI:
  * mechanism precondition -- des_flat = es_flat(targeted) - es_flat(topmass) <= -0.10*es_flat(topmass)
    (reconstruction actually improved on the flat cells; guaranteed by construction);
  * LOSS-GO   -- precondition AND dce_hi95 < -go_min_margin_ce AND ppl_targeted < ppl_mass_vnorm:
               the balancing selector (which reaches ES_pool on the median instance, §2 "Selection
               ceiling"), deployed on the map's flat cells, lowers held-out loss at matched budget ->
               the map (Figure 3) locates cells where selection lowers loss.
  * LOSS-STOP -- precondition AND not LOSS-GO (e.g. the dce CI includes 0 or is positive): even the
               balancing selector, which reaches ES_pool on the median instance, reduces
               reconstruction on the flat cells but not next-token loss.

Usage: python code/analyze_loss.py --runs 'runs/loss_*/loss.json' \
           --out-csv out/loss.csv --out-ci-csv out/loss_ci.csv --out-verdict-csv out/loss_verdict.csv
"""
from __future__ import annotations
import argparse, glob, json, math, random
from collections import defaultdict


def _pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _short(model: str) -> str:
    return model.split("/")[-1]


def analyze_one(blob: dict, boot: int):
    """Per-run tables, CIs, and verdict. Returns (csv_rows, ci_rows, verdict_row) with a leading
    family column, and prints the console table + verdict."""
    rep = blob["report"]
    fam = _short(rep["model"])
    ppl, recon = blob["ppl"], blob["recon"]
    sstar = str(rep["primary_budget"])
    margin = rep["go_min_margin_ce"]

    by_doc = defaultdict(dict)                                  # (method, s) -> {ex: (nll, ntok)}
    for d in blob["per_doc"]:
        by_doc[(d["arm"], str(d["s"]))][d["example"]] = (d["nll_sum"], d["n_tokens"])
    exes = sorted({d["example"] for d in blob["per_doc"]})

    def ce_of(method, s, exlist):
        tn = tt = 0.0
        tab = by_doc.get((method, s), {})
        for ex in exlist:
            if ex in tab:
                tn += tab[ex][0]; tt += tab[ex][1]
        return tn / tt if tt else float("nan")

    def boot_ci(fn):
        rng = random.Random(0)                       # fresh stream per call: every CI draws the same
        vals = []                                    # document resamples, so it is reproducible and
        #                                              paired across methods (the verdict CI on the
        #                                              targeted method then equals its ci_rows entry).
        for _ in range(boot):
            pk = [rng.choice(exes) for _ in exes]
            v = fn(pk)
            if v == v:
                vals.append(v)
        return _pct(vals, 0.025), _pct(vals, 0.975)

    cell_es = defaultdict(list)
    for c in blob["per_cell"]:
        cell_es[(c["arm"], str(c["s"]))].append(c["es_mean"])

    methods_s = sorted({(a, s) for a in ppl for s in ppl[a]}, key=lambda t: (t[0], int(t[1])))
    print(f"\n===== {fam} =====  seq_len={rep['seq_len']}, content={rep['content']}, "
          f"docs={rep['n_examples']}, flat cells {rep['n_flat_cells']}/{rep['n_total_cells']}")
    print(f"{'method':11} {'s':>3} {'ce':>8} {'ppl':>9} {'dCE_vs_mass':>12} {'es_flat':>8} "
          f"{'es_peak':>8}")
    csv_rows, ci_rows = [], []
    for (method, s) in methods_s:
        d = ppl[method][s]
        rc = recon.get(method, {}).get(s, {})
        ce_mass = ppl.get("topmass", {}).get(s, {}).get("ce", float("nan"))
        ppl_mass = ppl.get("topmass", {}).get(s, {}).get("ppl", float("nan"))
        dce = d["ce"] - ce_mass if math.isfinite(ce_mass) and method != "dense" else float("nan")
        dppl = d["ppl"] - ppl_mass if math.isfinite(ppl_mass) and method != "dense" else float("nan")
        esm = rc.get("es_mean", float("nan"))
        esf = rc.get("es_flat_mean", float("nan"))
        esp = rc.get("es_peaked_mean", float("nan"))
        es90 = _pct(cell_es.get((method, s), []), 0.90)
        print(f"{method:11} {s:>3} {d['ce']:>8.4f} {d['ppl']:>9.3f} {dce:>12.4f} {esf:>8.4f} {esp:>8.4f}")
        csv_rows.append([fam, method, s, d["n_tokens"], round(d["ppl"], 4), round(d["ce"], 5),
                         round(dppl, 4) if math.isfinite(dppl) else "",
                         round(dce, 5) if math.isfinite(dce) else "",
                         round(esm, 5) if math.isfinite(esm) else "",
                         round(es90, 5) if math.isfinite(es90) else "",
                         round(esf, 5) if math.isfinite(esf) else "",
                         round(esp, 5) if math.isfinite(esp) else ""])
        if method != "dense":
            plo, phi = boot_ci(lambda pk, a=method, ss=s: math.exp(ce_of(a, ss, pk)))
            dlo, dhi = boot_ci(lambda pk, a=method, ss=s: ce_of(a, ss, pk) - ce_of("topmass", ss, pk))
            ci_rows.append([fam, s, method, round(d["ppl"], 4), round(plo, 4), round(phi, 4),
                            round(dce, 5) if math.isfinite(dce) else "",
                            round(dlo, 5), round(dhi, 5), len(exes)])

    # ---- pre-registered LOSS-GO / LOSS-STOP verdict at s* ----
    dce_star = ce_of("targeted", sstar, exes) - ce_of("topmass", sstar, exes)
    dlo, dhi = boot_ci(lambda pk: ce_of("targeted", sstar, pk) - ce_of("topmass", sstar, pk))
    esf_t = recon.get("targeted", {}).get(sstar, {}).get("es_flat_mean", float("nan"))
    esf_m = recon.get("topmass", {}).get(sstar, {}).get("es_flat_mean", float("nan"))
    des_flat = esf_t - esf_m
    ppl_t = ppl.get("targeted", {}).get(sstar, {}).get("ppl", float("nan"))
    ppl_mvn = ppl.get("mass_vnorm", {}).get(sstar, {}).get("ppl", float("nan"))
    ppl_tm = ppl.get("topmass", {}).get(sstar, {}).get("ppl", float("nan"))
    ppl_dense = next(iter(ppl.get("dense", {}).values()), {}).get("ppl", float("nan"))
    precond = math.isfinite(des_flat) and math.isfinite(esf_m) and des_flat <= -0.10 * esf_m
    if not precond:
        call = "LOSS-INVALID"
        reason = (f"reconstruction did not improve on flat cells at s={sstar} (des_flat={des_flat:.4f}); "
                  f"the run is broken, not a STOP.")
    elif math.isfinite(dhi) and dhi < -margin and math.isfinite(ppl_t) and ppl_t < ppl_mvn:
        call = "LOSS-GO"
        reason = (f"targeted balancing lowers held-out CE at s={sstar} by {-dce_star:.4f} nats "
                  f"[{-dhi:.4f},{-dlo:.4f}] and beats mass+||v|| on ppl ({ppl_t:.3f} < {ppl_mvn:.3f}); "
                  f"so the flat cells the map flags are a usable target for selection.")
    else:
        call = "LOSS-STOP"
        reason = (f"targeted balancing reduces flat-cell reconstruction (des_flat={des_flat:.4f}) but "
                  f"dce={dce_star:.4f} nats [{dlo:.4f},{dhi:.4f}] does not clear -{margin} at s={sstar}: "
                  f"even balancing on the flat cells does not lower next-token loss at matched budget.")
    print(f"  dce(targeted-topmass, s={sstar}) = {dce_star:.4f} nats  95% CI [{dlo:.4f}, {dhi:.4f}]"
          f"   des_flat={des_flat:.4f}")
    print(f"  VERDICT: {call} -- {reason}")
    verdict_row = [fam, call, int(sstar), round(dce_star, 5), round(dlo, 5), round(dhi, 5),
                   round(des_flat, 5), round(ppl_dense, 4), round(ppl_tm, 4), round(ppl_mvn, 4),
                   round(ppl_t, 4), rep["n_flat_cells"], rep["n_total_cells"], len(exes)]
    return csv_rows, ci_rows, verdict_row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="a single loss.json")
    ap.add_argument("--runs", default=None, help="glob of loss.json (cross-family)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--out-ci-csv", default=None)
    ap.add_argument("--out-verdict-csv", default=None)
    args = ap.parse_args(argv)

    paths = sorted(glob.glob(args.runs)) if args.runs else ([args.run] if args.run else [])
    if not paths:
        raise SystemExit("provide --run <json> or --runs '<glob>'")

    all_csv, all_ci, all_verdict = [], [], []
    for p in paths:
        csv_rows, ci_rows, verdict_row = analyze_one(json.load(open(p)), args.boot)
        all_csv += csv_rows; all_ci += ci_rows; all_verdict.append(verdict_row)

    if len(all_verdict) > 1:
        print("\n===== cross-family verdict summary =====")
        print(f"{'family':22} {'call':9} {'dce(s*)':>9} {'ci95':>20} {'flat/total':>11}")
        for v in all_verdict:
            print(f"{v[0]:22} {v[1]:9} {v[3]:>9.4f} {f'[{v[4]:+.4f},{v[5]:+.4f}]':>20} "
                  f"{f'{v[11]}/{v[12]}':>11}")

    import csv
    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "arm", "s", "n_tokens", "ppl", "ce", "delta_ppl_vs_mass",
                        "delta_ce_vs_mass", "es_mean", "es_p90", "es_flat_mean", "es_peaked_mean"])
            w.writerows(all_csv)
        print(f"wrote {args.out_csv}")
    if args.out_ci_csv:
        with open(args.out_ci_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "s", "arm", "ppl", "ppl_lo95", "ppl_hi95", "delta_ce_vs_mass",
                        "dce_lo95", "dce_hi95", "n_docs"])
            w.writerows(all_ci)
        print(f"wrote {args.out_ci_csv}")
    if args.out_verdict_csv:
        with open(args.out_verdict_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "call", "primary_s", "dce_targeted_vs_mass", "dce_lo95", "dce_hi95",
                        "des_flat", "ppl_dense", "ppl_topmass", "ppl_mass_vnorm", "ppl_targeted",
                        "n_flat_cells", "n_total_cells", "n_docs"])
            w.writerows(all_verdict)
        print(f"wrote {args.out_verdict_csv}")


if __name__ == "__main__":
    raise SystemExit(main())
