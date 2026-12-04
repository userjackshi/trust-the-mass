"""Analysis of the selector-loss runs: the deployed selectors in loss -- do the field methods' selection rules cost
downstream loss where the map (Figure 3) says they must, and does the balancing selector recover
it on the flat cells?

Merges the held-out loss runs (``runs/loss_*/loss.json`` -- dense / topmass /
mass_vnorm / targeted / balancing, NOT rerun in the selector-loss runs) with the selector-loss runs (``runs/selector_loss_*/loss.json``
-- snapkv / h2o / quest / streaming, the TOVA/H2O cache-faithful methods, and the hybrid_<base> methods),
matched by model family. Every field method's continuation cross-entropy is scored against the SAME
top-mass incumbent that the held-out loss runs measured, so the ΔCE numbers are directly comparable across the two runs
-- which is sound iff the two runs' operators agree, hence the protocol-identity gate below.

Pure stdlib (no torch/numpy), so it runs on CPU, like analyze_loss.py. The paired document
bootstrap (documents are the independent unit) mirrors ``analyze_loss.boot_ci`` exactly: a fresh
``random.Random(0)`` stream per CI, 2000 resamples of the document list, 2.5/97.5 percentiles.

FIRST, per family, the protocol-identity gate: |CE_topmass@8(analyze_selector_loss) - CE_topmass@8(loss)| must be < 1e-3
nats. The selector-loss forward re-derives top-mass through the same patched operator as the held-out loss runs; if the two disagree
the merge is meaningless, so we abort loudly (printing both values) rather than emit misleading ΔCE.

Protocol-identity gate: < 1e-3 (else run invalid); the flat-cell hybrid claim holds iff for >= 2 of the 3
1B-scale families where the flat-cell switch lowers loss (Qwen2.5-1.5B, Llama-3.2-1B, OLMo-2-1B), each
hybrid_<base>@8 has dce_vs_<base> CI < 0 and recovery_frac >= 0.5.

recovery_frac (hybrid rows, s=8) = (ce_base - ce_hybrid) / (ce_base - ce_balancing): the fraction of
the base-method -> balancing-selector CE gap that the hybrid (base everywhere, balancing on the map's
flat cells) recovers. ce_balancing (and ce_dense) are pulled from the merged held-out loss blob.

Usage: python code/analyze_selector_loss.py --loss-runs 'runs/loss_*/loss.json' \
           --selector-loss-runs 'runs/selector_loss_*/loss.json' --out-csv out/selector_loss.csv --out-ci-csv out/selector_loss_ci.csv
"""
from __future__ import annotations
import argparse, csv, glob, json, math, random
from collections import defaultdict
import os
import paths

PROTOCOL_TOL = 1e-3                 # protocol-identity gate: |CE_topmass@8(analyze_selector_loss) - CE_topmass@8(loss)| must be below this
RECOVERY_MIN = 0.5                  # hybrid check: hybrid must recover >= this fraction of the base->bal gap
HYBRID_BASE = {"hybrid_snapkv": "snapkv", "hybrid_h2o": "h2o", "hybrid_quest": "quest"}


def _pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def _short(model: str) -> str:
    return model.split("/")[-1]


def _reading(method: str) -> str:
    if method.startswith("hybrid_"):
        return "hybrid"
    if method.endswith("_cf"):
        return "cf"
    return "pq"                     # per-query: topmass / snapkv / h2o / quest / streaming


def _by_doc(blob):
    """(method, str(s)) -> {example: (nll_sum, n_tokens)} from a loss.json blob's per_doc."""
    d = defaultdict(dict)
    for r in blob["per_doc"]:
        d[(r["arm"], str(r["s"]))][r["example"]] = (r["nll_sum"], r["n_tokens"])
    return d


def _ce_of(by_doc, method, s, exlist):
    """Pooled CE (nats/token) over the resampled documents -- token-weighted, skipping missing docs."""
    tn = tt = 0.0
    tab = by_doc.get((method, str(s)), {})
    for ex in exlist:
        if ex in tab:
            tn += tab[ex][0]
            tt += tab[ex][1]
    return tn / tt if tt else float("nan")


def _merge_by_doc(c4blob, sel_loss_blob):
    """The held-out loss run's per_doc (dense / topmass@{8,16,32} / mass_vnorm / targeted / balancing) overlaid by the selector-loss run's
    per_doc (its own topmass@8 + the deployed-selector methods). The selector-loss run wins where both have a key (its own operator);
    the held-out loss run supplies dense, topmass@{16,32} and balancing@8 for the ΔCE-vs-dense and recovery references."""
    merged = defaultdict(dict)
    for k, v in _by_doc(c4blob).items():
        merged[k] = dict(v)
    for k, v in _by_doc(sel_loss_blob).items():
        merged[k] = dict(v)                                     # the selector-loss run overwrites (e.g. topmass@8)
    return merged


def analyze_family(c4blob, sel_loss_blob, boot):
    """One family's selector-loss rows + CI rows + verdict, with the protocol-identity gate. Returns
    (csv_rows, ci_rows, verdict) and prints the console table."""
    fam = _short(sel_loss_blob["report"]["model"])

    # ---- protocol-identity gate (abort loudly on failure) ----
    ce_tm8_sel = sel_loss_blob["ppl"].get("topmass", {}).get("8", {}).get("ce", float("nan"))
    ce_tm8_loss = c4blob["ppl"].get("topmass", {}).get("8", {}).get("ce", float("nan"))
    proto = ce_tm8_sel - ce_tm8_loss
    if not (math.isfinite(proto) and abs(proto) < PROTOCOL_TOL):
        raise SystemExit(
            f"PROTOCOL-IDENTITY GATE FAILED for {fam}: CE_topmass@8(analyze_selector_loss)={ce_tm8_sel:.6f} vs "
            f"CE_topmass@8(loss)={ce_tm8_loss:.6f} (|Δ|={abs(proto):.6f} >= {PROTOCOL_TOL}); the selector-loss and "
            f"held-out loss top-mass operators disagree, so the merged ΔCE is invalid. Run is broken, not a STOP.")

    merged = _merge_by_doc(c4blob, sel_loss_blob)
    sel_loss_doc = _by_doc(sel_loss_blob)
    ppl, recon = sel_loss_blob["ppl"], sel_loss_blob["recon"]

    def exes_of(method, s):
        return sorted(sel_loss_doc.get((method, str(s)), {}).keys())

    def boot_ci(fn, exes):
        rng = random.Random(0)                                 # fresh stream per CI: reproducible &
        vals = []                                              # paired across methods (mirrors analyze_loss)
        for _ in range(boot):
            pk = [rng.choice(exes) for _ in exes]
            v = fn(pk)
            if v == v:
                vals.append(v)
        return _pct(vals, 0.025), _pct(vals, 0.975)

    ce_dense = _ce_of(merged, "dense", 0, sorted({e for (a, _), t in merged.items() if a == "dense"
                                                  for e in t}))
    all_ex = sorted({e for t in merged.values() for e in t})
    ce_bal8 = _ce_of(merged, "balancing", 8, all_ex)           # recovery reference (from the held-out loss run)

    def ce_point(method, s):
        return _ce_of(merged, method, s, all_ex)

    print(f"\n===== {fam} =====  seq_len={sel_loss_blob['report']['seq_len']}, "
          f"docs={sel_loss_blob['report']['n_examples']}, protocol Δ={proto:+.6f} nats "
          f"(gate {'PASS' if abs(proto) < PROTOCOL_TOL else 'FAIL'})")
    print(f"{'method':15} {'read':6} {'s':>3} {'ce':>8} {'dCE_vs_tm':>10} {'ci95':>20} "
          f"{'dCE_dense':>10} {'recov':>7}")

    csv_rows, ci_rows = [], []
    gate_hits = {}                                             # base -> gate pass (dce_vs_base<0 & recov)
    methods_s = sorted({(a, s) for a in ppl for s in ppl[a]}, key=lambda t: (_reading(t[0]), t[0],
                                                                          int(t[1])))
    for (method, s) in methods_s:
        si = int(s)
        reading = _reading(method)
        ce = ppl[method][s]["ce"]
        rc = recon.get(method, {}).get(s, {})
        esm = rc.get("es_mean", float("nan"))
        esf = rc.get("es_flat_mean", float("nan"))
        esp = rc.get("es_peaked_mean", float("nan"))
        exes = exes_of(method, si)
        dce_tm = ce - ce_point("topmass", si)                  # topmass@8 (analyze_selector_loss) / topmass@{16,32} (the held-out loss runs)
        dlo, dhi = boot_ci(lambda pk, a=method, ss=si: _ce_of(merged, a, ss, pk)
                           - _ce_of(merged, "topmass", ss, pk), exes)
        dce_dense = ce - ce_dense
        recov = ""
        if method in HYBRID_BASE and si == 8:
            base = HYBRID_BASE[method]
            ce_base = ce_point(base, 8)
            denom = ce_base - ce_bal8
            recov_val = (ce_base - ce) / denom if abs(denom) > 1e-12 else float("nan")
            recov = round(recov_val, 5) if math.isfinite(recov_val) else ""
            # hybrid gate: dce_vs_base CI < 0 and recovery_frac >= 0.5
            blo, bhi = boot_ci(lambda pk, a=method, b=base: _ce_of(merged, a, 8, pk)
                               - _ce_of(merged, b, 8, pk), exes)
            gate_hits[base] = (math.isfinite(bhi) and bhi < 0
                               and math.isfinite(recov_val) and recov_val >= RECOVERY_MIN)
            ci_rows.append([fam, si, method, reading, round(dce_tm, 5), round(dlo, 5), round(dhi, 5),
                            round(recov_val, 5) if math.isfinite(recov_val) else "",
                            round(bhi, 5), len(exes)])
        else:
            ci_rows.append([fam, si, method, reading, round(dce_tm, 5), round(dlo, 5), round(dhi, 5),
                            "", "", len(exes)])
        print(f"{method:15} {reading:6} {si:>3} {ce:>8.4f} {dce_tm:>10.4f} "
              f"{f'[{dlo:+.4f},{dhi:+.4f}]':>20} {dce_dense:>10.4f} {str(recov):>7}")
        csv_rows.append([fam, method, reading, si, round(ce, 5),
                         round(dce_tm, 5) if math.isfinite(dce_tm) else "",
                         round(dlo, 5), round(dhi, 5),
                         round(dce_dense, 5) if math.isfinite(dce_dense) else "",
                         round(esm, 5) if math.isfinite(esm) else "",
                         round(esf, 5) if math.isfinite(esf) else "",
                         round(esp, 5) if math.isfinite(esp) else "",
                         len(exes), round(proto, 6), recov])

    n_gate = sum(1 for v in gate_hits.values() if v)
    fam_pass = n_gate >= len(HYBRID_BASE)                       # all three hybrids clear (per family)
    print(f"  hybrids clearing the hybrid gate (dce_vs_base CI<0 & recovery>={RECOVERY_MIN}): "
          f"{n_gate}/{len(HYBRID_BASE)}  {sorted(b for b, v in gate_hits.items() if v)}")
    verdict = {"family": fam, "protocol_dce": proto, "gate_hits": gate_hits, "family_pass": fam_pass}
    return csv_rows, ci_rows, verdict


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss-runs", default=os.path.join(paths.RUNS, "loss_*/loss.json"),
                    help="glob of the held-out loss runs' loss.json (the merged incumbent/dense/bal methods)")
    ap.add_argument("--selector-loss-runs", default=os.path.join(paths.RUNS, "selector_loss_*/loss.json"),
                    help="glob of the selector-loss runs' loss.json (the deployed-selector methods)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--out-ci-csv", default=None)
    args = ap.parse_args(argv)

    loss_tab = {_short(json.load(open(p))["report"]["model"]): json.load(open(p))
          for p in sorted(glob.glob(args.loss_runs))}
    sel_loss_paths = sorted(glob.glob(args.selector_loss_runs))
    if not sel_loss_paths:
        raise SystemExit(f"no selector-loss runs matched {args.selector_loss_runs!r}")

    all_csv, all_ci, verdicts = [], [], []
    for p in sel_loss_paths:
        sel_loss_blob = json.load(open(p))
        fam = _short(sel_loss_blob["report"]["model"])
        if fam not in loss_tab:
            raise SystemExit(f"no held-out loss run for family {fam!r} (need runs/loss_* to merge); "
                             f"have {sorted(loss_tab)}")
        rows, ci, v = analyze_family(loss_tab[fam], sel_loss_blob, args.boot)
        all_csv += rows
        all_ci += ci
        verdicts.append(v)

    n_fam_pass = sum(1 for v in verdicts if v["family_pass"])
    hybrid_holds = n_fam_pass >= 2                              # hybrid check: >= 2 of Qwen2.5-1.5B, Llama-3.2-1B, OLMo-2-1B
    print("\n===== flat-cell hybrid claim =====")
    print(f"families with all three hybrids clearing the gate: {n_fam_pass}/{len(verdicts)}  "
          f"-> the hybrid claim {'HOLDS' if hybrid_holds else 'does NOT hold'} (needs >= 2)")

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "arm", "reading", "s", "ce", "dce_vs_topmass", "dce_lo95",
                        "dce_hi95", "dce_vs_dense", "es_mean", "es_flat_mean", "es_peaked_mean",
                        "n_docs", "protocol_check_dce", "recovery_frac"])
            w.writerows(all_csv)
        print(f"wrote {args.out_csv}")
    if args.out_ci_csv:
        with open(args.out_ci_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "s", "arm", "reading", "dce_vs_topmass", "dce_lo95", "dce_hi95",
                        "recovery_frac", "dce_vs_base_hi95", "n_docs"])
            w.writerows(all_ci)
        print(f"wrote {args.out_ci_csv}")


if __name__ == "__main__":
    raise SystemExit(main())
