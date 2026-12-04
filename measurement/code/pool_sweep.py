"""The candidate-set sweep's pool-stress reducer (App. B.2): s=32 kappahat>1.11 rate and kappa quantiles vs the exact-oracle cap.

The exact-ES oracle is one-sided over an adaptively sized candidate pool; at s=32 the default cap
(2e5) admits only 4 challengers. The three ``runs/pool_cap<cap>`` captures (RUNS.md, the candidate-set sweep) re-run the
same heads at caps 2e5 / 1e6 / 5e6 (4 / 5 / 6 challengers). This script reads them and writes one
row per cap: exact_cap, challengers_s32 (the oracle's n_chall at s=32), n, nonmass_win,
median_kappa, p99_kappa -> ``out/pool_sweep.csv``. The challenger count is read from the records
(nonmass_win is the fraction of instances with ES <= 0.9 * es_mass, i.e. kappahat > 1.11).

    python code/pool_sweep.py [--runs 'runs/pool_cap*'] [--out out/pool_sweep.csv]
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

import jsonio
import paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=os.path.join(paths.RUNS, "pool_cap*"))
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "pool_sweep.csv"))
    args = ap.parse_args(argv)

    rows = []
    for d in sorted(glob.glob(args.runs)):
        j = os.path.join(d, "heads.json")
        if not (os.path.exists(j) or os.path.exists(j + ".gz")):
            continue
        blob = jsonio.load_json(j)
        rep = blob["report"]
        b = rep["by_budget"].get("32")
        if not b:
            continue
        chall = sorted({int(r["n_chall"]) for r in blob["records"] if r.get("s") == 32})
        if len(chall) != 1:
            raise SystemExit(f"{j}: expected one challenger count at s=32, got {chall}")
        rows.append((int(rep["oracle"]["exact_cap"]), chall[0], b["n"], b["nonmass_win_frac"],
                     b["kappa"]["median"], b["kappa"]["p99"]))
    if not rows:
        raise SystemExit(f"no pool_sweep runs matched {args.runs!r}")
    rows.sort()

    print(f"{'exact_cap':>10} {'chall':>6} {'n':>6} {'nonmass_win':>12} {'med_kappa':>10} {'p99_kappa':>10}")
    for cap, c, n, w, mk, pk in rows:
        print(f"{cap:>10} {c:>6} {n:>6} {w*100:>11.2f}% {mk:>10.4f} {pk:>10.4f}")
    if len(rows) >= 2:
        ws = [r[3] for r in rows]
        print(f"\nwin-rate rises {ws[0]*100:.1f}% -> {ws[-1]*100:.1f}% as the pool grows "
              f"(one-sided: reported rates are conservative lower bounds).")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["exact_cap", "challengers_s32", "n", "nonmass_win", "median_kappa", "p99_kappa"])
        for cap, c, n, nw, mk, pk in rows:
            w.writerow([cap, c, n, round(nw, 4), round(mk, 4), round(pk, 4)])
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
