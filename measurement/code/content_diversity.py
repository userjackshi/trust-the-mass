"""Content-diversity analysis (Table 6, App. B.5): does the dropped-mass prediction replicate across content types, with input-level CIs?

Reads a diverse-content run (content=diverse: example i has type ("prose","code","multi")[i%3],
per capture.load_diverse_chunks). A win is an instance with es(A*) > 0 and ES <= win_tol * es(A*)
(kappa_hat >= 1/0.9 at the default). Reports, per budget and pooled:
  - per-content-type win rate, median kappa, median dropped mass, AUC(dropped_mass ->
    win): does the dropped-mass prediction hold for prose / code / multilingual alike, and is
    the headroom ordering (code > prose > multi) matched by the dropped-mass (flatness) ordering
    -- the mechanism claim of §2 ("Dropped mass")?
  - INPUT-LEVEL 95% CI: bootstrap over the documents (examples) -- the independent input unit --
    for the pooled win rate and the dropped-mass AUC (complements the 3-document run's head-cluster CI).

Usage: python code/content_diversity.py --run runs/heads_diverse/heads.json \
           [--out-csv out/content_diversity.csv] [--out-ci-csv out/content_diversity_ci.csv]
"""
from __future__ import annotations
import argparse, json, math, random, statistics as st
from collections import defaultdict
import os
import paths

TYPES = ("prose", "code", "multi")


def _rank(xs):
    o = sorted(range(len(xs)), key=lambda i: xs[i]); r = [0.0] * len(xs); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and xs[o[j + 1]] == xs[o[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[o[k]] = avg
        i = j + 1
    return r


def auc(scores, labels):
    pairs = [(s, l) for s, l in zip(scores, labels) if isinstance(s, (int, float)) and math.isfinite(s)]
    pos = [s for s, l in pairs if l == 1]; neg = [s for s, l in pairs if l == 0]
    if not pos or not neg:
        return float("nan")
    r = _rank([s for s, _ in pairs]); sp = sum(rr for rr, (_, l) in zip(r, pairs) if l == 1)
    return (sp - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def winrate(recs):
    return sum(r["_win"] for r in recs) / len(recs) if recs else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(paths.RUNS, "heads_diverse/heads.json"))
    ap.add_argument("--win-tol", type=float, default=0.90)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--out-ci-csv", default=None,
                    help="write the pooled per-budget win rate / AUC with document-bootstrap CIs")
    args = ap.parse_args(argv)

    blob = json.load(open(args.run)); recs = blob["records"]; rep = blob["report"]
    for r in recs:
        r["_win"] = 1 if (r["es_mass"] > 0 and r["ES"] <= args.win_tol * r["es_mass"]) else 0
        r["_ct"] = TYPES[r["example"] % 3]
    budgets = sorted({r["s"] for r in recs})
    exes = sorted({r["example"] for r in recs})
    print(f"content-diversity run: {rep['model']}, content={rep.get('content')}, "
          f"examples={rep['examples']}, n={len(recs)}\n")

    # ---- per content type x budget ----
    def med_mbar(rs):
        xs = [r["dropped_mass"] for r in rs
              if isinstance(r.get("dropped_mass"), (int, float)) and math.isfinite(r["dropped_mass"])]
        return st.median(xs) if xs else float("nan")

    print(f"{'content':7} {'s':>4} {'n':>6} {'nonmass_win':>12} {'med_kappa':>10} "
          f"{'med_mbar':>9} {'AUC(mbar)':>10}")
    for ct in TYPES:
        for s in budgets:
            rs = [r for r in recs if r["_ct"] == ct and r["s"] == s]
            if not rs:
                continue
            mk = st.median([r["kappa"] for r in rs if math.isfinite(r["kappa"])])
            a = auc([r.get("dropped_mass", float("nan")) for r in rs], [r["_win"] for r in rs])
            print(f"{ct:7} {s:>4} {len(rs):>6} {winrate(rs)*100:>11.1f}% {mk:>10.3f} "
                  f"{med_mbar(rs):>9.4f} {a:>10.3f}")

    # the mechanism check behind "code carries the most headroom because its attention is the
    # flattest": is the per-content headroom ordering matched by the dropped-mass ordering?
    print("\nmechanism check (pooled over budgets): content ranked by win rate vs by median mbar")
    pooled = {ct: [r for r in recs if r["_ct"] == ct] for ct in TYPES}
    by_win = sorted(TYPES, key=lambda ct: -winrate(pooled[ct]))
    by_mbar = sorted(TYPES, key=lambda ct: -med_mbar(pooled[ct]))
    for ct in TYPES:
        print(f"  {ct:7} win={winrate(pooled[ct])*100:5.1f}%  med_mbar={med_mbar(pooled[ct]):.4f}")
    print(f"  ordering by win: {by_win}; by med dropped mass: {by_mbar}"
          f"  -> {'MATCH (mechanism supported)' if by_win == by_mbar else 'MISMATCH'}")

    # ---- input-level (document) bootstrap CI on pooled stats ----
    print("\ninput-level 95% CI (bootstrap over the documents; the independent input unit):")
    by_ex = defaultdict(list)
    for r in recs:
        by_ex[r["example"]].append(r)
    rng = random.Random(0)

    def boot(stat_fn):
        vals = []
        for _ in range(args.boot):
            pick = [by_ex[rng.choice(exes)] for _ in exes]
            pool = [r for grp in pick for r in grp]
            v = stat_fn(pool)
            if v == v:
                vals.append(v)
        vals.sort()
        return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]) if vals else (float("nan"),) * 2

    ci_rows = []
    for s in budgets:
        rs = [r for r in recs if r["s"] == s]
        w = winrate(rs); a = auc([r.get("dropped_mass") for r in rs], [r["_win"] for r in rs])
        wlo, whi = boot(lambda p, s=s: winrate([r for r in p if r["s"] == s]))
        alo, ahi = boot(lambda p, s=s: auc([r.get("dropped_mass") for r in p if r["s"] == s],
                                           [r["_win"] for r in p if r["s"] == s]))
        print(f"  s={s:>3}: nonmass_win={w*100:5.1f}% [{wlo*100:4.1f},{whi*100:4.1f}]   "
              f"AUC(mbar)={a:.3f} [{alo:.3f},{ahi:.3f}]")
        ci_rows.append([s, len(rs), round(w, 4), round(wlo, 4), round(whi, 4),
                        round(a, 4), round(alo, 4), round(ahi, 4)])

    if args.out_csv:
        import csv
        with open(args.out_csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["content", "s", "n", "nonmass_win", "med_kappa", "med_dropped_mass",
                         "auc_droppedmass"])
            for ct in TYPES:
                for s in budgets:
                    rs = [r for r in recs if r["_ct"] == ct and r["s"] == s]
                    if not rs:
                        continue
                    wr.writerow([ct, s, len(rs), round(winrate(rs), 4),
                                 round(st.median([r["kappa"] for r in rs if math.isfinite(r["kappa"])]), 4),
                                 round(med_mbar(rs), 4),
                                 round(auc([r.get("dropped_mass") for r in rs], [r["_win"] for r in rs]), 4)])
        print(f"\nwrote {args.out_csv}")

    if args.out_ci_csv:
        import csv
        with open(args.out_ci_csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["s", "n", "nonmass_win", "win_lo95", "win_hi95",
                         "auc_droppedmass", "auc_lo95", "auc_hi95"])
            wr.writerows(ci_rows)
        print(f"wrote {args.out_ci_csv}")


if __name__ == "__main__":
    raise SystemExit(main())
