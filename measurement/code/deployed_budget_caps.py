"""The deployed-budget cap panel: what is still on the table at DEPLOYED budgets s in {64,128,256},
and what the two structural caps allow there -> ``out/deployed_budget_caps.csv``.

No captures, no model loads, stdlib only: it re-reduces finished per-instance records.

THE OBJECT. For a head-row instance at budget s the deployed incumbent is the top-mass subset A*_s;
since the dense residual is 0, ``es_mass(s) = ||mu - m_{A*_s}||`` IS the whole remaining gap to dense
at that budget. Because ES(s) >= 0 for every size-s subset, es_mass(s) also CAPS the absolute
improvement ANY size-s selector can deliver over the incumbent: no rule can remove more than
es_mass(s). Two budget-local structural caps on that same residual:

  * diameter cap   2 * D * dropped_mass(s)                      (D = max_j ||v_j - mu||)
  * variance cap   sqrt(dm/(1-dm)) * sigma                      (sigma^2 = sum_j p_j ||v_j - mu||^2)

READING. The low-budget audit (s=8) is the regime in which §2 reports its main ratios; this
panel puts the SAME instances at deployment-scale budgets, so every high-budget quantity is also
reported as a per-row ratio against its own s=8 value (es_mass(s)/es_mass(8), dm(s)/dm(8)) on the
identical (example,layer,head,row) grid.

INPUTS (read-only).
  runs/selectors_high_<model>/selectors_high.json        high budgets s in {64,128,256}, 3-document slice.
  runs/selectors_<model>/selectors.json       low budgets s in {4,8,16,32}, SAME 3-document slice.
  runs/heads20_<model>/heads.json.gz   the 20-document measurement run; per-row D, sigma (budget-independent,
                                        so they are read off the s=8 rows of examples 0-2).

QUANTILE CONVENTION. Nearest-rank order statistics, no interpolation: for p in {0.10, 0.50, 0.90} and
an ascending sort x_(1..n), q_p = x_(ceil(p*n)) (index max(0, ceil(p*n)-1), clamped to n-1). The
"median" reported here is therefore the nearest-rank 0.50 quantile (lower middle value when n is
even), NOT the two-point average of statistics.median.

SANITY (reported, never silently fixed). Rows with es_mass(s) > cap * (1+1e-9) + 1e-12 are counted for
both caps. The diameter cap is a theorem, so the expectation is 0 violations; observed violations are
confined to the rows where the STORED dropped_mass has underflowed. The attention row p is captured
from a bfloat16 model and ``metrics.dropped_mass`` returns clamp_min(1 - sum_{j in A} p_j, 0), so
when the bf16-quantised row sums to >= 1 over the kept set the stored dm collapses to exactly 0 (or to
O(1e-5)) while the true tail mass is still O(1e-3) and es_mass stays positive. The panel therefore
splits the violation count into zero-cap (dm == 0) and positive-cap rows and reports the largest
dropped_mass seen among violators, so the artifact is visible as such.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import os
from typing import Dict, List, Sequence, Tuple

import paths
import provenance

RUNS = paths.RUNS
RESULTS = paths.RESULTS
OUT_CSV = os.path.join(RESULTS, "deployed_budget_caps.csv")

HI_BUDGETS: Tuple[int, ...] = (64, 128, 256)
REF_BUDGET = 8                       # the low-budget anchor every high budget is ratioed against
KEY_FIELDS = ("example", "layer", "head", "row")
REF_EXAMPLES = (0, 1, 2)             # the 3-document slice shared by audit_selectors / audit_selectors_high
VIOL_REL, VIOL_ABS = 1e-9, 1e-12     # slack in the cap sanity checks

FAMILIES: Tuple[Tuple[str, str, str, str], ...] = (
    ("Qwen2.5-1.5B",
     "selectors_high_Qwen_Qwen2.5-1.5B/selectors_high.json",
     "selectors_Qwen_Qwen2.5-1.5B/selectors.json",
     "heads20_Qwen_Qwen2.5-1.5B/heads.json.gz"),
    ("OLMo-2-1B",
     "selectors_high_allenai_OLMo-2-0425-1B/selectors_high.json",
     "selectors_allenai_OLMo-2-0425-1B/selectors.json",
     "heads20_allenai_OLMo-2-0425-1B/heads.json.gz"),
)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def quantile(xs_sorted: Sequence[float], p: float) -> float:
    """Nearest-rank quantile of an ASCENDING-sorted sequence (see module docstring)."""
    n = len(xs_sorted)
    if n == 0:
        return float("nan")
    i = int(math.ceil(p * n)) - 1
    return xs_sorted[min(max(i, 0), n - 1)]


def mq(xs: Sequence[float]) -> Tuple[float, float, float]:
    """(median, q10, q90) by nearest rank."""
    s = sorted(xs)
    return quantile(s, 0.50), quantile(s, 0.10), quantile(s, 0.90)


def key_of(rec: dict) -> Tuple[int, int, int, int]:
    return tuple(int(rec[f]) for f in KEY_FIELDS)  # type: ignore[return-value]


def load_json(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:                                    # type: ignore[operator]
        return json.load(fh)


def frac(num: int, den: int) -> float:
    return float(num) / den if den else float("nan")


# ---------------------------------------------------------------------------
# per-family reduction
# ---------------------------------------------------------------------------


def reduce_family(label: str, hi_path: str, lo_path: str, heads_path: str,
                  out_rows: List[tuple]) -> dict:
    """Emit every (family, s, stat, value, n) row for one family; return a printable summary."""

    def add(s, stat: str, value, n: int) -> None:
        out_rows.append((label, s, stat, value, n))

    hi_all = load_json(hi_path)["records"]
    lo_all = load_json(lo_path)["records"]
    br = load_json(heads_path)
    br_ref = [r for r in br["records"]
              if int(r["s"]) == REF_BUDGET and int(r["example"]) in REF_EXAMPLES]
    del br                                                            # ~160k records, free it

    hi_by_s: Dict[int, List[dict]] = {}
    for r in hi_all:
        hi_by_s.setdefault(int(r["s"]), []).append(r)
    ref: Dict[tuple, dict] = {key_of(r): r for r in lo_all if int(r["s"]) == REF_BUDGET}
    geo: Dict[tuple, Tuple[float, float]] = {key_of(r): (float(r["D"]), float(r["sigma"]))
                                             for r in br_ref}
    if len(ref) != sum(1 for r in lo_all if int(r["s"]) == REF_BUDGET):
        raise RuntimeError("duplicate (example,layer,head,row) keys in the s=8 audit records")
    if len(geo) != len(br_ref):
        raise RuntimeError("duplicate keys in the measurement s=8 records")

    summary: dict = {"label": label, "n_ref": len(ref), "n_geo": len(geo), "per_s": {}}

    # --- D block: the s=8 baseline on the same slice ------------------------
    dm8 = [float(r["dropped_mass"]) for r in ref.values()]
    es8 = [float(r["es_mass"]) for r in ref.values()]
    n8 = len(ref)
    m, lo, hi = mq(dm8)
    add(REF_BUDGET, "med_dropped_mass", m, n8)
    add(REF_BUDGET, "q10_dropped_mass", lo, n8)
    add(REF_BUDGET, "q90_dropped_mass", hi, n8)
    m8e, lo8e, hi8e = mq(es8)
    add(REF_BUDGET, "med_es_mass", m8e, n8)
    add(REF_BUDGET, "q10_es_mass", lo8e, n8)
    add(REF_BUDGET, "q90_es_mass", hi8e, n8)
    add(REF_BUDGET, "frac_dm_le_005", frac(sum(1 for v in dm8 if v <= 0.05), n8), n8)
    add(REF_BUDGET, "frac_dm_le_010", frac(sum(1 for v in dm8 if v <= 0.10), n8), n8)
    add(REF_BUDGET, "n_zero_es_mass", sum(1 for v in es8 if v <= 0.0), n8)
    add(REF_BUDGET, "n_zero_dropped_mass", sum(1 for v in dm8 if v <= 0.0), n8)
    summary["s8"] = {"n": n8, "dm": (m, lo, hi), "es": (m8e, lo8e, hi8e),
                     "n_zero_es": sum(1 for v in es8 if v <= 0.0),
                     "n_zero_dm": sum(1 for v in dm8 if v <= 0.0)}

    # cross-run consistency: the measurement s=8 rows must reproduce the audit s=8 rows exactly
    shared = set(ref) & set(geo)
    add(REF_BUDGET, "matched_join_D", len(shared), n8)
    br_by_key = {key_of(r): r for r in br_ref}
    d_dm = max((abs(float(br_by_key[k]["dropped_mass"]) - float(ref[k]["dropped_mass"]))
                for k in shared), default=float("nan"))
    d_es = max((abs(float(br_by_key[k]["es_mass"]) - float(ref[k]["es_mass"]))
                for k in shared), default=float("nan"))
    add(REF_BUDGET, "max_absdiff_dm_heads_vs_audit", d_dm, len(shared))
    add(REF_BUDGET, "max_absdiff_es_mass_heads_vs_audit", d_es, len(shared))
    summary["consistency"] = (len(shared), d_dm, d_es)

    # --- A / B / C / E blocks at the deployed budgets -----------------------
    for s in HI_BUDGETS:
        recs = hi_by_s.get(s, [])
        n = len(recs)
        dm = [float(r["dropped_mass"]) for r in recs]
        es = [float(r["es_mass"]) for r in recs]

        # A: level statistics
        m, lo, hi = mq(dm)
        add(s, "med_dropped_mass", m, n)
        add(s, "q10_dropped_mass", lo, n)
        add(s, "q90_dropped_mass", hi, n)
        me, loe, hie = mq(es)
        add(s, "med_es_mass", me, n)
        add(s, "q10_es_mass", loe, n)
        add(s, "q90_es_mass", hie, n)
        f005 = frac(sum(1 for v in dm if v <= 0.05), n)
        f010 = frac(sum(1 for v in dm if v <= 0.10), n)
        add(s, "frac_dm_le_005", f005, n)
        add(s, "frac_dm_le_010", f010, n)
        n_zero_dm = sum(1 for v in dm if v <= 0.0)
        add(s, "n_zero_dropped_mass", n_zero_dm, n)

        # B: per-row ratios against the same row's s=8 value
        matched8 = 0
        gap_ratio: List[float] = []
        dm_ratio: List[float] = []
        excl_gap8 = excl_dm8 = 0
        # E: SnapKV's residual measured against both gap anchors
        snap_over_gap8: List[float] = []
        snap_over_gaps: List[float] = []
        excl_gaps = 0
        # C: the two structural caps + their sanity checks
        matchedD = 0
        cap_diam: List[float] = []
        cap_var: List[float] = []
        excl_dm_ge1 = 0
        viol_d = viol_d_zerocap = 0
        max_abs_viol_d = 0.0
        max_rel_viol_d = 0.0
        max_dm_viol_d = 0.0
        viol_v = 0
        n_var_checked = 0

        for r in recs:
            k = key_of(r)
            es_s = float(r["es_mass"])
            dm_s = float(r["dropped_mass"])
            snap = float(r["es_snapkv"])
            b = ref.get(k)
            if b is not None:
                matched8 += 1
                es_8 = float(b["es_mass"])
                dm_8 = float(b["dropped_mass"])
                if es_8 > 0.0:
                    gap_ratio.append(es_s / es_8)
                    snap_over_gap8.append(snap / es_8)
                else:
                    excl_gap8 += 1
                if dm_8 > 0.0:
                    dm_ratio.append(dm_s / dm_8)
                else:
                    excl_dm8 += 1
            if es_s > 0.0:
                snap_over_gaps.append(snap / es_s)
            else:
                excl_gaps += 1
            g = geo.get(k)
            if g is not None:
                matchedD += 1
                D, sigma = g
                cd = 2.0 * D * dm_s
                cap_diam.append(cd)
                if es_s > cd * (1.0 + VIOL_REL) + VIOL_ABS:
                    viol_d += 1
                    max_abs_viol_d = max(max_abs_viol_d, es_s - cd)
                    max_dm_viol_d = max(max_dm_viol_d, dm_s)
                    if cd > 0.0:
                        max_rel_viol_d = max(max_rel_viol_d, (es_s - cd) / cd)
                    else:
                        viol_d_zerocap += 1
                if dm_s < 1.0:
                    cv = math.sqrt(dm_s / (1.0 - dm_s)) * sigma
                    cap_var.append(cv)
                    n_var_checked += 1
                    if es_s > cv * (1.0 + VIOL_REL):
                        viol_v += 1
                else:
                    excl_dm_ge1 += 1

        add(s, "matched_join_s8", matched8, n)
        mg, log, hig = mq(gap_ratio)
        add(s, "med_gap_ratio_vs_s8", mg, len(gap_ratio))
        add(s, "q10_gap_ratio_vs_s8", log, len(gap_ratio))
        add(s, "q90_gap_ratio_vs_s8", hig, len(gap_ratio))
        add(s, "excl_zero_gap8", excl_gap8, n)
        md, lod, hid = mq(dm_ratio)
        add(s, "med_dm_ratio_vs_s8", md, len(dm_ratio))
        add(s, "q10_dm_ratio_vs_s8", lod, len(dm_ratio))
        add(s, "q90_dm_ratio_vs_s8", hid, len(dm_ratio))
        add(s, "excl_zero_dm8", excl_dm8, n)

        add(s, "matched_join_D", matchedD, n)
        mcd = quantile(sorted(cap_diam), 0.50)
        mcv = quantile(sorted(cap_var), 0.50)
        add(s, "med_cap_diam", mcd, len(cap_diam))
        add(s, "med_cap_var", mcv, n_var_checked)
        add(s, "excl_dm_ge_1_cap_var", excl_dm_ge1, n)
        add(s, "viol_diam_count", viol_d, matchedD)
        add(s, "viol_diam_zerocap_count", viol_d_zerocap, matchedD)
        add(s, "max_abs_viol_diam", max_abs_viol_d, viol_d)
        add(s, "max_rel_viol_diam_poscap", max_rel_viol_d, viol_d - viol_d_zerocap)
        add(s, "max_dm_among_viol_diam", max_dm_viol_d, viol_d)
        fvv = frac(viol_v, n_var_checked)
        add(s, "frac_viol_var", fvv, n_var_checked)

        msg8 = quantile(sorted(snap_over_gap8), 0.50)
        msgs = quantile(sorted(snap_over_gaps), 0.50)
        add(s, "med_snapkv_over_gap8", msg8, len(snap_over_gap8))
        add(s, "med_snapkv_over_gap_s", msgs, len(snap_over_gaps))
        add(s, "excl_zero_gap_s", excl_gaps, n)

        summary["per_s"][s] = {
            "n": n, "dm": (m, lo, hi), "es": (me, loe, hie), "f005": f005, "f010": f010,
            "n_zero_dm": n_zero_dm, "matched8": matched8, "matchedD": matchedD,
            "gap_ratio": (mg, log, hig), "n_gap": len(gap_ratio), "excl_gap8": excl_gap8,
            "dm_ratio": (md, lod, hid), "n_dmr": len(dm_ratio), "excl_dm8": excl_dm8,
            "cap_diam": mcd, "cap_var": mcv, "excl_dm_ge1": excl_dm_ge1,
            "viol_d": viol_d, "viol_d_zero": viol_d_zerocap, "viol_d_abs": max_abs_viol_d,
            "viol_d_rel": max_rel_viol_d, "viol_d_maxdm": max_dm_viol_d,
            "viol_v": viol_v, "frac_viol_var": fvv, "n_var": n_var_checked,
            "snap8": msg8, "snaps": msgs, "n_snap8": len(snap_over_gap8),
            "n_snaps": len(snap_over_gaps), "excl_gaps": excl_gaps,
        }
    return summary


# ---------------------------------------------------------------------------
# csv + report
# ---------------------------------------------------------------------------


def fmt(v) -> str:
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, int):
        return str(v)
    return "%.12g" % float(v)


def print_summary(sm: dict) -> None:
    lab = sm["label"]
    print("=" * 100)
    print("%s   (n per budget = %d instances on the 3-document slice)" % (lab, sm["s8"]["n"]))
    print("=" * 100)
    s8 = sm["s8"]
    print("  s=  8 BASELINE (audit_selectors, same slice): "
          "dropped_mass med=%.4f [q10 %.4f, q90 %.4f] | es_mass med=%.4f [q10 %.4f, q90 %.4f]"
          % (s8["dm"][0], s8["dm"][1], s8["dm"][2], s8["es"][0], s8["es"][1], s8["es"][2]))
    print("          zero rows at s=8: es_mass==0 -> %d, dropped_mass==0 -> %d"
          % (s8["n_zero_es"], s8["n_zero_dm"]))
    nsh, ddm, des = sm["consistency"]
    print("          measurement<->audit s=8 agreement on %d joined rows: "
          "max|dm diff|=%.3g, max|es_mass diff|=%.3g" % (nsh, ddm, des))
    for s in HI_BUDGETS:
        d = sm["per_s"][s]
        print("-" * 100)
        print("  s=%4d  n=%d   joins: s8=%d, D/sigma=%d" % (s, d["n"], d["matched8"], d["matchedD"]))
        print("     A  dropped_mass med=%.4f [%.4f, %.4f] | es_mass (= whole gap to dense, and the "
              "cap on ANY selector's gain) med=%.4f [%.4f, %.4f]"
              % (d["dm"][0], d["dm"][1], d["dm"][2], d["es"][0], d["es"][1], d["es"][2]))
        print("        frac dm<=0.05 = %.4f   frac dm<=0.10 = %.4f   (rows with dm==0: %d)"
              % (d["f005"], d["f010"], d["n_zero_dm"]))
        print("     B  es_mass(s)/es_mass(8) med=%.4f [%.4f, %.4f]  (n=%d, excl es_mass(8)==0: %d)"
              % (d["gap_ratio"][0], d["gap_ratio"][1], d["gap_ratio"][2], d["n_gap"], d["excl_gap8"]))
        print("        dm(s)/dm(8)          med=%.4f [%.4f, %.4f]  (n=%d, excl dm(8)==0: %d)"
              % (d["dm_ratio"][0], d["dm_ratio"][1], d["dm_ratio"][2], d["n_dmr"], d["excl_dm8"]))
        print("     C  med cap_diam = 2*D*dm       = %.4f   (n=%d)" % (d["cap_diam"], d["matchedD"]))
        print("        med cap_var  = sqrt(dm/(1-dm))*sigma = %.4f   (n=%d, excl dm>=1: %d)"
              % (d["cap_var"], d["n_var"], d["excl_dm_ge1"]))
        print("        SANITY diam: %d/%d violations (%d of them zero-cap dm==0); "
              "max abs excess=%.3g, max rel excess (cap>0)=%.3g, max dm among violators=%.3g"
              % (d["viol_d"], d["matchedD"], d["viol_d_zero"], d["viol_d_abs"], d["viol_d_rel"],
                 d["viol_d_maxdm"]))
        print("        SANITY var : frac violating = %.4f (%d/%d, reported only)"
              % (d["frac_viol_var"], d["viol_v"], d["n_var"]))
        print("     E  med es_snapkv(s)/es_mass(8) = %.4f  (n=%d, excl %d)   "
              "med es_snapkv(s)/es_mass(s) = %.4f  (n=%d, excl %d)"
              % (d["snap8"], d["n_snap8"], d["excl_gap8"], d["snaps"], d["n_snaps"], d["excl_gaps"]))


def main(argv=None) -> None:
    global OUT_CSV
    import argparse
    ap = argparse.ArgumentParser(description="The deployed-budget cap panel (module docstring).")
    ap.add_argument("--out", default=OUT_CSV)
    ap.add_argument("--runs", nargs="+", default=None, metavar="LABEL=HI,LO,HEADS",
                    help="families as LABEL=selectors_high.json,selectors.json,heads.json (relative to "
                         "the runs dir); default: the paper's two, minus runs not captured")
    args = ap.parse_args(argv)
    OUT_CSV = args.out
    fams = (provenance.override(args.runs, FAMILIES) if args.runs
            else provenance.present(FAMILIES, "deployed_budget_caps"))
    rows: List[tuple] = []
    summaries = []
    for label, hi_rel, lo_rel, br_rel in fams:
        summaries.append(reduce_family(label,
                                       os.path.join(RUNS, hi_rel),
                                       os.path.join(RUNS, lo_rel),
                                       os.path.join(RUNS, br_rel), rows))
    os.makedirs(os.path.dirname(os.path.abspath(OUT_CSV)), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "s", "stat", "value", "n"])
        for family, s, stat, value, n in rows:
            w.writerow([family, s, stat, fmt(value), n])
    for sm in summaries:
        print_summary(sm)
    print("=" * 100)
    print("wrote %s  (%d stat rows)" % (OUT_CSV, len(rows)))


if __name__ == "__main__":
    main()
