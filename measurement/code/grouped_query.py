"""The GQA shared-subset analyzer: what the per-row idealization gives up on the EVICTION-FACING
reading (§2 "Deployed selectors and loss": one kept set shared by a query group). The provenance CSV
of record is ``out/grouped_query.csv``. No new captures,
no model loads: it reads the finished ``runs/heads20_<tag>/heads.json`` measurement runs (the GQA-aware
20-document runs, Qwen3-14B included) and re-reduces their per-instance records.

THE OBJECT. The per-row
panels idealise every (layer, head, row) instance as if it could keep its OWN size-s
subset. Under Grouped-Query Attention that is not deployable: the KV cache is SHARED across the query
heads of a KV group, so an evicting scheme must commit to ONE subset per group, not one per head. grouped_query
measures exactly the slack between the two readings.

The capture extension records, per group-member (= query head) per budget, the member's error when it
is FORCED onto the group-shared top-mass subset -- the size-s subset chosen by the GROUP-SUMMED
selection mass p (a single vote over the whole group), scored against that member's own target:

  * es_shared           == ||mu_h - m_{S_grp}||, member h's forced-weight residual on the shared set
                           S_grp (the group vote), same target as its per-row es_mass.
  * es_shared_over_mass  == es_shared / es_mass, with sentinel -1.0 when es_mass <= 0 (nothing to
                           share: the per-row top-mass already attains dense; excluded and COUNTED).
  * group_mass_retained  == member h's own p-mass landing on the shared subset S_grp.

Joined against the per-row records on (example, layer, head, row, s) -- every group record MUST join
(the two are the same head-row instances at the same budgets); an orphan is a capture-integrity bug
and FAILS the run loudly -- grouped_query reports, per family x budget, over the eligible members (es_mass > 0
AND ES > 0):

  * share_over_mass = es_shared / es_mass. NOT asserted >= 1. The shared vote is a DIFFERENT size-s
    subset than the member's own top-mass, so it is TWO-SIDED: a member whose own top-mass keeps a
    heavy-but-idiosyncratic key that the group vote drops can come out AHEAD under sharing
    (share_over_mass < 1). Reported as med / p10 / p90, plus the split counts frac_degraded (sharing
    strictly worse, es_shared > es_mass(1+1e-9)) and frac_improved (strictly better,
    es_shared < es_mass(1-1e-9)); frac_improved counts the members below their own top-mass.
  * share_over_ES = es_shared / ES. ES is the member's OWN pool-exact size-s optimum (a lower bound
    on any size-s subset's error), so this is >= 1 up to pool noise: the direct "what sharing gives
    up vs the row's own optimum" readout. Reported as med / p90.
  * med_group_mass_retained -- the shared subset's grip on each member's own mass.
  * 95% CIs on med_share_over_mass and med_share_over_ES by CLUSTER bootstrap over (layer, kv_group)
    cells (members of a KV group share the subset, hence are correlated): the group is the cluster.

IDENTITY GATE (hard). group_size == 1 is Multi-Head Attention: each "group" is a single head, so the
group vote IS that head's own top-mass and es_shared == es_mass identically. When such a family is
present (OLMo-2-0425-1B is the MHA control) the analyzer ASSERTS es_shared == es_mass
(<= 1e-12 rel) on every member and reports it as the control row (share_over_mass == 1, frac_* == 0).
A violation raises -- it would mean the shared-subset machinery is not a no-op where it provably must
be.

PROVENANCE (explicit paths -- NEVER glob runs/heads_*: a glob also matches runs/heads_diverse, which
reports Qwen/Qwen2.5-1.5B and so collides with a model here). The five GQA-aware runs, model -> (run
JSON relative to paths.RUNS). Group sizes: Qwen2.5-1.5B 6, Llama-3.2-1B 4, Qwen3-1.7B 2, Qwen3-14B 5,
OLMo-2-0425-1B 1 (MHA control). ``--runs model=path`` overrides the set (tests point it at synthetic
fixtures). The group_size is read from the data, not hard-coded.

Determinism: BASE_SEED = 20260710; every row's cluster bootstrap is seeded (BASE_SEED<<16) ^
crc32(scope_key), scope_key = ``<SEED_NAMESPACE>|<family>|<s>`` (shared across the suite). No wall-clock seeds. B=1000.
Float format %.6g. Pure stdlib (no numpy/torch/pandas); JSON via jsonio.load_json (transparent gzip).

Column contract (``out/grouped_query.csv``, csv.writer, explicit header, one row per family x budget):
  family, group_size, s, n_members, n_orphans, n_sentinel,
  med_share_over_mass, p10_share_over_mass, p90_share_over_mass, som_lo95, som_hi95,
  med_share_over_ES, p90_share_over_ES, soe_lo95, soe_hi95,
  frac_degraded, frac_improved, med_group_mass_retained
n_orphans is 0 in any emitted CSV -- a nonzero count raises before write; the column is the audit
trail that the join was verified complete. n_members is the
eligible count (es_mass > 0 AND ES > 0) and the denominator of frac_degraded/frac_improved;
n_sentinel counts the es_mass <= 0 members excluded via the -1.0 sentinel.

Usage:
    python code/grouped_query.py                               # writes out/grouped_query.csv (the 5 runs)
    python code/grouped_query.py --out out/grouped_query.csv --nboot 1000
    python code/grouped_query.py --runs Qwen/Qwen2.5-1.5B=/path/to/heads.json ...
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import zlib
from collections import Counter, defaultdict
from itertools import chain
from typing import Dict, List, Optional, Sequence, Tuple

import paths
import provenance
from jsonio import load_json

# --------------------------------------------------------------------------- registered constants
BASE_SEED = 20260710                                   # fixed base; shared across the suite
SEED_NAMESPACE = "b15"                                 # fixed seed namespace of the published intervals; changing it changes every interval
N_BOOT = 1000                                           # cluster-bootstrap replicates (suite default)
CI_LO, CI_HI = 0.025, 0.975                             # 95% percentile CI
EPS = 1e-9                                              # degrade/improve deadband on the es_shared vs es_mass call
IDENTITY_RTOL = 1e-12                                   # MHA gate: es_shared == es_mass to this rel tol
SENTINEL = -1.0                                         # es_shared_over_mass sentinel when es_mass <= 0

# The five GQA-aware runs, model -> run JSON relative to paths.RUNS. Explicit paths only
# (never glob; see PROVENANCE above). OLMo-2 is the group_size==1 MHA control.
PROVENANCE: Tuple[Tuple[str, str], ...] = (
    ("Qwen/Qwen2.5-1.5B",       "heads20_Qwen_Qwen2.5-1.5B/heads.json"),        # group_size 6
    ("meta-llama/Llama-3.2-1B", "heads20_meta-llama_Llama-3.2-1B/heads.json"),  # group_size 4
    ("Qwen/Qwen3-1.7B",         "heads20_Qwen_Qwen3-1.7B/heads.json"),          # group_size 2
    ("allenai/OLMo-2-0425-1B",  "heads20_allenai_OLMo-2-0425-1B/heads.json"),   # group_size 1 (MHA)
    ("Qwen/Qwen3-14B",          "heads20_Qwen_Qwen3-14B/heads.json"),                     # group_size 5
)

JOIN_KEYS = ("example", "layer", "head", "row", "s")   # group_records <-> records join, 1:1

CSV_COLS = [
    "family", "group_size", "s", "n_members", "n_orphans", "n_sentinel",
    "med_share_over_mass", "p10_share_over_mass", "p90_share_over_mass", "som_lo95", "som_hi95",
    "med_share_over_ES", "p90_share_over_ES", "soe_lo95", "soe_hi95",
    "frac_degraded", "frac_improved", "med_group_mass_retained",
]


# --------------------------------------------------------------------------- seed / numeric helpers
def _short(model: str) -> str:
    """Family label = trailing path component."""
    return model.split("/")[-1]


def _seed(scope_key: str) -> int:
    """Content-addressed per-row RNG seed: crc32(scope_key) mixed into BASE_SEED."""
    return (BASE_SEED << 16) ^ zlib.crc32(scope_key.encode())


def quantile(xs: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile over the finite values of xs. nan if empty."""
    ys = sorted(float(x) for x in xs if x is not None and math.isfinite(x))
    if not ys:
        return float("nan")
    pos = q * (len(ys) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(ys) - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def _median_sorted(ys: List[float]) -> float:
    """Linear-interpolation median of an ALREADY-sorted, all-finite list (bootstrap inner loop)."""
    n = len(ys)
    if n == 0:
        return float("nan")
    pos = 0.5 * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    return ys[lo] + (pos - lo) * (ys[hi] - ys[lo])


def _safe_frac(num: int, den: int) -> float:
    """num/den, or nan for an empty population (ceiling win_rate convention)."""
    return num / den if den else float("nan")


def _fmt(x) -> str:
    """The suite's CSV float format: %.6g, explicit inf/nan, passthrough for str/int/bool, ''=None."""
    if isinstance(x, bool):
        return str(int(x))
    if isinstance(x, int):
        return str(x)
    if isinstance(x, str):
        return x
    if x is None:
        return ""
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        if not math.isfinite(x):
            return "inf" if x > 0 else "-inf"
        return "%.6g" % x
    return str(x)


def _is_sentinel(m: dict) -> bool:
    """The es_mass<=0 sentinel: es_shared_over_mass recorded as exactly -1.0 (nothing to share)."""
    return m["es_shared_over_mass"] == SENTINEL


def _eligible(m: dict) -> bool:
    """A member enters the ratio populations iff es_mass > 0 AND ES > 0 (finite, well-posed ratios).
    es_mass>0 already excludes the sentinel; the explicit sentinel guard is belt-and-suspenders."""
    return (not _is_sentinel(m)) and m["es_mass"] > 0.0 and m["ES"] > 0.0


# --------------------------------------------------------------------------- join
def _record_index(records: Sequence[dict]) -> Dict[tuple, Tuple[float, float]]:
    """{(example,layer,head,row,s): (es_mass, ES)} from the per-row records (the join target)."""
    idx: Dict[tuple, Tuple[float, float]] = {}
    for r in records:
        key = (r["example"], r["layer"], r["head"], r["row"], r["s"])
        idx[key] = (float(r["es_mass"]), float(r["ES"]))
    return idx


def join_members(records: Sequence[dict],
                 group_records: Sequence[dict]) -> Tuple[List[dict], List[tuple]]:
    """Join each group record onto its per-row record on JOIN_KEYS (1:1). Returns (members, orphans):
    members carry the group fields + the joined per-row es_mass/ES; orphans are the unmatched group-
    record keys (a capture-integrity bug -- the caller FAILS loudly on any). No raise here so the
    detection is directly testable."""
    idx = _record_index(records)
    members: List[dict] = []
    orphans: List[tuple] = []
    for g in group_records:
        key = (g["example"], g["layer"], g["head"], g["row"], g["s"])
        rec = idx.get(key)
        if rec is None:
            orphans.append(key)
            continue
        es_mass, ES = rec
        members.append({
            "example": g["example"], "layer": int(g["layer"]),
            "kv_group": int(g["kv_group"]), "group_size": int(g["group_size"]),
            "head": int(g["head"]), "row": g["row"], "s": g["s"],
            "es_shared": float(g["es_shared"]),
            "es_shared_over_mass": float(g["es_shared_over_mass"]),
            "group_mass_retained": float(g["group_mass_retained"]),
            "es_mass": es_mass, "ES": ES,
        })
    return members, orphans


def load_family(path: str, expected_model: str) -> Tuple[List[dict], List[tuple], Optional[int]]:
    """Load one heads.json (jsonio: transparent gzip, resolves the plain path to .gz), assert
    the provenance model, join, and read the family's architectural group_size. Returns
    (members, orphans, group_size). Aborts loudly on a model mismatch or a missing group_records key."""
    blob = load_json(path)
    rep = blob.get("report", {}) or {}
    model = rep.get("model")
    if model != expected_model:
        raise SystemExit(f"provenance mismatch: {path} reports model {model!r}, expected "
                         f"{expected_model!r} (explicit paths only -- see the module docstring hazard)")
    if "group_records" not in blob:
        raise SystemExit(f"run {path} has no 'group_records' key -- the GQA capture extension is not "
                         f"present in this run (grouped_query needs the per-group-member shared-subset records)")
    records = blob.get("records", []) or []
    group_records = blob["group_records"] or []
    members, orphans = join_members(records, group_records)
    gsizes = {int(g["group_size"]) for g in group_records}
    if len(gsizes) > 1:
        raise SystemExit(f"run {path} reports non-uniform group_size {sorted(gsizes)} -- GQA group "
                         f"size must be a per-family architectural constant")
    group_size = next(iter(gsizes)) if gsizes else None
    return members, orphans, group_size


def _check_identity_gate(family: str, members: Sequence[dict]) -> None:
    """MHA (group_size==1) hard gate: es_shared == es_mass on EVERY member (<= IDENTITY_RTOL rel;
    absolute for es_mass==0). A violation means the shared-subset machinery is not the no-op it must
    provably be for a single-head group -- raise loudly (this is the MHA control)."""
    for m in members:
        es_shared, es_mass = m["es_shared"], m["es_mass"]
        rel = abs(es_shared - es_mass) / es_mass if es_mass > 0.0 else abs(es_shared - es_mass)
        if rel > IDENTITY_RTOL:
            raise SystemExit(
                f"IDENTITY GATE FAILED for MHA control {family} (group_size 1): es_shared="
                f"{es_shared!r} != es_mass={es_mass!r} (rel {rel:.3e} > {IDENTITY_RTOL:.0e}) at "
                f"example={m['example']} layer={m['layer']} head={m['head']} row={m['row']} "
                f"s={m['s']} -- the group vote must equal the head's own top-mass when the group is "
                f"a single head")


# --------------------------------------------------------------------------- cluster bootstrap
def _clusterize(members: Sequence[dict]) -> List[dict]:
    """Group the ELIGIBLE members into (layer, kv_group) cells (the KV group is the shared-subset
    cluster), pre-aggregating the two ratio value lists the median estimators need."""
    cells: Dict[tuple, dict] = {}
    for m in members:
        key = (m["layer"], m["kv_group"])
        c = cells.get(key)
        if c is None:
            c = cells[key] = {"som": [], "soe": []}
        c["som"].append(m["es_shared"] / m["es_mass"])
        c["soe"].append(m["es_shared"] / m["ES"])
    return list(cells.values())


def _ci(dist: List[float], nboot: int) -> Tuple[float, float]:
    """95% percentile CI of a bootstrap distribution; nan if too few replicates (ceiling convention)."""
    if len(dist) < max(20, nboot // 10):
        return float("nan"), float("nan")
    return quantile(dist, CI_LO), quantile(dist, CI_HI)


def bootstrap_cis(clusters: List[dict], scope_key: str,
                  nboot: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """One PAIRED cluster bootstrap: resample whole (layer,kv_group) cells with replacement (B=nboot)
    from a single content-addressed stream, recompute BOTH medians on the SAME resample (common random
    numbers). Returns ((som_lo,som_hi),(soe_lo,soe_hi)). Mirrors ceiling.bootstrap_cis."""
    k = len(clusters)
    nan = (float("nan"), float("nan"))
    if k == 0:
        return nan, nan
    som_l = [c["som"] for c in clusters]
    soe_l = [c["soe"] for c in clusters]
    rng = random.Random(_seed(scope_key))
    pop = range(k)
    d_som: List[float] = []
    d_soe: List[float] = []
    for _ in range(nboot):
        idx = rng.choices(pop, k=k)                     # one resample, reused for both medians
        som = sorted(chain.from_iterable(som_l[j] for j in idx))
        if som:
            d_som.append(_median_sorted(som))
        soe = sorted(chain.from_iterable(soe_l[j] for j in idx))
        if soe:
            d_soe.append(_median_sorted(soe))
    return _ci(d_som, nboot), _ci(d_soe, nboot)


# --------------------------------------------------------------------------- row assembly
def gqa_row(family: str, group_size: Optional[int], s, members_s: List[dict], nboot: int) -> dict:
    """One (family, s) row: eligibility filter (es_mass>0 AND ES>0), the two-sided share_over_mass
    summary (med/p10/p90 + degrade/improve split), share_over_ES (med/p90), retained mass, and the two
    median CIs. Point estimates over the eligible instances; CIs over resampled KV-group cells."""
    n_sentinel = sum(1 for m in members_s if _is_sentinel(m))
    elig = [m for m in members_s if _eligible(m)]
    n_members = len(elig)

    som = [m["es_shared"] / m["es_mass"] for m in elig]
    soe = [m["es_shared"] / m["ES"] for m in elig]
    gmr = [m["group_mass_retained"] for m in elig]
    n_deg = sum(1 for m in elig if m["es_shared"] > m["es_mass"] * (1.0 + EPS))
    n_imp = sum(1 for m in elig if m["es_shared"] < m["es_mass"] * (1.0 - EPS))

    (som_lo, som_hi), (soe_lo, soe_hi) = bootstrap_cis(
        _clusterize(elig), f"{SEED_NAMESPACE}|{family}|{int(s)}", nboot)

    return {
        "family": family, "group_size": group_size, "s": int(s),
        "n_members": n_members, "n_orphans": 0, "n_sentinel": n_sentinel,
        "med_share_over_mass": quantile(som, 0.5),
        "p10_share_over_mass": quantile(som, 0.10),
        "p90_share_over_mass": quantile(som, 0.90),
        "som_lo95": som_lo, "som_hi95": som_hi,
        "med_share_over_ES": quantile(soe, 0.5),
        "p90_share_over_ES": quantile(soe, 0.90),
        "soe_lo95": soe_lo, "soe_hi95": soe_hi,
        "frac_degraded": _safe_frac(n_deg, n_members),
        "frac_improved": _safe_frac(n_imp, n_members),
        "med_group_mass_retained": quantile(gmr, 0.5),
    }


# --------------------------------------------------------------------------- driver
def build(runs: Sequence[Tuple[str, str]], nboot: int) -> Tuple[List[dict], Dict]:
    """Load every run family-by-family (one raw blob resident at a time -- never hold two), FAIL
    loudly on any join orphan or MHA identity violation, then assemble the per-(family, s) rows in
    provenance order over the budgets present in the data."""
    rows: List[dict] = []
    meta_models: List[dict] = []
    for model, rel in runs:
        path = rel if os.path.isabs(rel) else os.path.join(paths.RUNS, rel)
        members, orphans, group_size = load_family(path, model)
        family = _short(model)
        if orphans:                                     # every group record must join -- fail loudly
            raise SystemExit(
                f"JOIN FAILURE in {family} ({path}): {len(orphans)} group_record(s) did not join to "
                f"any per-row record on {JOIN_KEYS}. Sample unmatched keys: {orphans[:5]}")
        if group_size == 1:                             # MHA control -- assert the no-op
            _check_identity_gate(family, members)
        by_s: Dict[object, List[dict]] = defaultdict(list)
        for m in members:
            by_s[m["s"]].append(m)
        s_values = sorted(by_s.keys())
        for s in s_values:
            rows.append(gqa_row(family, group_size, s, by_s[s], nboot))
        meta_models.append({
            "model": model, "family": family, "group_size": group_size, "path": path,
            "n_members": len(members),
            "n_by_s": {int(s): len(by_s[s]) for s in s_values},
        })
    return rows, {"models": meta_models, "nboot": nboot}


def write_csv(path: str, rows: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_COLS)
        for r in rows:
            w.writerow([_fmt(r.get(c)) for c in CSV_COLS])


def report(rows: List[dict], meta: Dict) -> None:
    """Printed acceptance report: provenance, then per-(family,s) shared-subset slack."""
    print("=== GQA shared-subset analyzer -- acceptance report ===")
    print("-- provenance (explicit paths; the GQA-aware heads20_* runs, Qwen3-14B included) --")
    for m in meta["models"]:
        gs = m["group_size"]
        tag = "  [MHA control; es_shared==es_mass]" if gs == 1 else ""
        print(f"  {m['family']:18s} group_size={str(gs):>4}  n_members={m['n_members']:<8} "
              f"by_s={m['n_by_s']}  {m['path']}{tag}")
    print(f"  cluster bootstrap: nboot={meta['nboot']}, seed=(BASE_SEED<<16)^crc32('{SEED_NAMESPACE}|family|s'), "
          f"BASE_SEED={BASE_SEED}")
    hdr = (f"  {'family':18s} {'gs':>3} {'s':>3} {'n':>7} "
           f"{'med som[95%CI]':>26} {'p10/p90 som':>15} {'med soe[95%CI]':>26} "
           f"{'frac deg/imp':>14} {'med retain':>10}")
    print("-- per family x budget: share_over_mass (es_shared/es_mass) and share_over_ES "
          "(es_shared/ES) --")
    print(hdr)
    for r in rows:
        som = (f"{r['med_share_over_mass']:.4f}"
               f"[{r['som_lo95']:.4f},{r['som_hi95']:.4f}]")
        soe = (f"{r['med_share_over_ES']:.4f}"
               f"[{r['soe_lo95']:.4f},{r['soe_hi95']:.4f}]")
        pp = f"{r['p10_share_over_mass']:.3f}/{r['p90_share_over_mass']:.3f}"
        fr = f"{r['frac_degraded']:.3f}/{r['frac_improved']:.3f}"
        print(f"  {r['family']:18s} {str(r['group_size']):>3} {r['s']:>3} {r['n_members']:>7} "
              f"{som:>26} {pp:>15} {soe:>26} {fr:>14} {r['med_group_mass_retained']:>10.4f}")
    print("=== report end ===")


def parse_runs(items: Sequence[str]) -> Tuple[Tuple[str, str], ...]:
    """--runs override: each item is ``model=path`` (path used as-is; jsonio resolves .gz)."""
    out: List[Tuple[str, str]] = []
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--runs entry {it!r} is not of the form model=path")
        model, path = it.split("=", 1)
        if not model or not path:
            raise SystemExit(f"--runs entry {it!r} has an empty model or path")
        out.append((model, path))
    return tuple(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="The GQA shared-subset analyzer (the module docstring is the spec of record).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(paths.RESULTS, "grouped_query.csv"))
    ap.add_argument("--nboot", type=int, default=N_BOOT, help="cluster-bootstrap replicates")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="override the provenance set with model=path pairs (tests / ad-hoc runs)")
    args = ap.parse_args(argv)

    runs = parse_runs(args.runs) if args.runs else provenance.present(PROVENANCE, "grouped_query")
    rows, meta = build(runs, args.nboot)
    write_csv(args.out, rows)
    report(rows, meta)
    print(f"wrote {args.out} ({len(rows)} rows, {len(CSV_COLS)} cols)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
