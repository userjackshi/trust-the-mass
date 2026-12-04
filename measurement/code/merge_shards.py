"""Stitch document-sharded measurement captures into one canonical output.

A 20-doc capture can be run as N parallel ``measure_heads.py`` jobs over disjoint ``--doc-offset``
windows (e.g. 5 x 4 docs). Each shard writes ``<shard>/heads.json[.gz]`` + ``<shard>/DONE``
with every record (and group_record, and the resume checkpoint) tagged by its GLOBAL document
index. This tool loads the shards, VALIDATES them, and only then writes the merged output:

  (a) coverage/disjointness -- the union of per-shard ``example`` values is exactly {0..D-1} with no
      overlap between shards;
  (b) per-doc counts -- every document has the same number of records (= layers*heads*rows*budgets)
      and the same number of group_records;
  (c) key uniqueness -- (example,layer,head,row,s) is globally unique for records, and
      (example,layer,kv_group,head,row,s) for group_records;
  (d) --smoke (optional) -- for every document a reference run of the same model also captured, the
      shards reproduce that run VALUE-EXACTLY on all shared numeric fields (parsed-float equality; falls
      back to median rel drift <= 1e-3 with a LOUD WARN, mirroring measure_heads --check-against).

Validation runs BEFORE any write: any failure prints the reason(s), writes NOTHING, and exits
nonzero. On success the merged records / group_records are sorted by their key tuple and written
through the SAME measure_heads helpers (``assemble_blob`` + ``write_output``) a native run uses, so the
merged ``<out>/heads.json[.gz]`` + ``<out>/DONE`` is indistinguishable from one 20-doc capture
to every downstream reader. Any stale ``<out>/ckpt_records.pkl`` (from a cancelled prior chain) is
removed after a successful write.

CLI (<tag> is the model id with / replaced by _, e.g. Qwen_Qwen3-14B):
  python merge_shards.py --out runs/heads20_<tag> \\
      --shards runs/heads20_<tag>_shard0 ... runs/heads20_<tag>_shard4 \\
      --expect-docs 20 [--smoke <reference run dir>] [--gzip]

CPU-pure (no torch/model); merge/validation math is unit-tested in tests/test_merge_shards.py.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import statistics
from typing import List

import jsonio
import measure_heads as rb

# Global uniqueness / sort keys (must match measure_heads's record + group_records schema).
RECORD_KEY = ("example", "layer", "head", "row", "s")
GROUP_KEY = ("example", "layer", "kv_group", "head", "row", "s")
# Smoke drift primaries -- mirror measure_heads.compute_drift / --check-against (records: ES & es_mass).
RECORD_PRIMARY = ("ES", "es_mass")
GROUP_PRIMARY = ("es_shared",)
DRIFT_TOL = 1e-3


# --------------------------------------------------------------------------- loading


def _load_shard(d):
    """(report, records, group_records) for a run dir ``d`` (raises on missing dir / DONE / JSON)."""
    if not os.path.isdir(d):
        raise FileNotFoundError(f"shard dir not found: {d}")
    if not os.path.exists(os.path.join(d, "DONE")):
        raise RuntimeError(f"no DONE marker in {d} (incomplete or cancelled run)")
    blob = jsonio.load_json(os.path.join(d, "heads.json"))
    return blob["report"], blob["records"], blob.get("group_records", [])


# --------------------------------------------------------------------------- validation helpers


def _key(rec, fields):
    return tuple(int(rec[f]) for f in fields)


def _per_doc_counts(records):
    c = {}
    for r in records:
        e = int(r["example"])
        c[e] = c.get(e, 0) + 1
    return c


def _count_partition(counts):
    """{doc: n} -> {n: [docs...]} so an unequal-count message can name the offending docs."""
    inv = {}
    for doc, n in counts.items():
        inv.setdefault(n, []).append(doc)
    return {n: sorted(ds) for n, ds in inv.items()}


def _first_dups(keys, limit=3):
    seen, dups = set(), []
    for k in keys:
        if k in seen and k not in dups:
            dups.append(k)
            if len(dups) >= limit:
                break
        seen.add(k)
    return dups


def _value_drift(ref, new, key_fields, primary):
    """Join ``ref`` (e.g. the --smoke run) to ``new`` (the merged records) on ``key_fields``, restricted
    to the documents present in BOTH, over the INTERSECTION of numeric fields. Returns
    {n_joined, n_ref, fields, all_exact, drift_ok, passed}. ``fields[f]`` =
    {n_exact, max_abs, median_rel}, rel = |a-b| / max(|b|, 1e-12) over jointly-finite pairs.

    Mirrors measure_heads.compute_drift (identical rel formula and the median-rel <= 1e-3-on-primary
    PASS rule) and additionally reports max abs diff. all_exact = every shared numeric field matches
    by parsed-float equality on every joined key; drift_ok = median_rel <= DRIFT_TOL on every
    ``primary`` field; passed = all_exact or drift_ok (the caller WARNs loudly when it is drift_ok
    but not all_exact)."""
    common_ex = {r["example"] for r in ref} & {r["example"] for r in new}

    def _index(recs):
        d = {}
        for r in recs:
            if r["example"] in common_ex:
                d[tuple(r[k] for k in key_fields)] = r
        return d

    ri, ni = _index(ref), _index(new)
    joined = sorted(set(ri) & set(ni))

    def _numfields(r):
        return {k for k, x in r.items() if isinstance(x, (int, float)) and not isinstance(x, bool)}

    shared = (_numfields(ri[joined[0]]) & _numfields(ni[joined[0]])) if joined else set()
    fields = {}
    for f in sorted(shared):
        n_exact, max_abs, drifts = 0, 0.0, []
        for key in joined:
            a, b = ni[key][f], ri[key][f]                      # new (merged), ref (smoke)
            if float(a) == float(b):
                n_exact += 1
            if math.isfinite(a) and math.isfinite(b):
                max_abs = max(max_abs, abs(a - b))
                drifts.append(abs(a - b) / max(abs(b), 1e-12))
        med = statistics.median(drifts) if drifts else float("inf")
        fields[f] = {"n_exact": n_exact, "max_abs": max_abs, "median_rel": med}
    all_exact = bool(joined) and all(st["n_exact"] == len(joined) for st in fields.values())
    drift_ok = bool(joined) and all(
        fields.get(f, {}).get("median_rel", float("inf")) <= DRIFT_TOL for f in primary)
    return {"n_joined": len(joined), "n_ref": len(ref), "fields": fields,
            "all_exact": all_exact, "drift_ok": drift_ok, "passed": all_exact or drift_ok}


def _fmt_drift(kind, dr, primary):
    verdict = "PASS(exact)" if dr["all_exact"] else ("PASS(WARN drift)" if dr["passed"] else "FAIL")
    lines = [f"  smoke {kind}: joined {dr['n_joined']} record(s) -> {verdict}"]
    show = list(primary) + [f for f in dr["fields"] if f not in primary]
    for f in show:
        st = dr["fields"].get(f)
        if st is not None:
            lines.append(f"      {f:16s} n_exact={st['n_exact']}/{dr['n_joined']}  "
                         f"max_abs={st['max_abs']:.3e}  median_rel={st['median_rel']:.3e}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- merge


def merge(out, shard_dirs, expect_docs=20, smoke_dir=None, gzip_out=False):
    """Validate the shards and, iff clean, write the merged capture. Returns 0 on success, 1 on any
    validation failure (writing NOTHING). LOUD WARNs (smoke drift within tolerance) do not fail."""
    shard_dirs = list(shard_dirs)
    names = [os.path.basename(os.path.normpath(d)) for d in shard_dirs]
    errors: List[str] = []
    warnings: List[str] = []

    # ---- load every shard (collect all load failures before giving up) ----
    reports, recs_by_shard, groups_by_shard = [], [], []
    for d, nm in zip(shard_dirs, names):
        try:
            rep, recs, groups = _load_shard(d)
        except Exception as e:                                 # missing dir / DONE / unreadable JSON
            errors.append(str(e))
            reports.append(None); recs_by_shard.append([]); groups_by_shard.append([])
            continue
        reports.append(rep); recs_by_shard.append(recs); groups_by_shard.append(groups)
    if any(r is None for r in reports):                        # cannot validate coverage without the data
        return _abort(errors, warnings)

    # ---- model identical across shards ----
    models = {rep.get("model") for rep in reports}
    if len(models) != 1:
        errors.append(f"shards disagree on model: {sorted(str(m) for m in models)}")

    # ---- group-eval presence must be uniform ----
    has_group = [bool(g) for g in groups_by_shard]
    if any(has_group) and not all(has_group):
        mixed = [nm for nm, hg in zip(names, has_group) if not hg]
        errors.append(f"mixed --group-eval: shards {mixed} have no group_records but others do")
    group_present = all(has_group) and len(has_group) > 0

    all_records = [r for recs in recs_by_shard for r in recs]
    all_groups = [g for groups in groups_by_shard for g in groups]

    # ---- (a) coverage + disjointness (on records) ----
    ex_sets = [set(int(r["example"]) for r in recs) for recs in recs_by_shard]
    for i in range(len(ex_sets)):
        for j in range(i + 1, len(ex_sets)):
            ov = ex_sets[i] & ex_sets[j]
            if ov:
                errors.append(f"shards {names[i]} and {names[j]} OVERLAP on docs {sorted(ov)}")
    union = set().union(*ex_sets) if ex_sets else set()
    expected = set(range(expect_docs))
    if expected - union:
        errors.append(f"missing docs (gap): {sorted(expected - union)} covered by no shard "
                      f"(expect {{0..{expect_docs - 1}}})")
    if union - expected:
        errors.append(f"docs outside [0,{expect_docs}): {sorted(union - expected)}")

    # group_records must cover the same docs as records, per shard
    if group_present:
        for nm, recs, groups in zip(names, recs_by_shard, groups_by_shard):
            gex, rex = set(int(g["example"]) for g in groups), set(int(r["example"]) for r in recs)
            if gex != rex:
                errors.append(f"shard {nm}: group_records docs {sorted(gex)} != records docs "
                              f"{sorted(rex)}")

    # ---- (b) identical per-doc counts ----
    rc = _per_doc_counts(all_records)
    if len(set(rc.values())) > 1:
        errors.append(f"per-doc record counts differ across docs: {_count_partition(rc)}")
    rec_per_doc = next(iter(set(rc.values()))) if rc else 0
    grp_per_doc = 0
    if group_present:
        gc = _per_doc_counts(all_groups)
        if len(set(gc.values())) > 1:
            errors.append(f"per-doc group_record counts differ across docs: {_count_partition(gc)}")
        grp_per_doc = next(iter(set(gc.values()))) if gc else 0

    # ---- (c) global key uniqueness ----
    rkeys = [_key(r, RECORD_KEY) for r in all_records]
    if len(set(rkeys)) != len(rkeys):
        errors.append(f"duplicate record keys {RECORD_KEY}: e.g. {_first_dups(rkeys)}")
    if group_present:
        gkeys = [_key(g, GROUP_KEY) for g in all_groups]
        if len(set(gkeys)) != len(gkeys):
            errors.append(f"duplicate group_record keys {GROUP_KEY}: e.g. {_first_dups(gkeys)}")

    # ---- (d) smoke value-exactness (records + group_records) ----
    smoke_lines: List[str] = []
    if smoke_dir is not None:
        try:
            s_rep, s_recs, s_groups = _load_shard(smoke_dir)
        except Exception as e:
            errors.append(f"smoke: {e}")
            s_rep, s_recs, s_groups = None, [], []
        if s_rep is not None:
            if s_rep.get("model") not in models:
                errors.append(f"smoke model {s_rep.get('model')} not among shard models "
                              f"{sorted(str(m) for m in models)}")
            rd = _value_drift(s_recs, all_records, RECORD_KEY, RECORD_PRIMARY)
            smoke_lines.append(_fmt_drift("records", rd, RECORD_PRIMARY))
            if rd["n_joined"] == 0:
                errors.append(f"smoke {os.path.basename(os.path.normpath(smoke_dir))}: no records "
                              f"join the shards on {RECORD_KEY} "
                              f"(smoke docs {sorted(set(int(r['example']) for r in s_recs))})")
            elif not rd["passed"]:
                errors.append(f"smoke records value-mismatch (not exact and median rel drift > "
                              f"{DRIFT_TOL:g} on {RECORD_PRIMARY})")
            elif not rd["all_exact"]:
                warnings.append(f"smoke records: NOT value-exact but median rel drift <= {DRIFT_TOL:g} "
                                f"on {RECORD_PRIMARY} -- accepted (verify the shard capture)")
            if group_present and s_groups:
                gd = _value_drift(s_groups, all_groups, GROUP_KEY, GROUP_PRIMARY)
                smoke_lines.append(_fmt_drift("group_records", gd, GROUP_PRIMARY))
                if gd["n_joined"] == 0:
                    errors.append("smoke: no group_records join the shards")
                elif not gd["passed"]:
                    errors.append(f"smoke group_records value-mismatch (not exact and median rel "
                                  f"drift > {DRIFT_TOL:g} on {GROUP_PRIMARY})")
                elif not gd["all_exact"]:
                    warnings.append(f"smoke group_records: NOT value-exact but within {DRIFT_TOL:g} "
                                    f"median rel drift -- accepted")

    if errors:
        return _abort(errors, warnings)

    # ---- validated: assemble + write (nothing was written before this point) ----
    records_sorted = sorted(all_records, key=lambda r: _key(r, RECORD_KEY))
    groups_sorted = sorted(all_groups, key=lambda g: _key(g, GROUP_KEY)) if group_present else []

    report = copy.deepcopy(reports[0])                         # shard-0's report, retargeted to the merge
    report.pop("doc_offset", None)
    report["examples"] = int(expect_docs)                     # the merged document count ...
    report["n_examples"] = int(expect_docs)                   # ... under both spellings (coherent)
    report["n_instances"] = len(records_sorted)
    report["merged_from"] = list(names)
    blob = rb.assemble_blob(report, records_sorted, groups_sorted, group_eval=group_present)
    out_path = rb.write_output(out, blob, gzip_out)
    open(os.path.join(out, "DONE"), "w").close()
    stale = os.path.join(out, "ckpt_records.pkl")             # a cancelled prior chain may have left one
    if os.path.exists(stale):
        os.remove(stale)

    # ---- summary ----
    print(f"=== merge_shards: {len(shard_dirs)} shard(s) -> {out} ===", flush=True)
    print(f"model: {next(iter(models))}   expect_docs: {expect_docs}", flush=True)
    for nm, recs, groups in zip(names, recs_by_shard, groups_by_shard):
        docs = sorted(set(int(r["example"]) for r in recs))
        print(f"  {nm:32s} docs={docs}  records={len(recs)}  group_records={len(groups)}", flush=True)
    print(f"coverage: {len(union)}/{expect_docs} docs, disjoint OK", flush=True)
    print(f"per-doc counts: records={rec_per_doc}"
          + (f"  group_records={grp_per_doc}" if group_present else "")
          + f"  (identical across all {len(union)} docs)", flush=True)
    for line in smoke_lines:
        print(line, flush=True)
    for w in warnings:
        print(f"WARN: {w}", flush=True)
    print(f"merged: wrote {out_path}", flush=True)
    print(f"  records={len(records_sorted)}"
          + (f"  group_records={len(groups_sorted)}" if group_present else "")
          + f"  n_examples={report['n_examples']}  merged_from={report['merged_from']}", flush=True)
    print("=== MERGE OK ===", flush=True)
    return 0


def _abort(errors, warnings):
    for w in warnings:
        print(f"WARN: {w}", flush=True)
    print(f"MERGE ABORTED: {len(errors)} validation failure(s); wrote nothing.", flush=True)
    for e in errors:
        print(f"  - {e}", flush=True)
    return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="Merge document-sharded measurement captures.")
    ap.add_argument("--out", required=True, help="output dir for the merged heads.json[.gz]")
    ap.add_argument("--shards", nargs="+", required=True, help="shard run dirs (each with a DONE marker)")
    ap.add_argument("--expect-docs", type=int, default=20,
                    help="the union of shard docs must be exactly {0..expect_docs-1}")
    ap.add_argument("--smoke", default=None,
                    help="a 1-doc reference run dir (same model); the shards must reproduce it "
                         "value-exactly")
    ap.add_argument("--gzip", action="store_true", help="write heads.json.gz (recommended)")
    args = ap.parse_args(argv)
    return merge(args.out, args.shards, expect_docs=args.expect_docs,
                 smoke_dir=args.smoke, gzip_out=args.gzip)


if __name__ == "__main__":
    raise SystemExit(main())
