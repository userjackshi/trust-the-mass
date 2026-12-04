"""CPU tests for merge_shards.py -- the document-shard stitcher.

Synthetic shard fixtures (tmp dirs, gzipped heads.json.gz + DONE) with deterministic,
process-independent record values so a "smoke" built with the same value function matches the shards
VALUE-EXACTLY. Covers the happy path (sorted, counts, report fields), each validation gate (overlap /
gap / duplicate-key), the smoke gate (exact PASS + perturbed FAIL), stale-checkpoint cleanup, and
that _value_drift mirrors measure_heads.compute_drift. No model loads, no GPU.
"""

import gzip
import json
import math
import os

import merge_shards as ms
import measure_heads as rb
import jsonio

# small synthetic schema: 2 layers x 2 heads x 1 row x 1 budget = 4 records/doc; group_size 2 ->
# 1 kv-group x 2 members = 4 group_records/doc (symmetric).
LAYERS = (0, 1)
HEADS = (0, 1)
ROWS = (256,)
BUDGETS = (4,)
GROUP_SIZE = 2
FIELD_IDX = {"ES": 1, "es_mass": 2, "kappa": 3, "rho_es": 4,
             "es_shared": 5, "es_shared_over_mass": 6, "group_mass_retained": 7}


def _val(field, e, l, h, r, s):
    """Deterministic float in [0.5, 1.0] from the key + field (never 0 -> es_mass > 0). Uses a fixed
    field->index map (NOT hash()), so a smoke built in the same run reproduces it bit-for-bit."""
    base = ((((e * 131 + l) * 131 + h) * 131 + r) * 131 + s) * 131 + FIELD_IDX[field]
    return round(abs(math.sin(base)) * 0.5 + 0.5, 12)


def _mk_records(examples):
    out = []
    for e in examples:
        for l in LAYERS:
            for h in HEADS:
                for r in ROWS:
                    for s in BUDGETS:
                        rec = {"example": e, "layer": l, "head": h, "row": r, "s": s}
                        for f in ("ES", "es_mass", "kappa", "rho_es"):
                            rec[f] = _val(f, e, l, h, r, s)
                        out.append(rec)
    return out


def _mk_groups(examples):
    out = []
    kv_groups = len(HEADS) // GROUP_SIZE                        # = 1
    for e in examples:
        for l in LAYERS:
            for kv in range(kv_groups):
                for m in range(GROUP_SIZE):
                    head = kv * GROUP_SIZE + m
                    for r in ROWS:
                        for s in BUDGETS:
                            g = {"example": e, "layer": l, "kv_group": kv, "group_size": GROUP_SIZE,
                                 "head": head, "row": r, "s": s}
                            for f in ("es_shared", "es_shared_over_mass", "group_mass_retained"):
                                g[f] = _val(f, e, l, head, r, s)
                            out.append(g)
    return out


def _write_run(d, examples, group=True, report_extra=None, mutate=None):
    """Write a shard/smoke-shaped run dir (gzipped heads.json.gz + DONE). Returns (recs, groups)."""
    os.makedirs(d, exist_ok=True)
    recs = _mk_records(examples)
    groups = _mk_groups(examples) if group else []
    if mutate:
        mutate(recs, groups)
    report = {"model": "Qwen/Qwen3-14B", "seq_len": 4096, "examples": len(examples),
              "content": "prose", "capture": "rows", "layers": list(LAYERS),
              "budgets": list(BUDGETS), "rows_per_head": len(ROWS), "n_instances": len(recs)}
    if report_extra:
        report.update(report_extra)
    blob = {"report": report, "records": recs}
    if group:
        blob["group_records"] = groups
    with gzip.open(os.path.join(d, "heads.json.gz"), "wt") as f:
        json.dump(blob, f, indent=2)
    open(os.path.join(d, "DONE"), "w").close()
    return recs, groups


def _no_output(out):
    return not os.path.exists(os.path.join(out, "heads.json.gz")) \
        and not os.path.exists(os.path.join(out, "heads.json")) \
        and not os.path.exists(os.path.join(out, "DONE"))


# --------------------------------------------------------------------------- happy path


def test_merge_happy_path_sorted_counts_report(tmp_path):
    for k, exs in enumerate(([0, 1], [2, 3], [4, 5])):        # 3 shards x 2 docs -> 6 docs
        _write_run(str(tmp_path / f"shard{k}"), exs)
    out = str(tmp_path / "merged")
    shards = [str(tmp_path / f"shard{k}") for k in range(3)]
    rc = ms.merge(out, shards, expect_docs=6, gzip_out=True)
    assert rc == 0
    assert os.path.exists(os.path.join(out, "heads.json.gz"))
    assert os.path.exists(os.path.join(out, "DONE"))

    blob = jsonio.load_json(os.path.join(out, "heads.json"))
    recs, groups = blob["records"], blob["group_records"]
    assert len(recs) == 6 * 4 and len(groups) == 6 * 4
    # sorted by the key tuple
    rk = [tuple(r[k] for k in ms.RECORD_KEY) for r in recs]
    gk = [tuple(g[k] for k in ms.GROUP_KEY) for g in groups]
    assert rk == sorted(rk) and gk == sorted(gk)
    # coverage + global uniqueness
    assert {r["example"] for r in recs} == set(range(6))
    assert len(set(rk)) == len(rk)
    # report retargeted to the merge
    rep = blob["report"]
    assert rep["examples"] == 6 and rep["n_examples"] == 6 and rep["n_instances"] == 24
    assert rep["merged_from"] == ["shard0", "shard1", "shard2"]
    assert "doc_offset" not in rep
    assert rep["model"] == "Qwen/Qwen3-14B"
    assert rep["n_group_records"] == 24                        # assemble_blob recomputed over the union


def test_merge_records_only_no_group(tmp_path):
    for k, exs in enumerate(([0, 1], [2, 3])):
        _write_run(str(tmp_path / f"shard{k}"), exs, group=False)
    out = str(tmp_path / "merged")
    rc = ms.merge(out, [str(tmp_path / f"shard{k}") for k in range(2)], expect_docs=4, gzip_out=True)
    assert rc == 0
    blob = jsonio.load_json(os.path.join(out, "heads.json"))
    assert "group_records" not in blob and len(blob["records"]) == 4 * 4


# --------------------------------------------------------------------------- validation gates


def test_merge_missing_done_fails(tmp_path):
    _write_run(str(tmp_path / "shard0"), [0, 1])
    _write_run(str(tmp_path / "shard1"), [2, 3])
    os.remove(str(tmp_path / "shard1" / "DONE"))               # incomplete shard
    out = str(tmp_path / "merged")
    rc = ms.merge(out, [str(tmp_path / "shard0"), str(tmp_path / "shard1")], expect_docs=4, gzip_out=True)
    assert rc == 1 and _no_output(out)


def test_merge_overlap_detected(tmp_path, capsys):
    _write_run(str(tmp_path / "shard0"), [0, 1])
    _write_run(str(tmp_path / "shard1"), [1, 2])              # doc 1 in both -> overlap
    out = str(tmp_path / "merged")
    rc = ms.merge(out, [str(tmp_path / "shard0"), str(tmp_path / "shard1")], expect_docs=3, gzip_out=True)
    assert rc == 1 and _no_output(out)
    assert "OVERLAP" in capsys.readouterr().out


def test_merge_gap_detected(tmp_path, capsys):
    _write_run(str(tmp_path / "shard0"), [0, 1])
    _write_run(str(tmp_path / "shard1"), [3, 4])              # doc 2 missing
    out = str(tmp_path / "merged")
    rc = ms.merge(out, [str(tmp_path / "shard0"), str(tmp_path / "shard1")], expect_docs=5, gzip_out=True)
    assert rc == 1 and _no_output(out)
    assert "missing docs" in capsys.readouterr().out


def test_merge_duplicate_key_detected(tmp_path, capsys):
    # duplicate one record key IN EVERY doc so per-doc counts stay equal -> only (c) uniqueness fires
    def dup_each_doc(recs, groups):
        first = {}
        for r in recs:
            first.setdefault(r["example"], r)
        for r in list(first.values()):
            recs.append(dict(r))                              # exact duplicate (example,layer,head,row,s)
    _write_run(str(tmp_path / "shard0"), [0, 1], mutate=dup_each_doc)
    out = str(tmp_path / "merged")
    rc = ms.merge(out, [str(tmp_path / "shard0")], expect_docs=2, gzip_out=True)
    assert rc == 1 and _no_output(out)
    assert "duplicate record keys" in capsys.readouterr().out


def test_merge_per_doc_count_mismatch_detected(tmp_path, capsys):
    # drop a record from doc 3 only -> per-doc counts differ
    def drop_one(recs, groups):
        for i, r in enumerate(recs):
            if r["example"] == 3:
                del recs[i]
                return
    _write_run(str(tmp_path / "shard0"), [0, 1])
    _write_run(str(tmp_path / "shard1"), [2, 3], mutate=drop_one)
    out = str(tmp_path / "merged")
    rc = ms.merge(out, [str(tmp_path / "shard0"), str(tmp_path / "shard1")], expect_docs=4, gzip_out=True)
    assert rc == 1 and _no_output(out)
    assert "per-doc record counts differ" in capsys.readouterr().out


# --------------------------------------------------------------------------- smoke gate


def test_merge_smoke_exact_passes(tmp_path, capsys):
    _write_run(str(tmp_path / "shard0"), [0, 1])
    _write_run(str(tmp_path / "shard1"), [2, 3])
    _write_run(str(tmp_path / "smoke"), [0])                  # doc 0, SAME value function -> exact
    out = str(tmp_path / "merged")
    rc = ms.merge(out, [str(tmp_path / "shard0"), str(tmp_path / "shard1")],
                  expect_docs=4, smoke_dir=str(tmp_path / "smoke"), gzip_out=True)
    assert rc == 0 and os.path.exists(os.path.join(out, "DONE"))
    o = capsys.readouterr().out
    assert "PASS(exact)" in o and "WARN" not in o


def test_merge_smoke_mismatch_fails(tmp_path, capsys):
    _write_run(str(tmp_path / "shard0"), [0, 1])
    _write_run(str(tmp_path / "shard1"), [2, 3])

    def perturb_ES(recs, groups):
        for r in recs:
            r["ES"] = r["ES"] * 1.01                           # 1% > 1e-3 median rel drift
    _write_run(str(tmp_path / "smoke"), [0], mutate=perturb_ES)
    out = str(tmp_path / "merged")
    rc = ms.merge(out, [str(tmp_path / "shard0"), str(tmp_path / "shard1")],
                  expect_docs=4, smoke_dir=str(tmp_path / "smoke"), gzip_out=True)
    assert rc == 1 and _no_output(out)
    assert "value-mismatch" in capsys.readouterr().out


def test_merge_smoke_model_mismatch_fails(tmp_path):
    _write_run(str(tmp_path / "shard0"), [0, 1])
    _write_run(str(tmp_path / "shard1"), [2, 3])
    _write_run(str(tmp_path / "smoke"), [0], report_extra={"model": "other/Model"})
    out = str(tmp_path / "merged")
    rc = ms.merge(out, [str(tmp_path / "shard0"), str(tmp_path / "shard1")],
                  expect_docs=4, smoke_dir=str(tmp_path / "smoke"), gzip_out=True)
    assert rc == 1 and _no_output(out)


# --------------------------------------------------------------------------- stale checkpoint cleanup


def test_merge_removes_stale_checkpoint(tmp_path):
    _write_run(str(tmp_path / "shard0"), [0, 1])
    _write_run(str(tmp_path / "shard1"), [2, 3])
    out = str(tmp_path / "merged")
    os.makedirs(out, exist_ok=True)
    stale = os.path.join(out, "ckpt_records.pkl")
    with open(stale, "wb") as f:
        f.write(b"stale")                                      # left by a cancelled prior chain
    rc = ms.merge(out, [str(tmp_path / "shard0"), str(tmp_path / "shard1")], expect_docs=4, gzip_out=True)
    assert rc == 0
    assert not os.path.exists(stale)                           # removed after a successful write
    assert os.path.exists(os.path.join(out, "heads.json.gz"))


# --------------------------------------------------------------------------- _value_drift mirrors compute_drift


def test_value_drift_mirrors_compute_drift():
    ref = _mk_records([0, 1])
    # exact copy -> both pass, all n_exact full, median 0
    new = [dict(r) for r in ref]
    vd = ms._value_drift(ref, new, ms.RECORD_KEY, ms.RECORD_PRIMARY)
    cd = rb.compute_drift(ref, new)
    assert vd["passed"] and cd["passed"] and vd["all_exact"]
    for f in ("ES", "es_mass", "kappa"):
        assert vd["fields"][f]["n_exact"] == cd["fields"][f]["n_exact_equal"] == vd["n_joined"]
        assert abs(vd["fields"][f]["median_rel"] - cd["fields"][f]["median_rel"]) < 1e-12
    # constant 1% perturbation of ES -> both FAIL on the same primary, identical median rel (0.01)
    new2 = [dict(r) for r in ref]
    for r in new2:
        r["ES"] = r["ES"] * 1.01
    vd2 = ms._value_drift(ref, new2, ms.RECORD_KEY, ms.RECORD_PRIMARY)
    cd2 = rb.compute_drift(ref, new2)
    assert vd2["passed"] == cd2["passed"] == False
    assert abs(vd2["fields"]["ES"]["median_rel"] - cd2["fields"]["ES"]["median_rel"]) < 1e-12
    assert abs(vd2["fields"]["ES"]["median_rel"] - 0.01) < 1e-9
