"""Stdlib guard for analyze_task_contexts.py (the task-structured-context analyzer). No torch/numpy -- runs
anywhere, like the other analysis guards (register of tests/test_ceiling.py / test_document_intervals.py).

Covers: the per-instance reduction (closable / recovery / win recompute); the registered gate
arithmetic AND that the thresholds come from task_context_gates.json (a perturbed tmp copy flips the verdict,
never inlined); the (layer,head)-cluster bootstrap determinism; the three CSV column contracts; and the
transfer of the map (Figure 3): label agreement + rank correlation against the 3-document prose map of record."""

import csv
import json
import math
import os

import pytest

import paths
import analyze_task_contexts as B


# --------------------------------------------------------------------------- fixtures
def _task_records():
    """Two docs x three classes x (2 retrieval + 2 background) rows x 2 layers x 2 heads x 4 budgets.
    head 1 -> low ES (win, needle dropped by mass); head 0 -> high ES (no win, needle kept by mass).
    dropped mass depends only on head, so the task-context cell map is clean (0.15 non-flat / 0.65 flat)."""
    recs = []
    for ex in range(2):
        for cls in ("needle", "multihop", "natqa"):
            for row, rc in ((4095, "retrieval"), (4087, "retrieval"), (256, "background"), (896, "background")):
                for layer in (0, 1):
                    for head in (0, 1):
                        for s in (4, 8, 16, 32):
                            es_mass = 1.0
                            ES = 0.40 if head == 1 else 0.98
                            recs.append({
                                "example": ex, "s": s, "layer": layer, "head": head, "row": row,
                                "es_mass": es_mass, "ES": ES, "es_bal": ES + 0.2 * (es_mass - ES),
                                "dropped_mass": 0.15 + 0.5 * head, "kappa": es_mass / ES,
                                "nonmass_wins": 0.0, "row_class": rc, "ctx_class": cls,
                                "n_needle_keys": 3, "needle_in_mass": (0 if head == 1 else 1),
                                "needle_in_aes": 1,
                            })
    return recs


def _prose_records():
    """The 3-document prose map of record: dm per (layer,head) at s=8 chosen to half-agree with the task-context map."""
    dmmap = {(0, 0): 0.10, (0, 1): 0.50, (1, 0): 0.60, (1, 1): 0.20}
    recs = []
    for (layer, head), dm in dmmap.items():
        for k in range(3):
            recs.append({"example": k, "s": 8, "layer": layer, "head": head, "row": 100,
                         "es_mass": 1.0, "ES": 0.9, "dropped_mass": dm, "kappa": 1.0 / 0.9})
    return recs


def _write_run(tmp_path, name, model, records, content):
    blob = {"report": {"model": model, "content": content}, "records": records}
    p = os.path.join(str(tmp_path), f"{name}.json")
    with open(p, "w") as f:
        json.dump(blob, f)
    return p


# --------------------------------------------------------------------------- (1) instance arithmetic
def test_instance_from_record_arithmetic():
    r = {"s": 8, "layer": 0, "head": 0, "es_mass": 2.0, "ES": 1.0, "es_bal": 1.5,
         "dropped_mass": 0.3, "row_class": "retrieval", "ctx_class": "needle",
         "n_needle_keys": 4, "needle_in_mass": 0, "needle_in_aes": 1}
    i = B.instance_from_record(r)
    assert abs(i["closable"] - 0.5) < 1e-12                    # 1 - 1.0/2.0
    assert abs(i["recovery"] - 0.5) < 1e-12                    # (2-1.5)/(2-1)
    assert i["win"] == 1                                       # 1.0 <= 0.9*2.0
    assert i["row_class"] == "retrieval" and i["ctx_class"] == "needle"
    assert i["needle_in_mass"] == 0 and i["needle_in_aes"] == 1
    # es_mass = 0: closable 0, recovery None (no gap), win 0
    z = B.instance_from_record({"s": 8, "layer": 0, "head": 0, "es_mass": 0.0, "ES": 0.0,
                                "es_bal": 0.0, "dropped_mass": 0.0})
    assert z["closable"] == 0.0 and z["recovery"] is None and z["win"] == 0
    assert z["needle_in_mass"] is None                         # anatomy absent -> None


# --------------------------------------------------------------------------- (2) gate arithmetic + JSON source
def _gate_insts():
    """Four s=8 instances per budget (2 retrieval, 2 background) with hand-known closable/dm/win; the
    same pattern at every budget so each retrieval_closable_share budget row is the same median."""
    out = []
    spec = [  # (layer, head, closable, dm, win, row_class, needle_in_mass)
        (0, 0, 0.06, 0.9, 1, "retrieval", 0),   # drop/keep (in_mass 0, in_aes 1)
        (0, 1, 0.08, 0.1, 0, "retrieval", 1),   # kept by mass
        (1, 0, 0.02, 0.8, 1, "background", None),
        (1, 1, 0.04, 0.2, 0, "background", None),
    ]
    for s in B.BUDGETS:
        for layer, head, clo, dm, win, rc, nmass in spec:
            out.append({"family": "A", "s": s, "layer": layer, "head": head, "closable": clo,
                        "recovery": 0.5, "dropped_mass": dm, "win": win, "row_class": rc,
                        "ctx_class": "needle", "n_needle_keys": (None if nmass is None else 3),
                        "needle_in_mass": nmass, "needle_in_aes": (None if nmass is None else 1)})
    return out


def test_gate_values_and_verdicts_match_hand():
    insts = _gate_insts()
    gates = B.load_gates(B.GATES_PATH)
    rows = B.gate_rows(insts, gates)
    by = {(r["gate"], r["scope"]): r for r in rows}

    g1 = by[("retrieval_closable_share", "s=8")]                                   # pooled median closable = median[.02,.04,.06,.08]
    assert abs(g1["value"] - B.quantile([0.02, 0.04, 0.06, 0.08], 0.5)) < 1e-12
    assert g1["threshold"] == 0.09 and g1["verdict"] == "PASS"

    g2a = by[("retrieval_tail_ratio", "s=8")]                                 # q90(retr)/q90(bg)
    q_r = B.quantile([0.06, 0.08], 0.90)
    q_b = B.quantile([0.02, 0.04], 0.90)
    assert abs(g2a["value"] - q_r / q_b) < 1e-12
    assert g2a["threshold"] == 2.0 and g2a["verdict"] == ("PASS" if q_r / q_b <= 2.0 else "FAIL")

    g2b = by[("needle_dropped_by_mass", "s=8")]                                 # 1 of 2 retrieval rows is drop/keep
    assert abs(g2b["value"] - 0.5) < 1e-12 and g2b["n"] == 2
    assert g2b["threshold"] == 0.05 and g2b["verdict"] == "FAIL"

    g3 = by[("family_auc", "family=A")]                              # dm perfectly separates win -> AUC 1
    assert abs(g3["value"] - 1.0) < 1e-12
    assert g3["threshold"] == 0.70 and g3["verdict"] == "PASS"


def test_gates_loaded_from_json_not_inlined(tmp_path):
    """The verdict tracks the FILE: a perturbed retrieval_closable_share threshold flips PASS -> FAIL without any code
    change (thresholds are read from task_context_gates.json, never inlined)."""
    insts = _gate_insts()
    recorded = B.load_gates(B.GATES_PATH)
    g1 = next(r for r in B.gate_rows(insts, recorded) if r["gate"] == "retrieval_closable_share" and r["scope"] == "s=8")
    assert g1["verdict"] == "PASS"                             # 0.05 <= 0.09
    perturbed = json.loads(json.dumps(recorded))
    perturbed["gates"]["retrieval_closable_share"]["threshold"] = 0.001            # tighten below the observed 0.05
    tmp = os.path.join(str(tmp_path), "task_context_gates.json")
    with open(tmp, "w") as f:
        json.dump(perturbed, f)
    twenty = next(r for r in B.gate_rows(insts, B.load_gates(tmp))
               if r["gate"] == "retrieval_closable_share" and r["scope"] == "s=8")
    assert twenty["threshold"] == 0.001 and twenty["verdict"] == "FAIL"


def test_pass_directions():
    assert B._pass(0.05, 0.09, "<=") == "PASS" and B._pass(0.10, 0.09, "<=") == "FAIL"
    assert B._pass(0.80, 0.70, ">=") == "PASS" and B._pass(0.60, 0.70, ">=") == "FAIL"
    assert B._pass(float("nan"), 0.09, "<=") == "FAIL"        # undefined value never silently passes


# --------------------------------------------------------------------------- (3) build: determinism + contracts
def _build(tmp_path, nboot=200, emit_gates_only=False):
    model = "org/SynthC9"
    taskctx_run = _write_run(tmp_path, "taskctx", model, _task_records(), "taskctx")
    prose_run = _write_run(tmp_path, "prose", model, _prose_records(), "prose")
    return B.build(((model, taskctx_run),), {model: prose_run}, nboot, emit_gates_only)


def test_bootstrap_determinism_byte_identical(tmp_path):
    t1, g1, m1, _meta1, _ = _build(tmp_path)
    t2, g2, m2, _meta2, _ = _build(tmp_path)
    for cols, a, b, tag in ((B.TASK_CONTEXT_COLS, t1, t2, "t"), (B.GATE_COLS, g1, g2, "g"),
                            (B.MAP_COLS, m1, m2, "m")):
        pa = os.path.join(str(tmp_path), f"{tag}a.csv")
        pb = os.path.join(str(tmp_path), f"{tag}b.csv")
        B._write_csv(pa, cols, a)
        B._write_csv(pb, cols, b)
        with open(pa, "rb") as fa, open(pb, "rb") as fb:
            assert fa.read() == fb.read(), tag               # identical CIs -> identical bytes


def test_csv_column_contracts(tmp_path):
    trows, grows, mrows, _meta, _ = _build(tmp_path, nboot=100)
    for cols, rows, n_expect_cols in ((B.TASK_CONTEXT_COLS, trows, 17), (B.GATE_COLS, grows, 6),
                                      (B.MAP_COLS, mrows, 12)):
        out = os.path.join(str(tmp_path), "x.csv")
        B._write_csv(out, cols, rows)
        with open(out) as f:
            rd = list(csv.reader(f))
        assert rd[0] == cols and len(cols) == n_expect_cols
        assert all(len(r) == len(cols) for r in rd[1:])
    # taskctx numeric reload; frac empty for natqa/background (undefined there)
    tp = os.path.join(str(tmp_path), "task.csv")
    B._write_csv(tp, B.TASK_CONTEXT_COLS, trows)
    with open(tp) as f:
        drs = list(csv.DictReader(f))
    for d in drs:
        for c in ("med_closable", "q90_closable", "auc_m", "winrate", "n"):
            float(d[c])
        if d["ctx_class"] == "natqa" or d["row_class"] == "background":
            assert d["frac_needle_drop_oracle_keep"] == ""    # undefined -> empty
    # a needle/retrieval row DOES carry the fraction
    nr = [d for d in drs if d["ctx_class"] == "needle" and d["row_class"] == "retrieval"]
    assert nr and all(d["frac_needle_drop_oracle_keep"] != "" for d in nr)


def test_gate_grid_shape(tmp_path):
    _t, grows, _m, _meta, _ = _build(tmp_path, emit_gates_only=True)
    gates_scopes = {(r["gate"], r["scope"]) for r in grows}
    assert ("retrieval_closable_share", "s=4") in gates_scopes and ("retrieval_closable_share", "s=32") in gates_scopes
    assert ("retrieval_tail_ratio", "s=8") in gates_scopes and ("needle_dropped_by_mass", "s=8") in gates_scopes
    assert ("family_auc", "family=SynthC9") in gates_scopes         # per-family AUC row
    assert all(r["verdict"] in ("PASS", "FAIL") for r in grows)


# --------------------------------------------------------------------------- (4) transfer of the map (Figure 3)
def test_map_label_agreement_and_rank_corr(tmp_path):
    _t, _g, mrows, _meta, _ = _build(tmp_path, nboot=100)
    assert mrows
    # the task-context cell map: dm = 0.15 (head0, non-flat) / 0.65 (head1, flat). the prose map: (0,0)=.1,(0,1)=.5,(1,0)=.6,(1,1)=.2.
    cells = {(r["layer"], r["head"]): r for r in mrows}
    assert cells[(0, 0)]["flat_retr"] == 0 and cells[(0, 1)]["flat_retr"] == 1
    assert cells[(1, 0)]["flat_retr"] == 0 and cells[(1, 1)]["flat_retr"] == 1
    assert cells[(0, 0)]["flat_prose"] == 0 and cells[(0, 1)]["flat_prose"] == 1      # agree
    assert cells[(1, 0)]["flat_prose"] == 1 and cells[(1, 1)]["flat_prose"] == 0      # disagree
    assert cells[(0, 0)]["cell_agree"] == 1 and cells[(1, 0)]["cell_agree"] == 0
    agr = mrows[0]["family_label_agreement"]
    assert abs(agr - 0.5) < 1e-12                              # 2 of 4 cells agree
    assert math.isfinite(mrows[0]["family_spearman_cellorder"])
    assert mrows[0]["family_n_cells"] == 4


def test_map_prose_absent_skips_comparison(tmp_path):
    model = "org/SynthC9"
    taskctx_run = _write_run(tmp_path, "taskctx", model, _task_records(), "taskctx")
    trows, grows, mrows, meta, _ = B.build(((model, taskctx_run),), {}, 100, False)   # no 3-document prose provenance
    assert mrows                                              # per-cell rows still emitted
    assert all(r["med_dm_prose"] is None and r["family_label_agreement"] is None for r in mrows)
    assert grows                                              # gates still computed


# --------------------------------------------------------------------------- (5) provenance guard
def test_provenance_guard():
    assert len(B.PROVENANCE) == 5
    models = [m for m, _ in B.PROVENANCE]
    assert models == ["Qwen/Qwen2.5-1.5B", "meta-llama/Llama-3.2-1B", "Qwen/Qwen3-1.7B",
                      "allenai/OLMo-2-0425-1B", "google/gemma-3-1b-pt"]
    for _m, rel in B.PROVENANCE:
        assert "heads_taskctx_" in rel and not any(ch in rel for ch in "*?[]")   # explicit, never globbed
    # gates JSON exists and carries the three registered gates with literal constants
    g = B.load_gates(B.GATES_PATH)
    assert g["gates"]["retrieval_closable_share"]["threshold"] == 0.09
    assert g["gates"]["retrieval_vs_background"]["threshold_a"] == 2.0 and g["gates"]["retrieval_vs_background"]["threshold_b"] == 0.05
    assert g["gates"]["family_auc"]["threshold"] == 0.70
