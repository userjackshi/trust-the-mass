"""CPU test for the prefill probe analysis verdict (analyze_probe, stdlib-only).

Builds a synthetic ``probe_deploy.json`` with per-document nll planted so the point deltas are exact --
dce(targeted, 8) = -0.10 and dce(probe_targeted, 8) = -0.05, hence frac_gain = 0.5 -- then runs
``analyze_probe.main`` and checks: the deltas, frac_gain, the pre-registered PROBE-GO at the default
gain-share minimum 0.25 / margin 0.002, the flip to PROBE-STOP at threshold 0.6, and that the three CSVs
carry their headers. Pure stdlib (no torch), like the module under test.
"""

import csv
import json
import math

import analyze_probe


def _ce_ppl(nll_sum, ntok):
    ce = nll_sum / ntok
    return {"nll_sum": nll_sum, "n_tokens": ntok, "ppl": math.exp(ce), "ce": ce}


def _synthetic_blob():
    """3 docs x 100 tokens; per-doc nll constant per method so the aggregate CE deltas are exact:
    ce(dense)=0.30, ce(topmass)=0.50, ce(targeted)=0.40, ce(probe_targeted)=0.45."""
    ppl = {
        "dense": {"0": _ce_ppl(90.0, 300)},          # keyed at s=0 like measure_loss
        "topmass": {"8": _ce_ppl(150.0, 300)},
        "targeted": {"8": _ce_ppl(120.0, 300)},
        "probe_targeted": {"8": _ce_ppl(135.0, 300)},
    }
    per_doc = []
    plant = {"dense": (0, 30.0), "topmass": (8, 50.0), "targeted": (8, 40.0),
             "probe_targeted": (8, 45.0)}
    for ex in range(3):
        for method, (s, nll) in plant.items():
            per_doc.append({"example": ex, "arm": method, "s": s, "nll_sum": nll, "n_tokens": 100})
    return {
        "report": {"model": "Qwen/Qwen2.5-1.5B", "seq_len": 2048, "n_examples": 3, "flat_frac": 0.1,
                   "arms": ["dense", "topmass", "targeted", "probe_targeted"]},
        "ppl": ppl, "recon": {}, "per_doc": per_doc, "per_cell": [],
    }


def _write_blob(tmp_path):
    p = tmp_path / "probe_deploy.json"
    with open(p, "w") as f:
        json.dump(_synthetic_blob(), f)
    return p


def _run(tmp_path, gain_share_min, tag):
    dep = _write_blob(tmp_path)
    out_csv = tmp_path / f"probe_{tag}.csv"
    out_ci = tmp_path / f"probe_ci_{tag}.csv"
    out_v = tmp_path / f"probe_verdict_{tag}.csv"
    verdicts = analyze_probe.main([
        "--runs", str(dep), "--out-csv", str(out_csv), "--out-ci-csv", str(out_ci),
        "--out-verdict-csv", str(out_v), "--primary", "Qwen/Qwen2.5-1.5B",
        "--gain-share-min", str(gain_share_min), "--margin", "0.002", "--boot", "500",
    ])
    return verdicts, out_csv, out_ci, out_v


def test_deltas_and_frac_gain_and_go(tmp_path):
    verdicts, out_csv, out_ci, out_v = _run(tmp_path, 0.25, "go")
    assert len(verdicts) == 1
    v = verdicts[0]
    # verdict_row = [family, primary, verdict, dce_pt, dce_lo, dce_hi, dce_tg, frac_gain, ...]
    assert v[0] == "Qwen2.5-1.5B" and v[1] == 1
    assert v[2] == "PROBE-GO"
    assert abs(v[3] - (-0.05)) < 1e-9           # dce(probe_targeted, 8)
    assert abs(v[6] - (-0.10)) < 1e-9           # dce(targeted, 8)
    assert abs(v[7] - 0.5) < 1e-9               # frac_gain = -0.05 / -0.10
    # the bootstrap CI is degenerate (identical docs) -> hi95 == the point delta, clears the margin
    assert v[5] < -0.002

    # CSV headers present
    with open(out_csv) as f:
        assert next(csv.reader(f)) == ["family", "arm", "s", "ce", "ppl", "dce", "frac_gap"]
    with open(out_ci) as f:
        assert next(csv.reader(f)) == ["family", "arm", "s", "dce", "dce_lo95", "dce_hi95"]
    with open(out_v) as f:
        hdr = next(csv.reader(f))
    for col in ["family", "primary", "verdict", "dce_probe_targeted", "dce_lo", "dce_hi",
                "dce_targeted", "frac_gain", "frac_gap_probe_targeted", "frac_gap_targeted",
                "swap_recall", "offline_gate", "reason"]:
        assert col in hdr


def test_stop_when_gain_share_min_high(tmp_path):
    """frac_gain = 0.5 < 0.6 => clause B fails => PROBE-STOP (clause A on the CI still holds)."""
    verdicts, _, _, out_v = _run(tmp_path, 0.6, "stop")
    v = verdicts[0]
    assert v[2] == "PROBE-STOP"
    assert abs(v[7] - 0.5) < 1e-9
    with open(out_v) as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["verdict"] == "PROBE-STOP"
    assert "frac_gain" in rows[0]["reason"]      # the STOP reason names the failing clause


def test_dce_values_in_ci_csv(tmp_path):
    """probe_ci.csv carries the per-method dce and its bootstrap bounds (degenerate here => lo==hi==dce)."""
    _, _, out_ci, _ = _run(tmp_path, 0.25, "ci")
    with open(out_ci) as f:
        rows = list(csv.DictReader(f))
    by = {(r["arm"], r["s"]): r for r in rows}
    assert abs(float(by[("targeted", "8")]["dce"]) - (-0.10)) < 1e-9
    assert abs(float(by[("probe_targeted", "8")]["dce"]) - (-0.05)) < 1e-9
    assert "dense" not in {r["arm"] for r in rows}    # dense is the ceiling, no dce row
