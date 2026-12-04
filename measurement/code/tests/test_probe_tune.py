"""CPU test for the prefill probe calibration selection logic (probe_tune).

Builds tiny fake held-out shards where the geometry is fully planted so the lambda sweep has an exact
answer. Trick: with the probe's bilinear factors zeroed (U=V=0), w_logit=1, and only the log2-distance
bias nonzero, the probe score is ``logit + dist_bias[bucket(i-j)]``, so the deployed score is

    S_lambda = logit + lambda * dist_bias[bucket]

-- a clean per-key linear-in-lambda knob. We place three live keys at distinct distance buckets and a
budget s=1 (single-key selection, es({j}) = ||mu - v_j||), so at lambda=0 the top-mass key is chosen
(ratio 1.0), at lambda=0.25 a key CLOSER to mu is chosen (ratio < 1, the recoverable teacher swap),
and at lambda>=0.75 a key FARTHER from mu is chosen (ratio > 1, overshoot). A second head is left on
the identity (always top-mass) as the 'bad' flat cell the probe-map must exclude.

Asserts: the sweep picks the planted lambda*=0.25, the probe-cell map is exactly the planted good cell,
the check on the disjoint GATE split (probe_tune.heldout_gate_check) returns GO; and a null variant (probe
with no correction -> nothing beats top-mass at any lambda) yields lambda*=null and verdict
PROBE-TUNE-STOP. torch is a hard dep."""

import json
import os

import torch

import probe_tune
from metrics import es as metrics_es, mean_mu
from probe_model import MultiHeadProbe, save_probe

# A grid that straddles the planted crossover (~0.22): 0.2 still picks top-mass, 0.25 fires the swap.
GRID = "0,0.1,0.2,0.25,0.3,0.5,0.75,1.0"

# --- planted geometry (query at pos 15; 3 live keys at distinct log2-distance buckets) -------------
N, HQ, HKV, HD, R, S = 16, 2, 2, 4, 120, 1
KEY0, KEY1, KEY2 = 15, 13, 11                       # dist 0/2/4 -> buckets 0/1/2
LOGIT = {KEY0: 3.0, KEY1: 1.0, KEY2: -4.0}          # lambda=0: argmax is KEY0 == top-mass
VAL = {KEY0: 1.0, KEY1: 0.6, KEY2: 3.0}             # closeness to mu: KEY1 < KEY0 < KEY2
MASS = {KEY0: 0.40, KEY1: 0.10, KEY2: 0.05}         # KEY0 the unique top-mass key
# good-head dist_bias: bucket1 (KEY1) = 9, bucket2 (KEY2) = 17 -> KEY1 wins ~lambda 0.25, KEY2 ~0.75.
GOOD_DIST_BIAS = {1: 9.0, 2: 17.0}


def _make_probe(good: bool) -> MultiHeadProbe:
    """Probe with U=V=0, w_logit=1, sink=0. good=True plants the good head's (head 0) distance bias so
    S_lambda shifts the selection with lambda; good=False leaves every bias 0 (probe == model logit)."""
    probe = MultiHeadProbe(1, HQ, HD, rank=4, n_dist_buckets=6, n_sink=2)
    with torch.no_grad():
        probe.w_logit.fill_(1.0)
        probe.U.zero_()
        probe.V.zero_()
        probe.sink_bias.zero_()
        probe.dist_bias.zero_()
        if good:
            for bucket, val in GOOD_DIST_BIAS.items():
                probe.dist_bias[0, 0, bucket] = val               # head 0 only; head 1 stays identity
    return probe.eval().requires_grad_(False)


def _shard(doc: int) -> dict:
    """One (doc, layer=0) held-out shard with the planted geometry, both heads identical geometry
    (head 0 = good swap-target, head 1 = 'bad'/no-swap). Values/logits live in coordinate 0; q = e0."""
    q_rows = torch.zeros(R, HQ, HD)
    q_rows[:, :, 0] = 1.0                                         # <q, k_j> = K_eff[j,·,0] = logit
    logit_vec = torch.full((N,), -1000.0)                        # suppress all non-live keys
    val_vec = torch.zeros(N)
    mass_vec = torch.full((N,), (1.0 - sum(MASS.values())) / (N - len(MASS)))
    for j in (KEY0, KEY1, KEY2):
        logit_vec[j] = LOGIT[j]
        val_vec[j] = VAL[j]
        mass_vec[j] = MASS[j]
    K_eff = torch.zeros(N, HKV, HD)
    V = torch.zeros(N, HKV, HD)
    for kv in range(HKV):
        K_eff[:, kv, 0] = logit_vec
        V[:, kv, 0] = val_vec
    rows = torch.full((R,), 15, dtype=torch.long)
    P_rows = mass_vec.view(1, 1, N).expand(HQ, R, N).contiguous()
    teacher = torch.zeros(HQ, R, S, dtype=torch.long)
    teacher[0, :, 0] = KEY1                                       # good head: the swap key is recoverable
    teacher[1, :, 0] = KEY0                                       # bad head: teacher == top-mass (no swap)
    topmass = torch.full((HQ, R, S), KEY0, dtype=torch.long)
    es_mass = torch.zeros(HQ, R, dtype=torch.float64)            # es of top-mass key (f64 -> exact ratios)
    p = mass_vec.double()
    for kv in range(HKV):
        vv = V[:, kv, :].double()
        mu = mean_mu(p, vv)
        es_mass[kv, :] = metrics_es(p, vv, torch.tensor([KEY0]), mu)
    return {"example": doc, "layer": 0, "scaling": 1.0, "rows": rows, "q_rows": q_rows,
            "K_eff": K_eff, "V": V, "P_rows": P_rows, "teacher_idx": teacher,
            "topmass_idx": topmass, "es_mass": es_mass}


def _build_run(out: str, good: bool) -> None:
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    for doc in (0, 1, 2, 3):                                      # heldout -> TUNE [0,1] / GATE [2,3]
        torch.save(_shard(doc), os.path.join(out, "data", f"doc{doc:03d}_layer00.pt"))
    meta = {"model": "synthetic/tune-test", "tag": "synthetic",
            "dims": {"L": 1, "Hq": HQ, "Hkv": HKV, "hd": HD, "rep": HQ // HKV},
            "budget_s": S, "heldout_docs": [0, 1, 2, 3], "flat_cells": {"0": [0, 1]}, "scaling": 1.0}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f)
    save_probe(_make_probe(good), os.path.join(out, "probe.pt"), meta={"model": meta["model"]})


def _run(out: str):
    probe_tune.run(out, probe_tune.parse_grid(GRID), min_cell_n=24)
    with open(os.path.join(out, "probe_tune.json")) as f:
        return json.load(f)


def test_sweep_picks_planted_lambda_map_and_gate_go(tmp_path):
    out = str(tmp_path / "good")
    _build_run(out, good=True)
    rep = _run(out)

    # lambda=0 reproduces top-mass exactly (ratio 1.0, no swaps); the good cell dips below 1 once the
    # swap fires (lambda=0.25), and overshoots (ratio > 1) at large lambda (lambda>=0.75).
    assert abs(rep["sweep"]["0"]["tune_flat_median"] - 1.0) < 1e-9
    assert rep["sweep"]["0"]["tune_swap_recall"] == 0.0
    assert rep["sweep"]["0.2"]["tune_flat_median"] >= 1.0         # still below the crossover -> top-mass
    assert rep["sweep"]["0.25"]["tune_flat_median"] < 1.0
    assert rep["sweep"]["0.25"]["tune_swap_recall"] >= 0.05
    assert rep["sweep"]["0.75"]["tune_flat_median"] > 1.0         # overshoot at large lambda

    # the planted answer: lambda*=0.25 (smallest of the tied-mean qualifiers 0.25/0.3/0.5).
    assert rep["lambda_star"] == 0.25
    # the probe-cell map is EXACTLY the planted good cell (head 0); the identity head 1 is excluded.
    assert rep["probe_cells"] == {"0": [0]}
    assert rep["n_probe_cells"] == 1 and rep["n_flat_cells"] == 2
    # the check on the disjoint GATE split returns GO, with enough instances.
    assert rep["gate"]["gate"] == "GO"
    assert rep["gate"]["median_ratio"] < 1.0
    assert rep["gate"]["swap_recall"] >= 0.05
    assert rep["gate"]["n_instances"] >= 200
    assert rep["verdict"] == "PROBE-TUNE-GO"


def test_null_lambda_when_nothing_beats_topmass(tmp_path):
    out = str(tmp_path / "null")
    _build_run(out, good=False)                                   # probe == model logit -> always top-mass
    rep = _run(out)
    # every lambda reproduces top-mass: ratio == 1.0 and swap-recall == 0, so nothing qualifies.
    for lam, d in rep["sweep"].items():
        assert abs(d["tune_flat_median"] - 1.0) < 1e-9
        assert d["tune_swap_recall"] == 0.0
    assert rep["lambda_star"] is None
    assert rep["probe_cells"] == {}
    assert rep["n_probe_cells"] == 0
    assert rep["gate"]["gate"] == "STOP"
    assert rep["verdict"] == "PROBE-TUNE-STOP"
