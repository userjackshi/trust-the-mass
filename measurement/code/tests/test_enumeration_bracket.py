"""CPU tests for enumeration_bracket.py: the top-mass bracket on {kappa(s) <= c0} at deployment budgets.

Covers (1) the identity Phi/p(M_s) === es(M_s) of Lemma 2.1 that DEFINES the surrogate (via metrics,
float64), (2) hand-computed toy-row bracket algebra (coverage, on-event tightness quantiles,
deterministic-inclusion violation counts), (3) the kappahat degenerate-branch convention, (4)
load_instances field derivation incl. the recorded-phi identity residual, (5) determinism of the
cluster bootstrap under the fixed crc32 seed.
"""

import json
import math
import os

import numpy as np
import pytest

from enumeration_bracket import (
    C0_GRID, SEED_NAMESPACE, _boot_coverage_ci, _kappahat, _phi_diag, _seed, bracket_row,
    load_instances, quantile,
)


# --------------------------------------------------------------------------- toy-instance builder
def _mk(layer, head, es_mass, ES, model="M", phi_tail=None):
    """One instance dict shaped like load_instances output (recorded scalars -> derived quantities)."""
    p_s = 1.0                                              # dropped_mass 0 in the toy (retained mass 1)
    kh = _kappahat(es_mass, ES)
    if phi_tail is None:
        surr_rec, phi_res = float("nan"), float("nan")
    else:
        surr_rec = phi_tail / p_s
        surr_rec_es = es_mass if es_mass != 0 else 1e-300
        phi_res = abs(surr_rec - es_mass) / abs(surr_rec_es)
    return {"layer": layer, "head": head, "es_mass": float(es_mass), "ES": float(ES),
            "p_s": p_s, "kappahat": kh, "degenerate": (ES <= 0.0),
            "surr_rec": surr_rec, "phi_res": phi_res, "model": model}


# --------------------------------------------------------------------------- (1) the surrogate identity
def test_headtail_identity_defines_surrogate():
    """Phi/p(M_s) == es(M_s) exactly (Lemma 2.1, lem:identities); this is why the bracket's surrogate value is es_mass."""
    import torch

    from metrics import dropped_mass, es, mean_mu, phi_tail, topmass_subset
    torch.manual_seed(7)
    for _ in range(6):
        N = int(torch.randint(20, 60, (1,)))
        v = torch.randn(N, 8, dtype=torch.float64)
        p = torch.softmax(torch.randn(N, dtype=torch.float64) * 2.5, 0)
        s = 4
        mu = mean_mu(p, v)
        A = topmass_subset(p, s)
        em = es(p, v, A, mu)
        ph = phi_tail(p, v, s, mu)
        p_s = 1.0 - dropped_mass(p, A)
        assert abs(ph / p_s - em) <= 1e-11 * max(em, 1e-12)     # surrogate == es_mass to float64


# --------------------------------------------------------------------------- (2) toy-row algebra
def _toy_cells():
    # 3 (layer,head) cells, 6 instances; ES=1 so kappahat == es_mass
    return (
        [_mk(0, 0, 1.0, 1.0), _mk(0, 0, 1.2, 1.0)]
        + [_mk(0, 1, 1.6, 1.0), _mk(0, 1, 3.0, 1.0)]
        + [_mk(1, 0, 1.0, 1.0), _mk(1, 0, 1.0, 1.0)]
    )


def test_bracket_coverage_and_tightness_c0_1p5():
    insts = _toy_cells()
    phi = _phi_diag(insts)
    r = bracket_row("model", "M", 4, insts, 1.5, pooled=False, nboot=200, phi=phi)
    # covered: kappahat<=1.5 -> {1.0,1.2,1.0,1.0} = 4 of 6
    assert r["n_inst"] == 6 and r["n_clusters"] == 3
    assert abs(r["coverage"] - 4.0 / 6.0) < 1e-12
    assert r["n_event"] == 4
    # on-event kappahat sorted = [1.0,1.0,1.0,1.2]
    assert abs(r["tight_med"] - 1.0) < 1e-12
    assert abs(r["tight_max"] - 1.2) < 1e-12
    assert abs(r["tight_q90"] - quantile([1.0, 1.0, 1.0, 1.2], 0.9)) < 1e-12
    # deterministic inclusion holds (ES<=es_mass<=c0*ES on the event) -> no violations
    assert r["viol_lower"] == 0 and r["viol_upper"] == 0 and r["viol_total"] == 0


def test_bracket_coverage_grid_monotone():
    insts = _toy_cells()
    phi = _phi_diag(insts)
    covs = {c0: bracket_row("model", "M", 4, insts, c0, False, 100, phi)["coverage"] for c0 in
            (1.0 + 1e-9, 1.25, 1.5, 2.0, 3.0)}
    # coverage is nondecreasing in c0 (a larger factor admits a superset)
    seq = [covs[c] for c in (1.0 + 1e-9, 1.25, 1.5, 2.0, 3.0)]
    assert all(a <= b + 1e-12 for a, b in zip(seq, seq[1:]))
    assert abs(covs[1.0 + 1e-9] - 3.0 / 6.0) < 1e-12         # exactly-1.0 kappahat: 3 of 6
    assert abs(covs[3.0] - 1.0) < 1e-12                      # everything within factor 3


def test_bracket_upper_violation_is_caught():
    """If an on-event instance breaks es_mass<=c0*ES (impossible for real kappahat, but a guard),
    viol_upper must count it -- the inclusion check is real, not cosmetic."""
    # hand-forge an instance whose kappahat<=c0 yet es_mass>c0*ES by tweaking ES after the fact
    bad = _mk(0, 0, 1.4, 1.0)          # kappahat=1.4 <= c0=1.5 (on event)
    bad["ES"] = 0.9                    # but es_mass=1.4 > 1.5*0.9=1.35 -> upper break
    r = bracket_row("model", "M", 4, [bad, _mk(0, 0, 1.0, 1.0)], 1.5, False, 50, _phi_diag([bad]))
    assert r["viol_upper"] >= 1 and r["viol_total"] >= 1


# --------------------------------------------------------------------------- (3) kappahat convention
def test_kappahat_degenerate_branch():
    assert _kappahat(0.0, 0.0) == 1.0                        # (B_s=0,Phi=0): covered
    assert math.isinf(_kappahat(0.5, 0.0))                  # ES=0,es_mass>0: excluded (never covered)
    assert abs(_kappahat(1.2, 1.0) - 1.2) < 1e-15
    # a degenerate covered instance never triggers a violation
    r = bracket_row("model", "M", 4, [_mk(0, 0, 0.0, 0.0), _mk(0, 0, 1.0, 1.0)], 1.5, False, 50,
                    _phi_diag([_mk(0, 0, 0.0, 0.0)]))
    assert r["n_event"] == 2 and r["viol_total"] == 0        # kappa:=1 degenerate + kappa=1 both covered


def test_kappahat_inf_never_covered():
    insts = [_mk(0, 0, 1.0, 1.0), _mk(0, 1, 0.5, 0.0)]      # second is kappahat=inf
    r = bracket_row("model", "M", 4, insts, 2.0, False, 50, _phi_diag(insts))
    assert r["coverage"] == 0.5 and r["n_event"] == 1        # inf excluded from the event


# --------------------------------------------------------------------------- (4) load_instances + phi diag
def test_load_instances_and_phi_residual(tmp_path):
    # a tiny heads.json with two s=4 records: one phi-consistent, one phi-broken
    # instance A: es_mass=0.3, ES=0.25 -> kappahat=1.2 ; dropped_mass=0.1 -> p_s=0.9
    #   identity-true phi = p_s*es_mass = 0.27 ; record it faithfully -> phi_res ~ 0
    # instance B: same es/ES but phi recorded 2x too large -> phi_res ~ 1.0 (a break)
    recs = [
        {"s": 4, "layer": 0, "head": 0, "es_mass": 0.3, "ES": 0.25, "dropped_mass": 0.1,
         "phi_tail": 0.9 * 0.3},
        {"s": 4, "layer": 0, "head": 1, "es_mass": 0.3, "ES": 0.25, "dropped_mass": 0.1,
         "phi_tail": 2.0 * 0.9 * 0.3},
        {"s": 8, "layer": 0, "head": 0, "es_mass": 0.1, "ES": 0.1, "dropped_mass": 0.0,
         "phi_tail": 0.1},
    ]
    p = tmp_path / "heads.json"
    p.write_text(json.dumps({"report": {"model": "toy"}, "records": recs}))
    insts = load_instances(str(p), 4)
    assert len(insts) == 2
    a = next(r for r in insts if r["head"] == 0)
    b = next(r for r in insts if r["head"] == 1)
    assert abs(a["kappahat"] - 1.2) < 1e-12
    assert abs(a["p_s"] - 0.9) < 1e-12
    assert a["phi_res"] < 1e-9                               # consistent phi
    assert abs(b["phi_res"] - 1.0) < 1e-9                    # 2x phi -> 100% residual
    diag = _phi_diag(insts)
    assert diag["n_phi_break"] == 1                          # only B breaks the identity
    # s=8 selection is disjoint
    assert len(load_instances(str(p), 8)) == 1


# --------------------------------------------------------------------------- (5) bootstrap determinism
def test_bootstrap_is_deterministic():
    clusters = [np.array([1.0, 1.2]), np.array([1.6, 3.0]), np.array([1.0, 1.0])]
    lo1, hi1 = _boot_coverage_ci(clusters, 1.5, _seed(f"{SEED_NAMESPACE}|cov|x"), 500)
    lo2, hi2 = _boot_coverage_ci(clusters, 1.5, _seed(f"{SEED_NAMESPACE}|cov|x"), 500)
    assert (lo1, hi1) == (lo2, hi2)                          # same seed -> identical CI
    assert 0.0 <= lo1 <= hi1 <= 1.0
    # a different key generally gives a (still valid) different stream
    lo3, hi3 = _boot_coverage_ci(clusters, 1.5, _seed(f"{SEED_NAMESPACE}|cov|y"), 500)
    assert 0.0 <= lo3 <= hi3 <= 1.0


def test_bracket_row_reproducible():
    insts = _toy_cells()
    phi = _phi_diag(insts)
    r1 = bracket_row("model", "M", 4, insts, 1.5, False, 300, phi)
    r2 = bracket_row("model", "M", 4, insts, 1.5, False, 300, phi)
    for k in ("cov_lo", "cov_hi", "tight_med_lo", "tight_med_hi", "coverage", "tight_med"):
        assert r1[k] == r2[k]                                # fully deterministic row


# --------------------------------------------------------------------------- quantile helper
def test_quantile_linear_interp():
    assert abs(quantile([1, 2, 3, 4], 0.5) - 2.5) < 1e-12
    assert abs(quantile([1, 2, 3, 4], 0.9) - 3.7) < 1e-12
    assert abs(quantile([5.0], 0.5) - 5.0) < 1e-12
    assert math.isnan(quantile([], 0.5))
    assert math.isnan(quantile([float("inf"), float("nan")], 0.5))  # non-finite dropped -> empty


def test_c0_grid_registered():
    assert C0_GRID == (1.0 + 1e-9, 1.25, 1.5, 2.0)          # no post-hoc selection
