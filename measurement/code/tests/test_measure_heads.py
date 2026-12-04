"""CPU tests for the capture-pipeline extensions -- rho_es, --group-eval, --gzip-out,
--dump-manifest and --check-against. Pure synthetic tensors: no model loads, no GPU.

Anchors: the closed form of Example A.1 (p=(.45,.45,.10), v=(-1,1,5), s=2) has ES(2)=9/22 at A_es={0,2}
and A*={0,1}, so rho_es = p({0,2})/p({0,1}) = 0.55/0.90 -- confirmed by brute-force enumeration of
the tiny pool. The shared-KV group math, the MHA identity (es_shared == es_mass), the checkpoint
round-trip (+ old-format compat), the gzip round-trip, the MISOCP dump arrays and the --check-against
drift check are each pinned on hand-built inputs.
"""

import itertools
import json
import math
import pickle

import numpy as np
import torch

import jsonio
import measure_heads as rb
from metrics import es, mean_mu, topmass_subset
from best_subset import OracleConfig, es_oracle, evaluate_instance

torch.manual_seed(0)


def _paper_instance():
    v = torch.tensor([[-1.0], [1.0], [5.0]], dtype=torch.float64)
    p = torch.tensor([0.45, 0.45, 0.10], dtype=torch.float64)
    return p, v


def _brute_es_subset(p, v, s):
    """Brute-force argmin-es subset of size s over ALL keys (only used on tiny pools)."""
    mu = mean_mu(p, v)
    best_e, best_A = float("inf"), None
    for combo in itertools.combinations(range(p.numel()), s):
        A = torch.tensor(combo)
        e = es(p, v, A, mu)
        if e < best_e:
            best_e, best_A = e, A
    return best_e, best_A


# --------------------------------------------------------------------------- rho_es


def test_rho_es_bruteforce_paper_example():
    p, v = _paper_instance()
    rec = evaluate_instance(p, v, 2, OracleConfig())
    _, A_es = _brute_es_subset(p, v, 2)                         # {0,2}
    Astar = topmass_subset(p, 2)                                # {0,1}
    expect = float(p[A_es].sum() / p[Astar].sum())
    assert abs(rec["rho_es"] - expect) < 1e-12
    assert abs(rec["rho_es"] - (0.55 / 0.90)) < 1e-9           # 0.55 = p{0,2}, 0.90 = p{0,1}


def test_rho_es_positive_and_finite_random():
    for _ in range(20):
        N = torch.randint(6, 40, (1,)).item()
        d = torch.randint(1, 8, (1,)).item()
        p = torch.rand(N, dtype=torch.float64); p /= p.sum()
        v = torch.randn(N, d, dtype=torch.float64)
        s = torch.randint(2, min(N - 1, 8), (1,)).item()
        rec = evaluate_instance(p, v, s, OracleConfig(pool_extra=16))
        assert rec["rho_es"] > 0.0 and math.isfinite(rec["rho_es"])


# --------------------------------------------------------------------------- group-eval


def test_group_eval_two_head_handcomputable():
    # Two-head group (rep=2), row i=3 (p len 4), shared 4x2 values. Hand-check es_shared for member 0.
    v = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    p0 = torch.tensor([0.40, 0.30, 0.20, 0.10], dtype=torch.float64)
    p1 = torch.tensor([0.35, 0.25, 0.25, 0.15], dtype=torch.float64)
    row = 3
    recs = rb.group_records_for_group({0: {row: p0}, 1: {row: p1}}, v, [row], [2], 7, 5, 0, 2)
    assert len(recs) == 2                                       # one per member at (row, s=2)
    p_bar = p0 + p1                                             # [0.75,0.55,0.45,0.25] -> top-2 = {0,1}
    A_grp = topmass_subset(p_bar, 2)
    assert sorted(A_grp.tolist()) == [0, 1]
    by_head = {r["head"]: r for r in recs}
    for h, p_h in [(0, p0), (1, p1)]:
        mu_h = mean_mu(p_h, v)
        r = by_head[h]
        assert abs(r["es_shared"] - es(p_h, v, A_grp, mu_h)) < 1e-12       # wired to the shared subset
        assert r["es_shared"] >= 0.0
        assert r["kv_group"] == 0 and r["group_size"] == 2 and r["s"] == 2
        assert r["row"] == row and r["example"] == 7 and r["layer"] == 5
        assert abs(r["group_mass_retained"] - float(p_h[A_grp].sum())) < 1e-12
    # independent hand computation for member 0: mu0=[.4,.3], m_{0,1}=[.3/.7,0] -> es=0.301357...
    assert abs(by_head[0]["es_shared"] - 0.3013570) < 1e-6


def test_mha_rep1_identity():
    # rep=1: A_grp == A*_h so es_shared == es_mass exactly, and the ratio is 1.
    torch.manual_seed(1)
    v = torch.randn(6, 3, dtype=torch.float64)
    p = torch.rand(6, dtype=torch.float64); p /= p.sum()
    row = 5
    for s in (1, 2, 3):
        recs = rb.group_records_for_group({0: {row: p}}, v, [row], [s], 0, 0, 0, 1)
        assert len(recs) == 1
        mu = mean_mu(p, v)
        es_mass = es(p, v, topmass_subset(p, s), mu)
        assert abs(recs[0]["es_shared"] - es_mass) < 1e-12
        assert abs(recs[0]["es_shared_over_mass"] - 1.0) < 1e-12


def test_es_shared_over_mass_sentinel():
    # es_mass_h == 0 when all values identical (mu == v_j, es == 0) -> sentinel -1.0, no NaN/inf.
    v = torch.ones(5, 4, dtype=torch.float64)
    p = torch.tensor([0.30, 0.25, 0.20, 0.15, 0.10], dtype=torch.float64)
    row = 4
    recs = rb.group_records_for_group({0: {row: p}}, v, [row], [2], 0, 0, 0, 1)
    assert recs[0]["es_shared_over_mass"] == -1.0
    assert recs[0]["es_shared"] == 0.0


def test_group_records_schema_and_json_safe():
    torch.manual_seed(2)
    v = torch.randn(8, 3, dtype=torch.float64)
    p0 = torch.rand(8, dtype=torch.float64); p0 /= p0.sum()
    p1 = torch.rand(8, dtype=torch.float64); p1 /= p1.sum()
    row = 7
    recs = rb.group_records_for_group({0: {row: p0}, 1: {row: p1}}, v, [row], [2, 4], 1, 2, 3, 2)
    expect_keys = {"example", "layer", "kv_group", "group_size", "head", "row", "s",
                   "es_shared", "es_shared_over_mass", "group_mass_retained"}
    for r in recs:
        assert set(r.keys()) == expect_keys
        for val in r.values():
            assert isinstance(val, (int, float)) and not isinstance(val, bool)
            assert math.isfinite(val)
    json.dumps(recs)                                            # strict-safe (no NaN/inf)
    assert len(recs) == 2 * 2                                   # 2 budgets x 2 members (both s < row+1)


def test_group_budget_guard_skips_large_s():
    # s >= row+1 must be skipped (mirrors the main path's s < N guard, per test_audit_selectors_high's contract).
    v = torch.randn(4, 2, dtype=torch.float64)
    p = torch.rand(4, dtype=torch.float64); p /= p.sum()
    row = 3                                                     # len 4 -> s=2 kept, s=4/s=8 skipped
    recs = rb.group_records_for_group({0: {row: p}}, v, [row], [2, 4, 8], 0, 0, 0, 1)
    assert {r["s"] for r in recs} == {2}


# --------------------------------------------------------------------------- checkpoint round-trip


def test_checkpoint_roundtrip(tmp_path):
    records = [{"example": 0, "layer": 1, "head": 2, "row": 3, "s": 4, "ES": 0.5}]
    group_records = [{"example": 0, "layer": 1, "kv_group": 0, "group_size": 2, "head": 0,
                      "row": 3, "s": 4, "es_shared": 0.1, "es_shared_over_mass": 0.2,
                      "group_mass_retained": 0.9}]
    group_done = {(0, 1, 0), (0, 1, 1)}
    path = str(tmp_path / "ckpt.pkl")
    rb._dump_ckpt(path, records, group_records, group_done)
    r2, g2, d2 = rb._load_ckpt(path)
    assert r2 == records and g2 == group_records and d2 == group_done


def test_checkpoint_old_format_is_compatible(tmp_path):
    path = str(tmp_path / "old.pkl")
    old_records = [{"example": 0, "layer": 0, "head": 0, "row": 5, "s": 2, "ES": 1.0}]
    with open(path, "wb") as f:
        pickle.dump(old_records, f)                             # legacy: a bare records list
    r2, g2, d2 = rb._load_ckpt(path)
    assert r2 == old_records and g2 == [] and d2 == set()       # loads with empty group state


# --------------------------------------------------------------------------- gzip-out + blob assembly


def test_assemble_blob_off_is_minimal():
    report = {"model": "synthetic"}
    blob = rb.assemble_blob(report, [{"s": 4}], [], group_eval=False)
    assert set(blob.keys()) == {"report", "records"}           # no group-eval keys when it is off
    assert "n_group_records" not in report


def test_assemble_blob_group_eval_adds_keys():
    report = {"model": "synthetic"}
    grecs = [{"s": 2, "es_shared": 0.1}, {"s": 4, "es_shared": 0.2}]
    blob = rb.assemble_blob(report, [], grecs, group_eval=True)
    assert blob["group_records"] == grecs
    assert report["n_group_records"] == 2
    assert report["n_group_records_by_budget"] == {"2": 1, "4": 1}


def test_gzip_out_roundtrips_via_jsonio(tmp_path):
    blob = {"report": {"model": "synthetic"},
            "records": [{"example": 0, "s": 4, "ES": 0.5, "rho_es": 0.6}]}
    path = rb.write_output(str(tmp_path), blob, gzip_out=True)
    assert path.endswith("heads.json.gz")
    loaded = jsonio.load_json(str(tmp_path / "heads.json"))    # jsonio resolves the .gz
    assert loaded == blob


# --------------------------------------------------------------------------- MISOCP dump


def test_dump_instance_arrays(tmp_path):
    torch.manual_seed(3)
    N, d, s = 12, 4, 3
    p = torch.rand(N, dtype=torch.float64); p /= p.sum()
    v = torch.randn(N, d, dtype=torch.float64)
    dd = rb.dump_instance(p, v, s, OracleConfig())
    mu = mean_mu(p, v)
    a_expect = (p.unsqueeze(-1) * (v - mu.unsqueeze(0))).float().numpy()
    assert dd["a"].shape == (N, d) and np.allclose(dd["a"], a_expect, atol=1e-6)
    assert dd["aes"].dtype == np.int32 and dd["aes"].min() >= 0 and dd["aes"].max() < N
    ES, _, _ = es_oracle(p, v, s, mu, OracleConfig())          # es matches an independent recompute
    assert abs(float(dd["es"]) - ES) < 1e-9
    # numpy-only readable npz (no torch, no pickle), including the meta__ json string
    npz = str(tmp_path / "m.npz")
    keyed = {f"e0_l0_h0_r{N - 1}_s{s}__" + k: val for k, val in dd.items()}
    np.savez_compressed(npz, meta__=np.asarray(json.dumps({"model": "x", "instances": {}})), **keyed)
    z = np.load(npz, allow_pickle=False)
    assert np.allclose(z[f"e0_l0_h0_r{N - 1}_s{s}__p"], p.float().numpy(), atol=1e-6)
    assert json.loads(z["meta__"].item())["model"] == "x"


def test_parse_manifest_model_filter(tmp_path):
    # The full_key_solver manifest interleaves all families; _parse_manifest(model=...) must keep exactly the
    # requested model's rows (unfiltered layer indices from a deeper family crash a shallower one,
    # and (example,layer,head,row,s) keys collide across families).
    path = str(tmp_path / "man.csv")
    with open(path, "w", newline="") as f:
        f.write("model,family,example,layer,head,row,s\n"
                "Qwen/Qwen2.5-1.5B,Qwen2.5-1.5B,0,17,2,256,4\n"
                "meta-llama/Llama-3.2-1B,Llama-3.2-1B,0,15,1,256,4\n"
                "meta-llama/Llama-3.2-1B,Llama-3.2-1B,0,17,2,256,4\n")   # same key as the Qwen row
    assert rb._parse_manifest(path, model="meta-llama/Llama-3.2-1B") == [
        (0, 15, 1, 256, 4), (0, 17, 2, 256, 4)]
    assert rb._parse_manifest(path, model="Qwen/Qwen2.5-1.5B") == [(0, 17, 2, 256, 4)]
    assert len(rb._parse_manifest(path)) == 2                   # no filter: cross-family key dedup
    # a manifest WITHOUT a model column keeps all rows regardless of the filter
    nomodel = str(tmp_path / "nomodel.csv")
    with open(nomodel, "w", newline="") as f:
        f.write("example,layer,head,row,s\n0,1,0,256,4\n0,2,0,256,8\n")
    assert len(rb._parse_manifest(nomodel, model="anything")) == 2


# --------------------------------------------------------------------------- check-against drift


def _mk_records(vals):
    """vals: (example,layer,head,row,s,ES,es_mass,kappa) tuples -> measurement-shaped record dicts."""
    return [{"example": e, "layer": l, "head": h, "row": r, "s": s, "ES": ES, "es_mass": em,
             "kappa": ka} for (e, l, h, r, s, ES, em, ka) in vals]


def test_check_against_pass_on_equal():
    recs = _mk_records([(0, 0, 0, 5, 2, 0.5, 0.6, 1.2), (0, 1, 0, 5, 2, 0.3, 0.4, 1.33)])
    res = rb.compute_drift(recs, [dict(r) for r in recs])
    assert res["passed"] and res["n_joined"] == 2
    assert res["fields"]["ES"]["median_rel"] == 0.0
    assert res["fields"]["ES"]["n_exact_equal"] == 2


def test_check_against_fail_on_perturbation():
    com = _mk_records([(0, 0, 0, 5, 2, 0.5, 0.6, 1.2), (0, 1, 0, 5, 2, 0.3, 0.4, 1.33)])
    new = [dict(r) for r in com]
    for r in new:
        r["ES"] = r["ES"] * 1.01                                # 1% > 1e-3 relative drift
    res = rb.compute_drift(com, new)
    assert not res["passed"] and res["fields"]["ES"]["median_rel"] > 1e-3


def test_check_against_intersects_examples_and_fields():
    com = _mk_records([(0, 0, 0, 5, 2, 0.5, 0.6, 1.2)])
    new = _mk_records([(0, 0, 0, 5, 2, 0.5, 0.6, 1.2), (1, 0, 0, 5, 2, 9.9, 9.9, 9.9)])
    for r in new:
        r["rho_es"] = 0.7                                       # extra field only in new -> ignored
    res = rb.compute_drift(com, new)
    assert res["n_joined"] == 1 and res["n_common_examples"] == 1   # example 1 excluded from both
    assert "rho_es" not in res["fields"]                        # not in the reference -> not compared
    assert res["passed"]


# --------------------------------------------------------------------------- Qwen3 per-head QK-norm
# (capture=rows support: _is_per_head_rmsnorm guard + the norm replay in capture_heads_rows)


def _tiny_qwen3_pair():
    """One tiny random Qwen3 (per-head QK-norm architecture), instantiated twice with shared
    weights: eager (dense reference) + sdpa (rows path). Norm weights are randomised away from the
    ones-init so the replay must apply the model's ACTUAL per-head RMSNorm to match."""
    import copy
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3 import Qwen3Config

    cfg = Qwen3Config(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=256, rope_theta=10_000.0, attention_dropout=0.0,
        use_sliding_window=False, tie_word_embeddings=False,
    )
    torch.manual_seed(0)

    def _make(impl):
        m = AutoModelForCausalLM.from_config(copy.deepcopy(cfg),
                                             attn_implementation=impl).float().eval()
        if hasattr(m, "set_attn_implementation"):
            m.set_attn_implementation(impl)
        return m

    m_eager = _make("eager")
    for layer in m_eager.model.layers:                          # non-trivial norm weights
        layer.self_attn.q_norm.weight.data = 0.5 + torch.rand(16)
        layer.self_attn.k_norm.weight.data = 0.5 + torch.rand(16)
    m_sdpa = _make("sdpa")
    m_sdpa.load_state_dict(m_eager.state_dict())
    return m_eager, m_sdpa


def test_qwen3_rmsnorm_hand_semantics():
    # The exact semantics the recompute replays via the module: normalise in f32
    # (x/sqrt(mean(x^2)+eps)), cast back to the INPUT dtype, then weight-multiply.
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    hd = 16
    norm = Qwen3RMSNorm(hd, eps=1e-6)
    torch.manual_seed(4)
    with torch.no_grad():
        norm.weight.copy_(0.5 + torch.rand(hd))
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn(3, 5, hd).to(dtype)
        w = norm.weight.to(dtype)
        xf = x.to(torch.float32)
        hand = w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(dtype)
        got = norm.to(dtype)(x)
        assert got.dtype == dtype
        assert torch.equal(got, hand), f"RMSNorm semantics drifted at {dtype}"
        norm.float()
    # and the guard predicate: per-head shape accepted, everything else rejected
    from capture import _is_per_head_rmsnorm
    assert _is_per_head_rmsnorm(Qwen3RMSNorm(hd, eps=1e-6), hd)
    assert not _is_per_head_rmsnorm(Qwen3RMSNorm(4 * hd, eps=1e-6), hd)   # full-width (OLMo-2 style)
    assert not _is_per_head_rmsnorm(torch.nn.Identity(), hd)              # not an RMSNorm
    assert not _is_per_head_rmsnorm(torch.nn.LayerNorm(hd), hd)           # wrong norm type
    assert not _is_per_head_rmsnorm(None, hd)


def test_qwen3_rows_capture_matches_dense_tiny_f32():
    # THE faithfulness test for the QK-norm replay: on a tiny random Qwen3 (f32) the recomputed
    # rows equal the model's own attention at the test_capture_rows tolerance. The norm
    # is provably non-trivial on this model, so a skipped/misordered replay could not pass.
    from capture import capture_heads, capture_heads_rows
    m_eager, m_sdpa = _tiny_qwen3_pair()
    attn0 = m_eager.model.layers[0].self_attn
    probe = torch.randn(5, 16)
    assert not torch.allclose(attn0.q_norm(probe), probe, atol=1e-3)     # the norm is non-trivial
    torch.manual_seed(1)
    ids = torch.randint(0, 512, (96,))
    ROWS = [8, 33, 57]
    dense = {(li, h): (P, V, K) for li, h, P, V, K in capture_heads(
        m_eager, ids, (0, 1), Hq=4, Hkv=2, hd=16, device="cpu", want_keys=True)}
    n = 0
    for li, h, Pr, V, K in capture_heads_rows(m_sdpa, ids, (0, 1), Hq=4, Hkv=2, hd=16,
                                              device="cpu", rows=ROWS, want_keys=True):
        Pd, Vd, Kd = dense[(li, h)]
        for i in ROWS:
            assert torch.allclose(Pr[i], Pd[i, : i + 1], atol=1e-5, rtol=1e-4), \
                f"QK-norm row mismatch at layer {li} head {h} row {i}"
        assert torch.allclose(Vd, V, atol=1e-5, rtol=1e-4)
        assert torch.allclose(Kd, K, atol=1e-5, rtol=1e-4)      # yielded K stays the RAW projection
        n += 1
    assert n == 2 * 4                                           # 2 layers x 4 heads


def test_qwen3_guard_rejects_non_perhead_norms():
    # The relaxation admits ONLY per-head RMSNorm on BOTH q and k; planted deviations refuse.
    import pytest
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    from capture import capture_heads_rows
    torch.manual_seed(1)
    ids = torch.randint(0, 512, (96,))
    _, m = _tiny_qwen3_pair()
    m.model.layers[1].self_attn.k_norm = torch.nn.Identity()             # not an RMSNorm
    with pytest.raises(RuntimeError, match="k_norm"):
        next(capture_heads_rows(m, ids, (0, 1), Hq=4, Hkv=2, hd=16, device="cpu", rows=[8]))
    _, m2 = _tiny_qwen3_pair()
    m2.model.layers[0].self_attn.q_norm = Qwen3RMSNorm(64, eps=1e-6)     # full-width (OLMo-2 style)
    with pytest.raises(RuntimeError, match="per-head RMSNorm"):
        next(capture_heads_rows(m2, ids, (0, 1), Hq=4, Hkv=2, hd=16, device="cpu", rows=[8]))


def test_qwen3_0p6b_rows_integration():
    # CPU integration on the REAL Qwen3-0.6B checkpoint (skipped when not in the local HF cache):
    # f32, truncated to the first 2 layers (truncation cannot change layer-0/1 attention), rows
    # recompute must match dense output_attentions at the test_capture_rows tolerance. f32 isolates the
    # norm-replay correctness from the (pre-existing, Qwen2-shared) bf16 RoPE/matmul rounding.
    import pytest
    from transformers import AutoModelForCausalLM
    from capture import capture_heads, capture_heads_rows
    try:
        m = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen3-0.6B", dtype=torch.float32, attn_implementation="eager",
            local_files_only=True).eval()
    except Exception as e:                                      # model not cached -> skip, never fail
        pytest.skip(f"Qwen/Qwen3-0.6B not in the local HF cache: {e}")
    del m.model.layers[2:]                                      # 2-layer truncation (speed)
    m.config.num_hidden_layers = 2
    Hq, Hkv, hd = 16, 8, 128
    torch.manual_seed(0)
    ids = torch.randint(0, m.config.vocab_size, (256,))
    ROWS = [100, 255]
    dense = {(li, h): P for li, h, P, V, K in capture_heads(
        m, ids, (0, 1), Hq=Hq, Hkv=Hkv, hd=hd, device="cpu", want_keys=False)}
    if hasattr(m, "set_attn_implementation"):
        m.set_attn_implementation("sdpa")                       # prod kernel for the rows forward
    n = 0
    for li, h, Pr, V, K in capture_heads_rows(m, ids, (0, 1), Hq=Hq, Hkv=Hkv, hd=hd,
                                              device="cpu", rows=ROWS, want_keys=False):
        for i in ROWS:
            assert torch.allclose(Pr[i], dense[(li, h)][i, : i + 1], atol=1e-5, rtol=1e-4), \
                f"0.6B row mismatch at layer {li} head {h} row {i}"
        n += 1
    assert n == 2 * Hq


# --------------------------------------------------------------------------- doc-offset (sharding)
# (select_chunks + apply_doc_offset: run() slices GLOBAL chunks [K, K+N) and tags every record with
# the global index; K=0 stays byte-identical to the pre-sharding driver.)


def _fake_wikitext_loader():
    """Mirror load_wikitext_chunks' chunking: tokenise the whole corpus ONCE (independent of n),
    return chunk k = ids[k*seq_len:(k+1)*seq_len]. Chunk i is therefore identical for any n >= i+1."""
    corpus = torch.arange(2000)

    def loader(tok, seq_len, n):
        return [corpus[k * seq_len:(k + 1) * seq_len] for k in range(n)
                if (k + 1) * seq_len <= corpus.numel()]

    return loader


def test_doc_offset_chunks_identical_and_global_indices():
    loader = _fake_wikitext_loader()
    seq_len, N = 100, 4
    for K in (0, 3, 7):
        sel = rb.select_chunks(loader, None, seq_len, N, K)
        full = loader(None, seq_len, N + K)                    # the full [0, N+K) chunk list
        assert len(sel) == max(0, len(full) - K)
        for j in range(len(sel)):
            assert torch.equal(sel[j], full[K + j])            # chunk at GLOBAL K+j: identical for any K
    # K=0 is byte-for-byte ``loader(tok, seq_len, N)`` (the pre-sharding call)
    z = rb.select_chunks(loader, None, seq_len, N, 0)
    plain = loader(None, seq_len, N)
    assert len(z) == len(plain) and all(torch.equal(a, b) for a, b in zip(z, plain))
    # run() tags shard position j as GLOBAL doc index K+j
    K = 5
    sel = rb.select_chunks(loader, None, seq_len, N, K)
    assert [K + j for j in range(len(sel))] == [5, 6, 7, 8]


def test_doc_offset_report_byte_identical_at_zero():
    base = {"model": "m", "seq_len": 4096, "examples": 4, "content": "prose",
            "capture": "rows", "n_instances": 8}
    records = [{"example": i, "layer": 0, "head": 0, "row": 256, "s": 4, "ES": 0.5 + i}
               for i in range(4)]
    groups = [{"example": i, "layer": 0, "kv_group": 0, "group_size": 5, "head": 0, "row": 256,
               "s": 4, "es_shared": 0.1 * i, "es_shared_over_mass": 1.0, "group_mass_retained": 0.5}
              for i in range(4)]
    # pre-change output path: report -> assemble_blob (no offset applied)
    r_pre = json.loads(json.dumps(base))
    blob_pre = rb.assemble_blob(r_pre, records, groups, group_eval=True)
    # K=0 output path: apply_doc_offset is a NO-OP, then the same assemble_blob
    r_k0 = json.loads(json.dumps(base))
    rb.apply_doc_offset(r_k0, 0, 4)
    blob_k0 = rb.assemble_blob(r_k0, records, groups, group_eval=True)
    assert json.dumps(blob_pre, indent=2) == json.dumps(blob_k0, indent=2)   # serialize both, compare
    assert "doc_offset" not in blob_k0["report"] and "n_examples" not in blob_k0["report"]
    # a shard (K>0) gains the provenance
    r_k4 = json.loads(json.dumps(base))
    rb.apply_doc_offset(r_k4, 4, 4)
    assert r_k4["doc_offset"] == 4 and r_k4["n_examples"] == 4


def test_doc_offset_checkpoint_preserves_global_indices(tmp_path):
    # A K=8 shard mid-run: records / group_records / group_done all carry GLOBAL doc indices, so a
    # resume reconstructs the done-set at global positions and re-runs only the missing GLOBAL units.
    records = [{"example": 8, "layer": 1, "head": 2, "row": 256, "s": 4, "ES": 0.5},
               {"example": 9, "layer": 1, "head": 2, "row": 256, "s": 4, "ES": 0.6}]
    group_records = [{"example": 8, "layer": 1, "kv_group": 0, "group_size": 5, "head": 2,
                      "row": 256, "s": 4, "es_shared": 0.1, "es_shared_over_mass": 1.0,
                      "group_mass_retained": 0.5}]
    group_done = {(8, 1, 0), (9, 1, 0)}
    path = str(tmp_path / "ckpt.pkl")
    rb._dump_ckpt(path, records, group_records, group_done)
    r2, g2, d2 = rb._load_ckpt(path)
    assert r2 == records and g2 == group_records and d2 == group_done      # global indices round-trip
    done = {(r["example"], r["layer"], r["head"]) for r in r2}             # run()'s resume reconstruction
    assert done == {(8, 1, 2), (9, 1, 2)}                                  # GLOBAL, not local (0,1)
    assert all(e >= 8 for (e, _, _) in done) and all(e >= 8 for (e, _, _) in d2)
