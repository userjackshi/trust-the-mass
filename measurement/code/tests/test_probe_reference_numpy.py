"""Dependency-light reference check (numpy only) of the prefill probe's score.

This is the CPU math guard for the prefill probe, mirroring tests/test_reference_numpy.py's role for
the measurement oracle: it pins the *torch-free* reference ``probe_model.probe_score_numpy`` against hand
arithmetic, so the torch path (score_layer / score_rows) has an independent golden to check against
in tests/test_probe_model.py. This file imports no torch itself and exercises only the numpy scorer;
the reference is a fresh reimplementation of the score, not a wrapper around the torch code.
"""

import numpy as np

from probe_model import probe_score_numpy


def test_probe_score_numpy_hand_case():
    # r=1, hd=2, N=3, every number explicit; arithmetic checked in the comments below.
    w_logit = 2.0
    U = np.array([[1.0, 0.0]])                    # (r=1, hd=2)
    V = np.array([[0.0, 1.0]])                    # (r=1, hd=2)
    dist_bias = np.array([10.0, 20.0])            # (n_buckets=2,)
    sink_bias = 100.0
    q_i = np.array([1.0, 2.0])                    # (hd=2,)
    K = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # (N=3, hd=2)
    scaling = 0.5
    row_pos, n_sink = 2, 1

    # logit term:   K @ q_i           = [1, 2, 3]
    #               scaling * (·)     = [0.5, 1.0, 1.5]
    #               w_logit * (·)     = [1.0, 2.0, 3.0]
    # bilinear:     Uq = U @ q_i      = [1.0]
    #               Vk = K @ V.T      = [[0], [1], [1]]
    #               (Vk @ Uq)/sqrt(1) = [0.0, 1.0, 1.0]
    #   -> logit+bilinear             = [1.0, 3.0, 4.0]
    # dist bias:    dist = 2 - [0,1,2]= [2, 1, 0]
    #               floor(log2(d+1))  = [1, 1, 0]  (log2(3)=1.58, log2(2)=1, log2(1)=0)
    #               dist_bias[bucket]  = [20, 20, 10]
    #   -> + dist                     = [21.0, 23.0, 14.0]
    # sink:         j<1               = [1, 0, 0] -> +[100, 0, 0]
    #   -> final                      = [121.0, 23.0, 14.0]
    expected = np.array([121.0, 23.0, 14.0])
    got = probe_score_numpy(w_logit, U, V, dist_bias, sink_bias, q_i, K, scaling, row_pos, n_sink)
    assert np.allclose(got, expected, atol=1e-12)


def test_bucket_edges():
    # The log2 bucketing used inside probe_score_numpy (and MultiHeadProbe.dist_bucket):
    # floor(log2(clamp(d,0)+1)), clamped to [0, n_buckets-1].
    d = np.array([0, 1, 2, 3, 4, 7, 8, 1_000_000], dtype=np.float64)
    n_buckets = 20
    cap = n_buckets - 1                                        # 19
    buckets = np.clip(np.floor(np.log2(np.clip(d, 0, None) + 1.0)).astype(np.int64), 0, cap)
    assert buckets.tolist() == [0, 1, 1, 2, 2, 3, 3, cap]


def test_w_logit_only_equals_scaled_logits():
    # U=V=0 and all biases 0 -> the bilinear and bias terms vanish; only w_logit*scaling*(K@q_i)
    # survives, and with w_logit=1 that is exactly scaling*(K@q_i).
    rng = np.random.default_rng(0)
    N, hd, r = 6, 4, 3
    q_i = rng.standard_normal(hd)
    K = rng.standard_normal((N, hd))
    dist_bias = np.zeros(5)
    scaling = 0.317
    got = probe_score_numpy(1.0, np.zeros((r, hd)), np.zeros((r, hd)), dist_bias, 0.0,
                            q_i, K, scaling, row_pos=N - 1, n_sink=0)
    assert np.allclose(got, scaling * (K @ q_i), atol=1e-12)


def test_sink_flag_shifts_only_first_keys():
    # Two calls identical except sink_bias; the difference must be sink_bias on j<n_sink and 0 else.
    rng = np.random.default_rng(1)
    N, hd, r, n_sink = 7, 4, 2, 3
    q_i = rng.standard_normal(hd)
    K = rng.standard_normal((N, hd))
    U = rng.standard_normal((r, hd)); V = rng.standard_normal((r, hd))
    dist_bias = rng.standard_normal(6)
    c, scaling, row_pos = 5.0, 0.5, N - 1
    s0 = probe_score_numpy(1.0, U, V, dist_bias, 0.0, q_i, K, scaling, row_pos, n_sink)
    sc = probe_score_numpy(1.0, U, V, dist_bias, c, q_i, K, scaling, row_pos, n_sink)
    expected = c * (np.arange(N) < n_sink)                     # [c, c, c, 0, 0, 0, 0]
    assert np.allclose(sc - s0, expected, atol=1e-12)
