"""The prefill probe: the prefill-legal indexer (a per-(layer,head) low-rank q/k scorer).

The probe scores keys from ONLY what is available at prefill -- the effective (post-RoPE,
post-QK-norm) query q_i and key k_j the model's attention actually consumes (exactly the tensors
``capture.capture_qk_eff`` records and ``sparse_attn.sparse_eager_attention_forward`` passes into
``build_selection_mask`` as ``query`` / ``key``), the softmax ``scaling``, and the query/key
positions. It NEVER reads mu (the dense output O_i) or the softmax P, so it is deployable at prefill,
unlike the balancing teacher it is distilled toward.

Per (layer l, query head h) the score of key j for query i is

    score = w_logit * (scaling * <q_i, k_j>)          # the model's own attention logit (rescaled)
          + <U q_i, V k_j> / sqrt(rank)               # a low-rank learned bilinear correction
          + dist_bias[ bucket(i - j) ]                # log2-distance positional bias
          + sink_bias * 1[j < n_sink]                 # attention-sink bias on the first keys

Top-s of ``score`` (over the causal prefix) is the deployed key set; distillation trains it toward
the balancing subset (see probe_train). All params are float32 and the score math runs in float32.

CRITICAL init (do not change without re-reading): a *fresh* probe must reproduce the model's own
attention ranking, so top-s of a fresh probe == top-mass up to softmax monotonicity. That holds iff
  * w_logit = 1              -> the logit term is exactly scaling*<q,k>,
  * V = 0                    -> the bilinear term <Uq, Vk> vanishes (Vk == 0), and
  * dist_bias = sink_bias = 0-> the biases vanish,
so score == scaling*<q,k> exactly at init. U is initialised RANDOM (not zero) precisely so V still
receives gradient: d/dV <Uq, Vk> = (Uq) k^T, which is 0 wherever Uq == 0; U == V == 0 would be a dead
saddle (no learning signal into either factor). Hence U ~ normal(0, hd**-0.5), V = 0.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch import Tensor


class MultiHeadProbe(torch.nn.Module):
    """Per-(layer,head) low-rank q/k scorer distilled to the balancing subset. score = w_logit*(scaling*<q,k>)
    + <Uq, Vk>/sqrt(r) + dist_bias[bucket(i-j)] + sink_bias*(j < n_sink)."""

    def __init__(self, n_layers: int, n_heads: int, head_dim: int, rank: int = 16,
                 n_dist_buckets: int = 20, n_sink: int = 4):
        super().__init__()
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)                              # query heads Hq
        self.head_dim = int(head_dim)
        self.rank = int(rank)
        self.n_dist_buckets = int(n_dist_buckets)
        self.n_sink = int(n_sink)
        L, Hq, hd, r = self.n_layers, self.n_heads, self.head_dim, self.rank
        # w_logit init ONES so the logit term is exactly the model's attention logit at init.
        self.w_logit = torch.nn.Parameter(torch.ones(L, Hq))
        # U random (std = hd**-0.5) so V gets gradient; V zeros so the bilinear vanishes at init.
        self.U = torch.nn.Parameter(torch.randn(L, Hq, r, hd) * (hd ** -0.5))
        self.V = torch.nn.Parameter(torch.zeros(L, Hq, r, hd))
        # positional / sink biases init zero (fresh probe == model logits).
        self.dist_bias = torch.nn.Parameter(torch.zeros(L, Hq, n_dist_buckets))
        self.sink_bias = torch.nn.Parameter(torch.zeros(L, Hq))

    # -- distance bucketing -------------------------------------------------

    def dist_bucket(self, distances: Tensor) -> Tensor:
        """log2 distance bucket: floor(log2(clamp(d,0)+1)) as long, clamped to [0, n_dist_buckets-1].

        Accepts any shape. Negative (future, i<j) distances clamp to bucket 0; callers mask future
        keys anyway, so bucket 0 for them is inert. Bucket edges are exact in float32 at powers of
        two (log2(2)=1, log2(4)=2, ...), so d in {0,1,2,3,4,7,8,...} -> {0,1,1,2,2,3,3,...}."""
        d = distances.clamp_min(0).float()
        b = torch.floor(torch.log2(d + 1.0)).long()
        return b.clamp(0, self.n_dist_buckets - 1)

    # -- full (N x N) score for one layer -----------------------------------

    def score_layer(self, layer_idx: int, q: Tensor, k: Tensor, scaling: float) -> Tensor:
        """Score every (query i, key j) for one layer. q, k are (B, Hq, N, hd) post-RoPE/post-QK-norm
        with the key GQA-expanded to query heads; returns (B, Hq, N, N) float32.

        Distances i-j are taken from arange(N) (i = query index, j = key index); future keys (j > i)
        map to bucket 0 -- callers mask them, so the value there is irrelevant."""
        l = int(layer_idx)
        q = q.float()
        k = k.float()
        B, Hq, N, _ = q.shape
        # model attention logit (rescaled): w_logit * scaling * <q_i, k_j>
        logits = scaling * torch.matmul(q, k.transpose(-2, -1))          # (B,Hq,N,N)
        score = self.w_logit[l].view(1, Hq, 1, 1) * logits
        # low-rank bilinear correction <U q_i, V k_j> / sqrt(rank)
        Uq = torch.einsum("bhnd,hrd->bhnr", q, self.U[l])                # (B,Hq,N,r)
        Vk = torch.einsum("bhmd,hrd->bhmr", k, self.V[l])               # (B,Hq,N,r)
        score = score + torch.einsum("bhnr,bhmr->bhnm", Uq, Vk) / (self.rank ** 0.5)
        # log2-distance positional bias, indexed by bucket(i-j)
        idx = torch.arange(N, device=q.device)
        buckets = self.dist_bucket(idx.view(N, 1) - idx.view(1, N))     # (N,N) long
        score = score + self.dist_bias[l][:, buckets].unsqueeze(0)      # (1,Hq,N,N)
        # attention-sink bias on the first n_sink keys (function of key index j only)
        sink = (idx < self.n_sink).float()                              # (N,) over key j
        score = score + (self.sink_bias[l].view(1, Hq, 1, 1) * sink.view(1, 1, 1, N))
        return score

    # -- sampled-row score (deploy / distil seam) ---------------------------

    def score_rows(self, layer_idx: int, q_rows: Tensor, K: Tensor, scaling: float,
                   row_positions: Tensor) -> Tensor:
        """Score a set of query rows against all keys. Mathematically identical to the corresponding
        rows of ``score_layer`` (a unit test enforces this), but takes the capture-native layout.

        q_rows (R, Hq, hd); K (N, Hq, hd) ALREADY GQA-expanded by the caller (kv-head k serves query
        heads [k*rep, (k+1)*rep), i.e. ``K_eff.repeat_interleave(rep, dim=1)`` -- so query head h reads
        kv-head h // rep); row_positions (R,) long = the absolute query positions i. Returns
        (R, Hq, N) float32. Future keys (j > position) map to bucket 0; callers mask them."""
        l = int(layer_idx)
        q = q_rows.float()                                              # (R,Hq,hd)
        k = K.float()                                                   # (N,Hq,hd)
        R, Hq, _ = q.shape
        N = k.shape[0]
        # model attention logit (rescaled)
        logits = scaling * torch.einsum("rhd,nhd->rhn", q, k)          # (R,Hq,N)
        score = self.w_logit[l].view(1, Hq, 1) * logits
        # low-rank bilinear correction
        Uq = torch.einsum("rhd,hpd->rhp", q, self.U[l])               # (R,Hq,r)
        Vk = torch.einsum("nhd,hpd->nhp", k, self.V[l])               # (N,Hq,r)
        score = score + torch.einsum("rhp,nhp->rhn", Uq, Vk) / (self.rank ** 0.5)
        # log2-distance positional bias: dist = position_i - j
        j = torch.arange(N, device=q.device)
        buckets = self.dist_bucket(row_positions.view(R, 1) - j.view(1, N))  # (R,N) long
        score = score + self.dist_bias[l][:, buckets].permute(1, 0, 2)  # (R,Hq,N)
        # attention-sink bias on the first n_sink keys
        sink = (j < self.n_sink).float()                               # (N,)
        score = score + (self.sink_bias[l].view(1, Hq, 1) * sink.view(1, 1, N))
        return score


# ---------------------------------------------------------------------------
# Persistence (dims live in meta so load needs no external config)
# ---------------------------------------------------------------------------


def save_probe(probe: MultiHeadProbe, path, meta: dict) -> None:
    """Save the probe state plus its architecture dims -> ``{'state': state_dict, 'meta': {...}}``.

    The dims (n_layers, n_heads, head_dim, rank, n_dist_buckets, n_sink) are injected into meta so
    ``load_probe`` can reconstruct the module without any external config."""
    full_meta = {
        **meta,
        "n_layers": probe.n_layers, "n_heads": probe.n_heads, "head_dim": probe.head_dim,
        "rank": probe.rank, "n_dist_buckets": probe.n_dist_buckets, "n_sink": probe.n_sink,
    }
    torch.save({"state": probe.state_dict(), "meta": full_meta}, path)


def load_probe(path, device) -> Tuple[MultiHeadProbe, dict]:
    """Reconstruct a probe from a ``save_probe`` blob -> (probe, meta). The returned probe is on
    ``device``, in eval mode, with requires_grad False (inference / deploy default)."""
    blob = torch.load(path, map_location=device, weights_only=False)  # trusted local checkpoint
    meta = blob["meta"]
    probe = MultiHeadProbe(meta["n_layers"], meta["n_heads"], meta["head_dim"],
                           rank=meta["rank"], n_dist_buckets=meta["n_dist_buckets"],
                           n_sink=meta["n_sink"])
    probe.load_state_dict(blob["state"])
    probe = probe.to(device).eval()
    probe.requires_grad_(False)
    return probe, meta


# ---------------------------------------------------------------------------
# Pure-numpy single-(head,row) reference (the CPU math guard)
# ---------------------------------------------------------------------------


def probe_score_numpy(w_logit: float, U: np.ndarray, V: np.ndarray, dist_bias: np.ndarray,
                      sink_bias: float, q_i: np.ndarray, K: np.ndarray, scaling: float,
                      row_pos: int, n_sink: int) -> np.ndarray:
    """Independent numpy reimplementation of the score for ONE (layer, head) and ONE query row.

    Mirrors ``MultiHeadProbe.score_layer`` / ``score_rows`` for a single head/row so the torch path
    can be cross-checked on CPU (see tests/test_probe_reference_numpy.py). U, V are (r, hd); q_i is
    (hd,); K is (N, hd); dist_bias is (n_buckets,); returns (N,)."""
    N = K.shape[0]
    r = U.shape[0]
    n_buckets = dist_bias.shape[0]
    score = w_logit * (scaling * (K @ q_i))                            # (N,) rescaled logit
    Uq = U @ q_i                                                       # (r,)
    Vk = K @ V.T                                                       # (N,r)
    score = score + (Vk @ Uq) / np.sqrt(r)                            # (N,) bilinear
    j = np.arange(N)
    dist = row_pos - j                                                 # (N,) = i - j
    buckets = np.clip(np.floor(np.log2(np.clip(dist, 0, None) + 1.0)).astype(np.int64),
                      0, n_buckets - 1)
    score = score + dist_bias[buckets]                                # (N,) positional bias
    score = score + sink_bias * (j < n_sink)                          # (N,) sink bias
    return score


__all__ = ["MultiHeadProbe", "save_probe", "load_probe", "probe_score_numpy"]
