"""Capture (P, V, K) per (layer, head) from a frozen causal LM.

A frozen HF causal LM, eager
attention with ``output_attentions=True`` for the causal probabilities P_ij, and forward
hooks on ``v_proj`` (and ``k_proj``) for the value / key vectors, GQA-expanded to query
heads. The only addition here is the key capture (the leverage selector needs K) and a
helper that turns one query row into an instance ``(p, v)`` (Definition 2.1).

An instance (Definition 2.1, def:instance) is one query position i: the distribution p = P[i, :i+1] over the
causal prefix and the value vectors v = V[:i+1]. mu = sum_j p_j v_j is exactly the dense
attention output O_i. We sample a few rows per head (evenly spaced, context >= min_ctx) to
get many instances cheaply.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

import paths
import torch
from torch import Tensor

WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"   # Salesforce/wikitext revision recorded in RUNS.md


def load_wikitext_chunks(tokenizer, seq_len: int, n: int) -> List[Tensor]:
    """n non-overlapping wikitext-103 chunks of length seq_len (natural prose, not LaTeX)."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test", revision=WIKITEXT_REVISION)
    big = " ".join(t for t in ds["text"] if t and not t.strip().startswith("="))
    ids = tokenizer(big, return_tensors="pt").input_ids[0]
    return [ids[k * seq_len:(k + 1) * seq_len] for k in range(n)
            if (k + 1) * seq_len <= ids.numel()]


def load_diverse_chunks(tokenizer, seq_len: int, n: int, data_dir: Optional[str] = None) -> List[Tensor]:
    """n content-diverse chunks of length seq_len, round-robin across prose / code / multilingual.

    Reads the fixed corpus materialised by ``build_diverse_corpus.py`` (``data/diverse/{prose,code,
    multi}.txt``); chunks each source into seq_len-token blocks and interleaves them, so example i
    has content ``("prose","code","multi")[i % 3]`` in a fixed, reproducible order (the content-diversity run: input
    diversity + input-level CIs). Compute nodes need no internet -- the corpus is on disk.
    """
    import os
    if data_dir is None:
        data_dir = os.path.join(paths.DATA, "diverse")
    per_source: List[List[Tensor]] = []
    for name in ("prose", "code", "multi"):
        path = os.path.join(data_dir, f"{name}.txt")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing: run code/build_diverse_corpus.py to build data/diverse/ "
                                    "(code.txt is not shipped with the release)")
        with open(path) as f:
            ids = tokenizer(f.read(), return_tensors="pt").input_ids[0]
        per_source.append([ids[k * seq_len:(k + 1) * seq_len] for k in range(ids.numel() // seq_len)])
    out: List[Tensor] = []
    r = 0
    while len(out) < n:
        progressed = False
        for src in per_source:
            if r < len(src) and len(out) < n:
                out.append(src[r]); progressed = True
        if not progressed:
            break
        r += 1
    return out


def query_rows(n: int, n_rows: int, min_ctx: int) -> List[int]:
    """Evenly-spaced query positions in [min_ctx, n)."""
    lo = min(min_ctx, max(1, n - 1))
    if n_rows >= n - lo:
        return list(range(lo, n))
    step = max(1, (n - lo) // n_rows)
    return list(range(lo, n, step))[:n_rows]


@torch.no_grad()
def capture_heads(model, ids: Tensor, layers: Tuple[int, ...], *, Hq: int, Hkv: int,
                  hd: int, device: str, want_keys: bool = True
                  ) -> Iterator[Tuple[int, int, Tensor, Tensor, Optional[Tensor]]]:
    """Yield (layer, head, P_head (N,N), V_head (N,d), K_head (N,d)|None) for a frozen LM.

    P from ``output_attentions`` (eager); V, K from v_proj / k_proj hooks, GQA-expanded
    (head h reads kv-head h // (Hq//Hkv)). float32 on capture; the oracle upcasts to float64.
    """
    rep = Hq // Hkv
    vcap: dict = {}
    kcap: dict = {}
    hooks = []
    for li in layers:
        attn = model.model.layers[li].self_attn
        hooks.append(attn.v_proj.register_forward_hook(
            (lambda idx: (lambda m, i, o: vcap.__setitem__(idx, o.detach())))(li)))
        if want_keys:
            hooks.append(attn.k_proj.register_forward_hook(
                (lambda idx: (lambda m, i, o: kcap.__setitem__(idx, o.detach())))(li)))
    try:
        out = model(input_ids=ids.unsqueeze(0).to(device), output_attentions=True, use_cache=False)
        N = ids.numel()
        for li in layers:
            P = out.attentions[li][0].float()                          # (Hq,N,N)
            V = vcap[li][0].float().view(N, Hkv, hd)                   # (N,Hkv,hd)
            K = kcap[li][0].float().view(N, Hkv, hd) if want_keys else None
            for h in range(Hq):
                kv = h // rep
                yield li, h, P[h], V[:, kv, :], (K[:, kv, :] if K is not None else None)
        del out
    finally:
        for h in hooks:
            h.remove()
        if device == "cuda":
            torch.cuda.empty_cache()


def row_instance(P_head: Tensor, V_head: Tensor, i: int,
                 K_head: Optional[Tensor] = None) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """One instance (Definition 2.1) from query row i: (p = P[i,:i+1], v = V[:i+1], k = K[:i+1])."""
    p = P_head[i, : i + 1]
    v = V_head[: i + 1]
    k = K_head[: i + 1] if K_head is not None else None
    return p, v, k


def _is_per_head_rmsnorm(norm, hd: int) -> bool:
    """True iff ``norm`` is Qwen3-style per-head QK-norm: an RMSNorm module over exactly the head
    dimension (weight of shape (hd,), ``variance_epsilon`` present), applied post-reshape -- the ONE
    q/k-normalisation form capture_heads_rows replays (via the module itself, so the f32-internal
    normalise + cast-back + weight-multiply order is the model's own). Full-width norms (OLMo-2:
    weight over Hq*hd, applied pre-reshape) and non-RMSNorm modules are NOT this pattern."""
    if norm is None or not type(norm).__name__.endswith("RMSNorm"):
        return False
    w = getattr(norm, "weight", None)
    return (w is not None and hasattr(norm, "variance_epsilon")
            and tuple(w.shape) == (hd,))


def _refuse_unsupported(model, layers: Tuple[int, ...], N: int) -> None:
    """Loud entry guards for the rows recompute (never silently-wrong data).

    The recompute replays [per-head QK-norm ->] RoPE -> scaled-dot-product -> causal softmax
    from the q/k projections. The only q/k normalisation supported is Qwen3-style per-head
    RMSNorm on BOTH q and k (``_is_per_head_rmsnorm``), replayed via the module's own
    q_norm/k_norm. Anything else between the projections and the softmax is REFUSED with a
    clear error (use capture=dense at small N, or extend capture_heads_rows deliberately --
    with the equality test):
      * q/k normalisation in any other form (e.g. OLMo-2's full-width pre-reshape norm,
        or a q_norm without a matching k_norm);
      * sliding-window attention narrower than the sequence;
      * training mode (dropout would desynchronise the recompute).
    """
    cfg = model.config
    if getattr(cfg, "use_sliding_window", False):
        win = getattr(cfg, "sliding_window", None)
        if win is not None and win < N:
            raise RuntimeError(
                f"capture=rows does not support sliding-window attention (window {win} < N {N}); "
                f"the recomputed rows would silently ignore the window mask.")
    if model.training:
        raise RuntimeError("capture=rows requires model.eval(): dropout would make the "
                           "recomputed rows disagree with the model's own attention.")
    if getattr(cfg, "attention_dropout", 0.0) not in (0.0, None):
        raise RuntimeError("capture=rows refuses attention_dropout != 0 (recompute has no dropout).")
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    for li in layers:
        attn = model.model.layers[li].self_attn
        qn, kn = getattr(attn, "q_norm", None), getattr(attn, "k_norm", None)
        if qn is None and kn is None:
            continue                                           # Qwen2/Llama style: no QK-norm
        if not (_is_per_head_rmsnorm(qn, hd) and _is_per_head_rmsnorm(kn, hd)):
            raise RuntimeError(
                f"capture=rows supports q_norm/k_norm ONLY as Qwen3-style per-head RMSNorm over "
                f"head_dim={hd} on BOTH q and k; layer {li} has q_norm="
                f"{type(qn).__name__ if qn is not None else None}, k_norm="
                f"{type(kn).__name__ if kn is not None else None} -- the recompute would produce "
                f"silently wrong attention. Use capture=dense, or extend capture_heads_rows for "
                f"this family together with the equality test.")


@torch.no_grad()
def capture_heads_rows(model, ids: Tensor, layers: Tuple[int, ...], *, Hq: int, Hkv: int,
                       hd: int, device: str, rows: List[int], want_keys: bool = True
                       ) -> Iterator[Tuple[int, int, Dict[int, Tensor], Tensor, Optional[Tensor]]]:
    """Long-N capture: yield (layer, head, {row i -> p_i (i+1,)}, V_head (N,d), K_head (N,d)|None).

    Memory-safe replacement for ``capture_heads``. The dense path materialises every layer's (Hq, N, N) attention
    (~420 GB at 7B/16k) although each instance uses only the sampled query rows.
    Here the forward runs under the memory-efficient kernel with NO attention output, and
    the sampled rows of P are recomputed exactly as the model computes them:

      * q/k/v projections hooked; q sliced to ``rows`` immediately (O(rows) memory);
      * Qwen3-style per-head QK-norm (q_norm/k_norm RMSNorm over head_dim, guard-verified by
        ``_is_per_head_rmsnorm``) replayed on the head-reshaped q/k via the model's OWN norm
        modules BEFORE RoPE -- exactly the model's order (norm -> transpose -> RoPE); any other
        q/k-normalisation form is refused at entry;
      * RoPE applied via the model's OWN tables -- the (cos, sin) kwarg the model passes to
        every layer, grabbed by a pre-hook (fallback: model.model.rotary_emb) -- and the
        library's own apply_rotary_pos_emb (imported, not reimplemented);
      * p_i = softmax(q_i K[:i+1]^T * scaling) over the causal prefix, softmax in float32,
        then cast through the model dtype: replicates the eager ``output_attentions``
        quantisation so the rows path is bit-comparable to the dense ``capture_heads`` path;
      * the vocabulary head is skipped (base transformer stack only) -- P/V/K unaffected.

    V and K are the raw projection outputs, GQA-expanded exactly as in ``capture_heads``
    (head h reads kv-head h // (Hq//Hkv)); K is pre-norm and pre-RoPE, matching the dense
    path's k_proj hook (leverage-method input). float32 on capture; the oracle upcasts to float64.

    Faithfulness (rows == output_attentions, GQA, RoPE, guards) is asserted by
    tests/test_capture_rows.py; the Qwen3 QK-norm method by tests/test_measure_heads.py.
    Unsupported architectures are refused loudly at entry.
    """
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    N = ids.numel()
    _refuse_unsupported(model, layers, N)
    rep = Hq // Hkv
    rows = list(rows)
    qcap: dict = {}
    kcap: dict = {}
    vcap: dict = {}
    pe: dict = {}
    hooks = []
    rows_cpu = torch.as_tensor(rows, dtype=torch.long)

    def _store(store, idx, slice_rows):
        def hook(m, i, o):
            o = o.detach()
            store[idx] = o[0, rows_cpu.to(o.device), :] if slice_rows else o[0]
        return hook

    def _grab_pe(mod, args, kwargs):
        pe_val = kwargs.get("position_embeddings")
        if pe_val is not None:
            pe["cos"], pe["sin"] = pe_val

    for li in layers:
        attn = model.model.layers[li].self_attn
        hooks.append(attn.q_proj.register_forward_hook(_store(qcap, li, True)))
        hooks.append(attn.k_proj.register_forward_hook(_store(kcap, li, False)))
        hooks.append(attn.v_proj.register_forward_hook(_store(vcap, li, False)))
    hooks.append(model.model.layers[layers[0]].self_attn.register_forward_pre_hook(
        _grab_pe, with_kwargs=True))
    try:
        base = getattr(model, "model", model)                      # skip lm_head: P/V/K unaffected
        base(input_ids=ids.unsqueeze(0).to(device), use_cache=False)
        if "cos" not in pe:                                        # older transformers: compute directly
            pos = torch.arange(N, device=vcap[layers[0]].device).unsqueeze(0)
            pe["cos"], pe["sin"] = model.model.rotary_emb(vcap[layers[0]].unsqueeze(0), pos)
        cos = pe["cos"].float()                                    # (1, N, hd)
        sin = pe["sin"].float()
        rows_dev = rows_cpu.to(cos.device)
        cos_r, sin_r = cos[:, rows_dev, :], sin[:, rows_dev, :]    # (1, R, hd)
        for li in layers:
            attn = model.model.layers[li].self_attn
            scaling = getattr(attn, "scaling", hd ** -0.5)
            model_dtype = vcap[li].dtype
            q_heads = qcap[li].view(len(rows), Hq, hd)                                  # (R,Hq,hd) model dtype
            K_raw = kcap[li].view(N, Hkv, hd)                                           # pre-norm, pre-RoPE
            k_heads = K_raw
            if getattr(attn, "q_norm", None) is not None:      # Qwen3-style per-head QK-norm (entry-
                q_heads = attn.q_norm(q_heads)                 # guard-verified): replay the model's OWN
                k_heads = attn.k_norm(K_raw)                   # norm modules on (...,hd), pre-RoPE
            q = q_heads.transpose(0, 1).unsqueeze(0).float()                            # (1,Hq,R,hd)
            k = k_heads.transpose(0, 1).unsqueeze(0).float()                            # (1,Hkv,N,hd)
            q_rot = apply_rotary_pos_emb(q, q, cos_r, sin_r)[0]                         # rotate at row pos
            k_rot = apply_rotary_pos_emb(k, k, cos, sin)[0]                             # rotate at all pos
            V = vcap[li].float().view(N, Hkv, hd)
            K = K_raw.float() if want_keys else None
            for h in range(Hq):
                kv = h // rep
                P_rows: Dict[int, Tensor] = {}
                for r_idx, i in enumerate(rows):
                    scores = (q_rot[0, h, r_idx] @ k_rot[0, kv, : i + 1].T) * scaling
                    P_rows[i] = torch.softmax(scores.float(), dim=-1).to(model_dtype).float()
                yield li, h, P_rows, V[:, kv, :], (K[:, kv, :] if K is not None else None)
            del qcap[li], kcap[li], vcap[li]                       # free as we go
    finally:
        for h in hooks:
            h.remove()
        if device == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# the selector audit: effective (post-RoPE, post-QK-norm) q & K capture for the Quest selector
# ---------------------------------------------------------------------------


def _refuse_qk_eff_sliding(model, N: int) -> None:
    """capture_qk_eff refuses sliding-window attention narrower than the sequence (mirrors the
    sliding-window guard of ``_refuse_unsupported``): a windowed softmax is not the full-prefix
    distribution the selectors operate over, so the captured q/K would misrepresent the instance.
    QK-norm/RoPE are NOT refused here -- unlike the rows recompute, capture_qk_eff DELEGATES to the
    model's own attention, so per-head norms are handled by the model itself."""
    cfg = model.config
    if getattr(cfg, "use_sliding_window", False):
        win = getattr(cfg, "sliding_window", None)
        if win is not None and win < N:
            raise RuntimeError(
                f"capture_qk_eff does not support sliding-window attention (window {win} < N {N}); "
                f"the recorded q/K would not match a full-prefix softmax instance.")


@torch.no_grad()
def capture_qk_eff(model, ids: Tensor, layers: Tuple[int, ...], *, Hq: int, Hkv: int, hd: int,
                   device: str, rows: List[int]) -> Dict[int, Tuple[Tensor, Tensor, float]]:
    """Capture the EFFECTIVE (post-RoPE, post-QK-norm) query rows and keys the model's attention
    actually consumes, for the selector audit's Quest selector -> {layer: (q_rows (R,Hq,hd) f32, K_eff (N,Hkv,hd)
    f32, scaling)}.

    Mechanism (mirrors ``sparse_attn.patch_eager``'s module-discovery + rebinding, but as a pure
    RECORDER): each modeling module's global ``eager_attention_forward`` is rebound to a wrapper that
    stores ``query[:, :, rows, :]`` (post-RoPE, post-norm, query-head geometry) and ``key`` (post-
    RoPE, post-norm, PRE-repeat_kv kv-head geometry) plus ``scaling`` on CPU, then DELEGATES to the
    saved original function -- ZERO recompute. RoPE and the per-head QK-norm (OLMo-2 full-width pre-
    reshape; Qwen3 per-head-dim post-reshape) are applied by the model before the dispatch, so the
    recorded tensors are exactly the model's own; the original restores in ``finally``. Requires the
    model loaded with ``attn_implementation='eager'`` (so the dispatch falls back to the module-global
    name). Sliding-window < N is refused. Faithfulness (verify_qk_row < 1e-5 vs the dense output-
    attentions row) is pinned by tests/test_audit_selectors.py.
    """
    import sys

    N = ids.numel()
    _refuse_qk_eff_sliding(model, N)
    layerset = set(int(l) for l in layers)
    rows_t = torch.as_tensor(list(rows), dtype=torch.long)
    store: Dict[int, Tuple[Tensor, Tensor, float]] = {}

    modnames = set()
    for attn in (m for m in model.modules()
                 if hasattr(m, "num_key_value_groups") and hasattr(m, "layer_idx")):
        mod = sys.modules.get(type(attn).__module__)
        if mod is not None and hasattr(mod, "eager_attention_forward"):
            modnames.add(mod.__name__)
    if not modnames:
        raise RuntimeError("capture_qk_eff found no modeling module with eager_attention_forward; "
                           "load the model with attn_implementation='eager'.")

    def _make(orig):
        def recorder(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
            li = int(getattr(module, "layer_idx", -1))
            if li in layerset and li not in store:
                q_rows = (query[0].detach()[:, rows_t.to(query.device), :]
                          .transpose(0, 1).float().cpu().contiguous())          # (R,Hq,hd)
                K_eff = key[0].detach().transpose(0, 1).float().cpu().contiguous()  # (N,Hkv,hd)
                store[li] = (q_rows, K_eff, float(scaling))
            return orig(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)
        return recorder

    saved = {}
    try:
        for name in modnames:
            mod = sys.modules[name]
            saved[name] = mod.eager_attention_forward
            mod.eager_attention_forward = _make(saved[name])
        base = getattr(model, "model", model)                    # skip lm_head: q/K unaffected
        base(input_ids=ids.unsqueeze(0).to(device), use_cache=False)
    finally:
        for name, fn in saved.items():
            sys.modules[name].eager_attention_forward = fn
        if device == "cuda":
            torch.cuda.empty_cache()

    missing = layerset - set(store)
    if missing:
        raise RuntimeError(f"capture_qk_eff recorded no eager_attention_forward call for layers "
                           f"{sorted(missing)}; is attn_implementation='eager'?")
    return store


def verify_qk_row(p_dense: Tensor, q_i: Tensor, K_eff: Tensor, i: int, scaling: float,
                  model_dtype) -> float:
    """Max |p_recomputed - p_dense| for one (row i) instance, replicating the eager op order so the
    captured effective q/K reproduce the model's own attention row. ``q_i`` (hd,) is the captured
    post-RoPE/post-norm query; ``K_eff`` (>=i+1, hd) the captured post-RoPE/post-norm kv-head keys;
    ``p_dense`` = P[i, :i+1] from the dense output-attentions path.

    Eager order (Qwen2/Qwen3/OLMo-2/Llama eager_attention_forward; capture_heads_rows precedent lines
    ~224-237): matmul + scaling in the model dtype, softmax in float32, cast back through the model
    dtype. Masked future keys contribute exp(finfo.min)=0, so softmax over [:i+1] equals the model's
    masked full-row softmax -> the recompute matches to model-dtype rounding (< 1e-5 in f32; the
    driver hard-fails at >= 4e-3, safe for bf16)."""
    md = model_dtype
    q = q_i.to(md)
    K = K_eff[:int(i) + 1].to(md)
    scores = torch.matmul(q, K.transpose(-1, -2)) * scaling      # model dtype (eager)
    p = torch.softmax(scores.float(), dim=-1).to(md).float()     # f32 softmax, cast through md
    return float((p - p_dense.float()).abs().max())


__all__ = ["load_wikitext_chunks", "load_diverse_chunks", "query_rows", "capture_heads",
           "capture_heads_rows", "row_instance", "capture_qk_eff", "verify_qk_row"]
