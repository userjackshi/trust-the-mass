"""Frozen-head forced-weight measurement -- driver.

Measures, across real frozen-transformer heads, the **top-mass gap** kappa(s) = es(A*_s)/ES(s)
and **where a selector other than top-mass wins**, to decide whether top-mass is near-optimal in
practice (§2, "Selection ceiling").

For a frozen causal LM on long inputs it captures (P, V, K) per (layer, head)
(``capture.py``), forms one instance (Definition 2.1) per sampled query row (p = P[i,:i+1],
v = V[:i+1]), and for each budget s runs the ES(s) oracle (``best_subset.py``). It records,
per instance: es(A*), ES, EF, kappa = es(A*)/ES, pi = ES/EF, the free-weight-optimal subset's
renormalized error es_fw (and leverage es_lev if keys captured), the dropped mass, D, sigma,
and the candidate functionals Phi. It then aggregates per budget and emits a verdict.

Verdict (pre-registered, HeadsConfig thresholds; the report's ``call`` codes):
  * TOPMASS-NEAR-OPTIMAL -> p99 kappa <= kappa_hold AND win fraction (instances where a subset other
                than top-mass wins) < nonmass_frac_hold: top-mass is near-optimal on real instances.
  * NONMASS-WINS -> a non-trivial fraction of heads have kappa >> 1 (a subset other than top-mass
                wins): on those heads a cheap selector other than top-mass can beat it.

Caveat: the candidate pool over-estimates ES (it is exact only over the pool, not all N
keys), so kappa_hat <= kappa_true. "kappa large" is robust (top-mass is not near-optimal there);
"kappa ~ 1" is suggestive (raise --pool-extra to stress).

Preempt-safe: checkpoints the per-instance records (one (example,layer,head) unit at a time) to
``<out>/ckpt_records.pkl`` and resumes from it; on SIGUSR1/SIGTERM (sent by a scheduler at a time
limit or preemption, or by hand) it checkpoints and exits 64, and rerunning the same command resumes
from the checkpoint. The final ``<out>/heads.json`` + ``<out>/DONE`` are written only on completion.

Document-shardable: ``--doc-offset K`` processes GLOBAL chunks [K, K+n_examples) instead of
[0, n_examples), tagging every record (and group_records, and the resume checkpoint) with the
global doc index K+i. The corpus is chunked identically regardless of K, so a 20-document capture can
run as N parallel jobs over disjoint doc windows and ``merge_shards.py`` stitches them into one
canonical output. K=0 (the default) is an ordinary non-sharded run.

Run: see measurement/RUNS.md. CPU math is unit-tested in tests/.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import pickle
import signal
from typing import Dict, List

import numpy as np
import torch

import hub
import jsonio
from capture import (capture_heads, capture_heads_rows, load_diverse_chunks,
                     load_wikitext_chunks, query_rows, row_instance)
from config import HeadsConfig
from metrics import es, mean_mu, topmass_subset
from best_subset import OracleConfig, es_oracle, evaluate_instance

CKPT_EVERY = 4                              # checkpoint every N (example,layer,head) units (frequent: preempt-resilient)
EXIT_REQUEUE = 64                           # driver -> caller: "interrupted, rerun to resume"

_STOP = {"flag": False}


def _request_stop(signum, frame):           # SIGUSR1/SIGTERM from a scheduler time-limit/preemption signal
    _STOP["flag"] = True


def _parse_layers(spec: str, n_layers: int):
    if spec == "all":
        layers = tuple(range(n_layers))
    elif "," in spec:
        layers = tuple(int(x) for x in spec.split(","))
    elif "-" in spec:
        a, b = (int(x) for x in spec.split("-"))
        layers = tuple(range(a, b))
    else:
        layers = (int(spec),)
    return tuple(l for l in layers if l < n_layers)


def _quantiles(xs: List[float]) -> Dict[str, float]:
    """mean / median / p90 / p99 / max / n over finite values."""
    t = torch.tensor([x for x in xs if math.isfinite(x)], dtype=torch.float64)
    if t.numel() == 0:
        return {"mean": float("nan"), "median": float("nan"), "p90": float("nan"),
                "p99": float("nan"), "max": float("nan"), "n": 0}
    return {"mean": float(t.mean()), "median": float(t.median()),
            "p90": float(t.quantile(0.90)), "p99": float(t.quantile(0.99)),
            "max": float(t.max()), "n": int(t.numel())}


def _spearman(a: List[float], b: List[float]) -> float:
    """Spearman rank correlation over jointly-finite pairs (for Phi vs kappa / Phi vs ES)."""
    pairs = [(x, y) for x, y in zip(a, b) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 3:
        return float("nan")
    x = torch.tensor([p[0] for p in pairs], dtype=torch.float64)
    y = torch.tensor([p[1] for p in pairs], dtype=torch.float64)
    rx = x.argsort().argsort().double()
    ry = y.argsort().argsort().double()
    rx -= rx.mean(); ry -= ry.mean()
    den = (rx.norm() * ry.norm()).clamp_min(1e-30)
    return float((rx @ ry) / den)


# ---------------------------------------------------------------------------
# Extension helpers (rho_es itself lives in best_subset). These support --group-eval,
# --gzip-out, --dump-manifest and --check-against and are deliberately small pure
# functions so tests/test_measure_heads.py exercises them on synthetic tensors (no GPU).
# ---------------------------------------------------------------------------


def group_records_for_group(pmap, V, rows, budgets, example, layer, kv_group, group_size):
    """Shared-KV-group forced-weight records for one (example, layer, kv-group).

    ``pmap`` = {head -> {row -> p_row (float tensor, len row+1)}} over the ``group_size`` query heads
    of the group; ``V`` (N,d) is the group's shared value matrix. For each (row, s < row+1): p_bar =
    sum of the members' rows and A_grp = top-s of p_bar (the SAME topmass_subset used for A* on the
    main path, so reruns are byte-identical). Every member h then reports the forced-weight error of
    the SHARED subset A_grp under its own (p_h, mu_h) -- ``es_shared`` -- plus its own top-mass error
    for the ratio. MHA (group_size == 1) -> A_grp == A*_h, so es_shared == es_mass exactly. All float64
    via metrics (no new math); outputs are strictly finite (sentinel -1.0 when es_mass_h <= 0)."""
    members = sorted(pmap.keys())
    Vd = V.double()
    out = []
    for i in rows:
        p_members = [pmap[h][i].double() for h in members]
        n_i = p_members[0].numel()
        v_i = Vd[: i + 1]
        p_bar = torch.stack(p_members, 0).sum(0)               # (row+1,) shared group mass
        for s in budgets:
            if s >= n_i:                                       # mirror the main path's s < N guard
                continue
            A_grp = topmass_subset(p_bar, s)                   # one shared selection for the group
            for h, p_h in zip(members, p_members):
                mu_h = mean_mu(p_h, v_i)
                es_mass_h = es(p_h, v_i, topmass_subset(p_h, s), mu_h)
                es_shared = es(p_h, v_i, A_grp, mu_h)
                esom = (es_shared / es_mass_h) if es_mass_h > 0 else -1.0
                out.append({
                    "example": int(example), "layer": int(layer), "kv_group": int(kv_group),
                    "group_size": int(group_size), "head": int(h), "row": int(i), "s": int(s),
                    "es_shared": float(es_shared),
                    "es_shared_over_mass": float(esom),
                    "group_mass_retained": float(p_h[A_grp].sum()),
                })
    return out


def _dump_ckpt(path, records, group_records, group_done):
    """Atomically checkpoint the driver state as a dict: records + group_records + the list of
    emitted (example,layer,kv) group keys. _load_ckpt also accepts a bare records list (it resumes
    with empty group state)."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({"records": records, "group_records": group_records,
                     "group_done": [list(k) for k in group_done]}, f)
    os.replace(tmp, path)                                      # atomic


def _load_ckpt(path):
    """(records, group_records, group_done) from a checkpoint. A bare records list loads with empty
    group state."""
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, list):                                 # a bare records list
        return obj, [], set()
    return (obj["records"], obj.get("group_records", []),
            set(tuple(k) for k in obj.get("group_done", [])))


def assemble_blob(report, records, group_records, group_eval):
    """The final JSON blob. With group_eval OFF it is exactly {"report", "records"}. With it ON, a
    top-level "group_records" is added and ``report`` gains the group-record counts (report is mutated
    only in that case)."""
    blob = {"report": report, "records": records}
    if group_eval:
        report["n_group_records"] = len(group_records)
        report["n_group_records_by_budget"] = {
            str(s): sum(1 for g in group_records if g["s"] == s)
            for s in sorted({g["s"] for g in group_records})}
        blob["group_records"] = group_records
    return blob


def write_output(out, blob, gzip_out):
    """Write ``blob`` to <out>/heads.json (or heads.json.gz when gzip_out). Returns the path."""
    os.makedirs(out, exist_ok=True)
    if gzip_out:
        path = os.path.join(out, "heads.json.gz")
        with gzip.open(path, "wt") as f:
            json.dump(blob, f, indent=2)
    else:
        path = os.path.join(out, "heads.json")
        with open(path, "w") as f:
            json.dump(blob, f, indent=2)
    return path


def dump_instance(p, v, s, oracle):
    """Forward-only MISOCP arrays for one instance (pure/CPU) -> {p, a, mu, aes, es} numpy arrays.
    a = p[:,None]*(v - mu[None,:]) (float64 math, stored fp32); es_oracle -> (ES_pool, A_es)."""
    p = p.double(); v = v.double()
    mu = mean_mu(p, v)
    a = p.unsqueeze(-1) * (v - mu.unsqueeze(0))                # float64
    ES, A_es, _ = es_oracle(p, v, int(s), mu, oracle)
    return {
        "p": p.to(torch.float32).cpu().numpy(),
        "a": a.to(torch.float32).cpu().numpy(),
        "mu": mu.to(torch.float32).cpu().numpy(),
        "aes": A_es.to(torch.int32).cpu().numpy(),
        "es": np.asarray(float(ES), dtype=np.float64),
    }


_DRIFT_KEYS = ("example", "layer", "head", "row", "s")


def _median_p95(xs):
    if not xs:
        return float("inf"), float("inf")
    t = torch.tensor(xs, dtype=torch.float64)
    return float(t.median()), float(t.quantile(0.95))


def compute_drift(ref_records, new_records, primary=("ES", "es_mass")):
    """Join the reference records (``ref_records``) and the new records on
    (example,layer,head,row,s), restricted to examples present in BOTH, over the INTERSECTION of numeric
    field names. Returns {n_joined, n_common_examples, fields, passed}; ``fields[f]`` = {n_exact_equal,
    median_rel, p95_rel} with rel = |new - ref| / max(|ref|, 1e-12) over jointly-finite pairs. PASS iff
    median rel drift <= 1e-3 on every ``primary`` field (ES and es_mass)."""
    common_ex = {r["example"] for r in ref_records} & {r["example"] for r in new_records}

    def _index(recs):
        d = {}
        for r in recs:
            if r["example"] in common_ex:
                d[tuple(r[k] for k in _DRIFT_KEYS)] = r
        return d

    ci, ni = _index(ref_records), _index(new_records)
    joined = sorted(set(ci) & set(ni))

    def _numfields(r):
        return {k for k, x in r.items() if isinstance(x, (int, float)) and not isinstance(x, bool)}

    common = (_numfields(ci[joined[0]]) & _numfields(ni[joined[0]])) if joined else set()
    fields = {}
    for f in sorted(common):
        n_exact, drifts = 0, []
        for key in joined:
            a, b = ni[key][f], ci[key][f]                      # new, reference
            if a == b:
                n_exact += 1
            if math.isfinite(a) and math.isfinite(b):
                drifts.append(abs(a - b) / max(abs(b), 1e-12))
        med, p95 = _median_p95(drifts)
        fields[f] = {"n_exact_equal": n_exact, "median_rel": med, "p95_rel": p95}
    passed = bool(joined) and all(
        fields.get(f, {}).get("median_rel", float("inf")) <= 1e-3 for f in primary)
    return {"n_joined": len(joined), "n_common_examples": len(common_ex),
            "fields": fields, "passed": passed}


def report_check_against(new_path, ref_path):
    """CLI/importable: load both measurement JSONs via jsonio, compute_drift, print the PASS/FAIL summary.
    Returns True on PASS. Used after a short run to confirm the shared math matches a reference run."""
    com = jsonio.load_json(ref_path)
    new = jsonio.load_json(new_path)
    res = compute_drift(com["records"], new["records"])
    print(f"[check-against] {new_path} vs {ref_path}: joined {res['n_joined']} records "
          f"over {res['n_common_examples']} common example(s)", flush=True)
    for f in ("ES", "es_mass", "kappa"):
        st = res["fields"].get(f)
        if st is not None:
            print(f"  {f:8s} n_exact={st['n_exact_equal']}/{res['n_joined']}  "
                  f"median_rel={st['median_rel']:.3e}  p95_rel={st['p95_rel']:.3e}", flush=True)
    print(f"[check-against] {'PASS' if res['passed'] else 'FAIL'} "
          f"(median rel drift <= 1e-3 on ES and es_mass)", flush=True)
    return res["passed"]


def _parse_manifest(path, model=None):
    """Parse the MISOCP manifest CSV -> sorted-unique list of (example,layer,head,row,s) int tuples.
    The header must contain at least example,layer,head,row,s (extra columns are ignored). When
    ``model`` is given and the CSV has a ``model`` column, only that model's rows are kept: the full_key_solver
    manifest interleaves all families, and rows from a deeper family crash a shallower one at
    ``model.model.layers[li]`` (and the (example,layer,head,row,s) key is NOT unique across
    families, so an unfiltered parse also silently drops colliding instances)."""
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if model is not None and r.get("model", model) != model:
                continue
            out.append(tuple(int(float(r[k])) for k in _DRIFT_KEYS))
    return sorted(set(out))


def run_dump(cfg: HeadsConfig, manifest_path: str, dump_dir: str):
    """--dump-manifest mode (input to the MISOCP solver, full_key_solver.py): a fast forward-only pass
    that reconstructs ONLY the manifest instances -- exactly as the main path (same chunks, rows, bf16
    capture, float64 conversion) -- and dumps their MISOCP arrays to <dump_dir>/<sanitized_model>.npz
    (numpy-readable, no torch). All non-manifest instances and all oracle work beyond the listed (row,s)
    are skipped."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    man = _parse_manifest(manifest_path, model=cfg.model)
    if not man:
        raise RuntimeError(f"no manifest rows for model={cfg.model!r} in {manifest_path}")
    by_ex: Dict[int, Dict] = {}
    for (ex, li, h, i, s) in man:
        by_ex.setdefault(ex, {}).setdefault((li, h, i), set()).add(s)

    dev = hub.device()
    mc = AutoConfig.from_pretrained(cfg.model, **hub.rev())
    Hq, Hkv = mc.num_attention_heads, mc.num_key_value_heads
    hd = getattr(mc, "head_dim", mc.hidden_size // Hq)
    tok = AutoTokenizer.from_pretrained(cfg.model, **hub.rev())
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, **hub.rev(), dtype=torch.bfloat16,
        attn_implementation=("eager" if cfg.capture == "dense" else "sdpa")).to(dev).eval()
    loader = load_diverse_chunks if cfg.content == "diverse" else load_wikitext_chunks
    seqs = loader(tok, cfg.seq_len, max(by_ex) + 1)
    print(f"=== measurement dump {cfg.model}: {len(man)} manifest instances over {len(by_ex)} example(s), "
          f"Hq={Hq} Hkv={Hkv} hd={hd}, capture={cfg.capture}, "
          f"job={os.environ.get('SLURM_JOB_ID','NA')} ===", flush=True)

    arrays: Dict[str, np.ndarray] = {}
    meta = {"model": cfg.model, "instances": {}}
    for ex in sorted(by_ex):
        if ex >= len(seqs):
            print(f"  dump: example {ex} beyond {len(seqs)} available chunks; skipping", flush=True)
            continue
        ids = seqs[ex]
        N = ids.numel()
        want = {k: v for k, v in by_ex[ex].items() if k[2] < N}    # drop rows past this chunk
        layers = tuple(sorted({li for (li, _, _) in want}))
        rows_needed = sorted({i for (_, _, i) in want})
        if not layers:
            continue
        if cfg.capture == "rows":
            head_iter = capture_heads_rows(model, ids, layers, Hq=Hq, Hkv=Hkv, hd=hd,
                                           device=dev, rows=rows_needed, want_keys=False)
        else:
            head_iter = capture_heads(model, ids, layers, Hq=Hq, Hkv=Hkv, hd=hd,
                                      device=dev, want_keys=False)
        for li, h, P, V, K in head_iter:
            for (mli, mh, i), sset in want.items():
                if mli != li or mh != h:
                    continue
                if cfg.capture == "rows":
                    p_i, v_i = P[i], V[: i + 1]
                else:
                    p_i, v_i, _ = row_instance(P, V, i, None)
                for s in sorted(sset):
                    key = f"e{ex}_l{li}_h{h}_r{i}_s{s}"
                    for suff, arr in dump_instance(p_i.cpu(), v_i.cpu(), s, cfg.oracle).items():
                        arrays[f"{key}__{suff}"] = arr
                    meta["instances"][key] = [int(p_i.numel()), int(v_i.shape[-1])]
        print(f"  dump: example {ex} done ({len(meta['instances'])} instances total)", flush=True)

    os.makedirs(dump_dir, exist_ok=True)
    arrays["meta__"] = np.asarray(json.dumps(meta))           # numpy-readable json string (.item())
    out_npz = os.path.join(dump_dir, cfg.model.replace("/", "_") + ".npz")
    np.savez_compressed(out_npz, **arrays)
    print(f"wrote {out_npz}  ({len(meta['instances'])} instances)", flush=True)
    return 0


def select_chunks(loader, tok, seq_len: int, n_examples: int, doc_offset: int):
    """The shard's chunks: GLOBAL chunks [doc_offset, doc_offset + n_examples).

    The corpus is chunked EXACTLY as at doc_offset=0 -- the loaders tokenise the whole corpus and
    return chunk k = ids[k*seq_len:(k+1)*seq_len] (wikitext) or the fixed round-robin (diverse), so
    chunk i is identical no matter how many chunks are requested; slicing at SELECTION time is
    therefore exact. We ask the loader for the first doc_offset + n_examples chunks and drop the
    leading doc_offset, so the returned list is the shard's chunks and its position j maps to the
    GLOBAL doc index doc_offset + j. At doc_offset=0 this is exactly ``loader(tok, seq_len,
    n_examples)``."""
    seqs_all = loader(tok, seq_len, n_examples + doc_offset)
    return seqs_all[doc_offset:]


def apply_doc_offset(report: dict, doc_offset: int, n_examples: int) -> dict:
    """Record the shard's document window on ``report`` (mutates and returns it). At doc_offset=0
    this is a NO-OP, so a non-sharded run's report gains no shard keys. A shard (K>0) gains
    ``doc_offset`` = K and ``n_examples`` = N (its own count; the existing ``examples`` key already
    equals N). merge_shards.py drops ``doc_offset`` and sets the merged document count when it stitches
    the shards together."""
    if doc_offset:
        report["doc_offset"] = int(doc_offset)
        report["n_examples"] = int(n_examples)
    return report


def task_context_rows(N: int, rows_per_head: int, min_ctx: int, designated_rows):
    """Rows for one task-structured doc of the task-context runs: the 6 standard ``query_rows`` background positions PLUS
    the doc's 2 designated retrieval rows (deduped, sorted). Returns (rows, row_class) where row_class
    maps each row to "retrieval" (a designated row) or "background"."""
    bg = query_rows(N, rows_per_head, min_ctx)
    desig = sorted({int(r) for r in designated_rows if 0 <= int(r) < N})
    rows = sorted(set(bg) | set(desig))
    dset = set(desig)
    return rows, {r: ("retrieval" if r in dset else "background") for r in rows}


def build_docs(cfg: HeadsConfig, tok, doc_offset: int):
    """The shard's capture documents as a list of (ids, meta): natural-prose chunks (meta=None) for
    prose/diverse content, or the task-context runs' task-structured docs (meta = the taskctx manifest entry) for
    content=taskctx. The taskctx manifest is DOC-MAJOR (one doc per class first), sliced to the global
    window [doc_offset, doc_offset + n_examples) exactly as select_chunks does for prose."""
    if cfg.content == "taskctx":
        import task_contexts
        need = doc_offset + cfg.n_examples
        dpc = max(2, (need + len(task_contexts.CLASSES) - 1) // len(task_contexts.CLASSES))
        docs = task_contexts.manifest(cfg.model, tok, cfg.seq_len, docs_per_class=dpc)
        return docs[doc_offset: doc_offset + cfg.n_examples]
    loader = load_diverse_chunks if cfg.content == "diverse" else load_wikitext_chunks
    seqs = select_chunks(loader, tok, cfg.seq_len, cfg.n_examples, doc_offset)
    return [(ids, None) for ids in seqs]


def run(cfg: HeadsConfig, out: str, group_eval: bool = False, gzip_out: bool = False,
        doc_offset: int = 0):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dev = hub.device()
    mc = AutoConfig.from_pretrained(cfg.model, **hub.rev())
    Hq, Hkv = mc.num_attention_heads, mc.num_key_value_heads
    hd = getattr(mc, "head_dim", mc.hidden_size // Hq)
    rep = Hq // Hkv                                             # GQA fan-out; heads h..h+rep-1 share kv=h//rep
    layers = _parse_layers(cfg.layers, mc.num_hidden_layers)
    tok = AutoTokenizer.from_pretrained(cfg.model, **hub.rev())
    # capture=dense (the 3-document runs' path) needs eager for output_attentions; capture=rows (long-N, the large-model runs)
    # runs the memory-efficient kernel and recomputes the sampled rows (capture.py).
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, **hub.rev(), dtype=torch.bfloat16,
        attn_implementation=("eager" if cfg.capture == "dense" else "sdpa")).to(dev).eval()

    docs = build_docs(cfg, tok, doc_offset)
    if not docs:
        raise RuntimeError("no capture documents built; check seq_len / dataset access / content")
    taskctx = cfg.content == "taskctx"
    print(f"=== measurement {cfg.model}: {len(docs)} x {cfg.seq_len} tok, layers "
          f"{layers[0]}-{layers[-1]} ({len(layers)}), Hq={Hq} Hkv={Hkv} hd={hd}, "
          f"budgets={cfg.budgets}, rows/head={cfg.rows_per_head}, capture={cfg.capture}, "
          f"job={os.environ.get('SLURM_JOB_ID','NA')}"
          + (f", doc_offset={doc_offset}" if doc_offset else "") + " ===", flush=True)

    # ---- resumable record collection (checkpoint per (example,layer,head) unit) ----
    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    os.makedirs(out, exist_ok=True)
    ckpt_path = os.path.join(out, "ckpt_records.pkl")
    records: List[dict] = []                                    # one per (example,layer,head,row,s)
    group_records: List[dict] = []                             # one per member per (group,row,s) [--group-eval]
    group_done = set()                                         # (example,layer,kv) groups already emitted
    done = set()                                                # (example,layer,head) units finished
    if os.path.exists(ckpt_path):
        records, group_records, group_done = _load_ckpt(ckpt_path)
        done = {(r["example"], r["layer"], r["head"]) for r in records}
        print(f"=== resumed from checkpoint: {len(records)} records, {len(group_records)} "
              f"group-records, {len(done)} (example,layer,head) units already done ===", flush=True)
    # In-flight group p-vectors, keyed (example,layer,kv). NOT checkpointed: buffering happens BEFORE
    # the done-check, and an un-emitted group always has a not-done member, so its example is re-run on
    # resume and the buffer rebuilds from the (bitwise-reproducible) forward -> resume == uninterrupted.
    group_buffer: Dict[tuple, dict] = {}

    def _save_ckpt():
        _dump_ckpt(ckpt_path, records, group_records, group_done)

    n_units_ex = len(layers) * Hq                              # (layer,head) units per example
    units = 0
    ctx_manifest_meta: List[dict] = []                         # taskctx: per-doc self-description
    for lex, (ids, meta) in enumerate(docs):
        ex = doc_offset + lex                                  # GLOBAL doc index: records, group_records,
        #                                                       group_done and the done-set all key on it
        if taskctx:
            rows_ex, row_class_map = task_context_rows(ids.numel(), cfg.rows_per_head, cfg.min_ctx,
                                                  meta["designated_rows"])
            import task_contexts
            needle_keys = task_contexts.needle_key_positions(meta)
            ctx_class = meta["cls"]
            ctx_manifest_meta.append({
                "example": ex, "cls": meta["cls"], "doc_idx": meta["doc_idx"],
                "needle_token_spans": meta["needle_token_spans"], "depths": meta["depths"],
                "queried_needle_idx": meta["queried_needle_idx"],
                "designated_rows": meta["designated_rows"], "rows": rows_ex})
        else:
            rows_ex = query_rows(ids.numel(), cfg.rows_per_head, cfg.min_ctx)
            row_class_map, needle_keys, ctx_class = None, None, None
        if sum(1 for (e, _, _) in done if e == ex) >= n_units_ex:
            continue                                           # whole example done; skip its forward
        if cfg.capture == "rows":
            head_iter = capture_heads_rows(model, ids, layers, Hq=Hq, Hkv=Hkv, hd=hd,
                                           device=dev, rows=rows_ex, want_keys=cfg.want_keys)
        else:
            head_iter = capture_heads(model, ids, layers, Hq=Hq, Hkv=Hkv, hd=hd,
                                      device=dev, want_keys=cfg.want_keys)
        for li, h, P, V, K in head_iter:
            if group_eval:                                     # buffer p BEFORE the done-check so a
                kv = h // rep                                  # resumed forward rebuilds the group buffer
                if (ex, li, kv) not in group_done:
                    buf = group_buffer.setdefault((ex, li, kv), {"V": None, "pmap": {}})
                    if buf["V"] is None:
                        buf["V"] = V.detach().cpu()            # shared kv-slice values; freed on emit
                    pm = buf["pmap"].setdefault(h, {})
                    for i in rows_ex:
                        p_i = P[i] if cfg.capture == "rows" else P[i, : i + 1]
                        pm[i] = p_i.detach().cpu().clone()     # small (row+1,) copy; drops the (N,N) view
                    if set(range(kv * rep, kv * rep + rep)).issubset(buf["pmap"]):   # group complete
                        group_records.extend(group_records_for_group(
                            buf["pmap"], buf["V"], rows_ex, cfg.budgets, ex, li, kv, rep))
                        group_done.add((ex, li, kv))
                        del group_buffer[(ex, li, kv)]
            if (ex, li, h) in done:
                continue
            for i in rows_ex:
                if cfg.capture == "rows":                          # P is {row i -> p_i (i+1,)}
                    p, v, k = P[i], V[: i + 1], (K[: i + 1] if K is not None else None)
                else:
                    p, v, k = row_instance(P, V, i, K)
                for s in cfg.budgets:
                    if s >= p.numel():
                        continue
                    rec = evaluate_instance(p.cpu(), v.cpu(), s, cfg.oracle,
                                            k_row=(k.cpu() if k is not None else None),
                                            needle_keys=needle_keys)
                    rec.update(example=ex, layer=li, head=h, row=i)
                    if taskctx:                                # the task-context run: row/context class (absent otherwise)
                        rec["row_class"] = row_class_map[i]
                        rec["ctx_class"] = ctx_class
                    records.append(rec)
            done.add((ex, li, h))
            units += 1
            if units % CKPT_EVERY == 0:
                _save_ckpt()
            if _STOP["flag"]:                                  # wall/preempt signal -> checkpoint & requeue
                _save_ckpt()
                print(f"=== signal received: checkpointed {len(records)} records "
                      f"({len(done)} units); exit {EXIT_REQUEUE} for requeue ===", flush=True)
                return EXIT_REQUEUE
        _save_ckpt()
        print(f"  example {ex} done ({len(records)} records)", flush=True)

    # ---- aggregate per budget ----
    by_s: Dict[int, dict] = {}
    for s in cfg.budgets:
        rs = [r for r in records if r["s"] == s]
        if not rs:
            continue
        kappa = [r["kappa"] for r in rs]
        by_s[s] = {
            "n": len(rs),
            "kappa": _quantiles(kappa),
            "pi": _quantiles([r["pi"] for r in rs]),
            "fw_over_mass": _quantiles([r["fw_over_mass"] for r in rs]),
            "dropped_mass": _quantiles([r["dropped_mass"] for r in rs]),
            "frac_kappa_gt_1.1": float(sum(k > 1.1 for k in kappa if math.isfinite(k)) / len(rs)),
            "frac_kappa_gt_1.5": float(sum(k > 1.5 for k in kappa if math.isfinite(k)) / len(rs)),
            "frac_kappa_gt_2.0": float(sum(k > 2.0 for k in kappa if math.isfinite(k)) / len(rs)),
            "nonmass_win_frac": float(sum(r["nonmass_wins"] for r in rs) / len(rs)),
            "spearman_phi_tail_kappa": _spearman([r["phi_tail"] for r in rs], kappa),
            "spearman_phi_tail_ES": _spearman([r["phi_tail"] for r in rs], [r["ES"] for r in rs]),
            "spearman_phi_massdisp_ES": _spearman([r["phi_mass_disp"] for r in rs], [r["ES"] for r in rs]),
            "spearman_droppedmass_ES": _spearman([r["dropped_mass"] for r in rs], [r["ES"] for r in rs]),
        }
        if any("lev_over_mass" in r for r in rs):
            by_s[s]["lev_over_mass"] = _quantiles([r.get("lev_over_mass", float("nan")) for r in rs])

    # ---- pre-registered verdict (largest-budget-agnostic: worst over budgets) ----
    p99_max = max((by_s[s]["kappa"]["p99"] for s in by_s if math.isfinite(by_s[s]["kappa"]["p99"])),
                  default=float("nan"))
    nonmass_max = max((by_s[s]["nonmass_win_frac"] for s in by_s), default=float("nan"))
    holds = (math.isfinite(p99_max) and p99_max <= cfg.kappa_hold
             and nonmass_max < cfg.nonmass_frac_hold)
    if holds:
        call = "TOPMASS-NEAR-OPTIMAL"
        reason = (f"p99 kappa = {p99_max:.3f} <= {cfg.kappa_hold} and a subset other than top-mass "
                  f"wins in {nonmass_max:.1%} (< {cfg.nonmass_frac_hold:.0%}) of instances across "
                  f"budgets: top-mass is near-optimal on real heads.")
    else:
        worst = max(by_s, key=lambda s: by_s[s]["nonmass_win_frac"]) if by_s else None
        call = "NONMASS-WINS"
        reason = (f"p99 kappa = {p99_max:.3f}, a subset other than top-mass wins in up to "
                  f"{nonmass_max:.1%} of instances (worst at s={worst}): there are heads where a "
                  f"subset other than top-mass beats it -> top-mass is not near-optimal on every head.")

    report = {
        "model": cfg.model, "seq_len": cfg.seq_len, "examples": len(docs), "content": cfg.content,
        "capture": cfg.capture,
        "layers": list(layers), "budgets": cfg.budgets, "rows_per_head": cfg.rows_per_head,
        "oracle": {"pool_extra": cfg.oracle.pool_extra, "exact_cap": cfg.oracle.exact_cap,
                   "win_tol": cfg.oracle.win_tol},
        "n_instances": len(records), "by_budget": {str(s): by_s[s] for s in by_s},
        "verdict": {"call": call, "reason": reason,
                    "p99_kappa_max": p99_max, "nonmass_win_frac_max": nonmass_max},
        "caveat": "the candidate pool over-estimates ES (exact over the pool, not all N keys), so "
                  "kappa_hat <= kappa_true: 'kappa large' is robust evidence that top-mass is not near-optimal; 'kappa ~ 1' is "
                  "suggestive.",
    }

    if taskctx:                                                # self-describing task-context run (per-doc manifest)
        report["ctx_manifest_meta"] = ctx_manifest_meta
    apply_doc_offset(report, doc_offset, len(docs))            # no-op at K=0 (byte-identical output)
    blob = assemble_blob(report, records, group_records, group_eval)
    outfile = write_output(out, blob, gzip_out)

    # ---- console summary ----
    for s in sorted(by_s):
        b = by_s[s]
        line = (f"s={s:4d}  kappa[med={b['kappa']['median']:.3f} p99={b['kappa']['p99']:.3f} "
                f"max={b['kappa']['max']:.3f}]  nonmass-win={b['nonmass_win_frac']:.1%}  "
                f"fw/mass(med)={b['fw_over_mass']['median']:.2f}  "
                f"dropmass(med)={b['dropped_mass']['median']:.3f}  "
                f"rho(phi_tail,ES)={b['spearman_phi_tail_ES']:.2f}")
        print(line, flush=True)
    print(f"\nVERDICT: {call} -- {reason}", flush=True)
    print(f"wrote {outfile}  ({len(records)} instances"
          + (f", {len(group_records)} group-records)" if group_eval else ")"), flush=True)
    open(os.path.join(out, "DONE"), "w").close()               # completion marker (a rerun skips a finished run)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)                                   # done -> drop the resume checkpoint
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--n-examples", type=int, default=3)
    ap.add_argument("--doc-offset", type=int, default=0,
                    help="process GLOBAL chunks [K, K+n_examples); every record's `example` field "
                         "(and group_records / the resume checkpoint) carries the global index K+i. "
                         "For document-sharded captures stitched back together by merge_shards.py. "
                         "K=0 (default) is an ordinary non-sharded run.")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--budgets", default="4 8 16 32")        # the budget grid of §2
    ap.add_argument("--rows-per-head", type=int, default=6)
    ap.add_argument("--min-ctx", type=int, default=256)
    ap.add_argument("--no-keys", dest="want_keys", action="store_false", default=True)
    ap.add_argument("--pool-extra", type=int, default=24)    # matches OracleConfig (the candidate set of Definition 2.2)
    ap.add_argument("--content", default="prose", choices=["prose", "diverse", "taskctx"],
                    help="prose = wikitext chunks; diverse = content-diversity chunks; taskctx = task-structured docs "
                         "(needle/multihop/natqa via task_contexts; --n-examples docs from the manifest)")
    ap.add_argument("--exact-cap", type=int, default=200_000)
    ap.add_argument("--capture", default="dense", choices=["dense", "rows"],
                    help="dense = eager output_attentions (the 3-document runs' path); rows = sampled-row "
                         "recompute, required at long N (the large-model runs)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--group-eval", action="store_true",
                    help="also emit shared-KV-group forced-weight records (top-level group_records)")
    ap.add_argument("--gzip-out", action="store_true",
                    help="write heads.json.gz instead of the plain JSON")
    ap.add_argument("--dump-manifest", default=None,
                    help="MISOCP forward-only mode: CSV of (example,layer,head,row,s) instances to dump")
    ap.add_argument("--dump-out", default=None, help="output dir for the --dump-manifest npz")
    ap.add_argument("--check-against", default=None,
                    help="after the run, compare <out>/heads.json against this reference heads.json")
    hub.add_args(ap)
    args = ap.parse_args(argv)
    hub.configure(args)

    cfg = HeadsConfig(
        model=args.model, seq_len=args.seq_len, n_examples=args.n_examples, layers=args.layers,
        budgets=[int(x) for x in args.budgets.split()], rows_per_head=args.rows_per_head,
        min_ctx=args.min_ctx, want_keys=args.want_keys, content=args.content,
        capture=args.capture,
        oracle=OracleConfig(pool_extra=args.pool_extra, exact_cap=args.exact_cap),
    )

    if args.dump_manifest:                                      # forward-only MISOCP dump (no --out run)
        if not args.dump_out:
            ap.error("--dump-manifest requires --dump-out DIR")
        return run_dump(cfg, args.dump_manifest, args.dump_out)

    if not args.out:
        ap.error("--out is required")
    if args.doc_offset < 0:
        ap.error("--doc-offset must be >= 0")
    rc = run(cfg, args.out, group_eval=args.group_eval, gzip_out=args.gzip_out,
             doc_offset=args.doc_offset)
    if rc == 0 and args.check_against:                       # reference check: shared math == reference
        ok = report_check_against(os.path.join(args.out, "heads.json"), args.check_against)
        if not ok:
            try:                                               # drop DONE so the failure is not masked
                os.remove(os.path.join(args.out, "DONE"))      # by a rerun's DONE short-circuit
            except OSError:
                pass
            return 1
    return rc                                                  # 0 = complete, 64 = interrupted (requeue)


if __name__ == "__main__":
    raise SystemExit(main())
