# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: _rebuild_query recomputes the post-rotary queries as kvpress
# SnapKVPress.compute_window_attention does (presses/snapkv_press.py). No CompressKV code is
# included. See NOTICE.
"""Fidelity gate: the CompressKV port's kept positions vs upstream's own update_kv.

The port (kvbench/presses/compresskv_port.py) contains no upstream code: it loads upstream's
class and budget allocator from the user's copy of github.com/TUDa-HWAI/CompressKV at commit
4838455a (KVBENCH_COMPRESSKV_SRC) and reads the kept positions back through a position
probe. This gate checks that plumbing against upstream called directly:

  * upstream's ``methods/compresskv/snapkv_utils.py`` -> ``compresskvCluster.update_kv``,
    imported here from its own file (loguru stubbed in process when absent); the file's
    SHA-256 is asserted unchanged before and after the run;
  * upstream's ``longbench/pred_compresskv.py`` -> ``error_aware_layer_budget_allocation``,
    compiled alone from the file's syntax tree (the module imports transformers and
    datasets at top level).

Before anything runs, every upstream file the gate reads (these two and the calibration files)
is checked against the SHA-256 the port pins for commit 4838455a.

Upstream's kept positions are recovered exactly: ``update_kv`` uses the values tensor only as
a gather target, so a float32 position probe passed as the values spells out the kept
positions in upstream's order. Every case asserts that all KV heads got the same positions
and that the returned keys equal the input keys at those positions.

Gate A (pass/fail): ``compresskv_port.compresskv_kept_positions`` (a one-layer cluster built
by the port) vs upstream ``update_kv`` on a cluster holding every layer, on identical inputs,
in order and as sets, plus the per-layer budgets of the port vs upstream's allocator.
  (a) ``--synthetic``: 264 randomised cases over both eligible models' head layouts, q_len
      values on both sides of upstream's early return, s = 32 and 128, float32, bfloat16
      and float16, and a tie-stress block whose keys repeat a small bank of rows so the
      scores carry exact ties.
  (b) ``--real --model llama|qwen`` (GPU): the model's own post-rotary keys and full query
      tensors captured on RULER contexts.
Gate B (supporting): the press end to end on the real checkpoint; its cache is compared with
upstream's kept keys computed from the full-length query. The press re-projects only the 8
window query rows (interpretation I1 of the port), so in bfloat16 a pair of near-tied
positions can swap order; Gate B reports that separately.

The paper's CompressKV cells ran an independent reimplementation, which matched upstream on
328 of 328 cases in order (264 synthetic, 64 real); this release runs upstream's own code
instead, and this gate checks that it selects the same positions as upstream called directly.
Run this file to check the gate on your copy of upstream.

USAGE (from the repository root)
    KVBENCH_COMPRESSKV_SRC=/path/to/CompressKV python -B \
        kvbench/analysis/compresskv_eval/fidelity_gate.py --synthetic
    ... --real --model llama|qwen        # needs a GPU and the checkpoint
Writes results/fidelity_gate[__<tag>].json next to this file.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if not os.environ.get("KVBENCH_COMPRESSKV_SRC"):
    raise SystemExit(
        "set KVBENCH_COMPRESSKV_SRC to your copy of github.com/TUDa-HWAI/CompressKV at commit "
        "4838455a7b0d32e130b96953a7487703d3af4ca4 (upstream ships no license, so it is not "
        "distributed with kvbench)"
    )
UPSTREAM_ROOT = Path(os.environ["KVBENCH_COMPRESSKV_SRC"]).expanduser().resolve()
UPSTREAM_SNAPKV_UTILS = UPSTREAM_ROOT / "methods" / "compresskv" / "snapkv_utils.py"
UPSTREAM_PRED = UPSTREAM_ROOT / "longbench" / "pred_compresskv.py"
UPSTREAM_SCORES = Path(os.environ.get("KVBENCH_COMPRESSKV_SCORES_DIR", UPSTREAM_ROOT / "scores"))
UPSTREAM_COMMIT = "4838455a7b0d32e130b96953a7487703d3af4ca4"

RESULTS_DIR = HERE / "results"

HF_HUB = Path(
    os.environ.get("KVBENCH_HF_HOME")
    or os.environ.get("HF_HOME")
    or Path.home() / ".cache" / "huggingface"
) / "hub"
DATA_ROOT = Path(os.environ.get("KVBENCH_DATA_ROOT", REPO_ROOT / "data"))

MODELS: Dict[str, Dict[str, str]] = {
    "llama": {
        "repository_id": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        "stem": "Llama-3.1-8B-Instruct",
    },
    "qwen": {
        "repository_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "stem": "Qwen2.5-7B-Instruct",
    },
}

BUDGETS = (32, 128)
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
QLENS = (16, 40, 100, 256, 1024, 4096)
TIE_QLENS = (100, 512)


# --------------------------------------------------------------------------- #
# Upstream, imported directly. Nothing on disk is touched.
# --------------------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stub_loguru() -> bool:
    """Inject a no-op ``loguru`` into sys.modules if it is not installed.

    Upstream's file does ``from loguru import logger`` and calls ``logger.info`` once, in
    ``compresskvCluster.__init__``. The stub satisfies that import without editing the
    upstream file and without adding a dependency to the bench venv.
    """
    try:
        import loguru  # noqa: F401

        return False
    except ImportError:
        pass
    module = types.ModuleType("loguru")

    class _Logger:
        def __getattr__(self, _name):
            def _noop(*args, **kwargs):
                return None

            return _noop

    module.logger = _Logger()
    sys.modules["loguru"] = module
    return True


def load_upstream_cluster_class():
    """Import upstream ``compresskvCluster`` from its own file, unmodified."""
    stubbed = _stub_loguru()
    spec = importlib.util.spec_from_file_location(
        "upstream_compresskv_snapkv_utils", UPSTREAM_SNAPKV_UTILS
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.compresskvCluster, stubbed


def load_upstream_allocator():
    """Compile ``error_aware_layer_budget_allocation`` alone out of pred_compresskv.py.

    The surrounding module imports transformers/datasets/loguru at module scope and would
    pull half a framework in; the function itself is pure numpy, so the gate lifts exactly
    that FunctionDef from the file's AST. It is upstream's code, unedited, executed.
    """
    tree = ast.parse(UPSTREAM_PRED.read_text(encoding="utf-8"))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "error_aware_layer_budget_allocation"
    ]
    if len(nodes) != 1:
        raise SystemExit(
            f"expected exactly one error_aware_layer_budget_allocation in {UPSTREAM_PRED}, "
            f"found {len(nodes)}"
        )
    namespace: Dict[str, Any] = {"np": np}
    exec(  # noqa: S102 - executing upstream's own function body, verbatim, is the point
        compile(ast.Module(body=nodes, type_ignores=[]), str(UPSTREAM_PRED), "exec"),
        namespace,
    )
    return namespace["error_aware_layer_budget_allocation"]


def verify_upstream_files(port) -> None:
    """Refuse a copy whose files differ from upstream's at the pinned commit: every file this
    gate reads is checked against the SHA-256 the port pins."""
    pinned = [
        (UPSTREAM_SNAPKV_UTILS, port.UPSTREAM_SNAPKV_UTILS_SHA256),
        (UPSTREAM_PRED, port.UPSTREAM_ALLOCATOR_SHA256),
    ] + [
        (UPSTREAM_SCORES / name, digest)
        for name, digest in sorted(port.UPSTREAM_CALIBRATION_SHA256.items())
    ]
    for path, expected in pinned:
        if not path.is_file():
            raise SystemExit(f"{path} is missing from the upstream copy")
        digest = _sha256(path)
        if digest != expected:
            raise SystemExit(
                f"{path} has SHA-256 {digest}, not {expected} (upstream commit {UPSTREAM_COMMIT})"
            )


def upstream_calibration(stem: str):
    head_idx = json.loads((UPSTREAM_SCORES / f"{stem}_head_idx.json").read_text())
    important_heads = [head_idx[str(i)] for i in range(len(head_idx))]
    layer_score = json.loads((UPSTREAM_SCORES / f"{stem}_layer_score.jsonl").read_text())
    return important_heads, list(layer_score["avg_score"])


# --------------------------------------------------------------------------- #
# The port, imported from this repository.
# --------------------------------------------------------------------------- #


def load_port():
    sys.path.insert(0, str(REPO_ROOT))
    from kvbench.presses import compresskv_port

    resolved = Path(compresskv_port.__file__).resolve()
    if not str(resolved).startswith(str(REPO_ROOT)):
        raise SystemExit(f"the port must come from this repository {REPO_ROOT}, got {resolved}")
    return compresskv_port


# --------------------------------------------------------------------------- #
# Model configs: read from the checkpoints in the local hub cache when present, else the
# published config.json values of the pinned revisions.
# --------------------------------------------------------------------------- #

PUBLISHED_CONFIGS: Dict[str, Dict[str, int]] = {
    "llama": {"num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
              "num_hidden_layers": 32},
    "qwen": {"num_attention_heads": 28, "num_key_value_heads": 4, "head_dim": 128,
             "num_hidden_layers": 28},
}


def real_model_config(key: str) -> Dict[str, int]:
    spec = MODELS[key]
    folder = "models--" + spec["repository_id"].replace("/", "--")
    path = HF_HUB / folder / "snapshots" / spec["revision"] / "config.json"
    if not path.is_file():
        return {**PUBLISHED_CONFIGS[key], "config_path": "published config.json values"}
    config = json.loads(path.read_text(encoding="utf-8"))
    n_heads = int(config["num_attention_heads"])
    n_kv = int(config["num_key_value_heads"])
    head_dim = int(config.get("head_dim") or config["hidden_size"] // n_heads)
    return {
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "head_dim": head_dim,
        "num_hidden_layers": int(config["num_hidden_layers"]),
        "config_path": str(path),
    }


# --------------------------------------------------------------------------- #
# Upstream kept-index recovery
# --------------------------------------------------------------------------- #


def upstream_kept_positions(cluster, key_states, query_states, num_key_value_groups, layer_idx):
    """(positions LongTensor, branch str) -- upstream's kept set, exactly.

    See the module docstring: values are a float32 position probe, and both the
    all-heads-agree and the keys-match cross-checks are asserted here.
    """
    bsz, n_kv, q_len, head_dim = key_states.shape
    probe = (
        torch.arange(q_len, dtype=torch.float32, device=key_states.device)
        .view(1, 1, q_len, 1)
        .expand(bsz, n_kv, q_len, head_dim)
        .contiguous()
    )
    keys_out, values_out = cluster.update_kv(
        key_states, query_states, probe, num_key_value_groups, layer_idx
    )
    recovered = values_out[0, :, :, 0].round().to(torch.int64)
    if not torch.equal(recovered, recovered[0:1].expand_as(recovered)):
        raise AssertionError("upstream returned different index rows per KV head")
    positions = recovered[0]
    if not torch.equal(keys_out, key_states[:, :, positions, :]):
        raise AssertionError("recovered positions do not reproduce upstream's returned keys")
    branch = "early_return" if int(keys_out.shape[-2]) == q_len and bool(
        torch.equal(positions, torch.arange(q_len, device=positions.device))
    ) else "compressed"
    return positions, branch


def port_kept_positions(port, key_states, query_states, num_key_value_groups, budget, head_row):
    kept = port.compresskv_kept_positions(
        key_states, query_states, num_key_value_groups, budget, head_row,
        upstream_root=str(UPSTREAM_ROOT),
    )
    if kept is None:
        q_len = int(key_states.shape[-2])
        return torch.arange(q_len, device=key_states.device), "early_return"
    return kept[0], "compressed"


# --------------------------------------------------------------------------- #
# (a) Synthetic cases
# --------------------------------------------------------------------------- #


def _make_tensors(shape_q, shape_k, dtype, seed, tie_stress: bool):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    query = torch.randn(shape_q, generator=generator, dtype=torch.float32)
    if tie_stress:
        # A small bank of key rows, repeated: many keys become bitwise identical, so the
        # per-key score vector carries large blocks of EXACTLY equal values and topk has to
        # break real ties. Whatever rule torch.topk uses, both sides must use the same one.
        bank = torch.randn((shape_k[0], shape_k[1], 8, shape_k[3]), generator=generator)
        repeats = shape_k[2] // 8 + 1
        key = bank.repeat(1, 1, repeats, 1)[:, :, : shape_k[2], :].contiguous()
    else:
        key = torch.randn(shape_k, generator=generator, dtype=torch.float32)
    return query.to(dtype), key.to(dtype)


def synthetic_cases(port, cluster_class, allocator) -> List[dict]:
    cases: List[dict] = []
    seed = 0
    for model_key in ("llama", "qwen"):
        stem = MODELS[model_key]["stem"]
        config = real_model_config(model_key)
        n_heads = config["num_attention_heads"]
        n_kv = config["num_key_value_heads"]
        head_dim = config["head_dim"]
        n_layers = config["num_hidden_layers"]
        groups = n_heads // n_kv
        important_heads, avg_score = upstream_calibration(stem)
        if len(avg_score) != n_layers:
            raise SystemExit(f"{stem}: artifact layer count != checkpoint layer count")
        for base_s in BUDGETS:
            upstream_budgets = allocator(avg_score, base_s * n_layers, 32, base_s * 3)
            port_budgets = port.layer_budgets(
                base_s,
                port.load_calibration(MODELS[model_key]["repository_id"], str(UPSTREAM_SCORES)),
                upstream_root=str(UPSTREAM_ROOT),
            )
            if list(upstream_budgets) != list(port_budgets):
                raise SystemExit(
                    f"{stem} s={base_s}: the port's layer budgets differ from upstream's"
                )
            cluster = cluster_class(
                window_size=8,
                max_capacity_prompt_layer_adaptive=list(upstream_budgets),
                kernel_size=5,
                pooling="avgpool",
                important_heads=important_heads,
                first_k=4,
            )
            for dtype_name, dtype in DTYPES.items():
                for tie_stress, qlens in ((False, QLENS), (True, TIE_QLENS)):
                    layer_choices = (
                        (0, 8, n_layers - 1) if not tie_stress else (0, n_layers - 1)
                    )
                    for q_len in qlens:
                        for layer_idx in layer_choices:
                            seed += 1
                            query, key = _make_tensors(
                                (1, n_heads, q_len, head_dim),
                                (1, n_kv, q_len, head_dim),
                                dtype,
                                seed,
                                tie_stress,
                            )
                            budget = int(upstream_budgets[layer_idx])
                            up_pos, up_branch = upstream_kept_positions(
                                cluster, key, query, groups, layer_idx
                            )
                            pt_pos, pt_branch = port_kept_positions(
                                port, key, query, groups, budget, important_heads[layer_idx]
                            )
                            cases.append(
                                _record(
                                    dict(
                                        family="synthetic",
                                        model=model_key,
                                        stem=stem,
                                        dtype=dtype_name,
                                        q_len=q_len,
                                        layer_idx=layer_idx,
                                        base_s=base_s,
                                        layer_budget=budget,
                                        tie_stress=tie_stress,
                                        seed=seed,
                                    ),
                                    up_pos,
                                    up_branch,
                                    pt_pos,
                                    pt_branch,
                                )
                            )
    return cases


def _record(meta: dict, up_pos, up_branch, pt_pos, pt_branch) -> dict:
    order_equal = bool(
        up_pos.shape == pt_pos.shape and torch.equal(up_pos.cpu(), pt_pos.cpu())
    )
    sorted_equal = bool(
        up_pos.numel() == pt_pos.numel()
        and torch.equal(torch.sort(up_pos.cpu()).values, torch.sort(pt_pos.cpu()).values)
    )
    record = dict(meta)
    record.update(
        upstream_branch=up_branch,
        port_branch=pt_branch,
        branch_agree=bool(up_branch == pt_branch),
        upstream_kept=int(up_pos.numel()),
        port_kept=int(pt_pos.numel()),
        order_equal=order_equal,
        sorted_equal=sorted_equal,
        passed=bool(order_equal and sorted_equal and up_branch == pt_branch),
    )
    if not record["passed"]:
        up = up_pos.cpu().tolist()
        pt = pt_pos.cpu().tolist()
        record["upstream_head"] = up[:16]
        record["port_head"] = pt[:16]
        record["symmetric_difference"] = sorted(set(up) ^ set(pt))[:64]
    return record


# --------------------------------------------------------------------------- #
# (b) Real captured prefill tensors  +  Gate B (the press end to end)
# --------------------------------------------------------------------------- #


def real_contexts(n: int) -> List[dict]:
    """Real RULER contexts from the staged, receipted data."""
    import pandas as pd

    picks: List[dict] = []
    ruler = pd.read_parquet(DATA_ROOT / "ruler" / "4096" / "test-00000-of-00001.parquet")
    tasks = sorted(ruler["task"].unique())[:2]
    for task in tasks:
        row = ruler[ruler["task"] == task].iloc[0]
        picks.append({"source": f"ruler/4096/{task}", "context": str(row["context"])})
    lb = pd.read_parquet(
        DATA_ROOT / "longbench_v1" / "narrativeqa" / "test-00000-of-00001.parquet"
    )
    for i in range(2):
        picks.append(
            {
                "source": f"longbench_v1/narrativeqa/row{i}",
                "context": str(lb.iloc[i]["context"]),
            }
        )
    return picks[:n]


def real_cases(port, cluster_class, allocator, model_key: str, max_tokens: int = 4096):
    """>= 4 real captured prefill tensors, plus the end-to-end press check (Gate B)."""
    import transformers
    from kvpress.utils import get_prerope_query_states
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.llama.modeling_llama import rotate_half

    spec = MODELS[model_key]
    config_facts = real_model_config(model_key)
    stem = spec["stem"]
    important_heads, avg_score = upstream_calibration(stem)

    tokenizer = AutoTokenizer.from_pretrained(
        spec["repository_id"], revision=spec["revision"], trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        spec["repository_id"],
        revision=spec["revision"],
        dtype=torch.bfloat16,          # the cells' dtype (configs/*.json)
        attn_implementation="sdpa",    # the benchmark pipeline's attention kernel
        trust_remote_code=False,
    ).eval()
    model = model.to("cuda")
    n_layers = int(model.config.num_hidden_layers)
    n_heads = int(model.config.num_attention_heads)
    layer_choices = sorted({0, 1, n_layers // 2, n_layers - 1})

    cases: List[dict] = []
    gate_b: List[dict] = []
    contexts = real_contexts(4)
    for ctx_index, ctx in enumerate(contexts):
        ids = tokenizer(ctx["context"], return_tensors="pt", truncation=False).input_ids
        ids = ids[:, :max_tokens].to("cuda")
        q_len = int(ids.shape[1])

        # ---- capture the model's own prefill tensors for the chosen layers ---------
        capture: Dict[int, dict] = {}

        def make_hook(layer_idx):
            def hook(module, args, kwargs, output):
                if layer_idx not in layer_choices:
                    return output
                cache = kwargs["past_key_values"]
                capture[layer_idx] = {
                    "hidden_states": kwargs["hidden_states"].detach(),
                    "position_embeddings": tuple(
                        t.detach() for t in kwargs["position_embeddings"]
                    ),
                    "keys": cache.layers[layer_idx].keys.detach().clone(),
                    "module": module,
                }
                return output

            return hook

        from transformers import DynamicCache

        language_model = (
            model.model.language_model if hasattr(model.model, "language_model") else model.model
        )
        handles = [
            layer.self_attn.register_forward_hook(make_hook(idx), with_kwargs=True)
            for idx, layer in enumerate(language_model.layers)
        ]
        with torch.no_grad():
            language_model(input_ids=ids, past_key_values=DynamicCache())
        for handle in handles:
            handle.remove()

        for base_s in BUDGETS:
            budgets = allocator(avg_score, base_s * n_layers, 32, base_s * 3)
            cluster = cluster_class(
                window_size=8,
                max_capacity_prompt_layer_adaptive=list(budgets),
                kernel_size=5,
                pooling="avgpool",
                important_heads=important_heads,
                first_k=4,
            )
            for layer_idx in layer_choices:
                snap = capture[layer_idx]
                module = snap["module"]
                keys = snap["keys"]
                n_kv = int(keys.shape[1])
                groups = n_heads // n_kv
                with torch.no_grad():
                    q = get_prerope_query_states(module, snap["hidden_states"])
                    cos, sin = snap["position_embeddings"]
                    query = (q * cos.unsqueeze(1)) + (rotate_half(q) * sin.unsqueeze(1))
                budget = int(budgets[layer_idx])
                up_pos, up_branch = upstream_kept_positions(
                    cluster, keys, query, groups, layer_idx
                )
                pt_pos, pt_branch = port_kept_positions(
                    port, keys, query, groups, budget, important_heads[layer_idx]
                )
                cases.append(
                    _record(
                        dict(
                            family="real_capture",
                            model=model_key,
                            stem=stem,
                            dtype="bfloat16",
                            q_len=q_len,
                            layer_idx=layer_idx,
                            base_s=base_s,
                            layer_budget=budget,
                            tie_stress=False,
                            context=ctx["source"],
                            context_index=ctx_index,
                        ),
                        up_pos,
                        up_branch,
                        pt_pos,
                        pt_branch,
                    )
                )
                del query, q
                torch.cuda.empty_cache()

        # ---- Gate B: the PRESS end to end on this real context --------------------
        pre_keys = {idx: capture[idx]["keys"] for idx in layer_choices}
        for base_s in BUDGETS:
            budgets = allocator(avg_score, base_s * n_layers, 32, base_s * 3)
            cluster = cluster_class(
                window_size=8,
                max_capacity_prompt_layer_adaptive=list(budgets),
                kernel_size=5,
                pooling="avgpool",
                important_heads=important_heads,
                first_k=4,
            )
            press = port.CompressKVPortPress(
                kept_tokens_per_kv_head=base_s,
                scores_dir=str(UPSTREAM_SCORES),
                upstream_root=str(UPSTREAM_ROOT),
            )
            cache = DynamicCache()
            with torch.no_grad(), press(model):
                language_model(input_ids=ids, past_key_values=cache)
            widths = [int(cache.layers[i].keys.shape[-2]) for i in range(n_layers)]
            width_ok = widths == [
                min(int(b), q_len) if q_len >= int(b) else q_len for b in budgets
            ]
            matched = 0
            per_layer: List[dict] = []
            for layer_idx in layer_choices:
                snap = capture[layer_idx]
                keys_pre = pre_keys[layer_idx]
                n_kv = int(keys_pre.shape[1])
                groups = n_heads // n_kv
                budget = int(budgets[layer_idx])
                head_row = important_heads[layer_idx]
                query_full = _rebuild_query(get_prerope_query_states, rotate_half, snap)
                up_pos, _ = upstream_kept_positions(
                    cluster, keys_pre, query_full, groups, layer_idx
                )
                # WHAT THE PRESS ACTUALLY COMPUTES (interpretation I1): upstream's selection
                # with only the 8 window query rows, re-projected from the module's hidden
                # states instead of taken from the full-length projection. Same arithmetic,
                # different matmul shape, hence a possible last-ulp difference in bf16.
                with torch.no_grad():
                    window_q = press._window_queries(
                        snap["module"],
                        snap["hidden_states"],
                        {"position_embeddings": snap["position_embeddings"]},
                    )
                    press_pos, _ = port.upstream_kept_positions(
                        cluster, keys_pre, port.window_query_tensor(window_q, q_len),
                        groups, layer_idx,
                    )
                realized = cache.layers[layer_idx].keys
                expected = keys_pre[:, :, up_pos, :]
                bitwise = bool(
                    realized.shape == expected.shape and torch.equal(realized, expected)
                )
                matched += int(bitwise)
                symmetric = len(
                    set(up_pos.cpu().tolist()) ^ set(press_pos.cpu().tolist())
                )
                per_layer.append(
                    {
                        "layer_idx": layer_idx,
                        "layer_budget": budget,
                        "press_realized_equals_upstream_bitwise": bitwise,
                        "kept_set_symmetric_difference": symmetric,
                        "kept_set_agreement_fraction": round(
                            1.0 - symmetric / (2.0 * budget), 6
                        ),
                        "kept_order_equal": bool(torch.equal(up_pos, press_pos)),
                    }
                )
                del query_full, window_q
                torch.cuda.empty_cache()
            gate_b.append(
                {
                    "family": "press_end_to_end",
                    "model": model_key,
                    "context": ctx["source"],
                    "context_index": ctx_index,
                    "base_s": base_s,
                    "q_len": q_len,
                    "per_layer_width_matches_budget": bool(width_ok),
                    "layers_checked": len(layer_choices),
                    "layers_bitwise_equal_to_upstream": matched,
                    "max_symmetric_difference": max(
                        row["kept_set_symmetric_difference"] for row in per_layer
                    ),
                    "per_layer": per_layer,
                    "realized_tokens_total": int(sum(widths)),
                    "uniform_eviction_tokens_total": int(base_s * n_layers),
                }
            )
            del press, cache
            torch.cuda.empty_cache()
        capture.clear()
        torch.cuda.empty_cache()

    facts = {
        "model": model_key,
        "repository_id": spec["repository_id"],
        "revision": spec["revision"],
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "config": config_facts,
        "layers_captured": layer_choices,
        "capture_dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "max_tokens": max_tokens,
    }
    return cases, gate_b, facts


def _rebuild_query(get_prerope_query_states, rotate_half, snap):
    with torch.no_grad():
        q = get_prerope_query_states(snap["module"], snap["hidden_states"])
        cos, sin = snap["position_embeddings"]
        return (q * cos.unsqueeze(1)) + (rotate_half(q) * sin.unsqueeze(1))


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def summarise(cases: Sequence[dict]) -> dict:
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    return {
        "cases": total,
        "passed": passed,
        "failed": total - passed,
        "order_equal": sum(1 for c in cases if c["order_equal"]),
        "sorted_equal": sum(1 for c in cases if c["sorted_equal"]),
        "early_return_cases": sum(1 for c in cases if c["upstream_branch"] == "early_return"),
        "compressed_cases": sum(1 for c in cases if c["upstream_branch"] == "compressed"),
        "tie_stress_cases": sum(1 for c in cases if c.get("tie_stress")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="run the randomised block")
    parser.add_argument("--real", action="store_true", help="run the real-capture block (GPU)")
    parser.add_argument("--model", default=None, choices=sorted(MODELS), help="--real only")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if not (args.synthetic or args.real):
        args.synthetic = True

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    port = load_port()
    verify_upstream_files(port)
    upstream_digest_before = _sha256(UPSTREAM_SNAPKV_UTILS)
    cluster_class, stubbed = load_upstream_cluster_class()
    allocator = load_upstream_allocator()

    torch.use_deterministic_algorithms(False)
    torch.manual_seed(20260731)

    payload: Dict[str, Any] = {
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_snapkv_utils_sha256_before": upstream_digest_before,
        "loguru_stubbed_in_process": stubbed,
        "port_module": str(Path(port.__file__).resolve()),
        "port_identifier": "compresskv-port-v1",
        "torch": torch.__version__,
    }

    cases: List[dict] = []
    if args.synthetic:
        print("[gate] synthetic block ...", flush=True)
        cases += synthetic_cases(port, cluster_class, allocator)
        payload["synthetic_summary"] = summarise(
            [c for c in cases if c["family"] == "synthetic"]
        )
    if args.real:
        keys = [args.model] if args.model else sorted(MODELS)
        payload["real"] = {}
        for model_key in keys:
            print(f"[gate] real capture: {model_key} ...", flush=True)
            real, gate_b, facts = real_cases(port, cluster_class, allocator, model_key)
            cases += real
            payload["real"][model_key] = {
                "facts": facts,
                "summary": summarise(real),
                "gate_b_press_end_to_end": gate_b,
            }

    payload["cases"] = cases
    payload["overall"] = summarise(cases)
    payload["upstream_snapkv_utils_sha256_after"] = _sha256(UPSTREAM_SNAPKV_UTILS)
    payload["upstream_file_unmodified"] = bool(
        payload["upstream_snapkv_utils_sha256_after"] == upstream_digest_before
    )
    payload["verdict"] = (
        "PASS"
        if payload["overall"]["failed"] == 0
        and payload["overall"]["cases"] > 0
        and payload["upstream_file_unmodified"]
        else "FAIL"
    )

    suffix = f"__{args.tag}" if args.tag else ""
    out = RESULTS_DIR / f"fidelity_gate{suffix}.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("")
    print("=" * 78)
    print("COMPRESSKV FIDELITY GATE -- upstream %s" % UPSTREAM_COMMIT)
    print("=" * 78)
    print("upstream snapkv_utils.py sha256 before : %s" % upstream_digest_before)
    print("upstream snapkv_utils.py sha256 after  : %s" % payload["upstream_snapkv_utils_sha256_after"])
    print("upstream file unmodified               : %s" % payload["upstream_file_unmodified"])
    print("loguru stubbed in process              : %s" % stubbed)
    print("port module                            : %s" % payload["port_module"])
    for block in ("synthetic",):
        summary = payload.get(f"{block}_summary")
        if summary:
            print("")
            print("(a) %s block" % block)
            for name, value in summary.items():
                print("      %-24s %s" % (name, value))
    for model_key, entry in (payload.get("real") or {}).items():
        print("")
        print("(b) real capture -- %s (%s)" % (model_key, entry["facts"]["repository_id"]))
        for name, value in entry["summary"].items():
            print("      %-24s %s" % (name, value))
        print("    Gate B (press end to end, SUPPORTING not registered):")
        for row in entry["gate_b_press_end_to_end"]:
            print(
                "      s=%-4d %-34s widths_match_budgets=%s  layers_bitwise=%d/%d  "
                "max_symdiff=%d  realized=%d uniform=%d"
                % (
                    row["base_s"],
                    row["context"],
                    row["per_layer_width_matches_budget"],
                    row["layers_bitwise_equal_to_upstream"],
                    row["layers_checked"],
                    row.get("max_symmetric_difference", -1),
                    row["realized_tokens_total"],
                    row["uniform_eviction_tokens_total"],
                )
            )
    print("")
    print("OVERALL")
    for name, value in payload["overall"].items():
        print("      %-24s %s" % (name, value))
    failures = [c for c in cases if not c["passed"]]
    print("")
    print("MISMATCHES: %d" % len(failures))
    for case in failures[:20]:
        print("  " + json.dumps(case, sort_keys=True))
    print("")
    print("VERDICT: %s" % payload["verdict"])
    print("results -> %s" % out)
    return 0 if payload["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
