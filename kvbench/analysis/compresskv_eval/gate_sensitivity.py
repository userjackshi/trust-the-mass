"""Sensitivity check for the CompressKV fidelity gate.

A green gate proves nothing unless a WRONG selection would turn it red. This re-runs a slice
of the gate's own synthetic cases with the port's selection deliberately perturbed, one
setting at a time (kernel size, window, number of retrieval heads, pooling), and asserts
every perturbation is caught while the unperturbed control matches. It changes nothing on
disk: the perturbations are keyword overrides passed to the port.

    KVBENCH_COMPRESSKV_SRC=/path/to/CompressKV python -B \
        kvbench/analysis/compresskv_eval/gate_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fidelity_gate import (  # noqa: E402
    BUDGETS,
    MODELS,
    UPSTREAM_ROOT,
    _make_tensors,
    load_port,
    load_upstream_allocator,
    load_upstream_cluster_class,
    real_model_config,
    upstream_calibration,
    upstream_kept_positions,
)

# Each perturbation is a single wrong reading of upstream's algorithm.
PERTURBATIONS = {
    "kernel_size=7 (upstream 5)": dict(kernel_size=7),
    "window_size=16 (upstream 8)": dict(window_size=16),
    "first_k=3 (upstream 4)": dict(first_k=3),
    "first_k=5 (upstream 4)": dict(first_k=5),
    "pooling=maxpool (upstream avgpool)": dict(pooling="maxpool"),
}


def main() -> int:
    cluster_class, _ = load_upstream_cluster_class()
    allocator = load_upstream_allocator()
    port = load_port()

    results = {name: {"cases": 0, "caught": 0} for name in PERTURBATIONS}
    results["control (no perturbation)"] = {"cases": 0, "caught": 0}
    seed = 10_000
    for model_key in ("llama", "qwen"):
        stem = MODELS[model_key]["stem"]
        config = real_model_config(model_key)
        n_heads, n_kv = config["num_attention_heads"], config["num_key_value_heads"]
        head_dim, n_layers = config["head_dim"], config["num_hidden_layers"]
        groups = n_heads // n_kv
        important_heads, avg_score = upstream_calibration(stem)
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
            for q_len in (256, 1024):
                for layer_idx in (0, n_layers - 1):
                    seed += 1
                    query, key = _make_tensors(
                        (1, n_heads, q_len, head_dim),
                        (1, n_kv, q_len, head_dim),
                        torch.float32,
                        seed,
                        False,
                    )
                    budget = int(budgets[layer_idx])
                    if q_len < budget:
                        continue  # the early return is branch-identical under every knob
                    up_pos, _ = upstream_kept_positions(cluster, key, query, groups, layer_idx)
                    for name, overrides in {
                        **PERTURBATIONS,
                        "control (no perturbation)": {},
                    }.items():
                        kept = port.compresskv_kept_positions(
                            key,
                            query,
                            groups,
                            budget,
                            important_heads[layer_idx],
                            upstream_root=str(UPSTREAM_ROOT),
                            **overrides,
                        )
                        pt_pos = kept[0]
                        same = bool(
                            pt_pos.shape == up_pos.shape and torch.equal(pt_pos, up_pos)
                        )
                        results[name]["cases"] += 1
                        if name.startswith("control"):
                            results[name]["caught"] += int(same)  # control must MATCH
                        else:
                            results[name]["caught"] += int(not same)

    print(json.dumps(results, indent=2, sort_keys=True))
    ok = all(entry["caught"] == entry["cases"] for entry in results.values())
    print("")
    print("control matches upstream on every case, every perturbation caught on every case: %s" % ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
