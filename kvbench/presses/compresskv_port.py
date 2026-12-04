# Modified from NVIDIA kvpress (Apache-2.0), https://github.com/NVIDIA/kvpress
# Adapted: _window_queries recomputes the window queries as kvpress
# SnapKVPress.compute_window_attention does (presses/snapkv_press.py). No CompressKV code is
# included. See NOTICE.
"""CompressKV (arXiv 2508.02401) as a reading-time arm that executes upstream's own code.

COMPETITOR PORT, not a bench method. Upstream is github.com/TUDa-HWAI/CompressKV at commit
``4838455a7b0d32e130b96953a7487703d3af4ca4``. Upstream ships no license, so this file contains
none of its code and nothing of it is redistributed: point ``KVBENCH_COMPRESSKV_SRC`` at your
own copy of that commit, and at attachment the press loads, unmodified, from that copy:

  * selection  <- ``methods/compresskv/snapkv_utils.py``, class ``compresskvCluster``, method
                  ``update_kv`` (upstream lines 47-84). The file is imported as a module from
                  its own path; upstream's ``from loguru import logger`` is satisfied by a
                  no-op stand-in when loguru is not installed (upstream only calls
                  ``logger.info`` once, in ``__init__``). The file must have SHA-256
                  ``6b5d2cec...`` (``UPSTREAM_SNAPKV_UTILS_SHA256``) or the port refuses.
  * budgets    <- ``longbench/pred_compresskv.py``, function
                  ``error_aware_layer_budget_allocation`` (upstream lines 18-50), called the
                  way upstream line 199 calls it: total ``s * n_layers``, ``min_tokens=32``,
                  ``max_tokens=3s``. That module imports transformers, datasets and upstream's
                  other methods at top level, so only the one function definition is taken
                  from the file's syntax tree, compiled and executed. The file must have
                  SHA-256 ``b832c63c...`` (``UPSTREAM_ALLOCATOR_SHA256``) or the port refuses.
  * calibration<- ``scores/<model>_head_idx.json`` and ``scores/<model>_layer_score.jsonl``
                  (``KVBENCH_COMPRESSKV_SCORES_DIR`` overrides the folder, not the check).
                  Each file must have its SHA-256 in ``UPSTREAM_CALIBRATION_SHA256`` or the
                  port refuses.

Every SHA-256 is that of the file at upstream commit ``4838455a`` and is recorded with every
run.

KEPT POSITIONS. ``update_kv`` returns the compressed keys and values, not indices. Upstream
uses the values tensor only as a gather target (upstream lines 79-83), so the port passes a
float32 position probe (``value[0, kv, t, :] = t``, exact for every t below 2**24) and reads
upstream's kept positions back from the returned values, in upstream's own order. Two checks
run on every call: every KV head received the same positions (upstream line 77 expands one
index set across heads), and the returned keys equal the input keys at those positions.

WHAT THE ALGORITHM DOES (a description, for readers of this harness): per layer, if the
context is shorter than that layer's budget the layer is left uncompressed; otherwise the
layer's four calibrated retrieval heads score every pre-window key by the attention of the
last 8 prompt rows (pooled over 5 positions and averaged over the four heads), the top
``budget - 8`` positions are kept for every KV head of the layer, and the 8 window tokens are
appended. The cache is one rectangle per layer, ragged across layers, and the per-layer
budgets sum to ``s * n_layers``, the same bytes as uniform eviction at s. The press therefore
declares ``requires_perlayer_masks`` so the reading-time seams open the per-layer mask scope.

ELIGIBILITY. Upstream ships calibration for Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct and
Mistral-7B-Instruct-v0.3. The first two are models of the paper; any other checkpoint is refused
at attachment rather than calibrated by us.

INTERPRETATIONS (how upstream's selection is placed inside a kvpress press)
I1. QUERY SOURCE. Upstream reads the query states of its own patched attention forward. A
    kvpress press runs after the forward and sees hidden states, so the 8 window query rows
    are recomputed the way the pinned SnapKVPress does (q_proj, q_norm where present, RoPE at
    the window's own positions). ``update_kv`` reads only the last 8 query rows (upstream
    line 58) and the tensor's shape, so the press hands it a query tensor that holds those
    rows and zeros elsewhere.
I2. QUESTION VISIBILITY. RULER and LongBench compress the context only, so the window
    is the end of the context; every arm of the grid is read the same way.
I3. KEPT ORDER. Upstream's order (top-k, then the window) is kept; attention is invariant to
    the order of cached keys and the per-layer masks depend only on each layer's width.
I4. SINGLE-SHOT PREFILL. Upstream assumes one prefill over the whole prompt; the press
    refuses a chunked or continued prefill.
I5. BUDGET UNIT. Upstream's ``max_capacity_prompt`` is the bench's kept tokens per KV head s.
    At s=32 upstream's ``min_tokens`` equals s, so every layer gets 32 and only the
    retrieval-head scoring distinguishes the method at that budget.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn


class CompressKVPortError(RuntimeError):
    """Raised when the port meets a missing or unverified upstream copy, an ineligible model,
    a missing artifact, or a shape upstream's algorithm is not defined on."""


# --------------------------------------------------------------------------- #
# Upstream identity and its fixed settings (upstream's defaults; a competitor port has no
# free parameters).
# --------------------------------------------------------------------------- #

UPSTREAM_REPOSITORY = "github.com/TUDa-HWAI/CompressKV"
UPSTREAM_COMMIT = "4838455a7b0d32e130b96953a7487703d3af4ca4"
UPSTREAM_SNAPKV_UTILS = Path("methods") / "compresskv" / "snapkv_utils.py"
UPSTREAM_SNAPKV_UTILS_SHA256 = "6b5d2cec06a545014c67106c85fc13258f9c42b62b8f80e6412ff9a06e887c5f"
UPSTREAM_ALLOCATOR_FILE = Path("longbench") / "pred_compresskv.py"
UPSTREAM_ALLOCATOR_SHA256 = "b832c63c7a08c2bd4771a5f5ed827e140178bcc7cfb1513681398613ed006b8f"
UPSTREAM_ALLOCATOR_NAME = "error_aware_layer_budget_allocation"
UPSTREAM_CLASS_NAME = "compresskvCluster"

UPSTREAM_ENV = "KVBENCH_COMPRESSKV_SRC"
SCORES_DIR_ENV = "KVBENCH_COMPRESSKV_SCORES_DIR"

WINDOW_SIZE = 8          # compresskvCluster default window_size
KERNEL_SIZE = 5          # compresskvCluster default kernel_size
POOLING = "avgpool"      # compresskvCluster default pooling
FIRST_K = 4              # compresskvCluster default first_k
MIN_TOKENS = 32          # third argument at upstream pred_compresskv.py:199
MAX_TOKENS_MULTIPLE = 3  # fourth argument at upstream pred_compresskv.py:199 (3 * s)

# Upstream ships calibration for three checkpoints; these are the two models of the paper.
# Repository id -> upstream artifact stem (both Llama spellings are the same repository).
ELIGIBLE_MODELS: Dict[str, str] = {
    "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "meta-llama/Meta-Llama-3.1-8B-Instruct": "Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B-Instruct",
}
# The calibration files of the two supported models, as upstream ships them at
# UPSTREAM_COMMIT.
UPSTREAM_CALIBRATION_SHA256: Dict[str, str] = {
    "Llama-3.1-8B-Instruct_head_idx.json":
        "760d505c7d4f4e53bff711e6344a2db3e65a6965961f7b7e2c3140f54f94e711",
    "Llama-3.1-8B-Instruct_layer_score.jsonl":
        "4cc7c2f0afb11a75db7075e3d8eaf056bb3f4d78fefb6a0b24a01278f21c19fb",
    "Qwen2.5-7B-Instruct_head_idx.json":
        "fca21ad0e83488f3ead7b228ed6b173c9424fde7fd25dc496c6323e403098d92",
    "Qwen2.5-7B-Instruct_layer_score.jsonl":
        "d339791077af3469816abbdb3c74a2ecadb104c0dc885c243a4c8fdcef423fcb",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified_sha256(path: Path, expected: str) -> str:
    """The file's SHA-256, refusing anything but upstream's file at UPSTREAM_COMMIT."""
    digest = _sha256(path)
    if digest != expected:
        raise CompressKVPortError(
            f"{path} has SHA-256 {digest}, not {expected} (upstream commit {UPSTREAM_COMMIT}); "
            "refusing to run a different version of the method"
        )
    return digest


# =========================================================================== #
# Loading upstream's code from the user's copy.
# =========================================================================== #


def resolve_upstream_root(root: Optional[str] = None) -> Path:
    """The user's copy of upstream: the explicit argument, else $KVBENCH_COMPRESSKV_SRC."""
    raw = root if root is not None else os.environ.get(UPSTREAM_ENV)
    if not raw:
        raise CompressKVPortError(
            f"CompressKV runs upstream's own code, which is not distributed with kvbench "
            f"(upstream ships no license). Get {UPSTREAM_REPOSITORY} at commit "
            f"{UPSTREAM_COMMIT} and set {UPSTREAM_ENV} to its root."
        )
    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        raise CompressKVPortError(f"{UPSTREAM_ENV}={raw} is not a directory")
    return path


def _stub_loguru() -> bool:
    """Make ``from loguru import logger`` importable without installing loguru."""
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


@dataclass(frozen=True)
class UpstreamCode:
    """Upstream's selection class and budget allocator, loaded from one verified copy."""

    root: str
    snapkv_utils_path: str
    snapkv_utils_sha256: str
    allocator_path: str
    allocator_sha256: str
    loguru_stubbed: bool
    cluster_class: Any = field(repr=False)
    allocator: Callable[..., Any] = field(repr=False)

    def provenance(self) -> dict:
        return {
            "upstream_repository": UPSTREAM_REPOSITORY,
            "upstream_commit": UPSTREAM_COMMIT,
            "upstream_root": self.root,
            "snapkv_utils_sha256": self.snapkv_utils_sha256,
            "allocator_file_sha256": self.allocator_sha256,
            "loguru_stubbed": self.loguru_stubbed,
        }


_UPSTREAM_CACHE: Dict[str, UpstreamCode] = {}


def load_upstream(root: Optional[str] = None) -> UpstreamCode:
    """Verify the user's copy and load upstream's class and allocator from it (cached)."""
    path = resolve_upstream_root(root)
    cached = _UPSTREAM_CACHE.get(str(path))
    if cached is not None:
        return cached
    snapkv_utils = path / UPSTREAM_SNAPKV_UTILS
    allocator_file = path / UPSTREAM_ALLOCATOR_FILE
    for required in (snapkv_utils, allocator_file):
        if not required.is_file():
            raise CompressKVPortError(
                f"{required} is missing; {UPSTREAM_ENV} must point at the root of "
                f"{UPSTREAM_REPOSITORY} at commit {UPSTREAM_COMMIT}"
            )
    digest = _verified_sha256(snapkv_utils, UPSTREAM_SNAPKV_UTILS_SHA256)
    allocator_digest = _verified_sha256(allocator_file, UPSTREAM_ALLOCATOR_SHA256)
    stubbed = _stub_loguru()
    module_name = f"_kvbench_upstream_compresskv_{digest[:12]}"
    spec = importlib.util.spec_from_file_location(module_name, snapkv_utils)
    if spec is None or spec.loader is None:
        raise CompressKVPortError(f"could not import {snapkv_utils}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    cluster_class = getattr(module, UPSTREAM_CLASS_NAME, None)
    if cluster_class is None:
        raise CompressKVPortError(f"{snapkv_utils} defines no {UPSTREAM_CLASS_NAME}")
    tree = ast.parse(allocator_file.read_text(encoding="utf-8"), filename=str(allocator_file))
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == UPSTREAM_ALLOCATOR_NAME
    ]
    if len(definitions) != 1:
        raise CompressKVPortError(
            f"expected one {UPSTREAM_ALLOCATOR_NAME} in {allocator_file}, found {len(definitions)}"
        )
    namespace: Dict[str, Any] = {"np": np}
    exec(  # noqa: S102 - executes upstream's own function, as written in the user's copy
        compile(ast.Module(body=definitions, type_ignores=[]), str(allocator_file), "exec"),
        namespace,
    )
    loaded = UpstreamCode(
        root=str(path),
        snapkv_utils_path=str(snapkv_utils),
        snapkv_utils_sha256=digest,
        allocator_path=str(allocator_file),
        allocator_sha256=allocator_digest,
        loguru_stubbed=stubbed,
        cluster_class=cluster_class,
        allocator=namespace[UPSTREAM_ALLOCATOR_NAME],
    )
    _UPSTREAM_CACHE[str(path)] = loaded
    return loaded


def error_aware_layer_budget_allocation(
    layer_ratio: Sequence[float],
    total_budget: int,
    min_tokens: int = 32,
    max_tokens: int = 1536,
    *,
    upstream_root: Optional[str] = None,
) -> List[int]:
    """Upstream's per-layer budget allocator, executed from the user's copy."""
    allocator = load_upstream(upstream_root).allocator
    return [int(value) for value in allocator(layer_ratio, total_budget, min_tokens, max_tokens)]


# =========================================================================== #
# Calibration artifacts (read from the user's copy, never fabricated).
# =========================================================================== #


def resolve_scores_dir(scores_dir: Optional[str] = None, upstream_root: Optional[str] = None) -> Path:
    """The calibration folder: the argument, else $KVBENCH_COMPRESSKV_SCORES_DIR, else
    ``<upstream copy>/scores``."""
    if scores_dir is not None:
        path = Path(scores_dir)
    elif os.environ.get(SCORES_DIR_ENV):
        path = Path(os.environ[SCORES_DIR_ENV])
    else:
        path = resolve_upstream_root(upstream_root) / "scores"
    if not path.is_dir():
        raise CompressKVPortError(
            f"CompressKV calibration folder {path} does not exist; it is upstream's scores/ "
            f"(commit {UPSTREAM_COMMIT}). The port will not fabricate calibration."
        )
    return path


@dataclass(frozen=True)
class CompressKVCalibration:
    """One eligible model's shipped CompressKV calibration, plus its provenance."""

    model_repository_id: str
    artifact_stem: str
    scores_dir: str
    head_idx_path: str
    head_idx_sha256: str
    layer_score_path: str
    layer_score_sha256: str
    important_heads: List[List[int]]   # (n_layers, n_attention_heads), importance order
    avg_score: List[float]             # (n_layers,), sums to 1

    @property
    def n_layers(self) -> int:
        return len(self.avg_score)

    def provenance(self) -> dict:
        return {
            "upstream_repository": UPSTREAM_REPOSITORY,
            "upstream_commit": UPSTREAM_COMMIT,
            "model_repository_id": self.model_repository_id,
            "artifact_stem": self.artifact_stem,
            "scores_dir": self.scores_dir,
            "head_idx_path": self.head_idx_path,
            "head_idx_sha256": self.head_idx_sha256,
            "layer_score_path": self.layer_score_path,
            "layer_score_sha256": self.layer_score_sha256,
            "n_layers": self.n_layers,
            "n_attention_heads": len(self.important_heads[0]),
        }


def artifact_stem_for(model_repository_id: str) -> str:
    """The upstream artifact stem for an eligible checkpoint, or a refusal."""
    stem = ELIGIBLE_MODELS.get(str(model_repository_id))
    if stem is None:
        raise CompressKVPortError(
            f"CompressKV is INELIGIBLE for {model_repository_id!r}. The method is calibrated "
            f"per model and upstream ({UPSTREAM_REPOSITORY} @ {UPSTREAM_COMMIT}) ships "
            "retrieval-head and layer-score artifacts only for Llama-3.1-8B-Instruct, "
            "Qwen2.5-7B-Instruct and Mistral-7B-Instruct-v0.3, of which the supported models "
            f"are {sorted(set(ELIGIBLE_MODELS.values()))}. Generating artifacts for this "
            "checkpoint would be our calibration of their method, so the port refuses."
        )
    return stem


def load_calibration(
    model_repository_id: str,
    scores_dir: Optional[str] = None,
    *,
    upstream_root: Optional[str] = None,
) -> CompressKVCalibration:
    """Load one eligible model's shipped artifacts the way upstream's run script reads them:
    ``<stem>_head_idx.json`` is an object keyed by the layer index as a string, and
    ``<stem>_layer_score.jsonl`` is a single JSON object whose ``avg_score`` is the per-layer
    importance (upstream pred_compresskv.py lines 196-204)."""
    stem = artifact_stem_for(model_repository_id)
    directory = resolve_scores_dir(scores_dir, upstream_root)
    head_idx_path = directory / f"{stem}_head_idx.json"
    layer_score_path = directory / f"{stem}_layer_score.jsonl"
    digests = {}
    for path in (head_idx_path, layer_score_path):
        if not path.is_file():
            raise CompressKVPortError(
                f"CompressKV calibration artifact {path} is missing; the port will not run "
                "without the shipped artifact it is supposed to reproduce."
            )
        digests[path] = _verified_sha256(path, UPSTREAM_CALIBRATION_SHA256[path.name])
    head_idx_raw = json.loads(head_idx_path.read_text(encoding="utf-8"))
    important_heads = [head_idx_raw[str(i)] for i in range(len(head_idx_raw))]
    layer_score_raw = json.loads(layer_score_path.read_text(encoding="utf-8"))
    avg_score = list(layer_score_raw["avg_score"])
    if len(important_heads) != len(avg_score):
        raise CompressKVPortError(
            f"CompressKV artifacts disagree on the layer count for {stem}: "
            f"{len(important_heads)} head rows vs {len(avg_score)} layer scores"
        )
    widths = {len(row) for row in important_heads}
    if len(widths) != 1:
        raise CompressKVPortError(
            f"CompressKV head_idx rows for {stem} have inconsistent widths: {sorted(widths)}"
        )
    return CompressKVCalibration(
        model_repository_id=str(model_repository_id),
        artifact_stem=stem,
        scores_dir=str(directory),
        head_idx_path=str(head_idx_path),
        head_idx_sha256=digests[head_idx_path],
        layer_score_path=str(layer_score_path),
        layer_score_sha256=digests[layer_score_path],
        important_heads=important_heads,
        avg_score=avg_score,
    )


def layer_budgets(
    base_s: int,
    calibration: CompressKVCalibration,
    *,
    upstream_root: Optional[str] = None,
) -> List[int]:
    """Upstream's per-layer budgets at the bench's per-head budget s: total ``s * n_layers``,
    ``min_tokens = 32``, ``max_tokens = 3 * s`` (upstream pred_compresskv.py:199)."""
    base_s = int(base_s)
    if base_s < 1:
        raise CompressKVPortError("kept_tokens_per_kv_head must be an integer of at least 1")
    budgets = error_aware_layer_budget_allocation(
        calibration.avg_score,
        base_s * calibration.n_layers,
        MIN_TOKENS,
        base_s * MAX_TOKENS_MULTIPLE,
        upstream_root=upstream_root,
    )
    # Upstream asserts this for its last layer when the cluster is built (snapkv_utils.py:31);
    # every layer is checked here, since a budget at or below the window keeps nothing.
    if min(budgets) - WINDOW_SIZE <= 0:
        raise CompressKVPortError(
            f"a CompressKV layer budget ({min(budgets)}) does not exceed the window size "
            f"{WINDOW_SIZE}"
        )
    return budgets


# =========================================================================== #
# Selection: upstream's update_kv, with its kept positions read back exactly.
# =========================================================================== #


def upstream_cluster(
    budgets: Sequence[int],
    important_heads: Sequence[Sequence[int]],
    *,
    window_size: int = WINDOW_SIZE,
    kernel_size: int = KERNEL_SIZE,
    pooling: str = POOLING,
    first_k: int = FIRST_K,
    upstream_root: Optional[str] = None,
) -> Any:
    """An instance of upstream's ``compresskvCluster`` for the given per-layer budgets and
    per-layer calibrated head rows."""
    cluster_class = load_upstream(upstream_root).cluster_class
    return cluster_class(
        window_size=window_size,
        max_capacity_prompt_layer_adaptive=[int(b) for b in budgets],
        kernel_size=kernel_size,
        pooling=pooling,
        important_heads=[list(row) for row in important_heads],
        first_k=first_k,
    )


def upstream_kept_positions(
    cluster: Any,
    key_states: torch.Tensor,
    query_states: torch.Tensor,
    num_key_value_groups: int,
    layer_idx: int,
) -> Tuple[torch.Tensor, str]:
    """(positions, branch): the positions upstream's ``update_kv`` keeps for this layer, in
    upstream's order, and ``"compressed"`` or ``"early_return"``.

    The values tensor is a float32 position probe, so the returned values spell out the kept
    positions; both cross-checks described in the module docstring are asserted.
    """
    bsz, n_kv, q_len, head_dim = key_states.shape
    if bsz != 1:
        raise CompressKVPortError("the CompressKV port supports batch size 1 only")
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
        raise CompressKVPortError("upstream returned different positions for different KV heads")
    positions = recovered[0]
    if not torch.equal(keys_out, key_states[:, :, positions, :]):
        raise CompressKVPortError("the recovered positions do not reproduce upstream's keys")
    early = int(keys_out.shape[-2]) == q_len and bool(
        torch.equal(positions, torch.arange(q_len, device=positions.device))
    )
    return positions, ("early_return" if early else "compressed")


def compresskv_kept_positions(
    key_states: torch.Tensor,
    query_states: torch.Tensor,
    num_key_value_groups: int,
    layer_budget: int,
    important_head_row: Sequence[int],
    window_size: int = WINDOW_SIZE,
    kernel_size: int = KERNEL_SIZE,
    pooling: str = POOLING,
    first_k: int = FIRST_K,
    *,
    upstream_root: Optional[str] = None,
) -> Optional[torch.Tensor]:
    """The kept positions ``(1, layer_budget)`` of one layer in upstream's order (top-k, then
    the window), or ``None`` when upstream leaves the layer uncompressed (q_len below the
    budget). Runs upstream's ``update_kv`` on a one-layer cluster built from this layer's
    budget and calibrated head row."""
    cluster = upstream_cluster(
        [int(layer_budget)],
        [list(important_head_row)],
        window_size=window_size,
        kernel_size=kernel_size,
        pooling=pooling,
        first_k=first_k,
        upstream_root=upstream_root,
    )
    positions, branch = upstream_kept_positions(
        cluster, key_states, query_states, num_key_value_groups, 0
    )
    if branch == "early_return":
        return None
    return positions.unsqueeze(0)


def compresskv_indices(
    key_states: torch.Tensor,
    query_states: torch.Tensor,
    num_key_value_groups: int,
    layer_budget: int,
    important_head_row: Sequence[int],
    window_size: int = WINDOW_SIZE,
    kernel_size: int = KERNEL_SIZE,
    pooling: str = POOLING,
    first_k: int = FIRST_K,
    *,
    upstream_root: Optional[str] = None,
) -> Optional[torch.Tensor]:
    """The top-k part of the kept positions, ``(1, layer_budget - window_size)``, or ``None``
    on upstream's early return."""
    kept = compresskv_kept_positions(
        key_states,
        query_states,
        num_key_value_groups,
        layer_budget,
        important_head_row,
        window_size=window_size,
        kernel_size=kernel_size,
        pooling=pooling,
        first_k=first_k,
        upstream_root=upstream_root,
    )
    return None if kept is None else kept[:, : kept.shape[-1] - window_size]


def window_query_tensor(query_window: torch.Tensor, q_len: int) -> torch.Tensor:
    """A query tensor of length ``q_len`` holding ``query_window`` in its last rows and zeros
    elsewhere: everything ``update_kv`` reads from the queries (interpretation I1)."""
    bsz, n_heads, window, head_dim = query_window.shape
    full = query_window.new_zeros((bsz, n_heads, int(q_len), head_dim))
    full[:, :, -window:, :] = query_window
    return full


# =========================================================================== #
# The reading-time press (kvpress BasePress form).
# =========================================================================== #

try:
    from transformers.models.llama.modeling_llama import rotate_half

    from kvpress.presses.base_press import BasePress
    from kvpress.utils import get_prerope_query_states

    _KVPRESS_AVAILABLE = True
except Exception:  # pragma: no cover - kvpress is a hard bench dependency in practice
    _KVPRESS_AVAILABLE = False


if _KVPRESS_AVAILABLE:

    @dataclass
    class CompressKVPortPress(BasePress):
        """CompressKV as a bench arm: upstream's per-layer budgets and upstream's selection,
        executed from the user's copy of upstream (``KVBENCH_COMPRESSKV_SRC``).

        Built by runner/factories.py from the registry_id -> constructor map (registry id
        ``compresskv_port``) and bound by the same translation rule as every reading-time
        arm. The bound ``compression_ratio`` is recorded but never read: upstream's budget is
        absolute and comes from the run's ``kept_tokens_per_kv_head``.
        """

        kept_tokens_per_kv_head: int = 0
        compression_ratio: float = 0.0
        scores_dir: Optional[str] = None
        upstream_root: Optional[str] = None
        window_size: int = WINDOW_SIZE
        kernel_size: int = KERNEL_SIZE
        pooling: str = POOLING
        first_k: int = FIRST_K
        # Filled at attachment: which upstream copy, artifacts and budgets a run used.
        upstream_record: dict = field(default_factory=dict)
        calibration_record: dict = field(default_factory=dict)
        budget_record: dict = field(default_factory=dict)

        @property
        def identifier(self) -> str:
            return "compresskv-port-v1"

        def __post_init__(self) -> None:
            if (
                isinstance(self.kept_tokens_per_kv_head, bool)
                or not isinstance(self.kept_tokens_per_kv_head, int)
                or self.kept_tokens_per_kv_head < 1
            ):
                raise CompressKVPortError("kept_tokens_per_kv_head must be an integer of at least 1")
            for name, expected in (
                ("window_size", WINDOW_SIZE),
                ("kernel_size", KERNEL_SIZE),
                ("first_k", FIRST_K),
            ):
                value = getattr(self, name)
                if isinstance(value, bool) or not isinstance(value, int) or value != expected:
                    raise CompressKVPortError(
                        f"{name} is fixed at upstream's value {expected}; got {value!r}"
                    )
            if self.pooling != POOLING:
                raise CompressKVPortError(
                    f"pooling is fixed at upstream's default {POOLING!r}; got {self.pooling!r}"
                )
            # One rectangle per layer, ragged across layers: the reading-time seams must open
            # the per-layer mask scope (runner/perlayer_masks.py), as for ContourKVPerLayer.
            self.requires_perlayer_masks = True
            self._cluster: Any = None
            self._budgets: Optional[List[int]] = None

        # ------------------------------------------------------------ attachment
        def post_init_from_model(self, model) -> None:
            """Load and verify upstream, check eligibility, load the calibration and build the
            budgets, before any hook fires; an ineligible model is refused here."""
            upstream = load_upstream(self.upstream_root)
            repository_id = str(getattr(model.config, "name_or_path", "") or "")
            calibration = load_calibration(
                repository_id, self.scores_dir, upstream_root=self.upstream_root
            )
            config = model.config
            n_layers = int(config.num_hidden_layers)
            n_heads = int(config.num_attention_heads)
            if n_layers != calibration.n_layers:
                raise CompressKVPortError(
                    f"the loaded checkpoint has {n_layers} layers but the CompressKV artifacts "
                    f"for {calibration.artifact_stem} carry {calibration.n_layers}"
                )
            if n_heads != len(calibration.important_heads[0]):
                raise CompressKVPortError(
                    f"the loaded checkpoint has {n_heads} attention heads but the CompressKV "
                    f"head_idx rows for {calibration.artifact_stem} carry "
                    f"{len(calibration.important_heads[0])}"
                )
            budgets = layer_budgets(
                self.kept_tokens_per_kv_head, calibration, upstream_root=self.upstream_root
            )
            self._cluster = upstream_cluster(
                budgets,
                calibration.important_heads,
                window_size=self.window_size,
                kernel_size=self.kernel_size,
                pooling=self.pooling,
                first_k=self.first_k,
                upstream_root=self.upstream_root,
            )
            self._budgets = budgets
            self.upstream_record = upstream.provenance()
            self.calibration_record = calibration.provenance()
            self.budget_record = {
                "kept_tokens_per_kv_head": int(self.kept_tokens_per_kv_head),
                "min_tokens": MIN_TOKENS,
                "max_tokens": int(self.kept_tokens_per_kv_head) * MAX_TOKENS_MULTIPLE,
                "total_budget": int(self.kept_tokens_per_kv_head) * n_layers,
                "per_layer_budget": list(budgets),
                "per_layer_budget_sum": int(sum(budgets)),
            }
            if self.budget_record["per_layer_budget_sum"] != self.budget_record["total_budget"]:
                raise CompressKVPortError(
                    "upstream's allocator did not spend the budget exactly: "
                    f"{self.budget_record['per_layer_budget_sum']} vs "
                    f"{self.budget_record['total_budget']}"
                )

        # ------------------------------------------------------------ compression
        def compress(
            self,
            module: nn.Module,
            hidden_states: torch.Tensor,
            keys: torch.Tensor,
            values: torch.Tensor,
            attentions: torch.Tensor,
            kwargs: dict,
        ):
            """One layer's eviction, called by ``BasePress.forward_hook``. ``attentions`` is
            ignored: upstream computes its own window attention from queries and keys."""
            if self._cluster is None or self._budgets is None:
                raise CompressKVPortError(
                    "the press was not initialised from a model; attach it with "
                    "`with press(model):` so the calibration loads before any layer runs"
                )
            bsz, n_kv, k_len, head_dim = keys.shape
            if bsz != 1:
                raise CompressKVPortError("the CompressKV port supports batch size 1 only")
            q_len = int(hidden_states.shape[1])
            if k_len != q_len:
                raise CompressKVPortError(
                    f"CompressKV expects one prefill forward over the whole context: this "
                    f"layer sees {k_len} cached keys against a {q_len}-token forward"
                )
            layer_idx = int(module.layer_idx)
            if q_len <= self.window_size:
                return keys, values  # shorter than the window: upstream leaves it as is
            num_heads = int(module.config.num_attention_heads)
            query_states = window_query_tensor(
                self._window_queries(module, hidden_states, kwargs), q_len
            )
            positions, branch = upstream_kept_positions(
                self._cluster, keys, query_states, num_heads // int(n_kv), layer_idx
            )
            if branch == "early_return":
                return keys, values
            return keys[:, :, positions, :], values[:, :, positions, :]

        def _window_queries(self, module, hidden_states, kwargs) -> torch.Tensor:
            """The post-rotary window query rows, recomputed the pinned-SnapKV way (I1)."""
            window = int(self.window_size)
            query_states = get_prerope_query_states(module, hidden_states[:, -window:])
            cos, sin = kwargs["position_embeddings"]
            cos, sin = cos[:, -window:], sin[:, -window:]
            return (query_states * cos.unsqueeze(1)) + (rotate_half(query_states) * sin.unsqueeze(1))
