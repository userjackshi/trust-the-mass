"""The CompressKV port against upstream's own code (runs only with KVBENCH_COMPRESSKV_SRC set).

Upstream (github.com/TUDa-HWAI/CompressKV at 4838455a) ships no license, so it is not part of
this repository; point KVBENCH_COMPRESSKV_SRC at your copy to run these tests. CPU only.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
import torch

from kvbench.presses import compresskv_port as port

_SRC = os.environ.get("KVBENCH_COMPRESSKV_SRC")
pytestmark = pytest.mark.skipif(
    not _SRC, reason="set KVBENCH_COMPRESSKV_SRC to a copy of upstream CompressKV at 4838455a"
)

_MODELS = {
    "meta-llama/Llama-3.1-8B-Instruct": dict(n_heads=32, n_kv=8, head_dim=128, n_layers=32),
    "Qwen/Qwen2.5-7B-Instruct": dict(n_heads=28, n_kv=4, head_dim=128, n_layers=28),
}


def _tensors(n_heads, n_kv, q_len, head_dim, dtype, seed, tie=False):
    generator = torch.Generator().manual_seed(seed)
    query = torch.randn((1, n_heads, q_len, head_dim), generator=generator)
    if tie:  # repeated key rows give exactly tied scores, so top-k must break ties
        bank = torch.randn((1, n_kv, 8, head_dim), generator=generator)
        key = bank.repeat(1, 1, q_len // 8 + 1, 1)[:, :, :q_len, :].contiguous()
    else:
        key = torch.randn((1, n_kv, q_len, head_dim), generator=generator)
    return query.to(dtype), key.to(dtype)


def test_upstream_copy_is_verified_and_recorded() -> None:
    upstream = port.load_upstream()
    record = upstream.provenance()
    assert record["snapkv_utils_sha256"] == port.UPSTREAM_SNAPKV_UTILS_SHA256
    assert record["allocator_file_sha256"] == port.UPSTREAM_ALLOCATOR_SHA256
    assert record["upstream_commit"] == port.UPSTREAM_COMMIT
    for repository_id in sorted(_MODELS):
        calibration = port.load_calibration(repository_id).provenance()
        for kind in ("head_idx", "layer_score"):
            name = Path(calibration[f"{kind}_path"]).name
            assert calibration[f"{kind}_sha256"] == port.UPSTREAM_CALIBRATION_SHA256[name]


@pytest.mark.parametrize(
    "edited", [port.UPSTREAM_SNAPKV_UTILS, port.UPSTREAM_ALLOCATOR_FILE]
)
def test_a_modified_copy_is_refused(tmp_path: Path, edited: Path) -> None:
    source = Path(_SRC)
    for relative in (port.UPSTREAM_SNAPKV_UTILS, port.UPSTREAM_ALLOCATOR_FILE):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, tmp_path / relative)
    with (tmp_path / edited).open("a", encoding="utf-8") as handle:
        handle.write("\n# edited\n")
    with pytest.raises(port.CompressKVPortError, match="SHA-256"):
        port.load_upstream(str(tmp_path))


def test_modified_calibration_is_refused(tmp_path: Path) -> None:
    source = Path(_SRC) / "scores"
    for name in port.UPSTREAM_CALIBRATION_SHA256:
        shutil.copyfile(source / name, tmp_path / name)
    port.load_calibration("Qwen/Qwen2.5-7B-Instruct", str(tmp_path))  # unedited: accepted
    edited = tmp_path / "Qwen2.5-7B-Instruct_layer_score.jsonl"
    edited.write_text(edited.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(port.CompressKVPortError, match="SHA-256"):
        port.load_calibration("Qwen/Qwen2.5-7B-Instruct", str(tmp_path))


def test_missing_copy_is_refused_with_instructions(monkeypatch) -> None:
    monkeypatch.delenv("KVBENCH_COMPRESSKV_SRC", raising=False)
    with pytest.raises(port.CompressKVPortError, match="KVBENCH_COMPRESSKV_SRC"):
        port.resolve_upstream_root()


def test_ineligible_model_is_refused() -> None:
    with pytest.raises(port.CompressKVPortError, match="INELIGIBLE"):
        port.artifact_stem_for("Qwen/Qwen3-8B")


@pytest.mark.parametrize("repository_id", sorted(_MODELS))
@pytest.mark.parametrize("base_s", [32, 128])
def test_layer_budgets_spend_exactly_the_uniform_total(repository_id: str, base_s: int) -> None:
    calibration = port.load_calibration(repository_id)
    budgets = port.layer_budgets(base_s, calibration)
    assert len(budgets) == _MODELS[repository_id]["n_layers"]
    assert sum(budgets) == base_s * calibration.n_layers
    assert min(budgets) >= port.MIN_TOKENS and max(budgets) <= 3 * base_s
    if base_s == 32:
        assert set(budgets) == {32}  # upstream's minimum equals s: the allocation is uniform


@pytest.mark.parametrize("repository_id", sorted(_MODELS))
def test_kept_positions_match_upstream(repository_id: str) -> None:
    facts = _MODELS[repository_id]
    calibration = port.load_calibration(repository_id)
    budgets = port.layer_budgets(128, calibration)
    full = port.upstream_cluster(budgets, calibration.important_heads)
    groups = facts["n_heads"] // facts["n_kv"]
    seed = 0
    branches = set()
    for dtype in (torch.float32, torch.bfloat16):
        for q_len, tie in ((16, False), (256, False), (1024, False), (100, True)):
            for layer in (0, facts["n_layers"] - 1):
                seed += 1
                query, key = _tensors(
                    facts["n_heads"], facts["n_kv"], q_len, facts["head_dim"], dtype, seed, tie
                )
                expected, branch = port.upstream_kept_positions(full, key, query, groups, layer)
                branches.add(branch)
                kept = port.compresskv_kept_positions(
                    key, query, groups, budgets[layer], calibration.important_heads[layer]
                )
                if branch == "early_return":
                    assert kept is None and q_len < budgets[layer]
                    continue
                assert torch.equal(kept[0], expected)  # in upstream's order
                assert kept.shape[-1] == budgets[layer]
                # the press hands upstream only the 8 window query rows
                window_only = port.window_query_tensor(query[:, :, -8:, :], q_len)
                pressed, _ = port.upstream_kept_positions(full, key, window_only, groups, layer)
                assert torch.equal(pressed, expected)
    assert branches == {"early_return", "compressed"}


def test_press_end_to_end_on_a_tiny_model() -> None:
    from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=128, hidden_size=256, intermediate_size=128, num_hidden_layers=32,
        num_attention_heads=32, num_key_value_heads=8, head_dim=8, max_position_embeddings=2048,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config).eval()
    model.config.name_or_path = "meta-llama/Llama-3.1-8B-Instruct"
    ids = torch.randint(0, 128, (1, 300), generator=torch.Generator().manual_seed(1))
    for base_s in (32, 128):
        press = port.CompressKVPortPress(kept_tokens_per_kv_head=base_s)
        cache = DynamicCache()
        with torch.no_grad(), press(model):
            model.model(input_ids=ids, past_key_values=cache)
        widths = [int(cache.layers[i].keys.shape[-2]) for i in range(config.num_hidden_layers)]
        assert widths == press.budget_record["per_layer_budget"]
        assert sum(widths) == base_s * config.num_hidden_layers
        assert press.upstream_record["snapkv_utils_sha256"] == port.UPSTREAM_SNAPKV_UTILS_SHA256
