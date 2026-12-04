from __future__ import annotations

import json
from pathlib import Path


KVBENCH_ROOT = Path(__file__).resolve().parents[1]


def _methods() -> dict:
    payload = json.loads((KVBENCH_ROOT / "configs" / "methods.json").read_text(encoding="utf-8"))
    return payload["methods"]


def test_adakv_maps_to_a_composed_registry_entry() -> None:
    method = _methods()["Ada-KV"]
    assert method["implementation"] == "kvpress"
    assert method["implementation_version"] == "0.5.4"
    assert method["registry_id"] == "adakv_snapkv"
    assert method["mapping_status"] == "kvpress_registry_composition"


def test_duo_attention_declares_its_checkpoint_alias() -> None:
    # The generic seam that presents the asserted checkpoint id to the press: the
    # pinned DuoAttention press keys PATTERNS_DICT on meta-llama/Meta-Llama-3.1-8B-Instruct.
    method = _methods()["DuoAttention"]
    assert method["press_checkpoint_alias"] == "meta-llama/Meta-Llama-3.1-8B-Instruct"


def test_fastkvzip_records_the_unreleased_gate_finding() -> None:
    # Data-only recorded refusal: upstream gates are unreleased for Llama-3.1-8B-Instruct,
    # cited with the exact error and hub URL; no code special-casing.
    note = _methods()["FastKVzip"]["note"]
    assert "The gates for the given model are not released!" in note
    assert "https://huggingface.co/Jang-Hyun/Fast-KVzip/tree/main" in note
    assert "meta-llama/Llama-3.1-8B-Instruct" in note


