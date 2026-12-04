from __future__ import annotations

from copy import deepcopy

import pytest

from kvbench.gates.harness import GateFailure, assert_hash_sensitive
from kvbench.runner.identity import IdentityError, canonical_json_bytes, config_hash
from kvbench.tests.factories import resolved_run_config


def test_canonical_hash_is_repeatable_and_key_order_independent() -> None:
    config = resolved_run_config()
    reordered = dict(reversed(list(config.items())))
    assert canonical_json_bytes(config) == canonical_json_bytes(reordered)
    assert config_hash(config) == config_hash(reordered)


def test_every_runtime_axis_changes_identity() -> None:
    base = resolved_run_config()
    variants = []
    for mutate in (
        lambda item: item["experiment"]["seeds"].__setitem__("method", 999),
        lambda item: item["experiment"]["budget"].__setitem__(
            "kept_tokens_per_kv_head", 19
        ),
        lambda item: item["dataset"].__setitem__("revision", "c" * 40),
        lambda item: item["versions"]["direct_packages"].__setitem__("numpy", "2.5.1"),
        lambda item: item["backend"].__setitem__("identifier", "test-only-other"),
        lambda item: item.__setitem__("results_store_uri", "durable://test-results/other"),
    ):
        candidate = deepcopy(base)
        mutate(candidate)
        variants.append(candidate)
    assert_hash_sensitive(config_hash, base, variants)


def test_sabotage_incomplete_hasher_is_caught() -> None:
    base = resolved_run_config()
    changed = deepcopy(base)
    changed["dataset"]["revision"] = "c" * 40

    def broken_hasher(config: dict) -> str:
        return config_hash({"schema_version": config["schema_version"]})

    with pytest.raises(GateFailure, match="hash did not change"):
        assert_hash_sensitive(broken_hasher, base, [changed])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected(value: float) -> None:
    config = resolved_run_config()
    config["backend"]["parameters"]["bad"] = value
    with pytest.raises(IdentityError, match="finite"):
        canonical_json_bytes(config)

