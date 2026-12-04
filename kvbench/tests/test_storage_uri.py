from __future__ import annotations

import pytest

from kvbench.runner.storage import StorageURIError, validate_results_store_uri


@pytest.mark.parametrize(
    "uri",
    [
        "durable://test-results/root",
        "file:///tmp/kvbench-test-results",
    ],
)
def test_absolute_credential_free_uri_is_accepted(uri: str) -> None:
    assert validate_results_store_uri(uri) == uri


@pytest.mark.parametrize(
    "uri",
    [
        "relative/path",
        "file:relative/path",
        "durable://user:pass@test-results/root",
        "durable://test-results/root?token=value",
        "durable://test-results/root#fragment",
        "durable://[invalid",
        "",
    ],
)
def test_sabotage_implicit_or_credential_bearing_uri_is_rejected(uri: str) -> None:
    with pytest.raises(StorageURIError):
        validate_results_store_uri(uri)
