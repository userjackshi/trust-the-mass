"""The in-process KVzapConfig config-lifecycle shim.

These tests are CPU-only and touch no weights and no network. They prove the
kvpress 0.5.4 config defect exists at the pin (a reproduction, so the test of the
fix can fail), that the bench shim repairs it, that the repair is
idempotent, and that it reaches exactly KVzapConfig -- other roster
presses are left alone. The class attribute is restored to its broken upstream
default after every test so nothing leaks across the suite.
"""

from __future__ import annotations

import json

import pytest

from kvbench.runner.compat import apply_kvzap_config_shim


# Plausible small surrogate-scorer dimensions; any positive ints exercise the
# same keyword-only construction path that the transformers lifecycle trips on.
_INPUT_DIM = 8
_OUTPUT_DIM = 4
_N_MODULES = 2


def _restore_upstream_default() -> None:
    """Return KVzapConfig to its exact broken upstream state.

    The pinned kvpress never sets ``has_no_defaults_at_init`` on KVzapConfig; it
    inherits ``False`` from PretrainedConfig. Deleting any shim-set class
    attribute reproduces that pristine, defect-bearing default so test order can
    never mask the reproduction.
    """
    from kvpress.presses.kvzap_press import KVzapConfig

    if "has_no_defaults_at_init" in KVzapConfig.__dict__:
        del KVzapConfig.has_no_defaults_at_init


def teardown_function(function) -> None:  # noqa: ANN001 (pytest xunit hook)
    _restore_upstream_default()


# --------------------------------------------------------------------------- #
# (a) Reproduction: the defect is live at the pin
# --------------------------------------------------------------------------- #


def test_kvzap_config_serialization_raises_at_the_pin() -> None:
    from kvpress.presses.kvzap_press import KVzapConfig

    # Restore the broken upstream default explicitly so this proof cannot be
    # masked by a prior test having already applied the shim.
    _restore_upstream_default()
    assert KVzapConfig.has_no_defaults_at_init is False

    # Construction itself succeeds; the defect lives in the serialization
    # lifecycle, which transformers 5.2.0 drives via a no-argument reconstruct.
    config = KVzapConfig(
        input_dim=_INPUT_DIM, output_dim=_OUTPUT_DIM, n_modules=_N_MODULES
    )
    assert config.input_dim == _INPUT_DIM

    with pytest.raises(TypeError, match="required keyword-only argument"):
        config.to_diff_dict()
    with pytest.raises(TypeError, match="required keyword-only argument"):
        config.to_json_string()


# --------------------------------------------------------------------------- #
# (b) Fix: the shim repairs the same call and round-trips the required values
# --------------------------------------------------------------------------- #


def test_shim_makes_serialization_succeed_and_round_trips() -> None:
    from kvpress.presses.kvzap_press import KVzapConfig

    _restore_upstream_default()
    changed = apply_kvzap_config_shim()
    assert changed is True
    assert KVzapConfig.has_no_defaults_at_init is True

    config = KVzapConfig(
        input_dim=_INPUT_DIM, output_dim=_OUTPUT_DIM, n_modules=_N_MODULES
    )
    diff = config.to_diff_dict()
    assert diff["input_dim"] == _INPUT_DIM
    assert diff["output_dim"] == _OUTPUT_DIM
    assert diff["n_modules"] == _N_MODULES

    # to_json_string is the exact production sub-path; it must round-trip too.
    reparsed = json.loads(config.to_json_string())
    assert reparsed["input_dim"] == _INPUT_DIM
    assert reparsed["output_dim"] == _OUTPUT_DIM
    assert reparsed["n_modules"] == _N_MODULES


# --------------------------------------------------------------------------- #
# (c) Idempotence: a second application is a no-op and behavior stays stable
# --------------------------------------------------------------------------- #


def test_shim_is_idempotent() -> None:
    from kvpress.presses.kvzap_press import KVzapConfig

    _restore_upstream_default()
    assert apply_kvzap_config_shim() is True  # first call flips the flag
    assert apply_kvzap_config_shim() is False  # second call changes nothing
    assert KVzapConfig.has_no_defaults_at_init is True

    # Behavior is stable after repeated application.
    config = KVzapConfig(
        input_dim=_INPUT_DIM, output_dim=_OUTPUT_DIM, n_modules=_N_MODULES
    )
    assert config.to_diff_dict()["n_modules"] == _N_MODULES


# --------------------------------------------------------------------------- #
# (d) Scope: the blast radius is exactly KVzapConfig; other presses are untouched
# --------------------------------------------------------------------------- #


def test_shim_leaves_other_roster_presses_untouched() -> None:
    from kvpress import PyramidKVPress, SnapKVPress, TOVAPress
    from kvpress.presses.kvzap_press import KVzapConfig

    others = (SnapKVPress, TOVAPress, PyramidKVPress)

    # These roster presses are ScorerPress dataclasses, not PretrainedConfig
    # subclasses, so the config-lifecycle flag is not even part of their surface.
    _restore_upstream_default()
    before = {cls: "has_no_defaults_at_init" in cls.__dict__ for cls in others}
    assert not any(before.values())

    # Apply the shim: it must flip KVzapConfig and nothing else.
    assert apply_kvzap_config_shim() is True
    assert KVzapConfig.has_no_defaults_at_init is True

    for cls in others:
        assert ("has_no_defaults_at_init" in cls.__dict__) == before[cls]
        assert not hasattr(cls, "has_no_defaults_at_init")
        assert cls() is not None  # still constructs no-arg, unaffected


# --------------------------------------------------------------------------- #
# Wiring: the press factory applies the shim on the kvzap family only
# --------------------------------------------------------------------------- #


def test_press_factory_applies_shim_on_kvzap_path_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kvbench.runner import factories

    calls: dict[str, int] = {"shim": 0}
    fetched: list[str] = []

    def spy_shim() -> bool:
        calls["shim"] += 1
        return True

    def spy_official_press(source, registry_id, ratio):
        fetched.append(registry_id)
        return ("press", registry_id)

    monkeypatch.setattr(factories, "apply_kvzap_config_shim", spy_shim)
    monkeypatch.setattr(factories, "official_press", spy_official_press)

    factory = factories.make_press_factory(harness_source=None)  # type: ignore[arg-type]

    def _config(registry_id: str) -> dict:
        return {
            "experiment": {
                "method": {"registry_id": registry_id, "attachment": "reading_time"}
            }
        }

    # A kvzap-family id applies the shim before the registry fetch.
    factory(_config("kvzap_mlp_head"))
    assert calls["shim"] == 1
    assert fetched == ["kvzap_mlp_head"]

    # A non-kvzap id never touches the shim.
    factory(_config("snapkv"))
    assert calls["shim"] == 1
    assert fetched == ["kvzap_mlp_head", "snapkv"]
