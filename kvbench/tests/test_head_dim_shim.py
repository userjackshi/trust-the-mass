"""The missing-head_dim config shim for Qwen2-class models.

CPU-only, no weights, no network. Proves the defect surface at the pin (the
roster CriticalKV press reads ``config.head_dim`` unguarded while Qwen2Config
does not store it), that the shim sets exactly the model's derived value, that
configs already carrying the attribute are untouched, and that ambiguous
configs are left alone so the original loud failure survives.
"""

from __future__ import annotations

import inspect

from kvbench.runner.compat import apply_missing_head_dim_config_shim


class _ConfigStub:
    def __init__(self, **fields):
        for name, value in fields.items():
            setattr(self, name, value)


def test_criticalkv_reads_head_dim_unguarded_at_the_pin() -> None:
    from kvpress.presses import criticalkv_press

    source = inspect.getsource(criticalkv_press)
    assert "config.head_dim" in source


def test_qwen2_config_lacks_head_dim_at_the_pin() -> None:
    from transformers import Qwen2Config

    config = Qwen2Config()
    assert getattr(config, "head_dim", None) is None


def test_shim_sets_the_derived_value_on_qwen2() -> None:
    from transformers import Qwen2Config

    config = Qwen2Config(hidden_size=3584, num_attention_heads=28)
    assert apply_missing_head_dim_config_shim(config) is True
    assert config.head_dim == 128  # 3584 / 28, the value Qwen2 attention uses
    assert apply_missing_head_dim_config_shim(config) is False  # idempotent


def test_shim_leaves_existing_head_dim_untouched() -> None:
    config = _ConfigStub(hidden_size=4096, num_attention_heads=32, head_dim=64)
    assert apply_missing_head_dim_config_shim(config) is False
    assert config.head_dim == 64  # a stored (even unusual) value is authoritative


def test_shim_refuses_ambiguous_derivations() -> None:
    indivisible = _ConfigStub(hidden_size=100, num_attention_heads=7)
    assert apply_missing_head_dim_config_shim(indivisible) is False
    assert getattr(indivisible, "head_dim", None) is None
    empty = _ConfigStub()
    assert apply_missing_head_dim_config_shim(empty) is False
