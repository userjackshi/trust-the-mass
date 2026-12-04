"""The in-process kvzip tokenizer-load memoization shim.

These tests are CPU-only and touch no weights and no network. They prove the
per-example load exists at the pin (the load long RULER cells fail in without the
shim), that the bench shim memoizes exactly the press's zero-extra-argument
call shape, that any other call shape delegates uncached, that the repair is
idempotent, and that the module binding is restored after every test so nothing
leaks across the suite.
"""

from __future__ import annotations

import inspect

from kvbench.runner.compat import apply_kvzip_tokenizer_memo_shim


def _restore_upstream_binding() -> None:
    """Return the kvzip module's ``AutoTokenizer`` name to the real class."""
    import transformers
    from kvpress.presses import kvzip_press

    kvzip_press.AutoTokenizer = transformers.AutoTokenizer


def teardown_function(function) -> None:  # noqa: ANN001 (pytest xunit hook)
    _restore_upstream_binding()


# --------------------------------------------------------------------------- #
# (a) Reproduction: the per-example load is live at the pin
# --------------------------------------------------------------------------- #


def test_kvzip_call_loads_tokenizer_per_entry_at_the_pin() -> None:
    """``__call__`` contains the module-level ``AutoTokenizer.from_pretrained``
    load (one per press entry, i.e. one per example under the pinned pipeline),
    and the module binding is the real transformers class -- the exact surface
    the shim rebinds."""
    import transformers
    from kvpress.presses import kvzip_press

    _restore_upstream_binding()
    source = inspect.getsource(kvzip_press.KVzipPress.__call__)
    assert "AutoTokenizer.from_pretrained" in source
    assert kvzip_press.AutoTokenizer is transformers.AutoTokenizer


# --------------------------------------------------------------------------- #
# (b) The repair: memoized for the press's call shape, delegating otherwise
# --------------------------------------------------------------------------- #


def test_shim_memoizes_the_zero_extra_argument_shape(monkeypatch) -> None:
    from kvpress.presses import kvzip_press

    calls: list[tuple] = []

    class _CountingAutoTokenizer:
        @classmethod
        def from_pretrained(cls, name_or_path, *args, **kwargs):
            calls.append((name_or_path, args, tuple(sorted(kwargs))))
            return object()

    monkeypatch.setattr(kvzip_press, "AutoTokenizer", _CountingAutoTokenizer)
    assert apply_kvzip_tokenizer_memo_shim() is True
    facade = kvzip_press.AutoTokenizer

    first = facade.from_pretrained("model-a")
    second = facade.from_pretrained("model-a")
    assert first is second  # the press's exact call shape is served from cache
    assert len(calls) == 1

    other = facade.from_pretrained("model-b")
    assert other is not first  # distinct name_or_path -> distinct load
    assert len(calls) == 2

    facade.from_pretrained("model-a", use_fast=True)
    facade.from_pretrained("model-a", "positional")
    assert len(calls) == 4  # any extra-argument shape always delegates uncached


def test_shim_is_idempotent(monkeypatch) -> None:
    from kvpress.presses import kvzip_press

    class _FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, name_or_path, *args, **kwargs):
            return object()

    monkeypatch.setattr(kvzip_press, "AutoTokenizer", _FakeAutoTokenizer)
    assert apply_kvzip_tokenizer_memo_shim() is True
    installed = kvzip_press.AutoTokenizer
    assert apply_kvzip_tokenizer_memo_shim() is False  # second call is a no-op
    assert kvzip_press.AutoTokenizer is installed


def test_shim_leaves_the_wheel_and_other_modules_alone() -> None:
    """The rebinding is scoped to the kvzip module's global; transformers' own
    class object and the fastkvzip module (which has no AutoTokenizer name at
    all) are untouched."""
    import transformers
    from kvpress.presses import fastkvzip_press, kvzip_press

    _restore_upstream_binding()
    assert apply_kvzip_tokenizer_memo_shim() is True
    assert getattr(kvzip_press.AutoTokenizer, "_kvbench_tokenizer_memo", False)
    assert not getattr(transformers.AutoTokenizer, "_kvbench_tokenizer_memo", False)
    assert not hasattr(fastkvzip_press, "AutoTokenizer")
