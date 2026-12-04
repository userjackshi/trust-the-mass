"""The committed float64 scale-relative Cholesky fallback for the pinned
leverage-score press (the Compactor score path).

CPU-only, no weights, no network. The tests prove the defect at the pin with a
deterministic reproduction (a massive-scale near-singular Gram matrix of exactly
the kind Qwen3 massive-activation keys produce on degenerate content), that the
fallback resolves it while staying BITWISE inert wherever the pinned ladder
succeeds, that foreign RuntimeErrors pass through, and that the repair is
idempotent. The module binding is restored after every test.
"""

from __future__ import annotations

import platform

import pytest
import torch

from kvbench.runner.compat import apply_compactor_cholesky_fallback_shim

_PINNED_UPSTREAM = None


def _pinned_upstream():
    """The genuine upstream function object, captured once before any rebinding."""
    global _PINNED_UPSTREAM
    if _PINNED_UPSTREAM is None:
        from kvpress.presses.leverage_press import LeverageScorePress

        candidate = LeverageScorePress.chol_with_jitter
        assert not getattr(candidate, "_kvbench_chol_fallback", False)
        _PINNED_UPSTREAM = candidate
    return _PINNED_UPSTREAM


def _restore_upstream_binding() -> None:
    from kvpress.presses.leverage_press import LeverageScorePress

    LeverageScorePress.chol_with_jitter = staticmethod(_pinned_upstream())


def teardown_function(function) -> None:  # noqa: ANN001 (pytest xunit hook)
    _restore_upstream_binding()


def _degenerate_massive_gram() -> torch.Tensor:
    """A float32 Gram matrix that defeats the pinned absolute ladder.

    An exactly-duplicated sketch column makes the true Gram singular, and the
    3e5 entry scale puts the matrix at ~1e11 -- the pinned ladder's largest
    absolute jitter (10) is ~1e-10 of the scale, below the float32 rounding
    floor, so every one of its five tries fails. Seeded and CPU-deterministic.
    """
    generator = torch.Generator().manual_seed(20260723)
    sketch = torch.randn(256, 8, generator=generator)
    sketch[:, 1] = sketch[:, 0]
    sketch = sketch * 3e5
    gram = (sketch.T @ sketch).to(torch.float32)
    return 0.5 * (gram + gram.T)


def _benign_gram() -> torch.Tensor:
    generator = torch.Generator().manual_seed(20260724)
    sketch = torch.randn(64, 8, generator=generator)
    gram = (sketch.T @ sketch).to(torch.float32)
    return 0.5 * (gram + gram.T) + 0.1 * torch.eye(8)


# --------------------------------------------------------------------------- #
# (a) Reproduction: the defect is live at the pin
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(
    not (platform.system() == "Linux" and platform.machine() == "x86_64"),
    reason="whether the pinned ladder fails depends on the LAPACK build; reproduced on Linux x86_64",
)
def test_pinned_ladder_exhausts_on_massive_degenerate_gram() -> None:
    _restore_upstream_binding()
    with pytest.raises(RuntimeError, match="Cholesky failed"):
        _pinned_upstream()(_degenerate_massive_gram(), jitter=1e-2, max_tries=5)


# --------------------------------------------------------------------------- #
# (b) The repair
# --------------------------------------------------------------------------- #


def test_fallback_resolves_the_reproduction_and_returns_original_dtype() -> None:
    from kvpress.presses.leverage_press import LeverageScorePress

    _restore_upstream_binding()
    assert apply_compactor_cholesky_fallback_shim() is True
    gram = _degenerate_massive_gram()
    factor = LeverageScorePress.chol_with_jitter(gram, jitter=1e-2, max_tries=5)
    assert factor.dtype == gram.dtype
    assert bool(torch.isfinite(factor).all())
    # L L^T reconstructs the matrix up to the disclosed relative jitter (<=1e-5
    # of the mean diagonal) plus float32 rounding at the matrix scale.
    reconstruction = factor @ factor.T
    scale = float(gram.diagonal().abs().mean())
    assert float((reconstruction - gram).abs().max()) <= 1e-4 * scale


def test_fallback_reaches_the_top_ridge_rungs_on_an_exactly_singular_gram() -> None:
    """A Gram with an explicit negative eigenvalue at 2e-4 of its scale (the measured
    profile of real failures: exactly-singular sketch plus float32
    formation noise) defeats the pinned ladder AND the sub-1e-5 rungs; the extended
    1e-3 rung resolves it."""
    from kvpress.presses.leverage_press import LeverageScorePress

    _restore_upstream_binding()
    generator = torch.Generator().manual_seed(20260725)
    basis, _ = torch.linalg.qr(torch.randn(8, 8, generator=generator, dtype=torch.float64))
    eigenvalues = torch.tensor([1e11] * 7 + [-2e7], dtype=torch.float64)  # -2e-4 of scale
    gram = (basis @ torch.diag(eigenvalues) @ basis.T).to(torch.float32)
    gram = 0.5 * (gram + gram.T)
    with pytest.raises(RuntimeError, match="Cholesky failed"):
        _pinned_upstream()(gram, jitter=1e-2, max_tries=5)
    apply_compactor_cholesky_fallback_shim()
    factor = LeverageScorePress.chol_with_jitter(gram, jitter=1e-2, max_tries=5)
    assert factor.dtype == gram.dtype
    assert bool(torch.isfinite(factor).all())


def test_projection_rung_resolves_bf16_scale_indefiniteness() -> None:
    """A Gram with lambda_min at -5e-2 of its scale (the bf16 sketch-formation noise
    profile that defeated every ridge rung) resolves via the
    nearest-PSD projection, and the factor reconstructs a PSD matrix whose resolvable
    eigenvalues match the input's to float32 precision."""
    from kvpress.presses.leverage_press import LeverageScorePress

    _restore_upstream_binding()
    generator = torch.Generator().manual_seed(20260726)
    basis, _ = torch.linalg.qr(torch.randn(8, 8, generator=generator, dtype=torch.float64))
    eigenvalues = torch.tensor([1e11] * 7 + [-5e9], dtype=torch.float64)  # -5e-2 of scale
    gram = (basis @ torch.diag(eigenvalues) @ basis.T).to(torch.float32)
    gram = 0.5 * (gram + gram.T)
    with pytest.raises(RuntimeError, match="Cholesky failed"):
        _pinned_upstream()(gram, jitter=1e-2, max_tries=5)
    apply_compactor_cholesky_fallback_shim()
    factor = LeverageScorePress.chol_with_jitter(gram, jitter=1e-2, max_tries=5)
    assert bool(torch.isfinite(factor).all())
    reconstruction = (factor.double() @ factor.double().T)
    top = torch.linalg.eigvalsh(reconstruction)[-7:]
    assert bool(torch.allclose(top, eigenvalues[:7].sort().values, rtol=1e-3))


def test_fallback_handles_the_batched_call_shape() -> None:
    from kvpress.presses.leverage_press import LeverageScorePress

    _restore_upstream_binding()
    apply_compactor_cholesky_fallback_shim()
    batched = torch.stack(
        [torch.stack([_degenerate_massive_gram(), _degenerate_massive_gram()])]
    )  # (1, 2, k, k), the press's (B, H, k, k) layout
    factor = LeverageScorePress.chol_with_jitter(batched, jitter=1e-2, max_tries=5)
    assert factor.shape == batched.shape
    assert bool(torch.isfinite(factor).all())


def test_wrapper_is_bitwise_inert_where_the_pin_succeeds() -> None:
    from kvpress.presses.leverage_press import LeverageScorePress

    _restore_upstream_binding()
    gram = _benign_gram()
    pinned_factor = _pinned_upstream()(gram, jitter=1e-2, max_tries=5)
    apply_compactor_cholesky_fallback_shim()
    wrapped_factor = LeverageScorePress.chol_with_jitter(gram, jitter=1e-2, max_tries=5)
    assert torch.equal(pinned_factor, wrapped_factor)


# --------------------------------------------------------------------------- #
# (c) Containment: foreign errors pass through; the repair is idempotent
# --------------------------------------------------------------------------- #


def test_foreign_runtime_errors_pass_through(monkeypatch) -> None:
    from kvpress.presses.leverage_press import LeverageScorePress

    def _unrelated_failure(G, jitter=0.0, max_tries=5):
        raise RuntimeError("boom, not the ladder")

    _restore_upstream_binding()
    monkeypatch.setattr(
        LeverageScorePress, "chol_with_jitter", staticmethod(_unrelated_failure)
    )
    assert apply_compactor_cholesky_fallback_shim() is True
    with pytest.raises(RuntimeError, match="boom, not the ladder"):
        LeverageScorePress.chol_with_jitter(_benign_gram())


def test_shim_is_idempotent() -> None:
    from kvpress.presses.leverage_press import LeverageScorePress

    _restore_upstream_binding()
    assert apply_compactor_cholesky_fallback_shim() is True
    installed = LeverageScorePress.__dict__["chol_with_jitter"]
    assert apply_compactor_cholesky_fallback_shim() is False
    assert LeverageScorePress.__dict__["chol_with_jitter"] is installed
