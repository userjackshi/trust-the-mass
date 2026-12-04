"""In-process compatibility shims for the pinned kvpress presses.

These helpers repair library-integration defects at the pinned versions from
BENCH code only. They never edit the installed kvpress wheel, the lock, or the
venv: each shim is a class-attribute assignment executed in process memory when
a run reaches the affected press, so the pinned wheel stays byte-identical on
disk and the repair travels with this repository's source. Every shim
is idempotent and reports whether it changed anything so callers and tests can
reason about process state.
"""

from __future__ import annotations


def apply_kvzap_config_shim() -> bool:
    """Enable ``KVzapConfig.has_no_defaults_at_init`` in process memory.

    Defect (kvpress 0.5.4): ``KVzapConfig(PretrainedConfig)`` requires the
    keyword-only init arguments ``input_dim`` / ``output_dim`` / ``n_modules``
    yet never sets ``has_no_defaults_at_init = True``, so it cannot be
    reconstructed with no arguments.

    transformers 5.2.0 call sites: the config-serialization lifecycle
    reconstructs the class with no arguments whenever ``has_no_defaults_at_init``
    is falsey -- ``configuration_utils.py:845`` (``to_diff_dict`` ->
    ``self.__class__().to_dict()``) and ``configuration_utils.py:1081``
    (``_get_generation_parameters`` -> ``self.__class__().to_dict()``). The
    production attachment path ``KVzapPress.post_init_from_model`` ->
    ``KVzapModel.from_pretrained`` -> ``to_json_string`` -> ``to_diff_dict``
    therefore raises ``TypeError`` at the pin. Setting the flag selects full
    serialization (the config serializes every field instead of diffing against
    an argument-free default instance); this is the exact upstream mechanism
    transformers provides for configs that have no argument-free defaults, and
    it touches only config metadata -- no scoring, eviction, or numeric path.

    The one-line upstream mechanism is applied from bench code rather than
    patched into the installed package.

    Invariant: the pinned kvpress wheel is left byte-identical on disk. This
    shim is a class-attribute assignment in process memory only; nothing in the
    installed package, the lock, or the venv is modified.

    Returns ``True`` if this call enabled the flag (it was not already enabled),
    ``False`` if it was already enabled (idempotent no-op).
    """
    from kvpress.presses.kvzap_press import KVzapConfig

    if getattr(KVzapConfig, "has_no_defaults_at_init", False):
        return False
    KVzapConfig.has_no_defaults_at_init = True
    return True


def apply_kvzip_tokenizer_memo_shim() -> bool:
    """Memoize the kvzip module's per-example tokenizer load in process memory.

    Defect (kvpress 0.5.4): ``KVzipPress.__call__`` (kvzip_press.py:94) executes
    ``AutoTokenizer.from_pretrained(model.config.name_or_path)`` on every entry,
    and the pinned harness pipeline enters the press once per EXAMPLE -- so a
    long benchmark cell performs hundreds of identical tokenizer loads, each one
    re-resolving the repository over the network when the hub is reachable. On long
    RULER cells one of these loads eventually fails (around the 550th example), and
    transformers' missing-protobuf except clause (tokenization_utils_base.py:1901)
    masks the true exception.

    The shim rebinds the module-level ``AutoTokenizer`` name inside
    ``kvpress.presses.kvzip_press`` to a facade whose ``from_pretrained`` caches
    the constructed tokenizer per ``name_or_path`` for the exact
    zero-extra-argument call shape the press uses; any other call shape
    delegates to the real class uncached. Loading a pinned tokenizer from fixed
    local files is deterministic and the press only READS the returned
    tokenizer, so the cached object is interchangeable with a fresh load:
    scores, eviction, and every numeric path are untouched. Subclasses that
    inherit ``__call__`` (the committed ContourKV presses) resolve the same
    module binding and are covered by the same cache.

    Invariant: the pinned kvpress wheel is left byte-identical on disk; the
    rebinding exists in process memory only.

    Returns ``True`` if this call installed the facade, ``False`` if it was
    already installed (idempotent no-op).
    """
    from kvpress.presses import kvzip_press

    if getattr(kvzip_press.AutoTokenizer, "_kvbench_tokenizer_memo", False):
        return False
    real = kvzip_press.AutoTokenizer

    class _MemoizedAutoTokenizer:
        _kvbench_tokenizer_memo = True
        _cache: dict = {}

        @classmethod
        def from_pretrained(cls, name_or_path, *args, **kwargs):
            if args or kwargs:
                return real.from_pretrained(name_or_path, *args, **kwargs)
            key = str(name_or_path)
            if key not in cls._cache:
                cls._cache[key] = real.from_pretrained(name_or_path)
            return cls._cache[key]

    kvzip_press.AutoTokenizer = _MemoizedAutoTokenizer
    return True


def apply_compactor_cholesky_fallback_shim() -> bool:
    """Give the pinned leverage-score Cholesky a disclosed high-precision fallback.

    Defect (kvpress 0.5.4): ``LeverageScorePress.chol_with_jitter`` factorizes the
    sketched Gram matrix in float32 with an ABSOLUTE jitter ladder (1e-2 .. 10,
    leverage_press.py:47-56). The ladder implicitly assumes an O(1)-scale matrix.
    On Qwen3's massive-activation keys the Gram entries reach ~1e12+ and, on
    degenerate content (the RULER synthetic haystacks at >=16384; the needle
    essays pass), the matrix is additionally near-singular -- the fixed ladder
    sits orders of magnitude below both the float32 rounding floor and the
    rank-deficiency, every try fails, and the press raises ``RuntimeError:
    Cholesky failed after 5 tries``.

    The shim rebinds ``chol_with_jitter`` to a wrapper that calls the PINNED
    ladder first -- every cell where the pinned press succeeds returns its
    bitwise-identical result. Only when the pinned ladder exhausts does the
    fallback engage: the SAME already-formed matrix is refactorized in float64
    with the same escalating-jitter scheme made scale-RELATIVE (relative steps
    1e-12 .. 1e-5 of the mean diagonal, the standard formulation the absolute
    ladder approximates at unit scale), and the factor is cast back to the
    original dtype so every downstream op (the float32 ``cholesky_solve`` and
    z-scoring) runs exactly as pinned. Jitter regularization is explicitly part
    of the published algorithm; its magnitude is the method's own free
    parameter, and the fallback engages only where the alternative is no result
    at all. If even the float64 relative ladder exhausts, the ORIGINAL pinned
    error is re-raised (an honest failure). The first engagement per process
    prints one stderr notice so the run log records that the fallback fired.

    Invariant: the pinned kvpress wheel is left byte-identical on disk; the
    rebinding exists in process memory only.

    Returns ``True`` if this call installed the wrapper, ``False`` if it was
    already installed (idempotent no-op).
    """
    import sys

    import torch
    from kvpress.presses.leverage_press import LeverageScorePress

    current = LeverageScorePress.__dict__["chol_with_jitter"]
    if getattr(getattr(current, "__func__", current), "_kvbench_chol_fallback", False):
        return False
    pinned = LeverageScorePress.chol_with_jitter
    engaged = {"printed": False}

    def chol_with_jitter_with_fallback(G, jitter: float = 0.0, max_tries: int = 5):
        try:
            return pinned(G, jitter, max_tries)
        except RuntimeError as error:
            if "Cholesky failed" not in str(error):
                raise
            if not engaged["printed"]:
                engaged["printed"] = True
                print(
                    "kvbench compat: pinned Cholesky ladder exhausted; engaging the "
                    "float64 scale-relative fallback",
                    file=sys.stderr,
                )
            gram = G.to(torch.float64)
            identity = torch.eye(gram.shape[-1], device=gram.device, dtype=torch.float64)
            scale = gram.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1).clamp_min(1e-300)
            scale = scale.reshape(*scale.shape, 1, 1)
            # The ladder's top rungs (1e-4, 1e-3) exist for EXACTLY-singular Grams: on
            # degenerate content the sketch matrix itself is rank-deficient and float32
            # FORMATION noise puts lambda_min at up to ~1e-4..1e-3 of the scale (on such
            # content a ladder stopping at 1e-5 still failed). Ridge regularization at those magnitudes
            # perturbs the resolvable directions by <=0.1% ahead of the press's own
            # z-scoring; directions inside the noise floor are numerically unresolvable
            # under ANY factorization and are regularized flat, which the estimator
            # then scores as uninformative -- the honest re-raise below still guards
            # anything worse.
            for relative in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3):
                L, info = torch.linalg.cholesky_ex(
                    gram + relative * scale * identity, upper=False
                )
                if bool((info == 0).all()):
                    return L.to(G.dtype)
            # Final rung: nearest-PSD projection. The press forms its sketch in the
            # MODEL dtype (bf16 centering + matmul before the float32 cast), so on
            # degenerate content lambda_min can sit at ~1e-2 of scale below zero --
            # past any reasonable uniform ridge (a ladder ending at 1e-3 still failed).
            # Eigendecompose in float64 and clamp
            # ONLY the numerically-meaningless eigenvalues (negative or below
            # 1e-6 * lambda_max) up to that floor: every resolvable direction is
            # preserved EXACTLY, the reconstruction is strictly PD with condition
            # <= 1e6, and its Cholesky is the factor the solve consumes. This is
            # the textbook PSD repair for a Gram whose true rank the arithmetic
            # cannot resolve; the estimator's z-scoring then reads the clamped
            # directions as uninformative.
            eigenvalues, eigenvectors = torch.linalg.eigh(gram)
            floor = 1e-6 * eigenvalues.amax(dim=-1, keepdim=True).clamp_min(1e-300)
            clamped = torch.clamp(eigenvalues, min=floor)
            projected = eigenvectors @ torch.diag_embed(clamped) @ eigenvectors.mT
            projected = 0.5 * (projected + projected.mT)
            L, info = torch.linalg.cholesky_ex(projected, upper=False)
            if bool((info == 0).all()):
                return L.to(G.dtype)
            raise error

    chol_with_jitter_with_fallback._kvbench_chol_fallback = True
    LeverageScorePress.chol_with_jitter = staticmethod(chol_with_jitter_with_fallback)
    return True


def apply_missing_head_dim_config_shim(config) -> bool:
    """Store ``head_dim`` on a loaded model config that computes it implicitly.

    Defect (transformers 5.2.0 + kvpress 0.5.4): ``Qwen2Config`` never stores a
    ``head_dim`` attribute -- Qwen2 attention derives it as
    ``hidden_size // num_attention_heads`` at module init -- yet pinned roster
    presses read ``config.head_dim`` unguarded (criticalkv_press.py:62 reshapes
    the output projection with it), so every CriticalKV-class cell on a Qwen2
    model crashes with AttributeError at its first prefill.

    The shim sets ``config.head_dim`` to EXACTLY the value the model's own
    attention modules use. It is config metadata only: an attribute lookup that
    would raise returns the model's true head dimension instead, and no
    numeric path changes anywhere. Configs that already carry the attribute
    (Llama, Qwen3) are returned untouched, and a config whose derivation would
    be ambiguous (hidden size not divisible by head count) is left alone so the
    original loud failure surfaces rather than a silently wrong constant.

    Returns ``True`` if this call set the attribute, ``False`` if it was
    already present or could not be derived (no-op).
    """
    if getattr(config, "head_dim", None) is not None:
        return False
    hidden_size = getattr(config, "hidden_size", None)
    heads = getattr(config, "num_attention_heads", None)
    if not hidden_size or not heads or hidden_size % heads != 0:
        return False
    config.head_dim = hidden_size // heads
    return True
