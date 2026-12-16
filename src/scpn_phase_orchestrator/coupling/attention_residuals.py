# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — AttnRes coupling modulation (full multi-head)

"""State-dependent coupling from multi-head attention over Fourier phase features.

SPO projects each oscillator's phase features into query, key and value heads,
attends over existing graph neighbours, projects the concatenated values, and
modulates symmetric coupling using regularised cosine similarity. This is an
attention-inspired oscillator adaptation. It does not implement the learned
pseudo-query/RMSNorm aggregation over preceding network layers proposed in
arXiv:2603.15031 (Attention Residuals).

Default projections are reproducible random parameters, not trained weights.
The legacy public names are retained. Rust, Mojo, Julia, Go and NumPy execute
this same coupling law within floating-point tolerances, rather than bitwise
identity. A non-negative modulation strength preserves edge signs and boosts
magnitudes; it does not implement down-weighting or guarantee physical stability.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from numbers import Integral, Real
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values
from scpn_phase_orchestrator.coupling import (
    _attnres_validation as attnres_validation,
)
from scpn_phase_orchestrator.coupling._julia_runtime import require_juliacall_main

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "attnres_modulate",
    "default_projections",
]

FloatArray: TypeAlias = NDArray[np.float64]


# ---------------------------------------------------------------------
# Default projections
# ---------------------------------------------------------------------


PHASE_EMBED_DIM: int = 8
"""Default even Fourier-feature width: four cosine/sine harmonic pairs."""


def _validate_positive_int(name: str, value: object) -> int:
    """Return ``value`` as a positive integer, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        msg = f"{name} must be a positive integer, got {value!r}"
        raise ValueError(msg)
    require_real_values(value, name=name)
    value_int = int(value)
    if value_int < 1:
        msg = f"{name} must be a positive integer, got {value_int}"
        raise ValueError(msg)
    return value_int


def _validate_even_model_width(d_model: object) -> int:
    """Return the model width as a validated even positive integer, else raise."""
    d_model_int = _validate_positive_int("d_model", d_model)
    if d_model_int < 2 or d_model_int % 2 != 0:
        msg = (
            "d_model must be an even integer >= 2 so every Fourier-feature "
            f"dimension is initialised, got {d_model_int}"
        )
        raise ValueError(msg)
    return d_model_int


def _validate_finite_real(name: str, value: object) -> float:
    """Return ``value`` as a finite real float, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        msg = f"{name} must be a finite real number, got {value!r}"
        raise ValueError(msg)
    require_real_values(value, name=name)
    value_float = float(value)
    if not np.isfinite(value_float):
        msg = f"{name} must be finite, got {value_float}"
        raise ValueError(msg)
    return value_float


def _validate_seed(name: str, value: object) -> int:
    """Return the validated random seed, else raise."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        msg = f"{name} must be a non-negative integer, got {value!r}"
        raise ValueError(msg)
    require_real_values(value, name=name)
    value_int = int(value)
    if value_int < 0:
        msg = f"{name} must be a non-negative integer, got {value_int}"
        raise ValueError(msg)
    return value_int


def _contains_boolean_alias(value: object) -> bool:
    """Return whether the value contains any boolean alias."""
    raw = np.asarray(value, dtype=object)
    return any(isinstance(item, (bool, np.bool_)) for item in raw.flat)


def _contains_complex_alias(value: object) -> bool:
    """Return whether the value contains any complex-number alias."""
    raw = np.asarray(value, dtype=object)
    return any(isinstance(item, (complex, np.complexfloating)) for item in raw.flat)


def _as_real_array(name: str, value: object) -> FloatArray:
    """Return ``value`` as a validated finite real array, else raise."""
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if _contains_complex_alias(value):
        raise ValueError(f"{name} must be real-valued")
    if attnres_validation.contains_numeric_string_alias(value):
        raise ValueError(f"{name} must not contain numeric-string aliases")
    try:
        require_real_values(value, name=name, allow_object=True)
        parsed = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real array") from exc
    if not np.all(np.isfinite(parsed)):
        raise ValueError(f"{name} must contain only finite values")
    return parsed


def _validate_coupling_contract(knm: FloatArray, *, name: str = "knm") -> None:
    """Validate the coupling contract inputs, else raise."""
    if not np.allclose(knm, knm.T, rtol=1e-12, atol=1e-12):
        raise ValueError(f"{name} must be symmetric")
    if not np.allclose(np.diag(knm), 0.0, rtol=0.0, atol=1e-12):
        raise ValueError(f"{name} diagonal must be zero")


def _validate_backend_output(
    value: object,
    *,
    n: int,
    knm_flat: FloatArray,
) -> FloatArray:
    """Return the backend output matching the reference, else raise."""
    flat = attnres_validation.validate_attnres_backend_output(
        value,
        n=n,
        knm_flat=knm_flat,
        name="backend output",
    )
    return flat.reshape(n, n)


def default_projections(
    n_heads: int = 4,
    seed: int = 0,
    d_model: int = PHASE_EMBED_DIM,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Generate seeded Gaussian projections ``(W_Q, W_K, W_V, W_O)``.

    All four arrays retain the legacy variance ``2 / (d_model + d_head)``.
    For the output projection this differs from Xavier variance ``1/d_model``.

    Parameters
    ----------
    n_heads:
        Number of attention heads. Must divide ``d_model``.
    seed:
        RNG seed for reproducible initialisation.
    d_model:
        Hidden-state width. Default is the module-level
        ``PHASE_EMBED_DIM``.

    Returns
    -------
    tuple of numpy.ndarray
        Four float64 arrays. Query/key/value shapes are ``(H,D,D/H)``;
        output projection shape is ``(D,D)``.

    Raises
    ------
    ValueError
        If ``n_heads``, ``d_model``, or ``seed`` is invalid.
    """
    n_heads = _validate_positive_int("n_heads", n_heads)
    seed = _validate_seed("seed", seed)
    d_model = _validate_even_model_width(d_model)
    if d_model % n_heads != 0:
        msg = f"d_model={d_model} not divisible by n_heads={n_heads}"
        raise ValueError(msg)
    d_head = d_model // n_heads
    rng = np.random.default_rng(seed)
    # Xavier / Glorot scaling: variance = 2 / (fan_in + fan_out).
    fan = (d_model + d_head) / 2.0
    scale = np.sqrt(1.0 / fan)
    shape_qkv = (n_heads, d_model, d_head)
    w_q = (rng.standard_normal(shape_qkv) * scale).astype(np.float64)
    w_k = (rng.standard_normal(shape_qkv) * scale).astype(np.float64)
    w_v = (rng.standard_normal(shape_qkv) * scale).astype(np.float64)
    w_o = (rng.standard_normal((n_heads * d_head, d_model)) * scale).astype(np.float64)
    return w_q, w_k, w_v, w_o


# ---------------------------------------------------------------------
# Backend dispatcher
# ---------------------------------------------------------------------


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")

_BackendFn = Callable[
    [
        FloatArray,  # knm flat (N*N,)
        FloatArray,  # theta (N,)
        FloatArray,  # w_q (H, d_model, d_head)
        FloatArray,  # w_k (H, d_model, d_head)
        FloatArray,  # w_v (H, d_model, d_head)
        FloatArray,  # w_o (H*d_head, d_model)
        int,  # n
        int,  # n_heads
        int,  # block_size (-1 = unbounded)
        float,  # temperature
        float,  # lambda_
    ],
    FloatArray,
]


def _load_rust() -> _BackendFn:
    """Load the Rust AttnRes backend callable."""
    from typing import cast

    kernel = importlib.import_module("spo_kernel")
    function = getattr(kernel, "attnres_modulate_rust", None)
    if not callable(function):
        raise ImportError("installed spo_kernel lacks attnres_modulate_rust")
    return cast("_BackendFn", function)


def _load_mojo() -> _BackendFn:
    """Load the Mojo AttnRes backend callable."""
    from ..experimental.accelerators.coupling._attnres_mojo import (
        _ensure_exe,
        attnres_modulate_mojo,
    )

    _ensure_exe()
    return attnres_modulate_mojo


def _load_julia() -> _BackendFn:
    """Load the actual Julia module before admitting its numerical callable.

    The runtime is probed first, as by every other Julia loader, so a partial
    ``juliacall`` is refused even when the side-file module is already cached.
    """
    require_juliacall_main()
    from ..experimental.accelerators.coupling._attnres_julia import (
        _ensure_julia_loaded,
        attnres_modulate_julia,
    )

    _ensure_julia_loaded()
    return attnres_modulate_julia


def _load_go() -> _BackendFn:
    """Load the Go AttnRes backend callable."""
    from ..experimental.accelerators.coupling._attnres_go import (
        _load_lib,
        attnres_modulate_go,
    )

    _load_lib()
    return attnres_modulate_go


_LOADERS: dict[str, Callable[[], _BackendFn]] = {
    "rust": _load_rust,
    "mojo": _load_mojo,
    "julia": _load_julia,
    "go": _load_go,
}
_BACKEND_CACHE: dict[str, _BackendFn] = {}
__spo_caches__: tuple[str, ...] = ("_BACKEND_CACHE",)


def _load_backend(name: str) -> _BackendFn:
    """Load and cache the named backend callable."""
    cached = _BACKEND_CACHE.get(name)
    if cached is not None:
        return cached
    loaded = _LOADERS[name]()
    _BACKEND_CACHE[name] = loaded
    return loaded


def _resolve_backends() -> tuple[str, list[str]]:
    """Resolve installed owners in the configured preference order."""
    _BACKEND_CACHE.clear()
    available: list[str] = []
    for name in _BACKEND_NAMES[:-1]:
        try:
            _load_backend(name)
        except (ImportError, RuntimeError, OSError, KeyError):
            continue
        available.append(name)
    available.append("python")
    return available[0], available


ACTIVE_BACKEND, AVAILABLE_BACKENDS = _resolve_backends()


def _dispatch_backend() -> _BackendFn | None:
    """Return the owner registered by startup discovery, or ``None`` for NumPy.

    Discovery caches each admitted callable before publishing the selected
    owner. Calling a cached owner again cannot discover another availability
    state. Explicit named requests use their own checked loader path.
    """
    if ACTIVE_BACKEND == "python":
        return None
    return _BACKEND_CACHE[ACTIVE_BACKEND]


# ---------------------------------------------------------------------
# NumPy reference implementation (full multi-head)
# ---------------------------------------------------------------------


def _embed_phase(theta: FloatArray, d_model: int) -> FloatArray:
    """Fourier-feature embedding of the phase scalar to ``d_model`` dims.

    Produces ``[cos θ, sin θ, cos 2θ, sin 2θ, ..., cos (d/2)θ, sin (d/2)θ]``.
    The lift is specific to this oscillator adaptation, not the source paper.
    """
    n = theta.shape[0]
    x = np.empty((n, d_model), dtype=np.float64)
    for k in range(d_model // 2):
        x[:, 2 * k] = np.cos((k + 1) * theta)
        x[:, 2 * k + 1] = np.sin((k + 1) * theta)
    return x


def _python_fallback(
    knm_flat: FloatArray,
    theta: FloatArray,
    w_q: FloatArray,
    w_k: FloatArray,
    w_v: FloatArray,
    w_o: FloatArray,
    n: int,
    n_heads: int,
    block_size: int,
    temperature: float,
    lambda_: float,
) -> FloatArray:
    """Compute the reference multi-head AttnRes forward pass.

    Compiled backends preserve this coupling law within float64 tolerance.
    """
    knm = knm_flat.reshape(n, n)
    d_model = w_q.shape[1]
    d_head = w_q.shape[2]

    # 1. Fourier-feature embedding of the phases.
    x = _embed_phase(theta, d_model)  # (n, d_model)

    # 2. Per-head Q, K, V. W_Q / W_K / W_V shape (H, d_model, d_head).
    # einsum: (n, d) · (H, d, d_h) -> (H, n, d_h).
    q = np.einsum("nd,hde->hne", x, w_q)
    k = np.einsum("nd,hde->hne", x, w_k)
    v = np.einsum("nd,hde->hne", x, w_v)
    if any(not np.all(np.isfinite(values)) for values in (q, k, v)):
        raise ValueError("attention projections must be finite")

    # 3. Scaled dot-product attention per head.
    # logits[h, i, j] = q[h, i] · k[h, j] / (sqrt(d_h) * temperature).
    inv_scale = (1.0 / np.sqrt(d_head)) / temperature
    if not np.isfinite(inv_scale):
        raise ValueError("attention scale must be finite")
    logits = np.einsum("hie,hje->hij", q, k) * inv_scale  # (H, n, n)

    # 4. Mask: (a) diagonal, (b) ±block_size if bounded,
    #    (c) K_nm zero entries ("never create new edges").
    band = np.ones((n, n), dtype=bool)
    np.fill_diagonal(band, False)
    if block_size >= 0:
        idx = np.arange(n)
        within = np.abs(idx[np.newaxis, :] - idx[:, np.newaxis]) <= block_size
        band &= within
    band &= knm != 0.0
    # Broadcast to (H, n, n).
    mask3 = np.broadcast_to(band, (n_heads, n, n))
    if not np.all(np.isfinite(logits[mask3])):
        raise ValueError("attention logits must be finite")

    masked = np.where(mask3, logits, -np.inf)
    row_max = np.max(masked, axis=2, keepdims=True)
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    exps = np.where(mask3, np.exp(masked - row_max), 0.0)
    denom = np.sum(exps, axis=2, keepdims=True)
    denom = np.where(denom > 0.0, denom, 1.0)
    attn = exps / denom  # (H, n, n)

    # 5. Apply attention to values.
    # o_h[i] = sum_j attn[h, i, j] * v[h, j]  -> (H, n, d_h)
    heads = np.einsum("hij,hje->hie", attn, v)
    # Concatenate heads along d-axis: (H, n, d_h) -> (n, H·d_h).
    concat = heads.transpose(1, 0, 2).reshape(n, n_heads * d_head)

    # 6. Output projection.
    o = concat @ w_o  # (n, d_model)

    # 7. Pair-wise aggregation score a_agg[i, j] — cosine similarity
    # of the output vectors, restricted to the existing edges. This is
    # the single scalar per pair used to modulate K.
    o_norms = np.linalg.norm(o, axis=1, keepdims=True) + 1e-12
    if not np.all(np.isfinite(o_norms)):
        raise ValueError("attention output norms must be finite")
    o_unit = o / o_norms
    a_agg = o_unit @ o_unit.T  # (n, n)
    a_agg = np.clip(a_agg, -1.0, 1.0)
    # Rescale to [0, 1] via (1 + cos)/2 so the modulation factor stays
    # non-negative and the “neutral” pair (cos = 0) gives λ/2 boost.
    a_agg = 0.5 * (1.0 + a_agg)
    np.fill_diagonal(a_agg, 0.0)
    a_agg *= band  # respect the mask

    # 8. Modulation and symmetrisation.
    rowwise = knm * (1.0 + lambda_ * a_agg)
    k_mod = 0.5 * rowwise + 0.5 * rowwise.T
    np.fill_diagonal(k_mod, 0.0)
    return np.asarray(k_mod.ravel(), dtype=np.float64)


# ---------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------


def attnres_modulate(
    knm: FloatArray,
    theta: FloatArray,
    *,
    w_q: FloatArray | None = None,
    w_k: FloatArray | None = None,
    w_v: FloatArray | None = None,
    w_o: FloatArray | None = None,
    n_heads: int = 4,
    block_size: int | None = None,
    temperature: float = 1.0,
    lambda_: float = 0.5,
    projection_seed: int = 0,
    backend: str | None = None,
) -> FloatArray:
    """Modulate an oscillator graph with multi-head phase attention.

    Parameters
    ----------
    knm:
        Symmetric coupling matrix, shape ``(N, N)``, with zero diagonal.
    theta:
        Current phase vector, shape ``(N,)``.
    w_q, w_k, w_v:
        Per-head query / key / value projections, shape
        ``(n_heads, d_model, d_model // n_heads)``. If any is ``None``
        a seeded default is generated via ``default_projections``.
    w_o:
        Output projection, shape ``(n_heads · d_head, d_model)``.
    n_heads:
        Number of attention heads. Must divide ``d_model``.
    block_size:
        ``None`` (default) attends over all existing neighbours.
        Integer ≥ 1 → local ``±block_size`` band mask.
    temperature:
        Positive finite softmax temperature; lower values sharpen attention.
    lambda_:
        Modulation strength. ``0`` returns ``knm`` unchanged.
    projection_seed:
        RNG seed used when any projection is ``None``.
    backend:
        ``None`` uses the automatic fallback chain. A named ``rust``, ``mojo``,
        ``julia``, ``go`` or ``python`` backend is required explicitly: missing
        runtimes raise ``ImportError`` and never silently select another owner.

    Returns
    -------
    numpy.ndarray
        Float64 ``(N,N)`` modulated coupling, symmetric with zero diagonal.

    Raises
    ------
    ValueError
        On shape mismatches, boolean, complex, text or temporal numeric aliases,
        non-symmetric or self-coupled ``knm`` topology, negative
        ``lambda_``, non-positive ``temperature``, non-finite numeric
        inputs, invalid model topology, or non-physical optional-backend
        output, or unrepresentable numerical intermediates.
    """
    if backend is not None and backend not in _BACKEND_NAMES:
        raise ValueError(f"unknown attention backend: {backend!r}")
    n_heads = _validate_positive_int("n_heads", n_heads)
    projection_seed = _validate_seed("projection_seed", projection_seed)
    temperature = _validate_finite_real("temperature", temperature)
    lambda_ = _validate_finite_real("lambda_", lambda_)
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if lambda_ < 0.0:
        raise ValueError(f"lambda_ must be ≥ 0, got {lambda_}")
    if block_size is not None:
        block_size = _validate_positive_int("block_size", block_size)

    knm64 = _as_real_array("knm", knm)
    theta64 = _as_real_array("theta", theta)
    if knm64.ndim != 2 or knm64.shape[0] != knm64.shape[1]:
        raise ValueError(f"knm must be square 2-D; got shape {knm64.shape}")
    n = knm64.shape[0]
    if theta64.shape != (n,):
        raise ValueError(f"theta shape {theta64.shape} does not match knm (N={n})")
    _validate_coupling_contract(knm64)
    if any(p is None for p in (w_q, w_k, w_v, w_o)):
        d_q, d_k, d_v, d_o = default_projections(n_heads=n_heads, seed=projection_seed)
        w_q = d_q if w_q is None else w_q
        w_k = d_k if w_k is None else w_k
        w_v = d_v if w_v is None else w_v
        w_o = d_o if w_o is None else w_o

    if w_q is None or w_k is None or w_v is None or w_o is None:
        raise ValueError("attention projections must be provided or defaultable")
    w_q = _as_real_array("w_q", w_q)
    w_k = _as_real_array("w_k", w_k)
    w_v = _as_real_array("w_v", w_v)
    w_o = _as_real_array("w_o", w_o)
    if w_q.shape != w_k.shape or w_q.shape != w_v.shape:
        raise ValueError(
            f"w_q / w_k / w_v shape mismatch: {w_q.shape}, {w_k.shape}, {w_v.shape}"
        )
    if w_q.ndim != 3:
        raise ValueError(f"w_q / w_k / w_v must be 3-D, got {w_q.shape}")
    if w_q.shape[0] != n_heads:
        raise ValueError(f"w_q leading dim {w_q.shape[0]} != n_heads={n_heads}")
    d_model = _validate_even_model_width(w_q.shape[1])
    d_head = _validate_positive_int("d_head", w_q.shape[2])
    if d_model != n_heads * d_head:
        raise ValueError(f"d_model {d_model} != n_heads {n_heads} · d_head {d_head}")
    if w_o.shape != (n_heads * d_head, d_model):
        raise ValueError(f"w_o shape {w_o.shape} != ({n_heads * d_head}, {d_model})")

    if n == 0 or lambda_ == 0.0:
        return knm64.copy()

    knm_flat = np.ascontiguousarray(knm64.ravel(), dtype=np.float64)
    theta64 = np.ascontiguousarray(theta64, dtype=np.float64)
    bs_int = -1 if block_size is None else block_size

    # Compiled backends take 1-D flat buffers; Python fallback takes
    # flat + reshapes internally. Ravel once here.
    wq_flat = np.ascontiguousarray(w_q.ravel(), dtype=np.float64)
    wk_flat = np.ascontiguousarray(w_k.ravel(), dtype=np.float64)
    wv_flat = np.ascontiguousarray(w_v.ravel(), dtype=np.float64)
    wo_flat = np.ascontiguousarray(w_o.ravel(), dtype=np.float64)

    backend_fn = (
        _dispatch_backend()
        if backend is None
        else None
        if backend == "python"
        else _load_backend(backend)
    )
    if backend_fn is not None:
        out = backend_fn(
            knm_flat,
            theta64,
            wq_flat,
            wk_flat,
            wv_flat,
            wo_flat,
            n,
            n_heads,
            bs_int,
            temperature,
            lambda_,
        )
        return _validate_backend_output(out, n=n, knm_flat=knm_flat)

    # The native law evaluates only unmasked logits. Explicit stage checks also
    # permit overflow in unused entries without admitting a non-finite result.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out = _python_fallback(
            knm_flat,
            theta64,
            np.ascontiguousarray(w_q, dtype=np.float64),
            np.ascontiguousarray(w_k, dtype=np.float64),
            np.ascontiguousarray(w_v, dtype=np.float64),
            np.ascontiguousarray(w_o, dtype=np.float64),
            n,
            n_heads,
            bs_int,
            temperature,
            lambda_,
        )
    return _validate_backend_output(out, n=n, knm_flat=knm_flat)
