# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Ordinal-Pattern Transition Entropy (OPT-entropy)

"""Ordinal-pattern transition entropy of a scalar observable.

Original measurement and parameter types exclude Boolean, text and temporal
aliases before conversion; real numeric object samples remain supported.

Two primitives, each with a five-backend fallback chain:

* ``ordinal_pattern_sequence`` — the Bandt–Pompe ordinal-pattern code of every
  sliding window, encoded as the Lehmer code of its stable ascending argsort
  permutation, an integer in ``[0, D! − 1]``.
* ``transition_entropy`` — the normalised Shannon entropy of the
  consecutive-pattern transition distribution, in ``[0, 1]``.

Transition entropy collapses as a dynamical system regularises ahead of a
first-order (explosive) synchronisation onset, which makes it the compute core
of the explosive-synchronisation early-warning monitor in
``monitor/explosive_sync.py``. This module is the compute primitive; the monitor
is the detection layer built on top.

The dispatcher is self-contained (it carries its own validation and NumPy
reference, like ``monitor/npe.py``) so the core never imports the experimental
accelerator package at import time; the optional Go/Julia/Mojo bridges are
loaded lazily and validate their output against this reference.

References
----------
* Bandt & Pompe 2002, *Phys. Rev. Lett.* 88, 174102 — permutation entropy
  and ordinal patterns.
* McCullough, Small, Stemler & Iu 2015, *Chaos* 25, 053101 — ordinal
  partition (pattern transition) networks for continuous dynamics.
* Gómez-Gardeñes, Gómez, Arenas & Moreno 2011, *Phys. Rev. Lett.* 106,
  128701 — explosive synchronisation as a first-order transition.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from numbers import Integral, Real
from typing import TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values
from scpn_phase_orchestrator.monitor._julia_runtime import require_juliacall_main

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
ArrayPayload: TypeAlias = NDArray[np.generic]

DEFAULT_DIMENSION = 3
DEFAULT_DELAY = 1
MIN_DIMENSION = 2
MAX_DIMENSION = 7

# Native backends (Rust / Julia / Go) agree to machine precision; the Mojo
# text-protocol round-trip floors the scalar entropy at ~1e-10 because each
# transition probability is re-parsed from a decimal string before the log
# summation. The per-backend parity tests assert the tight 1e-12 bound on the
# compiled bridges; this dispatcher boundary absorbs the Mojo text floor.
_DISPATCH_ENTROPY_TOLERANCE = 1.0e-9

__all__ = [
    "ACTIVE_BACKEND",
    "AVAILABLE_BACKENDS",
    "DEFAULT_DELAY",
    "DEFAULT_DIMENSION",
    "MAX_DIMENSION",
    "MIN_DIMENSION",
    "opt_entropy_backend",
    "ordinal_pattern_sequence",
    "transition_entropy",
]


def _factorial(value: int) -> int:
    """Return ``value`` factorial computed iteratively."""
    result = 1
    for factor in range(2, value + 1):
        result *= factor
    return result


def _ordinal_window_count(length: int, dimension: int, delay: int) -> int:
    """Return the embedding-window count for the length, dimension, and delay."""
    count = length - (dimension - 1) * delay
    return count if count > 0 else 0


def _contains_boolean_alias(raw: ArrayPayload) -> bool:
    """Return whether the array contains any boolean alias."""
    if raw.dtype == np.bool_:
        return True
    if raw.dtype != object:
        return False
    return any(isinstance(value, (bool, np.bool_)) for value in raw.flat)


def _contains_complex_alias(raw: ArrayPayload) -> bool:
    """Return whether the array contains any complex-number alias."""
    if np.iscomplexobj(raw):
        return True
    if raw.dtype != object:
        return False
    return any(isinstance(value, complex | np.complexfloating) for value in raw.flat)


def _is_numeric_string_alias(value: object) -> bool:
    """Return whether ``value`` is a string-like scalar parsable as a float."""
    if not isinstance(value, (str, bytes, np.str_, np.bytes_)):
        return False
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _contains_numeric_string_alias(raw: ArrayPayload) -> bool:
    """Return whether the array contains a numeric string alias."""
    if raw.dtype.kind not in {"O", "S", "U"}:
        return False
    object_array = raw.astype(object, copy=False)
    return any(_is_numeric_string_alias(value) for value in object_array.flat)


def _validate_series(series: object) -> FloatArray:
    """Return ``series`` as a 1-D contiguous finite float array, else raise."""
    raw = np.asarray(series)
    if _contains_boolean_alias(raw):
        raise ValueError("series must not contain boolean values")
    if _contains_numeric_string_alias(raw):
        raise ValueError("series must not contain numeric-string aliases")
    if _contains_complex_alias(raw):
        raise ValueError("series must contain real-valued samples")
    try:
        require_real_values(series, name="series", allow_object=True)
        array = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("series must be a one-dimensional float array") from exc
    if array.ndim != 1:
        raise ValueError(f"series shape {array.shape} must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("series must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _validate_dimension(dimension: object) -> int:
    """Return ``dimension`` as an integer within the supported range, else raise."""
    if isinstance(dimension, (bool, np.bool_)) or not isinstance(dimension, Integral):
        raise ValueError(f"dimension must be an integer, got {dimension!r}")
    require_real_values(dimension, name="dimension")
    value = int(dimension)
    if value < MIN_DIMENSION or value > MAX_DIMENSION:
        raise ValueError(
            f"dimension must lie in [{MIN_DIMENSION}, {MAX_DIMENSION}], got {value}"
        )
    return value


def _validate_delay(delay: object) -> int:
    """Return ``delay`` as a positive integer, else raise ``ValueError``."""
    if isinstance(delay, (bool, np.bool_)) or not isinstance(delay, Integral):
        raise ValueError(f"delay must be an integer, got {delay!r}")
    require_real_values(delay, name="delay")
    value = int(delay)
    if value < 1:
        raise ValueError(f"delay must be a positive integer, got {value}")
    return value


def _validate_ordinal_params(dimension: object, delay: object) -> tuple[int, int]:
    """Return the validated ``(dimension, delay)`` ordinal parameters."""
    return _validate_dimension(dimension), _validate_delay(delay)


def _validate_codes_output(
    codes: object,
    *,
    n_windows: int,
    dimension: int,
    expected: IntArray,
) -> IntArray:
    """Validate a backend's ordinal codes against the exact reference."""
    raw = np.asarray(codes)
    if _contains_boolean_alias(raw):
        raise ValueError("ordinal pattern backend output must not contain booleans")
    if _contains_numeric_string_alias(raw):
        raise ValueError(
            "ordinal pattern backend output must not contain numeric-string aliases"
        )
    if _contains_complex_alias(raw):
        raise ValueError("ordinal pattern backend output must contain real values")
    require_real_values(codes, name="ordinal pattern output", allow_object=True)
    floated = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(floated)):
        raise ValueError("ordinal pattern backend output must be finite")
    rounded = np.rint(floated)
    if not np.array_equal(rounded, floated):
        raise ValueError("ordinal pattern backend output must be integer-valued")
    array = rounded.astype(np.int64, copy=False)
    if array.ndim != 1 or array.size != n_windows:
        raise ValueError(
            f"ordinal pattern backend output size {array.size} does not match "
            f"{n_windows}"
        )
    fact_d = _factorial(dimension)
    if array.size and (int(array.min()) < 0 or int(array.max()) >= fact_d):
        raise ValueError(
            f"ordinal pattern codes must lie in [0, {fact_d - 1}] for dimension "
            f"{dimension}"
        )
    if not np.array_equal(array, expected):
        raise ValueError("ordinal pattern backend output must match exact reference")
    return np.ascontiguousarray(array, dtype=np.int64)


def _validate_entropy_output(
    value: object,
    *,
    expected: float,
    atol: float,
) -> float:
    """Validate a backend's transition entropy against the exact reference."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(
            f"transition entropy backend output must be a real scalar, got {value!r}"
        )
    require_real_values(value, name="transition entropy output")
    score = float(value)
    if not np.isfinite(score):
        raise ValueError(
            f"transition entropy backend output must be finite, got {value!r}"
        )
    tolerance = 1.0e-12
    if score < -tolerance or score > 1.0 + tolerance:
        raise ValueError(
            f"transition entropy backend output must lie in [0, 1], got {value!r}"
        )
    score = min(1.0, max(0.0, score))
    if abs(score - expected) > atol:
        raise ValueError("transition entropy backend output must match exact reference")
    return score


_BACKEND_NAMES = ("rust", "mojo", "julia", "go", "python")


def _load_rust_fns() -> dict[str, object]:
    """Load the Rust ordinal-pattern backend callables."""
    from spo_kernel import ordinal_pattern_sequence as rust_codes
    from spo_kernel import transition_entropy as rust_entropy

    return {
        "ordinal_pattern_sequence": rust_codes,
        "transition_entropy": rust_entropy,
    }


def _load_mojo_fns() -> dict[str, object]:
    """Load the Mojo ordinal-pattern backend callables."""
    from ..experimental.accelerators.monitor._opt_entropy_mojo import (
        _ensure_exe,
        ordinal_pattern_sequence_mojo,
        transition_entropy_mojo,
    )

    _ensure_exe()
    return {
        "ordinal_pattern_sequence": ordinal_pattern_sequence_mojo,
        "transition_entropy": transition_entropy_mojo,
    }


def _load_julia_fns() -> dict[str, object]:
    """Load the Julia ordinal-pattern backend callables."""
    require_juliacall_main()
    from ..experimental.accelerators.monitor._opt_entropy_julia import (
        ordinal_pattern_sequence_julia,
        transition_entropy_julia,
    )

    return {
        "ordinal_pattern_sequence": ordinal_pattern_sequence_julia,
        "transition_entropy": transition_entropy_julia,
    }


def _load_go_fns() -> dict[str, object]:
    """Load the Go ordinal-pattern backend callables."""
    from ..experimental.accelerators.monitor._opt_entropy_go import (
        _load_lib,
        ordinal_pattern_sequence_go,
        transition_entropy_go,
    )

    _load_lib()
    return {
        "ordinal_pattern_sequence": ordinal_pattern_sequence_go,
        "transition_entropy": transition_entropy_go,
    }


_LOADERS: dict[str, Callable[[], dict[str, object]]] = {
    "rust": _load_rust_fns,
    "mojo": _load_mojo_fns,
    "julia": _load_julia_fns,
    "go": _load_go_fns,
}
_BACKEND_CACHE: dict[str, dict[str, object]] = {}
__spo_caches__: tuple[str, ...] = ("_BACKEND_CACHE",)


def _load_backend(name: str) -> dict[str, object]:
    """Load and cache the named backend callables."""
    cached = _BACKEND_CACHE.get(name)
    if cached is not None:
        return cached
    loaded = _LOADERS[name]()
    _BACKEND_CACHE[name] = loaded
    return loaded


def _resolve_backends() -> tuple[str, list[str]]:
    """Resolve the active and available backends, fastest-first."""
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


_NATIVE_FAILURES = (ImportError, RuntimeError, OSError, KeyError)
_SLOTS = ("ordinal_pattern_sequence", "transition_entropy")


def _require_known_backend(backend: str) -> None:
    """Refuse an unknown owner name before any computation."""
    if backend not in (*_BACKEND_NAMES, "auto"):
        raise ValueError(f"unknown ordinal-entropy backend: {backend!r}")


def _dispatch(fn_name: str, backend: str = "auto") -> tuple[str, object | None]:
    """Resolve the owner of ``fn_name`` and its callable.

    Parameters
    ----------
    fn_name : str
        ``"ordinal_pattern_sequence"`` or ``"transition_entropy"``.
    backend : str
        ``"auto"`` or one of ``rust``, ``mojo``, ``julia``, ``go``, ``python``.

    Returns
    -------
    tuple[str, object | None]
        The owner name and its callable, or ``("python", None)``.

    Raises
    ------
    ValueError
        If ``backend`` is not a known owner.
    RuntimeError
        If an explicitly requested owner is unavailable or lacks the kernel.
    """
    _require_known_backend(backend)
    ordered = [ACTIVE_BACKEND, *AVAILABLE_BACKENDS] if backend == "auto" else [backend]
    seen: set[str] = set()
    for name in ordered:
        if name in seen:
            continue
        seen.add(name)
        if name == "python":
            return "python", None
        try:
            fn = _load_backend(name).get(fn_name)
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(
                    f"ordinal-entropy backend {name!r} unavailable"
                ) from exc
            continue
        if fn is None:
            if backend != "auto":
                raise RuntimeError(f"ordinal-entropy backend {name!r} lacks {fn_name}")
            continue
        return name, fn
    return "python", None


def opt_entropy_backend(slot: str, backend: str = "auto") -> str:
    """Return the owner that serves one ordinal-pattern operation.

    Parameters
    ----------
    slot : str
        ``"ordinal_pattern_sequence"`` or ``"transition_entropy"``.
    backend : str
        ``"auto"`` or an explicit owner name.

    Returns
    -------
    str
        ``rust``, ``mojo``, ``julia``, ``go`` or ``python``.

    Raises
    ------
    ValueError
        If ``slot`` or ``backend`` is unknown.
    RuntimeError
        If an explicitly requested owner is unavailable or lacks the kernel.
    """
    if slot not in _SLOTS:
        raise ValueError(f"unknown ordinal-entropy operation: {slot!r}")
    owner, _ = _dispatch(slot, backend)
    return owner


def _stable_argsort(window: NDArray[np.float64]) -> list[int]:
    """Return the stable ascending rank permutation of a window (ties by index)."""
    dimension = int(window.shape[0])
    used = [False] * dimension
    perm = [0] * dimension
    for rank in range(dimension):
        best = -1
        for idx in range(dimension):
            if used[idx]:
                continue
            if (
                best == -1
                or window[idx] < window[best]
                or (window[idx] == window[best] and idx < best)
            ):
                best = idx
        perm[rank] = best
        used[best] = True
    return perm


def _lehmer_code(perm: list[int], fact: list[int]) -> int:
    """Return the Lehmer code (factorial-base index) of a permutation."""
    dimension = len(perm)
    code = 0
    for i in range(dimension):
        smaller = 0
        for j in range(i + 1, dimension):
            if perm[j] < perm[i]:
                smaller += 1
        code += smaller * fact[dimension - 1 - i]
    return code


def _ordinal_codes_reference(
    series: FloatArray, dimension: int, delay: int
) -> IntArray:
    """Return the reference ordinal-pattern codes for the series (NumPy floor)."""
    count = _ordinal_window_count(int(series.shape[0]), dimension, delay)
    codes: IntArray = np.empty(count, dtype=np.int64)
    fact = [_factorial(k) for k in range(dimension)]
    for m in range(count):
        window = series[m : m + (dimension - 1) * delay + 1 : delay]
        codes[m] = _lehmer_code(_stable_argsort(window), fact)
    return codes


def _transition_entropy_reference(
    series: FloatArray, dimension: int, delay: int
) -> float:
    """Return the reference normalised ordinal-transition entropy in [0, 1]."""
    codes = _ordinal_codes_reference(series, dimension, delay)
    n_codes = int(codes.shape[0])
    if n_codes < 2:
        return 0.0
    fact_d = _factorial(dimension)
    keys = codes[:-1] * fact_d + codes[1:]
    total = int(keys.shape[0])
    _, counts = np.unique(keys, return_counts=True)
    distinct = int(counts.shape[0])
    if distinct < 2:
        return 0.0
    entropy = 0.0
    for count in counts.tolist():
        probability = count / total
        entropy -= probability * math.log(probability)
    # distinct >= 2 guarantees log(distinct) >= log(2) > 0, so the ratio is a
    # well-defined value in [0, 1]; the clamp absorbs only float round-off.
    return min(1.0, max(0.0, entropy / math.log(distinct)))


def ordinal_pattern_sequence(
    series: FloatArray,
    dimension: int = DEFAULT_DIMENSION,
    delay: int = DEFAULT_DELAY,
    backend: str = "auto",
) -> IntArray:
    """Lehmer-encoded ordinal-pattern sequence of a scalar series.

    Parameters
    ----------
    series : FloatArray
        Finite real one-dimensional samples, shape ``(T,)``.
        Numeric object samples are supported; Boolean, text, complex and
        temporal aliases are rejected before conversion.
    dimension : int
        Embedding dimension ``D`` in ``[2, 7]`` (default 3); each window
        spans ``D`` samples.
    delay : int
        Positive embedding delay ``τ`` (default 1).
    backend : str
        ``"auto"`` (NumPy if a native owner fails) or an explicit owner.

    Returns
    -------
    IntArray
        Pattern codes in ``[0, D! − 1]``, shape ``(T − (D − 1)·τ,)``;
        empty when the series is shorter than one window.

    Raises
    ------
    ValueError
        If an input or the backend name is invalid, or a backend result
        differs from the reference.
    RuntimeError
        If an explicitly requested owner is unavailable or fails.
    """
    _require_known_backend(backend)
    series = _validate_series(series)
    dimension, delay = _validate_ordinal_params(dimension, delay)
    count = _ordinal_window_count(int(series.shape[0]), dimension, delay)
    expected = _ordinal_codes_reference(series, dimension, delay)
    if count == 0:
        return expected

    owner, backend_fn = _dispatch("ordinal_pattern_sequence", backend)
    if backend_fn is not None:
        fn = cast("Callable[[FloatArray, int, int], IntArray]", backend_fn)
        try:
            return _validate_codes_output(
                fn(series, dimension, delay),
                n_windows=count,
                dimension=dimension,
                expected=expected,
            )
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(f"ordinal-entropy backend {owner!r} failed") from exc

    return expected


def transition_entropy(
    series: FloatArray,
    dimension: int = DEFAULT_DIMENSION,
    delay: int = DEFAULT_DELAY,
    backend: str = "auto",
) -> float:
    """Normalised ordinal-pattern transition entropy in ``[0, 1]``.

    The consecutive ordinal-pattern pairs of ``series`` form a transition
    distribution; this returns its Shannon entropy normalised by ``ln(L)``
    where ``L`` is the number of distinct observed transitions. ``~0`` means
    near-deterministic transitions (regular / locked dynamics); ``~1`` means
    a uniform spread of transitions (disordered dynamics).

    Parameters
    ----------
    series : FloatArray
        Finite real one-dimensional samples, shape ``(T,)``.
        Numeric object samples are supported; Boolean, text, complex and
        temporal aliases are rejected before conversion.
    dimension : int
        Embedding dimension ``D`` in ``[2, 7]`` (default 3).
    delay : int
        Positive embedding delay ``τ`` (default 1).
    backend : str
        ``"auto"`` (NumPy if a native owner fails) or an explicit owner.

    Returns
    -------
    float
        The normalised transition entropy; ``0.0`` when fewer than two
        transitions or a single transition type is observed.

    Raises
    ------
    ValueError
        If an input or the backend name is invalid, or a backend result
        differs from the reference.
    RuntimeError
        If an explicitly requested owner is unavailable or fails.
    """
    _require_known_backend(backend)
    series = _validate_series(series)
    dimension, delay = _validate_ordinal_params(dimension, delay)
    expected = _transition_entropy_reference(series, dimension, delay)
    if _ordinal_window_count(int(series.size), dimension, delay) < 2:
        return expected

    owner, backend_fn = _dispatch("transition_entropy", backend)
    if backend_fn is not None:
        fn = cast("Callable[[FloatArray, int, int], float]", backend_fn)
        try:
            return _validate_entropy_output(
                fn(series, dimension, delay),
                expected=expected,
                atol=_DISPATCH_ENTROPY_TOLERANCE,
            )
        except _NATIVE_FAILURES as exc:
            if backend != "auto":
                raise RuntimeError(f"ordinal-entropy backend {owner!r} failed") from exc

    return expected
