# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Hodge backend boundary validation

"""Shared validation for direct Hodge accelerator calls."""

from __future__ import annotations

from numbers import Integral
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
HodgeTuple: TypeAlias = tuple[FloatArray, FloatArray, FloatArray]

# Agreement of a backend with the reference: relative to the entry, and
# relative to the largest flow of the network for entries near zero.
_ENTRY_RTOL = 1e-10
_FLOW_RTOL = 1e-12

__all__ = [
    "contains_numeric_string_alias",
    "hodge_backend_agrees",
    "is_numeric_string_alias",
    "validate_hodge_backend_inputs",
    "validate_hodge_backend_output",
]


def _contains_boolean_alias(value: object) -> bool:
    """Return whether the value contains any boolean alias."""
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            return True
        if value.dtype != object:
            return False
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (bool, np.bool_)) for item in raw.flat)


def _contains_complex_alias(value: object) -> bool:
    """Return whether the value contains any complex-number alias."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError):
        return False
    if np.iscomplexobj(raw):
        return True
    if isinstance(value, np.ndarray) and raw.dtype != object:
        return False
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (complex, np.complexfloating)) for item in raw.flat)


def is_numeric_string_alias(value: object) -> bool:
    """Return whether ``value`` is a string scalar accepted by ``float``."""
    if not isinstance(value, (str, bytes, np.str_, np.bytes_)):
        return False
    try:
        if isinstance(value, (bytes, np.bytes_)):
            text = bytes(value).decode()
        else:
            text = str(value)
    except UnicodeDecodeError:
        return False
    if text.strip() == "":
        return False
    try:
        float(text)
    except ValueError:
        return False
    return True


def contains_numeric_string_alias(value: object) -> bool:
    """Return whether ``value`` contains a stringified numeric scalar."""
    if is_numeric_string_alias(value):
        return True
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError):
        return False
    if raw.dtype.kind not in {"O", "S", "U"}:
        return False
    return any(
        is_numeric_string_alias(item) for item in raw.astype(object, copy=False).flat
    )


def _validate_n(value: object) -> int:
    """Return the validated oscillator count, else raise."""
    if is_numeric_string_alias(value):
        raise ValueError("n must not be a numeric-string alias")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError("n must be a non-negative integer")
    require_real_values(value, name="n")
    n_int = int(value)
    if n_int < 0:
        raise ValueError(f"n must be non-negative, got {n_int}")
    return n_int


def _validate_float_vector(value: object, *, name: str) -> FloatArray:
    """Return ``value`` as a validated finite float vector, else raise."""
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if contains_numeric_string_alias(value):
        raise ValueError(f"{name} must not contain numeric-string aliases")
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or _contains_complex_alias(value):
        raise ValueError(f"{name} must be real-valued")
    try:
        require_real_values(value, name=name, allow_object=True)
        vector = raw.astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{name} must be a finite one-dimensional float array"
        ) from exc
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {vector.shape}")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(vector, dtype=np.float64)


def _validate_simplex_array(
    value: object,
    *,
    name: str,
    arity: int,
    count: int,
    n: int,
) -> IntArray:
    """Validate a flattened simplex index array (edges or triangles)."""
    if _contains_boolean_alias(value):
        raise ValueError(f"{name} must not contain boolean values")
    if contains_numeric_string_alias(value):
        raise ValueError(f"{name} must not contain numeric-string aliases")
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be integer-valued")
    try:
        require_real_values(value, name=name, allow_object=True)
        if any(item != int(item) for item in raw.flat):
            raise ValueError(f"{name} must be integer-valued")
        indices = raw.astype(np.int64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer index array") from exc
    if indices.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {indices.shape}")
    if indices.size != arity * count:
        raise ValueError(f"{name} length {indices.size} does not match {arity}*{count}")
    if count > 0 and (np.any(indices < 0) or np.any(indices >= n)):
        raise ValueError(f"{name} indices must lie in [0, {n})")
    return np.ascontiguousarray(indices, dtype=np.int64)


def _validate_count(value: object, *, name: str) -> int:
    """Return the validated element count, else raise."""
    if is_numeric_string_alias(value):
        raise ValueError(f"{name} must not be a numeric-string alias")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a non-negative integer")
    require_real_values(value, name=name)
    count = int(value)
    if count < 0:
        raise ValueError(f"{name} must be non-negative, got {count}")
    return count


def validate_hodge_backend_inputs(
    knm_flat: object,
    phases: object,
    n: object,
    edges_flat: object,
    n_edges: object,
    tris_flat: object,
    n_tris: object,
) -> tuple[FloatArray, FloatArray, int, IntArray, int, IntArray, int]:
    """Validate direct Hodge inputs before optional runtime loading.

    Parameters
    ----------
    knm_flat, phases : array-like
        Finite real vectors with exactly ``n*n`` and ``n`` entries.
    n, n_edges, n_tris : int
        Non-negative non-boolean counts, checked even for an empty network.
    edges_flat, tris_flat : array-like
        Flattened unique ascending node pairs and triples. Every triangle
        must be supported by its three supplied edges.

    Returns
    -------
    tuple
        Contiguous float64 measurements, int64 simplices and validated counts.

    Raises
    ------
    ValueError
        If a source type, cardinality, index or simplicial contract is invalid.
    """
    n_int = _validate_n(n)
    k = _validate_float_vector(knm_flat, name="knm_flat")
    expected_k = n_int * n_int
    if k.size != expected_k:
        raise ValueError(f"knm_flat length {k.size} does not match n*n={expected_k}")
    p = _validate_float_vector(phases, name="phases")
    if p.size != n_int:
        raise ValueError(f"phases length {p.size} does not match n={n_int}")
    n_edges_int = _validate_count(n_edges, name="n_edges")
    edges = _validate_simplex_array(
        edges_flat,
        name="edges_flat",
        arity=2,
        count=n_edges_int,
        n=n_int,
    )
    n_tris_int = _validate_count(n_tris, name="n_tris")
    tris = _validate_simplex_array(
        tris_flat,
        name="tris_flat",
        arity=3,
        count=n_tris_int,
        n=n_int,
    )
    edge_pairs = {(int(i), int(j)) for i, j in edges.reshape(-1, 2)}
    if any(i >= j for i, j in edge_pairs):
        raise ValueError("edges_flat pairs must be ascending")
    if len(edge_pairs) != n_edges_int:
        raise ValueError("edges_flat pairs must be unique")
    triangle_rows = [(int(i), int(j), int(k)) for i, j, k in tris.reshape(-1, 3)]
    if any(not i < j < k for i, j, k in triangle_rows):
        raise ValueError("tris_flat triples must be ascending")
    if len(set(triangle_rows)) != n_tris_int:
        raise ValueError("tris_flat triples must be unique")
    if any(
        any(edge not in edge_pairs for edge in ((i, j), (i, k), (j, k)))
        for i, j, k in triangle_rows
    ):
        raise ValueError("tris_flat triangle references a missing edge")
    return k, p, n_int, edges, n_edges_int, tris, n_tris_int


def _validate_output_matrix(value: object, *, n: int) -> FloatArray:
    """Return one validated backend flow matrix."""
    if _contains_boolean_alias(value) or _contains_complex_alias(value):
        raise ValueError("Hodge backend output must be finite real-valued")
    if contains_numeric_string_alias(value):
        raise ValueError("Hodge backend output must not contain numeric-string aliases")
    try:
        require_real_values(value, name="Hodge backend output", allow_object=True)
        raw = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Hodge backend output must be finite real-valued") from exc

    expected_shape = (n, n)
    if raw.shape == (n * n,):
        matrix = raw.reshape(expected_shape)
    elif raw.shape == expected_shape:
        matrix = raw
    else:
        raise ValueError("Hodge backend returned matrices with invalid shape")

    if not np.all(np.isfinite(matrix)):
        raise ValueError("Hodge backend returned non-finite values")
    if matrix.size and np.max(np.abs(matrix + matrix.T)) > 1.0e-10:
        raise ValueError("Hodge backend returned non-antisymmetric matrices")
    return np.ascontiguousarray(matrix, dtype=np.float64)


def validate_hodge_backend_output(output: object, *, n: object) -> HodgeTuple:
    """Validate direct Hodge backend output before publication or parity fallback."""
    n_int = _validate_n(n)
    if not isinstance(output, tuple) or len(output) != 3:
        raise ValueError(
            "Hodge backend output must contain gradient, curl, and harmonic matrices"
        )
    gradient_raw, curl_raw, harmonic_raw = output
    return (
        _validate_output_matrix(gradient_raw, n=n_int),
        _validate_output_matrix(curl_raw, n=n_int),
        _validate_output_matrix(harmonic_raw, n=n_int),
    )


def hodge_backend_agrees(
    output: HodgeTuple,
    reference: HodgeTuple,
    *,
    flow: FloatArray,
) -> bool:
    """Return whether a backend reproduces the reference up to round-off.

    The two solves mix all edges of the network, so the round-off of every
    entry, also of one whose exact value is zero, grows with the largest flow.
    The accepted difference of an entry is therefore ``1e-10`` of its reference
    value plus ``1e-12`` of the largest flow. The answer does not depend on the
    unit of the coupling.

    Parameters
    ----------
    output, reference : tuple
        Validated gradient, curl and harmonic matrices of one network.
    flow : FloatArray
        The decomposed coupling current of the same network.

    Returns
    -------
    bool
        ``True`` if all three components agree.
    """
    largest_flow = float(np.max(np.abs(flow), initial=0.0))
    return all(
        np.allclose(actual, expected, rtol=_ENTRY_RTOL, atol=_FLOW_RTOL * largest_flow)
        for actual, expected in zip(output, reference, strict=True)
    )
