# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Julia bridge for Koopman EDMD

"""Julia backend for ``monitor/koopman_edmd.py``."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.experimental.accelerators._julia_runtime import (
    require_julia_main,
)

from ._koopman_edmd_validation import (
    validate_edmd_backend_inputs,
    validate_edmd_backend_output,
)

FloatArray: TypeAlias = NDArray[np.float64]

__all__ = ["koopman_edmd_solve_julia"]

_JULIA_FILE = Path(__file__).resolve().parents[5] / "julia" / "koopman_edmd.jl"
_JULIA_MODULE: Any | None = None
__spo_runtime_handles__: tuple[str, ...] = ("_JULIA_MODULE",)


def _ensure() -> Any:
    """Build or load the backend artifact if it is missing, else raise."""
    global _JULIA_MODULE
    if _JULIA_MODULE is not None:
        return _JULIA_MODULE
    JuliaMain = require_julia_main()

    if not _JULIA_FILE.exists():
        raise ImportError(f"julia side-file not found: {_JULIA_FILE}")
    JuliaMain.include(str(_JULIA_FILE))
    _JULIA_MODULE = JuliaMain.KoopmanEdmd
    return _JULIA_MODULE


def koopman_edmd_solve_julia(
    x_lift: FloatArray,
    inputs: FloatArray,
    y_lift: FloatArray,
    states: FloatArray,
    regularisation: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Solve the EDMD-with-control least squares through the Julia backend."""
    dims = validate_edmd_backend_inputs(x_lift, inputs, y_lift, states)
    jl = _ensure()
    try:
        a, b, c = jl.koopman_edmd_solve(
            np.ascontiguousarray(x_lift, dtype=np.float64),
            np.ascontiguousarray(inputs, dtype=np.float64),
            np.ascontiguousarray(y_lift, dtype=np.float64),
            np.ascontiguousarray(states, dtype=np.float64),
            float(regularisation),
        )
    except Exception as exc:
        if _is_julia_singular_exception(exc):
            # Match the other backends: a singular normal-equation system is a
            # ValueError, not a backend-specific JuliaError.
            raise ValueError("singular system in Koopman EDMD solve") from exc
        raise
    return validate_edmd_backend_output(a, b, c, dims)


def _is_julia_singular_exception(exc: Exception) -> bool:
    """Return whether ``exc`` is a ``JuliaError`` wrapping ``SingularException``."""
    error_class = getattr(importlib.import_module("juliacall"), "JuliaError", None)
    return (
        isinstance(error_class, type)
        and isinstance(exc, error_class)
        and "SingularException" in str(exc)
    )
