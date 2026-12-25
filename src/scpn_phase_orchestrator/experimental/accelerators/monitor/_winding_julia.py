# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Julia bridge for winding numbers

"""Julia backend for ``monitor/winding.py``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.experimental.accelerators._julia_runtime import (
    require_julia_main,
    run_julia,
)

from ._winding_validation import (
    expected_winding_backend_output,
    validate_winding_backend_inputs,
    validate_winding_backend_output,
)

__all__ = ["winding_numbers_julia"]
FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]

_JULIA_FILE = Path(__file__).resolve().parents[5] / "julia" / "winding.jl"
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
    _JULIA_MODULE = JuliaMain.WindingJL
    return _JULIA_MODULE


def winding_numbers_julia(
    phases_flat: FloatArray,
    t: int,
    n: int,
) -> IntArray:
    """Compute oscillator winding numbers through the Julia backend."""
    phases, t, n = validate_winding_backend_inputs(phases_flat, t, n)
    jl = _ensure()
    expected = expected_winding_backend_output(phases, t, n)
    return validate_winding_backend_output(
        np.asarray(
            run_julia(
                jl.winding_numbers,
                phases,
                t,
                n,
            )
        ),
        t=t,
        n=n,
        expected=expected,
    )
