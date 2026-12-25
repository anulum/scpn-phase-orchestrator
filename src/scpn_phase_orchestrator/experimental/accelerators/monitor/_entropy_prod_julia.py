# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Julia bridge for entropy production rate

"""Julia backend for ``monitor/entropy_prod.py`` via ``juliacall``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.experimental.accelerators._julia_runtime import (
    require_julia_main,
    run_julia,
)

from ._entropy_prod_validation import (
    validate_entropy_prod_backend_inputs,
    validate_entropy_prod_backend_output,
)

FloatArray: TypeAlias = NDArray[np.float64]

__all__ = ["entropy_production_rate_julia"]

_JULIA_FILE = Path(__file__).resolve().parents[5] / "julia" / "entropy_prod.jl"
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
    _JULIA_MODULE = JuliaMain.EntropyProd
    return _JULIA_MODULE


def entropy_production_rate_julia(
    phases: FloatArray,
    omegas: FloatArray,
    knm: FloatArray,
    alpha: float,
    dt: float,
) -> float:
    """Compute the entropy-production-rate monitor through the Julia backend."""
    phases, omegas, knm, alpha, dt = validate_entropy_prod_backend_inputs(
        phases,
        omegas,
        knm,
        alpha,
        dt,
    )
    jl = _ensure()
    return validate_entropy_prod_backend_output(
        run_julia(
            jl.entropy_production_rate,
            np.ascontiguousarray(phases.ravel(), dtype=np.float64),
            np.ascontiguousarray(omegas.ravel(), dtype=np.float64),
            np.ascontiguousarray(knm.ravel(), dtype=np.float64),
            float(alpha),
            float(dt),
        )
    )
