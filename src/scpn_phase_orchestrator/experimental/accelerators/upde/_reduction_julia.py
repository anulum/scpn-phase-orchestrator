# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Julia bridge for Ott-Antonsen reduction

"""Julia backend for ``upde/reduction.py``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scpn_phase_orchestrator.experimental.accelerators._julia_runtime import (
    require_julia_main,
    run_julia,
)
from scpn_phase_orchestrator.upde._reduction_validation import (
    validate_oa_inputs,
    validate_oa_output,
)

__all__ = ["oa_run_julia"]

_JULIA_FILE = Path(__file__).resolve().parents[5] / "julia" / "reduction.jl"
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
    _JULIA_MODULE = JuliaMain.ReductionJL
    return _JULIA_MODULE


def oa_run_julia(
    z_re: float,
    z_im: float,
    omega_0: float,
    delta: float,
    k_coupling: float,
    dt: float,
    n_steps: int,
) -> tuple[float, float, float, float]:
    """Integrate the Ott-Antonsen reduced dynamics.

    The calculation is delegated to the Julia backend.
    """
    z_re, z_im, omega_0, delta, k_coupling, dt, n_steps = validate_oa_inputs(
        z_re,
        z_im,
        omega_0,
        delta,
        k_coupling,
        dt,
        n_steps,
    )
    jl = _ensure()
    result = run_julia(
        jl.oa_run,
        float(z_re),
        float(z_im),
        float(omega_0),
        float(delta),
        float(k_coupling),
        float(dt),
        int(n_steps),
    )
    return validate_oa_output(result[0], result[1], result[2], result[3])
