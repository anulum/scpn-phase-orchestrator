# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Go bridge for Poincaré kernels

"""Go backend for ``monitor/poincare.py`` via ``libpoincare.so``."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .._go_runtime import load_go_library
from ._poincare_validation import (
    validate_phase_poincare_backend_inputs,
    validate_poincare_backend_outputs,
    validate_poincare_section_backend_inputs,
)

FloatArray: TypeAlias = NDArray[np.float64]

__all__ = ["phase_poincare_go", "poincare_section_go"]

_LIB_PATH = Path(__file__).resolve().parents[5] / "go" / "libpoincare.so"
_LIB: ctypes.CDLL | None = None
__spo_runtime_handles__: tuple[str, ...] = ("_LIB",)


def _load_lib() -> ctypes.CDLL:
    """Load the compiled Go backend shared library, else raise."""
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _LIB_PATH.exists():
        raise ImportError(
            f"libpoincare.so not found at {_LIB_PATH}. Build with: "
            f"cd go && go build -buildmode=c-shared -o libpoincare.so "
            f"poincare.go"
        )
    lib = load_go_library(_LIB_PATH)
    lib.PoincareSection.restype = ctypes.c_int
    lib.PoincareSection.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.PhasePoincare.restype = ctypes.c_int
    lib.PhasePoincare.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    _LIB = lib
    return lib


def poincare_section_go(
    traj_flat: FloatArray,
    t: int,
    d: int,
    normal: FloatArray,
    offset: float,
    direction_id: int,
) -> tuple[FloatArray, FloatArray, int]:
    """Extract Poincare section crossings through the Go backend."""
    traj, t, d, nrm, offset, direction_id = validate_poincare_section_backend_inputs(
        traj_flat,
        t,
        d,
        normal,
        offset,
        direction_id,
    )
    lib = _load_lib()
    crossings = np.zeros(t * d, dtype=np.float64)
    times = np.zeros(t, dtype=np.float64)
    n_cr = lib.PoincareSection(
        traj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(int(t)),
        ctypes.c_int(int(d)),
        nrm.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_double(float(offset)),
        ctypes.c_int(int(direction_id)),
        crossings.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        times.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return validate_poincare_backend_outputs(crossings, times, n_cr, t=t, dim=d)


def phase_poincare_go(
    phases_flat: FloatArray,
    t: int,
    n: int,
    oscillator_idx: int,
    section_phase: float,
) -> tuple[FloatArray, FloatArray, int]:
    """Compute phase-space Poincare diagnostics through the Go backend."""
    phases, t, n, oscillator_idx, section_phase = (
        validate_phase_poincare_backend_inputs(
            phases_flat,
            t,
            n,
            oscillator_idx,
            section_phase,
        )
    )
    lib = _load_lib()
    crossings = np.zeros(t * n, dtype=np.float64)
    times = np.zeros(t, dtype=np.float64)
    n_cr = lib.PhasePoincare(
        phases.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(int(t)),
        ctypes.c_int(int(n)),
        ctypes.c_int(int(oscillator_idx)),
        ctypes.c_double(float(section_phase)),
        crossings.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        times.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return validate_poincare_backend_outputs(crossings, times, n_cr, t=t, dim=n)
