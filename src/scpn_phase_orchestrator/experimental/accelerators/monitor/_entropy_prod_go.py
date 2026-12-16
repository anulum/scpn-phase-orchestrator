# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Go bridge for entropy production rate

"""Go backend for ``monitor/entropy_prod.py`` via ``libentropy_prod.so``."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .._go_runtime import load_go_library
from ._entropy_prod_validation import (
    validate_entropy_prod_backend_inputs,
    validate_entropy_prod_backend_output,
)

FloatArray: TypeAlias = NDArray[np.float64]

__all__ = ["entropy_production_rate_go"]

_LIB_PATH = Path(__file__).resolve().parents[5] / "go" / "libentropy_prod.so"
_LIB: ctypes.CDLL | None = None
__spo_runtime_handles__: tuple[str, ...] = ("_LIB",)


def _load_lib() -> ctypes.CDLL:
    """Load the compiled Go backend shared library, else raise."""
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _LIB_PATH.exists():
        raise ImportError(
            f"libentropy_prod.so not found at {_LIB_PATH}. Build with: "
            f"cd go && go build -buildmode=c-shared -o libentropy_prod.so "
            f"entropy_prod.go"
        )
    lib = load_go_library(_LIB_PATH)
    lib.EntropyProductionRate.restype = ctypes.c_int
    lib.EntropyProductionRate.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    _LIB = lib
    return lib


def entropy_production_rate_go(
    phases: FloatArray,
    omegas: FloatArray,
    knm: FloatArray,
    alpha: float,
    dt: float,
) -> float:
    """Compute the entropy-production-rate monitor through the Go backend."""
    phases, omegas, knm, alpha, dt = validate_entropy_prod_backend_inputs(
        phases,
        omegas,
        knm,
        alpha,
        dt,
    )
    lib = _load_lib()
    n = int(phases.size)
    p = np.ascontiguousarray(phases.ravel(), dtype=np.float64)
    o = np.ascontiguousarray(omegas.ravel(), dtype=np.float64)
    k = np.ascontiguousarray(knm.ravel(), dtype=np.float64)
    out = ctypes.c_double(0.0)
    rc = lib.EntropyProductionRate(
        p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        o.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        k.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(n),
        ctypes.c_double(float(alpha)),
        ctypes.c_double(float(dt)),
        ctypes.byref(out),
    )
    if rc != 0:
        raise ValueError(f"Go EntropyProductionRate rc={rc}")
    return validate_entropy_prod_backend_output(out.value)
