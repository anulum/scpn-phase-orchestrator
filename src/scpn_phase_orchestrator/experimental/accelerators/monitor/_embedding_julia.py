# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Julia bridge for embedding primitives

"""Julia backend for ``monitor/embedding.py``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.experimental.accelerators._julia_runtime import (
    require_julia_main,
    run_julia,
)

from ._embedding_validation import (
    validate_delay_embed_backend_inputs,
    validate_delay_embed_backend_output,
    validate_mutual_information_backend_inputs,
    validate_mutual_information_backend_output,
    validate_nearest_neighbor_backend_inputs,
    validate_nearest_neighbor_backend_outputs,
)

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]

__all__ = [
    "delay_embed_julia",
    "mutual_information_julia",
    "nearest_neighbor_distances_julia",
]

_JULIA_FILE = Path(__file__).resolve().parents[5] / "julia" / "embedding.jl"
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
    _JULIA_MODULE = JuliaMain.EmbeddingJL
    return _JULIA_MODULE


def delay_embed_julia(
    signal: FloatArray,
    delay: int,
    dimension: int,
) -> FloatArray:
    """Build a delay-coordinate embedding through the Julia backend."""
    s, delay_int, dimension_int, t_eff = validate_delay_embed_backend_inputs(
        signal,
        delay,
        dimension,
    )
    jl = _ensure()
    return validate_delay_embed_backend_output(
        run_julia(
            jl.delay_embed,
            s,
            delay_int,
            dimension_int,
        ),
        signal=s,
        delay=delay_int,
        dimension=dimension_int,
        t_effective=t_eff,
    )


def mutual_information_julia(
    signal: FloatArray,
    lag: int,
    n_bins: int,
) -> float:
    """Compute mutual information for embedded phase samples.

    The calculation is delegated to the Julia backend.
    """
    s, lag_int, bins_int = validate_mutual_information_backend_inputs(
        signal,
        lag,
        n_bins,
    )
    if s.size - lag_int <= 0:
        return 0.0
    jl = _ensure()
    return validate_mutual_information_backend_output(
        run_julia(
            jl.mutual_information,
            s,
            lag_int,
            bins_int,
        )
    )


def nearest_neighbor_distances_julia(
    embedded: FloatArray,
    t: int,
    m: int,
) -> tuple[FloatArray, IntArray]:
    """Compute nearest-neighbour distances for embedded states.

    The calculation is delegated to the Julia backend.
    """
    e, t_int, m_int = validate_nearest_neighbor_backend_inputs(embedded, t, m)
    if t_int == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.int64)
    jl = _ensure()
    dist, idx = run_julia(
        jl.nearest_neighbor_distances,
        e,
        t_int,
        m_int,
    )
    return validate_nearest_neighbor_backend_outputs(dist, idx, t=t_int)
