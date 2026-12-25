# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Julia bridge for OPT-entropy

"""Julia backend for ``monitor/opt_entropy.py``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.experimental.accelerators._julia_runtime import (
    require_julia_main,
    run_julia,
)

from ._opt_entropy_validation import (
    expected_ordinal_pattern_backend_output,
    expected_transition_entropy_backend_output,
    ordinal_window_count,
    validate_ordinal_pattern_backend_output,
    validate_transition_entropy_backend_inputs,
    validate_transition_entropy_backend_output,
)

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]

__all__ = ["ordinal_pattern_sequence_julia", "transition_entropy_julia"]

_JULIA_FILE = Path(__file__).resolve().parents[5] / "julia" / "opt_entropy.jl"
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
    _JULIA_MODULE = JuliaMain.OptEntropy
    return _JULIA_MODULE


def ordinal_pattern_sequence_julia(
    series: FloatArray,
    dimension: int,
    delay: int,
) -> IntArray:
    """Compute the ordinal-pattern code sequence through the Julia backend.

    Parameters
    ----------
    series : FloatArray
        Finite real one-dimensional samples. Numeric object storage is allowed;
        Boolean, text, complex and temporal samples are refused before conversion.
    dimension : int
        Plain integer embedding dimension in [2, 7].
    delay : int
        Plain positive integer delay. An embedding exceeding the series length
        returns empty evidence before conversion to native parameter storage.

    Returns
    -------
    IntArray
        Stable Lehmer codes; empty when no embedding window fits.

    Raises
    ------
    ValueError
        If source types, dimensions, finite samples or backend outputs violate
        the ordinal embedding contract.
    """
    s, d, tau = validate_transition_entropy_backend_inputs(series, dimension, delay)
    count = ordinal_window_count(int(s.size), d, tau)
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    jl = _ensure()
    return validate_ordinal_pattern_backend_output(
        np.asarray(run_julia(jl.ordinal_pattern_sequence, s, d, tau)),
        n_windows=count,
        dimension=d,
        expected=expected_ordinal_pattern_backend_output(s, d, tau),
    )


def transition_entropy_julia(
    series: FloatArray,
    dimension: int,
    delay: int,
) -> float:
    """Compute the normalised transition entropy through the Julia backend.

    Parameters
    ----------
    series : FloatArray
        Finite real one-dimensional samples. Numeric object storage is allowed;
        Boolean, text, complex and temporal samples are refused before conversion.
    dimension : int
        Plain integer embedding dimension in [2, 7].
    delay : int
        Plain positive integer delay. An embedding exceeding the series length
        returns empty evidence before conversion to native parameter storage.

    Returns
    -------
    float
        Normalised entropy; zero when fewer than two patterns fit.

    Raises
    ------
    ValueError
        If source types, dimensions, finite samples or backend outputs violate
        the ordinal embedding contract.
    """
    s, d, tau = validate_transition_entropy_backend_inputs(series, dimension, delay)
    if ordinal_window_count(int(s.size), d, tau) < 2:
        return 0.0
    jl = _ensure()
    return validate_transition_entropy_backend_output(
        run_julia(jl.transition_entropy, s, d, tau),
        expected=expected_transition_entropy_backend_output(s, d, tau),
    )
