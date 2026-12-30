# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — UPDE diagnostic metrics

"""Immutable diagnostic dataclasses for UPDE lock and layer state snapshots.

The module contains data-only records for pairwise lock signatures, per-layer
coherence and amplitude summaries, and aggregate UPDE diagnostic state. These
types intentionally perform no simulation, I/O, or mutation beyond dataclass
construction; producers are responsible for numeric validation before emitting
snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

__all__ = ["LockSignature", "LayerState", "UPDEState"]
FloatArray: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class LockSignature:
    """Phase-locking value and mean lag between two layers."""

    source_layer: int
    target_layer: int
    plv: float
    mean_lag: float


@dataclass(frozen=True)
class LayerState:
    """Per-layer diagnostics: order parameter R, mean phase, amplitude stats."""

    R: float
    psi: float
    lock_signatures: dict[str, LockSignature] = field(default_factory=dict)
    mean_amplitude: float = 0.0
    amplitude_spread: float = 0.0


@dataclass(frozen=True)
class UPDEState:
    """Full UPDE diagnostic snapshot: per-layer states and aggregates.

    ``pac_max`` is ``None`` as long as nothing measured it. A policy rule about it
    does not fire then.
    """

    layers: list[LayerState]
    cross_layer_alignment: FloatArray
    stability_proxy: float
    regime_id: str
    mean_amplitude: float = 0.0
    pac_max: float | None = None
    subcritical_fraction: float = 0.0
    boundary_violation_count: int = 0
    imprint_mean: float = 0.0
