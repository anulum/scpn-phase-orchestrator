# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves phase compute pipeline

"""QueueWaves pipeline: from the signals of the services to one snapshot.

``PhaseComputePipeline`` removes the trend from every service signal, reads its
phase at each sample of the window, and measures how far the services move
together: within each layer, over all watched and all coordinating layers, and
between layers. It compares the watched coherence with the boundaries of the
compiled binding, keeps the regime and remembers which services took part in
harmful coherence. The pipeline changes only its own memory. It does not scrape
Prometheus, send alerts or apply the actions that it proposes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.apps.queuewaves.coherence import (
    group_coherence,
    group_field,
    locking_value,
    remove_trend,
    signal_phases,
    unit_phasors,
)
from scpn_phase_orchestrator.apps.queuewaves.config import (
    MIN_SAMPLES,
    ConfigCompiler,
    QueueWavesConfig,
)
from scpn_phase_orchestrator.binding.types import BindingSpec
from scpn_phase_orchestrator.imprint.state import ImprintState
from scpn_phase_orchestrator.imprint.update import ImprintModel
from scpn_phase_orchestrator.monitor.boundaries import BoundaryObserver, BoundaryState
from scpn_phase_orchestrator.oscillators.physical import PhysicalExtractor
from scpn_phase_orchestrator.supervisor.policy import SupervisorPolicyGains
from scpn_phase_orchestrator.supervisor.regimes import Regime, RegimeManager
from scpn_phase_orchestrator.upde._phase_wrap import wrap_phase

__all__ = ["PipelineSnapshot", "PhaseComputePipeline"]
FloatArray: TypeAlias = NDArray[np.float64]
ComplexArray: TypeAlias = NDArray[np.complex128]

IMPRINT_CEILING = 5.0
"""Imprint of a service that agrees completely with its layer for a long time."""


@dataclass(frozen=True)
class ServiceSnapshot:
    """What one tick measured of one service.

    ``phase`` belongs to the newest sample, ``omega`` is the median angular
    frequency in radians per second and ``amplitude`` the mean envelope over the
    window. ``coherence`` tells how far the service moves with the rest of its
    layer.
    """

    name: str
    layer: str
    phase: float
    omega: float
    amplitude: float
    imprint: float
    coherence: float = 0.0


@dataclass(frozen=True)
class PipelineSnapshot:
    """Full pipeline state after one tick: coherence, services, proposals.

    ``r_bad_limit`` is the value that independent services with the same memory
    stay below; an ``r_bad`` that does not exceed it is no evidence.
    ``watched_layers`` are the rows of ``plv_matrix`` whose agreement is harmful.
    ``missing`` names the services without enough data, which take no part.
    """

    tick: int
    timestamp: float
    r_good: float
    r_bad: float
    regime: str
    services: list[ServiceSnapshot]
    plv_matrix: list[list[float]]
    layer_states: list[dict[str, Any]]
    boundary_violations: list[str]
    actions: list[dict[str, Any]]
    r_bad_limit: float = 0.0
    watched_layers: list[int] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise snapshot to a JSON-compatible dict.

        Returns
        -------
        dict[str, Any]
            Serialise snapshot to a JSON-compatible dict.
        """
        return {
            "tick": self.tick,
            "timestamp": self.timestamp,
            "r_good": self.r_good,
            "r_bad": self.r_bad,
            "r_bad_limit": self.r_bad_limit,
            "regime": self.regime,
            "services": [
                {
                    "name": s.name,
                    "layer": s.layer,
                    "phase": s.phase,
                    "omega": s.omega,
                    "amplitude": s.amplitude,
                    "imprint": s.imprint,
                    "coherence": s.coherence,
                }
                for s in self.services
            ],
            "missing": self.missing,
            "plv_matrix": self.plv_matrix,
            "watched_layers": self.watched_layers,
            "layer_states": self.layer_states,
            "boundary_violations": self.boundary_violations,
            "actions": self.actions,
        }


class PhaseComputePipeline:
    """Measure the phase coherence of the services, one window per tick."""

    def __init__(self, cfg: QueueWavesConfig):
        self._cfg = cfg
        self._spec: BindingSpec = ConfigCompiler().compile(cfg)
        self._names = [
            name for layer in self._spec.layers for name in layer.oscillator_ids
        ]
        self._layer_names = [
            layer.name for layer in self._spec.layers for _ in layer.oscillator_ids
        ]
        self._rows = [
            np.array([self._names.index(name) for name in layer.oscillator_ids])
            for layer in self._spec.layers
        ]
        self._watched = np.array(
            [
                layer.index in self._spec.objectives.bad_layers
                for layer in self._spec.layers
                for _ in layer.oscillator_ids
            ]
        )
        self._boundary_observer = BoundaryObserver(self._spec.boundaries)
        self._regime_manager = RegimeManager()
        self._gains = SupervisorPolicyGains()
        # A window without the storm has forgotten it to one part in e.
        self._decay_rate = 1.0 / (cfg.buffer_length * cfg.scrape_interval_s)
        self._imprint_model = ImprintModel(self._decay_rate, IMPRINT_CEILING)
        self._imprint_state = ImprintState(
            m_k=np.zeros(len(self._names)), last_update=0.0
        )
        self._extractor = PhysicalExtractor()
        self._tick_count = 0

    @property
    def tick_count(self) -> int:
        """Number of pipeline ticks executed so far.

        Returns
        -------
        int
            Number of pipeline ticks executed so far.
        """
        return self._tick_count

    @property
    def regime(self) -> str:
        """Current regime label from the regime manager.

        Returns
        -------
        str
            Current regime label from the regime manager.
        """
        return self._regime_manager.current_regime.value

    @property
    def imprint_levels(self) -> FloatArray:
        """Per-service imprint memory levels.

        Returns
        -------
        FloatArray
            Per-service imprint memory levels.
        """
        return self._imprint_state.m_k

    def tick(self, buffers: dict[str, FloatArray]) -> PipelineSnapshot:
        """Measure one window of every service.

        Parameters
        ----------
        buffers : dict[str, FloatArray]
            Signals by service name, one sample per scrape interval. All end at
            the same moment. A service with fewer than ``MIN_SAMPLES`` samples, or
            with less than half of what the longest signal has, takes no part.

        Returns
        -------
        PipelineSnapshot
            The measured state. A tick without any watched service keeps the
            regime.

        Raises
        ------
        ValueError
            If the samples of a service are not finite real numbers or too large.
        """
        measured, signals = self._window(buffers)
        rest = remove_trend(signals)
        moving = np.any(rest != 0.0, axis=1)
        phases = np.zeros_like(rest)
        phases[moving] = signal_phases(rest[moving])
        phasors = np.zeros((len(self._names), rest.shape[1]), dtype=np.complex128)
        phasors[measured] = unit_phasors(phases, moving)
        self._tick_count += 1

        layers = [group_coherence(phasors[rows]) for rows in self._rows]
        fields = [group_field(phasors[rows]) for rows in self._rows]
        good = group_coherence(phasors[~self._watched])
        bad = group_coherence(phasors[self._watched])
        limit = bad.limit(self._cfg.thresholds.chance_sigma)
        boundary = self._boundary_observer.observe(
            {"R_bad": bad.value if bad.value > limit else 0.0}
        )
        if self._watched[measured].any():
            self._regime_manager.transition(self._proposed_regime(boundary))

        coherence = np.zeros(len(self._names))
        for rows, layer in zip(self._rows, layers, strict=True):
            coherence[rows] = layer.members
        storm = bad.value > max(limit, self._cfg.thresholds.r_bad_warn)
        self._remember(coherence, storm=storm)

        services = [
            self._service(row, rest[k], float(phases[k, -1]), float(coherence[row]))
            for k, row in enumerate(measured)
        ]
        return PipelineSnapshot(
            tick=self._tick_count,
            timestamp=time.time(),
            r_good=good.value,
            r_bad=bad.value,
            regime=self.regime,
            services=services,
            plv_matrix=_locking_matrix(fields),
            layer_states=[
                {"R": layer.value, "psi": _newest_phase(group)}
                for layer, group in zip(layers, fields, strict=True)
            ],
            boundary_violations=boundary.violations,
            actions=self._proposals(),
            r_bad_limit=limit,
            watched_layers=list(self._spec.objectives.bad_layers),
            missing=[
                name for row, name in enumerate(self._names) if row not in measured
            ],
        )

    def _window(self, buffers: dict[str, FloatArray]) -> tuple[list[int], FloatArray]:
        """Return the rows with enough data and their newest common samples."""
        lengths = {
            row: len(buffers[name])
            for row, name in enumerate(self._names)
            if name in buffers and len(buffers[name]) >= MIN_SAMPLES
        }
        longest = max(lengths.values(), default=0)
        rows = [row for row, length in lengths.items() if 2 * length >= longest]
        samples = min((lengths[row] for row in rows), default=MIN_SAMPLES)
        signals = [buffers[self._names[row]][-samples:] for row in rows]
        return rows, np.array(signals, dtype=np.float64).reshape(len(rows), samples)

    def _proposed_regime(self, boundary: BoundaryState) -> Regime:
        """Return the regime for the crossed boundaries of the watched layers."""
        if boundary.hard_violations:
            return Regime.CRITICAL
        if not boundary.soft_violations:
            return Regime.NOMINAL
        calming = self._regime_manager.current_regime in (
            Regime.CRITICAL,
            Regime.RECOVERY,
        )
        return Regime.RECOVERY if calming else Regime.DEGRADED

    def _proposals(self) -> list[dict[str, Any]]:
        """Return what an operator may change: always less coupling, never more."""
        regime = self._regime_manager.current_regime
        if regime not in (Regime.DEGRADED, Regime.CRITICAL):
            return []
        actions: list[dict[str, Any]] = []
        if regime is Regime.CRITICAL:
            actions.append(
                {"knob": "zeta", "scope": "global", "value": self._gains.zeta_bump}
            )
        actions.extend(
            {"knob": "K", "scope": f"layer_{index}", "value": self._gains.k_reduce}
            for index in self._spec.objectives.bad_layers
        )
        return actions

    def _remember(self, coherence: FloatArray, *, storm: bool) -> None:
        """Let the imprint of the services in a storm rise and the others fade."""
        share = coherence * self._watched if storm else np.zeros_like(coherence)
        self._imprint_state = self._imprint_model.update(
            self._imprint_state,
            share * IMPRINT_CEILING * self._decay_rate,
            self._cfg.scrape_interval_s,
        )

    def _service(
        self, row: int, rest: FloatArray, phase: float, coherence: float
    ) -> ServiceSnapshot:
        """Return the snapshot of one service with data."""
        state = self._extractor.extract(rest, 1.0 / self._cfg.scrape_interval_s)[0]
        return ServiceSnapshot(
            name=self._names[row],
            layer=self._layer_names[row],
            phase=phase,
            omega=float(state.omega),
            amplitude=float(state.amplitude),
            imprint=float(self._imprint_state.m_k[row]),
            coherence=coherence,
        )


def _newest_phase(group: ComplexArray) -> float:
    """Return the phase of a mean field at its newest sample."""
    return wrap_phase(float(np.angle(group[-1])))


def _locking_matrix(fields: list[ComplexArray]) -> list[list[float]]:
    """Return the locking values between all pairs of layers, zero for itself."""
    values = np.zeros((len(fields), len(fields)))
    for i, first in enumerate(fields):
        for j in range(i):
            values[i, j] = values[j, i] = locking_value(first, fields[j])
    return values.tolist()
