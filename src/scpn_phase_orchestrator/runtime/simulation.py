# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — shared non-actuating simulation core

"""Single-source closed/open-loop simulation core for binding specs.

The CLI ``spo run`` command and the public ``Orchestrator.evaluate`` API both
call :func:`simulate`, so a binding spec is advanced by exactly one
implementation — there is no second loop to drift out of fidelity.

The core is non-actuating: it never writes to hardware, opens a network
connection, or enforces a safety tier (tier enforcement is a caller policy, kept
in the CLI). It supports both the Kuramoto (UPDE) and amplitude (Stuart-Landau)
engines, optional Hebbian imprint plasticity, geometry-prior projection,
exogenous physical/informational/symbolic drivers, Petri-net protocol gating,
boundary observation, and the supervisor + domainpack policy control loop.

``policy_enabled`` is the open/closed-loop switch:

* ``True`` (closed loop) — the supervisor and domainpack policy evaluate the
  state every control interval and their bounded, projected actions feed back
  into coupling, lag, damping, and drive. This is what ``spo run`` uses.
* ``False`` (open loop) — the same exogenous drivers and intrinsic plasticity
  still run, but no control feedback is applied. This is the baseline against
  which the closed-loop orchestration uplift is measured on the same seed.

``control_mode`` is intentionally narrower than the actuation catalogue. The
generic binding-spec loop accepts only ``"supervisor_policy"``; Koopman MPC stays
in the specialized offline/review-only dVOC damping pipeline where its fitted
predictor, plant model, and evidence boundaries are explicit.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.actuation.constraints import ActionProjector
from scpn_phase_orchestrator.binding import (
    ChannelRuntimeExecution,
    ChannelRuntimeExecutor,
    resolved_binding_config,
)
from scpn_phase_orchestrator.binding.boundary_sources import (
    boundary_source_errors,
    unchecked_boundaries,
)
from scpn_phase_orchestrator.coupling.geometry_constraints import (
    GeometryConstraint,
    NonNegativeConstraint,
    SymmetryConstraint,
    project_knm,
)
from scpn_phase_orchestrator.coupling.knm import CouplingBuilder, CouplingState
from scpn_phase_orchestrator.drivers.psi_informational import InformationalDriver
from scpn_phase_orchestrator.drivers.psi_physical import PhysicalDriver
from scpn_phase_orchestrator.drivers.psi_symbolic import SymbolicDriver
from scpn_phase_orchestrator.exceptions import AuditError
from scpn_phase_orchestrator.imprint.state import ImprintState
from scpn_phase_orchestrator.imprint.update import ImprintModel
from scpn_phase_orchestrator.monitor.boundaries import (
    BoundaryObserver,
    BoundaryState,
)
from scpn_phase_orchestrator.monitor.twin_confidence import TwinConfidenceScore
from scpn_phase_orchestrator.monitor.twin_conformal_gate import (
    confidence_nonconformity,
)
from scpn_phase_orchestrator.supervisor.action_bounds import ActionBounds
from scpn_phase_orchestrator.supervisor.events import EventBus, RegimeEvent
from scpn_phase_orchestrator.supervisor.petri_adapter import PetriNetAdapter
from scpn_phase_orchestrator.supervisor.petri_net import petri_net_from_protocol
from scpn_phase_orchestrator.supervisor.policy import SupervisorPolicy
from scpn_phase_orchestrator.supervisor.policy_rules import (
    PolicyEngine,
    load_policy_rules,
)
from scpn_phase_orchestrator.supervisor.regimes import RegimeManager
from scpn_phase_orchestrator.upde.engine import UPDEEngine
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState
from scpn_phase_orchestrator.upde.order_params import (
    compute_order_parameter,
    compute_plv,
)
from scpn_phase_orchestrator.upde.pac_turns import WholeTurnCoupling
from scpn_phase_orchestrator.upde.stuart_landau import StuartLandauEngine

if TYPE_CHECKING:
    from pathlib import Path

    from scpn_phase_orchestrator.binding.types import BindingSpec
    from scpn_phase_orchestrator.monitor.twin_conformal_gate import (
        ConformalDecision,
        TwinConformalGate,
    )
    from scpn_phase_orchestrator.runtime.audit_logger import (
        AuditLogger,
        AuditStreamIntegrityResult,
    )
    from scpn_phase_orchestrator.supervisor.alignment import ValueAlignmentDecision

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float64]
SimulationControlMode = Literal["supervisor_policy"]
ScenarioCallback = Callable[["SimulationScenarioContext"], None]
TwinConfidenceSource = Callable[
    ["SimulationTwinConfidenceContext"],
    TwinConfidenceScore,
]

__all__ = [
    "SimulationResult",
    "SimulationScenarioContext",
    "SimulationTwinConfidenceContext",
    "SimulationControlMode",
    "TwinConfidenceSource",
    "simulate",
    "petri_net_from_protocol",
]


@dataclass(frozen=True)
class SimulationResult:
    """Outcome of one :func:`simulate` run.

    Attributes
    ----------
        spec_name: Binding-spec name.
        steps: Number of steps advanced.
        policy_enabled: Whether the closed-loop control feedback was active.
        control_mode: Live control surface used by the simulation core.
        amplitude_mode: Whether the Stuart-Landau (amplitude) engine was used.
        final_phases: Final oscillator phases, shape ``(n,)``.
        final_amplitudes: Final amplitudes for amplitude mode, else ``None``.
        r_good: Final order parameter over the objective good layers.
        r_bad: Final order parameter over the objective bad layers.
        separation: ``r_good - r_bad`` (the coherence objective margin).
        final_regime: Final regime label.
        mean_amplitude: Final mean amplitude for amplitude mode, else ``None``.
        r_good_history / r_bad_history: Per-step good/bad order parameters.
        boundary_violation_total: Summed boundary violations across steps.
        action_total: Total projected control actions applied (0 when open loop).
        conformal_admission_total: Number of live policy ticks scored by the
            conformal twin-confidence admission gate.
        conformal_admission_rejections: Number of scored policy ticks rejected by
            the conformal admission gate. Rejected ticks suppress all proposed
            actions for that control interval.
        last_conformal_admission: Last conformal admission decision, when the
            optional gate was active.
        audit_event_stream_integrity: Close-time protobuf audit-stream integrity
            summary when an event stream was written, else ``None``. Under the
            default ``strict_audit_integrity`` this is always ``ok`` (a failed
            check fails the run closed); it can carry a failed summary only when
            :func:`simulate` was called with ``strict_audit_integrity=False``.
        action_bound_refusals: Number of actions that the ``value_alignment``
            bounds of the binding refused.
        lowest_alignment_score: Lowest alignment score of the proposed actions,
            recorded only; ``None`` without bounds or without an action.
    """

    spec_name: str
    steps: int
    policy_enabled: bool
    control_mode: str
    amplitude_mode: bool
    final_phases: FloatArray
    final_amplitudes: FloatArray | None
    r_good: float
    r_bad: float
    separation: float
    final_regime: str
    mean_amplitude: float | None
    r_good_history: tuple[float, ...]
    r_bad_history: tuple[float, ...]
    boundary_violation_total: int
    action_total: int
    conformal_admission_total: int = 0
    conformal_admission_rejections: int = 0
    last_conformal_admission: ConformalDecision | None = None
    audit_event_stream_integrity: AuditStreamIntegrityResult | None = None
    action_bound_refusals: int = 0
    lowest_alignment_score: float | None = None

    def to_record(self) -> dict[str, object]:
        """Return a deterministic JSON-serialisable summary (history omitted).

        Returns
        -------
        dict[str, object]
            Return a deterministic JSON-serialisable summary (history omitted).
        """
        return {
            "spec_name": self.spec_name,
            "steps": self.steps,
            "policy_enabled": self.policy_enabled,
            "control_mode": self.control_mode,
            "amplitude_mode": self.amplitude_mode,
            "r_good": self.r_good,
            "r_bad": self.r_bad,
            "separation": self.separation,
            "final_regime": self.final_regime,
            "mean_amplitude": self.mean_amplitude,
            "boundary_violation_total": self.boundary_violation_total,
            "action_total": self.action_total,
            "conformal_admission_total": self.conformal_admission_total,
            "conformal_admission_rejections": self.conformal_admission_rejections,
            "action_bound_refusals": self.action_bound_refusals,
            "lowest_alignment_score": self.lowest_alignment_score,
            "last_conformal_admission": (
                self.last_conformal_admission.to_audit_record()
                if self.last_conformal_admission is not None
                else None
            ),
            "audit_event_stream_integrity": (
                self.audit_event_stream_integrity.to_audit_record()
                if self.audit_event_stream_integrity is not None
                else None
            ),
        }


@dataclass
class SimulationScenarioContext:
    """Mutable, validated per-step scenario hook context.

    Scenario hooks are non-actuating perturbation fixtures for benchmarks and
    case-study replay. They may mutate phase/frequency arrays in place or assign
    updated ``coupling``, ``zeta``, and ``psi_target`` values. The simulation
    core validates those fields immediately after the hook returns.
    """

    spec_name: str
    step: int
    sample_period_s: float
    phases: FloatArray
    omegas: FloatArray
    coupling: CouplingState
    zeta: float
    psi_target: float
    layer_osc_ranges: dict[int, list[int]]
    rng: np.random.Generator


@dataclass(frozen=True)
class SimulationTwinConfidenceContext:
    """Read-only live state handed to a twin-confidence source.

    The simulation core does not know how a deployment acquires observed twin
    data. A configured source receives this context, computes or retrieves a
    :class:`~scpn_phase_orchestrator.monitor.twin_confidence.TwinConfidenceScore`,
    and the conformal gate uses that score to admit or reject the current policy
    tick.

    Attributes
    ----------
    spec_name : str
        Binding-spec name being simulated.
    step : int
        Zero-based simulation step for the policy tick.
    sample_period_s : float
        Integration sample period in seconds.
    model_phases : FloatArray
        Current model phase vector after the integration step.
    r_good, r_bad : float
        Objective-layer order parameters for the current model state.
    regime : str
        Current supervisor regime label.
    boundary_violation_count : int
        Number of boundary violations on the current step.
    proposed_action_count : int
        Number of projected actions proposed before conformal admission.
    layer_order_parameters : tuple[float, ...]
        Per-layer order parameters for the current model state.
    """

    spec_name: str
    step: int
    sample_period_s: float
    model_phases: FloatArray
    r_good: float
    r_bad: float
    regime: str
    boundary_violation_count: int
    proposed_action_count: int
    layer_order_parameters: tuple[float, ...]


PsiDriver = PhysicalDriver | InformationalDriver | SymbolicDriver


@dataclass(frozen=True)
class _AmplitudeIntegrator:
    """Stuart-Landau engine with the spec's growth rates and amplitude gain.

    ``simulate`` holds either this or a :class:`UPDEEngine`, so the stepping
    loop selects the integrator by type and no optional attribute needs an
    assertion.
    """

    engine: StuartLandauEngine
    mu: FloatArray
    epsilon: float


def _spec_drive(spec: BindingSpec) -> tuple[float, float, PsiDriver | None]:
    """Return the drive a binding spec declares: baseline zeta, Psi, Psi driver.

    Shared by :func:`simulate` and the live ``runtime.server.SimulationState``
    so the dashboard, gRPC stream and Studio replay integrate the same driven
    dynamics as ``spo run``.
    """
    zeta = max(
        (cfg.get("zeta", 0.0) for cfg in spec.drivers.all_channel_configs().values()),
        default=0.0,
    )
    psi_target = spec.drivers.physical.get("psi", 0.0)
    psi_driver: PsiDriver | None = None
    if "frequency" in spec.drivers.physical:
        psi_driver = PhysicalDriver(
            frequency=spec.drivers.physical["frequency"],
            amplitude=spec.drivers.physical.get("amplitude", 1.0),
        )
    elif "cadence_hz" in spec.drivers.informational:
        psi_driver = InformationalDriver(
            cadence_hz=spec.drivers.informational["cadence_hz"],
        )
    elif "sequence" in spec.drivers.symbolic:
        psi_driver = SymbolicDriver(
            sequence=spec.drivers.symbolic["sequence"],
        )
    return float(zeta), float(psi_target), psi_driver


def _log_decisions(
    audit_logger: AuditLogger,
    kind: str,
    decided: Sequence[tuple[int, ConformalDecision | ValueAlignmentDecision]],
) -> None:
    """Write the decisions of a gate with the steps they belong to."""
    for step_idx, decision in decided:
        audit_logger.log_event(
            kind, {"step": step_idx, "decision": decision.to_audit_record()}
        )


def _driver_psi(driver: PsiDriver, step_idx: int, sample_period_s: float) -> float:
    """Return the Psi target a driver sets for zero-based step ``step_idx``."""
    if isinstance(driver, SymbolicDriver):
        return float(driver.compute(step_idx))
    return float(driver.compute(step_idx * sample_period_s))


def _ttl_steps(ttl_s: float, sample_period_s: float) -> int:
    """Return the integration steps a TTL covers, rounding a partial step up.

    ``int(ttl / dt)`` truncated: 0.3 s at 0.1 s gave 2 steps (0.3 / 0.1 is
    2.999...), a TTL under one step gave 0, which never expired, and the
    countdown then applied the action for one step fewer than it counted.
    """
    return max(0, math.ceil(ttl_s / sample_period_s - 1e-9))


#: Amplitude below which an oscillator counts as subcritical.
_SUBCRITICAL_AMPLITUDE = 0.1


@dataclass(frozen=True)
class _StepObservation:
    """What one integrated step means for the boundaries and the supervisor.

    ``raw_layers`` are the measured layer states. ``upde_state`` and ``metrics``
    hold them after the delay and confidence policies of their channels, which
    ``channel_runtime`` records.
    """

    raw_layers: list[LayerState]
    channel_runtime: ChannelRuntimeExecution
    metrics: dict[str, float]
    boundary_state: BoundaryState
    upde_state: UPDEState


class _StepObserver:
    """Measure integrated steps and check them against the declared boundaries.

    Shared by :func:`simulate` and the live ``runtime.server.SimulationState``,
    so a boundary names the same variables with the same values in both. It
    remembers the turns of the phases for ``pac_max`` and the held layers of delayed
    channels: a run that starts again needs a new observer.

    A binding with a hard boundary that could never act is refused, and the log
    names every other boundary that the run does not check.
    """

    def __init__(self, spec: BindingSpec, boundary_observer: BoundaryObserver) -> None:
        if errors := boundary_source_errors(spec):
            raise ValueError("; ".join(errors))
        for notice in unchecked_boundaries(spec):
            logger.warning("%s", notice)
        self._boundary_observer = boundary_observer
        self._channel_runtime = ChannelRuntimeExecutor.from_spec(spec)
        self._members: list[list[int]] = []
        first = 0
        for layer in spec.layers:
            last = first + len(layer.oscillator_ids)
            self._members.append(list(range(first, last)))
            first = last
        self._coupling: WholeTurnCoupling | None = None

    def observe(
        self,
        phases: FloatArray,
        amplitudes: FloatArray | None,
        *,
        step: int,
        regime_id: str,
        imprint: ImprintState | None,
    ) -> _StepObservation:
        """Return the observation of one integrated step.

        ``amplitudes`` is ``None`` for a phase-only run, which has no amplitude
        metrics. ``step`` goes into the event of a violated boundary.
        """
        raw_layers = [
            self._layer_state(phases, amplitudes, ids) for ids in self._members
        ]
        channel_runtime = self._channel_runtime.execute(raw_layers)
        layers = list(channel_runtime.layers)
        mean_r = float(np.mean([layer.R for layer in layers])) if layers else 0.0
        metrics = {"R": mean_r}
        if amplitudes is not None:
            metrics.update(self._amplitude_metrics(phases, amplitudes))
        for index, layer in enumerate(layers):
            metrics[f"R_{index}"] = layer.R
        boundary_state = self._boundary_observer.observe(metrics, step=step)
        upde_state = UPDEState(
            layers=layers,
            cross_layer_alignment=self._layer_alignment(phases),
            stability_proxy=mean_r,
            regime_id=regime_id,
            mean_amplitude=metrics.get("mean_amplitude", 0.0),
            pac_max=metrics.get("pac_max"),
            subcritical_fraction=metrics.get("subcritical_fraction", 0.0),
            boundary_violation_count=len(boundary_state.violations),
            imprint_mean=0.0 if imprint is None else float(np.mean(imprint.m_k)),
        )
        return _StepObservation(
            raw_layers=raw_layers,
            channel_runtime=channel_runtime,
            metrics=metrics,
            boundary_state=boundary_state,
            upde_state=upde_state,
        )

    @staticmethod
    def _layer_state(
        phases: FloatArray, amplitudes: FloatArray | None, ids: list[int]
    ) -> LayerState:
        """Return the coherence and the amplitude statistics of one layer."""
        if not ids:
            return LayerState(R=0.0, psi=0.0)
        r, psi = compute_order_parameter(phases[ids])
        if amplitudes is None:
            return LayerState(R=r, psi=psi)
        mean = float(np.mean(amplitudes[ids]))
        return LayerState(
            R=r,
            psi=psi,
            mean_amplitude=mean,
            amplitude_spread=(
                float(np.std(amplitudes[ids]) / mean) if mean > 0 else 0.0
            ),
        )

    def _amplitude_metrics(
        self, phases: FloatArray, amplitudes: FloatArray
    ) -> dict[str, float]:
        """Return the metrics of an amplitude run and remember its step.

        ``pac_max`` is missing until an oscillator went round its whole circle.
        """
        metrics = {
            "mean_amplitude": float(np.mean(amplitudes)),
            "subcritical_fraction": (
                int(np.sum(amplitudes < _SUBCRITICAL_AMPLITUDE)) / amplitudes.size
            ),
        }
        if self._coupling is None:
            self._coupling = WholeTurnCoupling(phases.size)
        pac_max = self._coupling.update(phases, amplitudes)
        if pac_max is not None:
            metrics["pac_max"] = pac_max
        return metrics

    def _layer_alignment(self, phases: FloatArray) -> FloatArray:
        """Return the phase-locking value of every pair of layers."""
        n_layers = len(self._members)
        alignment = np.zeros((n_layers, n_layers))
        for i in range(n_layers):
            for j in range(i + 1, n_layers):
                size = min(len(self._members[i]), len(self._members[j]))
                if size:
                    plv = compute_plv(
                        phases[self._members[i][:size]],
                        phases[self._members[j][:size]],
                    )
                    alignment[i, j] = alignment[j, i] = plv
        return alignment


def _scale_layer_coupling(
    knm: FloatArray,
    scope: str,
    value: float,
    layer_osc_ranges: dict[int, list[int]],
) -> FloatArray:
    """Return ``knm`` with every coupling of one layer scaled by ``1 + value``.

    The couplings of a layer are those between its oscillators and those that
    join them to other layers, in both directions. Each is scaled once.
    """
    members = {f"layer_{index}": ids for index, ids in layer_osc_ranges.items()}
    if scope not in members:
        raise ValueError(
            f"control action scope {scope!r} names no layer of the binding; "
            f"layers: {sorted(members)}"
        )
    of_layer = np.zeros(knm.shape, dtype=np.bool_)
    of_layer[members[scope], :] = True
    of_layer[:, members[scope]] = True
    scaled: FloatArray = np.where(of_layer, knm * (1.0 + value), knm)
    return scaled


def _objective_r(
    phases: FloatArray,
    layer_indices: list[int],
    layer_osc_ranges: dict[int, list[int]],
) -> float:
    """Return the order-parameter objective for the scenario."""
    selected = [
        phases[i] for idx in layer_indices for i in layer_osc_ranges.get(idx, [])
    ]
    if not selected:
        return 0.0
    return float(compute_order_parameter(np.array(selected))[0])


def _scenario_vector(value: object, *, name: str, n_osc: int) -> FloatArray:
    """Return a named vector field from a scenario, else raise."""
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (n_osc,):
        raise ValueError(f"scenario {name} must have shape ({n_osc},)")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"scenario {name} must contain only finite values")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _scenario_scalar(value: object, *, name: str) -> float:
    """Return a named scalar field from a scenario, else raise."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"scenario {name} must be a finite real scalar")
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"scenario {name} must be a finite real scalar")
    return scalar


def _apply_scenario_context(
    context: SimulationScenarioContext,
    *,
    n_osc: int,
) -> tuple[FloatArray, FloatArray, CouplingState, float, float]:
    """Apply the scenario context to the simulation state."""
    if not isinstance(context.coupling, CouplingState):
        raise ValueError("scenario coupling must be a CouplingState")
    phases = _scenario_vector(context.phases, name="phases", n_osc=n_osc)
    omegas = _scenario_vector(context.omegas, name="omegas", n_osc=n_osc)
    zeta = _scenario_scalar(context.zeta, name="zeta")
    psi_target = _scenario_scalar(context.psi_target, name="psi_target")
    return phases, omegas, context.coupling, zeta, psi_target


def simulate(
    spec: BindingSpec,
    *,
    steps: int = 100,
    seed: int = 42,
    policy_enabled: bool = True,
    control_mode: SimulationControlMode = "supervisor_policy",
    audit_logger: AuditLogger | None = None,
    strict_audit_integrity: bool = True,
    binding_spec_path: Path | None = None,
    scenario_hook: ScenarioCallback | None = None,
    conformal_gate: TwinConformalGate | None = None,
    twin_confidence_source: TwinConfidenceSource | None = None,
) -> SimulationResult:
    """Advance a binding spec for ``steps`` and return the simulation outcome.

    Parameters
    ----------
    spec : BindingSpec
        A validated binding spec.
    steps : int
        Number of integration steps.
    seed : int
        RNG seed for the initial phases.
    policy_enabled : bool
        Closed-loop control feedback on (``True``) or open-loop baseline (``False``).
    control_mode : {"supervisor_policy"}
        The live control surface used by the generic binding-spec simulator.
        Koopman MPC is intentionally not a selectable ``simulate`` mode; it
        remains a review-only/offline proposal surface in
        :mod:`scpn_phase_orchestrator.runtime.dvoc_oscillation_damping`.
    audit_logger : AuditLogger | None
        Optional logger; when given, the header, per-step records, and events are
        written. The caller owns its lifecycle (close).
    strict_audit_integrity : bool
        Fail closed on a broken audit chain. When ``True`` (default) and the audit
        logger owns a protobuf event stream whose close-time integrity check fails,
        the run raises :class:`~scpn_phase_orchestrator.exceptions.AuditError`
        instead of returning a result with a computed but unenforced
        ``audit_event_stream_integrity`` field. Set ``False`` to attach the failed
        result for inspection without failing the run.
    binding_spec_path : Path | None
        Optional path to the spec, used only to locate an adjacent ``policy.yaml``. When
        ``None``, no domainpack policy rules are loaded (the supervisor policy still
        runs when ``policy_enabled``).
    scenario_hook : ScenarioCallback | None
        Optional deterministic per-step perturbation hook for benchmark and case-study
        scenarios. The hook can mutate phases, frequencies, coupling, ``zeta``, or
        ``psi_target`` in a validated :class:`SimulationScenarioContext`; it cannot
        perform actuation.
    conformal_gate : TwinConformalGate | None
        Optional calibrated conformal twin-confidence gate. When supplied with
        ``twin_confidence_source``, the gate scores every live policy tick before
        actions are applied. It is asked with the regime of the supervisor
        (``nominal``, ``degraded``, ``critical`` or ``recovery``): calibrate it
        under these names, under ``default`` for the others, or both.
    twin_confidence_source : TwinConfidenceSource | None
        Callable that returns a twin-confidence score for the current policy tick.
        It must be supplied together with ``conformal_gate``.

    Returns
    -------
    SimulationResult
        A :class:`SimulationResult`.

    Raises
    ------
    ValueError
        If the spec declares no oscillators, an unsupported control mode, an
        incomplete conformal-admission configuration, a regime for which the
        gate holds neither a calibration nor a ``default`` one, or a scenario hook
        leaves an amplitude-mode run with a coupling that has no amplitude matrix.
    AuditError
        If ``strict_audit_integrity`` and the audit event-stream integrity check
        fails at close time (the recorded run cannot be trusted).
    """
    if control_mode != "supervisor_policy":
        raise ValueError(
            "simulate control_mode must be 'supervisor_policy'; Koopman MPC is "
            "offline/review-only via runtime.dvoc_oscillation_damping"
        )
    if (conformal_gate is None) != (twin_confidence_source is None):
        raise ValueError(
            "conformal_gate and twin_confidence_source must be supplied together"
        )

    n_osc = sum(len(layer.oscillator_ids) for layer in spec.layers)
    if n_osc == 0:
        raise ValueError("no oscillators defined in layers")

    binding_summary = resolved_binding_config(spec)
    builder = CouplingBuilder()
    amplitude_spec = spec.amplitude
    amplitude_mode = amplitude_spec is not None
    integrator: _AmplitudeIntegrator | UPDEEngine

    if amplitude_spec is not None:
        coupling = builder.build_with_amplitude(
            n_osc,
            spec.coupling.base_strength,
            spec.coupling.decay_alpha,
            amplitude_spec.amp_coupling_strength,
            amplitude_spec.amp_coupling_decay,
        )
        integrator = _AmplitudeIntegrator(
            engine=StuartLandauEngine(n_osc, dt=spec.sample_period_s),
            mu=np.full(n_osc, amplitude_spec.mu),
            epsilon=amplitude_spec.epsilon,
        )
    else:
        coupling = builder.build(
            n_osc,
            spec.coupling.base_strength,
            spec.coupling.decay_alpha,
        )
        integrator = UPDEEngine(n_osc, dt=spec.sample_period_s)

    # The bus keeps its latest events only and each source counts its own steps;
    # the audit needs every event at the step of the run.
    step_idx = 0
    run_events: list[tuple[int, RegimeEvent]] = []
    event_bus = EventBus()
    event_bus.subscribe(lambda event: run_events.append((step_idx, event)))
    boundary_observer = BoundaryObserver(spec.boundaries)
    boundary_observer.set_event_bus(event_bus)
    step_observer = _StepObserver(spec, boundary_observer)
    action_bounds = ActionBounds(spec)
    regime_manager = RegimeManager(event_bus=event_bus)

    petri_adapter: PetriNetAdapter | None = None
    if spec.protocol_net is not None:
        net, marking = petri_net_from_protocol(spec.protocol_net)
        petri_adapter = PetriNetAdapter(
            net,
            marking,
            spec.protocol_net.place_regime,
            event_bus=event_bus,
        )

    supervisor = SupervisorPolicy(regime_manager, petri_adapter=petri_adapter)
    projector = ActionProjector.from_actuator_mappings(spec.actuators)
    prev_values: dict[str, float] = {"K": 0.0, "zeta": 0.0, "alpha": 0.0, "Psi": 0.0}

    policy_engine: PolicyEngine | None = None
    if binding_spec_path is not None:
        policy_path = binding_spec_path.parent / "policy.yaml"
        if policy_path.exists():
            rules = load_policy_rules(policy_path)
            if rules:
                policy_engine = PolicyEngine(rules)

    imprint_model: ImprintModel | None = None
    imprint_state: ImprintState | None = None
    if spec.imprint_model is not None:
        imprint_model = ImprintModel(
            spec.imprint_model.decay_rate,
            spec.imprint_model.saturation,
            spec.imprint_model.modulates,
        )
        imprint_state = ImprintState(m_k=np.zeros(n_osc), last_update=0.0)

    geo_constraints: list[GeometryConstraint] = []
    if spec.geometry_prior is not None:
        ct = spec.geometry_prior.constraint_type.lower()
        if "symmetric" in ct:
            geo_constraints.append(SymmetryConstraint())
        if "non_negative" in ct or "nonneg" in ct:
            geo_constraints.append(NonNegativeConstraint())

    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2 * np.pi, n_osc)
    omegas = np.array(spec.get_omegas(), dtype=np.float64)

    amplitudes = np.array([], dtype=np.float64)
    input_amplitudes = np.array([], dtype=np.float64)
    sl_state = np.array([], dtype=np.float64)
    if isinstance(integrator, _AmplitudeIntegrator):
        r_init = np.sqrt(np.maximum(integrator.mu, 0.0))
        sl_state = np.concatenate([phases, r_init])

    layer_osc_ranges: dict[int, list[int]] = {}
    osc_idx = 0
    for layer in spec.layers:
        n_layer = len(layer.oscillator_ids)
        layer_osc_ranges[layer.index] = list(range(osc_idx, osc_idx + n_layer))
        osc_idx += n_layer

    zeta, psi_target, psi_driver = _spec_drive(spec)
    # A zeta action is an offset on the spec's baseline drive that lasts a whole
    # number of integration steps; at expiry the baseline returns (resetting to
    # 0.0 dropped a non-zero baseline for the rest of the run).
    zeta_baseline = zeta
    zeta_expires_at: int | None = None

    control_interval = max(1, round(spec.control_period_s / spec.sample_period_s))

    if audit_logger is not None:
        audit_logger.log_header(
            n_oscillators=n_osc,
            dt=spec.sample_period_s,
            seed=seed,
            amplitude_mode=amplitude_mode,
            binding_config=binding_summary,
            control_mode=control_mode,
            control_interval=control_interval,
        )

    r_good_history: list[float] = []
    r_bad_history: list[float] = []
    boundary_violation_total = 0
    action_total = 0
    conformal_decisions: list[tuple[int, ConformalDecision]] = []
    eff_mu: FloatArray | None = None

    for step_idx in range(steps):
        if zeta_expires_at is not None and step_idx >= zeta_expires_at:
            zeta = zeta_baseline
            zeta_expires_at = None

        if psi_driver is not None:
            psi_target = _driver_psi(psi_driver, step_idx, spec.sample_period_s)

        if scenario_hook is not None:
            context = SimulationScenarioContext(
                spec_name=spec.name,
                step=step_idx,
                sample_period_s=spec.sample_period_s,
                phases=phases,
                omegas=omegas,
                coupling=coupling,
                zeta=zeta,
                psi_target=psi_target,
                layer_osc_ranges=layer_osc_ranges,
                rng=rng,
            )
            scenario_hook(context)
            phases, omegas, coupling, zeta, psi_target = _apply_scenario_context(
                context,
                n_osc=n_osc,
            )
            if amplitude_mode:
                # The Stuart-Landau engine integrates sl_state, not phases, so a
                # hook's phase edit must be written into it or it is dropped.
                sl_state = np.concatenate([phases, sl_state[n_osc:]])

        eff_knm = coupling.knm
        eff_alpha = coupling.alpha
        if imprint_model is not None and imprint_state is not None:
            eff_knm = imprint_model.modulate_coupling(eff_knm, imprint_state)
            eff_alpha = imprint_model.modulate_lag(eff_alpha, imprint_state)
        if geo_constraints:
            eff_knm = project_knm(eff_knm, geo_constraints)

        input_phases = phases.copy()
        logged_zeta = zeta
        logged_psi = psi_target
        if isinstance(integrator, _AmplitudeIntegrator):
            knm_r = coupling.knm_r
            if knm_r is None:
                # A scenario hook may replace the coupling; the Stuart-Landau
                # step cannot run without its amplitude coupling matrix.
                raise ValueError(
                    "amplitude mode needs a coupling with an amplitude matrix (knm_r)"
                )
            eff_mu = integrator.mu
            if imprint_model is not None and imprint_state is not None:
                eff_mu = imprint_model.modulate_mu(integrator.mu, imprint_state)
            # Capture the pre-step amplitudes so the audit record pairs them with
            # the pre-step phases. Logging post-step amplitudes alongside pre-step
            # phases yields a mixed state that no single step produced, which is
            # what broke `spo replay --verify` for amplitude-driven specs.
            input_amplitudes = sl_state[n_osc:].copy()
            sl_state = integrator.engine.step(
                sl_state,
                omegas,
                eff_mu,
                eff_knm,
                knm_r,
                zeta,
                psi_target,
                eff_alpha,
                epsilon=integrator.epsilon,
            )
            phases = sl_state[:n_osc]
            amplitudes = sl_state[n_osc:]
        else:
            phases = integrator.step(
                phases, omegas, eff_knm, zeta, psi_target, eff_alpha
            )

        observation = step_observer.observe(
            phases,
            amplitudes if amplitude_mode else None,
            step=step_idx,
            regime_id=regime_manager.current_regime.value,
            imprint=imprint_state,
        )
        boundary_state = observation.boundary_state
        upde_state = observation.upde_state
        boundary_violation_total += len(boundary_state.violations)

        actions: list[Any] = []
        if policy_enabled and step_idx % control_interval == 0:
            actions = supervisor.decide(
                upde_state,
                boundary_state,
                petri_ctx={
                    **observation.metrics,
                    "stability_proxy": upde_state.stability_proxy,
                },
            )
            if policy_engine is not None:
                actions.extend(
                    policy_engine.evaluate(
                        regime_manager.current_regime,
                        upde_state,
                        spec.objectives.good_layers,
                        spec.objectives.bad_layers,
                    )
                )
                policy_engine.advance_clock(control_interval * spec.sample_period_s)
            actions = action_bounds.admit(
                [projector.project(a, prev_values.get(a.knob, 0.0)) for a in actions],
                step_idx,
            )
            if conformal_gate is not None and twin_confidence_source is not None:
                confidence_context = SimulationTwinConfidenceContext(
                    spec_name=spec.name,
                    step=step_idx,
                    sample_period_s=spec.sample_period_s,
                    model_phases=phases.copy(),
                    r_good=_objective_r(
                        phases,
                        spec.objectives.good_layers,
                        layer_osc_ranges,
                    ),
                    r_bad=_objective_r(
                        phases,
                        spec.objectives.bad_layers,
                        layer_osc_ranges,
                    ),
                    regime=regime_manager.current_regime.value,
                    boundary_violation_count=len(boundary_state.violations),
                    proposed_action_count=len(actions),
                    layer_order_parameters=tuple(
                        float(layer_state.R) for layer_state in upde_state.layers
                    ),
                )
                confidence_score = twin_confidence_source(confidence_context)
                if not isinstance(confidence_score, TwinConfidenceScore):
                    raise ValueError(
                        "twin_confidence_source must return TwinConfidenceScore"
                    )
                decision = conformal_gate.update(
                    confidence_nonconformity(confidence_score),
                    regime=confidence_context.regime,
                )
                conformal_decisions.append((step_idx, decision))
                if not decision.admitted:
                    actions = []
        action_total += len(actions)

        for act in actions:
            if act.knob == "zeta":
                zeta = max(0.0, min(zeta + act.value, 0.5))
                zeta_expires_at = (
                    step_idx + 1 + _ttl_steps(act.ttl_s, spec.sample_period_s)
                )
            elif act.knob == "K":
                if act.scope == "global":
                    coupling = CouplingState(
                        knm=coupling.knm * (1.0 + act.value),
                        alpha=coupling.alpha,
                        active_template=coupling.active_template,
                        knm_r=coupling.knm_r,
                    )
                elif act.scope.startswith("layer_"):
                    coupling = CouplingState(
                        knm=_scale_layer_coupling(
                            coupling.knm, act.scope, act.value, layer_osc_ranges
                        ),
                        alpha=coupling.alpha,
                        active_template=coupling.active_template,
                        knm_r=coupling.knm_r,
                    )
            elif act.knob == "Psi":
                psi_target = act.value
            prev_values[act.knob] = act.value

        if imprint_model is not None and imprint_state is not None:
            exposure = np.array(
                [
                    layer_state.R
                    for layer_state, layer in zip(
                        observation.raw_layers, spec.layers, strict=True
                    )
                    for _ in layer.oscillator_ids
                ]
            )
            imprint_state = imprint_model.update(
                imprint_state, exposure, spec.sample_period_s
            )

        if audit_logger is not None:
            log_kwargs: dict[str, Any] = {
                "phases": input_phases,
                "omegas": omegas,
                "knm": eff_knm,
                "alpha": eff_alpha,
                "zeta": logged_zeta,
                "psi_drive": logged_psi,
                "channel_runtime": observation.channel_runtime.to_audit_record(),
                "control_regime": regime_manager.current_regime.value,
            }
            if isinstance(integrator, _AmplitudeIntegrator):
                log_kwargs["amplitudes"] = input_amplitudes
                log_kwargs["mu"] = eff_mu
                log_kwargs["knm_r"] = coupling.knm_r
                log_kwargs["epsilon"] = integrator.epsilon
            audit_logger.log_step(step_idx, upde_state, actions, **log_kwargs)

        r_good_history.append(
            _objective_r(phases, spec.objectives.good_layers, layer_osc_ranges)
        )
        r_bad_history.append(
            _objective_r(phases, spec.objectives.bad_layers, layer_osc_ranges)
        )

    if audit_logger is not None:
        for kind, decided in (
            ("conformal_admission", conformal_decisions),
            ("value_alignment_refusal", action_bounds.refusals),
        ):
            _log_decisions(audit_logger, kind, decided)
        for step_idx, evt in run_events:
            audit_logger.log_event(evt.kind, {"step": step_idx, "detail": evt.detail})
        audit_event_stream_integrity = audit_logger.verify_event_stream_integrity()
        if (
            strict_audit_integrity
            and audit_event_stream_integrity is not None
            and not audit_event_stream_integrity.ok
        ):
            raise AuditError(
                "audit event-stream integrity verification failed for "
                f"{audit_event_stream_integrity.event_stream_path!r} after "
                f"{audit_event_stream_integrity.verified_events} verified event(s); "
                "the recorded run cannot be trusted. Pass "
                "strict_audit_integrity=False to attach the failed result instead "
                "of failing closed."
            )
    else:
        audit_event_stream_integrity = None

    r_good = r_good_history[-1] if r_good_history else 0.0
    r_bad = r_bad_history[-1] if r_bad_history else 0.0
    mean_amplitude = (
        float(np.mean(amplitudes)) if amplitude_mode and amplitudes.size > 0 else None
    )

    return SimulationResult(
        spec_name=spec.name,
        steps=steps,
        policy_enabled=policy_enabled,
        control_mode=control_mode,
        amplitude_mode=amplitude_mode,
        final_phases=phases,
        final_amplitudes=amplitudes if amplitude_mode else None,
        r_good=r_good,
        r_bad=r_bad,
        separation=r_good - r_bad,
        final_regime=regime_manager.current_regime.value,
        mean_amplitude=mean_amplitude,
        r_good_history=tuple(r_good_history),
        r_bad_history=tuple(r_bad_history),
        boundary_violation_total=boundary_violation_total,
        action_total=action_total,
        conformal_admission_total=len(conformal_decisions),
        action_bound_refusals=action_bounds.refused,
        lowest_alignment_score=action_bounds.lowest_score,
        conformal_admission_rejections=sum(
            1 for _, decision in conformal_decisions if not decision.admitted
        ),
        last_conformal_admission=(
            conformal_decisions[-1][1] if conformal_decisions else None
        ),
        audit_event_stream_integrity=audit_event_stream_integrity,
    )
