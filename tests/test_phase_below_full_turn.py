# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — phases outside the engines stay below a full turn

"""A phase just below zero is zero, not a full turn, outside the engines too.

The remainder of -1e-17 by 2*pi is 2*pi itself in binary64, which the phase
contract excludes. `test_phase_upper_end.py` holds the same for the engines.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.actuation.mapper import ControlAction
from scpn_phase_orchestrator.adapters.gaian_mesh_bridge import PeerState
from scpn_phase_orchestrator.adapters.quantum_control_bridge import (
    QuantumControlBridge,
)
from scpn_phase_orchestrator.adapters.synapse_channel_bridge import AgentState
from scpn_phase_orchestrator.autotune.phase_extract import extract_phases
from scpn_phase_orchestrator.oscillators import PhysicalExtractor, WaveletExtractor
from scpn_phase_orchestrator.runtime.distributed.sync import (
    DistributedSyncConfig,
    PhaseGossipNode,
)
from scpn_phase_orchestrator.supervisor.causal import CausalInterventionEngine
from scpn_phase_orchestrator.supervisor.multiverse import (
    simulate_multiverse_counterfactual_branches,
)
from scpn_phase_orchestrator.supervisor.strange_loop import StrangeLoopSupervisor

FloatArray = NDArray[np.float64]

TWO_PI = 2.0 * np.pi
BELOW = -1e-17
NONE = np.zeros((2, 2))


def _action(knob: str, value: float) -> ControlAction:
    """Return one global action."""
    return ControlAction(knob, "global", value, ttl_s=1.0, justification="test")


def _multiverse(method: str, backend: str) -> float:
    """Return the final mean phase of two oscillators that drift just below zero."""
    manifest = simulate_multiverse_counterfactual_branches(
        np.zeros(2),
        np.full(2, -1e-15),
        NONE,
        NONE,
        branch_action_sets=((_action("Psi", BELOW),),),
        horizon=1,
        dt=0.01,
        method=method,
        backend=backend,
    )
    return manifest.branch_records[0].final_psi


def _synchronised() -> float:
    """Return the phase of a node that has heard no peer."""
    node = PhaseGossipNode(DistributedSyncConfig(node_id="here", n_oscillators=1))
    return float(node.synchronise(np.array([BELOW]), now_s=100.0)[0])


def _control_phase() -> float:
    """Return the control phase of a coupling action with a tiny target phase."""
    actions = [_action("K", 1.0), _action("Psi", BELOW)]
    return StrangeLoopSupervisor().observe(actions).control_phase


PHASES: dict[str, Callable[[], float]] = {
    "quantum_control": lambda: (
        QuantumControlBridge(2)
        .import_artifact({"phases": [BELOW, BELOW], "layer_assignments": [[0, 1]]})
        .layers[0]
        .psi
    ),
    "gaian_mesh": lambda: PeerState("peer", 0.5, BELOW, 1.0).psi,
    "synapse_channel": lambda: AgentState(phase_s=BELOW).phase_s,
    "distributed_sync": _synchronised,
    "causal": lambda: (
        CausalInterventionEngine(2, 0.01)
        .apply_actions(NONE, NONE, 0.0, 0.0, (_action("Psi", BELOW),))
        .psi
    ),
    "strange_loop": _control_phase,
    "multiverse_euler": lambda: _multiverse("euler", "numpy"),
    "multiverse_rk4": lambda: _multiverse("rk4", "numpy"),
}


@pytest.mark.parametrize("name", sorted(PHASES))
def test_phase_just_below_zero_is_zero(name: str) -> None:
    assert np.remainder(BELOW, TWO_PI) == TWO_PI
    assert PHASES[name]() == 0.0


@pytest.mark.parametrize("method", ["euler", "rk4"])
def test_phase_just_below_zero_is_zero_on_jax(method: str) -> None:
    pytest.importorskip("jax")
    assert _multiverse(method, "jax") == 0.0


def _whole_periods(samples: int, periods: int) -> FloatArray:
    """Return a cosine whose last sample is a peak."""
    return np.cos(TWO_PI * periods * (np.arange(samples) + 1) / samples)


@pytest.mark.parametrize("periods", [1, 2, 5])
def test_extracted_phases_of_whole_periods_stay_below_a_full_turn(periods: int) -> None:
    """The transform of whole periods is exact, so its rounding decides the sign."""
    for samples in range(16, 80):
        signal = _whole_periods(samples, periods)
        phases = extract_phases(signal, 100.0).phases
        assert np.all((phases >= 0.0) & (phases < TWO_PI))
        for extractor in (PhysicalExtractor(), WaveletExtractor()):
            theta = extractor.extract(signal, 100.0)[0].theta
            assert 0.0 <= theta < TWO_PI
