# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Events of a run in the audit log

"""A run records every event at its own step and gives guards their metrics."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from scpn_phase_orchestrator.binding import load_binding_spec
from scpn_phase_orchestrator.binding.types import (
    BindingSpec,
    BoundaryDef,
    ProtocolNetSpec,
    ProtocolTransitionSpec,
)
from scpn_phase_orchestrator.runtime.audit_logger import AuditLogger
from scpn_phase_orchestrator.runtime.replay import ReplayEngine
from scpn_phase_orchestrator.runtime.simulation import simulate

PACK = Path(__file__).resolve().parents[1] / "domainpacks/minimal_domain"
STEPS = 230
INTERVAL = 10


def _protocol(guard: str) -> ProtocolNetSpec:
    """Return a net that leaves NOMINAL for DEGRADED when the guard holds."""
    move = ProtocolTransitionSpec(
        name="leave",
        inputs=[{"place": "calm"}],
        outputs=[{"place": "busy"}],
        guard=guard,
    )
    return ProtocolNetSpec(
        places=["calm", "busy"],
        initial={"calm": 1},
        place_regime={"calm": "NOMINAL", "busy": "DEGRADED"},
        transitions=[move],
    )


@pytest.fixture
def spec() -> BindingSpec:
    """Return the smallest domain pack without limits of its own."""
    return replace(load_binding_spec(PACK / "binding_spec.yaml"), boundaries=[])


@pytest.mark.parametrize("metric", ["R", "R_0", "stability_proxy"])
def test_a_guard_reads_each_metric_the_policy_guide_names(
    spec: BindingSpec, metric: str
) -> None:
    """A guard on a metric that is absent would never fire and never complain."""
    run = simulate(replace(spec, protocol_net=_protocol(f"{metric} > 0.0")), steps=20)
    assert run.final_regime == "degraded"


def test_the_audit_holds_every_event_at_the_step_of_the_run(
    spec: BindingSpec, tmp_path: Path
) -> None:
    """Early events outlive the bus, and all sources share one step counter."""
    broken = replace(
        spec,
        control_period_s=INTERVAL * spec.sample_period_s,
        boundaries=[BoundaryDef("never met", "R", 2.0, None, "soft")],
        protocol_net=_protocol("R > 0.0"),
    )
    path = tmp_path / "run.jsonl"
    logger = AuditLogger(path)
    simulate(broken, steps=STEPS, audit_logger=logger)
    logger.close()
    engine = ReplayEngine(path)
    entries = engine.load()
    assert engine.verify_integrity(entries)[0]
    steps: dict[str, list[int]] = {}
    for entry in entries:
        if "event" in entry:
            steps.setdefault(entry["event"], []).append(entry["step"])
    assert steps == {
        "boundary_breach": list(range(STEPS)),
        "petri_transition": [0],
        "regime_transition": [0],
    }
