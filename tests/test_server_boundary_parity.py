# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — boundaries of a binding in the live server

"""A boundary of a binding acts in the live server as it does in ``simulate``.

The server measured only the coherences, so a boundary on ``mean_amplitude``,
``pac_max`` or ``subcritical_fraction`` never fired there, and ``R`` meant the
order parameter over all oscillators instead of the mean of the layers.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from scpn_phase_orchestrator.binding import load_binding_spec
from scpn_phase_orchestrator.binding.boundary_sources import run_variables
from scpn_phase_orchestrator.runtime.audit_logger import AuditLogger
from scpn_phase_orchestrator.runtime.grpc_gen import StepRequest
from scpn_phase_orchestrator.runtime.server import SimulationState, create_app
from scpn_phase_orchestrator.runtime.simulation import (
    SimulationScenarioContext,
    simulate,
)
from tests.phase_stream_server import phase_stream_server

_PACKS = Path(__file__).resolve().parents[1] / "domainpacks"
_IMPOSSIBLE = {"lower": 1e6}
#: Steps in which the phases of a coarse binding go round their circle.
_TURN = 80

_Edit = Callable[[dict[str, Any]], None]


def _binding(
    folder: Path,
    boundaries: dict[str, dict[str, float]],
    *,
    pack: str = "minimal_domain",
    edit: _Edit | None = None,
) -> Path:
    """Write a shipped binding with hard boundaries on the given variables."""
    data = yaml.safe_load((_PACKS / pack / "binding_spec.yaml").read_text("utf-8"))
    data["sample_period_s"] = data["control_period_s"] = 0.1
    data["boundaries"] = [
        {"name": f"limit_{name}", "variable": name, "severity": "hard", **limits}
        for name, limits in boundaries.items()
    ]
    if edit is not None:
        edit(data)
    path = folder / "binding_spec.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _run_of_simulate(path: Path, steps: int, log: Path) -> list[dict[str, Any]]:
    """Return the audit records of an open run from the server's first phases."""
    spec = load_binding_spec(path)
    start = SimulationState(spec).phases.copy()

    def same_start(context: SimulationScenarioContext) -> None:
        if context.step == 0:
            context.phases = start.copy()

    logger = AuditLogger(str(log))
    simulate(
        spec,
        steps=steps,
        policy_enabled=False,
        scenario_hook=same_start,
        audit_logger=logger,
    )
    logger.close()
    return [json.loads(line) for line in log.read_text("utf-8").splitlines()]


def _breaches(records: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """Return the steps, counted from 1 as the server does, and texts of breaches."""
    return [
        (record["step"] + 1, record["detail"])
        for record in records
        if record.get("event") == "boundary_breach"
    ]


def _live_breaches(state: SimulationState) -> list[tuple[int, str]]:
    return [
        (event.step, event.detail)
        for event in state.event_bus.history
        if event.kind == "boundary_breach"
    ]


def _regimes(client: TestClient, steps: int) -> list[str]:
    return [client.post("/api/step").json()["regime"] for _ in range(steps)]


@pytest.mark.parametrize(
    ("variable", "limits", "first"),
    [
        ("mean_amplitude", {"upper": 0.5}, 1),
        ("subcritical_fraction", {"lower": 0.5}, 1),
        ("pac_max", _IMPOSSIBLE, None),
        ("R", _IMPOSSIBLE, 1),
        ("R_1", _IMPOSSIBLE, 1),
    ],
)
def test_a_hard_boundary_makes_the_regime_of_the_http_server_critical(
    tmp_path: Path, variable: str, limits: dict[str, float], first: int | None
) -> None:
    """``pac_max`` is known, and its boundary acts, after one turn of a phase."""
    path = _binding(tmp_path, {variable: limits})
    steps = _TURN
    expected = _breaches(_run_of_simulate(path, steps, tmp_path / "audit.jsonl"))
    if first is None:
        first = expected[0][0]
        assert first > 20
    assert [step for step, _ in expected] == list(range(first, steps + 1))

    with TestClient(create_app(path)) as client:
        regimes = _regimes(client, steps)

    assert "critical" not in regimes[: first - 1]
    assert regimes[first - 1 :] == ["critical"] * (steps - first + 1)


def test_a_hard_boundary_acts_through_the_grpc_service(tmp_path: Path) -> None:
    path = _binding(tmp_path, {"mean_amplitude": {"upper": 0.5}})
    simulation = SimulationState(load_binding_spec(path))
    simulation.snapshot()  # selects the numerical backend before the first call

    with phase_stream_server(simulation) as stub:
        answer = stub.Step(StepRequest(n_steps=1), timeout=300)

    assert answer.regime == "critical"


def _without_amplitude(data: dict[str, Any]) -> None:
    del data["amplitude"]


def _without_upper_oscillators(data: dict[str, Any]) -> None:
    data["layers"][1]["oscillator_ids"] = []


def _delayed_and_uncertain(data: dict[str, Any]) -> None:
    """Hold the first layer back by one step and trust the second one by half."""
    for layer, (channel, role) in zip(
        data["layers"],
        {"Forecast": "delayed_forecast", "Estimate": "uncertain_estimate"}.items(),
        strict=True,
    ):
        layer["family"] = channel.lower()
        data["oscillator_families"][channel.lower()] = {
            "channel": channel,
            "extractor_type": "physical",
            "config": {},
        }
        data.setdefault("channels", {})[channel] = {"role": role}
        data["drivers"][channel] = {"confidence_weight": 0.5}


@pytest.mark.parametrize(
    ("pack", "edit"),
    [
        ("minimal_domain", None),
        ("minimal_domain", _without_amplitude),
        ("minimal_domain", _without_upper_oscillators),
        ("minimal_domain", _delayed_and_uncertain),
        ("metaphysics_demo", None),
    ],
    ids=["amplitude", "phase-only", "empty-layer", "channel-policies", "imprint"],
)
def test_the_server_measures_the_values_of_the_simulation_core(
    tmp_path: Path, pack: str, edit: _Edit | None
) -> None:
    """The text of a breach holds the measured values, so every one is compared."""
    variables = run_variables(
        load_binding_spec(_binding(tmp_path, {}, pack=pack, edit=edit))
    )
    path = _binding(
        tmp_path, dict.fromkeys(variables, _IMPOSSIBLE), pack=pack, edit=edit
    )
    steps = _TURN
    expected = _breaches(_run_of_simulate(path, steps, tmp_path / "audit.jsonl"))
    state = SimulationState(load_binding_spec(path))

    for _ in range(steps):
        state.step()

    assert len(expected) == steps
    assert ("mean_amplitude" in variables) is state.amplitude_mode
    # Each variable that the binding may name is measured, the coupling after a turn.
    first, last = (
        {part.split(": ")[1].split("=")[0] for part in expected[k][1].split("; ")}
        for k in (0, -1)
    )
    assert first == set(variables) - {"pac_max"}
    assert last == set(variables)
    assert _live_breaches(state) == expected


def test_the_metrics_endpoint_reports_the_phase_amplitude_coupling(
    tmp_path: Path,
) -> None:
    """The gauge read 0 however strong the coupling was."""
    path = _binding(tmp_path, {})
    records = _run_of_simulate(path, _TURN, tmp_path / "audit.jsonl")
    measured = [r["metrics"]["pac_max"] for r in records if "metrics" in r]
    assert measured[0] is None
    assert 0.0 <= measured[-1] < 0.1

    def gauge(client: TestClient) -> list[float]:
        lines = client.get("/api/metrics").text.splitlines()
        shown = [line for line in lines if line.startswith("spo_pac_max{")]
        return [float(line.rpartition(" ")[2]) for line in shown]

    with TestClient(create_app(path)) as client:
        assert gauge(client) == []
        _regimes(client, _TURN)
        assert gauge(client) == [pytest.approx(measured[-1], abs=1e-6)]
        client.post("/api/reset")
        assert gauge(client) == []


def test_a_reset_run_repeats_the_first_one(tmp_path: Path) -> None:
    """The turn of the coupling and the held layers belong to one run."""
    path = _binding(tmp_path, {"pac_max": _IMPOSSIBLE}, edit=_delayed_and_uncertain)
    with TestClient(create_app(path)) as client:
        first = _regimes(client, _TURN)
        client.post("/api/reset")
        second = _regimes(client, _TURN)

    assert first[0] != "critical"
    assert first[-1] == "critical"
    assert second == first


def test_reset_empties_the_event_history(tmp_path: Path) -> None:
    """Events of the former run stood among those of the new one."""
    path = _binding(tmp_path, dict.fromkeys(("R", "R_0"), _IMPOSSIBLE))
    state = SimulationState(load_binding_spec(path))
    seen: list[int] = []
    state.event_bus.subscribe(lambda event: seen.append(event.step))
    for _ in range(3):
        state.step()
    before = state.event_bus.history

    state.reset()

    assert before
    assert state.event_bus.history == []
    state.step()
    assert state.event_bus.history == before[:2]
    assert len(seen) == len(before) + 2
