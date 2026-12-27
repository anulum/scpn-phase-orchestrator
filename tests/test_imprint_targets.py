# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests for the channels an imprint modulates

"""An imprint acts on exactly the channels that its binding names.

Each rule is checked where a user meets it: in the model, in the file that is
loaded, in a run of ``simulate`` and in the live state of the server.
"""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.binding import load_binding_spec, validate_binding_spec
from scpn_phase_orchestrator.binding.types import BindingSpec, ImprintSpec
from scpn_phase_orchestrator.imprint.state import ImprintState
from scpn_phase_orchestrator.imprint.update import IMPRINT_TARGETS, ImprintModel
from scpn_phase_orchestrator.runtime.server import SimulationState
from scpn_phase_orchestrator.runtime.simulation import (
    SimulationResult,
    SimulationScenarioContext,
    simulate,
)

FloatArray: TypeAlias = NDArray[np.float64]

ROOT = Path(__file__).resolve().parents[1]
STEPS = 40
SEED = 42

#: Every selection of the three channels, from none to all.
SELECTIONS = [
    list(chosen)
    for size in range(len(IMPRINT_TARGETS) + 1)
    for chosen in combinations(IMPRINT_TARGETS, size)
]


def _pack(name: str) -> BindingSpec:
    """Return the binding of a shipped domain pack."""
    return load_binding_spec(ROOT / "domainpacks" / name / "binding_spec.yaml")


def _with_channels(spec: BindingSpec, channels: list[str]) -> BindingSpec:
    """Return ``spec`` with a strong imprint on ``channels`` only."""
    return replace(
        spec, imprint_model=ImprintSpec(0.0, 5.0, channels), protocol_net=None
    )


def _amplitudes(values: FloatArray | None) -> FloatArray:
    """Return amplitudes that a run in amplitude mode always has."""
    assert values is not None
    return values


@pytest.mark.parametrize("channels", SELECTIONS, ids=lambda c: "+".join(c) or "none")
def test_the_model_changes_exactly_the_named_channels(channels: list[str]) -> None:
    model = ImprintModel(0.0, 5.0, channels)
    state = ImprintState(m_k=np.array([0.5, 2.0]), last_update=0.0)
    knm = np.array([[0.0, 1.0], [3.0, 0.0]])
    alpha = np.array([[0.0, 0.1], [0.2, 0.0]])
    mu = np.array([1.0, -1.0])

    scaled = [[0.0, 1.5], [9.0, 0.0]] if "K" in channels else knm
    shifted = [[0.0, -1.4], [1.7, 0.0]] if "alpha" in channels else alpha
    lifted = [1.5, -3.0] if "mu" in channels else mu
    np.testing.assert_allclose(model.modulate_coupling(knm, state), scaled)
    np.testing.assert_allclose(model.modulate_lag(alpha, state), shifted)
    np.testing.assert_allclose(model.modulate_mu(mu, state), lifted)


def test_an_unnamed_channel_is_a_copy_and_still_validated() -> None:
    model = ImprintModel(0.0, 5.0, [])
    state = ImprintState(m_k=np.zeros(2), last_update=0.0)
    knm = np.ones((2, 2))
    model.modulate_coupling(knm, state)[0, 0] = 7.0
    assert knm[0, 0] == 1.0
    with pytest.raises(ValueError, match="mu must contain only finite values"):
        model.modulate_mu(np.array([1.0, np.nan]), state)


@pytest.mark.parametrize("channels", [["K", "Psi"], "KM", ["k"], [["K"]]])
def test_the_model_refuses_an_unknown_channel(channels: Any) -> None:
    with pytest.raises(ValueError, match="modulates may only name K, alpha, mu"):
        ImprintModel(0.0, 5.0, channels)


def test_one_name_is_one_channel() -> None:
    state = ImprintState(m_k=np.array([1.0]), last_update=0.0)
    mu = np.array([1.0])
    assert ImprintModel(0.0, 5.0, "mu").modulate_mu(mu, state)[0] == 2.0
    assert ImprintModel(0.0, 5.0, "alpha").modulate_mu(mu, state)[0] == 1.0


@pytest.mark.parametrize(
    ("written", "loaded"),
    [
        ({}, ["K", "alpha", "mu"]),
        ({"modulates": None}, ["K", "alpha", "mu"]),
        ({"modulates": []}, []),
        ({"modulates": ["mu"]}, ["mu"]),
    ],
)
def test_a_binding_without_the_key_modulates_every_channel(
    tmp_path: Path, written: dict[str, Any], loaded: list[str]
) -> None:
    source = ROOT / "domainpacks" / "minimal_domain" / "binding_spec.yaml"
    path = tmp_path / "binding_spec.yaml"
    imprint = json.dumps({"decay_rate": 0.1, "saturation": 1.0, **written})
    path.write_text(
        f"{source.read_text(encoding='utf-8')}\nimprint_model: {imprint}\n",
        encoding="utf-8",
    )
    spec = load_binding_spec(path)
    assert spec.imprint_model is not None
    assert spec.imprint_model.modulates == loaded


def test_validation_names_an_unknown_channel() -> None:
    errors = validate_binding_spec(_with_channels(_pack("power_grid"), ["K", "zeta"]))
    assert (
        "imprint_model.modulates: unknown channel 'zeta'; valid channels: K, alpha, mu"
        in errors
    )


def _run(spec: BindingSpec) -> SimulationResult:
    """Return an open-loop run of ``spec``."""
    return simulate(spec, steps=STEPS, seed=SEED, policy_enabled=False)


def test_a_run_without_channels_equals_a_run_without_an_imprint() -> None:
    spec = _with_channels(_pack("power_grid"), [])
    silent, without = _run(spec), _run(replace(spec, imprint_model=None))
    np.testing.assert_array_equal(silent.final_phases, without.final_phases)
    np.testing.assert_array_equal(
        _amplitudes(silent.final_amplitudes), _amplitudes(without.final_amplitudes)
    )


@pytest.mark.parametrize("channel", IMPRINT_TARGETS)
def test_each_channel_changes_a_run_by_itself(channel: str) -> None:
    spec = _pack("power_grid")
    silent = _run(_with_channels(spec, []))
    acting = _run(_with_channels(spec, [channel]))
    assert not np.array_equal(
        _amplitudes(acting.final_amplitudes), _amplitudes(silent.final_amplitudes)
    )


@pytest.mark.parametrize("channels", SELECTIONS, ids=lambda c: "+".join(c) or "none")
def test_the_server_follows_the_run_in_phase_and_amplitude(
    channels: list[str],
) -> None:
    """The live state and ``simulate`` integrate the same modulated system."""
    spec = _with_channels(_pack("power_grid"), channels)
    served = SimulationState(spec)
    start = served.phases.copy()

    def same_start(context: SimulationScenarioContext) -> None:
        if context.step == 0:
            context.phases = start.copy()

    core = simulate(spec, steps=STEPS, policy_enabled=False, scenario_hook=same_start)
    for _ in range(STEPS):
        served.step()
    turned = np.angle(np.exp(1j * (core.final_phases - served.phases)))
    np.testing.assert_allclose(turned, 0.0, atol=1e-9)
    np.testing.assert_allclose(
        _amplitudes(served.sl_state)[served.n_osc :],
        _amplitudes(core.final_amplitudes),
        rtol=1e-9,
    )
