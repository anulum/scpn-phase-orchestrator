# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for binding-channel initial phase extraction

"""Initial phases that a binding specification gives its oscillators."""

from __future__ import annotations

import sys
from collections.abc import Callable
from types import FrameType
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.binding.types import (
    ActuatorMapping,
    BindingSpec,
    BoundaryDef,
    CouplingSpec,
    DriverSpec,
    HierarchyLayer,
    ObjectivePartition,
    OscillatorFamily,
)
from scpn_phase_orchestrator.oscillators.init_phases import (
    _resolve_channel,
    extract_initial_phases,
)
from scpn_phase_orchestrator.oscillators.symbolic import SymbolicExtractor

TWO_PI = 2.0 * np.pi

# The refusal tests pass deliberately mistyped seeds and frequencies, so they
# call the extractor through an unchecked alias.
_extract_unchecked: Callable[..., NDArray[np.float64]] = extract_initial_phases


def _make_pis_spec() -> BindingSpec:
    """BindingSpec with all three channel types (P, I, S)."""
    layers = [
        HierarchyLayer(name="L1", index=0, oscillator_ids=["osc0", "osc1", "osc2"]),
    ]
    families = {
        "phys": OscillatorFamily(channel="P", extractor_type="hilbert", config={}),
        "info": OscillatorFamily(channel="I", extractor_type="event", config={}),
        "symb": OscillatorFamily(
            channel="S", extractor_type="ring", config={"n_states": 5}
        ),
    }
    coupling = CouplingSpec(base_strength=0.45, decay_alpha=0.3, templates={})
    drivers = DriverSpec(physical={"freq": 10.0}, informational={}, symbolic={})
    objectives = ObjectivePartition(good_layers=[0], bad_layers=[])
    boundaries = [
        BoundaryDef(
            name="R_floor", variable="R", lower=0.2, upper=None, severity="hard"
        ),
    ]
    actuators = [
        ActuatorMapping(name="K_global", knob="K", scope="global", limits=(0.0, 1.0)),
    ]
    return BindingSpec(
        name="test-pis",
        version="1.0.0",
        safety_tier="research",
        sample_period_s=0.01,
        control_period_s=0.1,
        layers=layers,
        oscillator_families=families,
        coupling=coupling,
        drivers=drivers,
        objectives=objectives,
        boundaries=boundaries,
        actuators=actuators,
    )


def test_output_shape_matches_omegas() -> None:
    spec = _make_pis_spec()
    omegas = np.array([1.0, 2.0, 3.0])
    phases = extract_initial_phases(spec, omegas, seed=42)
    assert phases.shape == (3,)


def test_phases_in_valid_range() -> None:
    spec = _make_pis_spec()
    omegas = np.array([1.0, 2.0, 3.0])
    phases = extract_initial_phases(spec, omegas, seed=42)
    assert np.all(phases >= 0.0)
    assert np.all(phases < TWO_PI)


def test_deterministic_with_same_seed() -> None:
    spec = _make_pis_spec()
    omegas = np.array([1.0, 2.0, 3.0])
    a = extract_initial_phases(spec, omegas, seed=99)
    b = extract_initial_phases(spec, omegas, seed=99)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_differ() -> None:
    spec = _make_pis_spec()
    omegas = np.array([1.0, 2.0, 3.0])
    a = extract_initial_phases(spec, omegas, seed=1)
    b = extract_initial_phases(spec, omegas, seed=2)
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("seed", [True, -1, 1.5, "42"])
def test_extract_initial_phases_rejects_invalid_seed(seed: object) -> None:
    spec = _make_pis_spec()
    omegas = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        _extract_unchecked(spec, omegas, seed=seed)


def test_extract_initial_phases_accepts_numpy_integer_seed() -> None:
    spec = _make_pis_spec()
    omegas = np.array([1.0, 2.0, 3.0])
    # The extractor genuinely accepts NumPy integers as the seed.
    seed = cast("int", np.int64(42))
    phases = extract_initial_phases(spec, omegas, seed=seed)
    assert phases.shape == (3,)


@pytest.mark.parametrize(
    "omegas",
    [
        np.array([1.0, float("nan"), 3.0]),
        np.array([1.0, float("inf"), 3.0]),
        np.array([True, False, True]),
        np.array([1.0 + 0.0j, 2.0 + 0.0j, 3.0 + 0.0j]),
        np.array(["1.0", "2.0", "3.0"], dtype=object),
    ],
)
def test_extract_initial_phases_rejects_invalid_omegas(omegas: object) -> None:
    spec = _make_pis_spec()
    with pytest.raises(ValueError, match="omegas must be finite"):
        _extract_unchecked(spec, omegas)


@pytest.mark.parametrize(
    "omegas",
    [
        np.array([1.0, 2.0]),
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([[1.0, 2.0, 3.0]]),
    ],
)
def test_extract_initial_phases_rejects_omega_shape_mismatch(omegas: object) -> None:
    spec = _make_pis_spec()
    with pytest.raises(ValueError, match="omegas length"):
        _extract_unchecked(spec, omegas)


def test_named_channels_route_by_extractor_semantics() -> None:
    layers = [
        HierarchyLayer(
            name="L1",
            index=0,
            oscillator_ids=["osc0", "osc1", "osc2", "osc3"],
        ),
    ]
    families = {
        "fast": OscillatorFamily(channel="Q", extractor_type="hilbert", config={}),
        "events": OscillatorFamily(channel="C", extractor_type="event", config={}),
        "modes": OscillatorFamily(
            channel="M", extractor_type="ring", config={"n_states": 7}
        ),
        "edge": OscillatorFamily(
            channel="edge-node",
            extractor_type="graph",
            config={},
        ),
    }
    spec = BindingSpec(
        name="test-n-channel",
        version="1.0.0",
        safety_tier="research",
        sample_period_s=0.01,
        control_period_s=0.1,
        layers=layers,
        oscillator_families=families,
        coupling=CouplingSpec(base_strength=0.45, decay_alpha=0.3, templates={}),
        drivers=DriverSpec(
            physical={},
            informational={},
            symbolic={},
            extra={"Q": {"zeta": 0.1}, "C": {"zeta": 0.2}},
        ),
        objectives=ObjectivePartition(good_layers=[0], bad_layers=[]),
        boundaries=[],
        actuators=[],
    )
    phases = extract_initial_phases(spec, np.array([1.0, 2.0, 3.0, 4.0]), seed=42)

    assert phases.shape == (4,)
    assert np.all(phases >= 0.0)
    assert np.all(phases < TWO_PI)


def _symbolic_spec(count: int, **configs: dict[str, object]) -> BindingSpec:
    """Return a specification with a layer of ``count`` oscillators for each family."""
    return BindingSpec(
        name="test-symbolic",
        version="1.0.0",
        safety_tier="research",
        sample_period_s=0.01,
        control_period_s=0.1,
        layers=[
            HierarchyLayer(
                name=name,
                index=index,
                oscillator_ids=[f"{name}{number}" for number in range(count)],
                family=name,
            )
            for index, name in enumerate(configs)
        ],
        oscillator_families={
            name: OscillatorFamily(channel="S", extractor_type="ring", config=config)
            for name, config in configs.items()
        },
        coupling=CouplingSpec(base_strength=0.45, decay_alpha=0.3, templates={}),
        drivers=DriverSpec(physical={}, informational={}, symbolic={}),
        objectives=ObjectivePartition(good_layers=[0], bad_layers=[]),
        boundaries=[],
        actuators=[],
    )


@pytest.mark.parametrize(("config", "states"), [({"n_states": 8}, 8), ({}, 4)])
def test_symbolic_phases_use_every_state(
    config: dict[str, object], states: int
) -> None:
    """Two hundred oscillators reach each multiple of a turn over the state count."""
    phases = extract_initial_phases(_symbolic_spec(200, ring=config), np.ones(200))

    np.testing.assert_allclose(
        np.unique(phases), TWO_PI * np.arange(states) / states, rtol=0.0, atol=1e-15
    )


def test_every_symbolic_family_has_its_own_states() -> None:
    """The count of the first family is not that of the second one."""
    spec = _symbolic_spec(200, light={"n_states": 5}, mode={"n_states": 3}, other={})
    phases = extract_initial_phases(spec, np.ones(600)).reshape(3, 200)

    for row, states in zip(phases, (5, 3, 4), strict=True):
        np.testing.assert_allclose(
            np.unique(row), TWO_PI * np.arange(states) / states, rtol=0.0, atol=1e-15
        )


@pytest.mark.parametrize("n_states", [True, 4.0, "4", 1])
@pytest.mark.parametrize("name", ["first", "second"])
def test_an_invalid_state_count_is_refused(name: str, n_states: object) -> None:
    """Each symbolic family is checked, not only the first one."""
    configs: dict[str, dict[str, object]] = {"first": {}, "second": {}}
    configs[name] = {"n_states": n_states}

    with pytest.raises(ValueError, match="^n_states must be "):
        extract_initial_phases(_symbolic_spec(1, **configs), np.ones(2))


def test_unknown_channel_and_extractor_falls_back_to_random_phase() -> None:
    layers = [
        HierarchyLayer(
            name="L1",
            index=0,
            oscillator_ids=["osc0"],
            family="unknown",
        ),
    ]
    families = {
        "unknown": OscillatorFamily(
            channel="X",
            extractor_type="bespoke",
            config={},
        ),
    }
    spec = BindingSpec(
        name="test-random-fallback",
        version="1.0.0",
        safety_tier="research",
        sample_period_s=0.01,
        control_period_s=0.1,
        layers=layers,
        oscillator_families=families,
        coupling=CouplingSpec(base_strength=0.45, decay_alpha=0.3, templates={}),
        drivers=DriverSpec(physical={}, informational={}, symbolic={}),
        objectives=ObjectivePartition(good_layers=[0], bad_layers=[]),
        boundaries=[],
        actuators=[],
    )

    phases = extract_initial_phases(spec, np.array([1.0]), seed=7)

    assert phases.shape == (1,)
    assert 0.0 <= phases[0] < TWO_PI


def test_resolve_channel_uses_explicit_family_binding() -> None:
    families = {
        "events": OscillatorFamily(channel="I", extractor_type="event", config={}),
    }

    assert _resolve_channel("events", families, osc_idx=0) == "I"


def test_the_states_of_a_family_are_extracted_in_one_call() -> None:
    """The phases are those of the drawn states; the extractor runs once a count."""
    spec = _symbolic_spec(4, ring={"n_states": 7}, graph={"n_states": 5})
    calls: list[str] = []

    def record(frame: FrameType, event: str, _argument: object) -> None:
        if event == "call" and frame.f_code is SymbolicExtractor.extract.__code__:
            calls.append(event)

    previous = sys.getprofile()
    sys.setprofile(record)
    try:
        phases = extract_initial_phases(spec, np.ones(8), seed=42)
    finally:
        sys.setprofile(previous)

    drawn = np.random.default_rng(42)
    expected = [TWO_PI * drawn.integers(0, 7) / 7 for _ in range(4)]
    expected += [TWO_PI * drawn.integers(0, 5) / 5 for _ in range(4)]
    np.testing.assert_allclose(phases, expected, rtol=0.0, atol=1e-15)
    assert len(calls) == 2


class TestInitPhasesPipelineWiring:
    """Pipeline: extract_initial_phases → engine simulation."""

    def test_extracted_phases_drive_engine(self) -> None:
        """extract_initial_phases → UPDEEngine: proves extraction
        output is valid engine input."""
        from scpn_phase_orchestrator.coupling import CouplingBuilder
        from scpn_phase_orchestrator.upde.engine import UPDEEngine
        from scpn_phase_orchestrator.upde.order_params import (
            compute_order_parameter,
        )

        spec = _make_pis_spec()
        n = 3
        omegas = np.array([1.0, 2.0, 3.0])
        phases = extract_initial_phases(spec, omegas, seed=42)
        assert phases.shape == (n,)

        cs = CouplingBuilder().build(n, 0.5, 0.3)
        eng = UPDEEngine(n, dt=0.01)
        for _ in range(100):
            phases = eng.step(
                phases,
                omegas,
                cs.knm,
                0.0,
                0.0,
                cs.alpha,
            )
        r, _ = compute_order_parameter(phases)
        assert 0.0 <= r <= 1.0
