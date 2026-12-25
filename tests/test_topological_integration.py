# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — TopologicalIntegration observer tests

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from typing import get_type_hints

import numpy as np
import pytest

from scpn_phase_orchestrator.ssgf.topological_integration import (
    TopologicalIntegrationObserver,
    TopologicalIntegrationState,
)
from tests.typing_contracts import assert_precise_ndarray_hint


class TestTopologicalIntegrationState:
    def test_dataclass(self) -> None:
        s = TopologicalIntegrationState(
            p_h1=0.8, is_integrated=True, s_h1=0.5, method="ripser"
        )
        assert s.p_h1 == 0.8
        assert s.is_integrated is True
        assert s.method == "ripser"


class TestTopologicalIntegrationObserverInit:
    def test_default_params(self) -> None:
        obs = TopologicalIntegrationObserver()
        assert obs.tau_h1 == pytest.approx(0.72)

    def test_custom_params(self) -> None:
        obs = TopologicalIntegrationObserver(
            tau_h1=0.5, embed_dim=5, embed_delay=2, window_size=100
        )
        assert obs.tau_h1 == 0.5

    def test_public_array_contracts_are_parameterised(self) -> None:
        hint = get_type_hints(TopologicalIntegrationObserver.observe)["phases"]
        assert_precise_ndarray_hint(hint)
        assert "float64" in str(hint)


class TestTopologicalIntegrationInsufficient:
    def test_insufficient_data(self) -> None:
        obs = TopologicalIntegrationObserver(window_size=50)
        phases = np.zeros(8)
        result = obs.observe(phases)
        assert result.method == "insufficient_data"
        assert result.p_h1 == 0.0
        assert result.is_integrated is False


_HAS_RIPSER = importlib.util.find_spec("ripser") is not None


@pytest.mark.skipif(not _HAS_RIPSER, reason="ripser not installed")
class TestTopologicalIntegrationRipser:
    def test_synchronized_low_p_h1(self) -> None:
        obs = TopologicalIntegrationObserver(window_size=20, embed_dim=2, embed_delay=1)
        for _ in range(25):
            obs.observe(np.zeros(4))
        result = obs.observe(np.zeros(4))
        assert result.method == "ripser"
        assert result.p_h1 < 0.9

    def test_chaotic_higher_p_h1(self) -> None:
        obs = TopologicalIntegrationObserver(window_size=20, embed_dim=2, embed_delay=1)
        rng = np.random.default_rng(42)
        for _ in range(30):
            phases = rng.uniform(0, 2 * np.pi, 6)
            result = obs.observe(phases)
        assert result.method == "ripser"
        assert result.s_h1 >= 0.0

    def test_empty_h1_diagram(self) -> None:
        obs = TopologicalIntegrationObserver(window_size=5, embed_dim=2, embed_delay=1)
        for _ in range(10):
            obs.observe(np.array([0.0, 0.0]))
        result = obs.observe(np.array([0.0, 0.0]))
        assert result.p_h1 >= 0.0

    def test_a_loop_has_the_lifetime_of_its_shape(self) -> None:
        """Four corners of a unit square: born at the side, gone at the diagonal."""
        obs = TopologicalIntegrationObserver(window_size=4, embed_dim=1, beta=8.0)
        for corner in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]):
            state = obs.observe(np.array(corner))
        lifetime = np.sqrt(2.0) - 1.0
        assert state.s_h1 == pytest.approx(lifetime, abs=1e-6)
        assert state.p_h1 == pytest.approx(1.0 / (1.0 + np.exp(-8.0 * lifetime)))
        assert state.is_integrated is True

    def test_the_state_is_made_of_plain_python_values(self) -> None:
        obs = TopologicalIntegrationObserver(window_size=4, embed_dim=1)
        for corner in ([0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]):
            state = obs.observe(np.array(corner))
        assert json.loads(json.dumps(asdict(state))) == asdict(state)

    @pytest.mark.parametrize("delay", [1, 2, 3])
    def test_the_delay_embedding_pairs_a_phase_with_its_past(self, delay: int) -> None:
        """A phase that takes 0, 1, 1, 0 for ``delay`` steps each draws a square."""
        obs = TopologicalIntegrationObserver(
            window_size=5 * delay, embed_dim=2, embed_delay=delay
        )
        for value in np.repeat([0.0, 1.0, 1.0, 0.0, 0.0], delay):
            state = obs.observe(np.array([value]))
        assert state.s_h1 == pytest.approx(np.sqrt(2.0) - 1.0, abs=1e-6)

    def test_only_the_last_window_counts(self) -> None:
        rng = np.random.default_rng(3)
        window = rng.uniform(0.0, 2.0 * np.pi, (12, 2))
        fresh = TopologicalIntegrationObserver(window_size=12, embed_dim=2)
        used = TopologicalIntegrationObserver(window_size=12, embed_dim=2)
        for row in rng.uniform(-50.0, 50.0, (40, 2)):
            used.observe(row)
        for row in window:
            expected = fresh.observe(row)
            state = used.observe(row)
        assert expected.s_h1 > 0.0
        assert state == expected


class TestTopologicalIntegrationReset:
    def test_reset_clears(self) -> None:
        obs = TopologicalIntegrationObserver()
        for _ in range(10):
            obs.observe(np.zeros(4))
        obs.reset()
        result = obs.observe(np.zeros(4))
        assert result.method == "insufficient_data"


class TestTopologicalIntegrationPipelineWiring:
    """Pipeline: engine phases → TopologicalIntegration → topological complexity."""

    def test_engine_phases_to_observer(self) -> None:
        """UPDEEngine → phases → TopologicalIntegrationObserver.observe → p_h1∈[0,1]."""
        from scpn_phase_orchestrator.upde.engine import UPDEEngine

        n = 4
        eng = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(0)
        phases = rng.uniform(0, 2 * np.pi, n)
        omegas = np.array([1.0, 1.5, 2.0, 0.5])
        knm = 0.3 * np.ones((n, n))
        np.fill_diagonal(knm, 0.0)
        alpha = np.zeros((n, n))

        obs = TopologicalIntegrationObserver(window_size=10, embed_dim=2, embed_delay=1)
        for _ in range(15):
            phases = eng.step(phases, omegas, knm, 0.0, 0.0, alpha)
            state = obs.observe(phases)

        assert isinstance(state, TopologicalIntegrationState)
        assert 0.0 <= state.p_h1 <= 1.0


# Salvaged module-specific behavioural contracts from deleted sprint file.


class TestTopologicalIntegrationBehavioural:
    """Edge cases: short history, degenerate phases, empty persistence diagrams."""

    def test_short_history_does_not_crash(self) -> None:
        obs = TopologicalIntegrationObserver(window_size=3, embed_dim=3, embed_delay=2)
        for _ in range(9):
            state = obs.observe(np.array([0.0, 1.0]))
        assert hasattr(state, "p_h1")

    def test_degenerate_phases_bounded_p_h1(self) -> None:
        obs = TopologicalIntegrationObserver(window_size=10, embed_dim=2, embed_delay=1)
        for _ in range(15):
            state = obs.observe(np.zeros(4))
        assert 0.0 <= state.p_h1 <= 1.0
        assert state.method in ("ripser", "plv_approx")

    @pytest.mark.skipif(not _HAS_RIPSER, reason="ripser not installed")
    def test_phases_that_stand_still_have_no_loop(self) -> None:
        obs = TopologicalIntegrationObserver(window_size=10, embed_dim=2, embed_delay=1)
        for _ in range(15):
            state = obs.observe(np.array([0.1, 0.2, 0.3]))
        assert state == TopologicalIntegrationState(
            p_h1=0.0, is_integrated=False, s_h1=0.0, method="ripser"
        )

    @pytest.mark.skipif(not _HAS_RIPSER, reason="ripser not installed")
    def test_a_loop_that_never_closes_gives_zero(self) -> None:
        """ripser measures in single precision, where this diagonal is infinite."""
        side = 3.0e38
        diagonal = float(np.sqrt(2.0) * side)
        assert side < float(np.finfo(np.float32).max) < diagonal
        obs = TopologicalIntegrationObserver(window_size=4, embed_dim=1)
        with pytest.warns(RuntimeWarning, match="overflow encountered in cast"):
            for corner in ([0.0, 0.0], [side, 0.0], [side, side], [0.0, side]):
                state = obs.observe(np.array(corner))
        assert state == TopologicalIntegrationState(
            p_h1=0.0, is_integrated=False, s_h1=0.0, method="ripser"
        )
