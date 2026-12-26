# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — ITPC tests

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from scpn_phase_orchestrator.monitor import itpc as itpc_mod
from scpn_phase_orchestrator.monitor.itpc import compute_itpc, itpc_persistence


def test_numeric_string_alias_helper_ignores_real_numbers() -> None:
    assert itpc_mod._is_numeric_string_alias(0.5) is False


def test_private_reference_helper_handles_1d_and_zero_trials() -> None:
    np.testing.assert_array_equal(
        itpc_mod._compute_itpc_reference(np.array([0.1, 0.2], dtype=np.float64)),
        np.array([1.0], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        itpc_mod._compute_itpc_reference(np.zeros((0, 3), dtype=np.float64)),
        np.zeros(3, dtype=np.float64),
    )


def test_private_output_validator_rejects_expected_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="exact reference shape"):
        itpc_mod._validate_itpc_values(
            np.array([0.5, 0.5], dtype=np.float64),
            n_timepoints=2,
            expected=np.array([0.5], dtype=np.float64),
        )


def test_perfect_alignment_gives_itpc_one() -> None:
    phases = np.zeros((20, 50))
    itpc = compute_itpc(phases)
    np.testing.assert_allclose(itpc, 1.0, atol=1e-12)


def test_uniform_random_phases_give_low_itpc() -> None:
    rng = np.random.default_rng(42)
    phases = rng.uniform(0, 2 * np.pi, size=(100, 200))
    itpc = compute_itpc(phases)
    assert np.all(itpc < 0.3)


def test_single_trial_gives_ones() -> None:
    phases = np.array([[0.1, 0.5, 1.0]])
    itpc = compute_itpc(phases)
    np.testing.assert_allclose(itpc, 1.0, atol=1e-12)


def test_two_opposite_phases_give_zero() -> None:
    phases = np.array([[0.0, 0.0], [np.pi, np.pi]])
    itpc = compute_itpc(phases)
    np.testing.assert_allclose(itpc, 0.0, atol=1e-12)


def test_itpc_shape_matches_timepoints() -> None:
    phases = np.zeros((5, 30))
    itpc = compute_itpc(phases)
    assert itpc.shape == (30,)


def test_1d_input_returns_scalar_one() -> None:
    itpc = compute_itpc(np.array([0.5, 1.0, 1.5]))
    assert itpc.shape == (1,)
    np.testing.assert_allclose(itpc[0], 1.0, atol=1e-12)


@pytest.mark.parametrize(
    ("phases", "match"),
    [
        (np.array([[0.0, np.nan]], dtype=np.float64), "phases_trials"),
        (np.array([[0.0, np.inf]], dtype=np.float64), "phases_trials"),
        (np.zeros((2, 3, 4), dtype=np.float64), "phases_trials"),
        (np.array([[0.0, True]], dtype=object), "phases_trials"),
        (np.array([[0.0, np.bool_(True)]], dtype=object), "phases_trials"),
        (np.array([[0.0 + 0.0j, 0.5 + 0.25j]]), "real-valued"),
        (np.array([[0.0, 0.5 + 0.25j]], dtype=object), "real-valued"),
        (np.array([["0.0", "0.5"]]), "numeric-string"),
        (np.array([[0.0, "0.5"]], dtype=object), "numeric-string"),
        ([["not-a-phase"]], "phases_trials"),
    ],
)
def test_compute_itpc_rejects_invalid_phase_trials(phases: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        compute_itpc(phases)


def test_compute_itpc_accepts_array_like_phase_trials() -> None:
    itpc = compute_itpc([[0.0, 0.1], [0.0, 0.1]])

    np.testing.assert_allclose(itpc, 1.0, atol=1e-12)


def test_empty_input() -> None:
    itpc = compute_itpc(np.zeros((0, 10)))
    assert itpc.size == 0


def test_persistence_high_after_entrained_pause() -> None:
    """After entrainment, ITPC stays high even during pause indices."""
    rng = np.random.default_rng(7)
    n_trials, n_time = 50, 100
    # All trials locked to same phase + small noise
    phases = np.tile(np.linspace(0, 4 * np.pi, n_time), (n_trials, 1))
    phases += rng.normal(0, 0.05, phases.shape)
    pause_idx = list(range(80, 100))
    val = itpc_persistence(phases, pause_idx)
    assert val > 0.9


def test_persistence_low_for_random_phases() -> None:
    rng = np.random.default_rng(99)
    phases = rng.uniform(0, 2 * np.pi, size=(80, 120))
    pause_idx = list(range(100, 120))
    val = itpc_persistence(phases, pause_idx)
    assert val < 0.3


def test_persistence_empty_pause_returns_zero() -> None:
    phases = np.zeros((10, 20))
    assert itpc_persistence(phases, []) == 0.0


def test_persistence_out_of_bounds_indices_ignored() -> None:
    phases = np.zeros((10, 20))
    val = itpc_persistence(phases, [100, 200])
    assert val == 0.0


@pytest.mark.parametrize(
    "phases",
    [
        np.array([[0.0, np.nan]], dtype=np.float64),
        np.array([[0.0, np.inf]], dtype=np.float64),
        np.zeros((2, 3, 4), dtype=np.float64),
        np.array([[0.0, True]], dtype=object),
        np.array([[0.0, np.bool_(True)]], dtype=object),
        np.array([[0.0 + 0.0j, 0.5 + 0.25j]]),
        np.array([["0.0", "0.5"]]),
        [["not-a-phase"]],
    ],
)
def test_persistence_rejects_invalid_phase_trials(phases: Any) -> None:
    with pytest.raises(ValueError, match="phases_trials"):
        itpc_persistence(phases, [0])


def test_persistence_rejects_object_complex_phase_aliases_as_non_real() -> None:
    phases = np.array([[0.0, 0.5 + 0.25j]], dtype=object)

    with pytest.raises(ValueError, match="real-valued"):
        itpc_persistence(phases, [0])


@pytest.mark.parametrize(
    "pause_indices",
    [[False], [np.bool_(True)], [1.0], [np.nan], ["1"], [[1]]],
)
def test_persistence_rejects_invalid_pause_indices(pause_indices: Any) -> None:
    with pytest.raises(ValueError, match="pause_indices"):
        itpc_persistence(np.zeros((2, 3)), pause_indices)


def test_persistence_accepts_array_like_inputs() -> None:
    val = itpc_persistence([[0.0, 0.0], [0.0, 0.0]], [0, 1])

    assert val == pytest.approx(1.0, abs=1e-12)


def test_itpc_values_bounded_zero_one() -> None:
    rng = np.random.default_rng(123)
    phases = rng.uniform(-np.pi, np.pi, size=(30, 50))
    itpc = compute_itpc(phases)
    assert np.all(itpc >= 0.0)
    assert np.all(itpc <= 1.0 + 1e-12)


class TestITPCPipelineWiring:
    """Pipeline: engine multi-trial phases → ITPC → trial consistency."""

    def test_engine_trials_to_itpc(self) -> None:
        """Multiple engine trials → compute_itpc → ITPC∈[0,1].
        Measures inter-trial phase consistency from engine runs."""
        from scpn_phase_orchestrator.upde.engine import UPDEEngine

        n_trials, n_time = 10, 50
        n_osc = 4
        eng = UPDEEngine(n_osc, dt=0.01)
        rng = np.random.default_rng(0)
        omegas = np.ones(n_osc)
        knm = 0.5 * np.ones((n_osc, n_osc))
        np.fill_diagonal(knm, 0.0)
        alpha = np.zeros((n_osc, n_osc))

        trial_phases = np.zeros((n_trials, n_time))
        for trial in range(n_trials):
            p = rng.uniform(0, 2 * np.pi, n_osc)
            for t in range(n_time):
                p = eng.step(p, omegas, knm, 0.0, 0.0, alpha)
                trial_phases[trial, t] = p[0]

        itpc = compute_itpc(trial_phases)
        assert itpc.shape == (n_time,)
        assert np.all(itpc >= 0.0)
        assert np.all(itpc <= 1.0 + 1e-10)
