# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Time covered by the adaptive integrator

"""One outer step of the adaptive method lasts exactly ``dt`` on every engine.

An uncoupled oscillator moves by ``omega * t``, so its phase divided by its
frequency is the time that was really integrated.
"""

from __future__ import annotations

import math
from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.coupling.spatial_modulator import SpatialCouplingModulator
from scpn_phase_orchestrator.upde._adaptive_step import MAX_TRIALS, cover_interval
from scpn_phase_orchestrator.upde._run import AVAILABLE_BACKENDS
from scpn_phase_orchestrator.upde.doppler import DopplerEngine, doppler_run
from scpn_phase_orchestrator.upde.engine import (
    UPDEEngine,
    upde_run,
    upde_run_omega_schedule,
)
from scpn_phase_orchestrator.upde.moving_frame import (
    MovingFrameUPDEEngine,
    moving_frame_run,
)
from scpn_phase_orchestrator.upde.sparse_engine import SparseUPDEEngine
from scpn_phase_orchestrator.upde.stuart_landau import StuartLandauEngine

FloatArray: TypeAlias = NDArray[np.float64]

DT = 0.01
STEPS = 100
OMEGA = np.array([0.03, 0.05])
START = np.zeros(2)
NONE = np.zeros((2, 2))
BACKENDS = [name for name in AVAILABLE_BACKENDS if name != "webgpu"]


def _decay_pair(state: FloatArray, size: float) -> tuple[FloatArray, FloatArray]:
    """One Heun step of ``y' = -y`` with the Euler step embedded in it."""
    return state * (1.0 - size + 0.5 * size**2), state * (1.0 - size)


def _coupled(n: int = 8) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return phases, frequencies, strong coupling and a phase lag."""
    rng = np.random.default_rng(20261223)
    knm = np.full((n, n), 40.0 / n)
    np.fill_diagonal(knm, 0.0)
    phases = rng.uniform(0.0, 2.0 * math.pi, n)
    return phases, rng.normal(1.0, 0.3, n), knm, np.full((n, n), 0.1)


def _distance(a: FloatArray, b: FloatArray) -> float:
    """Return the largest distance of two phase vectors on the circle."""
    return float(np.max(np.abs(np.angle(np.exp(1j * (a - b))))))


class TestStepControl:
    def test_the_interval_is_covered_within_the_tolerance(self) -> None:
        start = np.array([1.0, 2.0])
        end, proposal = cover_interval(_decay_pair, start, 1.0, 1.0, 1e-7, 1e-7)
        np.testing.assert_allclose(end, start * math.exp(-1.0), rtol=1e-4)
        np.testing.assert_array_equal(start, [1.0, 2.0])
        assert 0.0 < proposal < 1.0

    def test_a_state_at_rest_keeps_the_longest_proposal(self) -> None:
        end, proposal = cover_interval(_decay_pair, START, 0.5, 0.5, 1e-7, 1e-7)
        np.testing.assert_array_equal(end, START)
        assert proposal == 0.5

    def test_the_end_of_the_interval_does_not_shorten_the_proposal(self) -> None:
        """A last substep that was cut to a sliver says nothing about the next."""
        start = np.array([1.0])
        _, proposal = cover_interval(_decay_pair, start, 1.0, 0.999, 1.0, 1.0)
        assert proposal == 1.0

    def test_the_number_of_trials_is_limited(self) -> None:
        # A tolerance near 1e-14 needs about ten million substeps of this pair.
        with pytest.raises(ValueError, match="cannot meet the tolerance"):
            cover_interval(_decay_pair, np.ones(1), 1.0, 1e-7, 1e-14, 1e-14)
        assert MAX_TRIALS == 100_000


class TestTimeCovered:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_batched_runs_cover_the_requested_time(self, backend: str) -> None:
        schedule = np.tile(OMEGA, (STEPS, 1))
        rest = np.zeros((STEPS, 2))
        apart = np.array([0.0, 9.0])
        modulator = SpatialCouplingModulator(K_base=1.0)
        controls = (0.0, 0.0, DT)
        results = {
            "run": upde_run(
                START, OMEGA, NONE, NONE, *controls, STEPS, "rk45", backend=backend
            ),
            "schedule": upde_run_omega_schedule(
                START, schedule, NONE, NONE, *controls, "rk45", backend=backend
            ),
            "doppler": doppler_run(
                START, schedule, NONE, NONE, rest, dt=DT, backend=backend
            ),
            "moving frame": moving_frame_run(
                START, apart, schedule, NONE, NONE, rest, modulator, dt=DT,
                backend=backend,
            )[:2],
        }  # fmt: skip
        for name, phases in results.items():
            np.testing.assert_allclose(
                phases / OMEGA, STEPS * DT, rtol=1e-9, err_msg=name
            )

    def test_dense_steps_move_the_clock_and_the_phase_alike(self) -> None:
        engine = UPDEEngine(2, DT, "rk45")
        phases = START
        for _ in range(STEPS):
            phases = engine.step(phases, OMEGA, NONE, 0.0, 0.0, NONE)
        np.testing.assert_allclose(phases / OMEGA, engine.time, rtol=1e-9)
        assert engine.time == pytest.approx(STEPS * DT)

    def test_sparse_steps_cover_the_requested_time(self) -> None:
        engine = SparseUPDEEngine(2, DT, "rk45")
        rows, none = np.zeros(3, dtype=np.int64), np.zeros(0)
        columns = np.zeros(0, dtype=np.int64)
        phases = START
        for _ in range(STEPS):
            phases = engine.step(phases, OMEGA, rows, columns, none, 0.0, 0.0, none)
        np.testing.assert_allclose(phases / OMEGA, STEPS * DT, rtol=1e-9)
        assert engine.last_dt == DT

    def test_stuart_landau_steps_cover_the_requested_time(self) -> None:
        engine = StuartLandauEngine(2, DT, "rk45")
        state = np.array([0.0, 0.0, 1.0, 1.0])
        for _ in range(STEPS):
            state = engine.step(state, OMEGA, np.ones(2), NONE, NONE, 0.0, 0.0, NONE)
        np.testing.assert_allclose(state[:2] / OMEGA, STEPS * DT, rtol=1e-9)
        assert engine.last_dt == DT

    @pytest.mark.parametrize("batched", [False, True])
    def test_the_default_method_moves_phase_and_position_alike(
        self, batched: bool
    ) -> None:
        engine = MovingFrameUPDEEngine(
            2,
            OMEGA,
            NONE,
            dt=DT,
            positions_t0=np.array([0.0, 100.0]),
            velocities=np.ones(2),
            spatial_modulator=SpatialCouplingModulator(K_base=1.0),
            doppler_strength=0.0,
        )
        if batched:
            engine.run(n_steps=STEPS)
        else:
            for _ in range(STEPS):
                engine.step()
        assert engine.phases[0] / OMEGA[0] == pytest.approx(engine.positions[0])
        assert engine.time == pytest.approx(STEPS * DT)

    def test_doppler_steps_and_runs_agree(self) -> None:
        stepped = DopplerEngine(2, OMEGA, NONE, dt=DT, velocities=np.zeros(2))
        batched = DopplerEngine(2, OMEGA, NONE, dt=DT, velocities=np.zeros(2))
        for _ in range(STEPS):
            stepped.step()
        batched.run(n_steps=STEPS)
        np.testing.assert_allclose(stepped.phases, batched.phases, rtol=1e-12)
        np.testing.assert_allclose(batched.phases / OMEGA, STEPS * DT, rtol=1e-9)


class TestAccuracy:
    @pytest.mark.parametrize("backend", BACKENDS)
    def test_long_outer_steps_meet_the_tolerance(self, backend: str) -> None:
        """Two outer steps of 0.25 need many substeps under strong coupling."""
        phases, omegas, knm, alpha = _coupled()
        system = (phases, omegas, knm, alpha, 0.3, 0.2)
        reference = upde_run(*system, 0.0005, 1000, "rk4", backend="python")
        result = upde_run(
            *system, 0.25, 2, "rk45", atol=1e-9, rtol=1e-9, backend=backend
        )
        assert _distance(result, reference) < 1e-8

    def test_the_stateful_engine_meets_the_tolerance(self) -> None:
        phases, omegas, knm, alpha = _coupled()
        reference = upde_run(
            phases, omegas, knm, alpha, 0.0, 0.0, 0.0005, 1000, "rk4", backend="python"
        )
        engine = UPDEEngine(8, 0.25, "rk45", atol=1e-9, rtol=1e-9)
        for _ in range(2):
            phases = engine.step(phases, omegas, knm, 0.0, 0.0, alpha)
        assert _distance(phases, reference) < 1e-8
        assert engine.time == 0.5


class TestRefusal:
    """A step that cannot meet its tolerance is refused, not passed on."""

    # The coupling changes the phase faster than any substep can follow.
    STEEP = np.array([[0.0, 1e300], [1e300, 0.0]])
    APART = np.array([0.1, 1.0])
    REASON = "tolerance|finite|NaN"

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_batched_runs_refuse(self, backend: str) -> None:
        with pytest.raises(ValueError, match=self.REASON):
            upde_run(
                self.APART, OMEGA, self.STEEP, NONE, 0.0, 0.0, DT, 1, "rk45",
                backend=backend,
            )  # fmt: skip

    @pytest.mark.parametrize("backend", BACKENDS)
    def test_a_trial_that_overflows_is_refused(self, backend: str) -> None:
        with pytest.raises(ValueError, match=self.REASON):
            upde_run(
                START, np.full(2, 1e308), NONE, NONE, 0.0, 0.0, 100.0, 1, "rk45",
                backend=backend,
            )  # fmt: skip

    def test_a_refused_dense_step_leaves_the_engine_usable(self) -> None:
        engine = UPDEEngine(2, DT, "rk45")
        phases = self.APART.copy()
        with pytest.raises(ValueError, match=self.REASON):
            engine.step(phases, OMEGA, self.STEEP, 0.0, 0.0, NONE)
        np.testing.assert_array_equal(phases, self.APART)
        assert engine.time == 0.0
        assert engine.last_dt == DT
        after = engine.step(phases, OMEGA, NONE, 0.0, 0.0, NONE)
        np.testing.assert_allclose(after, self.APART + DT * OMEGA, rtol=1e-12)

    def test_a_refused_stuart_landau_step_leaves_the_engine_usable(self) -> None:
        engine = StuartLandauEngine(2, DT, "rk45")
        state = np.array([0.1, 1.0, 1.0, 1.0])
        before = state.copy()
        with pytest.raises(ValueError, match=self.REASON):
            engine.step(state, OMEGA, np.ones(2), self.STEEP, NONE, 0.0, 0.0, NONE)
        np.testing.assert_array_equal(state, before)
        assert engine.last_dt == DT
        after = engine.step(state, OMEGA, np.ones(2), NONE, NONE, 0.0, 0.0, NONE)
        np.testing.assert_allclose(after[:2], before[:2] + DT * OMEGA, rtol=1e-12)
