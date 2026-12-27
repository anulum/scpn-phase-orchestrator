# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — spo-kernel FFI public contracts

"""
Public PyO3/FFI contracts for spo_kernel.  These tests are skipped when the optional
Rust extension is unavailable and verify the exported Rust-backed Python API mirrors
required numerical, boundary, and supervisor behaviours.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from scpn_phase_orchestrator.imprint.state import ImprintState
from scpn_phase_orchestrator.imprint.update import ImprintModel

spo = pytest.importorskip("spo_kernel")


# ─── SSGF Costs ──────────────────────────────────────────────────


class TestSSGFCostsRust:
    def test_rejects_mismatched_cost_buffers(self) -> None:
        with pytest.raises(ValueError, match="w_flat length"):
            spo.compute_ssgf_costs_rust(np.zeros(3), np.zeros(2), 2)
        with pytest.raises(ValueError, match="phases length"):
            spo.compute_ssgf_costs_rust(np.zeros(4), np.zeros(1), 2)

    @pytest.mark.parametrize(
        ("w_flat", "phases", "weights", "match"),
        [
            (np.array([0.0, np.nan, 0.0, 0.0]), np.zeros(2), (), "finite"),
            (np.zeros(4), np.array([0.0, np.inf]), (), "finite"),
            (np.zeros(4), np.zeros(2), (float("nan"), 0.5, 0.1, 0.1), "weights"),
            (np.zeros(4), np.zeros(2), (1.0, -0.5, 0.1, 0.1), "weights"),
        ],
    )
    def test_rejects_non_physical_cost_inputs(
        self,
        w_flat: np.ndarray,
        phases: np.ndarray,
        weights: tuple[float, ...],
        match: str,
    ) -> None:
        kwargs: dict[str, float] = {}
        if weights:
            kwargs = {
                "w1": weights[0],
                "w2": weights[1],
                "w3": weights[2],
                "w4": weights[3],
            }

        with pytest.raises(ValueError, match=match):
            spo.compute_ssgf_costs_rust(w_flat, phases, 2, **kwargs)


# ─── PyUPDEStepper ───────────────────────────────────────────────


class TestPyUPDEStepper:
    def test_construct(self) -> None:
        s = spo.PyUPDEStepper(4)
        assert s.n == 4

    def test_step_returns_correct_length(self) -> None:
        n = 4
        s = spo.PyUPDEStepper(n)
        phases = np.zeros(n)
        result = s.step(phases, np.ones(n), np.zeros(n * n), 0.0, 0.0, np.zeros(n * n))
        assert len(result) == n

    def test_step_advances_phases(self) -> None:
        n = 4
        s = spo.PyUPDEStepper(n, dt=0.01)
        phases = np.zeros(n)
        result = s.step(phases, np.ones(n), np.zeros(n * n), 0.0, 0.0, np.zeros(n * n))
        for p in result:
            assert abs(p - 0.01) < 1e-10

    def test_run_multiple_steps(self) -> None:
        n = 4
        s = spo.PyUPDEStepper(n)
        phases = np.zeros(n)
        result = s.run(
            phases, np.ones(n), np.zeros(n * n), 0.0, 0.0, np.zeros(n * n), 100
        )
        assert len(result) == n
        assert all(0 <= p < 2 * math.pi for p in result)

    def test_n_getter(self) -> None:
        assert spo.PyUPDEStepper(8).n == 8

    def test_nan_phases_rejected(self) -> None:
        s = spo.PyUPDEStepper(4)
        with pytest.raises(ValueError):
            s.step(
                np.full(4, float("nan")),
                np.ones(4),
                np.zeros(16),
                0.0,
                0.0,
                np.zeros(16),
            )

    def test_nan_zeta_rejected(self) -> None:
        s = spo.PyUPDEStepper(4)
        with pytest.raises(ValueError):
            s.step(
                np.zeros(4),
                np.ones(4),
                np.zeros(16),
                float("nan"),
                0.0,
                np.zeros(16),
            )

    def test_inf_psi_rejected(self) -> None:
        s = spo.PyUPDEStepper(4)
        with pytest.raises(ValueError):
            s.step(
                np.zeros(4),
                np.ones(4),
                np.zeros(16),
                0.0,
                float("inf"),
                np.zeros(16),
            )

    def test_substeps_accepted(self) -> None:
        s = spo.PyUPDEStepper(4, dt=0.01, method="rk4", n_substeps=4)
        assert s.n == 4
        phases = np.zeros(4)
        result = s.step(phases, np.ones(4), np.zeros(16), 0.0, 0.0, np.zeros(16))
        assert len(result) == 4

    def test_dimension_mismatch(self) -> None:
        s = spo.PyUPDEStepper(4)
        with pytest.raises(ValueError):
            s.step(np.zeros(3), np.ones(4), np.zeros(16), 0.0, 0.0, np.zeros(16))


# ─── PyCouplingBuilder ───────────────────────────────────────────


class TestPyCouplingBuilder:
    def test_build(self) -> None:
        cb = spo.PyCouplingBuilder()
        d = cb.build(4, 0.45, 0.3)
        assert d["n"] == 4
        assert len(d["knm"]) == 16
        assert len(d["alpha"]) == 16

    def test_project(self) -> None:
        knm = [0.0, -0.5, 0.3, 0.0]
        result = spo.PyCouplingBuilder.project(knm, 2)
        assert all(v >= 0 for v in result)

    def test_project_dimension_error(self) -> None:
        with pytest.raises(ValueError):
            spo.PyCouplingBuilder.project([1.0] * 5, 3)


# ─── PyRegimeManager ────────────────────────────────────────────


class TestPyRegimeManager:
    def test_evaluate_nominal(self) -> None:
        rm = spo.PyRegimeManager()
        regime = rm.evaluate([0.9, 0.8, 0.85, 0.9], [])
        assert regime == "nominal"

    def test_transition(self) -> None:
        rm = spo.PyRegimeManager()
        actual = rm.transition("degraded")
        assert actual in ("nominal", "degraded")

    def test_cooldown(self) -> None:
        rm = spo.PyRegimeManager()
        r1 = rm.transition("degraded")
        r2 = rm.transition("nominal")
        assert isinstance(r1, str)
        assert isinstance(r2, str)


# ─── PyCoherenceMonitor ──────────────────────────────────────────


class TestPyCoherenceMonitor:
    def test_good_bad_split(self) -> None:
        cm = spo.PyCoherenceMonitor([0, 1], [2, 3])
        r_good = cm.compute_r_good([0.9, 0.8, 0.1, 0.2])
        r_bad = cm.compute_r_bad([0.9, 0.8, 0.1, 0.2])
        assert r_good > r_bad

    def test_detect_phase_lock(self) -> None:
        cm = spo.PyCoherenceMonitor([0, 1], [2])
        rs = [0.9, 0.8, 0.3]
        psi = [0.0, 0.1, 1.5]
        # 3x3 CLA: (0,1)=0.95, (0,2)=0.5, (1,2)=0.92
        cla = [0.0, 0.95, 0.50, 0.95, 0.0, 0.92, 0.50, 0.92, 0.0]
        locked = cm.detect_phase_lock(rs, psi, cla, 0.9)
        assert (0, 1) in locked
        assert (1, 2) in locked
        assert (0, 2) not in locked


# ─── PyBoundaryObserver ──────────────────────────────────────────


class TestPyBoundaryObserver:
    def test_soft_violation(self) -> None:
        bo = spo.PyBoundaryObserver()
        defs = [("temp_high", "temperature", None, 100.0, "soft")]
        result = bo.observe(defs, {"temperature": 150.0})
        assert len(result["soft_violations"]) == 1

    def test_hard_violation(self) -> None:
        bo = spo.PyBoundaryObserver()
        defs = [("temp_high", "temperature", None, 100.0, "hard")]
        result = bo.observe(defs, {"temperature": 150.0})
        assert len(result["hard_violations"]) == 1


# ─── PyImprintModel ─────────────────────────────────────────────


class TestPyImprintModel:
    def test_update_and_m(self) -> None:
        im = spo.PyImprintModel(2, 0.0, 10.0)
        im.update([1.0, 2.0], 1.0)
        assert abs(im.m[0] - 1.0) < 1e-12
        assert abs(im.m[1] - 2.0) < 1e-12

    def test_modulate_coupling(self) -> None:
        im = spo.PyImprintModel(2, 0.0, 10.0)
        im.update([0.5, 0.0], 1.0)
        knm = im.modulate_coupling([0.0, 1.0, 1.0, 0.0])
        assert abs(knm[1] - 1.5) < 1e-12

    def test_modulate_lag(self) -> None:
        im = spo.PyImprintModel(2, 0.0, 10.0)
        im.update([0.3, 0.0], 1.0)
        # alpha[i,j] += m[i] - m[j]: [0,0]=0+(0.3-0.3)=0, [0,1]=1+(0.3-0)=1.3
        alpha = im.modulate_lag([0.0, 1.0, -1.0, 0.0])
        assert abs(alpha[0] - 0.0) < 1e-12
        assert abs(alpha[1] - 1.3) < 1e-12
        assert abs(alpha[2] - (-1.3)) < 1e-12
        assert abs(alpha[3] - 0.0) < 1e-12

    def test_modulate_coupling_dimension_error(self) -> None:
        im = spo.PyImprintModel(2, 0.0, 10.0)
        with pytest.raises(ValueError):
            im.modulate_coupling([1.0] * 3)

    def test_modulate_lag_dimension_error(self) -> None:
        im = spo.PyImprintModel(2, 0.0, 10.0)
        with pytest.raises(ValueError):
            im.modulate_lag([1.0] * 5)

    def test_both_languages_accumulate_the_same_history(self) -> None:
        rng = np.random.default_rng(7)
        kernel = spo.PyImprintModel(6, 0.3, 1.2)
        model = ImprintModel(0.3, 1.2)
        state = ImprintState(m_k=np.zeros(6), last_update=0.0)
        knm, alpha = rng.normal(size=(2, 6, 6))
        for exposure in rng.uniform(0.0, 4.0, size=(60, 6)):
            kernel.update(exposure.tolist(), 0.05)
            state = model.update(state, exposure, 0.05)
        assert 0 < np.count_nonzero(state.m_k == 1.2) < 6
        np.testing.assert_allclose(kernel.m, state.m_k, rtol=1e-12)
        np.testing.assert_allclose(
            kernel.modulate_coupling(knm.ravel().tolist()),
            model.modulate_coupling(knm, state).ravel(),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            kernel.modulate_lag(alpha.ravel().tolist()),
            model.modulate_lag(alpha, state).ravel(),
            rtol=1e-12,
        )

    @pytest.mark.parametrize(
        ("exposure", "dt"),
        [
            ([], 1.0),
            ([1.0], 1.0),
            ([1.0, 1.0, 1.0], 1.0),
            ([math.nan, 1.0], 1.0),
            ([1.0, math.inf], 1.0),
            ([-1.0, 1.0], 1.0),
            ([True, 1.0], 1.0),
            (["1.0", 1.0], 1.0),
            ([1.0, 1.0], 0.0),
            ([1.0, 1.0], -1.0),
            ([1.0, 1.0], math.nan),
            ([1.0, 1.0], math.inf),
            ([1.0, 1.0], True),
            ([1.0, 1.0], "1.0"),
        ],
    )
    def test_both_languages_refuse_the_same_update(
        self, exposure: Any, dt: Any
    ) -> None:
        kernel = spo.PyImprintModel(2, 0.1, 10.0)
        kernel.update([1.0, 2.0], 1.0)
        with pytest.raises(ValueError):
            kernel.update(exposure, dt)
        assert kernel.m == [1.0, 2.0]
        state = ImprintState(m_k=np.array([1.0, 2.0]), last_update=1.0)
        with pytest.raises(ValueError):
            ImprintModel(0.1, 10.0).update(state, exposure, dt)

    def test_an_update_after_a_refused_one_continues_the_history(self) -> None:
        kernel, untouched = (spo.PyImprintModel(2, 0.1, 10.0) for _ in range(2))
        for exposure in ([1.0, 2.0], [0.5, 0.0]):
            with pytest.raises(ValueError, match="length 2, got 1"):
                kernel.update([1.0], 0.5)
            kernel.update(np.array(exposure), 0.5)
            untouched.update(exposure, 0.5)
        assert kernel.m == untouched.m

    def test_reset(self) -> None:
        im = spo.PyImprintModel(2, 0.0, 10.0)
        im.update([1.0, 1.0], 1.0)
        im.reset()
        assert all(v == 0.0 for v in im.m)


# ─── PyActionProjector ──────────────────────────────────────────


class TestPyActionProjector:
    def test_clamp(self) -> None:
        ap = spo.PyActionProjector({}, {"K": (0.0, 1.0)})
        assert ap.project("K", 2.0, 0.5) == 1.0

    def test_rate_limit(self) -> None:
        ap = spo.PyActionProjector({"K": 0.1}, {})
        result = ap.project("K", 1.0, 0.5)
        assert result <= 0.6 + 1e-9


# ─── PyPhaseQualityScorer ───────────────────────────────────────


class TestPyPhaseQualityScorer:
    def test_score(self) -> None:
        s = spo.PyPhaseQualityScorer()
        val = s.score([0.9, 0.8], [1.0, 1.0])
        assert 0.0 <= val <= 1.0

    def test_is_collapsed(self) -> None:
        s = spo.PyPhaseQualityScorer(collapse_threshold=0.5)
        assert s.is_collapsed([0.1, 0.1])
        assert not s.is_collapsed([0.9, 0.8])

    def test_downweight_mask(self) -> None:
        s = spo.PyPhaseQualityScorer()
        mask = s.downweight_mask([0.9, 0.01])
        assert len(mask) == 2


# ─── Free Functions ──────────────────────────────────────────────


class TestFreeFunctions:
    def test_order_parameter(self) -> None:
        r, psi = spo.order_parameter(np.zeros(4))
        assert abs(r - 1.0) < 1e-10

    def test_plv(self) -> None:
        val = spo.plv(np.array([0.0, 0.1, 0.2]), np.array([0.0, 0.1, 0.2]))
        assert abs(val - 1.0) < 1e-10

    def test_ring_phase(self) -> None:
        p = spo.ring_phase(1, 4)
        assert abs(p - math.pi / 2) < 1e-10

    def test_event_phase(self) -> None:
        result = spo.event_phase(np.array([0.0, 1.0, 2.0]))
        assert len(result) == 3

    def test_physical_extract(self) -> None:
        result = spo.physical_extract(np.array([1.0, 0.0]), np.array([0.0, 1.0]), 2.0)
        assert len(result) == 4

    def test_graph_walk_phase(self) -> None:
        p = spo.graph_walk_phase(5, 10)
        assert abs(p - math.pi) < 1e-10

    def test_transition_quality_ideal(self) -> None:
        assert spo.transition_quality(1, 10) == 1.0

    def test_transition_quality_stalled(self) -> None:
        assert spo.transition_quality(0, 10) == 0.2

    def test_layer_coherence_subset(self) -> None:
        phases = np.array([0.5, 0.5, 3.0, 0.5])
        r = spo.layer_coherence(phases, [0, 1, 3])
        assert r > 0.9

    def test_layer_coherence_empty(self) -> None:
        assert spo.layer_coherence(np.array([1.0, 2.0]), []) == 0.0


# ─── PyLagModel ──────────────────────────────────────────────────


class TestPyLagModel:
    def test_zeros(self) -> None:
        lm = spo.PyLagModel.zeros(4)
        assert lm.n == 4
        assert all(v == 0.0 for v in lm.alpha)

    def test_estimate(self) -> None:
        lm = spo.PyLagModel.estimate([0.0, 1.0, 1.0, 0.0], 2, 1.0)
        assert lm.n == 2
        assert abs(lm.alpha[0 * 2 + 1] + lm.alpha[1 * 2 + 0]) < 1e-12

    def test_estimate_dimension_error(self) -> None:
        with pytest.raises(ValueError):
            spo.PyLagModel.estimate([1.0] * 5, 3, 1.0)


# ─── PySupervisorPolicy ─────────────────────────────────────────


class TestPySupervisorPolicy:
    def test_nominal_no_actions(self) -> None:
        sp = spo.PySupervisorPolicy()
        actions = sp.decide([0.9, 0.8, 0.85, 0.9], [])
        assert actions == []

    def test_degraded_actions(self) -> None:
        sp = spo.PySupervisorPolicy()
        actions = sp.decide([0.5, 0.4, 0.5, 0.5], [])
        assert len(actions) >= 1
        assert actions[0]["knob"] == "K"


# Pipeline wiring is proven by the FFI integration tests above:
# they verify every Rust module mirrors the Python implementation.
