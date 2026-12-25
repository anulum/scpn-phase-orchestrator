# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — UPDE engine guards and NumPy integrator paths

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from scpn_phase_orchestrator.upde.engine import UPDEEngine
from tests.kernel_absent import run_without_rust_kernel

_PHASES = np.array([0.1, 0.2], dtype=np.float64)
_OMEGA = np.array([0.0, 0.0], dtype=np.float64)
_KNM = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
_ALPHA = np.zeros((2, 2), dtype=np.float64)


_NUMPY_STEPS = """
import json
import numpy as np
from scpn_phase_orchestrator._compat import HAS_RUST
from scpn_phase_orchestrator.upde.engine import UPDEEngine

phases = np.array([0.1, 0.2])
inputs = (np.zeros(2), np.array([[0.0, 1.0], [1.0, 0.0]]))
lag = np.zeros((2, 2))
result = {"rust": HAS_RUST}
for method in ("euler", "rk4", "rk45"):
    engine = UPDEEngine(2, dt=0.01, method=method)
    result[method] = engine.step(phases, *inputs, alpha=lag).tolist()
    result[method + "_dt"] = engine.last_dt
    result[method + "_driven"] = (
        UPDEEngine(2, dt=0.01, method=method)
        .step(phases, *inputs, zeta=0.5, psi=1.0, alpha=lag)
        .tolist()
    )
print(json.dumps(result))
"""


@pytest.fixture(scope="module")
def numpy_steps(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """One step of every method in an interpreter without the Rust kernel."""
    return run_without_rust_kernel(tmp_path_factory.mktemp("numpy"), _NUMPY_STEPS)


def _phases(steps: dict[str, object], name: str) -> npt.NDArray[np.float64]:
    """Return the phases that the other interpreter printed under ``name``."""
    return np.array(steps[name], dtype=np.float64)


class TestRequiredArgumentGuards:
    """step and run require an explicit coupling matrix and phase-lag matrix."""

    def test_step_requires_knm(self) -> None:
        engine = UPDEEngine(2, dt=0.01)
        with pytest.raises(ValueError, match="knm is required"):
            engine.step(_PHASES, _OMEGA, None, alpha=_ALPHA)

    def test_step_requires_alpha(self) -> None:
        engine = UPDEEngine(2, dt=0.01)
        with pytest.raises(ValueError, match="alpha is required"):
            engine.step(_PHASES, _OMEGA, _KNM, alpha=None)

    def test_run_requires_knm(self) -> None:
        engine = UPDEEngine(2, dt=0.01)
        with pytest.raises(ValueError, match="knm is required"):
            engine.run(_PHASES, _OMEGA, None, alpha=_ALPHA)

    def test_run_requires_alpha(self) -> None:
        engine = UPDEEngine(2, dt=0.01)
        with pytest.raises(ValueError, match="alpha is required"):
            engine.run(_PHASES, _OMEGA, _KNM, alpha=None)


class TestRustOutputContract:
    """``_validate_rust_output`` guards untrusted kernel output."""

    def test_rejects_non_real_output(self) -> None:
        engine = UPDEEngine(2, dt=0.01)
        with pytest.raises(ValueError, match="real numeric array"):
            engine._validate_rust_output(np.array(["a", "b"]))


class TestNumpyIntegratorPaths:
    """The NumPy steppers of an interpreter that has no Rust kernel."""

    def test_euler_is_one_slope(self, numpy_steps: dict[str, object]) -> None:
        slope = np.sin(0.1) * np.array([1.0, -1.0])
        drive = 0.5 * np.sin(1.0 - _PHASES)

        assert numpy_steps["rust"] is False
        np.testing.assert_allclose(
            _phases(numpy_steps, "euler"), _PHASES + 0.01 * slope, rtol=0, atol=1e-15
        )
        np.testing.assert_allclose(
            _phases(numpy_steps, "euler_driven"),
            _PHASES + 0.01 * (slope + drive),
            rtol=0,
            atol=1e-15,
        )

    @pytest.mark.parametrize("method", ["rk4", "rk45"])
    def test_a_runge_kutta_step_meets_the_exact_solution(
        self, numpy_steps: dict[str, object], method: str
    ) -> None:
        """Two equal oscillators keep their mean; tan(d/2) falls as exp(-2t).

        One step of order four is off by 0.05 * 0.02**5 / 120 = 1.3e-12.
        """
        half = np.arctan(np.tan(0.05) * np.exp(-0.02))

        assert numpy_steps["rust"] is False
        np.testing.assert_allclose(
            _phases(numpy_steps, method), [0.15 - half, 0.15 + half], rtol=0, atol=2e-12
        )

    @pytest.mark.parametrize("method", ["euler", "rk4", "rk45"])
    def test_the_step_is_that_of_the_installed_engine(
        self, numpy_steps: dict[str, object], method: str
    ) -> None:
        engine = UPDEEngine(2, dt=0.01, method=method)
        installed = engine.step(_PHASES, _OMEGA, _KNM, zeta=0.5, psi=1.0, alpha=_ALPHA)

        np.testing.assert_allclose(
            _phases(numpy_steps, f"{method}_driven"), installed, rtol=0, atol=1e-14
        )
        assert numpy_steps[f"{method}_dt"] == engine.last_dt
