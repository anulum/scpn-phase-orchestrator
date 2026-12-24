# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — engine internal-locking regression tests

from __future__ import annotations

import json
import subprocess
import sys
import threading

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.upde.engine import UPDEEngine
from scpn_phase_orchestrator.upde.stuart_landau import StuartLandauEngine


@pytest.fixture
def upde_engine() -> UPDEEngine:
    return UPDEEngine(n_oscillators=4, dt=0.01)


@pytest.fixture
def sl_engine() -> StuartLandauEngine:
    return StuartLandauEngine(n_oscillators=4, dt=0.01)


def _upde_inputs(
    n: int, rng: np.random.Generator
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    float,
    NDArray[np.float64],
]:
    knm = rng.uniform(0.1, 0.5, (n, n))
    np.fill_diagonal(knm, 0.0)
    return (
        rng.uniform(0.0, 2.0 * np.pi, n),
        rng.uniform(0.5, 1.5, n),
        knm,
        0.0,
        0.0,
        np.zeros((n, n)),
    )


class TestUpdeEngineLocking:
    def test_lock_is_reentrant(self, upde_engine: UPDEEngine) -> None:
        """run() calls step() internally — a non-reentrant lock would
        deadlock the first step.
        """
        rng = np.random.default_rng(0)
        phases, omegas, knm, zeta, psi, alpha = _upde_inputs(4, rng)
        final = upde_engine.run(phases, omegas, knm, zeta, psi, alpha, n_steps=3)
        assert final.shape == (4,)
        assert np.all(np.isfinite(final))

    def test_concurrent_step_does_not_corrupt_scratch(
        self, upde_engine: UPDEEngine
    ) -> None:
        """Two threads stepping the same engine must produce finite
        results — a race on _phase_diff / _sin_diff would surface as NaN.
        """
        rng = np.random.default_rng(1)
        phases, omegas, knm, zeta, psi, alpha = _upde_inputs(4, rng)

        errors: list[Exception] = []
        lock_barrier = threading.Barrier(2)

        def worker() -> None:
            try:
                lock_barrier.wait(timeout=2.0)
                for _ in range(50):
                    local = upde_engine.step(
                        phases.copy(), omegas, knm, zeta, psi, alpha
                    )
                    if not np.all(np.isfinite(local)):
                        errors.append(
                            RuntimeError("NaN/Inf leaked through concurrent step")
                        )
                        return
            except Exception as exc:  # noqa: BLE001 — propagate to assertion
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "worker thread did not finish"
        assert errors == []

    def test_lock_attribute_exists(self, upde_engine: UPDEEngine) -> None:
        """Regression: the _lock must survive construction with every
        supported integration method."""
        assert hasattr(upde_engine, "_lock")
        upde_rk4 = UPDEEngine(n_oscillators=2, dt=0.01, method="rk4")
        upde_rk45 = UPDEEngine(n_oscillators=2, dt=0.01, method="rk45")
        assert hasattr(upde_rk4, "_lock")
        assert hasattr(upde_rk45, "_lock")


class TestStuartLandauEngineLocking:
    def test_lock_attribute_exists(self, sl_engine: StuartLandauEngine) -> None:
        assert hasattr(sl_engine, "_lock")

    def test_concurrent_step_is_race_free(self, sl_engine: StuartLandauEngine) -> None:
        rng = np.random.default_rng(2)
        n = 4
        state = np.concatenate(
            [rng.uniform(0.0, 2.0 * np.pi, n), rng.uniform(0.5, 1.5, n)]
        )
        omegas = rng.uniform(0.5, 1.5, n)
        mu = np.full(n, 0.1)
        knm = rng.uniform(0.1, 0.3, (n, n))
        knm_r = rng.uniform(0.05, 0.15, (n, n))
        np.fill_diagonal(knm, 0.0)
        np.fill_diagonal(knm_r, 0.0)
        alpha = np.zeros((n, n))

        errors: list[Exception] = []
        barrier = threading.Barrier(2)

        def worker() -> None:
            try:
                barrier.wait(timeout=2.0)
                for _ in range(40):
                    out = sl_engine.step(
                        state.copy(), omegas, mu, knm, knm_r, 0.0, 0.0, alpha, 1.0
                    )
                    if not np.all(np.isfinite(out)):
                        errors.append(
                            RuntimeError("NaN/Inf in StuartLandau concurrent step")
                        )
                        return
            except Exception as exc:  # noqa: BLE001 — propagate to assertion
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive()
        assert errors == []


# Pipeline wiring: concurrent step() is the realistic failure mode for
# multi-client gRPC / WebSocket deployments that share an engine. The
# tests above exercise both Python-path scratch arrays and the RLock
# re-entry from run() so regressions surface immediately.


_WAITING_READER = """
import json, linecache, sys, threading, time
from scpn_phase_orchestrator.upde import _run, engine

seen = {}

def read():
    seen["active"] = engine.ACTIVE_BACKEND

def waits(thread):
    frame = sys._current_frames().get(thread.ident)
    if frame is None:
        return False
    line = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
    return line.strip() == "with _BACKEND_STATE_LOCK:"

assert "ACTIVE_BACKEND" not in vars(engine)
with engine._BACKEND_STATE_LOCK:
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    limit = time.monotonic() + 60
    while not waits(reader):
        assert time.monotonic() < limit and not seen
        time.sleep(0.001)
    engine.ACTIVE_BACKEND, engine.AVAILABLE_BACKENDS = "python", ["python"]
reader.join(timeout=60)
assert not reader.is_alive()
print(json.dumps({"seen": seen, "resolved": "ACTIVE_BACKEND" in vars(_run)}))
"""


def test_a_reader_that_waited_takes_the_status_of_the_first_reader() -> None:
    """The first reader holds the lock; the second one must not resolve again."""
    result = subprocess.run(
        [sys.executable, "-c", _WAITING_READER],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == {
        "seen": {"active": "python"},
        "resolved": False,
    }
