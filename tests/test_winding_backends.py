# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity for winding numbers

"""Cross-backend parity for :func:`winding_numbers`.

All backends must produce the same integer output (tolerance 0).
Because the final ``floor`` truncates to ``int64``, any float noise
at the ``1e-12`` level vanishes; the measured cross-backend
disagreement is exactly ``0`` across seeds and sizes.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _winding_validation as winding_validation,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._winding_go import (
    winding_numbers_go,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._winding_julia import (
    winding_numbers_julia,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._winding_mojo import (
    winding_numbers_mojo,
)
from scpn_phase_orchestrator.monitor import winding as w_mod
from scpn_phase_orchestrator.monitor.winding import (
    AVAILABLE_BACKENDS,
    winding_numbers,
)
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    unix_files,
    write_kernel,
    write_library,
    write_program,
)

TWO_PI = 2.0 * np.pi

DEFECTIVE_KERNEL = """
import os

def winding_numbers(phases, n):
    return [float(value) for value in os.environ["ANSWER"].split()]
"""

DEFECTIVE_GO = """
#include <stdlib.h>
int WindingNumbers(const double *phases, int t, int n, long long *out) {
  const char *answer = getenv("ANSWER");
  if (answer[0] == 'r') return 7;
  for (int i = 0; i < n; i++) out[i] = atoll(answer);
  return 0;
}
"""


def test__winding_validation_helper_is_directly_linked_to_backend_tests() -> None:
    assert callable(winding_validation.validate_winding_backend_inputs)
    assert callable(winding_validation.expected_winding_backend_output)
    assert callable(winding_validation.validate_winding_backend_output)


def _force(backend: str) -> str:
    prev = w_mod.ACTIVE_BACKEND
    w_mod.ACTIVE_BACKEND = backend
    return prev


def _reset(prev: str) -> None:
    w_mod.ACTIVE_BACKEND = prev


def _reference(traj: np.ndarray) -> np.ndarray:
    prev = _force("python")
    try:
        return winding_numbers(traj)
    finally:
        _reset(prev)


def _problem(seed: int, t: int = 300, n: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    omegas = rng.normal(0, 0.5, n)
    dt = 0.05
    hist = np.zeros((t, n))
    hist[0] = rng.uniform(0, TWO_PI, n)
    for i in range(1, t):
        hist[i] = (hist[i - 1] + omegas * dt) % TWO_PI
    return hist


class TestDirectBackendBoundaryContracts:
    """Direct optional winding backends validate before runtime loading."""

    @pytest.mark.parametrize(
        "backend",
        [winding_numbers_go, winding_numbers_julia, winding_numbers_mojo],
    )
    @pytest.mark.parametrize(
        ("phases_flat", "t", "n", "match"),
        [
            (np.array([True, False]), 2, 1, "phases_flat"),
            (np.array(["0.0", "1.0"], dtype=object), 2, 1, "numeric-string"),
            (np.array([0.0, 1.0j], dtype=object), 2, 1, "phases_flat"),
            (np.array([0.0, np.nan]), 2, 1, "phases_flat"),
            (np.array([0.0, 1.0], dtype=np.complex128), 2, 1, "real-valued"),
            (np.array([[0.0], [1.0]]), 2, 1, "one-dimensional"),
            (np.array([0.0, 1.0]), True, 1, "t"),
            (np.array([0.0, 1.0]), "2", 1, "numeric-string"),
            (np.array([0.0, 1.0]), 1, 1, "t"),
            (np.array([0.0, 1.0]), 2, 0, "n"),
            (np.array([0.0, 1.0]), 2, True, "n"),
            (np.array([0.0, 1.0]), 2, "1", "numeric-string"),
            (np.array([0.0, 1.0]), 3, 1, "t\\*n"),
        ],
    )
    def test_validation_precedes_runtime_load(
        self,
        # Deliberately untyped: the bad t/n values must reach the runtime guards.
        backend: Callable[..., object],
        phases_flat: np.ndarray,
        t: object,
        n: object,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            backend(phases_flat, t, n)

    @pytest.mark.parametrize(
        ("value", "match"),
        [
            (np.array([np.bool_(True)], dtype=object), "boolean"),
            (np.array(["0"], dtype=object), "numeric-string"),
            (np.array([0.0 + 1.0j], dtype=object), "real-valued"),
            (np.array([0.0 + 1.0j], dtype=np.complex128), "real-valued"),
            (np.array([np.inf]), "finite"),
            (np.array([0.5]), "integer"),
            (np.array([3]), "wrapped-increment"),
            (np.array([0, 1]), "shape"),
        ],
    )
    def test_output_validation_rejects_nonphysical_winding_values(
        self, value: np.ndarray, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            winding_validation.validate_winding_backend_output(value, t=4, n=1)

    def test_output_validation_rejects_in_range_wrong_winding_number(self) -> None:
        traj = np.array(
            [
                [0.0],
                [0.375 * TWO_PI],
                [0.750 * TWO_PI],
                [1.125 * TWO_PI],
            ],
            dtype=np.float64,
        )
        expected = winding_validation.expected_winding_backend_output(
            traj.ravel(),
            4,
            1,
        )

        with pytest.raises(ValueError, match="exact winding reference"):
            winding_validation.validate_winding_backend_output(
                np.array([0], dtype=np.int64),
                t=4,
                n=1,
                expected=expected,
            )


@unix_files
class TestDefectiveNativeFiles:
    """Every adapter refuses what a broken native file answers."""

    ADAPTERS = "experimental.accelerators.monitor._winding_"
    PHASES: list[object] = [  # two oscillators that turn once
        turns * TWO_PI for turns in (0.0, 0.375, 0.75, 1.125) for _ in range(2)
    ]

    def _seen(self, root: Path, owner: str, answers: list[str]) -> list[object]:
        function = f"{self.ADAPTERS}{owner}:winding_numbers_{owner}"
        return outcomes(
            root, [Call(answer, function, [self.PHASES, 4, 2]) for answer in answers]
        )

    def test_go_library(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libwinding.so", DEFECTIVE_GO)

        assert self._seen(root, "go", ["1", "0", "refusal"]) == [
            [1, 1],
            "winding output diverged from exact winding reference",
            "Go WindingNumbers rc=7",
        ]

    def test_go_library_behind_the_public_function(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libwinding.so", DEFECTIVE_GO)
        function, options = "monitor.winding:winding_numbers", {"backend": "go"}
        history: list[object] = [[phase, phase] for phase in self.PHASES[::2]]

        assert outcomes(
            root,
            [Call(answer, function, [history], options) for answer in ("1", "0")],
        ) == [[1, 1], "winding output diverged from exact winding reference"]

    def test_kernel_behind_the_public_function(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(root, DEFECTIVE_KERNEL)
        function, options = "monitor.winding:winding_numbers", {"backend": "rust"}
        history: list[object] = [[phase, phase] for phase in self.PHASES[::2]]

        assert outcomes(
            root,
            [
                Call(answer, function, [history], options)
                for answer in ("1 1", "0 0", "1", "0.5 1", "3 3", "1 nan")
            ],
        ) == [
            [1, 1],
            "backend winding output diverged from exact winding reference",
            "backend winding output shape (1,) must be (2,)",
            "backend winding output must contain integer values",
            "backend winding output exceeds wrapped-increment bound",
            "backend winding output must contain only finite values",
        ]

    def test_mojo_program(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_program(root / "mojo" / "winding_mojo")
        answers = [
            "1\n1",
            "0\n0",
            "3\n3",
            "refusal",
            "\n",
            "1\n1\n1",
            "1\n\n1",
            "1\none",
        ]

        assert self._seen(root, "mojo", answers) == [
            [1, 1],
            "winding output diverged from exact winding reference",
            "winding output exceeds wrapped-increment bound",
            "Mojo winding returned exit 1: no memory",
            "Mojo WIND must emit exactly 2 integer line(s), got 1",
            "Mojo WIND must emit exactly 2 integer line(s), got 3",
            "Mojo WIND must emit exactly 2 integer line(s), got 3",
            "Mojo WIND emitted a non-integer winding value: 'one'",
        ]


class TestRustParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "rust" not in AVAILABLE_BACKENDS:
            pytest.skip("Rust backend not built")

    @given(
        n=st.integers(min_value=1, max_value=16),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=10,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_matches_python(self, n: int, seed: int) -> None:
        traj = _problem(seed, n=n)
        ref = _reference(traj)
        prev = _force("rust")
        try:
            got = winding_numbers(traj)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)


class TestJuliaParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "julia" not in AVAILABLE_BACKENDS:
            pytest.skip("Julia backend not available")

    @pytest.mark.parametrize("seed", [0, 42])
    def test_matches_python(self, seed: int) -> None:
        traj = _problem(seed)
        ref = _reference(traj)
        prev = _force("julia")
        try:
            got = winding_numbers(traj)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)


class TestGoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "go" not in AVAILABLE_BACKENDS:
            pytest.skip("Go backend not built")

    @given(
        n=st.integers(min_value=1, max_value=16),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=8,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_matches_python(self, n: int, seed: int) -> None:
        traj = _problem(seed, n=n)
        ref = _reference(traj)
        prev = _force("go")
        try:
            got = winding_numbers(traj)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)


class TestMojoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "mojo" not in AVAILABLE_BACKENDS:
            pytest.skip("Mojo backend not built")

    @pytest.mark.parametrize("seed", [0, 77])
    def test_matches_python(self, seed: int) -> None:
        traj = _problem(seed)
        ref = _reference(traj)
        prev = _force("mojo")
        try:
            got = winding_numbers(traj)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)


class TestCrossBackendConsistency:
    @pytest.mark.skipif(
        len(AVAILABLE_BACKENDS) < 2,
        reason="Only Python fallback available",
    )
    def test_all_backends_agree(self) -> None:
        traj = _problem(2026, t=500, n=8)
        ref = _reference(traj)
        for backend in AVAILABLE_BACKENDS:
            prev = _force(backend)
            try:
                got = winding_numbers(traj)
            finally:
                _reset(prev)
            np.testing.assert_array_equal(
                got,
                ref,
                err_msg=f"{backend} diverged from python reference",
            )
