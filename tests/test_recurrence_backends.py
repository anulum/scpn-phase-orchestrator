# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity for recurrence kernels

"""Cross-backend parity for :func:`recurrence_matrix` and
:func:`cross_recurrence_matrix`.

Outputs are booleans — tolerance is exact array equality. Both
``euclidean`` and ``angular`` metric branches are exercised.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import get_type_hints

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _recurrence_go,
    _recurrence_julia,
    _recurrence_mojo,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _recurrence_validation as recurrence_validation,
)
from scpn_phase_orchestrator.monitor import recurrence as r_mod
from scpn_phase_orchestrator.monitor.recurrence import (
    AVAILABLE_BACKENDS,
    cross_recurrence_matrix,
    recurrence_matrix,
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
from tests.typing_contracts import assert_precise_ndarray_hint

RmBackend = Callable[[np.ndarray, object, object, object, object], np.ndarray]
CrossBackend = Callable[
    [np.ndarray, np.ndarray, object, object, object, object],
    np.ndarray,
]

cross_recurrence_matrix_go = _recurrence_go.cross_recurrence_matrix_go
cross_recurrence_matrix_julia = _recurrence_julia.cross_recurrence_matrix_julia
cross_recurrence_matrix_mojo = _recurrence_mojo.cross_recurrence_matrix_mojo
recurrence_matrix_go = _recurrence_go.recurrence_matrix_go
recurrence_matrix_julia = _recurrence_julia.recurrence_matrix_julia
recurrence_matrix_mojo = _recurrence_mojo.recurrence_matrix_mojo


DEFECTIVE_KERNEL = """
import os

def recurrence_matrix_rust(*arguments):
    return [int(digit) for digit in os.environ["ANSWER"]]

cross_recurrence_matrix_rust = recurrence_matrix_rust
"""

DEFECTIVE_GO = """
#include <stdlib.h>
static int fill(int t, unsigned char *out) {
  const char *answer = getenv("ANSWER");
  if (answer[0] == 'r') return 7;
  for (int i = 0; i < t * t; i++) out[i] = answer[i] - '0';
  return 0;
}
int RecurrenceMatrix(const double *a, int t, int d, double epsilon, int angular,
                     unsigned char *out) {
  return fill(t, out);
}
int CrossRecurrenceMatrix(const double *a, const double *b, int t, int d,
                          double epsilon, int angular, unsigned char *out) {
  return fill(t, out);
}
"""


def test__recurrence_validation_helper_is_directly_linked_to_backend_tests() -> None:
    assert callable(recurrence_validation.expected_recurrence_backend_output)
    assert callable(recurrence_validation.validate_recurrence_backend_inputs)
    assert callable(recurrence_validation.validate_cross_recurrence_backend_inputs)
    assert callable(recurrence_validation.validate_recurrence_backend_output)


def _force(backend: str) -> str:
    prev = r_mod.ACTIVE_BACKEND
    r_mod.ACTIVE_BACKEND = backend
    return prev


def _reset(prev: str) -> None:
    r_mod.ACTIVE_BACKEND = prev


def _reference_rm(
    traj: np.ndarray,
    epsilon: float,
    metric: str = "euclidean",
) -> np.ndarray:
    prev = _force("python")
    try:
        return recurrence_matrix(traj, epsilon, metric)
    finally:
        _reset(prev)


def _reference_cross(
    a: np.ndarray,
    b: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    prev = _force("python")
    try:
        return cross_recurrence_matrix(a, b, epsilon)
    finally:
        _reset(prev)


def _trajectory(seed: int, t: int = 30, d: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 1, (t, d))


def test_backend_array_contracts_are_parameterised() -> None:
    functions = (
        recurrence_matrix_go,
        cross_recurrence_matrix_go,
        recurrence_matrix_julia,
        cross_recurrence_matrix_julia,
        recurrence_matrix_mojo,
        cross_recurrence_matrix_mojo,
    )
    for fn in functions:
        hints = get_type_hints(fn)
        checked_hints = [hints["return"]]
        checked_hints.extend(
            value
            for key, value in hints.items()
            if key in {"traj_flat", "traj_a_flat", "traj_b_flat"}
        )
        for hint in checked_hints:
            assert_precise_ndarray_hint(hint)
        float_hint = (
            hints["traj_flat"] if "traj_flat" in hints else hints["traj_a_flat"]
        )
        assert "float64" in str(float_hint)
        assert "uint8" in str(hints["return"])


class TestDirectBackendBoundaryContracts:
    @pytest.mark.parametrize(
        "fn",
        [
            recurrence_matrix_go,
            recurrence_matrix_julia,
            recurrence_matrix_mojo,
        ],
    )
    @pytest.mark.parametrize(
        ("traj_flat", "t", "d", "epsilon", "angular", "message"),
        [
            (np.array([0.0, True], dtype=object), 2, 1, 0.5, False, "traj_flat"),
            (np.array(["0.0", "1.0"], dtype=str), 2, 1, 0.5, False, "numeric-string"),
            (
                np.array([0.0, "1.0"], dtype=object),
                2,
                1,
                0.5,
                False,
                "numeric-string",
            ),
            (np.array([0.0 + 1.0j, 1.0 + 0.0j]), 2, 1, 0.5, False, "traj_flat"),
            (np.array([0.0, np.inf]), 2, 1, 0.5, False, "traj_flat"),
            (np.array([[0.0, 1.0]]), 2, 1, 0.5, False, "traj_flat"),
            (np.array([0.0, 1.0]), 3, 1, 0.5, False, "traj_flat"),
            (np.array([0.0, 1.0]), np.bool_(True), 1, 0.5, False, "t"),
            (np.array([0.0, 1.0]), 2, 0, 0.5, False, "d"),
            (np.array([0.0, 1.0]), 2, 1, np.nan, False, "epsilon"),
            (np.array([0.0, 1.0]), 2, 1, -0.1, False, "epsilon"),
            (np.array([0.0, 1.0]), 2, 1, 0.5, 1, "angular"),
        ],
    )
    def test_recurrence_backend_rejects_invalid_inputs_before_runtime_load(
        self,
        fn: RmBackend,
        traj_flat: np.ndarray,
        t: object,
        d: object,
        epsilon: object,
        angular: object,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            fn(traj_flat, t, d, epsilon, angular)

    @pytest.mark.parametrize(
        "fn",
        [
            cross_recurrence_matrix_go,
            cross_recurrence_matrix_julia,
            cross_recurrence_matrix_mojo,
        ],
    )
    @pytest.mark.parametrize(
        ("traj_a", "traj_b", "t", "d", "epsilon", "angular", "message"),
        [
            (
                np.array([0.0, 1.0]),
                np.array([0.0, np.bool_(True)], dtype=object),
                2,
                1,
                0.5,
                False,
                "traj_b_flat",
            ),
            (
                np.array([0.0, 1.0]),
                np.array(["0.0", "1.0"], dtype=str),
                2,
                1,
                0.5,
                False,
                "numeric-string",
            ),
            (
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0j]),
                2,
                1,
                0.5,
                False,
                "traj_b_flat",
            ),
            (
                np.array([0.0, 1.0]),
                np.array([0.0]),
                2,
                1,
                0.5,
                False,
                "traj_b_flat",
            ),
            (
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0]),
                2,
                1,
                np.bool_(False),
                False,
                "epsilon",
            ),
        ],
    )
    def test_cross_recurrence_backend_rejects_invalid_inputs_before_runtime_load(
        self,
        fn: CrossBackend,
        traj_a: np.ndarray,
        traj_b: np.ndarray,
        t: object,
        d: object,
        epsilon: object,
        angular: object,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            fn(traj_a, traj_b, t, d, epsilon, angular)

    @pytest.mark.parametrize(
        ("value", "name", "match"),
        [
            (np.array([0, 1, 1]), "recurrence_matrix", "size"),
            (np.array([0, 1, 2, 1]), "recurrence_matrix", "0/1"),
            (np.array([1, np.inf, 0, 1]), "recurrence_matrix", "finite"),
            (
                np.array(["1", "0", "0", "1"], dtype=str),
                "recurrence_matrix",
                "numeric-string",
            ),
            (np.array([0, 1, 1, 1]), "recurrence_matrix", "true diagonal"),
            (np.array([1, 1, 0, 1]), "recurrence_matrix", "symmetric"),
            (np.array([0, 1, 2, 1]), "cross_recurrence_matrix", "0/1"),
        ],
    )
    def test_output_validation_rejects_nonphysical_recurrence_values(
        self, value: np.ndarray, name: str, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            recurrence_validation.validate_recurrence_backend_output(
                value,
                t=2,
                name=name,
            )

    def test_output_validation_rejects_numeric_string_expected(self) -> None:
        with pytest.raises(ValueError, match="expected output .*numeric-string"):
            recurrence_validation.validate_recurrence_backend_output(
                np.array([1, 0, 0, 1], dtype=np.uint8),
                t=2,
                name="recurrence_matrix",
                expected=np.array(["1", "0", "0", "1"], dtype=str),
            )

    def test_output_validation_rejects_exact_threshold_divergence(self) -> None:
        traj = np.array([0.0, 2.0, 5.0], dtype=np.float64)
        expected = recurrence_validation.expected_recurrence_backend_output(
            traj,
            traj,
            t=3,
            d=1,
            epsilon=0.5,
            angular=False,
        )
        symmetric_wrong = np.ones((3, 3), dtype=np.uint8)

        with pytest.raises(ValueError, match="exact recurrence threshold"):
            recurrence_validation.validate_recurrence_backend_output(
                symmetric_wrong,
                t=3,
                name="recurrence_matrix",
                expected=expected,
            )

    def test_cross_output_validation_rejects_exact_threshold_divergence(self) -> None:
        traj_a = np.array([0.0, 2.0], dtype=np.float64)
        traj_b = np.array([0.0, 3.0], dtype=np.float64)
        expected = recurrence_validation.expected_recurrence_backend_output(
            traj_a,
            traj_b,
            t=2,
            d=1,
            epsilon=0.5,
            angular=False,
        )
        binary_wrong = np.array([1, 1, 0, 1], dtype=np.uint8)

        with pytest.raises(ValueError, match="exact recurrence threshold"):
            recurrence_validation.validate_recurrence_backend_output(
                binary_wrong,
                t=2,
                name="cross_recurrence_matrix",
                expected=expected,
            )


@unix_files
class TestDefectiveNativeFiles:
    """Every adapter refuses what a broken native file answers.

    The states 0 and 2 recur only with themselves; of the states 0 and 3 only the
    first lies near a state of the first path.
    """

    ADAPTERS = "experimental.accelerators.monitor._recurrence_"
    WRONG = "exact recurrence threshold"

    def _matrix(self, answer: str, owner: str) -> Call:
        function = f"{self.ADAPTERS}{owner}:recurrence_matrix_{owner}"
        return Call(answer, function, [[0.0, 2.0], 2, 1, 0.5, False])

    def _cross(self, answer: str, owner: str) -> Call:
        function = f"{self.ADAPTERS}{owner}:cross_recurrence_matrix_{owner}"
        return Call(answer, function, [[0.0, 2.0], [0.0, 3.0], 2, 1, 0.5, False])

    def _check_values(self, root: Path, owner: str, separator: str = "") -> None:
        right, one_sided, all_near, right_cross, two, wrong_cross = outcomes(
            root,
            [
                *(self._matrix(separator.join(a), owner) for a in ("1001", "1101")),
                self._matrix(separator.join("1111"), owner),
                *(self._cross(separator.join(a), owner) for a in ("1000", "1200")),
                self._cross(separator.join("1101"), owner),
            ],
        )

        assert np.array_equal(np.ravel(np.asarray(right)), [1, 0, 0, 1])
        assert np.array_equal(np.ravel(np.asarray(right_cross)), [1, 0, 0, 0])
        assert "symmetric" in str(one_sided)
        assert "0/1" in str(two)
        assert self.WRONG in str(all_near)
        assert self.WRONG in str(wrong_cross)

    def test_go_library(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "librecurrence.so", DEFECTIVE_GO)

        self._check_values(root, "go")
        assert outcomes(
            root, [self._matrix("refusal", "go"), self._cross("refusal", "go")]
        ) == ["Go RecurrenceMatrix rc=7", "Go CrossRecurrenceMatrix rc=7"]

    def test_go_library_behind_the_public_functions(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "librecurrence.so", DEFECTIVE_GO)
        owner = {"backend": "go"}

        wrong, wrong_cross = outcomes(
            root,
            [
                Call(
                    "1111",
                    "monitor.recurrence:recurrence_matrix",
                    [[0.0, 2.0], 0.5],
                    owner,
                ),
                Call(
                    "1101",
                    "monitor.recurrence:cross_recurrence_matrix",
                    [[0.0, 2.0], [0.0, 3.0], 0.5],
                    owner,
                ),
            ],
        )

        assert self.WRONG in str(wrong)
        assert self.WRONG in str(wrong_cross)

    @pytest.mark.parametrize(
        ("name", "paths", "answer", "wrong"),
        [
            ("recurrence_matrix", [[0.0, 2.0]], "1001", "1111"),
            ("cross_recurrence_matrix", [[0.0, 2.0], [0.0, 3.0]], "1000", "1101"),
        ],
    )
    def test_kernel_behind_the_public_functions(
        self, tmp_path: Path, name: str, paths: list[object], answer: str, wrong: str
    ) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(root, DEFECTIVE_KERNEL)

        right, refused = outcomes(
            root,
            [
                Call(
                    a, f"monitor.recurrence:{name}", [*paths, 0.5], {"backend": "rust"}
                )
                for a in (answer, wrong)
            ],
        )

        assert np.array_equal(np.ravel(np.asarray(right)), [int(a) for a in answer])
        assert refused == f"{name} backend output must match {self.WRONG}"

    def test_mojo_program(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_program(root / "mojo" / "recurrence_mojo")

        self._check_values(root, "mojo", "\n")
        assert outcomes(
            root,
            [
                self._matrix("refusal", "mojo"),
                self._matrix("", "mojo"),
                self._matrix("1\n0\n0\n1\n1\n", "mojo"),
                self._cross("1\n\n0\n0\n1\n", "mojo"),
                self._matrix("1\nnone\n0\n1\n", "mojo"),
            ],
        ) == [
            "Mojo recurrence returned exit 1: no memory",
            "Mojo REC must emit exactly 4 integer line(s), got 0",
            "Mojo REC must emit exactly 4 integer line(s), got 5",
            "Mojo CROSS must emit exactly 4 integer line(s), got 5",
            "Mojo REC emitted a non-integer recurrence value: 'none'",
        ]


class TestRustParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "rust" not in AVAILABLE_BACKENDS:
            pytest.skip("Rust backend not built")

    @given(
        t=st.integers(min_value=5, max_value=40),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=8,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_rm_euclidean(self, t: int, seed: int) -> None:
        traj = _trajectory(seed, t=t)
        ref = _reference_rm(traj, 0.8)
        prev = _force("rust")
        try:
            got = recurrence_matrix(traj, 0.8)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)

    def test_rm_angular(self) -> None:
        traj = _trajectory(3, t=20, d=2)
        ref = _reference_rm(traj, 0.5, metric="angular")
        prev = _force("rust")
        try:
            got = recurrence_matrix(traj, 0.5, metric="angular")
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)

    def test_cross(self) -> None:
        a = _trajectory(7, t=25)
        b = _trajectory(11, t=25)
        ref = _reference_cross(a, b, 1.0)
        prev = _force("rust")
        try:
            got = cross_recurrence_matrix(a, b, 1.0)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)


class TestJuliaParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "julia" not in AVAILABLE_BACKENDS:
            pytest.skip("Julia backend not available")

    @pytest.mark.parametrize("seed", [0, 42])
    def test_rm(self, seed: int) -> None:
        traj = _trajectory(seed)
        ref = _reference_rm(traj, 0.8)
        prev = _force("julia")
        try:
            got = recurrence_matrix(traj, 0.8)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)

    def test_angular(self) -> None:
        traj = _trajectory(3, t=20, d=2)
        ref = _reference_rm(traj, 0.5, metric="angular")
        prev = _force("julia")
        try:
            got = recurrence_matrix(traj, 0.5, metric="angular")
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)


class TestGoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "go" not in AVAILABLE_BACKENDS:
            pytest.skip("Go backend not built")

    @given(
        t=st.integers(min_value=5, max_value=35),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=6,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_rm_euclidean(self, t: int, seed: int) -> None:
        traj = _trajectory(seed, t=t)
        ref = _reference_rm(traj, 0.8)
        prev = _force("go")
        try:
            got = recurrence_matrix(traj, 0.8)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)

    def test_cross(self) -> None:
        a = _trajectory(2, t=20)
        b = _trajectory(3, t=20)
        ref = _reference_cross(a, b, 1.0)
        prev = _force("go")
        try:
            got = cross_recurrence_matrix(a, b, 1.0)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)


class TestMojoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "mojo" not in AVAILABLE_BACKENDS:
            pytest.skip("Mojo backend not built")

    @pytest.mark.parametrize("seed", [0, 77])
    def test_rm(self, seed: int) -> None:
        traj = _trajectory(seed, t=15)
        ref = _reference_rm(traj, 0.8)
        prev = _force("mojo")
        try:
            got = recurrence_matrix(traj, 0.8)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(got, ref)


class TestCrossBackendConsistency:
    @pytest.mark.skipif(
        len(AVAILABLE_BACKENDS) < 2,
        reason="Only Python fallback available",
    )
    def test_all_backends_agree_rm(self) -> None:
        traj = _trajectory(2026, t=30)
        ref = _reference_rm(traj, 1.0)
        for backend in AVAILABLE_BACKENDS:
            prev = _force(backend)
            try:
                got = recurrence_matrix(traj, 1.0)
            finally:
                _reset(prev)
            np.testing.assert_array_equal(
                got,
                ref,
                err_msg=f"{backend} RM diverged from python",
            )

    @pytest.mark.skipif(
        len(AVAILABLE_BACKENDS) < 2,
        reason="Only Python fallback available",
    )
    def test_all_backends_agree_cross(self) -> None:
        a = _trajectory(2026, t=24)
        b = _trajectory(1337, t=24)
        ref = _reference_cross(a, b, 1.0)
        for backend in AVAILABLE_BACKENDS:
            prev = _force(backend)
            try:
                got = cross_recurrence_matrix(a, b, 1.0)
            finally:
                _reset(prev)
            np.testing.assert_array_equal(
                got,
                ref,
                err_msg=f"{backend} CROSS diverged from python",
            )
