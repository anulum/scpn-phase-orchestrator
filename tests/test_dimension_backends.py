# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity for fractal-dimension kernels

"""Cross-backend parity for :func:`correlation_integral` and
:func:`kaplan_yorke_dimension`.

Parity tests run only against the **full-pairs** branch of
``correlation_integral`` — the subsampled branch is RNG-driven and
Rust keeps its own in-kernel RNG for API stability, so the only
universally identical output comes from the deterministic
triu-indices pair list. Tolerances:

* Rust / Julia / Go — 1e-12 (shared f64 on integer pair lists).
* Mojo — 1e-9 (subprocess text round-trip).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias, get_type_hints

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _dimension_validation as dimension_validation,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._dimension_go import (
    correlation_integral_go,
    kaplan_yorke_dimension_go,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._dimension_julia import (
    correlation_integral_julia,
    kaplan_yorke_dimension_julia,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._dimension_mojo import (
    _run as run_dimension_mojo,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._dimension_mojo import (
    correlation_integral_mojo,
    kaplan_yorke_dimension_mojo,
)
from scpn_phase_orchestrator.monitor import dimension as dim_mod
from scpn_phase_orchestrator.monitor.dimension import (
    AVAILABLE_BACKENDS,
    correlation_integral,
    kaplan_yorke_dimension,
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

FloatArray: TypeAlias = NDArray[np.float64]

CiBackend = Callable[
    [FloatArray, object, object, FloatArray, FloatArray, FloatArray],
    FloatArray,
]
KyBackend = Callable[[FloatArray], float]


DEFECTIVE_KERNEL = """
import os

def correlation_integral_rust(*arguments):
    return [float(number) for number in os.environ["ANSWER"].split()]

def kaplan_yorke_dimension_rust(spectrum):
    return float(os.environ["ANSWER"])
"""

DEFECTIVE_GO = """
#include <stdlib.h>
static int fill(int count, double *out) {
  char *rest = getenv("ANSWER");
  if (rest[0] == 'r') return 7;
  for (int i = 0; i < count; i++) out[i] = strtod(rest, &rest);
  return 0;
}
int CorrelationIntegral(const double *path, int t, int d, const long long *i,
                        const long long *j, int pairs, const double *radii,
                        int count, double *out) {
  return fill(count, out);
}
int KaplanYorkeDimension(const double *spectrum, int n, double *out) {
  return fill(1, out);
}
"""


def test__dimension_validation_helper_is_directly_linked_to_backend_tests() -> None:
    assert callable(dimension_validation.expected_correlation_integral_backend_output)
    assert callable(dimension_validation.expected_kaplan_yorke_backend_output)
    assert callable(dimension_validation.validate_correlation_integral_backend_inputs)
    assert callable(dimension_validation.validate_correlation_integral_backend_output)
    assert callable(dimension_validation.validate_kaplan_yorke_backend_input)
    assert callable(dimension_validation.validate_kaplan_yorke_backend_output)


def _force(backend: str) -> str:
    prev = dim_mod.ACTIVE_BACKEND
    dim_mod.ACTIVE_BACKEND = backend
    return prev


def _reset(prev: str) -> None:
    dim_mod.ACTIVE_BACKEND = prev


def _reference_ci(
    traj: FloatArray, eps: FloatArray, max_pairs: int = 10_000
) -> FloatArray:
    prev = _force("python")
    try:
        return correlation_integral(traj, eps, max_pairs=max_pairs)
    finally:
        _reset(prev)


def _reference_ky(le: FloatArray) -> float:
    prev = _force("python")
    try:
        return kaplan_yorke_dimension(le)
    finally:
        _reset(prev)


def _trajectory(seed: int, t: int = 40, d: int = 3) -> FloatArray:
    return np.random.default_rng(seed).normal(0.0, 1.0, (t, d))


def _eps(n_k: int = 10) -> FloatArray:
    return np.logspace(-1, 0.5, n_k)


def test_backend_array_contracts_are_parameterised() -> None:
    ci_functions = (
        correlation_integral_go,
        correlation_integral_julia,
        correlation_integral_mojo,
    )
    ky_functions = (
        kaplan_yorke_dimension_go,
        kaplan_yorke_dimension_julia,
        kaplan_yorke_dimension_mojo,
    )
    for fn in ci_functions:
        hints = get_type_hints(fn)
        for key in ("traj_flat", "epsilons", "return"):
            assert_precise_ndarray_hint(hints[key])
            assert "float64" in str(hints[key])
        for key in ("idx_i", "idx_j"):
            assert_precise_ndarray_hint(hints[key])
            assert "int64" in str(hints[key])
    for ky_fn in ky_functions:
        hints = get_type_hints(ky_fn)
        assert_precise_ndarray_hint(hints["lyapunov_exponents"])
        assert "float64" in str(hints["lyapunov_exponents"])


class TestDirectBackendBoundaryContracts:
    @pytest.mark.parametrize(
        "fn",
        [
            correlation_integral_go,
            correlation_integral_julia,
            correlation_integral_mojo,
        ],
    )
    @pytest.mark.parametrize(
        ("traj_flat", "t", "d", "idx_i", "idx_j", "epsilons", "message"),
        [
            (
                np.array([0.0, True], dtype=object),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array([0.1]),
                "traj_flat",
            ),
            (
                np.array([0.0 + 1.0j, 1.0 + 0.0j]),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array([0.1]),
                "traj_flat",
            ),
            (
                np.array([0.0 + 1.0j, 1.0], dtype=object),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array([0.1]),
                "traj_flat",
            ),
            (
                np.array(["not-a-float", "1.0"], dtype=object),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array([0.1]),
                "traj_flat",
            ),
            (
                np.array(["0.0", "1.0"]),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array([0.1]),
                "numeric-string",
            ),
            (
                np.array([0.0, "1.0"], dtype=object),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array([0.1]),
                "numeric-string",
            ),
            (
                np.array([0.0, np.nan]),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array([0.1]),
                "traj_flat",
            ),
            (
                np.array([0.0, 1.0]),
                3,
                1,
                np.array([0]),
                np.array([1]),
                np.array([0.1]),
                "traj_flat length",
            ),
            (
                np.array([0.0, 1.0]),
                np.bool_(True),
                1,
                np.array([0]),
                np.array([1]),
                np.array([0.1]),
                "t",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                0,
                np.array([0]),
                np.array([1]),
                np.array([0.1]),
                "d",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([True], dtype=np.bool_),
                np.array([1]),
                np.array([0.1]),
                "idx_i",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array(["0"]),
                np.array([1]),
                np.array([0.1]),
                "numeric-string",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array(["zero"], dtype=object),
                np.array([1]),
                np.array([0.1]),
                "idx_i",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([[0]]),
                np.array([1]),
                np.array([0.1]),
                "idx_i",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([np.nan]),
                np.array([1]),
                np.array([0.1]),
                "idx_i",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([0.5]),
                np.array([1]),
                np.array([0.1]),
                "idx_i",
            ),
            (
                np.array([], dtype=np.float64),
                0,
                1,
                np.array([0]),
                np.array([], dtype=np.int64),
                np.array([0.1]),
                "idx_i",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([0, 1]),
                np.array([1]),
                np.array([0.1]),
                "same length",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([0]),
                np.array([0]),
                np.array([0.1]),
                "self-pairs",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([0]),
                np.array([2]),
                np.array([0.1]),
                "idx_j",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([0 + 1j], dtype=object),
                np.array([1]),
                np.array([0.1]),
                "idx_i",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array([True], dtype=np.bool_),
                "epsilons",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array(["0.1"]),
                "numeric-string",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array([-0.1]),
                "epsilons",
            ),
            (
                np.array([0.0, 1.0]),
                2,
                1,
                np.array([0]),
                np.array([1]),
                np.array([0.1 + 1.0j], dtype=object),
                "epsilons",
            ),
        ],
    )
    def test_correlation_integral_backend_rejects_invalid_inputs_before_runtime_load(
        self,
        fn: CiBackend,
        traj_flat: FloatArray,
        t: object,
        d: object,
        idx_i: FloatArray,
        idx_j: FloatArray,
        epsilons: FloatArray,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            fn(traj_flat, t, d, idx_i, idx_j, epsilons)

    @pytest.mark.parametrize(
        "fn",
        [
            kaplan_yorke_dimension_go,
            kaplan_yorke_dimension_julia,
            kaplan_yorke_dimension_mojo,
        ],
    )
    @pytest.mark.parametrize(
        "lyapunov_exponents",
        [
            np.array([0.1, np.bool_(False)], dtype=object),
            np.array([0.1 + 0.0j, -0.2 + 1.0j]),
            np.array([0.1 + 0.0j, -0.2], dtype=object),
            np.array(["0.1", "-0.2"]),
            np.array([0.1, "-0.2"], dtype=object),
            np.array([0.1, np.inf]),
            np.array([[0.1, -0.2]]),
        ],
    )
    def test_kaplan_yorke_backend_rejects_invalid_spectrum_before_runtime_load(
        self,
        fn: KyBackend,
        lyapunov_exponents: FloatArray,
    ) -> None:
        with pytest.raises(ValueError, match="lyapunov_exponents"):
            fn(lyapunov_exponents)

    @pytest.mark.parametrize(
        ("values", "match"),
        [
            (np.array([0.0, np.nan]), "finite"),
            (np.array([0.0, np.bool_(True)], dtype=object), "boolean"),
            (np.array([0.0, 0.5 + 0.1j], dtype=np.complex128), "real"),
            (np.array([0.0, 0.5 + 0.1j], dtype=object), "real"),
            (np.array(["0.0", "0.5"]), "numeric-string"),
            (np.array([0.0, 1.2]), "\\[0, 1\\]"),
            (np.array([0.5, 0.4]), "non-decreasing"),
            (np.array([0.0]), "length"),
        ],
    )
    def test_correlation_integral_output_validation_rejects_nonphysical_values(
        self, values: FloatArray, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            dimension_validation.validate_correlation_integral_backend_output(
                values,
                np.array([0.1, 0.2]),
            )

    def test_correlation_integral_output_validation_rejects_boolean_dtype(self) -> None:
        with pytest.raises(ValueError, match="boolean"):
            dimension_validation.validate_correlation_integral_backend_output(
                np.array([False, True], dtype=np.bool_),
                np.array([0.1, 0.2]),
            )

    def test_correlation_integral_output_validation_rejects_exact_divergence(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="exact reference"):
            dimension_validation.validate_correlation_integral_backend_output(
                np.array([0.0, 0.5]),
                np.array([0.1, 0.2]),
                expected=np.array([0.0, 1.0]),
            )

    def test_correlation_integral_output_validation_rejects_expected_shape(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="expected correlation_integral shape"):
            dimension_validation.validate_correlation_integral_backend_output(
                np.array([0.0, 0.5]),
                np.array([0.1, 0.2]),
                expected=np.array([0.0]),
            )

    def test_correlation_integral_input_validation_accepts_empty_zero_t_pairs(
        self,
    ) -> None:
        """Correlation-integral validation accepts empty pairs for zero samples."""
        traj, t, d, idx_i, idx_j, epsilons = (
            dimension_validation.validate_correlation_integral_backend_inputs(
                np.array([], dtype=np.float64),
                0,
                1,
                np.array([], dtype=np.int64),
                np.array([], dtype=np.int64),
                np.array([0.1], dtype=np.float64),
            )
        )

        assert traj.size == 0
        assert t == 0
        assert d == 1
        assert idx_i.dtype == np.int64
        assert idx_i.size == 0
        assert idx_j.dtype == np.int64
        assert idx_j.size == 0
        assert np.array_equal(epsilons, np.array([0.1], dtype=np.float64))

    @pytest.mark.parametrize(
        ("value", "match"),
        [
            (np.bool_(True), "boolean"),
            (1.0 + 0.1j, "real"),
            (np.array(1.0 + 0.1j, dtype=object), "real"),
            ("1.0", "numeric-string"),
            (np.array("1.0"), "numeric-string"),
            ("not-a-dimension", "finite real scalar"),
            (np.inf, "finite"),
            (-0.5, "\\[0, spectrum length\\]"),
            (4.5, "\\[0, spectrum length\\]"),
        ],
    )
    def test_kaplan_yorke_output_validation_rejects_nonphysical_values(
        self, value: object, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            dimension_validation.validate_kaplan_yorke_backend_output(
                value,
                np.array([0.2, 0.0, -0.5]),
            )

    @pytest.mark.parametrize(
        ("expected", "match"),
        [
            (np.array(1.0 + 0.1j, dtype=object), "expected.*real"),
            ("1.0", "expected.*numeric-string"),
            ("not-a-dimension", "expected.*finite real scalar"),
            (np.inf, "expected.*finite"),
        ],
    )
    def test_kaplan_yorke_output_validation_rejects_invalid_expected_value(
        self, expected: object, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            dimension_validation.validate_kaplan_yorke_backend_output(
                1.2,
                np.array([0.2, 0.0, -0.5]),
                expected=expected,
            )

    def test_kaplan_yorke_output_validation_rejects_exact_divergence(self) -> None:
        with pytest.raises(ValueError, match="exact reference"):
            dimension_validation.validate_kaplan_yorke_backend_output(
                1.0,
                np.array([0.5, 0.1, -0.2, -0.5]),
                expected=3.2,
            )

    def test_exact_reference_helpers_cover_degenerate_dimension_cases(self) -> None:
        empty_pairs = dimension_validation.expected_correlation_integral_backend_output(
            np.array([], dtype=np.float64),
            0,
            1,
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([0.1, 0.2], dtype=np.float64),
        )
        assert np.array_equal(empty_pairs, np.zeros(2, dtype=np.float64))
        assert dimension_validation.expected_kaplan_yorke_backend_output(
            np.array([], dtype=np.float64)
        ) == pytest.approx(0.0)
        assert dimension_validation.expected_kaplan_yorke_backend_output(
            np.array([-0.1, -0.2], dtype=np.float64)
        ) == pytest.approx(0.0)
        assert dimension_validation.expected_kaplan_yorke_backend_output(
            np.array([0.3, 0.1], dtype=np.float64)
        ) == pytest.approx(2.0)


@unix_files
class TestDefectiveNativeFiles:
    """Every adapter refuses what a broken native file answers.

    The only pair of the path lies 0.05 apart, so that one of three radii is too
    small. The spectrum sums to 0.4 before its last exponent, -0.5.
    """

    ADAPTERS = "experimental.accelerators.monitor._dimension_"
    WRONG_COUNT = "correlation_integral backend output must match exact reference"
    WRONG_DIMENSION = "kaplan_yorke_dimension backend output must match exact reference"
    SPECTRUM: list[object] = [0.5, 0.1, -0.2, -0.5]

    def _count(self, answer: str, owner: str) -> Call:
        function = f"{self.ADAPTERS}{owner}:correlation_integral_{owner}"
        radii: list[object] = [0.01, 0.1, 0.2]
        return Call(answer, function, [[0.0, 0.05], 2, 1, [0], [1], radii])

    def _dimension(self, answer: str, owner: str) -> Call:
        function = f"{self.ADAPTERS}{owner}:kaplan_yorke_dimension_{owner}"
        return Call(answer, function, [self.SPECTRUM])

    def _check_values(self, root: Path, owner: str, separator: str) -> None:
        count, *wrong_counts, dimension, wrong, too_large, endless = outcomes(
            root,
            [
                *(
                    self._count(answer.replace(" ", separator), owner)
                    for answer in ("0 1 1", "0 0 1", "0 1 0.5", "0 1 2")
                ),
                *(self._dimension(a, owner) for a in ("3.8", "1.0", "5.0", "inf")),
            ],
        )

        assert count == [0.0, 1.0, 1.0]
        assert wrong_counts == [
            self.WRONG_COUNT,
            "correlation_integral must be non-decreasing in epsilon",
            "correlation_integral values must lie in [0, 1]",
        ]
        assert dimension == pytest.approx(3.8, abs=1e-12)
        assert [wrong, too_large, endless] == [
            self.WRONG_DIMENSION,
            "kaplan_yorke_dimension must lie in [0, spectrum length]",
            "kaplan_yorke_dimension must be finite",
        ]

    def test_go_library(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libdimension.so", DEFECTIVE_GO)

        self._check_values(root, "go", " ")
        assert outcomes(
            root, [self._count("refusal", "go"), self._dimension("refusal", "go")]
        ) == ["Go CorrelationIntegral rc=7", "Go KaplanYorkeDimension rc=7"]

    def test_go_library_without_the_functions(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libdimension.so", "int unrelated;")

        assert outcomes(root, [self._dimension("3.8", "go")]) == [
            "Go dimension library lacks required CI/KY exports"
        ]

    def _public(self, answer: str, owner: str) -> Call:
        path: list[object] = [[0.0], [0.05]]
        options: dict[str, object] = {"max_pairs": 10, "backend": owner}
        function = "monitor.dimension:correlation_integral"
        return Call(answer, function, [path, [0.1]], options)

    def _public_dimension(self, answer: str, owner: str) -> Call:
        function = "monitor.dimension:kaplan_yorke_dimension"
        return Call(answer, function, [self.SPECTRUM], {"backend": owner})

    def test_go_library_behind_the_public_functions(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libdimension.so", DEFECTIVE_GO)

        assert outcomes(
            root, [self._public("0", "go"), self._public_dimension("1", "go")]
        ) == [self.WRONG_COUNT, self.WRONG_DIMENSION]

    def test_kernel_behind_the_public_functions(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(root, DEFECTIVE_KERNEL)

        count, wrong_count, dimension, wrong_dimension = outcomes(
            root,
            [
                *(self._public(answer, "rust") for answer in ("1", "0")),
                *(self._public_dimension(answer, "rust") for answer in ("3.8", "1")),
            ],
        )

        assert count == [1.0]
        assert wrong_count == (
            "correlation integral backend output diverged from exact reference"
        )
        assert dimension == pytest.approx(3.8, abs=1e-12)
        assert wrong_dimension == (
            "kaplan_yorke_dimension backend output diverged from exact reference"
        )

    def test_mojo_program(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_program(root / "mojo" / "dimension_mojo")

        self._check_values(root, "mojo", "\n")
        assert outcomes(
            root,
            [
                self._dimension("refusal", "mojo"),
                self._dimension("", "mojo"),
                self._dimension("3.8\n3.8\n", "mojo"),
                self._count("0\n\n1\n1\n", "mojo"),
                self._dimension("none", "mojo"),
            ],
        ) == [
            "Mojo dimension returned exit 1: no memory",
            "Mojo KY must emit exactly 1 scalar line(s), got 0",
            "Mojo KY must emit exactly 1 scalar line(s), got 2",
            "Mojo CI must emit exactly 3 scalar line(s), got 4",
            "Mojo KY emitted a non-scalar dimension value: 'none'",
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
    def test_ci_full_pairs(self, t: int, seed: int) -> None:
        traj = _trajectory(seed, t=t)
        eps = _eps()
        ref = _reference_ci(traj, eps)
        prev = _force("rust")
        try:
            got = correlation_integral(traj, eps, max_pairs=10_000)
        finally:
            _reset(prev)
        np.testing.assert_allclose(got, ref, atol=1e-12)

    def test_ky(self) -> None:
        le = np.array([0.5, 0.1, -0.2, -0.5, -0.9])
        ref = _reference_ky(le)
        prev = _force("rust")
        try:
            got = kaplan_yorke_dimension(le)
        finally:
            _reset(prev)
        assert abs(got - ref) < 1e-12


class TestJuliaParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "julia" not in AVAILABLE_BACKENDS:
            pytest.skip("Julia backend not available")

    @pytest.mark.parametrize("seed", [0, 42])
    def test_ci_full_pairs(self, seed: int) -> None:
        traj = _trajectory(seed)
        eps = _eps()
        ref = _reference_ci(traj, eps)
        prev = _force("julia")
        try:
            got = correlation_integral(traj, eps, max_pairs=10_000)
        finally:
            _reset(prev)
        np.testing.assert_allclose(got, ref, atol=1e-12)

    def test_ky(self) -> None:
        le = np.array([0.3, 0.0, -0.1, -0.8])
        ref = _reference_ky(le)
        prev = _force("julia")
        try:
            got = kaplan_yorke_dimension(le)
        finally:
            _reset(prev)
        assert abs(got - ref) < 1e-12


class TestGoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "go" not in AVAILABLE_BACKENDS:
            pytest.skip("Go backend not built")

    @given(
        t=st.integers(min_value=5, max_value=40),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=6,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_ci_full_pairs(self, t: int, seed: int) -> None:
        traj = _trajectory(seed, t=t)
        eps = _eps()
        ref = _reference_ci(traj, eps)
        prev = _force("go")
        try:
            got = correlation_integral(traj, eps, max_pairs=10_000)
        finally:
            _reset(prev)
        np.testing.assert_allclose(got, ref, atol=1e-12)

    def test_ky(self) -> None:
        le = np.array([0.7, 0.0, -1.2])
        ref = _reference_ky(le)
        prev = _force("go")
        try:
            got = kaplan_yorke_dimension(le)
        finally:
            _reset(prev)
        assert abs(got - ref) < 1e-12


class TestMojoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "mojo" not in AVAILABLE_BACKENDS:
            pytest.skip("Mojo backend not built")

    @pytest.mark.parametrize("seed", [0, 77])
    def test_ci_full_pairs(self, seed: int) -> None:
        traj = _trajectory(seed, t=20)
        eps = _eps(n_k=6)
        ref = _reference_ci(traj, eps)
        prev = _force("mojo")
        try:
            got = correlation_integral(traj, eps, max_pairs=10_000)
        finally:
            _reset(prev)
        np.testing.assert_allclose(got, ref, atol=1e-9)

    def test_ky(self) -> None:
        le = np.array([0.25, 0.05, -0.4])
        ref = _reference_ky(le)
        prev = _force("mojo")
        try:
            got = kaplan_yorke_dimension(le)
        finally:
            _reset(prev)
        assert abs(got - ref) < 1e-9


class TestCrossBackendConsistency:
    @pytest.mark.skipif(
        len(AVAILABLE_BACKENDS) < 2,
        reason="Only Python fallback available",
    )
    def test_all_backends_agree(self) -> None:
        traj = _trajectory(2026, t=30)
        eps = _eps()
        le = np.array([0.4, 0.1, -0.2, -0.5])
        ref_ci = _reference_ci(traj, eps)
        ref_ky = _reference_ky(le)
        tolerances = {
            "rust": 1e-12,
            "julia": 1e-12,
            "go": 1e-12,
            "mojo": 1e-9,
            "python": 0.0,
        }
        for backend in AVAILABLE_BACKENDS:
            prev = _force(backend)
            try:
                got_ci = correlation_integral(traj, eps, max_pairs=10_000)
                got_ky = kaplan_yorke_dimension(le)
            finally:
                _reset(prev)
            np.testing.assert_allclose(
                got_ci,
                ref_ci,
                atol=tolerances[backend],
                err_msg=f"{backend} CI diverged from python",
            )
            assert abs(got_ky - ref_ky) <= tolerances[backend], (
                f"{backend} KY diverged: {got_ky} vs {ref_ky}"
            )


def test_go_rejects_unrepresentable_counts_without_large_allocation() -> None:
    """Refuse C-int metadata and virtual spectra before native execution/copying."""
    maximum = int(np.iinfo(np.int32).max)
    with pytest.raises(ValueError, match="counts must fit"):
        correlation_integral_go(
            np.array([]),
            0,
            maximum + 1,
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([1.0]),
        )
    virtual = np.broadcast_to(np.array([0.0]), (maximum + 1,))
    assert virtual.strides == (0,)
    with pytest.raises(ValueError, match="spectrum length must fit"):
        kaplan_yorke_dimension_go(virtual)


@pytest.mark.native_runtime
@pytest.mark.parametrize(
    "fn",
    [correlation_integral_go, correlation_integral_julia, correlation_integral_mojo],
)
def test_direct_integral_accepts_integral_real_pairs_and_refuses_unsorted_radii(
    fn: CiBackend,
) -> None:
    """Direct adapters admit integral indices and require ordered radius metadata."""
    values = np.array([0.0, 1.0])
    first, second = np.array([0.0]), np.array([1.0])
    np.testing.assert_array_equal(
        fn(values, 2, 1, first, second, np.array([1.0, 2.0])), [0.0, 1.0]
    )
    with pytest.raises(ValueError, match="sorted|non-decreasing"):
        fn(values, 2, 1, first, second, np.array([2.0, 1.0]))
    np.testing.assert_array_equal(first, [0.0])
    np.testing.assert_array_equal(second, [1.0])


def test_standalone_output_contracts_accept_physical_values_without_reference() -> None:
    """Optional-reference validators still enforce physical shape and bounds."""
    values = dimension_validation.validate_correlation_integral_backend_output(
        np.array([0.0, 1.0]), np.array([0.0, 2.0])
    )
    np.testing.assert_array_equal(values, [0.0, 1.0])
    assert (
        dimension_validation.validate_kaplan_yorke_backend_output(
            1.5, np.array([1.0, -2.0])
        )
        == 1.5
    )


@pytest.mark.native_runtime
def test_mojo_adapter_propagates_actual_process_refusal() -> None:
    """An actual malformed protocol request exits nonzero through the adapter."""
    with pytest.raises(ValueError, match="Mojo dimension returned exit"):
        run_dimension_mojo("KY 1 nan\n", expected_count=1, label="KY")
