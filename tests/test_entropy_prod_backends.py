# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity for entropy production rate

"""Cross-backend parity for :func:`entropy_production_rate`.

All backends must agree with the Python reference on the same input.
Tolerances:

* Rust / Julia / Go — 1e-12 (shared f64).
* Mojo — 1e-9 (subprocess text round-trip; empirically 1e-19).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import get_type_hints

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _entropy_prod_go,
    _entropy_prod_julia,
    _entropy_prod_mojo,
    _entropy_prod_validation,
)
from scpn_phase_orchestrator.monitor import entropy_prod as ep_mod
from scpn_phase_orchestrator.monitor.entropy_prod import (
    AVAILABLE_BACKENDS,
    entropy_production_rate,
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

entropy_production_rate_go = _entropy_prod_go.entropy_production_rate_go
entropy_production_rate_julia = _entropy_prod_julia.entropy_production_rate_julia
entropy_production_rate_mojo = _entropy_prod_mojo.entropy_production_rate_mojo

TWO_PI = 2.0 * np.pi


DEFECTIVE_KERNEL = """
import os

def entropy_production_rate(*arguments):
    if os.environ["ANSWER"] == "refusal":
        raise RuntimeError("no memory")
    return float(os.environ["ANSWER"])
"""

DEFECTIVE_GO = """
#include <stdlib.h>
int EntropyProductionRate(const double *phases, const double *omegas,
                          const double *knm, int n, double alpha, double dt,
                          double *out) {
  const char *answer = getenv("ANSWER");
  if (answer[0] == 'r') return 7;
  *out = atof(answer);
  return 0;
}
"""


def _force(backend: str) -> str:
    prev = ep_mod.ACTIVE_BACKEND
    ep_mod.ACTIVE_BACKEND = backend
    return prev


def _reset(prev: str) -> None:
    ep_mod.ACTIVE_BACKEND = prev


def _reference(
    phases: NDArray[np.float64],
    omegas: NDArray[np.float64],
    knm: NDArray[np.float64],
    alpha: float,
    dt: float,
) -> float:
    prev = _force("python")
    try:
        return entropy_production_rate(phases, omegas, knm, alpha, dt)
    finally:
        _reset(prev)


def _problem(
    seed: int, n: int = 6
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, TWO_PI, size=n)
    omegas = rng.normal(0.0, 0.2, size=n)
    knm = rng.uniform(0.3, 0.9, size=(n, n))
    np.fill_diagonal(knm, 0.0)
    return phases, omegas, knm


def test__entropy_prod_validation_rejects_boolean_alias_inputs() -> None:
    assert callable(_entropy_prod_validation.validate_entropy_prod_backend_output)
    with pytest.raises(ValueError, match="knm must not contain boolean values"):
        _entropy_prod_validation.validate_entropy_prod_backend_inputs(
            np.zeros(2),
            np.ones(2),
            np.array([[0.0, True], [0.0, 0.0]], dtype=object),
            1.0,
            0.01,
        )


def test__entropy_prod_validation_rejects_complex_inputs() -> None:
    with pytest.raises(ValueError, match="phases must contain real-valued samples"):
        _entropy_prod_validation.validate_entropy_prod_backend_inputs(
            np.array([0.0 + 1.0j, 1.0 + 0.0j]),
            np.zeros(2),
            np.zeros((2, 2)),
            1.0,
            0.01,
        )

    with pytest.raises(ValueError, match="knm must contain real-valued couplings"):
        _entropy_prod_validation.validate_entropy_prod_backend_inputs(
            np.zeros(2),
            np.zeros(2),
            np.array([[0.0 + 0.0j, 1.0 + 1.0j], [1.0, 0.0]]),
            1.0,
            0.01,
        )


@pytest.mark.parametrize(
    ("field", "bad_value", "match"),
    [
        (
            "phases",
            np.asarray([complex(0.0, 0.0), 1.0], dtype=object),
            "phases must contain real-valued samples",
        ),
        (
            "omegas",
            np.asarray([0.0, complex(1.0, 0.0)], dtype=object),
            "omegas must contain real-valued samples",
        ),
        (
            "knm",
            np.asarray(
                [[0.0, complex(0.5, 0.0)], [0.5, 0.0]],
                dtype=object,
            ),
            "knm must contain real-valued couplings",
        ),
    ],
)
def test__entropy_prod_validation_rejects_object_complex_alias_inputs(
    field: str,
    bad_value: np.ndarray,
    match: str,
) -> None:
    values = {
        "phases": np.zeros(2, dtype=np.float64),
        "omegas": np.ones(2, dtype=np.float64),
        "knm": np.zeros((2, 2), dtype=np.float64),
    }
    values[field] = bad_value

    with pytest.raises(ValueError, match=match):
        _entropy_prod_validation.validate_entropy_prod_backend_inputs(
            values["phases"],
            values["omegas"],
            values["knm"],
            1.0,
            0.01,
        )


@pytest.mark.parametrize(
    ("field", "bad_value", "match"),
    [
        ("alpha", np.asarray(complex(1.0, 0.0), dtype=object), "alpha.*real"),
        ("dt", np.asarray(complex(0.01, 0.0), dtype=object), "dt.*real"),
    ],
)
def test__entropy_prod_validation_rejects_object_complex_scalar_controls(
    field: str,
    bad_value: np.ndarray,
    match: str,
) -> None:
    values: dict[str, object] = {"alpha": 1.0, "dt": 0.01}
    values[field] = bad_value

    with pytest.raises(ValueError, match=match):
        _entropy_prod_validation.validate_entropy_prod_backend_inputs(
            np.zeros(2, dtype=np.float64),
            np.ones(2, dtype=np.float64),
            np.zeros((2, 2), dtype=np.float64),
            values["alpha"],
            values["dt"],
        )


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (np.bool_(True), "boolean"),
        (1.0 + 0.1j, "real-valued"),
        (np.asarray(complex(0.1, 0.0), dtype=object), "real-valued"),
        (np.inf, "finite"),
        (-0.01, "non-negative"),
    ],
)
def test__entropy_prod_validation_rejects_nonphysical_backend_output(
    value: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _entropy_prod_validation.validate_entropy_prod_backend_output(value)


def test_backend_array_contracts_are_parameterised() -> None:
    functions = (
        entropy_production_rate_go,
        entropy_production_rate_julia,
        entropy_production_rate_mojo,
    )
    for fn in functions:
        hints = get_type_hints(fn)
        for key in ("phases", "omegas", "knm"):
            assert_precise_ndarray_hint(hints[key])
            assert "float64" in str(hints[key])


@unix_files
class TestDefectiveNativeFiles:
    """Every adapter refuses what a broken native file answers."""

    @staticmethod
    def _seen(
        root: Path, owner: str, answers: list[str], dt: float = 0.01
    ) -> list[object]:
        module = f"experimental.accelerators.monitor._entropy_prod_{owner}"
        function = f"{module}:entropy_production_rate_{owner}"
        coupling: list[object] = [[0.0, 0.5], [0.5, 0.0]]
        problem = [[0.0, 1.0], [0.1, 0.2], coupling, 0.5, dt]
        return outcomes(root, [Call(answer, function, problem) for answer in answers])

    def test_go_library(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libentropy_prod.so", DEFECTIVE_GO)

        assert self._seen(root, "go", ["0.5", "refusal", "-0.01", "inf"]) == [
            0.5,
            "Go EntropyProductionRate rc=7",
            "entropy_production_rate must be non-negative",
            "entropy_production_rate must be finite",
        ]

    def test_mojo_program(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_program(root / "mojo" / "entropy_prod_mojo")
        one_line = "Mojo entropy_prod must emit exactly one scalar line, got "
        refusals = {
            "refusal": "Mojo entropy_prod returned exit 1: no memory",
            "": f"{one_line}0",
            "\n0.1\n": f"{one_line}2",
            "0.1\n\n": f"{one_line}2",
            "0.1\n0.2\n": f"{one_line}2",
            "none": "Mojo entropy_prod emitted a non-scalar entropy-production value: "
            "'none'",
            "-0.01": "entropy_production_rate must be non-negative",
            "inf": "entropy_production_rate must be finite",
        }

        rate, *seen = self._seen(root, "mojo", ["0.5", *refusals])

        assert rate == 0.5
        assert seen == list(refusals.values())

    @pytest.mark.parametrize("owner", ["go", "julia", "mojo"])
    def test_inputs_are_refused_before_the_file_is_needed(
        self, tmp_path: Path, owner: str
    ) -> None:
        root = checkout_with_own_native_files(tmp_path)

        assert self._seen(root, owner, [""], dt=-0.01) == [
            "dt must be non-negative, got -0.01"
        ]

    def test_owners_behind_the_public_function(self, tmp_path: Path) -> None:
        """A named owner that is wrong, failing or absent refuses, without NumPy."""
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(root, DEFECTIVE_KERNEL)
        coupling: list[object] = [[0.0, 0.5], [0.5, 0.0]]
        problem = [[0.0, 1.0], [0.1, 0.2], coupling, 0.5, 0.01]

        rate, negative, failed, absent = outcomes(
            root,
            [
                Call(
                    answer,
                    "monitor.entropy_prod:entropy_production_rate",
                    problem,
                    {"backend": owner},
                )
                for answer, owner in (
                    ("0.5", "rust"),
                    ("-0.01", "rust"),
                    ("refusal", "rust"),
                    ("", "go"),
                )
            ],
        )

        assert rate == 0.5
        assert "must be non-negative" in str(negative)
        assert failed == "entropy production backend 'rust' failed"
        assert absent == "entropy production backend 'go' unavailable"


class TestRustParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "rust" not in AVAILABLE_BACKENDS:
            pytest.skip("Rust backend not built")

    @given(
        n=st.integers(min_value=2, max_value=16),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=12,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_matches_python(self, n: int, seed: int) -> None:
        phases, omegas, knm = _problem(seed, n)
        ref = _reference(phases, omegas, knm, 0.6, 0.01)
        prev = _force("rust")
        try:
            got = entropy_production_rate(phases, omegas, knm, 0.6, 0.01)
        finally:
            _reset(prev)
        assert abs(got - ref) < 1e-12


class TestJuliaParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "julia" not in AVAILABLE_BACKENDS:
            pytest.skip("Julia backend not available")

    @pytest.mark.parametrize("seed", [0, 42])
    def test_matches_python(self, seed: int) -> None:
        phases, omegas, knm = _problem(seed)
        ref = _reference(phases, omegas, knm, 0.5, 0.01)
        prev = _force("julia")
        try:
            got = entropy_production_rate(phases, omegas, knm, 0.5, 0.01)
        finally:
            _reset(prev)
        assert abs(got - ref) < 1e-12


class TestGoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "go" not in AVAILABLE_BACKENDS:
            pytest.skip("Go backend not built")

    @given(
        n=st.integers(min_value=2, max_value=16),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=8,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_matches_python(self, n: int, seed: int) -> None:
        phases, omegas, knm = _problem(seed, n)
        ref = _reference(phases, omegas, knm, 0.4, 0.02)
        prev = _force("go")
        try:
            got = entropy_production_rate(phases, omegas, knm, 0.4, 0.02)
        finally:
            _reset(prev)
        assert abs(got - ref) < 1e-12


class TestMojoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "mojo" not in AVAILABLE_BACKENDS:
            pytest.skip("Mojo backend not built")

    @pytest.mark.parametrize("seed", [0, 77])
    def test_matches_python(self, seed: int) -> None:
        phases, omegas, knm = _problem(seed)
        ref = _reference(phases, omegas, knm, 0.7, 0.01)
        prev = _force("mojo")
        try:
            got = entropy_production_rate(phases, omegas, knm, 0.7, 0.01)
        finally:
            _reset(prev)
        assert abs(got - ref) < 1e-9


class TestCrossBackendConsistency:
    @pytest.mark.skipif(
        len(AVAILABLE_BACKENDS) < 2,
        reason="Only Python fallback available",
    )
    def test_all_backends_agree(self) -> None:
        phases, omegas, knm = _problem(2026, n=10)
        ref = _reference(phases, omegas, knm, 0.5, 0.01)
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
                got = entropy_production_rate(phases, omegas, knm, 0.5, 0.01)
            finally:
                _reset(prev)
            assert abs(got - ref) <= tolerances[backend], (
                f"{backend} diverged: {got} vs {ref}"
            )


@pytest.mark.parametrize(
    "backend",
    [
        entropy_production_rate_go,
        entropy_production_rate_julia,
        entropy_production_rate_mojo,
    ],
    ids=["go", "julia", "mojo"],
)
class TestEntropyProductionAdapterContracts:
    """Backend adapters reject invalid monitor inputs before polyglot execution."""

    def test_rejects_boolean_alias_arrays_before_runtime(
        self,
        # Real adapter typed loosely: invalid inputs are passed deliberately.
        backend: Callable[..., float],
    ) -> None:
        with pytest.raises(ValueError, match="phases must not contain boolean values"):
            backend(
                np.array([0.0, np.bool_(True)], dtype=object),
                np.zeros(2),
                np.zeros((2, 2)),
                1.0,
                0.01,
            )

    def test_rejects_numeric_string_arrays_before_runtime(
        self,
        # Real adapter typed loosely: invalid inputs are passed deliberately.
        backend: Callable[..., float],
    ) -> None:
        with pytest.raises(ValueError, match="numeric-string"):
            backend(
                np.array(["0.0", "1.0"], dtype=object),
                np.zeros(2),
                np.zeros((2, 2)),
                1.0,
                0.01,
            )

    def test_rejects_shape_mismatch_before_runtime(
        self,
        # Real adapter typed loosely: invalid inputs are passed deliberately.
        backend: Callable[..., float],
    ) -> None:
        with pytest.raises(ValueError, match="omegas shape"):
            backend(
                np.zeros(2),
                np.zeros(1),
                np.zeros((2, 2)),
                1.0,
                0.01,
            )

    def test_rejects_complex_arrays_before_runtime(
        self,
        # Real adapter typed loosely: invalid inputs are passed deliberately.
        backend: Callable[..., float],
    ) -> None:
        with pytest.raises(ValueError, match="omegas must contain real-valued samples"):
            backend(
                np.zeros(2),
                np.array([0.0 + 1.0j, 1.0 + 0.0j]),
                np.zeros((2, 2)),
                1.0,
                0.01,
            )

    def test_rejects_boolean_scalar_before_runtime(
        self,
        # Real adapter typed loosely: invalid inputs are passed deliberately.
        backend: Callable[..., float],
    ) -> None:
        with pytest.raises(ValueError, match="alpha must be a finite real"):
            backend(
                np.zeros(2),
                np.zeros(2),
                np.zeros((2, 2)),
                np.bool_(True),
                0.01,
            )

    @pytest.mark.parametrize(
        ("phases", "omegas", "knm", "alpha", "dt", "match"),
        [
            (
                np.array(["not-a-float", "1.0"], dtype=object),
                np.zeros(2),
                np.zeros((2, 2)),
                1.0,
                0.01,
                "phases must be a one-dimensional float array",
            ),
            (
                np.zeros((1, 2)),
                np.zeros(2),
                np.zeros((2, 2)),
                1.0,
                0.01,
                "phases shape",
            ),
            (
                np.array([0.0, np.nan]),
                np.zeros(2),
                np.zeros((2, 2)),
                1.0,
                0.01,
                "phases must contain only finite values",
            ),
            (
                np.zeros(2),
                np.zeros(2),
                np.array([["not-a-float", "0.0"], ["0.0", "0.0"]], dtype=object),
                1.0,
                0.01,
                "knm must be a two-dimensional float array",
            ),
            (
                np.zeros(2),
                np.zeros(2),
                np.zeros((2, 1)),
                1.0,
                0.01,
                "knm shape",
            ),
            (
                np.zeros(2),
                np.zeros(2),
                np.array([[0.0, np.nan], [0.0, 0.0]]),
                1.0,
                0.01,
                "knm must contain only finite values",
            ),
            (
                np.zeros(2),
                np.zeros(2),
                np.zeros((2, 2)),
                "0.5",
                0.01,
                "numeric-string",
            ),
            (
                np.zeros(2),
                np.zeros(2),
                np.zeros((2, 2)),
                np.inf,
                0.01,
                "alpha must be finite",
            ),
            (
                np.zeros(2),
                np.zeros(2),
                np.zeros((2, 2)),
                1.0,
                "0.01",
                "numeric-string",
            ),
            (
                np.zeros(2),
                np.zeros(2),
                np.zeros((2, 2)),
                1.0,
                -0.01,
                "dt must be non-negative",
            ),
        ],
    )
    def test_rejects_invalid_numeric_contracts_before_runtime(
        self,
        # Real adapter typed loosely: invalid inputs are passed deliberately.
        backend: Callable[..., float],
        phases: np.ndarray,
        omegas: np.ndarray,
        knm: np.ndarray,
        alpha: object,
        dt: object,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            backend(phases, omegas, knm, alpha, dt)


def test_entropy_prod_validation_rejects_non_scalar_backend_output() -> None:
    """Backend scalar validation rejects non-castable production output."""
    with pytest.raises(ValueError, match="finite real scalar"):
        _entropy_prod_validation.validate_entropy_prod_backend_output("not-a-number")
