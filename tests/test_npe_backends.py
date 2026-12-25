# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity for NPE

"""Per-backend parity tests for ``monitor/npe.py``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import get_type_hints

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _npe_validation as npe_validation,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._npe_go import (
    compute_npe_go,
    phase_distance_matrix_go,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._npe_julia import (
    compute_npe_julia,
    phase_distance_matrix_julia,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._npe_mojo import (
    compute_npe_mojo,
    phase_distance_matrix_mojo,
)
from scpn_phase_orchestrator.monitor import npe as npe_mod
from scpn_phase_orchestrator.monitor.npe import (
    AVAILABLE_BACKENDS,
    compute_npe,
    phase_distance_matrix,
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

TWO_PI = 2.0 * np.pi
PdmBackend = Callable[[np.ndarray], np.ndarray]
NpeBackend = Callable[[np.ndarray, object], float]

DEFECTIVE_KERNEL = """
import os

def phase_distance_matrix(phases):
    distance = float(os.environ["ANSWER"])
    return [0.0, distance, distance, 0.0]

def compute_npe(phases, max_radius):
    return float(os.environ["ANSWER"])
"""

DEFECTIVE_GO = """
#include <stdlib.h>
int PhaseDistanceMatrix(const double *phases, int n, double *out) {
  const char *answer = getenv("ANSWER");
  if (answer[0] == 'r') return 7;
  for (int i = 0; i < n * n; i++) out[i] = i % (n + 1) ? atof(answer) : 0.0;
  return 0;
}
int ComputeNPE(const double *phases, int n, double max_radius, double *out) {
  const char *answer = getenv("ANSWER");
  if (answer[0] == 'r') return 7;
  *out = atof(answer);
  return 0;
}
"""


def test__npe_validation_helper_is_directly_linked_to_backend_tests() -> None:
    assert callable(npe_validation.expected_npe_backend_output)
    assert callable(npe_validation.expected_phase_distance_backend_output)
    assert callable(npe_validation.validate_phase_distance_backend_input)
    assert callable(npe_validation.validate_npe_backend_inputs)


def _force(backend: str) -> str:
    prev = npe_mod.ACTIVE_BACKEND
    npe_mod.ACTIVE_BACKEND = backend
    return prev


def _reset(prev: str) -> None:
    npe_mod.ACTIVE_BACKEND = prev


def _reference(
    phases: np.ndarray,
) -> tuple[np.ndarray, float]:
    prev = _force("python")
    try:
        pdm = phase_distance_matrix(phases)
        npe = compute_npe(phases)
    finally:
        _reset(prev)
    return pdm, npe


def test_backend_array_contracts_are_parameterised() -> None:
    functions = (
        phase_distance_matrix_go,
        phase_distance_matrix_julia,
        phase_distance_matrix_mojo,
        compute_npe_go,
        compute_npe_julia,
        compute_npe_mojo,
    )
    for fn in functions:
        hints = get_type_hints(fn)
        assert_precise_ndarray_hint(hints["phases"])
        assert "float64" in str(hints["phases"])
        if fn.__name__.startswith("phase_distance_matrix"):
            assert_precise_ndarray_hint(hints["return"])
            assert "float64" in str(hints["return"])


class TestDirectBackendBoundaryContracts:
    def test_phase_distance_backend_output_accepts_flat_or_matrix_contract(
        self,
    ) -> None:
        distances = np.array(
            [
                0.0,
                0.25,
                0.5,
                0.25,
                0.0,
                0.75,
                0.5,
                0.75,
                0.0,
            ]
        )

        matrix = npe_validation.validate_phase_distance_backend_output(
            distances,
            n_phases=3,
        )

        assert matrix.shape == (3, 3)
        np.testing.assert_allclose(matrix, matrix.T, atol=0.0)
        np.testing.assert_allclose(np.diag(matrix), 0.0, atol=0.0)

    @pytest.mark.parametrize(
        ("distances", "message"),
        [
            (np.array([0.0, 1.0, 1.0]), "size"),
            (np.array([[0.0, np.nan], [np.nan, 0.0]]), "finite"),
            (np.array([[0.0, np.pi + 1.0], [np.pi + 1.0, 0.0]]), r"\[0, pi\]"),
            (np.array([[0.0, 0.25], [0.5, 0.0]]), "symmetric"),
            (np.array([[0.1, 0.25], [0.25, 0.0]]), "diagonal"),
            (np.array([[False, True], [True, False]], dtype=np.bool_), "booleans"),
            (np.array([[False, 0.25], [0.25, False]], dtype=object), "booleans"),
            (np.array([[0.0, 0.25j], [0.25j, 0.0]]), "real values"),
            (np.array([[0.0, 0.25j], [0.25j, 0.0]], dtype=object), "real values"),
            (np.array([["0.0", "0.25"], ["0.25", "0.0"]]), "numeric-string"),
            (np.array([["not-number", "bad"], ["bad", "not-number"]]), "numeric"),
        ],
    )
    def test_phase_distance_backend_output_rejects_invalid_physics(
        self,
        distances: np.ndarray,
        message: str,
    ) -> None:
        with pytest.raises(ValueError, match=message):
            npe_validation.validate_phase_distance_backend_output(
                distances,
                n_phases=2,
            )

    def test_phase_distance_backend_input_rejects_numeric_string_aliases(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="numeric-string"):
            npe_validation.validate_phase_distance_backend_input(
                np.array(["0.0", "1.0"]),
            )

    def test_phase_distance_backend_input_rejects_nonnumeric_strings(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="float array"):
            npe_validation.validate_phase_distance_backend_input(
                np.array(["not-number"]),
            )

    def test_npe_backend_input_rejects_numeric_string_aliases(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="numeric-string"):
            npe_validation.validate_npe_backend_inputs(
                np.array([0.0, "1.0"], dtype=object),
                np.pi,
            )

    def test_phase_distance_backend_output_rejects_wrong_expected_shape(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="expected phase distance"):
            npe_validation.validate_phase_distance_backend_output(
                np.zeros((2, 2), dtype=np.float64),
                n_phases=2,
                expected=np.zeros((3,), dtype=np.float64),
            )

    def test_expected_npe_degenerate_distance_cases(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        assert (
            npe_validation._npe_from_distance_matrix(
                np.zeros((1, 1), dtype=np.float64),
                np.pi,
            )
            == 0.0
        )
        assert (
            npe_validation._npe_from_distance_matrix(
                np.array([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64),
                0.5,
            )
            == 0.0
        )
        assert (
            npe_validation._npe_from_distance_matrix(
                np.array([[0.0, 1.0e-20], [1.0e-20, 0.0]], dtype=np.float64),
                np.pi,
            )
            == 0.0
        )

        original_log = np.log

        def fake_log(value: object) -> object:
            if isinstance(value, np.ndarray):
                return original_log(value)
            return 0.0

        monkeypatch.setattr(np, "log", fake_log)
        assert (
            npe_validation._npe_from_distance_matrix(
                np.array(
                    [
                        [0.0, 0.25, 0.5],
                        [0.25, 0.0, 0.75],
                        [0.5, 0.75, 0.0],
                    ],
                    dtype=np.float64,
                ),
                np.pi,
            )
            == 0.0
        )

    def test_phase_distance_backend_output_rejects_exact_distance_divergence(
        self,
    ) -> None:
        phases = np.array([0.0, np.pi / 2.0, np.pi], dtype=np.float64)
        expected = npe_validation.expected_phase_distance_backend_output(phases)
        bounded_symmetric_wrong = np.array(
            [
                [0.0, 0.25, 0.5],
                [0.25, 0.0, 0.25],
                [0.5, 0.25, 0.0],
            ],
            dtype=np.float64,
        )

        with pytest.raises(ValueError, match="exact circular phase distances"):
            npe_validation.validate_phase_distance_backend_output(
                bounded_symmetric_wrong,
                n_phases=3,
                expected=expected,
            )

    @pytest.mark.parametrize("score", [0.0, 0.5, 1.0, 1.0 + 5.0e-13])
    def test_npe_backend_output_accepts_unit_interval_scalars(
        self,
        score: float,
    ) -> None:
        assert 0.0 <= npe_validation.validate_npe_backend_output(score) <= 1.0

    @pytest.mark.parametrize(
        "score",
        [np.bool_(False), np.nan, -1.0e-3, 1.0 + 1.0e-3, 0.5 + 0.0j],
    )
    def test_npe_backend_output_rejects_invalid_scalars(self, score: object) -> None:
        with pytest.raises(ValueError, match="NPE backend output"):
            npe_validation.validate_npe_backend_output(score)

    def test_npe_backend_output_rejects_exact_entropy_divergence(self) -> None:
        phases = np.array([0.0, 0.1, 2.8, 3.0], dtype=np.float64)
        expected = npe_validation.expected_npe_backend_output(phases, np.pi)
        wrong_score = 0.0 if expected > 0.1 else 0.75

        with pytest.raises(ValueError, match="exact NPE"):
            npe_validation.validate_npe_backend_output(
                wrong_score,
                expected=expected,
            )

    @pytest.mark.parametrize(
        "fn",
        [
            phase_distance_matrix_go,
            phase_distance_matrix_julia,
            phase_distance_matrix_mojo,
        ],
    )
    @pytest.mark.parametrize(
        "phases",
        [
            np.array([0.0, True], dtype=object),
            np.array([0.0 + 1.0j, 1.0 + 0.0j]),
            np.array([0.0, 1.0j], dtype=object),
            np.array([0.0, np.inf]),
            np.array([[0.0, 1.0]]),
            np.array(["0.0", "1.0"]),
            np.array([0.0, "1.0"], dtype=object),
        ],
    )
    def test_phase_distance_backend_rejects_invalid_phases_before_runtime_load(
        self,
        fn: PdmBackend,
        phases: np.ndarray,
    ) -> None:
        with pytest.raises(ValueError, match="phases"):
            fn(phases)

    @pytest.mark.parametrize(
        "fn",
        [
            compute_npe_go,
            compute_npe_julia,
            compute_npe_mojo,
        ],
    )
    @pytest.mark.parametrize(
        "phases",
        [
            np.array([0.0, np.bool_(False)], dtype=object),
            np.array([0.0, 1.0j]),
            np.array([0.0, 1.0j], dtype=object),
            np.array([0.0, np.nan]),
            np.array([[0.0, 1.0]]),
            np.array(["0.0", "1.0"]),
            np.array([0.0, "1.0"], dtype=object),
        ],
    )
    def test_npe_backend_rejects_invalid_phases_before_runtime_load(
        self,
        fn: NpeBackend,
        phases: np.ndarray,
    ) -> None:
        with pytest.raises(ValueError, match="phases"):
            fn(phases, np.pi)

    @pytest.mark.parametrize(
        "fn",
        [
            compute_npe_go,
            compute_npe_julia,
            compute_npe_mojo,
        ],
    )
    @pytest.mark.parametrize(
        "max_radius",
        [
            np.bool_(True),
            np.nan,
            -1.0,
            np.pi + 1.0e-6,
            1.0 + 0.0j,
        ],
    )
    def test_npe_backend_rejects_invalid_radius_before_runtime_load(
        self,
        fn: NpeBackend,
        max_radius: object,
    ) -> None:
        phases = np.array([0.0, 1.0, 2.0])
        with pytest.raises(ValueError, match="max_radius"):
            fn(phases, max_radius)


@unix_files
class TestDefectiveNativeFiles:
    """Every adapter refuses what a broken native file answers.

    The two phases lie 1 rad apart and merge at once: their entropy is 0.
    """

    ADAPTERS = "experimental.accelerators.monitor._npe_"
    WRONG_DISTANCE = "exact circular phase distances"
    WRONG_ENTROPY = "exact NPE"

    @staticmethod
    def _distance(answer: str, function: str, **options: str) -> Call:
        return Call(answer, function, [[0.0, 1.0]], options)

    @staticmethod
    def _entropy(answer: str, function: str, **options: str) -> Call:
        return Call(answer, function, [[0.0, 1.0], np.pi], options)

    def test_go_library(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libnpe.so", DEFECTIVE_GO)
        distance = f"{self.ADAPTERS}go:phase_distance_matrix_go"
        entropy = f"{self.ADAPTERS}go:compute_npe_go"

        seen = outcomes(
            root,
            [
                *(self._distance(answer, distance) for answer in ("1", "r", "0.25")),
                *(self._entropy(answer, entropy) for answer in ("0", "r", "0.75")),
            ],
        )

        assert seen[:2] == [[[0.0, 1.0], [1.0, 0.0]], "Go PhaseDistanceMatrix rc=7"]
        assert self.WRONG_DISTANCE in str(seen[2])
        assert seen[3:5] == [0.0, "Go ComputeNPE rc=7"]
        assert self.WRONG_ENTROPY in str(seen[5])

    def test_go_library_behind_the_public_functions(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libnpe.so", DEFECTIVE_GO)

        right, wrong, no_entropy, wrong_entropy = outcomes(
            root,
            [
                self._distance("1", "monitor.npe:phase_distance_matrix", backend="go"),
                self._distance("2", "monitor.npe:phase_distance_matrix", backend="go"),
                self._entropy("0", "monitor.npe:compute_npe", backend="go"),
                self._entropy("0.75", "monitor.npe:compute_npe", backend="go"),
            ],
        )

        assert (right, no_entropy) == ([[0.0, 1.0], [1.0, 0.0]], 0.0)
        assert self.WRONG_DISTANCE in str(wrong)
        assert self.WRONG_ENTROPY in str(wrong_entropy)

    def test_kernel_behind_the_public_functions(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(root, DEFECTIVE_KERNEL)

        right, wrong, no_entropy, wrong_entropy = outcomes(
            root,
            [
                self._distance(
                    "1", "monitor.npe:phase_distance_matrix", backend="rust"
                ),
                self._distance(
                    "2", "monitor.npe:phase_distance_matrix", backend="rust"
                ),
                self._entropy("0", "monitor.npe:compute_npe", backend="rust"),
                self._entropy("0.75", "monitor.npe:compute_npe", backend="rust"),
            ],
        )

        assert (right, no_entropy) == ([[0.0, 1.0], [1.0, 0.0]], 0.0)
        assert (
            wrong == "phase distance matrix must match exact circular phase distances"
        )
        assert wrong_entropy == "NPE must match exact persistent-entropy reference"

    def test_mojo_program(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_program(root / "mojo" / "npe_mojo")
        distance = f"{self.ADAPTERS}mojo:phase_distance_matrix_mojo"
        entropy = f"{self.ADAPTERS}mojo:compute_npe_mojo"
        distances = ("0\n1\n1\n0", "0\n\n1\n1\n0")
        entropies = ("0", "refusal", "0.1\n0.2", "one", "0.75")

        seen = outcomes(
            root,
            [
                *(self._distance(answer, distance) for answer in distances),
                *(self._entropy(answer, entropy) for answer in entropies),
            ],
        )

        assert seen[:6] == [
            [[0.0, 1.0], [1.0, 0.0]],
            "Mojo PDM must emit exactly 4 scalar line(s), got 5",
            0.0,
            "Mojo npe returned exit 1: no memory",
            "Mojo NPE must emit exactly 1 scalar line(s), got 2",
            "Mojo NPE emitted a non-scalar NPE value: 'one'",
        ]
        assert self.WRONG_ENTROPY in str(seen[6])

    def test_mojo_program_is_not_asked_for_fewer_than_two_phases(
        self, tmp_path: Path
    ) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_program(root / "mojo" / "npe_mojo")
        distance = f"{self.ADAPTERS}mojo:phase_distance_matrix_mojo"
        entropy = f"{self.ADAPTERS}mojo:compute_npe_mojo"

        assert outcomes(
            root,
            [
                Call("refusal", distance, [[]]),
                Call("refusal", entropy, [[0.5], np.pi]),
            ],
        ) == [[], 0.0]


class TestRustParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "rust" not in AVAILABLE_BACKENDS:
            pytest.skip("Rust backend not built")

    @given(
        n=st.integers(min_value=4, max_value=64),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(max_examples=12, deadline=None)
    def test_parity(self, n: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        phases = rng.uniform(0.0, TWO_PI, size=n)
        ref_pdm, ref_npe = _reference(phases)
        prev = _force("rust")
        try:
            pdm = phase_distance_matrix(phases)
            npe = compute_npe(phases)
        finally:
            _reset(prev)
        np.testing.assert_allclose(pdm, ref_pdm, atol=1e-12)
        assert abs(npe - ref_npe) < 1e-12


class TestJuliaParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "julia" not in AVAILABLE_BACKENDS:
            pytest.skip("Julia backend not available")

    @pytest.mark.parametrize("n", [8, 24, 64])
    def test_parity(self, n: int) -> None:
        rng = np.random.default_rng(7 + n)
        phases = rng.uniform(0.0, TWO_PI, size=n)
        ref_pdm, ref_npe = _reference(phases)
        prev = _force("julia")
        try:
            pdm = phase_distance_matrix(phases)
            npe = compute_npe(phases)
        finally:
            _reset(prev)
        np.testing.assert_allclose(pdm, ref_pdm, atol=1e-12)
        assert abs(npe - ref_npe) < 1e-12


class TestGoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "go" not in AVAILABLE_BACKENDS:
            pytest.skip("Go backend not built")

    @given(
        n=st.integers(min_value=4, max_value=48),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=10,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_parity(self, n: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        phases = rng.uniform(0.0, TWO_PI, size=n)
        ref_pdm, ref_npe = _reference(phases)
        prev = _force("go")
        try:
            pdm = phase_distance_matrix(phases)
            npe = compute_npe(phases)
        finally:
            _reset(prev)
        np.testing.assert_allclose(pdm, ref_pdm, atol=1e-12)
        assert abs(npe - ref_npe) < 1e-12


class TestMojoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "mojo" not in AVAILABLE_BACKENDS:
            pytest.skip("Mojo backend not built")

    @pytest.mark.parametrize("n", [6, 12, 24])
    def test_parity(self, n: int) -> None:
        rng = np.random.default_rng(17 + n)
        phases = rng.uniform(0.0, TWO_PI, size=n)
        ref_pdm, ref_npe = _reference(phases)
        prev = _force("mojo")
        try:
            pdm = phase_distance_matrix(phases)
            npe = compute_npe(phases)
        finally:
            _reset(prev)
        np.testing.assert_allclose(pdm, ref_pdm, atol=1e-12)
        # text-protocol budget amplifies in log() across N lifetimes
        assert abs(npe - ref_npe) < 1e-9


class TestCrossBackendConsistency:
    @pytest.mark.skipif(
        len(AVAILABLE_BACKENDS) < 2,
        reason="Only Python fallback available",
    )
    def test_all_backends_agree(self) -> None:
        rng = np.random.default_rng(2026)
        n = 20
        phases = rng.uniform(0.0, TWO_PI, size=n)
        ref_pdm, ref_npe = _reference(phases)

        tolerances = {
            "rust": 1e-12,
            "julia": 1e-12,
            "go": 1e-12,
            "mojo": 1e-9,
            "python": 0.0,
        }
        for backend in AVAILABLE_BACKENDS:
            atol = tolerances[backend]
            prev = _force(backend)
            try:
                pdm = phase_distance_matrix(phases)
                npe = compute_npe(phases)
            finally:
                _reset(prev)
            np.testing.assert_allclose(pdm, ref_pdm, atol=atol)
            assert abs(npe - ref_npe) <= atol
