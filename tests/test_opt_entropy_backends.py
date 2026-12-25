# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity for OPT-entropy

"""Per-backend parity tests for ``monitor/opt_entropy.py``."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import get_type_hints

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _opt_entropy_go,
    _opt_entropy_julia,
    _opt_entropy_mojo,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _opt_entropy_validation as oe_validation,
)
from scpn_phase_orchestrator.monitor import opt_entropy as oe_mod
from scpn_phase_orchestrator.monitor.opt_entropy import (
    AVAILABLE_BACKENDS,
    ordinal_pattern_sequence,
    transition_entropy,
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

ordinal_pattern_sequence_go = _opt_entropy_go.ordinal_pattern_sequence_go
transition_entropy_go = _opt_entropy_go.transition_entropy_go
ordinal_pattern_sequence_julia = _opt_entropy_julia.ordinal_pattern_sequence_julia
transition_entropy_julia = _opt_entropy_julia.transition_entropy_julia
ordinal_pattern_sequence_mojo = _opt_entropy_mojo.ordinal_pattern_sequence_mojo
transition_entropy_mojo = _opt_entropy_mojo.transition_entropy_mojo

OpsBackend = Callable[[np.ndarray, int, int], np.ndarray]
TeBackend = Callable[[np.ndarray, int, int], float]


DEFECTIVE_KERNEL = """
import os

def ordinal_pattern_sequence(series, dimension, delay):
    return [int(number) for number in os.environ["ANSWER"].split()]

def transition_entropy(series, dimension, delay):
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
int TransitionEntropy(const double *series, int n, int dimension, int delay,
                      double *out) {
  return fill(1, out);
}
int OrdinalPatternSequence(const double *series, int n, int dimension, int delay,
                           long long *out) {
  char *rest = getenv("ANSWER");
  if (rest[0] == 'r') return 9;
  int count = n - (dimension - 1) * delay;
  for (int i = 0; i < count; i++) out[i] = strtoll(rest, &rest, 10);
  return 0;
}
"""


def test__opt_entropy_validation_helper_is_directly_linked_to_backend_tests() -> None:
    assert callable(oe_validation.expected_ordinal_pattern_backend_output)
    assert callable(oe_validation.expected_transition_entropy_backend_output)
    assert callable(oe_validation.validate_series_backend_input)
    assert callable(oe_validation.validate_transition_entropy_backend_inputs)


def _force(backend: str) -> str:
    prev = oe_mod.ACTIVE_BACKEND
    oe_mod.ACTIVE_BACKEND = backend
    return prev


def _reset(prev: str) -> None:
    oe_mod.ACTIVE_BACKEND = prev


def _reference(
    series: np.ndarray, dimension: int, delay: int
) -> tuple[np.ndarray, float]:
    prev = _force("python")
    try:
        codes = ordinal_pattern_sequence(series, dimension, delay)
        value = transition_entropy(series, dimension, delay)
    finally:
        _reset(prev)
    return codes, value


def test_backend_array_contracts_are_parameterised() -> None:
    functions = (
        ordinal_pattern_sequence_go,
        ordinal_pattern_sequence_julia,
        ordinal_pattern_sequence_mojo,
        transition_entropy_go,
        transition_entropy_julia,
        transition_entropy_mojo,
    )
    for fn in functions:
        hints = get_type_hints(fn)
        assert_precise_ndarray_hint(hints["series"])
        assert "float64" in str(hints["series"])
        if fn.__name__.startswith("ordinal_pattern_sequence"):
            assert_precise_ndarray_hint(hints["return"])
            assert "int64" in str(hints["return"])


class TestDirectBackendBoundaryContracts:
    def test_ordinal_backend_output_accepts_valid_codes(self) -> None:
        codes = oe_validation.validate_ordinal_pattern_backend_output(
            np.array([0, 5, 3], dtype=np.int64),
            n_windows=3,
            dimension=3,
        )
        assert codes.dtype == np.int64
        assert codes.tolist() == [0, 5, 3]

    @pytest.mark.parametrize(
        ("codes", "message"),
        [
            (np.array([0.0, 1.5], dtype=np.float64), "integer-valued"),
            (np.array([0, 1, 2], dtype=np.int64), "does not match"),
            (np.array([0, 99], dtype=np.int64), r"\[0, "),
            (np.array([np.nan, 1.0]), "finite"),
            (np.array([True, False]), "booleans"),
            (np.array([0.0 + 1.0j, 1.0]), "real values"),
            (np.array(["0", "1"]), "numeric-string"),
        ],
    )
    def test_ordinal_backend_output_rejects_invalid(
        self, codes: np.ndarray, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            oe_validation.validate_ordinal_pattern_backend_output(
                codes, n_windows=2, dimension=3
            )

    def test_ordinal_backend_output_rejects_divergence(self) -> None:
        series = np.array([3.0, 1.0, 2.0, 4.0], dtype=np.float64)
        expected = oe_validation.expected_ordinal_pattern_backend_output(series, 3, 1)
        wrong = np.array([abs(int(expected[0]) - 4)] * expected.size, dtype=np.int64)
        with pytest.raises(ValueError, match="exact reference"):
            oe_validation.validate_ordinal_pattern_backend_output(
                wrong, n_windows=expected.size, dimension=3, expected=expected
            )

    @pytest.mark.parametrize("score", [0.0, 0.5, 1.0, 1.0 + 5.0e-13])
    def test_transition_entropy_output_accepts_unit_interval(
        self, score: float
    ) -> None:
        assert (
            0.0
            <= oe_validation.validate_transition_entropy_backend_output(score)
            <= 1.0
        )

    @pytest.mark.parametrize(
        "score", [np.bool_(False), np.nan, -1.0e-3, 1.0 + 1.0e-3, 0.5 + 0.0j]
    )
    def test_transition_entropy_output_rejects_invalid(self, score: object) -> None:
        with pytest.raises(ValueError, match="transition entropy backend output"):
            oe_validation.validate_transition_entropy_backend_output(score)

    def test_transition_entropy_output_rejects_divergence(self) -> None:
        series = np.sin(np.linspace(0.0, 30.0, 200))
        expected = oe_validation.expected_transition_entropy_backend_output(
            series, 3, 1
        )
        wrong = 0.0 if expected > 0.1 else 0.9
        with pytest.raises(ValueError, match="exact reference"):
            oe_validation.validate_transition_entropy_backend_output(
                wrong, expected=expected
            )

    @pytest.mark.parametrize(
        "fn",
        [
            ordinal_pattern_sequence_go,
            ordinal_pattern_sequence_julia,
            ordinal_pattern_sequence_mojo,
            transition_entropy_go,
            transition_entropy_julia,
            transition_entropy_mojo,
        ],
    )
    @pytest.mark.parametrize(
        "series",
        [
            np.array([0.0, True], dtype=object),
            np.array([0.0 + 1.0j, 1.0 + 0.0j]),
            np.array([0.0, np.inf]),
            np.array([[0.0, 1.0]]),
            np.array(["0.0", "1.0", "0.5"]),
            np.array([0.0, "1.0", 0.5], dtype=object),
        ],
    )
    def test_backend_rejects_invalid_series_before_runtime_load(
        self, fn: OpsBackend | TeBackend, series: np.ndarray
    ) -> None:
        with pytest.raises(ValueError, match="series"):
            fn(series, 3, 1)

    @pytest.mark.parametrize(
        "fn",
        [
            transition_entropy_go,
            transition_entropy_julia,
            transition_entropy_mojo,
        ],
    )
    @pytest.mark.parametrize("dimension", [1, 8, True, 3.5])
    def test_backend_rejects_invalid_dimension_before_runtime_load(
        self, fn: TeBackend, dimension: object
    ) -> None:
        # Untyped alias: invalid dimensions are passed on purpose.
        unchecked_fn: Callable[..., float] = fn
        with pytest.raises(ValueError, match="dimension"):
            unchecked_fn(np.arange(20, dtype=np.float64), dimension, 1)


class TestMojoBridgeEdgeCases:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "mojo" not in AVAILABLE_BACKENDS:
            pytest.skip("Mojo backend not built")

    def test_too_short_series_returns_empty(self) -> None:
        codes = ordinal_pattern_sequence_mojo(np.array([1.0, 2.0]), 3, 1)
        assert codes.shape == (0,)
        assert codes.dtype == np.int64


@unix_files
class TestDefectiveNativeFiles:
    """Every adapter refuses what a broken native file answers."""

    ADAPTERS = "experimental.accelerators.monitor._opt_entropy_"
    SERIES: list[object] = [0.0, 2.0, 1.0, 3.0, 5.0, 4.0]
    WRONG_CODES = "ordinal pattern backend output must match exact reference"
    WRONG_ENTROPY = "transition entropy backend output must match exact reference"

    def _codes(self, answer: str, owner: str) -> Call:
        function = f"{self.ADAPTERS}{owner}:ordinal_pattern_sequence_{owner}"
        return Call(answer, function, [self.SERIES, 3, 1])

    def _entropy(self, answer: str, owner: str) -> Call:
        function = f"{self.ADAPTERS}{owner}:transition_entropy_{owner}"
        return Call(answer, function, [self.SERIES, 3, 1])

    def _check_values(self, root: Path, owner: str, separator: str) -> None:
        codes, entropy = _reference(np.array(self.SERIES), 3, 1)
        numbers = [str(code) for code in codes.tolist()]
        shifted = [str((code + 1) % 6) for code in codes.tolist()]
        seen_codes, *wrong_codes, seen_entropy, wrong, too_large = outcomes(
            root,
            [
                *(
                    self._codes(separator.join(answer), owner)
                    for answer in (numbers, shifted, [*numbers[:-1], "6"])
                ),
                *(self._entropy(a, owner) for a in (repr(entropy), "0.0", "1.5")),
            ],
        )

        assert seen_codes == codes.tolist()
        assert wrong_codes == [
            self.WRONG_CODES,
            "ordinal pattern codes must lie in [0, 5] for dimension 3",
        ]
        assert seen_entropy == pytest.approx(entropy, abs=1e-12)
        assert entropy > 0.1
        assert wrong == self.WRONG_ENTROPY
        assert "must lie in [0, 1]" in str(too_large)

    def test_go_library(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libopt_entropy.so", DEFECTIVE_GO)

        self._check_values(root, "go", " ")
        assert outcomes(
            root,
            [
                self._entropy("refusal", "go"),
                self._codes("refusal", "go"),
                Call(
                    "0.0",
                    "monitor.opt_entropy:transition_entropy",
                    [self.SERIES, 3, 1],
                    {"backend": "go"},
                ),
            ],
        ) == [
            "Go TransitionEntropy rc=7",
            "Go OrdinalPatternSequence rc=9",
            self.WRONG_ENTROPY,
        ]

    def test_kernel_behind_the_public_functions(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(root, DEFECTIVE_KERNEL)
        codes, entropy = _reference(np.array(self.SERIES), 3, 1)
        problem, owner = [self.SERIES, 3, 1], {"backend": "rust"}
        sequence = "monitor.opt_entropy:ordinal_pattern_sequence"
        numbers = " ".join(str(code) for code in codes.tolist())

        seen_codes, wrong_codes, seen_entropy, wrong_entropy = outcomes(
            root,
            [
                Call(numbers, sequence, problem, owner),
                Call("5 5 5 5", sequence, problem, owner),
                *(
                    Call(a, "monitor.opt_entropy:transition_entropy", problem, owner)
                    for a in (repr(entropy), "0.0")
                ),
            ],
        )

        assert seen_codes == codes.tolist()
        assert "exact reference" in str(wrong_codes)
        assert seen_entropy == pytest.approx(entropy, abs=1e-12)
        assert wrong_entropy == self.WRONG_ENTROPY

    def test_mojo_program(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_program(root / "mojo" / "opt_entropy_mojo")

        self._check_values(root, "mojo", "\n")
        assert outcomes(
            root,
            [
                self._entropy("refusal", "mojo"),
                self._entropy("", "mojo"),
                self._entropy("0.1\n0.2\n", "mojo"),
                self._codes("0\n\n1\n0\n0\n", "mojo"),
                self._codes("1\n2\n0\n1.4\n", "mojo"),
                self._codes("1\n2\n0\nnan\n", "mojo"),
                self._entropy("none", "mojo"),
            ],
        ) == [
            "Mojo opt_entropy returned exit 1: no memory",
            "Mojo OTE must emit exactly 1 scalar line(s), got 0",
            "Mojo OTE must emit exactly 1 scalar line(s), got 2",
            "Mojo OPS must emit exactly 4 scalar line(s), got 5",
            "ordinal pattern backend output must be integer-valued",
            "ordinal pattern backend output must be finite",
            "Mojo OTE emitted a non-scalar value: 'none'",
        ]

    def test_adapters_name_the_missing_file(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)

        library, program = outcomes(
            root, [self._entropy("0.0", "go"), self._entropy("0.0", "mojo")]
        )

        assert "libopt_entropy.so not found" in str(library)
        assert "opt_entropy_mojo not built" in str(program)


class TestRustParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "rust" not in AVAILABLE_BACKENDS:
            pytest.skip("Rust backend not built")

    @given(
        n=st.integers(min_value=8, max_value=600),
        dimension=st.integers(min_value=2, max_value=6),
        delay=st.integers(min_value=1, max_value=3),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(max_examples=20, deadline=None)
    def test_parity(self, n: int, dimension: int, delay: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        series = rng.standard_normal(n)
        ref_codes, ref_te = _reference(series, dimension, delay)
        prev = _force("rust")
        try:
            codes = ordinal_pattern_sequence(series, dimension, delay)
            te = transition_entropy(series, dimension, delay)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(codes, ref_codes)
        assert abs(te - ref_te) < 1e-12


class TestJuliaParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "julia" not in AVAILABLE_BACKENDS:
            pytest.skip("Julia backend not available")

    @pytest.mark.parametrize("dimension", [2, 3, 4])
    @pytest.mark.parametrize("n", [40, 200])
    def test_parity(self, n: int, dimension: int) -> None:
        rng = np.random.default_rng(7 + n + dimension)
        series = rng.standard_normal(n)
        ref_codes, ref_te = _reference(series, dimension, 1)
        prev = _force("julia")
        try:
            codes = ordinal_pattern_sequence(series, dimension, 1)
            te = transition_entropy(series, dimension, 1)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(codes, ref_codes)
        assert abs(te - ref_te) < 1e-12


class TestGoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "go" not in AVAILABLE_BACKENDS:
            pytest.skip("Go backend not built")

    @given(
        n=st.integers(min_value=8, max_value=400),
        dimension=st.integers(min_value=2, max_value=5),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=15,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_parity(self, n: int, dimension: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        series = rng.standard_normal(n)
        ref_codes, ref_te = _reference(series, dimension, 1)
        prev = _force("go")
        try:
            codes = ordinal_pattern_sequence(series, dimension, 1)
            te = transition_entropy(series, dimension, 1)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(codes, ref_codes)
        assert abs(te - ref_te) < 1e-12


class TestMojoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "mojo" not in AVAILABLE_BACKENDS:
            pytest.skip("Mojo backend not built")

    @pytest.mark.parametrize("dimension", [2, 3, 4])
    @pytest.mark.parametrize("n", [20, 60])
    def test_parity(self, n: int, dimension: int) -> None:
        rng = np.random.default_rng(17 + n + dimension)
        series = rng.standard_normal(n)
        ref_codes, ref_te = _reference(series, dimension, 1)
        prev = _force("mojo")
        try:
            codes = ordinal_pattern_sequence(series, dimension, 1)
            te = transition_entropy(series, dimension, 1)
        finally:
            _reset(prev)
        np.testing.assert_array_equal(codes, ref_codes)
        # text-protocol round-trip amplifies the entropy log() floor
        assert abs(te - ref_te) < 1e-9


class TestCrossBackendConsistency:
    @pytest.mark.skipif(
        len(AVAILABLE_BACKENDS) < 2,
        reason="Only Python fallback available",
    )
    def test_all_backends_agree(self) -> None:
        rng = np.random.default_rng(2026)
        series = rng.standard_normal(120)
        ref_codes, ref_te = _reference(series, 3, 1)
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
                codes = ordinal_pattern_sequence(series, 3, 1)
                te = transition_entropy(series, 3, 1)
            finally:
                _reset(prev)
            np.testing.assert_array_equal(codes, ref_codes)
            assert abs(te - ref_te) <= atol
