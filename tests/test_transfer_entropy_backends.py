# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity for transfer entropy

"""Per-backend parity tests for ``monitor/transfer_entropy.py``."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import get_type_hints

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _te_go,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _te_validation as te_validation,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._te_go import (
    phase_te_go,
    te_matrix_go,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._te_julia import (
    phase_te_julia,
    te_matrix_julia,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._te_mojo import (
    phase_te_mojo,
    te_matrix_mojo,
)
from scpn_phase_orchestrator.monitor import transfer_entropy as te_mod
from scpn_phase_orchestrator.monitor.transfer_entropy import (
    AVAILABLE_BACKENDS,
    phase_transfer_entropy,
    transfer_entropy_matrix,
)
from tests._runtime_owners import NEEDS_KERNEL, owner_params
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    unix_files,
    write_kernel,
    write_library,
    write_program,
)
from tests.transfer_entropy_oracle import oracle_phase_te, oracle_te_matrix
from tests.typing_contracts import assert_precise_ndarray_hint

TWO_PI = 2.0 * np.pi


DEFECTIVE_KERNEL = """
import os

def transfer_entropy_matrix_rust(*arguments):
    if os.environ["ANSWER"] == "refusal":
        raise RuntimeError("no memory")
    return [float(number) for number in os.environ["ANSWER"].split()]

def phase_transfer_entropy_rust(*arguments):
    return transfer_entropy_matrix_rust()[0]
"""

DEFECTIVE_GO = """
#include <stdlib.h>
static int fill(int count, double *out) {
  char *rest = getenv("ANSWER");
  if (rest[0] == 'r') return 7;
  for (int i = 0; i < count; i++) out[i] = strtod(rest, &rest);
  return 0;
}
int PhaseTransferEntropy(const double *source, const double *target, int n, int bins,
                         double *out) {
  return fill(1, out);
}
int TransferEntropyMatrix(const double *series, int oscillators, int n, int bins,
                          double *out) {
  return fill(oscillators * oscillators, out);
}
"""


def test__te_validation_helper_is_directly_linked_to_backend_tests() -> None:
    assert callable(te_validation.validate_phase_te_backend_inputs)
    assert callable(te_validation.expected_phase_te_backend_output)
    assert callable(te_validation.validate_te_matrix_backend_inputs)
    assert callable(te_validation.expected_te_matrix_backend_output)


def _force(backend: str) -> str:
    prev = te_mod.ACTIVE_BACKEND
    te_mod.ACTIVE_BACKEND = backend
    return prev


def _reset(prev: str) -> None:
    te_mod.ACTIVE_BACKEND = prev


def _reference_te(src: np.ndarray, tgt: np.ndarray, n_bins: int) -> float:
    prev = _force("python")
    try:
        return phase_transfer_entropy(src, tgt, n_bins)
    finally:
        _reset(prev)


def _reference_matrix(series: np.ndarray, n_bins: int) -> np.ndarray:
    prev = _force("python")
    try:
        return transfer_entropy_matrix(series, n_bins)
    finally:
        _reset(prev)


def test_backend_array_contracts_are_parameterised() -> None:
    functions = (
        phase_te_go,
        te_matrix_go,
        phase_te_julia,
        te_matrix_julia,
        phase_te_mojo,
        te_matrix_mojo,
    )
    for fn in functions:
        hints = get_type_hints(fn)
        checked_hints = [
            value
            for key, value in hints.items()
            if key in {"source", "target", "phase_series"}
        ]
        if fn.__name__.startswith("te_matrix"):
            checked_hints.append(hints["return"])
        for hint in checked_hints:
            assert_precise_ndarray_hint(hint)
            assert "float64" in str(hint)


def test_backend_resolution_records_first_available_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def unavailable(name: str) -> Callable[[], dict[str, object]]:
        def _loader() -> dict[str, object]:
            calls.append(name)
            raise ImportError(name)

        return _loader

    def rust_loader() -> dict[str, object]:
        calls.append("rust")
        return {
            "phase_te": lambda _src, _tgt, _bins: 0.125,
            "te_matrix": lambda _flat, n_osc, _n_time, _bins: np.eye(n_osc).ravel(),
        }

    # Resolution caches what it loads; isolate the cache so the stand-in
    # kernels cannot leak into later tests that name the real Rust owner.
    monkeypatch.setattr(te_mod, "_BACKEND_CACHE", {})
    monkeypatch.setitem(te_mod._LOADERS, "rust", rust_loader)
    monkeypatch.setitem(te_mod._LOADERS, "mojo", unavailable("mojo"))
    monkeypatch.setitem(te_mod._LOADERS, "julia", unavailable("julia"))
    monkeypatch.setitem(te_mod._LOADERS, "go", unavailable("go"))

    active, available = te_mod._resolve_backends()

    assert active == "rust"
    assert available == ["rust", "python"]
    assert calls == ["rust", "mojo", "julia", "go"]


@NEEDS_KERNEL
def test_rust_loader_exposes_phase_and_matrix_kernels() -> None:
    """The compiled Rust loader's kernels match the counting oracle."""
    if "rust" not in te_mod.AVAILABLE_BACKENDS:
        pytest.skip("rust unavailable")
    kernels = te_mod._load_rust_fns()
    rng = np.random.default_rng(131)
    series = np.cumsum(rng.normal(0.4, 0.6, (3, 120)), axis=1)
    phase_te = kernels["phase_te"]
    te_matrix = kernels["te_matrix"]
    assert callable(phase_te) and callable(te_matrix)
    assert float(phase_te(series[0], series[1], 5)) == pytest.approx(
        oracle_phase_te(series[0].tolist(), series[1].tolist(), 5), abs=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(te_matrix(series.ravel(), 3, 120, 5)).reshape(3, 3),
        oracle_te_matrix(series.tolist(), 5),
        rtol=0.0,
        atol=1e-12,
    )


def test_julia_loader_exposes_direct_bridge_callables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(te_mod, "require_juliacall_main", lambda: None)

    kernels = te_mod._load_julia_fns()

    assert kernels["phase_te"] is phase_te_julia
    assert kernels["te_matrix"] is te_matrix_julia


@pytest.mark.parametrize(
    "owner", owner_params(["python", "rust", "mojo", "julia", "go"])
)
def test_dispatch_calls_active_backend_with_contiguous_arrays(owner: str) -> None:
    """Strided inputs reach every named owner and still match the oracle."""
    if owner not in te_mod.AVAILABLE_BACKENDS:
        pytest.skip(f"{owner} unavailable")
    rng = np.random.default_rng(137)
    wide = np.cumsum(rng.normal(0.3, 0.5, (3, 200)), axis=1)
    src, tgt = wide[0, ::2], wide[1, 1::2]
    series = wide[:, ::2]
    assert not src.flags.c_contiguous and not series.flags.c_contiguous
    atol = 1e-9 if owner == "mojo" else 1e-12

    assert phase_transfer_entropy(src, tgt, n_bins=7, backend=owner) == pytest.approx(
        oracle_phase_te(src.tolist(), tgt.tolist(), 7), abs=atol
    )
    np.testing.assert_allclose(
        transfer_entropy_matrix(series, n_bins=5, backend=owner),
        oracle_te_matrix(series.tolist(), 5),
        rtol=0.0,
        atol=atol,
    )


@unix_files
class TestDefectiveNativeFiles:
    """Every adapter refuses what a broken native file answers."""

    ADAPTERS = "experimental.accelerators.monitor._te_"
    SOURCE: list[object] = [0.1, 0.1, 4.0, 0.1, 4.0, 4.0, 0.1, 4.0]
    TARGET: list[object] = [0.1, 0.1, 0.1, 4.0, 0.1, 4.0, 4.0, 0.1]
    PAIR = "transfer entropy backend output"
    MATRIX = "transfer entropy matrix backend output"
    WRONG = "diverged from exact transfer-entropy reference"

    def _right(self) -> tuple[float, list[str]]:
        """Return the entropy of the pair and the four entries of the matrix."""
        source, target = np.array(self.SOURCE), np.array(self.TARGET)
        forth = _reference_te(source, target, 2)
        entries = _reference_matrix(np.vstack([source, target]), 2).ravel().tolist()
        assert forth > 0.1
        return forth, [repr(entry) for entry in entries]

    def _pair(self, answer: str, owner: str) -> Call:
        function = f"{self.ADAPTERS}{owner}:phase_te_{owner}"
        return Call(answer, function, [self.SOURCE, self.TARGET, 2])

    def _matrix(self, answer: str, owner: str) -> Call:
        function = f"{self.ADAPTERS}{owner}:te_matrix_{owner}"
        return Call(answer, function, [[*self.SOURCE, *self.TARGET], 2, 8, 2])

    def _check_values(self, root: Path, owner: str, separator: str) -> None:
        forth, entries = self._right()
        pair, *wrong_pairs = outcomes(
            root, [self._pair(a, owner) for a in (repr(forth), "0", "-0.1", "2")]
        )
        matrix, *wrong_matrices = outcomes(
            root,
            [
                self._matrix(separator.join(answer), owner)
                for answer in (
                    entries,
                    ["0"] * 4,
                    ["0.1", *entries[1:]],
                    ["0", "-0.1", "0", "0"],
                    ["0", "2", "0", "0"],
                    ["0", "nan", "0", "0"],
                )
            ],
        )

        assert pair == pytest.approx(forth, abs=1e-12)
        assert wrong_pairs == [
            f"{self.PAIR} {self.WRONG}",
            f"{self.PAIR} must be non-negative",
            f"{self.PAIR} must not exceed log(n_bins)",
        ]
        np.testing.assert_allclose(
            np.ravel(np.asarray(matrix)),
            [float(entry) for entry in entries],
            atol=1e-12,
        )
        assert wrong_matrices == [
            f"{self.MATRIX} {self.WRONG}",
            f"{self.MATRIX} diagonal must be zero",
            f"{self.MATRIX} must be non-negative",
            f"{self.MATRIX} must not exceed log(n_bins)",
            f"{self.MATRIX} must be finite",
        ]

    def test_go_library(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libtransfer_entropy.so", DEFECTIVE_GO)

        self._check_values(root, "go", " ")
        assert outcomes(
            root, [self._pair("refusal", "go"), self._matrix("refusal", "go")]
        ) == ["Go PhaseTransferEntropy rc=7", "Go TransferEntropyMatrix rc=7"]

    def test_mojo_program(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_program(root / "mojo" / "transfer_entropy_mojo")

        self._check_values(root, "mojo", "\n")
        assert outcomes(
            root,
            [
                self._pair("refusal", "mojo"),
                self._pair("", "mojo"),
                self._pair("0.1\n0.2\n", "mojo"),
                self._matrix("0\n\n0.1\n0\n0\n", "mojo"),
                self._pair("none", "mojo"),
            ],
        ) == [
            "Mojo transfer_entropy returned exit 1: no memory",
            "Mojo PTE must emit exactly 1 scalar line(s), got 0",
            "Mojo PTE must emit exactly 1 scalar line(s), got 2",
            "Mojo MAT must emit exactly 4 scalar line(s), got 5",
            "Mojo PTE emitted a non-scalar transfer-entropy value: 'none'",
        ]

    def test_owners_behind_the_public_functions(self, tmp_path: Path) -> None:
        """A named owner that is wrong, failing or absent refuses, without NumPy."""
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(root, DEFECTIVE_KERNEL)
        forth, entries = self._right()
        module = "monitor.transfer_entropy"

        pair, *pair_refusals = outcomes(
            root,
            [
                Call(
                    answer,
                    f"{module}:phase_transfer_entropy",
                    [self.SOURCE, self.TARGET, 2],
                    {"backend": owner},
                )
                for answer, owner in (
                    (repr(forth), "rust"),
                    ("0", "rust"),
                    ("refusal", "rust"),
                    ("", "go"),
                )
            ],
        )
        matrix, *matrix_refusals = outcomes(
            root,
            [
                Call(
                    answer,
                    f"{module}:transfer_entropy_matrix",
                    [[self.SOURCE, self.TARGET], 2],
                    {"backend": owner},
                )
                for answer, owner in (
                    (" ".join(entries), "rust"),
                    ("0 0 0 0", "rust"),
                    ("refusal", "rust"),
                    ("", "go"),
                )
            ],
        )

        assert pair == pytest.approx(forth, abs=1e-12)
        np.testing.assert_allclose(
            np.ravel(np.asarray(matrix)),
            [float(entry) for entry in entries],
            atol=1e-12,
        )
        failures = [
            "transfer-entropy backend 'rust' failed",
            "transfer-entropy backend 'go' unavailable",
        ]
        assert pair_refusals == [
            "backend transfer entropy diverged from exact reference",
            *failures,
        ]
        assert matrix_refusals == [
            "transfer entropy matrix diverged from exact reference",
            *failures,
        ]


class TestRustParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        try:
            rust_spec = importlib.util.find_spec("spo_kernel")
        except (ImportError, ValueError):
            rust_spec = None
        if rust_spec is None:
            pytest.skip("Rust backend not built")
        te_mod._BACKEND_CACHE.pop("rust", None)
        try:
            te_mod._load_rust_fns()
        except (ImportError, RuntimeError, OSError):
            pytest.skip("Rust transfer-entropy backend not built")

    @given(
        n=st.integers(min_value=50, max_value=400),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=10,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_phase_te(self, n: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        src = rng.uniform(0.0, TWO_PI, size=n)
        tgt = 0.5 * np.roll(src, -1) + 0.5 * rng.uniform(0.0, TWO_PI, size=n)
        ref = _reference_te(src, tgt, 16)
        prev = _force("rust")
        try:
            result = phase_transfer_entropy(src, tgt, 16)
        finally:
            _reset(prev)
        assert abs(result - ref) < 1e-12

    def test_matrix(self) -> None:
        rng = np.random.default_rng(0)
        n_osc, n_time = 6, 200
        series = rng.uniform(0.0, TWO_PI, size=(n_osc, n_time))
        ref = _reference_matrix(series, 8)
        prev = _force("rust")
        try:
            result = transfer_entropy_matrix(series, 8)
        finally:
            _reset(prev)
        np.testing.assert_allclose(result, ref, atol=1e-12)


class TestJuliaParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "julia" not in AVAILABLE_BACKENDS:
            pytest.skip("Julia backend not available")

    @pytest.mark.parametrize("n", [100, 400])
    def test_phase_te(self, n: int) -> None:
        rng = np.random.default_rng(7 + n)
        src = rng.uniform(0.0, TWO_PI, size=n)
        tgt = rng.uniform(0.0, TWO_PI, size=n)
        ref = _reference_te(src, tgt, 12)
        prev = _force("julia")
        try:
            result = phase_transfer_entropy(src, tgt, 12)
        finally:
            _reset(prev)
        assert abs(result - ref) < 1e-12


class TestGoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "go" not in AVAILABLE_BACKENDS:
            pytest.skip("Go backend not built")

    @given(
        n=st.integers(min_value=50, max_value=300),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=8,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_phase_te(self, n: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        src = rng.uniform(0.0, TWO_PI, size=n)
        tgt = rng.uniform(0.0, TWO_PI, size=n)
        ref = _reference_te(src, tgt, 16)
        prev = _force("go")
        try:
            result = phase_transfer_entropy(src, tgt, 16)
        finally:
            _reset(prev)
        assert abs(result - ref) < 1e-12

    def test_direct_phase_te_of_two_samples_is_zero_after_library_load(self) -> None:
        """The Go bridge loads its library, then answers a short series with 0.0.

        Two samples leave no history window. The public monitor returns 0.0
        before dispatch, so only a direct bridge call reaches this branch.
        """
        src = np.array([0.1, 0.4])
        tgt = np.array([0.2, 0.3])
        assert phase_te_go(src, tgt, 16) == 0.0
        assert vars(_te_go)["_LIB"] is not None
        assert phase_transfer_entropy(src, tgt, 16, backend="python") == 0.0


class TestMojoParity:
    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "mojo" not in AVAILABLE_BACKENDS:
            pytest.skip("Mojo backend not built")

    @pytest.mark.parametrize("n", [80, 200])
    def test_phase_te(self, n: int) -> None:
        rng = np.random.default_rng(17 + n)
        src = rng.uniform(0.0, TWO_PI, size=n)
        tgt = rng.uniform(0.0, TWO_PI, size=n)
        ref = _reference_te(src, tgt, 12)
        prev = _force("mojo")
        try:
            result = phase_transfer_entropy(src, tgt, 12)
        finally:
            _reset(prev)
        assert abs(result - ref) < 1e-9


class TestCrossBackendConsistency:
    @pytest.mark.skipif(
        len(AVAILABLE_BACKENDS) < 2,
        reason="Only Python fallback available",
    )
    def test_all_backends_agree(self) -> None:
        rng = np.random.default_rng(2026)
        n = 250
        src = rng.uniform(0.0, TWO_PI, size=n)
        tgt = rng.uniform(0.0, TWO_PI, size=n)
        ref = _reference_te(src, tgt, 16)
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
                result = phase_transfer_entropy(src, tgt, 16)
            finally:
                _reset(prev)
            assert abs(result - ref) <= tolerances[backend]


class TestDirectBackendBoundaryContracts:
    @pytest.mark.parametrize("value", [0.0, 0.25, np.log(4) + 5.0e-13])
    def test_pairwise_te_backend_output_accepts_entropy_bounds(
        self,
        value: float,
    ) -> None:
        assert te_validation.validate_te_backend_output(value, n_bins=4) >= 0.0

    @pytest.mark.parametrize(
        "value",
        [
            "0.1",
            np.array("0.1"),
            "not-a-scalar",
            np.bool_(False),
            -1.0e-3,
            np.inf,
            np.log(4) + 1.0e-3,
            0.1 + 0.0j,
            np.array([0.1]),
        ],
    )
    def test_pairwise_te_backend_output_rejects_invalid_scalars(
        self,
        value: object,
    ) -> None:
        with pytest.raises(ValueError, match="transfer entropy backend output"):
            te_validation.validate_te_backend_output(value, n_bins=4)

    def test_pairwise_te_backend_output_rejects_numeric_string_expected(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="expected.*numeric-string"):
            te_validation.validate_te_backend_output(
                0.0,
                n_bins=4,
                expected="0.0",
            )

    def test_pairwise_te_backend_output_rejects_nonnumeric_expected(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="expected.*numeric"):
            te_validation.validate_te_backend_output(
                0.0,
                n_bins=4,
                expected=object(),
            )

    def test_pairwise_te_backend_output_rejects_vector_expected(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="expected.*scalar"):
            te_validation.validate_te_backend_output(
                0.0,
                n_bins=4,
                expected=np.array([0.0], dtype=np.float64),
            )

    def test_pairwise_te_backend_output_rejects_exact_estimator_divergence(
        self,
    ) -> None:
        source = np.array([0.1, 0.1, 4.0, 0.1, 4.0, 4.0, 0.1, 4.0])
        target = np.array([0.1, 0.1, 0.1, 4.0, 0.1, 4.0, 4.0, 0.1])
        expected = te_validation.expected_phase_te_backend_output(source, target, 2)
        assert expected > 0.0

        with pytest.raises(ValueError, match="exact transfer-entropy reference"):
            te_validation.validate_te_backend_output(
                0.0,
                n_bins=2,
                expected=expected,
            )

    def test_te_matrix_backend_output_accepts_directed_matrix(self) -> None:
        matrix = te_validation.validate_te_matrix_backend_output(
            np.array(
                [
                    0.0,
                    0.25,
                    0.5,
                    0.125,
                    0.0,
                    0.375,
                    0.2,
                    0.3,
                    0.0,
                ],
            ),
            n_osc=3,
            n_bins=4,
        )

        assert matrix.shape == (3, 3)
        np.testing.assert_allclose(np.diag(matrix), 0.0, atol=0.0)

    @pytest.mark.parametrize(
        ("matrix", "match"),
        [
            (np.array([0.0, 0.1, 0.2]), "size"),
            (np.array([[0.0, np.nan], [0.1, 0.0]]), "finite"),
            (np.array([[0.0, -0.1], [0.1, 0.0]]), "non-negative"),
            (np.array([[0.0, np.log(4) + 1.0], [0.1, 0.0]]), "log"),
            (np.array([[0.1, 0.0], [0.0, 0.0]]), "diagonal"),
            (np.array([[False, 0.1], [0.2, False]], dtype=object), "boolean"),
            (np.array([["0.0", "0.1"], ["0.2", "0.0"]], dtype=str), "numeric-string"),
            (
                np.array([["not-a-te", "0.1"], ["0.2", "0.0"]], dtype=object),
                "numeric",
            ),
            (np.array([[0.0, 0.1j], [0.2j, 0.0]]), "real"),
        ],
    )
    def test_te_matrix_backend_output_rejects_invalid_payloads(
        self,
        matrix: np.ndarray,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            te_validation.validate_te_matrix_backend_output(
                matrix,
                n_osc=2,
                n_bins=4,
            )

    def test_te_matrix_backend_output_rejects_exact_estimator_divergence(
        self,
    ) -> None:
        source = np.array([0.1, 0.1, 4.0, 0.1, 4.0, 4.0, 0.1, 4.0])
        target = np.array([0.1, 0.1, 0.1, 4.0, 0.1, 4.0, 4.0, 0.1])
        series = np.vstack([source, target])
        expected = te_validation.expected_te_matrix_backend_output(
            series.ravel(),
            2,
            source.size,
            2,
        )
        wrong = np.zeros_like(expected)
        assert expected[0, 1] > 0.0

        with pytest.raises(ValueError, match="exact transfer-entropy reference"):
            te_validation.validate_te_matrix_backend_output(
                wrong,
                n_osc=2,
                n_bins=2,
                expected=expected,
            )

    def test_te_matrix_backend_output_rejects_numeric_string_expected(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="expected.*numeric-string"):
            te_validation.validate_te_matrix_backend_output(
                np.zeros((2, 2), dtype=np.float64),
                n_osc=2,
                n_bins=4,
                expected=np.array([["0.0", "0.1"], ["0.2", "0.0"]], dtype=str),
            )

    def test_te_matrix_backend_output_rejects_nonnumeric_expected(
        self,
    ) -> None:
        with pytest.raises(ValueError, match="expected.*numeric"):
            te_validation.validate_te_matrix_backend_output(
                np.zeros((2, 2), dtype=np.float64),
                n_osc=2,
                n_bins=4,
                expected=np.array([["not-a-te", "0.1"], ["0.2", "0.0"]], dtype=object),
            )

    @pytest.mark.parametrize(
        ("fn", "label"),
        [
            (phase_te_go, "go"),
            (phase_te_julia, "julia"),
            (phase_te_mojo, "mojo"),
        ],
    )
    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            ("source", np.array([0.0, np.bool_(True)], dtype=object), "source"),
            ("source", np.array(["0.0", "0.1", "0.2"], dtype=str), "numeric-string"),
            ("source", np.array(["not-a-phase", "0.1"], dtype=object), "source"),
            ("source", np.array([[0.0, 0.1]], dtype=np.float64), "one-dimensional"),
            ("target", np.array([0.0, "0.1", 0.2], dtype=object), "numeric-string"),
            ("target", np.array([0.0, np.inf], dtype=np.float64), "target"),
            ("source", np.array([0.0 + 0.0j, 1.0 + 0.0j]), "source"),
            ("n_bins", np.bool_(True), "n_bins"),
            ("n_bins", 1, "n_bins"),
        ],
    )
    def test_phase_backend_rejects_invalid_inputs_before_runtime_load(
        self,
        fn: Callable[..., object],
        label: str,
        field: str,
        value: object,
        match: str,
    ) -> None:
        kwargs: dict[str, object] = {
            "source": np.array([0.0, 0.1, 0.2], dtype=np.float64),
            "target": np.array([0.2, 0.3, 0.4], dtype=np.float64),
            "n_bins": 4,
        }
        kwargs[field] = value

        with pytest.raises(ValueError, match=match):
            fn(**kwargs)

    @pytest.mark.parametrize(
        ("fn", "label"),
        [
            (te_matrix_go, "go"),
            (te_matrix_julia, "julia"),
            (te_matrix_mojo, "mojo"),
        ],
    )
    @pytest.mark.parametrize(
        ("field", "value", "match"),
        [
            (
                "phase_series",
                np.array([0.0, np.bool_(True)], dtype=object),
                "phase_series",
            ),
            (
                "phase_series",
                np.array(["0.0", "0.1", "0.2", "0.3"], dtype=str),
                "numeric-string",
            ),
            (
                "phase_series",
                np.array(["not-a-phase", "0.1", "0.2", "0.3"], dtype=object),
                "phase_series",
            ),
            ("phase_series", np.array([0.0, 0.1], dtype=np.float64), "phase_series"),
            ("phase_series", np.array([0.0 + 0.0j, 1.0 + 0.0j]), "phase_series"),
            (
                "phase_series",
                np.array([0.0, np.nan, 0.2, 0.3], dtype=np.float64),
                "phase_series",
            ),
            ("n_osc", np.bool_(True), "n_osc"),
            ("n_time", np.bool_(True), "n_time"),
            ("n_bins", np.bool_(True), "n_bins"),
            ("n_bins", 1, "n_bins"),
        ],
    )
    def test_matrix_backend_rejects_invalid_inputs_before_runtime_load(
        self,
        fn: Callable[..., object],
        label: str,
        field: str,
        value: object,
        match: str,
    ) -> None:
        kwargs: dict[str, object] = {
            "phase_series": np.array([0.0, 0.1, 0.2, 0.3], dtype=np.float64),
            "n_osc": 2,
            "n_time": 2,
            "n_bins": 4,
        }
        kwargs[field] = value

        with pytest.raises(ValueError, match=match):
            fn(**kwargs)

    def test_expected_pairwise_te_backend_output_returns_zero_for_short_series(
        self,
    ) -> None:
        source = np.array([0.0, 0.1], dtype=np.float64)
        target = np.array([0.2, 0.3], dtype=np.float64)

        assert te_validation.expected_phase_te_backend_output(source, target, 4) == 0.0

    def test_te_validation_alias_probes_are_defensive(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        assert te_validation._is_numeric_string_alias(0.0) is False

        def raising_asarray(
            _value: object, *_args: object, **_kwargs: object
        ) -> object:
            raise TypeError("cannot inspect")

        monkeypatch.setattr(np, "asarray", raising_asarray)

        assert te_validation._contains_boolean_alias(object()) is False
        assert te_validation._contains_numeric_string_alias(object()) is False
