# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity for ITPC

"""Cross-backend parity for :func:`compute_itpc` /
:func:`itpc_persistence`. Every available backend (Rust / Mojo /
Julia / Go / Python) must produce the same output as the Python
reference on the same input.

Tolerances: Rust / Julia / Go / Mojo all within ``1e-12`` — ITPC is
a simple `mean(cos)`/`mean(sin)` accumulator with no log/exp, and the
measured parity sits at ~5e-17 on this host (bit-equivalent).
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_type_hints

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _itpc_validation as itpc_validation,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._itpc_go import (
    compute_itpc_go,
    itpc_persistence_go,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._itpc_julia import (
    compute_itpc_julia,
    itpc_persistence_julia,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._itpc_mojo import (
    compute_itpc_mojo,
    itpc_persistence_mojo,
)
from scpn_phase_orchestrator.monitor import itpc as it_mod
from scpn_phase_orchestrator.monitor.itpc import (
    AVAILABLE_BACKENDS,
    compute_itpc,
    itpc_persistence,
)
from tests._runtime_owners import owner_params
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

ItpcKernel = Callable[[np.ndarray, int, int], object]
PersistenceKernel = Callable[[np.ndarray, int, int, np.ndarray], float]

TWO_PI = 2.0 * np.pi
ItpcBackend = Callable[[np.ndarray, object, object], np.ndarray]
PersistenceBackend = Callable[[np.ndarray, object, object, object], float]


DEFECTIVE_KERNEL = """
import os

def compute_itpc_rust(*arguments):
    if os.environ["ANSWER"] == "refusal":
        raise RuntimeError("no memory")
    return [float(number) for number in os.environ["ANSWER"].split()]

def itpc_persistence_rust(*arguments):
    return compute_itpc_rust()[0]
"""

DEFECTIVE_GO = """
#include <stdlib.h>
static int fill(int count, double *out) {
  char *rest = getenv("ANSWER");
  if (rest[0] == 'r') return 7;
  for (int i = 0; i < count; i++) out[i] = strtod(rest, &rest);
  return 0;
}
int ComputeITPC(const double *phases, int trials, int points, double *out) {
  return fill(points, out);
}
int ITPCPersistence(const double *phases, int trials, int points,
                    const long long *pauses, int count, double *out) {
  return fill(1, out);
}
"""


def test__itpc_validation_helper_is_directly_linked_to_backend_tests() -> None:
    """The shared validation helper module is exercised directly by these tests."""
    assert callable(itpc_validation.validate_compute_itpc_backend_inputs)
    assert callable(itpc_validation.expected_compute_itpc_backend_output)
    assert callable(itpc_validation.validate_itpc_persistence_backend_inputs)
    assert callable(itpc_validation.expected_itpc_persistence_backend_output)


def _as_callable(value: object) -> Callable[..., Any]:
    """Return a loaded kernel, asserting that it is callable."""
    assert callable(value)
    return value


def _force(backend: str) -> str:
    prev = it_mod.ACTIVE_BACKEND
    it_mod.ACTIVE_BACKEND = backend
    return prev


def _reset(prev: str) -> None:
    it_mod.ACTIVE_BACKEND = prev


def _reference_itpc(phases: np.ndarray) -> np.ndarray:
    prev = _force("python")
    try:
        return compute_itpc(phases)
    finally:
        _reset(prev)


def _reference_pers(phases: np.ndarray, idx: np.ndarray) -> float:
    prev = _force("python")
    try:
        return itpc_persistence(phases, idx)
    finally:
        _reset(prev)


def _problem(seed: int, n_trials: int = 30, n_tp: int = 80) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, TWO_PI, size=(n_trials, n_tp))


def test_backend_array_contracts_are_parameterised() -> None:
    """Backend array parameters carry precise float64 hints."""
    functions = (
        compute_itpc_go,
        compute_itpc_julia,
        compute_itpc_mojo,
        itpc_persistence_go,
        itpc_persistence_julia,
        itpc_persistence_mojo,
    )
    for fn in functions:
        hints = get_type_hints(fn)
        assert_precise_ndarray_hint(hints["phases_flat"])
        assert "float64" in str(hints["phases_flat"])
        if "pause_indices" in hints:
            assert_precise_ndarray_hint(hints["pause_indices"])
            assert "int64" in str(hints["pause_indices"])
        if fn.__name__.startswith("compute_itpc"):
            assert_precise_ndarray_hint(hints["return"])
            assert "float64" in str(hints["return"])


class TestDirectBackendBoundaryContracts:
    """Direct optional ITPC backends validate before runtime loading."""

    @pytest.mark.parametrize(
        "backend",
        [compute_itpc_go, compute_itpc_julia, compute_itpc_mojo],
    )
    @pytest.mark.parametrize(
        ("phases_flat", "n_trials", "n_tp", "match"),
        [
            (np.array([True, False]), 1, 2, "phases_flat"),
            (np.array([0.0, np.nan]), 1, 2, "phases_flat"),
            (np.array([0.0, 1.0], dtype=np.complex128), 1, 2, "real-valued"),
            (np.array([0.0, 1.0j], dtype=object), 1, 2, "real-valued"),
            (np.array(["0.0", "1.0"]), 1, 2, "numeric-string"),
            (np.array([0.0, "1.0"], dtype=object), 1, 2, "numeric-string"),
            (np.array([[0.0, 1.0]]), 1, 2, "one-dimensional"),
            (np.array([0.0, 1.0]), True, 2, "n_trials"),
            (np.array([0.0, 1.0]), -1, 2, "n_trials"),
            (np.array([0.0, 1.0]), 1, True, "n_tp"),
            (np.array([0.0, 1.0]), 1, -1, "n_tp"),
            (np.array([0.0, 1.0]), 2, 2, "n_trials\\*n_tp"),
        ],
    )
    def test_compute_validation_precedes_runtime_load(
        self,
        backend: ItpcBackend,
        phases_flat: np.ndarray,
        n_trials: object,
        n_tp: object,
        match: str,
    ) -> None:
        """Invalid ITPC input is refused before a runtime loads."""
        with pytest.raises(ValueError, match=match):
            backend(phases_flat, n_trials, n_tp)

    @pytest.mark.parametrize(
        "backend",
        [itpc_persistence_go, itpc_persistence_julia, itpc_persistence_mojo],
    )
    @pytest.mark.parametrize(
        ("phases_flat", "n_trials", "n_tp", "pause_indices", "match"),
        [
            (np.array([True, False]), 1, 2, np.array([0]), "phases_flat"),
            (np.array([0.0, np.inf]), 1, 2, np.array([0]), "phases_flat"),
            (np.array([0.0, 1.0j], dtype=object), 1, 2, np.array([0]), "real-valued"),
            (np.array(["0.0", "1.0"]), 1, 2, np.array([0]), "numeric-string"),
            (
                np.array([0.0, "1.0"], dtype=object),
                1,
                2,
                np.array([0]),
                "numeric-string",
            ),
            (np.array([0.0, 1.0]), True, 2, np.array([0]), "n_trials"),
            (np.array([0.0, 1.0]), 1, True, np.array([0]), "n_tp"),
            (np.array([0.0, 1.0]), 2, 2, np.array([0]), "n_trials\\*n_tp"),
            (np.array([0.0, 1.0]), 1, 2, np.array([[0]]), "pause_indices"),
            (np.array([0.0, 1.0]), 1, 2, np.array([True]), "pause_indices"),
            (np.array([0.0, 1.0]), 1, 2, np.array([0.5]), "pause_indices"),
        ],
    )
    def test_persistence_validation_precedes_runtime_load(
        self,
        backend: PersistenceBackend,
        phases_flat: np.ndarray,
        n_trials: object,
        n_tp: object,
        pause_indices: object,
        match: str,
    ) -> None:
        """Invalid persistence input is refused before a runtime loads."""
        with pytest.raises(ValueError, match=match):
            backend(phases_flat, n_trials, n_tp, pause_indices)

    @pytest.mark.parametrize(
        "backend",
        [itpc_persistence_go, itpc_persistence_julia, itpc_persistence_mojo],
    )
    @pytest.mark.parametrize(("n_trials", "n_tp"), [(0, 3), (2, 0)])
    def test_persistence_of_an_empty_trial_set_is_zero_like_the_reference(
        self, backend: PersistenceBackend, n_trials: int, n_tp: int
    ) -> None:
        """No trials or no time points carry no coherence, in every backend."""
        pause = np.array([0], dtype=np.int64)

        assert _reference_pers(np.zeros((n_trials, n_tp)), pause) == 0.0
        assert backend(np.zeros(0), n_trials, n_tp, pause) == 0.0

    def test_compute_rejects_in_range_backend_output_that_breaks_exact_itpc(
        self,
    ) -> None:
        """In-range ITPC output that differs from the reference is refused."""
        phases = np.array([0.0, 0.2, 1.5, 1.7], dtype=np.float64)
        expected = itpc_validation.expected_compute_itpc_backend_output(phases, 2, 2)
        wrong = np.zeros_like(expected)

        with pytest.raises(ValueError, match="exact reference"):
            itpc_validation.validate_compute_itpc_backend_output(
                wrong,
                2,
                expected=expected,
            )

    def test_persistence_rejects_in_range_backend_output_that_breaks_exact_itpc(
        self,
    ) -> None:
        """In-range persistence output that differs from the reference is refused."""
        phases = np.array([0.0, 0.2, 1.5, 1.7], dtype=np.float64)
        indices = np.array([0, 1], dtype=np.int64)
        expected = itpc_validation.expected_itpc_persistence_backend_output(
            phases,
            2,
            2,
            indices,
        )
        wrong = 0.0 if expected > 0.1 else 0.75

        with pytest.raises(ValueError, match="exact reference"):
            itpc_validation.validate_itpc_persistence_backend_output(
                wrong,
                expected=expected,
            )

    def test_backend_output_validators_reject_object_complex_aliases_as_non_real(
        self,
    ) -> None:
        """Object-dtype complex backend output is refused as non-real."""
        with pytest.raises(ValueError, match="real-valued"):
            itpc_validation.validate_compute_itpc_backend_output(
                np.array([0.5 + 0.25j], dtype=object),
                1,
            )

        with pytest.raises(ValueError, match="real-valued"):
            itpc_validation.validate_itpc_persistence_backend_output(
                np.array(0.5 + 0.25j, dtype=object),
            )


def _oracle_itpc(trials: list[list[float]]) -> list[float]:
    """Return ``|mean_k exp(iθ_kt)|`` per time point with ``cmath``, in plain loops."""
    n = len(trials)
    return [
        abs(sum(cmath.exp(1j * row[t]) for row in trials) / n)
        for t in range(len(trials[0]))
    ]


def _loader_case() -> tuple[np.ndarray, np.ndarray]:
    """Return seeded partly locked trials and pause indices."""
    rng = np.random.default_rng(31)
    base = np.linspace(0.0, 3.0, 12)
    phases = base + rng.normal(0.0, 0.7, (6, 12))
    return phases, np.array([2, 5, 5, 11], dtype=np.int64)


def test_rust_loader_returns_kernel_functions() -> None:
    """The compiled Rust loader returns ITPC and persistence kernels."""
    if "rust" not in it_mod.AVAILABLE_BACKENDS:
        pytest.skip("rust unavailable")
    loaded = it_mod._load_rust_fns()
    phases, indices = _loader_case()
    flat = np.ascontiguousarray(phases.ravel())
    expected = _oracle_itpc(phases.tolist())

    itpc_fn: ItpcKernel = _as_callable(loaded["itpc"])
    persistence_fn: PersistenceKernel = _as_callable(loaded["persistence"])
    itpc = np.asarray(itpc_fn(flat, 6, 12))
    persistence = persistence_fn(flat, 6, 12, indices)

    np.testing.assert_allclose(itpc, expected, rtol=0.0, atol=1e-12)
    pause = [expected[k] for k in indices.tolist()]
    assert float(persistence) == pytest.approx(math.fsum(pause) / len(pause), abs=1e-12)


@pytest.mark.parametrize(
    ("owner", "atol"), [("mojo", 1e-9), ("julia", 1e-12), ("go", 1e-12)]
)
def test_direct_loader_wrappers_return_backend_functions(
    owner: str, atol: float
) -> None:
    """Each installed optional loader returns kernels that follow the law."""
    if owner not in it_mod.AVAILABLE_BACKENDS:
        pytest.skip(f"{owner} unavailable")
    loader = {
        "mojo": it_mod._load_mojo_fns,
        "julia": it_mod._load_julia_fns,
        "go": it_mod._load_go_fns,
    }[owner]
    loaded = loader()
    phases, indices = _loader_case()
    expected = _oracle_itpc(phases.tolist())

    itpc_fn: ItpcKernel = _as_callable(loaded["itpc"])
    persistence_fn: PersistenceKernel = _as_callable(loaded["persistence"])
    itpc = np.asarray(itpc_fn(phases.ravel(), 6, 12))
    persistence = persistence_fn(phases.ravel(), 6, 12, indices)

    np.testing.assert_allclose(itpc, expected, rtol=0.0, atol=atol)
    pause = [expected[k] for k in indices.tolist()]
    assert float(persistence) == pytest.approx(math.fsum(pause) / len(pause), abs=atol)


ITPC_OWNERS = owner_params(("python", "rust", "mojo", "julia", "go"))


def _require_owner(owner: str) -> None:
    """Skip when ``owner`` is not installed in this interpreter."""
    if owner not in it_mod.AVAILABLE_BACKENDS:
        pytest.skip(f"{owner} unavailable")


@pytest.mark.parametrize("owner", ITPC_OWNERS)
def test_each_owner_computes_itpc_from_fortran_order_trials(owner: str) -> None:
    """Each owner computes ITPC from Fortran-order trials as from C-order ones."""
    _require_owner(owner)
    phases, _ = _loader_case()
    fortran = np.asfortranarray(phases)
    assert not fortran.flags.c_contiguous
    assert it_mod.itpc_backend("itpc", owner) == owner

    got = compute_itpc(fortran, backend=owner)

    np.testing.assert_allclose(
        got,
        _oracle_itpc(phases.tolist()),
        rtol=0.0,
        atol=1e-9 if owner == "mojo" else 1e-12,
    )


@pytest.mark.parametrize("owner", ITPC_OWNERS)
def test_each_owner_averages_itpc_over_pause_indices(owner: str) -> None:
    """Each owner averages ITPC over in-range pause indices, repeats included."""
    _require_owner(owner)
    phases, _ = _loader_case()
    indices = [11, 3, 3, -1, 40, 0]
    expected = _oracle_itpc(phases.tolist())
    kept = [expected[k] for k in indices if 0 <= k < 12]
    assert it_mod.itpc_backend("persistence", owner) == owner

    got = itpc_persistence(np.asfortranarray(phases), indices, backend=owner)

    assert got == pytest.approx(
        math.fsum(kept) / len(kept), abs=1e-9 if owner == "mojo" else 1e-12
    )


def test_named_owner_without_kernel_or_unknown_name_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A named owner without the kernel refuses; unknown names are ValueErrors."""
    monkeypatch.setattr(it_mod, "_BACKEND_FN_CACHE", {})
    monkeypatch.setitem(it_mod._LOADERS, "go", lambda: {"itpc": object()})
    with pytest.raises(RuntimeError, match="ITPC backend 'go' lacks persistence"):
        it_mod.itpc_backend("persistence", "go")
    with pytest.raises(ValueError, match="unknown ITPC backend"):
        compute_itpc(np.zeros((2, 3)), backend="cuda")
    with pytest.raises(ValueError, match="unknown ITPC backend"):
        itpc_persistence(np.zeros((2, 3)), [0], backend="cuda")
    with pytest.raises(ValueError, match="unknown ITPC operation"):
        it_mod.itpc_backend("coherence")


def test_output_check_refuses_a_coherence_of_another_length() -> None:
    with pytest.raises(ValueError, match=r"does not match \(2,\)"):
        itpc_validation.validate_compute_itpc_backend_output(np.array([0.1]), 2)


@unix_files
class TestDefectiveNativeFiles:
    """Every adapter refuses what a broken native file answers.

    Two trials 1.5 rad apart have the coherence cos(0.75) at both points.
    """

    ADAPTERS = "experimental.accelerators.monitor._itpc_"
    RIGHT = repr(math.cos(0.75))
    COHERENCE = "ITPC backend output"
    PERSISTENCE = "ITPC persistence backend output"
    WRONG = "diverged from exact reference"

    def _coherence(self, answer: str, owner: str) -> Call:
        function = f"{self.ADAPTERS}{owner}:compute_itpc_{owner}"
        return Call(answer, function, [[0.0, 0.0, 1.5, 1.5], 2, 2])

    def _persistence(self, answer: str, owner: str) -> Call:
        function = f"{self.ADAPTERS}{owner}:itpc_persistence_{owner}"
        return Call(answer, function, [[0.0, 0.0, 1.5, 1.5], 2, 2, [0, 1]])

    def _check_values(self, root: Path, owner: str, separator: str) -> None:
        coherence, *wrong_coherence = outcomes(
            root,
            [
                self._coherence(separator.join(answer), owner)
                for answer in (
                    [self.RIGHT, self.RIGHT],
                    ["0", "0"],
                    ["0.25", "1.25"],
                    ["0.25", "nan"],
                )
            ],
        )
        persistence, *wrong_persistence = outcomes(
            root,
            [self._persistence(a, owner) for a in (self.RIGHT, "0", "-0.1", "inf")],
        )

        assert coherence == pytest.approx([math.cos(0.75)] * 2, abs=1e-12)
        assert wrong_coherence == [
            f"{self.COHERENCE} {self.WRONG}",
            f"{self.COHERENCE} must lie in [0, 1]",
            f"{self.COHERENCE} must contain only finite values",
        ]
        assert persistence == pytest.approx(math.cos(0.75), abs=1e-12)
        assert wrong_persistence == [
            f"{self.PERSISTENCE} {self.WRONG}",
            f"{self.PERSISTENCE} must lie in [0, 1]",
            f"{self.PERSISTENCE} must be finite",
        ]

    def test_go_library(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libitpc.so", DEFECTIVE_GO)

        self._check_values(root, "go", " ")
        assert outcomes(
            root, [self._coherence("refusal", "go"), self._persistence("refusal", "go")]
        ) == ["Go ComputeITPC rc=7", "Go ITPCPersistence rc=7"]

    def test_mojo_program(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_program(root / "mojo" / "itpc_mojo")

        self._check_values(root, "mojo", "\n")
        assert outcomes(
            root,
            [
                self._coherence("refusal", "mojo"),
                self._coherence("", "mojo"),
                self._coherence("0.25\n0.5\n0.75\n", "mojo"),
                self._coherence("0.25\n\n0.5\n", "mojo"),
                self._persistence("none", "mojo"),
            ],
        ) == [
            "Mojo itpc returned exit 1: no memory",
            "Mojo ITPC must emit exactly 2 scalar line(s), got 0",
            "Mojo ITPC must emit exactly 2 scalar line(s), got 3",
            "Mojo ITPC must emit exactly 2 scalar line(s), got 3",
            "Mojo PERS emitted a non-scalar ITPC value: 'none'",
        ]

    def test_owners_behind_the_public_functions(self, tmp_path: Path) -> None:
        """A named owner that is wrong, failing or absent refuses, without NumPy."""
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(root, DEFECTIVE_KERNEL)
        trials: list[object] = [[0.0, 0.0], [1.5, 1.5]]

        coherence, *refusals = outcomes(
            root,
            [
                Call(answer, "monitor.itpc:compute_itpc", [trials], {"backend": owner})
                for answer, owner in (
                    (f"{self.RIGHT} {self.RIGHT}", "rust"),
                    ("0 0", "rust"),
                    ("refusal", "rust"),
                    ("", "go"),
                )
            ],
        )
        persistence, *more_refusals = outcomes(
            root,
            [
                Call(
                    answer,
                    "monitor.itpc:itpc_persistence",
                    [trials, [0, 1]],
                    {"backend": owner},
                )
                for answer, owner in (
                    (self.RIGHT, "rust"),
                    ("0", "rust"),
                    ("refusal", "rust"),
                    ("", "go"),
                )
            ],
        )

        assert coherence == pytest.approx([math.cos(0.75)] * 2, abs=1e-12)
        assert persistence == pytest.approx(math.cos(0.75), abs=1e-12)
        for texts, output in (
            (refusals, self.COHERENCE),
            (more_refusals, self.PERSISTENCE),
        ):
            assert texts == [
                f"{output} {self.WRONG}",
                "ITPC backend 'rust' failed",
                "ITPC backend 'go' unavailable",
            ]


class TestRustParity:
    """Rust agrees with the NumPy law."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "rust" not in AVAILABLE_BACKENDS:
            pytest.skip("Rust backend not built")

    @given(
        n_trials=st.integers(min_value=2, max_value=60),
        n_tp=st.integers(min_value=1, max_value=120),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=10,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_itpc(self, n_trials: int, n_tp: int, seed: int) -> None:
        """ITPC agrees with the NumPy law."""
        phases = _problem(seed, n_trials, n_tp)
        ref = _reference_itpc(phases)
        prev = _force("rust")
        try:
            result = compute_itpc(phases)
        finally:
            _reset(prev)
        np.testing.assert_allclose(result, ref, atol=1e-12)

    def test_persistence(self) -> None:
        """Persistence agrees with the NumPy law."""
        phases = _problem(7)
        idx = np.array([5, 10, 25, 40, 75])
        ref = _reference_pers(phases, idx)
        prev = _force("rust")
        try:
            result = itpc_persistence(phases, idx)
        finally:
            _reset(prev)
        assert abs(result - ref) < 1e-12


class TestJuliaParity:
    """Julia agrees with the NumPy law."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "julia" not in AVAILABLE_BACKENDS:
            pytest.skip("Julia backend not available")

    @pytest.mark.parametrize("seed", [0, 42])
    def test_itpc(self, seed: int) -> None:
        """ITPC agrees with the NumPy law."""
        phases = _problem(seed)
        ref = _reference_itpc(phases)
        prev = _force("julia")
        try:
            result = compute_itpc(phases)
        finally:
            _reset(prev)
        np.testing.assert_allclose(result, ref, atol=1e-12)


class TestGoParity:
    """Go agrees with the NumPy law."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "go" not in AVAILABLE_BACKENDS:
            pytest.skip("Go backend not built")

    @given(
        n_trials=st.integers(min_value=2, max_value=40),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=6,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_itpc(self, n_trials: int, seed: int) -> None:
        """ITPC agrees with the NumPy law."""
        phases = _problem(seed, n_trials=n_trials)
        ref = _reference_itpc(phases)
        prev = _force("go")
        try:
            result = compute_itpc(phases)
        finally:
            _reset(prev)
        np.testing.assert_allclose(result, ref, atol=1e-12)

    def test_persistence(self) -> None:
        """Persistence agrees with the NumPy law."""
        phases = _problem(11)
        idx = np.array([0, 15, 30, 60])
        ref = _reference_pers(phases, idx)
        prev = _force("go")
        try:
            result = itpc_persistence(phases, idx)
        finally:
            _reset(prev)
        assert abs(result - ref) < 1e-12


class TestMojoParity:
    """Mojo agrees with the NumPy law."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "mojo" not in AVAILABLE_BACKENDS:
            pytest.skip("Mojo backend not built")

    @pytest.mark.parametrize("seed", [0, 77])
    def test_itpc(self, seed: int) -> None:
        """ITPC agrees with the NumPy law."""
        phases = _problem(seed)
        ref = _reference_itpc(phases)
        prev = _force("mojo")
        try:
            result = compute_itpc(phases)
        finally:
            _reset(prev)
        # ITPC has no log / exp amplification — bit-equivalent even
        # across the text round-trip.
        np.testing.assert_allclose(result, ref, atol=1e-9)

    def test_persistence(self) -> None:
        """Persistence agrees with the NumPy law."""
        phases = _problem(99)
        idx = np.array([2, 8, 16, 40])
        ref = _reference_pers(phases, idx)
        prev = _force("mojo")
        try:
            result = itpc_persistence(phases, idx)
        finally:
            _reset(prev)
        assert abs(result - ref) < 1e-9


class TestCrossBackendConsistency:
    """All available owners agree with each other."""

    @pytest.mark.skipif(
        len(AVAILABLE_BACKENDS) < 2,
        reason="Only Python fallback available",
    )
    def test_all_backends_agree(self) -> None:
        """Every available owner gives the same ITPC within tolerance."""
        phases = _problem(2026, n_trials=40, n_tp=100)
        idx = np.array([5, 25, 50, 75, 95])
        ref_itpc = _reference_itpc(phases)
        ref_pers = _reference_pers(phases, idx)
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
                itpc_v = compute_itpc(phases)
                pers_v = itpc_persistence(phases, idx)
            finally:
                _reset(prev)
            np.testing.assert_allclose(
                itpc_v,
                ref_itpc,
                atol=tolerances[backend],
                err_msg=f"{backend} ITPC diverged from python",
            )
            assert abs(pers_v - ref_pers) <= tolerances[backend], (
                f"{backend} persistence diverged: {pers_v} vs {ref_pers}"
            )
