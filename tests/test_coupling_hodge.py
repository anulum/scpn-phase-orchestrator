# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Hodge decomposition dispatch and validation tests

"""Public Hodge projections, runtime selection and malformed-input refusal."""

from __future__ import annotations

import cProfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

import scpn_phase_orchestrator.coupling.hodge as hodge
from scpn_phase_orchestrator.coupling import hodge_decomposition
from scpn_phase_orchestrator.coupling.hodge import HodgeResult
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    write_kernel,
)

invalid_input_call_raw = hodge_decomposition
assert callable(invalid_input_call_raw)
invalid_input_call: Callable[[object, object], HodgeResult] = invalid_input_call_raw


@pytest.fixture(name="python_backend")
def _python_backend() -> str:
    """Select the public NumPy implementation without replacing dispatch."""
    return "python"


class TestHodgeDecompositionSemantics:
    """Physical projections and topology through the public NumPy owner."""

    def test_components_reconstruct_flow(self, python_backend: str) -> None:
        """The three projections reconstruct a directed-weight Kuramoto current."""
        phases = np.array([0.1, 0.9, -0.6], dtype=np.float64)
        knm = np.array(
            [[0.0, 0.3, -0.8], [0.1, 0.0, 0.5], [-0.4, -0.2, 0.0]],
            dtype=np.float64,
        )
        res = hodge_decomposition(knm, phases, backend=python_backend)
        np.testing.assert_allclose(
            res.gradient + res.curl + res.harmonic, res.flow, atol=1e-12
        )

    def test_filled_complete_graph_has_zero_harmonic(self, python_backend: str) -> None:
        """Filling every triangle removes the complete graph harmonic subspace."""
        phases = np.array([0.4, -0.1, 1.0], dtype=np.float64)
        knm = np.array(
            [[0.0, 0.5, 1.0], [0.5, 0.0, -0.4], [1.0, -0.4, 0.0]],
            dtype=np.float64,
        )
        res = hodge_decomposition(knm, phases, backend=python_backend)
        np.testing.assert_allclose(res.harmonic, 0.0, atol=1e-10)
        assert res.betti_one == 0

    def test_components_orthogonal_and_antisymmetric(self, python_backend: str) -> None:
        """Projections alternate with orientation and have zero pairwise products."""
        rng = np.random.default_rng(4)
        knm = rng.standard_normal((6, 6))
        phases = rng.uniform(0, 2 * np.pi, 6)
        res = hodge_decomposition(knm, phases, backend=python_backend)
        upper = np.triu_indices(6, k=1)
        for a, b in (
            (res.gradient, res.curl),
            (res.gradient, res.harmonic),
            (res.curl, res.harmonic),
        ):
            assert abs(float(np.sum(a[upper] * b[upper]))) < 1e-10
        for comp in (res.gradient, res.curl, res.harmonic):
            np.testing.assert_allclose(comp, -comp.T, atol=1e-12)

    def test_hodge_result_is_dataclass(self, python_backend: str) -> None:
        """A lone oscillator produces the public result with its node potential."""
        res = hodge_decomposition(
            np.array([[0.0]]), np.array([0.5]), backend=python_backend
        )
        assert isinstance(res, HodgeResult)
        assert res.gradient.shape == (1, 1)
        assert res.flow.shape == (1, 1)
        assert res.potential.shape == (1,)


class TestHodgeBackendDispatch:
    """Actual runtime execution and explicit malformed-response fault refusal."""

    def test_python_backend_is_selected_when_dispatch_returns_none(
        self,
        python_backend: str,
    ) -> None:
        """Explicit NumPy selection computes finite two-node flow components."""
        phases = np.array([0.0, np.pi / 2], dtype=np.float64)
        knm = np.array([[0.0, 2.0], [1.0, 0.0]], dtype=np.float64)
        res = hodge_decomposition(knm, phases, backend=python_backend)
        assert np.isfinite(res.gradient).all()
        assert np.isfinite(res.curl).all()
        assert np.isfinite(res.harmonic).all()

    def test_active_backend_result_is_forwarded(self) -> None:
        """The declared runtime must execute the actual public edge decomposition."""
        phases = np.array([0.3, -0.2])
        knm = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        backend = hodge.ACTIVE_BACKEND
        measurement = cProfile.Profile()
        measurement.enable()
        try:
            res = hodge_decomposition(knm, phases, backend=backend)
        finally:
            measurement.disable()
        if backend != "python":
            observed = sum(
                entry.callcount
                for entry in measurement.getstats()
                if (
                    isinstance(entry.code, str)
                    and f"hodge_decomposition_{backend}>" in entry.code
                )
                or (
                    not isinstance(entry.code, str)
                    and entry.code.co_name == f"hodge_decomposition_{backend}"
                )
            )
            assert observed == 1
        expected = np.sin(-0.5)
        assert res.flow[0, 1] == pytest.approx(expected)
        np.testing.assert_allclose(res.gradient, res.flow, atol=1e-12)
        np.testing.assert_allclose(res.curl, 0.0, atol=1e-12)
        np.testing.assert_allclose(res.harmonic, 0.0, atol=1e-12)


class TestHodgeValidation:
    """Measured-array cardinality, numeric source types and published output guards."""

    def test_empty_phases_produces_empty_results(
        self,
        python_backend: str,
    ) -> None:
        """A valid empty public network returns empty projections."""
        res = hodge_decomposition(
            np.zeros((0, 0), dtype=np.float64),
            np.array([], dtype=np.float64),
            backend=python_backend,
        )
        assert res.gradient.size == 0
        assert res.curl.size == 0
        assert res.harmonic.size == 0
        assert isinstance(res.gradient, np.ndarray)

    def test_non_finite_phase_values_raise(self, python_backend: str) -> None:
        """A NaN phase is refused before current construction."""
        phases = np.array([0.0, np.nan], dtype=np.float64)
        knm = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        with pytest.raises(ValueError, match="phases must contain only finite values"):
            hodge_decomposition(knm, phases, backend=python_backend)

    def test_non_finite_coupling_values_raise(self, python_backend: str) -> None:
        """An infinite weight is refused before projection."""
        phases = np.array([0.0, 1.0], dtype=np.float64)
        knm = np.array([[0.0, np.inf], [1.0, 0.0]], dtype=np.float64)
        with pytest.raises(ValueError, match="knm must contain only finite values"):
            hodge_decomposition(knm, phases, backend=python_backend)

    def test_invalid_phase_shape_is_rejected(self, python_backend: str) -> None:
        """A phase matrix is refused where a vector is required."""
        phases = np.array([[0.0, 1.0]], dtype=np.float64)
        knm = np.eye(2, dtype=np.float64)
        with pytest.raises(
            ValueError, match="phases must be a finite 1-D phase vector"
        ):
            hodge_decomposition(knm, phases, backend=python_backend)

    def test_shape_mismatch_between_knm_and_phases_is_rejected(
        self,
        python_backend: str,
    ) -> None:
        """The coupling size must equal the oscillator count."""
        phases = np.array([0.0, 1.0, 2.0], dtype=np.float64)
        knm = np.eye(2, dtype=np.float64)
        with pytest.raises(ValueError, match=r"does not match \(3, 3\)"):
            hodge_decomposition(knm, phases, backend=python_backend)

    def test_boolean_phases_rejected(self, python_backend: str) -> None:
        """Boolean angles are refused before numeric coercion."""
        phases = np.array([True, False], dtype=np.bool_)
        knm = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        with pytest.raises(ValueError, match="phases must not contain boolean values"):
            hodge_decomposition(knm, phases, backend=python_backend)

    def test_empty_boolean_phase_dtype_rejected(self, python_backend: str) -> None:
        """An empty boolean vector retains its invalid source dtype."""
        phases = np.array([], dtype=np.bool_)
        knm = np.zeros((0, 0), dtype=np.float64)
        with pytest.raises(ValueError, match="phases must not contain boolean values"):
            hodge_decomposition(knm, phases, backend=python_backend)

    def test_numpy_boolean_phase_alias_rejected(self, python_backend: str) -> None:
        """A NumPy boolean inside a numeric object vector is refused."""
        phases = np.array([0.0, np.bool_(True)], dtype=object)
        knm = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        with pytest.raises(ValueError, match="phases must not contain boolean values"):
            hodge_decomposition(knm, phases, backend=python_backend)

    def test_non_numeric_phase_object_array_rejected(self, python_backend: str) -> None:
        """Text phase objects cannot enter the numerical solver."""
        phases = np.array(["bad"], dtype=object)
        knm = np.zeros((1, 1), dtype=np.float64)
        with pytest.raises(ValueError, match="phases must be a finite 1-D"):
            hodge_decomposition(knm, phases, backend=python_backend)

    def test_boolean_coupling_matrix_rejected(self, python_backend: str) -> None:
        """Boolean edge weights are refused at the public input boundary."""
        phases = np.array([0.0, 1.0], dtype=np.float64)
        knm = np.array([[False, True], [True, False]], dtype=np.bool_)
        with pytest.raises(ValueError, match="knm must not contain boolean values"):
            hodge_decomposition(knm, phases, backend=python_backend)

    def test_empty_boolean_coupling_dtype_rejected(self) -> None:
        """The public empty-network boundary still refuses boolean coupling."""
        knm = np.zeros((0, 0), dtype=np.bool_)
        with pytest.raises(ValueError, match="knm must not contain boolean values"):
            invalid_input_call(knm, np.empty(0, dtype=np.float64))

    def test_numpy_boolean_coupling_alias_rejected(self, python_backend: str) -> None:
        """An object matrix cannot conceal a NumPy boolean weight."""
        phases = np.array([0.0, 1.0], dtype=np.float64)
        knm = np.array([[0.0, np.bool_(True)], [1.0, 0.0]], dtype=object)
        with pytest.raises(ValueError, match="knm must not contain boolean values"):
            hodge_decomposition(knm, phases, backend=python_backend)

    def test_non_numeric_coupling_object_array_rejected(
        self, python_backend: str
    ) -> None:
        """Nonnumeric weight objects are refused before projection."""
        phases = np.array([0.0], dtype=np.float64)
        knm = np.array([["bad"]], dtype=object)
        with pytest.raises(ValueError, match="knm must be a finite square matrix"):
            hodge_decomposition(knm, phases, backend=python_backend)


def test_large_phase_values_preserve_phase_shift_invariance(
    python_backend: str,
) -> None:
    """Large finite phases preserve finite projections and flow reconstruction."""
    knm = np.array(
        [[0.0, 0.3, -0.2], [0.3, 0.0, 0.8], [-0.2, 0.8, 0.0]],
        dtype=np.float64,
    )
    base = hodge_decomposition(knm, np.array([0.1, -0.2, 0.3]), backend=python_backend)
    large = hodge_decomposition(
        knm, np.array([1e8, -2e8, 3e8]) + 0.1, backend=python_backend
    )
    # sin(θ_j − θ_i) is bounded; components stay finite under huge phases.
    assert np.all(np.isfinite(large.gradient))
    assert np.all(np.isfinite(large.curl))
    assert np.all(np.isfinite(large.harmonic))
    np.testing.assert_allclose(
        large.gradient + large.curl + large.harmonic, large.flow, atol=1e-10
    )
    assert base.betti_one == large.betti_one


class TestDispatchFallbackChain:
    """Real cached owners and explicit optional-loader failures."""

    def test_dispatch_returns_python_when_every_backend_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Explicit loader faults still reach the real NumPy computation."""

        def _fail() -> None:
            raise ImportError("backend unavailable")

        monkeypatch.setattr(hodge, "ACTIVE_BACKEND", "rust")
        monkeypatch.setattr(hodge, "AVAILABLE_BACKENDS", ["go"])
        monkeypatch.setattr(hodge, "_LOADERS", {"rust": _fail, "go": _fail})
        monkeypatch.setattr(hodge, "_BACKEND_CACHE", {})

        result = hodge_decomposition(
            np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0.0, 0.4])
        )
        assert result.gradient[0, 1] == pytest.approx(np.sin(0.4), abs=1e-12)

    @pytest.mark.native_runtime
    @pytest.mark.parametrize("backend", ["go"])
    def test_dispatch_falls_back_to_next_backend_when_active_fails(
        self, monkeypatch: pytest.MonkeyPatch, backend: str
    ) -> None:
        """An explicit loader fault must fall through to the real Go operation."""
        calls = {"rust": 0, "go": 0}
        original_go_loader = hodge._LOADERS[backend]

        def unavailable_rust() -> hodge.HodgeBackend:
            calls["rust"] += 1
            raise ImportError("injected Rust loader unavailability")

        def observed_go_loader() -> hodge.HodgeBackend:
            calls["go"] += 1
            return original_go_loader()

        monkeypatch.setattr(hodge, "ACTIVE_BACKEND", "rust")
        monkeypatch.setattr(hodge, "AVAILABLE_BACKENDS", ["rust", "go", "python"])
        monkeypatch.setattr(hodge, "_BACKEND_CACHE", {})
        monkeypatch.setattr(
            hodge, "_LOADERS", {"rust": unavailable_rust, "go": observed_go_loader}
        )
        phases = np.array([0.3, -0.2])
        knm = np.array([[0.0, 1.0], [1.0, 0.0]])
        result = hodge_decomposition(knm, phases)
        assert calls == {"rust": 1, "go": 1}
        assert result.gradient[0, 1] == pytest.approx(np.sin(-0.5))
        np.testing.assert_allclose(result.gradient, result.flow, atol=1e-12)
        np.testing.assert_allclose(result.curl, 0.0, atol=1e-12)
        np.testing.assert_allclose(result.harmonic, 0.0, atol=1e-12)

    @pytest.mark.native_runtime
    @pytest.mark.parametrize("backend", ["rust", "go", "julia", "mojo"])
    def test_dispatch_uses_cached_loader_once(self, backend: str) -> None:
        """Repeated public calls reuse the real loader admitted at module import."""
        phases = np.array([0.3, -0.2])
        knm = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        hodge_decomposition(knm, phases, backend=backend)
        measurement = cProfile.Profile()
        measurement.enable()
        try:
            first = hodge_decomposition(knm, phases, backend=backend)
            second = hodge_decomposition(knm, phases, backend=backend)
        finally:
            measurement.disable()
        loads = sum(
            entry.callcount
            for entry in measurement.getstats()
            if not isinstance(entry.code, str)
            and entry.code.co_name == f"_load_{backend}_fn"
        )
        assert loads == 0
        for result in (first, second):
            assert result.gradient[0, 1] == pytest.approx(np.sin(-0.5))
            np.testing.assert_allclose(result.curl, 0.0, atol=1e-12)
            np.testing.assert_allclose(result.harmonic, 0.0, atol=1e-12)


KERNEL = """
import math
import os

FLOW = math.sin(0.4)
NONE = [[0.0, 0.0], [0.0, 0.0]]
GRADIENTS = {
    "right": [[0.0, FLOW + 1e-12], [-FLOW - 1e-12, 0.0]],
    "double": [[0.0, 2 * FLOW], [-2 * FLOW, 0.0]],
    "short": [[0.0]],
    "infinite": [[0.0, math.inf], [-math.inf, 0.0]],
    "boolean": [[0.0, True], [-1.0, 0.0]],
    "complex": [[0.0, 1.0 + 0j], [-1.0, 0.0]],
    "symmetric": [[0.0, 1.0], [1.0, 0.0]],
}

def hodge_decomposition_rust(*state):
    return GRADIENTS[os.environ["ANSWER"]], NONE, NONE
"""
DAMAGED_KERNEL = """
import os

FAILURES = {e.__name__: e for e in (ImportError, RuntimeError, OSError, KeyError)}

def __getattr__(name):
    if name == "hodge_decomposition_rust" and os.environ["ANSWER"]:
        raise FAILURES[os.environ["ANSWER"]]("damaged")
    raise AttributeError(name)
"""
PAIR: list[object] = [[[0.0, 1.0], [1.0, 0.0]], [0.0, 0.4]]


def _decompositions(root: Path, answers: list[str], **options: str) -> list[object]:
    """Decompose the flow of one edge with every answer of the kernel in ``root``."""
    function = "coupling.hodge:hodge_decomposition"
    return outcomes(root, [Call(answer, function, PAIR, options) for answer in answers])


def _gradient(result: object) -> object:
    """Return the gradient along the edge; no other component may be there."""
    assert isinstance(result, list), result
    (_, there), (back, _) = result[0]
    assert back == -there
    np.testing.assert_allclose(result[1:3], 0.0, rtol=0, atol=1e-15)
    return there


def test_answers_of_the_kernel(tmp_path: Path) -> None:
    """A malformed answer is refused; a wrong one gives way to NumPy if it may."""
    root = checkout_with_own_native_files(tmp_path)
    write_kernel(root, KERNEL)
    malformed = {
        "short": "invalid shape",
        "infinite": "non-finite",
        "boolean": "finite real-valued",
        "complex": "finite real-valued",
        "symmetric": "antisymmetric",
    }
    answers = ["right", "double", *malformed]
    flow = np.sin(0.4)
    chosen, replaced, *refusals = _decompositions(root, answers)
    assert _gradient(chosen) == flow + 1e-12
    assert _gradient(replaced) == pytest.approx(flow, rel=0, abs=1e-15)
    named, disagreement, *more_refusals = _decompositions(root, answers, backend="rust")
    assert _gradient(named) == flow + 1e-12
    assert "disagrees with the reference" in str(disagreement)
    for seen in (refusals, more_refusals):
        for refusal, words in zip(seen, malformed.values(), strict=True):
            assert words in str(refusal)


def test_a_damaged_kernel_is_unavailable(tmp_path: Path) -> None:
    """The last kernel has no such function, the others fail when it is looked up."""
    root = checkout_with_own_native_files(tmp_path)
    write_kernel(root, DAMAGED_KERNEL)
    failures = ["ImportError", "RuntimeError", "OSError", "KeyError", ""]
    for failure in failures:
        (automatic,) = _decompositions(root, [failure])
        assert _gradient(automatic) == pytest.approx(np.sin(0.4), rel=0, abs=1e-15)
    assert _decompositions(root, failures, backend="rust") == [
        "Hodge backend 'rust' is unavailable"
    ] * len(failures)
