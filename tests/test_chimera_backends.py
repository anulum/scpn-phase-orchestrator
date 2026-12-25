# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity for chimera detection

"""Cross-backend parity for :func:`local_order_parameter`.

All backends agree with the Python reference within:

* Rust / Julia / Go — 1e-12 (shared f64).
* Mojo — 1e-9 (subprocess text round-trip).

The refusals of scpn_phase_orchestrator.monitor._chimera_validation are reached
through these public backends.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast, get_type_hints

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from benchmarks.chimera_local_order_reference import scalar_local_order
from scpn_phase_orchestrator.experimental.accelerators.monitor._chimera_go import (
    local_order_parameter_go,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._chimera_julia import (
    local_order_parameter_julia,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor._chimera_mojo import (
    local_order_parameter_mojo,
)
from scpn_phase_orchestrator.monitor.chimera import (
    AVAILABLE_BACKENDS,
    detect_chimera,
    local_order_parameter,
)
from tests.typing_contracts import assert_precise_ndarray_hint


def _call(fn: object, *args: object, **kwargs: object) -> object:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    assert callable(fn)
    return fn(*args, **kwargs)


FloatArray = NDArray[np.float64]

TWO_PI = 2.0 * np.pi
LocalOrderBackend = Callable[[FloatArray, FloatArray, int], FloatArray]


def test__chimera_validation_helper_is_directly_linked_to_backend_tests() -> None:
    """Original direct APIs refuse mismatched counts before runtime transport."""
    for backend in (
        local_order_parameter_go,
        local_order_parameter_julia,
        local_order_parameter_mojo,
    ):
        with pytest.raises(ValueError, match="phases length"):
            backend(np.zeros(2), np.zeros(9), 3)


def _problem(seed: int, n: int = 16) -> tuple[FloatArray, FloatArray]:
    """Build deterministic finite phases and directed positive non-self coupling."""
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, TWO_PI, n)
    knm = rng.uniform(0.0, 1.0, (n, n))
    knm = (knm > 0.3).astype(np.float64) * knm
    np.fill_diagonal(knm, 0.0)
    return phases, knm


def test_backend_array_contracts_are_parameterised() -> None:
    """Keep precise float64 array annotations on direct numerical boundaries."""
    functions = (
        local_order_parameter_go,
        local_order_parameter_julia,
        local_order_parameter_mojo,
    )
    for fn in functions:
        hints = get_type_hints(fn)
        for key in ("phases", "knm_flat", "return"):
            assert_precise_ndarray_hint(hints[key])
            assert "float64" in str(hints[key])


class TestDirectBackendBoundaryContracts:
    """Direct optional chimera backends validate before runtime loading."""

    def test_validation_alias_helpers_fail_closed_on_array_protocol_failure(
        self,
    ) -> None:
        """Direct public boundaries refuse real ragged numerical sequences."""
        ragged = cast(FloatArray, [[0.0], [0.0, 0.1]])
        for backend in (
            local_order_parameter_go,
            local_order_parameter_julia,
            local_order_parameter_mojo,
        ):
            with pytest.raises(ValueError):
                backend(ragged, np.zeros(4), 2)

    @pytest.mark.parametrize(
        "backend",
        [
            local_order_parameter_go,
            local_order_parameter_julia,
            local_order_parameter_mojo,
        ],
    )
    @pytest.mark.parametrize(
        ("phases", "knm_flat", "n", "match"),
        [
            (np.array([True, False]), np.zeros(4), 2, "phases"),
            (np.array([0.0, np.nan]), np.zeros(4), 2, "phases"),
            (np.array([0.0, 1.0], dtype=np.complex128), np.zeros(4), 2, "real-valued"),
            (
                np.array(["bad", "1.0"], dtype=object),
                np.zeros(4),
                2,
                "finite one-dimensional",
            ),
            (
                np.array(["0.0", "1.0"], dtype=object),
                np.zeros(4),
                2,
                "numeric-string",
            ),
            (
                np.array([0.0 + 0.25j, 1.0], dtype=object),
                np.zeros(4),
                2,
                "real-valued",
            ),
            (np.array([[0.0, 1.0]]), np.zeros(4), 2, "one-dimensional"),
            (np.array([0.0, 1.0]), np.zeros(4), True, "n"),
            (np.array([0.0, 1.0]), np.zeros(4), -1, "n"),
            (np.array([0.0]), np.zeros(4), 2, "phases length"),
            (np.array([0.0, 1.0]), np.array([True, False, False, True]), 2, "knm_flat"),
            (np.array([0.0, 1.0]), np.array([0.0, np.inf, 0.0, 0.0]), 2, "knm_flat"),
            (
                np.array([0.0, 1.0]),
                np.array([0.0, 1.0 + 0.25j, 1.0, 0.0], dtype=object),
                2,
                "real-valued",
            ),
            (
                np.array([0.0, 1.0]),
                np.array(["0.0", "1.0", "1.0", "0.0"], dtype=object),
                2,
                "numeric-string",
            ),
            (np.array([0.0, 1.0]), np.zeros((2, 2)), 2, "knm_flat"),
            (np.array([0.0, 1.0]), np.zeros(3), 2, "n\\*n"),
            (np.array([0.0, 1.0]), np.eye(2).ravel(), 2, "diagonal"),
        ],
    )
    def test_validation_precedes_runtime_load(
        self,
        backend: LocalOrderBackend,
        phases: FloatArray,
        knm_flat: FloatArray,
        n: object,
        match: str,
    ) -> None:
        """Reject invalid original measurements before optional runtime loading."""
        with pytest.raises(ValueError, match=match):
            _call(backend, phases, knm_flat, n)


@pytest.mark.native_runtime
class TestRustParity:
    """Require the actual Rust owner and compare its output to the scalar oracle."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        """Fail qualification when the required original native owner is unavailable."""
        assert "rust" in AVAILABLE_BACKENDS, "Required rust owner is unavailable"

    @given(
        n=st.integers(min_value=2, max_value=40),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=10,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_matches_python(self, n: int, seed: int) -> None:
        """Compare the actual named native owner to the independent scalar equation."""
        phases, knm = _problem(seed, n)
        ref = scalar_local_order(phases, knm)
        got = local_order_parameter(phases, knm, backend="rust")
        np.testing.assert_allclose(got, ref, atol=1e-12)


@pytest.mark.native_runtime
class TestJuliaParity:
    """Require the actual Julia owner and compare its output to the scalar oracle."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        """Fail qualification when the required original native owner is unavailable."""
        assert "julia" in AVAILABLE_BACKENDS, "Required julia owner is unavailable"

    @pytest.mark.parametrize("seed", [0, 42])
    def test_matches_python(self, seed: int) -> None:
        """Compare the actual named native owner to the independent scalar equation."""
        phases, knm = _problem(seed)
        ref = scalar_local_order(phases, knm)
        got = local_order_parameter(phases, knm, backend="julia")
        np.testing.assert_allclose(got, ref, atol=1e-12)


@pytest.mark.native_runtime
class TestGoParity:
    """Require the actual Go owner and compare its output to the scalar oracle."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        """Fail qualification when the required original native owner is unavailable."""
        assert "go" in AVAILABLE_BACKENDS, "Required go owner is unavailable"

    @given(
        n=st.integers(min_value=2, max_value=30),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=8,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_matches_python(self, n: int, seed: int) -> None:
        """Compare the actual named native owner to the independent scalar equation."""
        phases, knm = _problem(seed, n)
        ref = scalar_local_order(phases, knm)
        got = local_order_parameter(phases, knm, backend="go")
        np.testing.assert_allclose(got, ref, atol=1e-12)


@pytest.mark.native_runtime
class TestMojoParity:
    """Require the actual Mojo owner and compare its output to the scalar oracle."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        """Fail qualification when the required original native owner is unavailable."""
        assert "mojo" in AVAILABLE_BACKENDS, "Required mojo owner is unavailable"

    @pytest.mark.parametrize("seed", [0, 77])
    def test_matches_python(self, seed: int) -> None:
        """Compare the actual named native owner to the independent scalar equation."""
        phases, knm = _problem(seed)
        ref = scalar_local_order(phases, knm)
        got = local_order_parameter(phases, knm, backend="mojo")
        np.testing.assert_allclose(got, ref, atol=1e-9)


@pytest.mark.native_runtime
class TestCrossBackendConsistency:
    """Compare every available owner on the same directed graph."""

    def test_all_backends_agree(self) -> None:
        """Compare each actual resolved owner against one independent scalar vector."""
        phases, knm = _problem(2026, n=24)
        ref = scalar_local_order(phases, knm)
        tolerances = {
            "rust": 1e-12,
            "julia": 1e-12,
            "go": 1e-12,
            "mojo": 1e-9,
            "python": 0.0,
        }
        for backend in AVAILABLE_BACKENDS:
            got = local_order_parameter(phases, knm, backend=backend)
            np.testing.assert_allclose(
                got,
                ref,
                atol=tolerances[backend],
                err_msg=f"{backend} diverged from python reference",
            )

    def test_detect_chimera_uses_dispatcher(self) -> None:
        """Classify actual default-owner output through the public dispatcher."""
        phases, knm = _problem(3, n=12)
        state = detect_chimera(phases, knm)
        total = (
            len(state.coherent_indices)
            + len(state.incoherent_indices)
            + int(round(state.chimera_index * 12))
        )
        assert total == 12
