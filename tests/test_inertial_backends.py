# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Cross-backend parity for inertial Kuramoto

"""Cross-backend parity for the ``inertial_step`` kernel.

All five backends share the same ``sin(θ_j − θ_i) = s_j·c_i −
c_j·s_i`` derivative expansion and the same RK4 combining rule,
so bit-exact agreement is expected on Rust / Julia / Go / Python
and Mojo drifts only by the text-round-trip epsilon.
"""

from __future__ import annotations

import contextlib
import math
import sys
import types
from collections.abc import Callable, Iterator
from typing import TypeAlias, TypeVar, cast

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from scpn_phase_orchestrator.experimental.accelerators.upde import (
    _inertial_mojo,
)
from scpn_phase_orchestrator.experimental.accelerators.upde._inertial_go import (
    inertial_step_go,
)
from scpn_phase_orchestrator.experimental.accelerators.upde._inertial_julia import (
    inertial_step_julia,
)
from scpn_phase_orchestrator.experimental.accelerators.upde._inertial_mojo import (
    inertial_step_mojo,
)
from scpn_phase_orchestrator.upde import (
    _inertial_validation as inertial_validation,
)
from scpn_phase_orchestrator.upde import inertial as i_mod
from scpn_phase_orchestrator.upde.inertial import InertialKuramotoEngine
from tests._runtime_owners import owner_params

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


FloatArray: TypeAlias = NDArray[np.float64]
BackendFn: TypeAlias = Callable[
    [
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        FloatArray,
        int,
        float,
    ],
    tuple[FloatArray, FloatArray],
]
BackendArgs: TypeAlias = tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    int,
    float,
]

TOL = 1e-12
TWO_PI = 2.0 * np.pi
DIRECT_BACKENDS = (inertial_step_go, inertial_step_julia, inertial_step_mojo)
assert isinstance(DIRECT_BACKENDS, tuple)


def test__inertial_validation_helper_is_directly_linked_to_backend_tests() -> None:
    """The shared validation helper module is exercised directly by these tests."""
    assert callable(inertial_validation.validate_inertial_inputs)
    assert callable(inertial_validation.validate_inertial_output)


@contextlib.contextmanager
def _force_backend(name: str) -> Iterator[None]:
    prev = i_mod.ACTIVE_BACKEND
    i_mod.ACTIVE_BACKEND = name
    try:
        yield
    finally:
        i_mod.ACTIVE_BACKEND = prev


def _problem(
    n: int, seed: int
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
]:
    rng = np.random.default_rng(seed)
    knm = rng.uniform(0, 0.5, (n, n))
    np.fill_diagonal(knm, 0.0)
    return (
        rng.uniform(0, 2 * np.pi, n),
        rng.normal(0, 0.1, n),
        rng.normal(0, 0.5, n),
        knm,
        np.ones(n),
        np.ones(n) * 0.1,
    )


def _run_backend(backend: str, n: int, seed: int) -> tuple[FloatArray, FloatArray]:
    if backend not in i_mod.AVAILABLE_BACKENDS:
        pytest.skip(f"backend {backend!r} unavailable")
    theta, od, p, k, m, d = _problem(n, seed)
    eng = InertialKuramotoEngine(n, 0.01)
    with _force_backend(backend):
        return eng.step(theta, od, p, k, m, d)


class TestBackendParity:
    """Each owner agrees with the NumPy law for one step."""

    def test_rust_matches_python(self) -> None:
        """Rust agrees with the NumPy law."""
        ref_th, ref_od = _run_backend("python", 8, 0)
        got_th, got_od = _run_backend("rust", 8, 0)
        assert np.max(np.abs(got_th - ref_th)) < TOL
        assert np.max(np.abs(got_od - ref_od)) < TOL

    def test_julia_matches_python(self) -> None:
        """Julia agrees with the NumPy law."""
        ref_th, ref_od = _run_backend("python", 8, 1)
        got_th, got_od = _run_backend("julia", 8, 1)
        assert np.max(np.abs(got_th - ref_th)) < TOL
        assert np.max(np.abs(got_od - ref_od)) < TOL

    def test_go_matches_python(self) -> None:
        """Go agrees with the NumPy law."""
        ref_th, ref_od = _run_backend("python", 8, 2)
        got_th, got_od = _run_backend("go", 8, 2)
        assert np.max(np.abs(got_th - ref_th)) < TOL
        assert np.max(np.abs(got_od - ref_od)) < TOL

    def test_mojo_matches_python(self) -> None:
        """Mojo agrees with the NumPy law."""
        ref_th, ref_od = _run_backend("python", 6, 3)
        got_th, got_od = _run_backend("mojo", 6, 3)
        # Text round-trip on a single RK4 step ≤ 1e-14.
        assert np.max(np.abs(got_th - ref_th)) < 1e-12
        assert np.max(np.abs(got_od - ref_od)) < 1e-12


class TestMultiStepParity:
    """After many RK4 steps the backends must still agree tightly."""

    def _ref_run(
        self,
        backend: str,
        n: int,
        seed: int,
        steps: int,
    ) -> tuple[FloatArray, FloatArray]:
        if backend not in i_mod.AVAILABLE_BACKENDS:
            pytest.skip(f"backend {backend!r} unavailable")
        theta, od, p, k, m, d = _problem(n, seed)
        eng = InertialKuramotoEngine(n, 0.01)
        with _force_backend(backend):
            fin_th, fin_od, _, _ = eng.run(
                theta,
                od,
                p,
                k,
                m,
                d,
                n_steps=steps,
            )
        return fin_th, fin_od

    def test_rust_vs_python_50_steps(self) -> None:
        """Rust stays with the NumPy law over 50 steps."""
        ref_th, ref_od = self._ref_run("python", 8, 4, 50)
        got_th, got_od = self._ref_run("rust", 8, 4, 50)
        assert np.max(np.abs(got_th - ref_th)) < 1e-10
        assert np.max(np.abs(got_od - ref_od)) < 1e-10

    def test_go_vs_python_50_steps(self) -> None:
        """Go stays with the NumPy law over 50 steps."""
        ref_th, ref_od = self._ref_run("python", 8, 5, 50)
        got_th, got_od = self._ref_run("go", 8, 5, 50)
        assert np.max(np.abs(got_th - ref_th)) < 1e-10
        assert np.max(np.abs(got_od - ref_od)) < 1e-10


class TestHypothesisParity:
    """Random problems agree across owners."""

    @given(
        n=st.integers(min_value=2, max_value=8),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=6,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_rust_hypothesis(self, n: int, seed: int) -> None:
        """Rust agrees with the NumPy law on random problems."""
        if "rust" not in i_mod.AVAILABLE_BACKENDS:
            pytest.skip("rust unavailable")
        ref_th, ref_od = _run_backend("python", n, seed)
        got_th, got_od = _run_backend("rust", n, seed)
        assert np.max(np.abs(got_th - ref_th)) < TOL
        assert np.max(np.abs(got_od - ref_od)) < TOL

    @given(
        n=st.integers(min_value=2, max_value=8),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=6,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_go_hypothesis(self, n: int, seed: int) -> None:
        """Go agrees with the NumPy law on random problems."""
        if "go" not in i_mod.AVAILABLE_BACKENDS:
            pytest.skip("go unavailable")
        ref_th, ref_od = _run_backend("python", n, seed)
        got_th, got_od = _run_backend("go", n, seed)
        assert np.max(np.abs(got_th - ref_th)) < TOL
        assert np.max(np.abs(got_od - ref_od)) < TOL


def _oracle_swing_step(
    theta: list[float],
    omega: list[float],
    power: list[float],
    knm: list[list[float]],
    inertia: list[float],
    damping: list[float],
    dt: float,
) -> tuple[list[float], list[float]]:
    """Take one RK4 step of the swing equation with ``math.sin`` in plain loops."""
    n = len(theta)

    def deriv(th: list[float], od: list[float]) -> tuple[list[float], list[float]]:
        """Return (dθ/dt, dω/dt) = (ω, (P + Σ K sin(θj − θi) − D ω) / M)."""
        accel = [
            (
                power[i]
                + math.fsum(knm[i][j] * math.sin(th[j] - th[i]) for j in range(n))
                - damping[i] * od[i]
            )
            / inertia[i]
            for i in range(n)
        ]
        return list(od), accel

    def shifted(base: list[float], slope: list[float], h: float) -> list[float]:
        """Return ``base + h * slope``."""
        return [b + h * k for b, k in zip(base, slope, strict=True)]

    k1t, k1o = deriv(theta, omega)
    k2t, k2o = deriv(shifted(theta, k1t, dt / 2), shifted(omega, k1o, dt / 2))
    k3t, k3o = deriv(shifted(theta, k2t, dt / 2), shifted(omega, k2o, dt / 2))
    k4t, k4o = deriv(shifted(theta, k3t, dt), shifted(omega, k3o, dt))
    new_theta = [
        (theta[i] + dt / 6 * (k1t[i] + 2 * k2t[i] + 2 * k3t[i] + k4t[i]))
        % (2 * math.pi)
        for i in range(n)
    ]
    new_omega = [
        omega[i] + dt / 6 * (k1o[i] + 2 * k2o[i] + 2 * k3o[i] + k4o[i])
        for i in range(n)
    ]
    return new_theta, new_omega


def _swing_case() -> BackendArgs:
    """Return a four-machine case with non-trivial coupling, inertia and damping."""
    rng = np.random.default_rng(5)
    n = 4
    knm = rng.uniform(0.0, 1.2, (n, n))
    np.fill_diagonal(knm, 0.0)
    return (
        rng.uniform(0.0, 2 * np.pi, n),
        rng.normal(0.0, 0.5, n),
        rng.normal(0.0, 0.8, n),
        knm.ravel(),
        rng.uniform(0.5, 2.0, n),
        rng.uniform(0.1, 0.6, n),
        n,
        0.02,
    )


def _assert_matches_oracle(
    got: tuple[FloatArray, FloatArray], args: BackendArgs
) -> None:
    """Compare one kernel step with the oracle, wrapping the phase difference."""
    theta, omega, power, knm_flat, inertia, damping, n, dt = args
    exp_theta, exp_omega = _oracle_swing_step(
        theta.tolist(),
        omega.tolist(),
        power.tolist(),
        knm_flat.reshape(n, n).tolist(),
        inertia.tolist(),
        damping.tolist(),
        dt,
    )
    got_theta, got_omega = got
    gap = (np.asarray(got_theta) - exp_theta + np.pi) % TWO_PI - np.pi
    assert float(np.max(np.abs(gap))) < 1e-12
    np.testing.assert_allclose(got_omega, exp_omega, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    "owner",
    owner_params(
        owner for owner in ("go", "julia", "mojo") if owner in i_mod.AVAILABLE_BACKENDS
    ),
)
def test_undamped_network_keeps_its_energy(owner: str) -> None:
    """Zero damping is valid; the kernel then conserves the swing energy."""
    step = dict(zip(("go", "julia", "mojo"), DIRECT_BACKENDS, strict=True))[owner]
    theta, omega = np.array([0.0, 0.8, 2.0]), np.array([0.1, -0.2, 0.1])
    inertia = np.array([1.0, 2.0, 0.5])
    knm = np.array([[0.0, 1.0, 0.4], [1.0, 0.0, 0.7], [0.4, 0.7, 0.0]])

    def energy() -> float:
        """Return kinetic plus coupling energy of the current state."""
        gaps = np.subtract.outer(theta, theta)
        kinetic = 0.5 * float(np.sum(inertia * omega**2))
        return kinetic - 0.5 * float(np.sum(knm * np.cos(gaps)))

    start = energy()
    for _ in range(50):
        args = (theta, omega, np.zeros(3), knm.ravel(), inertia, np.zeros(3), 3, 0.01)
        theta, omega = step(*args)
    assert energy() == pytest.approx(start, abs=1e-8)
    with pytest.raises(ValueError, match="damping must contain only non-negative"):
        step(theta, omega, omega, knm.ravel(), inertia, -inertia, 3, 0.01)


class TestBackendLoaderContracts:
    """The real loaders return kernels that take one RK4 swing-equation step."""

    def test_rust_loader_adapts_kernel_output_to_float64_arrays(self) -> None:
        """The compiled Rust loader steps non-contiguous input to float64 output."""
        if "rust" not in i_mod.AVAILABLE_BACKENDS:
            pytest.skip("rust unavailable")
        args = _swing_case()
        theta = np.repeat(args[0], 2)[::2]
        assert not theta.flags.c_contiguous
        got = i_mod._load_rust_fn()(theta, *args[1:])
        assert got[0].dtype == np.float64
        assert got[1].dtype == np.float64
        _assert_matches_oracle(got, args)

    @pytest.mark.parametrize("owner", ["mojo", "julia", "go"])
    def test_optional_backend_loaders_return_callable_numeric_kernels(
        self, owner: str
    ) -> None:
        """Each installed optional loader returns a kernel that follows the law."""
        if owner not in i_mod.AVAILABLE_BACKENDS:
            pytest.skip(f"{owner} unavailable")
        loader = {
            "mojo": i_mod._load_mojo_fn,
            "julia": i_mod._load_julia_fn,
            "go": i_mod._load_go_fn,
        }[owner]
        args = _swing_case()
        _assert_matches_oracle(loader()(*args), args)

    def test_julia_loader_rejects_partial_juliacall_runtime(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A juliacall module without Main is refused by the loader."""
        fake_juliacall = types.ModuleType("juliacall")
        monkeypatch.setitem(sys.modules, "juliacall", fake_juliacall)

        with pytest.raises(ImportError, match="juliacall.Main"):
            i_mod._load_julia_fn()


def _direct_payload(n: int = 4) -> BackendArgs:
    theta = np.linspace(0.1, 1.0, n, dtype=np.float64)
    omega_dot = np.linspace(-0.2, 0.2, n, dtype=np.float64)
    power = np.linspace(-0.4, 0.4, n, dtype=np.float64)
    knm = np.full((n, n), 0.03, dtype=np.float64)
    np.fill_diagonal(knm, 0.0)
    inertia = np.full(n, 1.5, dtype=np.float64)
    damping = np.full(n, 0.25, dtype=np.float64)
    return theta, omega_dot, power, knm.ravel(), inertia, damping, n, 0.01


class TestDirectMojoBoundaryContracts:
    """The direct Mojo runner validates its raw output."""

    @pytest.mark.parametrize(
        ("stdout", "match"),
        [
            ("", "Mojo INERT returned 0 lines, expected 8"),
            ("0.1\n0.2\n0.3\n0.4\n0.5\n0.6\n0.7\n0.8\n0.9\n", "expected 8"),
            ("0.1\n0.2\n\n0.4\n0.5\n0.6\n0.7\n0.8\n", "finite phases"),
            ("0.1\nbad\n0.3\n0.4\n0.5\n0.6\n0.7\n0.8\n", "finite phases"),
            ("0.1\nnan\n0.3\n0.4\n0.5\n0.6\n0.7\n0.8\n", "finite phases"),
            ("0.1\n7.0\n0.3\n0.4\n0.5\n0.6\n0.7\n0.8\n", "finite phases"),
            ("0.1\n0.2\n0.3\n0.4\nbad\n0.6\n0.7\n0.8\n", "finite phases"),
            ("0.1\n0.2\n0.3\n0.4\ninf\n0.6\n0.7\n0.8\n", "finite phases"),
        ],
    )
    def test_mojo_runner_rejects_malformed_raw_stdout(
        self,
        monkeypatch: pytest.MonkeyPatch,
        stdout: str,
        match: str,
    ) -> None:
        """Malformed Mojo executable output is refused."""
        monkeypatch.setattr(_inertial_mojo, "_ensure_exe", lambda: "inertial")
        monkeypatch.setattr(
            _inertial_mojo.__dict__["subprocess"],
            "run",
            lambda *_args, **_kwargs: type(
                "Proc",
                (),
                {"returncode": 0, "stdout": stdout, "stderr": ""},
            )(),
        )

        with pytest.raises(ValueError, match=match):
            _inertial_mojo.inertial_step_mojo(*_direct_payload())


class TestDirectBackendBoundaryContracts:
    """Direct Go/Julia/Mojo bridges reject invalid inertial states early."""

    @pytest.mark.parametrize("backend", DIRECT_BACKENDS)
    @pytest.mark.parametrize(
        "index,replacement",
        [
            (0, np.zeros((2, 2), dtype=np.float64)),
            (0, np.array([0.0], dtype=np.float64)),
            (0, np.array([0.0, np.nan], dtype=np.float64)),
            (1, np.array([0.0, 1.0 + 0.1j], dtype=np.complex128)),
            (2, np.array([True, False], dtype=np.bool_)),
            (3, np.ones(3, dtype=np.float64)),
            (4, np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float64)),
            (5, np.array([1.0, 1.0, -0.1, 1.0], dtype=np.float64)),
            (6, True),
            (7, "0.01"),
            (7, 0.0),
        ],
    )
    def test_validation_precedes_runtime_load(
        self,
        backend: BackendFn,
        index: int,
        replacement: object,
    ) -> None:
        """Invalid input is refused before a runtime loads."""
        args = list(_direct_payload())
        args[index] = replacement
        with pytest.raises(ValueError):
            _call(backend, *tuple(args))

    @pytest.mark.parametrize("backend", DIRECT_BACKENDS)
    def test_rejects_self_coupling_diagonal(self, backend: BackendFn) -> None:
        """A non-zero coupling diagonal is refused."""
        args = list(_direct_payload())
        knm = np.full((4, 4), 0.03, dtype=np.float64)
        np.fill_diagonal(knm, 0.2)
        args[3] = knm.ravel()

        with pytest.raises(ValueError, match="diagonal"):
            _call(backend, *tuple(args))

    def test_validation_rejects_out_of_range_backend_theta(self) -> None:
        """Backend phases outside the torus are refused."""
        with pytest.raises(ValueError, match=r"\[0, 2\*pi\)"):
            inertial_validation.validate_inertial_output(
                np.array([0.1, 7.0], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
                n=2,
            )

    @pytest.mark.parametrize(
        ("index", "replacement", "match"),
        [
            (0, np.array(["0.1", "0.2", "0.3", "0.4"]), "theta.*numeric-string"),
            (
                1,
                np.array(["0.0", "0.1", "0.2", "0.3"]),
                "omega_dot.*numeric-string",
            ),
            (2, np.array(["0.0", "0.1", "0.2", "0.3"]), "power.*numeric-string"),
            (3, np.array(["0.0"] * 16), "knm_flat.*numeric-string"),
            (4, np.array(["1.0", "1.0", "1.0", "1.0"]), "inertia.*numeric-string"),
            (5, np.array(["0.1", "0.1", "0.1", "0.1"]), "damping.*numeric-string"),
            (6, "4", "n.*numeric-string"),
            (7, "0.01", "dt.*numeric-string"),
        ],
    )
    @pytest.mark.parametrize("backend", DIRECT_BACKENDS)
    def test_validation_rejects_numeric_string_inputs_before_runtime_load(
        self,
        backend: BackendFn,
        index: int,
        replacement: object,
        match: str,
    ) -> None:
        """Numeric-string inputs are refused before a runtime loads."""
        args = list(_direct_payload())
        args[index] = replacement

        with pytest.raises(ValueError, match=match):
            _call(backend, *tuple(args))

    @pytest.mark.parametrize(
        ("theta", "omega_dot", "match"),
        [
            (
                np.array(["0.1", "0.2"], dtype=str),
                np.array([0.0, 0.1], dtype=np.float64),
                "theta.*numeric-string",
            ),
            (
                np.array([0.1, 0.2], dtype=np.float64),
                np.array(["0.0", "0.1"], dtype=str),
                "omega_dot.*numeric-string",
            ),
        ],
    )
    def test_output_validation_rejects_numeric_string_aliases(
        self,
        theta: object,
        omega_dot: object,
        match: str,
    ) -> None:
        """Numeric-string backend outputs are refused."""
        with pytest.raises(ValueError, match=match):
            inertial_validation.validate_inertial_output(theta, omega_dot, n=2)


class TestDirectValidationDefensiveBranches:
    """Shared inertial validator pins non-runtime defensive branches."""

    def test_numeric_string_helper_handles_scalar_and_nonnumeric_strings(self) -> None:
        """Scalar and non-numeric strings are classified correctly."""
        assert inertial_validation._contains_numeric_string_alias(b"0.1") is True
        assert inertial_validation._contains_numeric_string_alias(" ") is False
        assert inertial_validation._contains_numeric_string_alias("bad") is False

    def test_numeric_string_helper_treats_uncoercible_payloads_as_not_aliases(
        self,
    ) -> None:
        """Uncoercible payloads are not numeric-string aliases."""

        class BadArray:
            def __array__(self, dtype: object | None = None) -> object:
                raise TypeError("cannot coerce")

        assert inertial_validation._contains_numeric_string_alias(BadArray()) is False

    def test_direct_validator_keeps_nonnumeric_string_payload_on_generic_path(
        self,
    ) -> None:
        """Non-numeric string payloads keep the generic refusal."""
        args = list(_direct_payload())
        args[0] = np.array(["bad", "phase", "payload", "values"])

        with pytest.raises(
            ValueError, match="theta must be a finite real-valued vector"
        ):
            inertial_validation.validate_inertial_inputs(*args)

    @pytest.mark.parametrize(
        ("index", "replacement", "match"),
        [
            (6, 0, "n must be >= 1"),
            (7, True, "dt must be positive finite real, not boolean"),
            (7, object(), "dt must be positive finite real"),
        ],
    )
    def test_direct_validator_scalar_domain_branches(
        self,
        index: int,
        replacement: object,
        match: str,
    ) -> None:
        """Scalar domain checks refuse each invalid value."""
        args = list(_direct_payload())
        args[index] = replacement

        with pytest.raises(ValueError, match=match):
            inertial_validation.validate_inertial_inputs(*args)


class TestPublicBackendOutputContracts:
    """Public inertial dispatchers replay direct backend output contracts."""

    @pytest.mark.parametrize(
        "backend_theta",
        [
            np.array([-0.1, 0.2], dtype=np.float64),
            np.array([0.1, TWO_PI + 1e-6], dtype=np.float64),
        ],
    )
    def test_step_rejects_optional_backend_theta_outside_torus(
        self,
        monkeypatch: pytest.MonkeyPatch,
        backend_theta: FloatArray,
    ) -> None:
        """Public steps refuse backend phases outside the torus."""

        def malformed_backend(
            _theta: FloatArray,
            _omega_dot: FloatArray,
            _power: FloatArray,
            _knm_flat: FloatArray,
            _inertia: FloatArray,
            _damping: FloatArray,
            _n: int,
            _dt: float,
        ) -> tuple[FloatArray, FloatArray]:
            return backend_theta, np.array([0.0, 0.0], dtype=np.float64)

        monkeypatch.setattr(i_mod, "_dispatch", lambda: malformed_backend)
        engine = InertialKuramotoEngine(2, 0.01)

        with pytest.raises(ValueError, match=r"\[0, 2\*pi\)"):
            engine.step(
                np.array([0.1, 0.2], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
                np.zeros((2, 2), dtype=np.float64),
                np.array([1.0, 1.0], dtype=np.float64),
                np.array([0.1, 0.1], dtype=np.float64),
            )

    def test_step_rejects_optional_backend_wrong_omega_length(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Public steps refuse a backend velocity of the wrong length."""

        def malformed_backend(
            _theta: FloatArray,
            _omega_dot: FloatArray,
            _power: FloatArray,
            _knm_flat: FloatArray,
            _inertia: FloatArray,
            _damping: FloatArray,
            _n: int,
            _dt: float,
        ) -> tuple[FloatArray, FloatArray]:
            return (
                np.array([0.1, 0.2], dtype=np.float64),
                np.array([0.0], dtype=np.float64),
            )

        monkeypatch.setattr(i_mod, "_dispatch", lambda: malformed_backend)
        engine = InertialKuramotoEngine(2, 0.01)

        with pytest.raises(ValueError, match="omega_dot must have length n"):
            engine.step(
                np.array([0.1, 0.2], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
                np.zeros((2, 2), dtype=np.float64),
                np.array([1.0, 1.0], dtype=np.float64),
                np.array([0.1, 0.1], dtype=np.float64),
            )

    def test_step_rejects_optional_backend_numeric_string_output(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Public steps refuse numeric-string backend output."""

        def malformed_backend(
            _theta: FloatArray,
            _omega_dot: FloatArray,
            _power: FloatArray,
            _knm_flat: FloatArray,
            _inertia: FloatArray,
            _damping: FloatArray,
            _n: int,
            _dt: float,
        ) -> tuple[FloatArray, FloatArray]:
            return (
                cast(FloatArray, np.array(["0.1", "0.2"])),
                cast(FloatArray, np.array(["0.0", "0.1"])),
            )

        monkeypatch.setattr(i_mod, "_dispatch", lambda: malformed_backend)
        engine = InertialKuramotoEngine(2, 0.01)

        with pytest.raises(ValueError, match="numeric-string"):
            engine.step(
                np.array([0.1, 0.2], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
                np.zeros((2, 2), dtype=np.float64),
                np.array([1.0, 1.0], dtype=np.float64),
                np.array([0.1, 0.1], dtype=np.float64),
            )

    def test_julia_bridge_rejects_numeric_string_raw_output(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The Julia bridge refuses numeric-string raw output."""

        class FakeJuliaModule:
            def inertial_step(
                self,
                _theta: FloatArray,
                _omega_dot: FloatArray,
                _power: FloatArray,
                _knm_flat: FloatArray,
                _inertia: FloatArray,
                _damping: FloatArray,
                _n: int,
                _dt: float,
            ) -> tuple[object, object]:
                return (
                    np.array(["0.1", "0.2"], dtype=str),
                    np.array([0.0, 0.1], dtype=np.float64),
                )

        monkeypatch.setattr(
            "scpn_phase_orchestrator.experimental.accelerators.upde._inertial_julia._ensure",
            lambda: FakeJuliaModule(),
        )

        with pytest.raises(ValueError, match="theta.*numeric-string"):
            inertial_step_julia(*_direct_payload(n=2))

    def test_rust_wrapper_rejects_optional_backend_theta_outside_torus(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The Rust wrapper refuses phases outside the torus."""

        def inertial_step_rust(
            _theta: FloatArray,
            _omega_dot: FloatArray,
            _power: FloatArray,
            _knm_flat: FloatArray,
            _inertia: FloatArray,
            _damping: FloatArray,
            _n: int,
            _dt: float,
        ) -> tuple[FloatArray, FloatArray]:
            return (
                np.array([0.1, TWO_PI + 1e-6], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
            )

        fake_spo = types.ModuleType("spo_kernel")
        fake_spo.__dict__["inertial_step_rust"] = inertial_step_rust
        monkeypatch.setitem(sys.modules, "spo_kernel", fake_spo)

        rust_backend = i_mod._load_rust_fn()

        with pytest.raises(ValueError, match=r"\[0, 2\*pi\)"):
            rust_backend(*_direct_payload(n=2))


class TestPublicInputContracts:
    """Public inertial dispatchers fail closed on malformed input payloads."""

    def test_step_rejects_uncoercible_theta_payload(self) -> None:
        """An uncoercible phase payload is refused."""
        engine = InertialKuramotoEngine(2, 0.01)

        with pytest.raises(ValueError, match="theta must be a finite float array"):
            _call(
                engine.step,
                object(),
                np.array([0.0, 0.0], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
                np.zeros((2, 2), dtype=np.float64),
                np.array([1.0, 1.0], dtype=np.float64),
                np.array([0.1, 0.1], dtype=np.float64),
            )

    def test_step_rejects_negative_damping(self) -> None:
        """Negative damping is refused."""
        engine = InertialKuramotoEngine(2, 0.01)

        with pytest.raises(ValueError, match="damping must contain only non-negative"):
            engine.step(
                np.array([0.1, 0.2], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
                np.array([0.0, 0.0], dtype=np.float64),
                np.zeros((2, 2), dtype=np.float64),
                np.array([1.0, 1.0], dtype=np.float64),
                np.array([0.1, -0.1], dtype=np.float64),
            )


class TestDispatchFallbackChain:
    """Automatic dispatch falls through failing loaders."""

    def test_dispatch_falls_back_to_python_when_loader_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failing loader resolves to the NumPy law."""
        previous_backend = i_mod.ACTIVE_BACKEND
        previous_available = list(i_mod.AVAILABLE_BACKENDS)
        previous_loader = i_mod._LOADERS["go"]
        i_mod.ACTIVE_BACKEND = "go"
        i_mod.AVAILABLE_BACKENDS = ["go", "python"]
        i_mod._BACKEND_CACHE.clear()
        monkeypatch.setitem(
            i_mod._LOADERS,
            "go",
            lambda: (_ for _ in ()).throw(ImportError("go backend unavailable")),
        )
        try:
            backend = i_mod._dispatch()
        finally:
            i_mod.ACTIVE_BACKEND = previous_backend
            i_mod.AVAILABLE_BACKENDS = previous_available
            monkeypatch.setitem(i_mod._LOADERS, "go", previous_loader)
            i_mod._BACKEND_CACHE.clear()

        assert backend is None

    def test_dispatch_returns_python_after_exhausting_non_python_backends(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With every native loader failing, dispatch resolves to Python."""
        previous_backend = i_mod.ACTIVE_BACKEND
        previous_available = list(i_mod.AVAILABLE_BACKENDS)
        previous_loader = i_mod._LOADERS["go"]
        i_mod.ACTIVE_BACKEND = "go"
        i_mod.AVAILABLE_BACKENDS = ["go"]
        i_mod._BACKEND_CACHE.clear()
        monkeypatch.setitem(
            i_mod._LOADERS,
            "go",
            lambda: (_ for _ in ()).throw(RuntimeError("go backend unavailable")),
        )
        try:
            backend = i_mod._dispatch()
        finally:
            i_mod.ACTIVE_BACKEND = previous_backend
            i_mod.AVAILABLE_BACKENDS = previous_available
            monkeypatch.setitem(i_mod._LOADERS, "go", previous_loader)
            i_mod._BACKEND_CACHE.clear()

        assert backend is None

    def test_dispatch_uses_cached_loader_once(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Repeated dispatch loads an owner once."""
        previous_backend = i_mod.ACTIVE_BACKEND
        previous_available = list(i_mod.AVAILABLE_BACKENDS)
        previous_loader = i_mod._LOADERS["go"]
        i_mod.ACTIVE_BACKEND = "go"
        i_mod.AVAILABLE_BACKENDS = ["go", "python"]
        i_mod._BACKEND_CACHE.clear()
        call_count = 0

        def fake_backend(
            theta: FloatArray,
            omega_dot: FloatArray,
            _power: FloatArray,
            _knm_flat: FloatArray,
            _inertia: FloatArray,
            _damping: FloatArray,
            _n: int,
            _dt: float,
        ) -> tuple[FloatArray, FloatArray]:
            return theta.copy(), omega_dot.copy()

        def loader() -> BackendFn:
            nonlocal call_count
            call_count += 1
            return fake_backend

        monkeypatch.setitem(i_mod._LOADERS, "go", loader)
        try:
            b1 = i_mod._dispatch()
            b2 = i_mod._dispatch()
        finally:
            i_mod.ACTIVE_BACKEND = previous_backend
            i_mod.AVAILABLE_BACKENDS = previous_available
            monkeypatch.setitem(i_mod._LOADERS, "go", previous_loader)
            i_mod._BACKEND_CACHE.clear()

        assert b1 is fake_backend
        assert b2 is fake_backend
        assert call_count == 1
