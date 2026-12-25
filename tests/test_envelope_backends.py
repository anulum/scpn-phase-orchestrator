# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity for envelope kernels

"""Cross-backend parity for :func:`extract_envelope` and
:func:`envelope_modulation_depth`.

Tolerances: Rust / Julia / Go 1e-12; Mojo 1e-9. Measured
bit-equivalent (0.0) on Rust/Julia/Go and 3.3e-15 on Mojo.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar, get_type_hints

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator.experimental.accelerators.upde._envelope_go import (
    envelope_modulation_depth_go,
    extract_envelope_go,
)
from scpn_phase_orchestrator.experimental.accelerators.upde._envelope_julia import (
    envelope_modulation_depth_julia,
    extract_envelope_julia,
)
from scpn_phase_orchestrator.experimental.accelerators.upde._envelope_mojo import (
    envelope_modulation_depth_mojo,
    extract_envelope_mojo,
)
from scpn_phase_orchestrator.upde import (
    _envelope_validation as envelope_validation,
)
from scpn_phase_orchestrator.upde import envelope as e_mod
from scpn_phase_orchestrator.upde.envelope import (
    AVAILABLE_BACKENDS,
    envelope_modulation_depth,
    extract_envelope,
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

DEFECTIVE_KERNEL = """
import os

def extract_envelope_rust(*arguments):
    if os.environ["ANSWER"] == "refusal":
        raise RuntimeError("no memory")
    return [float(number) for number in os.environ["ANSWER"].split()]

def envelope_modulation_depth_rust(*arguments):
    return extract_envelope_rust()[0]
"""

DEFECTIVE_GO = """
#include <stdlib.h>
static int fill(int count, double *out) {
  char *rest = getenv("ANSWER");
  if (rest[0] == 'r') return 7;
  for (int i = 0; i < count; i++) out[i] = strtod(rest, &rest);
  return 0;
}
int ExtractEnvelope(const double *amplitudes, int n, int window, double *out) {
  return fill(n, out);
}
int EnvelopeModulationDepth(const double *envelope, int n, double *out) {
  return fill(1, out);
}
"""

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


ExtractBackend = Callable[[np.ndarray, int], np.ndarray]
ModBackend = Callable[[np.ndarray], float]
DIRECT_EXTRACT_BACKENDS = (
    extract_envelope_go,
    extract_envelope_julia,
    extract_envelope_mojo,
)
DIRECT_MOD_BACKENDS = (
    envelope_modulation_depth_go,
    envelope_modulation_depth_julia,
    envelope_modulation_depth_mojo,
)


def test__envelope_validation_helper_is_directly_linked_to_backend_tests() -> None:
    """The shared validation helper module is exercised directly by these tests."""
    assert callable(envelope_validation.validate_extract_envelope_input)
    assert callable(envelope_validation.validate_extract_envelope_output)
    assert callable(envelope_validation.validate_envelope_modulation_input)
    assert callable(envelope_validation.validate_envelope_modulation_output)


def _force(backend: str) -> str:
    prev = e_mod.ACTIVE_BACKEND
    e_mod.ACTIVE_BACKEND = backend
    return prev


def _reset(prev: str) -> None:
    e_mod.ACTIVE_BACKEND = prev


def _ref_env(amps: np.ndarray, window: int) -> np.ndarray:
    """Return the NumPy-reference envelope."""
    prev = _force("python")
    try:
        return extract_envelope(amps, window)
    finally:
        _reset(prev)


def _ref_mod(env: np.ndarray) -> float:
    """Return the NumPy-reference modulation depth."""
    prev = _force("python")
    try:
        return envelope_modulation_depth(env)
    finally:
        _reset(prev)


def _oracle_env(values: list[float], window: int) -> list[float]:
    """Return the trailing-window RMS by plain loops, front-padded with the first."""
    rms = [
        math.sqrt(math.fsum(v * v for v in values[i - window + 1 : i + 1]) / window)
        for i in range(window - 1, len(values))
    ]
    return [rms[0]] * (window - 1) + rms


def _amps(seed: int, n: int = 500) -> np.ndarray:
    return np.abs(np.random.default_rng(seed).normal(1.0, 0.3, n))


class _ArrayConversionFailure:
    def __array__(self, dtype: object | None = None) -> np.ndarray:
        """Raise during NumPy coercion to exercise defensive helper paths."""
        raise TypeError("array conversion failed")


class TestDirectBackendBoundaryContracts:
    """Direct Go/Julia/Mojo adapters validate inputs and outputs at their boundary."""

    @pytest.mark.parametrize("backend", DIRECT_EXTRACT_BACKENDS)
    @pytest.mark.parametrize(
        ("amps", "window"),
        [
            (np.ones((1, 4)), 2),
            (np.array([True, False]), 2),
            (np.array([1.0 + 1j, 2.0 + 0j]), 2),
            (np.array([1.0, np.nan, 2.0]), 2),
            (np.array([1.0, np.inf, 2.0]), 2),
            (np.ones(4), True),
            (np.ones(4), 0),
        ],
    )
    def test_extract_invalid_inputs_fail_before_optional_runtime_loading(
        self,
        backend: ExtractBackend,
        amps: np.ndarray,
        window: object,
    ) -> None:
        """Invalid extraction inputs are refused before any runtime loads."""
        # Loose alias: the parametrised window is deliberately invalid.
        unchecked: Callable[..., object] = backend
        with pytest.raises((TypeError, ValueError)):
            unchecked(amps, window)

    @pytest.mark.parametrize("backend", DIRECT_MOD_BACKENDS)
    @pytest.mark.parametrize(
        "env",
        [
            np.ones((1, 4)),
            np.array([True, False]),
            np.array([1.0 + 1j, 2.0 + 0j]),
            np.array([1.0, np.nan, 2.0]),
            np.array([1.0, np.inf, 2.0]),
        ],
    )
    def test_mod_invalid_inputs_fail_before_optional_runtime_loading(
        self,
        backend: ModBackend,
        env: np.ndarray,
    ) -> None:
        """Invalid modulation inputs are refused before any runtime loads."""
        with pytest.raises((TypeError, ValueError)):
            backend(env)

    @pytest.mark.parametrize("backend", DIRECT_EXTRACT_BACKENDS)
    @pytest.mark.parametrize(
        ("amps", "window"),
        [
            (np.array(["1.0", "2.0", "3.0"], dtype=object), 2),
            (np.array(["1.0", "2.0", "3.0"], dtype=np.str_), 2),
            (np.ones(4, dtype=np.float64), "2"),
            (np.ones(4, dtype=np.float64), np.str_("2")),
        ],
    )
    def test_extract_numeric_string_inputs_fail_before_optional_runtime_loading(
        self,
        backend: ExtractBackend,
        amps: np.ndarray,
        window: object,
    ) -> None:
        """Numeric-string extraction inputs are refused before any runtime loads."""
        with pytest.raises(ValueError, match="numeric-string"):
            _call(backend, amps, window)

    @pytest.mark.parametrize("backend", DIRECT_MOD_BACKENDS)
    @pytest.mark.parametrize(
        "env",
        [
            np.array(["0.1", "0.2"], dtype=object),
            np.array(["0.1", "0.2"], dtype=np.str_),
        ],
    )
    def test_mod_numeric_string_inputs_fail_before_optional_runtime_loading(
        self,
        backend: ModBackend,
        env: np.ndarray,
    ) -> None:
        """Numeric-string modulation inputs are refused before any runtime loads."""
        with pytest.raises(ValueError, match="numeric-string"):
            backend(env)

    def test_extract_output_validator_rejects_numeric_string_aliases(self) -> None:
        """The extraction output validator refuses numeric-string aliases."""
        with pytest.raises(ValueError, match="numeric-string"):
            envelope_validation.validate_extract_envelope_output(
                np.array(["0.5", "0.6"], dtype=object),
                n=2,
            )

    def test_mod_output_validator_rejects_numeric_string_aliases(self) -> None:
        """The modulation output validator refuses numeric-string aliases."""
        with pytest.raises(ValueError, match="numeric-string"):
            envelope_validation.validate_envelope_modulation_output("0.25")

    @pytest.mark.parametrize("value", ["", "   ", "not-a-number"])
    def test_numeric_string_helper_ignores_non_numeric_text(self, value: str) -> None:
        """Non-numeric text is not treated as a numeric-string alias."""
        assert not envelope_validation._contains_numeric_string_alias(value)

    def test_numeric_string_helper_tolerates_array_conversion_failure(self) -> None:
        """A value that cannot become an array is not a numeric-string alias."""
        assert not envelope_validation._contains_numeric_string_alias(
            _ArrayConversionFailure()
        )

    def test_vector_validator_preserves_nonnumeric_string_type_error(self) -> None:
        """A non-numeric string vector keeps its type error."""
        with pytest.raises(TypeError, match="amps must be numeric"):
            envelope_validation.validate_extract_envelope_input(
                np.array(["not-a-number"], dtype=object),
                2,
            )

    def test_private_vector_validator_rejects_disallowed_empty_vector(self) -> None:
        """An empty vector is refused where it is not allowed."""
        with pytest.raises(ValueError, match="must not be empty"):
            envelope_validation._as_finite_vector(
                np.array([], dtype=np.float64),
                name="amps",
                allow_empty=False,
            )

    def test_window_validator_preserves_nonnumeric_type_error(self) -> None:
        """A non-numeric window keeps its type error."""
        with pytest.raises(TypeError, match="window must be an integer"):
            _call(
                envelope_validation.validate_extract_envelope_input,
                np.ones(4, dtype=np.float64),
                2.5,
            )

    @pytest.mark.parametrize(
        "value",
        [
            True,
            0.25 + 0.0j,
            np.array([0.1, 0.2], dtype=np.float64),
            float("nan"),
        ],
    )
    def test_mod_output_validator_preserves_non_string_rejections(
        self,
        value: object,
    ) -> None:
        """Non-string invalid modulation outputs are still refused."""
        with pytest.raises((TypeError, ValueError)):
            envelope_validation.validate_envelope_modulation_output(value)

    @pytest.mark.parametrize("backend", DIRECT_EXTRACT_BACKENDS)
    def test_extract_empty_returns_empty_without_optional_runtime(
        self,
        backend: ExtractBackend,
    ) -> None:
        """An empty trace returns empty without loading a runtime."""
        result = backend(np.array([], dtype=np.float64), 3)
        assert result.dtype == np.float64
        assert result.shape == (0,)

    @pytest.mark.parametrize("backend", DIRECT_EXTRACT_BACKENDS)
    @pytest.mark.parametrize("window", [4, 8])
    def test_extract_global_rms_without_optional_runtime(
        self,
        backend: ExtractBackend,
        window: int,
    ) -> None:
        """A window covering the trace gives the global RMS without a runtime."""
        amps = np.array([-1.0, 2.0, -3.0, 4.0], dtype=np.float64)
        expected = np.full(4, np.sqrt(np.mean(amps * amps)), dtype=np.float64)
        np.testing.assert_allclose(backend(amps, window), expected, atol=0.0)

    @pytest.mark.parametrize("backend", DIRECT_MOD_BACKENDS)
    def test_mod_empty_and_non_positive_return_zero_without_optional_runtime(
        self,
        backend: ModBackend,
    ) -> None:
        """Empty and non-positive envelopes give zero depth without a runtime."""
        assert backend(np.array([], dtype=np.float64)) == 0.0
        assert backend(np.array([-3.0, -1.0], dtype=np.float64)) == 0.0


@unix_files
class TestDefectiveNativeFiles:
    """Every adapter refuses what a broken native file answers."""

    AMPLITUDES: list[object] = [1.0, 2.0, 3.0]

    def _extract(self, answer: str, owner: str) -> Call:
        module = f"experimental.accelerators.upde._envelope_{owner}"
        return Call(answer, f"{module}:extract_envelope_{owner}", [self.AMPLITUDES, 2])

    def _depth(self, answer: str, owner: str) -> Call:
        module = f"experimental.accelerators.upde._envelope_{owner}"
        return Call(
            answer, f"{module}:envelope_modulation_depth_{owner}", [self.AMPLITUDES]
        )

    def test_go_library(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_library(root / "go" / "libenvelope.so", DEFECTIVE_GO)

        assert outcomes(
            root,
            [
                *(self._extract(a, "go") for a in ("1 2 3", "refusal", "1 -2 3")),
                *(self._depth(a, "go") for a in ("0.5", "refusal", "1.5", "nan")),
            ],
        ) == [
            [1.0, 2.0, 3.0],
            "Go ExtractEnvelope rc=7",
            "envelope values must be non-negative",
            0.5,
            "Go EnvelopeModulationDepth rc=7",
            "modulation depth must lie in [0, 1]",
            "modulation depth must be finite",
        ]

    def test_mojo_program(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_program(root / "mojo" / "envelope_mojo")
        extracts = {
            "refusal": "Mojo envelope returned exit 1: no memory",
            "": "Mojo envelope RMS returned 0 lines, expected 3",
            "0.5\n0.6\n": "Mojo envelope RMS returned 2 lines, expected 3",
            "0.5\n\n0.6\n1\n": "Mojo envelope RMS returned 4 lines, expected 3",
            "1\n-2\n3\n": "envelope values must be non-negative",
        }
        depths = {
            "0.5\n0.6\n0.7\n": "Mojo envelope MOD returned 3 lines, expected 1",
            "none": "Mojo envelope MOD output must be finite real values",
            "inf": "Mojo envelope MOD output must be finite real values",
            "1.5": "modulation depth must lie in [0, 1]",
        }

        envelope, *refused_envelopes = outcomes(
            root, [self._extract(answer, "mojo") for answer in ("1\n2\n3\n", *extracts)]
        )
        depth, *refused_depths = outcomes(
            root, [self._depth(answer, "mojo") for answer in ("0.5", *depths)]
        )

        assert envelope == [1.0, 2.0, 3.0]
        assert refused_envelopes == list(extracts.values())
        assert depth == 0.5
        assert refused_depths == list(depths.values())

    def test_owners_behind_the_public_functions(self, tmp_path: Path) -> None:
        """A named owner that is wrong, failing or absent refuses, without NumPy."""
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(root, DEFECTIVE_KERNEL)
        extract = "upde.envelope:extract_envelope"
        depth = "upde.envelope:envelope_modulation_depth"

        def calls(function: str, arguments: list[object], *answers: str) -> list[Call]:
            """Ask the kernel for every answer, then the absent Go library."""
            return [
                *(Call(a, function, arguments, {"backend": "rust"}) for a in answers),
                Call("", function, arguments, {"backend": "go"}),
            ]

        failures = [
            "envelope backend 'rust' failed",
            "envelope backend 'go' unavailable",
        ]
        assert outcomes(
            root, calls(extract, [self.AMPLITUDES, 2], "1 2 3", "1 2", "refusal")
        ) == [[1.0, 2.0, 3.0], "envelope must contain 3 values", *failures]
        assert outcomes(
            root, calls(depth, [self.AMPLITUDES], "0.5", "1.5", "refusal")
        ) == [0.5, "modulation depth must lie in [0, 1]", *failures]

    def test_automatic_choice_keeps_the_error_of_a_failing_kernel(
        self, tmp_path: Path
    ) -> None:
        """The kernel works while the owners are timed and fails afterwards."""
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(
            root,
            """
import os

def extract_envelope_rust(amplitudes, window):
    if os.environ["ANSWER"] == "refusal":
        raise RuntimeError("no memory")
    return amplitudes

def envelope_modulation_depth_rust(envelope):
    return extract_envelope_rust(envelope, 0)[0]
""",
        )

        assert outcomes(
            root,
            [
                Call("", "upde.envelope:envelope_backend", ["extract"]),
                Call("refusal", "upde.envelope:extract_envelope", [self.AMPLITUDES, 2]),
                Call(
                    "refusal",
                    "upde.envelope:envelope_modulation_depth",
                    [self.AMPLITUDES],
                ),
            ],
        ) == ["rust", "no memory", "no memory"]


class TestRustParity:
    """Rust agrees with the NumPy law."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "rust" not in AVAILABLE_BACKENDS:
            pytest.skip("Rust backend not built")

    @given(
        n=st.integers(min_value=30, max_value=800),
        window=st.integers(min_value=2, max_value=25),
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=10,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_extract(self, n: int, window: int, seed: int) -> None:
        """Extraction agrees with the NumPy law on seeded traces."""
        # Hypothesis range keeps ``window ≤ n``. The ``window > n``
        # edge case is ill-defined (can't RMS a window you don't
        # have); Rust returns zeros, the other backends return a
        # whole-trace RMS. Parity tests stay in the physically
        # meaningful regime.
        amps = _amps(seed, n)
        ref = _ref_env(amps, window)
        prev = _force("rust")
        try:
            got = extract_envelope(amps, window)
        finally:
            _reset(prev)
        np.testing.assert_allclose(got, ref, atol=1e-12)

    def test_modulation(self) -> None:
        """Modulation depth agrees with the NumPy law."""
        env = _amps(7)
        ref = _ref_mod(env)
        prev = _force("rust")
        try:
            got = envelope_modulation_depth(env)
        finally:
            _reset(prev)
        assert abs(got - ref) < 1e-12


class TestJuliaParity:
    """Julia agrees with the NumPy law."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "julia" not in AVAILABLE_BACKENDS:
            pytest.skip("Julia backend not available")

    @pytest.mark.parametrize("seed", [0, 42])
    def test_extract_and_mod(self, seed: int) -> None:
        """Extraction and modulation depth agree with the NumPy law."""
        amps = _amps(seed)
        ref_env = _ref_env(amps, 10)
        ref_mod = _ref_mod(amps)
        prev = _force("julia")
        try:
            env = extract_envelope(amps, 10)
            mod = envelope_modulation_depth(amps)
        finally:
            _reset(prev)
        np.testing.assert_allclose(env, ref_env, atol=1e-12)
        assert abs(mod - ref_mod) < 1e-12


class TestGoParity:
    """Go agrees with the NumPy law."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "go" not in AVAILABLE_BACKENDS:
            pytest.skip("Go backend not built")

    @given(
        seed=st.integers(min_value=0, max_value=2**31 - 1),
    )
    @settings(
        max_examples=8,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    def test_extract(self, seed: int) -> None:
        """Extraction agrees with the NumPy law on seeded traces."""
        amps = _amps(seed)
        ref = _ref_env(amps, 10)
        prev = _force("go")
        try:
            got = extract_envelope(amps, 10)
        finally:
            _reset(prev)
        np.testing.assert_allclose(got, ref, atol=1e-12)


class TestMojoParity:
    """Mojo agrees with the NumPy law."""

    @pytest.fixture(autouse=True)
    def _skip_if_absent(self) -> None:
        if "mojo" not in AVAILABLE_BACKENDS:
            pytest.skip("Mojo backend not built")

    @pytest.mark.parametrize("seed", [0, 77])
    def test_extract(self, seed: int) -> None:
        """Extraction agrees with the NumPy law on seeded traces."""
        amps = _amps(seed)
        ref = _ref_env(amps, 10)
        prev = _force("mojo")
        try:
            got = extract_envelope(amps, 10)
        finally:
            _reset(prev)
        np.testing.assert_allclose(got, ref, atol=1e-9)


class TestCrossBackendConsistency:
    """All available owners agree with each other."""

    @pytest.mark.skipif(
        len(AVAILABLE_BACKENDS) < 2,
        reason="Only Python fallback available",
    )
    def test_all_backends_agree(self) -> None:
        """Every available owner gives the same envelope within tolerance."""
        amps = _amps(2026)
        ref_env = _ref_env(amps, 10)
        ref_mod = _ref_mod(amps)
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
                env = extract_envelope(amps, 10)
                mod = envelope_modulation_depth(amps)
            finally:
                _reset(prev)
            np.testing.assert_allclose(env, ref_env, atol=tolerances[backend])
            assert abs(mod - ref_mod) <= tolerances[backend]


class TestBackendTypingContracts:
    """Backend adapters annotate float64 arrays precisely."""

    @pytest.mark.parametrize(
        ("fn", "label"),
        [
            (extract_envelope_go, "go:extract"),
            (extract_envelope_julia, "julia:extract"),
            (extract_envelope_mojo, "mojo:extract"),
        ],
    )
    def test_extract_annotations_use_float64_ndarray(
        self, fn: Callable[..., object], label: str
    ) -> None:
        """Extraction adapters annotate float64 arrays."""
        hints = get_type_hints(fn)
        for name in ("amps", "return"):
            text = str(hints[name])
            assert_precise_ndarray_hint(
                hints[name],
                context=f"{label}:{name}",
            )
            assert "numpy.float64" in text, f"{label}:{name} missing float64 annotation"

    @pytest.mark.parametrize(
        ("fn", "label"),
        [
            (envelope_modulation_depth_go, "go:mod"),
            (envelope_modulation_depth_julia, "julia:mod"),
            (envelope_modulation_depth_mojo, "mojo:mod"),
        ],
    )
    def test_mod_annotations_use_float64_ndarray(
        self, fn: Callable[..., object], label: str
    ) -> None:
        """Modulation adapters annotate float64 arrays."""
        hints = get_type_hints(fn)
        text = str(hints["env"])
        assert_precise_ndarray_hint(
            hints["env"],
            context=f"{label}:env",
        )
        assert "numpy.float64" in text, f"{label}:env missing float64 annotation"


class TestBackendLoaderContracts:
    """Loader behaviour of the Julia and Rust envelope owners."""

    def test_rust_loader_flattens_inputs_and_returns_float64(self) -> None:
        """The compiled Rust loader ravels 2-D and strided input to float64."""
        if "rust" not in AVAILABLE_BACKENDS:
            pytest.skip("Rust backend not built")
        loaded = e_mod._load_rust_fns()
        extract_raw = loaded["extract"]
        assert callable(extract_raw)
        extract: ExtractBackend = extract_raw
        mod_raw = loaded["mod"]
        assert callable(mod_raw)
        mod: ModBackend = mod_raw
        amps = np.arange(1.0, 13.0).reshape(3, 4)
        strided = np.arange(1.0, 25.0)[::2]
        assert not strided.flags.c_contiguous

        for values in (amps, strided):
            got = extract(values, 3)
            assert got.dtype == np.float64
            assert got.shape == (values.size,)
            np.testing.assert_allclose(
                got, _oracle_env(values.ravel().tolist(), 3), rtol=1e-12, atol=0.0
            )
        depth = mod(np.array([[0.5, 0.75], [1.0, 1.25]]))
        assert isinstance(depth, float)
        assert depth == pytest.approx((1.25 - 0.5) / (1.25 + 0.5), rel=1e-15)


class TestDispatchFallbackChain:
    """Automatic dispatch falls through failing owners."""

    def test_dispatch_falls_back_to_next_backend_when_active_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failing active owner hands automatic dispatch to the next one."""
        calls: dict[str, int] = {"rust": 0, "go": 0}

        def _fail_rust() -> dict[str, object]:
            calls["rust"] += 1
            raise ImportError("rust unavailable")

        def _ok_go() -> dict[str, object]:
            calls["go"] += 1
            return {
                "extract": lambda amps, window: np.ascontiguousarray(
                    amps, dtype=np.float64
                ),
                "mod": lambda env: 0.25,
            }

        monkeypatch.setattr(e_mod, "ACTIVE_BACKEND", "rust")
        monkeypatch.setattr(e_mod, "AVAILABLE_BACKENDS", ["rust", "go", "python"])
        monkeypatch.setattr(e_mod, "_LOADERS", {"rust": _fail_rust, "go": _ok_go})
        monkeypatch.setattr(e_mod, "_BACKEND_CACHE", {})

        owner, fn = e_mod._dispatch("mod")
        assert owner == "go"
        assert callable(fn)
        assert float(fn(np.array([1.0], dtype=np.float64))) == 0.25
        assert calls == {"rust": 1, "go": 1}

    def test_dispatch_falls_back_to_python_when_active_backend_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An active owner that disappears falls back to the NumPy law."""

        def broken_loader() -> dict[str, object]:
            raise OSError("backend disappeared after discovery")

        monkeypatch.setattr(e_mod, "ACTIVE_BACKEND", "go")
        monkeypatch.setitem(e_mod._LOADERS, "go", broken_loader)
        e_mod._BACKEND_CACHE.pop("go", None)

        amps = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        got = extract_envelope(amps, window=2)
        expected = np.array([np.sqrt(2.5), np.sqrt(2.5), np.sqrt(6.5)])

        np.testing.assert_allclose(got, expected)


class TestExplicitOwnerContracts:
    """Named owners never hand the call to another owner."""

    @staticmethod
    def _use_go(monkeypatch: pytest.MonkeyPatch, loaded: dict[str, object]) -> None:
        """Install ``loaded`` as the Go owner, with Go active."""
        monkeypatch.setattr(e_mod, "ACTIVE_BACKEND", "go")
        monkeypatch.setattr(e_mod, "AVAILABLE_BACKENDS", ["go", "python"])
        monkeypatch.setattr(e_mod, "_BACKEND_CACHE", {})
        monkeypatch.setitem(e_mod._LOADERS, "go", lambda: loaded)

    def test_named_owner_without_the_operation_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A named owner lacking the slot refuses; ``auto`` moves on to Python."""
        self._use_go(monkeypatch, {"mod": lambda env: 0.5})
        with pytest.raises(RuntimeError, match="'go' lacks extract"):
            extract_envelope(np.array([1.0, 2.0, 3.0]), 2, backend="go")
        assert e_mod.envelope_backend("extract") == "python"
