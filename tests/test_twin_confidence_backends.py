# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Per-backend parity tests for twin-confidence

"""Per-backend parity tests for the twin-confidence divergence kernel.

Complements ``test_twin_confidence.py`` (which exercises the active backend)
by checking each non-Python backend individually against the NumPy reference,
and by covering the shared backend-validation contract that runs regardless of
which toolchains are installed.

Each backend gates on its toolchain being present:

* Rust — always in a working SPO dev environment (built by maturin). Bit-exact
  parity (Python and Rust share f64 arithmetic on the same hardware).
* Go — needs ``go/libtwin_confidence.so``. Bit-exact parity.
* Julia — needs ``juliacall`` and ``julia/twin_confidence.jl``. Bit-exact parity.
* Mojo — needs ``mojo/twin_confidence_mojo``. The Wasserstein term is bit-exact;
  the Jensen–Shannon term carries a ~1e-9 floor because Mojo's ``std.math.log``
  is an approximation, so its parity budget is ``1e-8``.

The existing fault-injection cases below check rejection of malformed native
outputs and missing runtime artifacts, which healthy installed toolchains do
not produce on demand. They do not establish parity; the public-path and
per-backend tests use the actual compiled runtimes for that claim.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _twin_confidence_go as go_mod,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _twin_confidence_julia as julia_mod,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _twin_confidence_mojo as mojo_mod,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _twin_confidence_validation as validation,
)
from scpn_phase_orchestrator.monitor import twin_confidence as tc
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    unix_files,
    write_kernel,
    write_library,
    write_program,
)

twin_divergence_go = go_mod.twin_divergence_go
twin_divergence_julia = julia_mod.twin_divergence_julia
twin_divergence_mojo = mojo_mod.twin_divergence_mojo

TwinBackend = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int],
    np.ndarray,
]
LN2 = float(np.log(2.0))


DEFECTIVE_KERNEL = """
import os

def twin_divergence_rust(*arguments):
    return [float(number) for number in os.environ["ANSWER"].split()]
"""

DEFECTIVE_GO = """
#include <stdlib.h>
int TwinDivergence(const double *model_phases, const double *observed_phases,
                   const double *model_order, const double *observed_order,
                   int n, int w, int bins, double *out) {
  char *rest = getenv("ANSWER");
  if (rest[0] == 'r') return 7;
  out[0] = strtod(rest, &rest);
  out[1] = strtod(rest, &rest);
  return 0;
}
"""


class _ArrayRaises:
    """Array-like sentinel that refuses NumPy coercion."""

    def __array__(self, dtype: object | None = None) -> np.ndarray:
        """Raise during NumPy array coercion."""
        raise ValueError("array coercion refused")


def _rust_backend(
    a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, n: int, w: int, nb: int
) -> np.ndarray:
    from spo_kernel import twin_divergence_rust

    return np.asarray(
        twin_divergence_rust(
            np.ascontiguousarray(a),
            np.ascontiguousarray(b),
            np.ascontiguousarray(c),
            np.ascontiguousarray(d),
            n,
            w,
            nb,
        )
    )


def _available(name: str) -> bool:
    try:
        tc._load_backend(name)
    except (ImportError, RuntimeError, OSError, KeyError):
        return False
    return True


def _backend(name: str) -> TwinBackend:
    table: dict[str, TwinBackend] = {
        "rust": _rust_backend,
        "go": twin_divergence_go,
        "julia": twin_divergence_julia,
        "mojo": twin_divergence_mojo,
    }
    return table[name]


_TOLERANCE = {"rust": 1e-12, "go": 1e-12, "julia": 1e-12, "mojo": 1e-8}


# ---------------------------------------------------------------------
# Shared validation contract (always runs)
# ---------------------------------------------------------------------


def test_validation_helper_is_linked_to_backends() -> None:
    assert callable(validation.validate_twin_divergence_backend_inputs)
    assert callable(validation.validate_twin_divergence_backend_output)


def test_validation_inputs_round_trip() -> None:
    out = validation.validate_twin_divergence_backend_inputs(
        [0.1, 0.2], [0.3, 0.4], [0.5, 0.6, 0.7], [0.1, 0.2, 0.3], 2, 3, 12
    )
    model_phases, observed_phases, model_order, observed_order, n, w, nb = out
    assert n == 2
    assert w == 3
    assert nb == 12
    assert model_phases.dtype == np.float64
    assert observed_order.shape == (3,)


def test_validation_rejects_boolean_alias() -> None:
    with pytest.raises(ValueError, match="boolean"):
        validation._validate_vector([True, False], name="model_phases")


def test_validation_rejects_complex() -> None:
    with pytest.raises(ValueError, match="real-valued"):
        validation._validate_vector([1 + 2j, 3], name="model_phases")


def test_validation_rejects_non_numeric_array() -> None:
    with pytest.raises(ValueError, match="finite one-dimensional"):
        validation._validate_vector(["a", "b"], name="model_phases")


@pytest.mark.parametrize(
    ("field", "payload"),
    [
        ("model_phases", np.array(["0.1", "0.2"], dtype=object)),
        ("observed_phases", np.array(["0.3", "0.4"], dtype=object)),
        ("model_order", np.array(["0.5", "0.6"], dtype=object)),
        ("observed_order", np.array(["0.2", "0.3"], dtype=object)),
    ],
)
def test_validation_rejects_numeric_string_arrays(
    field: str,
    payload: object,
) -> None:
    values: dict[str, object] = {
        "model_phases": np.array([0.1, 0.2], dtype=np.float64),
        "observed_phases": np.array([0.3, 0.4], dtype=np.float64),
        "model_order": np.array([0.5, 0.6], dtype=np.float64),
        "observed_order": np.array([0.2, 0.3], dtype=np.float64),
    }
    values[field] = payload

    with pytest.raises(ValueError, match="numeric-string"):
        validation.validate_twin_divergence_backend_inputs(
            values["model_phases"],
            values["observed_phases"],
            values["model_order"],
            values["observed_order"],
            2,
            2,
            8,
        )


def test_validation_numeric_string_alias_helpers_cover_false_paths() -> None:
    payload = _ArrayRaises()

    assert validation._is_numeric_string_alias(1.0) is False
    assert validation._is_numeric_string_alias("not-a-number") is False
    assert validation._contains_numeric_string_alias(payload) is False
    assert (
        validation._contains_numeric_string_alias(
            np.array([1.0, "not-a-number"], dtype=object)
        )
        is False
    )
    assert (
        validation._contains_numeric_string_alias(np.array([1.0, "2.0"], dtype=object))
        is True
    )


def test_validation_rejects_non_one_dimensional() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        validation._validate_vector(np.zeros((2, 2)), name="model_phases")


def test_validation_rejects_non_finite() -> None:
    with pytest.raises(ValueError, match="finite"):
        validation._validate_vector([0.1, np.nan], name="model_phases")


def test_validation_rejects_order_out_of_range() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        validation._validate_order_vector([0.5, 1.2], name="model_order")


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_validation_rejects_non_positive_int(bad: object) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        validation._validate_positive_int(bad, name="n")


def test_validation_inputs_reject_phase_length_mismatch() -> None:
    with pytest.raises(ValueError, match="phase vector lengths"):
        validation.validate_twin_divergence_backend_inputs(
            [0.1, 0.2], [0.3, 0.4], [0.5], [0.6], 3, 1, 8
        )


def test_validation_inputs_reject_order_length_mismatch() -> None:
    with pytest.raises(ValueError, match="order vector lengths"):
        validation.validate_twin_divergence_backend_inputs(
            [0.1, 0.2], [0.3, 0.4], [0.5], [0.6], 2, 2, 8
        )


def test_validation_output_round_trip() -> None:
    out = validation.validate_twin_divergence_backend_output(
        np.array([0.3, 0.4], dtype=np.float64)
    )
    assert out.tolist() == [0.3, 0.4]


def test_validation_output_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"not \(2,\)"):
        validation.validate_twin_divergence_backend_output([0.1, 0.2, 0.3])


def test_validation_output_rejects_non_finite() -> None:
    with pytest.raises(ValueError, match="finite"):
        validation.validate_twin_divergence_backend_output([np.inf, 0.1])


def test_validation_output_rejects_numeric_string_pair() -> None:
    with pytest.raises(ValueError, match="numeric-string"):
        validation.validate_twin_divergence_backend_output(["0.1", "0.2"])


def test_validation_output_normalises_array_coercion_failure() -> None:
    with pytest.raises(ValueError, match="finite numeric pair"):
        validation.validate_twin_divergence_backend_output(_ArrayRaises())


@pytest.mark.parametrize(
    "payload",
    [
        np.array([False, False]),
        np.array([np.bool_(False), 0.1], dtype=object),
    ],
)
def test_validation_output_rejects_boolean_aliases(payload: object) -> None:
    with pytest.raises(ValueError, match="boolean"):
        validation.validate_twin_divergence_backend_output(payload)


@pytest.mark.parametrize(
    "payload",
    [
        np.array([0.1 + 0.2j, 0.2 + 0.3j]),
        np.array([np.complex128(0.1 + 0.2j), 0.2], dtype=object),
    ],
)
def test_validation_output_rejects_complex_aliases(payload: object) -> None:
    with pytest.raises(ValueError, match="real-valued"):
        validation.validate_twin_divergence_backend_output(payload)


def test_validation_output_preserves_real_numeric_object_pair() -> None:
    out = validation.validate_twin_divergence_backend_output(
        np.array([np.float64(0.3), np.int64(0)], dtype=object)
    )

    assert out.dtype == np.float64
    assert out.tolist() == [0.3, 0.0]


def test_validation_output_rejects_js_out_of_range() -> None:
    with pytest.raises(ValueError, match="Jensen"):
        validation.validate_twin_divergence_backend_output([1.0, 0.1])


def test_validation_output_rejects_w1_out_of_range() -> None:
    with pytest.raises(ValueError, match="Wasserstein"):
        validation.validate_twin_divergence_backend_output([0.1, 1.5])


# ---------------------------------------------------------------------
# Bridge input validation runs before the toolchain (always runs)
# ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "backend_fn",
    [twin_divergence_go, twin_divergence_julia, twin_divergence_mojo],
)
def test_bridge_validates_before_toolchain(backend_fn: TwinBackend) -> None:
    with pytest.raises(ValueError, match="order-parameter values"):
        backend_fn(
            np.array([0.1, 0.2]),
            np.array([0.3, 0.4]),
            np.array([0.5, 9.0]),
            np.array([0.5, 0.6]),
            2,
            2,
            8,
        )


@pytest.mark.parametrize(
    "backend_fn",
    [twin_divergence_go, twin_divergence_julia, twin_divergence_mojo],
)
def test_bridge_rejects_numeric_string_inputs_before_toolchain(
    backend_fn: TwinBackend,
) -> None:
    with pytest.raises(ValueError, match="numeric-string"):
        backend_fn(
            cast("validation.FloatArray", np.array(["0.1", "0.2"], dtype=object)),
            np.array([0.3, 0.4], dtype=np.float64),
            np.array([0.5, 0.6], dtype=np.float64),
            np.array([0.2, 0.3], dtype=np.float64),
            2,
            2,
            8,
        )


# ---------------------------------------------------------------------
# Per-backend parity (gated on toolchain availability)
# ---------------------------------------------------------------------


@unix_files
class TestDefectiveNativeFiles:
    """Every adapter refuses what a broken native file answers."""

    TICK: list[object] = [[0.1, 0.2], [0.3, 0.4], [0.5], [0.6]]
    OUTSIDE = {
        "0.9 0.1": "Jensen–Shannon divergence 0.9 outside [0, ln 2]",
        "0.1 1.5": "Wasserstein-1 distance 1.5 outside [0, 1]",
    }

    def _seen(self, root: Path, owner: str, *answers: str) -> list[object]:
        module = f"experimental.accelerators.monitor._twin_confidence_{owner}"
        function = f"{module}:twin_divergence_{owner}"
        return outcomes(
            root, [Call(answer, function, [*self.TICK, 2, 1, 8]) for answer in answers]
        )

    def test_go_library(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)

        [absent] = self._seen(root, "go", "0.1 0.2")
        write_library(root / "go" / "libtwin_confidence.so", DEFECTIVE_GO)

        assert "libtwin_confidence.so not found" in str(absent)
        assert self._seen(
            root, "go", "0.1 0.2", "refusal", "0.1 nan", *self.OUTSIDE
        ) == [
            [0.1, 0.2],
            "Go TwinDivergence rc=7",
            "backend output must be finite",
            *self.OUTSIDE.values(),
        ]

    def test_mojo_program(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        count = "Mojo twin_confidence must emit exactly 2 scalar line(s), got "
        refusals = {
            "refusal": "Mojo twin_confidence returned exit 1: no memory",
            "0.1\n": f"{count}1",
            "0.1\n\n0.2\n": f"{count}3",
            "0.1\nnone\n": "Mojo twin_confidence emitted a non-scalar value: 'none'",
        } | {answer.replace(" ", "\n"): text for answer, text in self.OUTSIDE.items()}

        [absent] = self._seen(root, "mojo", "0.1\n0.2\n")
        write_program(root / "mojo" / "twin_confidence_mojo")
        pair, *seen = self._seen(root, "mojo", "0.1\n0.2\n", *refusals)

        assert "twin_confidence_mojo not built" in str(absent)
        assert pair == [0.1, 0.2]
        assert seen == list(refusals.values())

    def test_kernel_behind_the_public_function(self, tmp_path: Path) -> None:
        root = checkout_with_own_native_files(tmp_path)
        write_kernel(root, DEFECTIVE_KERNEL)
        refusals = {
            "0.1": "backend 'rust' output shape (1,) is not (2,)",
            "0.1 nan": "backend 'rust' produced a non-finite divergence",
        } | {answer: f"backend 'rust' {text}" for answer, text in self.OUTSIDE.items()}

        assert outcomes(
            root,
            [
                Call(
                    answer, "monitor.twin_confidence:phase_order_divergence", self.TICK
                )
                for answer in refusals
            ],
        ) == list(refusals.values())


@pytest.mark.parametrize("backend_name", ["rust", "go", "julia", "mojo"])
def test_public_divergence_uses_real_backend(backend_name: str) -> None:
    if backend_name not in tc.AVAILABLE_BACKENDS:
        pytest.skip(f"{backend_name} backend toolchain not available")

    phases = np.array([0.1, 0.7, 1.3, 2.1, 3.4, 5.2])
    observed = np.array([0.2, 0.6, 1.5, 2.0, 3.1, 5.5])
    model_order = np.array([0.2, 0.5, 0.8])
    observed_order = np.array([0.3, 0.4, 0.7])
    original = tc.ACTIVE_BACKEND
    try:
        tc.ACTIVE_BACKEND = "python"
        reference = tc.phase_order_divergence(
            phases, observed, model_order, observed_order
        )
        tc._BACKEND_CACHE.pop(backend_name, None)
        tc.ACTIVE_BACKEND = backend_name
        result = tc.phase_order_divergence(
            phases, observed, model_order, observed_order
        )
    finally:
        tc.ACTIVE_BACKEND = original

    tolerance = _TOLERANCE[backend_name]
    assert result.backend == backend_name
    assert result.phase_js_divergence == pytest.approx(
        reference.phase_js_divergence, abs=tolerance
    )
    assert result.order_wasserstein == pytest.approx(
        reference.order_wasserstein, abs=tolerance
    )


@pytest.mark.parametrize("backend_name", ["rust", "go", "julia", "mojo"])
def test_backend_parity_against_reference(backend_name: str) -> None:
    if not _available(backend_name):
        pytest.skip(f"{backend_name} backend toolchain not available")
    fn = _backend(backend_name)
    tol = _TOLERANCE[backend_name]
    rng = np.random.default_rng(2024)
    max_dev = 0.0
    for _ in range(25):
        n = int(rng.integers(5, 220))
        w = int(rng.integers(2, 96))
        nb = int(rng.integers(4, 80))
        a = rng.uniform(-14.0, 14.0, n)
        b = rng.uniform(-14.0, 14.0, n)
        c = rng.uniform(0.0, 1.0, w)
        d = rng.uniform(0.0, 1.0, w)
        reference = tc._python_kernel(a, b, c, d, n, w, nb)
        out = np.asarray(fn(a, b, c, d, n, w, nb))
        max_dev = max(
            max_dev,
            abs(out[0] - reference[0]),
            abs(out[1] - reference[1]),
        )
    assert max_dev < tol, f"{backend_name} parity {max_dev:.2e} exceeds {tol:.0e}"


@pytest.mark.parametrize("backend_name", ["rust", "go", "julia", "mojo"])
def test_backend_identical_streams_are_zero(backend_name: str) -> None:
    if not _available(backend_name):
        pytest.skip(f"{backend_name} backend toolchain not available")
    fn = _backend(backend_name)
    phases = np.array([0.2, 1.4, 2.6, 3.8, 5.0])
    order = np.array([0.3, 0.5, 0.7])
    out = np.asarray(fn(phases, phases.copy(), order, order.copy(), 5, 3, 36))
    assert out[0] == pytest.approx(0.0, abs=_TOLERANCE[backend_name])
    assert out[1] == pytest.approx(0.0, abs=_TOLERANCE[backend_name])


def test_backends_agree_pairwise() -> None:
    present = [name for name in ("rust", "go", "julia", "mojo") if _available(name)]
    if len(present) < 2:
        pytest.skip("need at least two backends for cross-backend agreement")
    rng = np.random.default_rng(55)
    a = rng.uniform(0.0, 2.0 * np.pi, 100)
    b = rng.uniform(0.0, 2.0 * np.pi, 100)
    c = rng.uniform(0.0, 1.0, 40)
    d = rng.uniform(0.0, 1.0, 40)
    outputs = {
        name: np.asarray(_backend(name)(a, b, c, d, 100, 40, 48)) for name in present
    }
    baseline = outputs[present[0]]
    for name, out in outputs.items():
        tol = max(_TOLERANCE[name], _TOLERANCE[present[0]])
        assert out[0] == pytest.approx(baseline[0], abs=tol)
        assert out[1] == pytest.approx(baseline[1], abs=tol)
