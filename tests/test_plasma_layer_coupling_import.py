# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — plasma layer-coupling import tests

"""The imported layer coupling moves the engine as the layer mean field does.

The reference below evaluates scpn-control's published layer equation from its
order parameters. It shares no code with the import. One explicit Euler step of
length 1 returns the whole phase velocity, so a step compares velocities at full
precision.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.adapters import LayerCouplingImport, PlasmaControlBridge
from scpn_phase_orchestrator.upde.engine import UPDEEngine

pytestmark = pytest.mark.filterwarnings("error")

FloatArray = NDArray[np.float64]
_R = TypeVar("_R")

K2 = np.array([[0.7, 0.2], [0.5, 0.9]])
LAG2 = np.array([[0.3, -0.4], [0.1, 0.25]])
SIZES2 = [1, 3]
OMEGA2 = np.array([1.0, 2.0, 3.0, 4.0])


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments that are deliberately outside its types."""
    return fn(*args, **kwargs)


def _mean_field_velocity(
    theta: FloatArray,
    omega: FloatArray,
    coupling: FloatArray,
    lags: FloatArray,
    sizes: Sequence[int],
    gain: float,
    zeta: float,
    psi: float,
) -> FloatArray:
    """Evaluate the layer equation from the order parameter of every layer."""
    bounds = np.cumsum([0, *sizes])
    layers = [slice(bounds[m], bounds[m + 1]) for m in range(len(sizes))]
    order = [np.mean(np.exp(1j * theta[layer])) for layer in layers]
    velocity = omega.copy()
    for target, layer in enumerate(layers):
        for source, z in enumerate(order):
            velocity[layer] += (
                gain
                * coupling[source, target]
                * np.abs(z)
                * np.sin(np.angle(z) - theta[layer] - lags[source, target])
            )
    return velocity + zeta * np.sin(psi - theta)


def _engine_step(
    imported: LayerCouplingImport, theta: FloatArray, psi: float
) -> FloatArray:
    """Advance the public engine by one explicit Euler step of length 1."""
    engine = UPDEEngine(theta.size, dt=1.0, method="euler")
    return engine.step(
        theta,
        imported.omega,
        imported.coupling.knm,
        imported.zeta,
        psi,
        imported.coupling.alpha,
    )


def _phase_error(a: FloatArray, b: FloatArray) -> float:
    """Return the largest distance between two phase vectors on the circle."""
    return float(np.max(np.abs(np.angle(np.exp(1j * (a - b))))))


def test_two_layers_give_the_transposed_size_normalised_blocks() -> None:
    """Every entry of the asymmetric, lagged two-layer case is the hand value."""
    imported = PlasmaControlBridge.import_layer_coupling(
        K2, n_osc_per_layer=SIZES2, omega=OMEGA2, alpha=LAG2, gain=2.0
    )
    inner = 2.0 * 0.9 / 3.0
    np.testing.assert_allclose(
        imported.coupling.knm,
        [
            [0.0, 2.0 * 0.5 / 3.0, 2.0 * 0.5 / 3.0, 2.0 * 0.5 / 3.0],
            [2.0 * 0.2, 0.0, inner, inner],
            [2.0 * 0.2, inner, 0.0, inner],
            [2.0 * 0.2, inner, inner, 0.0],
        ],
        rtol=1e-15,
    )
    np.testing.assert_array_equal(
        imported.coupling.alpha,
        [
            [0.0, 0.1, 0.1, 0.1],
            [-0.4, 0.0, 0.25, 0.25],
            [-0.4, 0.25, 0.0, 0.25],
            [-0.4, 0.25, 0.25, 0.0],
        ],
    )
    drift = [-2.0 * 0.7 * np.sin(0.3), *[-inner * np.sin(0.25)] * 3]
    np.testing.assert_allclose(imported.omega_offset, drift, rtol=1e-15)
    np.testing.assert_allclose(imported.omega, OMEGA2 + drift, rtol=1e-15)
    assert imported.zeta == 0.0
    assert imported.coupling.active_template == "plasma_layer_mean_field"


def test_without_lags_the_frequencies_are_unchanged() -> None:
    """A layer diagonal without a lag adds no drift."""
    imported = PlasmaControlBridge.import_layer_coupling(
        K2, n_osc_per_layer=SIZES2, omega=OMEGA2
    )
    np.testing.assert_array_equal(imported.omega_offset, np.zeros(4))
    np.testing.assert_array_equal(imported.omega, OMEGA2)
    np.testing.assert_array_equal(imported.coupling.alpha, np.zeros((4, 4)))


@pytest.mark.parametrize(
    "sizes", [[1], [5], [1, 3], [2, 2, 2], [4, 1, 7], [1 + m % 4 for m in range(16)]]
)
@pytest.mark.parametrize("lagged", [False, True])
@pytest.mark.parametrize("gain", [1.3, -0.7])
def test_one_engine_step_equals_the_layer_mean_field(
    sizes: list[int], lagged: bool, gain: float
) -> None:
    """The engine reproduces the layer equation, driver included, to 1e-12."""
    rng = np.random.default_rng(len(sizes) * 100 + sum(sizes))
    n_layers = len(sizes)
    coupling = rng.uniform(0.0, 1.0, (n_layers, n_layers))
    lags = rng.uniform(-1.0, 1.0, (n_layers, n_layers)) * lagged
    theta = rng.uniform(0.0, 2.0 * np.pi, sum(sizes))
    omega = rng.uniform(-3.0, 3.0, sum(sizes))
    imported = PlasmaControlBridge.import_layer_coupling(
        coupling,
        n_osc_per_layer=sizes,
        omega=omega,
        alpha=lags,
        gain=gain,
        zeta=np.full(n_layers, 0.4),
    )
    expected = theta + _mean_field_velocity(
        theta, omega, coupling, lags, sizes, gain=gain, zeta=0.4, psi=0.8
    )
    assert _phase_error(_engine_step(imported, theta, psi=0.8), expected) <= 1e-12


def test_the_original_frequencies_miss_the_drift_of_a_lagged_layer() -> None:
    """Without the returned frequencies the engine leaves the layer equation."""
    theta = np.array([0.1, 1.0, 2.5, 4.0])
    imported = PlasmaControlBridge.import_layer_coupling(
        K2, n_osc_per_layer=SIZES2, omega=OMEGA2, alpha=LAG2
    )
    unadjusted = LayerCouplingImport(
        coupling=imported.coupling,
        omega=OMEGA2,
        omega_offset=np.zeros(4),
        zeta=imported.zeta,
    )
    expected = theta + _mean_field_velocity(
        theta, OMEGA2, K2, LAG2, SIZES2, gain=1.0, zeta=0.0, psi=0.0
    )
    assert _phase_error(_engine_step(unadjusted, theta, psi=0.0), expected) > 0.05


def test_uncoupled_layers_are_a_valid_model() -> None:
    """Zero coupling leaves every oscillator at its natural frequency."""
    imported = PlasmaControlBridge.import_layer_coupling(
        np.zeros((2, 2)), n_osc_per_layer=SIZES2, omega=OMEGA2, alpha=LAG2
    )
    np.testing.assert_array_equal(imported.coupling.knm, np.zeros((4, 4)))
    np.testing.assert_array_equal(imported.omega, OMEGA2)


@pytest.mark.parametrize("each", [(2, 2, 2), np.array([2, 2, 2])])
def test_an_integer_size_applies_to_every_layer(
    each: tuple[int, ...] | NDArray[np.int64],
) -> None:
    """One integer and the same size written for each layer agree."""
    omega = np.arange(6.0)
    matrix = np.full((3, 3), 0.5)
    one = PlasmaControlBridge.import_layer_coupling(
        matrix, n_osc_per_layer=2, omega=omega
    )
    listed = PlasmaControlBridge.import_layer_coupling(
        matrix, n_osc_per_layer=each, omega=omega
    )
    np.testing.assert_array_equal(one.coupling.knm, listed.coupling.knm)


def test_a_mean_field_driver_phase_is_recomputed_at_every_step() -> None:
    """The documented rule follows ``global_mean_field``; a constant does not."""
    omega = np.array([1.0, 1.4, -0.6, 0.3])
    imported = PlasmaControlBridge.import_layer_coupling(
        K2, n_osc_per_layer=SIZES2, omega=omega, alpha=LAG2, zeta=0.8
    )
    engine = UPDEEngine(4, dt=0.01, method="euler")
    start = np.array([0.1, 1.0, 2.5, 4.0])

    def mean_field(theta: FloatArray) -> float:
        """Return the angle of the sum of the layers' order parameters."""
        order = [np.mean(np.exp(1j * theta[:1])), np.mean(np.exp(1j * theta[1:]))]
        return float(np.angle(sum(order)))

    layered, renewed, constant = start.copy(), start.copy(), start.copy()
    for _ in range(300):
        layered = layered + 0.01 * _mean_field_velocity(
            layered, omega, K2, LAG2, SIZES2, 1.0, 0.8, mean_field(layered)
        )
        renewed, constant = (
            engine.step(
                theta,
                imported.omega,
                imported.coupling.knm,
                imported.zeta,
                psi,
                imported.coupling.alpha,
            )
            for theta, psi in (
                (renewed, mean_field(renewed)),
                (constant, mean_field(start)),
            )
        )
    assert _phase_error(renewed, layered) <= 1e-11
    assert _phase_error(constant, layered) > 0.05


def test_imports_compare_by_identity() -> None:
    """Comparing two imports gives an answer instead of an array error."""
    one, other = (
        PlasmaControlBridge.import_layer_coupling(
            K2, n_osc_per_layer=SIZES2, omega=OMEGA2
        )
        for _ in range(2)
    )
    assert one == one
    assert one != other


def test_the_inputs_are_not_changed_or_shared() -> None:
    """The import writes to none of its inputs and keeps no view of them."""
    matrix, lags, omega = K2.copy(), LAG2.copy(), OMEGA2.copy()
    imported = PlasmaControlBridge.import_layer_coupling(
        matrix, n_osc_per_layer=SIZES2, omega=omega, alpha=lags
    )
    before = imported.omega.copy(), imported.coupling.knm.copy()
    np.testing.assert_array_equal(matrix, K2)
    np.testing.assert_array_equal(lags, LAG2)
    np.testing.assert_array_equal(omega, OMEGA2)
    for source in (matrix, lags, omega):
        source[...] = 99.0
    np.testing.assert_array_equal(imported.omega, before[0])
    np.testing.assert_array_equal(imported.coupling.knm, before[1])


@pytest.mark.parametrize("zeta", [0.6, [0.6, 0.6]])
def test_a_uniform_driver_gain_is_returned(zeta: object) -> None:
    """A scalar and equal per-layer gains give the one engine gain."""
    imported = PlasmaControlBridge.import_layer_coupling(
        K2, n_osc_per_layer=SIZES2, omega=OMEGA2, zeta=zeta
    )
    assert imported.zeta == 0.6


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"layer_coupling": np.zeros((2, 3))}, "square"),
        ({"layer_coupling": np.zeros(4)}, "square"),
        ({"layer_coupling": np.zeros((0, 0))}, "non-empty"),
        ({"layer_coupling": [[0.1, -0.1], [0.1, 0.1]]}, "non-negative"),
        ({"layer_coupling": [[0.1, np.nan], [0.1, 0.1]]}, "finite"),
        ({"layer_coupling": [[True, False], [False, True]]}, "layer coupling"),
        ({"n_osc_per_layer": 0}, "n_osc_per_layer"),
        ({"n_osc_per_layer": True}, "n_osc_per_layer"),
        ({"n_osc_per_layer": 2.0}, "n_osc_per_layer"),
        ({"n_osc_per_layer": "13"}, "each of the 2 layers"),
        ({"n_osc_per_layer": b"\x01\x03"}, "each of the 2 layers"),
        ({"n_osc_per_layer": np.array([[1, 3]])}, "each of the 2 layers"),
        ({"n_osc_per_layer": np.array([1.0, 3.0])}, "n_osc_per_layer"),
        ({"n_osc_per_layer": np.array([True, True])}, "n_osc_per_layer"),
        ({"n_osc_per_layer": [4]}, "each of the 2 layers"),
        ({"n_osc_per_layer": [4, 0]}, "n_osc_per_layer"),
        ({"n_osc_per_layer": [1, 2]}, "omega shape"),
        ({"omega": OMEGA2.reshape(2, 2)}, "omega shape"),
        ({"omega": [1.0, 2.0, 3.0, np.inf]}, "omega"),
        ({"alpha": np.zeros((4, 4))}, "alpha shape"),
        ({"alpha": [[0.0, np.nan], [0.0, 0.0]]}, "alpha"),
        ({"gain": np.inf}, "gain"),
        ({"gain": True}, "gain"),
        ({"gain": 1e308, "layer_coupling": np.full((2, 2), 1e10)}, "gain times"),
        (
            {
                "layer_coupling": [[1.7e308]],
                "alpha": [[-np.pi / 2]],
                "n_osc_per_layer": 1,
                "omega": [1.7e308],
            },
            "omega plus the own coupling term",
        ),
        ({"zeta": [0.1, 0.2]}, "uniform"),
        ({"zeta": [0.1, 0.1, 0.1]}, "zeta must be a scalar"),
        ({"zeta": -0.1}, "zeta must be non-negative"),
        ({"zeta": [np.nan, np.nan]}, "zeta"),
    ],
)
def test_invalid_inputs_are_refused(change: dict[str, Any], reason: str) -> None:
    """Every malformed input is refused with a reason that names it."""
    arguments: dict[str, Any] = {
        "layer_coupling": K2,
        "n_osc_per_layer": SIZES2,
        "omega": OMEGA2,
    }
    with pytest.raises(ValueError, match=reason):
        _call(PlasmaControlBridge.import_layer_coupling, **(arguments | change))
