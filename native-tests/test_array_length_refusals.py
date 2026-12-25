# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Array lengths and memory at the native boundary

"""Counts of a native call that do not fit its arrays or the memory are refused.

Every case calls the installed kernel. A refusal is an ordinary Python exception,
so the process and the interpreter state survive it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias, cast

import numpy as np
import pytest
import spo_kernel

Arguments: TypeAlias = dict[str, object]

_THREE = np.array([0.1, 0.4, 0.9])
_NINE = np.linspace(0.1, 0.9, 9)
_RING = np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0])
_SIX = np.linspace(0.2, 2.2, 6)
_NETWORK: Arguments = {
    "phases": _THREE,
    "omegas": _THREE,
    "knm": _RING,
    "alpha": _NINE,
    "_n": 3,
    "zeta": 0.1,
    "psi": 0.2,
    "dt": 0.01,
    "n_steps": 2,
}
_SWING: Arguments = {
    "theta": _THREE,
    "omega_dot": _THREE,
    "power": _THREE,
    "knm_flat": _RING,
    "inertia": _THREE,
    "damping": _THREE,
    "n": 3,
    "dt": 0.01,
}
_TRIALS: Arguments = {"phases_flat": _SIX, "n_trials": 2, "n_timepoints": 3}
_SERIES: Arguments = {"phases_flat": _SIX, "t": 3, "n": 2}

# A call that fits for each function. Every array of floats is checked against the
# counts; an array of integers holds indices and has a length of its own.
FITTING: dict[str, Arguments] = {
    "pid_decomposition_rust": {
        "phase_history": _SIX,
        "t": 3,
        "n": 2,
        "group_a": np.array([0]),
        "group_b": np.array([1]),
        "n_bins": 4,
    },
    "fiedler_value_rust": {"knm": _RING, "n": 3},
    "fiedler_vector_rust": {"knm": _RING, "n": 3},
    "spectral_gap_rust": {"knm": _RING, "n": 3},
    "critical_coupling_rust": {"omegas": _THREE, "knm": _RING, "n": 3},
    "sync_convergence_rate_rust": {
        "knm": _RING,
        "omegas": _THREE,
        "n": 3,
        "gamma_max": 0.5,
    },
    "transfer_entropy_matrix_rust": {
        "phase_series": _SIX,
        "n_osc": 2,
        "n_time": 3,
        "n_bins": 4,
    },
    "recurrence_matrix_rust": {"trajectory": _SIX, "t": 3, "d": 2, "epsilon": 0.5},
    "cross_recurrence_matrix_rust": {
        "traj_a": _SIX,
        "traj_b": _SIX,
        "t": 3,
        "d": 2,
        "epsilon": 0.5,
    },
    "market_order_parameter_rust": _SERIES,
    "market_plv_rust": {**_SERIES, "window": 2},
    "phase_poincare_rust": {**_SERIES, "oscillator_idx": 1, "section_phase": 0.5},
    "compute_itpc_rust": _TRIALS,
    "itpc_persistence_rust": {**_TRIALS, "pause_indices": np.array([1])},
    "frequency_specificity_rust": {
        "phases": _SIX,
        "n_trials": 2,
        "n_timepoints": 3,
        "target_freq": 1.0,
        "control_freq": 2.0,
    },
    "carrier_decode_rust": {"z": _THREE, "a": np.linspace(0.1, 1.2, 12), "n": 2},
    "identify_frequencies_rust": {
        "data": np.sin(np.arange(32.0)),
        "n_ch": 2,
        "n_samples": 16,
        "fs": 8.0,
    },
    "estimate_coupling_rust": {
        "phases": np.linspace(0.0, 1.1, 12),
        "omegas": np.array([0.5, 1.0]),
        "n": 2,
        "t": 6,
        "dt": 0.1,
    },
    "inertial_step_rust": _SWING,
    "inertial_run_rust": {**_SWING, "n_steps": 2},
    "splitting_run_rust": _NETWORK,
    "torus_run_rust": _NETWORK,
    "swarmalator_run_rust": {
        "pos_init": _SIX,
        "phases_init": _THREE,
        "omegas": _THREE,
        "n": 3,
        "dim": 2,
        "dt": 0.01,
        "a": 1.0,
        "b": 1.0,
        "j": 0.1,
        "k": 0.1,
        "n_steps": 2,
    },
}
# The latent vector of the carrier has no count beside it: its own length is one.
ARRAYS = [
    (function, name)
    for function, arguments in FITTING.items()
    for name, value in arguments.items()
    if isinstance(value, np.ndarray)
    and value.dtype == np.float64
    and (function, name) != ("carrier_decode_rust", "z")
]


def _call(function: str, arguments: Arguments) -> object:
    """Call the function of the installed kernel by keyword."""
    return cast("Callable[..., object]", getattr(spo_kernel, function))(**arguments)


@pytest.mark.parametrize("function", FITTING)
def test_a_call_that_fits_is_answered(function: str) -> None:
    """Counts that fit the arrays give a result."""
    assert _call(function, FITTING[function]) is not None


@pytest.mark.parametrize("change", [-1, 1])
@pytest.mark.parametrize(("function", "name"), ARRAYS)
def test_an_array_of_another_length_is_refused(
    function: str, name: str, change: int
) -> None:
    """One element too few or too many is named with its length."""
    arguments = dict(FITTING[function])
    values = cast("np.ndarray", arguments[name])
    arguments[name] = np.resize(values, values.size + change)

    with pytest.raises(ValueError, match=rf"^{name} length {values.size + change} "):
        _call(function, arguments)


@pytest.mark.parametrize("latent", [2, 4])
def test_the_length_of_the_latent_vector_is_a_count(latent: int) -> None:
    """The tensor of the carrier has one matrix for each latent value."""
    arguments = {**FITTING["carrier_decode_rust"], "z": np.ones(latent)}

    with pytest.raises(
        ValueError, match=rf"^a length 12 does not match n\*n\*len\(z\)={4 * latent}$"
    ):
        _call("carrier_decode_rust", arguments)


def test_a_product_beyond_the_address_range_is_refused() -> None:
    """Counts whose product overflows do not wrap around."""
    with pytest.raises(ValueError, match=r"^t\*n of phases_flat is too large$"):
        _call("market_order_parameter_rust", {**_SERIES, "t": 2**63, "n": 2})


@pytest.mark.parametrize("group", ["group_a", "group_b"])
@pytest.mark.parametrize("index", [-1, 2])
def test_an_index_of_no_oscillator_is_refused(group: str, index: int) -> None:
    """A group names existing oscillators only."""
    arguments = dict(FITTING["pid_decomposition_rust"])
    arguments[group] = np.array([0, index])

    with pytest.raises(ValueError, match=rf"^{group} index {index} names none of n=2$"):
        _call("pid_decomposition_rust", arguments)


def test_a_flat_history_with_a_remainder_is_refused() -> None:
    """A history holds whole rows of oscillators."""
    assert spo_kernel.winding_numbers(_SIX, 2).shape == (2,)
    with pytest.raises(ValueError, match="^phases_history length 6 does not match"):
        spo_kernel.winding_numbers(_SIX, 4)


# Every result here is larger than the address space of a process on 64-bit systems,
# so no amount of installed memory changes the answer.
_NONE = np.zeros(0)
_MANY = np.zeros(2**23)
TOO_LARGE: dict[str, Arguments] = {
    "recurrence_matrix_rust": {
        "trajectory": _NONE,
        "t": 2**25,
        "d": 0,
        "epsilon": 0.5,
    },
    "cross_recurrence_matrix_rust": {
        "traj_a": _NONE,
        "traj_b": _NONE,
        "t": 2**25,
        "d": 0,
        "epsilon": 0.5,
    },
    "transfer_entropy_matrix_rust": {
        "phase_series": _NONE,
        "n_osc": 2**24,
        "n_time": 0,
        "n_bins": 4,
    },
    "market_plv_rust": {"phases_flat": _MANY, "t": 1, "n": _MANY.size, "window": 1},
    "phase_distance_matrix": {"phases": _MANY},
    "compute_npe": {"phases": _MANY},
    "pid_decomposition_rust": {**FITTING["pid_decomposition_rust"], "n_bins": 2**16},
    "phase_transfer_entropy_rust": {"source": _SIX, "target": _SIX, "n_bins": 2**16},
    "entropy_from_phases_rust": {"phases": _SIX, "n_bins": 2**48},
    "carrier_decode_rust": {"z": _NONE, "a": _NONE, "n": 2**24},
    "inertial_run_rust": {**_SWING, "n_steps": 2**48},
    "PyActiveInferenceAgent": {"n_hidden": 2**50},
    "PyHypergraphStepper": {"n": 2**50},
    "PyImprintModel": {"n": 2**50, "decay_rate": 0.1, "saturation": 1.0},
    "PyInertialStepper": {"n": 2**50},
    "PyLIFEnsemble": {"n_layers": 2**25, "neurons_per_layer": 2**25},
    "PySimplicialStepper": {"n": 2**50},
    "PySparseUPDEStepper": {"n": 2**50},
    "PySplittingStepper": {"n": 2**50},
    "PyStuartLandauStepper": {"n": 2**50},
    "PySwarmalatorStepper": {"n": 2**50, "dim": 2},
    "PyUPDEStepper": {"n": 2**50},
}


@pytest.mark.parametrize("function", TOO_LARGE)
def test_a_result_beyond_the_memory_is_refused(function: str) -> None:
    """What cannot be allocated raises instead of ending the process."""
    with pytest.raises(MemoryError, match="^no memory for "):
        _call(function, TOO_LARGE[function])


def test_a_coupling_matrix_beyond_the_memory_is_refused() -> None:
    """The matrix fits the count of elements and not the address space."""
    with pytest.raises(MemoryError, match="^no memory for the coupling "):
        spo_kernel.PyCouplingBuilder().build(2**24, 0.5, 0.2)


@pytest.mark.parametrize(
    ("function", "arguments"),
    [
        (
            "recurrence_matrix_rust",
            {"trajectory": _NONE, "t": 0, "d": 2, "epsilon": 0.5},
        ),
        (
            "cross_recurrence_matrix_rust",
            {"traj_a": _NONE, "traj_b": _NONE, "t": 0, "d": 2, "epsilon": 0.5},
        ),
        (
            "transfer_entropy_matrix_rust",
            {"phase_series": _NONE, "n_osc": 0, "n_time": 3, "n_bins": 4},
        ),
    ],
)
def test_nothing_to_compare_gives_an_empty_matrix(
    function: str, arguments: Arguments
) -> None:
    """No samples and no oscillators give no matrix elements."""
    assert np.size(cast("np.ndarray", _call(function, arguments))) == 0


@pytest.mark.parametrize("turns", [1, -3, 1000])
def test_whole_turns_between_samples_do_not_change_the_coupling(turns: int) -> None:
    """The estimate depends on the phase and not on counted turns."""
    arguments = dict(FITTING["estimate_coupling_rust"])
    phases = np.sin(np.arange(12.0))
    expected = _call("estimate_coupling_rust", {**arguments, "phases": phases})
    moved = phases.copy()
    moved[3:6] += turns * 2.0 * np.pi

    coupling = _call("estimate_coupling_rust", {**arguments, "phases": moved})

    np.testing.assert_allclose(
        cast("np.ndarray", coupling), cast("np.ndarray", expected), rtol=0.0, atol=1e-7
    )


@pytest.mark.parametrize("size", [1e9, 1e17, 1e300])
def test_the_estimate_ends_for_a_very_long_step(size: float) -> None:
    """The step is reduced without counting single turns."""
    arguments = dict(FITTING["estimate_coupling_rust"])
    phases = np.zeros(12)
    phases[3] = size

    coupling = _call("estimate_coupling_rust", {**arguments, "phases": phases})

    assert np.all(np.isfinite(cast("np.ndarray", coupling)))
