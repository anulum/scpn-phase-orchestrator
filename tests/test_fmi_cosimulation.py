# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — FMI 3.0 co-simulation export tests

"""Tests for the FMI 3.0 co-simulation export of the Koopman MPC.

The slave is driven the way an FMI master would (set → step → get), its control
is checked against the controller it wraps, the generated ``modelDescription.xml``
is parsed and checked for FMI 3.0 conformance, the ``.fmu`` archive is unpacked,
and the input-validation surface is exercised in full.
"""

from __future__ import annotations

import json
import re
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias, TypeVar
from xml.etree import ElementTree

import numpy as np
import pytest
from defusedxml.ElementTree import fromstring
from numpy.typing import NDArray

from scpn_phase_orchestrator.actuation.koopman_mpc import (
    KoopmanMPCConfig,
    KoopmanMPCController,
)
from scpn_phase_orchestrator.adapters.fmi_cosimulation import (
    CoSimulationSlave,
    FMIVariable,
    _instantiation_token,
    cosimulate,
    generate_model_description,
    write_fmu,
)
from scpn_phase_orchestrator.monitor.koopman_edmd import (
    KoopmanDictionary,
    KoopmanPredictor,
    fit_koopman_predictor,
)
from scpn_phase_orchestrator.runtime.dvoc_oscillation_damping import (
    underdamped_oscillator,
)

_R = TypeVar("_R")
FloatArray: TypeAlias = NDArray[np.float64]


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic values."""
    return fn(*args, **kwargs)


def _controller(move_limit: float | None = None) -> KoopmanMPCController:
    state_matrix, input_matrix = underdamped_oscillator(
        frequency_hz=0.5, damping_ratio=0.02, dt=0.02
    )
    rng = np.random.default_rng(0)
    states = rng.normal(0.0, 1.0, size=(400, 2))
    inputs = rng.normal(0.0, 1.0, size=(400, 1))
    next_states = states @ state_matrix.T + inputs @ input_matrix.T
    predictor = fit_koopman_predictor(
        states,
        next_states,
        inputs,
        dictionary=KoopmanDictionary(kind="identity", state_dim=2),
    )
    config = KoopmanMPCConfig(
        horizon=15, input_lower=-50.0, input_upper=50.0, move_limit=move_limit
    )
    return KoopmanMPCController(predictor, config)


def _slave() -> CoSimulationSlave:
    return CoSimulationSlave(_controller(), model_name="scpn_koopman_mpc")


# --------------------------------------------------------------------------- #
# Variable layout                                                             #
# --------------------------------------------------------------------------- #
def test_slave_exposes_state_reference_and_control_variables() -> None:
    slave = _slave()
    assert slave.state_dim == 2
    assert slave.input_dim == 1
    causalities = [var.causality for var in slave.variables]
    assert causalities == ["independent", *["input"] * 4, "output"]
    assert isinstance(slave.variables[0], FMIVariable)
    assert slave.variables[-1].value_reference == 1000


# --------------------------------------------------------------------------- #
# Co-simulation lifecycle reproduces the controller                           #
# --------------------------------------------------------------------------- #
def test_slave_step_matches_the_wrapped_controller() -> None:
    slave = _slave()
    slave.enter_initialization_mode()
    slave.set_float64([0, 1], [1.0, 0.0])
    slave.exit_initialization_mode()
    slave.do_step(0.0, 0.02)
    control = slave.get_float64([1000])

    direct = _controller().solve(
        np.array([1.0, 0.0]), reference=np.zeros(2), previous_input=np.zeros(1)
    )
    assert control == pytest.approx(list(direct.proposed_input), abs=1.0e-9)
    slave.terminate()


def test_get_returns_inputs_and_reference() -> None:
    slave = _slave()
    slave.set_float64([0, 1, 2, 3], [0.7, -0.3, 0.1, 0.2])
    assert slave.get_float64([0, 1]) == [0.7, -0.3]
    assert slave.get_float64([2, 3]) == [0.1, 0.2]


def test_enter_initialization_resets_state() -> None:
    slave = _slave()
    slave.set_float64([0], [9.0])
    slave.enter_initialization_mode()
    assert slave.get_float64([0]) == [0.0]


# --------------------------------------------------------------------------- #
# Validation                                                                  #
# --------------------------------------------------------------------------- #
def test_set_rejects_a_length_mismatch() -> None:
    slave = _slave()
    with pytest.raises(ValueError, match="equal length"):
        slave.set_float64([0, 1], [1.0])


def test_set_rejects_an_output_reference() -> None:
    slave = _slave()
    with pytest.raises(ValueError, match="not an input"):
        slave.set_float64([1000], [1.0])


def test_set_rejects_an_unknown_reference() -> None:
    slave = _slave()
    with pytest.raises(ValueError, match="unknown value reference"):
        slave.set_float64([500], [1.0])


@pytest.mark.parametrize("step", [-0.01, 0.0, -0.0])
def test_do_step_refuses_a_step_that_is_not_positive(step: float) -> None:
    slave = _slave()
    with pytest.raises(ValueError, match="communication_step_size must be positive"):
        slave.do_step(0.0, step)
    assert slave.last_successful_time is None


@pytest.mark.parametrize(
    ("point", "step"),
    [(np.nan, 0.02), (np.inf, 0.02), (0.0, np.nan), (0.0, np.inf)],
)
def test_do_step_refuses_a_point_or_step_that_is_not_finite(
    point: float, step: float
) -> None:
    slave = _slave()
    with pytest.raises(ValueError, match="must be finite"):
        slave.do_step(point, step)
    assert slave.last_successful_time is None


def _slew_limited_slave() -> CoSimulationSlave:
    """Return an initialised slave whose proposal may move 0.1 per step."""
    slave = CoSimulationSlave(_controller(move_limit=0.1))
    slave.enter_initialization_mode()
    slave.set_float64([0, 1], [1.0, 0.0])
    slave.exit_initialization_mode()
    return slave


def test_a_refused_step_does_not_advance_the_move_limited_proposal() -> None:
    slave = _slew_limited_slave()
    slave.do_step(0.0, 0.02)
    first = slave.get_float64([1000])
    assert abs(first[0]) == pytest.approx(0.1, abs=1.0e-6)
    assert slave.last_successful_time == pytest.approx(0.02)

    with pytest.raises(ValueError, match="must be positive"):
        slave.do_step(0.02, 0.0)
    with pytest.raises(ValueError, match="precedes the last successful time"):
        slave.do_step(0.0, 0.02)
    assert slave.get_float64([1000]) == first
    assert slave.last_successful_time == pytest.approx(0.02)

    slave.do_step(0.02, 0.02)
    second = slave.get_float64([1000])
    assert abs(second[0]) == pytest.approx(0.2, abs=1.0e-6)
    assert slave.last_successful_time == pytest.approx(0.04)


def test_initialisation_clears_the_last_successful_time() -> None:
    slave = _slew_limited_slave()
    slave.do_step(5.0, 0.02)
    assert slave.last_successful_time == pytest.approx(5.02)
    slave.enter_initialization_mode()
    assert slave.last_successful_time is None
    slave.set_float64([0, 1], [1.0, 0.0])
    slave.exit_initialization_mode()
    slave.do_step(0.0, 0.02)
    assert abs(slave.get_float64([1000])[0]) == pytest.approx(0.1, abs=1.0e-6)


# --------------------------------------------------------------------------- #
# modelDescription.xml FMI 3.0 conformance                                    #
# --------------------------------------------------------------------------- #
def _wide_slave(
    config: KoopmanMPCConfig, model_name: str = "wide"
) -> CoSimulationSlave:
    """Return a slave with two inputs whose state is lifted by a radial basis."""
    rng = np.random.default_rng(1)
    states, inputs = rng.normal(size=(400, 2)), rng.normal(size=(400, 2))
    dictionary = KoopmanDictionary(
        kind="rbf", state_dim=2, centres=rng.normal(size=(3, 2)), width=1.5
    )
    following = 0.9 * np.sin(states) + 0.1 * inputs
    predictor = fit_koopman_predictor(states, following, inputs, dictionary=dictionary)
    return CoSimulationSlave(
        KoopmanMPCController(predictor, config), model_name=model_name
    )


def test_model_description_follows_the_order_of_the_fmi3_schema() -> None:
    """The schema wants every output before the first initial unknown."""
    slave = _wide_slave(KoopmanMPCConfig(horizon=3))
    structure = fromstring(generate_model_description(slave)).find("ModelStructure")
    assert structure is not None
    assert [(child.tag, child.get("valueReference")) for child in structure] == [
        ("Output", "1000"),
        ("Output", "1001"),
        ("InitialUnknown", "1000"),
        ("InitialUnknown", "1001"),
    ]


def test_model_description_has_one_independent_variable_without_start() -> None:
    """FMI 3.0 asks for exactly one; its value is the time of the slave."""
    slave = _slave()
    variables = fromstring(generate_model_description(slave)).find("ModelVariables")
    assert variables is not None
    (time,) = (v for v in variables if v.get("causality") == "independent")
    assert time.get("name") == "time"
    assert time.get("start") is None
    reference = int(time.get("valueReference", ""))
    assert slave.get_float64([reference]) == [0.0]
    slave.do_step(1.0, 0.25)
    assert slave.get_float64([reference]) == [1.25]
    with pytest.raises(ValueError, match="is not an input"):
        slave.set_float64([reference], [2.0])


@pytest.mark.parametrize(
    "model_name, identifier",
    [("My model-2", "My_model_2"), ("2nd", "_2nd"), ("jadro č. 1", "jadro____1")],
)
def test_the_model_identifier_is_a_c_name(model_name: str, identifier: str) -> None:
    """A tool looks for the binaries and their functions under this name."""
    slave = CoSimulationSlave(_controller(), model_name=model_name)
    root = fromstring(generate_model_description(slave))
    interface = root.find("CoSimulation")
    assert interface is not None
    assert interface.get("modelIdentifier") == identifier
    assert root.get("modelName") == model_name


def test_value_references_of_a_large_state_do_not_collide() -> None:
    """The set points of 501 states reach the first reference of the outputs."""
    size = 501
    predictor = KoopmanPredictor(
        state_matrix=np.eye(size),
        input_matrix=np.zeros((size, 1)),
        output_matrix=np.eye(size),
        dictionary=KoopmanDictionary(
            kind="identity", state_dim=size, include_constant=False
        ),
        fit_residual=0.0,
    )
    slave = CoSimulationSlave(
        KoopmanMPCController(predictor, KoopmanMPCConfig(horizon=1))
    )
    references = [variable.value_reference for variable in slave.variables]
    assert len(set(references)) == len(references) == 2 * size + 2
    slave.set_float64([2 * size - 1], [4.0])
    assert slave.get_float64([2 * size - 1, 2 * size]) == [4.0, 0.0]


def test_model_description_names_the_interface() -> None:
    slave = _slave()
    document = generate_model_description(slave)
    assert document.startswith('<?xml version="1.0" encoding="UTF-8"?>')
    root = fromstring(document)
    assert root.tag == "fmiModelDescription"
    assert root.get("fmiVersion") == "3.0"
    assert root.get("modelName") == "scpn_koopman_mpc"
    assert root.get("instantiationToken", "").startswith("{")
    cosim = root.find("CoSimulation")
    assert cosim is not None
    assert cosim.get("modelIdentifier") == "scpn_koopman_mpc"
    variables = root.find("ModelVariables")
    assert variables is not None
    assert all(child.tag == "Float64" for child in variables)
    assert len(variables) == 6
    structure = root.find("ModelStructure")
    assert structure is not None
    outputs = structure.findall("Output")
    assert len(outputs) == 1
    assert outputs[0].get("valueReference") == "1000"


def test_model_description_token_is_deterministic() -> None:
    first = generate_model_description(_slave())
    second = generate_model_description(_slave())
    assert first == second


def _elementtree_model_description(slave: CoSimulationSlave) -> str:
    """Render the model description with ElementTree, as the adapter once did."""
    root = ElementTree.Element(
        "fmiModelDescription",
        {
            "fmiVersion": "3.0",
            "modelName": slave.model_name,
            "instantiationToken": _instantiation_token(
                slave.model_name, slave.variables
            ),
            "description": "SCPN Koopman MPC controller (review-only proposal)",
            "generationTool": "SCPN Phase Orchestrator",
        },
    )
    ElementTree.SubElement(
        root,
        "CoSimulation",
        {
            "modelIdentifier": re.sub("[^A-Za-z0-9_]", "_", slave.model_name),
            "canHandleVariableCommunicationStepSize": "true",
        },
    )
    model_variables = ElementTree.SubElement(root, "ModelVariables")
    for variable in slave.variables:
        attributes = {
            "name": variable.name,
            "valueReference": str(variable.value_reference),
            "causality": variable.causality,
            "variability": "continuous",
        }
        if variable.start is not None:
            attributes["start"] = repr(variable.start)
        ElementTree.SubElement(model_variables, "Float64", attributes)
    model_structure = ElementTree.SubElement(root, "ModelStructure")
    for tag in ("Output", "InitialUnknown"):
        for variable in slave.variables:
            if variable.causality == "output":
                reference = {"valueReference": str(variable.value_reference)}
                ElementTree.SubElement(model_structure, tag, reference)
    ElementTree.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ElementTree.tostring(
        root, encoding="unicode"
    )


def _described_slave(
    model_name: str, variables: tuple[FMIVariable, ...]
) -> CoSimulationSlave:
    """Return a real slave whose model name and variables are replaced."""
    slave = _slave()
    slave.model_name = model_name
    slave.variables = variables
    return slave


@pytest.mark.parametrize(
    "slave",
    [
        _slave(),
        _described_slave(
            'm&o<d>e"l\nname\tx\ry',
            (
                FMIVariable('in&<"put>', 0, "input", 0.25),
                FMIVariable("out\nput", 1, "output"),
                FMIVariable("second_input", 2, "input", -1e-300),
            ),
        ),
        _described_slave("inputs_only", (FMIVariable("u", 0, "input", 1.0),)),
        _described_slave("empty", ()),
    ],
    ids=["shipped", "escaped", "no-outputs", "no-variables"],
)
def test_model_description_bytes_equal_elementtree(slave: CoSimulationSlave) -> None:
    """The direct writer matches ElementTree byte for byte, escapes included."""
    document = generate_model_description(slave)
    assert document == _elementtree_model_description(slave)
    root = fromstring(document)
    assert root.attrib["modelName"] == slave.model_name
    variables = root.find("ModelVariables")
    assert variables is not None
    names = [element.attrib["name"] for element in variables]
    assert names == [variable.name for variable in slave.variables]


# --------------------------------------------------------------------------- #
# .fmu packaging                                                              #
# --------------------------------------------------------------------------- #
def test_write_fmu_packages_the_model(tmp_path: Path) -> None:
    slave = _slave()
    destination = write_fmu(slave, tmp_path / "controller.fmu")
    assert destination.exists()
    with zipfile.ZipFile(destination) as archive:
        names = set(archive.namelist())
        assert "modelDescription.xml" in names
        assert "resources/model.json" in names
        resources = json.loads(archive.read("resources/model.json"))
    assert resources["model_name"] == "scpn_koopman_mpc"
    assert resources["state_dim"] == 2
    assert resources["input_dim"] == 1
    # The serialised Koopman matrices reconstruct the predictor: A is the square
    # lifted transition, C maps the lift back to the two-dimensional state.
    lift_dim = len(resources["state_matrix"])
    assert all(len(row) == lift_dim for row in resources["state_matrix"])
    assert len(resources["output_matrix"]) == 2


@pytest.mark.parametrize(
    "config",
    [
        KoopmanMPCConfig(horizon=4),
        KoopmanMPCConfig(
            horizon=6,
            output_weight=np.array([3.0, 0.5]),
            input_weight=0.2,
            terminal_weight=5.0,
            input_lower=np.array([-0.3, -np.inf]),
            input_upper=0.4,
            move_limit=0.25,
        ),
    ],
    ids=["defaults", "every-setting"],
)
def test_the_archive_holds_the_whole_controller(
    tmp_path: Path, config: KoopmanMPCConfig
) -> None:
    """A controller made from the archive alone proposes the same input."""
    slave = _wide_slave(config)
    path = write_fmu(slave, tmp_path / "wide.fmu")
    with zipfile.ZipFile(path) as archive:
        stored = json.loads(archive.read("resources/model.json"))

    def bound(value: object, missing: float) -> FloatArray:
        """Return a stored bound, in which null stands for a missing one."""
        numbers = np.array(value, dtype=np.float64)
        return np.where(np.isnan(numbers), missing, numbers)

    dictionary = stored["dictionary"]
    dictionary["centres"] = np.array(dictionary["centres"])
    rebuilt = KoopmanMPCController(
        KoopmanPredictor(
            state_matrix=np.array(stored["state_matrix"]),
            input_matrix=np.array(stored["input_matrix"]),
            output_matrix=np.array(stored["output_matrix"]),
            dictionary=KoopmanDictionary(**dictionary),
            fit_residual=stored["fit_residual"],
        ),
        KoopmanMPCConfig(
            horizon=stored["horizon"],
            output_weight=np.broadcast_to(stored["output_weight"], 2),
            input_weight=np.broadcast_to(stored["input_weight"], 2),
            terminal_weight=stored["terminal_weight"],
            input_lower=np.broadcast_to(bound(stored["input_lower"], -np.inf), 2),
            input_upper=np.broadcast_to(bound(stored["input_upper"], np.inf), 2),
            move_limit=stored["move_limit"],
        ),
    )
    state, target, zero = np.array([1.5, -2.0]), np.array([0.2, 0.1]), np.zeros(2)
    slave.enter_initialization_mode()
    slave.set_float64([0, 1, 2, 3], [*state, *target])
    slave.exit_initialization_mode()
    again = rebuilt.solve(state, reference=target, previous_input=zero)
    np.testing.assert_array_equal(slave.get_float64([1000, 1001]), again.proposed_input)


class _Squares:
    """Observables of a caller, which the archive has no form for."""

    state_dim = 2

    def lift(self, states: FloatArray) -> FloatArray:
        """Return the states and their squares."""
        return np.hstack([states, states**2])


def test_an_archive_without_the_dictionary_is_not_written(tmp_path: Path) -> None:
    """The matrices alone do not say how a state is lifted."""
    rng = np.random.default_rng(2)
    states, inputs = rng.normal(size=(200, 2)), rng.normal(size=(200, 1))
    following = 0.5 * states + 0.1 * inputs
    predictor = fit_koopman_predictor(states, following, inputs, dictionary=_Squares())
    slave = CoSimulationSlave(
        KoopmanMPCController(predictor, KoopmanMPCConfig(horizon=2))
    )
    with pytest.raises(TypeError, match="only a KoopmanDictionary"):
        write_fmu(slave, tmp_path / "squares.fmu")
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# Co-simulation master (import direction)                                     #
# --------------------------------------------------------------------------- #
def test_cosimulate_damps_the_plant_in_closed_loop() -> None:
    state_matrix, input_matrix = underdamped_oscillator(
        frequency_hz=0.5, damping_ratio=0.02, dt=0.02
    )
    config = KoopmanMPCConfig(
        horizon=15, input_lower=-50.0, input_upper=50.0, terminal_weight=10.0
    )
    rng = np.random.default_rng(0)
    states = rng.normal(0.0, 1.0, size=(400, 2))
    inputs = rng.normal(0.0, 1.0, size=(400, 1))
    next_states = states @ state_matrix.T + inputs @ input_matrix.T
    predictor = fit_koopman_predictor(
        states,
        next_states,
        inputs,
        dictionary=KoopmanDictionary(kind="identity", state_dim=2),
    )
    slave = CoSimulationSlave(KoopmanMPCController(predictor, config))

    def plant(state: np.ndarray, control: np.ndarray, _dt: float) -> np.ndarray:
        next_state: np.ndarray = state_matrix @ state + input_matrix @ control
        return next_state

    closed = cosimulate(
        slave,
        plant,
        initial_state=np.array([1.0, 0.0]),
        steps=200,
        dt=0.02,
    )
    assert closed.shape == (201, 2)

    open_loop = np.array([1.0, 0.0])
    for _ in range(200):
        open_loop = state_matrix @ open_loop
    assert np.linalg.norm(closed[-1]) < np.linalg.norm(open_loop)


def test_cosimulate_rejects_a_mismatched_initial_state() -> None:
    slave = _slave()
    with pytest.raises(ValueError, match="initial_state length"):
        cosimulate(
            slave,
            lambda x, _u, _dt: x,
            initial_state=np.zeros(3),
            steps=5,
            dt=0.02,
        )


def test_cosimulate_rejects_a_nonpositive_step_count() -> None:
    slave = _slave()
    with pytest.raises(ValueError, match="steps must be at least 1"):
        cosimulate(
            slave, lambda x, _u, _dt: x, initial_state=np.zeros(2), steps=0, dt=0.02
        )


@pytest.mark.parametrize("dt", [-0.1, 0.0, np.nan, np.inf])
def test_cosimulate_refuses_a_dt_that_is_not_finite_and_positive(dt: float) -> None:
    slave = _slave()
    with pytest.raises(ValueError, match="dt must be finite and positive"):
        cosimulate(
            slave, lambda x, _u, _dt: x, initial_state=np.zeros(2), steps=5, dt=dt
        )


# --------------------------------------------------------------------------- #
# Time discipline against binary64 rounding                                   #
# --------------------------------------------------------------------------- #
class _CountingSlave(CoSimulationSlave):
    """A slave whose solve is replaced by a counter, to test time checks alone."""

    def __init__(self) -> None:
        super().__init__(_controller())
        self.solves = 0

    def _solve(self) -> None:
        self.solves += 1


@pytest.mark.parametrize("dt", [0.02, 0.01, 0.005, 0.001, 0.05, 0.1, 1.0e-6, 3600.0])
@pytest.mark.parametrize("start", [0.0, -3.7, 1.0e6, -1.0e6])
def test_a_fixed_grid_master_is_accepted_at_every_step(dt: float, start: float) -> None:
    slave = _CountingSlave()
    previous = None
    for k in range(2000):
        slave.do_step(start + k * dt, dt)
        last = slave.last_successful_time
        assert last is not None
        assert previous is None or last > previous
        previous = last
    assert slave.solves == 2000


def test_a_linspace_master_and_a_cumulative_master_are_accepted() -> None:
    grid = np.linspace(0.0, 20.0, 1001)
    slave = _CountingSlave()
    for point in grid[:-1]:
        slave.do_step(float(point), float(grid[1] - grid[0]))
    cumulative = _CountingSlave()
    time = 0.0
    for _ in range(1000):
        cumulative.do_step(time, 0.02)
        time += 0.02
    assert slave.solves == cumulative.solves == 1000


def test_a_forward_skip_is_accepted() -> None:
    slave = _CountingSlave()
    slave.do_step(0.0, 0.02)
    slave.do_step(5.0, 0.02)
    assert slave.last_successful_time == pytest.approx(5.02)


def test_a_step_below_binary64_resolution_cannot_move_the_proposal_twice() -> None:
    slave = _slew_limited_slave()
    with pytest.raises(ValueError, match="must advance current_communication_point"):
        slave.do_step(1.0, 1.0e-17)
    assert slave.last_successful_time is None

    slave.do_step(1.0, 0.02)
    first = slave.get_float64([1000])
    with pytest.raises(ValueError, match="does not advance past the last successful"):
        slave.do_step(1.02 - 2.0e-16, 2.0e-16)
    assert slave.get_float64([1000]) == first
    assert slave.last_successful_time == pytest.approx(1.02)


def test_a_step_whose_end_overflows_is_refused_and_leaves_the_slave_usable() -> None:
    slave = _slew_limited_slave()
    with pytest.raises(ValueError, match="to a finite time"):
        slave.do_step(1.0e308, 1.0e308)
    assert slave.last_successful_time is None
    slave.do_step(0.0, 0.02)
    assert slave.last_successful_time == pytest.approx(0.02)


@pytest.mark.parametrize(("point", "step"), [(True, 0.02), (0.0, True), ("0", 0.02)])
def test_do_step_refuses_an_argument_that_is_not_a_real_number(
    point: object, step: object
) -> None:
    slave = _CountingSlave()
    with pytest.raises(TypeError, match="must be a real number"):
        _call(slave.do_step, point, step)
    assert slave.solves == 0


@pytest.mark.parametrize("reference", [True, 1.0, "1", [1], None])
def test_a_reference_that_is_no_integer_is_unknown(reference: object) -> None:
    """``True`` set every state at once, and ``1.0`` failed after the first one."""
    slave = _slave()
    slave.set_float64([0, 1], [1.5, -2.5])
    with pytest.raises(ValueError, match="unknown value reference"):
        _call(slave.set_float64, [0, reference], [9.5, 7.0])
    with pytest.raises(ValueError, match="unknown value reference"):
        _call(slave.get_float64, [reference])
    assert slave.get_float64([0, 1]) == [1.5, -2.5]


def test_a_numpy_integer_is_a_reference() -> None:
    slave = _slave()
    references = np.array([0, 1])
    _call(slave.set_float64, references, [1.5, -2.5])
    assert _call(slave.get_float64, references) == [1.5, -2.5]


def test_a_refused_set_changes_no_variable() -> None:
    slave = _slave()
    slave.set_float64([0, 1], [1.5, -2.5])
    with pytest.raises(ValueError, match="is not an input"):
        slave.set_float64([0, 1000], [9.5, 1.0])
    with pytest.raises(ValueError, match="unknown value reference"):
        slave.set_float64([1, 500], [9.5, 1.0])
    assert slave.get_float64([0, 1]) == [1.5, -2.5]


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"reference": np.zeros(3)}, ValueError, "reference length"),
        (
            {"reference": np.array([np.nan, 0.0])},
            ValueError,
            "reference must be finite",
        ),
        (
            {"initial_state": np.array([np.nan, 0.0])},
            ValueError,
            "initial_state must be",
        ),
        (
            {"initial_state": np.array([np.inf, 0.0])},
            ValueError,
            "initial_state must be",
        ),
        ({"steps": True}, TypeError, "steps must be an integer"),
        ({"steps": 2.0}, TypeError, "steps must be an integer"),
        ({"dt": True}, TypeError, "dt must be a real number"),
    ],
)
def test_a_refused_cosimulation_leaves_the_controller_as_it_was(
    overrides: dict[str, object], error: type[Exception], message: str
) -> None:
    slave = _slew_limited_slave()
    slave.do_step(5.0, 0.02)
    proposal = slave.get_float64([1000])
    inputs = slave.get_float64([0, 1, 2, 3])
    arguments: dict[str, object] = {
        "initial_state": np.zeros(2),
        "steps": 5,
        "dt": 0.02,
    }
    arguments.update(overrides)

    with pytest.raises(error, match=message):
        _call(cosimulate, slave, lambda x, _u, _dt: x, **arguments)

    assert slave.last_successful_time == pytest.approx(5.02)
    assert slave.get_float64([1000]) == proposal
    assert slave.get_float64([0, 1, 2, 3]) == inputs
