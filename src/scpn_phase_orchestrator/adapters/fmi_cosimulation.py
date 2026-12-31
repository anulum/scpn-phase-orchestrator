# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — FMI 3.0 co-simulation export of the Koopman MPC

"""Export the Koopman MPC controller as an FMI 3.0 co-simulation slave.

The Functional Mock-up Interface (FMI 3.0, modelica.org) is the industrial
standard for coupling simulation tools. This adapter wraps the condensed Koopman
MPC (``actuation.koopman_mpc``) as an FMI co-simulation slave so a co-simulation
master — a power-systems or control bench such as Dymola, OpenModelica or FMPy —
can drive the SPO controller as a block: it sets the measured state and the set
point, calls ``do_step``, and reads back the proposed control.

The slave, the ``modelDescription.xml`` generator and the ``.fmu`` packager are
pure NumPy and fully exercised in-process by driving the slave the way a master
would. The model description follows the FMI 3.0 schema. A C-ABI binary shim is
not shipped, so loading the package inside a third-party FMI tool needs a
Python-backed FMI runtime that rebuilds the controller from
``resources/model.json``.

The reverse, import direction is :func:`cosimulate`: a co-simulation master that
drives the controller slave against a plant supplied as a step callable, closing
the loop. An external plant FMU plugs in by wrapping its FMI runtime (for example
``fmpy``) as that callable, so no FMI runtime dependency is imposed here either.

References
----------
* Modelica Association 2024, *Functional Mock-up Interface Specification 3.0*.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.actuation.koopman_mpc import KoopmanMPCController
from scpn_phase_orchestrator.monitor.koopman_edmd import KoopmanDictionary

FloatArray: TypeAlias = NDArray[np.float64]
PlantStep: TypeAlias = Callable[[FloatArray, FloatArray, float], FloatArray]

__all__ = [
    "CoSimulationSlave",
    "FMIVariable",
    "cosimulate",
    "generate_model_description",
    "write_fmu",
]

# Value-reference layout: state inputs occupy [0, n), reference inputs [n, 2n),
# control outputs start at this offset, or at 2n where that is larger, so the
# blocks never collide. The independent variable follows the outputs.
_OUTPUT_VREF_BASE = 1000


@dataclass(frozen=True)
class FMIVariable:
    """A scalar FMI 3.0 ``Float64`` model variable.

    Parameters
    ----------
    name : str
        The variable name, a valid FMI identifier.
    value_reference : int
        The handle a co-simulation master uses to get or set the variable.
    causality : str
        ``"independent"``, ``"input"`` or ``"output"``.
    start : float | None
        The required start value for inputs; ``None`` for the others.
    """

    name: str
    value_reference: int
    causality: str
    start: float | None = None


#: Rounding slack, in units in the last place of the largest time seen, by
#: which a communication point may fall short of the accumulated end of the
#: previous step. A fixed-grid master ``t0 + k * h`` and this slave's
#: ``start + step`` differ by at most two such units.
_GRID_SLACK_ULPS = 4.0


def _real(value: object, *, name: str) -> float:
    """Return ``value`` as a float, refusing a boolean or a non-real value."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    return float(value)


def _first_output(state_dim: int) -> int:
    """Return the value reference of the first control output."""
    return max(_OUTPUT_VREF_BASE, 2 * state_dim)


def _model_variables(state_dim: int, input_dim: int) -> tuple[FMIVariable, ...]:
    """Return the FMI model-variable definitions for the controller."""
    first_output = _first_output(state_dim)
    variables = [FMIVariable("time", first_output + input_dim, "independent")]
    for index in range(state_dim):
        variables.append(FMIVariable(f"x_{index}", index, "input", 0.0))
    for index in range(state_dim):
        variables.append(FMIVariable(f"r_{index}", state_dim + index, "input", 0.0))
    for index in range(input_dim):
        variables.append(FMIVariable(f"u_{index}", first_output + index, "output"))
    return tuple(variables)


class CoSimulationSlave:
    """An FMI 3.0 co-simulation slave wrapping a Koopman MPC controller.

    The slave mirrors the FMI co-simulation lifecycle — set inputs, ``do_step``,
    get outputs — and computes the control by solving the MPC at each step.

    Parameters
    ----------
    controller : KoopmanMPCController
        The fitted Koopman MPC controller to expose.
    model_name : str
        The FMI model name. Its characters other than ASCII letters, digits and
        underscores become underscores in the FMI model identifier.
    """

    def __init__(
        self, controller: KoopmanMPCController, *, model_name: str = "scpn_koopman_mpc"
    ) -> None:
        self._controller = controller
        self.model_name = model_name
        self.state_dim = int(controller.predictor.state_dim)
        self.input_dim = int(controller.predictor.input_dim)
        self.variables = _model_variables(self.state_dim, self.input_dim)
        self._state = np.zeros(self.state_dim, dtype=np.float64)
        self._reference = np.zeros(self.state_dim, dtype=np.float64)
        self._control = np.zeros(self.input_dim, dtype=np.float64)
        self._previous_input = np.zeros(self.input_dim, dtype=np.float64)
        self._last_successful_time: float | None = None
        self._time_scale = 0.0
        self._by_reference = {var.value_reference: var for var in self.variables}
        self._first_output = _first_output(self.state_dim)

    @property
    def last_successful_time(self) -> float | None:
        """The end of the last accepted communication step, or ``None``.

        ``None`` until the first step after construction or after
        :meth:`enter_initialization_mode`.
        """
        return self._last_successful_time

    def enter_initialization_mode(self) -> None:
        """Reset the slave to its start values for a fresh co-simulation run."""
        self._state = np.zeros(self.state_dim, dtype=np.float64)
        self._reference = np.zeros(self.state_dim, dtype=np.float64)
        self._control = np.zeros(self.input_dim, dtype=np.float64)
        self._previous_input = np.zeros(self.input_dim, dtype=np.float64)
        self._last_successful_time = None
        self._time_scale = 0.0

    def exit_initialization_mode(self) -> None:
        """Compute the initial control output from the start inputs."""
        self._solve()

    def set_float64(self, value_references: list[int], values: list[float]) -> None:
        """Set input variables addressed by their value references.

        Parameters
        ----------
        value_references : list[int]
            The handles of the variables to set.
        values : list[float]
            The values, one per reference.

        Raises
        ------
        ValueError
            If the lengths differ, a reference is unknown, or it is not an
            input. A refused call sets no variable, not even those listed
            before the offending reference.
        """
        if len(value_references) != len(values):
            raise ValueError("value_references and values must have equal length")
        staged: list[tuple[int, float]] = []
        for reference, value in zip(value_references, values, strict=True):
            variable = self._lookup(reference)
            if variable.causality != "input":
                raise ValueError(f"value reference {reference} is not an input")
            staged.append((reference, float(value)))
        for reference, value in staged:
            if reference < self.state_dim:
                self._state[reference] = value
            else:
                self._reference[reference - self.state_dim] = value

    def get_float64(self, value_references: list[int]) -> list[float]:
        """Get any variables addressed by their value references.

        The independent variable is the end of the last accepted step, and 0
        before the first one.

        Parameters
        ----------
        value_references : list[int]
            The handles of the variables to read.

        Returns
        -------
        list[float]
            The current values, one per reference.

        Raises
        ------
        ValueError
            If a reference is unknown.
        """
        values: list[float] = []
        for reference in value_references:
            variable = self._lookup(reference)
            if variable.causality == "independent":
                values.append(self._last_successful_time or 0.0)
            elif variable.causality == "output":
                values.append(float(self._control[reference - self._first_output]))
            elif reference < self.state_dim:
                values.append(float(self._state[reference]))
            else:
                values.append(float(self._reference[reference - self.state_dim]))
        return values

    def do_step(
        self, current_communication_point: float, communication_step_size: float
    ) -> None:
        """Advance the co-simulation by solving the MPC for the current inputs.

        Parameters
        ----------
        current_communication_point : float
            The master's current time. It must not precede the end of the
            last accepted step by more than rounding: a master that computes
            its grid as ``t0 + k * h`` lands within a few units in the last
            place of this slave's accumulated end time and is accepted.
        communication_step_size : float
            The communication step, finite and positive, as FMI co-simulation
            requires. It must move the end of the step past both the
            communication point and the last accepted end in binary64. The
            controller's own sample period governs the internal prediction.

        Raises
        ------
        TypeError
            If an argument is not a real number (a boolean is refused).
        ValueError
            If an argument is not finite, the step is not positive, the end
            of the step is not finite or does not advance, or the
            communication point precedes the last successful time. A refused
            call changes no state: neither the proposal nor the previous input
            from which the next move is limited.
        """
        start = _real(current_communication_point, name="current_communication_point")
        step = _real(communication_step_size, name="communication_step_size")
        if not (math.isfinite(start) and math.isfinite(step)):
            raise ValueError("communication point and step size must be finite")
        if step <= 0.0:
            raise ValueError("communication_step_size must be positive")
        end = start + step
        if not math.isfinite(end) or end <= start:
            raise ValueError(
                "communication_step_size must advance current_communication_point "
                "to a finite time"
            )
        last = self._last_successful_time
        scale = max(self._time_scale, abs(start), step, abs(end))
        if last is not None:
            if start < last - _GRID_SLACK_ULPS * math.ulp(scale):
                raise ValueError(
                    "current_communication_point precedes the last successful time"
                )
            if end <= last:
                raise ValueError(
                    "communication step does not advance past the last successful time"
                )
        self._solve()
        self._previous_input = self._control.copy()
        self._last_successful_time = end
        self._time_scale = scale

    def terminate(self) -> None:
        """End the co-simulation; the slave holds no external resources."""

    def _solve(self) -> None:
        """Advance the co-simulation slave one communication step."""
        decision = self._controller.solve(
            self._state,
            reference=self._reference,
            previous_input=self._previous_input,
        )
        self._control = np.asarray(decision.proposed_input, dtype=np.float64)

    def _lookup(self, reference: object) -> FMIVariable:
        """Return the variable of a value reference, else raise.

        ``True`` and ``1.0`` equal the reference 1 as keys of a dictionary, but
        as an index the first selects the whole vector and the second none.
        """
        variable = (
            self._by_reference.get(int(reference))
            if isinstance(reference, Integral) and not isinstance(reference, bool)
            else None
        )
        if variable is None:
            raise ValueError(f"unknown value reference {reference}")
        return variable


def _instantiation_token(model_name: str, variables: tuple[FMIVariable, ...]) -> str:
    """Return the FMI instantiation token for the slave."""
    payload = json.dumps(
        {
            "model": model_name,
            "variables": [
                [var.name, var.value_reference, var.causality] for var in variables
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return (
        f"{{{digest[:8]}-{digest[8:12]}-{digest[12:16]}-"
        f"{digest[16:20]}-{digest[20:32]}}}"
    )


def _model_identifier(model_name: str) -> str:
    """Return the name as a C identifier, which FMI requires of the binaries."""
    identifier = re.sub(r"\W", "_", model_name, flags=re.ASCII)
    return identifier if re.match(r"[A-Za-z_]", identifier) else f"_{identifier}"


_XmlNode: TypeAlias = tuple[str, dict[str, str], list["_XmlNode"]]


def _xml_attribute(value: str) -> str:
    """Escape an attribute value as ElementTree does.

    ``&``, ``<``, ``>`` and ``"`` become entities, and CR, LF and TAB become
    character references, so a value reads back unchanged.
    """
    escaped = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    escaped = escaped.replace('"', "&quot;")
    return escaped.replace("\r", "&#13;").replace("\n", "&#10;").replace("\t", "&#09;")


def _xml_lines(node: _XmlNode, level: int) -> list[str]:
    """Return the lines of one element, indented two spaces per level.

    The layout is ElementTree's after ``indent``: an element without children
    is self-closing (``<tag a="v" />``), otherwise its children follow one
    level deeper and a closing tag ends it. The documents built here carry no
    text content.
    """
    tag, attributes, children = node
    pad = "  " * level
    rendered = "".join(
        f' {name}="{_xml_attribute(value)}"' for name, value in attributes.items()
    )
    if not children:
        return [f"{pad}<{tag}{rendered} />"]
    lines = [f"{pad}<{tag}{rendered}>"]
    for child in children:
        lines.extend(_xml_lines(child, level + 1))
    lines.append(f"{pad}</{tag}>")
    return lines


def generate_model_description(slave: CoSimulationSlave) -> str:
    """Render the FMI 3.0 ``modelDescription.xml`` for a slave.

    Parameters
    ----------
    slave : CoSimulationSlave
        The slave whose model interface to describe.

    Returns
    -------
    str
        The ``modelDescription.xml`` document.
    """
    variables: list[_XmlNode] = []
    outputs: list[_XmlNode] = []
    unknowns: list[_XmlNode] = []
    for variable in slave.variables:
        attributes = {
            "name": variable.name,
            "valueReference": str(variable.value_reference),
            "causality": variable.causality,
            "variability": "continuous",
        }
        if variable.start is not None:
            attributes["start"] = repr(variable.start)
        variables.append(("Float64", attributes, []))
        if variable.causality == "output":
            reference = {"valueReference": str(variable.value_reference)}
            outputs.append(("Output", reference, []))
            unknowns.append(("InitialUnknown", dict(reference), []))
    root: _XmlNode = (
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
        [
            (
                "CoSimulation",
                {
                    "modelIdentifier": _model_identifier(slave.model_name),
                    "canHandleVariableCommunicationStepSize": "true",
                },
                [],
            ),
            ("ModelVariables", {}, variables),
            ("ModelStructure", {}, [*outputs, *unknowns]),
        ],
    )
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + "\n".join(_xml_lines(root, 0))


def _json_numbers(value: float | FloatArray | None) -> object:
    """Return numbers for JSON, which has no infinity: ``None`` stands for it."""
    if value is None or np.ndim(value) == 0:
        return None if value is None or np.isinf(value) else float(value)
    return [_json_numbers(item) for item in np.asarray(value)]


def write_fmu(slave: CoSimulationSlave, path: str | Path) -> Path:
    """Package a slave as a ``.fmu`` archive (model interface + resources).

    The archive carries the ``modelDescription.xml`` and a
    ``resources/model.json`` with every argument of the predictor, its dictionary
    and the controller configuration, so that a Python-backed FMI runtime can
    rebuild the controller. A missing bound is ``null``. No C-ABI binary shim is
    shipped, so a third-party FMI tool needs such a runtime to load the archive.

    Parameters
    ----------
    slave : CoSimulationSlave
        The slave to package.
    path : str | pathlib.Path
        Destination ``.fmu`` path.

    Returns
    -------
    pathlib.Path
        The written archive path.

    Raises
    ------
    TypeError
        If the predictor lifts the state with other observables than a
        :class:`KoopmanDictionary`, which the archive cannot hold.
    """
    destination = Path(path)
    predictor, config = slave._controller.predictor, slave._controller.config
    dictionary = predictor.dictionary
    if not isinstance(dictionary, KoopmanDictionary):
        raise TypeError("an FMU archive can hold only a KoopmanDictionary")
    resources = {
        "model_name": slave.model_name,
        "state_dim": slave.state_dim,
        "input_dim": slave.input_dim,
        "state_matrix": predictor.state_matrix.tolist(),
        "input_matrix": predictor.input_matrix.tolist(),
        "output_matrix": predictor.output_matrix.tolist(),
        "fit_residual": predictor.fit_residual,
        "dictionary": {
            "kind": dictionary.kind,
            "state_dim": dictionary.state_dim,
            "degree": dictionary.degree,
            "centres": _json_numbers(dictionary.centres),
            "width": dictionary.width,
            "include_constant": dictionary.include_constant,
        },
        "horizon": config.horizon,
        "output_weight": _json_numbers(config.output_weight),
        "input_weight": _json_numbers(config.input_weight),
        "terminal_weight": config.terminal_weight,
        "input_lower": _json_numbers(config.input_lower),
        "input_upper": _json_numbers(config.input_upper),
        "move_limit": config.move_limit,
    }
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("modelDescription.xml", generate_model_description(slave))
        archive.writestr(
            "resources/model.json", json.dumps(resources, indent=2, allow_nan=False)
        )
    return destination


def cosimulate(
    controller: CoSimulationSlave,
    plant_step: PlantStep,
    *,
    initial_state: FloatArray,
    steps: int,
    dt: float,
    reference: FloatArray | None = None,
) -> FloatArray:
    """Run a co-simulation master coupling the controller slave with a plant.

    This is the import/master direction: SPO drives a plant model in
    co-simulation. Each step writes the plant state to the controller's state
    inputs, advances the controller by one MPC step, reads its control output and
    applies it to the plant, then advances the plant. The plant is any step
    callable ``(state, control, dt) -> next_state``; an external plant FMU plugs
    in by wrapping its FMI runtime (for example ``fmpy``) as such a callable, so
    no FMI runtime dependency is imposed here.

    Parameters
    ----------
    controller : CoSimulationSlave
        The FMI controller slave to drive.
    plant_step : Callable[[numpy.ndarray, numpy.ndarray, float], numpy.ndarray]
        Advances the plant by ``dt`` under the applied control.
    initial_state : numpy.ndarray
        The plant's initial state ``x_0`` of shape ``(n,)``.
    steps : int
        Number of co-simulation steps.
    dt : float
        The communication step size.
    reference : numpy.ndarray | None
        The controller set point of shape ``(n,)``; defaults to the origin.

    Returns
    -------
    numpy.ndarray
        The closed-loop plant-state trajectory of shape ``(steps + 1, n)``.

    Raises
    ------
    TypeError
        If ``steps`` is not an integer or ``dt`` is not a real number (a
        boolean is refused for both).
    ValueError
        If the initial state or reference length is inconsistent, a value in
        either is not finite, ``steps`` is below one, or ``dt`` is not finite
        and positive. Every check runs before the controller is initialised,
        so a refused call leaves the controller as it was.
    """
    state_dim = controller.state_dim
    state = np.ascontiguousarray(np.asarray(initial_state, dtype=np.float64).ravel())
    if state.shape[0] != state_dim:
        raise ValueError("initial_state length must match the controller state")
    if isinstance(steps, bool) or not isinstance(steps, Integral):
        raise TypeError("steps must be an integer")
    if steps < 1:
        raise ValueError("steps must be at least 1")
    dt = _real(dt, name="dt")
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    if not np.all(np.isfinite(state)):
        raise ValueError("initial_state must be finite")

    set_point = (
        np.zeros(state_dim, dtype=np.float64)
        if reference is None
        else np.asarray(reference, dtype=np.float64).ravel()
    )
    if set_point.shape[0] != state_dim:
        raise ValueError("reference length must match the controller state")
    if not np.all(np.isfinite(set_point)):
        raise ValueError("reference must be finite")
    controller.enter_initialization_mode()
    controller.set_float64(
        list(range(state_dim, 2 * state_dim)), [float(v) for v in set_point]
    )
    controller.exit_initialization_mode()

    state_references = list(range(state_dim))
    control_references = [
        var.value_reference for var in controller.variables if var.causality == "output"
    ]
    trajectory = [state.copy()]
    time = 0.0
    for _ in range(steps):
        controller.set_float64(state_references, [float(v) for v in state])
        controller.do_step(time, dt)
        control = np.asarray(
            controller.get_float64(control_references), dtype=np.float64
        )
        state = np.ascontiguousarray(
            np.asarray(plant_step(state, control, dt), dtype=np.float64).ravel()
        )
        trajectory.append(state.copy())
        time += dt
    return np.asarray(trajectory, dtype=np.float64)
