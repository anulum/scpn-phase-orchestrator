# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — The integrator against wrong native files

"""Broken native files behind the integrator, its schedules and the basin measure.

The right answer passes. A failure, a number that is not finite, a wrong count, a phase
outside the principal branch and a position off the ballistic path are refused. A build
that is older than a schedule is refused by name and passed over by the automatic
choice.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scpn_phase_orchestrator.upde.reduction import AVAILABLE_BACKENDS
from tests.defective_functions import (
    Function,
    Public,
    check_go,
    check_julia,
    check_mojo,
    check_public,
    write_functions,
    write_julia_functions,
    write_kernel_functions,
)
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    unix_files,
    write_kernel,
    write_library,
)

PHASES: list[object] = [0.1, 0.2]
POSITIONS: list[object] = [-1.0, 1.0]
SPEEDS: list[object] = [[1.0, -1.0]]
FREQUENCIES: list[object] = [1.0, 1.2]
SCHEDULE: list[object] = [FREQUENCIES]
COUPLING: list[object] = [[0.0, 0.5], [0.5, 0.0]]
NO_LAG: list[object] = [[0.0, 0.0], [0.0, 0.0]]
DOPPLER = [1.0, 1e-9]  # strength and floor of the denominator
DRIVE = [0.0, 0.0, 0.01]  # strength, phase and the time step
SOLVER: list[object] = ["rk4", 1, 1e-6, 1e-3]
AXIAL = {"coupling.spatial_modulator:SpatialCouplingModulator": [1.0]}

RUN: list[object] = [PHASES, FREQUENCIES, COUPLING, NO_LAG, *DRIVE, 3, *SOLVER]
SCHEDULED: list[object] = [PHASES, SCHEDULE, COUPLING, NO_LAG, *DRIVE, *SOLVER]
SHIFTED: list[object] = [
    PHASES,
    SCHEDULE,
    COUPLING,
    NO_LAG,
    SPEEDS,
    *DOPPLER,
    *DRIVE,
    *SOLVER,
]
MOVING: list[object] = [PHASES, POSITIONS, SCHEDULE, COUPLING, NO_LAG, SPEEDS]
MOVED = " -.99 .99"  # by SPEEDS in one step
TRIAL: list[object] = [PHASES, FREQUENCIES, COUPLING, NO_LAG, 1.0, 0.01, 0, 1]
SAMPLES: list[object] = [FREQUENCIES, COUPLING, None, 0.01, 0, 1, 3]
RUST = {"backend": "rust"}

WRONG_PHASES = {
    "-.1 .5": "[0, 2*pi)",
    "6.283185307179586 .5": "[0, 2*pi)",
    "inf .5": "finite",
}
WRONG_SHIFTED = {**WRONG_PHASES, "inf .5": "NaN/Inf"}
WRONG_MOVED = {
    **{phases + MOVED: words for phases, words in WRONG_SHIFTED.items()},
    ".5 .25 99 .99": "ballistic kinematics",
}
WRONG_SHARE = {"1.1": "[0, 1]", "-.1": "[0, 1]", "inf": "finite"}

FUNCTIONS = [
    Function(
        "upde._engine",
        "upde_run",
        RUN,
        "UPDERun",
        "opppidddiiidd",
        [2],
        "UPDEEngineJL",
        "Mojo upde_engine returned",
        ".5 .25",
        WRONG_PHASES,
        "upde_engine",
    ),
    Function(
        "upde._engine",
        "upde_run_omega_schedule",
        SCHEDULED,
        "UPDERunOmegaSchedule",
        "opppidddiiidd",
        [2],
        "UPDEEngineJL",
        "Mojo upde_engine returned",
        ".5 .25",
        WRONG_PHASES,
        "upde_engine",
    ),
    Function(
        "upde._doppler",
        "doppler_run",
        SHIFTED,
        "UPDERunDopplerSchedule",
        "oppppidddddiiidd",
        [2],
        "UPDEEngineJL.upde_run_doppler_schedule",
        "Mojo upde_engine returned",
        ".5 .25",
        WRONG_SHIFTED,
        "upde_engine",
        as_given=False,
    ),
    Function(
        "upde._moving_frame",
        "moving_frame_run",
        [*MOVING, 1.0, 1, 1.0, 1.0, 1e-12, *DOPPLER, *DRIVE, *SOLVER],
        "UPDERunMovingFrameSchedule",
        "ooppppididddddddddiiidd",
        [2, 2],
        "UPDEEngineJL.upde_run_moving_frame_schedule",
        "Mojo upde_engine returned",
        ".5 .25" + MOVED,
        WRONG_MOVED,
        "upde_engine",
        as_given=False,
    ),
    Function(
        "upde._basin_stability",
        "steady_state_r",
        [PHASES, FREQUENCIES, *[[0.0, 0.5, 0.5, 0.0]] * 2, 2, 1.0, 0.01, 0, 1],
        "SteadyStateRV2",
        "ppppuuuuqddqq",
        [0],
        "BasinStabilityJL",
        "Mojo STEADY returned",
        ".5",
        WRONG_SHARE,
    ),
]
IN_JULIA = [  # one vector holds the phases and the positions
    function._replace(results=[sum(function.results)]) for function in FUNCTIONS
]
PUBLIC = [
    Public("upde._run:upde_run", RUN, [2], ".5 .25", WRONG_PHASES, RUST),
    Public(
        "upde._run:upde_run_omega_schedule",
        SCHEDULED,
        [2],
        ".5 .25",
        WRONG_PHASES,
        RUST,
    ),
    Public(
        "upde.doppler:doppler_run",
        SHIFTED,
        [2],
        ".5 .25",
        WRONG_SHIFTED,
        RUST,
        as_given=False,
    ),
    Public(
        "upde.moving_frame:moving_frame_run",
        [*MOVING, AXIAL, *DOPPLER, *DRIVE, *SOLVER],
        [4],
        ".5 .25" + MOVED,
        WRONG_MOVED,
        RUST,
        as_given=False,
    ),
    Public(
        "upde.basin_stability:steady_state_r",
        TRIAL,
        [0],
        ".5",
        WRONG_SHARE,
        RUST,
        share=True,
    ),
    Public(
        "upde.basin_stability:basin_stability",
        SAMPLES,
        [0],
        "1",
        WRONG_SHARE,
        RUST,
        share=True,
    ),
    Public(
        "upde.basin_stability:multi_basin_stability",
        SAMPLES,
        [0],
        "1",
        WRONG_SHARE,
        RUST,
        share=True,
    ),
]
KERNEL = """
class PyUPDEStepper:
    def __init__(self, *state, **solver):
        pass

    def run(self, *state):
        return answer(2)

    run_omega_schedule = run_doppler_schedule = run

    def run_moving_frame_schedule(self, *state):
        return answer(4)


def steady_state_r_rust(*state):
    return answer(0)
"""


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a checkout with one broken file per owner and module."""
    made = checkout_with_own_native_files(tmp_path_factory.mktemp("integrator"))
    write_functions(made, FUNCTIONS)
    write_julia_functions(made, IN_JULIA)
    return made


@pytest.fixture(scope="module")
def kernel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a checkout with a broken kernel."""
    made = checkout_with_own_native_files(tmp_path_factory.mktemp("kernel"))
    write_kernel_functions(made, KERNEL)
    return made


@unix_files
def test_go_adapters(root: Path) -> None:
    check_go(root, FUNCTIONS)


@unix_files
def test_mojo_adapters(root: Path) -> None:
    check_mojo(root, FUNCTIONS)


@pytest.mark.skipif("julia" not in AVAILABLE_BACKENDS, reason="Julia is not available")
def test_julia_adapters(root: Path) -> None:
    check_julia(root, IN_JULIA)


def test_public_functions_over_the_kernel(kernel: Path) -> None:
    check_public(kernel, PUBLIC)


@unix_files
def test_public_functions_over_the_programs(root: Path) -> None:
    programs = {"backend": "mojo"}
    check_public(root, [p._replace(options=programs, as_given=False) for p in PUBLIC])


def _older_build(folder: Path) -> Path:
    """Return a checkout whose owners know no schedule and no checked trial."""
    made = checkout_with_own_native_files(folder)
    write_kernel(made, "class PyUPDEStepper:\n    def __init__(*state, **solver): 0\n")
    module = made / "julia" / "upde_engine.jl"
    module.write_text("module UPDEEngineJL\nend\n", encoding="utf-8")
    return made


def _named(backend: str) -> list[Call]:
    """Return the calls of the public functions that an older build cannot serve."""
    return [
        Call("", public.function, public.arguments, {"backend": backend})
        for public in PUBLIC[1:5]
    ]


@unix_files
def test_older_builds_are_refused_by_name(tmp_path: Path) -> None:
    """The automatic choice then returns what the Python reference returns."""
    made = _older_build(tmp_path)
    write_library(made / "go" / "libupde_engine.so", "int UPDERun(void) { return 7; }")
    write_library(
        made / "go" / "libbasin_stability.so",
        "double SteadyStateR(void) { return 0.5; }",
    )
    direct = [
        Call(
            "",
            f"experimental.accelerators.{function.module}_go:{function.name}_go",
            function.arguments,
        )
        for function in FUNCTIONS[1:]
    ]
    automatic = [
        call._replace(options={}) for call in _named("python")
    ]  # without a name the first owner that serves the call

    seen = outcomes(
        made,
        [*direct, *_named("rust"), *_named("go"), *_named("python"), *automatic],
    )

    symbols = [f"Go {f.symbol} symbol is not available" for f in FUNCTIONS[1:4]]
    basin = "Go basin library lacks the checked SteadyStateRV2 ABI; rebuild it"
    assert seen[:4] == [*symbols, basin]
    assert seen[4:8] == [
        "UPDE backend 'rust' failed",
        "Doppler backend 'rust' is not available",
        "moving-frame backend 'rust' is not available",
        "requested basin backend 'rust' is unavailable",
    ]
    assert seen[8:12] == [
        "UPDE backend 'go' failed",
        *symbols[1:],
        "requested basin backend 'go' is unavailable",
    ]
    assert not any(isinstance(result, str) for result in seen[12:])
    assert seen[16:] == seen[12:16]


@pytest.mark.skipif("julia" not in AVAILABLE_BACKENDS, reason="Julia is not available")
def test_an_older_julia_module_is_refused_by_name(tmp_path: Path) -> None:
    seen = outcomes(_older_build(tmp_path), _named("julia")[:3])

    assert seen == [
        "UPDE backend 'julia' failed",
        "Julia upde_run_doppler_schedule is not available",
        "Julia upde_run_moving_frame_schedule is not available",
    ]


@pytest.mark.skipif("julia" not in AVAILABLE_BACKENDS, reason="Julia is not available")
def test_a_failure_in_julia_keeps_its_kind(tmp_path: Path) -> None:
    """Only an error of Julia's own is translated, also without ``JuliaError``.

    The files remove themselves, so that the second call needs the loaded module.
    """
    made = checkout_with_own_native_files(tmp_path)
    for name, module, function in (
        ("upde_engine", "UPDEEngineJL", "upde_run"),
        ("basin_stability", "BasinStabilityJL", "steady_state_r"),
    ):
        source = f"""module {module}
using Main.PythonCall
rm(@__FILE__)
function {function}(state...)
    ENV["ANSWER"] == "domain" && throw(DomainError(-1.0))
    package = pyimport("juliacall")
    ENV["ANSWER"] == "partial" && pyhasattr(package, "JuliaError") &&
        pydelattr(package, "JuliaError")
    throw(PyException(pybuiltins.RuntimeError("no memory")))
end
end
"""
        (made / "julia" / f"{name}.jl").write_text(source, "utf-8")
    calls = [
        Call(
            answer,
            f"experimental.accelerators.{function.module}_julia:{function.name}_julia",
            function.arguments,
        )
        for answer in ("domain", "failure", "partial")
        for function in (FUNCTIONS[0], FUNCTIONS[4])
    ]

    diverged, failed, *others = outcomes(made, calls)

    assert diverged == "Julia UPDE computation diverged with a domain error"
    assert str(failed).startswith("Julia steady_state_r failed: DomainError with -1.0")
    assert others == ["no memory"] * 4
