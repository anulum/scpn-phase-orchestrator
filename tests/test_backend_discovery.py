# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Which owner serves a call, by what is installed

"""What the modules with native owners do when an owner is installed, damaged or absent.

The package is loaded from a checkout whose native folders hold only what the test puts
there, beside an own ``spo_kernel`` and an own ``juliacall``. The tests use the public
names of the modules: ``ACTIVE_BACKEND``, ``AVAILABLE_BACKENDS`` and the functions.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path

import pytest

from tests.defective_native import (
    SOURCE,
    Call,
    checkout_with_own_native_files,
    kernel_names,
    outcomes,
    unix_files,
    write_kernel,
    write_library,
    write_program,
)

REPOSITORY = SOURCE.parents[1]
MODULES = [
    ".".join(path.relative_to(SOURCE).with_suffix("").parts)
    for path in sorted(SOURCE.rglob("*.py"))
    if "\n_LOADERS" in path.read_text("utf-8")
]
GO = [
    source
    for source in sorted((REPOSITORY / "go").glob("*.go"))
    if not source.stem.endswith("_test")
]
MOJO = sorted((REPOSITORY / "mojo").glob("[!_]*.mojo"))
OWNERS = ("rust", "mojo", "julia", "go")  # in the order in which they are preferred
TIMED = {"upde.envelope", "upde.order_params", "upde.pac", "upde.splitting"}
STRICT = {"coupling.attention_residuals", "monitor.chimera"}  # no automatic fallback

PHASES: list[object] = [0.1, 0.2]
RATES: list[object] = [1.0, 1.2]
SQUARE: list[object] = [[0.0, 0.5], [0.5, 0.0]]
NO_LAG: list[object] = [[0.0, 0.0], [0.0, 0.0]]
SIGNAL: list[object] = [0.1, 0.9, 0.4, 1.3, 0.2, 0.8, 1.1, 0.3]
BACKWARDS = SIGNAL[::-1]
PATH: list[object] = [[0.1, 0.2], [0.3, 0.4], [0.6, 0.9], [1.0, 1.7]]
CROSSING: list[object] = [[-1.0, 0.0], [1.0, 0.5], [-1.0, 1.0], [1.0, 2.0]]
TURNS: list[object] = [[0.0, 0.0], [2.5, 1.0], [5.0, 2.0], [7.5, 3.0]]
RUN: list[object] = [PHASES, RATES, SQUARE, 0.0, 0.0, NO_LAG, 2]
OTT = [0.5, 0.1, 1.0, 0.01]
CALLS = [
    Call("", "coupling.hodge:hodge_decomposition", [SQUARE, PHASES]),
    Call(
        "",
        "coupling.spatial_modulator:SpatialCouplingModulator.modulate",
        [SQUARE, [[0.0], [1.0]]],
        geometry=[1.0],
    ),
    Call("", "coupling.spectral:spectral_eig", [SQUARE]),
    Call("", "monitor.dimension:correlation_integral", [PATH, [0.5, 1.0]]),
    Call("", "monitor.dimension:kaplan_yorke_dimension", [[0.5, -1.0]]),
    Call("", "monitor.embedding:delay_embed", [SIGNAL, 1, 2]),
    Call("", "monitor.embedding:mutual_information", [SIGNAL, 1, 2]),
    Call("", "monitor.embedding:nearest_neighbor_distances", [PATH]),
    Call("", "monitor.embedding:optimal_delay", [SIGNAL, 3, 2]),
    Call("", "monitor.embedding:optimal_dimension", [SIGNAL, 1, 2]),
    Call(
        "",
        "monitor.entropy_prod:entropy_production_rate",
        [PHASES, RATES, SQUARE, 0.5, 0.01],
    ),
    Call("", "monitor.itpc:compute_itpc", [PATH]),
    Call("", "monitor.itpc:itpc_persistence", [PATH, [0]]),
    Call(
        "",
        "monitor.koopman_edmd:fit_koopman_predictor",
        [PATH, PATH[::-1], [[0.0], [1.0], [0.0], [2.0]]],
        {"dictionary": {"monitor.koopman_edmd:KoopmanDictionary": ["identity", 2]}},
    ),
    Call(
        "",
        "monitor.lyapunov:lyapunov_spectrum",
        [PHASES, RATES, SQUARE, NO_LAG, 0.01, 10, 2],
    ),
    Call("", "monitor.npe:phase_distance_matrix", [PHASES]),
    Call("", "monitor.npe:compute_npe", [PHASES]),
    Call("", "monitor.opt_entropy:ordinal_pattern_sequence", [SIGNAL]),
    Call("", "monitor.opt_entropy:transition_entropy", [SIGNAL]),
    Call("", "monitor.pid:redundancy", [PATH, [0], [1], 4]),
    Call("", "monitor.pid:synergy", [PATH, [0], [1], 4]),
    Call("", "monitor.poincare:poincare_section", [CROSSING, [1.0, 0.0]]),
    Call("", "monitor.poincare:phase_poincare", [TURNS]),
    Call("", "monitor.psychedelic:entropy_from_phases", [SIGNAL]),
    Call("", "monitor.recurrence:recurrence_matrix", [PATH, 0.5]),
    Call("", "monitor.recurrence:cross_recurrence_matrix", [PATH, PATH, 0.5]),
    Call("", "monitor.transfer_entropy:phase_transfer_entropy", [SIGNAL, BACKWARDS, 2]),
    Call(
        "", "monitor.transfer_entropy:transfer_entropy_matrix", [[SIGNAL, BACKWARDS], 2]
    ),
    Call(
        "",
        "monitor.twin_confidence:phase_order_divergence",
        [SIGNAL, BACKWARDS, [0.5, 0.6], [0.4, 0.6]],
    ),
    Call("", "monitor.winding:winding_numbers", [TURNS]),
    Call(
        "",
        "upde._run:upde_run",
        [PHASES, RATES, SQUARE, NO_LAG, 0.0, 0.0, 0.01, 2],
    ),
    Call(
        "",
        "upde._run:upde_run_omega_schedule",
        [PHASES, [RATES], SQUARE, NO_LAG, 0.0, 0.0, 0.01],
    ),
    Call(
        "",
        "upde.basin_stability:steady_state_r",
        [PHASES, RATES, SQUARE, None, 1.0, 0.01, 2, 2],
    ),
    Call(
        "",
        "upde.delay:DelayedEngine.run",
        [PHASES, RATES, SQUARE, 0.0, 0.0, None, 3],
        geometry=[2, 0.01, 1],
    ),
    Call("", "upde.envelope:extract_envelope", [SIGNAL, 2]),
    Call("", "upde.envelope:envelope_modulation_depth", [SIGNAL]),
    Call("", "upde.geometric:TorusEngine.run", RUN, geometry=[2, 0.01]),
    Call(
        "",
        "upde.hypergraph:HypergraphEngine.run",
        [PHASES, RATES, 2, SQUARE],
        geometry=[2, 0.01],
    ),
    Call(
        "",
        "upde.inertial:InertialKuramotoEngine.step",
        [PHASES, RATES, RATES, SQUARE, [1.0, 1.0], [0.1, 0.1]],
        geometry=[2, 0.01],
    ),
    Call("", "upde.market:market_order_parameter", [PATH]),
    Call("", "upde.market:market_plv", [PATH, 2]),
    Call("", "upde.order_params:compute_order_parameter", [PHASES]),
    Call("", "upde.order_params:compute_plv", [PHASES, RATES]),
    Call("", "upde.order_params:compute_layer_coherence", [PHASES, [0]]),
    Call("", "upde.pac:modulation_index", [SIGNAL, BACKWARDS]),
    Call("", "upde.pac:pac_matrix", [PATH, PATH]),
    Call(
        "",
        "upde.reduction:OttAntonsenReduction.run",
        [0.2, 8],
        geometry=OTT,
    ),
    Call("", "upde.simplicial:SimplicialEngine.run", RUN, geometry=[2, 0.01, 0.5]),
    Call("", "upde.splitting:SplittingEngine.run", RUN, geometry=[2, 0.01]),
    Call(
        "",
        "upde.swarmalator:SwarmalatorEngine.step",
        [[[0.0, 0.0], [1.0, 0.0]], PHASES, RATES],
        geometry=[2, 2, 0.01],
    ),
]

SELECTORS = [  # public functions that name the owner of an operation
    Call("", "monitor.embedding:embedding_backend", ["de"]),
    Call("", "monitor.entropy_prod:entropy_production_backend", []),
    Call("", "monitor.itpc:itpc_backend", ["itpc"]),
    Call("", "monitor.itpc:itpc_backend", ["persistence"]),
    Call("", "monitor.lyapunov:lyapunov_backend", []),
    Call("", "monitor.npe:npe_backend", ["phase_distance_matrix"]),
    Call("", "monitor.npe:npe_backend", ["compute_npe"]),
    Call("", "monitor.opt_entropy:opt_entropy_backend", ["ordinal_pattern_sequence"]),
    Call("", "monitor.opt_entropy:opt_entropy_backend", ["transition_entropy"]),
    Call("", "monitor.poincare:poincare_backend", ["section"]),
    Call("", "monitor.poincare:poincare_backend", ["phase"]),
    Call("", "monitor.recurrence:recurrence_backend", ["rm"]),
    Call("", "monitor.recurrence:recurrence_backend", ["cross_rm"]),
    Call("", "monitor.transfer_entropy:transfer_entropy_backend", ["phase_te"]),
    Call("", "monitor.transfer_entropy:transfer_entropy_backend", ["te_matrix"]),
    Call("", "monitor.winding:winding_backend", []),
    Call("", "upde._run:upde_run_backend", ["step"]),
    Call("", "upde._run:upde_run_backend", ["schedule"]),
    Call("", "upde.envelope:envelope_backend", ["extract"]),
    Call("", "upde.envelope:envelope_backend", ["mod"]),
    Call("", "upde.market:market_backend", []),
    Call("", "upde.order_params:order_params_backend", ["order_parameter"]),
    Call("", "upde.order_params:order_params_backend", ["plv"]),
    Call("", "upde.order_params:order_params_backend", ["layer_coherence"]),
    Call("", "upde.reduction:reduction_backend", []),
    Call("", "upde.splitting:splitting_backend", []),
]


_NOTED_KERNEL = """
import sys
from pathlib import Path


class _Kernel:
    __spec__ = __spec__

    def __getattribute__(self, name):
        if name != "__dict__" and name not in _NAMES:
            return object.__getattribute__(self, name)
        with _NOTES.open("a") as notes:
            print(name, file=notes)
        return _NAMES if name == "__dict__" else _NAMES[name]


_NAMES = {name: value for name, value in globals().items() if name[0] != "_"}
_NOTES = Path(__file__).with_name("loads.txt")
sys.modules[__name__] = _Kernel()
"""


_BREAKING_KERNEL = """
import os, sys


class _Kernel:
    __spec__ = __spec__

    def __getattribute__(self, name):
        if name[:2] == "__" and name != "__dict__":
            return object.__getattribute__(self, name)
        faults = {"value": ValueError, "type": TypeError}
        if os.environ["ANSWER"] in faults:
            raise faults[os.environ["ANSWER"]]("broken contract")
        if name == "__dict__":
            return {}
        raise AttributeError(name)


sys.modules[__name__] = _Kernel()
"""
REPORTING = {  # these report the failure of an owner; the others use the reference
    "coupling.hodge",
    "coupling.spatial_modulator",
    "monitor.koopman_edmd",
    "monitor.twin_confidence",
    "upde._run",
    "upde.basin_stability",
    "upde.envelope",
    "upde.geometric",
    "upde.hypergraph",
    "upde.inertial",
    "upde.market",
    "upde.order_params",
    "upde.pac",
    "upde.reduction",
    "upde.splitting",
    "upde.swarmalator",
}
PYTHON = {"ACTIVE_BACKEND": "python", "AVAILABLE_BACKENDS": ["python"]}
RUST = {"ACTIVE_BACKEND": "rust", "AVAILABLE_BACKENDS": ["rust", "python"]}
WITHOUT_RUST = {  # the kernel has no function for these
    "coupling.spectral:spectral_eig",
    "monitor.embedding:mutual_information",
    "monitor.embedding:nearest_neighbor_distances",
}


def test_every_module_with_owners_has_a_call() -> None:
    assert {call.function.partition(":")[0] for call in CALLS} | STRICT == set(MODULES)


def _kernel(failure: str = 'RuntimeError("no memory")') -> str:
    """Return a kernel with the names of the real one, whose functions all fail."""
    functions, classes = kernel_names()
    kernel = [f"def {name}(*state): raise {failure}\n" for name in functions]
    for name in classes:
        kernel += [f"class {name}:\n"]
        kernel += [f"    def __init__(*state, **options): raise {failure}\n"]
    return "".join(kernel)


_JULIA = """
class JuliaError(Exception):
    pass


class _Main:
    def include(self, path):
        open(path).close()
        return self

    def __getattr__(self, name):
        return self

    def __call__(self, *state):
        raise RuntimeError("no memory")


Main = _Main()
"""


def _checkout(folder: Path, installed: Sequence[str] = ()) -> Path:
    """Return a checkout with the ``installed`` owners, whose functions all fail.

    The native files have the names and the functions of the sources in the repository.
    Without Rust the kernel is empty, and without Julia its package cannot be imported.
    """
    root = checkout_with_own_native_files(folder)
    package = root / "src" / "juliacall.py"
    package.write_text('raise ImportError("no Julia")\n')
    if "julia" in installed:
        package.write_text(_JULIA)
        for source in (REPOSITORY / "julia").glob("*.jl"):
            (root / "julia" / source.name).write_text("# included, not run\n")
    write_kernel(root, _kernel() if "rust" in installed else "")
    if "go" in installed:
        for source in GO:
            names = re.findall(r"^//export (\w+)", source.read_text("utf-8"), re.M)
            library = "\n".join(f"int {name}(void) {{ return 7; }}" for name in names)
            write_library(root / "go" / f"lib{source.stem}.so", library)
    if "mojo" in installed:
        for source in MOJO:
            write_program(root / "mojo" / f"{source.stem}_mojo")
    return root


def _found(root: Path) -> dict[str, tuple[object, object]]:
    """Return the active owner and the available ones of every module in ``root``."""
    names = ("ACTIVE_BACKEND", "AVAILABLE_BACKENDS")
    seen = outcomes(
        root, [Call("", f"{m}:{name}", []) for m in MODULES for name in names]
    )
    return dict(zip(MODULES, zip(seen[::2], seen[1::2], strict=True), strict=True))


@pytest.mark.parametrize(
    "installed",
    [
        (),
        ("rust",),
        pytest.param(("mojo",), marks=unix_files),
        ("julia",),
        pytest.param(("go",), marks=unix_files),
        pytest.param(OWNERS, marks=unix_files),
    ],
)
def test_installed_owners_are_found_in_the_order_of_preference(
    tmp_path: Path, installed: tuple[str, ...]
) -> None:
    """The four modules that time their owners take Python, as all others fail."""
    root = _checkout(tmp_path, installed)
    owners = [*installed, "python"]

    found = _found(root)
    named = [
        selector._replace(options={"backend": owner})
        for selector in SELECTORS
        for owner in owners
    ]

    assert found == {
        module: ("python" if module in TIMED else owners[0], owners)
        for module in MODULES
    }
    assert outcomes(root, named) == owners * len(SELECTORS)
    for selector, owner in zip(SELECTORS, outcomes(root, SELECTORS), strict=True):
        assert owner == found[selector.function.partition(":")[0]][0], selector.function


def test_a_damaged_owner_is_passed_over(tmp_path: Path) -> None:
    """No broken kernel, library or program is taken, nor a Julia without ``Main``."""
    root = _checkout(tmp_path)
    write_kernel(root, 'raise ImportError("undefined symbol: PyInit_spo_kernel")\n')
    for source in GO:
        (root / "go" / f"lib{source.stem}.so").write_text("truncated")
    for source in MOJO:
        (root / "mojo" / f"{source.stem}_mojo").write_text("truncated")
    (root / "src" / "juliacall.py").write_text("")

    assert _found(root) == {module: ("python", ["python"]) for module in MODULES}
    check = "_julia_runtime:require_julia"
    checks = [f"{part}.{check}call_main" for part in ("coupling", "monitor", "upde")]
    checks += [f"experimental.accelerators.{check}_main"]
    refusal = "juliacall.Main unavailable; Julia runtime not initialised"
    assert outcomes(root, [Call("", name, []) for name in checks]) == [refusal] * 4


def test_an_owner_is_loaded_once(tmp_path: Path) -> None:
    """The kernel notes what a loader takes from it; more calls take nothing more."""
    root = _checkout(tmp_path)
    write_kernel(root, _kernel() + _NOTED_KERNEL)
    notes = root / "src" / "loads.txt"
    calls = [
        *(call._replace(state=RUST) for call in CALLS),
        Call("", "coupling.attention_residuals:attnres_modulate", [SQUARE, PHASES]),
        Call("", "coupling.spectral:fiedler_value", [SQUARE], state=RUST),
        Call("", "monitor.chimera:local_order_parameter", [PHASES, SQUARE]),
    ]

    seen = outcomes(root, calls)
    once = notes.read_text("utf-8").split()
    notes.unlink()
    outcomes(root, calls * 3)

    assert notes.read_text("utf-8").split() == once
    assert "spo_kernel" not in str(seen)  # no module failed to import the kernel


@pytest.mark.parametrize("fault", ["value", "type"])
def test_a_broken_contract_of_an_owner_is_reported(tmp_path: Path, fault: str) -> None:
    """An owner that is absent is passed over; one that breaks its contract is not.

    The kernel breaks it while a module looks for its owners, and then once more when
    the owner that a module names as active is loaded for a call.
    """
    root = _checkout(tmp_path)
    write_kernel(root, _BREAKING_KERNEL)
    calls = [
        *(call for call in CALLS if call.function not in WITHOUT_RUST),
        Call("", "coupling.spectral:fiedler_value", [SQUARE]),
    ]

    found = outcomes(root, [Call(fault, f"{m}:ACTIVE_BACKEND", []) for m in MODULES])
    seen = outcomes(
        root,
        [
            each
            for call in calls
            for each in (call, call._replace(answer=fault, state=RUST))
        ],
    )

    assert found == ["broken contract"] * len(MODULES)
    for call, before, after in zip(calls, seen[::2], seen[1::2], strict=True):
        assert not isinstance(before, str), (call.function, before)
        assert after == "broken contract", call.function


def test_an_owner_named_by_the_caller_is_required(tmp_path: Path) -> None:
    """No other owner takes the place of one that is asked for but not installed."""
    calls = [call for call in [*CALLS, *SELECTORS] if _takes_an_owner(call)]
    seen = outcomes(
        _checkout(tmp_path),
        [_served_by(owner, call) for call in calls for owner in (*OWNERS, "gone")],
    )

    for call in calls:
        *absent, unknown = map(str, seen[: len(OWNERS) + 1])
        del seen[: len(OWNERS) + 1]
        for owner, refusal in zip(OWNERS, absent, strict=True):
            assert f"backend '{owner}' " in refusal, (call.function, refusal)
            assert refusal.endswith("unavailable"), (call.function, refusal)
        assert unknown.startswith("unknown "), (call.function, unknown)
        assert unknown.endswith("backend: 'gone'"), (call.function, unknown)


def test_what_only_the_kernel_has_falls_to_python(tmp_path: Path) -> None:
    """Two searches and two closed forms exist in Rust and Python only.

    Without the kernel the searches name Python, and an engine that requires Rust
    refuses its closed forms.
    """
    root = _checkout(tmp_path)
    searches = [
        Call("", "monitor.embedding:embedding_backend", [operation])
        for operation in ("optimal_delay", "optimal_dimension")
    ]
    closed_forms = [
        Call("", f"upde.reduction:OttAntonsenReduction.{name}", given, geometry=OTT)
        for name, given in (
            ("steady_state_R", []),
            ("predict_from_oscillators", [PHASES, 1.0]),
        )
    ]

    assert outcomes(root, searches) == ["python", "python"]
    assert not any(isinstance(each, str) for each in outcomes(root, closed_forms))
    assert (
        outcomes(root, [_served_by("rust", call) for call in closed_forms])
        == ["reduction backend 'rust' unavailable"] * 2
    )


def test_an_unknown_operation_has_no_owner(tmp_path: Path) -> None:
    """A selector refuses the name of an operation that its module does not have."""
    selectors = {call.function for call in SELECTORS if call.arguments}
    seen = outcomes(
        _checkout(tmp_path),
        [Call("", selector, ["gone"]) for selector in sorted(selectors)],
    )

    for selector, refusal in zip(sorted(selectors), seen, strict=True):
        assert re.fullmatch(r"unknown .*'gone'.*", str(refusal)), (selector, refusal)


def _parameters(function: str) -> list[str]:
    """Return the names of the parameters of a function or method of the package."""
    module, _, path = function.partition(":")
    found: object = import_module(f"scpn_phase_orchestrator.{module}")
    for name in path.split("."):
        found = getattr(found, name)
    assert callable(found)
    return list(inspect.signature(found).parameters)


def _takes_an_owner(call: Call) -> bool:
    """Tell whether the caller may name the owner, in the call or for its engine."""
    engine = call.function.rpartition(".")[0] if call.geometry else call.function
    return "backend" in _parameters(call.function) + _parameters(engine)


def _served_by(owner: str, call: Call) -> Call:
    """Name the owner in the call, or as the last argument of its engine."""
    if "backend" in _parameters(call.function):
        return call._replace(options={**call.options, "backend": owner})
    engine = _parameters(call.function.rpartition(".")[0])
    assert engine.index("backend") == len(call.geometry), call.function
    return call._replace(geometry=[*call.geometry, owner])


def test_the_reference_serves_when_the_active_owner_cannot_load(tmp_path: Path) -> None:
    """``ACTIVE_BACKEND`` may name an owner that is not installed, or none at all."""
    states: list[dict[str, object]] = [{"ACTIVE_BACKEND": "python"}]
    states += [
        {"ACTIVE_BACKEND": owner, "AVAILABLE_BACKENDS": [owner, *rest]}
        for owner in (*OWNERS, "gone")
        for rest in ([], ["python"])
    ]
    seen = outcomes(
        _checkout(tmp_path),
        [call._replace(state=state) for call in CALLS for state in states],
    )

    for call in CALLS:
        reference, *others = seen[: len(states)]
        del seen[: len(states)]
        assert not isinstance(reference, str), (call.function, reference)
        assert others == [reference] * len(others), call.function


def test_the_next_owner_serves_when_the_active_one_cannot_load(tmp_path: Path) -> None:
    """The kernel refuses every problem, which shows that it was asked.

    Two functions cannot show it: ``optimal_delay`` asks only an active Rust, and the
    delayed engine takes the reference when an owner refuses.
    """
    root = _checkout(tmp_path)
    write_kernel(root, _kernel('ValueError("asked")'))
    state = {"ACTIVE_BACKEND": "go", "AVAILABLE_BACKENDS": ["go", "rust", "python"]}
    left_out = {"monitor.embedding:optimal_delay", "upde.delay:DelayedEngine.run"}
    left_out |= WITHOUT_RUST
    calls = [call for call in CALLS if call.function not in left_out]

    seen = outcomes(root, [call._replace(state=state) for call in [*calls, *SELECTORS]])

    assert dict(zip((call.function for call in calls), seen, strict=False)) == {
        call.function: "asked" for call in calls
    }
    assert seen[len(calls) :] == ["rust"] * len(SELECTORS)


@pytest.mark.parametrize("owner", ["rust", "julia"])
def test_an_owner_that_fails_during_a_call_is_replaced_or_reported(
    tmp_path: Path, owner: str
) -> None:
    """The reference takes the place of an owner only if the caller did not name it."""
    root = _checkout(tmp_path, [owner])
    active = {"ACTIVE_BACKEND": owner, "AVAILABLE_BACKENDS": [owner, "python"]}
    left_out = WITHOUT_RUST if owner == "rust" else set()
    named = [
        _served_by(owner, call)
        for call in CALLS
        if _takes_an_owner(call) and call.function not in left_out
    ]
    seen = outcomes(
        root,
        [
            *(
                call._replace(state=state)
                for call in CALLS
                for state in (PYTHON, active)
            ),
            *named,
        ],
    )

    both = 2 * len(CALLS)
    for call, reference, served in zip(
        CALLS, seen[:both:2], seen[1:both:2], strict=True
    ):
        assert not isinstance(reference, str), (call.function, reference)
        reported = call.function.partition(":")[0] in REPORTING
        assert served == ("no memory" if reported else reference), call.function
    for call, refusal in zip(named, seen[both:], strict=True):
        assert re.fullmatch(f"no memory|.* backend '{owner}' failed", str(refusal)), (
            call.function,
            refusal,
        )
