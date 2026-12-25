# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Phase engines against native files that answer wrongly

"""Broken native files behind seven phase engines.

Every engine gets a Go library, a Mojo program, a Julia module and a Rust kernel of its
own that return what the test asks for. The right answer passes. A failure, a phase
outside the torus, a number that is not finite and a wrong count are refused.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import pytest

from scpn_phase_orchestrator.upde.splitting import AVAILABLE_BACKENDS
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    unix_files,
    write_kernel,
    write_library,
    write_program,
)

PHASES: list[object] = [0.1, 0.2]
RATES: list[object] = [0.3, 0.4]
FLAT: list[object] = [0.0, 0.5, 0.5, 0.0]
SQUARE: list[object] = [[0.0, 0.5], [0.5, 0.0]]
PLACES: list[object] = [[0.0, 0.0], [1.0, 0.0]]
RUN = [PHASES, RATES, FLAT, FLAT, 2, 0.0, 0.0, 0.01, 1]


class Family(NamedTuple):
    """One engine: how its adapters are called and what its native files offer."""

    adapter: str  # name without the owner, as in ``torus_run_go``
    arguments: list[object]
    signature: str  # of the Go function: p, l pointers, i int, d double
    symbol: str
    label: str  # of the Mojo program
    engine: str
    geometry: list[object]
    method: list[object]
    right: list[float]  # flat, all results after each other
    phase: int  # place of one phase in ``right``
    split: int = 0  # length of the first of two results


FAMILIES = {
    "geometric": Family(
        "torus_run",
        RUN,
        "ppppidddi",
        "TorusRun",
        "TORUS",
        "TorusEngine.run",
        [2, 0.01],
        [PHASES, RATES, SQUARE, 0.0, 0.0, SQUARE, 1],
        [0.5, 0.25],
        0,
    ),
    "splitting": Family(
        "splitting_run",
        RUN,
        "ppppidddi",
        "SplittingRun",
        "SPLIT",
        "SplittingEngine.run",
        [2, 0.01],
        [PHASES, RATES, SQUARE, 0.0, 0.0, SQUARE, 1],
        [0.5, 0.25],
        0,
    ),
    "simplicial": Family(
        "simplicial_run",
        [PHASES, RATES, FLAT, FLAT, 2, 0.0, 0.0, 0.5, 0.01, 1],
        "ppppiddddi",
        "SimplicialRun",
        "SIMP",
        "SimplicialEngine.run",
        [2, 0.01, 0.5],
        [PHASES, RATES, SQUARE, 0.0, 0.0, SQUARE, 1],
        [0.5, 0.25],
        0,
    ),
    "hypergraph": Family(
        "hypergraph_run",
        [PHASES, RATES, 2, [0, 1], [0], [0.4], FLAT, FLAT, 0.0, 0.0, 0.01, 1],
        "ppillpiipipidddi",
        "HypergraphRun",
        "HGRUN",
        "HypergraphEngine.run",
        [2, 0.01],
        [PHASES, RATES, 1],
        [0.5, 0.25],
        0,
    ),
    "delay": Family(
        "delayed_kuramoto_run",
        [PHASES, RATES, FLAT, FLAT, 2, 0.0, 0.0, 0.01, 1, 1],
        "ppppidddii",
        "DelayedKuramotoRun",
        "DELAY",
        "",
        [],
        [],
        [0.5, 0.25],
        0,
    ),
    "swarmalator": Family(
        "swarmalator_step",
        [PLACES, PHASES, RATES, 2, 2, 1.0, 1.0, 1.0, 1.0, 0.01],
        "pppiiddddd",
        "SwarmalatorStep",
        "STEP",
        "SwarmalatorEngine.step",
        [2, 2, 0.01],
        [PLACES, PHASES, RATES],
        [0.0, 0.0, 1.0, 0.0, 0.5, 0.25],
        4,
        4,
    ),
    "inertial": Family(
        "inertial_step",
        [PHASES, RATES, RATES, FLAT, [1.0, 1.0], [0.1, 0.1], 2, 0.01],
        "ppppppid",
        "InertialStep",
        "INERT",
        "InertialKuramotoEngine.step",
        [2, 0.01],
        [PHASES, RATES, RATES, SQUARE, [1.0, 1.0], [0.1, 0.1]],
        [0.5, 0.25, -0.1, 0.1],
        0,
        2,
    ),
}
WRONG = {"outside": "7", "infinite": "inf"}
KERNEL = """
import os


def answer(split):
    if os.environ["ANSWER"] == "refusal":
        raise RuntimeError("no memory")
    numbers = [float(number) for number in os.environ["ANSWER"].split()]
    return (numbers[:split], numbers[split:]) if split else numbers


class PySwarmalatorStepper:
    def __init__(self, *geometry):
        pass

    def step(self, *state):
        return answer(4)

"""


def _library(family: Family) -> str:
    """Return C source with the Go function of ``family``."""
    kinds = {
        "p": "const double *",
        "l": "const long long *",
        "i": "int ",
        "d": "double ",
    }
    given = [f"{kinds[kind]}a{i}" for i, kind in enumerate(family.signature)]
    first = family.split or len(family.right)
    second = ", double *second" if family.split else ""
    rest = f"for (int i = {first}; i < {len(family.right)}; i++)"
    return f"""
#include <stdlib.h>
int {family.symbol}({", ".join(given)}, double *first{second}) {{
  char *rest = getenv("ANSWER");
  if (rest[0] == 'r') return 7;
  for (int i = 0; i < {first}; i++) first[i] = strtod(rest, &rest);
  {f"{rest} second[i - {first}] = strtod(rest, &rest);" if family.split else ""}
  return 0;
}}
"""


def _julia(name: str, family: Family) -> str:
    """Return the Julia module of ``family``."""
    result = "answer()"
    if family.split:
        result = f"(answer()[1:{family.split}], answer()[{family.split + 1}:end])"
    return f"""module {name.capitalize()}JL
answer() = [parse(Float64, number) for number in split(ENV["ANSWER"])]
{family.adapter}(state...) = {result}
end
"""


def _answers(family: Family) -> dict[str, list[str]]:
    """Return the numbers of the right answer and of each wrong one."""
    right = [str(number) for number in family.right]
    answers = {"right": right, "short": right[:-1]}
    for kind, number in WRONG.items():
        answers[kind] = [*right[: family.phase], number, *right[family.phase + 1 :]]
    return answers


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a checkout with one broken file per owner and engine."""
    made = checkout_with_own_native_files(tmp_path_factory.mktemp("engines"))
    kernel = KERNEL
    for name, family in FAMILIES.items():
        write_library(made / "go" / f"lib{name}.so", _library(family))
        write_program(made / "mojo" / f"{name}_mojo")
        (made / "julia" / f"{name}.jl").write_text(_julia(name, family), "utf-8")
        kernel += f"def {family.adapter}_rust(*state): return answer({family.split})\n"
    write_kernel(made, kernel)
    return made


def _seen(
    root: Path, owner: str, answers: dict[str, str]
) -> dict[str, dict[str, object]]:
    """Return what every adapter of ``owner`` makes of the answers named for it."""
    calls = {}
    for name, family in FAMILIES.items():
        module = f"experimental.accelerators.upde._{name}_{owner}"
        given = {
            k: (" " if owner != "mojo" else "\n").join(v)
            for k, v in _answers(family).items()
        }
        for kind, answer in (given | answers).items():
            calls[name, kind] = Call(
                answer, f"{module}:{family.adapter}_{owner}", family.arguments
            )
    results = dict(zip(calls, outcomes(root, list(calls.values())), strict=True))
    return {
        name: {kind: value for (which, kind), value in results.items() if which == name}
        for name in FAMILIES
    }


def _flat(value: object) -> list[float]:
    """Return all numbers of a result, which may be a pair of nested lists."""
    if isinstance(value, list):
        return [number for item in value for number in _flat(item)]
    assert isinstance(value, float), value
    return [value]


@unix_files
def test_go_adapters(root: Path) -> None:
    for name, seen in _seen(root, "go", {"refusal": "refusal"}).items():
        family = FAMILIES[name]
        assert _flat(seen["right"]) == family.right
        assert seen["refusal"] == f"Go {family.symbol} rc=7"
        assert "2*pi" in str(seen["outside"]), name
        assert "finite" in str(seen["infinite"]), name


@unix_files
def test_mojo_adapters(root: Path) -> None:
    more = {"refusal": "refusal", "blank": "0.5\n\n0.25\n", "word": "none"}
    for name, seen in _seen(root, "mojo", more).items():
        family = FAMILIES[name]
        returned = f"Mojo {family.label} returned"
        expected = len(family.right)
        assert _flat(seen["right"]) == family.right
        assert seen["refusal"] == f"Mojo {name} exit 1: no memory"
        assert seen["short"] == f"{returned} {expected - 1} lines, expected {expected}"
        assert seen["word"] == f"{returned} 1 lines, expected {expected}"
        assert str(seen["blank"]).startswith((f"{returned} 3 lines", "Mojo STEP"))
        assert "2*pi" in str(seen["outside"]), name
        assert "finite" in str(seen["infinite"]), name


@pytest.mark.skipif("julia" not in AVAILABLE_BACKENDS, reason="Julia is not available")
def test_julia_adapters(root: Path) -> None:
    for name, seen in _seen(root, "julia", {}).items():
        assert _flat(seen["right"]) == FAMILIES[name].right
        assert "2*pi" in str(seen["outside"]), name
        assert "finite" in str(seen["infinite"]), name
        assert isinstance(seen["short"], str), name


@unix_files
def test_engines_over_the_kernel(root: Path) -> None:
    """The engine checks the kernel's numbers; all but one keep the kernel's error."""
    engines = {name: family for name, family in FAMILIES.items() if family.engine}
    calls = {
        (name, kind): Call(
            " ".join(answer),
            f"upde.{name}:{family.engine}",
            family.method,
            geometry=family.geometry,
        )
        for name, family in engines.items()
        for kind, answer in (_answers(family) | {"refusal": ["refusal"]}).items()
    }
    seen = dict(zip(calls, outcomes(root, list(calls.values())), strict=True))
    for name, family in engines.items():
        assert _flat(seen[name, "right"]) == family.right
        if name == "simplicial":  # this engine computes with NumPy instead
            assert _flat(seen[name, "refusal"]) == pytest.approx(
                [0.101, 0.201], abs=1e-3
            )
        else:
            assert seen[name, "refusal"] == "no memory", name
        assert "2*pi" in str(seen[name, "outside"]), name
        assert "finite" in str(seen[name, "infinite"]), name
        assert isinstance(seen[name, "short"], str), name
