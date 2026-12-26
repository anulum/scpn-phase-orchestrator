# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Which owner serves a call, by what is installed

"""Every module refuses an answer of the kernel that cannot be right.

The kernel of a scratch checkout is a Python file whose functions return what the
variable ``ANSWER`` says, so it can answer with any type and shape.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import pytest

from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    kernel_names,
    outcomes,
    write_kernel,
)


class Problem(NamedTuple):
    """A call, and how it refuses every wrong answer of the kernel."""

    function: str
    arguments: list[object]
    refusals: dict[str, str]  # an answer as Python source, and the text after ``name``
    name: str
    geometry: tuple[object, ...] = ()


NOTHING = "[0.0, 0.0, 0.0]"
PHASES: list[object] = [[0.0, 0.5], [0.0, 0.5]]
SQUARE: list[object] = [[0.0, 0.4], [0.4, 0.0]]
SIGNAL: list[object] = [0.1, 0.9, 0.4, 1.3, 0.2, 0.8, 1.1, 0.3]
TURNS: list[object] = [[0.0, 0.0], [2.5, 1.0], [5.0, 2.0], [7.5, 3.0]]
PROBLEMS = [
    Problem(
        "monitor.dimension:correlation_integral",
        [[[0.0], [1.0], [2.0]], [0.5, 1.5]],
        {
            "[0.5]": "shape (1,) does not match (2,)",
            "[0.5, nan]": "must contain only finite values",
            "[0.5, 1.1]": "must lie in [0, 1]",
            "[0.5, 0.4]": "must be monotonic in epsilon",
            "[True, False]": "must not contain boolean values",
            "mixed([0.5, True])": "must not contain boolean values",
            "mixed(['0.0', '0.5'])": "must not contain numeric-string aliases",
            "[0.5 + 1j, 0.75]": "must contain real values",
        },
        "correlation integral output",
    ),
    Problem(
        "monitor.dimension:kaplan_yorke_dimension",
        [[0.5, -1.0, -2.0]],
        {
            "-0.1": "must be finite and non-negative, got -0.1",
            "nan": "must be finite and non-negative, got nan",
            "inf": "must be finite and non-negative, got inf",
            "4.0": "must not exceed spectrum length",
            "True": "must not be a boolean value",
            "bool_(True)": "must not be a boolean value",
            "1.0 + 0.1j": "must be real-valued",
        },
        "kaplan_yorke_dimension",
    ),
    Problem(
        "monitor.itpc:compute_itpc",
        [PHASES],
        {
            "[0.5]": "shape (1,) does not match (2,)",
            "[0.5, nan]": "must contain only finite values",
            "[0.5, 1.1]": "must lie in [0, 1]",
            "[-0.1, 0.5]": "must lie in [0, 1]",
            "[0.5, 0.5 + 0.25j]": "must contain real values",
            "[True, False]": "must not contain boolean values",
            "mixed([0.5, True])": "must not contain boolean values",
            "mixed(['not-a-float'])": "must be numeric",
            "array(['0.5', '0.5'])": "must not contain numeric-string aliases",
            "mixed([0.5, '0.5'])": "must not contain numeric-string aliases",
        },
        "ITPC output",
    ),
    Problem(
        "monitor.itpc:itpc_persistence",
        [PHASES, [0, 1]],
        {
            "-0.1": "must lie in [0, 1]",
            "1.1": "must lie in [0, 1]",
            "nan": "must be finite",
            "inf": "must be finite",
            "[0.5]": "must be scalar",
            "True": "must not contain boolean values",
            "bool_(True)": "must not contain boolean values",
            "0.5 + 0j": "must contain real values",
            "mixed('not-a-float')": "must be numeric",
            "'0.5'": "must not contain numeric-string aliases",
            "mixed('0.5')": "must not contain numeric-string aliases",
        },
        "ITPC persistence output",
    ),
    Problem(
        "monitor.lyapunov:lyapunov_spectrum",
        [[0.0, 0.1], [1.0, 1.0], SQUARE, [[0.0, 0.0], [0.0, 0.0]], 0.01, 2, 1],
        {
            "['bad', 'payload']": "output must be numeric",
            "[True, False]": "output must not contain boolean values",
            "['1.0', '0.0']": "output must contain only real numbers",
            "[1.0 + 0j, 0.0]": "output must be real-valued",
            "[0.0, -0.1, -0.2]": "shape (3,) must be (2,)",
            "[0.0, nan]": "output must contain only finite values",
            "[-0.5, 0.25]": "output must be sorted descending",
        },
        "Lyapunov spectrum",
    ),
    Problem(
        "monitor.npe:phase_distance_matrix",
        [[0.0, 3.1]],
        {
            NOTHING: "shape (3,) does not match (2, 2)",
            "[[0.0, nan], [nan, 0.0]]": "must contain only finite values",
            "[[0.0, 4.0], [4.0, 0.0]]": "entries must lie in [0, pi]",
            "[[0.0, 0.1], [0.2, 0.0]]": "must be symmetric",
            "[[0.1, 0.2], [0.2, 0.0]]": "diagonal must be zero",
            "[[False, True], [True, False]]": "must not contain boolean values",
            "mixed([[0.0, True], [1.0, 0.0]])": "must not contain boolean values",
            "[['0.0', '3.1'], ['3.1', '0.0']]": "must not contain numeric-string "
            "aliases",
            "mixed([[0.0, 1j], [1j, 0.0]])": "must contain real values",
            "[['no', 'number'], ['at', 'all']]": "must be numeric",
        },
        "phase distance matrix",
    ),
    Problem(
        "monitor.npe:compute_npe",
        [[0.0, 0.5, 1.5]],
        {
            "-0.1": "must lie in [0, 1], got -0.1",
            "1.1": "must lie in [0, 1], got 1.1",
            "nan": "must be finite, got nan",
            "inf": "must be finite, got inf",
            "True": "must be a finite real scalar in [0, 1], got True",
        },
        "NPE",
    ),
    Problem(
        "monitor.transfer_entropy:phase_transfer_entropy",
        [SIGNAL, SIGNAL[::-1], 8],
        {
            "-0.1": "must be finite and non-negative, got -0.1",
            "nan": "must be finite and non-negative, got nan",
            "inf": "must be finite and non-negative, got inf",
            "True": "must not be a boolean value",
            "bool_(True)": "must not be a boolean value",
            "3.1": "must not exceed log(n_bins)",
        },
        "backend transfer entropy",
    ),
    Problem(
        "monitor.transfer_entropy:transfer_entropy_matrix",
        [[SIGNAL, SIGNAL[::-1]], 8],
        {
            NOTHING: "size must match oscillator count squared",
            "[[0.0, -1.0], [0.0, 0.0]]": "must be non-negative",
            "[[0.0, nan], [0.0, 0.0]]": "must contain only finite values",
            "[[0.0, 3.1], [0.0, 0.0]]": "entries must not exceed log(n_bins)",
            "[[1.0, 0.0], [0.0, 1.0]]": "diagonal must be zero",
            "[[False, True], [False, False]]": "must not contain boolean values",
            "mixed([[0.0, True], [0.0, 0.0]])": "must not contain boolean values",
            "[['0.0', '0.1'], ['0.2', '0.0']]": "must not contain numeric-string "
            "aliases",
        },
        "transfer entropy matrix",
    ),
    Problem(
        "monitor.winding:winding_numbers",
        [TURNS],
        {
            "[1]": "shape (1,) must be (2,)",
            "[1.5, -1.0]": "must contain integer values",
            "[1.0, nan]": "must contain only finite values",
            "[2, 0]": "diverged from exact winding reference",
            "[100, 0]": "exceeds wrapped-increment bound",
            "[True, False]": "must not contain boolean values",
            "mixed([1, False])": "must not contain boolean values",
            "mixed(['0', '-1'])": "must not contain numeric-string aliases",
            "mixed([1j, -1.0])": "must be real-valued",
            "[1j, -1.0]": "must be real-valued",
        },
        "backend winding output",
    ),
    Problem(
        "upde.envelope:extract_envelope",
        [[1.0, 2.0, 3.0], 2],
        {
            "[0.5, -0.1, 0.7]": "values must be non-negative",
            "[0.5, 0.7]": "must contain 3 values",
        },
        "envelope",
    ),
    Problem(
        "upde.envelope:envelope_modulation_depth",
        [[0.5, 0.6, 0.7]],
        {"1.5": "must lie in [0, 1]"},
        "modulation depth",
    ),
    Problem(
        "upde.swarmalator:SwarmalatorEngine.step",
        [[[0.0, 0.5], [1.0, -0.25]], [0.2, 0.4], [0.1, -0.2]],
        {
            "([0.0, 0.5, 1.0, 0.0], [0.1, 6.3])": "phases must be in [0, 2*pi)",
        },
        "backend output",
        (2, 2, 0.01),
    ),
]
KERNEL = """import os

from numpy import array, bool_, inf, nan


def mixed(values):
    return array(values, object)


def answer(*problem, **options):
    given = eval(os.environ["ANSWER"])
    return array(given) if isinstance(given, list) else given


class Stepper:
    def __init__(self, *geometry):
        pass

    step = answer


"""


@pytest.mark.parametrize(
    "problem", PROBLEMS, ids=lambda problem: problem.function.partition(":")[2]
)
def test_a_wrong_answer_of_the_kernel_is_refused(
    problem: Problem, tmp_path: Path
) -> None:
    """The caller learns what is wrong, whatever type or shape the kernel returns."""
    root = checkout_with_own_native_files(tmp_path)
    functions, classes = kernel_names()
    names = [f"{name} = answer\n" for name in functions]
    names += [f"{name} = Stepper\n" for name in classes]
    write_kernel(root, KERNEL + "".join(names))
    owner = {"ACTIVE_BACKEND": "rust", "AVAILABLE_BACKENDS": ["rust", "python"]}

    seen = outcomes(
        root,
        [
            Call(
                answer, problem.function, problem.arguments, {}, problem.geometry, owner
            )
            for answer in problem.refusals
        ],
    )

    expected = [f"{problem.name} {refusal}" for refusal in problem.refusals.values()]
    assert seen == expected
