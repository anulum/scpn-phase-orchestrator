# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Julia modules that answer wrongly

"""Every Julia adapter refuses what a broken Julia module answers.

The modules stand together in one checkout and run in one interpreter, because
Julia takes much longer to start than a call takes.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from scpn_phase_orchestrator.monitor.winding import AVAILABLE_BACKENDS
from tests.defective_native import Call, checkout_with_own_native_files, outcomes

pytestmark = pytest.mark.skipif(
    "julia" not in AVAILABLE_BACKENDS, reason="Julia backend not available"
)

MODULES = {
    "winding": """module WindingJL
winding_numbers(phases, t, n) = fill(parse(Float64, ENV["ANSWER"]), n)
end
""",
    "npe": """module NPE
answer() = parse(Float64, ENV["ANSWER"])
distance(i, j) = i == j ? 0.0 : answer()
phase_distance_matrix(p) = distance.(eachindex(p), eachindex(p)')
compute_npe(p, max_radius) = answer()
end
""",
    "recurrence": """module RecurrenceJL
answer() = [UInt8(digit - '0') for digit in ENV["ANSWER"]]
recurrence_matrix(a, t, d, epsilon, angular) = answer()
cross_recurrence_matrix(a, b, t, d, epsilon, angular) = answer()
end
""",
    "dimension": """module DimensionJL
numbers() = [parse(Float64, number) for number in split(ENV["ANSWER"])]
correlation_integral(path, t, d, i, j, radii) = numbers()
kaplan_yorke_dimension(spectrum) = only(numbers())
end
""",
    "itpc": """module ITPC
numbers() = [parse(Float64, number) for number in split(ENV["ANSWER"])]
compute_itpc(phases, trials, points) = numbers()
itpc_persistence(phases, trials, points, pauses) = only(numbers())
end
""",
    "embedding": """module EmbeddingJL
numbers() = [parse(Float64, number) for number in split(ENV["ANSWER"])]
delay_embed(signal, delay, dimension) = numbers()
mutual_information(signal, lag, bins) = only(numbers())
nearest_neighbor_distances(states, n, dimension) =
    (numbers()[1:n], numbers()[(n + 1):end])
end
""",
    "entropy_prod": """module EntropyProd
entropy_production_rate(problem...) = parse(Float64, ENV["ANSWER"])
end
""",
    "te": """module TransferEntropy
numbers() = [parse(Float64, number) for number in split(ENV["ANSWER"])]
phase_transfer_entropy(source, target, bins) = only(numbers())
transfer_entropy_matrix(series, oscillators, n, bins) = numbers()
end
""",
    "twin_confidence": """module TwinConfidence
twin_divergence(tick...) =
    [parse(Float64, number) for number in split(ENV["ANSWER"])]
end
""",
    "envelope": """module EnvelopeJL
numbers() = [parse(Float64, number) for number in split(ENV["ANSWER"])]
extract_envelope(amplitudes, window) = numbers()
envelope_modulation_depth(envelope) = only(numbers())
end
""",
    "lyapunov": """module LyapunovSpectrum
lyapunov_spectrum(problem...) =
    [parse(Float64, number) for number in split(ENV["ANSWER"])]
end
""",
    "opt_entropy": """module OptEntropy
ordinal_pattern_sequence(series, dimension, delay) =
    [parse(Int64, number) for number in split(ENV["ANSWER"])]
transition_entropy(series, dimension, delay) = parse(Float64, ENV["ANSWER"])
end
""",
    "psychedelic": """module PsychedelicJL
function entropy_from_phases(phases, n_bins)
    ENV["ANSWER"] == "complex" ? 1.0 + 0.0im : parse(Float64, ENV["ANSWER"])
end
end
""",
}

# Modules whose file has another name than the adapter.
FILES = {"te": "transfer_entropy"}

# Adapters outside the package ``monitor``.
PACKAGES = {"envelope": "upde"}

# Two oscillators that turn once.
TURNS: list[object] = [
    turns * 2.0 * math.pi for turns in (0.0, 0.375, 0.75, 1.125) for _ in range(2)
]
PATH: list[object] = [0.0, 2.0]
OTHER_PATH: list[object] = [0.0, 3.0]
PHASES: list[object] = [0.0, 0.25, 0.5, 0.75]
RISING: list[object] = [0.0, 1.0, 2.0, 3.0]
CONSTANT: list[object] = [1.0, 1.0, 1.0, 1.0]
NO_COUPLING: list[object] = [[0.0, 0.0], [0.0, 0.0]]

# Family, function, arguments, a right answer, and refusals by answer.
CASES: list[tuple[str, str, list[object], str, dict[str, str]]] = [
    (
        "winding",
        "winding_numbers",
        [TURNS, 4, 2],
        "1",
        {"0": "exact winding reference", "0.5": "integer values"},
    ),
    (
        "npe",
        "phase_distance_matrix",
        [[0.0, 1.0]],
        "1",
        {"0.25": "exact circular phase distances"},
    ),
    ("npe", "compute_npe", [[0.0, 1.0], math.pi], "0", {"0.75": "exact NPE"}),
    (
        "recurrence",
        "recurrence_matrix",
        [PATH, 2, 1, 0.5, False],
        "1001",
        {"1101": "symmetric", "1111": "exact recurrence threshold"},
    ),
    (
        "recurrence",
        "cross_recurrence_matrix",
        [PATH, OTHER_PATH, 2, 1, 0.5, False],
        "1000",
        {"1200": "0/1", "1101": "exact recurrence threshold"},
    ),
    (
        "dimension",
        "correlation_integral",
        [[0.0, 0.05], 2, 1, [0], [1], [0.1, 0.2]],
        "1 1",
        {"0.4 0.3": "non-decreasing", "0 1": "exact reference", "1": "length 1"},
    ),
    (
        "dimension",
        "kaplan_yorke_dimension",
        [[0.5, 0.1, -0.2, -0.5]],
        "3.8",
        {"1": "exact reference", "5": "[0, spectrum length]"},
    ),
    (
        "itpc",
        "compute_itpc",
        [[0.0, 0.0, 0.0, 0.0], 2, 2],
        "1 1",
        {"0 0": "exact reference", "1 nan": "finite", "1": "does not match (2,)"},
    ),
    (
        "itpc",
        "itpc_persistence",
        [[0.0, 0.0, 0.0, 0.0], 2, 2, [0, 1]],
        "1",
        {"0": "exact reference", "1.25": "[0, 1]"},
    ),
    (
        "embedding",
        "delay_embed",
        [[0.0, 1.0, 2.0], 1, 2],
        "0 1 1 2",
        {"0 1 1 3": "exact indexing", "0 1": "does not match (2, 2)"},
    ),
    (
        "embedding",
        "mutual_information",
        [[0.0, 1.0, 2.0], 1, 2],
        "0.5",
        {"-1": "non-negative"},
    ),
    (
        "embedding",
        "nearest_neighbor_distances",
        [[0.0, 2.0, 5.0], 3, 1],
        "2 2 3 1 0 1",
        {"2 2 3 1.5 0 1": "integral", "2 2 3 1 1 1": "point to self"},
    ),
    (
        "entropy_prod",
        "entropy_production_rate",
        [[0.0, 1.0], [0.1, 0.2], NO_COUPLING, 0.5, 0.01],
        "0.5",
        {"-0.01": "non-negative", "nan": "finite"},
    ),
    (
        "te",
        "phase_te",
        [CONSTANT, CONSTANT, 2],
        "0",
        {"0.1": "exact transfer-entropy reference", "2": "log(n_bins)"},
    ),
    (
        "te",
        "te_matrix",
        [[*CONSTANT, *CONSTANT], 2, 4, 2],
        "0 0 0 0",
        {
            "0 0.1 0 0": "exact transfer-entropy reference",
            "0.1 0 0 0": "diagonal must be zero",
            "0 0": "size 2 does not match 4",
        },
    ),
    (
        "twin_confidence",
        "twin_divergence",
        [[0.1, 0.2], [0.3, 0.4], [0.5], [0.6], 2, 1, 8],
        "0.1 0.2",
        {
            "0.1": "is not (2,)",
            "0.1 nan": "finite",
            "0.9 0.1": "outside [0, ln 2]",
            "0.1 1.5": "outside [0, 1]",
        },
    ),
    (
        "envelope",
        "extract_envelope",
        [[1.0, 2.0, 3.0], 2],
        "1 2 3",
        {"1 2": "must contain 3 values", "1 -2 3": "non-negative"},
    ),
    (
        "envelope",
        "envelope_modulation_depth",
        [[1.0, 2.0, 3.0]],
        "0.5",
        {"1.5": "must lie in [0, 1]", "nan": "finite"},
    ),
    (
        "lyapunov",
        "lyapunov_spectrum",
        [[0.0, 0.1], [1.0, 1.0], NO_COUPLING, NO_COUPLING, 0.01, 10, 2, 0.0, 0.0],
        "0.1 -0.2",
        {"0.1 0.2": "sorted descending", "0.1": "does not match (2,)"},
    ),
    (
        "opt_entropy",
        "ordinal_pattern_sequence",
        [RISING, 3, 1],
        "0 0",
        {"0 1": "exact reference", "0 6": "[0, 5]", "0": "does not match 2"},
    ),
    (
        "opt_entropy",
        "transition_entropy",
        [RISING, 3, 1],
        "0",
        {"0.5": "exact reference", "1.5": "[0, 1]"},
    ),
    (
        "psychedelic",
        "entropy_from_phases",
        [PHASES, 4],
        "0.5",
        {"2.0": "[0, log(n_bins)]", "complex": "real-valued"},
    ),
]


@pytest.fixture(scope="module")
def observed(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, str], object]:
    """Run all calls once; return what each function made of each answer."""
    root = checkout_with_own_native_files(tmp_path_factory.mktemp("julia"))
    for family, source in MODULES.items():
        (root / "julia" / f"{FILES.get(family, family)}.jl").write_text(
            source, encoding="utf-8"
        )
    calls = {
        (name, answer): Call(
            answer,
            f"experimental.accelerators.{PACKAGES.get(family, 'monitor')}"
            f"._{family}_julia:{name}_julia",
            arguments,
        )
        for family, name, arguments, right, refusals in CASES
        for answer in (right, *refusals)
    }
    return dict(zip(calls, outcomes(root, list(calls.values())), strict=True))


@pytest.mark.parametrize(
    ("name", "right", "refusals"),
    [
        pytest.param(name, right, refusals, id=name)
        for _, name, _, right, refusals in CASES
    ],
)
def test_adapter_refuses_what_a_broken_module_answers(
    observed: dict[tuple[str, str], object],
    name: str,
    right: str,
    refusals: dict[str, str],
) -> None:
    assert not isinstance(observed[name, right], str)
    for answer, refusal in refusals.items():
        assert refusal in str(observed[name, answer])


def test_only_a_singular_system_is_the_refusal_of_the_koopman_solve(
    tmp_path: Path,
) -> None:
    """Another error of Julia is a failed run, and an error of Python stays itself."""
    root = checkout_with_own_native_files(tmp_path)
    (root / "julia" / "koopman_edmd.jl").write_text(
        """module KoopmanEdmd
using LinearAlgebra: SingularException
using Main.PythonCall
function koopman_edmd_solve(state...)
    ENV["ANSWER"] == "singular" && throw(SingularException(3))
    ENV["ANSWER"] == "shapes" && throw(DimensionMismatch("A has 3 columns"))
    ENV["ANSWER"] == "python" &&
        throw(PyException(pybuiltins.RuntimeError("SingularException(3)")))
    return fill(0.5, 1, 1), fill(0.25, 1, 1), fill(2.0, 1, 1)
end
end
""",
        encoding="utf-8",
    )
    function = "experimental.accelerators.monitor._koopman_edmd_julia"
    snapshots: list[object] = [[[1.0], [2.0]], [[0.0], [1.0]], [[0.5], [1.25]]]

    answers = outcomes(
        root,
        [
            Call(
                answer,
                f"{function}:koopman_edmd_solve_julia",
                [*snapshots, [[2.0], [4.0]], 0.0],
            )
            for answer in ("solved", "singular", "shapes", "python")
        ],
    )

    assert answers == [
        [[[0.5]], [[0.25]], [[2.0]]],
        "singular system in Koopman EDMD solve",
        "Julia koopman_edmd_solve failed: DimensionMismatch: A has 3 columns",
        "SingularException(3)",
    ]
