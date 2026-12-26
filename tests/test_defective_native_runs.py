# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests of native accelerators that fail during a run

"""A native owner that fails while it computes never decides what a caller gets.

``backend="auto"`` then takes the NumPy reference, and a named owner raises the
documented ``RuntimeError``. Every native file here notes its call and fails.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import pytest

from scpn_phase_orchestrator.experimental.accelerators._go_runtime import (
    require_go_success,
)
from scpn_phase_orchestrator.experimental.accelerators._native_run import (
    NativeRunError,
)
from scpn_phase_orchestrator.monitor.winding import AVAILABLE_BACKENDS
from tests.defective_native import (
    SOURCE,
    Call,
    checkout_with_own_native_files,
    outcomes,
    unix_files,
    write_kernel,
    write_library,
)

PHASES: list[object] = [0.1, 0.4, 0.9, 1.6]
SERIES: list[object] = [0.1, 0.9, 0.3, 0.7, 0.2, 0.8, 0.5, 0.6]
PATH: list[object] = [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0], [0.5, -0.5], [0.0, -1.0]]
PAIR: list[object] = [0.1, 0.4]
NONE: list[object] = [[0.0, 0.0], [0.0, 0.0]]
COUPLED: list[object] = [[0.0, 0.5], [0.5, 0.0]]


class Measure(NamedTuple):
    """One public function and the native functions behind it."""

    function: str  # ``package.module:name`` below ``scpn_phase_orchestrator``
    arguments: list[object]
    stem: str  # of the native files
    symbol: str  # of the Go function, empty if that returns no error code
    julia: str  # ``Module.function``
    label: str = ""  # in the error of a named owner; without it none can be named
    geometry: list[object] = []


MEASURES = [
    Measure(
        "monitor.winding:winding_numbers",
        [PATH],
        "winding",
        "WindingNumbers",
        "WindingJL.winding_numbers",
        "winding",
    ),
    Measure(
        "monitor.npe:phase_distance_matrix",
        [PHASES],
        "npe",
        "PhaseDistanceMatrix",
        "NPE.phase_distance_matrix",
        "NPE",
    ),
    Measure(
        "monitor.npe:compute_npe",
        [PHASES],
        "npe",
        "ComputeNPE",
        "NPE.compute_npe",
        "NPE",
    ),
    Measure(
        "monitor.recurrence:recurrence_matrix",
        [PATH, 0.8],
        "recurrence",
        "RecurrenceMatrix",
        "RecurrenceJL.recurrence_matrix",
        "recurrence",
    ),
    Measure(
        "monitor.recurrence:cross_recurrence_matrix",
        [PATH, PATH[::-1], 0.8],
        "recurrence",
        "CrossRecurrenceMatrix",
        "RecurrenceJL.cross_recurrence_matrix",
        "recurrence",
    ),
    Measure(
        "monitor.dimension:correlation_integral",
        [PATH, [0.5, 1.0]],
        "dimension",
        "CorrelationIntegral",
        "DimensionJL.correlation_integral",
        "dimension",
    ),
    Measure(
        "monitor.dimension:kaplan_yorke_dimension",
        [[0.5, 0.1, -0.2, -0.5]],
        "dimension",
        "KaplanYorkeDimension",
        "DimensionJL.kaplan_yorke_dimension",
        "dimension",
    ),
    Measure(
        "monitor.itpc:compute_itpc",
        [PATH],
        "itpc",
        "ComputeITPC",
        "ITPC.compute_itpc",
        "ITPC",
    ),
    Measure(
        "monitor.itpc:itpc_persistence",
        [PATH, [0, 1]],
        "itpc",
        "ITPCPersistence",
        "ITPC.itpc_persistence",
        "ITPC",
    ),
    Measure(
        "monitor.embedding:delay_embed",
        [SERIES, 1, 2],
        "embedding",
        "DelayEmbed",
        "EmbeddingJL.delay_embed",
        "embedding",
    ),
    Measure(
        "monitor.embedding:mutual_information",
        [SERIES, 1, 2],
        "embedding",
        "MutualInformation",
        "EmbeddingJL.mutual_information",
        "embedding",
    ),
    Measure(
        "monitor.embedding:nearest_neighbor_distances",
        [PATH],
        "embedding",
        "NearestNeighborDistances",
        "EmbeddingJL.nearest_neighbor_distances",
        "embedding",
    ),
    Measure(
        "monitor.entropy_prod:entropy_production_rate",
        [PAIR, PAIR, COUPLED, 0.5, 0.01],
        "entropy_prod",
        "EntropyProductionRate",
        "EntropyProd.entropy_production_rate",
        "entropy production",
    ),
    Measure(
        "monitor.transfer_entropy:phase_transfer_entropy",
        [SERIES, SERIES[::-1], 2],
        "transfer_entropy",
        "PhaseTransferEntropy",
        "TransferEntropy.phase_transfer_entropy",
        "transfer-entropy",
    ),
    Measure(
        "monitor.transfer_entropy:transfer_entropy_matrix",
        [[SERIES, SERIES[::-1]], 2],
        "transfer_entropy",
        "TransferEntropyMatrix",
        "TransferEntropy.transfer_entropy_matrix",
        "transfer-entropy",
    ),
    Measure(
        "monitor.lyapunov:lyapunov_spectrum",
        [PAIR, PAIR, COUPLED, NONE, 0.01, 10, 2],
        "lyapunov",
        "LyapunovSpectrum",
        "LyapunovSpectrum.lyapunov_spectrum",
        "Lyapunov",
    ),
    Measure(
        "monitor.opt_entropy:ordinal_pattern_sequence",
        [SERIES, 3, 1],
        "opt_entropy",
        "OrdinalPatternSequence",
        "OptEntropy.ordinal_pattern_sequence",
        "ordinal-entropy",
    ),
    Measure(
        "monitor.opt_entropy:transition_entropy",
        [SERIES, 3, 1],
        "opt_entropy",
        "TransitionEntropy",
        "OptEntropy.transition_entropy",
        "ordinal-entropy",
    ),
    Measure(
        "monitor.poincare:poincare_section",
        [PATH, [1.0, 0.0], 0.25],
        "poincare",
        "",
        "PoincareJL.poincare_section",
        "Poincaré",
    ),
    Measure(
        "monitor.poincare:phase_poincare",
        [[[6.0, 0.1], [6.5, 0.2], [7.0, 0.3]]],
        "poincare",
        "",
        "PoincareJL.phase_poincare",
        "Poincaré",
    ),
    Measure(
        "monitor.pid:redundancy",
        [[PHASES, PHASES[::-1]], [0, 1], [2, 3], 4],
        "pid",
        "PidDecomposition",
        "PidJL.pid_decomposition",
    ),
    Measure(
        "monitor.psychedelic:entropy_from_phases",
        [PHASES, 4],
        "psychedelic",
        "EntropyFromPhases",
        "PsychedelicJL.entropy_from_phases",
    ),
    Measure(
        "coupling.spectral:spectral_eig",
        [COUPLED],
        "spectral",
        "SpectralEig",
        "SpectralJL.spectral_eig",
    ),
    Measure(
        "upde.simplicial:SimplicialEngine.run",
        [PAIR, PAIR, COUPLED, 0.0, 0.0, NONE, 2],
        "simplicial",
        "SimplicialRun",
        "SimplicialJL.simplicial_run",
        geometry=[2, 0.01],
    ),
]


def _checkout(folder: Path, owner: str) -> Path:
    """Return a checkout that holds the failing files of ``owner`` and no other owner.

    Without a kernel and, for another owner, without Julia, ``owner`` is the one
    that ``backend="auto"`` takes. A file writes to the path in ``ANSWER`` before it
    fails, so that a test can tell a failed call from a file that was never called.
    """
    folder.mkdir()
    root = checkout_with_own_native_files(folder)
    write_kernel(root, "")
    if owner != "julia":
        (root / "src" / "juliacall.py").write_text("raise ImportError\n", "utf-8")
    for stem in {measure.stem for measure in MEASURES}:
        own = [measure for measure in MEASURES if measure.stem == stem]
        if owner == "go":
            source = "#include <stdio.h>\n#include <stdlib.h>\n" + "".join(
                f"int {measure.symbol}(void) {{\n"
                '  fclose(fopen(getenv("ANSWER"), "w"));\n  return 7;\n}\n'
                for measure in own
                if measure.symbol
            )
            write_library(root / "go" / f"lib{stem}.so", source)
        elif owner == "mojo":
            program = root / "mojo" / f"{stem}_mojo"
            program.write_text(
                '#!/bin/sh\n: > "$ANSWER"\necho "no memory" >&2\nexit 1\n', "utf-8"
            )
            program.chmod(0o755)
        elif owner == "julia":
            module = own[0].julia.partition(".")[0]
            functions = "".join(
                f"{measure.julia.partition('.')[2]}(state...) = "
                '(touch(ENV["ANSWER"]); error("no memory"))\n'
                for measure in own
            )
            source = f"module {module}\n{functions}end\n"
            (root / "julia" / f"{stem}.jl").write_text(source, "utf-8")
    return root


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Return what every measure answers in a checkout without native files."""
    folder = tmp_path_factory.mktemp("reference")
    calls = [Call("", m.function, m.arguments, {}, m.geometry) for m in MEASURES]
    answers = outcomes(_checkout(folder / "none", "none"), calls)
    return dict(zip([m.function for m in MEASURES], answers, strict=True))


@unix_files
@pytest.mark.parametrize(
    "owner",
    [
        "go",
        "mojo",
        pytest.param(
            "julia",
            marks=pytest.mark.skipif(
                "julia" not in AVAILABLE_BACKENDS, reason="Julia is not available"
            ),
        ),
    ],
)
def test_a_failed_run_is_replaced_or_named(
    tmp_path: Path, owner: str, reference: dict[str, object]
) -> None:
    measures = [m for m in MEASURES if m.symbol or owner != "go"]
    named = [m for m in measures if m.label]
    calls = [
        *(Call("", m.function, m.arguments, {}, m.geometry) for m in measures),
        *(Call("", m.function, m.arguments, {"backend": owner}) for m in named),
    ]
    notes = [tmp_path / f"{place}-called" for place in range(len(calls))]

    answers = outcomes(
        _checkout(tmp_path / "checkout", owner),
        [c._replace(answer=str(note)) for c, note in zip(calls, notes, strict=True)],
    )

    assert [
        c.function for c, n in zip(calls, notes, strict=True) if not n.exists()
    ] == []
    assert not [name for name, answer in reference.items() if isinstance(answer, str)]
    assert answers == [
        *(reference[m.function] for m in measures),
        *(f"{m.label} backend {owner!r} failed" for m in named),
    ]


@pytest.mark.parametrize("kind", [RuntimeError, ValueError])
def test_the_error_is_a_failure_and_a_refusal(kind: type[Exception]) -> None:
    """The error code does not say which of the two it was."""
    require_go_success(0, "WindingNumbers")

    with pytest.raises(kind, match="^Go WindingNumbers rc=7$") as refusal:
        require_go_success(7, "WindingNumbers")

    assert refusal.type is NativeRunError


def test_a_scratch_checkout_asks_juliapkg_for_nothing(tmp_path: Path) -> None:
    """A new file of requirements would make it resolve the shared project again."""
    package = checkout_with_own_native_files(tmp_path) / "src" / SOURCE.name

    assert (SOURCE / "juliapkg.json").is_file()
    assert (package / "py.typed").is_file()
    assert not (package / "juliapkg.json").exists()
