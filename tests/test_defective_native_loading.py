# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests of native files that cannot be used at all

"""A native file that is missing, outdated or broken makes its owner unavailable.

The refusal names the file or what it lacks, so that the reader knows what to build.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scpn_phase_orchestrator.monitor.winding import AVAILABLE_BACKENDS
from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    unix_files,
    write_library,
)

ACCELERATORS = "experimental.accelerators"
PHASES: list[object] = [0.1, 0.2]
FLAT: list[object] = [0.0, 0.5, 0.5, 0.0]
IDENTITY: list[object] = [1.0, 0.0, 0.0, 1.0]
ATTENTION: list[object] = [FLAT, PHASES, *[IDENTITY] * 4, 2, 1, -1, 1.0, 0.5]


@unix_files
def test_files_of_an_older_interface_are_refused(tmp_path: Path) -> None:
    """Each was built before the function or protocol of version 2 existed."""
    root = checkout_with_own_native_files(tmp_path)
    write_library(root / "go" / "libattnres.so", "int AttnResModulate;\n")
    write_library(root / "go" / "libchimera.so", "int LocalOrderParameter;\n")
    program = root / "mojo" / "attnres_mojo"
    program.write_text("#!/bin/sh\necho 1\n", encoding="utf-8")
    program.chmod(0o755)
    square = [[0.0, 0.5], [0.5, 0.0]]

    assert outcomes(
        root,
        [
            Call(
                "",
                f"{ACCELERATORS}.coupling._attnres_go:attnres_modulate_go",
                ATTENTION,
            ),
            Call(
                "",
                f"{ACCELERATORS}.coupling._attnres_mojo:attnres_modulate_mojo",
                ATTENTION,
            ),
            Call(
                "",
                f"{ACCELERATORS}.monitor._chimera_go:local_order_parameter_go",
                [PHASES, FLAT, 2],
            ),
            Call(
                "",
                "monitor.chimera:local_order_parameter",
                [PHASES, square],
                {"backend": "go"},
            ),
        ],
    ) == [
        "Go AttnRes library lacks the dimension-aware V2 ABI; rebuild it",
        "Mojo AttnRes executable lacks the V2 dimension protocol; rebuild it",
        "libchimera.so lacks LocalOrderParameterV2; rebuild chimera.go",
        "chimera backend 'go' is unavailable",
    ]


@pytest.mark.skipif("julia" not in AVAILABLE_BACKENDS, reason="Julia is not available")
def test_julia_files_that_are_missing_or_broken_are_refused(tmp_path: Path) -> None:
    """A run that fails for another reason than its numbers keeps that reason."""
    root = checkout_with_own_native_files(tmp_path)
    (root / "julia" / "chimera.jl").write_text("module ChimeraJL\n", encoding="utf-8")
    (root / "julia" / "upde_engine.jl").write_text(
        'module UPDEEngineJL\nupde_run(state...) = error("no memory")\nend\n',
        encoding="utf-8",
    )
    run = [
        PHASES,
        [1.0, 1.0],
        FLAT,
        [0.0] * 4,
        0.0,
        0.0,
        0.01,
        1,
        "euler",
        1,
        1e-6,
        1e-3,
    ]

    no_envelope, no_index, broken, failed = outcomes(
        root,
        [
            Call(
                "",
                f"{ACCELERATORS}.upde._envelope_julia:extract_envelope_julia",
                [[1.0, 2.0, 3.0], 2],
            ),
            Call(
                "",
                f"{ACCELERATORS}.upde._pac_julia:modulation_index_julia",
                [[0.1, 0.2, 0.3, 0.4], [1.0] * 4, 4],
            ),
            Call(
                "",
                f"{ACCELERATORS}.monitor._chimera_julia:local_order_parameter_julia",
                [PHASES, FLAT, 2],
            ),
            Call("", f"{ACCELERATORS}.upde._engine_julia:upde_run_julia", run),
        ],
    )

    missing = f"julia side-file not found: {root / 'julia'}"
    assert no_envelope == f"{missing}/envelope.jl"
    assert no_index == f"{missing}/pac.jl"
    assert str(broken).startswith("Julia chimera source cannot load: ")
    assert failed == "Julia upde_run failed: no memory"
