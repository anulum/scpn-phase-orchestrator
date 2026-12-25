# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Choice of the fastest owner beside broken files

"""A broken native file must not stop the package while it picks its fastest owner.

Four modules time every owner they find on a small problem, two of them already when
they are imported. The library or the program of one owner may fail or print nonsense
at that moment; another owner, in the end NumPy, still has to serve the call.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.defective_native import (
    Call,
    checkout_with_own_native_files,
    outcomes,
    unix_files,
    write_library,
    write_program,
)

SYMBOLS = {
    "envelope": ("ExtractEnvelope", "EnvelopeModulationDepth"),
    "order_params": ("OrderParameter", "PLV", "LayerCoherence"),
    "pac": ("ModulationIndex", "PACMatrix"),
    "splitting": ("SplittingRun",),
}


@unix_files
@pytest.mark.parametrize("owner", ["go", "mojo"])
def test_another_owner_serves_the_calls(tmp_path: Path, owner: str) -> None:
    root = checkout_with_own_native_files(tmp_path)
    for family, symbols in SYMBOLS.items():
        if owner == "go":
            source = "\n".join(f"int {name}(void) {{ return 7; }}" for name in symbols)
            write_library(root / "go" / f"lib{family}.so", source)
        else:
            write_program(root / "mojo" / f"{family}_mojo")

    envelope, order, index, splitting = outcomes(
        root,
        [
            Call("none", "upde.envelope:extract_envelope", [[1.0, 2.0, 3.0], 2]),
            Call("none", "upde.order_params:compute_order_parameter", [[0.5, 0.5]]),
            Call("none", "upde.pac:modulation_index", [[0.5, 3.6], [1.0, 1.0], 2]),
            Call("none", "upde.splitting:splitting_backend", []),
        ],
    )

    assert envelope == pytest.approx([np.sqrt(2.5), np.sqrt(2.5), np.sqrt(6.5)])
    assert order == pytest.approx([1.0, 0.5])
    assert index == pytest.approx(0.0)
    assert splitting in {"rust", "julia", "python"}
