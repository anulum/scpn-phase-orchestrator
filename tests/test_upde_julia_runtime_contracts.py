# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — UPDE Julia runtime contracts

"""UPDE optional Julia backend runtime-availability contracts."""

from __future__ import annotations

import importlib
import importlib.util

import pytest

from scpn_phase_orchestrator.upde import hypergraph
from scpn_phase_orchestrator.upde._julia_runtime import require_juliacall_main


@pytest.mark.native_runtime
def test_runtime_probe_returns_complete_juliacall_module() -> None:
    """The probe returns the live ``juliacall`` module, or refuses when absent.

    With ``juliacall`` installed the result is the imported module itself and
    its ``Main`` evaluates Julia code; without it the probe raises
    ``ImportError``. Both branches use the real installation.
    """
    if importlib.util.find_spec("juliacall") is None:
        with pytest.raises(ImportError):
            require_juliacall_main()
        return

    juliacall = require_juliacall_main()

    assert juliacall is importlib.import_module("juliacall")
    assert juliacall.Main.seval("sum(1:10)") == 55


def test_hypergraph_backend_status_resolves_on_first_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reading the status attributes resolves every loader, fastest first.

    ``ACTIVE_BACKEND`` and ``AVAILABLE_BACKENDS`` are published lazily through
    the module ``__getattr__``. The first read after the cached values are
    cleared resolves the loaders, ends the list with the Python fallback and
    caches the result in the module.
    """
    monkeypatch.delattr(hypergraph, "ACTIVE_BACKEND", raising=False)
    monkeypatch.delattr(hypergraph, "AVAILABLE_BACKENDS", raising=False)
    active = hypergraph.ACTIVE_BACKEND
    available = hypergraph.AVAILABLE_BACKENDS
    assert available[-1] == "python"
    assert active == available[0]
    assert vars(hypergraph)["ACTIVE_BACKEND"] == active
