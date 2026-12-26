# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — direct experimental Julia runtime contracts

"""Direct experimental Julia bridge runtime-availability contracts."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from typing import Any

import pytest


@pytest.mark.native_runtime
def test_direct_runtime_probe_returns_main_symbol() -> None:
    """The probe returns the live ``juliacall.Main``, or refuses when absent.

    With ``juliacall`` installed the returned object is the runtime's own
    ``Main`` and evaluates Julia code; without it the probe raises
    ``ImportError``. Both branches use the real installation.
    """
    runtime_module = importlib.import_module(
        "scpn_phase_orchestrator.experimental.accelerators._julia_runtime"
    )
    probe_raw = runtime_module.require_julia_main
    assert callable(probe_raw)
    probe: Callable[[], Any] = probe_raw
    if importlib.util.find_spec("juliacall") is None:
        with pytest.raises(ImportError):
            probe()
        return

    main = probe()

    assert main is importlib.import_module("juliacall").Main
    assert main.seval("sum(1:10)") == 55
