# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — monitor/coupling Julia runtime contracts

"""Regression tests for monitor and coupling optional Julia runtime probes."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from types import ModuleType
from typing import Any, cast

import pytest

from scpn_phase_orchestrator.coupling._julia_runtime import (
    require_juliacall_main as require_coupling_juliacall_main,
)
from scpn_phase_orchestrator.monitor._julia_runtime import (
    require_juliacall_main as require_monitor_juliacall_main,
)

RuntimeProbe = Callable[[], ModuleType]


@pytest.mark.parametrize(
    ("probe_name", "probe"),
    (
        ("coupling", require_coupling_juliacall_main),
        ("monitor", require_monitor_juliacall_main),
    ),
)
@pytest.mark.native_runtime
def test_julia_runtime_probe_returns_complete_runtime(
    probe_name: str,
    probe: RuntimeProbe,
) -> None:
    """Probes return the live ``juliacall`` module, or refuse when it is absent.

    With ``juliacall`` installed the probe returns the imported module itself,
    whose ``Main`` evaluates Julia code; without it the probe raises
    ``ImportError``. Both branches use the real installation.
    """
    if importlib.util.find_spec("juliacall") is None:
        with pytest.raises(ImportError):
            probe()
        return

    runtime = cast(Any, probe())

    assert runtime is importlib.import_module("juliacall"), probe_name
    assert runtime.Main.seval("prod(1:5)") == 120
