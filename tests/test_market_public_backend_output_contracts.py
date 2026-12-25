# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# (C) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# (C) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator - market public backend output contracts

"""Public dispatcher contracts for market accelerator backend outputs."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.upde import market as market_mod
from scpn_phase_orchestrator.upde.market import market_order_parameter

FloatArray: TypeAlias = NDArray[np.float64]
MarketOrderFn: TypeAlias = Callable[[FloatArray, int, int], FloatArray]
MarketPLVFn: TypeAlias = Callable[[FloatArray, int, int, int], FloatArray]


def test_public_dispatch_falls_back_to_python_after_loader_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fall through to the Python floor when optional backend loading fails."""

    def fail_loader() -> tuple[MarketOrderFn, MarketPLVFn]:
        """Raise the optional-backend unavailability signal."""
        raise ImportError("compiled market backend unavailable")

    monkeypatch.setattr(market_mod, "ACTIVE_BACKEND", "rust")
    monkeypatch.setattr(market_mod, "AVAILABLE_BACKENDS", ["python"])
    monkeypatch.setattr(market_mod, "_LOADERS", {"rust": fail_loader})
    monkeypatch.setattr(market_mod, "_BACKEND_CACHE", {})

    result = market_order_parameter(np.zeros((2, 2), dtype=np.float64))

    np.testing.assert_allclose(result, np.ones(2, dtype=np.float64))
