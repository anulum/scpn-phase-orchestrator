# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# (C) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# (C) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator - PAC public backend output contracts

"""Public dispatcher contracts for phase-amplitude-coupling backend outputs."""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.upde import pac as pac_mod

FloatArray: TypeAlias = NDArray[np.float64]


def test_public_probe_marks_unloadable_optional_backend_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Map optional backend loader failures to an infinite timing probe."""

    def fail_loader() -> dict[str, object]:
        """Raise the optional-backend unavailability signal."""
        raise ImportError("compiled PAC backend unavailable")

    monkeypatch.setattr(pac_mod, "_BACKEND_CACHE", {})
    monkeypatch.setattr(pac_mod, "_LOADERS", {"rust": fail_loader})

    assert pac_mod._modulation_index_probe_seconds("rust") == float("inf")
