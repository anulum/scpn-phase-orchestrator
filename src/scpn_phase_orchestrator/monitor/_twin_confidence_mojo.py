# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — public accelerator boundary wrapper

"""Public Mojo twin-confidence accelerator boundary wrapper."""

from __future__ import annotations

from ..experimental.accelerators.monitor._twin_confidence_mojo import (
    _ensure_exe,
    twin_divergence_mojo,
)

__all__ = ["_ensure_exe", "twin_divergence_mojo"]
