# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator - public accelerator boundary wrapper

"""Production accelerator boundary forwarding module."""

from __future__ import annotations

from ..experimental.accelerators.upde._engine_julia import (
    upde_run_julia,
    upde_run_omega_schedule_julia,
)

__all__ = ["upde_run_julia", "upde_run_omega_schedule_julia"]
