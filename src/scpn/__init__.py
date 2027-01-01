# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Short public import alias

"""Short import alias for the high-level SCPN Python API, which ends with release 3.0.

Another distribution, ``scpn-quantum-control``, installs a package of the same name, so
the second of the two to be installed replaces this file. Import the names from
:mod:`scpn_phase_orchestrator` instead.
"""

from __future__ import annotations

import warnings

from scpn_phase_orchestrator import Orchestrator, OrchestratorState

__all__ = ["Orchestrator", "OrchestratorState"]

warnings.warn(
    "the import name 'scpn' ends with scpn-phase-orchestrator 3.0, because another "
    "package has it too; import from 'scpn_phase_orchestrator'",
    DeprecationWarning,
    stacklevel=2,
)
