# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Failure of a native accelerator during its run

"""The error of a native owner that was found, started and then failed."""

from __future__ import annotations

__all__ = ["NativeRunError"]


class NativeRunError(RuntimeError, ValueError):
    """A native owner ended its computation with an error.

    The measures document a ``RuntimeError`` for a named owner that fails, and
    take the NumPy reference for ``backend="auto"``. An owner also refuses
    numbers, for which the solvers document a ``ValueError``. Its error code
    does not say which of the two it was, so this error is both.
    """
