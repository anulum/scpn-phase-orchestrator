# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — whether a process runs in production

"""Whether this process runs in production, by its environment.

A core module without other imports, because services, the audit trail and the
readers of sealed evidence all become stricter in production.
"""

from __future__ import annotations

import os

__all__ = ["is_production_mode"]


def is_production_mode(prefix: str) -> bool:
    """Return True when a service-specific or generic env profile is production.

    Parameters
    ----------
    prefix : str
        Service-specific environment-variable prefix.

    Returns
    -------
    bool
        ``True`` when the environment profile is production.

    Raises
    ------
    ValueError
        If the prefix is empty or no text.
    """
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a non-empty string")
    for key in (f"{prefix}_ENV", f"{prefix}_PROFILE", "SPO_ENV", "SPO_PROFILE"):
        if os.environ.get(key, "").strip().lower() == "production":
            return True
    return False
