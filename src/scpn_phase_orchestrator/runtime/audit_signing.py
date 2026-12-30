# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — keys of signed audit records

"""HMAC keys of signed audit records.

The keys also verify sealed evidence that a core monitor loads, so the functions
live in the core module ``_audit_keys``. This module keeps their public names.
"""

from __future__ import annotations

from scpn_phase_orchestrator._audit_keys import (
    SIGNATURE_ALGORITHM,
    audit_verification_keys,
    key_id_for_secret,
)

__all__ = [
    "SIGNATURE_ALGORITHM",
    "audit_verification_keys",
    "key_id_for_secret",
]
