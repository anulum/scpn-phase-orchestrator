# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — signing keys of federated nodes

"""The signing keys of nodes, one key for each node."""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping

__all__ = ["node_keys", "signature_of"]


def node_keys(keyring: Mapping[str, str]) -> dict[str, str]:
    """Return the usable keys of a keyring without surrounding whitespace.

    A node with a blank key has none. Whoever holds one key for two nodes could
    sign for both, so that is refused.

    Parameters
    ----------
    keyring : Mapping[str, str]
        Signing keys by node id.

    Returns
    -------
    dict[str, str]
        The keys of the nodes that have one.

    Raises
    ------
    ValueError
        If two nodes have the same key.
    """
    keys: dict[str, str] = {}
    owners: dict[str, str] = {}
    for node_id, key in keyring.items():
        if not isinstance(key, str) or not key.strip():
            continue
        other = owners.setdefault(key.strip(), node_id)
        if other != node_id:
            raise ValueError(f"nodes {other} and {node_id} have the same signing key")
        keys[node_id] = key.strip()
    return keys


def signature_of(text: str, key: str) -> str:
    """Return the HMAC-SHA256 signature of a text.

    Parameters
    ----------
    text : str
        The canonical text that is signed.
    key : str
        The signing key.

    Returns
    -------
    str
        The signature in hexadecimal digits.
    """
    return hmac.new(
        key.encode("utf-8"), text.encode("utf-8"), hashlib.sha256
    ).hexdigest()
