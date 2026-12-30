# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — canonical record hashing and sealed-JSON loading

"""Canonical-JSON record hashing and verified loading of sealed JSON artefacts.

The content hash finds a file that was damaged or edited by hand. Whoever edits a
file on purpose can compute the hash anew, so it says nothing about the author. A
signature with the audit key does: it is needed as soon as this process has an
audit key, and always in production.

This lives in the core boundary so core monitors can verify a sealed operating
point without importing the runtime ``assurance`` package, which re-exports
these functions for its own records.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Mapping
from pathlib import Path

from scpn_phase_orchestrator._audit_keys import (
    SIGNATURE_ALGORITHM,
    audit_verification_keys,
    key_id_for_secret,
)
from scpn_phase_orchestrator._deployment import is_production_mode
from scpn_phase_orchestrator._json_input import decode_json

__all__ = [
    "canonical_record_hash",
    "load_sealed_json",
    "read_sealed_json",
    "sign_sealed_record",
]

#: The fields of a signature. The content hash does not cover them.
_SIGNATURE_FIELDS = ("signature", "signing_key_id", "signature_algorithm")


def canonical_record_hash(record: Mapping[str, object]) -> str:
    """Return the SHA-256 of a record under canonical JSON serialisation.

    The canonical form sorts object keys, removes incidental whitespace, and
    rejects non-finite numbers so every accepted record is strict JSON rather
    than Python's extended ``NaN`` / ``Infinity`` dialect.

    Parameters
    ----------
    record:
        A JSON-safe mapping.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.

    Raises
    ------
    ValueError
        If the record contains ``NaN`` or infinite numbers.
    """
    try:
        serialised = json.dumps(
            record,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except ValueError as exc:
        if "Out of range float values" in str(exc):
            raise ValueError("record must contain only finite JSON numbers") from exc
        raise
    return hashlib.sha256(serialised.encode("utf-8")).hexdigest()


def _require_content_hash(payload: Mapping[str, object]) -> str:
    """Return the content hash of a record if it recomputes, else raise."""
    sealed = payload.get("content_hash")
    if not isinstance(sealed, str):
        raise ValueError("evidence carries no content_hash; refusing to trust it")
    body = {
        name: value
        for name, value in payload.items()
        if name != "content_hash" and name not in _SIGNATURE_FIELDS
    }
    if canonical_record_hash(body) != sealed:
        raise ValueError(
            "evidence content_hash does not recompute from the record; "
            "refusing to use an artefact that was changed after it was sealed"
        )
    return sealed


def _signature(content_hash: str, key: str) -> str:
    """Return the HMAC-SHA256 signature of a content hash."""
    return hmac.new(key.encode(), content_hash.encode(), hashlib.sha256).hexdigest()


def _require_signature(payload: Mapping[str, object], keys: Mapping[str, str]) -> None:
    """Raise unless one of the keys signed the content hash of the record."""
    signature, key_id, algorithm = (payload.get(name) for name in _SIGNATURE_FIELDS)
    if not isinstance(signature, str) or algorithm != SIGNATURE_ALGORITHM:
        raise ValueError(
            "evidence is not signed; review it and sign it with `spo evidence sign`"
        )
    key = keys.get(key_id) if isinstance(key_id, str) else None
    if key is None:
        raise ValueError(
            "evidence is signed with a key that this process does not have"
        )
    expected = _signature(str(payload["content_hash"]), key)
    # compare_digest refuses text with other than ASCII characters.
    if not signature.isascii() or not hmac.compare_digest(signature, expected):
        raise ValueError("evidence signature does not match its content_hash")


def read_sealed_json(path: str | Path) -> dict[str, object]:
    """Read a sealed JSON artefact and check its ``content_hash`` only.

    This finds damage and careless edits. Use :func:`load_sealed_json` for an
    artefact that configures something.

    Parameters
    ----------
    path : str | Path
        Path to a JSON object carrying a ``content_hash`` field computed by
        :func:`canonical_record_hash` over the rest of the object, without the
        fields of a signature.

    Returns
    -------
    dict[str, object]
        The payload, ``content_hash`` included.

    Raises
    ------
    ValueError
        If the payload is not a JSON object, carries no ``content_hash``, or
        the hash does not recompute from the record.
    """
    payload = decode_json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("evidence must be a JSON object; refusing to trust it")
    _require_content_hash(payload)
    return payload


def load_sealed_json(
    path: str | Path, *, keys: Mapping[str, str] | None = None
) -> dict[str, object]:
    """Load a sealed JSON artefact and verify hash and signature, fail-closed.

    The signature is required when there are keys, and in production, where a
    process without a key refuses every artefact. Without a key outside
    production only the hash is checked.

    Parameters
    ----------
    path : str | Path
        Path to a sealed JSON object, see :func:`read_sealed_json`.
    keys : Mapping[str, str] | None
        Verification keys by key id. ``None`` takes them from ``SPO_AUDIT_KEY``
        and ``SPO_AUDIT_KEYRING``.

    Returns
    -------
    dict[str, object]
        The verified payload, ``content_hash`` and signature included.

    Raises
    ------
    ValueError
        If the artefact is malformed, was changed after it was sealed, or lacks
        a required signature of a known key.
    """
    payload = read_sealed_json(path)
    if keys is None:
        keys = audit_verification_keys()
    if keys:
        _require_signature(payload, keys)
    elif is_production_mode("SPO_AUDIT"):
        raise ValueError(
            "SPO_AUDIT_KEY or SPO_AUDIT_KEYRING is required in production to verify "
            "sealed evidence"
        )
    return payload


def sign_sealed_record(payload: Mapping[str, object], key: str) -> dict[str, object]:
    """Return a sealed record with a signature over its content hash.

    A signature that the record carries already is replaced.

    Parameters
    ----------
    payload : Mapping[str, object]
        A sealed record whose ``content_hash`` recomputes.
    key : str
        The signing key, not empty.

    Returns
    -------
    dict[str, object]
        The record with ``signature``, ``signing_key_id`` and
        ``signature_algorithm``.

    Raises
    ------
    ValueError
        If the hash does not recompute or the key is empty.
    """
    content_hash = _require_content_hash(payload)
    return {
        **payload,
        "signature": _signature(content_hash, key),
        "signing_key_id": key_id_for_secret(key),
        "signature_algorithm": SIGNATURE_ALGORITHM,
    }
