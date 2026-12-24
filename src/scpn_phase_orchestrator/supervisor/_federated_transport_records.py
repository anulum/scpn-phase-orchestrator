# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Records shared by transport envelopes and their preflight

"""Schema names, the replay ledger and the canonical hashing of transport records."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

_DEFAULT_SCHEMA_NAME = "federated_transport_envelope"
_DEFAULT_SCHEMA_VERSION = "0.1.0"
_ALLOWED_SCHEMA_NAMES = {_DEFAULT_SCHEMA_NAME}
_ALLOWED_SCHEMA_VERSIONS = {_DEFAULT_SCHEMA_VERSION}


@dataclass(frozen=True)
class FederatedTransportReplayLedger:
    """Replay result for an ordered transport batch."""

    schema_name: str
    schema_version: str
    batch_id: str
    envelope_count: int
    envelope_ids: tuple[str, ...]
    node_last_sequences: tuple[tuple[str, int], ...]
    replay_hash: str

    def to_audit_record(self) -> dict[str, object]:
        """Return JSON-safe replay evidence.

        Returns
        -------
        dict[str, object]
            Return JSON-safe replay evidence.
        """
        return {
            "schema_name": self.schema_name,
            "schema_version": self.schema_version,
            "batch_id": self.batch_id,
            "envelope_count": self.envelope_count,
            "envelope_ids": list(self.envelope_ids),
            "node_last_sequences": [list(pair) for pair in self.node_last_sequences],
            "replay_hash": self.replay_hash,
        }


def _text(value: object, name: str) -> str:
    """Return ``value`` as a non-empty string, else raise ``ValueError``."""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a text value")
    if not value:
        raise ValueError(f"{name} must be non-empty")
    return value


def _bool(value: object, name: str) -> bool:
    """Return ``value`` as a real boolean, else raise ``ValueError``."""
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _is_sha256(value: object) -> bool:
    """Return whether ``value`` is a SHA-256 hex digest."""
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _sorted_repr(items: set[str] | frozenset[str]) -> str:
    """Return a stable sorted representation of the value."""
    return ", ".join(sorted(items))


def _stable_hash(payload: object) -> str:
    """Return a stable SHA-256 hash of the inputs."""
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def _stable_json(payload: object) -> str:
    """Return the canonical JSON string of the value."""
    return json.dumps(
        _to_json_ready(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _to_json_ready(value: object) -> object:
    """Return ``value`` as a JSON-ready object."""
    if isinstance(value, Mapping):
        return {
            str(key): _to_json_ready(item)
            for key, item in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, tuple):
        return [_to_json_ready(item) for item in value]
    if isinstance(value, list):
        return [_to_json_ready(item) for item in value]
    if isinstance(value, Real) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("numbers in transport records must be finite")
        return number
    if isinstance(value, (str, int, bool, type(None))):
        return value
    raise ValueError("transport payload contains unsupported JSON type")
