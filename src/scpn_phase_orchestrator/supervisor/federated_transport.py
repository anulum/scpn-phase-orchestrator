# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Federated transport envelope and replay

"""Federated transport envelope and replay validation helpers.

Each envelope is signed with the key of the node whose update it carries, so a
receiver with the keyring knows that the node, and nobody without its key, built
it. The digests link the envelopes and find a changed field.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import ItemsView, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import TypedDict

from scpn_phase_orchestrator.supervisor._federated_transport_records import (
    _ALLOWED_SCHEMA_NAMES,
    _ALLOWED_SCHEMA_VERSIONS,
    _DEFAULT_SCHEMA_NAME,
    _DEFAULT_SCHEMA_VERSION,
    FederatedTransportReplayLedger,
    _bool,
    _is_sha256,
    _sorted_repr,
    _stable_hash,
    _stable_json,
    _text,
)
from scpn_phase_orchestrator.supervisor._node_keys import node_keys, signature_of
from scpn_phase_orchestrator.supervisor.federated_transport_preflight import (
    FederatedTransportDeploymentPreflightManifest,
    build_transport_deployment_preflight_manifest,
    validate_transport_deployment_preflight_manifest,
)

__all__ = [
    "FederatedTransportEnvelope",
    "FederatedTransportReplayLedger",
    "FederatedTransportDeploymentPreflightManifest",
    "build_signed_transport_envelopes",
    "build_transport_deployment_preflight_manifest",
    "validate_transport_deployment_preflight_manifest",
    "replay_federated_transport_batch",
    "validate_federated_transport_batch",
]


_ZERO_SHA256 = "0" * 64
_ALLOWED_UPDATE_KEYS = {
    "node_id",
    "policy_delta",
    "sample_count",
    "local_loss",
    "previous_audit_hash",
    "privacy_epsilon_spent",
    "clipped_l2_norm",
    "clip_scale",
    "accepted",
    "rejection_reasons",
    "update_hash",
}
_FORBIDDEN_UPDATE_SUBSTRINGS = ("raw_time_series", "raw_data_series", "raw_data")


class _NormalisedUpdateRecord(TypedDict):
    """Normalised, validated federated update record."""

    node_id: str
    sample_count: int
    local_loss: float
    previous_audit_hash: str
    privacy_epsilon_spent: float
    clipped_l2_norm: float
    clip_scale: float
    accepted: bool
    rejection_reasons: tuple[str, ...]
    policy_delta: tuple[tuple[str, float], ...]
    update_hash: str
    payload: tuple[tuple[str, object], ...]


@dataclass(frozen=True)
class FederatedTransportEnvelope:
    """Signed/hash-linked transport envelope around one node audit update."""

    schema_name: str
    schema_version: str
    batch_id: str
    sequence_position: int
    node_id: str
    node_sequence: int
    envelope_id: str
    parent_envelope_hash: str
    node_update_audit_record: tuple[tuple[str, object], ...]
    node_update_audit_hash: str
    envelope_signature: str
    envelope_hash: str
    transport_execution_permitted: bool
    raw_data_export_permitted: bool
    operator_review_required: bool

    def to_audit_record(self) -> dict[str, object]:
        """Return JSON-safe audit evidence for this transport envelope.

        Returns
        -------
        dict[str, object]
            Return JSON-safe audit evidence for this transport envelope.
        """
        return {
            "schema_name": self.schema_name,
            "schema_version": self.schema_version,
            "batch_id": self.batch_id,
            "sequence_position": self.sequence_position,
            "node_id": self.node_id,
            "node_sequence": self.node_sequence,
            "envelope_id": self.envelope_id,
            "parent_envelope_hash": self.parent_envelope_hash,
            "node_update_audit_record": [
                [key, value] for key, value in self.node_update_audit_record
            ],
            "node_update_audit_hash": self.node_update_audit_hash,
            "envelope_signature": self.envelope_signature,
            "envelope_hash": self.envelope_hash,
            "transport_execution_permitted": self.transport_execution_permitted,
            "raw_data_export_permitted": self.raw_data_export_permitted,
            "operator_review_required": self.operator_review_required,
        }


def build_signed_transport_envelopes(
    node_update_audit_records: Sequence[Mapping[str, object]],
    keyring: Mapping[str, str],
    *,
    schema_name: str = _DEFAULT_SCHEMA_NAME,
    schema_version: str = _DEFAULT_SCHEMA_VERSION,
    batch_id: str | None = None,
) -> tuple[FederatedTransportEnvelope, ...]:
    """Build deterministic hash-linked envelopes from node audit records.

    Parameters
    ----------
    node_update_audit_records : Sequence[Mapping[str, object]]
        Federated node update audit records.
    keyring : Mapping[str, str]
        Signing key of every node that has a record, by node id.
    schema_name : str
        Transport schema name.
    schema_version : str
        Transport schema version.
    batch_id : str | None
        Identifier of the transport batch, or ``None``.

    Returns
    -------
    tuple[FederatedTransportEnvelope, ...]
        The hash-linked transport envelopes. ``envelope_signature`` is the
        HMAC-SHA256 of the envelope with the key of its node.

    Raises
    ------
    ValueError
        If the node audit records are malformed, a node has no key, or two nodes
        share one.
    """
    if not isinstance(node_update_audit_records, Sequence) or isinstance(
        node_update_audit_records, (str, bytes, bytearray)
    ):
        raise ValueError("node_update_audit_records must be a sequence of mappings")
    if not node_update_audit_records:
        raise ValueError("node_update_audit_records must be non-empty")
    if schema_name not in _ALLOWED_SCHEMA_NAMES:
        raise ValueError(
            f"schema_name must be one of {_sorted_repr(_ALLOWED_SCHEMA_NAMES)}"
        )
    if schema_version not in _ALLOWED_SCHEMA_VERSIONS:
        raise ValueError(
            f"schema_version must be one of {_sorted_repr(_ALLOWED_SCHEMA_VERSIONS)}"
        )

    keys = node_keys(keyring)
    validated_records = tuple(
        _normalise_update_record(record) for record in node_update_audit_records
    )
    generated_batch_id = batch_id or _stable_hash(
        {
            "schema_name": schema_name,
            "schema_version": schema_version,
            "records": [record["update_hash"] for record in validated_records],
        }
    )
    node_sequence_counters: dict[str, int] = {}
    node_parent_hashes: dict[str, str] = {}
    built_envelopes: list[FederatedTransportEnvelope] = []
    seen_envelope_ids: set[str] = set()

    for position, record in enumerate(validated_records, start=1):
        node_id = _text(record["node_id"], "node_id")
        node_sequence = node_sequence_counters.get(node_id, 0) + 1
        node_sequence_counters[node_id] = node_sequence

        parent_hash = node_parent_hashes.get(node_id, _ZERO_SHA256)
        if not _is_sha256(parent_hash):  # pragma: no cover - zero or an own digest
            raise ValueError(f"invalid parent hash for node '{node_id}'")

        envelope_id = _build_envelope_id(
            schema_name=schema_name,
            schema_version=schema_version,
            batch_id=generated_batch_id,
            sequence_position=position,
            node_id=node_id,
            node_sequence=node_sequence,
            parent_hash=parent_hash,
            node_update_hash=record["update_hash"],
        )
        if envelope_id in seen_envelope_ids:  # pragma: no cover - holds the position
            raise ValueError(f"duplicate envelope id generated for record {position}")
        seen_envelope_ids.add(envelope_id)

        envelope_signature = _build_envelope_signature(
            key=_node_key(keys, node_id),
            schema_name=schema_name,
            schema_version=schema_version,
            batch_id=generated_batch_id,
            sequence_position=position,
            node_id=node_id,
            node_sequence=node_sequence,
            parent_hash=parent_hash,
            node_update_hash=record["update_hash"],
            node_update_record=record["payload"],
        )

        envelope_hash = _stable_hash(
            {
                "envelope_id": envelope_id,
                "envelope_signature": envelope_signature,
            }
        )

        envelope = FederatedTransportEnvelope(
            schema_name=schema_name,
            schema_version=schema_version,
            batch_id=generated_batch_id,
            sequence_position=position,
            node_id=node_id,
            node_sequence=node_sequence,
            envelope_id=envelope_id,
            parent_envelope_hash=parent_hash,
            node_update_audit_record=tuple(record["payload"]),
            node_update_audit_hash=record["update_hash"],
            envelope_signature=envelope_signature,
            envelope_hash=envelope_hash,
            transport_execution_permitted=False,
            raw_data_export_permitted=False,
            operator_review_required=True,
        )
        node_parent_hashes[node_id] = envelope_hash
        built_envelopes.append(envelope)

    return tuple(built_envelopes)


def validate_federated_transport_batch(
    envelopes: Sequence[FederatedTransportEnvelope],
    keyring: Mapping[str, str],
) -> tuple[FederatedTransportEnvelope, ...]:
    """Validate signatures, hash-links and ordering of an ordered transport batch.

    Parameters
    ----------
    envelopes : Sequence[FederatedTransportEnvelope]
        The ordered transport envelopes.
    keyring : Mapping[str, str]
        Signing key of every node that has an envelope, by node id.

    Returns
    -------
    tuple[FederatedTransportEnvelope, ...]
        The validated transport batch.

    Raises
    ------
    ValueError
        If a signature, the hash-links or the ordering are invalid, or a node has
        no key.
    """
    if not isinstance(envelopes, Sequence) or isinstance(
        envelopes, (str, bytes, bytearray)
    ):
        raise ValueError("envelopes must be a sequence of transport envelopes")
    if not envelopes:
        raise ValueError("envelopes must be non-empty")

    keys = node_keys(keyring)
    first = envelopes[0]
    if first.schema_name not in _ALLOWED_SCHEMA_NAMES:
        raise ValueError(
            f"schema_name must be one of {_sorted_repr(_ALLOWED_SCHEMA_NAMES)}"
        )
    if first.schema_version not in _ALLOWED_SCHEMA_VERSIONS:
        raise ValueError(
            f"schema_version must be one of {_sorted_repr(_ALLOWED_SCHEMA_VERSIONS)}"
        )

    seen_envelope_ids: set[str] = set()
    node_last_sequence: dict[str, int] = {}
    node_last_hash: dict[str, str] = {}
    for expected_position, envelope in enumerate(envelopes, start=1):
        if not isinstance(envelope, FederatedTransportEnvelope):
            raise ValueError("envelopes must be FederatedTransportEnvelope instances")

        if envelope.schema_name != first.schema_name:
            raise ValueError("mixed schema_name in transport batch")
        if envelope.schema_version != first.schema_version:
            raise ValueError("mixed schema_version in transport batch")
        if envelope.batch_id != first.batch_id:
            raise ValueError("mixed batch_id in transport batch")
        if envelope.sequence_position != expected_position:
            raise ValueError(
                "envelopes must preserve contiguous sequence_position ordering"
            )
        if envelope.node_id == "":
            raise ValueError("node_id must be non-empty")
        if not _is_sha256(envelope.node_update_audit_hash):
            raise ValueError(
                f"invalid node_update_audit_hash for envelope {envelope.envelope_id}"
            )
        if not _is_sha256(envelope.envelope_hash):
            raise ValueError(
                f"invalid envelope_hash for envelope {envelope.envelope_id}"
            )
        if not _is_sha256(envelope.envelope_signature):
            raise ValueError(
                f"invalid envelope_signature for envelope {envelope.envelope_id}"
            )
        if envelope.envelope_id in seen_envelope_ids:
            raise ValueError(f"duplicate envelope id '{envelope.envelope_id}'")
        seen_envelope_ids.add(envelope.envelope_id)

        if envelope.transport_execution_permitted is not False:
            raise ValueError("transport_execution_permitted must be False")
        if envelope.raw_data_export_permitted is not False:
            raise ValueError("raw_data_export_permitted must be False")
        if envelope.operator_review_required is not True:
            raise ValueError("operator_review_required must be True")

        normalised_node_update = _normalise_update_record(
            dict(envelope.node_update_audit_record)
        )
        if normalised_node_update["update_hash"] != envelope.node_update_audit_hash:
            raise ValueError(
                f"node update hash mismatch for envelope '{envelope.envelope_id}'"
            )

        expected_parent = node_last_hash.get(envelope.node_id, _ZERO_SHA256)
        if envelope.parent_envelope_hash != expected_parent:
            raise ValueError(
                f"parent hash mismatch for node '{envelope.node_id}' at "
                f"position {envelope.sequence_position}"
            )

        expected_node_sequence = node_last_sequence.get(envelope.node_id, 0) + 1
        if envelope.node_sequence != expected_node_sequence:
            raise ValueError(
                f"non-monotonic node_sequence for node '{envelope.node_id}': "
                f"{envelope.node_sequence}"
            )

        expected_signature = _build_envelope_signature(
            key=_node_key(keys, envelope.node_id),
            schema_name=envelope.schema_name,
            schema_version=envelope.schema_version,
            batch_id=envelope.batch_id,
            sequence_position=envelope.sequence_position,
            node_id=envelope.node_id,
            node_sequence=envelope.node_sequence,
            parent_hash=envelope.parent_envelope_hash,
            node_update_hash=envelope.node_update_audit_hash,
            node_update_record=tuple(envelope.node_update_audit_record),
        )
        expected_hash = _stable_hash(
            {
                "envelope_id": envelope.envelope_id,
                "envelope_signature": expected_signature,
            }
        )
        if not hmac.compare_digest(envelope.envelope_signature, expected_signature):
            raise ValueError(
                f"signature mismatch for envelope '{envelope.envelope_id}'"
            )
        if envelope.envelope_hash != expected_hash:
            raise ValueError(f"hash mismatch for envelope '{envelope.envelope_id}'")
        _require_own_identity(envelope, normalised_node_update["node_id"])

        node_last_sequence[envelope.node_id] = envelope.node_sequence
        node_last_hash[envelope.node_id] = envelope.envelope_hash

    return tuple(envelopes)


def replay_federated_transport_batch(
    envelopes: Sequence[FederatedTransportEnvelope],
    keyring: Mapping[str, str],
) -> FederatedTransportReplayLedger:
    """Replay and materialise a deterministic digest for an ordered transport batch.

    Parameters
    ----------
    envelopes : Sequence[FederatedTransportEnvelope]
        The ordered transport envelopes.
    keyring : Mapping[str, str]
        Signing key of every node that has an envelope, by node id.

    Returns
    -------
    FederatedTransportReplayLedger
        The replay ledger for the transport batch.
    """
    validated = validate_federated_transport_batch(envelopes, keyring)
    first = validated[0]
    replay_hash = _stable_hash(
        {
            "schema_name": first.schema_name,
            "schema_version": first.schema_version,
            "batch_id": first.batch_id,
            "envelopes": [envelope.to_audit_record() for envelope in validated],
        }
    )
    node_last = tuple(
        sorted(_group_last_sequence(validated).items(), key=lambda item: item[0])
    )
    return FederatedTransportReplayLedger(
        schema_name=first.schema_name,
        schema_version=first.schema_version,
        batch_id=first.batch_id,
        envelope_count=len(validated),
        envelope_ids=tuple(envelope.envelope_id for envelope in validated),
        node_last_sequences=node_last,
        replay_hash=replay_hash,
    )


def _normalise_update_record(raw: object) -> _NormalisedUpdateRecord:
    """Return the normalised update record, else raise."""
    if not isinstance(raw, Mapping):
        raise ValueError("each node update audit record must be a mapping")

    for forbidden in raw:
        if not isinstance(forbidden, str):
            raise ValueError("node update audit keys must be text")
        lower_key = forbidden.lower()
        if any(fragment in lower_key for fragment in _FORBIDDEN_UPDATE_SUBSTRINGS):
            raise ValueError(
                "raw time-series content is not permitted in transport records"
            )

    keys = set(raw.keys())
    required = {
        "node_id",
        "policy_delta",
        "sample_count",
        "local_loss",
        "previous_audit_hash",
        "privacy_epsilon_spent",
        "clipped_l2_norm",
        "clip_scale",
        "accepted",
        "rejection_reasons",
        "update_hash",
    }
    if not required.issubset(keys):
        missing = ", ".join(sorted(required - keys))
        raise ValueError(f"missing required keys: {missing}")
    if keys - required:
        unknown = ", ".join(sorted(keys - required))
        raise ValueError(f"unsupported keys in node update audit record: {unknown}")

    node_id = _text(raw["node_id"], "node_id")
    sample_count = _int(raw["sample_count"], "sample_count")
    if sample_count < 0:
        raise ValueError("sample_count must be >= 0")
    local_loss = _finite_float(raw["local_loss"], "local_loss")
    privacy_epsilon_spent = _finite_float(
        raw["privacy_epsilon_spent"], "privacy_epsilon_spent"
    )
    clipped_l2_norm = _finite_float(raw["clipped_l2_norm"], "clipped_l2_norm")
    clip_scale = _finite_float(raw["clip_scale"], "clip_scale")
    accepted = _bool(raw["accepted"], "accepted")
    rejection_reasons = _string_tuple(raw["rejection_reasons"], "rejection_reasons")
    previous_audit_hash = _sha256_text(
        raw["previous_audit_hash"], "previous_audit_hash"
    )
    update_hash = _sha256_text(raw["update_hash"], "update_hash")
    policy_delta = _normalise_policy_delta(raw["policy_delta"])
    if _update_record_hash(raw) != update_hash:
        raise ValueError(
            f"update_hash of node {node_id!r} does not match the node update record"
        )

    payload: dict[str, object] = {
        "node_id": node_id,
        "policy_delta": policy_delta,
        "sample_count": sample_count,
        "local_loss": local_loss,
        "previous_audit_hash": previous_audit_hash,
        "privacy_epsilon_spent": privacy_epsilon_spent,
        "clipped_l2_norm": clipped_l2_norm,
        "clip_scale": clip_scale,
        "accepted": accepted,
        "rejection_reasons": rejection_reasons,
        "update_hash": update_hash,
    }

    return {
        "node_id": node_id,
        "sample_count": sample_count,
        "local_loss": local_loss,
        "previous_audit_hash": previous_audit_hash,
        "privacy_epsilon_spent": privacy_epsilon_spent,
        "clipped_l2_norm": clipped_l2_norm,
        "clip_scale": clip_scale,
        "accepted": accepted,
        "rejection_reasons": rejection_reasons,
        "policy_delta": policy_delta,
        "update_hash": update_hash,
        "payload": tuple((key, value) for key, value in payload.items()),
    }


def _update_record_hash(raw: Mapping[str, object]) -> str:
    """Return the seal the federated aggregator gives a node update record.

    ``federated.build_federated_meta_orchestrator_manifest`` hashes the record's
    canonical JSON without ``update_hash``, with ``policy_delta`` as
    ``[key, value]`` pairs in the record's own order. A record edited after
    sealing, such as a lowered privacy spend or a changed policy delta, no
    longer matches the ``update_hash`` the transport envelopes would cite.
    """
    body = {key: value for key, value in raw.items() if key != "update_hash"}
    delta = raw["policy_delta"]
    if isinstance(delta, Mapping):
        body["policy_delta"] = [[key, value] for key, value in delta.items()]
    # The producer's canonical JSON keeps integers as integers; the transport's
    # own ``_stable_json`` writes every number as a float, so it cannot be used.
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalise_policy_delta(raw: object) -> tuple[tuple[str, float], ...]:
    """Return the normalised policy delta, else raise."""
    if isinstance(raw, Mapping):
        items: ItemsView[object, object] | list[tuple[object, object]] = raw.items()
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        items = []
        for item in raw:
            if not isinstance(item, Sequence) or len(item) != 2:
                raise ValueError(
                    "policy_delta must be mapping entries or key-value pairs"
                )
            if isinstance(item[0], str):
                items.append((item[0], item[1]))
            else:
                raise ValueError("policy_delta keys must be text")
    else:
        raise ValueError("policy_delta must be a mapping")
    if not items:
        raise ValueError("policy_delta must be non-empty")
    pairs: list[tuple[str, float]] = []
    for key, value in items:
        key_text = _text(key, "policy_delta key")
        value_float = _finite_float(value, f"policy_delta[{key_text}]")
        pairs.append((key_text, float(value_float)))
    return tuple(sorted(pairs, key=lambda item: item[0]))


def _build_envelope_id(
    *,
    schema_name: str,
    schema_version: str,
    batch_id: str,
    sequence_position: int,
    node_id: str,
    node_sequence: int,
    parent_hash: str,
    node_update_hash: str,
) -> str:
    """Return the identifier that follows from the place and the update."""
    return _stable_hash(
        {
            "schema_name": schema_name,
            "schema_version": schema_version,
            "batch_id": batch_id,
            "sequence_position": sequence_position,
            "node_id": node_id,
            "node_sequence": node_sequence,
            "parent_hash": parent_hash,
            "node_update_hash": node_update_hash,
        }
    )


def _require_own_identity(envelope: FederatedTransportEnvelope, node_id: str) -> None:
    """Refuse an envelope that names another node or a foreign identifier."""
    if envelope.node_id != node_id:
        raise ValueError(
            f"envelope of node '{envelope.node_id}' carries the update of "
            f"node '{node_id}'"
        )
    expected_id = _build_envelope_id(
        schema_name=envelope.schema_name,
        schema_version=envelope.schema_version,
        batch_id=envelope.batch_id,
        sequence_position=envelope.sequence_position,
        node_id=envelope.node_id,
        node_sequence=envelope.node_sequence,
        parent_hash=envelope.parent_envelope_hash,
        node_update_hash=envelope.node_update_audit_hash,
    )
    if envelope.envelope_id != expected_id:
        raise ValueError(
            f"envelope_id '{envelope.envelope_id}' does not follow from the envelope"
        )


def _node_key(keys: Mapping[str, str], node_id: str) -> str:
    """Return the key of a node, else raise."""
    key = keys.get(node_id)
    if key is None:
        raise ValueError(f"the keyring has no signing key for node '{node_id}'")
    return key


def _build_envelope_signature(
    *,
    key: str,
    schema_name: str,
    schema_version: str,
    batch_id: str,
    sequence_position: int,
    node_id: str,
    node_sequence: int,
    parent_hash: str,
    node_update_hash: str,
    node_update_record: tuple[tuple[str, object], ...]
    | tuple[tuple[str, object], tuple[str, object]]
    | Sequence[tuple[str, object]],
) -> str:
    """Return the signature of an envelope with the key of its node."""
    text = _stable_json(
        {
            "schema_name": schema_name,
            "schema_version": schema_version,
            "batch_id": batch_id,
            "sequence_position": sequence_position,
            "node_id": node_id,
            "node_sequence": node_sequence,
            "parent_hash": parent_hash,
            "node_update_hash": node_update_hash,
            "node_update_record": [list(pair) for pair in node_update_record],
            "transport_execution_permitted": False,
            "raw_data_export_permitted": False,
            "operator_review_required": True,
        }
    )
    return signature_of(text, key)


def _string_tuple(raw: object, name: str) -> tuple[str, ...]:
    """Return ``value`` as a tuple of non-empty strings, else raise."""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence of text")
    return tuple(_text(value, f"{name} item") for value in raw)


def _sha256_text(value: object, name: str) -> str:
    """Return the SHA-256 hex digest of the text."""
    return _text(value, name) if _is_sha256(value) else _raise_sha256(name)


def _raise_sha256(name: str) -> str:
    """Raise a validation error for an invalid SHA-256 digest."""
    raise ValueError(f"{name} must be a 64-character hex SHA-256 digest")


def _int(value: object, name: str) -> int:
    """Return ``value`` as a validated integer, else raise ``ValueError``."""
    if not isinstance(value, Integral) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _finite_float(value: object, name: str) -> float:
    """Return ``value`` as a finite float, else raise ``ValueError``."""
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        value_float = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite") from None
    if not math.isfinite(value_float):
        raise ValueError(f"{name} must be finite")
    return value_float


def _group_last_sequence(
    envelopes: Sequence[FederatedTransportEnvelope],
) -> dict[str, int]:
    """Return the last sequence number per group."""
    node_last: dict[str, int] = {}
    for envelope in envelopes:
        node_last[envelope.node_id] = envelope.node_sequence
    return node_last
