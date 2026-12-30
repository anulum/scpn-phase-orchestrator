# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Byzantine meta-orchestrator

"""Offline Byzantine-tolerant policy proposal consensus manifests.

The manifest tolerates ``f`` nodes that fail or lie. That needs at least
``3 f + 1`` nodes, and a quorum so large that any two quorums share more than
``f`` nodes: an honest node is then in both, and it signs one proposal only, so
two different proposals can never both be accepted, not even by two reviewers
who received different votes.
"""

from __future__ import annotations

import hmac
import json
import re
from collections.abc import Mapping, Sequence
from hashlib import sha256
from numbers import Integral

__all__ = ["build_bft_meta_orchestrator_manifest", "sign_policy_proposal"]


_SHA256_HEX = re.compile(r"[0-9a-fA-F]{64}")


def sign_policy_proposal(
    node_id: str,
    payload: Mapping[str, object],
    previous_audit_hash: str,
    signing_key: str,
) -> dict[str, object]:
    """Return a deterministic signed policy proposal record.

    Parameters
    ----------
    node_id : str
        Identifier of the proposing node.
    payload : Mapping[str, object]
        The policy-proposal payload to sign.
    previous_audit_hash : str
        Hash of the previous audit record in the chain.
    signing_key : str
        HMAC signing key for the record.

    Returns
    -------
    dict[str, object]
        The deterministic signed policy-proposal record.
    """
    clean_node = _require_text(node_id, "node_id")
    clean_key = _require_text(signing_key, "signing_key")
    _require_hash(previous_audit_hash, "previous_audit_hash")
    payload_hash = _hash_payload(payload)
    signature_payload = _signature_payload(
        clean_node,
        payload_hash,
        previous_audit_hash,
    )
    signature = hmac.new(
        clean_key.encode("utf-8"),
        signature_payload.encode("utf-8"),
        sha256,
    ).hexdigest()
    return {
        "node_id": clean_node,
        "payload": _json_round_trip(payload),
        "payload_hash": payload_hash,
        "previous_audit_hash": previous_audit_hash,
        "signature": signature,
        "signature_algorithm": "hmac-sha256",
    }


def build_bft_meta_orchestrator_manifest(
    proposals: Sequence[Mapping[str, object]],
    keyring: Mapping[str, str],
    *,
    max_faulty: int,
    quorum: int | None = None,
) -> dict[str, object]:
    """Build a review-only Byzantine-tolerant consensus manifest.

    The nodes are those that have a key in the keyring, whether they voted or
    not. Nodes agree when they signed the same payload on the same previous audit
    record. A proposal that fails its check says nothing about the node it
    names, so it does not take the place of that node's own proposal. A node
    that signed two different proposals has no vote, whatever their order; if
    more than ``max_faulty`` nodes did that, nothing is accepted.

    Parameters
    ----------
    proposals : Sequence[Mapping[str, object]]
        Signed policy proposals from the participating nodes.
    keyring : Mapping[str, str]
        Mapping of node id to its verification key. Each node has a key of its
        own, and there are at least ``3 * max_faulty + 1`` of them.
    max_faulty : int
        Number of nodes that may fail or lie, at least one.
    quorum : int | None
        Number of agreeing nodes required for consensus. ``None`` takes the
        smallest number for which any two quorums share an honest node, which
        is ``2 * max_faulty + 1`` for ``3 * max_faulty + 1`` nodes. A smaller
        one is refused.

    Returns
    -------
    dict[str, object]
        The review-only BFT consensus manifest.

    Raises
    ------
    ValueError
        If a proposal is malformed, the keyring is too small for
        ``max_faulty`` or shares a key, or the quorum is out of range.
    """
    max_faulty = _require_count(max_faulty, "max_faulty")
    if quorum is not None:
        quorum = _require_count(quorum, "quorum")
    if isinstance(proposals, Mapping) or not proposals:
        raise ValueError("proposals must be a non-empty sequence")
    if isinstance(keyring, Sequence) or not keyring:
        raise ValueError("keyring must be a non-empty mapping")
    node_count = _count_nodes(keyring)
    quorum = _resolve_quorum(quorum, node_count, max_faulty)

    records = [_verify_proposal(proposal, keyring) for proposal in proposals]
    conflicting = _withhold_repeated_votes(records)
    verified = [record for record in records if record["valid"] is True]
    rejected = [record for record in records if record["valid"] is not True]
    blocked_reasons = [str(record["reason"]) for record in rejected]

    accepted_group = _accepted_quorum_group(verified, quorum)
    if not accepted_group:
        blocked_reasons.append("valid quorum not reached")
    if len(conflicting) > max_faulty:
        accepted_group = []
        blocked_reasons.append("more nodes signed conflicting proposals than tolerated")
    accepted_node_ids = sorted(str(record["node_id"]) for record in accepted_group)
    accepted_node_set = set(accepted_node_ids)
    non_winning = (
        [
            str(record["node_id"])
            for record in verified
            if str(record["node_id"]) not in accepted_node_set
        ]
        if accepted_node_ids
        else []
    )
    rejected_node_ids = sorted(
        [*(str(record["node_id"]) for record in rejected), *non_winning]
    )
    consensus_hash, previous_audit_hash = (
        _position(accepted_group[0]) if accepted_group else ("", "")
    )
    audit_chain_hash = _audit_chain_hash(accepted_group)
    manifest: dict[str, object] = {
        "manifest_kind": "bft_meta_orchestrator_manifest",
        "schema_version": 2,
        "status": "accepted" if accepted_group else "blocked",
        "max_faulty": max_faulty,
        "quorum": quorum,
        "node_count": node_count,
        "proposal_count": len(proposals),
        "accepted_node_ids": accepted_node_ids,
        "rejected_node_ids": rejected_node_ids,
        "consensus_hash": consensus_hash,
        "previous_audit_hash": previous_audit_hash,
        "audit_chain_hash": audit_chain_hash,
        "blocked_reasons": _dedupe(blocked_reasons),
        "actuation_permitted": False,
        "network_opened": False,
        "operator_commands": [
            "review bft_meta_orchestrator_manifest.json",
            "apply accepted policy only through the normal supervisor review gate",
        ],
    }
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    manifest["manifest_sha256"] = sha256(canonical.encode("utf-8")).hexdigest()
    return manifest


def _require_count(value: object, name: str) -> int:
    """Return the value as a positive integer, else raise."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1")
    return int(value)


def _count_nodes(keyring: Mapping[str, str]) -> int:
    """Return the number of nodes with a key; refuse one key for two nodes."""
    owners: dict[str, str] = {}
    for node_id, key in keyring.items():
        if not isinstance(key, str) or not key.strip():
            continue
        other = owners.setdefault(key.strip(), node_id)
        if other != node_id:
            raise ValueError(f"nodes {other} and {node_id} have the same signing key")
    return len(owners)


def _resolve_quorum(quorum: int | None, node_count: int, max_faulty: int) -> int:
    """Return the quorum to use, else raise if it cannot exclude a conflict."""
    needed_nodes = 3 * max_faulty + 1
    if node_count < needed_nodes:
        raise ValueError(
            f"max_faulty={max_faulty} needs {needed_nodes} nodes with a signing key, "
            f"got {node_count}"
        )
    # Two quorums q of n nodes share at least 2 q - n of them.
    smallest = (node_count + max_faulty) // 2 + 1
    if quorum is None:
        return smallest
    if not smallest <= quorum <= node_count:
        raise ValueError(
            f"quorum must be from {smallest} to {node_count} for {node_count} nodes "
            f"and max_faulty={max_faulty}, got {quorum}"
        )
    return quorum


def _withhold_repeated_votes(records: list[dict[str, object]]) -> list[str]:
    """Leave each node one vote, and none if it signed different proposals.

    Return the nodes that signed different ones. A record that did not verify
    says nothing about the node it names.
    """
    signed: dict[str, list[dict[str, object]]] = {}
    for record in records:
        if record["valid"] is True:
            signed.setdefault(str(record["node_id"]), []).append(record)
    conflicting = [
        node_id
        for node_id, votes in signed.items()
        if len({_position(vote) for vote in votes}) > 1
    ]
    for node_id, votes in signed.items():
        lies = node_id in conflicting
        for vote in votes if lies else votes[1:]:
            vote["valid"] = False
            reason = "conflicting proposals" if lies else "duplicate proposal"
            vote["reason"] = f"{node_id} {reason}"
    return conflicting


def _verify_proposal(
    proposal: Mapping[str, object],
    keyring: Mapping[str, str],
) -> dict[str, object]:
    """Verify a policy proposal's signature and payload, else raise."""
    if not isinstance(proposal, Mapping):
        raise ValueError("proposal must be a mapping")
    node_id = _require_text(proposal.get("node_id"), "node_id")
    payload = proposal.get("payload")
    if not isinstance(payload, Mapping):
        raise ValueError("payload must be a mapping")
    payload_hash = _require_hash(proposal.get("payload_hash"), "payload_hash")
    previous_audit_hash = _require_hash(
        proposal.get("previous_audit_hash"),
        "previous_audit_hash",
    )
    signature = _require_hash(proposal.get("signature"), "signature")
    signing_key = keyring.get(node_id)
    if not isinstance(signing_key, str) or not signing_key.strip():
        return {
            "node_id": node_id,
            "payload_hash": payload_hash,
            "previous_audit_hash": previous_audit_hash,
            "valid": False,
            "reason": f"{node_id} missing signing key",
        }
    expected_payload_hash = _hash_payload(payload)
    if expected_payload_hash != payload_hash:
        return {
            "node_id": node_id,
            "payload_hash": payload_hash,
            "previous_audit_hash": previous_audit_hash,
            "valid": False,
            "reason": f"{node_id} payload hash mismatch",
        }
    # sign_policy_proposal() signs with the key without surrounding whitespace.
    expected_signature = hmac.new(
        signing_key.strip().encode("utf-8"),
        _signature_payload(node_id, payload_hash, previous_audit_hash).encode("utf-8"),
        sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected_signature, signature):
        return {
            "node_id": node_id,
            "payload_hash": payload_hash,
            "previous_audit_hash": previous_audit_hash,
            "valid": False,
            "reason": f"{node_id} signature verification failed",
        }
    return {
        "node_id": node_id,
        "payload_hash": payload_hash,
        "previous_audit_hash": previous_audit_hash,
        "valid": True,
        "reason": "",
    }


def _position(record: Mapping[str, object]) -> tuple[str, str]:
    """Return what a node signed: the payload and the audit record before it."""
    return str(record["payload_hash"]), str(record["previous_audit_hash"])


def _accepted_quorum_group(
    verified: Sequence[Mapping[str, object]],
    quorum: int,
) -> list[Mapping[str, object]]:
    """Return the votes of the group that reached the quorum, or none.

    One group at most can: each node has one vote and a quorum is more than
    half of the nodes.
    """
    by_position: dict[tuple[str, str], list[Mapping[str, object]]] = {}
    for record in verified:
        by_position.setdefault(_position(record), []).append(record)
    largest = max(by_position.values(), key=len, default=[])
    if len(largest) < quorum:
        return []
    return sorted(largest, key=lambda record: str(record["node_id"]))


def _audit_chain_hash(records: Sequence[Mapping[str, object]]) -> str:
    """Return the running audit-chain hash for the consensus records."""
    if not records:
        return ""
    payload = [
        {
            "node_id": record["node_id"],
            "payload_hash": record["payload_hash"],
            "previous_audit_hash": record["previous_audit_hash"],
        }
        for record in records
    ]
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _hash_payload(payload: Mapping[str, object]) -> str:
    """Return the canonical SHA-256 hash of a payload."""
    return sha256(
        json.dumps(
            _json_round_trip(payload), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _signature_payload(
    node_id: str, payload_hash: str, previous_audit_hash: str
) -> str:
    """Return the canonical signing payload for a proposal."""
    return json.dumps(
        {
            "node_id": node_id,
            "payload_hash": payload_hash,
            "previous_audit_hash": previous_audit_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _json_round_trip(payload: Mapping[str, object]) -> dict[str, object]:
    """Return the value after a canonical JSON round-trip, else raise."""
    loaded = json.loads(json.dumps(payload, sort_keys=True, allow_nan=False))
    if not isinstance(loaded, dict):
        raise ValueError("payload must encode as a JSON object")
    return {str(key): value for key, value in loaded.items()}


def _require_text(value: object, label: str) -> str:
    """Return ``value`` as a non-empty string, else raise ``ValueError``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _require_hash(value: object, label: str) -> str:
    """Return ``value`` as a SHA-256 hex digest, else raise."""
    # int(value, 16) also accepts a sign, a 0x prefix, underscores and
    # surrounding whitespace, so a 64-character non-digest passed as a hash.
    if not isinstance(value, str) or _SHA256_HEX.fullmatch(value) is None:
        raise ValueError(f"{label} must be a 64-character SHA-256 hex string")
    return value


def _dedupe(values: Sequence[str]) -> list[str]:
    """Return the items de-duplicated, preserving order."""
    result: list[str] = []
    for value in values:
        if value and value not in result:
            result.append(value)
    return result
