# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Federated transport tests

"""Envelopes, replay and deployment preflight of the federated transport.

The replay ledger and the text, flag and hash checks of
``scpn_phase_orchestrator.supervisor._federated_transport_records`` are reached
through the public functions of the two modules that share them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import replace

import pytest

from scpn_phase_orchestrator.supervisor import (
    federated_transport,
    federated_transport_preflight,
)
from scpn_phase_orchestrator.supervisor.federated_transport import (
    FederatedTransportEnvelope,
    FederatedTransportReplayLedger,
    build_signed_transport_envelopes,
    replay_federated_transport_batch,
    validate_federated_transport_batch,
)
from scpn_phase_orchestrator.supervisor.federated_transport_preflight import (
    FederatedTransportDeploymentPreflightManifest,
    build_transport_deployment_preflight_manifest,
    validate_transport_deployment_preflight_manifest,
)

# Runtime-validation aliases: called with deliberately wrong-typed arguments.
_build_envelopes_untyped: Callable[..., object] = build_signed_transport_envelopes
_build_preflight_untyped: Callable[..., object] = (
    build_transport_deployment_preflight_manifest
)
_validate_batch_untyped: Callable[..., object] = validate_federated_transport_batch
_validate_preflight_untyped: Callable[..., object] = (
    validate_transport_deployment_preflight_manifest
)
# Alias as Callable[..., T]: parametrized field overrides carry heterogeneous,
# deliberately corrupt values that the validation under test must reject.
_replace_envelope: Callable[..., FederatedTransportEnvelope] = replace
_replace_ledger: Callable[..., FederatedTransportReplayLedger] = replace
_replace_manifest: Callable[..., FederatedTransportDeploymentPreflightManifest] = (
    replace
)


def _stable_hash(payload: dict[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _records() -> tuple[dict[str, object], ...]:
    first = {
        "node_id": "node-a",
        "policy_delta": {"K": 0.1, "alpha": -0.01},
        "sample_count": 100,
        "local_loss": 0.21,
        "previous_audit_hash": "a" * 64,
        "privacy_epsilon_spent": 0.4,
        "clipped_l2_norm": 0.25,
        "clip_scale": 1.0,
        "accepted": True,
        "rejection_reasons": [],
    }
    second = {
        **first,
        "node_id": "node-b",
        "policy_delta": {"K": 0.2, "alpha": 0.01},
        "sample_count": 120,
    }
    third = {
        **first,
        "node_id": "node-a",
        "policy_delta": {"K": 0.05, "alpha": 0.02},
        "previous_audit_hash": "b" * 64,
        "sample_count": 80,
        "privacy_epsilon_spent": 0.5,
    }
    return _sealed(first), _sealed(second), _sealed(third)


def _sealed(record: dict[str, object]) -> dict[str, object]:
    """Return ``record`` with the ``update_hash`` the aggregator would give it.

    The seal covers the record without ``update_hash``, with ``policy_delta`` as
    ``[key, value]`` pairs in the record's order.
    """
    delta = record["policy_delta"]
    assert isinstance(delta, dict)
    body = {**record, "policy_delta": [[key, value] for key, value in delta.items()]}
    return {**record, "update_hash": _stable_hash(body)}


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def test_transport_envelope_build_is_deterministic_and_review_only() -> None:
    first = build_signed_transport_envelopes(_records())
    second = build_signed_transport_envelopes(_records())

    assert first == second
    assert len(first) == 3
    assert first[0].parent_envelope_hash == "0" * 64
    assert first[1].parent_envelope_hash == "0" * 64
    assert first[2].parent_envelope_hash == first[0].envelope_hash
    assert first[0].node_sequence == 1
    assert first[2].node_sequence == 2
    for envelope in first:
        assert envelope.transport_execution_permitted is False
        assert envelope.raw_data_export_permitted is False
        assert envelope.operator_review_required is True
        assert _is_sha256(envelope.envelope_id)
        assert _is_sha256(envelope.node_update_audit_hash)
        assert _is_sha256(envelope.envelope_hash)
        json.loads(json.dumps(envelope.to_audit_record(), allow_nan=False))


def test_transport_replay_is_deterministic() -> None:
    envelopes = build_signed_transport_envelopes(_records())
    first_ledger = replay_federated_transport_batch(envelopes)
    second_ledger = replay_federated_transport_batch(envelopes)

    assert isinstance(first_ledger, FederatedTransportReplayLedger)
    assert first_ledger.envelope_count == len(envelopes)
    assert first_ledger.replay_hash == second_ledger.replay_hash
    assert first_ledger.envelope_ids == tuple(env.envelope_id for env in envelopes)


def test_transport_validation_replays_and_detects_tampering() -> None:
    envelopes = build_signed_transport_envelopes(_records())
    valid = validate_federated_transport_batch(envelopes)
    assert tuple(valid) == envelopes

    bad_parent = replace(
        envelopes[2],
        parent_envelope_hash="1" * 64,
    )
    with pytest.raises(ValueError, match="parent hash mismatch"):
        validate_federated_transport_batch((envelopes[0], envelopes[1], bad_parent))

    duplicated = replace(envelopes[1], envelope_id=envelopes[0].envelope_id)
    with pytest.raises(ValueError, match="duplicate envelope id"):
        validate_federated_transport_batch((envelopes[0], duplicated, envelopes[2]))

    bad_sequence = replace(envelopes[2], node_sequence=envelopes[2].node_sequence + 10)
    with pytest.raises(ValueError, match="non-monotonic node_sequence"):
        validate_federated_transport_batch((envelopes[0], envelopes[1], bad_sequence))


def test_transport_rejects_raw_time_series_and_schema_violations() -> None:
    record = dict(_records()[0])
    record["raw_time_series"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="raw time-series"):
        build_signed_transport_envelopes((record,))

    bad_schema = dict(_records()[1])
    bad_schema["unexpected_key"] = "forbidden"
    with pytest.raises(ValueError, match="unsupported keys"):
        build_signed_transport_envelopes((bad_schema,))


def test_transport_batch_rejects_bad_schema_name_and_hashes() -> None:
    with pytest.raises(ValueError, match="schema_name"):
        build_signed_transport_envelopes(
            _records(), schema_name="invalid_transport_schema"
        )

    bad_hash = dict(_records()[0])
    bad_hash["update_hash"] = "not-a-hash"
    with pytest.raises(ValueError, match="update_hash"):
        build_signed_transport_envelopes((bad_hash,))

    envelopes = build_signed_transport_envelopes(_records())
    replay = replay_federated_transport_batch(envelopes)
    json.loads(json.dumps(replay.to_audit_record(), allow_nan=False))


def _live_declaration() -> dict[str, object]:
    return {
        "transport": "rest",
        "endpoint": "https://transport.local/replay",
        "owner": "node-owner-a",
        "auth_policy": "mtls+token",
        "tls": True,
        "replay_supported": True,
        "operator_approved": True,
    }


def _jsonl_declaration() -> dict[str, object]:
    return {
        "transport": "jsonl",
        "endpoint": "review-replays/preflight.jsonl",
        "replay_supported": True,
        "local_path_evidence": "review-replays/preflight.jsonl",
    }


def _replay_ledger() -> FederatedTransportReplayLedger:
    return replay_federated_transport_batch(
        build_signed_transport_envelopes(_records())
    )


def _as_json(record: dict[str, object]) -> str:
    return json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("name", federated_transport_preflight.__all__)
def test_transport_module_still_offers_the_preflight_names(name: str) -> None:
    """The names of the preflight module can be imported from the transport module."""
    assert name in federated_transport.__all__
    assert getattr(federated_transport, name) is getattr(
        federated_transport_preflight, name
    )


def test_transport_preflight_manifest_is_deterministic_and_review_only() -> None:
    manifest_a = build_transport_deployment_preflight_manifest(
        _live_declaration(),
        replay_ledger=_replay_ledger(),
    )
    manifest_b = build_transport_deployment_preflight_manifest(
        _live_declaration(),
        replay_ledger=_replay_ledger(),
    )

    assert manifest_a == manifest_b
    assert manifest_a.preflight_hash == manifest_b.preflight_hash
    assert manifest_a.transport_execution_permitted is False
    assert manifest_a.raw_data_export_permitted is False
    assert manifest_a.operator_review_required is True
    assert manifest_a.non_actuating is True
    _as_json(manifest_a.to_audit_record())


def test_transport_preflight_manifest_accepts_live_preflight_with_prerequisites() -> (
    None
):
    manifest = build_transport_deployment_preflight_manifest(
        _live_declaration(),
        replay_ledger=_replay_ledger(),
    )
    assert manifest.transport == "rest"
    assert manifest.replay_ledger_hash == _replay_ledger().replay_hash
    assert manifest.transport_endpoint == "https://transport.local/replay"
    assert manifest.transport == "rest"
    assert manifest.operator_review_required is True
    assert manifest.transport_audit_record[0][0] == "transport"
    valid = validate_transport_deployment_preflight_manifest(manifest)
    assert isinstance(valid, FederatedTransportDeploymentPreflightManifest)


def test_transport_preflight_manifest_blocks_live_without_prerequisites() -> None:
    base = _live_declaration()
    replay_ledger = _replay_ledger()

    missing_owner = dict(base)
    missing_owner.pop("owner")
    with pytest.raises(ValueError, match="owner"):
        build_transport_deployment_preflight_manifest(
            missing_owner, replay_ledger=replay_ledger
        )

    missing_auth = dict(base)
    missing_auth.pop("auth_policy")
    with pytest.raises(ValueError, match="auth_policy"):
        build_transport_deployment_preflight_manifest(
            missing_auth, replay_ledger=replay_ledger
        )

    missing_tls = dict(base)
    missing_tls["tls"] = False
    with pytest.raises(ValueError, match="TLS"):
        build_transport_deployment_preflight_manifest(
            missing_tls, replay_ledger=replay_ledger
        )

    missing_approval = dict(base)
    missing_approval["operator_approved"] = False
    with pytest.raises(ValueError, match="operator approval"):
        build_transport_deployment_preflight_manifest(
            missing_approval, replay_ledger=replay_ledger
        )


def test_transport_preflight_manifest_offline_jsonl_requires_replay_and_path() -> None:
    replay_ledger = _replay_ledger()
    manifest = build_transport_deployment_preflight_manifest(
        _jsonl_declaration(), replay_ledger=replay_ledger
    )
    assert manifest.transport == "jsonl"
    assert manifest.transport_endpoint == "review-replays/preflight.jsonl"
    assert manifest.transport_execution_permitted is False
    assert manifest.replay_ledger_hash == replay_ledger.replay_hash
    assert manifest.transport_audit_record[7][0] == "local_path_evidence"
    _as_json(manifest.to_audit_record())

    offline_without_path = dict(_jsonl_declaration())
    offline_without_path.pop("local_path_evidence")
    with pytest.raises(ValueError, match="local_path_evidence"):
        build_transport_deployment_preflight_manifest(
            offline_without_path, replay_ledger=replay_ledger
        )

    offline_without_replay = dict(_jsonl_declaration())
    offline_without_replay["replay_supported"] = False
    with pytest.raises(ValueError, match="replay support"):
        build_transport_deployment_preflight_manifest(
            offline_without_replay, replay_ledger=replay_ledger
        )


def test_transport_preflight_manifest_rejects_invalid_schema_transport_and_input() -> (
    None
):
    replay_ledger = _replay_ledger()

    with pytest.raises(ValueError, match="schema_name"):
        build_transport_deployment_preflight_manifest(
            _live_declaration(),
            schema_name="invalid_schema",
            replay_ledger=replay_ledger,
        )

    unsupported = dict(_live_declaration())
    unsupported["transport"] = "udp"
    with pytest.raises(ValueError, match="transport must be one of"):
        build_transport_deployment_preflight_manifest(
            unsupported, replay_ledger=replay_ledger
        )

    non_mapping_declaration: object = "udp"
    with pytest.raises(ValueError, match="must be a mapping"):
        _build_preflight_untyped(non_mapping_declaration, replay_ledger=replay_ledger)


def test_transport_preflight_manifest_stable_hash_is_sensitive_to_input() -> None:
    first = build_transport_deployment_preflight_manifest(
        _live_declaration(),
        replay_ledger=_replay_ledger(),
    )
    changed = build_transport_deployment_preflight_manifest(
        {**_live_declaration(), "endpoint": "https://transport.local/replay-v2"},
        replay_ledger=_replay_ledger(),
    )

    assert first.preflight_hash != changed.preflight_hash
    _as_json(first.to_audit_record())
    _as_json(changed.to_audit_record())


# ---------------------------------------------------------------------
# Node update record rejection surface (build_signed_transport_envelopes)
# ---------------------------------------------------------------------

_MISSING = object()


def _one_record(**overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "node_id": "node-a",
        "policy_delta": {"K": 0.1},
        "sample_count": 100,
        "local_loss": 0.21,
        "previous_audit_hash": "a" * 64,
        "privacy_epsilon_spent": 0.4,
        "clipped_l2_norm": 0.25,
        "clip_scale": 1.0,
        "accepted": True,
        "rejection_reasons": [],
        "update_hash": "a" * 64,
    }
    for key, value in overrides.items():
        if value is _MISSING:
            del record[key]
        else:
            record[key] = value
    return record


@pytest.mark.parametrize(
    ("container", "match"),
    [
        ("not-a-sequence", "must be a sequence of mappings"),
        (123, "must be a sequence of mappings"),
        ((), "must be non-empty"),
    ],
)
def test_build_envelopes_rejects_bad_container(container: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _build_envelopes_untyped(container)


def test_build_envelopes_rejects_bad_schema_version() -> None:
    with pytest.raises(ValueError, match="schema_version must be one of"):
        build_signed_transport_envelopes(_records(), schema_version="9.9")


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"node_id": ""}, "node_id must be non-empty"),
        ({"node_id": 5}, "node_id must be a text value"),
        ({"sample_count": -1}, "sample_count must be >= 0"),
        ({"sample_count": 1.5}, "sample_count must be an integer"),
        ({"sample_count": True}, "sample_count must be an integer"),
        ({"local_loss": "x"}, "local_loss must be a finite number"),
        ({"local_loss": float("inf")}, "local_loss must be finite"),
        ({"accepted": "yes"}, "accepted must be a boolean"),
        ({"rejection_reasons": "nope"}, "rejection_reasons must be a sequence of text"),
        (
            {"previous_audit_hash": "short"},
            "previous_audit_hash must be a 64-character",
        ),
        ({"update_hash": "short"}, "update_hash must be a 64-character"),
        ({"node_id": _MISSING}, "missing required keys: node_id"),
    ],
)
def test_build_envelopes_rejects_corrupt_update_record(
    overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        build_signed_transport_envelopes((_one_record(**overrides),))


@pytest.mark.parametrize(
    ("policy_delta", "match"),
    [
        ({}, "policy_delta must be non-empty"),
        (5, "policy_delta must be a mapping"),
        ([[1, 2, 3]], "policy_delta must be mapping entries or key-value pairs"),
        ([[5, 0.1]], "policy_delta keys must be text"),
        ({"K": "x"}, r"policy_delta\[K\] must be a finite number"),
    ],
)
def test_build_envelopes_rejects_bad_policy_delta(
    policy_delta: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        build_signed_transport_envelopes((_one_record(policy_delta=policy_delta),))


def test_build_envelopes_rejects_non_mapping_record_and_non_text_key() -> None:
    non_mapping_records: object = ("not-a-mapping",)
    non_text_key_records: object = ({1: "x"},)
    with pytest.raises(ValueError, match="must be a mapping"):
        _build_envelopes_untyped(non_mapping_records)
    with pytest.raises(ValueError, match="keys must be text"):
        _build_envelopes_untyped(non_text_key_records)


# ---------------------------------------------------------------------
# Batch validation rejection surface (validate_federated_transport_batch)
# ---------------------------------------------------------------------


def _envelopes() -> tuple[FederatedTransportEnvelope, ...]:
    return build_signed_transport_envelopes(_records())


@pytest.mark.parametrize(
    ("envelopes", "match"),
    [
        ("not-a-sequence", "must be a sequence of transport envelopes"),
        ((), "must be non-empty"),
    ],
)
def test_validate_batch_rejects_bad_container(envelopes: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _validate_batch_untyped(envelopes)


def test_validate_batch_rejects_bad_first_schema() -> None:
    envelopes = _envelopes()
    with pytest.raises(ValueError, match="schema_name must be one of"):
        validate_federated_transport_batch((replace(envelopes[0], schema_name="bad"),))
    with pytest.raises(ValueError, match="schema_version must be one of"):
        validate_federated_transport_batch(
            (replace(envelopes[0], schema_version="9.9"),)
        )


def test_validate_batch_rejects_non_envelope_member() -> None:
    envelopes = _envelopes()
    mixed_batch: object = (envelopes[0], "not-an-envelope")
    with pytest.raises(ValueError, match="must be FederatedTransportEnvelope"):
        _validate_batch_untyped(mixed_batch)


@pytest.mark.parametrize(
    ("index", "overrides", "match"),
    [
        (1, {"schema_name": "other"}, "mixed schema_name"),
        (1, {"schema_version": "9.9"}, "mixed schema_version"),
        (1, {"batch_id": "other"}, "mixed batch_id"),
        (1, {"sequence_position": 99}, "contiguous sequence_position"),
        (0, {"node_id": ""}, "node_id must be non-empty"),
        (0, {"node_update_audit_hash": "short"}, "invalid node_update_audit_hash"),
        (0, {"envelope_hash": "short"}, "invalid envelope_hash"),
        (0, {"envelope_signature": "short"}, "invalid envelope_signature"),
        (0, {"transport_execution_permitted": True}, "transport_execution_permitted"),
        (0, {"raw_data_export_permitted": True}, "raw_data_export_permitted"),
        (
            0,
            {"operator_review_required": False},
            "operator_review_required must be True",
        ),
        (0, {"node_update_audit_hash": "b" * 64}, "node update hash mismatch"),
        (0, {"envelope_signature": "b" * 64}, "signature mismatch"),
        (0, {"envelope_hash": "c" * 64}, "hash mismatch"),
    ],
)
def test_validate_batch_rejects_corrupt_envelope(
    index: int, overrides: dict[str, object], match: str
) -> None:
    envelopes = list(_envelopes())
    envelopes[index] = _replace_envelope(envelopes[index], **overrides)
    with pytest.raises(ValueError, match=match):
        validate_federated_transport_batch(tuple(envelopes))


def _as_canonical(value: object) -> object:
    """Return ``value`` as the transport hashes it: every number is a float."""
    if isinstance(value, dict):
        return {key: _as_canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_canonical(item) for item in value]
    if isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def _forged(
    envelope: FederatedTransportEnvelope, **overrides: object
) -> FederatedTransportEnvelope:
    """Return a changed envelope whose digests anybody can compute."""
    changed = _replace_envelope(envelope, **overrides)
    signature = _stable_hash(
        {
            "schema_name": changed.schema_name,
            "schema_version": changed.schema_version,
            "batch_id": changed.batch_id,
            "sequence_position": float(changed.sequence_position),
            "node_id": changed.node_id,
            "node_sequence": float(changed.node_sequence),
            "parent_hash": changed.parent_envelope_hash,
            "node_update_hash": changed.node_update_audit_hash,
            "node_update_record": _as_canonical(changed.node_update_audit_record),
            "transport_execution_permitted": False,
            "raw_data_export_permitted": False,
            "operator_review_required": True,
        }
    )
    return _replace_envelope(
        changed,
        envelope_signature=signature,
        envelope_hash=_stable_hash(
            {"envelope_id": changed.envelope_id, "envelope_signature": signature}
        ),
    )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"node_id": "node-forged"}, "'node-forged' carries the update of node"),
        ({"envelope_id": "chosen"}, "envelope_id 'chosen' does not follow"),
        ({"envelope_id": ""}, "envelope_id '' does not follow"),
    ],
)
def test_validate_batch_rejects_a_forged_identity(
    overrides: dict[str, object], match: str
) -> None:
    first = _envelopes()[0]
    assert _forged(first) == first

    with pytest.raises(ValueError, match=match):
        validate_federated_transport_batch((_forged(first, **overrides),))


# ---------------------------------------------------------------------
# Preflight build rejection surface
# ---------------------------------------------------------------------


def test_build_preflight_rejects_bad_schema_version() -> None:
    with pytest.raises(ValueError, match="schema_version must be one of"):
        build_transport_deployment_preflight_manifest(
            _live_declaration(),
            schema_version="9.9",
            replay_ledger=_replay_ledger(),
        )


@pytest.mark.parametrize(
    ("ledger", "match"),
    [
        ("not-a-ledger", "replay_ledger must be a FederatedTransportReplayLedger"),
    ],
)
def test_build_preflight_rejects_non_ledger(ledger: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _build_preflight_untyped(_live_declaration(), replay_ledger=ledger)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"schema_name": "other"}, "replay_ledger.schema_name must match"),
        ({"schema_version": "9.9"}, "replay_ledger.schema_version must match"),
        ({"batch_id": ""}, "replay_ledger.batch_id must be non-empty"),
        ({"replay_hash": "short"}, "replay_ledger.replay_hash must be a SHA-256"),
    ],
)
def test_build_preflight_rejects_corrupt_ledger(
    overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        build_transport_deployment_preflight_manifest(
            _live_declaration(),
            replay_ledger=_replace_ledger(_replay_ledger(), **overrides),
        )


def test_build_preflight_accepts_matching_tls_and_secure_channel() -> None:
    declaration = {**_live_declaration(), "tls": True, "secure_channel": True}
    manifest = build_transport_deployment_preflight_manifest(
        declaration, replay_ledger=_replay_ledger()
    )
    secure_channel = dict(manifest.transport_audit_record)["secure_channel"]
    assert secure_channel is True


def test_build_preflight_rejects_batch_id_mismatch() -> None:
    with pytest.raises(ValueError, match="batch_id must match replay_ledger.batch_id"):
        build_transport_deployment_preflight_manifest(
            _live_declaration(),
            batch_id="a" * 64,
            replay_ledger=_replay_ledger(),
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"replay_supported": False}, "replay support must be true for live"),
        ({1: "x"}, "transport declaration keys must be text"),
        ({"surprise": "x"}, "unsupported transport declaration key"),
        ({"tls": True, "secure_channel": False}, "tls and secure_channel values"),
    ],
)
def test_build_preflight_rejects_bad_live_declaration(
    overrides: dict[object, object], match: str
) -> None:
    declaration: dict[object, object] = dict(_live_declaration().items())
    declaration.update(overrides)
    with pytest.raises(ValueError, match=match):
        _build_preflight_untyped(declaration, replay_ledger=_replay_ledger())


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"owner": "node-owner-a"}, "owner is not permitted for jsonl"),
        ({"auth_policy": "mtls"}, "auth_policy is not permitted for jsonl"),
        ({"tls": True}, "TLS is not applicable to jsonl"),
    ],
)
def test_build_preflight_rejects_bad_jsonl_declaration(
    overrides: dict[str, object], match: str
) -> None:
    declaration = {**_jsonl_declaration(), **overrides}
    with pytest.raises(ValueError, match=match):
        build_transport_deployment_preflight_manifest(
            declaration, replay_ledger=_replay_ledger()
        )


# ---------------------------------------------------------------------
# Preflight manifest validation rejection surface
# ---------------------------------------------------------------------


def _valid_manifest() -> FederatedTransportDeploymentPreflightManifest:
    return build_transport_deployment_preflight_manifest(
        _live_declaration(), replay_ledger=_replay_ledger()
    )


def test_validate_preflight_rejects_non_manifest() -> None:
    non_manifest: object = "not-a-manifest"
    with pytest.raises(ValueError, match="must be a FederatedTransport"):
        _validate_preflight_untyped(non_manifest)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"schema_name": "bad"}, "schema_name must be one of"),
        ({"schema_version": "9.9"}, "schema_version must be one of"),
        ({"batch_id": ""}, "batch_id must be non-empty"),
        ({"replay_ledger_hash": "short"}, "replay_ledger_hash must be a SHA-256"),
        ({"transport_audit_hash": "short"}, "transport_audit_hash must be a SHA-256"),
        ({"preflight_signature": "short"}, "preflight_signature must be a SHA-256"),
        ({"preflight_hash": "short"}, "preflight_hash must be a SHA-256"),
        ({"transport_execution_permitted": True}, "transport_execution_permitted"),
        ({"raw_data_export_permitted": True}, "raw_data_export_permitted"),
        ({"operator_review_required": False}, "operator_review_required must be True"),
        ({"non_actuating": False}, "non_actuating must be True"),
        ({"transport": "jsonl"}, "transport mismatch"),
        (
            {"transport_endpoint": "https://other.local/x"},
            "transport_endpoint mismatch",
        ),
        ({"preflight_signature": "a" * 64}, "preflight_signature mismatch"),
        ({"transport_audit_hash": "a" * 64}, "transport_audit_hash mismatch"),
        ({"preflight_id": "a" * 64}, "preflight_id mismatch"),
        ({"preflight_hash": "a" * 64}, "preflight_hash mismatch"),
    ],
)
def test_validate_preflight_rejects_corrupt_manifest(
    overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        validate_transport_deployment_preflight_manifest(
            _replace_manifest(_valid_manifest(), **overrides)
        )
