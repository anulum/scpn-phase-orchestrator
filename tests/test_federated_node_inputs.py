# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — what one node can do to a federated review

"""One node cannot stand in for several, and no number escapes the checks.

The aggregation counted updates, not nodes: three updates of one node met a
minimum of three nodes, and a node that sent eight outvoted two others. An
integer beyond the range of a float ended in ``OverflowError`` instead of a
refusal, and the square of a large value turned an update into zeros.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

import pytest

from scpn_phase_orchestrator.supervisor.federated import (
    build_federated_meta_orchestrator_manifest,
)
from scpn_phase_orchestrator.supervisor.federated_dp_noise_service import (
    DpNoiseNodePrivacyBudget,
    DpNoiseServiceRequestManifest,
)
from scpn_phase_orchestrator.supervisor.federated_secure_aggregation import (
    build_federated_secure_aggregation_manifest,
)
from scpn_phase_orchestrator.supervisor.federated_transport import (
    build_signed_transport_envelopes,
)

_TOO_LARGE = 10**400


def _sealed(record: dict[str, Any]) -> str:
    """Return the hash that seals a record."""
    text = json.dumps(record, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _update(node: str, value: float, **fields: Any) -> dict[str, Any]:
    """Return the update of a node."""
    return {
        "node_id": node,
        "policy_delta": {"K": value, "zeta": 0.0},
        "sample_count": 10,
        "local_loss": 0.1,
        "previous_audit_hash": "a" * 64,
        "privacy_epsilon_spent": 1.0,
        **fields,
    }


def _commitment(node: str, value: float, share: float) -> dict[str, Any]:
    """Return the commitment of a node whose share hash covers ``share``."""
    text = f"commit-{node}"
    delta = [["K", share], ["zeta", 0.0]]
    return {
        "node_id": node,
        "masked_policy_delta": {"K": value, "zeta": 0.0},
        "sample_count": 10,
        "share_commitment": text,
        "share_commitment_hash": _sealed({"node_id": node, "share_commitment": text}),
        "share_hash": _sealed({"node_id": node, "masked_policy_delta": delta}),
    }


@pytest.mark.parametrize(
    ("nodes", "repeated"),
    [
        (["one", "one", "one"], ["one"]),
        (["a", "b", "c", "c", " c "], ["c"]),
        (["a", "b", "a", "c", "b"], ["a", "b"]),
    ],
)
def test_a_node_counts_once(nodes: list[str], repeated: list[str]) -> None:
    """A second update of a node is refused, and the refusal names the node."""
    with pytest.raises(ValueError, match="node_id must be unique") as refused:
        build_federated_meta_orchestrator_manifest([_update(n, 0.5) for n in nodes])
    assert str(refused.value).endswith(f"duplicated: {repeated}")


def test_too_few_nodes_give_no_aggregate() -> None:
    """Two nodes do not meet a minimum of three; a third one does."""
    updates = [_update("a", 0.1), _update("b", 0.2)]
    report = build_federated_meta_orchestrator_manifest(updates)
    assert (report.accepted_node_count, report.total_sample_count) == (2, 0)
    assert dict(report.aggregate_delta) == {"K": 0.0, "zeta": 0.0}
    report = build_federated_meta_orchestrator_manifest([*updates, _update("c", 0.3)])
    assert dict(report.aggregate_delta) == pytest.approx({"K": 0.2, "zeta": 0.0})


@pytest.mark.parametrize("value", [1e200, -1e200, 1e308])
def test_a_large_update_is_clipped_and_not_erased(value: float) -> None:
    """The clipped update keeps its direction and has the norm it states."""
    report = build_federated_meta_orchestrator_manifest(
        [_update("a", value)], clipping_norm=0.5, min_node_count=1
    )
    update = report.node_updates[0]
    assert dict(update.policy_delta)["K"] == pytest.approx(0.5 if value > 0 else -0.5)
    assert update.clipped_l2_norm == 0.5
    assert update.clip_scale > 0.0


def test_a_large_masked_delta_is_clipped_and_not_erased() -> None:
    """The secure aggregation keeps the direction of a clipped delta as well."""
    nodes = [_commitment(n, 0.5, 0.5) for n in "abc"]
    manifest = build_federated_secure_aggregation_manifest(
        [*nodes, _commitment("d", 1e200, 1.0)], min_node_count=3
    )
    clipped = manifest.node_commitments[3]
    assert dict(clipped.masked_policy_delta)["K"] == pytest.approx(1.0)
    assert clipped.rejection_reasons == ("masked_delta_clipped",)


def _aggregate(**fields: Any) -> object:
    return build_federated_meta_orchestrator_manifest([_update("a", 0.5, **fields)])


def _aggregate_securely(**fields: Any) -> object:
    node = _commitment("a", 0.5, 0.5) | fields
    return build_federated_secure_aggregation_manifest([node], min_node_count=1)


def _transport(**fields: Any) -> object:
    report = build_federated_meta_orchestrator_manifest([_update("a", 0.5)])
    record = report.node_updates[0].to_audit_record() | fields
    record["update_hash"] = _sealed(
        {key: value for key, value in record.items() if key != "update_hash"}
    )
    return build_signed_transport_envelopes([record], {"a": "key-a"})


@pytest.mark.parametrize(
    ("build", "fields", "message"),
    [
        (_aggregate, {"local_loss": _TOO_LARGE}, "local_loss must be finite"),
        (
            _aggregate,
            {"policy_delta": {"K": _TOO_LARGE}},
            r"policy_delta\[K\] must be finite",
        ),
        (
            _aggregate_securely,
            {"masked_policy_delta": {"K": -_TOO_LARGE}},
            r"policy_delta\[K\] must be a finite float",
        ),
        (_transport, {"local_loss": _TOO_LARGE}, "local_loss must be finite"),
    ],
)
def test_an_integer_beyond_a_float_is_refused(
    build: Callable[..., object], fields: dict[str, Any], message: str
) -> None:
    """The refusal is the one for any number that is not finite."""
    with pytest.raises(ValueError, match=message):
        build(**fields)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("epsilon", "epsilon must be a finite float"),
        ("delta", "delta must be a finite float"),
        ("sensitivity", "sensitivity must be a finite float"),
        ("noise_multiplier", "noise_multiplier must be a finite float"),
        ("epsilon_spent", "node epsilon spent must be a finite non-negative real"),
    ],
)
def test_a_noise_request_refuses_an_integer_beyond_a_float(
    field: str, message: str
) -> None:
    """The request is refused with the message for any number that is not finite."""
    request: dict[str, Any] = {
        "epsilon": 2.5,
        "delta": 1e-6,
        "sensitivity": 1.75,
        "noise_multiplier": 0.9,
        "node_count": 1,
        "seed_hash": "a" * 64,
        "policy_keys": ("alpha",),
        "node_budgets": (DpNoiseNodePrivacyBudget("a", 0.5),),
    }
    if field == "epsilon_spent":
        request["node_budgets"] = (DpNoiseNodePrivacyBudget("a", _TOO_LARGE),)
    else:
        request[field] = _TOO_LARGE
    with pytest.raises(ValueError, match=message):
        DpNoiseServiceRequestManifest(**request)
