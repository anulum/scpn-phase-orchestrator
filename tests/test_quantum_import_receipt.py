# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests of the import receipt envelope and reader profiles

"""The import receipt envelope against the producer's exact receipt bytes.

Fixtures under ``tests/fixtures/quantum_import_receipt`` are exact bytes: the
three source edges, the three pre-matrix records stored by the old package, the
three matrix-bearing receipts written by the encoder, those receipts after an
ordinary Node parse and re-serialisation, and the envelopes SPO built for the
six genuine receipts with their expected identities.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest

from scpn_phase_orchestrator.adapters import quantum_import_receipt as q
from scpn_phase_orchestrator.adapters.quantum_control_bridge import (
    QuantumControlBridge,
    encode_scpn_upde_import_v2,
    read_scpn_upde_import_v2,
    read_scpn_upde_import_v2_pre_matrix,
)
from scpn_phase_orchestrator.adapters.quantum_import_receipt import (
    ImportReceiptError,
    build_import_receipt_envelope,
    receive_import_receipt,
    verify_import_receipt_against_source,
)

FIXTURES = Path(__file__).parent / "fixtures" / "quantum_import_receipt"
EXPECTED: dict[str, dict[str, object]] = json.loads(
    (FIXTURES / "expected.json").read_bytes()
)
NAMES = ("single", "single_refined", "strang")
FOLDER = {
    q.PRE_MATRIX_PROFILE: "pre_matrix",
    q.MATRIX_BEARING_PROFILE: "matrix_bearing",
}
SUFFIX = {"pre_matrix": "record", "matrix_bearing": "wire"}
PRE_ISSUER = (
    "2259488a5627f6883448cbf377bcd1f06dc1836e",
    "55e42fa292ecb9c7c048097b1344c7866df5b4c3e0e55ec409aaa647e8284bc2",
)
MATRIX_ISSUER = (
    "dae01750300ec92af6691709f20eb72e570a3824",
    "cde9b70283e6b9f8809152b790596822a7d81e48661a9880ebe78afcb038807a",
)


def _short_id(value: object) -> str | None:
    """Name a long byte or text parameter by its type and length.

    pytest otherwise spells the whole value into the test ID; with ``-v`` a
    512 KiB ID held the Windows CI console for minutes per test.
    """
    if isinstance(value, (bytes, str)) and len(value) > 64:
        return f"{type(value).__name__}-{len(value)}"
    return None


def _edge(name: str) -> bytes:
    return (FIXTURES / "edges" / f"{name}.edge.json").read_bytes()


def _receipt(folder: str, name: str) -> bytes:
    return (FIXTURES / folder / f"{name}.{SUFFIX[folder]}.json").read_bytes()


def _envelope(folder: str, name: str) -> bytes:
    return (FIXTURES / "envelopes" / f"{folder}.{name}.envelope.json").read_bytes()


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def _edited(envelope: bytes, edit: Callable[[dict[str, object]], None]) -> bytes:
    document = json.loads(envelope)
    edit(document)
    return _canonical(document)


def _rebind(envelope: bytes, receipt: bytes) -> bytes:
    """Return the envelope relinked to other receipt bytes (custody fields only)."""

    def relink(document: dict[str, object]) -> None:
        link = document["receipt"]
        assert isinstance(link, dict)
        link["sha256"] = hashlib.sha256(receipt).hexdigest()
        link["length"] = len(receipt)

    return _edited(envelope, relink)


def _rehashed_matrix_receipt(edit: Callable[[dict[str, object]], None]) -> bytes:
    """Return a matrix-bearing receipt edited, rehashed and canonically re-encoded."""
    record = json.loads(_receipt("matrix_bearing", "single"))
    edit(record)
    body = {
        key: value
        for key, value in record.items()
        if key not in {"coupling_state", "compiler_manifest", "import_sha256"}
    }
    record["import_sha256"] = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return _canonical(record)


CASES = [(profile, name) for profile in FOLDER for name in NAMES]


@pytest.mark.parametrize(("profile", "name"), CASES)
def test_each_genuine_receipt_is_read_under_its_profile(
    profile: str, name: str
) -> None:
    folder = FOLDER[profile]
    expected = EXPECTED[f"{folder}.{name}"]
    envelope = _envelope(folder, name)
    reading = receive_import_receipt(envelope, _receipt(folder, name))
    assert reading.profile == profile
    assert reading.envelope_sha256 == expected["envelope_sha256"]
    assert reading.receipt_sha256 == expected["receipt_sha256"]
    assert reading.receipt_length == expected["receipt_length"]
    for key in ("import_sha256", "compiler_manifest_sha256", "qasm_sha256"):
        assert reading.subject[key] == expected[key]
    assert reading.subject["compiler_status"] == expected["compiler_status"]
    assert reading.source["edge_sha256"] == expected["edge_sha256"]
    assert reading.issuer_routing == "registered-historical"
    assert dict(reading.statuses) == {
        "local_consistency": "verified",
        "issuer_authority": "not-established",
        "source_reimport": "not-attempted",
        "predecessor": "none",
    }
    assert reading.qpu_execution_permitted is False
    assert reading.actuation_permitted is False
    if profile == q.PRE_MATRIX_PROFILE:
        assert reading.coupling_knm is None
        assert reading.coupling_state() is None
        assert reading.lineage["kind"] == "offline-projection"
    else:
        state = reading.coupling_state()
        assert state is not None
        assert state.knm.tolist() == json.loads(_receipt(folder, name))["coupling_knm"]


@pytest.mark.parametrize(("profile", "name"), CASES)
def test_the_builder_reproduces_each_fixture_envelope(profile: str, name: str) -> None:
    folder = FOLDER[profile]
    commit, bridge = PRE_ISSUER if profile == q.PRE_MATRIX_PROFILE else MATRIX_ISSUER
    built = build_import_receipt_envelope(
        _receipt(folder, name),
        profile=profile,
        source_artifact=_edge(name),
        provenance=f"fixture:edges/{name}.edge.json",
        source_commit=commit,
        bridge_source_sha256=bridge,
        issuer_version="1.5.0",
        lineage_kind="offline-projection" if folder == "pre_matrix" else "issued",
    )
    assert built == _envelope(folder, name)


@pytest.mark.parametrize(("profile", "name"), CASES)
def test_each_receipt_reimports_from_its_source_edge(profile: str, name: str) -> None:
    folder = FOLDER[profile]
    reading = receive_import_receipt(_envelope(folder, name), _receipt(folder, name))
    outcome = verify_import_receipt_against_source(reading, _edge(name))
    assert (outcome.status, outcome.subreason) == ("verified", None)


def test_each_reader_refuses_the_other_body() -> None:
    for name in NAMES:
        old = json.loads(_receipt("pre_matrix", name))
        new = json.loads(_receipt("matrix_bearing", name))
        assert read_scpn_upde_import_v2_pre_matrix(old)["import_sha256"]
        assert read_scpn_upde_import_v2(new)["import_sha256"]
        with pytest.raises(ValueError, match="pre-matrix v2 body"):
            read_scpn_upde_import_v2_pre_matrix(new)
        with pytest.raises(ValueError, match="differ from v2"):
            read_scpn_upde_import_v2(old)


def test_a_matrix_bearing_body_declared_pre_matrix_conflicts_then_restores() -> None:
    receipt = _receipt("matrix_bearing", "single")

    def declare_pre_matrix(document: dict[str, object]) -> None:
        link, issuer = document["receipt"], document["issuer"]
        assert isinstance(link, dict) and isinstance(issuer, dict)
        link["profile"] = q.PRE_MATRIX_PROFILE
        issuer["source_commit"], issuer["bridge_source_sha256"] = PRE_ISSUER

    crossed = _edited(_envelope("matrix_bearing", "single"), declare_pre_matrix)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(crossed, receipt)
    assert caught.value.reason == "conflicting-shape-revision"
    restored = receive_import_receipt(_envelope("matrix_bearing", "single"), receipt)
    assert restored.profile == q.MATRIX_BEARING_PROFILE


def test_a_stored_pre_matrix_record_declared_matrix_bearing_is_not_canonical() -> None:
    receipt = _receipt("pre_matrix", "single")

    def declare_matrix(document: dict[str, object]) -> None:
        link, issuer = document["receipt"], document["issuer"]
        assert isinstance(link, dict) and isinstance(issuer, dict)
        link["profile"] = q.MATRIX_BEARING_PROFILE
        issuer["source_commit"], issuer["bridge_source_sha256"] = MATRIX_ISSUER

    crossed = _edited(_envelope("pre_matrix", "single"), declare_matrix)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(crossed, receipt)
    assert (caught.value.reason, caught.value.subreason) == (
        "receipt-bytes",
        "non-canonical",
    )
    assert receive_import_receipt(_envelope("pre_matrix", "single"), receipt)


@pytest.mark.parametrize("name", NAMES)
def test_node_rewritten_bytes_fail_custody_on_length(name: str) -> None:
    rewritten = (FIXTURES / "node_rewritten" / f"{name}.wire.json").read_bytes()
    assert len(rewritten) == len(_receipt("matrix_bearing", name)) - 12
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(_envelope("matrix_bearing", name), rewritten)
    assert (caught.value.reason, caught.value.subreason) == (
        "missing-custody",
        "wrong-length",
    )
    with pytest.raises(ValueError, match="coupling_knm entries must be floats"):
        read_scpn_upde_import_v2(json.loads(rewritten))


def test_same_length_bytes_with_another_digest_fail_custody_on_digest() -> None:
    receipt = _receipt("matrix_bearing", "single")
    index = receipt.index(b'"edge_sha256":"') + len(b'"edge_sha256":"')
    swapped = b"0" if receipt[index : index + 1] != b"0" else b"1"
    altered = receipt[:index] + swapped + receipt[index + 1 :]
    assert len(altered) == len(receipt)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(_envelope("matrix_bearing", "single"), altered)
    assert (caught.value.reason, caught.value.subreason) == (
        "missing-custody",
        "wrong-digest",
    )


@pytest.mark.parametrize("receipt", [None, "not bytes"])
def test_an_absent_receipt_fails_custody(receipt: object) -> None:
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(_envelope("matrix_bearing", "single"), receipt)
    assert (caught.value.reason, caught.value.subreason) == (
        "missing-custody",
        "absent",
    )


def _set(path: tuple[str, ...], value: object) -> Callable[[dict[str, object]], None]:
    def edit(document: dict[str, object]) -> None:
        node: object = document
        for key in path[:-1]:
            assert isinstance(node, dict)
            node = node[key]
        assert isinstance(node, dict)
        node[path[-1]] = value

    return edit


def _drop(key: str) -> Callable[[dict[str, object]], None]:
    def edit(document: dict[str, object]) -> None:
        del document[key]

    return edit


SHAPE_EDITS = [
    ("schema", _set(("schema",), "spo.quantum-control.import-receipt-envelope.v2")),
    ("nested extra member", _set(("issuer", "extra"), 1)),
    ("extra member", _set(("extra",), 1)),
    ("missing member", _drop("lineage")),
    ("qpu permitted", _set(("qpu_execution_permitted",), True)),
    ("actuation permitted", _set(("actuation_permitted",), True)),
    ("receipt length negative", _set(("receipt", "length"), -1)),
    ("receipt length over ceiling", _set(("receipt", "length"), 65537)),
    ("receipt length boolean", _set(("receipt", "length"), True)),
    ("receipt digest uppercase", _set(("receipt", "sha256"), "A" * 64)),
    ("media type", _set(("receipt", "media_type"), "text/plain")),
    ("package", _set(("issuer", "package"), "other")),
    ("commit length", _set(("issuer", "source_commit"), "a" * 39)),
    ("edge schema", _set(("source", "edge_schema"), "knm.scpn-upde.v2")),
    ("artifact length over ceiling", _set(("source", "artifact_length"), 65537)),
    ("empty provenance", _set(("source", "provenance"), "")),
    ("control in provenance", _set(("source", "provenance"), "a\nb")),
    ("subject digest", _set(("subject", "qasm_sha256"), "x")),
    ("lineage kind", _set(("lineage", "kind"), "copied")),
    (
        "issued with projection",
        _set(("lineage", "projection_of"), {"sha256": "a" * 64, "length": 1}),
    ),
    ("predecessor shape", _set(("predecessor",), {"envelope_sha256": "a" * 64})),
    ("profile token", _set(("receipt", "profile"), " bad")),
]


@pytest.mark.parametrize(
    ("label", "edit"), SHAPE_EDITS, ids=[e[0] for e in SHAPE_EDITS]
)
def test_an_envelope_outside_the_closed_shape_is_refused(
    label: str, edit: Callable[[dict[str, object]], None]
) -> None:
    envelope = _edited(_envelope("matrix_bearing", "single"), edit)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(envelope, _receipt("matrix_bearing", "single"))
    assert (caught.value.reason, caught.value.subreason) == (
        "envelope-bytes",
        "shape",
    ), label


def test_offline_projection_lineage_may_name_its_producing_record() -> None:
    receipt = _receipt("pre_matrix", "single")
    producing = {"sha256": "b" * 64, "length": 10}
    envelope = _edited(
        _envelope("pre_matrix", "single"), _set(("lineage", "projection_of"), producing)
    )
    reading = receive_import_receipt(envelope, receipt)
    projection = reading.lineage["projection_of"]
    assert isinstance(projection, Mapping)
    assert dict(projection) == producing


def test_the_envelope_byte_ceiling_is_checked_before_parsing() -> None:
    receipt = _receipt("matrix_bearing", "single")
    at_ceiling = b"[" + b" " * 4094 + b"]"
    assert len(at_ceiling) == 4096
    with pytest.raises(ImportReceiptError) as inside:
        receive_import_receipt(at_ceiling, receipt)
    assert inside.value.subreason == "non-canonical"
    with pytest.raises(ImportReceiptError) as over:
        receive_import_receipt(b"{" * 4097, receipt)
    assert (over.value.reason, over.value.subreason) == (
        "envelope-bytes",
        "over-budget",
    )


def test_the_nesting_ceiling_is_checked_before_any_object_is_built() -> None:
    receipt = _receipt("matrix_bearing", "single")
    with pytest.raises(ImportReceiptError) as at_ceiling:
        receive_import_receipt(b"[" * 16 + b"]" * 16, receipt)
    assert at_ceiling.value.subreason == "shape"
    with pytest.raises(ImportReceiptError) as deep:
        receive_import_receipt(b"[" * 17, receipt)
    assert (deep.value.reason, deep.value.subreason) == ("envelope-bytes", "too-deep")


def test_brackets_inside_strings_do_not_count_as_nesting() -> None:
    assert not q._too_deep(b'["' + b"[" * 40 + b'\\"]', 2)
    assert not q._too_deep(b'["\\"[[[["]', 1)
    assert q._too_deep(b"[[[", 2)


SYNTAX_CASES = [
    ("byte-order mark", "\ufeff{}".encode()),
    ("invalid UTF-8", b'{"a":"\xff"}'),
    ("repeated member", b'{"a":1,"a":1}'),
    ("NaN constant", b'{"a":NaN}'),
    ("truncated", b'{"a":'),
]


@pytest.mark.parametrize(
    ("label", "data"), SYNTAX_CASES, ids=[c[0] for c in SYNTAX_CASES]
)
def test_an_envelope_that_is_not_strict_json_is_refused(
    label: str, data: bytes
) -> None:
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(data, _receipt("matrix_bearing", "single"))
    assert (caught.value.reason, caught.value.subreason) == ("envelope-bytes", "syntax")


@pytest.mark.parametrize("token", [b"3717.0", b"3.717e3", b"37170E-1"])
def test_an_envelope_number_token_that_is_not_an_integer_is_refused(
    token: bytes,
) -> None:
    envelope = _envelope("matrix_bearing", "single")
    altered = envelope.replace(b'"length":3717', b'"length":' + token, 1)
    assert altered != envelope
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(altered, _receipt("matrix_bearing", "single"))
    assert (caught.value.reason, caught.value.subreason) == (
        "envelope-bytes",
        "number-token",
    )


def test_an_envelope_that_is_not_its_canonical_form_is_refused() -> None:
    spaced = _envelope("matrix_bearing", "single").replace(b'":', b'": ', 1)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(spaced, _receipt("matrix_bearing", "single"))
    assert (caught.value.reason, caught.value.subreason) == (
        "envelope-bytes",
        "non-canonical",
    )
    with pytest.raises(ImportReceiptError) as not_bytes:
        receive_import_receipt("{}", _receipt("matrix_bearing", "single"))
    assert not_bytes.value.reason == "envelope-bytes"


PROFILE_EDITS = [
    ("unknown-profile", _set(("receipt", "profile"), "scpn-upde-import-v3")),
    (
        "schema-mismatch",
        _set(("receipt", "inner_schema"), "spo.quantum-control.scpn-upde-import.v1"),
    ),
    ("wrong-issuer", _set(("issuer", "bridge_source_sha256"), "c" * 64)),
    ("wrong-issuer", _set(("issuer", "source_commit"), "d" * 40)),
]


@pytest.mark.parametrize(("subreason", "edit"), PROFILE_EDITS)
def test_an_unsupported_profile_or_issuer_is_refused(
    subreason: str, edit: Callable[[dict[str, object]], None]
) -> None:
    envelope = _edited(_envelope("matrix_bearing", "single"), edit)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(envelope, _receipt("matrix_bearing", "single"))
    assert (caught.value.reason, caught.value.subreason) == (
        "unsupported-profile",
        subreason,
    )


def _running_bridge() -> str:
    return q.running_installation()["bridge_source_sha256"]


def test_a_receipt_issued_by_the_running_installation_is_routed_as_such() -> None:
    receipt = _receipt("matrix_bearing", "single")
    envelope = build_import_receipt_envelope(
        receipt,
        profile=q.MATRIX_BEARING_PROFILE,
        source_artifact=_edge("single"),
        provenance="fixture:edges/single.edge.json",
        source_commit="e" * 40,
    )
    reading = receive_import_receipt(envelope, receipt)
    assert reading.issuer_routing == "running-installation"
    assert reading.issuer["bridge_source_sha256"] == _running_bridge()
    assert reading.statuses["issuer_authority"] == "not-established"


def test_the_running_installation_cannot_issue_a_pre_matrix_receipt() -> None:
    envelope = _edited(
        _envelope("pre_matrix", "single"),
        _set(("issuer", "bridge_source_sha256"), _running_bridge()),
    )
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(envelope, _receipt("pre_matrix", "single"))
    assert (caught.value.reason, caught.value.subreason) == (
        "unsupported-profile",
        "wrong-issuer",
    )
    with pytest.raises(ImportReceiptError) as unknown:
        build_import_receipt_envelope(
            _receipt("pre_matrix", "single"),
            profile="scpn-upde-import-v3",
            source_artifact=_edge("single"),
            provenance="fixture",
            source_commit="e" * 40,
        )
    assert unknown.value.subreason == "unknown-profile"


RECEIPT_CASES = [
    ("too-deep", b"[" * 17 + b"]" * 17),
    ("syntax", b'{"a":NaN}'),
    ("syntax", b'{"a":1,"a":1}'),
]


@pytest.mark.parametrize(("subreason", "receipt"), RECEIPT_CASES)
def test_receipt_bytes_that_cannot_be_read_are_refused(
    subreason: str, receipt: bytes
) -> None:
    envelope = _rebind(_envelope("matrix_bearing", "single"), receipt)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(envelope, receipt)
    assert (caught.value.reason, caught.value.subreason) == ("receipt-bytes", subreason)


def test_a_matrix_bearing_receipt_that_is_not_canonical_is_refused() -> None:
    receipt = _receipt("matrix_bearing", "single").replace(b'":', b'": ', 1)
    envelope = _rebind(_envelope("matrix_bearing", "single"), receipt)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(envelope, receipt)
    assert (caught.value.reason, caught.value.subreason) == (
        "receipt-bytes",
        "non-canonical",
    )


def test_a_receipt_that_is_not_an_object_conflicts_with_its_profile() -> None:
    receipt = b"[]"
    envelope = _rebind(_envelope("matrix_bearing", "single"), receipt)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(envelope, receipt)
    assert caught.value.reason == "conflicting-shape-revision"


def test_a_receipt_its_reader_refuses_is_a_semantic_mismatch() -> None:
    receipt = _rehashed_matrix_receipt(
        _set(("compiler_status",), "single_step_inspection")
    )
    envelope = _rebind(_envelope("matrix_bearing", "single"), receipt)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(envelope, receipt)
    assert (caught.value.reason, caught.value.subreason) == (
        "semantic-mismatch",
        "reader-refused",
    )


@pytest.mark.parametrize(
    ("subreason", "edit"),
    [
        ("subject-mismatch", _set(("subject", "import_sha256"), "a" * 64)),
        ("subject-mismatch", _set(("subject", "qasm_sha256"), "a" * 64)),
        (
            "subject-mismatch",
            _set(("subject", "compiler_status"), "single_step_inspection"),
        ),
        ("source-mismatch", _set(("source", "edge_sha256"), "a" * 64)),
    ],
)
def test_an_envelope_disagreeing_with_its_receipt_is_a_semantic_mismatch(
    subreason: str, edit: Callable[[dict[str, object]], None]
) -> None:
    envelope = _edited(_envelope("matrix_bearing", "single"), edit)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(envelope, _receipt("matrix_bearing", "single"))
    assert (caught.value.reason, caught.value.subreason) == (
        "semantic-mismatch",
        subreason,
    )


def _reading(
    folder: str = "matrix_bearing", name: str = "single"
) -> q.ImportReceiptReading:
    return receive_import_receipt(_envelope(folder, name), _receipt(folder, name))


def test_a_missing_source_is_reported_and_a_restored_one_verifies() -> None:
    reading = _reading()
    assert (
        verify_import_receipt_against_source(reading, None).status == "source-missing"
    )
    assert (
        verify_import_receipt_against_source(reading, _edge("single")).status
        == "verified"
    )


@pytest.mark.parametrize(
    ("subreason", "artifact"),
    [
        ("over-budget", b" " * 65537),
        ("too-deep", b"[" * 17),
        ("wrong-length", b"{}"),
        ("wrong-digest", None),
    ],
    ids=_short_id,
)
def test_a_source_artifact_outside_its_identity_or_bounds_is_refused(
    subreason: str, artifact: bytes | None
) -> None:
    edge = _edge("single")
    data = artifact if artifact is not None else edge.replace(b"0.72", b"0.73", 1)
    assert artifact is not None or len(data) == len(edge)
    outcome = verify_import_receipt_against_source(_reading(), data)
    assert (outcome.status, outcome.subreason) == ("refused", subreason)


def test_the_source_byte_ceiling_admits_its_boundary() -> None:
    outcome = verify_import_receipt_against_source(_reading(), b" " * 65536)
    assert outcome.subreason == "wrong-length"


def test_another_edge_with_a_matching_artifact_identity_is_an_edge_mismatch() -> None:
    receipt = _receipt("matrix_bearing", "single")
    envelope = build_import_receipt_envelope(
        receipt,
        profile=q.MATRIX_BEARING_PROFILE,
        source_artifact=_edge("strang"),
        provenance="fixture:edges/strang.edge.json",
        source_commit=MATRIX_ISSUER[0],
        bridge_source_sha256=MATRIX_ISSUER[1],
        issuer_version="1.5.0",
    )
    reading = receive_import_receipt(envelope, receipt)
    outcome = verify_import_receipt_against_source(reading, _edge("strang"))
    assert (outcome.status, outcome.subreason) == ("refused", "edge-mismatch")


def _forge(
    edit: Callable[[list[list[float]]], None],
) -> Callable[[dict[str, object]], None]:
    def apply(record: dict[str, object]) -> None:
        knm = record["coupling_knm"]
        assert isinstance(knm, list)
        edit(knm)

    return apply


def _diagonal(knm: list[list[float]]) -> None:
    knm[0][0], knm[2][2] = 999.0, -777.0


def _antisymmetric(knm: list[list[float]]) -> None:
    knm[0][1] += 5.0
    knm[1][0] -= 5.0


def _envelope_for(receipt: bytes, edge: bytes) -> bytes:
    return build_import_receipt_envelope(
        receipt,
        profile=q.MATRIX_BEARING_PROFILE,
        source_artifact=edge,
        provenance="fixture:forged",
        source_commit="e" * 40,
    )


def test_a_forged_diagonal_is_consistent_but_fails_source_reimport() -> None:
    receipt = _rehashed_matrix_receipt(_forge(_diagonal))
    assert read_scpn_upde_import_v2(json.loads(receipt))["import_sha256"]
    reading = receive_import_receipt(_envelope_for(receipt, _edge("single")), receipt)
    assert reading.statuses["local_consistency"] == "verified"
    outcome = verify_import_receipt_against_source(reading, _edge("single"))
    assert (outcome.status, outcome.subreason) == ("refused", "reimport-mismatch")


def test_an_antisymmetric_edit_of_a_coupled_pair_is_bound_by_the_manifest() -> None:
    receipt = _rehashed_matrix_receipt(_forge(_antisymmetric))
    with pytest.raises(ValueError, match="does not re-derive"):
        read_scpn_upde_import_v2(json.loads(receipt))


def _digest(value: object) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _two_site_edge(knm: list[list[float]]) -> bytes:
    """Return a valid two-oscillator edge whose K is ``knm``."""
    omega = [1.0, -0.5]
    payload: dict[str, object] = {
        "schema": "knm.scpn-upde.v1",
        "producer": "scpn-quantum-control",
        "consumer": "scpn-phase-orchestrator",
        "scope_envelope": "computational-agreement",
        "claim_boundary": "Synthetic two-site edge; computational agreement only.",
        "n_oscillators": 2,
        "K_nm": knm,
        "omega": omega,
        "trotter": {"time": 0.1, "steps": 1, "order": 1, "dt": 0.1},
        "compiler": {
            "kind": "qiskit-pauli-evolution",
            "num_qubits": 2,
            "depth": 1,
            "operation_counts": {"PauliEvolution": 1},
        },
        "permissions": {"qpu_execution_permitted": False, "actuation_permitted": False},
        "digests": {
            "K_nm_sha256": _digest({"name": "K_nm", "value": knm}),
            "omega_sha256": _digest({"name": "omega", "value": omega}),
        },
    }
    payload["edge_sha256"] = _digest(payload)
    return json.dumps(payload).encode()


@pytest.mark.parametrize(
    ("genuine", "forged"),
    [
        ([[0.0, 0.25], [0.25, 0.0]], [[999.0, 0.25], [0.25, -777.0]]),
        ([[0.0, 0.0], [0.0, 0.0]], [[0.0, 5.0], [-5.0, 0.0]]),
    ],
    ids=["diagonal", "uncoupled-antisymmetric-pair"],
)
def test_the_forgeries_the_manifest_cannot_see_fail_source_reimport(
    genuine: list[list[float]], forged: list[list[float]]
) -> None:
    edge = _two_site_edge(genuine)
    issued = QuantumControlBridge(2).import_scpn_upde_edge_v2(json.loads(edge))
    record = json.loads(encode_scpn_upde_import_v2(issued))
    record["coupling_knm"] = forged
    body = {
        key: value
        for key, value in record.items()
        if key not in {"coupling_state", "compiler_manifest", "import_sha256"}
    }
    record["import_sha256"] = _digest(body)
    receipt = _canonical(record)
    assert read_scpn_upde_import_v2(json.loads(receipt))["import_sha256"]
    reading = receive_import_receipt(_envelope_for(receipt, edge), receipt)
    assert reading.coupling_knm == tuple(tuple(row) for row in forged)
    outcome = verify_import_receipt_against_source(reading, edge)
    assert (outcome.status, outcome.subreason) == ("refused", "reimport-mismatch")
    genuine_receipt = encode_scpn_upde_import_v2(issued)
    genuine_reading = receive_import_receipt(
        _envelope_for(genuine_receipt, edge), genuine_receipt
    )
    assert (
        verify_import_receipt_against_source(genuine_reading, edge).status == "verified"
    )


@pytest.mark.parametrize("folder", ["pre_matrix", "matrix_bearing"])
def test_a_receipt_with_other_manifest_content_fails_source_reimport(
    folder: str,
) -> None:
    other = dataclasses.replace(
        _reading(folder, "single"), manifest_content_sha256="a" * 64
    )
    outcome = verify_import_receipt_against_source(other, _edge("single"))
    assert (outcome.status, outcome.subreason) == ("refused", "reimport-mismatch")


def test_an_unknown_profile_never_verifies_even_with_a_forged_k() -> None:
    forged = dataclasses.replace(
        _reading(),
        profile="bogus-profile",
        coupling_knm=((999.0, 0.0, 0.0), (0.0, 999.0, 0.0), (0.0, 0.0, 999.0)),
    )
    outcome = verify_import_receipt_against_source(forged, _edge("single"))
    assert (outcome.status, outcome.subreason) == ("refused", "unsupported-profile")


@pytest.mark.parametrize("artifact", ["{}", 123, {"edge_sha256": "a"}, ["x"]])
def test_a_source_that_is_not_bytes_is_refused(artifact: object) -> None:
    outcome = verify_import_receipt_against_source(_reading(), artifact)
    assert (outcome.status, outcome.subreason) == ("refused", "not-bytes")


@pytest.mark.parametrize("folder", ["pre_matrix", "matrix_bearing"])
@pytest.mark.parametrize("token", [b"1e999", b"-1e999"])
def test_an_overflowing_float_token_in_a_receipt_is_a_typed_refusal(
    folder: str, token: bytes
) -> None:
    receipt = b'{"x":' + token + b"}"
    envelope = _rebind(_envelope(folder, "single"), receipt)
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(envelope, receipt)
    assert (caught.value.reason, caught.value.subreason) == ("receipt-bytes", "syntax")
    with pytest.raises(ImportReceiptError) as built:
        build_import_receipt_envelope(
            receipt,
            profile=q.PRE_MATRIX_PROFILE
            if folder == "pre_matrix"
            else q.MATRIX_BEARING_PROFILE,
            source_artifact=_edge("single"),
            provenance="fixture",
            source_commit="e" * 40,
        )
    assert built.value.reason == "receipt-bytes"


def test_a_source_with_an_overflowing_float_is_an_edge_mismatch() -> None:
    artifact = b'{"edge_sha256":1e999}'
    reading = dataclasses.replace(
        _reading(),
        source={
            **_reading().source,
            "artifact_sha256": hashlib.sha256(artifact).hexdigest(),
            "artifact_length": len(artifact),
        },
    )
    outcome = verify_import_receipt_against_source(reading, artifact)
    assert (outcome.status, outcome.subreason) == ("refused", "edge-mismatch")


@pytest.mark.parametrize(
    ("receipt", "kwargs", "reason"),
    [
        ("not bytes", {}, "missing-custody"),
        (b" " * 65537, {}, "receipt-bytes"),
        (None, {"source_artifact": "not bytes"}, "envelope-bytes"),
        (
            None,
            {"projection_of": {"sha256": "a" * 64, "length": float("nan")}},
            "envelope-bytes",
        ),
    ],
    ids=[
        "receipt-not-bytes",
        "receipt-over-ceiling",
        "source-not-bytes",
        "unserialisable",
    ],
)
def test_the_builder_refuses_bad_inputs_with_typed_reasons(
    receipt: object, kwargs: dict[str, object], reason: str
) -> None:
    data = _receipt("matrix_bearing", "single") if receipt is None else receipt
    projection = kwargs.get("projection_of")
    with pytest.raises(ImportReceiptError) as caught:
        build_import_receipt_envelope(
            data,
            profile=q.MATRIX_BEARING_PROFILE,
            source_artifact=kwargs.get("source_artifact", _edge("single")),
            provenance="fixture",
            source_commit="e" * 40,
            lineage_kind="offline-projection" if projection is not None else "issued",
            projection_of=projection if isinstance(projection, Mapping) else None,
        )
    assert caught.value.reason == reason


def test_an_unqualified_installation_never_verifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reading = _reading()
    real = q.running_installation()
    monkeypatch.setattr(q, "running_installation", lambda: {**real, "numpy": "1.26.4"})
    outcome = verify_import_receipt_against_source(reading, _edge("single"))
    assert outcome.status == "unqualified-installation"


@pytest.mark.parametrize(
    "artifact",
    [b'{"edge_sha256":', b"[1]"],
    ids=["unparseable", "not-an-object"],
)
def test_a_source_that_is_not_an_edge_is_an_edge_mismatch(artifact: bytes) -> None:
    reading = dataclasses.replace(
        _reading(),
        source={
            **_reading().source,
            "artifact_sha256": hashlib.sha256(artifact).hexdigest(),
            "artifact_length": len(artifact),
        },
    )
    outcome = verify_import_receipt_against_source(reading, artifact)
    assert (outcome.status, outcome.subreason) == ("refused", "edge-mismatch")


def test_an_edge_the_importer_refuses_is_an_edge_mismatch() -> None:
    reading = _reading()
    edge = json.loads(_edge("single"))
    edge["omega"] = edge["omega"][:-1]
    data = json.dumps(edge).encode()
    refreshed = dataclasses.replace(
        reading,
        source={
            **reading.source,
            "artifact_sha256": hashlib.sha256(data).hexdigest(),
            "artifact_length": len(data),
        },
    )
    outcome = verify_import_receipt_against_source(refreshed, data)
    assert (outcome.status, outcome.subreason) == ("refused", "edge-mismatch")


def _successor_envelope() -> tuple[bytes, bytes, dict[str, object]]:
    old_envelope = _envelope("pre_matrix", "single")
    old_receipt = _receipt("pre_matrix", "single")
    predecessor: dict[str, object] = {
        "envelope_sha256": hashlib.sha256(old_envelope).hexdigest(),
        "receipt": {
            "sha256": hashlib.sha256(old_receipt).hexdigest(),
            "length": len(old_receipt),
            "profile": q.PRE_MATRIX_PROFILE,
        },
        "lineage_reference": "fixture:lineage/single-reissued-from-source",
    }
    receipt = _receipt("matrix_bearing", "single")
    envelope = build_import_receipt_envelope(
        receipt,
        profile=q.MATRIX_BEARING_PROFILE,
        source_artifact=_edge("single"),
        provenance="fixture:edges/single.edge.json",
        source_commit=MATRIX_ISSUER[0],
        bridge_source_sha256=MATRIX_ISSUER[1],
        issuer_version="1.5.0",
        predecessor=predecessor,
    )
    return envelope, receipt, predecessor


def test_a_predecessor_is_carried_as_an_annotation_only() -> None:
    envelope, receipt, predecessor = _successor_envelope()
    reading = receive_import_receipt(envelope, receipt)
    assert reading.statuses["predecessor"] == "annotation-only"
    assert reading.statuses["issuer_authority"] == "not-established"
    assert reading.to_dict()["predecessor"] == predecessor
    # A withdrawn predecessor changes nothing here: the route never resolves it.
    assert receive_import_receipt(envelope, receipt).to_dict() == reading.to_dict()


def test_a_cold_restart_reads_the_same_stored_bytes_identically(tmp_path: Path) -> None:
    envelope, receipt, _ = _successor_envelope()
    (tmp_path / "envelope.json").write_bytes(envelope)
    (tmp_path / "receipt.json").write_bytes(receipt)
    program = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from scpn_phase_orchestrator.adapters import quantum_import_receipt as q\n"
        "root = Path(sys.argv[1])\n"
        "reading = q.receive_import_receipt((root / 'envelope.json').read_bytes(),"
        " (root / 'receipt.json').read_bytes())\n"
        "print(json.dumps(reading.to_dict(), sort_keys=True))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
        env=dict(os.environ),
    )
    in_process = receive_import_receipt(envelope, receipt).to_dict()
    assert json.loads(result.stdout) == json.loads(
        json.dumps(in_process, sort_keys=True)
    )


def test_a_reading_is_immutable_and_its_projections_are_detached() -> None:
    reading = _reading()
    field = "profile"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(reading, field, "other")
    for section in (reading.subject, reading.source, reading.issuer, reading.statuses):
        assert not hasattr(section, "__setitem__")
    view = reading.to_dict()
    subject = view["subject"]
    knm = view["coupling_knm"]
    assert isinstance(subject, dict) and isinstance(knm, list)
    subject["import_sha256"] = "a" * 64
    knm[0][0] = 99.0
    assert reading.to_dict() == _reading().to_dict()
    first = reading.coupling_state()
    assert first is not None
    first.knm[0, 0] = 99.0
    second = reading.coupling_state()
    assert second is not None and second.knm[0, 0] != 99.0


def _pre_matrix_record() -> dict[str, object]:
    record: dict[str, object] = json.loads(_receipt("pre_matrix", "single"))
    return record


PRE_MATRIX_REFUSALS: list[tuple[str, Callable[[dict[str, object]], None]]] = [
    (
        "is not the v2 schema",
        _set(("schema",), "spo.quantum-control.scpn-upde-import.v1"),
    ),
    ("must be input_admitted", _set(("status",), "accepted")),
    ("permissions must remain false", _set(("actuation_permitted",), True)),
    ("accepted_schema", _set(("accepted_schema",), "knm.scpn-upde.v2")),
    ("scope_envelope", _set(("scope_envelope",), "physical")),
    ("edge_sha256", _set(("edge_sha256",), "nope")),
    ("different compiler manifest", _set(("compiler_manifest_sha256",), "a" * 64)),
    ("compiler_status differs", _set(("compiler_status",), "single_step_inspection")),
    ("n_oscillators differs", _set(("n_oscillators",), 4)),
    ("does not hash", _set(("import_sha256",), "a" * 64)),
]


@pytest.mark.parametrize(
    ("message", "edit"), PRE_MATRIX_REFUSALS, ids=[r[0] for r in PRE_MATRIX_REFUSALS]
)
def test_the_historical_reader_keeps_its_original_refusals(
    message: str, edit: Callable[[dict[str, object]], None]
) -> None:
    record = copy.deepcopy(_pre_matrix_record())
    edit(record)
    with pytest.raises(ValueError, match=message):
        read_scpn_upde_import_v2_pre_matrix(record)


def test_the_historical_reader_ignores_a_live_coupling_state_as_it_did() -> None:
    record = {**_pre_matrix_record(), "coupling_state": object()}
    assert read_scpn_upde_import_v2_pre_matrix(record)["schema"] == record["schema"]


def test_the_profiles_are_registered_read_only() -> None:
    assert isinstance(q._PROFILES, Mapping)
    assert not hasattr(q._PROFILES, "__setitem__")


def test_a_reading_constructed_with_another_k_fails_source_reimport() -> None:
    reading = _reading()
    assert reading.coupling_knm is not None
    altered = [list(row) for row in reading.coupling_knm]
    altered[0][0] = 999.0
    constructed = dataclasses.replace(
        reading, coupling_knm=tuple(tuple(row) for row in altered)
    )
    outcome = verify_import_receipt_against_source(constructed, _edge("single"))
    assert (outcome.status, outcome.subreason) == ("refused", "reimport-mismatch")


def _remeasured(
    edit: Callable[[dict[str, object]], None],
) -> dict[str, object]:
    """Return the single matrix-bearing record with its manifest edited and rehashed."""
    record: dict[str, object] = json.loads(_receipt("matrix_bearing", "single"))
    manifest = record["compiler_manifest"]
    assert isinstance(manifest, dict)
    edit(manifest)
    body = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    manifest["manifest_sha256"] = _digest(body)
    record["compiler_manifest_sha256"] = manifest["manifest_sha256"]
    rest = {
        key: value
        for key, value in record.items()
        if key not in {"coupling_state", "compiler_manifest", "import_sha256"}
    }
    record["import_sha256"] = _digest(rest)
    return record


def _set_error(value: object) -> Callable[[dict[str, object]], None]:
    def edit(manifest: dict[str, object]) -> None:
        parity = manifest["co_simulation_parity"]
        assert isinstance(parity, dict)
        parity["operator_error"] = value

    return edit


@pytest.mark.parametrize("value", [2.4250282638033242e-15, 0.0, 1e-10])
def test_another_hosts_measurement_with_the_same_verdict_is_admitted(
    value: float,
) -> None:
    record = _remeasured(_set_error(value))
    assert (
        read_scpn_upde_import_v2(record)["compiler_manifest_sha256"]
        == record["compiler_manifest_sha256"]
    )


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (1e-3, "verdict differs"),
        (-1e-15, "finite non-negative"),
        (-0.0, "finite non-negative"),
        (0, "finite non-negative"),
        ("2e-15", "finite non-negative"),
        (True, "finite non-negative"),
        (None, "availability differs"),
    ],
)
def test_a_measurement_contradicting_this_host_is_refused_by_kind(
    value: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        read_scpn_upde_import_v2(_remeasured(_set_error(value)))


def test_a_non_finite_stored_measurement_is_refused() -> None:
    record: dict[str, object] = json.loads(_receipt("matrix_bearing", "single"))
    manifest = record["compiler_manifest"]
    assert isinstance(manifest, dict)
    parity = manifest["co_simulation_parity"]
    assert isinstance(parity, dict)
    parity["operator_error"] = float("inf")
    with pytest.raises(ValueError, match="canonical JSON|finite"):
        read_scpn_upde_import_v2(record)


def test_a_missing_measurement_is_refused() -> None:
    def drop(manifest: dict[str, object]) -> None:
        parity = manifest["co_simulation_parity"]
        assert isinstance(parity, dict)
        del parity["operator_error"]

    with pytest.raises(ValueError, match="availability differs"):
        read_scpn_upde_import_v2(_remeasured(drop))


def test_a_parity_block_of_the_wrong_type_does_not_re_derive() -> None:
    def scramble(manifest: dict[str, object]) -> None:
        manifest["co_simulation_parity"] = "passed"

    with pytest.raises(ValueError, match="re-derive"):
        read_scpn_upde_import_v2(_remeasured(scramble))


class _BlasConfig:
    def __init__(self, table: object) -> None:
        self.CONFIG = table


@pytest.mark.parametrize(
    "config",
    [object(), _BlasConfig({"Build Dependencies": {"blas": {}}})],
    ids=["no-table", "no-name"],
)
def test_an_unknown_blas_build_is_recorded_as_unknown(
    monkeypatch: pytest.MonkeyPatch, config: object
) -> None:
    monkeypatch.setattr(np, "__config__", config, raising=False)
    assert q.running_installation()["blas"] == "unknown"


def _site_edge(knm: list[list[float]], omega: list[float]) -> dict[str, object]:
    """Return a valid edge payload for any register size."""
    n = len(omega)
    payload: dict[str, object] = {
        "schema": "knm.scpn-upde.v1",
        "producer": "scpn-quantum-control",
        "consumer": "scpn-phase-orchestrator",
        "scope_envelope": "computational-agreement",
        "claim_boundary": "Synthetic edge; computational agreement only.",
        "n_oscillators": n,
        "K_nm": knm,
        "omega": omega,
        "trotter": {"time": 0.1, "steps": 1, "order": 1, "dt": 0.1},
        "compiler": {
            "kind": "qiskit-pauli-evolution",
            "num_qubits": n,
            "depth": 1,
            "operation_counts": {"PauliEvolution": 1},
        },
        "permissions": {"qpu_execution_permitted": False, "actuation_permitted": False},
        "digests": {
            "K_nm_sha256": _digest({"name": "K_nm", "value": knm}),
            "omega_sha256": _digest({"name": "omega", "value": omega}),
        },
    }
    payload["edge_sha256"] = _digest(payload)
    return payload


def test_a_register_too_large_to_simulate_carries_no_measurement() -> None:
    n = 9
    knm = [[0.0 if i == j else 0.125 for j in range(n)] for i in range(n)]
    record = json.loads(
        encode_scpn_upde_import_v2(
            QuantumControlBridge(n).import_scpn_upde_edge_v2(_site_edge(knm, [0.5] * n))
        )
    )
    manifest = record["compiler_manifest"]
    assert manifest["co_simulation_parity"]["operator_error"] is None
    assert (
        read_scpn_upde_import_v2(record)["compiler_status"] == record["compiler_status"]
    )
    manifest["co_simulation_parity"]["operator_error"] = 1e-15
    manifest["manifest_sha256"] = _digest(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    record["compiler_manifest_sha256"] = manifest["manifest_sha256"]
    record["import_sha256"] = _digest(
        {
            key: value
            for key, value in record.items()
            if key not in {"coupling_state", "compiler_manifest", "import_sha256"}
        }
    )
    with pytest.raises(ValueError, match="availability differs"):
        read_scpn_upde_import_v2(record)


def test_a_deterministic_manifest_field_still_binds_exactly() -> None:
    def shift_dt(manifest: dict[str, object]) -> None:
        dt = manifest["dt"]
        assert isinstance(dt, float)
        manifest["dt"] = math.nextafter(dt, math.inf)

    with pytest.raises(ValueError, match="re-derive"):
        read_scpn_upde_import_v2(_remeasured(shift_dt))


def test_the_content_digest_ignores_only_the_measurement() -> None:
    from scpn_phase_orchestrator.adapters.quantum_control_bridge import (
        compiler_manifest_content_sha256,
    )

    record: dict[str, object] = json.loads(_receipt("matrix_bearing", "single"))
    manifest = record["compiler_manifest"]
    assert isinstance(manifest, dict)
    base = compiler_manifest_content_sha256(manifest)
    remeasured = _remeasured(_set_error(1e-12))["compiler_manifest"]
    assert isinstance(remeasured, dict)
    assert compiler_manifest_content_sha256(remeasured) == base
    shifted = copy.deepcopy(manifest)
    shifted["status"] = "single_step_inspection"
    assert compiler_manifest_content_sha256(shifted) != base


@pytest.mark.parametrize("kernel", ["HASWELL", "PRESCOTT"])
def test_every_fixture_reads_and_reimports_under_another_blas_kernel(
    kernel: str,
) -> None:
    program = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from scpn_phase_orchestrator.adapters import quantum_import_receipt as q\n"
        "root = Path(sys.argv[1])\n"
        "out = []\n"
        "pairs = (('pre_matrix', 'record'), ('matrix_bearing', 'wire'))\n"
        "for folder, suffix in pairs:\n"
        "    for name in ('single', 'single_refined', 'strang'):\n"
        "        stem = f'{folder}.{name}.envelope.json'\n"
        "        envelope = (root / 'envelopes' / stem).read_bytes()\n"
        "        receipt = (root / folder / f'{name}.{suffix}.json').read_bytes()\n"
        "        edge = (root / 'edges' / f'{name}.edge.json').read_bytes()\n"
        "        reading = q.receive_import_receipt(envelope, receipt)\n"
        "        outcome = q.verify_import_receipt_against_source(reading, edge)\n"
        "        out.append(outcome.status)\n"
        "print(json.dumps(out))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program, str(FIXTURES)],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "OPENBLAS_CORETYPE": kernel},
    )
    assert json.loads(result.stdout) == ["verified"] * 6


def test_a_running_issuer_must_declare_the_installations_version() -> None:
    receipt = _receipt("matrix_bearing", "single")
    envelope = build_import_receipt_envelope(
        receipt,
        profile=q.MATRIX_BEARING_PROFILE,
        source_artifact=_edge("single"),
        provenance="fixture",
        source_commit="e" * 40,
    )
    other = _edited(envelope, _set(("issuer", "version"), "0.0.1"))
    with pytest.raises(ImportReceiptError) as caught:
        receive_import_receipt(other, receipt)
    assert (caught.value.reason, caught.value.subreason) == (
        "unsupported-profile",
        "wrong-issuer",
    )


def test_the_depth_scan_does_not_go_negative() -> None:
    assert not q._too_deep(b"]]]]" + b"[" * 16, 16)
    assert q._too_deep(b"]]]]" + b"[" * 17, 16)


def test_the_installation_records_its_blas_and_machine() -> None:
    installation = q.running_installation()
    assert installation["blas"]
    assert installation["machine"]


def test_the_builder_refuses_a_receipt_over_its_ceiling_before_parsing() -> None:
    with pytest.raises(ImportReceiptError) as caught:
        build_import_receipt_envelope(
            b"{" * 65537,
            profile=q.MATRIX_BEARING_PROFILE,
            source_artifact=_edge("single"),
            provenance="fixture",
            source_commit="e" * 40,
        )
    assert (caught.value.reason, caught.value.subreason) == (
        "receipt-bytes",
        "over-budget",
    )


@pytest.mark.parametrize(
    "field", ["operator_parity_passed", "operator_simulated", "qasm_parse_ok"]
)
def test_every_parity_flag_still_binds_exactly(field: str) -> None:
    def flip(manifest: dict[str, object]) -> None:
        parity = manifest["co_simulation_parity"]
        assert isinstance(parity, dict)
        parity[field] = not parity[field]

    with pytest.raises(ValueError, match="re-derive|contradicts its own parity"):
        read_scpn_upde_import_v2(_remeasured(flip))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gate_skeleton_matches", False),
        ("max_abs_angle_error", 1.0),
        ("max_abs_angle_error", 0),
    ],
)
def test_a_parity_flag_contradicting_its_own_fields_is_refused(
    field: str, value: object
) -> None:
    def contradict(manifest: dict[str, object]) -> None:
        parity = manifest["co_simulation_parity"]
        assert isinstance(parity, dict)
        parity[field] = value

    with pytest.raises(ValueError, match="contradicts its own parity"):
        read_scpn_upde_import_v2(_remeasured(contradict))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("operator_simulated", 1),
        ("gate_skeleton_matches", 1),
        ("max_abs_angle_error", 0),
    ],
)
def test_a_value_of_another_json_type_does_not_re_derive(
    field: str, value: object
) -> None:
    def retype(manifest: dict[str, object]) -> None:
        parity = manifest["co_simulation_parity"]
        assert isinstance(parity, dict)
        parity[field] = value

    with pytest.raises(ValueError, match="re-derive|contradicts its own parity"):
        read_scpn_upde_import_v2(_remeasured(retype))


def test_the_content_digest_of_a_manifest_without_a_parity_mapping() -> None:
    from scpn_phase_orchestrator.adapters.quantum_control_bridge import (
        compiler_manifest_content_sha256,
    )

    plain: dict[str, object] = {
        "manifest_sha256": "a" * 64,
        "co_simulation_parity": "x",
    }
    other: dict[str, object] = {
        "manifest_sha256": "b" * 64,
        "co_simulation_parity": "x",
    }
    assert compiler_manifest_content_sha256(plain) == compiler_manifest_content_sha256(
        other
    )


def test_the_content_digest_binds_every_parity_flag() -> None:
    from scpn_phase_orchestrator.adapters.quantum_control_bridge import (
        compiler_manifest_content_sha256,
    )

    record: dict[str, object] = json.loads(_receipt("matrix_bearing", "single"))
    manifest = record["compiler_manifest"]
    assert isinstance(manifest, dict)
    base = compiler_manifest_content_sha256(manifest)
    for field in ("operator_parity_passed", "operator_simulated", "qasm_parse_ok"):
        flipped = copy.deepcopy(manifest)
        parity = flipped["co_simulation_parity"]
        assert isinstance(parity, dict)
        parity[field] = not parity[field]
        assert compiler_manifest_content_sha256(flipped) != base, field


def test_the_builder_refuses_a_source_over_its_ceiling() -> None:
    with pytest.raises(ImportReceiptError) as caught:
        build_import_receipt_envelope(
            _receipt("matrix_bearing", "single"),
            profile=q.MATRIX_BEARING_PROFILE,
            source_artifact=b" " * 65537,
            provenance="fixture",
            source_commit="e" * 40,
        )
    assert (caught.value.reason, caught.value.subreason) == ("envelope-bytes", "shape")


def test_the_builder_checks_the_source_ceiling_before_reading_the_receipt() -> None:
    with pytest.raises(ImportReceiptError) as caught:
        build_import_receipt_envelope(
            b"[]",
            profile=q.MATRIX_BEARING_PROFILE,
            source_artifact=b" " * 65537,
            provenance="fixture",
            source_commit="e" * 40,
        )
    assert (caught.value.reason, caught.value.subreason) == ("envelope-bytes", "shape")
