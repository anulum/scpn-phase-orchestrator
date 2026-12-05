# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests for the concrete Target compilation receipt receiver

"""Tests for :mod:`scpn_phase_orchestrator.adapters.quantum_target_receipt`.

The fixtures under ``tests/fixtures/quantum_target_receipt`` are the exact bytes
the quantum compiler reference issued against SPO's own static program receipt
for one three-qubit request: a compatible Target, a narrower Target, a Target
without the program's gates and a missing snapshot. The expected outcomes and
the negative vectors are the ones that reference recorded. Altered receipts are
re-sealed with this file's own digest builder, never the module's, so a change
to the module's identity cannot move both the code and its expectation.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
import struct
import tomllib
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from scpn_phase_orchestrator.adapters import quantum_target_receipt as t
from scpn_phase_orchestrator.adapters.quantum_program_receipt import (
    EvaluationBudget,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "quantum_target_receipt"
SCHEMA = "scpn.quantum.target-compilation-receipt.v1"
SNAPSHOT_SCHEMA = "scpn.quantum.target-snapshot.fixture.v1"


def _bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bits(value: float) -> str:
    return struct.pack(">d", value).hex()


def _seal(record: dict[str, Any]) -> bytes:
    body = {key: value for key, value in record.items() if key != "receipt_sha256"}
    digest = _sha(_canonical({"domain": SCHEMA, "receipt": body}))
    return _canonical({**body, "receipt_sha256": digest})


STATIC = _bytes("source-static-receipt.json")
PROGRAM = _bytes("source-program.qasm")
REQUEST = _bytes("source-request.json")
MEASUREMENT = _bytes("source-measurement.json")
ENVIRONMENT = _bytes("compiler-env.json")
POLICY = _bytes("compile-policy.json")
LOWERED = _bytes("qualified.lowered.qasm")
EVIDENCE = _bytes("qualified.operator-evidence.json")
QUALIFIED = _bytes("qualified.receipt.json")
PROGRAM_SHA = "95016b21c3d3e628aef1b10acc1e1feac2a9d3669c50eb30fb0ca290a669d6df"

QUALIFIED_ARTIFACTS = t.TargetCompilationArtifacts(
    target_snapshot=_bytes("qualified.target.json"),
    compiler_environment=ENVIRONMENT,
    compile_policy=POLICY,
    lowered_artifact=LOWERED,
    comparison_evidence=EVIDENCE,
)


def _artifacts(label: str) -> t.TargetCompilationArtifacts:
    if label == "qualified":
        return QUALIFIED_ARTIFACTS
    if label == "unavailable":
        return t.TargetCompilationArtifacts()
    return t.TargetCompilationArtifacts(
        target_snapshot=_bytes(f"{label}.target.json"),
        compiler_environment=ENVIRONMENT,
        compile_policy=POLICY,
    )


def _read(
    receipt: bytes,
    artifacts: t.TargetCompilationArtifacts | None = QUALIFIED_ARTIFACTS,
    **options: Any,
) -> t.TargetCompilationReading:
    return t.receive_target_compilation_receipt(
        receipt, STATIC, PROGRAM, REQUEST, MEASUREMENT, artifacts=artifacts, **options
    )


def _refusal(
    receipt: bytes, artifacts: Any = QUALIFIED_ARTIFACTS, **options: Any
) -> str:
    with pytest.raises(t.TargetReceiptError) as caught:
        _read(receipt, artifacts, **options)
    assert str(caught.value) == caught.value.reason
    return caught.value.reason


def _record(name: str = "qualified.receipt.json") -> dict[str, Any]:
    return json.loads(_bytes(name))


def _snapshot(target_id: str, width: int, instructions: list[dict[str, Any]]) -> bytes:
    return _canonical(
        {
            "instructions": instructions,
            "schema": SNAPSHOT_SCHEMA,
            "target_id": target_id,
            "width": width,
        }
    )


def _with_snapshot(record: dict[str, Any], snapshot: bytes) -> dict[str, Any]:
    changed = copy.deepcopy(record)
    changed["target"]["snapshot_sha256"] = _sha(snapshot)
    return changed


def _with_lowered(
    record: dict[str, Any], lowered: bytes
) -> tuple[dict[str, Any], t.TargetCompilationArtifacts]:
    changed = copy.deepcopy(record)
    changed["lowered"]["artifact_sha256"] = _sha(lowered)
    changed["lowered"]["artifact_length"] = len(lowered)
    changed["comparison"]["lowered_artifact_sha256"] = _sha(lowered)
    return changed, dataclasses.replace(QUALIFIED_ARTIFACTS, lowered_artifact=lowered)


QUALIFIED_INSTRUCTIONS = json.loads(_bytes("qualified.target.json"))["instructions"]


# --- the issued outcomes -------------------------------------------------------


def test_the_shipped_schema_is_the_frozen_one() -> None:
    shipped = (
        ROOT / "src/scpn_phase_orchestrator/adapters/data" / (SCHEMA + ".schema.json")
    )
    assert _sha(shipped.read_bytes()) == t.TARGET_RECEIPT_SCHEMA_SHA256
    assert t.TARGET_RECEIPT_SCHEMA == SCHEMA
    assert _bits(1e-12) == t.MAX_OPERATOR_TOLERANCE_BITS


def test_the_schema_is_packaged() -> None:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    data = config["tool"]["setuptools"]["package-data"]["scpn_phase_orchestrator"]
    assert "adapters/data/*.json" in data


def test_a_changed_schema_is_refused() -> None:
    with pytest.raises(RuntimeError, match="not the frozen one"):
        t._schema_validator(b"{}")


def test_the_compatible_target_reads_compiled_qualified() -> None:
    reading = _read(QUALIFIED)
    record = _record()
    assert reading.status == "compiled_qualified"
    assert reading.reason is None
    assert reading.raw_sha256 == _sha(QUALIFIED)
    assert reading.raw_length == len(QUALIFIED)
    assert reading.receipt_sha256 == record["receipt_sha256"]
    assert reading.issuer_role == "SCPN-QC-HAL"
    assert reading.input_program_sha256 == PROGRAM_SHA
    assert reading.source_static_receipt_raw_sha256 == _sha(STATIC)
    assert reading.workload_width == 3
    assert reading.target_snapshot_sha256 == _sha(_bytes("qualified.target.json"))
    assert reading.target_epoch_id == "20261205T0533Z"
    assert reading.target_width == 3
    assert reading.lowered_artifact_sha256 == _sha(LOWERED)
    assert reading.logical_to_physical == (0, 1, 2)
    assert reading.error_bits == record["comparison"]["error_bits"]
    assert reading.tolerance_bits == _bits(1e-12)
    assert reading.operator_replay == "confirmed"
    replayed = struct.unpack(">d", bytes.fromhex(reading.replay_error_bits or ""))[0]
    assert 0.0 <= replayed <= 1e-12
    assert reading.static_reading.replay_status == "verdict-confirmed"
    assert reading.static_reading.program_sha256 == PROGRAM_SHA
    assert (reading.issuer_authority, reading.current_use) == (
        "not-established",
        "not-granted",
    )
    assert reading.qpu_execution_permitted is False
    assert reading.actuation_permitted is False


@pytest.mark.parametrize(
    ("label", "status", "reason", "width"),
    [
        ("width", "target_incompatible", "target_width", 2),
        ("basis", "target_incompatible", "unsupported_operation", 3),
    ],
)
def test_incompatible_targets_read_their_reason(
    label: str, status: str, reason: str, width: int
) -> None:
    reading = _read(_bytes(f"{label}.receipt.json"), _artifacts(label))
    assert (reading.status, reading.reason, reading.target_width) == (
        status,
        reason,
        width,
    )
    assert reading.lowered_artifact_sha256 is None
    assert reading.logical_to_physical is None
    assert reading.error_bits is None and reading.tolerance_bits is None
    assert reading.operator_replay == "not-applicable"
    assert reading.replay_error_bits is None


def test_a_missing_snapshot_reads_unavailable_with_no_artifacts() -> None:
    receipt = _bytes("unavailable.receipt.json")
    for artifacts in (None, t.TargetCompilationArtifacts()):
        reading = _read(receipt, artifacts)
        assert (reading.status, reading.reason) == (
            "unavailable",
            "target_snapshot_unavailable",
        )
        assert reading.target_snapshot_sha256 is None
        assert reading.target_epoch_id is None
        assert reading.target_width is None
        assert reading.operator_replay == "not-applicable"


def test_unavailable_checks_compiler_references_when_given() -> None:
    receipt = _bytes("unavailable.receipt.json")
    given = t.TargetCompilationArtifacts(
        compiler_environment=ENVIRONMENT, compile_policy=POLICY
    )
    assert _read(receipt, given).status == "unavailable"
    wrong_environment = dataclasses.replace(given, compiler_environment=POLICY)
    assert _refusal(receipt, wrong_environment) == "compiler_environment_mismatch"
    wrong_policy = dataclasses.replace(given, compile_policy=ENVIRONMENT)
    assert _refusal(receipt, wrong_policy) == "compile_policy_mismatch"


def test_unobserved_compilation_may_name_a_target() -> None:
    record = _record("basis.receipt.json")
    record.update(status="unavailable", reason="compilation_not_observed")
    reading = _read(_seal(record), _artifacts("basis"))
    assert (reading.status, reading.target_width) == ("unavailable", 3)
    record["target"] = None
    assert _read(_seal(record), None).target_width is None


def test_bytearray_inputs_are_read() -> None:
    reading = _read(
        bytearray(QUALIFIED),
        dataclasses.replace(QUALIFIED_ARTIFACTS, lowered_artifact=bytearray(LOWERED)),
    )
    assert reading.status == "compiled_qualified"


# --- the reference's recorded negative vectors -----------------------------------


def _reference_vectors() -> list[tuple[str, bytes, t.TargetCompilationArtifacts]]:
    positive = QUALIFIED
    missing = _record()
    missing["input_program_sha256"] = "f" * 64
    bad_layout = _record()
    bad_layout["lowered"]["logical_to_physical"][-1] = 3
    digest = _record()
    digest["receipt_sha256"] = "0" * 64
    bad_scope = _record()
    bad_scope["comparison"]["error_bits"] = _bits(2e-12)
    loose = _record()
    loose["comparison"]["tolerance_bits"] = _bits(1e-6)
    snapshot = _bytes("qualified.target.json")
    return [
        ("wrong_program", _seal(missing), QUALIFIED_ARTIFACTS),
        ("wrong_layout", _seal(bad_layout), QUALIFIED_ARTIFACTS),
        ("altered_receipt", _canonical(digest), QUALIFIED_ARTIFACTS),
        ("loose_bytes", positive + b" ", QUALIFIED_ARTIFACTS),
        (
            "wrong_target",
            positive,
            dataclasses.replace(QUALIFIED_ARTIFACTS, target_snapshot=snapshot + b" "),
        ),
        (
            "wrong_lowered",
            positive,
            dataclasses.replace(QUALIFIED_ARTIFACTS, lowered_artifact=LOWERED + b" "),
        ),
        ("over_tolerance", _seal(bad_scope), QUALIFIED_ARTIFACTS),
        ("loose_tolerance", _seal(loose), QUALIFIED_ARTIFACTS),
        (
            "duplicate_field",
            b'{"scope":"target_compilation_only",' + positive[1:],
            QUALIFIED_ARTIFACTS,
        ),
        (
            "noninteger_json_token",
            positive.replace(b'"compile_seed":13', b'"compile_seed":13.0'),
            QUALIFIED_ARTIFACTS,
        ),
    ]


REFERENCE_OUTCOMES = {
    "altered_receipt": "receipt_digest_mismatch",
    "duplicate_field": "duplicate_key",
    "loose_bytes": "noncanonical_receipt",
    "loose_tolerance": "operator_scope_mismatch",
    "noninteger_json_token": "invalid_numeric_token",
    "over_tolerance": "operator_scope_mismatch",
    "wrong_layout": "layout_mismatch",
    "wrong_lowered": "lowered_artifact_mismatch",
    "wrong_program": "static_subject_mismatch",
    "wrong_target": "target_snapshot_mismatch",
}


@pytest.mark.parametrize("case", _reference_vectors(), ids=lambda case: case[0])
def test_the_reference_negative_vectors_refuse_as_recorded(
    case: tuple[str, bytes, t.TargetCompilationArtifacts],
) -> None:
    name, receipt, artifacts = case
    assert _refusal(receipt, artifacts) == REFERENCE_OUTCOMES[name]


@pytest.mark.parametrize("label", ["qualified", "unavailable"])
def test_the_static_receipt_digest_cannot_stand_for_the_program(label: str) -> None:
    record = _record(f"{label}.receipt.json")
    static = json.loads(STATIC)
    record["input_program_sha256"] = static["receipt_sha256"]
    assert _refusal(_seal(record), _artifacts(label)) == "static_subject_mismatch"


# --- admission of the receipt bytes -------------------------------------------------


@pytest.mark.parametrize(
    "receipt",
    ["text", None, b" " * 16385],
    ids=["text", "none", "oversized"],
)
def test_receipt_budget(receipt: Any) -> None:
    assert _refusal(receipt) == "receipt_budget_exceeded"


@pytest.mark.parametrize(
    "receipt",
    [
        b'{"schema":"\xc3\xa9"}',
        b'{"schema":',
        b"[[[[[[]]]]]]",
    ],
    ids=["non-ascii", "truncated", "too-deep"],
)
def test_malformed_receipts(receipt: bytes) -> None:
    assert _refusal(receipt) == "malformed_receipt"


@pytest.mark.parametrize("token", [b"NaN", b"Infinity", b"-Infinity", b"1e3", b"13.5"])
def test_non_integer_numbers_are_refused(token: bytes) -> None:
    receipt = QUALIFIED.replace(b'"compile_seed":13', b'"compile_seed":' + token)
    assert _refusal(receipt) == "invalid_numeric_token"


def test_a_nested_duplicate_key_is_refused() -> None:
    receipt = QUALIFIED.replace(b'"target":{', b'"target":{"epoch_id":"x",')
    assert _refusal(receipt) == "duplicate_key"


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(extra=1),
        lambda r: r.update(scope="other"),
        lambda r: r.update(qpu_execution_permitted=True),
        lambda r: r.update(workload_width=0),
        lambda r: r["compiler"].update(issuer_role="SOMEONE"),
        lambda r: r["compiler"].update(compile_seed=2**53),
        lambda r: r["comparison"].update(error_bits="3CC7E45FFAA9A903"),
        lambda r: r["lowered"].update(logical_to_physical=[0, 0, 1]),
        lambda r: r["target"].update(observed_at="2026-12-05 05:33:00"),
        lambda r: r.update(reason="target_width"),
        lambda r: r.update(lowered=None),
        lambda r: r.pop("comparison"),
    ],
)
def test_schema_violations_are_refused(change: Any) -> None:
    record = _record()
    change(record)
    assert _refusal(_seal(record)) == "schema_violation"


def test_schema_checks_the_incompatible_and_unavailable_shapes() -> None:
    incompatible = _record("basis.receipt.json")
    incompatible["reason"] = "target_snapshot_unavailable"
    assert _refusal(_seal(incompatible), _artifacts("basis")) == "schema_violation"
    unavailable = _record("unavailable.receipt.json")
    unavailable["reason"] = None
    assert _refusal(_seal(unavailable), None) == "schema_violation"


def test_noncanonical_but_valid_bytes_are_refused() -> None:
    pretty = json.dumps(_record(), indent=1, sort_keys=True).encode("ascii")
    assert _refusal(pretty) == "noncanonical_receipt"
    escaped = QUALIFIED.replace(b'"scope"', b'"\\u0073cope"')
    assert _refusal(escaped) == "noncanonical_receipt"


def test_a_changed_field_breaks_the_internal_digest() -> None:
    record = _record()
    record["compiler"]["compile_seed"] = 14
    assert _refusal(_canonical(record)) == "receipt_digest_mismatch"


# --- the static program receipt and the subject -----------------------------------


def test_a_refused_static_receipt_is_refused() -> None:
    with pytest.raises(t.TargetReceiptError, match="static_receipt_refused"):
        t.receive_target_compilation_receipt(
            QUALIFIED, STATIC + b" ", PROGRAM, REQUEST, artifacts=QUALIFIED_ARTIFACTS
        )
    with pytest.raises(t.TargetReceiptError, match="static_receipt_refused"):
        t.receive_target_compilation_receipt(
            QUALIFIED, STATIC, PROGRAM, REQUEST, b"{}", artifacts=QUALIFIED_ARTIFACTS
        )


def test_an_unconfirmed_static_replay_is_refused() -> None:
    exhausted = EvaluationBudget(max_gate_applications=0)
    assert _refusal(QUALIFIED, budget=exhausted) == "static_receipt_refused"


def test_the_measurement_is_optional() -> None:
    reading = t.receive_target_compilation_receipt(
        QUALIFIED, STATIC, PROGRAM, REQUEST, artifacts=QUALIFIED_ARTIFACTS
    )
    assert reading.static_reading.issuer_measurement == "absent"


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(source_static_receipt_raw_sha256="0" * 64),
        lambda r: r.update(workload_width=4),
    ],
    ids=["static-bytes", "width"],
)
def test_the_static_subject_is_bound(change: Any) -> None:
    record = _record()
    change(record)
    assert _refusal(_seal(record)) == "static_subject_mismatch"


# --- reasons and Target references -----------------------------------------------


@pytest.mark.parametrize(
    ("name", "status", "reason", "target"),
    [
        ("basis", "target_incompatible", "target_width", "keep"),
        ("width", "target_incompatible", "unsupported_operation", "keep"),
        ("width", "target_incompatible", "operator_mismatch", "keep"),
        ("unavailable", "unavailable", "evaluation_budget_exhausted", "none"),
        ("basis", "unavailable", "target_snapshot_unavailable", "keep"),
    ],
)
def test_reasons_must_agree_with_the_target(
    name: str, status: str, reason: str, target: str
) -> None:
    record = _record(f"{name}.receipt.json")
    record.update(status=status, reason=reason)
    assert _refusal(_seal(record), _artifacts(name)) == "outcome_reason_mismatch"


def test_an_operator_mismatch_on_a_full_width_target_is_read() -> None:
    record = _record("basis.receipt.json")
    record["reason"] = "operator_mismatch"
    reading = _read(_seal(record), _artifacts("basis"))
    assert reading.reason == "operator_mismatch"


@pytest.mark.parametrize(
    "artifacts",
    [
        dataclasses.replace(QUALIFIED_ARTIFACTS, target_snapshot=cast(bytes, "text")),
        dataclasses.replace(QUALIFIED_ARTIFACTS, compile_policy=b" " * 16385),
        dataclasses.replace(QUALIFIED_ARTIFACTS, lowered_artifact=b" " * 1048577),
        dataclasses.replace(QUALIFIED_ARTIFACTS, target_snapshot=b" " * 65537),
    ],
    ids=["text", "policy", "lowered", "snapshot"],
)
def test_artifact_budget(artifacts: t.TargetCompilationArtifacts) -> None:
    assert _refusal(QUALIFIED, artifacts) == "artifact_budget_exceeded"


# --- the Target snapshot ------------------------------------------------------------


def test_a_named_target_needs_its_snapshot() -> None:
    missing = dataclasses.replace(QUALIFIED_ARTIFACTS, target_snapshot=None)
    assert _refusal(QUALIFIED, missing) == "target_snapshot_mismatch"


def test_an_unknown_snapshot_schema_is_unsupported() -> None:
    record = _record()
    record["target"]["snapshot_schema"] = "provider.snapshot.v9"
    assert _refusal(_seal(record)) == "target_snapshot_unsupported"


def test_a_provider_observation_does_not_fit_the_fixture_schema() -> None:
    record = _record()
    record["target"]["observation_kind"] = "provider_snapshot"
    assert _refusal(_seal(record)) == "target_snapshot_mismatch"


def _snapshot_refusal(snapshot: bytes) -> str:
    record = _with_snapshot(_record(), snapshot)
    artifacts = dataclasses.replace(QUALIFIED_ARTIFACTS, target_snapshot=snapshot)
    return _refusal(_seal(record), artifacts)


@pytest.mark.parametrize(
    "snapshot",
    [
        b'{"schema":',
        b'{"width":3,"width":3}',
        b'{"width":3.0}',
        b"[[[[[]]]]]",
        json.dumps({"instructions": [], "schema": SNAPSHOT_SCHEMA}).encode("ascii"),
        _canonical([]),
        _canonical({"schema": SNAPSHOT_SCHEMA}),
        _snapshot("other", 3, QUALIFIED_INSTRUCTIONS),
        _snapshot("qualified", 4, QUALIFIED_INSTRUCTIONS),
        _canonical(
            {
                "instructions": [],
                "schema": "other",
                "target_id": "qualified",
                "width": 3,
            }
        ),
        _canonical(
            {
                "instructions": [],
                "schema": SNAPSHOT_SCHEMA,
                "target_id": "qualified",
                "width": True,
            }
        ),
        _canonical(
            {
                "instructions": {},
                "schema": SNAPSHOT_SCHEMA,
                "target_id": "qualified",
                "width": 3,
            }
        ),
        _snapshot("qualified", 3, cast(Any, [["h", [0]]])),
        _snapshot("qualified", 3, [{"name": "h"}]),
        _snapshot("qualified", 3, [{"name": "h h", "sites": [0]}]),
        _snapshot("qualified", 3, [{"name": 7, "sites": [0]}]),
        _snapshot("qualified", 3, [{"name": "h", "sites": 0}]),
        _snapshot("qualified", 3, [{"name": "h", "sites": []}]),
        _snapshot("qualified", 3, [{"name": "h", "sites": [0, 1, 2]}]),
        _snapshot("qualified", 3, [{"name": "cx", "sites": [1, 1]}]),
        _snapshot("qualified", 3, [{"name": "h", "sites": [3]}]),
        _snapshot("qualified", 3, [{"name": "h", "sites": [-1]}]),
        _snapshot("qualified", 3, [{"name": "h", "sites": [True]}]),
    ],
)
def test_snapshot_identity_and_shape(snapshot: bytes) -> None:
    assert _snapshot_refusal(snapshot) == "target_snapshot_mismatch"


# --- the compiler references ---------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("compiler_environment", None, "compiler_environment_mismatch"),
        ("compiler_environment", POLICY, "compiler_environment_mismatch"),
        ("compile_policy", None, "compile_policy_mismatch"),
        ("compile_policy", ENVIRONMENT, "compile_policy_mismatch"),
    ],
)
def test_compiler_references_are_required_and_bound(
    field: str, value: bytes | None, reason: str
) -> None:
    for name in ("qualified", "basis"):
        artifacts = dataclasses.replace(_artifacts(name), **{field: value})
        assert _refusal(_bytes(f"{name}.receipt.json"), artifacts) == reason


# --- a compiled_qualified lowering ----------------------------------------------------


def test_a_wider_target_is_not_embedded() -> None:
    snapshot = _snapshot("qualified", 4, QUALIFIED_INSTRUCTIONS)
    record = _with_snapshot(_record(), snapshot)
    record["target"]["target_width"] = 4
    artifacts = dataclasses.replace(QUALIFIED_ARTIFACTS, target_snapshot=snapshot)
    assert _refusal(_seal(record), artifacts) == "embedding_unqualified"


@pytest.mark.parametrize(
    ("target_width", "layout"),
    [(2, [0, 1, 2]), (3, [0, 1]), (3, [2, 1, 0, 3])],
    ids=["narrower", "short", "long"],
)
def test_the_layout_must_place_every_logical_qubit(
    target_width: int, layout: list[int]
) -> None:
    instructions = [i for i in QUALIFIED_INSTRUCTIONS if max(i["sites"]) < target_width]
    snapshot = _snapshot("qualified", target_width, instructions)
    record = _with_snapshot(_record(), snapshot)
    record["target"]["target_width"] = target_width
    record["lowered"]["logical_to_physical"] = layout
    artifacts = dataclasses.replace(QUALIFIED_ARTIFACTS, target_snapshot=snapshot)
    assert _refusal(_seal(record), artifacts) == "layout_mismatch"


def test_the_lowered_bytes_are_bound_by_length_and_digest() -> None:
    absent = dataclasses.replace(QUALIFIED_ARTIFACTS, lowered_artifact=None)
    assert _refusal(QUALIFIED, absent) == "lowered_artifact_mismatch"
    record = _record()
    record["lowered"]["artifact_length"] = len(LOWERED) + 1
    assert _refusal(_seal(record)) == "lowered_artifact_mismatch"


def test_a_qpy_lowering_is_not_read() -> None:
    record = _record()
    record["lowered"]["format"] = "qiskit_qpy"
    assert _refusal(_seal(record)) == "lowered_artifact_unsupported"


def _lowered_refusal(lowered: bytes, sites: list[dict[str, Any]] | None = None) -> str:
    record, artifacts = _with_lowered(_record(), lowered)
    if sites is not None:
        snapshot = _snapshot("qualified", 3, sites)
        record = _with_snapshot(record, snapshot)
        artifacts = dataclasses.replace(artifacts, target_snapshot=snapshot)
    return _refusal(_seal(record), artifacts)


HEADER = b'OPENQASM 3.0;\ninclude "stdgates.inc";\n'


@pytest.mark.parametrize(
    "lowered",
    [
        LOWERED.replace(b"h $0;", "h é;".encode()),
        LOWERED.replace(b"OPENQASM 3.0;\n", b"OPENQASM 3;\n"),
        HEADER + b"barrier $0, $1;\n",
        HEADER + b"t $0;\n",
        HEADER + b"h $00;\n",
        HEADER + b"cx $1, $1;\n",
        HEADER + b"h $3;\n",
        HEADER + b"rz(1e999) $0;\n",
        HEADER + b"rz $0;\n",
        HEADER + b"h(0.5) $0;\n",
        HEADER + b"cx(0.5) $0, $1;\n",
        HEADER + b"h $0, $1;\n",
        HEADER + b"h q[0];\n",
    ],
    ids=[
        "non-ascii",
        "header",
        "barrier",
        "unknown-gate",
        "padded-index",
        "repeated-qubit",
        "out-of-range",
        "infinite-angle",
        "missing-angle",
        "fixed-gate-angle",
        "cx-angle",
        "fixed-gate-two-qubits",
        "virtual-qubit",
    ],
)
def test_unsupported_lowerings_are_refused(lowered: bytes) -> None:
    assert _lowered_refusal(lowered) == "lowered_artifact_unsupported"


def test_every_lowered_gate_must_be_a_target_instruction() -> None:
    without_cx_02 = [
        i for i in QUALIFIED_INSTRUCTIONS if i != {"name": "cx", "sites": [0, 2]}
    ]
    assert _lowered_refusal(LOWERED, without_cx_02) == "target_capability_mismatch"


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["comparison"].update(input_program_sha256="0" * 64),
        lambda r: r["comparison"].update(lowered_artifact_sha256="0" * 64),
        lambda r: r["comparison"].update(evidence_sha256="0" * 64),
    ],
    ids=["program", "lowered", "evidence"],
)
def test_the_comparison_subjects_are_bound(change: Any) -> None:
    record = _record()
    change(record)
    assert _refusal(_seal(record)) == "comparison_subject_mismatch"


def test_the_comparison_evidence_is_required() -> None:
    absent = dataclasses.replace(QUALIFIED_ARTIFACTS, comparison_evidence=None)
    assert _refusal(QUALIFIED, absent) == "comparison_subject_mismatch"


@pytest.mark.parametrize(
    ("error", "tolerance"),
    [
        (_bits(1e-15), _bits(0.0)),
        (_bits(1e-15), _bits(1.1e-12)),
        (_bits(-0.0), _bits(1e-12)),
        (_bits(1e-15), _bits(-1e-12)),
        (_bits(1e-15), "7ff8000000000000"),
        ("7ff0000000000000", _bits(1e-12)),
        (_bits(2e-12), _bits(1e-12)),
    ],
    ids=[
        "zero-tolerance",
        "tolerance-over-limit",
        "negative-zero-error",
        "negative-tolerance",
        "nan-tolerance",
        "infinite-error",
        "error-over-tolerance",
    ],
)
def test_the_operator_scope_is_bounded(error: str, tolerance: str) -> None:
    record = _record()
    record["comparison"].update(error_bits=error, tolerance_bits=tolerance)
    assert _refusal(_seal(record)) == "operator_scope_mismatch"


def test_a_zero_error_at_the_limit_is_read() -> None:
    record = _record()
    record["comparison"].update(error_bits=_bits(0.0), tolerance_bits=_bits(1e-12))
    reading = _read(_seal(record))
    assert (reading.error_bits, reading.tolerance_bits) == (_bits(0.0), _bits(1e-12))


# --- the operator replay -------------------------------------------------------------

CANCELLING = b"x $0;\nx $0;\nrx(0.5) $1;\nrx(-0.5) $1;\nry(0.25) $2;\nry(-0.25) $2;\n"
WITH_X = [*QUALIFIED_INSTRUCTIONS, *({"name": "x", "sites": [q]} for q in range(3))]


def _cancelling() -> tuple[bytes, t.TargetCompilationArtifacts]:
    lowered = LOWERED + CANCELLING
    snapshot = _snapshot(
        "qualified", 3, sorted(WITH_X, key=lambda i: (i["name"], i["sites"]))
    )
    record, artifacts = _with_lowered(_with_snapshot(_record(), snapshot), lowered)
    return _seal(record), dataclasses.replace(artifacts, target_snapshot=snapshot)


def test_every_supported_gate_replays() -> None:
    receipt, artifacts = _cancelling()
    reading = _read(receipt, artifacts)
    assert reading.operator_replay == "confirmed"
    assert reading.lowered_artifact_sha256 == _sha(LOWERED + CANCELLING)


def test_a_replay_over_budget_is_a_reading_state() -> None:
    receipt, artifacts = _cancelling()
    budget = EvaluationBudget(max_gate_applications=57)
    reading = _read(receipt, artifacts, budget=budget)
    assert (reading.status, reading.operator_replay) == (
        "compiled_qualified",
        "evaluation-exhausted",
    )
    assert reading.replay_error_bits is None


def test_a_lowering_of_another_operator_is_refused() -> None:
    lowered = LOWERED.replace(b"rz(0.3038) $1;", b"rz(0.3039) $1;")
    assert _lowered_refusal(lowered) == "operator_replay_mismatch"


def test_a_permuted_layout_maps_physical_qubits_back() -> None:
    swap = {b"0": b"1", b"1": b"0"}
    lowered = re.sub(rb"\$([01])\b", lambda m: b"$" + swap[m[1]], LOWERED)
    record, artifacts = _with_lowered(_record(), lowered)
    record["lowered"]["logical_to_physical"] = [1, 0, 2]
    reading = _read(_seal(record), artifacts)
    assert reading.logical_to_physical == (1, 0, 2)
    assert reading.operator_replay == "confirmed"
    record["lowered"]["logical_to_physical"] = [0, 1, 2]
    assert _refusal(_seal(record), artifacts) == "operator_replay_mismatch"


def test_orthogonal_operators_have_the_largest_error() -> None:
    identity = np.eye(2, dtype=np.complex128)
    flip = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    assert t._phase_aligned_error(flip, identity) == 2.0
    assert t._phase_aligned_error(1j * identity, identity) == pytest.approx(
        0.0, abs=1e-15
    )
