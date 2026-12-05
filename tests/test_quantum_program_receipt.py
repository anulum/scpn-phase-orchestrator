# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests for the static program receipt

"""Tests for :mod:`scpn_phase_orchestrator.adapters.quantum_program_receipt`.

The expectations come from ``tests/fixtures/quantum_program_receipt/expected.json``
and from this file's own canonical projection builder, never from the module's
digest functions, so a change to the module's identities cannot move both the
code and its expectation.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.adapters import quantum_program_receipt as q
from scpn_phase_orchestrator.adapters import quantum_static_v2

FIXTURES = Path(__file__).parent / "fixtures"
OWN = FIXTURES / "quantum_program_receipt"
EXPECTED = json.loads((OWN / "expected.json").read_bytes())
REQUESTS = FIXTURES / "quantum_static_v2" / "requests"
DOMAIN = "spo.quantum-control.static-program-receipt.v1/"
FAST = sorted(name for name in EXPECTED["positives"] if name != "dense-8")


def _short_id(value: object) -> str | None:
    """Name a long byte or text parameter by its type and length.

    pytest otherwise spells the whole value into the test ID; with ``-v`` a
    512 KiB ID held the Windows CI console for minutes per test.
    """
    if isinstance(value, (bytes, str)) and len(value) > 64:
        return f"{type(value).__name__}-{len(value)}"
    return None


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _projection(domain: str, fields: dict[str, object]) -> bytes:
    return _canonical({"domain": DOMAIN + domain, **fields})


def _without(fields: dict[str, object], key: str) -> dict[str, object]:
    return {k: v for k, v in fields.items() if k != key}


def _semantic_fields(receipt: dict[str, object]) -> dict[str, object]:
    source = receipt["source"]
    comparison = receipt["comparison"]
    assert isinstance(source, dict) and isinstance(comparison, dict)
    return {
        "schema": receipt["schema"],
        "profile": receipt["profile"],
        "source": {
            "kind": source["kind"],
            "semantic_sha256": source["semantic_sha256"],
            "verifier_profile": source["verifier_profile"],
        },
        "schedule": receipt["schedule"],
        "program": receipt["program"],
        "renderer": receipt["renderer"],
        "comparison_sha256": comparison["comparison_sha256"],
        "authority": receipt["authority"],
    }


def _seal(receipt: dict[str, object]) -> bytes:
    comparison = receipt["comparison"]
    assert isinstance(comparison, dict)
    comparison["comparison_sha256"] = _sha(
        _projection("comparison", _without(comparison, "comparison_sha256"))
    )
    receipt["semantic_sha256"] = _sha(
        _projection("semantic", _semantic_fields(receipt))
    )
    receipt["receipt_sha256"] = _sha(
        _projection("receipt", _without(receipt, "receipt_sha256"))
    )
    return _canonical(receipt)


def _seal_measurement(measurement: dict[str, object]) -> bytes:
    measurement["measurement_sha256"] = _sha(
        _projection("measurement", _without(measurement, "measurement_sha256"))
    )
    return _canonical(measurement)


def _receipt(name: str) -> bytes:
    return (OWN / "receipts" / f"{name}.receipt.json").read_bytes()


def _program(name: str) -> bytes:
    return (OWN / "programs" / f"{name}.qasm").read_bytes()


def _measurement(name: str) -> bytes:
    return (OWN / "measurements" / f"{name}.measurement.json").read_bytes()


def _request(name: str) -> bytes:
    return (REQUESTS / f"{name}.json").read_bytes()


def _decoded(name: str) -> dict[str, object]:
    value = json.loads(_receipt(name))
    assert isinstance(value, dict)
    return value


def _reason(
    receipt: object, program: object, source: object, measurement: object = None
) -> str:
    with pytest.raises(q.ProgramReceiptError) as caught:
        q.receive_static_program_receipt(receipt, program, source, measurement)
    return caught.value.reason


def _bits(value: float) -> str:
    return struct.pack(">d", value).hex()


# --- issued receipts -------------------------------------------------------------


@pytest.mark.parametrize("name", FAST)
def test_every_fixture_receipt_is_read_and_its_verdict_confirmed(name: str) -> None:
    expected = EXPECTED["positives"][name]
    reading = q.receive_static_program_receipt(
        _receipt(name), _program(name), _request(name), _measurement(name)
    )
    assert reading.receipt_sha256 == expected["receipt_sha256"]
    assert reading.semantic_sha256 == expected["semantic_sha256"]
    assert reading.comparison_sha256 == expected["comparison_sha256"]
    assert reading.program_sha256 == expected["program_sha256"]
    assert reading.width == expected["width"]
    assert reading.verdict == expected["verdict"] == "within-threshold"
    assert reading.replay_status == "verdict-confirmed"
    assert reading.issuer_measurement == "validated"
    assert reading.profile == q.STATIC_PROGRAM_PROFILE
    assert reading.source_kind == "static-v2-request"
    assert reading.request_sha256 == json.loads(_request(name))["request_sha256"]


@pytest.mark.parametrize("name", FAST)
def test_reissuing_reproduces_the_receipt_and_program_bytes(name: str) -> None:
    issued = q.issue_static_program_receipt(_request(name))
    assert issued.receipt == _receipt(name)
    assert issued.program == _program(name)
    measurement = json.loads(issued.measurement)
    assert (
        measurement["semantic_sha256"] == EXPECTED["positives"][name]["semantic_sha256"]
    )
    assert q.classify_static_comparison(measurement["value_bits"]) == "within-threshold"


def test_the_eight_qubit_receipt_is_read_within_the_static_budget() -> None:
    expected = EXPECTED["positives"]["dense-8"]
    reading = q.receive_static_program_receipt(
        _receipt("dense-8"), _program("dense-8"), _request("dense-8")
    )
    assert reading.width == 8
    assert reading.replay_status == "verdict-confirmed"
    assert reading.receipt_sha256 == expected["receipt_sha256"]
    assert reading.issuer_measurement == "absent"
    assert reading.replay_value_bits is not None
    assert int(reading.replay_value_bits, 16) < int(_bits(1e-11), 16)


@pytest.mark.parametrize("name", sorted(EXPECTED["positives"]))
def test_own_projection_builder_reproduces_every_receipt(name: str) -> None:
    receipt = _decoded(name)
    assert _seal(copy.deepcopy(receipt)) == _receipt(name)
    measurement = json.loads(_measurement(name))
    assert _seal_measurement(copy.deepcopy(measurement)) == _measurement(name)
    assert measurement["semantic_sha256"] == receipt["semantic_sha256"]
    assert _sha(_program(name)) == EXPECTED["positives"][name]["program_sha256"]
    assert _sha(_request(name)) == EXPECTED["positives"][name]["raw_sha256"]


@pytest.mark.parametrize("relative", sorted(EXPECTED["projections"]))
def test_sealed_projection_files_match_their_language_independent_digest(
    relative: str,
) -> None:
    data = (OWN / relative).read_bytes()
    assert _sha(data) == EXPECTED["projections"][relative]
    name, kind = Path(relative).name.removesuffix(".json").rsplit(".", 1)
    receipt = _decoded(name)
    comparison = receipt["comparison"]
    assert isinstance(comparison, dict)
    rebuilt = {
        "comparison": _projection(
            "comparison", _without(comparison, "comparison_sha256")
        ),
        "semantic": _projection("semantic", _semantic_fields(receipt)),
        "receipt": _projection("receipt", _without(receipt, "receipt_sha256")),
    }[kind]
    assert rebuilt == data
    digest = {
        "comparison": comparison["comparison_sha256"],
        "semantic": receipt["semantic_sha256"],
        "receipt": receipt["receipt_sha256"],
    }[kind]
    assert digest == _sha(data)


def test_the_semantic_projection_leaves_out_raw_custody() -> None:
    semantic = json.loads(
        (OWN / "projections/workbench-first.semantic.json").read_bytes()
    )
    assert set(semantic["source"]) == {"kind", "semantic_sha256", "verifier_profile"}
    full = json.loads((OWN / "projections/workbench-first.receipt.json").read_bytes())
    assert full["source"]["raw_sha256"] == _sha(_request("workbench-first"))


def _no_float(value: object) -> bool:
    if isinstance(value, dict):
        return all(_no_float(item) for item in value.values())
    if isinstance(value, list):
        return all(_no_float(item) for item in value)
    return not isinstance(value, float)


@pytest.mark.parametrize("name", sorted(EXPECTED["positives"]))
def test_the_receipt_carries_no_float_and_the_four_authority_constants(
    name: str,
) -> None:
    receipt = _decoded(name)
    assert _no_float(receipt)
    assert _no_float(json.loads(_measurement(name)))
    assert receipt["authority"] == {
        "issuer_authority": "not-established",
        "current_use": "not-granted",
        "qpu_execution_permitted": False,
        "actuation_permitted": False,
    }


def test_the_static_and_bridge_programs_share_bytes_but_not_a_receipt() -> None:
    cross = EXPECTED["cross_source"]
    wire = json.loads((FIXTURES / cross["bridge_wire"]).read_bytes())
    assert wire["compiler_manifest"]["qasm_sha256"] == cross["program_sha256"]
    assert _sha(_program("workbench-first")) == cross["program_sha256"]
    assert _decoded("workbench-first")["profile"] == q.STATIC_PROGRAM_PROFILE


# --- negatives -------------------------------------------------------------------


@pytest.mark.parametrize("case", sorted(EXPECTED["negatives"]))
def test_every_negative_fixture_is_refused_with_its_reason(case: str) -> None:
    entry = EXPECTED["negatives"][case]
    measurement = (
        None
        if entry["measurement"] is None
        else (FIXTURES / entry["measurement"]).read_bytes()
    )
    reason = _reason(
        (FIXTURES / entry["receipt"]).read_bytes(),
        (FIXTURES / entry["program"]).read_bytes(),
        (FIXTURES / entry["source"]).read_bytes(),
        measurement,
    )
    assert reason == entry["reason"]


def _mutated(
    mutate: object, *, seal: bool = True, name: str = "workbench-first"
) -> bytes:
    receipt = _decoded(name)
    assert callable(mutate)
    mutate(receipt)
    return _seal(receipt) if seal else _canonical(receipt)


@pytest.mark.parametrize(
    ("label", "mutate"),
    [
        ("schema", lambda r: r.__setitem__("schema", "spo.other.v1")),
        ("verdict word", lambda r: r["comparison"].__setitem__("verdict", "maybe")),
        ("raw length bool", lambda r: r["source"].__setitem__("raw_length", True)),
        ("negative steps", lambda r: r["schedule"].__setitem__("steps", -1)),
        ("huge order", lambda r: r["schedule"].__setitem__("order", 2**53)),
        (
            "dt bits case",
            lambda r: r["schedule"].__setitem__("dt_bits", "3F80000000000000"),
        ),
        (
            "drift one part",
            lambda r: r["schedule"].__setitem__("rational_drift", ["0"]),
        ),
        (
            "drift padded",
            lambda r: r["schedule"].__setitem__("rational_drift", ["01", "1"]),
        ),
        (
            "drift not list",
            lambda r: r["schedule"].__setitem__("rational_drift", "0/1"),
        ),
        ("program width text", lambda r: r["program"].__setitem__("width", "3")),
        (
            "free parameters bool",
            lambda r: r["program"].__setitem__("free_parameters", False),
        ),
        ("length float-free text", lambda r: r["program"].__setitem__("length", "728")),
        (
            "threshold short",
            lambda r: r["comparison"].__setitem__("threshold_bits", "3ddb"),
        ),
        (
            "band one edge",
            lambda r: r["comparison"].__setitem__("band_bits", ["3dd8bd2fdda89128"]),
        ),
        (
            "band not list",
            lambda r: r["comparison"].__setitem__("band_bits", "3dd8bd2fdda89128"),
        ),
        (
            "band edge case",
            lambda r: r["comparison"].__setitem__(
                "band_bits", ["3DD8BD2FDDA89128", "3dde3c8fd606ea4d"]
            ),
        ),
        ("digest short", lambda r: r["program"].__setitem__("sha256", "ab")),
        ("text with space", lambda r: r["renderer"].__setitem__("version", "1 5")),
        ("empty text", lambda r: r["source"].__setitem__("verifier_profile", "")),
        ("section not object", lambda r: r.__setitem__("renderer", [])),
        ("section extra key", lambda r: r["program"].__setitem__("note", "x")),
        ("top not object", lambda r: r.clear()),
    ],
)
def test_shape_refusals(label: str, mutate: object) -> None:
    assert (
        _reason(
            _mutated(mutate, seal=False),
            _program("workbench-first"),
            _request("workbench-first"),
        )
        == "shape"
    ), label


def test_a_receipt_that_is_not_an_object_is_refused_as_shape() -> None:
    assert _reason(b"[]", b"", b"") == "shape"


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("issuer", ("issuer_authority", "established")),
        ("use", ("current_use", "granted")),
        ("actuation", ("actuation_permitted", True)),
    ],
)
def test_authority_constants_are_required_before_anything_else(
    label: str, value: tuple[str, object]
) -> None:
    key, replacement = value
    data = _mutated(lambda r: r["authority"].__setitem__(key, replacement))
    assert _reason(data, b"", b"") == "authority-invalid", label


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["comparison"].__setitem__("comparison_sha256", "0" * 64),
        lambda r: r.__setitem__("semantic_sha256", "0" * 64),
        lambda r: r.__setitem__("receipt_sha256", "0" * 64),
    ],
)
def test_each_self_digest_is_recomputed(mutate: object) -> None:
    data = _mutated(mutate, seal=False)
    assert _reason(data, _program("workbench-first"), _request("workbench-first")) == (
        "receipt-digest"
    )


@pytest.mark.parametrize(
    "payload",
    [
        "text",
        None,
        b"x" * 8193,
        b"[" * 9 + b"]" * 9,
        b'{"a":1.5}',
        b'{"a":NaN}',
        b"\xff",
        b'{"b":1,"a":2}',
        b'{"a": 1}',
    ],
    ids=_short_id,
)
def test_receipt_bytes_are_bounded_canonical_and_integer_only(payload: object) -> None:
    assert _reason(payload, b"", b"") == "receipt-bytes"


@pytest.mark.parametrize(
    ("program", "source"),
    [
        (None, "workbench-first"),
        ("text", "workbench-first"),
        (b"x" * 524289, "workbench-first"),
        ("workbench-first", None),
        ("workbench-first", b"x" * 16385),
        ("drift", "workbench-first"),
    ],
    ids=_short_id,
)
def test_missing_custody(program: object, source: object) -> None:
    program_bytes = (
        _program(program) if isinstance(program, str) and program != "text" else program
    )
    source_bytes = _request(source) if isinstance(source, str) else source
    assert _reason(_receipt("workbench-first"), program_bytes, source_bytes) == (
        "missing-custody"
    )


def test_a_verifier_profile_crossing_is_a_source_mismatch() -> None:
    data = _mutated(
        lambda r: r["source"].__setitem__("verifier_profile", "other-profile")
    )
    assert _reason(data, _program("workbench-first"), _request("workbench-first")) == (
        "source-mismatch"
    )


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("schedule", "schedule_sha256", "0" * 64),
        ("schedule", "steps", 99),
        ("schedule", "order", 9),
        ("schedule", "logical_rotations", 1),
        ("schedule", "dt_bits", "3f80000000000000"),
        ("schedule", "rational_drift", ["1", "3"]),
    ],
)
def test_every_schedule_field_is_checked_against_the_source(
    section: str, key: str, value: object
) -> None:
    data = _mutated(lambda r: r[section].__setitem__(key, value))
    assert _reason(data, _program("workbench-first"), _request("workbench-first")) == (
        "source-mismatch"
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("package", "another-package"),
        ("entry_point", "another.module:render"),
    ],
)
def test_the_renderer_pin_must_name_the_qualified_renderer(
    key: str, value: str
) -> None:
    data = _mutated(lambda r: r["renderer"].__setitem__(key, value))
    assert _reason(data, _program("workbench-first"), _request("workbench-first")) == (
        "renderer-unsupported"
    )


def test_a_withdrawn_renderer_is_refused_before_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pin = _decoded("workbench-first")["renderer"]
    assert isinstance(pin, dict)
    monkeypatch.setattr(
        q, "WITHDRAWN_RENDERER_SOURCES", frozenset({pin["module_sha256"]})
    )
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
        )
        == "renderer-withdrawn"
    )


def test_an_unqualified_running_renderer_neither_issues_nor_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pin = _decoded("workbench-first")["renderer"]
    assert isinstance(pin, dict)
    monkeypatch.setattr(
        q, "QUALIFIED_RENDERER_SOURCES", frozenset({pin["module_sha256"]})
    )
    monkeypatch.setattr(q, "_module_sha256", lambda path: "f" * 64)
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
        )
        == "renderer-unsupported"
    )
    with pytest.raises(q.ProgramReceiptError) as caught:
        q.issue_static_program_receipt(_request("workbench-first"))
    assert caught.value.reason == "renderer-unsupported"


def test_the_running_renderer_source_is_qualified() -> None:
    source = Path(quantum_static_v2.__file__).read_bytes()
    assert _sha(source) in q.QUALIFIED_RENDERER_SOURCES
    pin = _decoded("workbench-first")["renderer"]
    assert isinstance(pin, dict)
    assert _sha(source) == pin["module_sha256"]


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("program", "wire_order", "q0-most-significant"),
        ("program", "qasm_version", "2.0"),
        ("program", "gate_library", "qelib1.inc"),
        ("program", "angle_encoding", "fixed-decimal"),
        ("program", "free_parameters", 1),
        ("comparison", "availability", "not-evaluable"),
        ("comparison", "operator_target", "exp-of-full-hamiltonian"),
        ("comparison", "phase_mode", "phase-aligned"),
        ("comparison", "norm", "frobenius"),
        ("comparison", "band_bits", ["3dd8bd2fdda89128", "3dde3c8fd606ea4e"]),
        ("comparison", "rule", "exclusive"),
        ("comparison", "guard_status", "qualified"),
        ("comparison", "profile", "bridge-phase-aligned-v1"),
    ],
)
def test_every_policy_field_is_the_profiles(
    section: str, key: str, value: object
) -> None:
    data = _mutated(lambda r: r[section].__setitem__(key, value))
    assert _reason(data, _program("workbench-first"), _request("workbench-first")) == (
        "policy-mismatch"
    )


# --- detached measurement --------------------------------------------------------


def _measurement_with(**changes: object) -> bytes:
    measurement = json.loads(_measurement("workbench-first"))
    measurement.update(changes)
    return _seal_measurement(measurement)


@pytest.mark.parametrize(
    "payload",
    [
        "text",
        b"x" * 2049,
        b"[" * 7 + b"]" * 7,
        b"[]",
        b'{"a":1}',
    ],
    ids=_short_id,
)
def test_measurement_bytes_are_bounded_and_closed(payload: object) -> None:
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
            payload,
        )
        == "measurement-invalid"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"schema": "spo.other.v1"},
        {"precision": "binary32"},
        {"evaluator": "pin"},
        {"evaluator": {"package": "x"}},
        {"comparison_sha256": "0" * 64},
        {"semantic_sha256": "0" * 64},
        {"value_bits": "7ff0000000000000"},
        {"value_bits": "7ff8000000000000"},
        {"value_bits": "bff0000000000000"},
        {"value_bits": "3FF0000000000000"},
        {"value_bits": 0},
        {"value_bits": "3ff0000000000000"},
    ],
)
def test_measurement_fields_are_validated(changes: dict[str, object]) -> None:
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
            _measurement_with(**changes),
        )
        == "measurement-invalid"
    )


def test_an_evaluator_label_with_non_printable_text_is_refused() -> None:
    measurement = json.loads(_measurement("workbench-first"))
    measurement["evaluator"]["blas"] = "x\ty"
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
            _seal_measurement(measurement),
        )
        == "measurement-invalid"
    )


def test_a_measurement_with_an_unsealed_digest_is_refused() -> None:
    measurement = json.loads(_measurement("workbench-first"))
    measurement["measurement_sha256"] = "0" * 64
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
            _canonical(measurement),
        )
        == "measurement-invalid"
    )


def test_an_evaluator_label_with_a_space_is_admitted() -> None:
    measurement = json.loads(_measurement("workbench-first"))
    measurement["evaluator"]["blas"] = "scipy-openblas 0.3.29"
    reading = q.receive_static_program_receipt(
        _receipt("workbench-first"),
        _program("workbench-first"),
        _request("workbench-first"),
        _seal_measurement(measurement),
    )
    assert reading.issuer_measurement == "validated"


# --- replay states ---------------------------------------------------------------


@pytest.mark.parametrize(
    "budget",
    [
        q.EvaluationBudget(max_gate_applications=56),
        q.EvaluationBudget(max_target_rotations=1),
        q.EvaluationBudget(max_dimension=4),
    ],
)
def test_an_over_budget_replay_asserts_no_verdict(budget: q.EvaluationBudget) -> None:
    reading = q.receive_static_program_receipt(
        _receipt("workbench-first"),
        _program("workbench-first"),
        _request("workbench-first"),
        budget=budget,
    )
    assert reading.replay_status == "evaluation-exhausted"
    assert reading.replay_value_bits is None
    assert reading.verdict == "within-threshold"


def test_a_budget_exactly_at_the_cost_still_evaluates() -> None:
    receipt = _decoded("workbench-first")
    schedule = receipt["schedule"]
    assert isinstance(schedule, dict)
    budget = q.EvaluationBudget(
        max_gate_applications=57,
        max_target_rotations=schedule["logical_rotations"],
        max_dimension=8,
    )
    reading = q.receive_static_program_receipt(
        _receipt("workbench-first"),
        _program("workbench-first"),
        _request("workbench-first"),
        budget=budget,
    )
    assert reading.replay_status == "verdict-confirmed"


def test_an_in_band_replay_reads_boundary_unsettled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        q, "_error_bits", lambda program, schedule: q.STATIC_THRESHOLD_BITS
    )
    reading = q.receive_static_program_receipt(
        _receipt("workbench-first"),
        _program("workbench-first"),
        _request("workbench-first"),
    )
    assert reading.replay_status == "boundary-unsettled"
    assert reading.replay_value_bits == q.STATIC_THRESHOLD_BITS


def test_a_contradicting_replay_is_a_comparison_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(q, "_error_bits", lambda program, schedule: _bits(1.0))
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
        )
        == "comparison-mismatch"
    )


def test_the_issuer_does_not_issue_in_band(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        q, "_error_bits", lambda program, schedule: q.STATIC_BAND_BITS[0]
    )
    with pytest.raises(q.ProgramReceiptError) as caught:
        q.issue_static_program_receipt(_request("workbench-first"))
    assert caught.value.reason == "boundary-unsettled"


def test_the_issuer_records_an_exceeding_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(q, "_error_bits", lambda program, schedule: _bits(0.5))
    issued = q.issue_static_program_receipt(_request("single-term"))
    assert json.loads(issued.receipt)["comparison"]["verdict"] == "exceeds-threshold"
    reading = q.receive_static_program_receipt(
        issued.receipt, issued.program, _request("single-term"), issued.measurement
    )
    assert reading.verdict == "exceeds-threshold"
    assert reading.replay_status == "verdict-confirmed"


def test_the_issuer_refuses_a_source_that_does_not_verify() -> None:
    with pytest.raises(q.ProgramReceiptError) as caught:
        q.issue_static_program_receipt(b"{}")
    assert caught.value.reason == "source-refused"


# --- the comparison constants and the evaluator ----------------------------------


def test_the_constants_are_the_declared_binary64_values() -> None:
    def value(bits: str) -> float:
        return float(struct.unpack(">d", bytes.fromhex(bits))[0])

    assert value(q.STATIC_THRESHOLD_BITS) == 1e-10
    assert value(q.STATIC_BAND_BITS[0]) == 9e-11
    assert value(q.STATIC_BAND_BITS[1]) == 1.1e-10


def _neighbour(bits: str, step: int) -> str:
    return f"{int(bits, 16) + step:016x}"


@pytest.mark.parametrize(
    ("bits", "expected"),
    [
        ("0000000000000000", "within-threshold"),
        ("0000000000000001", "within-threshold"),
        (_neighbour(q.STATIC_BAND_BITS[0], -1), "within-threshold"),
        (q.STATIC_BAND_BITS[0], "boundary-unsettled"),
        (_neighbour(q.STATIC_THRESHOLD_BITS, -1), "boundary-unsettled"),
        (q.STATIC_THRESHOLD_BITS, "boundary-unsettled"),
        (_neighbour(q.STATIC_THRESHOLD_BITS, 1), "boundary-unsettled"),
        (q.STATIC_BAND_BITS[1], "boundary-unsettled"),
        (_neighbour(q.STATIC_BAND_BITS[1], 1), "exceeds-threshold"),
        ("7fefffffffffffff", "exceeds-threshold"),
    ],
)
def test_classification_at_the_exact_edges(bits: str, expected: str) -> None:
    assert q.classify_static_comparison(bits) == expected


@pytest.mark.parametrize(
    "bits",
    [
        "8000000000000000",
        "bff0000000000000",
        "7ff0000000000000",
        "7ff8000000000000",
        "3DDB7CDFD9D7BDBB",
        "3ddb",
        "",
    ],
)
def test_classification_refuses_invalid_bits(bits: str) -> None:
    with pytest.raises(q.ProgramReceiptError) as caught:
        q.classify_static_comparison(bits)
    assert caught.value.reason == "measurement-invalid"


@pytest.mark.parametrize("relative", sorted(EXPECTED["evaluator_vectors"]))
def test_shifted_programs_classify_as_their_real_error(relative: str) -> None:
    vector = EXPECTED["evaluator_vectors"][relative]
    program = (OWN / relative).read_bytes()
    bits = q.static_program_error_bits(
        program, (FIXTURES / vector["request"]).read_bytes()
    )
    assert bits is not None
    assert q.classify_static_comparison(bits) == vector["classification"]


def test_the_shifted_errors_follow_the_angle_shift_formula() -> None:
    for label, target in (
        ("below-band", 8.5e-11),
        ("in-band", 1.0e-10),
        ("above-band", 1.15e-10),
    ):
        program = (OWN / f"evaluator/single-term-{label}.qasm").read_bytes()
        bits = q.static_program_error_bits(program, _request("single-term"))
        assert bits is not None
        value = struct.unpack(">d", bytes.fromhex(bits))[0]
        assert math.isclose(value, target, rel_tol=1e-5)


def test_a_two_pi_edit_is_seen_by_the_phase_sensitive_comparison() -> None:
    program = _program("single-term").replace(
        b"rz(0.09375) q[0];",
        b"rz(" + repr(0.09375 + 2 * math.pi).encode() + b") q[0];",
        1,
    )
    bits = q.static_program_error_bits(program, _request("single-term"))
    assert bits is not None
    assert math.isclose(struct.unpack(">d", bytes.fromhex(bits))[0], 2.0, rel_tol=1e-9)
    assert q.classify_static_comparison(bits) == "exceeds-threshold"


def test_reversing_the_rotation_order_is_seen() -> None:
    program = _program("workbench-first").decode("ascii").splitlines()
    header, gates = program[:3], program[3:]
    blocks = [gates[0:1], gates[1:2], gates[2:3]]
    rest = gates[3:]
    pairs = [rest[i : i + 18] for i in range(0, len(rest), 18)]
    reordered = (
        header
        + [line for block in blocks for line in block]
        + [line for pair in reversed(pairs) for line in pair]
    )
    bits = q.static_program_error_bits(
        ("\n".join(reordered) + "\n").encode("ascii"), _request("workbench-first")
    )
    assert bits is not None
    assert q.classify_static_comparison(bits) == "exceeds-threshold"


@pytest.mark.parametrize(
    "line",
    [
        b"gphase(0.5) q[0];",
        b"x q[0];",
        b"rz q[0];",
        b"h(0.5) q[0];",
        b"cx q[0];",
        b"u q;",
    ],
)
def test_the_evaluator_admits_only_the_profiles_gate_calls(line: bytes) -> None:
    program = _program("single-term") + line + b"\n"
    with pytest.raises(q.ProgramReceiptError) as caught:
        q.static_program_error_bits(program, _request("single-term"))
    assert caught.value.reason == "program-mismatch"


@pytest.mark.parametrize(
    ("program", "request_bytes", "reason"),
    [
        ("text", b"", "missing-custody"),
        (b"x" * 524289, b"", "missing-custody"),
        (b"", b"{}", "source-refused"),
        (b"\xff\n\n\n", None, "program-mismatch"),
    ],
    ids=_short_id,
)
def test_evaluator_input_refusals(
    program: object, request_bytes: object, reason: str
) -> None:
    payload = _request("single-term") if request_bytes is None else request_bytes
    with pytest.raises(q.ProgramReceiptError) as caught:
        q.static_program_error_bits(program, payload)
    assert caught.value.reason == reason


def test_the_evaluator_stops_before_matrix_work_over_budget() -> None:
    assert (
        q.static_program_error_bits(
            _program("workbench-first"),
            _request("workbench-first"),
            budget=q.EvaluationBudget(max_gate_applications=10),
        )
        is None
    )


# --- the reading ------------------------------------------------------------------


def test_a_reading_is_immutable_and_grants_nothing() -> None:
    reading = q.receive_static_program_receipt(
        _receipt("single-term"), _program("single-term"), _request("single-term")
    )
    assert reading.issuer_measurement == "absent"
    assert reading.issuer_authority == "not-established"
    assert reading.current_use == "not-granted"
    assert reading.qpu_execution_permitted is False
    assert reading.actuation_permitted is False
    field = "verdict"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(reading, field, "exceeds-threshold")


def test_a_bytearray_receipt_program_and_source_are_read() -> None:
    reading = q.receive_static_program_receipt(
        bytearray(_receipt("single-term")),
        bytearray(_program("single-term")),
        bytearray(_request("single-term")),
        bytearray(_measurement("single-term")),
    )
    assert reading.replay_status == "verdict-confirmed"


def test_the_public_names_are_exported() -> None:
    from scpn_phase_orchestrator import adapters

    for name in (
        "EvaluationBudget",
        "IssuedStaticProgramReceipt",
        "ProgramReceiptError",
        "StaticProgramReceiptReading",
        "classify_static_comparison",
        "issue_static_program_receipt",
        "receive_static_program_receipt",
        "static_program_error_bits",
    ):
        assert name in adapters.__all__
        assert getattr(adapters, name) is getattr(q, name)


def _dense_cx(n: int, control: int, target: int) -> NDArray[np.complex128]:
    dim = 2**n
    matrix = np.zeros((dim, dim), dtype=np.complex128)
    for column in range(dim):
        row = column ^ (1 << target) if (column >> control) & 1 else column
        matrix[row, column] = 1.0
    return matrix


@pytest.mark.parametrize(
    ("control", "target"), [(c, t) for c in range(3) for t in range(3) if c != t]
)
def test_the_structured_cnot_equals_the_dense_cnot(control: int, target: int) -> None:
    identity = np.eye(8, dtype=np.complex128).reshape((2, 2, 2, 8))
    applied = q._apply_cx(identity, 3, control, target).reshape(8, 8)
    assert np.array_equal(applied, _dense_cx(3, control, target))


@pytest.mark.parametrize("qubit", [0, 1, 2])
def test_the_structured_one_qubit_gate_equals_the_dense_gate(qubit: int) -> None:
    gate = np.array([[1.0, 2.0j], [3.0, 4.0]], dtype=np.complex128)
    dense = np.eye(1, dtype=np.complex128)
    for index in reversed(range(3)):
        factor = gate if index == qubit else np.eye(2, dtype=np.complex128)
        dense = np.asarray(np.kron(dense, factor), dtype=np.complex128)
    identity = np.eye(8, dtype=np.complex128).reshape((2, 2, 2, 8))
    applied = q._apply_one(identity, 3, qubit, gate).reshape(8, 8)
    assert np.array_equal(applied, dense)


# --- bounds at their exact edges and partial re-sealing ---------------------------


def _padded(size: int) -> bytes:
    stub = b'{"a":""}'
    return b'{"a":"' + b"x" * (size - len(stub)) + b'"}'


def test_the_receipt_bound_is_inclusive_at_8192_bytes() -> None:
    assert len(_padded(8192)) == 8192
    assert _reason(_padded(8192), b"", b"") == "shape"
    assert _reason(_padded(8193), b"", b"") == "receipt-bytes"


def test_the_measurement_bound_is_inclusive_at_2048_bytes() -> None:
    args = (
        _receipt("workbench-first"),
        _program("workbench-first"),
        _request("workbench-first"),
    )
    assert _reason(*args, _padded(2048)) == "measurement-invalid"
    with pytest.raises(q.ProgramReceiptError):
        q.receive_static_program_receipt(*args, _padded(2049))


def _reseal_outer(receipt: dict[str, object], *, semantic: bool) -> bytes:
    """Recompute the receipt digest, and the semantic digest if asked, but never the
    comparison digest."""
    if semantic:
        receipt["semantic_sha256"] = _sha(
            _projection("semantic", _semantic_fields(receipt))
        )
    receipt["receipt_sha256"] = _sha(
        _projection("receipt", _without(receipt, "receipt_sha256"))
    )
    return _canonical(receipt)


def test_a_wrong_comparison_digest_is_caught_by_itself() -> None:
    receipt = _decoded("workbench-first")
    comparison = receipt["comparison"]
    assert isinstance(comparison, dict)
    comparison["comparison_sha256"] = "0" * 64
    data = _reseal_outer(receipt, semantic=True)
    assert _reason(data, _program("workbench-first"), _request("workbench-first")) == (
        "receipt-digest"
    )


def test_a_wrong_semantic_digest_is_caught_by_itself() -> None:
    receipt = _decoded("workbench-first")
    receipt["semantic_sha256"] = "0" * 64
    data = _reseal_outer(receipt, semantic=False)
    assert _reason(data, _program("workbench-first"), _request("workbench-first")) == (
        "receipt-digest"
    )


@pytest.mark.parametrize(
    ("section", "key"), [("program", "length"), ("source", "raw_length")]
)
def test_a_declared_length_must_equal_the_bytes_even_with_their_digest(
    section: str, key: str
) -> None:
    def lengthen(receipt: dict[str, object]) -> None:
        part = receipt[section]
        assert isinstance(part, dict)
        part[key] = part[key] + 1

    data = _mutated(lengthen)
    assert _reason(data, _program("workbench-first"), _request("workbench-first")) == (
        "missing-custody"
    )


@pytest.mark.parametrize(
    ("section", "digest_key", "length_key", "size"),
    [
        ("program", "sha256", "length", 524289),
        ("source", "raw_sha256", "raw_length", 16385),
    ],
)
def test_custody_refuses_bytes_over_their_bound_even_when_declared(
    section: str, digest_key: str, length_key: str, size: int
) -> None:
    payload = b"x" * size

    def declare(receipt: dict[str, object]) -> None:
        part = receipt[section]
        assert isinstance(part, dict)
        part[digest_key] = _sha(payload)
        part[length_key] = size

    data = _mutated(declare)
    program = payload if section == "program" else _program("workbench-first")
    source = payload if section == "source" else _request("workbench-first")
    assert _reason(data, program, source) == "missing-custody"


# --- qualification asked for by the receiving review --------------------------------


def test_the_static_profile_admits_no_raw_only_source_variation() -> None:
    """A static request must be its own canonical form, so the same request in other
    bytes is refused by the source verifier, not read as a raw-custody variation."""
    variant = _request("workbench-first") + b" "

    def custody(receipt: dict[str, object]) -> None:
        source = receipt["source"]
        assert isinstance(source, dict)
        source["raw_sha256"] = _sha(variant)
        source["raw_length"] = len(variant)

    data = _mutated(custody)
    assert _reason(data, _program("workbench-first"), variant) == "source-refused"


def test_an_unknown_evaluator_is_an_observation_without_authority() -> None:
    measurement = json.loads(_measurement("workbench-first"))
    measurement["evaluator"] = {
        "package": "unknown-evaluator",
        "version": "0",
        "module_sha256": "0" * 64,
        "numpy": "0",
        "blas": "unknown",
        "machine": "unknown",
    }
    reading = q.receive_static_program_receipt(
        _receipt("workbench-first"),
        _program("workbench-first"),
        _request("workbench-first"),
        _seal_measurement(measurement),
    )
    assert reading.issuer_measurement == "validated"
    assert reading.replay_status == "verdict-confirmed"
    assert reading.issuer_authority == "not-established"
    assert reading.current_use == "not-granted"


# --- review findings: withdrawn running renderer, evaluator input, authority shape --


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r["authority"].__setitem__("qpu_execution_permitted", 0),
        lambda r: r["authority"].__setitem__("actuation_permitted", None),
        lambda r: r["authority"].pop("current_use"),
        lambda r: r["authority"].__setitem__("note", "x"),
        lambda r: r.__setitem__("authority", []),
        lambda r: r.__setitem__("authority", "not-established"),
    ],
)
def test_any_authority_other_than_the_four_constants_is_authority_invalid(
    mutate: object,
) -> None:
    data = _mutated(mutate, seal=False)
    assert _reason(data, b"", b"") == "authority-invalid"


def test_a_withdrawn_running_renderer_does_not_issue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    running = _sha(Path(quantum_static_v2.__file__).read_bytes())
    monkeypatch.setattr(q, "WITHDRAWN_RENDERER_SOURCES", frozenset({running}))
    with pytest.raises(q.ProgramReceiptError) as caught:
        q.issue_static_program_receipt(_request("workbench-first"))
    assert caught.value.reason == "renderer-withdrawn"


def test_a_withdrawn_running_renderer_does_not_read_another_pins_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pin = _decoded("workbench-first")["renderer"]
    assert isinstance(pin, dict)
    running = "e" * 64
    monkeypatch.setattr(
        q, "QUALIFIED_RENDERER_SOURCES", frozenset({pin["module_sha256"], running})
    )
    monkeypatch.setattr(q, "WITHDRAWN_RENDERER_SOURCES", frozenset({running}))
    monkeypatch.setattr(q, "_module_sha256", lambda path: running)
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
        )
        == "renderer-withdrawn"
    )


def test_withdrawal_is_checked_before_qualification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    running = _sha(Path(quantum_static_v2.__file__).read_bytes())
    monkeypatch.setattr(q, "QUALIFIED_RENDERER_SOURCES", frozenset())
    monkeypatch.setattr(q, "WITHDRAWN_RENDERER_SOURCES", frozenset({running}))
    with pytest.raises(q.ProgramReceiptError) as caught:
        q.issue_static_program_receipt(_request("workbench-first"))
    assert caught.value.reason == "renderer-withdrawn"
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
        )
        == "renderer-withdrawn"
    )


_HEADER_3 = b'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\n'
_HEADER_1 = b'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\n'


@pytest.mark.parametrize(
    ("program", "request_name"),
    [
        (_HEADER_3 + b"h q[4];\n", "workbench-first"),
        (_HEADER_3 + b"h q[3];\n", "workbench-first"),
        (_HEADER_1 + b"h q[1];\n", "single-term"),
        (_HEADER_3 + b"cx q[0], q[0];\n", "workbench-first"),
        (_HEADER_3 + b"cx q[0], q[4];\n", "workbench-first"),
        (_HEADER_3 + b"cx q[4], q[0];\n", "workbench-first"),
        (_HEADER_3 + b"rz(1.0) q[0], q[1];\n", "workbench-first"),
        (_HEADER_3 + b"cx(1.0) q[0], q[1];\n", "workbench-first"),
        (_HEADER_3 + b"h(1.0) q[0];\n", "workbench-first"),
        (_HEADER_3 + b"h q[0], q[1];\n", "workbench-first"),
        (_HEADER_3 + b"rz q[0];\n", "workbench-first"),
        (_HEADER_3 + b"rz(1e400) q[0];\n", "workbench-first"),
        (_HEADER_3 + b"h q[01];\n", "workbench-first"),
        (b"NOT_OPENQASM\nBAD_INCLUDE\nqubit[999] q;\n", "workbench-first"),
        (b'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\n', "workbench-first"),
        (b"", "workbench-first"),
        (b"OPENQASM 3.0;\n", "workbench-first"),
    ],
)
def test_the_evaluator_refuses_malformed_programs(
    program: bytes, request_name: str
) -> None:
    with pytest.raises(q.ProgramReceiptError) as caught:
        q.static_program_error_bits(program, _request(request_name))
    assert caught.value.reason == "program-mismatch"


def test_a_header_only_program_of_the_right_width_is_the_identity() -> None:
    bits = q.static_program_error_bits(_HEADER_1, _request("empty"))
    assert bits == "0000000000000000"


def test_an_evaluator_module_digest_must_be_a_sha256() -> None:
    measurement = json.loads(_measurement("workbench-first"))
    measurement["evaluator"]["module_sha256"] = "not-a-digest"
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
            _seal_measurement(measurement),
        )
        == "measurement-invalid"
    )


@pytest.mark.parametrize(
    "caps",
    [
        {"max_gate_applications": -1},
        {"max_target_rotations": True},
        {"max_dimension": 2.0},
        {"max_dimension": "256"},
    ],
)
def test_an_evaluation_budget_refuses_invalid_caps(caps: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        q.EvaluationBudget(**caps)


def test_a_zero_budget_is_valid_and_exhausts_any_gate() -> None:
    budget = q.EvaluationBudget(max_gate_applications=0)
    assert (
        q.static_program_error_bits(
            _program("single-term"), _request("single-term"), budget=budget
        )
        is None
    )


def test_a_withdrawn_pin_is_refused_while_the_running_renderer_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pin = _decoded("workbench-first")["renderer"]
    assert isinstance(pin, dict)
    running = "d" * 64
    monkeypatch.setattr(
        q, "QUALIFIED_RENDERER_SOURCES", frozenset({pin["module_sha256"], running})
    )
    monkeypatch.setattr(
        q, "WITHDRAWN_RENDERER_SOURCES", frozenset({pin["module_sha256"]})
    )
    monkeypatch.setattr(q, "_module_sha256", lambda path: running)
    assert (
        _reason(
            _receipt("workbench-first"),
            _program("workbench-first"),
            _request("workbench-first"),
        )
        == "renderer-withdrawn"
    )


def test_an_authority_list_of_the_four_names_is_authority_invalid() -> None:
    names = [
        "issuer_authority",
        "current_use",
        "qpu_execution_permitted",
        "actuation_permitted",
    ]
    data = _mutated(lambda r: r.__setitem__("authority", names), seal=False)
    assert _reason(data, b"", b"") == "authority-invalid"
