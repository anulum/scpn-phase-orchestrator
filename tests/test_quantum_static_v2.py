# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests of the static evolution request v2 receiver

"""The v2 receiver against the producer's reference bytes and its refusals.

The 19 request files and ``expected.json`` under ``tests/fixtures/quantum_static_v2``
are the producer's reference bytes, copied unchanged. Every accepted schedule must
equal the reference bit for bit, and every refusal must give the reference's
typed reason.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import struct
from pathlib import Path

import pytest

from scpn_phase_orchestrator.adapters import quantum_static_v2 as v2
from scpn_phase_orchestrator.adapters.openqasm_conformance import check_openqasm3
from scpn_phase_orchestrator.adapters.quantum_static_v2 import (
    StaticV2RequestError,
    receive_static_v2_request,
    render_static_v2_openqasm,
)

FIXTURES = Path(__file__).parent / "fixtures" / "quantum_static_v2"
EXPECTED = json.loads((FIXTURES / "expected.json").read_bytes())["cases"]
NAMES = sorted(EXPECTED)


def _request(
    k: list[list[float]],
    w: list[float],
    sites: list[str],
    time: float,
    steps: int,
    order: int,
) -> dict[str, object]:
    """Build a request as the producer does (raw, effective terms, three digests)."""
    raw = {
        "K_rad_s_bits": [[v2._bits(value) for value in row] for row in k],
        "omega_rad_s_bits": [v2._bits(value) for value in w],
        "sites": sites,
    }
    effective = v2._effective_terms(k, w)
    request: dict[str, object] = {
        "schema": "knm.scpn-upde.v2",
        "scope": "static-computation",
        "basis": "computational-little-endian",
        "formula_profile": "xy-chronological-unmerged-v1",
        "resource_profile": "xg21-static-cpu-witness-v1",
        "raw": raw,
        "raw_sha256": v2._digest(raw),
        "time_s_bits": v2._bits(time),
        "steps": steps,
        "order": order,
        "effective_terms": effective,
        "effective_sha256": v2._digest(effective),
        "qpu_execution_permitted": False,
        "actuation_permitted": False,
    }
    return {**request, "request_sha256": v2._digest(request)}


def _rehash(request: dict[str, object]) -> bytes:
    body = {key: value for key, value in request.items() if key != "request_sha256"}
    return v2._canonical({**body, "request_sha256": v2._digest(body)})


def _base() -> tuple[bytes, dict[str, object]]:
    data = (FIXTURES / "requests" / "workbench-first.json").read_bytes()
    return data, json.loads(data)


def _variant(field: str, value: object) -> bytes:
    _, base = _base()
    row = copy.deepcopy(base)
    row[field] = value
    return _rehash(row)


@pytest.mark.parametrize("name", NAMES)
def test_every_reference_request_gives_the_reference_schedule(name: str) -> None:
    data = (FIXTURES / "requests" / f"{name}.json").read_bytes()
    schedule = receive_static_v2_request(data).to_dict()
    expected = {
        k: v for k, v in EXPECTED[name].items() if k != "terms_verified_on_workbench"
    }
    assert {k: schedule[k] for k in expected} == expected
    assert schedule["request_sha256"] == json.loads(data)["request_sha256"]
    assert schedule["transport_bytes"] == len(data)
    assert schedule["qpu_execution_permitted"] is False
    assert schedule["actuation_permitted"] is False


def test_the_seven_step_drift_is_exact() -> None:
    data = (FIXTURES / "requests" / "drift.json").read_bytes()
    schedule = receive_static_v2_request(data)
    assert schedule.rational_drift == ("3", "144115188075855872")
    assert schedule.logical_rotations == 119


def _refusal_cases() -> dict[str, tuple[bytes, str]]:
    base_bytes, base = _base()
    raw = copy.deepcopy(base["raw"])
    assert isinstance(raw, dict)
    raw["omega_rad_s_bits"] = raw["omega_rad_s_bits"][:-1]
    effective = base["effective_terms"]
    assert isinstance(effective, list)
    return {
        "noncanonical-prefix": (b" " + base_bytes, "canonical-request-bytes"),
        "duplicate-scope": (
            b'{"scope":"static-computation",' + base_bytes[1:],
            "canonical-request-bytes",
        ),
        "non-ascii": (
            base_bytes.replace(b'"a"', '"á"'.encode()),
            "canonical-request-bytes",
        ),
        "shape-extra": (_variant("result_scope", "measurement"), "shape"),
        "raw-dimensions": (_variant("raw", raw), "raw-dimensions"),
        "reordered-terms": (
            _variant("effective_terms", effective[::-1]),
            "effective-order-or-coefficient",
        ),
        "different-raw-subject": (_variant("raw_sha256", "0" * 64), "subject-digest"),
        "infinite-time": (
            _variant("time_s_bits", "7ff0000000000000"),
            "finite-binary64-required",
        ),
        "negative-zero-time": (
            _variant("time_s_bits", v2._bits(-0.0)),
            "positive-total-time",
        ),
        "half-underflow": (
            v2._canonical(_request([[0.0]], [0.75], ["a"], 5e-324, 1, 2)),
            "exact-half-step",
        ),
        "step-underflow": (
            v2._canonical(_request([[0.0]], [0.75], ["a"], 5e-324, 2, 1)),
            "positive-step-duration",
        ),
        "angle-underflow": (
            v2._canonical(_request([[0.0]], [2e-15], ["a"], 5e-324, 1, 1)),
            "representable-angle",
        ),
        "angle-overflow": (
            v2._canonical(_request([[0.0]], [9.1e307], ["a"], 0.25, 1, 1)),
            "representable-angle",
        ),
        "byte-budget": (b" " * 16385, "request-byte-budget"),
        "scope-actuation": (_variant("actuation_permitted", True), "shape"),
    }


@pytest.mark.parametrize("name", sorted(_refusal_cases()))
def test_each_refusal_gives_its_typed_reason(name: str) -> None:
    data, reason = _refusal_cases()[name]
    with pytest.raises(StaticV2RequestError) as caught:
        receive_static_v2_request(data)
    assert caught.value.reason == reason


def test_an_asymmetric_coupling_is_refused() -> None:
    request = _request([[0.0, 0.25], [0.25, 0.0]], [0.0, 0.0], ["a", "b"], 0.25, 1, 1)
    raw = copy.deepcopy(request["raw"])
    assert isinstance(raw, dict)
    raw["K_rad_s_bits"][0][1] = v2._bits(0.5)
    with pytest.raises(StaticV2RequestError, match="raw-xy-symmetry"):
        receive_static_v2_request(_rehash({**request, "raw": raw}))


def test_a_payload_that_is_not_bytes_is_refused() -> None:
    with pytest.raises(StaticV2RequestError, match="canonical-request-bytes"):
        receive_static_v2_request("{}")


def _shape_variants() -> list[tuple[str, object]]:
    _, base = _base()
    raw = base["raw"]
    terms = base["effective_terms"]
    assert isinstance(raw, dict) and isinstance(terms, list)
    first = terms[0]
    return [
        ("schema", "knm.scpn-upde.v1"),
        ("steps", 0),
        ("steps", 33),
        ("steps", True),
        ("order", 3),
        ("time_s_bits", "3FC0000000000000"),
        ("raw_sha256", "A" * 64),
        ("raw", {**raw, "extra": []}),
        ("raw", {**raw, "sites": ["a", "a", "c"]}),
        ("raw", {**raw, "sites": [" a", "b", "c"]}),
        ("raw", {**raw, "omega_rad_s_bits": ["xyz"] * 3}),
        ("raw", {**raw, "K_rad_s_bits": [["00"] * 3] * 3}),
        ("raw", "none"),
        ("effective_terms", "none"),
        ("effective_terms", [{**first, "pauli": "ZZ"}]),
        ("effective_terms", [{**first, "indices": [8]}]),
        ("effective_terms", [{**first, "indices": [0, 0]}]),
        ("effective_terms", [{**first, "indices": [0, 1, 2]}]),
        ("effective_terms", [{**first, "coefficient_rad_s_bits": 5}]),
        ("effective_terms", [{**first, "extra": 1}]),
        ("effective_terms", [first] * 65),
    ]


@pytest.mark.parametrize(("field", "value"), _shape_variants())
def test_a_request_outside_the_profile_shape_is_refused(
    field: str, value: object
) -> None:
    with pytest.raises(StaticV2RequestError) as caught:
        receive_static_v2_request(_variant(field, value))
    assert caught.value.reason == "shape"


def test_a_request_that_is_not_an_object_is_refused() -> None:
    with pytest.raises(StaticV2RequestError, match="shape"):
        receive_static_v2_request(b"[]")


def test_the_rotation_budget_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    data = (FIXTURES / "requests" / "dense-8.json").read_bytes()
    monkeypatch.setattr(v2, "_MAX_LOGICAL_ROTATIONS", 4063)
    with pytest.raises(StaticV2RequestError, match="rotation-budget"):
        receive_static_v2_request(data)


@pytest.mark.parametrize("name", ["single-term", "workbench-second", "empty"])
def test_the_emitted_program_carries_the_exact_angles(name: str) -> None:
    data = (FIXTURES / "requests" / f"{name}.json").read_bytes()
    schedule = receive_static_v2_request(data)
    program = render_static_v2_openqasm(data)
    lines = program.splitlines()
    assert lines[:3] == [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"qubit[{schedule.n_sites}] q;",
    ]
    per_rotation = {"Z": 1, "XX": 7, "YY": 11}
    expected_lines = 3 + schedule.steps * sum(
        per_rotation[r.pauli] for r in schedule.per_step
    )
    assert len(lines) == expected_lines
    angles = [line[3 : line.index(")")] for line in lines[3:] if line.startswith("rz(")]
    expected_bits = [r.angle_bits for r in schedule.per_step] * schedule.steps
    assert [struct.pack(">d", float(angle)).hex() for angle in angles] == expected_bits


@pytest.mark.parametrize("name", ["dense-8", "drift", "diagonal-and-signed-zero"])
def test_the_emitted_program_is_conformant_in_stdgates_only(name: str) -> None:
    data = (FIXTURES / "requests" / f"{name}.json").read_bytes()
    schedule = receive_static_v2_request(data)
    report = check_openqasm3(render_static_v2_openqasm(data))
    assert report.conformant, report.issues
    assert report.extension_gates_used == ()
    assert report.custom_gates_declared == ()
    assert report.qubit_registers == (("q", schedule.n_sites),)


def test_the_byte_budget_boundary_is_exact() -> None:
    with pytest.raises(StaticV2RequestError) as at_budget:
        receive_static_v2_request(b" " * 16384)
    assert at_budget.value.reason == "canonical-request-bytes"
    with pytest.raises(StaticV2RequestError) as over_budget:
        receive_static_v2_request(b" " * 16385)
    assert over_budget.value.reason == "request-byte-budget"


def test_the_largest_reference_request_is_far_inside_the_byte_budget() -> None:
    sizes = [len(p.read_bytes()) for p in (FIXTURES / "requests").glob("*.json")]
    assert max(sizes) < 16384


def test_a_wrong_effective_digest_alone_is_refused() -> None:
    with pytest.raises(StaticV2RequestError) as caught:
        receive_static_v2_request(_variant("effective_sha256", "0" * 64))
    assert caught.value.reason == "subject-digest"


def test_a_wrong_request_digest_alone_is_refused() -> None:
    _, base = _base()
    row = {**base, "request_sha256": "0" * 64}
    with pytest.raises(StaticV2RequestError) as caught:
        receive_static_v2_request(v2._canonical(row))
    assert caught.value.reason == "subject-digest"


def test_a_positive_but_inexact_half_step_is_refused() -> None:
    # dt is three subnormal units: its half rounds to two, and 2 * half != dt.
    request = _request([[0.0]], [0.75], ["a"], 3 * 5e-324, 1, 2)
    with pytest.raises(StaticV2RequestError) as caught:
        receive_static_v2_request(v2._canonical(request))
    assert caught.value.reason == "exact-half-step"


@pytest.mark.parametrize("rows", [2, 4])
def test_a_coupling_matrix_of_the_wrong_order_is_refused(rows: int) -> None:
    _, base = _base()
    raw = copy.deepcopy(base["raw"])
    assert isinstance(raw, dict)
    raw["K_rad_s_bits"] = [["0000000000000000"] * 3 for _ in range(rows)]
    with pytest.raises(StaticV2RequestError) as caught:
        receive_static_v2_request(_variant("raw", raw))
    assert caught.value.reason == "raw-dimensions"


def test_a_ragged_coupling_matrix_is_refused() -> None:
    _, base = _base()
    raw = copy.deepcopy(base["raw"])
    assert isinstance(raw, dict)
    raw["K_rad_s_bits"][1] = raw["K_rad_s_bits"][1][:2]
    with pytest.raises(StaticV2RequestError) as caught:
        receive_static_v2_request(_variant("raw", raw))
    assert caught.value.reason == "raw-dimensions"


# The producer's lexical controls: each replaces one integer token in the
# reference bytes, and the shape alone would read every replacement as an integer.
LEXICAL_CONTROLS = [
    ("steps_fraction", b'"steps":1', b'"steps":1.0'),
    ("steps_exponent", b'"steps":1', b'"steps":1e0'),
    ("steps_explicit_exp_sign", b'"steps":1', b'"steps":1E+0'),
    ("order_fraction", b'"order":1', b'"order":1.0'),
    ("order_exponent", b'"order":1', b'"order":1e0'),
    ("order_fraction_zero_tail", b'"order":1', b'"order":1.00'),
    ("index_fraction", b'"indices":[0]', b'"indices":[0.0]'),
    ("index_exponent", b'"indices":[0]', b'"indices":[0e0]'),
    ("index_signed_zero", b'"indices":[0]', b'"indices":[-0]'),
    ("steps_nan", b'"steps":1', b'"steps":NaN'),
    ("steps_infinity", b'"steps":1', b'"steps":-Infinity'),
]


@pytest.mark.parametrize(
    ("label", "before", "after"), LEXICAL_CONTROLS, ids=[c[0] for c in LEXICAL_CONTROLS]
)
def test_a_number_token_that_is_not_a_canonical_integer_is_refused(
    label: str, before: bytes, after: bytes
) -> None:
    data, _ = _base()
    assert data.count(before) == 1, label
    with pytest.raises(StaticV2RequestError) as caught:
        receive_static_v2_request(data.replace(before, after, 1))
    assert caught.value.reason == "canonical-request-bytes"


def test_a_preview_edit_cannot_change_the_schedule_or_its_program() -> None:
    data = (FIXTURES / "requests" / "drift.json").read_bytes()
    schedule = receive_static_v2_request(data)
    before = schedule.to_dict()
    program = render_static_v2_openqasm(data)
    preview = schedule.to_dict()
    per_step = preview["per_step"]
    assert isinstance(per_step, list)
    first = per_step[0]
    assert isinstance(first, dict)
    first["indices"].append(7)
    first["angle_bits"] = "0000000000000000"
    per_step.clear()
    preview["steps"] = 99
    assert schedule.to_dict() == before
    assert render_static_v2_openqasm(data) == program
    assert schedule.per_step[0].to_dict() is not schedule.per_step[0].to_dict()


@pytest.mark.parametrize("field", ["pauli", "indices", "angle_bits"])
def test_a_rotation_field_cannot_be_reassigned(field: str) -> None:
    schedule = receive_static_v2_request(
        (FIXTURES / "requests" / "workbench-second.json").read_bytes()
    )
    rotation = schedule.per_step[0]
    assert isinstance(schedule.per_step, tuple)
    assert isinstance(rotation.indices, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(rotation, field, None)


@pytest.mark.parametrize("field", ["per_step", "steps", "schedule_sha256"])
def test_a_schedule_field_cannot_be_reassigned(field: str) -> None:
    schedule = receive_static_v2_request(
        (FIXTURES / "requests" / "workbench-second.json").read_bytes()
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(schedule, field, None)


def test_the_program_is_derived_only_from_verified_bytes() -> None:
    data, _ = _base()
    with pytest.raises(StaticV2RequestError) as caught:
        render_static_v2_openqasm(data.replace(b'"steps":1', b'"steps":2', 1))
    assert caught.value.reason == "subject-digest"
    with pytest.raises(StaticV2RequestError) as not_bytes:
        render_static_v2_openqasm(receive_static_v2_request(data))
    assert not_bytes.value.reason == "canonical-request-bytes"


@pytest.mark.parametrize(
    "data", [b"[" * 16000, b'{"a":' * 3000], ids=["deep-array", "deep-object"]
)
def test_nesting_beyond_the_parser_depth_is_a_typed_refusal(data: bytes) -> None:
    with pytest.raises(StaticV2RequestError) as caught:
        receive_static_v2_request(data)
    assert caught.value.reason == "canonical-request-bytes"


def test_an_oversized_bytearray_is_refused_before_it_is_copied() -> None:
    with pytest.raises(StaticV2RequestError) as caught:
        receive_static_v2_request(bytearray(16385))
    assert caught.value.reason == "request-byte-budget"
    with pytest.raises(StaticV2RequestError) as inside:
        receive_static_v2_request(bytearray(b" " * 16384))
    assert inside.value.reason == "canonical-request-bytes"
