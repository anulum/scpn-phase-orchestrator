# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — receiver of a concrete Target compilation receipt

"""Receive a concrete Target compilation receipt beside its static program receipt.

The quantum hardware abstraction layer compiles the OpenQASM 3 program of an
SPO static program receipt for one concrete Target and issues a
``scpn.quantum.target-compilation-receipt.v1`` receipt. SPO does not compile
for Targets; this module only reads such a receipt, as exact bytes, against the
static program receipt it accompanies and the artifacts it references.

The receipt is a restricted RFC 8785 JSON object: ASCII names and strings,
exact integers in the I-JSON range, binary64 values as 16 lowercase
hexadecimal digits, no insignificant whitespace. Its ``receipt_sha256`` is the
SHA-256 of the canonical object ``{"domain": <schema>, "receipt": <receipt
without receipt_sha256>}``. The raw length and SHA-256 of the received bytes are
reported separately, for custody.

The receiver checks, in this order, and refuses with a typed reason:

1. the bytes: ``receipt_budget_exceeded`` (over 16 KiB or not bytes),
   ``malformed_receipt`` (not ASCII, not JSON or nested too deeply),
   ``duplicate_key``, ``invalid_numeric_token`` (a fraction, an exponent or a
   non-finite literal), ``schema_violation`` (the frozen closed schema shipped
   with this package), ``noncanonical_receipt`` and
   ``receipt_digest_mismatch``;
2. the static program receipt, re-read with
   :func:`~scpn_phase_orchestrator.adapters.quantum_program_receipt.receive_static_program_receipt`
   and its program replay: ``static_receipt_refused`` unless the replay
   confirms the stored verdict, then ``static_subject_mismatch`` unless
   ``source_static_receipt_raw_sha256`` is the SHA-256 of the exact static
   receipt bytes, ``input_program_sha256`` is the static receipt's
   ``program.sha256`` and ``workload_width`` is its width;
3. the outcome and the artifacts it references: ``outcome_reason_mismatch``
   when a reason contradicts the widths or the absence of a Target,
   ``target_snapshot_mismatch`` and ``target_snapshot_unsupported`` for the
   Target snapshot, ``compiler_environment_mismatch`` and
   ``compile_policy_mismatch`` for the compiler references, and for
   ``compiled_qualified`` also ``embedding_unqualified`` (a wider Target),
   ``layout_mismatch``, ``lowered_artifact_mismatch``,
   ``lowered_artifact_unsupported``, ``target_capability_mismatch``,
   ``comparison_subject_mismatch``, ``operator_scope_mismatch`` and
   ``operator_replay_mismatch``. ``artifact_budget_exceeded`` refuses an
   artifact over its size limit.

Only then does the reading report the issuer's status: ``compiled_qualified``,
``target_incompatible`` or ``unavailable``. For ``compiled_qualified`` the
receiver replays the operator comparison itself. It builds the unitary of the
lowered program, maps every physical qubit back to its logical qubit through
``logical_to_physical``, and computes the phase-aligned spectral norm
``‖U_lowered − e^{iφ} U_program‖₂``, where ``e^{iφ}`` is the phase of
``⟨U_program, U_lowered⟩``. The receipt's error and tolerance must satisfy
``0 <= error <= tolerance <= 1e-12`` with ``tolerance > 0``, and the replayed
error must not exceed the tolerance. The replay assumes that the lowering keeps
every logical qubit on one physical qubit throughout, which holds for the
same-width lowerings of this version; a wider Target is refused, not embedded.
A replay over the evaluation budget is a reading state, not a refusal.

Only the fixture Target snapshot schema
``scpn.quantum.target-snapshot.fixture.v1`` is understood: its identity, width
and instruction sites are checked against the receipt, and every gate of a
lowered program must be one of its instructions on the same physical sites.
That schema carries no epoch, so the receipt's epoch is reported as declared.

No reading grants issuer authority, current use, QPU execution or actuation:
the issuer role is descriptive, and authority comes only from a separately
verified publication seal and trust registry.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from importlib import resources
from typing import cast

import numpy as np
from jsonschema import Draft202012Validator
from numpy.typing import NDArray

from .quantum_import_receipt import _too_deep
from .quantum_program_receipt import (
    _ONE_QUBIT,
    EvaluationBudget,
    ProgramReceiptError,
    StaticProgramReceiptReading,
    _apply_cx,
    _apply_one,
    _gate_lines,
    _program_unitary,
    _valid_value_bits,
    receive_static_program_receipt,
)

__all__ = [
    "MAX_OPERATOR_TOLERANCE_BITS",
    "TARGET_RECEIPT_SCHEMA",
    "TARGET_RECEIPT_SCHEMA_SHA256",
    "TARGET_SNAPSHOT_FIXTURE_SCHEMA",
    "TargetCompilationArtifacts",
    "TargetCompilationReading",
    "TargetReceiptError",
    "receive_target_compilation_receipt",
]

TARGET_RECEIPT_SCHEMA = "scpn.quantum.target-compilation-receipt.v1"
TARGET_RECEIPT_SCHEMA_SHA256 = (
    "bfa4a259f412bc7221d74c2730720ca4f45240eb8f901755ce23caaf0f42b7a6"
)
TARGET_SNAPSHOT_FIXTURE_SCHEMA = "scpn.quantum.target-snapshot.fixture.v1"
MAX_OPERATOR_TOLERANCE_BITS = "3d719799812dea11"

_SCHEMA_FILE = TARGET_RECEIPT_SCHEMA + ".schema.json"
_RECEIPT_MAX_BYTES = 16384
_RECEIPT_MAX_DEPTH = 4
_REFERENCE_MAX_BYTES = 16384
_SNAPSHOT_MAX_BYTES = 65536
_SNAPSHOT_MAX_DEPTH = 4
_LOWERED_MAX_BYTES = 1048576
_SNAPSHOT_KEYS = frozenset({"instructions", "schema", "target_id", "width"})
_INSTRUCTION_KEYS = frozenset({"name", "sites"})
_TOKEN = re.compile(r"[A-Za-z0-9_.:/+-]{1,128}")
_LOWERED_HEADER = ["OPENQASM 3.0;", 'include "stdgates.inc";']
_LOWERED_LINE = re.compile(
    r"(?P<gate>[a-z]+)(?:\((?P<angle>-?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)\))?"
    r" \$(?P<a>[0-9]+)(?:, \$(?P<b>[0-9]+))?;"
)
_ROTATIONS = frozenset({"rx", "ry", "rz"})
_FIXED = frozenset({*_ONE_QUBIT, "x"})
_PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)


class TargetReceiptError(ValueError):
    """A Target compilation receipt or a referenced artifact refused, by ``reason``."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class TargetCompilationArtifacts:
    """The original bytes of the artifacts a Target receipt references.

    Each is compared with its digest in the receipt; none is decoded beyond what
    the module's checks need. Each may be given as ``bytes`` or ``bytearray``.

    Attributes
    ----------
    target_snapshot
        The Target snapshot, required whenever the receipt names a Target.
    compiler_environment
        The compiler environment, required unless the status is
        ``unavailable``.
    compile_policy
        The compile policy, required unless the status is ``unavailable``.
    lowered_artifact
        The lowered program, required for ``compiled_qualified``.
    comparison_evidence
        The issuer's operator comparison evidence, required for
        ``compiled_qualified``.
    """

    target_snapshot: bytes | bytearray | None = None
    compiler_environment: bytes | bytearray | None = None
    compile_policy: bytes | bytearray | None = None
    lowered_artifact: bytes | bytearray | None = None
    comparison_evidence: bytes | bytearray | None = None


@dataclass(frozen=True)
class TargetCompilationReading:
    """What an admitted Target receipt establishes, immutable throughout.

    Attributes
    ----------
    raw_sha256, raw_length
        The custody identity of the exact received bytes.
    receipt_sha256
        The receipt's domain-separated internal digest.
    status, reason
        The issuer's outcome, exposed only after every check passed.
    issuer_role
        The receipt's issuer role, descriptive only.
    input_program_sha256, source_static_receipt_raw_sha256, workload_width
        The verified static subject.
    target_snapshot_sha256, target_epoch_id, target_width
        The verified Target, or ``None`` when the receipt names none.
    lowered_artifact_sha256, logical_to_physical
        The verified lowering of a ``compiled_qualified`` receipt, else ``None``.
    error_bits, tolerance_bits
        The issuer's operator error and tolerance as binary64 bits, else ``None``.
    operator_replay
        ``confirmed`` (this host's replay lies within the tolerance),
        ``evaluation-exhausted`` (the budget stopped the replay before any
        matrix work) or ``not-applicable`` (no lowering to compare).
    replay_error_bits
        This host's replayed error as binary64 bits, else ``None``.
    static_reading
        The reading of the accompanying static program receipt.
    issuer_authority, current_use
        ``not-established`` and ``not-granted``: a reading grants neither.
    """

    raw_sha256: str
    raw_length: int
    receipt_sha256: str
    status: str
    reason: str | None
    issuer_role: str
    input_program_sha256: str
    source_static_receipt_raw_sha256: str
    workload_width: int
    target_snapshot_sha256: str | None
    target_epoch_id: str | None
    target_width: int | None
    lowered_artifact_sha256: str | None
    logical_to_physical: tuple[int, ...] | None
    error_bits: str | None
    tolerance_bits: str | None
    operator_replay: str
    replay_error_bits: str | None
    static_reading: StaticProgramReceiptReading
    issuer_authority: str = "not-established"
    current_use: str = "not-granted"
    qpu_execution_permitted: bool = False
    actuation_permitted: bool = False


def _canonical(data: object) -> bytes:
    """Return the canonical bytes: sorted keys, ASCII, no insignificant whitespace."""
    return json.dumps(
        data, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def _sha256(data: bytes) -> str:
    """Return the SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _schema_validator(data: bytes) -> Draft202012Validator:
    """Return the validator of the frozen receipt schema ``data``.

    Raises
    ------
    RuntimeError
        If the SHA-256 of ``data`` is not the frozen schema's.
    """
    if _sha256(data) != TARGET_RECEIPT_SCHEMA_SHA256:
        raise RuntimeError("the shipped Target receipt schema is not the frozen one")
    return Draft202012Validator(json.loads(data))


_VALIDATOR = _schema_validator(
    resources.files("scpn_phase_orchestrator.adapters")
    .joinpath("data", _SCHEMA_FILE)
    .read_bytes()
)


class _TokenError(ValueError):
    """A JSON lexical refusal carrying the typed reason it maps to."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _refuse_number(token: str) -> object:
    """Refuse a fraction, exponent or non-finite token while parsing."""
    raise _TokenError("invalid_numeric_token")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build an object from its members, refusing a repeated name."""
    mapped: dict[str, object] = {}
    for key, value in pairs:
        if key in mapped:
            raise _TokenError("duplicate_key")
        mapped[key] = value
    return mapped


def _parse(data: bytes, depth: int) -> object:
    """Parse restricted JSON bytes, else raise :class:`_TokenError` with a reason.

    ``malformed`` covers bytes that are not ASCII, not JSON or nested deeper
    than ``depth``; duplicate names and non-integer numbers have their own
    reasons.
    """
    if _too_deep(data, depth):
        raise _TokenError("malformed")
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise _TokenError("malformed") from exc
    try:
        return cast(
            object,
            json.loads(
                text,
                object_pairs_hook=_unique_pairs,
                parse_float=_refuse_number,
                parse_constant=_refuse_number,
            ),
        )
    except _TokenError:
        raise
    except (ValueError, RecursionError) as exc:
        raise _TokenError("malformed") from exc


def _admit_receipt(receipt: object) -> tuple[bytes, dict[str, object]]:
    """Return the receipt bytes and record after the byte, shape and digest checks."""
    if not isinstance(receipt, (bytes, bytearray)) or len(receipt) > _RECEIPT_MAX_BYTES:
        raise TargetReceiptError("receipt_budget_exceeded")
    data = bytes(receipt)
    try:
        record = _parse(data, _RECEIPT_MAX_DEPTH)
    except _TokenError as exc:
        reason = "malformed_receipt" if exc.reason == "malformed" else exc.reason
        raise TargetReceiptError(reason) from exc
    if not _VALIDATOR.is_valid(record):
        raise TargetReceiptError("schema_violation")
    if _canonical(record) != data:
        raise TargetReceiptError("noncanonical_receipt")
    fields = cast(dict[str, object], record)
    body = {key: value for key, value in fields.items() if key != "receipt_sha256"}
    digest = _sha256(_canonical({"domain": TARGET_RECEIPT_SCHEMA, "receipt": body}))
    if digest != fields["receipt_sha256"]:
        raise TargetReceiptError("receipt_digest_mismatch")
    return data, fields


def _read_static(
    static_receipt: object,
    program: object,
    source: object,
    measurement: object,
    budget: EvaluationBudget,
) -> tuple[bytes, StaticProgramReceiptReading]:
    """Re-read the static program receipt, requiring a confirmed program replay."""
    try:
        reading = receive_static_program_receipt(
            static_receipt, program, source, measurement, budget=budget
        )
    except ProgramReceiptError as exc:
        raise TargetReceiptError("static_receipt_refused") from exc
    if reading.replay_status != "verdict-confirmed":
        raise TargetReceiptError("static_receipt_refused")
    return bytes(cast(bytes, static_receipt)), reading


def _check_subject(
    fields: dict[str, object], static_bytes: bytes, reading: StaticProgramReceiptReading
) -> None:
    """Bind the receipt to the exact static receipt bytes, program and width."""
    if (
        fields["source_static_receipt_raw_sha256"] != _sha256(static_bytes)
        or fields["input_program_sha256"] != reading.program_sha256
        or fields["workload_width"] != reading.width
    ):
        raise TargetReceiptError("static_subject_mismatch")


def _check_reason(fields: dict[str, object]) -> None:
    """Refuse a reason that contradicts the widths or the absence of a Target."""
    status, reason = fields["status"], fields["reason"]
    target = cast(dict[str, object] | None, fields["target"])
    width = cast(int, fields["workload_width"])
    if status == "target_incompatible":
        narrower = cast(int, cast(dict[str, object], target)["target_width"]) < width
        if (reason == "target_width") != narrower:
            raise TargetReceiptError("outcome_reason_mismatch")
    elif status == "unavailable":
        absent = reason == "target_snapshot_unavailable"
        if target is None and reason not in (
            "target_snapshot_unavailable",
            "compilation_not_observed",
        ):
            raise TargetReceiptError("outcome_reason_mismatch")
        if absent and target is not None:
            raise TargetReceiptError("outcome_reason_mismatch")


def _bounded(data: object, limit: int) -> bytes | None:
    """Return artifact bytes within ``limit``, ``None`` if absent, else refuse."""
    if data is None:
        return None
    if not isinstance(data, (bytes, bytearray)) or len(data) > limit:
        raise TargetReceiptError("artifact_budget_exceeded")
    return bytes(data)


def _snapshot_sites(
    snapshot: object, target: dict[str, object]
) -> set[tuple[object, ...]]:
    """Return the snapshot's instruction sites after its identity and shape checks."""
    if not isinstance(snapshot, dict) or set(snapshot) != _SNAPSHOT_KEYS:
        raise TargetReceiptError("target_snapshot_mismatch")
    width = snapshot["width"]
    instructions = snapshot["instructions"]
    if (
        snapshot["schema"] != target["snapshot_schema"]
        or snapshot["target_id"] != target["target_id"]
        or type(width) is not int
        or width != target["target_width"]
        or not isinstance(instructions, list)
    ):
        raise TargetReceiptError("target_snapshot_mismatch")
    sites: set[tuple[object, ...]] = set()
    for entry in instructions:
        if not isinstance(entry, dict) or set(entry) != _INSTRUCTION_KEYS:
            raise TargetReceiptError("target_snapshot_mismatch")
        name, qubits = entry["name"], entry["sites"]
        if (
            not isinstance(name, str)
            or _TOKEN.fullmatch(name) is None
            or not isinstance(qubits, list)
            or not 1 <= len(qubits) <= 2
            or len(set(qubits)) != len(qubits)
            or any(type(q) is not int or not 0 <= q < width for q in qubits)
        ):
            raise TargetReceiptError("target_snapshot_mismatch")
        sites.add((name, *qubits))
    return sites


def _check_snapshot(
    target: dict[str, object], data: bytes | None
) -> set[tuple[object, ...]]:
    """Verify the Target snapshot bytes and return its instruction sites."""
    if data is None or _sha256(data) != target["snapshot_sha256"]:
        raise TargetReceiptError("target_snapshot_mismatch")
    if target["snapshot_schema"] != TARGET_SNAPSHOT_FIXTURE_SCHEMA:
        raise TargetReceiptError("target_snapshot_unsupported")
    if target["observation_kind"] != "synthetic_target":
        raise TargetReceiptError("target_snapshot_mismatch")
    try:
        snapshot = _parse(data, _SNAPSHOT_MAX_DEPTH)
    except _TokenError as exc:
        raise TargetReceiptError("target_snapshot_mismatch") from exc
    if _canonical(snapshot) != data:
        raise TargetReceiptError("target_snapshot_mismatch")
    return _snapshot_sites(snapshot, target)


def _check_reference(data: bytes | None, digest: object, reason: str) -> None:
    """Require the referenced bytes and their digest, else refuse with ``reason``."""
    if data is None or _sha256(data) != digest:
        raise TargetReceiptError(reason)


def _layout(fields: dict[str, object], target: dict[str, object]) -> list[int]:
    """Return the verified same-width ``logical_to_physical`` layout."""
    width = cast(int, fields["workload_width"])
    target_width = cast(int, target["target_width"])
    if target_width > width:
        raise TargetReceiptError("embedding_unqualified")
    layout = cast(
        list[int], cast(dict[str, object], fields["lowered"])["logical_to_physical"]
    )
    if target_width < width or len(layout) != width or max(layout) >= target_width:
        raise TargetReceiptError("layout_mismatch")
    return layout


def _lowered_gates(
    data: bytes, width: int, sites: set[tuple[object, ...]]
) -> list[tuple[str, float | None, tuple[int, ...]]]:
    """Return the lowered program's gates on physical qubits, each a Target site.

    The program must be the two-line OpenQASM 3 header followed only by calls of
    ``rz``, ``rx`` and ``ry`` with one finite angle, ``h``, ``s``, ``sdg`` and
    ``x`` without one, and ``cx`` on two distinct qubits, each on physical
    qubits (``$n``); anything else is ``lowered_artifact_unsupported``. A call on
    a site the snapshot does not list is ``target_capability_mismatch``.
    """
    try:
        lines = data.decode("ascii").splitlines()
    except UnicodeDecodeError as exc:
        raise TargetReceiptError("lowered_artifact_unsupported") from exc
    if lines[:2] != _LOWERED_HEADER:
        raise TargetReceiptError("lowered_artifact_unsupported")
    gates: list[tuple[str, float | None, tuple[int, ...]]] = []
    for line in lines[2:]:
        match = _LOWERED_LINE.fullmatch(line)
        if match is None:
            raise TargetReceiptError("lowered_artifact_unsupported")
        gate, angle = match["gate"], match["angle"]
        texts = [match[k] for k in ("a", "b") if match[k] is not None]
        qubits = tuple(int(text) for text in texts)
        canonical = all(str(int(text)) == text for text in texts)
        two = gate == "cx" and angle is None and len(qubits) == 2
        rotation = gate in _ROTATIONS and angle is not None and len(qubits) == 1
        fixed = gate in _FIXED and angle is None and len(qubits) == 1
        theta = float(angle) if angle is not None else None
        if (
            not (two or rotation or fixed)
            or not canonical
            or len(set(qubits)) != len(qubits)
            or any(q >= width for q in qubits)
            or (theta is not None and not np.isfinite(theta))
        ):
            raise TargetReceiptError("lowered_artifact_unsupported")
        if (gate, *qubits) not in sites:
            raise TargetReceiptError("target_capability_mismatch")
        gates.append((gate, theta, qubits))
    return gates


def _rotation(gate: str, theta: float) -> NDArray[np.complex128]:
    """Return the matrix of ``rx``, ``ry`` or ``rz`` at angle ``theta``."""
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    if gate == "rx":
        return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)
    if gate == "ry":
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    return np.diag(np.array([np.exp(-0.5j * theta), np.exp(0.5j * theta)]))


def _lowered_unitary(
    gates: list[tuple[str, float | None, tuple[int, ...]]], logical: list[int], n: int
) -> NDArray[np.complex128]:
    """Return the lowered unitary on logical qubits: ``logical[p]`` is ``p``'s."""
    dim = 2**n
    tensor = np.eye(dim, dtype=np.complex128).reshape((2,) * n + (dim,))
    for gate, theta, qubits in gates:
        mapped = [logical[q] for q in qubits]
        if gate == "cx":
            tensor = _apply_cx(tensor, n, mapped[0], mapped[1])
        elif theta is not None:
            tensor = _apply_one(tensor, n, mapped[0], _rotation(gate, theta))
        else:
            matrix = _PAULI_X if gate == "x" else _ONE_QUBIT[gate]
            tensor = _apply_one(tensor, n, mapped[0], matrix)
    return tensor.reshape(dim, dim)


def _phase_aligned_error(
    lowered: NDArray[np.complex128], program: NDArray[np.complex128]
) -> float:
    """Return ``‖lowered − e^{iφ} program‖₂`` with ``φ`` the phase of their overlap."""
    overlap = complex(np.vdot(program, lowered))
    if overlap == 0:
        return float(np.linalg.norm(lowered, 2) + np.linalg.norm(program, 2))
    aligned = (overlap / abs(overlap)) * program
    return float(np.linalg.norm(lowered - aligned, 2))


def _bits(value: float) -> str:
    """Return a non-negative binary64 as 16 lowercase hexadecimal digits."""
    return np.array([value + 0.0], dtype=">f8").tobytes().hex()


def _check_comparison(
    fields: dict[str, object],
    reading: StaticProgramReceiptReading,
    evidence: bytes | None,
) -> tuple[str, str]:
    """Bind the comparison to the program and lowering, then bound its numbers."""
    lowered = cast(dict[str, object], fields["lowered"])
    comparison = cast(dict[str, object], fields["comparison"])
    if (
        comparison["input_program_sha256"] != reading.program_sha256
        or comparison["lowered_artifact_sha256"] != lowered["artifact_sha256"]
        or evidence is None
        or _sha256(evidence) != comparison["evidence_sha256"]
    ):
        raise TargetReceiptError("comparison_subject_mismatch")
    error, tolerance = comparison["error_bits"], comparison["tolerance_bits"]
    if (
        not _valid_value_bits(error)
        or not _valid_value_bits(tolerance)
        or int(cast(str, tolerance), 16) == 0
        or int(cast(str, tolerance), 16) > int(MAX_OPERATOR_TOLERANCE_BITS, 16)
        or int(cast(str, error), 16) > int(cast(str, tolerance), 16)
    ):
        raise TargetReceiptError("operator_scope_mismatch")
    return cast(str, error), cast(str, tolerance)


def _replay(
    gates: list[tuple[str, float | None, tuple[int, ...]]],
    layout: list[int],
    program: bytes,
    width: int,
    tolerance: str,
    budget: EvaluationBudget,
) -> tuple[str, str | None]:
    """Replay the operator comparison, or report the budget exhausted."""
    if len(gates) > budget.max_gate_applications or 2**width > budget.max_dimension:
        return "evaluation-exhausted", None
    logical = [0] * width
    for index, physical in enumerate(layout):
        logical[physical] = index
    lowered = _lowered_unitary(gates, logical, width)
    emitted = _program_unitary(_gate_lines(program, width), width)
    error = _phase_aligned_error(lowered, emitted)
    bits = _bits(error)
    if not _valid_value_bits(bits) or int(bits, 16) > int(tolerance, 16):
        raise TargetReceiptError("operator_replay_mismatch")
    return "confirmed", bits


def receive_target_compilation_receipt(
    receipt: object,
    static_receipt: object,
    program: object,
    source: object,
    measurement: object = None,
    *,
    artifacts: TargetCompilationArtifacts | None = None,
    budget: EvaluationBudget | None = None,
) -> TargetCompilationReading:
    """Read a Target compilation receipt against its static program receipt.

    Parameters
    ----------
    receipt : object
        The exact Target compilation receipt bytes.
    static_receipt : object
        The exact bytes of the accompanying static program receipt.
    program : object
        The OpenQASM 3 program bytes the static receipt binds.
    source : object
        The ``knm.scpn-upde.v2`` request bytes the static receipt binds.
    measurement : object
        The static receipt's detached measurement bytes, or ``None``.
    artifacts : TargetCompilationArtifacts or None
        The referenced artifacts; ``None`` means none was supplied.
    budget : EvaluationBudget or None
        Caps on both replays, checked before any matrix work; ``None`` means the
        static limits.

    Returns
    -------
    TargetCompilationReading
        The reading, with the issuer's status and no authority, use, QPU
        execution or actuation granted.

    Raises
    ------
    TargetReceiptError
        With the typed ``reason`` of the first failed check (see the module).
    """
    budget = budget or EvaluationBudget()
    supplied = artifacts or TargetCompilationArtifacts()
    data, fields = _admit_receipt(receipt)
    static_bytes, reading = _read_static(
        static_receipt, program, source, measurement, budget
    )
    _check_subject(fields, static_bytes, reading)
    _check_reason(fields)
    snapshot = _bounded(supplied.target_snapshot, _SNAPSHOT_MAX_BYTES)
    environment = _bounded(supplied.compiler_environment, _REFERENCE_MAX_BYTES)
    policy = _bounded(supplied.compile_policy, _REFERENCE_MAX_BYTES)
    lowered_bytes = _bounded(supplied.lowered_artifact, _LOWERED_MAX_BYTES)
    evidence = _bounded(supplied.comparison_evidence, _REFERENCE_MAX_BYTES)
    status = cast(str, fields["status"])
    target = cast(dict[str, object] | None, fields["target"])
    compiler = cast(dict[str, object], fields["compiler"])
    sites = _check_snapshot(target, snapshot) if target is not None else set()
    if status != "unavailable" or environment is not None:
        _check_reference(
            environment,
            compiler["compiler_environment_sha256"],
            "compiler_environment_mismatch",
        )
    if status != "unavailable" or policy is not None:
        _check_reference(
            policy, compiler["compile_policy_sha256"], "compile_policy_mismatch"
        )
    layout: list[int] | None = None
    error_bits = tolerance_bits = replay_bits = None
    replay = "not-applicable"
    lowered = cast(dict[str, object] | None, fields["lowered"])
    if status == "compiled_qualified":
        layout = _layout(fields, cast(dict[str, object], target))
        lowered_record = cast(dict[str, object], lowered)
        if (
            lowered_bytes is None
            or len(lowered_bytes) != lowered_record["artifact_length"]
            or _sha256(lowered_bytes) != lowered_record["artifact_sha256"]
        ):
            raise TargetReceiptError("lowered_artifact_mismatch")
        if lowered_record["format"] != "openqasm3":
            raise TargetReceiptError("lowered_artifact_unsupported")
        gates = _lowered_gates(lowered_bytes, reading.width, sites)
        error_bits, tolerance_bits = _check_comparison(fields, reading, evidence)
        replay, replay_bits = _replay(
            gates,
            layout,
            bytes(cast(bytes, program)),
            reading.width,
            tolerance_bits,
            budget,
        )
    return TargetCompilationReading(
        raw_sha256=_sha256(data),
        raw_length=len(data),
        receipt_sha256=cast(str, fields["receipt_sha256"]),
        status=status,
        reason=cast(str | None, fields["reason"]),
        issuer_role=cast(str, compiler["issuer_role"]),
        input_program_sha256=cast(str, fields["input_program_sha256"]),
        source_static_receipt_raw_sha256=cast(
            str, fields["source_static_receipt_raw_sha256"]
        ),
        workload_width=reading.width,
        target_snapshot_sha256=None
        if target is None
        else cast(str, target["snapshot_sha256"]),
        target_epoch_id=None if target is None else cast(str, target["epoch_id"]),
        target_width=None if target is None else cast(int, target["target_width"]),
        lowered_artifact_sha256=(
            None
            if layout is None
            else cast(str, cast(dict[str, object], lowered)["artifact_sha256"])
        ),
        logical_to_physical=None if layout is None else tuple(layout),
        error_bits=error_bits,
        tolerance_bits=tolerance_bits,
        operator_replay=replay,
        replay_error_bits=replay_bits,
        static_reading=reading,
    )
