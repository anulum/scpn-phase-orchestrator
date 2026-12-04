# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — static program receipt of a verified static v2 request

"""Issue and receive the static program receipt of a ``knm.scpn-upde.v2`` request.

A receipt (``spo.quantum-control.static-program-receipt.v1``, profile
``static-v2-phase-sensitive-v1``) binds the verified request, its schedule, the
exact OpenQASM 3 bytes :func:`render_static_v2_openqasm` emits, the renderer
that emitted them, a phase-sensitive operator comparison and four fixed
authority constants. It is canonical JSON with no floats: every binary64 is 16
lowercase hexadecimal characters.

Identities (each SHA-256 of canonical bytes with a ``domain`` member, the digest
itself left out):

- ``comparison_sha256``: every comparison field, the verdict included;
- ``semantic_sha256``: the profile, the source's semantic identity, schedule,
  program, renderer pin, ``comparison_sha256`` and authority; equal on every
  host;
- ``receipt_sha256``: the complete receipt, raw source custody included;
- ``measurement_sha256``: the detached measurement, which names the receipt's
  ``semantic_sha256`` and ``comparison_sha256``, carries the issuer's
  host-measured error and is never part of the receipt's identities.

The comparison is ``‖U_program − U_target‖₂`` with no phase alignment, where
``U_target`` is the declared unmerged chronological product of
``exp(-i θ P / 2)`` over every step. Values are compared as the unsigned
integers of their binary64 bits (the numeric order for finite non-negative
values) against exact constants: within the threshold if at most ``1e-10``, in
the experimental band if between ``9e-11`` and ``1.1e-10``. The issuer refuses
to issue in band; the receiver decides from its own replay.

The receiver refuses with a typed reason, in this order: ``receipt-bytes``,
``shape``, ``authority-invalid``, ``receipt-digest``, ``profile-unexposed``,
``missing-custody``, ``source-mismatch`` (source kind), ``source-refused``,
``source-mismatch`` (verified identity), ``renderer-withdrawn``,
``renderer-unsupported``, ``program-mismatch``, ``policy-mismatch``,
``measurement-invalid`` and ``comparison-mismatch``. In-band and over-budget
replays are reading states, not refusals. No reading grants issuer authority,
current use, QPU execution or actuation.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .. import __version__
from . import quantum_static_v2 as _static
from .quantum_control_bridge import _GATE_LINE
from .quantum_import_receipt import _numpy_blas, _too_deep

__all__ = [
    "BRIDGE_PROGRAM_PROFILE",
    "PROGRAM_MEASUREMENT_SCHEMA",
    "PROGRAM_RECEIPT_SCHEMA",
    "QUALIFIED_RENDERER_SOURCES",
    "STATIC_BAND_BITS",
    "STATIC_PROGRAM_PROFILE",
    "STATIC_THRESHOLD_BITS",
    "WITHDRAWN_RENDERER_SOURCES",
    "EvaluationBudget",
    "IssuedStaticProgramReceipt",
    "ProgramReceiptError",
    "StaticProgramReceiptReading",
    "classify_static_comparison",
    "issue_static_program_receipt",
    "receive_static_program_receipt",
    "static_program_error_bits",
]

PROGRAM_RECEIPT_SCHEMA = "spo.quantum-control.static-program-receipt.v1"
PROGRAM_MEASUREMENT_SCHEMA = "spo.quantum-control.program-comparison-measurement.v1"
STATIC_PROGRAM_PROFILE = "static-v2-phase-sensitive-v1"
BRIDGE_PROGRAM_PROFILE = "bridge-phase-aligned-v1"
STATIC_THRESHOLD_BITS = "3ddb7cdfd9d7bdbb"
STATIC_BAND_BITS = ("3dd8bd2fdda89128", "3dde3c8fd606ea4d")
QUALIFIED_RENDERER_SOURCES = frozenset(
    {"be5489cd9ab0488143196e52497acbbbe36ef7e336cd4c0e9298265fe3f87024"}
)
WITHDRAWN_RENDERER_SOURCES: frozenset[str] = frozenset()

_DOMAIN = PROGRAM_RECEIPT_SCHEMA + "/"
_PACKAGE = "scpn-phase-orchestrator"
_STATIC_KIND = "static-v2-request"
_BRIDGE_KIND = "bridge-compiler-manifest"
_VERIFIER_PROFILE = "xg21-static-cpu-witness-v1"
_RENDERER_ENTRY = (
    "scpn_phase_orchestrator.adapters.quantum_static_v2:render_static_v2_openqasm"
)
_RECEIPT_MAX_BYTES = 8192
_RECEIPT_MAX_DEPTH = 8
_MEASUREMENT_MAX_BYTES = 2048
_MEASUREMENT_MAX_DEPTH = 6
_SOURCE_MAX_BYTES = 16384
_PROGRAM_MAX_BYTES = 524288
_IJSON_MAX = 2**53 - 1
_FINITE_LIMIT = 0x7FF0000000000000
_AUTHORITY: dict[str, object] = {
    "issuer_authority": "not-established",
    "current_use": "not-granted",
    "qpu_execution_permitted": False,
    "actuation_permitted": False,
}
_PROGRAM_POLICY: dict[str, object] = {
    "wire_order": "q[i]-is-site-i-q0-least-significant",
    "qasm_version": "3.0",
    "gate_library": "stdgates.inc",
    "angle_encoding": "binary64-shortest-round-trip-decimal",
    "signed_zero_policy": "zero-angles-refused",
    "free_parameters": 0,
}
_COMPARISON_POLICY: dict[str, object] = {
    "profile": STATIC_PROGRAM_PROFILE,
    "availability": "evaluable",
    "operator_target": "declared-unmerged-chronological-product",
    "phase_mode": "phase-sensitive",
    "norm": "spectral",
    "threshold_bits": STATIC_THRESHOLD_BITS,
    "band_bits": list(STATIC_BAND_BITS),
    "rule": "inclusive-unsigned-bit-order",
    "guard_status": "experimental",
}
_SOURCE_KEYS = frozenset(
    {"kind", "semantic_sha256", "verifier_profile", "raw_sha256", "raw_length"}
)
_SCHEDULE_KEYS = frozenset(
    {
        "schedule_sha256",
        "steps",
        "order",
        "logical_rotations",
        "dt_bits",
        "rational_drift",
    }
)
_PROGRAM_KEYS = frozenset({"sha256", "length", "width", *_PROGRAM_POLICY})
_RENDERER_KEYS = frozenset({"package", "version", "module_sha256", "entry_point"})
_COMPARISON_KEYS = frozenset({*_COMPARISON_POLICY, "verdict", "comparison_sha256"})
_RECEIPT_KEYS = frozenset(
    {
        "schema",
        "profile",
        "source",
        "schedule",
        "program",
        "renderer",
        "comparison",
        "authority",
        "semantic_sha256",
        "receipt_sha256",
    }
)
_MEASUREMENT_KEYS = frozenset(
    {
        "schema",
        "semantic_sha256",
        "comparison_sha256",
        "value_bits",
        "precision",
        "evaluator",
        "measurement_sha256",
    }
)
_EVALUATOR_KEYS = frozenset(
    {"package", "version", "module_sha256", "numpy", "blas", "machine"}
)
_VERDICTS = frozenset({"within-threshold", "exceeds-threshold", "not-evaluated"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_BITS = re.compile(r"[0-9a-f]{16}")
_DECIMAL = re.compile(r"0|[1-9][0-9]*")
_TEXT = re.compile(r"[\x21-\x7e]{1,128}")
_LABEL = re.compile(r"[\x20-\x7e]{1,128}")
_HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
_ONE_QUBIT: dict[str, NDArray[np.complex128]] = {
    "h": _HADAMARD,
    "s": np.diag(np.array([1.0, 1.0j], dtype=np.complex128)),
    "sdg": np.diag(np.array([1.0, -1.0j], dtype=np.complex128)),
}


class ProgramReceiptError(ValueError):
    """A receipt, source, program or measurement refused, with its typed ``reason``."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class EvaluationBudget:
    """Caps on one operator evaluation, checked before any matrix work.

    Attributes
    ----------
    max_gate_applications
        The most program gate calls to apply (the static limit is 44,704).
    max_target_rotations
        The most target rotations to apply (the static limit is 4,064).
    max_dimension
        The largest Hilbert-space dimension, ``2 ** width`` (256 at width 8).

    Raises
    ------
    ValueError
        If a cap is not an integer ``>= 0`` (a boolean is refused).
    """

    max_gate_applications: int = 44_704
    max_target_rotations: int = 4_064
    max_dimension: int = 256

    def __post_init__(self) -> None:
        """Refuse a cap that is not a non-negative integer (booleans included)."""
        for value in (
            self.max_gate_applications,
            self.max_target_rotations,
            self.max_dimension,
        ):
            if not _is_count(value):
                raise ValueError("an evaluation budget cap must be an integer >= 0")


@dataclass(frozen=True)
class IssuedStaticProgramReceipt:
    """The three artifacts the issuer emits, each as exact bytes.

    Attributes
    ----------
    receipt
        The canonical receipt.
    program
        The OpenQASM 3 program the receipt binds.
    measurement
        The detached measurement of the issuer's own evaluation.
    """

    receipt: bytes
    program: bytes
    measurement: bytes


@dataclass(frozen=True)
class StaticProgramReceiptReading:
    """What an admitted receipt establishes, immutable throughout.

    Attributes
    ----------
    receipt_sha256, semantic_sha256, comparison_sha256
        The receipt's identities.
    profile, source_kind, request_sha256
        The comparison profile and the verified source.
    program_sha256, width
        The verified program and its register size.
    verdict
        The stored verdict.
    replay_status
        ``verdict-confirmed``, ``boundary-unsettled`` (this host's replay lies
        in the experimental band, so no verdict is asserted) or
        ``evaluation-exhausted`` (the budget stopped the replay before any
        matrix work, so no verdict is asserted).
    replay_value_bits
        This host's measured error as binary64 bits, or ``None`` if exhausted.
    issuer_measurement
        ``absent`` or ``validated``; it never decides the verdict.
    issuer_authority, current_use
        ``not-established`` and ``not-granted``: a reading grants neither.
    """

    receipt_sha256: str
    semantic_sha256: str
    comparison_sha256: str
    profile: str
    source_kind: str
    request_sha256: str
    program_sha256: str
    width: int
    verdict: str
    replay_status: str
    replay_value_bits: str | None
    issuer_measurement: str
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


def _projection_digest(domain: str, fields: dict[str, object]) -> str:
    """Return the SHA-256 of the canonical ``fields`` with their ``domain`` member."""
    return _sha256(_canonical({"domain": _DOMAIN + domain, **fields}))


def _comparison_digest(comparison: dict[str, object]) -> str:
    """Return ``comparison_sha256``: every comparison field but the digest itself."""
    fields = {k: v for k, v in comparison.items() if k != "comparison_sha256"}
    return _projection_digest("comparison", fields)


def _semantic_digest(receipt: dict[str, object]) -> str:
    """Return ``semantic_sha256``: the host-independent fields of a receipt."""
    source = cast(dict[str, object], receipt["source"])
    comparison = cast(dict[str, object], receipt["comparison"])
    return _projection_digest(
        "semantic",
        {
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
        },
    )


def _receipt_digest(receipt: dict[str, object]) -> str:
    """Return ``receipt_sha256``: the complete receipt but the digest itself."""
    fields = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    return _projection_digest("receipt", fields)


def _measurement_digest(measurement: dict[str, object]) -> str:
    """Return ``measurement_sha256``: the measurement but the digest itself."""
    fields = {k: v for k, v in measurement.items() if k != "measurement_sha256"}
    return _projection_digest("measurement", fields)


def _module_sha256(path: str | None) -> str:
    """Return the SHA-256 of a module's source file."""
    return _sha256(Path(cast(str, path)).read_bytes())


def _refuse_token(token: str) -> object:
    """Refuse a fraction, exponent or non-finite token while parsing.

    Receipts and measurements carry no floats, so their only JSON numbers are
    canonical decimal integers.
    """
    raise ValueError(f"non-integer number token {token!r}")


def _decode(payload: object, *, limit: int, depth: int, reason: str) -> object:
    """Return the decoded canonical JSON of bounded bytes, else refuse with ``reason``.

    The size and nesting bounds are checked on the bytes before any object is
    built; the bytes must then be their own canonical form.
    """
    if not isinstance(payload, (bytes, bytearray)) or len(payload) > limit:
        raise ProgramReceiptError(reason)
    data = bytes(payload)
    if _too_deep(data, depth):
        raise ProgramReceiptError(reason)
    try:
        decoded = json.loads(
            data.decode("ascii"),
            parse_float=_refuse_token,
            parse_constant=_refuse_token,
        )
        canonical = _canonical(decoded)
    except (UnicodeDecodeError, ValueError, TypeError, RecursionError) as exc:
        raise ProgramReceiptError(reason) from exc
    if canonical != data:
        raise ProgramReceiptError(reason)
    return cast(object, decoded)


def _is_count(value: object, *, low: int = 0, high: int = _IJSON_MAX) -> bool:
    """Return whether ``value`` is an integer (not a boolean) in ``low..high``."""
    return (
        isinstance(value, int) and not isinstance(value, bool) and low <= value <= high
    )


def _matches(pattern: re.Pattern[str], value: object) -> bool:
    """Return whether ``value`` is a string the whole of which ``pattern`` matches."""
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _section(value: object, keys: frozenset[str]) -> dict[str, object]:
    """Return a closed section with exactly ``keys``, else refuse with ``shape``."""
    if not isinstance(value, dict) or set(value) != keys:
        raise ProgramReceiptError("shape")
    return cast(dict[str, object], value)


def _receipt_shape(decoded: object) -> dict[str, object]:
    """Check the closed shape and scalar types of a receipt, else refuse ``shape``."""
    receipt = _section(decoded, _RECEIPT_KEYS)
    source = _section(receipt["source"], _SOURCE_KEYS)
    schedule = _section(receipt["schedule"], _SCHEDULE_KEYS)
    program = _section(receipt["program"], _PROGRAM_KEYS)
    renderer = _section(receipt["renderer"], _RENDERER_KEYS)
    comparison = _section(receipt["comparison"], _COMPARISON_KEYS)
    drift = schedule["rational_drift"]
    band = comparison["band_bits"]
    texts = (
        receipt["schema"],
        receipt["profile"],
        source["kind"],
        source["verifier_profile"],
        program["wire_order"],
        program["qasm_version"],
        program["gate_library"],
        program["angle_encoding"],
        program["signed_zero_policy"],
        renderer["package"],
        renderer["version"],
        renderer["entry_point"],
        comparison["profile"],
        comparison["availability"],
        comparison["operator_target"],
        comparison["phase_mode"],
        comparison["norm"],
        comparison["rule"],
        comparison["guard_status"],
        comparison["verdict"],
    )
    digests = (
        source["semantic_sha256"],
        source["raw_sha256"],
        schedule["schedule_sha256"],
        program["sha256"],
        renderer["module_sha256"],
        comparison["comparison_sha256"],
        receipt["semantic_sha256"],
        receipt["receipt_sha256"],
    )
    if not (
        all(_matches(_TEXT, text) for text in texts)
        and all(_matches(_SHA256, digest) for digest in digests)
        and receipt["schema"] == PROGRAM_RECEIPT_SCHEMA
        and comparison["verdict"] in _VERDICTS
        and _is_count(source["raw_length"])
        and _is_count(schedule["steps"])
        and _is_count(schedule["order"])
        and _is_count(schedule["logical_rotations"])
        and _matches(_BITS, schedule["dt_bits"])
        and isinstance(drift, list)
        and len(drift) == 2
        and all(_matches(_DECIMAL, part) for part in drift)
        and _is_count(program["length"])
        and _is_count(program["width"])
        and _is_count(program["free_parameters"])
        and _matches(_BITS, comparison["threshold_bits"])
        and isinstance(band, list)
        and len(band) == 2
        and all(_matches(_BITS, edge) for edge in band)
    ):
        raise ProgramReceiptError("shape")
    return receipt


def _check_authority(authority: object) -> None:
    """Require exactly the four authority constants, else ``authority-invalid``.

    A missing or extra key, another value or another type (``0`` for ``false``)
    is refused.
    """
    if not (
        isinstance(authority, dict)
        and set(authority) == set(_AUTHORITY)
        and all(
            type(authority[key]) is type(value) and authority[key] == value
            for key, value in _AUTHORITY.items()
        )
    ):
        raise ProgramReceiptError("authority-invalid")


def _check_digests(receipt: dict[str, object]) -> None:
    """Recompute the comparison, semantic and receipt digests, else refuse."""
    comparison = cast(dict[str, object], receipt["comparison"])
    if (
        comparison["comparison_sha256"] != _comparison_digest(comparison)
        or receipt["semantic_sha256"] != _semantic_digest(receipt)
        or receipt["receipt_sha256"] != _receipt_digest(receipt)
    ):
        raise ProgramReceiptError("receipt-digest")


def _unsigned(bits: str) -> int:
    """Return binary64 bits as an unsigned integer, the order of finite values >= +0."""
    return int(bits, 16)


def _valid_value_bits(bits: object) -> bool:
    """Return whether ``bits`` encode a finite binary64 with its sign bit clear."""
    return _matches(_BITS, bits) and _unsigned(cast(str, bits)) < _FINITE_LIMIT


def classify_static_comparison(value_bits: str) -> str:
    """Classify a measured error against the static profile's exact constants.

    Parameters
    ----------
    value_bits : str
        The error as 16 lowercase hex digits of a binary64.

    Returns
    -------
    str
        ``boundary-unsettled`` if ``9e-11 <= value <= 1.1e-10``, otherwise
        ``within-threshold`` if ``value <= 1e-10``, else ``exceeds-threshold``.
        The comparison is of the bits as unsigned integers; no arithmetic is
        done on the constants.

    Raises
    ------
    ProgramReceiptError
        ``measurement-invalid`` unless the bits encode a finite binary64 with
        its sign bit clear (``-0``, negatives, infinities and NaNs refused).
    """
    if not _valid_value_bits(value_bits):
        raise ProgramReceiptError("measurement-invalid")
    value = _unsigned(value_bits)
    low, high = (_unsigned(edge) for edge in STATIC_BAND_BITS)
    if low <= value <= high:
        return "boundary-unsettled"
    if value <= _unsigned(STATIC_THRESHOLD_BITS):
        return "within-threshold"
    return "exceeds-threshold"


def _apply_one(
    tensor: NDArray[np.complex128], n: int, qubit: int, gate: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """Return ``gate`` applied on the left at ``qubit`` (qubit 0 lowest)."""
    axis = n - 1 - qubit
    moved = np.tensordot(gate, tensor, axes=([1], [axis]))
    return np.asarray(np.moveaxis(moved, 0, axis), dtype=np.complex128)


def _apply_cx(
    tensor: NDArray[np.complex128], n: int, control: int, target: int
) -> NDArray[np.complex128]:
    """Return a CNOT applied on the left: the target flips where the control is 1."""
    out = tensor.copy()
    index: list[slice | int] = [slice(None)] * (n + 1)
    index[n - 1 - control] = 1
    block = out[tuple(index)]
    target_axis = n - 1 - target
    if target_axis > n - 1 - control:
        target_axis -= 1
    out[tuple(index)] = np.flip(block, axis=target_axis)
    return out


def _gate_lines(program: bytes, n: int) -> list[str]:
    """Return the gate lines after the exact three-line header, else refuse.

    The header must be ``OPENQASM 3.0;``, ``include "stdgates.inc";`` and
    ``qubit[n] q;`` for the source's width ``n``; anything else, fewer lines or
    bytes that are not ASCII, is ``program-mismatch``.
    """
    try:
        lines = program.decode("ascii").splitlines()
    except UnicodeDecodeError as exc:
        raise ProgramReceiptError("program-mismatch") from exc
    if lines[:3] != ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{n}] q;"]:
        raise ProgramReceiptError("program-mismatch")
    return lines[3:]


def _qubit(text: str, n: int) -> int:
    """Return a canonical qubit index below ``n``, else ``program-mismatch``."""
    index = int(text)
    if str(index) != text or index >= n:
        raise ProgramReceiptError("program-mismatch")
    return index


def _program_unitary(lines: list[str], n: int) -> NDArray[np.complex128]:
    """Return the unitary of the program's gate calls, applied gate by gate.

    Only the profile's calls are admitted, each with its exact arity: ``rz`` with
    one finite angle and one qubit, ``h``, ``s`` and ``sdg`` with one qubit and no
    angle, and ``cx`` with two distinct qubits and no angle, every index below
    ``n``. Anything else, ``gphase`` included, is ``program-mismatch``.
    """
    dim = 2**n
    tensor = np.eye(dim, dtype=np.complex128).reshape((2,) * n + (dim,))
    for line in lines:
        match = _GATE_LINE.match(line)
        if match is None:
            raise ProgramReceiptError("program-mismatch")
        gate, angle, second = match["gate"], match["angle"], match["b"]
        first = _qubit(match["a"], n)
        if gate == "rz" and angle is not None and second is None:
            theta = float(angle)
            if not math.isfinite(theta):
                raise ProgramReceiptError("program-mismatch")
            phases = np.array(
                [np.exp(-0.5j * theta), np.exp(0.5j * theta)], dtype=np.complex128
            )
            tensor = _apply_one(tensor, n, first, np.diag(phases))
        elif gate == "cx" and angle is None and second is not None:
            target = _qubit(second, n)
            if target == first:
                raise ProgramReceiptError("program-mismatch")
            tensor = _apply_cx(tensor, n, first, target)
        elif gate in _ONE_QUBIT and angle is None and second is None:
            tensor = _apply_one(tensor, n, first, _ONE_QUBIT[gate])
        else:
            raise ProgramReceiptError("program-mismatch")
    return tensor.reshape(dim, dim)


def _target_unitary(
    schedule: _static.StaticV2Schedule, n: int
) -> NDArray[np.complex128]:
    """Return the declared product of ``exp(-i θ P / 2)`` over every step.

    Each Pauli string acts by an index permutation and a phase per basis state,
    independently of the program's gate decomposition.
    """
    dim = 2**n
    basis = np.arange(dim)
    unitary = np.eye(dim, dtype=np.complex128)
    factors: list[tuple[float, NDArray[np.int64], NDArray[np.complex128]]] = []
    for rotation in schedule.per_step:
        (theta,) = struct.unpack(">d", bytes.fromhex(rotation.angle_bits))
        flip = 0
        phase = np.ones(dim, dtype=np.complex128)
        for qubit, letter in zip(rotation.indices, rotation.pauli, strict=True):
            bit = (basis >> qubit) & 1
            if letter == "Z":
                phase = phase * np.where(bit == 1, -1.0, 1.0)
            else:
                flip |= 1 << qubit
                if letter == "Y":
                    phase = phase * np.where(bit == 1, 1.0j, -1.0j)
        factors.append((float(theta), np.asarray(basis ^ flip), phase))
    for _ in range(schedule.steps):
        for theta, source_rows, phase in factors:
            pauli_applied = phase[:, None] * unitary[source_rows, :]
            unitary = (
                np.cos(theta / 2.0) * unitary
                - 1.0j * np.sin(theta / 2.0) * pauli_applied
            )
    return unitary


def _within_budget(
    schedule: _static.StaticV2Schedule, gate_lines: int, budget: EvaluationBudget
) -> bool:
    """Return whether an evaluation fits ``budget``, decided before matrix work."""
    return (
        gate_lines <= budget.max_gate_applications
        and schedule.logical_rotations <= budget.max_target_rotations
        and 2**schedule.n_sites <= budget.max_dimension
    )


def _error_bits(program: bytes, schedule: _static.StaticV2Schedule) -> str:
    """Return ``‖U_program − U_target‖₂`` as binary64 bits, with no phase alignment."""
    lines = _gate_lines(program, schedule.n_sites)
    emitted = _program_unitary(lines, schedule.n_sites)
    target = _target_unitary(schedule, schedule.n_sites)
    value = float(np.linalg.norm(emitted - target, 2))
    return struct.pack(">d", value + 0.0).hex()


def static_program_error_bits(
    program: object,
    request: object,
    *,
    budget: EvaluationBudget | None = None,
) -> str | None:
    """Return the phase-sensitive error of a program against a request's schedule.

    This is the evaluator alone, for qualification: it does not check that the
    program is the renderer's output, so a hand-edited program is evaluated as
    given. Receipts are read with :func:`receive_static_program_receipt`, which
    refuses edited programs before any evaluation.

    Parameters
    ----------
    program : object
        OpenQASM 3 program bytes: three header lines, then gate calls.
    request : object
        The ``knm.scpn-upde.v2`` request bytes, verified in this call.
    budget : EvaluationBudget or None
        Caps checked before any matrix work; ``None`` means the static limits.

    Returns
    -------
    str or None
        ``‖U_program − U_target‖₂`` as 16 hex digits of a binary64, or ``None``
        if the evaluation exceeds ``budget``.

    Raises
    ------
    ProgramReceiptError
        ``missing-custody`` if the program is not bytes within the size bound,
        ``source-refused`` if the request does not verify, or
        ``program-mismatch`` if the program is not ASCII, its three-line header
        is not the request's, or a line is not one of the profile's calls with
        its exact arity, a finite angle and distinct qubits below the width.
    """
    if not isinstance(program, (bytes, bytearray)) or len(program) > _PROGRAM_MAX_BYTES:
        raise ProgramReceiptError("missing-custody")
    try:
        schedule = _static.receive_static_v2_request(request)
    except _static.StaticV2RequestError as exc:
        raise ProgramReceiptError("source-refused") from exc
    data = bytes(program)
    gate_lines = len(_gate_lines(data, schedule.n_sites))
    if not _within_budget(schedule, gate_lines, budget or EvaluationBudget()):
        return None
    return _error_bits(data, schedule)


def _renderer_pin() -> dict[str, object]:
    """Return the pin of the running renderer."""
    return {
        "package": _PACKAGE,
        "version": __version__,
        "module_sha256": _module_sha256(_static.__file__),
        "entry_point": _RENDERER_ENTRY,
    }


def _evaluator_pin() -> dict[str, object]:
    """Return the pin of the running evaluator, recorded in measurements only."""
    return {
        "package": _PACKAGE,
        "version": __version__,
        "module_sha256": _module_sha256(__file__),
        "numpy": np.__version__,
        "blas": _numpy_blas(),
        "machine": platform.machine() or "unknown",
    }


def issue_static_program_receipt(request: object) -> IssuedStaticProgramReceipt:
    """Issue the receipt, program and detached measurement of a static v2 request.

    Parameters
    ----------
    request : object
        The ``knm.scpn-upde.v2`` request bytes, verified in this call.

    Returns
    -------
    IssuedStaticProgramReceipt
        The canonical receipt, the exact program and the detached measurement.

    Raises
    ------
    ProgramReceiptError
        ``source-refused`` if the request does not verify,
        ``renderer-withdrawn`` if the running renderer is withdrawn,
        ``renderer-unsupported`` if it is not qualified, or
        ``boundary-unsettled`` if the issuer's own error lies in the
        experimental band, where it does not issue.
    """
    try:
        schedule = _static.receive_static_v2_request(request)
        program = _static.render_static_v2_openqasm(request).encode("ascii")
    except _static.StaticV2RequestError as exc:
        raise ProgramReceiptError("source-refused") from exc
    renderer = _renderer_pin()
    if renderer["module_sha256"] in WITHDRAWN_RENDERER_SOURCES:
        raise ProgramReceiptError("renderer-withdrawn")
    if renderer["module_sha256"] not in QUALIFIED_RENDERER_SOURCES:
        raise ProgramReceiptError("renderer-unsupported")
    value_bits = _error_bits(program, schedule)
    verdict = classify_static_comparison(value_bits)
    if verdict == "boundary-unsettled":
        raise ProgramReceiptError("boundary-unsettled")
    comparison: dict[str, object] = {**_COMPARISON_POLICY, "verdict": verdict}
    comparison["band_bits"] = list(STATIC_BAND_BITS)
    comparison["comparison_sha256"] = _comparison_digest(comparison)
    receipt: dict[str, object] = {
        "schema": PROGRAM_RECEIPT_SCHEMA,
        "profile": STATIC_PROGRAM_PROFILE,
        "source": {
            "kind": _STATIC_KIND,
            "semantic_sha256": schedule.request_sha256,
            "verifier_profile": _VERIFIER_PROFILE,
            "raw_sha256": schedule.transport_sha256,
            "raw_length": schedule.transport_bytes,
        },
        "schedule": {
            "schedule_sha256": schedule.schedule_sha256,
            "steps": schedule.steps,
            "order": schedule.order,
            "logical_rotations": schedule.logical_rotations,
            "dt_bits": schedule.dt_bits,
            "rational_drift": list(schedule.rational_drift),
        },
        "program": {
            "sha256": _sha256(program),
            "length": len(program),
            "width": schedule.n_sites,
            **_PROGRAM_POLICY,
        },
        "renderer": renderer,
        "comparison": comparison,
        "authority": dict(_AUTHORITY),
    }
    receipt["semantic_sha256"] = _semantic_digest(receipt)
    receipt["receipt_sha256"] = _receipt_digest(receipt)
    measurement: dict[str, object] = {
        "schema": PROGRAM_MEASUREMENT_SCHEMA,
        "semantic_sha256": receipt["semantic_sha256"],
        "comparison_sha256": comparison["comparison_sha256"],
        "value_bits": value_bits,
        "precision": "binary64",
        "evaluator": _evaluator_pin(),
    }
    measurement["measurement_sha256"] = _measurement_digest(measurement)
    return IssuedStaticProgramReceipt(
        receipt=_canonical(receipt),
        program=program,
        measurement=_canonical(measurement),
    )


def _check_custody(
    receipt: dict[str, object], program: object, source: object
) -> tuple[bytes, bytes]:
    """Return the program and source bytes the receipt binds, else refuse."""
    declared_program = cast(dict[str, object], receipt["program"])
    declared_source = cast(dict[str, object], receipt["source"])
    for payload, section, digest_key, length_key, limit in (
        (program, declared_program, "sha256", "length", _PROGRAM_MAX_BYTES),
        (source, declared_source, "raw_sha256", "raw_length", _SOURCE_MAX_BYTES),
    ):
        if (
            not isinstance(payload, (bytes, bytearray))
            or len(payload) > limit
            or len(payload) != section[length_key]
            or _sha256(bytes(payload)) != section[digest_key]
        ):
            raise ProgramReceiptError("missing-custody")
    return bytes(cast(bytes, program)), bytes(cast(bytes, source))


def _check_source(
    receipt: dict[str, object], source: bytes
) -> _static.StaticV2Schedule:
    """Verify the source and its identity against the receipt, else refuse."""
    declared = cast(dict[str, object], receipt["source"])
    if (
        declared["kind"] != _STATIC_KIND
        or declared["verifier_profile"] != _VERIFIER_PROFILE
    ):
        raise ProgramReceiptError("source-mismatch")
    try:
        schedule = _static.receive_static_v2_request(source)
    except _static.StaticV2RequestError as exc:
        raise ProgramReceiptError("source-refused") from exc
    declared_schedule = cast(dict[str, object], receipt["schedule"])
    declared_program = cast(dict[str, object], receipt["program"])
    if (
        declared["semantic_sha256"] != schedule.request_sha256
        or declared_schedule["schedule_sha256"] != schedule.schedule_sha256
        or declared_schedule["steps"] != schedule.steps
        or declared_schedule["order"] != schedule.order
        or declared_schedule["logical_rotations"] != schedule.logical_rotations
        or declared_schedule["dt_bits"] != schedule.dt_bits
        or declared_schedule["rational_drift"] != list(schedule.rational_drift)
        or declared_program["width"] != schedule.n_sites
    ):
        raise ProgramReceiptError("source-mismatch")
    return schedule


def _check_renderer(receipt: dict[str, object], program: bytes, source: bytes) -> None:
    """Admit the renderer pin and the running renderer, then replay the program.

    Either one withdrawn is ``renderer-withdrawn``, checked before qualification;
    either one not qualified is ``renderer-unsupported``.
    """
    renderer = cast(dict[str, object], receipt["renderer"])
    module = renderer["module_sha256"]
    running = _module_sha256(_static.__file__)
    if module in WITHDRAWN_RENDERER_SOURCES or running in WITHDRAWN_RENDERER_SOURCES:
        raise ProgramReceiptError("renderer-withdrawn")
    if (
        module not in QUALIFIED_RENDERER_SOURCES
        or renderer["package"] != _PACKAGE
        or renderer["entry_point"] != _RENDERER_ENTRY
    ):
        raise ProgramReceiptError("renderer-unsupported")
    if running not in QUALIFIED_RENDERER_SOURCES:
        raise ProgramReceiptError("renderer-unsupported")
    if _static.render_static_v2_openqasm(source).encode("ascii") != program:
        raise ProgramReceiptError("program-mismatch")


def _check_policy(receipt: dict[str, object]) -> None:
    """Require the profile's program and comparison policy, else ``policy-mismatch``."""
    program = cast(dict[str, object], receipt["program"])
    comparison = cast(dict[str, object], receipt["comparison"])
    if any(program[key] != value for key, value in _PROGRAM_POLICY.items()) or any(
        comparison[key] != value for key, value in _COMPARISON_POLICY.items()
    ):
        raise ProgramReceiptError("policy-mismatch")
    if comparison["verdict"] not in ("within-threshold", "exceeds-threshold"):
        raise ProgramReceiptError("policy-mismatch")


def _check_measurement(receipt: dict[str, object], measurement: object) -> str:
    """Validate an optional detached measurement, failing closed if present."""
    if measurement is None:
        return "absent"
    decoded = _decode(
        measurement,
        limit=_MEASUREMENT_MAX_BYTES,
        depth=_MEASUREMENT_MAX_DEPTH,
        reason="measurement-invalid",
    )
    if not isinstance(decoded, dict) or set(decoded) != _MEASUREMENT_KEYS:
        raise ProgramReceiptError("measurement-invalid")
    fields = cast(dict[str, object], decoded)
    evaluator = fields["evaluator"]
    comparison = cast(dict[str, object], receipt["comparison"])
    if not (
        fields["schema"] == PROGRAM_MEASUREMENT_SCHEMA
        and fields["precision"] == "binary64"
        and isinstance(evaluator, dict)
        and set(evaluator) == _EVALUATOR_KEYS
        and all(
            _matches(_SHA256 if key == "module_sha256" else _LABEL, value)
            for key, value in evaluator.items()
        )
        and _matches(_SHA256, fields["measurement_sha256"])
        and fields["measurement_sha256"] == _measurement_digest(fields)
        and fields["semantic_sha256"] == receipt["semantic_sha256"]
        and fields["comparison_sha256"] == comparison["comparison_sha256"]
        and _valid_value_bits(fields["value_bits"])
        and classify_static_comparison(cast(str, fields["value_bits"]))
        == comparison["verdict"]
    ):
        raise ProgramReceiptError("measurement-invalid")
    return "validated"


def receive_static_program_receipt(
    receipt: object,
    program: object,
    source: object,
    measurement: object = None,
    *,
    budget: EvaluationBudget | None = None,
) -> StaticProgramReceiptReading:
    """Read a static program receipt against its program and source bytes.

    Parameters
    ----------
    receipt : object
        The canonical receipt bytes.
    program : object
        The OpenQASM 3 program bytes the receipt binds.
    source : object
        The ``knm.scpn-upde.v2`` request bytes the receipt binds.
    measurement : object
        The detached measurement bytes, or ``None``. It never decides the
        verdict, but if given it must validate.
    budget : EvaluationBudget or None
        Caps on the replay, checked before any matrix work; ``None`` means the
        static limits.

    Returns
    -------
    StaticProgramReceiptReading
        The reading, with the replay status and no authority, use, QPU or
        actuation granted.

    Raises
    ------
    ProgramReceiptError
        With the typed ``reason`` of the first failed check (see the module).
    """
    decoded = _decode(
        receipt,
        limit=_RECEIPT_MAX_BYTES,
        depth=_RECEIPT_MAX_DEPTH,
        reason="receipt-bytes",
    )
    fields = _receipt_shape(decoded)
    _check_authority(fields["authority"])
    _check_digests(fields)
    if fields["profile"] != STATIC_PROGRAM_PROFILE:
        raise ProgramReceiptError("profile-unexposed")
    program_bytes, source_bytes = _check_custody(fields, program, source)
    schedule = _check_source(fields, source_bytes)
    _check_renderer(fields, program_bytes, source_bytes)
    _check_policy(fields)
    issuer_measurement = _check_measurement(fields, measurement)
    comparison = cast(dict[str, object], fields["comparison"])
    verdict = cast(str, comparison["verdict"])
    gate_lines = len(_gate_lines(program_bytes, schedule.n_sites))
    value_bits: str | None = None
    if not _within_budget(schedule, gate_lines, budget or EvaluationBudget()):
        status = "evaluation-exhausted"
    else:
        value_bits = _error_bits(program_bytes, schedule)
        replay = classify_static_comparison(value_bits)
        if replay == "boundary-unsettled":
            status = "boundary-unsettled"
        elif replay != verdict:
            raise ProgramReceiptError("comparison-mismatch")
        else:
            status = "verdict-confirmed"
    return StaticProgramReceiptReading(
        receipt_sha256=cast(str, fields["receipt_sha256"]),
        semantic_sha256=cast(str, fields["semantic_sha256"]),
        comparison_sha256=cast(str, comparison["comparison_sha256"]),
        profile=STATIC_PROGRAM_PROFILE,
        source_kind=_STATIC_KIND,
        request_sha256=schedule.request_sha256,
        program_sha256=_sha256(program_bytes),
        width=schedule.n_sites,
        verdict=verdict,
        replay_status=status,
        replay_value_bits=value_bits,
        issuer_measurement=issuer_measurement,
    )
