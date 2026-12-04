# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — static XY Hamiltonian evolution request v2 receiver

"""Receive a static ``knm.scpn-upde.v2`` evolution request and emit its schedule.

The request is exact bytes: canonical JSON (recursively sorted ASCII keys, no
insignificant whitespace), with every scientific scalar written as 16 lowercase
hexadecimal characters of an IEEE 754 binary64 in network byte order. The
receiver checks, in this order, and refuses with a typed reason:

1. the byte budget of the resource profile (``request-byte-budget``);
2. that the bytes are their own canonical form (``canonical-request-bytes``),
   which also refuses duplicate or reordered members and any number token that
   is not a canonical decimal integer (a fraction, an exponent, ``-0`` or a
   non-finite constant);
3. the closed shape and constants of the profile (``shape``);
4. that every scalar is a finite binary64 (``finite-binary64-required``);
5. the raw dimensions (``raw-dimensions``);
6. the effective generator, recomputed from the raw operands, which must equal
   the carried term list (``raw-xy-symmetry``, ``effective-order-or-coefficient``);
7. the raw, effective and request digests (``subject-digest``);
8. the schedule: a positive total time and step, an exact positive half step for
   the second-order formula, the logical-rotation budget and a finite nonzero
   angle for every rotation (``positive-total-time``, ``positive-step-duration``,
   ``exact-half-step``, ``rotation-budget``, ``representable-angle``).

The schedule is the unmerged chronological product: order 1 runs the term list
once per step; order 2 runs the list but its last term at half duration, the
last term at full duration, then the reversed prefix at half duration; the step
repeats ``steps`` times. Every angle is ``(2 * coefficient) * duration`` in
binary64 and is compared by its exact bits. The exact rational drift
``|steps * dt - T|`` is reported apart from any formula or pruning error. No
schedule grants QPU execution or actuation.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import struct
from dataclasses import dataclass
from fractions import Fraction
from typing import cast

from .quantum_control_bridge import _qasm_float, _xx_block, _yy_block

__all__ = [
    "STATIC_V2_SCHEMA",
    "StaticV2RequestError",
    "StaticV2Rotation",
    "StaticV2Schedule",
    "receive_static_v2_request",
    "render_static_v2_openqasm",
]

STATIC_V2_SCHEMA = "knm.scpn-upde.v2"
_PROFILE = "xg21-static-cpu-witness-v1"
_CONSTANTS = {
    "schema": STATIC_V2_SCHEMA,
    "scope": "static-computation",
    "basis": "computational-little-endian",
    "formula_profile": "xy-chronological-unmerged-v1",
    "resource_profile": _PROFILE,
}
_KEYS = frozenset(
    {
        *_CONSTANTS,
        "raw",
        "raw_sha256",
        "time_s_bits",
        "steps",
        "order",
        "effective_terms",
        "effective_sha256",
        "request_sha256",
        "qpu_execution_permitted",
        "actuation_permitted",
    }
)
_RAW_KEYS = frozenset({"sites", "K_rad_s_bits", "omega_rad_s_bits"})
_TERM_KEYS = frozenset({"pauli", "indices", "coefficient_rad_s_bits"})
_MAX_BYTES = 16384
_MAX_SITES = 8
_MAX_STEPS = 32
_MAX_TERMS = 64
_MAX_LOGICAL_ROTATIONS = 4064
_THRESHOLD = 1e-15
_SITE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")
_BITS = re.compile(r"[0-9a-f]{16}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class StaticV2RequestError(ValueError):
    """A request the receiver refuses, with its typed ``reason``."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class StaticV2Rotation:
    """One logical rotation of a verified schedule, immutable.

    Attributes
    ----------
    pauli
        ``Z``, ``XX`` or ``YY``.
    indices
        The site indices, as an immutable tuple.
    angle_bits
        The exact binary64 angle ``(2 * coefficient) * duration`` as hex bits.
    """

    pauli: str
    indices: tuple[int, ...]
    angle_bits: str

    def to_dict(self) -> dict[str, object]:
        """Return the rotation as new plain data, detached from this object.

        Returns
        -------
        dict[str, object]
            ``pauli``, ``indices`` (a new list) and ``angle_bits``.
        """
        return {
            "pauli": self.pauli,
            "indices": list(self.indices),
            "angle_bits": self.angle_bits,
        }


@dataclass(frozen=True)
class StaticV2Schedule:
    """The verified schedule of an admitted request, immutable throughout.

    Attributes
    ----------
    request_sha256
        The mathematical request identity, carried and verified.
    transport_bytes, transport_sha256
        The length and SHA-256 of the exact bytes received.
    n_sites, steps, order
        The register size, the repeat count and the product-formula order.
    dt_bits
        The binary64 step ``T / steps``, as hex bits.
    per_step
        One step of rotations, a tuple of :class:`StaticV2Rotation`.
    logical_rotations
        ``len(per_step) * steps``, independent of any native gate count.
    rational_drift
        The exact ``|steps * dt - T|`` as numerator and denominator strings.
    schedule_sha256
        SHA-256 of the canonical ``{"per_step": ..., "steps": ...}``.
    """

    request_sha256: str
    transport_bytes: int
    transport_sha256: str
    n_sites: int
    steps: int
    order: int
    dt_bits: str
    per_step: tuple[StaticV2Rotation, ...]
    logical_rotations: int
    rational_drift: tuple[str, str]
    schedule_sha256: str
    qpu_execution_permitted: bool = False
    actuation_permitted: bool = False

    def to_dict(self) -> dict[str, object]:
        """Return the schedule as new plain data, fully detached from it.

        Every list and dict is built afresh, so editing the result cannot change
        this schedule or anything rendered from it.

        Returns
        -------
        dict[str, object]
            The fields the producer's reference reports (``dt_bits``,
            ``per_step``, ``logical_rotations``, ``rational_drift`` and
            ``schedule_sha256``), the request and transport identities, the
            register size, steps and order, and both permissions, false.
        """
        return {
            "request_sha256": self.request_sha256,
            "transport_bytes": self.transport_bytes,
            "transport_sha256": self.transport_sha256,
            "n_sites": self.n_sites,
            "steps": self.steps,
            "order": self.order,
            "dt_bits": self.dt_bits,
            "per_step": [rotation.to_dict() for rotation in self.per_step],
            "logical_rotations": self.logical_rotations,
            "rational_drift": list(self.rational_drift),
            "schedule_sha256": self.schedule_sha256,
            "qpu_execution_permitted": False,
            "actuation_permitted": False,
        }


def _canonical(data: object) -> bytes:
    """Return the canonical bytes: sorted keys, ASCII, no insignificant whitespace."""
    return json.dumps(
        data, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def _digest(data: object) -> str:
    """Return the SHA-256 hex digest of the canonical bytes of ``data``."""
    return hashlib.sha256(_canonical(data)).hexdigest()


def _bits(value: float) -> str:
    """Return a binary64 as 16 lowercase hex digits in network byte order."""
    return struct.pack(">d", value).hex()


def _number(encoded: str) -> float:
    """Return the binary64 a hex word encodes, refusing NaN and infinities."""
    (value,) = struct.unpack(">d", bytes.fromhex(encoded))
    if not math.isfinite(value):
        raise StaticV2RequestError("finite-binary64-required")
    return float(value)


def _refuse_number_token(token: str) -> object:
    """Refuse a fraction, exponent or non-finite constant token at parse time.

    The profile writes every scientific scalar as a binary64 hex string, so its
    only JSON numbers are canonical decimal integers. ``1.0``, ``1e0`` and
    ``NaN`` are refused here, before any shape check could read them as numbers.
    """
    raise StaticV2RequestError("canonical-request-bytes")


def _is_int(value: object) -> bool:
    """Return whether ``value`` is an integer and not a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def _matches(pattern: re.Pattern[str], value: object) -> bool:
    """Return whether ``value`` is a string the whole of which ``pattern`` matches."""
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _shape(decoded: object) -> dict[str, object]:
    """Check the closed shape of the profile, else refuse with ``shape``."""
    if not isinstance(decoded, dict) or set(decoded) != _KEYS:
        raise StaticV2RequestError("shape")
    request = cast(dict[str, object], decoded)
    steps = request["steps"]
    ok = all(request[key] == value for key, value in _CONSTANTS.items())
    ok = ok and request["qpu_execution_permitted"] is False
    ok = ok and request["actuation_permitted"] is False
    ok = ok and all(
        _matches(_SHA256, request[key])
        for key in ("raw_sha256", "effective_sha256", "request_sha256")
    )
    ok = ok and _matches(_BITS, request["time_s_bits"])
    ok = ok and isinstance(steps, int) and _is_int(steps) and 1 <= steps <= _MAX_STEPS
    ok = ok and _is_int(request["order"]) and request["order"] in (1, 2)
    ok = ok and _raw_shape(request["raw"])
    ok = ok and _terms_shape(request["effective_terms"])
    if not ok:
        raise StaticV2RequestError("shape")
    return request


def _bits_list(value: object) -> bool:
    """Return whether ``value`` is a list of 1 to 8 binary64 hex words."""
    return (
        isinstance(value, list)
        and 1 <= len(value) <= _MAX_SITES
        and all(
            isinstance(item, str) and _BITS.fullmatch(item) is not None
            for item in value
        )
    )


def _raw_shape(raw: object) -> bool:
    """Return whether ``raw`` has exactly the sites, K and omega of the profile."""
    if not isinstance(raw, dict) or set(raw) != _RAW_KEYS:
        return False
    sites = raw["sites"]
    matrix = raw["K_rad_s_bits"]
    return (
        isinstance(sites, list)
        and 1 <= len(sites) <= _MAX_SITES
        and all(
            isinstance(site, str) and _SITE.fullmatch(site) is not None
            for site in sites
        )
        and len(set(sites)) == len(sites)
        and isinstance(matrix, list)
        and 1 <= len(matrix) <= _MAX_SITES
        and all(_bits_list(row) for row in matrix)
        and _bits_list(raw["omega_rad_s_bits"])
    )


def _terms_shape(terms: object) -> bool:
    """Return whether ``terms`` is a list of at most 64 well-formed Pauli terms."""
    if not isinstance(terms, list) or len(terms) > _MAX_TERMS:
        return False
    for term in terms:
        if not isinstance(term, dict) or set(term) != _TERM_KEYS:
            return False
        indices = term["indices"]
        if term["pauli"] not in ("Z", "XX", "YY"):
            return False
        if not (
            isinstance(indices, list)
            and 1 <= len(indices) <= 2
            and all(_is_int(i) and 0 <= i < _MAX_SITES for i in indices)
            and len(set(indices)) == len(indices)
        ):
            return False
        bits = term["coefficient_rad_s_bits"]
        if not isinstance(bits, str) or _BITS.fullmatch(bits) is None:
            return False
    return True


def _effective_terms(k: list[list[float]], w: list[float]) -> list[dict[str, object]]:
    """Return the effective generator: Z by increasing site, then pairs, XX then YY."""
    terms: list[dict[str, object]] = []
    for index, frequency in enumerate(w):
        if abs(frequency) > _THRESHOLD:
            terms.append(
                {
                    "pauli": "Z",
                    "indices": [index],
                    "coefficient_rad_s_bits": _bits(-frequency),
                }
            )
    for i, j in itertools.combinations(range(len(w)), 2):
        forward, reverse = k[i][j], k[j][i]
        if abs(forward - reverse) > 1e-12 + 1e-12 * min(abs(forward), abs(reverse)):
            raise StaticV2RequestError("raw-xy-symmetry")
        symmetrized = forward * 0.5 + reverse * 0.5
        if abs(symmetrized) >= _THRESHOLD:
            for axis in ("XX", "YY"):
                terms.append(
                    {
                        "pauli": axis,
                        "indices": [i, j],
                        "coefficient_rad_s_bits": _bits(-symmetrized),
                    }
                )
    return terms


def _schedule(
    request: dict[str, object],
) -> tuple[float, tuple[StaticV2Rotation, ...], int]:
    """Return ``dt``, one step of rotations and the step count, else refuse."""
    steps = cast(int, request["steps"])
    time = _number(str(request["time_s_bits"]))
    if time <= 0:
        raise StaticV2RequestError("positive-total-time")
    dt = time / steps
    if dt <= 0:
        raise StaticV2RequestError("positive-step-duration")
    terms = cast(list[dict[str, object]], request["effective_terms"])
    if request["order"] == 2:
        half = dt * 0.5
        if half <= 0 or half * 2 != dt:
            raise StaticV2RequestError("exact-half-step")
        slices = [(term, half) for term in terms[:-1]]
        if terms:
            slices += [(terms[-1], dt)] + [
                (term, half) for term in reversed(terms[:-1])
            ]
    else:
        slices = [(term, dt) for term in terms]
    if len(slices) * steps > _MAX_LOGICAL_ROTATIONS:
        raise StaticV2RequestError("rotation-budget")
    per_step: list[StaticV2Rotation] = []
    for term, duration in slices:
        angle = (2 * _number(str(term["coefficient_rad_s_bits"]))) * duration
        if not math.isfinite(angle) or angle == 0:
            raise StaticV2RequestError("representable-angle")
        per_step.append(
            StaticV2Rotation(
                pauli=str(term["pauli"]),
                indices=tuple(cast(list[int], term["indices"])),
                angle_bits=_bits(angle),
            )
        )
    return dt, tuple(per_step), steps


def receive_static_v2_request(payload: object) -> StaticV2Schedule:
    """Verify a ``knm.scpn-upde.v2`` request's exact bytes and return its schedule.

    Parameters
    ----------
    payload : object
        The bytes as received (``bytes`` or ``bytearray``). The receiver is a
        trust boundary, so it takes any value and refuses anything that is not
        bytes as ``canonical-request-bytes``; it never decodes text for the
        caller.

    Returns
    -------
    StaticV2Schedule
        The verified schedule, with both permissions false.

    Raises
    ------
    StaticV2RequestError
        With the typed ``reason`` of the first failed check (see the module).
    """
    if not isinstance(payload, (bytes, bytearray)):
        raise StaticV2RequestError("canonical-request-bytes")
    if len(payload) > _MAX_BYTES:
        raise StaticV2RequestError("request-byte-budget")
    data = bytes(payload)
    try:
        decoded = json.loads(
            data.decode("ascii"),
            parse_float=_refuse_number_token,
            parse_constant=_refuse_number_token,
        )
        canonical = _canonical(decoded)
    except (UnicodeDecodeError, ValueError, TypeError, RecursionError) as exc:
        raise StaticV2RequestError("canonical-request-bytes") from exc
    if canonical != data:
        raise StaticV2RequestError("canonical-request-bytes")
    request = _shape(decoded)
    raw = cast(dict[str, list[object]], request["raw"])
    n = len(raw["sites"])
    k = [
        [_number(str(item)) for item in cast(list[object], row)]
        for row in raw["K_rad_s_bits"]
    ]
    w = [_number(str(item)) for item in raw["omega_rad_s_bits"]]
    if len(w) != n or len(k) != n or any(len(row) != n for row in k):
        raise StaticV2RequestError("raw-dimensions")
    effective = _effective_terms(k, w)
    if request["effective_terms"] != effective:
        raise StaticV2RequestError("effective-order-or-coefficient")
    body = {key: value for key, value in request.items() if key != "request_sha256"}
    if (
        request["raw_sha256"] != _digest(raw)
        or request["effective_sha256"] != _digest(effective)
        or request["request_sha256"] != _digest(body)
    ):
        raise StaticV2RequestError("subject-digest")
    dt, per_step, steps = _schedule(request)
    drift = abs(Fraction(dt) * steps - Fraction(_number(str(request["time_s_bits"]))))
    order = cast(int, request["order"])
    return StaticV2Schedule(
        request_sha256=str(request["request_sha256"]),
        transport_bytes=len(data),
        transport_sha256=hashlib.sha256(data).hexdigest(),
        n_sites=n,
        steps=steps,
        order=order,
        dt_bits=_bits(dt),
        per_step=per_step,
        logical_rotations=len(per_step) * steps,
        rational_drift=(str(drift.numerator), str(drift.denominator)),
        schedule_sha256=_digest(
            {"per_step": [rotation.to_dict() for rotation in per_step], "steps": steps}
        ),
    )


def render_static_v2_openqasm(payload: object) -> str:
    """Return the OpenQASM 3 program of a request's verified schedule, in stdgates only.

    The program is derived only from request bytes verified in this call: the
    bytes pass :func:`receive_static_v2_request` first, so no edited schedule or
    preview can reach the emitted program. Each rotation is written with the
    shortest literal of its exact angle; Z is ``rz``, and XX and YY are the
    stdgates blocks of SPO's compiler (``rz`` between CNOTs in the X basis,
    conjugated by S for YY). Rotations run in schedule order and the step repeats
    ``steps`` times. Qubit 0 is the least significant bit, as the request's basis
    states.

    Parameters
    ----------
    payload : object
        The request bytes, exactly as for :func:`receive_static_v2_request`.

    Returns
    -------
    str
        The OpenQASM 3 program text, ending with a newline.

    Raises
    ------
    StaticV2RequestError
        If the request bytes do not verify, with the typed ``reason``.
    """
    schedule = receive_static_v2_request(payload)
    lines = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        f"qubit[{schedule.n_sites}] q;",
    ]
    for _ in range(schedule.steps):
        for rotation in schedule.per_step:
            angle = _qasm_float(_number(rotation.angle_bits))
            indices = rotation.indices
            if rotation.pauli == "Z":
                lines.append(f"rz({angle}) q[{indices[0]}];")
            elif rotation.pauli == "XX":
                lines.extend(_xx_block(indices[0], indices[1], angle))
            else:
                lines.extend(_yy_block(indices[0], indices[1], angle))
    return "\n".join(lines) + "\n"
