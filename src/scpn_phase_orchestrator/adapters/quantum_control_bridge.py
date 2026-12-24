# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Quantum-control bridge adapter

"""Quantum-control bridge for reviewable Hamiltonian and phase handoffs.

The bridge imports quantum phase artifacts into UPDE diagnostics, exports UPDE
state summaries, validates coupling/frequency arrays, and can build deterministic
OpenQASM manifest handoffs with parity hashes and actuation disabled. Live
Hamiltonian or Q-UPDE execution is delegated only when external quantum-control
packages are explicitly imported by the called method.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import fields
from hashlib import sha256
from numbers import Integral, Real
from typing import Any, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.adapters.openqasm_conformance import check_openqasm3
from scpn_phase_orchestrator.coupling.knm import CouplingState
from scpn_phase_orchestrator.upde._phase_wrap import wrap_phase
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

__all__ = [
    "QuantumControlBridge",
    "encode_scpn_upde_import_v2",
    "read_scpn_upde_import_v2",
    "read_scpn_upde_import_v2_pre_matrix",
    "compiler_manifest_content_sha256",
]

TWO_PI = 2.0 * np.pi
FloatArray: TypeAlias = NDArray[np.float64]
ComplexArray: TypeAlias = NDArray[np.complex128]
SCPN_UPDE_EDGE_SCHEMA = "knm.scpn-upde.v1"
SCPN_UPDE_SCOPE_ENVELOPE = "computational-agreement"
#: The authoritative import record: it states what was admitted and binds the
#: compiler evidence; ``scpn-upde-import.v1`` stays as released.
SCPN_UPDE_IMPORT_V2_SCHEMA = "spo.quantum-control.scpn-upde-import.v2"
#: Lowest ``scpn-quantum-control`` release whose package root exports both
#: phase conversion entry points. The ``quantum`` and ``scpn-all`` extras
#: declare this release as their minimum.
QUANTUM_CONTROL_PHASE_FLOOR = "0.9.3"
#: Registers up to this size are checked by simulating the emitted program's unitary.
OPERATOR_PARITY_MAX_QUBITS = 8
#: Largest accepted spectral-norm distance between the emitted program and the
#: reference step.
OPERATOR_PARITY_TOLERANCE = 1e-9
#: Largest accepted difference between an emitted angle and its Hamiltonian angle:
#: angles are rendered as their shortest exact literal, so none is accepted.
ANGLE_PARITY_TOLERANCE = 0.0
#: The Hamiltonian convention the compiler implements, recorded in every manifest.
HAMILTONIAN_CONVENTION = (
    "H = -sum_{i<j} K_sym[i,j] (X_i X_j + Y_i Y_j) - sum_i omega_i Z_i, "
    "K_sym = (K + K^T)/2; "
    "one first-order Trotter step exp(-i H dt): fields, then XX and YY per pair; "
    "rz(t) = exp(-i t Z / 2); qubit 0 is the least significant bit"
)
_GATE_LINE = re.compile(
    r"^(?P<gate>[a-z]+)(?:\((?P<angle>-?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)\))?"
    r" q\[(?P<a>[0-9]+)\](?:, q\[(?P<b>[0-9]+)\])?;$"
)
_PAULI: dict[str, ComplexArray] = {
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}
_ONE_QUBIT_GATES: dict[str, ComplexArray] = {
    "h": np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0),
    "s": np.array([[1, 0], [0, 1j]], dtype=np.complex128),
    "sdg": np.array([[1, 0], [0, -1j]], dtype=np.complex128),
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _require_positive_integer(value: object, *, name: str) -> int:
    """Return ``value`` as a positive integer, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= 1")
    parsed = int(value)
    if parsed < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return parsed


def _require_mapping(value: object, *, name: str) -> dict[str, object]:
    """Return ``value`` as a mapping, else raise ``ValueError``."""
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    return cast("dict[str, object]", value)


def _require_positive_real(value: object, *, name: str) -> float:
    """Return ``value`` as a strictly positive finite real, else raise."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and positive")
    parsed = float(value)
    if not np.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return parsed


def _require_fidelity(value: object, *, name: str) -> float:
    """Return ``value`` as a validated fidelity in [0, 1], else raise."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and in the range [0.0, 1.0]")
    parsed = float(value)
    if not np.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise ValueError(f"{name} must be finite and in the range [0.0, 1.0]")
    return parsed


def _require_finite_real(value: object, *, name: str) -> float:
    """Return ``value`` as a finite real float, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite")
    parsed = float(value)
    if not np.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _require_non_empty_text(value: object, *, name: str) -> str:
    """Return ``value`` as a non-empty string, else raise ``ValueError``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if any(ord(char) < 32 for char in value):
        raise ValueError(f"{name} must not contain control characters")
    return value.strip()


def _finite_array(value: object, *, name: str) -> FloatArray:
    """Return ``value`` as a validated finite array, else raise."""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array


def _canonical_json(payload: dict[str, object]) -> str:
    """Return canonical JSON used by the QUANTUM edge digest."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest_mapping(payload: dict[str, object]) -> str:
    """Return the SHA-256 digest of a canonical JSON mapping."""
    return sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _numeric_digest(value: object, *, name: str) -> str:
    """Return a QUANTUM-compatible numeric payload digest."""
    return _digest_mapping({"name": name, "value": value})


def _edge_content_digest(payload: dict[str, object]) -> str:
    """Return the digest over a ``knm.scpn-upde`` payload."""
    payload_copy = dict(payload)
    payload_copy.pop("edge_sha256", None)
    return _digest_mapping(payload_copy)


def _import_v2_digest_body(record: dict[str, object]) -> dict[str, object]:
    """Return the fields a v2 import digest covers.

    Every field but the live objects and the digest itself, so ``status``,
    ``compiler_status`` and ``compiler_manifest_sha256`` are all bound.
    """
    return {
        key: value
        for key, value in record.items()
        if key not in {"coupling_state", "compiler_manifest", "import_sha256"}
    }


def _checked_digest(payload: dict[str, object], *, name: str) -> str:
    """Return the digest of ``payload``, refusing values canonical JSON cannot hold."""
    try:
        return _digest_mapping(payload)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not canonical JSON: {exc}") from exc


def _quantum_phase_entry_point(name: str) -> Callable[..., Any]:
    """Return one phase conversion entry point of the installed provider.

    Parameters
    ----------
    name : str
        ``orchestrator_to_quantum_phases`` or ``quantum_to_orchestrator_phases``.

    Returns
    -------
    Callable[..., Any]
        The entry point exported by the ``scpn-quantum-control`` package root.

    Raises
    ------
    ModuleNotFoundError
        If ``scpn-quantum-control`` is not installed; raised unchanged.
    ImportError
        If the installed release does not export ``name``. The message names
        the entry point and the lowest release that exports it, so an
        installed but too old provider is not mistaken for an absent one.
    """
    import scpn_quantum_control as provider

    entry_point = getattr(provider, name, None)
    if not callable(entry_point):
        raise ImportError(
            f"cannot import name {name!r} from the installed scpn-quantum-control; "
            "the phase conversion entry points need "
            f"scpn-quantum-control>={QUANTUM_CONTROL_PHASE_FLOOR}"
        )
    callable_entry_point: Callable[..., Any] = entry_point
    return callable_entry_point


def _manifest_body_digest(manifest: dict[str, object]) -> str:
    """Return the digest of a compiler manifest's body, without its own digest."""
    return _checked_digest(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"},
        name="compiler manifest",
    )


_IMPORT_V2_BODY_KEYS = frozenset(
    {
        "schema",
        "status",
        "compiler_status",
        "accepted_schema",
        "scope_envelope",
        "edge_sha256",
        "n_oscillators",
        "compiler_manifest_sha256",
        "coupling_knm",
        "qpu_execution_permitted",
        "actuation_permitted",
    }
)


#: The body of the first v2 record, written by SPO at commit 2259488a. It carries no
#: ``coupling_knm`` and shares the ``import.v2`` schema ID with the matrix-bearing body.
_IMPORT_V2_PRE_MATRIX_BODY_KEYS = _IMPORT_V2_BODY_KEYS - {"coupling_knm"}


def read_scpn_upde_import_v2_pre_matrix(
    record: dict[str, object],
) -> dict[str, object]:
    """Read a pre-matrix v2 import record exactly as its issuing reader did.

    The first v2 record body (SPO commit 2259488a) carries no ``coupling_knm``
    but uses the same ``spo.quantum-control.scpn-upde-import.v2`` schema ID as
    the matrix-bearing body that :func:`read_scpn_upde_import_v2` reads. This
    is that historical reader, kept so stored pre-matrix records stay readable.
    Its checks are the original ones: exactly the pre-matrix fields, the v2
    schema with ``status`` ``input_admitted``, both permissions false, the
    accepted edge schema and scope, a SHA-256 ``edge_sha256``, the embedded
    manifest rebuilt from its own inputs and bound by digest and status, an
    ``n_oscillators`` equal to the manifest's register size, and an
    ``import_sha256`` covering the body. The record cannot rehydrate a
    coupling: no coupling is returned, and none is assumed.

    Select this reader only through a verified profile, never by guessing from
    a record's shape.

    Parameters
    ----------
    record : dict[str, object]
        A stored pre-matrix v2 import record.

    Returns
    -------
    dict[str, object]
        ``schema``, ``status``, ``compiler_status``, ``edge_sha256``,
        ``compiler_manifest_sha256`` and ``import_sha256``.

    Raises
    ------
    ValueError
        If any check fails; the message names the failed check.
    """
    record = _require_mapping(record, name="import record")
    keys = set(record) - {"coupling_state"}
    expected = _IMPORT_V2_PRE_MATRIX_BODY_KEYS | {"compiler_manifest", "import_sha256"}
    if keys != expected:
        raise ValueError(
            "import record fields differ from the pre-matrix v2 body: "
            f"missing {sorted(expected - keys)}, unexpected {sorted(keys - expected)}"
        )
    if record["schema"] != SCPN_UPDE_IMPORT_V2_SCHEMA:
        raise ValueError("import record is not the v2 schema")
    if record["status"] != "input_admitted":
        raise ValueError("import record status must be input_admitted")
    if (
        record["qpu_execution_permitted"] is not False
        or record["actuation_permitted"] is not False
    ):
        raise ValueError("import record permissions must remain false")
    if record["accepted_schema"] != SCPN_UPDE_EDGE_SCHEMA:
        raise ValueError("import record accepted_schema is not the QUANTUM edge schema")
    if record["scope_envelope"] != SCPN_UPDE_SCOPE_ENVELOPE:
        raise ValueError("import record scope_envelope is not computational-agreement")
    _require_sha256(record["edge_sha256"], name="edge_sha256")
    manifest = _require_mapping(record["compiler_manifest"], name="compiler_manifest")
    rederived = _rederive_compiler_manifest(manifest)
    if record["compiler_manifest_sha256"] != rederived["manifest_sha256"]:
        raise ValueError("import record is bound to a different compiler manifest")
    if record["compiler_status"] != rederived["status"]:
        raise ValueError("import record compiler_status differs from the manifest")
    if (
        _require_positive_integer(record["n_oscillators"], name="n_oscillators")
        != rederived["n_qubits"]
    ):
        raise ValueError("import record n_oscillators differs from the manifest")
    body = _import_v2_digest_body(record)
    if _checked_digest(body, name="import record") != record["import_sha256"]:
        raise ValueError("import record does not hash to its import_sha256")
    return {
        key: record[key]
        for key in (
            "schema",
            "status",
            "compiler_status",
            "edge_sha256",
            "compiler_manifest_sha256",
            "import_sha256",
        )
    }


def read_scpn_upde_import_v2(record: dict[str, object]) -> dict[str, object]:
    """Verify a v2 import record and return what it establishes.

    A self-consistent set of hashes is not enough: the embedded compiler
    manifest is rebuilt from its own inputs (as ``audit_qpu_target_readiness``
    does) and the record must be bound to that rebuild. The record must carry
    exactly the v2 fields, the v2 schema with ``status`` ``input_admitted``, the
    accepted edge schema and scope, a SHA-256 ``edge_sha256``, an
    ``n_oscillators`` equal to the manifest's register size, both permissions
    false, the rebuilt manifest's digest and status, and an ``import_sha256``
    that covers all of that. A record bound to another import's manifest, a
    manifest edited without its rebuild, or any missing or extra field is
    refused.

    This establishes consistency, not authenticity. The rebuild binds the
    forward and reverse couplings of every pair whose symmetric average yields
    a term; the diagonal of K and any pair whose average yields no term are
    bound only by ``import_sha256``, which any holder can recompute. To
    authenticate the whole K, re-import the source edge with
    ``quantum_import_receipt.verify_import_receipt_against_source``.

    Parameters
    ----------
    record : dict[str, object]
        A record from :meth:`QuantumControlBridge.import_scpn_upde_edge_v2`.

    Returns
    -------
    dict[str, object]
        ``schema``, ``status``, ``compiler_status``, ``edge_sha256``,
        ``compiler_manifest_sha256`` and ``import_sha256``, and
        ``coupling_state``: a new ``CouplingState`` rehydrated from the
        admitted ``coupling_knm`` (zero ``alpha``, template ``quantum_import``,
        no amplitude coupling).

    Raises
    ------
    ValueError
        If any check fails; the message names the failed check.
    """
    record = _require_mapping(record, name="import record")
    keys = set(record) - {"coupling_state"}
    expected = _IMPORT_V2_BODY_KEYS | {"compiler_manifest", "import_sha256"}
    if keys != expected:
        raise ValueError(
            "import record fields differ from v2: "
            f"missing {sorted(expected - keys)}, unexpected {sorted(keys - expected)}"
        )
    if record["schema"] != SCPN_UPDE_IMPORT_V2_SCHEMA:
        raise ValueError("import record is not the v2 schema")
    if record["status"] != "input_admitted":
        raise ValueError("import record status must be input_admitted")
    if (
        record["qpu_execution_permitted"] is not False
        or record["actuation_permitted"] is not False
    ):
        raise ValueError("import record permissions must remain false")
    if record["accepted_schema"] != SCPN_UPDE_EDGE_SCHEMA:
        raise ValueError("import record accepted_schema is not the QUANTUM edge schema")
    if record["scope_envelope"] != SCPN_UPDE_SCOPE_ENVELOPE:
        raise ValueError("import record scope_envelope is not computational-agreement")
    _require_sha256(record["edge_sha256"], name="edge_sha256")
    n_oscillators = _require_positive_integer(
        record["n_oscillators"], name="n_oscillators"
    )
    knm = _admitted_knm(record["coupling_knm"], n_oscillators)
    manifest = _require_mapping(record["compiler_manifest"], name="compiler_manifest")
    rederived = _rederive_compiler_manifest(manifest, knm=knm)
    if record["compiler_manifest_sha256"] != rederived["manifest_sha256"]:
        raise ValueError("import record is bound to a different compiler manifest")
    if record["compiler_status"] != rederived["status"]:
        raise ValueError("import record compiler_status differs from the manifest")
    body = _import_v2_digest_body(record)
    if _checked_digest(body, name="import record") != record["import_sha256"]:
        raise ValueError("import record does not hash to its import_sha256")
    coupling = CouplingState(
        knm=knm.copy(),
        alpha=np.zeros((n_oscillators, n_oscillators), dtype=np.float64),
        active_template="quantum_import",
    )
    if "coupling_state" in record and not _same_coupling(
        record["coupling_state"], coupling
    ):
        raise ValueError("import record coupling_state differs from its admitted K")
    established: dict[str, object] = {
        key: record[key]
        for key in (
            "schema",
            "status",
            "compiler_status",
            "edge_sha256",
            "compiler_manifest_sha256",
            "import_sha256",
        )
    }
    established["coupling_state"] = coupling
    return established


def encode_scpn_upde_import_v2(record: dict[str, object]) -> bytes:
    """Return the portable bytes of a verified v2 import record.

    The record is first read with :func:`read_scpn_upde_import_v2`; the bytes are
    its canonical JSON without the live ``coupling_state``, which a reader
    rehydrates from ``coupling_knm`` instead of trusting an object.

    Parameters
    ----------
    record : dict[str, object]
        A record from :meth:`QuantumControlBridge.import_scpn_upde_edge_v2`.

    Returns
    -------
    bytes
        The record's canonical JSON, UTF-8 encoded, without ``coupling_state``.

    Raises
    ------
    ValueError
        If the record does not verify.
    """
    read_scpn_upde_import_v2(record)
    wire = {key: value for key, value in record.items() if key != "coupling_state"}
    return _canonical_json(wire).encode("utf-8")


def _admitted_knm(value: object, n: int) -> FloatArray:
    """Return the record's admitted K as an ``n`` by ``n`` finite matrix, else raise."""
    if not isinstance(value, list) or len(value) != n:
        raise ValueError("import record coupling_knm must have n_oscillators rows")
    rows: list[list[float]] = []
    for row in value:
        if not isinstance(row, list) or len(row) != n:
            raise ValueError("import record coupling_knm must be square")
        if not all(isinstance(item, float) for item in row):
            raise ValueError("import record coupling_knm entries must be floats")
        rows.append(row)
    knm = np.array(rows, dtype=np.float64)
    if not np.all(np.isfinite(knm)):
        raise ValueError("import record coupling_knm must be finite")
    return knm


def _same_coupling(value: object, expected: CouplingState) -> bool:
    """Return whether a carried coupling state is exactly the rehydrated one.

    Every dataclass field is compared, so a field added to ``CouplingState``
    later is covered too: arrays must agree in dtype, shape and values, and any
    other field must be equal. A subclass, which may carry state of its own, is
    refused.
    """
    if type(value) is not CouplingState:
        return False
    for item in fields(CouplingState):
        carried = getattr(value, item.name)
        wanted = getattr(expected, item.name)
        if isinstance(carried, np.ndarray) or isinstance(wanted, np.ndarray):
            if not (
                isinstance(carried, np.ndarray)
                and isinstance(wanted, np.ndarray)
                and carried.dtype == wanted.dtype
                and np.array_equal(carried, wanted)
            ):
                return False
        elif carried != wanted:
            return False
    return True


def _manifest_content(manifest: dict[str, object]) -> dict[str, object]:
    """Return a manifest without its digest and without its host-measured value.

    ``co_simulation_parity.operator_error`` is the norm of a difference of
    matrix exponentials; its last units in the last place depend on the BLAS
    kernel of the host that measured it. Every other field is deterministic.
    """
    content = {
        key: value for key, value in manifest.items() if key != "manifest_sha256"
    }
    parity = content.get("co_simulation_parity")
    if isinstance(parity, dict):
        content["co_simulation_parity"] = {
            key: value for key, value in parity.items() if key != "operator_error"
        }
    return content


def compiler_manifest_content_sha256(manifest: dict[str, object]) -> str:
    """Return the digest of a compiler manifest's host-independent content.

    The digest covers the canonical manifest without its ``manifest_sha256``
    and without ``co_simulation_parity.operator_error``, the one value whose
    last bits depend on the BLAS kernel of the measuring host. Two hosts that
    build the same manifest agree on this digest even when their
    ``manifest_sha256`` values differ.

    Parameters
    ----------
    manifest : dict[str, object]
        A compiler manifest.

    Returns
    -------
    str
        The SHA-256 hex digest of the manifest's deterministic content.

    Raises
    ------
    ValueError
        If the manifest holds a value canonical JSON cannot carry.
    """
    return _checked_digest(_manifest_content(manifest), name="compiler manifest")


def _check_measurement(stored: dict[str, object], rebuilt: dict[str, object]) -> None:
    """Require a stored operator error to be valid and to agree with this host.

    Runs before the content comparison, so a stored flag that contradicts its
    own fields is named as such. The stored value must be present and absent
    exactly when this
    host's measurement is. When present it must be a float, finite,
    non-negative and not negative zero, with the same verdict against
    ``OPERATOR_PARITY_TOLERANCE`` as this host's measurement. The stored
    ``operator_parity_passed`` must equal the builder's formula over the stored
    fields: the gate skeleton matches, the angle error is within
    ``ANGLE_PARITY_TOLERANCE``, and the operator error is absent or within
    ``OPERATOR_PARITY_TOLERANCE``.

    Raises
    ------
    ValueError
        With a message naming availability, value, verdict or flag.
    """
    stored_entry = stored.get("co_simulation_parity")
    if not isinstance(stored_entry, dict):
        raise ValueError("manifest does not re-derive from its own inputs and program")
    stored_parity = cast(dict[str, object], stored_entry)
    rebuilt_parity = cast(dict[str, object], rebuilt["co_simulation_parity"])
    measured = rebuilt_parity.get("operator_error")
    if ("operator_error" in stored_parity) != ("operator_error" in rebuilt_parity) or (
        stored_parity.get("operator_error") is None
    ) != (measured is None):
        raise ValueError(
            "manifest operator_error availability differs from this host's measurement"
        )
    value = stored_parity.get("operator_error")
    if value is not None:
        if not isinstance(value, float) or not np.isfinite(value) or np.signbit(value):
            raise ValueError(
                "manifest operator_error is not a finite non-negative float"
            )
        if (value <= OPERATOR_PARITY_TOLERANCE) != (
            float(cast(float, measured)) <= OPERATOR_PARITY_TOLERANCE
        ):
            raise ValueError(
                "manifest operator_error verdict differs from this host's measurement"
            )
    angle = stored_parity.get("max_abs_angle_error")
    expected_passed = (
        stored_parity.get("gate_skeleton_matches") is True
        and isinstance(angle, float)
        and angle <= ANGLE_PARITY_TOLERANCE
        and (value is None or value <= OPERATOR_PARITY_TOLERANCE)
    )
    if stored_parity.get("operator_parity_passed") is not expected_passed:
        raise ValueError(
            "manifest operator_parity_passed contradicts its own parity fields"
        )


def _rederive_compiler_manifest(
    manifest: dict[str, object], *, knm: FloatArray | None = None
) -> dict[str, object]:
    """Rebuild a compiler manifest from its own inputs and require its content.

    The manifest's own digest is checked first, so its stored bytes are bound.
    Then K (from each coupling term's forward and reverse values), omega (from
    the frequency terms), the step and the requested evolution are read from
    it, and a bridge of the recorded size and Trotter order builds the manifest
    again, running the program checks and the operator parity afresh. The
    rebuild must equal the manifest in every field except
    ``co_simulation_parity.operator_error``, whose last bits depend on the
    host's BLAS kernel: that value must be finite, non-negative and give the
    same verdict against ``OPERATOR_PARITY_TOLERANCE`` as this host's
    measurement. The verified stored manifest is returned.

    Raises
    ------
    ValueError
        If the manifest does not hash to its digest or does not re-derive.
    """
    if _manifest_body_digest(manifest) != manifest.get("manifest_sha256"):
        raise ValueError("manifest does not hash to its manifest_sha256")
    try:
        n = _require_positive_integer(manifest["n_qubits"], name="n_qubits")
        coupling_terms = manifest["coupling_terms"]
        frequency_terms = manifest["frequency_terms"]
        if not isinstance(coupling_terms, list) or not isinstance(
            frequency_terms, list
        ):
            raise ValueError("manifest terms must be lists")
        # Bound the register by the data it carries before allocating anything.
        if len(frequency_terms) != n:
            raise ValueError("manifest frequency_terms length differs from n_qubits")
        if len(coupling_terms) > n * (n - 1) // 2:
            raise ValueError("manifest coupling_terms exceed the pairs of n_qubits")
        terms_knm = np.zeros((n, n), dtype=np.float64)
        for term in coupling_terms:
            entry = _require_mapping(term, name="coupling term")
            source = _int_field(entry, "source")
            target = _int_field(entry, "target")
            if not 0 <= source < target < n:
                raise ValueError(
                    "manifest coupling term indices are out of order or range"
                )
            terms_knm[source, target] = _float_field(entry, "forward_coupling")
            terms_knm[target, source] = _float_field(entry, "reverse_coupling")
        if knm is None:
            knm = terms_knm
        elif knm.shape != (n, n):
            raise ValueError("admitted K does not match n_qubits")
        omegas = np.array(
            [
                _float_field(_require_mapping(term, name="frequency term"), "omega")
                for term in frequency_terms
            ],
            dtype=np.float64,
        )
        requested = _require_mapping(
            manifest["requested_evolution"], name="requested_evolution"
        )
        rebuilt = QuantumControlBridge(
            n,
            trotter_order=_require_positive_integer(
                manifest["trotter_order"], name="trotter_order"
            ),
        ).build_quantum_compiler_manifest(
            knm,
            omegas,
            dt=_float_field(manifest, "dt"),
            requested_order=_int_field(requested, "trotter_order"),
            requested_steps=_int_field(requested, "steps"),
            requested_time=_float_field(requested, "time"),
        )
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise ValueError(
            f"manifest does not re-derive from its own inputs: {exc}"
        ) from exc
    _check_measurement(manifest, rebuilt)
    # Compare canonical bytes, not Python values, so 1 and true or 0 and 0.0
    # stay different, as they were when the whole digest was compared.
    if compiler_manifest_content_sha256(rebuilt) != compiler_manifest_content_sha256(
        manifest
    ):
        raise ValueError("manifest does not re-derive from its own inputs and program")
    return manifest


def _require_sha256(value: object, *, name: str) -> str:
    """Return a lowercase SHA-256 hex digest, else raise ``ValueError``."""
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _require_integer_field(mapping: dict[str, object], key: str) -> int:
    """Return a positive integer field from ``mapping``, else raise."""
    return _require_positive_integer(mapping.get(key), name=key)


def _validate_layer_assignments(
    layer_assignments: object,
    *,
    n_phases: int,
) -> list[list[int]]:
    """Return the validated qubit-to-layer assignments, else raise."""
    if not isinstance(layer_assignments, list):
        raise ValueError("layer_assignments must be a list of index groups")

    seen: set[int] = set()
    validated: list[list[int]] = []
    for group in layer_assignments:
        if not isinstance(group, list):
            raise ValueError("layer_assignments must contain list groups")
        validated_group: list[int] = []
        for index in group:
            if isinstance(index, bool) or not isinstance(index, Integral):
                raise ValueError("layer_assignments must contain integer indexes")
            parsed = int(index)
            if parsed < 0 or parsed >= n_phases:
                raise ValueError("layer_assignments index out of phase range")
            if parsed in seen:
                raise ValueError("layer_assignments must not repeat phase indexes")
            seen.add(parsed)
            validated_group.append(parsed)
        validated.append(validated_group)

    if len(seen) != n_phases:
        raise ValueError("layer_assignments must cover every phase index exactly once")

    return validated


def _validate_upde_state(state: object) -> tuple[list[LayerState], FloatArray]:
    """Return the validated UPDE state for the handoff, else raise."""
    if not isinstance(state, UPDEState):
        raise ValueError("state must be a UPDEState")

    if not isinstance(state.layers, list):
        raise ValueError("UPDEState.layers must be a list")

    for index, layer in enumerate(state.layers):
        if not isinstance(layer, LayerState):
            raise ValueError(f"UPDEState.layers[{index}] must be a LayerState")
        _require_finite_real(layer.R, name=f"UPDEState.layers[{index}].R")
        _require_finite_real(layer.psi, name=f"UPDEState.layers[{index}].psi")

    cross_layer_alignment = _finite_array(
        state.cross_layer_alignment,
        name="cross_layer_alignment",
    )
    if cross_layer_alignment.ndim != 2:
        raise ValueError("cross_layer_alignment must be a square matrix")
    if cross_layer_alignment.shape[0] != cross_layer_alignment.shape[1]:
        raise ValueError("cross_layer_alignment must be a square matrix")

    n_layers = len(state.layers)
    if cross_layer_alignment.shape != (n_layers, n_layers):
        raise ValueError("cross_layer_alignment shape must match number of layers")

    return state.layers, cross_layer_alignment


class QuantumControlBridge:
    """Adapter between scpn-quantum-control artifacts and phase-orchestrator types.

    The QuantumControlBridge enables the mapping of classical Kuramoto
    phase dynamics onto Quantum Hardware (isomorphic XY spin Hamiltonian).
    It supports Hamiltonian construction, Trotterized time evolution (Q-UPDE),
    and variational synchronization minimization.
    """

    def __init__(self, n_oscillators: int, trotter_order: int = 1):
        n_oscillators = _require_positive_integer(n_oscillators, name="n_oscillators")
        if isinstance(trotter_order, bool) or not isinstance(trotter_order, Integral):
            raise ValueError("trotter_order must be an integer >= 1")
        if trotter_order < 1:
            raise ValueError("trotter_order must be an integer >= 1")
        self._n: int = int(n_oscillators)
        self._trotter_order: int = int(trotter_order)

    def import_artifact(self, artifact_dict: dict[str, Any]) -> UPDEState:
        """Convert a scpn-quantum-control result dict into UPDEState.

        Parameters
        ----------
        artifact_dict : dict[str, Any]
            An scpn-quantum-control result dict.

        Returns
        -------
        UPDEState
            The UPDE state for the quantum result.

        Raises
        ------
        ValueError
            If the artifact dict is malformed.
        """
        artifact = _require_mapping(artifact_dict, name="artifact_dict")
        if "phases" not in artifact:
            raise ValueError("artifact_dict must include 'phases'")
        phases = _finite_array(artifact["phases"], name="phases")
        if phases.shape != (self._n,):
            raise ValueError(
                f"phases shape {phases.shape} does not match n_oscillators={self._n}"
            )
        phases = phases % TWO_PI
        fidelity = _require_fidelity(artifact.get("fidelity", 0.0), name="fidelity")

        layer_assignments = artifact.get("layer_assignments")
        if layer_assignments is None:
            mid = len(phases) // 2
            layer_assignments = [list(range(mid)), list(range(mid, len(phases)))]
        layer_assignments = _validate_layer_assignments(
            layer_assignments,
            n_phases=len(phases),
        )

        layers: list[LayerState] = []
        for group in layer_assignments:
            if len(group) == 0:
                layers.append(LayerState(R=0.0, psi=0.0))
                continue
            z = np.exp(1j * phases[group])
            order = z.mean()
            r_val = float(np.abs(order))
            psi_val = wrap_phase(float(np.angle(order)))
            layers.append(LayerState(R=r_val, psi=psi_val))

        n_layers = len(layers)
        cross = np.eye(n_layers, dtype=np.float64)
        regime = str(artifact.get("regime", "NOMINAL"))

        return UPDEState(
            layers=layers,
            cross_layer_alignment=cross,
            stability_proxy=fidelity,
            regime_id=regime,
        )

    def export_artifact(self, state: UPDEState) -> dict[str, Any]:
        """Convert UPDEState back to a dict compatible with scpn-quantum-control.

        Parameters
        ----------
        state : UPDEState
            The current UPDE state.

        Returns
        -------
        dict[str, Any]
            The scpn-quantum-control-compatible state dict.
        """
        layers, cross_layer_alignment = _validate_upde_state(state)
        fidelity = _require_fidelity(
            state.stability_proxy,
            name="state.stability_proxy",
        )
        return {
            "regime": state.regime_id,
            "fidelity": fidelity,
            "layers": [{"R": ls.R, "psi": ls.psi} for ls in layers],
            "cross_alignment": cross_layer_alignment.tolist(),
        }

    def import_knm(self, knm_array: FloatArray) -> CouplingState:
        """Wrap a coupling matrix from quantum calibration into CouplingState.

        Parameters
        ----------
        knm_array : FloatArray
            A coupling matrix from quantum calibration, shape ``(N, N)``.

        Returns
        -------
        CouplingState
            The coupling state wrapping the calibration matrix.

        Raises
        ------
        ValueError
            If the coupling matrix is invalid.
        """
        knm = _finite_array(knm_array, name="Knm")
        if knm.ndim != 2 or knm.shape[0] != knm.shape[1]:
            raise ValueError(f"Knm must be square, got shape {knm.shape}")
        if knm.shape != (self._n, self._n):
            raise ValueError(
                f"Knm shape {knm.shape} does not match n_oscillators={self._n}"
            )
        n = knm.shape[0]
        return CouplingState(
            knm=knm.copy(),
            alpha=np.zeros((n, n), dtype=np.float64),
            active_template="quantum_import",
        )

    def import_scpn_upde_edge(
        self, edge_payload: dict[str, object]
    ) -> dict[str, object]:
        """Import a QUANTUM ``knm.scpn-upde`` edge under a bounded scope.

        The accepted edge carries ``K_nm`` and ``omega`` arrays plus Trotter
        metadata. SPO recomputes the payload digests and its own deterministic
        compiler manifest. It does not permit QPU execution or actuation.

        Parameters
        ----------
        edge_payload : dict[str, object]
            A payload emitted by
            ``scpn_quantum_control.bridge.scpn_upde_edge``.

        Returns
        -------
        dict[str, object]
            Import evidence containing the coupling state and compiler manifest.
        """
        edge = _require_mapping(edge_payload, name="edge_payload")
        knm, omegas, dt, requested = self._validate_scpn_upde_edge(edge)
        coupling = self.import_knm(knm)
        manifest = self.build_quantum_compiler_manifest(
            knm,
            omegas,
            dt=dt,
            requested_order=_int_field(requested, "trotter_order"),
            requested_steps=_int_field(requested, "steps"),
            requested_time=_float_field(requested, "time"),
        )
        record: dict[str, object] = {
            "schema": "spo.quantum-control.scpn-upde-import.v1",
            "status": "accepted_computational_agreement",
            "accepted_schema": SCPN_UPDE_EDGE_SCHEMA,
            "scope_envelope": SCPN_UPDE_SCOPE_ENVELOPE,
            "edge_sha256": edge["edge_sha256"],
            "n_oscillators": self._n,
            "coupling_state": coupling,
            "compiler_manifest": manifest,
            "qpu_execution_permitted": False,
            "actuation_permitted": False,
        }
        canonical_record = {
            key: value
            for key, value in record.items()
            if key not in {"coupling_state", "compiler_manifest"}
        }
        record["import_sha256"] = _digest_mapping(canonical_record)
        return record

    def import_scpn_upde_edge_v2(
        self, edge_payload: dict[str, object]
    ) -> dict[str, object]:
        """Import a QUANTUM ``knm.scpn-upde`` edge as an authoritative v2 record.

        The input checks are those of :meth:`import_scpn_upde_edge`, whose v1
        record stays as released. The v2 record states what was established:
        ``status`` is ``input_admitted``, ``compiler_status`` repeats the nested
        compiler manifest's status (``single_step_inspection`` when the emitted
        program is not the requested evolution), and the import digest binds the
        compiler manifest's digest, so the compiler evidence cannot be swapped.

        Parameters
        ----------
        edge_payload : dict[str, object]
            A payload emitted by
            ``scpn_quantum_control.bridge.scpn_upde_edge``.

        Returns
        -------
        dict[str, object]
            The v2 import record; read it back with
            :func:`read_scpn_upde_import_v2`.

        Raises
        ------
        ValueError
            If the edge fails any input check of :meth:`import_scpn_upde_edge`.
        TypeError
            If the v1 import returns no ``CouplingState``.
        """
        admitted = self.import_scpn_upde_edge(edge_payload)
        manifest = _require_mapping(
            admitted["compiler_manifest"], name="compiler_manifest"
        )
        coupling = admitted["coupling_state"]
        if not isinstance(coupling, CouplingState):
            raise TypeError("import_scpn_upde_edge returned no CouplingState")
        record: dict[str, object] = {
            "schema": SCPN_UPDE_IMPORT_V2_SCHEMA,
            "status": "input_admitted",
            "compiler_status": manifest["status"],
            "accepted_schema": SCPN_UPDE_EDGE_SCHEMA,
            "scope_envelope": SCPN_UPDE_SCOPE_ENVELOPE,
            "edge_sha256": admitted["edge_sha256"],
            "n_oscillators": self._n,
            "compiler_manifest_sha256": manifest["manifest_sha256"],
            "coupling_knm": coupling.knm.tolist(),
            "coupling_state": coupling,
            "compiler_manifest": manifest,
            "qpu_execution_permitted": False,
            "actuation_permitted": False,
        }
        record["import_sha256"] = _digest_mapping(_import_v2_digest_body(record))
        return record

    def build_quantum_compiler_manifest(
        self,
        knm: FloatArray,
        omegas: FloatArray,
        *,
        dt: float,
        requested_order: int | None = None,
        requested_steps: int = 1,
        requested_time: float | None = None,
    ) -> dict[str, object]:
        """Return a deterministic OpenQASM handoff with parity evidence.

        The manifest is dependency-free review output for Qiskit/PennyLane
        simulator handoff. It does not execute on a QPU and does not permit
        live actuation.

        Parameters
        ----------
        knm : FloatArray
            Coupling matrix ``K_nm``, shape ``(N, N)``.
        omegas : FloatArray
            Natural frequencies in rad/s, shape ``(N,)``.
        dt : float
            Integration step size.
        requested_order : int or None
            The Trotter order the caller asks for, an integer >= 1. ``None``
            takes the bridge's own order.
        requested_steps : int
            The number of Trotter steps the caller asks for, an integer >= 1.
        requested_time : float or None
            The evolution time the caller asks for, finite and positive.
            ``None`` takes ``dt * requested_steps``.

        Returns
        -------
        dict[str, object]
            The deterministic OpenQASM handoff with parity evidence.

        Raises
        ------
        ValueError
            If an input is invalid, including a requested order or step count
            that is not an integer >= 1 (booleans and floats are refused) or a
            requested time that is not finite and positive.
        """
        knm_array, omega_array = self._validate_compiler_inputs(knm, omegas, dt=dt)
        order = (
            self._trotter_order
            if requested_order is None
            else _require_positive_integer(requested_order, name="requested_order")
        )
        steps = _require_positive_integer(requested_steps, name="requested_steps")
        time = (
            float(dt * steps)
            if requested_time is None
            else _require_positive_real(requested_time, name="requested_time")
        )
        frequency_terms: list[dict[str, object]] = [
            {
                "qubit": idx,
                "omega": float(omega_array[idx]),
                "angle": float(-2.0 * omega_array[idx] * dt),
            }
            for idx in range(self._n)
        ]
        coupling_terms = self._quantum_coupling_terms(knm_array, dt=dt)
        openqasm = self._render_openqasm(frequency_terms, coupling_terms)
        qasm_hash = sha256(openqasm.encode("utf-8")).hexdigest()
        parity = self._quantum_compiler_parity(
            omega_array,
            frequency_terms,
            knm_array,
            coupling_terms,
        )
        conformance = check_openqasm3(openqasm)
        parity["qasm_parse_ok"] = conformance.conformant
        parity.update(_operator_parity(openqasm, knm_array, omega_array, dt=dt))
        requested: dict[str, object] = {
            "trotter_order": order,
            "steps": steps,
            "time": time,
        }
        emitted: dict[str, object] = {"trotter_order": 1, "steps": 1, "time": float(dt)}
        manifest: dict[str, object] = {
            "manifest_kind": "quantum_compiler_manifest",
            "schema_version": 2,
            "hamiltonian_convention": HAMILTONIAN_CONVENTION,
            "emitted_trotter_order": 1,
            "requested_evolution": requested,
            "emitted_evolution": emitted,
            "status": _compiler_status(
                checks_passed=parity["max_abs_frequency_error"] == 0.0
                and parity["max_abs_coupling_error"] == 0.0
                and conformance.conformant
                and parity["operator_parity_passed"] is True,
                requested=requested,
                emitted=emitted,
                simulated=parity["operator_simulated"] is True,
            ),
            "target_backends": ["qiskit_openqasm3", "pennylane_qasm"],
            "n_qubits": self._n,
            "trotter_order": self._trotter_order,
            "dt": float(dt),
            "qpu_execution_permitted": False,
            "actuation_permitted": False,
            "frequency_terms": frequency_terms,
            "coupling_terms": coupling_terms,
            "openqasm": openqasm,
            "qasm_sha256": qasm_hash,
            "openqasm_conformance": conformance.to_audit_record(),
            "co_simulation_parity": parity,
            "operator_commands": [
                "review quantum_compiler_manifest.json",
                "run Qiskit or PennyLane simulator parity before QPU handoff",
            ],
        }
        manifest["manifest_sha256"] = _digest_mapping(manifest)
        return manifest

    def audit_qpu_target_readiness(
        self,
        manifest: dict[str, object],
        *,
        target_backend: str,
        provider: str,
        credentials_configured: bool = False,
        operator_approved: bool = False,
    ) -> dict[str, object]:
        """Return non-executing QPU target-readiness evidence.

        The audit validates that a quantum compiler manifest is suitable for a
        named target backend and records whether operator preconditions are in
        place. It never runs a simulator, submits a QPU job, or flips the
        manifest execution/actuation permissions.

        Parameters
        ----------
        manifest : dict[str, object]
            The compiler manifest to audit.
        target_backend : str
            Name of the target backend.
        provider : str
            Name of the hardware provider.
        credentials_configured : bool
            Whether provider credentials are configured.
        operator_approved : bool
            Whether a human operator approved the target.

        Returns
        -------
        dict[str, object]
            The non-executing QPU target-readiness evidence.

        Raises
        ------
        ValueError
            If the manifest or target details are invalid.
        """
        manifest_record = _require_mapping(manifest, name="manifest")
        target_backend = _require_non_empty_text(
            target_backend,
            name="target_backend",
        )
        provider = _require_non_empty_text(provider, name="provider")
        if not isinstance(credentials_configured, bool):
            raise ValueError("credentials_configured must be a boolean")
        if not isinstance(operator_approved, bool):
            raise ValueError("operator_approved must be a boolean")
        if manifest_record.get("manifest_kind") != "quantum_compiler_manifest":
            raise ValueError("manifest must be a quantum_compiler_manifest")

        target_backends = manifest_record.get("target_backends")
        if not isinstance(target_backends, list) or not all(
            isinstance(item, str) for item in target_backends
        ):
            raise ValueError("manifest target_backends must be a list of strings")
        if target_backend not in target_backends:
            raise ValueError("target_backend is not declared by manifest")
        rederived = _rederive_compiler_manifest(manifest_record)

        blocked_reasons: list[str] = []
        if rederived["status"] != "co_simulation_parity_passed":
            blocked_reasons.append("co_simulation_parity_not_passed")
        if not credentials_configured:
            blocked_reasons.append("credentials_not_configured")
        if not operator_approved:
            blocked_reasons.append("operator_approval_missing")

        manifest_sha = str(rederived["manifest_sha256"])
        record: dict[str, object] = {
            "schema": "scpn_quantum_target_readiness_v1",
            "provider": provider,
            "target_backend": target_backend,
            "manifest_sha256": manifest_sha,
            "status": "blocked" if blocked_reasons else "ready_not_executed",
            "blocked_reasons": blocked_reasons,
            "credentials_configured": credentials_configured,
            "operator_approved": operator_approved,
            "qpu_execution_permitted": False,
            "actuation_permitted": False,
            "operator_commands": [
                "review quantum_compiler_manifest.json",
                "run simulator parity outside SPO before target handoff",
                "submit QPU job only from an approved external operator workflow",
            ],
        }
        record["readiness_sha256"] = _digest_mapping(record)
        return record

    def build_hamiltonian(self, knm: FloatArray, omegas: FloatArray) -> object:
        """Build Kuramoto XY Hamiltonian as SparsePauliOp.

        Requires scpn-quantum-control.

        Parameters
        ----------
        knm : FloatArray
            Coupling matrix ``K_nm``, shape ``(N, N)``.
        omegas : FloatArray
            Natural frequencies in rad/s, shape ``(N,)``.

        Returns
        -------
        object
            The Kuramoto XY Hamiltonian as a SparsePauliOp.
        """
        knm, omegas = self._validate_knm_omegas(knm, omegas)
        from scpn_quantum_control.bridge.knm_hamiltonian import knm_to_hamiltonian

        return knm_to_hamiltonian(knm, omegas)

    def solve_q_upde(
        self,
        knm: FloatArray,
        omegas: FloatArray,
        t_max: float = 1.0,
        dt: float = 0.1,
        trotter_per_step: int = 5,
    ) -> dict[str, Any]:
        """Execute Trotterized quantum simulation of the phase network (Q-UPDE).

        This method maps the classical sin(delta theta) interaction to
        the XY spin exchange interaction (XX + YY) and natural frequencies
        to Z-axis magnetic fields.

        Requires scpn-quantum-control.

        Parameters
        ----------
        knm : FloatArray
            Coupling matrix ``K_nm``, shape ``(N, N)``.
        omegas : FloatArray
            Natural frequencies in rad/s, shape ``(N,)``.
        t_max : float
            Total simulation time.
        dt : float
            Integration step size.
        trotter_per_step : int
            Number of Trotter steps per outer step.

        Returns
        -------
        dict[str, Any]
            The Trotterised Q-UPDE simulation result.
        """
        t_max = _require_positive_real(t_max, name="t_max")
        dt = _require_positive_real(dt, name="dt")
        trotter_per_step = _require_positive_integer(
            trotter_per_step,
            name="trotter_per_step",
        )
        knm, omegas = self._validate_knm_omegas(knm, omegas)
        from scpn_quantum_control.phase.xy_kuramoto import QuantumKuramotoSolver

        solver = QuantumKuramotoSolver(
            n_oscillators=len(omegas),
            K_coupling=knm,
            omega_natural=omegas,
            trotter_order=self._trotter_order,
        )
        return cast(
            "dict[str, object]",
            solver.run(t_max=t_max, dt=dt, trotter_per_step=trotter_per_step),
        )

    def orchestrator_to_quantum(
        self,
        state: UPDEState,
        *,
        binding: dict[str, int] | None = None,
    ) -> FloatArray:
        """Convert orchestrator UPDEState to quantum phases through an explicit binding.

        The quantum binding specification names its orchestrator oscillator IDs,
        and the UPDE state carries layers, not those IDs. ``binding`` therefore
        maps every orchestrator oscillator ID of the specification to the index
        of the layer whose mean phase it takes. The binding must cover exactly
        the IDs the specification uses: the bridge checks this with the
        specification's own inverse mapping, so an ID the quantum side would
        otherwise fill with zero is refused here.

        Parameters
        ----------
        state : UPDEState
            The current UPDE state.
        binding : dict[str, int] or None
            Orchestrator oscillator ID to layer index. Required.

        Returns
        -------
        FloatArray
            The quantum phase array for the UPDE state.

        Raises
        ------
        ValueError
            If no binding is given, the binding is not a mapping, a key is not
            a non-empty string, a layer index is out of range, or the binding
            does not cover exactly the orchestrator oscillator IDs of the
            quantum specification.
        """
        payload = self.export_artifact(state)
        layers = payload["layers"]
        if binding is None:
            raise ValueError(
                "orchestrator_to_quantum needs an explicit binding of the quantum "
                "specification's orchestrator oscillator IDs to UPDE layers"
            )
        checked: dict[str, int] = {}
        for oscillator_id, layer in _require_mapping(binding, name="binding").items():
            _require_non_empty_text(oscillator_id, name="binding key")
            if (
                isinstance(layer, bool)
                or not isinstance(layer, int)
                or not 0 <= layer < len(layers)
            ):
                raise ValueError(
                    f"binding of {oscillator_id!r} names no layer of the state"
                )
            checked[oscillator_id] = layer
        orchestrator_to_quantum_phases = _quantum_phase_entry_point(
            "orchestrator_to_quantum_phases"
        )
        quantum_to_orchestrator_phases = _quantum_phase_entry_point(
            "quantum_to_orchestrator_phases"
        )

        phases = {
            oscillator_id: float(layers[layer]["psi"])
            for oscillator_id, layer in checked.items()
        }
        theta = np.asarray(orchestrator_to_quantum_phases(phases), dtype=np.float64)
        required = set(quantum_to_orchestrator_phases(theta.copy()))
        missing = sorted(required - set(checked))
        extra = sorted(set(checked) - required)
        if missing or extra:
            raise ValueError(
                "binding does not cover the quantum specification's oscillator IDs: "
                f"missing {missing}, not in the specification {extra}"
            )
        return theta

    def quantum_to_orchestrator(
        self,
        quantum_theta: FloatArray,
    ) -> dict[str, Any]:
        """Convert quantum phase array back to orchestrator-compatible dict.

        Parameters
        ----------
        quantum_theta : FloatArray
            Quantum phase array, shape ``(N,)``.

        Returns
        -------
        dict[str, Any]
            The orchestrator-compatible dict for the quantum phases.

        Raises
        ------
        ValueError
            If the quantum phase array is invalid.
        """
        theta = _finite_array(quantum_theta, name="quantum_theta")
        if theta.shape != (self._n,):
            raise ValueError(
                f"quantum_theta shape {theta.shape} does not match "
                f"n_oscillators={self._n}"
            )
        quantum_to_orchestrator_phases = _quantum_phase_entry_point(
            "quantum_to_orchestrator_phases"
        )

        return cast("dict[str, Any]", quantum_to_orchestrator_phases(theta.copy()))

    def _validate_compiler_inputs(
        self,
        knm: FloatArray,
        omegas: FloatArray,
        *,
        dt: float,
    ) -> tuple[FloatArray, FloatArray]:
        """Validate and normalise the quantum-compiler inputs, else raise.

        Every rotation angle is at most ``2 * dt`` times the largest magnitude
        in ``omegas`` and ``knm``; that bound must be finite, so no angle
        overflows to infinity.
        """
        knm_array, omega_array = self._validate_knm_omegas(knm, omegas)
        step = _require_positive_real(dt, name="dt")
        largest = max(
            (abs(float(value)) for value in (*omega_array.ravel(), *knm_array.ravel())),
            default=0.0,
        )
        if not np.isfinite(largest * (2.0 * step)):
            raise ValueError("omegas, knm and dt must give finite rotation angles")
        return knm_array, omega_array

    def _validate_knm_omegas(
        self,
        knm: FloatArray,
        omegas: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Return the validated coupling matrix and natural frequencies, else raise."""
        knm_array = _finite_array(knm, name="knm")
        omega_array = _finite_array(omegas, name="omegas")
        if knm_array.shape != (self._n, self._n):
            raise ValueError(
                f"knm shape {knm_array.shape} does not match n_oscillators={self._n}"
            )
        if omega_array.shape != (self._n,):
            raise ValueError(
                f"omegas shape {omega_array.shape} does not match "
                f"n_oscillators={self._n}"
            )
        return knm_array.copy(), omega_array.copy()

    def _validate_scpn_upde_edge(
        self,
        edge: dict[str, object],
    ) -> tuple[FloatArray, FloatArray, float, dict[str, object]]:
        """Validate a QUANTUM ``knm.scpn-upde`` edge for import."""
        if edge.get("schema") != SCPN_UPDE_EDGE_SCHEMA:
            raise ValueError("edge schema must be knm.scpn-upde.v1")
        if edge.get("producer") != "scpn-quantum-control":
            raise ValueError("edge producer must be scpn-quantum-control")
        if edge.get("consumer") != "scpn-phase-orchestrator":
            raise ValueError("edge consumer must be scpn-phase-orchestrator")
        if edge.get("scope_envelope") != SCPN_UPDE_SCOPE_ENVELOPE:
            raise ValueError("scope_envelope must be computational-agreement")

        permissions = _require_mapping(edge.get("permissions"), name="permissions")
        if permissions.get("qpu_execution_permitted") is not False:
            raise ValueError("qpu_execution_permitted must be false")
        if permissions.get("actuation_permitted") is not False:
            raise ValueError("actuation_permitted must be false")

        n_oscillators = _require_integer_field(edge, "n_oscillators")
        if n_oscillators != self._n:
            raise ValueError("edge n_oscillators does not match bridge")
        knm = _finite_array(edge.get("K_nm"), name="K_nm")
        omegas = _finite_array(edge.get("omega"), name="omega")
        if knm.shape != (self._n, self._n):
            raise ValueError("K_nm shape must match n_oscillators")
        if omegas.shape != (self._n,):
            raise ValueError("omega shape must match n_oscillators")

        trotter = _require_mapping(edge.get("trotter"), name="trotter")
        dt = _require_positive_real(trotter.get("dt"), name="trotter.dt")
        time = _require_positive_real(trotter.get("time"), name="trotter.time")
        steps = _require_integer_field(trotter, "steps")
        order = _require_integer_field(trotter, "order")

        digests = _require_mapping(edge.get("digests"), name="digests")
        expected_knm_digest = _numeric_digest(knm.tolist(), name="K_nm")
        expected_omega_digest = _numeric_digest(omegas.tolist(), name="omega")
        if _require_sha256(digests.get("K_nm_sha256"), name="K_nm_sha256") != (
            expected_knm_digest
        ):
            raise ValueError("K_nm_sha256 does not match K_nm")
        if _require_sha256(digests.get("omega_sha256"), name="omega_sha256") != (
            expected_omega_digest
        ):
            raise ValueError("omega_sha256 does not match omega")
        if _require_sha256(edge.get("edge_sha256"), name="edge_sha256") != (
            _edge_content_digest(edge)
        ):
            raise ValueError("edge_sha256 does not match payload")
        requested: dict[str, object] = {
            "trotter_order": order,
            "steps": steps,
            "time": time,
        }
        return knm.copy(), omegas.copy(), dt, requested

    def _quantum_coupling_terms(
        self,
        knm: FloatArray,
        *,
        dt: float,
    ) -> list[dict[str, object]]:
        """Return the Hamiltonian coupling terms from the coupling matrix."""
        terms: list[dict[str, object]] = []
        for source in range(self._n):
            for target in range(source + 1, self._n):
                forward = float(knm[source, target])
                reverse = float(knm[target, source])
                if forward == 0.0 and reverse == 0.0:
                    continue
                coupling = 0.5 * (forward + reverse)
                if coupling == 0.0:
                    continue
                angle = -2.0 * coupling * dt
                terms.append(
                    {
                        "source": source,
                        "target": target,
                        "forward_coupling": forward,
                        "reverse_coupling": reverse,
                        "symmetric_coupling": coupling,
                        "xx_angle": float(angle),
                        "yy_angle": float(angle),
                    }
                )
        return terms

    def _render_openqasm(
        self,
        frequency_terms: list[dict[str, object]],
        coupling_terms: list[dict[str, object]],
    ) -> str:
        """Render the quantum circuit as an OpenQASM program."""
        lines = [
            "OPENQASM 3.0;",
            'include "stdgates.inc";',
            f"qubit[{self._n}] q;",
        ]
        for term in frequency_terms:
            lines.append(f"rz({_qasm_float(term['angle'])}) q[{term['qubit']}];")
        for term in coupling_terms:
            source = _int_field(term, "source")
            target = _int_field(term, "target")
            lines.extend(_xx_block(source, target, _qasm_float(term["xx_angle"])))
            lines.extend(_yy_block(source, target, _qasm_float(term["yy_angle"])))
        return "\n".join(lines) + "\n"

    def _quantum_compiler_parity(
        self,
        omegas: FloatArray,
        frequency_terms: list[dict[str, object]],
        knm: FloatArray,
        coupling_terms: list[dict[str, object]],
    ) -> dict[str, object]:
        """Return the parity check between the compiled circuit and reference."""
        frequency_error = 0.0
        for term in frequency_terms:
            qubit = _int_field(term, "qubit")
            frequency_error = max(
                frequency_error,
                abs(_float_field(term, "omega") - float(omegas[qubit])),
            )
        coupling_error = 0.0
        for term in coupling_terms:
            source = _int_field(term, "source")
            target = _int_field(term, "target")
            expected = 0.5 * (float(knm[source, target]) + float(knm[target, source]))
            coupling_error = max(
                coupling_error,
                abs(_float_field(term, "symmetric_coupling") - expected),
            )
        return {
            "engine": "emitted_program_operator_check",
            "coefficient_engine": "deterministic_xy_term_reconstruction",
            "max_abs_frequency_error": frequency_error,
            "max_abs_coupling_error": coupling_error,
            "term_count": len(frequency_terms) + len(coupling_terms),
        }


def _xx_block(source: int, target: int, angle: str) -> list[str]:
    """Return exp(-i angle XX / 2) in stdgates: rz between CNOTs in the X basis."""
    return [
        f"h q[{source}];",
        f"h q[{target}];",
        f"cx q[{source}], q[{target}];",
        f"rz({angle}) q[{target}];",
        f"cx q[{source}], q[{target}];",
        f"h q[{source}];",
        f"h q[{target}];",
    ]


def _yy_block(source: int, target: int, angle: str) -> list[str]:
    """Return exp(-i angle YY / 2) in stdgates: the XX block conjugated by S."""
    return [
        f"sdg q[{source}];",
        f"sdg q[{target}];",
        *_xx_block(source, target, angle),
        f"s q[{source}];",
        f"s q[{target}];",
    ]


def _embed(n: int, factors: dict[int, ComplexArray]) -> ComplexArray:
    """Return the n-qubit operator of single-qubit factors (qubit 0 lowest)."""
    out: ComplexArray = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for qubit in reversed(range(n)):
        factor = factors.get(qubit, np.eye(2, dtype=np.complex128))
        out = np.asarray(np.kron(out, factor), dtype=np.complex128)
    return out


def _term_step(
    n: int, coefficient: float, paulis: dict[int, str], dt: float
) -> ComplexArray:
    """Return exp(-i h dt) for h = coefficient * P, P a Pauli string (P * P = I)."""
    pauli = _embed(n, {qubit: _PAULI[name] for qubit, name in paulis.items()})
    angle = coefficient * dt
    identity = np.eye(2**n, dtype=np.complex128)
    step: ComplexArray = np.asarray(
        np.cos(angle) * identity - 1j * np.sin(angle) * pauli, dtype=np.complex128
    )
    return step


def _reference_step(knm: FloatArray, omegas: FloatArray, dt: float) -> ComplexArray:
    """Return the first-order Trotter step of exp(-i H dt), from K and omega."""
    n = omegas.size
    unitary = np.eye(2**n, dtype=np.complex128)
    for qubit in range(n):
        unitary = _term_step(n, -float(omegas[qubit]), {qubit: "Z"}, dt) @ unitary
    for source in range(n):
        for target in range(source + 1, n):
            coupling = 0.5 * (float(knm[source, target]) + float(knm[target, source]))
            if coupling != 0.0:
                unitary = (
                    _term_step(n, -coupling, {source: "X", target: "X"}, dt) @ unitary
                )
                unitary = (
                    _term_step(n, -coupling, {source: "Y", target: "Y"}, dt) @ unitary
                )
    return unitary


def _expected_lines(
    knm: FloatArray, omegas: FloatArray, dt: float
) -> list[tuple[str, float | None, tuple[int, ...]]]:
    """Return (gate, angle, qubits) of every expected gate call, from K and omega."""
    n = omegas.size
    expected: list[tuple[str, float | None, tuple[int, ...]]] = [
        ("rz", -2.0 * float(omegas[qubit]) * dt, (qubit,)) for qubit in range(n)
    ]
    for source in range(n):
        for target in range(source + 1, n):
            coupling = 0.5 * (float(knm[source, target]) + float(knm[target, source]))
            if coupling == 0.0:
                continue
            angle = -2.0 * coupling * dt
            for line in (
                *_xx_block(source, target, "0.0"),
                *_yy_block(source, target, "0.0"),
            ):
                gate, _, qubits = _parse_gate_line(line)
                expected.append((gate, angle if gate == "rz" else None, qubits))
    return expected


def _parse_gate_line(line: str) -> tuple[str, float | None, tuple[int, ...]]:
    """Return (gate, angle, qubits) of one emitted gate call, else raise."""
    match = _GATE_LINE.match(line)
    if match is None:
        raise ValueError(f"unexpected OpenQASM gate line: {line!r}")
    qubits = (
        (int(match["a"]),) if match["b"] is None else (int(match["a"]), int(match["b"]))
    )
    angle = None if match["angle"] is None else float(match["angle"])
    return match["gate"], angle, qubits


def _program_unitary(lines: list[str], n: int) -> ComplexArray:
    """Return the unitary of the emitted gate calls, simulated gate by gate."""
    unitary = np.eye(2**n, dtype=np.complex128)
    projector_0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    projector_1 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    for line in lines:
        gate, angle, qubits = _parse_gate_line(line)
        if gate == "cx":
            control, target = qubits
            step = _embed(n, {control: projector_0}) + _embed(
                n, {control: projector_1, target: _PAULI["X"]}
            )
        elif gate == "rz":
            theta = 0.0 if angle is None else angle
            step = _embed(
                n, {qubits[0]: np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])}
            )
        else:
            step = _embed(n, {qubits[0]: _ONE_QUBIT_GATES[gate]})
        unitary = step @ unitary
    return unitary


def _operator_parity(
    openqasm: str, knm: FloatArray, omegas: FloatArray, *, dt: float
) -> dict[str, object]:
    """Check the emitted program against the Hamiltonian, not against its term list.

    Every gate call must match the expected skeleton, with each rotation angle
    equal to -2 * coefficient * dt. Registers of up to
    ``OPERATOR_PARITY_MAX_QUBITS`` qubits are also simulated and compared with
    the first-order Trotter step of exp(-i H dt) built from K and omega.
    """
    n = omegas.size
    lines = openqasm.strip().splitlines()[3:]
    expected = _expected_lines(knm, omegas, dt)
    angle_error = 0.0
    skeleton_ok = len(lines) == len(expected)
    if skeleton_ok:
        for line, (gate, angle, qubits) in zip(lines, expected, strict=True):
            try:
                emitted_gate, emitted_angle, emitted_qubits = _parse_gate_line(line)
            except ValueError:
                skeleton_ok = False
                break
            if (emitted_gate, emitted_qubits) != (gate, qubits) or (
                emitted_angle is None
            ) != (angle is None):
                skeleton_ok = False
                break
            if emitted_angle is not None and angle is not None:
                angle_error = max(angle_error, abs(emitted_angle - angle))
    operator_error: float | None = None
    if skeleton_ok and n <= OPERATOR_PARITY_MAX_QUBITS:
        emitted = _program_unitary(lines, n)
        reference = _reference_step(knm, omegas, dt)
        phase = np.angle(np.trace(reference.conj().T @ emitted))
        operator_error = float(
            np.linalg.norm(emitted - np.exp(1j * phase) * reference, 2)
        )
    passed = (
        skeleton_ok
        and angle_error <= ANGLE_PARITY_TOLERANCE
        and (operator_error is None or operator_error <= OPERATOR_PARITY_TOLERANCE)
    )
    return {
        "gate_skeleton_matches": skeleton_ok,
        "max_abs_angle_error": angle_error if skeleton_ok else None,
        "operator_error": operator_error,
        "operator_simulated": operator_error is not None,
        "operator_parity_passed": passed,
    }


def _qasm_float(value: object) -> str:
    """Return a value as the shortest OpenQASM float literal that round-trips."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("QASM angle must be numeric")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("QASM angle must be finite")
    return repr(number + 0.0)


def _compiler_status(
    *,
    checks_passed: bool,
    requested: dict[str, object],
    emitted: dict[str, object],
    simulated: bool,
) -> str:
    """Return the evidence level of a compiler manifest.

    ``co_simulation_parity_passed`` only when the emitted program is the requested
    evolution and its operator was simulated; ``structural_parity_passed`` when it
    is the requested evolution but too large to simulate; ``single_step_inspection``
    when the checks pass for the one emitted first-order step but the requested
    order, step count or total time differ from it (an explicit downgrade, never
    parity of the requested evolution).
    """
    if not checks_passed:
        return "co_simulation_parity_failed"
    if requested != emitted:
        return "single_step_inspection"
    if not simulated:
        return "structural_parity_passed"
    return "co_simulation_parity_passed"


def _int_field(mapping: dict[str, object], key: str) -> int:
    """Return a named integer field from a mapping, else raise."""
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    return value


def _float_field(mapping: dict[str, object], key: str) -> float:
    """Return a named float field from a mapping, else raise."""
    value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key} must be numeric")
    return float(value)
