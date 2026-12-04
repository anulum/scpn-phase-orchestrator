# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — import receipt envelope and historical reader profiles

"""Carry SPO import receipts as exact bytes under a versioned envelope.

Two different import record bodies share the schema ID
``spo.quantum-control.scpn-upde-import.v2``: the pre-matrix body issued by SPO
commit 2259488a and the matrix-bearing body issued from commit dae01750, which
adds ``coupling_knm``. Neither reader accepts the other's records. This module
names each body as a **reader profile** and links a receipt's exact bytes
through the envelope ``spo.quantum-control.import-receipt-envelope.v1``, so a
reader is selected by a declared profile and never guessed from shape.

:func:`receive_import_receipt` checks, cheapest first and before any
re-derivation, and refuses with a typed ``reason`` and ``subreason``:

1. ``envelope-bytes``: size, a byte-level nesting scan before any object is
   built, strict UTF-8, integer-only number tokens, no repeated members, the
   canonical form, and the closed envelope shape;
2. ``missing-custody``: receipt bytes absent, of the wrong length (checked
   before hashing) or of the wrong SHA-256;
3. ``unsupported-profile``: an unregistered profile, a mismatched inner schema,
   or an issuer that is not the profile's registered or running issuer;
4. ``receipt-bytes``: the receipt's nesting, syntax and, for the
   matrix-bearing profile, canonical bytes;
5. ``conflicting-shape-revision``: a body whose fields are not the selected
   profile's exact set, checked only after the profile is selected;
6. ``semantic-mismatch``: the profile's reader refuses, or the envelope's
   subject or source disagrees with the verified receipt.

A reading establishes **local consistency only**. Issuer authority (role,
signature or trusted catalogue) is never established here, and a reading never
grants current use, QPU execution or actuation. The manifest rebuild binds the
forward and reverse couplings of every pair whose symmetric average yields a
term; the diagonal of K and any pair whose average yields no term are bound only
by ``import_sha256``, which any holder can recompute. Authenticity of the whole K
needs the source edge:
:func:`verify_import_receipt_against_source` re-imports it and compares.

A receipt's portable form is its exact bytes. An ordinary JSON parse and
re-serialisation (for example in Node) changes number tokens, so such bytes no
longer match the envelope's length or digest and are refused.

The ceilings (4096-byte envelope, 65,536-byte receipt and source artifact,
nesting depth 16) are provisional, pending owner measurement, and belong to
these artifacts alone: the static request and the emitted program keep their
own.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import cast

import numpy as np

from scpn_phase_orchestrator import __version__
from scpn_phase_orchestrator.adapters import quantum_control_bridge as _bridge
from scpn_phase_orchestrator.adapters.quantum_control_bridge import (
    SCPN_UPDE_IMPORT_V2_SCHEMA,
    QuantumControlBridge,
    compiler_manifest_content_sha256,
    read_scpn_upde_import_v2,
    read_scpn_upde_import_v2_pre_matrix,
)
from scpn_phase_orchestrator.coupling.knm import CouplingState

__all__ = [
    "ENVELOPE_MAX_BYTES",
    "IMPORT_RECEIPT_ENVELOPE_SCHEMA",
    "MATRIX_BEARING_PROFILE",
    "MAX_NESTING_DEPTH",
    "PRE_MATRIX_PROFILE",
    "RECEIPT_MAX_BYTES",
    "SOURCE_MAX_BYTES",
    "ImportReceiptError",
    "ImportReceiptReading",
    "SourceReimport",
    "build_import_receipt_envelope",
    "receive_import_receipt",
    "running_installation",
    "verify_import_receipt_against_source",
]

IMPORT_RECEIPT_ENVELOPE_SCHEMA = "spo.quantum-control.import-receipt-envelope.v1"
PRE_MATRIX_PROFILE = "scpn-upde-import-v2-pre-matrix"
MATRIX_BEARING_PROFILE = "scpn-upde-import-v2-matrix-bearing"
ENVELOPE_MAX_BYTES = 4096
RECEIPT_MAX_BYTES = 65536
SOURCE_MAX_BYTES = 65536
MAX_NESTING_DEPTH = 16

_PACKAGE = "scpn-phase-orchestrator"
_MEDIA_TYPE = "application/json"
_EDGE_SCHEMA = "knm.scpn-upde.v1"
_HEX40 = re.compile(r"[0-9a-f]{40}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_PRINTABLE = re.compile(r"[\x20-\x7e]{1,512}")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,63}")


class ImportReceiptError(ValueError):
    """A refused envelope or receipt, with its typed ``reason`` and ``subreason``."""

    def __init__(self, reason: str, subreason: str | None = None) -> None:
        super().__init__(reason if subreason is None else f"{reason}: {subreason}")
        self.reason = reason
        self.subreason = subreason


class _LexicalError(ValueError):
    """Internal signal from the strict parser, carrying a subreason."""

    def __init__(self, subreason: str) -> None:
        super().__init__(subreason)
        self.subreason = subreason


@dataclass(frozen=True)
class _Profile:
    """A registered reader profile: one exact body and the reader that issued it."""

    profile_id: str
    body_keys: frozenset[str]
    issuers: frozenset[tuple[str, str]]
    running_issuer_allowed: bool
    canonical_bytes: bool
    reader: Callable[[dict[str, object]], dict[str, object]]


_PRE_MATRIX_KEYS = frozenset(
    {
        "schema",
        "status",
        "compiler_status",
        "accepted_schema",
        "scope_envelope",
        "edge_sha256",
        "n_oscillators",
        "compiler_manifest_sha256",
        "qpu_execution_permitted",
        "actuation_permitted",
        "compiler_manifest",
        "import_sha256",
    }
)

_PROFILES: Mapping[str, _Profile] = MappingProxyType(
    {
        PRE_MATRIX_PROFILE: _Profile(
            profile_id=PRE_MATRIX_PROFILE,
            body_keys=_PRE_MATRIX_KEYS,
            issuers=frozenset(
                {
                    (
                        "2259488a5627f6883448cbf377bcd1f06dc1836e",
                        "55e42fa292ecb9c7c048097b1344c7866df5b4c3e0e55ec409aaa647e8284bc2",
                    )
                }
            ),
            running_issuer_allowed=False,
            canonical_bytes=False,
            reader=read_scpn_upde_import_v2_pre_matrix,
        ),
        MATRIX_BEARING_PROFILE: _Profile(
            profile_id=MATRIX_BEARING_PROFILE,
            body_keys=_PRE_MATRIX_KEYS | {"coupling_knm"},
            issuers=frozenset(
                {
                    (
                        "dae01750300ec92af6691709f20eb72e570a3824",
                        "cde9b70283e6b9f8809152b790596822a7d81e48661a9880ebe78afcb038807a",
                    ),
                    (
                        "57c9bf5ce4ff3f9b17462395375015859e32a489",
                        "1a91390bb4e05c604903a66c311f8c8e895ff9df7c0d6b727fd13d6817dcf510",
                    ),
                }
            ),
            running_issuer_allowed=True,
            canonical_bytes=True,
            reader=read_scpn_upde_import_v2,
        ),
    }
)


def _sha256(data: bytes) -> str:
    """Return the SHA-256 hex digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _canonical(value: object) -> bytes:
    """Return the canonical ASCII bytes: sorted keys, no insignificant whitespace."""
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("ascii")


def _too_deep(data: bytes, limit: int) -> bool:
    """Return whether ``data`` nests arrays or objects deeper than ``limit``.

    The scan reads bytes only, skipping string contents and their escapes, so
    it runs before any object is built.
    """
    depth = 0
    in_string = False
    escaped = False
    for byte in data:
        if in_string:
            if escaped:
                escaped = False
            elif byte == 0x5C:
                escaped = True
            elif byte == 0x22:
                in_string = False
        elif byte == 0x22:
            in_string = True
        elif byte in (0x5B, 0x7B):
            depth += 1
            if depth > limit:
                return True
        elif byte in (0x5D, 0x7D):
            depth = max(0, depth - 1)
    return False


def _no_repeated_members(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build an object, refusing a member name that appears twice."""
    built: dict[str, object] = {}
    for key, value in pairs:
        if key in built:
            raise _LexicalError("syntax")
        built[key] = value
    return built


def _refuse_number(_token: str) -> object:
    """Refuse a fraction or exponent token where only integers are allowed."""
    raise _LexicalError("number-token")


def _refuse_constant(_token: str) -> object:
    """Refuse NaN and the infinities, which JSON does not define."""
    raise _LexicalError("syntax")


def _finite_number(token: str) -> object:
    """Parse a fraction or exponent token, refusing one that overflows binary64.

    ``json`` turns ``1e999`` into an infinity without calling the constant
    hook, so the check is made here, at parse time.
    """
    value = float(token)
    if not math.isfinite(value):
        raise _LexicalError("syntax")
    return value


def _strict_json(data: bytes, *, integer_only: bool) -> object:
    """Parse strict UTF-8 JSON: no byte-order mark, repeated members or constants."""
    try:
        text = data.decode("utf-8")
        if text.startswith("﻿"):
            raise _LexicalError("syntax")
        if integer_only:
            return json.loads(
                text,
                object_pairs_hook=_no_repeated_members,
                parse_constant=_refuse_constant,
                parse_float=_refuse_number,
            )
        return json.loads(
            text,
            object_pairs_hook=_no_repeated_members,
            parse_constant=_refuse_constant,
            parse_float=_finite_number,
        )
    except _LexicalError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise _LexicalError("syntax") from exc


def _is_int(value: object, low: int, high: int) -> bool:
    """Return whether ``value`` is an integer, not a boolean, within ``low..high``."""
    return (
        isinstance(value, int) and not isinstance(value, bool) and low <= value <= high
    )


def _matches(pattern: re.Pattern[str], value: object) -> bool:
    """Return whether ``value`` is a string the whole of which ``pattern`` matches."""
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _closed(value: object, keys: set[str]) -> dict[str, object] | None:
    """Return ``value`` as a mapping if it has exactly ``keys``, else ``None``."""
    if isinstance(value, dict) and set(value) == keys:
        return cast(dict[str, object], value)
    return None


def _receipt_descriptor_ok(value: object) -> bool:
    """Return whether ``value`` is ``{sha256, length, profile}`` within bounds."""
    entry = _closed(value, {"sha256", "length", "profile"})
    return (
        entry is not None
        and _matches(_HEX64, entry["sha256"])
        and _is_int(entry["length"], 0, RECEIPT_MAX_BYTES)
        and _matches(_TOKEN, entry["profile"])
    )


def _envelope_shape_ok(doc: object) -> bool:
    """Return whether ``doc`` has the closed envelope shape and constants."""
    top = _closed(
        doc,
        {
            "schema",
            "receipt",
            "issuer",
            "source",
            "subject",
            "lineage",
            "predecessor",
            "qpu_execution_permitted",
            "actuation_permitted",
        },
    )
    if top is None or top["schema"] != IMPORT_RECEIPT_ENVELOPE_SCHEMA:
        return False
    if top["qpu_execution_permitted"] is not False:
        return False
    if top["actuation_permitted"] is not False:
        return False
    receipt = _closed(
        top["receipt"], {"sha256", "length", "media_type", "inner_schema", "profile"}
    )
    issuer = _closed(
        top["issuer"], {"package", "version", "source_commit", "bridge_source_sha256"}
    )
    source = _closed(
        top["source"],
        {
            "edge_schema",
            "edge_sha256",
            "artifact_sha256",
            "artifact_length",
            "provenance",
        },
    )
    subject = _closed(
        top["subject"],
        {"import_sha256", "compiler_manifest_sha256", "compiler_status", "qasm_sha256"},
    )
    lineage = _closed(top["lineage"], {"kind", "projection_of"})
    if (
        receipt is None
        or issuer is None
        or source is None
        or subject is None
        or lineage is None
    ):
        return False
    return (
        _matches(_HEX64, receipt["sha256"])
        and _is_int(receipt["length"], 0, RECEIPT_MAX_BYTES)
        and receipt["media_type"] == _MEDIA_TYPE
        and _matches(_TOKEN, receipt["inner_schema"])
        and _matches(_TOKEN, receipt["profile"])
        and issuer["package"] == _PACKAGE
        and _matches(_TOKEN, issuer["version"])
        and _matches(_HEX40, issuer["source_commit"])
        and _matches(_HEX64, issuer["bridge_source_sha256"])
        and source["edge_schema"] == _EDGE_SCHEMA
        and _matches(_HEX64, source["edge_sha256"])
        and _matches(_HEX64, source["artifact_sha256"])
        and _is_int(source["artifact_length"], 0, SOURCE_MAX_BYTES)
        and _matches(_PRINTABLE, source["provenance"])
        and _matches(_HEX64, subject["import_sha256"])
        and _matches(_HEX64, subject["compiler_manifest_sha256"])
        and _matches(_TOKEN, subject["compiler_status"])
        and _matches(_HEX64, subject["qasm_sha256"])
        and _lineage_ok(lineage)
        and _predecessor_ok(top["predecessor"])
    )


def _lineage_ok(lineage: dict[str, object]) -> bool:
    """Return whether the lineage kind and its projection reference are well formed."""
    projection = lineage["projection_of"]
    if lineage["kind"] == "issued":
        return projection is None
    if lineage["kind"] != "offline-projection":
        return False
    if projection is None:
        return True
    entry = _closed(projection, {"sha256", "length"})
    return (
        entry is not None
        and _matches(_HEX64, entry["sha256"])
        and _is_int(entry["length"], 0, RECEIPT_MAX_BYTES)
    )


def _predecessor_ok(value: object) -> bool:
    """Return whether the predecessor is null or a well-formed annotation."""
    if value is None:
        return True
    entry = _closed(value, {"envelope_sha256", "receipt", "lineage_reference"})
    return (
        entry is not None
        and _matches(_HEX64, entry["envelope_sha256"])
        and _receipt_descriptor_ok(entry["receipt"])
        and _matches(_PRINTABLE, entry["lineage_reference"])
    )


def _freeze(value: object) -> object:
    """Return an immutable copy: mappings become read-only, recursively.

    Envelope sections and reader fields hold only mappings and scalars.
    """
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    return value


def _thaw(value: object) -> object:
    """Return new plain data from a frozen value: dicts and lists, never shared."""
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _numpy_blas() -> str:
    """Return NumPy's build BLAS as ``name version``, or ``unknown``."""
    config = getattr(np, "__config__", None)
    table = getattr(config, "CONFIG", None)
    if isinstance(table, dict):
        blas = table.get("Build Dependencies", {}).get("blas", {})
        if isinstance(blas, dict) and blas.get("name"):
            return f"{blas.get('name')} {blas.get('version', '')}".strip()
    return "unknown"


def running_installation() -> Mapping[str, str]:
    """Return the identity of the running installation, resolved at call time.

    Returns
    -------
    Mapping[str, str]
        ``package``, ``version`` (the imported package's own version, not
        possibly stale distribution metadata), the SHA-256 of the running
        bridge module's source, ``numpy``, NumPy's build ``blas``, the
        ``machine`` architecture and ``python``. The BLAS kernel chosen at
        run time is not recorded: the manifest content compared across hosts
        does not depend on it.
    """
    bridge_source = Path(_bridge.__file__).read_bytes()
    return MappingProxyType(
        {
            "package": _PACKAGE,
            "version": __version__,
            "bridge_source_sha256": _sha256(bridge_source),
            "numpy": np.__version__,
            "blas": _numpy_blas(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        }
    )


@dataclass(frozen=True)
class ImportReceiptReading:
    """What an admitted envelope and its receipt establish, immutable throughout.

    Attributes
    ----------
    envelope_sha256, receipt_sha256, receipt_length
        The envelope's and the raw receipt's identities.
    profile
        The reader profile that read the receipt.
    issuer_routing
        ``registered-historical`` or ``running-installation``: how the
        declared issuer matched. Neither establishes issuer authority.
    issuer, source, subject, lineage, predecessor
        The envelope's sections, read-only. ``predecessor`` is an annotation.
    statuses
        Independently attained statuses: ``local_consistency``,
        ``issuer_authority`` (never established here), ``source_reimport``
        and ``predecessor``.
    installation
        The running installation that read the receipt.
    established
        The profile reader's returned fields.
    n_oscillators, trotter_order
        The register size and the issuing bridge's Trotter order, from the
        verified receipt and its manifest.
    manifest_content_sha256
        The digest of the manifest's host-independent content (without its
        own digest and the host-measured operator error).
    coupling_knm
        For the matrix-bearing profile, the admitted K parsed from the accepted
        receipt bytes, as nested tuples; otherwise ``None``.
    """

    envelope_sha256: str
    receipt_sha256: str
    receipt_length: int
    profile: str
    issuer_routing: str
    issuer: Mapping[str, object]
    source: Mapping[str, object]
    subject: Mapping[str, object]
    lineage: Mapping[str, object]
    predecessor: Mapping[str, object] | None
    statuses: Mapping[str, str]
    installation: Mapping[str, str]
    established: Mapping[str, object]
    n_oscillators: int
    trotter_order: int
    manifest_content_sha256: str
    coupling_knm: tuple[tuple[float, ...], ...] | None
    qpu_execution_permitted: bool = False
    actuation_permitted: bool = False

    def coupling_state(self) -> CouplingState | None:
        """Return a new ``CouplingState`` rehydrated from the accepted K, if any.

        Returns
        -------
        CouplingState or None
            A fresh state on every call (zero ``alpha``, template
            ``quantum_import``), or ``None`` for the pre-matrix profile.
        """
        if self.coupling_knm is None:
            return None
        knm = np.array(self.coupling_knm, dtype=np.float64)
        n = knm.shape[0]
        return CouplingState(
            knm=knm,
            alpha=np.zeros((n, n), dtype=np.float64),
            active_template="quantum_import",
        )

    def to_dict(self) -> dict[str, object]:
        """Return the reading as new plain data, detached from it.

        Returns
        -------
        dict[str, object]
            Every field, with mappings and tuples rebuilt as dicts and lists.
        """
        return {
            "envelope_sha256": self.envelope_sha256,
            "receipt_sha256": self.receipt_sha256,
            "receipt_length": self.receipt_length,
            "profile": self.profile,
            "issuer_routing": self.issuer_routing,
            "issuer": _thaw(self.issuer),
            "source": _thaw(self.source),
            "subject": _thaw(self.subject),
            "lineage": _thaw(self.lineage),
            "predecessor": _thaw(self.predecessor),
            "statuses": _thaw(self.statuses),
            "installation": _thaw(self.installation),
            "established": _thaw(self.established),
            "n_oscillators": self.n_oscillators,
            "trotter_order": self.trotter_order,
            "manifest_content_sha256": self.manifest_content_sha256,
            "coupling_knm": _thaw(self.coupling_knm),
            "qpu_execution_permitted": False,
            "actuation_permitted": False,
        }


def _read_envelope(envelope: object) -> tuple[bytes, dict[str, object]]:
    """Return the envelope bytes and document, else refuse with ``envelope-bytes``."""
    if not isinstance(envelope, (bytes, bytearray)):
        raise ImportReceiptError("envelope-bytes", "syntax")
    if len(envelope) > ENVELOPE_MAX_BYTES:
        raise ImportReceiptError("envelope-bytes", "over-budget")
    data = bytes(envelope)
    if _too_deep(data, MAX_NESTING_DEPTH):
        raise ImportReceiptError("envelope-bytes", "too-deep")
    try:
        doc = _strict_json(data, integer_only=True)
        canonical = _canonical(doc)
    except _LexicalError as exc:
        raise ImportReceiptError("envelope-bytes", exc.subreason) from exc
    if canonical != data:
        raise ImportReceiptError("envelope-bytes", "non-canonical")
    if not _envelope_shape_ok(doc):
        raise ImportReceiptError("envelope-bytes", "shape")
    return data, cast(dict[str, object], doc)


def _select_profile(
    doc: dict[str, object], installation: Mapping[str, str]
) -> tuple[_Profile, str]:
    """Return the declared profile and how its issuer matched, else refuse."""
    receipt = cast(dict[str, object], doc["receipt"])
    issuer = cast(dict[str, object], doc["issuer"])
    profile = _PROFILES.get(str(receipt["profile"]))
    if profile is None:
        raise ImportReceiptError("unsupported-profile", "unknown-profile")
    if receipt["inner_schema"] != SCPN_UPDE_IMPORT_V2_SCHEMA:
        raise ImportReceiptError("unsupported-profile", "schema-mismatch")
    routing = (str(issuer["source_commit"]), str(issuer["bridge_source_sha256"]))
    if routing in profile.issuers:
        return profile, "registered-historical"
    if (
        profile.running_issuer_allowed
        and routing[1] == installation["bridge_source_sha256"]
        and issuer["version"] == installation["version"]
    ):
        return profile, "running-installation"
    raise ImportReceiptError("unsupported-profile", "wrong-issuer")


def _read_receipt(
    data: bytes, profile: _Profile
) -> tuple[dict[str, object], dict[str, object]]:
    """Return the profile reader's fields and the parsed record, else refuse.

    The order is the intake's: nesting and syntax, then (for a canonical
    profile) the canonical bytes, then the profile's exact fields, then the
    profile's own reader.
    """
    if _too_deep(data, MAX_NESTING_DEPTH):
        raise ImportReceiptError("receipt-bytes", "too-deep")
    try:
        record = _strict_json(data, integer_only=False)
        canonical = _canonical(record)
    except _LexicalError as exc:
        raise ImportReceiptError("receipt-bytes", exc.subreason) from exc
    if profile.canonical_bytes and canonical != data:
        raise ImportReceiptError("receipt-bytes", "non-canonical")
    if not isinstance(record, dict) or set(record) != profile.body_keys:
        raise ImportReceiptError("conflicting-shape-revision")
    body = cast(dict[str, object], record)
    try:
        established = profile.reader(body)
    except ValueError as exc:
        raise ImportReceiptError("semantic-mismatch", "reader-refused") from exc
    return established, body


def receive_import_receipt(
    envelope: object, receipt: object | None
) -> ImportReceiptReading:
    """Verify an import receipt envelope and its exact receipt bytes.

    Parameters
    ----------
    envelope : object
        The envelope bytes as received; anything else is refused.
    receipt : object or None
        The receipt bytes the envelope links, or ``None`` when they are absent.

    Returns
    -------
    ImportReceiptReading
        What the receipt establishes, with ``local_consistency`` verified,
        ``issuer_authority`` not established and ``source_reimport`` not
        attempted. Both permissions stay false.

    Raises
    ------
    ImportReceiptError
        With the typed ``reason`` and ``subreason`` of the first failed check,
        in the order the module describes.
    """
    data, doc = _read_envelope(envelope)
    descriptor = cast(dict[str, object], doc["receipt"])
    if receipt is None:
        raise ImportReceiptError("missing-custody", "absent")
    if not isinstance(receipt, (bytes, bytearray)):
        raise ImportReceiptError("missing-custody", "absent")
    if len(receipt) != descriptor["length"]:
        raise ImportReceiptError("missing-custody", "wrong-length")
    receipt_bytes = bytes(receipt)
    if _sha256(receipt_bytes) != descriptor["sha256"]:
        raise ImportReceiptError("missing-custody", "wrong-digest")
    installation = running_installation()
    profile, routing = _select_profile(doc, installation)
    established, record = _read_receipt(receipt_bytes, profile)
    manifest = cast(dict[str, object], record["compiler_manifest"])
    subject = cast(dict[str, object], doc["subject"])
    source = cast(dict[str, object], doc["source"])
    if (
        subject["import_sha256"] != record["import_sha256"]
        or subject["compiler_manifest_sha256"] != record["compiler_manifest_sha256"]
        or subject["compiler_status"] != record["compiler_status"]
        or subject["qasm_sha256"] != manifest.get("qasm_sha256")
    ):
        raise ImportReceiptError("semantic-mismatch", "subject-mismatch")
    if source["edge_sha256"] != record["edge_sha256"]:
        raise ImportReceiptError("semantic-mismatch", "source-mismatch")
    knm = record.get("coupling_knm")
    coupling = (
        tuple(tuple(float(v) for v in cast(list[float], row)) for row in knm)
        if isinstance(knm, list)
        else None
    )
    established.pop("coupling_state", None)
    return ImportReceiptReading(
        envelope_sha256=_sha256(data),
        receipt_sha256=_sha256(receipt_bytes),
        receipt_length=len(receipt_bytes),
        profile=profile.profile_id,
        issuer_routing=routing,
        issuer=cast(Mapping[str, object], _freeze(doc["issuer"])),
        source=cast(Mapping[str, object], _freeze(doc["source"])),
        subject=cast(Mapping[str, object], _freeze(doc["subject"])),
        lineage=cast(Mapping[str, object], _freeze(doc["lineage"])),
        predecessor=cast(Mapping[str, object] | None, _freeze(doc["predecessor"])),
        statuses=MappingProxyType(
            {
                "local_consistency": "verified",
                "issuer_authority": "not-established",
                "source_reimport": "not-attempted",
                "predecessor": "annotation-only"
                if doc["predecessor"] is not None
                else "none",
            }
        ),
        installation=installation,
        established=cast(Mapping[str, object], _freeze(established)),
        n_oscillators=cast(int, record["n_oscillators"]),
        trotter_order=cast(int, manifest["trotter_order"]),
        manifest_content_sha256=compiler_manifest_content_sha256(manifest),
        coupling_knm=coupling,
    )


def build_import_receipt_envelope(
    receipt: object,
    *,
    profile: str,
    source_artifact: object,
    provenance: str,
    source_commit: str,
    bridge_source_sha256: str | None = None,
    issuer_version: str | None = None,
    lineage_kind: str = "issued",
    projection_of: Mapping[str, object] | None = None,
    predecessor: Mapping[str, object] | None = None,
) -> bytes:
    """Return the canonical envelope bytes for a receipt, after reading it.

    The receipt is read with the named profile's reader first, and the
    envelope's subject is taken from the verified receipt. The issuer is the
    running installation unless ``bridge_source_sha256`` names a registered
    historical issuer; the result must pass :func:`receive_import_receipt`.

    Parameters
    ----------
    receipt : object
        The exact receipt bytes; any other type is refused.
    profile : str
        The reader profile ID.
    source_artifact : object
        The exact bytes of the source edge the receipt was imported from; any
        other type is refused.
    provenance : str
        A printable reference to the resolved source artifact and its authority.
    source_commit : str
        The issuer's source commit, a routing identity.
    bridge_source_sha256 : str or None
        The issuer's bridge source digest; the running installation's when
        omitted.
    issuer_version : str or None
        The issuer's package version; the running installation's when
        omitted. Give it with a historical issuer.
    lineage_kind : str
        ``issued`` or ``offline-projection``.
    projection_of : Mapping[str, object] or None
        For an offline projection, the producing record's ``{sha256, length}``.
    predecessor : Mapping[str, object] or None
        The receipt this one supersedes, as an annotation.

    Returns
    -------
    bytes
        The canonical envelope bytes.

    Raises
    ------
    ImportReceiptError
        If the receipt does not read under the profile, or the envelope it
        would produce does not verify.
    """
    selected = _PROFILES.get(profile)
    if selected is None:
        raise ImportReceiptError("unsupported-profile", "unknown-profile")
    if not isinstance(receipt, (bytes, bytearray)):
        raise ImportReceiptError("missing-custody", "absent")
    if len(receipt) > RECEIPT_MAX_BYTES:
        raise ImportReceiptError("receipt-bytes", "over-budget")
    receipt = bytes(receipt)
    if not isinstance(source_artifact, (bytes, bytearray)):
        raise ImportReceiptError("envelope-bytes", "shape")
    if len(source_artifact) > SOURCE_MAX_BYTES:
        raise ImportReceiptError("envelope-bytes", "shape")
    source = bytes(source_artifact)
    _, record = _read_receipt(receipt, selected)
    manifest = cast(dict[str, object], record["compiler_manifest"])
    document = {
        "schema": IMPORT_RECEIPT_ENVELOPE_SCHEMA,
        "receipt": {
            "sha256": _sha256(bytes(receipt)),
            "length": len(receipt),
            "media_type": _MEDIA_TYPE,
            "inner_schema": SCPN_UPDE_IMPORT_V2_SCHEMA,
            "profile": profile,
        },
        "issuer": {
            "package": _PACKAGE,
            "version": issuer_version or running_installation()["version"],
            "source_commit": source_commit,
            "bridge_source_sha256": bridge_source_sha256
            or running_installation()["bridge_source_sha256"],
        },
        "source": {
            "edge_schema": _EDGE_SCHEMA,
            "edge_sha256": record["edge_sha256"],
            "artifact_sha256": _sha256(source),
            "artifact_length": len(source),
            "provenance": provenance,
        },
        "subject": {
            "import_sha256": record["import_sha256"],
            "compiler_manifest_sha256": record["compiler_manifest_sha256"],
            "compiler_status": record["compiler_status"],
            "qasm_sha256": manifest.get("qasm_sha256"),
        },
        "lineage": {
            "kind": lineage_kind,
            "projection_of": None if projection_of is None else dict(projection_of),
        },
        "predecessor": None if predecessor is None else _thaw(predecessor),
        "qpu_execution_permitted": False,
        "actuation_permitted": False,
    }
    try:
        data = _canonical(document)
    except (TypeError, ValueError) as exc:
        raise ImportReceiptError("envelope-bytes", "shape") from exc
    receive_import_receipt(data, receipt)
    return data


@dataclass(frozen=True)
class SourceReimport:
    """The outcome of re-importing a receipt's source edge.

    Attributes
    ----------
    status
        ``verified``, ``refused``, ``source-missing`` or
        ``unqualified-installation``.
    subreason
        For ``refused``: ``not-bytes``, ``over-budget``, ``too-deep``,
        ``wrong-length``, ``wrong-digest``, ``unsupported-profile``,
        ``edge-mismatch`` or ``reimport-mismatch``.
    installation
        The running installation that re-imported the edge.
    """

    status: str
    subreason: str | None
    installation: Mapping[str, str]


#: Numerical assumptions a re-import must share with the issuing installation.
_QUALIFIED_NUMPY_MAJOR = "2"


def verify_import_receipt_against_source(
    reading: ImportReceiptReading, source_artifact: object
) -> SourceReimport:
    """Re-import a receipt's source edge and compare it with the receipt.

    The source artifact must be bytes matching the envelope's raw identity
    (length, then SHA-256) and its canonical edge identity, within its own
    ceilings (65,536 bytes and nesting depth 16, checked before hashing or
    decoding), and the reading's profile must be a registered one. The edge is
    then re-imported by the running installation, which must share the
    issuer's numerical profile (NumPy major version). The re-import must agree
    with the receipt on the manifest's host-independent content (see
    ``compiler_manifest_content_sha256``), the edge digest, the register size
    and the compiler status; a matrix-bearing receipt must also carry exactly
    the re-imported ``coupling_knm``, which binds the diagonal and any pair
    whose average yields no term, parts of K the manifest rebuild cannot see.
    ``import_sha256`` is not compared: it covers the host-measured operator
    error, and it is verified against the stored bytes at intake.

    Parameters
    ----------
    reading : ImportReceiptReading
        A reading from :func:`receive_import_receipt`.
    source_artifact : object
        The exact source edge bytes, or ``None`` when they are missing; any
        other type is refused as ``not-bytes``.

    Returns
    -------
    SourceReimport
        The outcome; ``verified`` only when every check holds.
    """
    installation = running_installation()

    def refused(subreason: str) -> SourceReimport:
        return SourceReimport("refused", subreason, installation)

    if source_artifact is None:
        return SourceReimport("source-missing", None, installation)
    if not isinstance(source_artifact, (bytes, bytearray)):
        return refused("not-bytes")
    if len(source_artifact) > SOURCE_MAX_BYTES:
        return refused("over-budget")
    data = bytes(source_artifact)
    if _too_deep(data, MAX_NESTING_DEPTH):
        return refused("too-deep")
    if len(data) != reading.source["artifact_length"]:
        return refused("wrong-length")
    if _sha256(data) != reading.source["artifact_sha256"]:
        return refused("wrong-digest")
    if reading.profile not in _PROFILES:
        return refused("unsupported-profile")
    if installation["numpy"].split(".")[0] != _QUALIFIED_NUMPY_MAJOR:
        return SourceReimport("unqualified-installation", None, installation)
    try:
        edge = _strict_json(data, integer_only=False)
    except _LexicalError:
        return refused("edge-mismatch")
    if (
        not isinstance(edge, dict)
        or edge.get("edge_sha256") != reading.source["edge_sha256"]
    ):
        return refused("edge-mismatch")
    try:
        bridge = QuantumControlBridge(reading.n_oscillators, reading.trotter_order)
        reimported = bridge.import_scpn_upde_edge_v2(cast(dict[str, object], edge))
    except (TypeError, ValueError):
        return refused("edge-mismatch")
    manifest = cast(dict[str, object], reimported["compiler_manifest"])
    same = (
        compiler_manifest_content_sha256(manifest) == reading.manifest_content_sha256
        and reimported["edge_sha256"] == reading.source["edge_sha256"]
        and reimported["n_oscillators"] == reading.n_oscillators
        and reimported["compiler_status"] == reading.subject["compiler_status"]
    )
    if reading.profile == MATRIX_BEARING_PROFILE:
        same = (
            same
            and reading.coupling_knm is not None
            and reimported["coupling_knm"] == _thaw(reading.coupling_knm)
        )
    if not same:
        return refused("reimport-mismatch")
    return SourceReimport("verified", None, installation)
