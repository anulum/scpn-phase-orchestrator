# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Deterministic replay engine

"""Replay and integrity verification for SPO audit logs.

The replay engine reconstructs UPDE or Stuart-Landau state from audit JSONL,
checks hash-chain and optional HMAC integrity, and reruns chained state
transitions against logged next-step phases. Malformed headers, unsupported
methods, invalid signatures, and non-replayable records fail closed instead of
silently accepting unverifiable provenance.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np

from scpn_phase_orchestrator._json_input import decode_json
from scpn_phase_orchestrator.runtime.audit_signing import (
    SIGNATURE_ALGORITHM,
    audit_verification_keys,
)
from scpn_phase_orchestrator.upde.engine import UPDEEngine
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState
from scpn_phase_orchestrator.upde.stuart_landau import StuartLandauEngine

_log = logging.getLogger(__name__)

__all__ = ["ReplayEngine"]

_AUDIT_SCHEMA_VERSION = 1
_ZERO_HASH = "0" * 64
_ENGINE_METHODS = frozenset(("euler", "rk4", "rk45"))
_UPDE_REPLAY_FIELDS = frozenset(("phases", "omegas", "knm", "alpha"))
_SL_REPLAY_FIELDS = frozenset(("phases", "omegas", "knm", "alpha"))


def _reject_json_constant(value: str) -> None:
    """Raise if the JSON value is a forbidden constant."""
    raise ValueError(f"non-finite JSON constant {value!r} is not allowed")


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, Any]:
    """Return a JSON object with unique keys, else raise."""
    record: dict[str, Any] = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"duplicate JSON object key is not allowed: {key!r}")
        record[key] = value
    return record


def _parse_audit_json(line: str) -> dict[str, Any]:
    """Parse an audit JSON record, else raise."""
    try:
        decoded = decode_json(
            line,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
    except json.JSONDecodeError:
        raise
    except ValueError as exc:
        raise ValueError("audit replay JSON must be canonical finite JSON") from exc
    if not isinstance(decoded, dict):
        raise ValueError("audit replay JSON line must be an object")
    return decoded


def _canonical_audit_json(entry: dict[str, Any]) -> str:
    """Return the canonical JSON encoding of an audit record."""
    try:
        return json.dumps(
            entry,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except ValueError as exc:
        raise ValueError(
            "audit replay JSON must contain only finite JSON numbers"
        ) from exc


def _layer_records(step_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the per-layer records from a step entry."""
    layers = step_data.get("layers", [])
    if not isinstance(layers, list):
        return []
    return [layer for layer in layers if isinstance(layer, dict)]


def _numeric_value(value: object) -> float:
    """Return a named numeric field from a mapping, else raise."""
    if isinstance(value, Real) and not isinstance(value, bool):
        parsed = float(value)
        if isfinite(parsed):
            return parsed
    return 0.0


def _required_header_value(header: dict[str, Any], field: str) -> object:
    """Return a required header field, else raise."""
    if field not in header:
        raise ValueError(f"audit header missing {field}")
    return header[field]


def _required_header_int(header: dict[str, Any], field: str) -> int:
    """Return a required integer header field, else raise."""
    value = _required_header_value(header, field)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    raise ValueError(f"audit header {field} must be a positive integer")


def _required_header_float(header: dict[str, Any], field: str) -> float:
    """Return a required float header field, else raise."""
    value = _required_header_value(header, field)
    parsed = _numeric_value(value)
    if parsed > 0.0:
        return parsed
    raise ValueError(f"audit header {field} must be a positive finite number")


def _header_method(header: dict[str, Any]) -> str:
    """Return the integration method from the audit header."""
    value = header.get("method", "euler")
    if isinstance(value, str) and value in _ENGINE_METHODS:
        return value
    allowed = ", ".join(sorted(_ENGINE_METHODS))
    raise ValueError(f"audit header method must be one of: {allowed}")


def _header_amplitude_mode(header: dict[str, Any]) -> bool:
    """Return the amplitude mode from the audit header."""
    value = header.get("amplitude_mode", False)
    if isinstance(value, bool):
        return value
    raise ValueError("audit header amplitude_mode must be a boolean")


def _has_fields(entry: dict[str, Any], fields: frozenset[str]) -> bool:
    """Return whether a mapping has all the required fields."""
    return all(field in entry for field in fields)


class ReplayEngine:
    """Replay and verify determinism of JSONL audit logs."""

    def __init__(self, log_path: str | Path):
        self._log_path = Path(log_path)

    def load(self) -> list[dict[str, Any]]:
        """Read and parse all JSONL entries from the audit log file.

        Returns
        -------
        list[dict[str, Any]]
            Read and parse all JSONL entries from the audit log file.
        """
        entries = []
        with self._log_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    entries.append(_parse_audit_json(line))
        return entries

    def replay_step(self, step_data: dict[str, Any]) -> UPDEState:
        """Reconstruct UPDEState from a log entry.

        Parameters
        ----------
        step_data : dict[str, Any]
            A single audit-log entry to reconstruct.

        Returns
        -------
        UPDEState
            The reconstructed UPDE state.
        """
        layers = [
            LayerState(
                R=_numeric_value(ld.get("R", 0.0)),
                psi=_numeric_value(ld.get("psi", 0.0)),
            )
            for ld in _layer_records(step_data)
        ]
        return UPDEState(
            layers=layers,
            cross_layer_alignment=np.zeros((len(layers), len(layers))),
            stability_proxy=_numeric_value(step_data.get("stability", 0.0)),
            regime_id=step_data.get("regime", "unknown"),
        )

    def load_header(self, entries: list[dict[str, Any]]) -> dict[str, Any] | None:
        """Extract the header record (engine config) if present.

        Parameters
        ----------
        entries : list[dict[str, Any]]
            Audit-log entries to operate on.

        Returns
        -------
        dict[str, Any] | None
            The header record, or ``None`` if absent.
        """
        for entry in entries:
            if entry.get("header"):
                return entry
        return None

    def step_entries(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filter to entries with full UPDE state (replayable).

        Parameters
        ----------
        entries : list[dict[str, Any]]
            Audit-log entries to operate on.

        Returns
        -------
        list[dict[str, Any]]
            The replayable entries with full UPDE state.
        """
        return [e for e in entries if "phases" in e]

    def build_engine(self, header: dict[str, Any]) -> UPDEEngine | StuartLandauEngine:
        """Construct engine from header (UPDE or Stuart-Landau).

        Parameters
        ----------
        header : dict[str, Any]
            The audit header record (engine config).

        Returns
        -------
        UPDEEngine | StuartLandauEngine
            The engine reconstructed from the header.
        """
        n_oscillators = _required_header_int(header, "n_oscillators")
        dt = _required_header_float(header, "dt")
        method = _header_method(header)
        if _header_amplitude_mode(header):
            return StuartLandauEngine(
                n_oscillators=n_oscillators,
                dt=dt,
                method=method,
            )
        return UPDEEngine(
            n_oscillators=n_oscillators,
            dt=dt,
            method=method,
        )

    def verify_determinism_chained(
        self,
        engine: UPDEEngine,
        entries: list[dict[str, Any]],
        atol: float = 1e-6,
    ) -> tuple[bool, int]:
        """Chained multi-step replay: output of step N must match input of step N+1.

        Returns (passed, n_verified).

        Parameters
        ----------
        engine : UPDEEngine
            The engine used to replay logged steps.
        entries : list[dict[str, Any]]
            Audit-log entries to operate on.
        atol : float
            Absolute comparison tolerance.

        Returns
        -------
        tuple[bool, int]
            A ``(passed, n_verified)`` pair.
        """
        replayable = self.step_entries(entries)
        if len(replayable) < 2:
            return True, 0

        verified = 0
        for i in range(len(replayable) - 1):
            curr = replayable[i]
            nxt = replayable[i + 1]
            if not _has_fields(curr, _UPDE_REPLAY_FIELDS) or "phases" not in nxt:
                return False, verified
            try:
                phases = np.asarray(curr["phases"])
                omegas = np.asarray(curr["omegas"])
                knm_arr = np.asarray(curr["knm"])
                alpha_arr = np.asarray(curr["alpha"])
                zeta = curr.get("zeta", 0.0)
                psi_drive = curr.get("psi_drive", 0.0)

                computed = engine.step(
                    phases, omegas, knm_arr, zeta, psi_drive, alpha_arr
                )
                logged_next = np.asarray(nxt["phases"])
            except (TypeError, ValueError):
                return False, verified

            if not np.allclose(computed, logged_next, atol=atol):
                return False, verified
            verified += 1

        return True, verified

    @staticmethod
    def verify_integrity(entries: list[dict[str, Any]]) -> tuple[bool, int]:
        """Verify the SHA256 hash chain of audit log entries.

        Returns (all_valid, n_verified).  Legacy logs without ``_hash``
        fields return (True, 0) unless ``SPO_AUDIT_KEY`` is configured.
        Unhashed records are accepted only before the first hashed one, which
        is the shape an ``AuditLogger`` leaves when it appends to a legacy log;
        an unhashed record after it is an insertion the chain cannot cover and
        fails verification. An entry that is not a JSON object cannot carry a
        chain link and fails verification wherever it appears.

        Parameters
        ----------
        entries : list[dict[str, Any]]
            Audit-log entries to operate on.

        Returns
        -------
        tuple[bool, int]
            A ``(all_valid, n_verified)`` pair for the hash chain.
        """
        try:
            audit_keys = audit_verification_keys()
        except ValueError:
            return False, 0
        require_signature = bool(audit_keys)
        prev = _ZERO_HASH
        verified = 0
        expected_sequence = 1
        for entry in entries:
            if not isinstance(entry, dict):
                return False, verified
            stored = entry.get("_hash")
            if stored is None:
                if require_signature or verified > 0:
                    return False, verified
                continue
            without_hash = {k: v for k, v in entry.items() if k != "_hash"}
            try:
                json_line = _canonical_audit_json(without_hash)
            except ValueError:
                return False, verified
            expected = hashlib.sha256((prev + json_line).encode()).hexdigest()
            if expected != stored:
                return False, verified
            if require_signature and not _verify_hmac_signature(
                entry,
                audit_keys,
                expected_previous_hash=prev,
                expected_sequence=expected_sequence,
            ):
                return False, verified
            prev = stored
            verified += 1
            expected_sequence += 1
        return True, verified

    def verify_determinism_sl_chained(
        self,
        engine: StuartLandauEngine,
        entries: list[dict[str, Any]],
        atol: float = 1e-6,
    ) -> tuple[bool, int]:
        """Chained multi-step replay for Stuart-Landau engine.

        Supports two log formats:
        - New format: separate 'phases' (N) + 'amplitudes' (N) fields.
        - Legacy format: 'phases' holds the full SL state (2N) with 'mu' present.
        When neither mu nor amplitudes are present, skips with a warning.
        Returns (passed, n_verified).

        Parameters
        ----------
        engine : StuartLandauEngine
            The engine used to replay logged steps.
        entries : list[dict[str, Any]]
            Audit-log entries to operate on.
        atol : float
            Absolute comparison tolerance.

        Returns
        -------
        tuple[bool, int]
            A ``(passed, n_verified)`` pair for the Stuart-Landau replay.
        """
        replayable = self.step_entries(entries)
        if len(replayable) < 2:
            return True, 0

        verified = 0
        for i in range(len(replayable) - 1):
            curr = replayable[i]
            nxt = replayable[i + 1]
            if not _has_fields(curr, _SL_REPLAY_FIELDS) or "phases" not in nxt:
                return False, verified

            try:
                omegas = np.asarray(curr["omegas"])
                n = len(omegas)

                if "amplitudes" in curr:
                    state = np.concatenate(
                        [np.asarray(curr["phases"]), np.asarray(curr["amplitudes"])]
                    )
                elif "mu" in curr:
                    # Legacy: full SL state [theta; r] stored in 'phases'
                    state = np.asarray(curr["phases"])
                else:
                    _log.warning(
                        "SL replay step %d: amplitude fields missing, skipping", i
                    )
                    continue

                knm_flat = np.asarray(curr["knm"])
                alpha_flat = np.asarray(curr["alpha"])
                zeta = curr.get("zeta", 0.0)
                psi_drive = curr.get("psi_drive", 0.0)

                knm_arr = knm_flat.reshape(n, n) if knm_flat.ndim == 1 else knm_flat
                alpha_arr = (
                    alpha_flat.reshape(n, n) if alpha_flat.ndim == 1 else alpha_flat
                )

                mu = np.asarray(curr.get("mu", np.zeros(n)))
                knm_r_flat = np.asarray(curr.get("knm_r", np.zeros(n * n)))
                knm_r = knm_r_flat.reshape(n, n) if knm_r_flat.ndim == 1 else knm_r_flat
                epsilon = curr.get("epsilon", 1.0)

                computed = engine.step(
                    state,
                    omegas,
                    mu,
                    knm_arr,
                    knm_r,
                    zeta,
                    psi_drive,
                    alpha_arr,
                    epsilon=epsilon,
                )
            except (TypeError, ValueError):
                return False, verified

            try:
                if "amplitudes" in nxt:
                    logged_next = np.concatenate(
                        [np.asarray(nxt["phases"]), np.asarray(nxt["amplitudes"])]
                    )
                else:
                    logged_next = np.asarray(nxt["phases"])

                if not np.allclose(computed, logged_next, atol=atol):
                    return False, verified
            except (TypeError, ValueError):
                return False, verified
            verified += 1

        return True, verified

    def verify_determinism(
        self, engine: UPDEEngine, steps: list[dict[str, Any]]
    ) -> bool:
        """Re-run logged steps and compare global order parameter R.

        Requires steps to include 'phases', 'omegas', 'knm', 'zeta', 'psi',
        'alpha' fields for full replay. Compares replayed global R against
        logged 'R' (or 'r_global') field.

        Parameters
        ----------
        engine : UPDEEngine
            The engine used to replay logged steps.
        steps : list[dict[str, Any]]
            Number of simulation steps to run.

        Returns
        -------
        bool
            ``True`` when the replayed order parameter matches the log.
        """
        for entry in steps:
            if "phases" not in entry:
                continue
            phases = np.asarray(entry["phases"])
            omegas = np.asarray(entry["omegas"])
            knm = np.asarray(entry["knm"])
            alpha = np.asarray(entry["alpha"])
            zeta = entry.get("zeta", 0.0)
            psi_drive = entry.get("psi_drive", 0.0)

            new_phases = engine.step(phases, omegas, knm, zeta, psi_drive, alpha)
            r_actual, _ = engine.compute_order_parameter(new_phases)

            # Compare against logged global R (same quantity as compute_order_parameter)
            r_logged = entry.get("R") or entry.get("r_global")
            if r_logged is not None and abs(r_actual - r_logged) > 1e-6:
                return False
        return True


def _is_digest_text(value: object) -> TypeGuard[str]:
    """Return whether ``value`` is text that can be compared with a digest.

    ``hmac.compare_digest`` refuses text with other than ASCII characters, so a
    stored value with one is no digest rather than an error.
    """
    return isinstance(value, str) and len(value) == 64 and value.isascii()


def _verify_hmac_signature(
    entry: dict[str, Any],
    audit_keys: dict[str, str],
    *,
    expected_previous_hash: str,
    expected_sequence: int,
) -> bool:
    """Return whether an audit record's HMAC signature is valid."""
    signature = entry.get("_signature")
    if not isinstance(signature, dict):
        return False
    if signature.get("algorithm") != SIGNATURE_ALGORITHM:
        return False
    signature_value = signature.get("value")
    if not _is_digest_text(signature_value):
        return False
    key_id = signature.get("key_id")
    if not isinstance(key_id, str):
        return False
    audit_key = audit_keys.get(key_id)
    if audit_key is None:
        return False
    if entry.get("_audit_schema_version") != _AUDIT_SCHEMA_VERSION:
        return False
    if entry.get("_audit_mode") != "hmac-signed":
        return False
    if entry.get("_audit_sequence") != expected_sequence:
        return False
    if entry.get("_previous_hash") != expected_previous_hash:
        return False
    stream_id = entry.get("_audit_stream_id")
    timestamp_ns = entry.get("_audit_timestamp_unix_ns")
    payload_hash = entry.get("_payload_hash")
    if not isinstance(stream_id, str) or stream_id == "":
        return False
    if not isinstance(timestamp_ns, int) or timestamp_ns < 0:
        return False
    if not _is_digest_text(payload_hash):
        return False

    payload = _payload_without_audit_metadata(entry)
    payload_json = json.dumps(
        payload, separators=(",", ":"), sort_keys=True, allow_nan=False
    )
    expected_payload_hash = hashlib.sha256(payload_json.encode()).hexdigest()
    if not hmac.compare_digest(payload_hash, expected_payload_hash):
        return False

    signing_metadata = {
        "algorithm": SIGNATURE_ALGORITHM,
        "key_id": key_id,
    }
    signing_material = {
        "audit_mode": "hmac-signed",
        "metadata": signing_metadata,
        "payload_hash": payload_hash,
        "previous_event_hash": expected_previous_hash,
        "schema_version": _AUDIT_SCHEMA_VERSION,
        "sequence": expected_sequence,
        "stream_id": stream_id,
        "timestamp_unix_ns": timestamp_ns,
    }
    expected_signature = hmac.new(
        audit_key.encode(),
        json.dumps(
            signing_material, separators=(",", ":"), sort_keys=True, allow_nan=False
        ).encode(),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(signature_value, expected_signature)


def _payload_without_audit_metadata(
    record: dict[str, Any],
) -> dict[str, Any]:
    """Return the payload with audit metadata stripped."""
    return {
        key: value
        for key, value in record.items()
        if key not in {"_hash", "_signature"}
        and not key.startswith("_audit_")
        and key not in {"_payload_hash", "_previous_hash"}
    }
