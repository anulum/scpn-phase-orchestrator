# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — CLI payload shared loaders and hashing

"""Shared JSON loading, hashing, and plugin lookup for CLI payload loaders."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path

import click

from scpn_phase_orchestrator._json_input import decode_json
from scpn_phase_orchestrator.plugins import (
    PluginCapability,
    PluginManifest,
)

_PLUGIN_KIND_OPTIONS: tuple[str, ...] = (
    "actuator",
    "bridge",
    "domainpack",
    "extractor",
    "monitor",
)


def _find_discovered_plugin(
    manifests: tuple[PluginManifest, ...],
    plugin_name: str,
) -> PluginManifest:
    """Return the discovered plugin matching the name, else raise."""
    matches = tuple(manifest for manifest in manifests if manifest.name == plugin_name)
    if not matches:
        raise click.ClickException(f"plugin {plugin_name!r} is not discovered")
    if len(matches) > 1:
        raise click.ClickException(
            f"multiple discovered plugin manifests matched {plugin_name!r}; "
            "selection is ambiguous"
        )
    return matches[0]


def _find_capability(
    manifest: PluginManifest,
    kind: str,
    capability_name: str,
) -> PluginCapability:
    """Return the capability matching the name, else raise."""
    matches = tuple(
        capability
        for capability in manifest.capabilities
        if capability.kind == kind and capability.name == capability_name
    )
    if not matches:
        raise click.ClickException(
            f"plugin {manifest.name!r} does not expose {kind}:{capability_name!r}"
        )
    if len(matches) > 1:
        raise click.ClickException(
            f"plugin {manifest.name!r} declares {kind}:{capability_name!r} "
            "more than once"
        )
    return matches[0]


def _normalize_approved_target_hashes(
    approved_target_hashes: tuple[str, ...],
) -> tuple[str, ...]:
    """Return the normalised approved target hashes."""
    normalized: list[str] = []
    for approved_hash in approved_target_hashes:
        if re.fullmatch(r"[0-9a-fA-F]{64}", approved_hash) is None:
            raise click.ClickException(
                f"approved target hash {approved_hash!r} is not a valid SHA-256 digest"
            )
        normalized.append(approved_hash.lower())
    return tuple(dict.fromkeys(normalized))


def _require_sha256(value: object, field_name: str) -> str:
    """Return ``value`` as a validated SHA-256 digest, else raise."""
    if not isinstance(value, str):
        raise click.ClickException(
            f"{field_name} must be a 64-character SHA-256 digest"
        )
    if re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise click.ClickException(
            f"{field_name} {value!r} is not a valid SHA-256 digest"
        )
    return value.lower()


def _load_json_file(path: Path, *, artifact: str = "plan") -> dict[str, object]:
    """Load and parse a JSON file, else raise."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise click.ClickException(f"cannot read plan file {path!s}: {exc}") from exc

    try:
        payload = decode_json(text)
    except json.JSONDecodeError as exc:
        raise click.ClickException(f"malformed {artifact} JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise click.ClickException(f"{artifact} payload must be a JSON object")
    return payload


def _record_hash(record: Mapping[str, object]) -> str:
    """Return the canonical hash of a record."""
    canonical = json.dumps(
        record, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _require_self_seal(
    payload: Mapping[str, object], hash_field: str, *, context: str
) -> None:
    """Refuse a CLI-produced artefact whose own hash does not cover it.

    Every review artefact these commands emit is sealed last with
    ``payload[hash_field] = _record_hash(payload)``. Checking only that the
    hash is 64 hex characters let an edited artefact travel down the
    lifecycle, remediation and scheduler chain under its stale hash.

    Parameters
    ----------
    payload : Mapping[str, object]
        The loaded artefact.
    hash_field : str
        The field holding the artefact's own seal.
    context : str
        Error-message prefix naming the artefact.

    Raises
    ------
    click.ClickException
        If the recomputed seal differs from the stored one.
    """
    body = {key: value for key, value in payload.items() if key != hash_field}
    if _record_hash(body) != payload.get(hash_field):
        raise click.ClickException(
            f"{context} schema mismatch: {hash_field} does not match its content"
        )


def _build_plan_payload_for_hash(plan_payload: dict[str, object]) -> dict[str, object]:
    """Build the plan payload for a target hash."""
    if "plan_hash" not in plan_payload:
        raise click.ClickException("plan payload is missing required field plan_hash")
    if "target_hash" not in plan_payload:
        raise click.ClickException("plan payload is missing required field target_hash")
    payload_without_plan_hash = dict(plan_payload)
    payload_without_plan_hash.pop("plan_hash", None)
    payload_without_plan_hash.pop("manifest", None)
    payload_without_plan_hash.pop("capability", None)
    payload_without_plan_hash.pop("compatible", None)
    payload_without_plan_hash.pop("compatibility_reasons", None)
    return payload_without_plan_hash
