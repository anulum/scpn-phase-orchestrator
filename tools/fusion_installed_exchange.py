# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — installed Fusion -> SPO historical review exchange

"""Receive the pinned historical Fusion TORAX review envelope with installed packages.

The required CI lane runs this file with an isolated interpreter (``python -I``)
against a freshly installed SPO wheel, once with the ``fusion`` extra's producer
and once without it. The envelope declares the reactor registry release 1.0.0;
the installed default is newer, so the default ingress must refuse it, and only
the explicitly resolved historical release may decode it. Nothing is skipped:
a missing package or a changed outcome is a failure.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import sys
from collections.abc import Callable, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

SOURCE_SHA256 = "3470e90609fe7fd007063e2e7dc177545157b2edda2f155551632d679265bee5"
HANDOFF_SHA256 = "fb4f1fd0905989f28a1797db7593460a3d2318e961db5ee1c12169aad78b4199"
EXPECTED_REFUSALS = {
    "default_ingress": "FUSION reactor registry version does not match SPO",
    "default_encoding": (
        "reactor context registry_version does not match the active registry"
    ),
    "incorrect_source_digest": "FUSION source envelope byte digest mismatch",
    "mismatched_registry_pair": "unrecognised reactor registry release",
    "forced_current_on_decode": "reactor semantic handoff registry version mismatch",
}
PRODUCER_VERSION = "4.1.0"


class ExchangeError(RuntimeError):
    """The installed exchange did not behave as the pinned procedure requires."""


def _require(condition: bool, message: str) -> None:
    """Raise ``ExchangeError`` with ``message`` unless ``condition`` holds."""
    if not condition:
        raise ExchangeError(message)


def read_pinned_fixture(path: Path) -> bytes:
    """Return the envelope bytes after checking their SHA-256, before any parsing."""
    payload = path.read_bytes()
    _require(
        hashlib.sha256(payload).hexdigest() == SOURCE_SHA256,
        "fixture bytes differ from the pinned envelope",
    )
    return payload


def _refusal(operation: Callable[[], object]) -> str:
    """Return the message of the ``ValueError`` the operation must raise."""
    try:
        operation()
    except ValueError as error:
        _require(
            type(error) is ValueError,
            f"refusal type {type(error).__name__} is not ValueError",
        )
        return str(error)
    raise ExchangeError("a public operation accepted an input it must refuse")


def receive(payload: bytes) -> dict[str, Any]:
    """Run the receiver procedure on the pinned envelope bytes.

    Resolve the declared historical registry release, decode with it, encode and
    decode the handoff, and check every recorded outcome and default refusal.
    """
    from scpn_phase_orchestrator import reactor_semantics as spo

    context = json.loads(payload)["payload"]["reactor"]
    historic = spo.resolve_reactor_registry_release(
        context["registry_version"], context["registry_digest"]
    )
    handoff = spo.coupled_transport_handoff_from_fusion_bytes(
        payload, expected_sha256=SOURCE_SHA256, registry=historic
    )
    wire = spo.handoff_to_bytes(handoff, registry=historic)
    received = spo.handoff_from_bytes(wire)
    _require(received == handoff, "the decoded handoff differs from the encoded one")
    _require(
        received.source_envelope_sha256 == SOURCE_SHA256,
        "the handoff names another source envelope",
    )
    _require(
        hashlib.sha256(wire).hexdigest() == HANDOFF_SHA256,
        "the handoff bytes differ from the pinned digest",
    )
    _require(
        len(received.observables) == len(received.semantics) == 12,
        "expected 12 observables and semantics",
    )
    _require(
        received.authority == "review_only" and received.actionable is False,
        "the handoff is not review-only",
    )
    _require(
        received.regime.state is spo.RegimeState.UNKNOWN, "the regime is not unknown"
    )
    _require(received.phase_relations == (), "the handoff carries phase relations")
    rejections = {
        "default_ingress": _refusal(
            lambda: spo.coupled_transport_handoff_from_fusion_bytes(
                payload, expected_sha256=SOURCE_SHA256
            )
        ),
        "default_encoding": _refusal(lambda: spo.handoff_to_bytes(handoff)),
        "incorrect_source_digest": _refusal(
            lambda: spo.coupled_transport_handoff_from_fusion_bytes(
                payload, expected_sha256="0" * 64, registry=historic
            )
        ),
        "mismatched_registry_pair": _refusal(
            lambda: spo.resolve_reactor_registry_release(
                historic.version, spo.DEFAULT_REACTOR_REGISTRY.digest
            )
        ),
        "forced_current_on_decode": _refusal(
            lambda: spo.handoff_from_bytes(wire, registry=spo.DEFAULT_REACTOR_REGISTRY)
        ),
    }
    _require(rejections == EXPECTED_REFUSALS, f"refusals differ: {rejections}")
    return {
        "source_sha256": SOURCE_SHA256,
        "source_revision": received.source_revision,
        "historical_registry": [historic.version, historic.digest],
        "active_registry": [
            spo.DEFAULT_REACTOR_REGISTRY.version,
            spo.DEFAULT_REACTOR_REGISTRY.digest,
        ],
        "handoff_sha256": HANDOFF_SHA256,
        "observables": len(received.observables),
        "semantics": len(received.semantics),
        "authority": received.authority,
        "actionable": received.actionable,
        "refusal_type": "ValueError",
        "rejections": rejections,
    }


def _discoverable(module: str) -> bool:
    """Whether a top-level module can be found, without importing it.

    A module that is present but cannot be described counts as present, so it
    is never mistaken for an absent producer.
    """
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return True


def produce(
    payload: bytes, *, require_installed: bool = True
) -> tuple[bytes, str | None] | None:
    """Decode and re-emit the envelope with the installed Fusion producer.

    Absence is decided before any import: the producer is absent only when the
    ``scpn-fusion`` distribution metadata and the ``scpn_fusion`` package are
    both missing. Either one without the other, or a TORAX package that is
    present but cannot be imported, is an incomplete installation and fails. An
    installed producer must be the pinned release, imported from the
    environment's prefix, and must re-emit the exact bytes with the same digest.

    Returns ``None`` for an absent producer, otherwise the emitted bytes and the
    file of the TORAX module that produced them.
    """
    version = _version("scpn-fusion")
    present = _discoverable("scpn_fusion")
    if version is None and not present:
        return None
    _require(
        version is not None,
        "an scpn_fusion package is present without the scpn-fusion distribution",
    )
    _require(present, "the scpn-fusion distribution is installed without its package")
    try:
        torax = importlib.import_module("scpn_fusion.integrations.torax")
    except ImportError as error:
        raise ExchangeError(
            "the TORAX producer package is installed but cannot be imported"
        ) from error
    _require(
        version == PRODUCER_VERSION,
        "the installed producer is not the pinned release",
    )
    module_file = getattr(torax, "__file__", None)
    if require_installed:
        _require(
            _installed_under_prefix(module_file),
            "the producer is not imported from the installed environment",
        )
    record = torax.review_envelope_from_bytes(payload, expected_sha256=SOURCE_SHA256)
    emitted = torax.review_envelope_to_bytes(record)
    if not isinstance(emitted, bytes):
        raise ExchangeError("the producer did not emit bytes")
    _require(
        emitted == payload, "the producer did not re-emit the exact envelope bytes"
    )
    _require(
        torax.review_envelope_sha256(record) == SOURCE_SHA256,
        "the producer digest differs",
    )
    return emitted, module_file


def _version(name: str) -> str | None:
    """Return an installed distribution's version, or ``None``."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _location(module_file: str | None) -> str | None:
    """Record a module file relative to the prefix, or note that it lies outside."""
    if module_file is None:
        return None
    if not _installed_under_prefix(module_file):
        return "outside the environment prefix"
    return (
        Path(module_file).resolve().relative_to(Path(sys.prefix).resolve()).as_posix()
    )


def _installed_under_prefix(module_file: str | None) -> bool:
    """Whether a module was imported from the running environment's prefix."""
    return module_file is not None and Path(module_file).resolve().is_relative_to(
        Path(sys.prefix).resolve()
    )


def run(
    fixture: Path, *, producer: str, require_installed: bool = True
) -> dict[str, Any]:
    """Run the whole exchange and return its receipt.

    Parameters
    ----------
    fixture
        Path of the pinned envelope bytes.
    producer
        ``"required"`` when the ``fusion`` extra is installed, ``"absent"`` when it
        must not be.
    require_installed
        Require SPO to be imported from the environment's prefix (an installed
        wheel), not from a source checkout.
    """
    from scpn_phase_orchestrator import reactor_semantics as spo

    payload = read_pinned_fixture(fixture)
    if require_installed:
        _require(
            _installed_under_prefix(spo.__file__),
            "SPO is not imported from the installed environment",
        )
    produced = produce(payload, require_installed=require_installed)
    emitted, producer_file = produced if produced is not None else (None, None)
    if producer == "required":
        _require(emitted is not None, "the fusion extra's producer is not installed")
    else:
        _require(
            emitted is None, "a producer is installed in the receiver-only environment"
        )
    receipt = receive(payload if emitted is None else emitted)
    _require(
        read_pinned_fixture(fixture) == payload,
        "the fixture bytes changed during the run",
    )
    return {
        "versions": {
            name: _version(name) for name in ("scpn-phase-orchestrator", "scpn-fusion")
        },
        "producer": "re-emitted exact bytes"
        if emitted is not None
        else "absent; archived bytes replayed",
        "locations": {
            "receiver": _location(spo.__file__),
            "producer": _location(producer_file),
        },
        "skipped": 0,
        **receipt,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: print the receipt, or the failure, and exit 0 or 1."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--producer", choices=("required", "absent"), required=True)
    parser.add_argument(
        "--allow-source-checkout",
        action="store_true",
        help="accept SPO imported from a checkout",
    )
    arguments = parser.parse_args(argv)
    try:
        receipt = run(
            arguments.fixture,
            producer=arguments.producer,
            require_installed=not arguments.allow_source_checkout,
        )
    except ExchangeError as failure:
        print(f"installed exchange failed: {failure}", file=sys.stderr)
        return 1
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
