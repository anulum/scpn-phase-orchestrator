# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests for the runtime control certificate

"""What ``supervisor.formal_export.runtime_certificate`` accepts as evidence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import pytest

from scpn_phase_orchestrator.exceptions import PolicyError
from scpn_phase_orchestrator.supervisor.formal_export import (
    FormalCheckerResult,
    FormalRuntimeCertificate,
    FormalSafetyProperty,
    FormalVerificationPackage,
    audit_formal_checker_availability,
    build_formal_verification_package,
    build_runtime_control_certificate,
    export_petri_net_prism,
)
from scpn_phase_orchestrator.supervisor.petri_net import (
    Arc,
    Marking,
    PetriNet,
    Place,
    Transition,
)


def _package(**required: bool) -> FormalVerificationPackage:
    """Return a package with one PRISM property for every name in ``required``."""
    net = PetriNet(
        [Place("idle"), Place("busy")],
        [Transition("start", inputs=[Arc("idle")], outputs=[Arc("busy")])],
    )
    return build_formal_verification_package(
        {"net": export_petri_net_prism(net, Marking(tokens={"idle": 1}))},
        [
            FormalSafetyProperty(
                name=name,
                artifact_name="net",
                checker="prism",
                expression="P>=1 [ G m_idle<=1 ]",
                required=needed,
            )
            for name, needed in required.items()
        ],
    )


def _result(
    package: FormalVerificationPackage, name: str, status: str
) -> FormalCheckerResult:
    return FormalCheckerResult(
        property_name=name,
        checker="prism",
        artifact_name="net",
        package_hash=package.package_hash,
        result_hash="a" * 64,
        status=status,
        passed=status == "passed",
    )


def _certificate(
    package: FormalVerificationPackage, **results: str
) -> FormalRuntimeCertificate:
    """Certify ``package`` with an available checker and the given results."""
    return build_runtime_control_certificate(
        package,
        audit_formal_checker_availability(
            package, executable_paths={"prism": "/opt/prism/bin/prism"}
        ),
        [_result(package, name, status) for name, status in results.items()],
        {"R_min": 0.7},
    )


@pytest.mark.parametrize("results", [{}, {"extra": "failed"}, {"extra": "passed"}])
def test_a_package_that_requires_nothing_is_not_verified(
    results: dict[str, str],
) -> None:
    certificate = _certificate(_package(extra=False), **results)

    assert certificate.status == "blocked"
    assert certificate.required_property_count == 0


def test_a_certificate_without_a_required_property_cannot_be_verified() -> None:
    verified = _certificate(_package(bounded=True), bounded="passed")
    assert verified.status == "verified_non_actuating"

    with pytest.raises(PolicyError, match="must have complete passed evidence"):
        replace(verified, required_property_count=0, passed_required_count=0)


def test_the_certificate_hash_follows_from_the_record() -> None:
    for certificate in (
        _certificate(_package(z_last=True, a_first=True)),
        _certificate(_package(z_last=True, a_first=True), z_last="failed"),
        _certificate(_package(bounded=True), bounded="passed"),
    ):
        record = certificate.to_audit_record()
        claimed = record.pop("certificate_hash")
        text = json.dumps(record, sort_keys=True, separators=(",", ":"))
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == claimed


def test_the_readiness_of_another_program_is_no_evidence() -> None:
    package = _package(bounded=True)
    (ready,) = audit_formal_checker_availability(
        package, executable_paths={"prism": "/opt/prism/bin/prism"}
    )
    other = replace(
        ready, command=("true",), executable="true", resolved_path="/bin/true"
    )

    with pytest.raises(PolicyError, match="does not match package command"):
        build_runtime_control_certificate(package, [other], [], {"R_min": 0.7})
