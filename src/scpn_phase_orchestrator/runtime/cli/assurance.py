# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — CLI assurance-case bundle command

"""Assemble a review-only assurance-case evidence bundle from the command line.

The command collects SPO runtime evidence (optionally deriving an audit-chain
integrity record from a log path, plus any evidence records supplied as JSON),
maps it to the EU AI Act / ISO 42001 / UL 4600 clause catalogue, and writes a
deterministic, hash-sealed bundle. The bundle is review-only and carries a
disclaimer that it is a technical evidence aid, not a conformity assessment.
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from scpn_phase_orchestrator._json_input import decode_json
from scpn_phase_orchestrator.assurance import (
    AUDIT_LOGGING,
    EVIDENCE_CATEGORIES,
    REPLAY_DETERMINISM,
    EvidenceItem,
    build_assurance_case_bundle,
    build_certification_evidence_package,
    build_evidence_item,
    build_formal_verification_evidence,
    build_run_evidence,
    build_signed_certification_envelope,
    build_twin_confidence_evidence,
    render_conformity_report,
    render_conformity_report_pdf,
)
from scpn_phase_orchestrator.runtime.audit_pqc import (
    AuditChainSeal,
    read_audit_chain_tip,
    seal_audit_chain,
    signing_key_from_seed,
)
from scpn_phase_orchestrator.runtime.cli._app import main
from scpn_phase_orchestrator.runtime.replay import ReplayEngine
from scpn_phase_orchestrator.upde.stuart_landau import StuartLandauEngine


def _audit_log_evidence(log_path: str) -> EvidenceItem:
    """Return the audit-log evidence for the assurance bundle."""
    engine = ReplayEngine(log_path)
    entries = engine.load()
    integrity_ok, verified = engine.verify_integrity(entries)
    return build_evidence_item(
        evidence_id="audit-chain-integrity",
        category=AUDIT_LOGGING,
        summary=f"Audit-chain integrity over {log_path}",
        record={
            "integrity_ok": integrity_ok,
            "verified_records": verified,
            "entry_count": len(entries),
        },
    )


def _replay_determinism_evidence(log_path: str) -> EvidenceItem:
    """Return replay-determinism evidence by re-executing the logged run."""
    engine_replay = ReplayEngine(log_path)
    entries = engine_replay.load()
    header = engine_replay.load_header(entries)
    if header is None:
        raise click.ClickException(
            f"{log_path} has no header record for determinism replay"
        )
    engine = engine_replay.build_engine(header)
    if isinstance(engine, StuartLandauEngine):
        deterministic, verified = engine_replay.verify_determinism_sl_chained(
            engine, entries
        )
    else:
        deterministic, verified = engine_replay.verify_determinism_chained(
            engine, entries
        )
    return build_evidence_item(
        evidence_id="replay-determinism",
        category=REPLAY_DETERMINISM,
        summary=f"Deterministic re-execution over {log_path}",
        record={"deterministic": deterministic, "verified_transitions": verified},
    )


def _json_document(path: str) -> object:
    """Return the JSON value a file holds, else raise ``ClickException``."""
    try:
        return decode_json(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise click.ClickException(f"{path} is not valid JSON: {exc}") from exc


def _evidence_from_file(path: str) -> list[EvidenceItem]:
    """Load assurance evidence from a file, else raise."""
    payload = _json_document(path)
    rows = payload if isinstance(payload, list) else [payload]
    items: list[EvidenceItem] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise click.ClickException(f"{path}[{index}] must be a JSON object")
        # str(None) is "None" and dict([["k", 1]]) is {"k": 1}: coercion would
        # put a fabricated id or summary, or a reshaped record, into the case.
        for field in ("evidence_id", "category", "summary"):
            if field in row and (not isinstance(row[field], str) or not row[field]):
                raise click.ClickException(
                    f"{path}[{index}] field {field!r} must be a non-empty string, "
                    f"got {row[field]!r}"
                )
        if "record" in row and not isinstance(row["record"], dict):
            raise click.ClickException(
                f"{path}[{index}] field 'record' must be a JSON object"
            )
        try:
            items.append(
                build_evidence_item(
                    evidence_id=row["evidence_id"],
                    category=row["category"],
                    summary=row["summary"],
                    record=row["record"],
                )
            )
        except KeyError as exc:
            raise click.ClickException(
                f"{path}[{index}] is missing required field {exc}"
            ) from exc
        except (ValueError, TypeError) as exc:
            raise click.ClickException(f"{path}[{index}] is invalid: {exc}") from exc
    return items


def _run_result_evidence(path: str) -> list[EvidenceItem]:
    """Return assurance evidence derived from a simulation run record."""
    payload = _json_document(path)
    if not isinstance(payload, dict):
        raise click.ClickException(f"{path} must be a SimulationResult JSON object")
    items = list(build_run_evidence(payload))
    if not items:
        raise click.ClickException(
            f"{path} carries no audit-integrity, conformal-gate, or "
            "control-envelope evidence"
        )
    return items


def _formal_package_evidence(path: str) -> EvidenceItem:
    """Return formal-verification evidence from a verification-package manifest."""
    payload = _json_document(path)
    if not isinstance(payload, dict):
        raise click.ClickException(
            f"{path} must be a FormalVerificationPackage JSON manifest"
        )
    try:
        return build_formal_verification_evidence(payload)
    except (ValueError, TypeError) as exc:
        raise click.ClickException(f"{path} is not a valid manifest: {exc}") from exc


def _twin_confidence_evidence(path: str) -> EvidenceItem:
    """Return twin-confidence evidence from a serialised confidence score."""
    payload = _json_document(path)
    if not isinstance(payload, dict):
        raise click.ClickException(f"{path} must be a TwinConfidenceScore JSON object")
    try:
        return build_twin_confidence_evidence(payload)
    except (ValueError, TypeError) as exc:
        raise click.ClickException(
            f"{path} is not a valid twin-confidence score: {exc}"
        ) from exc


def _signed_envelope_record(
    package_hash: str,
    audit_log: str,
    signing_seed_file: str | None,
) -> dict[str, object]:
    """Return a signed, replay-anchored certification envelope record.

    The envelope anchors ``package_hash`` to the audit-chain tip of ``audit_log``;
    when ``signing_seed_file`` is given, it also carries a post-quantum ML-DSA seal
    over that tip produced from the seed.
    """
    try:
        tip_hash, record_count = read_audit_chain_tip(Path(audit_log))
    except ValueError as exc:
        raise click.ClickException(
            f"{audit_log} cannot anchor an envelope: {exc}"
        ) from exc
    seal: AuditChainSeal | None = None
    if signing_seed_file is not None:
        seed = Path(signing_seed_file).read_text(encoding="utf-8").strip()
        try:
            key = signing_key_from_seed(seed)
            seal = seal_audit_chain(tip_hash, record_count, key)
        except (ValueError, ImportError) as exc:
            raise click.ClickException(
                f"post-quantum envelope signing failed: {exc}"
            ) from exc
    envelope = build_signed_certification_envelope(
        package_hash, tip_hash, record_count, seal=seal
    )
    return envelope.to_record()


def _collect_evidence(
    audit_log: str | None,
    evidence_files: tuple[str, ...],
    run_results: tuple[str, ...] = (),
    formal_packages: tuple[str, ...] = (),
    twin_confidence_files: tuple[str, ...] = (),
    *,
    verify_determinism: bool = False,
) -> list[EvidenceItem]:
    """Return evidence loaded from CLI inputs."""
    evidence: list[EvidenceItem] = []
    if audit_log is not None:
        evidence.append(_audit_log_evidence(audit_log))
        if verify_determinism:
            evidence.append(_replay_determinism_evidence(audit_log))
    for path in run_results:
        evidence.extend(_run_result_evidence(path))
    for path in formal_packages:
        evidence.append(_formal_package_evidence(path))
    for path in twin_confidence_files:
        evidence.append(_twin_confidence_evidence(path))
    for path in evidence_files:
        evidence.extend(_evidence_from_file(path))
    if not evidence:
        raise click.ClickException(
            "no evidence supplied; pass --audit-log, --run-result, "
            "--formal-package, --twin-confidence-file, and/or "
            f"--evidence-file (categories: {sorted(EVIDENCE_CATEGORIES)})"
        )
    return evidence


@main.command(name="assurance-case")
@click.option("--system", "system_name", required=True, help="System name")
@click.option(
    "--audit-log",
    "audit_log",
    default=None,
    type=click.Path(exists=True),
    help="Audit log path; adds an audit-chain integrity evidence item",
)
@click.option(
    "--evidence-file",
    "evidence_files",
    multiple=True,
    type=click.Path(exists=True),
    help="JSON file with evidence record(s); repeatable",
)
@click.option(
    "--verify-determinism",
    "verify_determinism",
    is_flag=True,
    help="With --audit-log, add replay-determinism evidence (re-runs determinism)",
)
@click.option(
    "--run-result",
    "run_results",
    multiple=True,
    type=click.Path(exists=True),
    help="SimulationResult JSON; auto-derives run evidence; repeatable",
)
@click.option(
    "--formal-package",
    "formal_packages",
    multiple=True,
    type=click.Path(exists=True),
    help="FormalVerificationPackage manifest JSON; adds formal evidence; repeatable",
)
@click.option(
    "--twin-confidence-file",
    "twin_confidence_files",
    multiple=True,
    type=click.Path(exists=True),
    help="TwinConfidenceScore JSON; adds twin-confidence evidence; repeatable",
)
@click.option("--output", default=None, type=click.Path(), help="Output JSON file")
@click.option(
    "--report-out",
    "report_out",
    default=None,
    type=click.Path(),
    help="Also write a human-readable Markdown conformity report to this path",
)
@click.option(
    "--report-pdf-out",
    "report_pdf_out",
    default=None,
    type=click.Path(),
    help="Also write a deterministic text-PDF conformity report to this path",
)
def assurance_case(
    system_name: str,
    audit_log: str | None,
    evidence_files: tuple[str, ...],
    run_results: tuple[str, ...],
    formal_packages: tuple[str, ...],
    twin_confidence_files: tuple[str, ...],
    verify_determinism: bool,
    output: str | None,
    report_out: str | None,
    report_pdf_out: str | None,
) -> None:
    """Assemble an assurance-case evidence bundle.

    Parameters
    ----------
    system_name : str
        Name of the system the bundle describes.
    audit_log : str | None
        Optional audit log path; an audit-chain integrity item is added.
    evidence_files : tuple[str, ...]
        Optional JSON files, each a record or list of records with
        ``evidence_id``, ``category``, ``summary``, and ``record`` fields.
    run_results : tuple[str, ...]
        Optional ``SimulationResult`` JSON files; audit-integrity and
        conformal-gate evidence is auto-derived from each.
    formal_packages : tuple[str, ...]
        Optional ``FormalVerificationPackage`` manifest JSON files; a
        formal-verification evidence item is derived from each.
    twin_confidence_files : tuple[str, ...]
        Optional ``TwinConfidenceScore`` JSON files; a twin-confidence evidence
        item is derived from each.
    verify_determinism : bool
        When set with ``--audit-log``, re-run the determinism check and add a
        replay-determinism evidence item.
    output : str | None
        Optional output path; the bundle JSON is printed to stdout otherwise.
    report_out : str | None
        Optional path for a human-readable Markdown conformity report rendered
        from the same sealed bundle.
    report_pdf_out : str | None
        Optional path for a deterministic text-PDF conformity report rendered
        from the same sealed bundle.
    """
    evidence = _collect_evidence(
        audit_log,
        evidence_files,
        run_results,
        formal_packages,
        twin_confidence_files,
        verify_determinism=verify_determinism,
    )
    bundle = build_assurance_case_bundle(system_name, evidence)
    serialised = json.dumps(
        bundle.to_audit_record(), indent=2, sort_keys=True, allow_nan=False
    )
    if output is not None:
        Path(output).write_text(serialised + "\n", encoding="utf-8")
        click.echo(f"Wrote assurance-case bundle to {output} ({bundle.bundle_hash})")
    else:
        click.echo(serialised)
    if report_out is not None:
        Path(report_out).write_text(render_conformity_report(bundle), encoding="utf-8")
        click.echo(f"Wrote conformity report to {report_out} ({bundle.bundle_hash})")
    if report_pdf_out is not None:
        Path(report_pdf_out).write_bytes(render_conformity_report_pdf(bundle))
        click.echo(
            f"Wrote conformity report PDF to {report_pdf_out} ({bundle.bundle_hash})"
        )


@main.command(name="certification-evidence")
@click.option("--system", "system_name", required=True, help="System name")
@click.option(
    "--audit-log",
    "audit_log",
    default=None,
    type=click.Path(exists=True),
    help="Audit log path; adds an audit-chain integrity evidence item",
)
@click.option(
    "--evidence-file",
    "evidence_files",
    multiple=True,
    type=click.Path(exists=True),
    help="JSON file with evidence record(s); repeatable",
)
@click.option(
    "--verify-determinism",
    "verify_determinism",
    is_flag=True,
    help="With --audit-log, add replay-determinism evidence (re-runs determinism)",
)
@click.option(
    "--run-result",
    "run_results",
    multiple=True,
    type=click.Path(exists=True),
    help="SimulationResult JSON; auto-derives run evidence; repeatable",
)
@click.option(
    "--formal-package",
    "formal_packages",
    multiple=True,
    type=click.Path(exists=True),
    help="FormalVerificationPackage manifest JSON; adds formal evidence; repeatable",
)
@click.option(
    "--twin-confidence-file",
    "twin_confidence_files",
    multiple=True,
    type=click.Path(exists=True),
    help="TwinConfidenceScore JSON; adds twin-confidence evidence; repeatable",
)
@click.option(
    "--sign-envelope",
    "sign_envelope",
    is_flag=True,
    help="With --audit-log, also write a replay-anchored signed_envelope.json",
)
@click.option(
    "--signing-seed-file",
    "signing_seed_file",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="ML-DSA seed file; adds a post-quantum seal to the envelope",
)
@click.option(
    "--output-dir",
    "output_dir",
    required=True,
    type=click.Path(file_okay=False, dir_okay=True),
    help="Directory where the review package files will be written",
)
def certification_evidence(
    system_name: str,
    audit_log: str | None,
    evidence_files: tuple[str, ...],
    run_results: tuple[str, ...],
    formal_packages: tuple[str, ...],
    twin_confidence_files: tuple[str, ...],
    verify_determinism: bool,
    sign_envelope: bool,
    signing_seed_file: str | None,
    output_dir: str,
) -> None:
    """Assemble a standards-shaped certification evidence package.

    Parameters
    ----------
    system_name : str
        Name of the system the package describes.
    audit_log : str | None
        Optional audit log path; an audit-chain integrity item is added.
    evidence_files : tuple[str, ...]
        Optional JSON files, each a record or list of records with
        ``evidence_id``, ``category``, ``summary``, and ``record`` fields.
    run_results : tuple[str, ...]
        Optional ``SimulationResult`` JSON files; audit-integrity and
        conformal-gate evidence is auto-derived from each.
    formal_packages : tuple[str, ...]
        Optional ``FormalVerificationPackage`` manifest JSON files; a
        formal-verification evidence item is derived from each.
    twin_confidence_files : tuple[str, ...]
        Optional ``TwinConfidenceScore`` JSON files; a twin-confidence evidence
        item is derived from each.
    verify_determinism : bool
        When set with ``--audit-log``, re-run the determinism check and add a
        replay-determinism evidence item.
    sign_envelope : bool
        When set with ``--audit-log``, also write ``signed_envelope.json`` binding
        the package hash to the run's audit-chain tip.
    signing_seed_file : str | None
        Optional ML-DSA seed file; when given, the envelope additionally carries a
        post-quantum seal over the anchored tip (implies ``--sign-envelope``).
    output_dir : str
        Output directory for ``manifest.json``, ``assurance_bundle.json``,
        ``conformity_report.md``, ``conformity_report.pdf``, ``test_vectors.json``,
        and, when requested, ``signed_envelope.json``.
    """
    produce_envelope = sign_envelope or signing_seed_file is not None
    if produce_envelope and audit_log is None:
        raise click.ClickException(
            "--sign-envelope/--signing-seed-file require --audit-log to anchor to"
        )
    destination = Path(output_dir)
    if destination.exists() and any(destination.iterdir()):
        raise click.ClickException(f"output directory is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    package = build_certification_evidence_package(
        system_name,
        _collect_evidence(
            audit_log,
            evidence_files,
            run_results,
            formal_packages,
            twin_confidence_files,
            verify_determinism=verify_determinism,
        ),
    )
    for relative_path, payload in package.to_files().items():
        (destination / relative_path).write_bytes(payload)
    package_hash = str(package.manifest["package_hash"])
    if produce_envelope and audit_log is not None:
        record = _signed_envelope_record(package_hash, audit_log, signing_seed_file)
        (destination / "signed_envelope.json").write_text(
            json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    click.echo(
        f"Wrote certification evidence package to {destination} ({package_hash})"
    )
