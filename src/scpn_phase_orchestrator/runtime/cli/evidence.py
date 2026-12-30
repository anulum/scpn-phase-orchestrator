# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — commands that sign and verify sealed evidence

"""Commands that sign a sealed evidence file and verify its signature.

A sealed file carries a content hash, which finds damage. A process with an audit
key, and every process in production, also asks for a signature before it lets a
file configure a monitor. ``spo evidence sign`` gives a file that somebody has
reviewed the signature of ``SPO_AUDIT_KEY``; ``spo evidence verify`` checks a file
as such a process does.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import click

from scpn_phase_orchestrator.monitor._sealed_record import (
    load_sealed_json,
    read_sealed_json,
    sign_sealed_record,
)
from scpn_phase_orchestrator.runtime.audit_signing import audit_verification_keys
from scpn_phase_orchestrator.runtime.cli._app import main

_FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@main.group()
def evidence() -> None:
    """Sign and verify sealed evidence files."""


@evidence.command("sign")
@click.argument("source", type=_FILE)
@click.option(
    "--output",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="New file for the signed evidence. An existing file is not replaced.",
)
def sign_evidence(source: Path, output: Path) -> None:
    """Sign the sealed file SOURCE with SPO_AUDIT_KEY after you reviewed it.

    Parameters
    ----------
    source : Path
        Sealed JSON file whose content hash recomputes.
    output : Path
        New file for the signed copy.

    Raises
    ------
    ClickException
        If the key is missing, the file is not a sound sealed file, or the output
        exists or cannot be written.
    """
    key = os.environ.get("SPO_AUDIT_KEY", "")
    if not key:
        raise click.ClickException("SPO_AUDIT_KEY is required to sign evidence")
    try:
        signed = sign_sealed_record(read_sealed_json(source), key)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    text = json.dumps(signed, indent=2, allow_nan=False) + "\n"
    try:
        with output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    except FileExistsError as exc:
        raise click.ClickException(f"{output} exists already") from exc
    except OSError as exc:
        raise click.ClickException(f"{output} cannot be written") from exc
    click.echo(f"content hash: {signed['content_hash']}")
    click.echo(f"signed with key {signed['signing_key_id']}: {output}")


@evidence.command("verify")
@click.argument("source", type=_FILE)
def verify_evidence(source: Path) -> None:
    """Verify the hash and the signature of the sealed file SOURCE.

    Parameters
    ----------
    source : Path
        Sealed and signed JSON file.

    Raises
    ------
    ClickException
        If no key is configured or the file does not verify.
    """
    try:
        keys = audit_verification_keys()
        if not keys:
            raise ValueError(
                "SPO_AUDIT_KEY or SPO_AUDIT_KEYRING is required to verify a signature"
            )
        payload = load_sealed_json(source, keys=keys)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"content hash: {payload['content_hash']}")
    click.echo(f"signature of key {payload['signing_key_id']}: valid")
