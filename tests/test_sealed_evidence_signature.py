# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — signature of sealed evidence tests

"""A sealed artefact needs a signature where somebody else could have written it.

The content hash alone found damage only: whoever edited an artefact on purpose
could compute the hash anew, and the monitor took the edited operating point.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from scpn_phase_orchestrator import _audit_keys, _deployment
from scpn_phase_orchestrator._audit_keys import key_id_for_secret
from scpn_phase_orchestrator.monitor._sealed_record import (
    canonical_record_hash,
    load_sealed_json,
    read_sealed_json,
    sign_sealed_record,
)
from scpn_phase_orchestrator.monitor.grid_modal_stream import GridModalStreamMonitor
from scpn_phase_orchestrator.runtime import audit_signing, network_security
from scpn_phase_orchestrator.runtime.cli import evidence as evidence_commands
from scpn_phase_orchestrator.runtime.cli import main

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = ROOT / "examples/real_data/psml_modal_growth/grid_modal_head_to_head.json"
KEY, OLD_KEY = "the-current-key", "the-former-key"


@pytest.fixture(autouse=True)
def _no_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test outside production and without a key."""
    for name in (
        "SPO_AUDIT_KEY",
        "SPO_AUDIT_KEYRING",
        "SPO_AUDIT_ENV",
        "SPO_AUDIT_PROFILE",
        "SPO_ENV",
        "SPO_PROFILE",
    ):
        monkeypatch.delenv(name, raising=False)


def _sealed(threshold: float = 0.4) -> dict[str, object]:
    """Return a sealed record."""
    body: dict[str, object] = {"threshold": threshold, "case": "a"}
    return {**body, "content_hash": canonical_record_hash(body)}


def _write(path: Path, record: dict[str, object]) -> Path:
    """Write a record as a JSON file."""
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_without_a_key_outside_production_the_hash_is_enough(tmp_path: Path) -> None:
    """Development needs no key; damage is still found."""
    path = _write(tmp_path / "a.json", _sealed())
    assert load_sealed_json(path) == _sealed()

    _write(path, {**_sealed(), "threshold": 0.9})
    with pytest.raises(ValueError, match="does not recompute"):
        load_sealed_json(path)


@pytest.mark.parametrize("name", ["SPO_ENV", "SPO_AUDIT_ENV"])
def test_production_without_a_key_refuses_every_artefact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Nothing could verify the signature, so nothing is accepted."""
    path = _write(tmp_path / "a.json", sign_sealed_record(_sealed(), KEY))
    monkeypatch.setenv(name, "production")

    with pytest.raises(ValueError, match="SPO_AUDIT_KEY or SPO_AUDIT_KEYRING"):
        load_sealed_json(path)


def test_a_process_with_a_key_takes_signed_evidence_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An artefact that was edited and sealed anew has no valid signature."""
    monkeypatch.setenv("SPO_AUDIT_KEY", KEY)
    signed = sign_sealed_record(_sealed(), KEY)
    path = _write(tmp_path / "a.json", signed)
    assert load_sealed_json(path) == signed

    _write(path, _sealed())
    with pytest.raises(ValueError, match="not signed"):
        load_sealed_json(path)

    resealed = {**signed, **_sealed(threshold=0.9)}
    _write(path, resealed)
    with pytest.raises(ValueError, match="signature does not match"):
        load_sealed_json(path)


def test_a_former_key_of_the_ring_still_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a rotation the artefacts of the former key stay usable."""
    path = _write(tmp_path / "a.json", sign_sealed_record(_sealed(), OLD_KEY))
    monkeypatch.setenv("SPO_ENV", "production")
    monkeypatch.setenv("SPO_AUDIT_KEY", KEY)
    with pytest.raises(ValueError, match="key that this process does not have"):
        load_sealed_json(path)

    ring = json.dumps({key_id_for_secret(OLD_KEY): OLD_KEY})
    monkeypatch.setenv("SPO_AUDIT_KEYRING", ring)
    assert load_sealed_json(path)["threshold"] == 0.4


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"signature": None}, "not signed"),
        ({"signature_algorithm": "none"}, "not signed"),
        ({"signing_key_id": 7}, "key that this process does not have"),
        ({"signature": "0" * 64}, "signature does not match"),
        ({"signature": "podvrh-š"}, "signature does not match"),
    ],
)
def test_a_malformed_signature_is_refused(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    """Whatever stands in the fields of the signature, it has to verify."""
    path = _write(tmp_path / "a.json", {**sign_sealed_record(_sealed(), KEY), **change})

    with pytest.raises(ValueError, match=message):
        load_sealed_json(path, keys={key_id_for_secret(KEY): KEY})


def test_a_new_signature_replaces_the_old_one() -> None:
    """The hash stays, because it does not cover the signature."""
    first = sign_sealed_record(_sealed(), OLD_KEY)
    second = sign_sealed_record(first, KEY)

    assert second == sign_sealed_record(_sealed(), KEY)
    assert second["content_hash"] == first["content_hash"]
    with pytest.raises(ValueError, match="must not be empty"):
        sign_sealed_record(first, "")
    with pytest.raises(ValueError, match="no content_hash"):
        sign_sealed_record({"threshold": 1.0}, KEY)


def test_what_moved_into_the_core_keeps_its_public_name() -> None:
    """The services and the readers of evidence share one key ring and one switch."""
    assert network_security.is_production_mode is _deployment.is_production_mode
    for name in audit_signing.__all__:
        assert getattr(audit_signing, name) is getattr(_audit_keys, name)
    assert main.commands["evidence"] is evidence_commands.evidence


def _spo(*arguments: str) -> Result:
    """Run the command line."""
    return CliRunner().invoke(main, ["evidence", *arguments])


def test_the_shipped_operating_point_runs_in_production_once_signed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review, sign, and the monitor takes the file that it refused before."""
    monkeypatch.setenv("SPO_ENV", "production")
    monkeypatch.setenv("SPO_AUDIT_KEY", KEY)
    with pytest.raises(ValueError, match="spo evidence sign"):
        GridModalStreamMonitor.from_evidence(SHIPPED, rate=238.095)
    signed = tmp_path / "signed.json"

    answer = _spo("sign", str(SHIPPED), "--output", str(signed))

    assert answer.exit_code == 0, answer.output
    assert key_id_for_secret(KEY) in answer.output
    assert KEY not in answer.output
    monitor = GridModalStreamMonitor.from_evidence(signed, rate=238.095)
    modal = read_sealed_json(SHIPPED)["modal"]
    assert isinstance(modal, dict)
    assert monitor.threshold == modal["score_threshold"]
    verified = _spo("verify", str(signed))
    assert verified.exit_code == 0
    assert "valid" in verified.output
    assert _spo("verify", str(SHIPPED)).exit_code == 1


def test_the_commands_refuse_what_they_cannot_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a key, with a damaged file, or onto an existing file."""
    sound = _write(tmp_path / "sound.json", _sealed())
    damaged = _write(tmp_path / "damaged.json", {**_sealed(), "case": "b"})
    output = tmp_path / "out.json"

    assert (
        "SPO_AUDIT_KEY is required"
        in _spo("sign", str(sound), "--output", str(output)).output
    )
    assert "is required to verify" in _spo("verify", str(sound)).output
    monkeypatch.setenv("SPO_AUDIT_KEY", KEY)
    assert (
        "does not recompute"
        in _spo("sign", str(damaged), "--output", str(output)).output
    )
    assert not output.exists()
    before = sound.read_bytes()
    assert "exists already" in _spo("sign", str(sound), "--output", str(sound)).output
    assert sound.read_bytes() == before
    assert (
        "cannot be written"
        in _spo(
            "sign", str(sound), "--output", str(tmp_path / "none" / "out.json")
        ).output
    )
