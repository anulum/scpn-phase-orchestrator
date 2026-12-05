# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — historical Fusion review envelope receiver tests

"""The pinned historical Fusion TORAX envelope is received without any skip."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import runpy
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from scpn_phase_orchestrator import reactor_semantics as spo
from tools import fusion_installed_exchange as exchange

FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "fusion_torax_review"
    / "torax_runtime_review_envelope_v1.json"
)


def _payload() -> bytes:
    """Return the pinned envelope bytes."""
    return exchange.read_pinned_fixture(FIXTURE)


def test_fixture_is_the_pinned_envelope() -> None:
    """The committed fixture has exactly the pinned digest."""
    assert hashlib.sha256(_payload()).hexdigest() == exchange.SOURCE_SHA256


def test_changed_fixture_bytes_are_refused_before_parsing(tmp_path: Path) -> None:
    """A changed byte is refused before the envelope is read as JSON."""
    tampered = tmp_path / "envelope.json"
    tampered.write_bytes(b"not json" + _payload())
    with pytest.raises(exchange.ExchangeError, match="differ from the pinned envelope"):
        exchange.read_pinned_fixture(tampered)


def test_receiver_procedure_on_the_historical_envelope() -> None:
    """The declared historical release decodes it; every default path refuses it."""
    receipt = exchange.receive(_payload())
    assert receipt["handoff_sha256"] == exchange.HANDOFF_SHA256
    assert receipt["observables"] == receipt["semantics"] == 12
    assert receipt["authority"] == "review_only"
    assert receipt["actionable"] is False
    assert receipt["source_revision"] == "fae449cd1d1fd1aaf8871411a4e3d63aa4c832d3"
    assert receipt["historical_registry"] == [
        "1.0.0",
        "786d9542ce76c56dd7748fa948b17efed6c073525e527ce90e6d5e29a2d00090",
    ]
    assert receipt["active_registry"] == [
        spo.DEFAULT_REACTOR_REGISTRY.version,
        spo.DEFAULT_REACTOR_REGISTRY.digest,
    ]
    assert receipt["active_registry"][0] != receipt["historical_registry"][0]
    assert receipt["rejections"] == exchange.EXPECTED_REFUSALS


def test_refusal_helper_requires_exactly_a_value_error() -> None:
    """An accepted input, or another error type, fails the procedure."""

    def accepts() -> object:
        return None

    def raises_subclass() -> object:
        raise UnicodeDecodeError("utf-8", b"x", 0, 1, "bad")

    def raises_value_error() -> object:
        raise ValueError("refused")

    with pytest.raises(exchange.ExchangeError, match="accepted an input"):
        exchange._refusal(accepts)
    with pytest.raises(exchange.ExchangeError, match="UnicodeDecodeError"):
        exchange._refusal(raises_subclass)
    assert exchange._refusal(raises_value_error) == "refused"


def _install_fake_producer(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> None:
    """Install a fake ``scpn_fusion.integrations.torax`` module."""
    torax = types.ModuleType("scpn_fusion.integrations.torax")
    functions: dict[str, Any] = {
        "review_envelope_from_bytes": lambda payload, expected_sha256: payload,
        "review_envelope_to_bytes": lambda record: record,
        "review_envelope_sha256": lambda record: hashlib.sha256(record).hexdigest(),
        **overrides,
    }
    for name, value in functions.items():
        setattr(torax, name, value)
    integrations = types.ModuleType("scpn_fusion.integrations")
    vars(integrations)["torax"] = torax
    monkeypatch.setitem(sys.modules, "scpn_fusion", types.ModuleType("scpn_fusion"))
    monkeypatch.setitem(sys.modules, "scpn_fusion.integrations", integrations)
    monkeypatch.setitem(sys.modules, "scpn_fusion.integrations.torax", torax)


def test_producer_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the distribution and its package there is no producer to run."""
    monkeypatch.setitem(sys.modules, "scpn_fusion", None)
    monkeypatch.setattr(exchange, "_version", lambda name: None)
    assert exchange.produce(_payload()) is None


def test_distribution_without_its_package_is_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Installed metadata with the package missing is not an absent producer."""
    monkeypatch.setitem(sys.modules, "scpn_fusion", None)
    monkeypatch.setattr(exchange, "_version", lambda name: exchange.PRODUCER_VERSION)
    with pytest.raises(exchange.ExchangeError, match="installed without its package"):
        exchange.produce(_payload())


def test_present_package_that_cannot_be_imported_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A discovered package whose TORAX module cannot be imported fails."""
    monkeypatch.setitem(sys.modules, "scpn_fusion", types.ModuleType("scpn_fusion"))
    monkeypatch.setitem(sys.modules, "scpn_fusion.integrations", None)
    for version in (exchange.PRODUCER_VERSION, None):
        monkeypatch.setattr(exchange, "_version", lambda name, v=version: v)
        expected = (
            "cannot be imported" if version else "without the scpn-fusion distribution"
        )
        with pytest.raises(exchange.ExchangeError, match=expected):
            exchange.produce(_payload())


def test_discovery_counts_an_undescribable_module_as_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A module that exists but cannot be described is never treated as absent."""
    assert exchange._discoverable("json") is True
    assert exchange._discoverable("scpn_no_such_top_level_module") is False

    def broken(name: str) -> object:
        raise ImportError(name)

    monkeypatch.setattr(importlib.util, "find_spec", broken)
    assert exchange._discoverable("anything") is True


def test_package_without_its_distribution_is_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An importable TORAX package without the distribution fails."""
    _install_fake_producer(monkeypatch)
    monkeypatch.setattr(exchange, "_version", lambda name: None)
    with pytest.raises(
        exchange.ExchangeError, match="without the scpn-fusion distribution"
    ):
        exchange.produce(_payload(), require_installed=False)


@pytest.mark.parametrize(
    ("module_file", "admitted"),
    [
        (str(Path(sys.prefix) / "lib" / "torax.py"), True),
        ("/elsewhere/torax.py", False),
    ],
)
def test_producer_must_come_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, module_file: str, admitted: bool
) -> None:
    """The producer package is accepted only from the environment's prefix."""
    _install_fake_producer(monkeypatch, __file__=module_file)
    monkeypatch.setattr(exchange, "_version", lambda name: exchange.PRODUCER_VERSION)
    if admitted:
        assert exchange.produce(_payload()) == (_payload(), module_file)
    else:
        with pytest.raises(
            exchange.ExchangeError, match="not imported from the installed"
        ):
            exchange.produce(_payload())


def test_producer_re_emits_the_exact_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pinned producer release must re-emit the envelope byte for byte."""
    _install_fake_producer(monkeypatch)
    monkeypatch.setattr(exchange, "_version", lambda name: exchange.PRODUCER_VERSION)
    assert exchange.produce(_payload(), require_installed=False) == (_payload(), None)


@pytest.mark.parametrize(
    ("version", "overrides", "message"),
    [
        ("4.0.0", {}, "not the pinned release"),
        (
            "4.1.0",
            {"review_envelope_to_bytes": lambda record: record + b" "},
            "exact envelope bytes",
        ),
        (
            "4.1.0",
            {"review_envelope_sha256": lambda record: "0" * 64},
            "producer digest differs",
        ),
        (
            "4.1.0",
            {"review_envelope_to_bytes": lambda record: "text"},
            "did not emit bytes",
        ),
    ],
)
def test_producer_deviations_fail(
    monkeypatch: pytest.MonkeyPatch,
    version: str,
    overrides: dict[str, Any],
    message: str,
) -> None:
    """Another release, other bytes or another digest fail the exchange."""
    _install_fake_producer(monkeypatch, **overrides)
    monkeypatch.setattr(exchange, "_version", lambda name: version)
    with pytest.raises(exchange.ExchangeError, match=message):
        exchange.produce(_payload(), require_installed=False)


def test_version_of_a_missing_distribution_is_none() -> None:
    """A distribution that is not installed has no version."""
    assert exchange._version("scpn-no-such-distribution") is None


def test_installed_location_check() -> None:
    """Only a module under the environment prefix counts as installed."""
    assert exchange._installed_under_prefix(None) is False
    assert (
        exchange._installed_under_prefix(str(Path(sys.prefix) / "lib" / "x.py")) is True
    )
    assert exchange._installed_under_prefix("/definitely/elsewhere/x.py") is False


@pytest.mark.parametrize(
    ("produced", "mode", "outcome"),
    [
        (False, "absent", "absent; archived bytes replayed"),
        (True, "required", "re-emitted exact bytes"),
        (False, "required", "producer is not installed"),
        (True, "absent", "producer is installed in the receiver-only environment"),
    ],
)
def test_run_modes(
    monkeypatch: pytest.MonkeyPatch, produced: bool, mode: str, outcome: str
) -> None:
    """Each lane requires exactly its producer state and reports no skip."""
    payload = _payload()
    monkeypatch.setattr(
        exchange,
        "produce",
        lambda data, **_: (
            (payload, str(Path(sys.prefix) / "t.py")) if produced else None
        ),
    )
    if outcome.startswith(("absent;", "re-emitted")):
        receipt = exchange.run(FIXTURE, producer=mode, require_installed=False)
        assert receipt["producer"] == outcome
        assert receipt["skipped"] == 0
        assert receipt["handoff_sha256"] == exchange.HANDOFF_SHA256
    else:
        with pytest.raises(exchange.ExchangeError, match=outcome):
            exchange.run(FIXTURE, producer=mode, require_installed=False)


def test_run_requires_an_installed_receiver(monkeypatch: pytest.MonkeyPatch) -> None:
    """A receiver imported from a checkout fails the installed lane."""
    monkeypatch.setattr(exchange, "_installed_under_prefix", lambda module_file: False)
    with pytest.raises(
        exchange.ExchangeError, match="not imported from the installed environment"
    ):
        exchange.run(FIXTURE, producer="absent")


def test_run_detects_a_fixture_changed_during_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The fixture bytes are read again after the exchange and must be unchanged."""
    copy = tmp_path / "envelope.json"
    copy.write_bytes(_payload())
    real_receive = exchange.receive

    def receive_then_change(data: bytes) -> dict[str, Any]:
        result = real_receive(data)
        copy.write_bytes(b"changed")
        return result

    monkeypatch.setattr(exchange, "produce", lambda data, **_: None)
    monkeypatch.setattr(exchange, "receive", receive_then_change)
    with pytest.raises(exchange.ExchangeError, match="differ from the pinned envelope"):
        exchange.run(copy, producer="absent", require_installed=False)


def test_main_prints_the_receipt_or_the_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command prints a JSON receipt (exit 0) or names the failure (exit 1)."""
    monkeypatch.setattr(exchange, "produce", lambda data, **_: None)
    arguments = [
        "--fixture",
        str(FIXTURE),
        "--producer",
        "absent",
        "--allow-source-checkout",
    ]
    assert exchange.main(arguments) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["skipped"] == 0
    assert (
        exchange.main(
            [
                "--fixture",
                str(FIXTURE),
                "--producer",
                "required",
                "--allow-source-checkout",
            ]
        )
        == 1
    )
    assert "producer is not installed" in capsys.readouterr().err


def test_module_entry_point_exits_with_the_command_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Running the file as a script exits with ``main``'s status."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "fusion_installed_exchange.py",
            "--fixture",
            str(FIXTURE),
            "--producer",
            "required",
            "--allow-source-checkout",
        ],
    )
    monkeypatch.setitem(sys.modules, "scpn_fusion", None)
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(exchange.__file__, run_name="__main__")
    assert stopped.value.code == 1


def test_location_records() -> None:
    """Locations are recorded relative to the prefix; an absent module has none.

    The probe directory does not exist, so resolving the path keeps its spelling
    on every platform (a Windows environment spells its library ``Lib``).
    """
    assert exchange._location(None) is None
    assert exchange._location("/elsewhere/x.py") == "outside the environment prefix"
    probe = Path(sys.prefix) / "spo-location-probe" / "x.py"
    assert exchange._location(str(probe)) == "spo-location-probe/x.py"


def test_receipt_names_the_locations(monkeypatch: pytest.MonkeyPatch) -> None:
    """The receipt keeps where the receiver and the producer were imported from."""
    monkeypatch.setattr(exchange, "produce", lambda data, **_: None)
    receipt = exchange.run(FIXTURE, producer="absent", require_installed=False)
    assert set(receipt["locations"]) == {"receiver", "producer"}
    assert receipt["locations"]["receiver"] is not None
    assert receipt["locations"]["producer"] is None
