# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Modbus TLS adapter tests

"""Contracts of the Modbus/TLS adapter with a real device and real certificates."""

from __future__ import annotations

import importlib.util
import ipaddress
import ssl
import sys
from pathlib import Path

import pytest
from cryptography import x509

from scpn_phase_orchestrator.adapters import modbus_tls
from scpn_phase_orchestrator.adapters.modbus_tls import SecureModbusAdapter
from tests.local_pki import issue
from tests.modbus_device import HOST, Device


@pytest.fixture(scope="module")
def pki(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a folder with an authority, a client and three devices.

    ``device`` is named after the test host, ``elsewhere`` after another one,
    and ``stranger`` comes from an authority that the client does not know.
    """
    folder = tmp_path_factory.mktemp("pki")
    here: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address(HOST)),
    ]
    authority = issue(folder, "authority", [], None)
    issue(folder, "client", [], authority)
    issue(folder, "device", here, authority)
    issue(folder, "elsewhere", [x509.DNSName("plc.example")], authority)
    issue(folder, "stranger", here, issue(folder, "unknown", [], None))
    return folder


def _device(pki: Path, certificate: str) -> Device:
    """Start a device that admits only clients of the authority."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pki / f"{certificate}.pem", pki / f"{certificate}.key")
    context.load_verify_locations(pki / "authority.pem")
    context.verify_mode = ssl.CERT_REQUIRED
    return Device(context)


def _adapter(pki: Path, device: Device, host: str = HOST) -> SecureModbusAdapter:
    """Connect to the device as the client that it admits."""
    return SecureModbusAdapter(
        host,
        device.port,
        pki / "client.pem",
        pki / "client.key",
        pki / "authority.pem",
    )


@pytest.mark.parametrize("host", [HOST, "localhost"])
def test_registers_are_read_and_written_over_mutual_tls(pki: Path, host: str) -> None:
    """The device sees the client's certificate and one lasting connection."""
    with _device(pki, "device") as device:
        with _adapter(pki, device, host) as adapter:
            assert adapter.validate_connection()
            assert adapter.read_register(5) == 4711
            adapter.write_register(5, 65535)
            assert adapter.read_register(5) == 65535
        assert not adapter.validate_connection()
        assert device.registers == {5: 65535, 6: 7}
        assert device.clients == [((("commonName", "client"),),)]


@pytest.mark.parametrize("certificate", ["elsewhere", "stranger"])
def test_device_with_the_wrong_certificate_is_refused(
    pki: Path, certificate: str
) -> None:
    """A certificate for another host or from another authority ends the attempt."""
    with _device(pki, certificate) as device:
        with pytest.raises(ConnectionError) as refused:
            _adapter(pki, device)
        assert device.clients == []
    assert str(refused.value) == "Modbus TLS connection failed"


def test_host_name_is_part_of_the_check(tmp_path: Path) -> None:
    """The name that the caller gives is checked, not only the authority."""
    authority = issue(tmp_path, "authority", [], None)
    issue(tmp_path, "client", [], authority)
    issue(tmp_path, "device", [x509.DNSName("localhost")], authority)
    with _device(tmp_path, "device") as device:
        with _adapter(tmp_path, device, "localhost") as adapter:
            assert adapter.read_register(5) == 4711
        with pytest.raises(ConnectionError, match="^Modbus TLS connection failed$"):
            _adapter(tmp_path, device, HOST)


def test_without_a_bundle_the_trust_store_of_the_system_decides(
    pki: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The authority of the device has to be in the system's store."""
    identity = (pki / "client.pem", pki / "client.key")
    with _device(pki, "device") as device:
        with pytest.raises(ConnectionError, match="^Modbus TLS connection failed$"):
            SecureModbusAdapter(HOST, device.port, *identity)
        monkeypatch.setenv("SSL_CERT_FILE", str(pki / "authority.pem"))
        with SecureModbusAdapter(HOST, device.port, *identity) as adapter:
            assert adapter.read_register(5) == 4711


def test_error_answer_of_the_device_is_reported(pki: Path) -> None:
    """A register that the device does not have gives an error with its address."""
    with _device(pki, "device") as device, _adapter(pki, device) as adapter:
        with pytest.raises(ConnectionError, match="Modbus read error at address 9"):
            adapter.read_register(9)
        with pytest.raises(ConnectionError, match="Modbus write error at address 9"):
            adapter.write_register(9, 1)
        assert adapter.read_register(5) == 4711


def test_lost_device_is_a_connection_error_until_it_answers_again(pki: Path) -> None:
    """No exception of the library reaches the caller; the next call reconnects."""
    with _device(pki, "device") as device, _adapter(pki, device) as adapter:
        device.hangs_up = True
        with pytest.raises(ConnectionError, match="address 5"):
            adapter.read_register(5)
        with pytest.raises(ConnectionError, match="address 5"):
            adapter.write_register(5, 1)
        device.hangs_up = False
        assert adapter.read_register(5) == 4711
        device.stop()
        with pytest.raises(ConnectionError, match="address 5"):
            adapter.read_register(5)


@pytest.mark.parametrize("number", [-1, 65536, True, 1.5, "5", None])
def test_numbers_outside_sixteen_bits_never_reach_the_device(
    pki: Path, number: int
) -> None:
    """Addresses and values are checked before anything is sent."""
    with _device(pki, "device") as device, _adapter(pki, device) as adapter:
        with pytest.raises(ValueError, match="address must be"):
            adapter.read_register(number)
        with pytest.raises(ValueError, match="address must be"):
            adapter.write_register(number, 1)
        with pytest.raises(ValueError, match="value must be"):
            adapter.write_register(5, number)
        assert device.registers == {5: 4711, 6: 7}


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("client.pem", "TLS certificate not found: client.pem"),
        ("client.key", "TLS key not found: client.key"),
        ("authority.pem", "TLS CA bundle not found: authority.pem"),
    ],
)
def test_missing_file_is_named_without_its_folder(
    pki: Path, tmp_path: Path, missing: str, message: str
) -> None:
    """The message does not show where key material is kept."""
    files = [
        (tmp_path if name == missing else pki) / name
        for name in ("client.pem", "client.key", "authority.pem")
    ]
    with pytest.raises(ConnectionError) as error:
        SecureModbusAdapter(HOST, 802, *files)
    assert str(error.value) == message


def test_unreadable_key_material_is_reported_without_details(
    pki: Path, tmp_path: Path
) -> None:
    """A file that holds no certificate gives one fixed message."""
    broken = tmp_path / "client.pem"
    broken.write_text("not a certificate", encoding="utf-8")
    with pytest.raises(ConnectionError) as error:
        SecureModbusAdapter(HOST, 802, broken, pki / "client.key")
    assert str(error.value) == "TLS context creation failed"


def test_without_pymodbus_the_adapter_says_what_to_install(
    pki: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The module imports without the optional package."""
    monkeypatch.setitem(sys.modules, "pymodbus.client", None)
    spec = importlib.util.spec_from_file_location("no_pymodbus", modbus_tls.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.HAS_PYMODBUS is False
    assert modbus_tls.HAS_PYMODBUS is True
    with pytest.raises(ConnectionError, match="Install: pip install pymodbus"):
        module.SecureModbusAdapter(HOST, 802, pki / "client.pem", pki / "client.key")
