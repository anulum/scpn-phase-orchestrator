# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Modbus TCP adapter tests

"""Contracts of the plain Modbus TCP adapter with a real device."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.adapters import ModbusAdapter
from tests.modbus_device import HOST, Device


def test_registers_are_read_and_written() -> None:
    """Values reach the caller as float64 and writes reach the device."""
    with Device() as device:
        adapter = ModbusAdapter(HOST, device.port)
        adapter.connect()
        values = adapter.read_holding_registers(5, count=2)
        assert values.dtype == np.float64
        assert values.tolist() == [4711.0, 7.0]
        assert adapter.write_register(6, 65535) is True
        assert adapter.read_holding_registers(6).tolist() == [65535.0]
        adapter.disconnect()
        adapter.disconnect()
        assert device.registers == {5: 4711, 6: 65535}
        assert len(device.clients) == 1


def test_registers_are_read_inside_a_running_event_loop() -> None:
    """A server calls the adapter from a coroutine; pymodbus 3.17 has its own loop."""

    async def read(port: int) -> NDArray[np.float64]:
        adapter = ModbusAdapter(HOST, port)
        adapter.connect()
        try:
            return adapter.read_holding_registers(5, count=2)
        finally:
            adapter.disconnect()

    with Device() as device:
        assert asyncio.run(read(device.port)).tolist() == [4711.0, 7.0]


def test_refused_read_gives_an_error_and_no_values() -> None:
    """Registers that the device does not have are never reported as zero."""
    with Device() as device:
        adapter = ModbusAdapter(HOST, device.port)
        with pytest.raises(ConnectionError, match="Modbus read error at address 6"):
            adapter.read_holding_registers(6, count=2)
        assert adapter.write_register(7, 1) is False
        assert adapter.read_holding_registers(5).tolist() == [4711.0]
        adapter.disconnect()
        assert device.registers == {5: 4711, 6: 7}


def test_lost_device_is_a_connection_error() -> None:
    """A lost connection has no other result than an error."""
    with Device() as device:
        adapter = ModbusAdapter(HOST, device.port)
        adapter.connect()
        device.hangs_up = True
        with pytest.raises(ConnectionError, match="Modbus read failed at address 5"):
            adapter.read_holding_registers(5)
        with pytest.raises(ConnectionError, match="Modbus write failed at address 5"):
            adapter.write_register(5, 1)
        device.hangs_up = False
        assert adapter.read_holding_registers(5).tolist() == [4711.0]
        adapter.disconnect()


def test_connect_reports_that_nobody_answers() -> None:
    """A failed connection is not taken for an open one."""
    with Device() as device:
        port = device.port
    adapter = ModbusAdapter(HOST, port)
    with pytest.raises(ConnectionError, match="^Modbus connection failed$"):
        adapter.connect()


@pytest.mark.parametrize("number", [-1, 65536, True, 1.5, "5"])
def test_numbers_outside_sixteen_bits_never_reach_the_device(number: int) -> None:
    """Addresses and values are checked before anything is sent."""
    with Device() as device:
        adapter = ModbusAdapter(HOST, device.port)
        with pytest.raises(ValueError, match="address must be"):
            adapter.read_holding_registers(number)
        with pytest.raises(ValueError, match="address must be"):
            adapter.write_register(number, 1)
        with pytest.raises(ValueError, match="value must be"):
            adapter.write_register(5, number)
        assert device.clients == []


@pytest.mark.parametrize("count", [0, -1, 126, True, 1.5])
def test_count_has_the_limits_of_the_protocol(count: int) -> None:
    """One request can ask for 1 to 125 registers."""
    with Device() as device:
        adapter = ModbusAdapter(HOST, device.port)
        with pytest.raises(ValueError, match="count must be"):
            adapter.read_holding_registers(5, count=count)
        assert device.clients == []


@pytest.mark.parametrize(
    ("host", "port", "message"),
    [
        ("   ", 502, "Modbus host"),
        (HOST, 0, "Modbus port"),
        (HOST, 70000, "Modbus port"),
    ],
)
def test_invalid_address_is_refused(host: str, port: int, message: str) -> None:
    """Host and port are checked when the adapter is made."""
    with pytest.raises(ValueError, match=message):
        ModbusAdapter(host, port)
