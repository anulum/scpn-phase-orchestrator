# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Hardware I/O adapter

"""Real-time hardware I/O via BrainFlow (EEG, PPG, EMG) and SCADA/Modbus.

BrainFlow supports: OpenBCI, Muse, Emotiv, NeuroSky, BrainBit, Enobio,
and simulated boards for development. Install it with the extra ``brainflow``,
which needs Python 3.12 or later.

SCADA: Modbus TCP via pymodbus. Install: pip install pymodbus
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from importlib import import_module
from numbers import Integral
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._validation import non_negative_int
from scpn_phase_orchestrator.adapters._schema import (
    require_non_empty_str,
    require_register_number,
    require_tcp_port,
)

__all__ = [
    "BrainFlowAdapter",
    "ModbusAdapter",
    "SampleBuffer",
    "SimulatedBoardAdapter",
    "HAS_BRAINFLOW",
    "HAS_MODBUS",
]

FloatArray: TypeAlias = NDArray[np.float64]


def _positive_int(value: object, *, field: str) -> int:
    """Return ``value`` as a positive integer, else raise ``ValueError``."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        if field == "count":
            raise ValueError("count must be > 0")
        raise ValueError(f"{field} must be a positive integer")
    return int(value)


def _channel_index(value: object, *, n_channels: int) -> int:
    """Return the validated hardware channel index, else raise."""
    idx = non_negative_int(value, name="channel_idx")
    if idx >= n_channels:
        raise ValueError("channel_idx must be within configured channel range")
    return idx


def _has_non_real_numeric_alias(values: object) -> bool:
    """Return whether the value contains a non-real numeric alias."""
    array = np.asarray(values)
    if array.dtype == np.bool_ or np.issubdtype(array.dtype, np.complexfloating):
        return True
    if array.dtype == object:
        return any(
            isinstance(item, bool | np.bool_ | complex | np.complexfloating)
            for item in array.flat
        )
    return False


def _validated_frequencies(
    frequencies: FloatArray | None,
    *,
    n_channels: int,
) -> FloatArray:
    """Return the validated sampling frequencies, else raise."""
    if frequencies is None:
        return np.linspace(1.0, 40.0, n_channels, dtype=np.float64)
    if _has_non_real_numeric_alias(frequencies):
        raise ValueError("frequencies must contain real numeric values")
    array = np.asarray(frequencies, dtype=np.float64)
    if array.shape != (n_channels,):
        raise ValueError(f"frequencies must have shape ({n_channels},)")
    if not np.all(np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError("frequencies must contain finite positive values")
    return array.copy()


try:
    from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams
    from brainflow.exit_codes import BrainFlowError

    # BrainFlow ends the session of a board when any object for the board is
    # collected, also one that never opened it. Here only the adapter that opened
    # a session ends it.
    _Board: Any = type("_Board", (BoardShim,), {"__del__": lambda board: None})
    # Without an address BrainFlow searches the network for these boards, and up to
    # 5.24.0 it reads past the end of a reply (GHSA-xcq3-x878-x6p5). It then ends
    # with an error in every case, because no port is set either.
    _WIFI_SHIELD_BOARDS = (
        BoardIds.GANGLION_WIFI_BOARD.value,
        BoardIds.CYTON_WIFI_BOARD.value,
        BoardIds.CYTON_DAISY_WIFI_BOARD.value,
    )
    HAS_BRAINFLOW = True
except ImportError:
    HAS_BRAINFLOW = False

_EXCHANGE_ERRORS: tuple[type[Exception], ...] = (OSError,)
try:
    # type ignore: pymodbus is optional for hardware adapter deployments.
    from pymodbus.client import (  # type: ignore[import-not-found]
        ModbusTcpClient as _PymodbusTcpClient,  # pragma: no cover
    )

    ModbusTcpClient: Any = _PymodbusTcpClient
    _EXCHANGE_ERRORS += (import_module("pymodbus.exceptions").ModbusException,)
    HAS_MODBUS = True  # pragma: no cover
except ImportError:
    ModbusTcpClient = None
    HAS_MODBUS = False


@dataclass
class SampleBuffer:
    """Ring buffer for streaming sensor data."""

    capacity: int
    n_channels: int
    buffer: FloatArray = field(init=False)
    write_idx: int = field(init=False, default=0)
    count: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.capacity = _positive_int(self.capacity, field="capacity")
        self.n_channels = _positive_int(self.n_channels, field="n_channels")
        self.buffer = np.zeros((self.n_channels, self.capacity))

    def push(self, samples: FloatArray) -> None:
        """Push (n_channels, n_samples) into the ring buffer.

        Parameters
        ----------
        samples : FloatArray
            Sample block, shape ``(n_channels, n_samples)``.

        Raises
        ------
        ValueError
            If the sample block shape is invalid.
        """
        if samples.ndim != 2:
            raise ValueError(
                "samples must be a 2D array shaped (n_channels, n_samples)"
            )
        if samples.shape[0] != self.n_channels:
            raise ValueError(
                f"samples first dimension must match n_channels={self.n_channels}"
            )
        if _has_non_real_numeric_alias(samples):
            raise ValueError("samples must contain real numeric values")
        if not np.issubdtype(samples.dtype, np.number):
            raise ValueError("samples must be numeric")
        if not np.all(np.isfinite(samples)):
            raise ValueError("samples must contain only finite values")
        n_samples = samples.shape[1]
        for i in range(n_samples):
            self.buffer[:, self.write_idx % self.capacity] = samples[:, i]
            self.write_idx += 1
        self.count = min(self.count + n_samples, self.capacity)

    def get_recent(self, n: int) -> FloatArray:
        """Get the last n samples as (n_channels, n).

        Parameters
        ----------
        n : int
            Number of most-recent samples to return.

        Returns
        -------
        FloatArray
            A copy of the most recent ``n`` samples, shape ``(n_channels, n)``;
            fewer columns until that many were pushed.
        """
        n = _positive_int(n, field="n")
        n = min(n, self.count)
        if n == 0:
            return np.zeros((self.n_channels, 0))
        end = self.write_idx % self.capacity
        if end >= n:
            return self.buffer[:, end - n : end].copy()
        return np.concatenate(
            [self.buffer[:, self.capacity - (n - end) :], self.buffer[:, :end]],
            axis=1,
        )


def _end_session(board: Any) -> None:
    """End the session of a board unless it has ended already."""
    if board.is_prepared():
        board.release_session()


class BrainFlowAdapter:
    """Streams EEG/PPG/EMG data from BrainFlow-supported devices.

    Usage:
        adapter = BrainFlowAdapter(board_id=BoardIds.SYNTHETIC_BOARD)
        adapter.start()
        signal = adapter.get_channel_data(0, n_samples=256)
        adapter.stop()

    The samples are the newest that the board has sent. BrainFlow does not report a
    board that has stopped sending, so the adapter cannot either. The stream ends with
    ``stop``, with the adapter or with the program.

    Parameters
    ----------
    board_id : int
        Number of the board, one of ``brainflow.board_shim.BoardIds``.
    serial_port : str
        Serial port of the board, if it has one.
    buffer_size : int
        Samples that BrainFlow keeps for each channel.

    Raises
    ------
    ImportError
        If the package ``brainflow`` is not installed, or if it runs on Python 3.11
        with a release of setuptools that has no ``pkg_resources``.
    ValueError
        If no board with EEG channels has this number, if it is an OpenBCI WiFi
        Shield board, or if the buffer size is not a positive integer.
    OSError
        If this machine cannot load the native library of BrainFlow.
    """

    def __init__(
        self,
        board_id: int = 0,
        serial_port: str = "",
        buffer_size: int = 4096,
    ) -> None:
        if not HAS_BRAINFLOW:
            raise ImportError(
                "brainflow not installed. On Python 3.12 or later: "
                "pip install 'scpn-phase-orchestrator[brainflow]'"
            )
        self._buffer_size = _positive_int(buffer_size, field="buffer_size")
        params = BrainFlowInputParams()
        params.serial_port = serial_port
        try:
            self._eeg_channels: list[int] = BoardShim.get_eeg_channels(board_id)
            self._sample_rate = int(BoardShim.get_sampling_rate(board_id))
            self._board = _Board(board_id, params)
        except BrainFlowError as exc:
            raise ValueError("board_id is not a board with EEG channels") from exc
        if board_id in _WIFI_SHIELD_BOARDS:
            raise ValueError(
                "board_id is a WiFi Shield board, and the adapter has no setting "
                "for its network address"
            )
        self._session: weakref.finalize[..., BrainFlowAdapter] | None = None

    @property
    def _running(self) -> bool:
        """Whether this adapter has opened a session and not ended it."""
        return self._session is not None and self._session.alive

    @property
    def sample_rate(self) -> int:
        """Board sampling rate in Hz.

        Returns
        -------
        int
            Board sampling rate in Hz.
        """
        return self._sample_rate

    @property
    def eeg_channels(self) -> list[int]:
        """BrainFlow EEG channel indices for this board.

        Returns
        -------
        list[int]
            BrainFlow EEG channel indices for this board.
        """
        return list(self._eeg_channels)

    @property
    def n_channels(self) -> int:
        """Number of EEG channels.

        Returns
        -------
        int
            Number of EEG channels.
        """
        return len(self._eeg_channels)

    def start(self) -> None:
        """Prepare and start the data stream; a running stream goes on.

        Raises
        ------
        ConnectionError
            If the board does not answer, is in use or cannot stream. It is not
            left occupied.
        """
        if self._running:
            return
        try:
            self._board.prepare_session()
            self._session = weakref.finalize(self, _end_session, self._board)
            self._board.start_stream(self._buffer_size)
        except BrainFlowError as exc:
            self.stop()
            raise ConnectionError("BrainFlow could not start the board") from exc

    def stop(self) -> None:
        """Stop the stream and release the board session."""
        if self._session is not None:
            self._session()

    def get_channel_data(self, channel_idx: int, n_samples: int = 256) -> FloatArray:
        """Get recent samples from one EEG channel.

        Parameters
        ----------
        channel_idx : int
            Index of the EEG channel, from zero.
        n_samples : int
            Number of samples to return.

        Returns
        -------
        FloatArray
            Recent samples from the channel, the newest last; fewer than
            ``n_samples`` until the board has sent that many.

        Raises
        ------
        ValueError
            If the board has no such channel or the number is not positive.
        RuntimeError
            If the stream has not been started.
        ConnectionError
            If the session of the board has ended.
        """
        channel = _channel_index(channel_idx, n_channels=self.n_channels)
        samples: FloatArray = self._recent(n_samples)[self._eeg_channels[channel]]
        return samples

    def get_all_eeg(self, n_samples: int = 256) -> FloatArray:
        """Get recent samples from every EEG channel.

        Parameters
        ----------
        n_samples : int
            Number of samples to return.

        Returns
        -------
        FloatArray
            Recent samples, one row per EEG channel and the newest last; fewer than
            ``n_samples`` columns until the board has sent that many.

        Raises
        ------
        ValueError
            If the number of samples is not positive.
        RuntimeError
            If the stream has not been started.
        ConnectionError
            If the session of the board has ended.
        """
        return self._recent(n_samples)[self._eeg_channels]

    def _recent(self, n_samples: int) -> FloatArray:
        """Return the newest samples of every row that the board has."""
        count = _positive_int(n_samples, field="n_samples")
        if not self._running:
            raise RuntimeError("the board is not running; call start() first")
        try:
            data = self._board.get_current_board_data(count)
        except BrainFlowError as exc:
            raise ConnectionError("the session of the board has ended") from exc
        return np.asarray(data, dtype=np.float64)


class SimulatedBoardAdapter:
    """Generates synthetic sinusoidal signals for development without hardware.

    It has the methods of :class:`BrainFlowAdapter`, and like the real board it
    answers only between ``start`` and ``stop``. Its time does not run by itself:
    each read of a channel continues where the last one of that channel ended, so
    channels that are read one after another cover the same time.
    """

    def __init__(
        self,
        n_channels: int = 8,
        sample_rate: int = 256,
        frequencies: FloatArray | None = None,
    ) -> None:
        self._n_channels = _positive_int(n_channels, field="n_channels")
        self._sample_rate = _positive_int(sample_rate, field="sample_rate")
        self._freqs = _validated_frequencies(frequencies, n_channels=self._n_channels)
        self._read = np.zeros(self._n_channels, dtype=np.int64)
        self._running = False

    @property
    def sample_rate(self) -> int:
        """Simulated sampling rate in Hz.

        Returns
        -------
        int
            Simulated sampling rate in Hz.
        """
        return self._sample_rate

    @property
    def n_channels(self) -> int:
        """Number of simulated channels.

        Returns
        -------
        int
            Number of simulated channels.
        """
        return self._n_channels

    def start(self) -> None:
        """Begin at time zero; a running board goes on."""
        if self._running:
            return
        self._read[:] = 0
        self._running = True

    def stop(self) -> None:
        """Mark the simulated board as stopped."""
        self._running = False

    def get_channel_data(self, channel_idx: int, n_samples: int = 256) -> FloatArray:
        """Return synthetic sinusoidal samples for one channel.

        Parameters
        ----------
        channel_idx : int
            Index of the channel to read.
        n_samples : int
            Number of samples to return.

        Returns
        -------
        FloatArray
            The next samples of the channel, shape ``(n_samples,)``.

        Raises
        ------
        ValueError
            If the board has no such channel or the number is not positive.
        RuntimeError
            If the board has not been started.
        """
        channel_idx = _channel_index(channel_idx, n_channels=self._n_channels)
        n_samples = _positive_int(n_samples, field="n_samples")
        self._require_running()
        first = int(self._read[channel_idx])
        self._read[channel_idx] = first + n_samples
        t = np.arange(first, first + n_samples) / self._sample_rate
        return np.asarray(np.sin(2.0 * np.pi * self._freqs[channel_idx] * t))

    def get_all_eeg(self, n_samples: int = 256) -> FloatArray:
        """Return synthetic (n_channels, n_samples) sinusoidal data.

        Parameters
        ----------
        n_samples : int
            Number of samples to return.

        Returns
        -------
        FloatArray
            The samples after the newest that any channel has returned, shape
            ``(n_channels, n_samples)``.

        Raises
        ------
        ValueError
            If the number of samples is not positive.
        RuntimeError
            If the board has not been started.
        """
        n_samples = _positive_int(n_samples, field="n_samples")
        self._require_running()
        first = int(self._read.max())
        self._read[:] = first + n_samples
        t = np.arange(first, first + n_samples) / self._sample_rate
        return np.array([np.sin(2.0 * np.pi * f * t) for f in self._freqs])

    def _require_running(self) -> None:
        """Refuse a read outside ``start`` and ``stop``."""
        if not self._running:
            raise RuntimeError("the board is not running; call start() first")


class ModbusAdapter:
    """Reads SCADA/PLC registers via Modbus TCP for industrial control.

    Usage:
        adapter = ModbusAdapter("192.168.1.100", port=502)
        adapter.connect()
        values = adapter.read_holding_registers(0, count=10)
        adapter.disconnect()
    """

    def __init__(self, host: str, port: int = 502) -> None:
        if not HAS_MODBUS:
            msg = "pymodbus not installed. pip install pymodbus"
            raise ImportError(msg)
        host_text = require_non_empty_str(host, field="Modbus host")
        self._host = host_text
        self._port = require_tcp_port(port, field="Modbus port")
        self._client = ModbusTcpClient(host_text, port=self._port)

    def connect(self) -> None:
        """Open Modbus TCP connection.

        Raises
        ------
        ConnectionError
            If the device does not accept the connection.
        """
        if not self._client.connect():
            raise ConnectionError("Modbus connection failed")

    def disconnect(self) -> None:
        """Close Modbus TCP connection if open."""
        self._client.close()

    def read_holding_registers(self, address: int, count: int = 1) -> FloatArray:
        """Read holding registers, return as float64 array.

        Parameters
        ----------
        address : int
            Modbus register address, 0 to 65535.
        count : int
            Number of registers to read, 1 to 125.

        Returns
        -------
        FloatArray
            The register values as a float64 array.

        Raises
        ------
        ConnectionError
            If the connection fails or the device returns a Modbus error frame.
        ValueError
            If the address or the count is out of range.
        """
        address = require_register_number(address, field="address")
        count = _positive_int(count, field="count")
        if count > 125:
            raise ValueError("count must be at most 125")
        try:
            result = self._client.read_holding_registers(address, count=count)
        except _EXCHANGE_ERRORS:
            raise ConnectionError(f"Modbus read failed at address {address}") from None
        if result.isError():
            raise ConnectionError(f"Modbus read error at address {address}: {result}")
        return np.array(result.registers, dtype=np.float64)

    def write_register(self, address: int, value: int) -> bool:
        """Write a single holding register.

        Parameters
        ----------
        address : int
            Modbus register address, 0 to 65535.
        value : int
            Register value to write, 0 to 65535.

        Returns
        -------
        bool
            ``True`` when the write succeeds, ``False`` when the device refuses it.

        Raises
        ------
        ConnectionError
            If the connection fails, so that the outcome is unknown.
        ValueError
            If the address or the value is out of range.
        """
        address = require_register_number(address, field="address")
        value = require_register_number(value, field="value")
        try:
            result = self._client.write_register(address, value)
        except _EXCHANGE_ERRORS:
            raise ConnectionError(f"Modbus write failed at address {address}") from None
        return not result.isError()
