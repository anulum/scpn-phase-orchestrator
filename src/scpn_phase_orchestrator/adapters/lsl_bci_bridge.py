# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — LSL BCI Entrainment Bridge

"""Phase of one EEG rhythm from a Lab Streaming Layer stream.

The bridge connects to a named stream, keeps the newest samples of one channel in
a background thread and estimates the phase of one frequency band at the newest
sample. Without a current phase it raises an error and never returns a substitute.
Errors do not name the stream, so shared logs do not show it.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from math import ceil, isfinite
from numbers import Integral, Real
from typing import Any

import numpy as np

from scpn_phase_orchestrator.oscillators.endpoint_phase import (
    MIN_PERIODS,
    endpoint_phase,
    validate_band,
)

try:
    import pylsl

    HAS_LSL = True
except (ImportError, RuntimeError):
    # pylsl raises RuntimeError if it is installed without its native library.
    pylsl = None
    HAS_LSL = False

__all__ = ["LSLBCIBridge", "HAS_LSL"]


def _validate_stream_name(stream_name: str) -> str:
    """Return the validated LSL stream name, else raise."""
    if not isinstance(stream_name, str) or not stream_name:
        raise ValueError("stream_name must be a non-empty string")
    if any(ord(char) < 32 for char in stream_name):
        raise ValueError("stream_name must not contain control characters")
    return stream_name


def _validate_target_channel(target_channel: int) -> int:
    """Return the validated target channel, else raise."""
    if isinstance(target_channel, bool) or not isinstance(target_channel, Integral):
        raise ValueError("target_channel must be a non-negative integer")
    channel = int(target_channel)
    if channel < 0:
        raise ValueError("target_channel must be a non-negative integer")
    return channel


def _validate_seconds(value: float, field: str) -> float:
    """Return a positive, finite number of seconds, else raise."""
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(f"{field} must be a finite positive real value")
    return float(value)


class LSLBCIBridge:
    """Phase of one EEG rhythm from a Lab Streaming Layer (LSL) stream.

    Parameters
    ----------
    stream_name : str
        Name of the LSL stream.
    target_channel : int
        Index of the EEG channel, from zero.
    buffer_size_s : float
        Length of the window in seconds. It must hold two periods of the lowest
        frequency of the band.
    band_hz : tuple[float, float]
        Lowest and highest frequency of the rhythm; alpha by default.
    max_sample_age_s : float
        Seconds without a sample after which there is no current phase and the
        window starts again.

    Attributes
    ----------
    sampling_rate : float
        Nominal rate of the connected stream in hertz.
    """

    def __init__(
        self,
        stream_name: str = "EEG",
        target_channel: int = 0,
        buffer_size_s: float = 2.0,
        *,
        band_hz: tuple[float, float] = (8.0, 12.0),
        max_sample_age_s: float = 0.5,
    ):
        self.stream_name = _validate_stream_name(stream_name)
        self.target_channel = _validate_target_channel(target_channel)
        self.buffer_size_s = _validate_seconds(buffer_size_s, "buffer_size_s")
        self.band_hz = validate_band(band_hz)
        self.max_sample_age_s = _validate_seconds(max_sample_age_s, "max_sample_age_s")
        if self.buffer_size_s * self.band_hz[0] < MIN_PERIODS:
            raise ValueError(
                "buffer_size_s must hold two periods of the lowest frequency"
            )

        self._control = threading.Lock()
        self._inlet: Any = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._samples: deque[float] = deque()
        self._newest = 0.0

    @property
    def is_running(self) -> bool:
        """Whether samples are being captured; false after the stream has ended."""
        thread = self._thread
        return thread is not None and thread.is_alive()

    def connect(self, timeout: float = 5.0) -> bool:
        """Resolve and connect to the LSL stream.

        Parameters
        ----------
        timeout : float
            Seconds to wait for the stream, and then for its description.

        Returns
        -------
        bool
            ``True`` when connected; ``False`` when LSL is not installed, there is
            no such stream, or it has no regular sample rate.

        Raises
        ------
        ValueError
            If the timeout is not a positive number, the stream carries text or
            does not have the channel, or the band does not fit its sample rate.
        RuntimeError
            If samples are being captured; stop the capture first.
        """
        timeout = _validate_seconds(timeout, "connect_timeout")
        with self._control:
            if self.is_running:
                raise RuntimeError("stop the capture before connecting again")
            return self._connect(timeout)

    def _connect(self, timeout: float) -> bool:
        """Connect with the control lock held."""
        if pylsl is None:
            return False
        try:
            streams = pylsl.resolve_byprop("name", self.stream_name, timeout=timeout)
            if not streams:
                return False
            inlet = pylsl.StreamInlet(streams[0])
            info = inlet.info(timeout=timeout)
        except RuntimeError:
            return False
        rate = float(info.nominal_srate())
        if not (isfinite(rate) and rate > 0.0):
            return False
        if info.channel_format() == pylsl.cf_string:
            raise ValueError("the stream carries text, not samples")
        if self.target_channel >= info.channel_count():
            raise ValueError("target_channel is not a channel of the stream")
        if self.band_hz[1] >= rate / 2.0:
            raise ValueError("band_hz must lie below half of the stream's sample rate")
        with self._lock:
            self._samples = deque(maxlen=ceil(self.buffer_size_s * rate))
        self.sampling_rate = rate
        self._inlet = inlet
        return True

    def start(self) -> None:
        """Start the background capture; connect first if necessary.

        A capture that is already running goes on. After the end of a stream this
        connects again.

        Raises
        ------
        RuntimeError
            If there is no connection to the stream.
        ValueError
            If the channel or the band does not fit the stream, or it carries text.
        """
        with self._control:
            if self.is_running:
                return
            if self._inlet is None and not self._connect(5.0):
                raise RuntimeError(
                    "Could not connect to configured LSL stream "
                    "(check stream configuration)"
                )
            self._stop = threading.Event()
            self._thread = threading.Thread(
                target=self._capture_loop, args=(self._inlet, self._stop), daemon=True
            )
            self._inlet = None
            self._thread.start()

    def stop(self) -> None:
        """Stop the capture, disconnect and forget the samples."""
        with self._control:
            self._stop.set()
            if self._thread is not None:
                self._thread.join()
                self._thread = None
            self._inlet = None

    def get_instantaneous_phase(self) -> float:
        """Return the phase of the rhythm at the newest sample.

        The phase is zero at a maximum of the rhythm. It belongs to the time of the
        newest sample; the rhythm goes on while the sample travels.

        Returns
        -------
        float
            Phase in ``[0, 2 * pi)``.

        Raises
        ------
        RuntimeError
            If there is no current phase: the window is not full yet, the newest
            sample is too old, the stream has ended, or the channel has nothing
            measurable in the band.
        """
        with self._lock:
            full = len(self._samples) == self._samples.maxlen
            signal = np.array(self._samples, dtype=np.float64)
            age = time.monotonic() - self._newest
        if not full:
            raise RuntimeError("no current phase: the window is not full")
        if age > self.max_sample_age_s:
            raise RuntimeError("no current phase: the newest sample is too old")
        try:
            return endpoint_phase(signal, self.sampling_rate, self.band_hz)
        except ValueError:
            raise RuntimeError(
                "no current phase: the channel has nothing measurable in the band"
            ) from None

    def _capture_loop(self, inlet: Any, stop: threading.Event) -> None:
        """Read samples until the capture is stopped or the stream ends."""
        while not stop.is_set():
            try:
                sample, timestamp = inlet.pull_sample(timeout=0.1)
            except RuntimeError:
                break
            if sample is None:
                continue
            value = float(sample[self.target_channel])
            now = time.monotonic()
            with self._lock:
                # A gap in the window would shift the phase of every later sample.
                if now - self._newest > self.max_sample_age_s:
                    self._samples.clear()
                if isfinite(value) and isfinite(timestamp) and timestamp >= 0.0:
                    self._samples.append(value)
                    self._newest = now
                else:
                    self._samples.clear()
        with self._lock:
            self._samples.clear()
