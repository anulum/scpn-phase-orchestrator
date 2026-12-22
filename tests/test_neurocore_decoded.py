# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — decoded NeuroCore capture reader tests

"""The decoded capture reader reports exact layer rates and refuses undeclared captures.

Captures are built here from the ``phase_decoded_1`` specification as real byte
strings: UTF-8 JSON, little-endian int16 samples and 0/1 raster cells.
"""

from __future__ import annotations

import json
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from scpn_phase_orchestrator.adapters.neurocore_decoded import (
    CELL_LIMIT,
    COMPONENT_LIMIT,
    DecodedCaptureError,
    read_decoded_capture,
)

CHANNELS = ["c0", "c1", "c2", "c3"]


def _metadata(rows: int, **changes: Any) -> dict[str, Any]:
    """Return phase_decoded_1 metadata for a 1 MHz clock and 1 ms rows."""
    metadata: dict[str, Any] = {
        "profile": "phase_decoded_1",
        "capture_id": "window",
        "tick_hz": 1_000_000,
        "timestamp_origin": 0,
        "ticks_per_sample": 1000,
        "window_stop_tick": rows * 1000,
        "channels": list(CHANNELS),
        "layer_count": 4,
        "channel_to_layer": {label: i for i, label in enumerate(CHANNELS)},
    }
    metadata.update(changes)
    return metadata


def _capture(
    spikes: np.ndarray, meta: dict[str, Any], **packet_changes: Any
) -> tuple[bytes, bytes, bytes]:
    """Encode one capture: packet JSON, int16 LE waveform and raster cells."""
    rows, columns = spikes.shape
    packet: dict[str, Any] = {
        "schema_version": "scpn_neurocore.datastream.v1",
        "waveform_shape": [rows, columns],
        "spike_shape": [rows, columns],
        "metadata": meta,
    }
    packet.update(packet_changes)
    wave = (np.arange(rows * columns, dtype=np.int16) - 3).reshape(rows, columns)
    return (
        json.dumps(packet).encode(),
        wave.astype("<i2").tobytes(),
        spikes.astype(np.uint8).tobytes(),
    )


def _spikes(rows: int, events: list[tuple[int, int]]) -> np.ndarray:
    """Return a raster with a spike at each (row, column)."""
    cells = np.zeros((rows, len(CHANNELS)), dtype=np.uint8)
    for row, column in events:
        cells[row, column] = 1
    return cells


def test_one_layer_per_channel_gives_exact_rates() -> None:
    """61 rows of 1 ms: rates are spikes per second, exactly."""
    events = [(r, 0) for r in range(1, 61, 2)] + [(r, 1) for r in (3, 7, 11)]
    spikes = _spikes(61, events)
    capture = read_decoded_capture(*_capture(spikes, _metadata(61)))
    assert (capture.start_ns, capture.stop_ns) == (0, 61_000_000)
    assert capture.spike_counts == (30, 3, 0, 0)
    assert capture.rates_hz == (
        Fraction(30_000, 61),
        Fraction(3_000, 61),
        Fraction(0),
        Fraction(0),
    )
    assert capture.rates_hz_float == pytest.approx((30_000 / 61, 3_000 / 61, 0, 0))
    assert capture.channels == tuple(CHANNELS)


def test_shared_layers_divide_by_their_columns() -> None:
    """Three columns in layer 0 share its rate; layer 1 has one column."""
    metadata = _metadata(
        10, layer_count=2, channel_to_layer={"c0": 0, "c1": 0, "c2": 0, "c3": 1}
    )
    spikes = _spikes(10, [(0, 0), (1, 1), (2, 2), (3, 2), (4, 3)])
    capture = read_decoded_capture(*_capture(spikes, metadata))
    assert capture.columns_per_layer == (3, 1)
    assert capture.spike_counts == (4, 1)
    assert capture.rates_hz == (Fraction(4 * 1000, 3 * 10), Fraction(1000, 10))


def test_a_silent_window_after_a_pre_monitor_origin() -> None:
    """A window that starts 6 ms in and holds no spike reports zero rates."""
    metadata = _metadata(11, timestamp_origin=6000, window_stop_tick=6000 + 11_000)
    capture = read_decoded_capture(*_capture(_spikes(11, []), metadata))
    assert (capture.start_ns, capture.stop_ns) == (6_000_000, 17_000_000)
    assert capture.rates_hz == (Fraction(0),) * 4


def test_samples_and_cells_are_returned_read_only() -> None:
    """The decoded matrices match the input bytes and cannot be written."""
    spikes = _spikes(3, [(2, 3)])
    capture = read_decoded_capture(*_capture(spikes, _metadata(3)))
    assert capture.waveform.dtype == np.int16
    assert capture.waveform[0].tolist() == [-3, -2, -1, 0]
    assert capture.raster.tolist() == spikes.tolist()
    with pytest.raises(ValueError, match="read-only"):
        capture.waveform[0, 0] = 1
    with pytest.raises(ValueError, match="read-only"):
        capture.raster[0, 0] = 1


def test_the_exact_cell_and_byte_limits_are_accepted() -> None:
    """32768 cells, a 65536-byte waveform, is the largest capture and is read."""
    rows = CELL_LIMIT // len(CHANNELS)
    capture = read_decoded_capture(
        *_capture(_spikes(rows, [(rows - 1, 3)]), _metadata(rows))
    )
    assert capture.waveform.nbytes == COMPONENT_LIMIT
    assert capture.spike_counts == (0, 0, 0, 1)


def test_a_window_ending_at_the_last_int64_nanosecond_is_accepted() -> None:
    """With one tick per nanosecond, a stop of 2**63 - 1 ns is in range."""
    last = 2**63 - 1
    metadata = _metadata(
        4,
        tick_hz=10**9,
        ticks_per_sample=1,
        timestamp_origin=last - 4,
        window_stop_tick=last,
    )
    capture = read_decoded_capture(*_capture(_spikes(4, [(0, 0)]), metadata))
    assert (capture.start_ns, capture.stop_ns) == (last - 4, last)


def test_a_stride_off_the_grid_is_refused_with_on_grid_ends() -> None:
    """Three rows of one 3 Hz tick end on whole nanoseconds, but each row does not."""
    metadata = _metadata(3, tick_hz=3, ticks_per_sample=1, window_stop_tick=3)
    _refused(
        *_capture(_spikes(3, []), metadata),
        "ticks_per_sample is not a whole number of nanoseconds",
    )


def _refused(packet: bytes, wave: bytes, raster: bytes, reason: str) -> None:
    """Assert the reader refuses the capture with the given reason."""
    with pytest.raises(DecodedCaptureError, match=reason):
        read_decoded_capture(packet, wave, raster)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"profile": "phase_decoded_2"}, "metadata.profile"),
        ({"capture_id": " "}, "capture_id"),
        ({"capture_id": "window \ud800"}, "capture_id"),
        ({"capture_id": "\udfff"}, "capture_id"),
        ({"channel_to_layer": None}, "map exactly the channel labels"),
        ({"channel_to_layer": {"c0": 0, "c1": 1, "c2": 2}}, "map exactly"),
        ({"layer_count": 5}, "cover every layer"),
        ({"channel_to_layer": {"c0": 0, "c1": 1, "c2": 2, "c3": -1}}, "lie in"),
        ({"channels": ["c0", "c1", "c2"]}, "one label per column"),
        ({"channels": ["c0", "c0", "c2", "c3"]}, "unique"),
        ({"channels": ["c0", "", "c2", "c3"]}, "non-empty text"),
        ({"channels": ["c0", " ", "c2", "c3"]}, "non-empty text"),
        ({"channels": ["c0", "\ud800", "c2", "c3"]}, "non-empty text"),
        ({"channels": ["c0", "c1 \udfff", "c2", "c3"]}, "non-empty text"),
        ({"window_stop_tick": 5001}, "window_stop_tick must equal"),
        ({"tick_hz": True}, "tick_hz must be an integer"),
        ({"tick_hz": 3}, "whole number of nanoseconds"),
        ({"ticks_per_sample": 0}, "ticks_per_sample must lie in"),
        ({"timestamp_origin": 2**63}, "timestamp_origin must lie in"),
    ],
)
def test_a_wrong_metadata_field_is_refused(change: dict[str, Any], reason: str) -> None:
    """Each metadata field that breaks the profile is refused on its own."""
    _refused(*_capture(_spikes(5, []), _metadata(5, **change)), reason)


def test_a_capture_without_metadata_is_refused() -> None:
    """A packet whose metadata is not an object has no profile."""
    no_metadata: dict[str, Any] = {"metadata": []}
    _refused(*_capture(_spikes(5, []), _metadata(5), **no_metadata), "metadata.profile")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"schema_version": "scpn_neurocore.datastream.v2"}, "schema_version"),
        ({"spike_shape": [5, 3]}, "spike_shape must equal"),
        ({"waveform_shape": [5]}, r"\[rows, channels\]"),
        ({"waveform_shape": [0, 4]}, "waveform_shape must lie in"),
    ],
)
def test_a_wrong_packet_field_is_refused(change: dict[str, Any], reason: str) -> None:
    """Schema and shape faults are refused before any matrix is read."""
    _refused(*_capture(_spikes(5, []), _metadata(5), **change), reason)


def test_component_lengths_must_match_the_declared_shape() -> None:
    """Truncated, odd-length and surplus components are refused before reshape."""
    packet, wave, raster = _capture(_spikes(5, []), _metadata(5))
    _refused(packet, wave[:-1], raster, "waveform length")
    _refused(packet, wave + b"\x00\x00", raster, "waveform length")
    _refused(packet, wave, raster[:-1], "raster length")


def test_a_raster_cell_must_be_zero_or_one() -> None:
    """A cell value of 2 is not a spike count this profile allows."""
    packet, wave, raster = _capture(_spikes(5, []), _metadata(5))
    _refused(packet, wave, b"\x02" + raster[1:], "0 or 1")


def test_oversized_and_empty_components_are_refused() -> None:
    """Every component is bounded before it is parsed."""
    packet, wave, raster = _capture(_spikes(5, []), _metadata(5))
    _refused(packet, b"\x00" * (COMPONENT_LIMIT + 1), raster, "1 to 65536 bytes")
    _refused(b"", wave, raster, "1 to 65536 bytes")


def test_too_many_cells_are_refused() -> None:
    """The cell cap holds even when each component fits its byte cap."""
    rows = CELL_LIMIT // len(CHANNELS) + 1
    metadata = _metadata(rows)
    packet = json.dumps(
        {
            "schema_version": "scpn_neurocore.datastream.v1",
            "waveform_shape": [rows, 4],
            "spike_shape": [rows, 4],
            "metadata": metadata,
        }
    ).encode()
    _refused(packet, b"\x00\x00", b"\x00", f"exceeds {CELL_LIMIT} cells")


@pytest.mark.parametrize(
    ("packet", "reason"),
    [
        (b'{"schema_version": 1, "schema_version": 2}', "repeats a JSON key"),
        (b'{"x": NaN}', "non-finite token NaN"),
        (b'{"x": -Infinity}', "non-finite token -Infinity"),
        (b"\xff\xfe{}", "not valid UTF-8"),
        ("﻿{}".encode(), "byte-order mark"),
        (b"{", "not JSON"),
        (b"[]", "must be a JSON object"),
    ],
)
def test_a_malformed_packet_is_refused(packet: bytes, reason: str) -> None:
    """Bad encoding, repeated keys, NaN and non-objects get the reader's error."""
    _, wave, raster = _capture(_spikes(5, []), _metadata(5))
    _refused(packet, wave, raster, reason)
