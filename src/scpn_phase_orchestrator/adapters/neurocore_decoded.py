# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — decoded NeuroCore capture reader

"""Read a decoded SC-NeuroCore capture and report per-layer spike rates.

The input is three byte strings that SC-NeuroCore produces for the
``phase_decoded_1`` profile of ``scpn_neurocore.datastream.v1``: the packet as
UTF-8 JSON, the waveform as signed little-endian 16-bit samples, and the raster
as one byte per cell (0 or 1). Both matrices are ``[rows, channels]`` in
row-major order.

This module decodes no NeuroCore codec and models no neuron: it does not
import SC-NeuroCore, reconstruct resets or infer a stimulus. It checks that the
capture declares its own clock, channel-to-layer map and window, and refuses
any capture that does not, so spikes are never attributed to a layer or a time
the producer did not state. A rate is the layer's spike count divided by its
monitored columns and by the interval in seconds, kept exact as a ``Fraction``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, TypeGuard

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._json_input import decode_json

__all__ = [
    "COMPONENT_LIMIT",
    "CELL_LIMIT",
    "PROFILE",
    "SCHEMA_VERSION",
    "DecodedCapture",
    "DecodedCaptureError",
    "read_decoded_capture",
]

SCHEMA_VERSION = "scpn_neurocore.datastream.v1"
PROFILE = "phase_decoded_1"
COMPONENT_LIMIT = 65536
CELL_LIMIT = 32768
_INT64_MAX = 2**63 - 1
_NS_PER_SECOND = 10**9


class DecodedCaptureError(ValueError):
    """A decoded capture is malformed, inconsistent or outside the profile."""


@dataclass(frozen=True)
class DecodedCapture:
    """One validated capture window and its per-layer spike rates.

    Attributes
    ----------
    capture_id : str
        The producer's identifier for the capture.
    start_ns, stop_ns : int
        The half-open window ``[start_ns, stop_ns)`` in nanoseconds.
    channels : tuple of str
        Channel labels in column order.
    layer_of_channel : tuple of int
        The declared layer of each column, in column order.
    spike_counts : tuple of int
        Spikes per layer over the window.
    columns_per_layer : tuple of int
        Monitored columns per layer.
    rates_hz : tuple of Fraction
        Exact spike rate per layer: count / (columns × interval in seconds).
    waveform : numpy.ndarray
        The decoded int16 samples, shape ``(rows, channels)``, read-only.
    raster : numpy.ndarray
        The decoded 0/1 cells, shape ``(rows, channels)``, read-only.
    """

    capture_id: str
    start_ns: int
    stop_ns: int
    channels: tuple[str, ...]
    layer_of_channel: tuple[int, ...]
    spike_counts: tuple[int, ...]
    columns_per_layer: tuple[int, ...]
    rates_hz: tuple[Fraction, ...]
    waveform: NDArray[np.int16]
    raster: NDArray[np.uint8]

    @property
    def rates_hz_float(self) -> tuple[float, ...]:
        """Return the per-layer rates as floats, for numeric consumers."""
        return tuple(float(rate) for rate in self.rates_hz)


def _unique_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, refusing a repeated key at any level."""
    members = dict(pairs)
    if len(members) != len(pairs):
        raise DecodedCaptureError("the packet repeats a JSON key")
    return members


def _refuse_constant(token: str) -> Any:
    """Refuse the non-standard JSON tokens NaN, Infinity and -Infinity."""
    raise DecodedCaptureError(f"the packet holds the non-finite token {token}")


def _component(data: bytes, name: str) -> bytes:
    """Return one component, refusing it when empty or above the component limit."""
    if not 0 < len(data) <= COMPONENT_LIMIT:
        raise DecodedCaptureError(
            f"{name} must hold 1 to {COMPONENT_LIMIT} bytes, got {len(data)}"
        )
    return data


def _integer(value: object, name: str, *, low: int = 0) -> int:
    """Return a JSON integer within ``[low, 2**63 - 1]``; booleans are refused."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise DecodedCaptureError(f"{name} must be an integer")
    if not low <= value <= _INT64_MAX:
        raise DecodedCaptureError(f"{name} must lie in [{low}, {_INT64_MAX}]")
    return value


def _nanoseconds(ticks: int, tick_hz: int, name: str) -> int:
    """Convert ticks to nanoseconds, refusing a time off the nanosecond grid."""
    whole, remainder = divmod(ticks * _NS_PER_SECOND, tick_hz)
    if remainder:
        raise DecodedCaptureError(f"{name} is not a whole number of nanoseconds")
    return _integer(whole, f"{name} in nanoseconds")


def _is_text(value: object) -> TypeGuard[str]:
    """Return whether a JSON string holds visible text that UTF-8 can encode.

    JSON may escape a lone surrogate. Such a name would fail only later, where a
    consumer writes it.
    """
    return (
        isinstance(value, str)
        and bool(value.strip())
        and not any("\ud800" <= character <= "\udfff" for character in value)
    )


def _shape(value: object, name: str) -> tuple[int, int]:
    """Return a declared ``[rows, channels]`` shape of positive integers."""
    if not isinstance(value, list) or len(value) != 2:
        raise DecodedCaptureError(f"{name} must be [rows, channels]")
    rows, columns = (_integer(item, name, low=1) for item in value)
    return rows, columns


def _packet(data: bytes) -> dict[str, Any]:
    """Parse the packet bytes as strict UTF-8 JSON; a byte-order mark is refused."""
    try:
        text = data.decode("utf-8", "strict")
    except UnicodeDecodeError as error:
        raise DecodedCaptureError("the packet is not valid UTF-8") from error
    if text.startswith("﻿"):
        raise DecodedCaptureError("the packet must not start with a byte-order mark")
    try:
        packet = decode_json(
            text, object_pairs_hook=_unique_members, parse_constant=_refuse_constant
        )
    except json.JSONDecodeError as error:
        raise DecodedCaptureError(f"the packet is not JSON: {error.msg}") from error
    if not isinstance(packet, dict):
        raise DecodedCaptureError("the packet must be a JSON object")
    return packet


def _layer_map(
    metadata: dict[str, Any], columns: int
) -> tuple[tuple[str, ...], tuple[int, ...], int]:
    """Return the channel labels, each column's layer and the layer count."""
    channels = metadata.get("channels")
    if not isinstance(channels, list) or len(channels) != columns:
        raise DecodedCaptureError("channels must list one label per column")
    if not all(_is_text(label) for label in channels):
        raise DecodedCaptureError(
            "every channel label must be non-empty text without lone surrogates"
        )
    if len(set(channels)) != columns:
        raise DecodedCaptureError("channel labels must be unique")
    layer_count = _integer(metadata.get("layer_count"), "layer_count", low=1)
    mapping = metadata.get("channel_to_layer")
    if not isinstance(mapping, dict) or set(mapping) != set(channels):
        raise DecodedCaptureError(
            "channel_to_layer must map exactly the channel labels"
        )
    layers = tuple(
        _integer(mapping[label], f"channel_to_layer[{label!r}]") for label in channels
    )
    if set(layers) != set(range(layer_count)):
        raise DecodedCaptureError(
            "channel_to_layer must cover every layer 0 to layer_count - 1"
        )
    return tuple(channels), layers, layer_count


def _arrays(
    document: dict[str, Any], wave_bytes: bytes, cell_bytes: bytes
) -> tuple[NDArray[np.int16], NDArray[np.uint8]]:
    """Return samples and raster cells in the one shape that the packet declares."""
    rows, columns = _shape(document.get("waveform_shape"), "waveform_shape")
    if _shape(document.get("spike_shape"), "spike_shape") != (rows, columns):
        raise DecodedCaptureError("spike_shape must equal waveform_shape")
    if rows * columns > CELL_LIMIT:
        raise DecodedCaptureError(f"the capture exceeds {CELL_LIMIT} cells")
    if len(wave_bytes) != rows * columns * 2:
        raise DecodedCaptureError("the waveform length does not match its shape")
    if len(cell_bytes) != rows * columns:
        raise DecodedCaptureError("the raster length does not match its shape")
    cells = np.frombuffer(cell_bytes, dtype=np.uint8).reshape(rows, columns)
    if np.any(cells > 1):
        raise DecodedCaptureError("raster cells must be 0 or 1")
    samples = (
        np.frombuffer(wave_bytes, dtype="<i2").astype(np.int16).reshape(rows, columns)
    )
    return samples, cells


def read_decoded_capture(
    packet: bytes, waveform: bytes, raster: bytes
) -> DecodedCapture:
    """Validate one decoded capture and return its window and per-layer rates.

    Parameters
    ----------
    packet : bytes
        The capture packet as UTF-8 JSON without a byte-order mark.
    waveform : bytes
        Signed little-endian 16-bit samples, ``rows × channels`` of them.
    raster : bytes
        One cell per ``rows × channels`` position, each 0 or 1.

    Returns
    -------
    DecodedCapture
        The window, the declared layer map and the exact per-layer rates.

    Raises
    ------
    DecodedCaptureError
        If any component is oversized or malformed, the schema or profile is
        not the supported one, the clock, map or window is missing or
        inconsistent, or the component lengths do not match the declared shape.
    """
    document = _packet(_component(packet, "the packet"))
    wave_bytes = _component(waveform, "the waveform")
    cell_bytes = _component(raster, "the raster")
    if document.get("schema_version") != SCHEMA_VERSION:
        raise DecodedCaptureError(f"schema_version must be {SCHEMA_VERSION!r}")
    metadata = document.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("profile") != PROFILE:
        raise DecodedCaptureError(f"metadata.profile must be {PROFILE!r}")
    capture_id = metadata.get("capture_id")
    if not _is_text(capture_id):
        raise DecodedCaptureError(
            "capture_id must be non-empty text without lone surrogates"
        )

    samples, cells = _arrays(document, wave_bytes, cell_bytes)
    rows, columns = cells.shape

    channels, layers, layer_count = _layer_map(metadata, columns)
    tick_hz = _integer(metadata.get("tick_hz"), "tick_hz", low=1)
    origin = _integer(metadata.get("timestamp_origin"), "timestamp_origin")
    stride = _integer(metadata.get("ticks_per_sample"), "ticks_per_sample", low=1)
    stop_tick = _integer(metadata.get("window_stop_tick"), "window_stop_tick")
    if stop_tick != origin + rows * stride:
        raise DecodedCaptureError(
            "window_stop_tick must equal timestamp_origin + rows × ticks_per_sample"
        )
    start_ns = _nanoseconds(origin, tick_hz, "timestamp_origin")
    stop_ns = _nanoseconds(stop_tick, tick_hz, "window_stop_tick")
    _nanoseconds(stride, tick_hz, "ticks_per_sample")

    column_counts = cells.sum(axis=0, dtype=np.int64)
    spikes = [0] * layer_count
    per_layer = [0] * layer_count
    for column, layer in enumerate(layers):
        spikes[layer] += int(column_counts[column])
        per_layer[layer] += 1
    interval_ns = stop_ns - start_ns
    rates = tuple(
        Fraction(count * _NS_PER_SECOND, width * interval_ns)
        for count, width in zip(spikes, per_layer, strict=True)
    )
    samples.setflags(write=False)
    cells.setflags(write=False)
    return DecodedCapture(
        capture_id=capture_id,
        start_ns=start_ns,
        stop_ns=stop_ns,
        channels=channels,
        layer_of_channel=layers,
        spike_counts=tuple(spikes),
        columns_per_layer=tuple(per_layer),
        rates_hz=rates,
        waveform=samples,
        raster=cells,
    )
