# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — LSL bridge tests

"""The LSL bridge on real streams that do not leave this machine."""

from __future__ import annotations

import importlib.util
import math
import shutil
import socket
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pylsl
import pytest
from numpy.typing import NDArray

from scpn_phase_orchestrator.adapters import lsl_bci_bridge
from scpn_phase_orchestrator.adapters.lsl_bci_bridge import LSLBCIBridge

_RATE = 250.0
_WINDOW = 500
_CENTRE = math.sqrt(8.0 * 12.0)
#: Streams of other test runs on this machine stay invisible.
_SESSION = uuid.uuid4().hex


@pytest.fixture(scope="module", autouse=True)
def _streams_stay_on_this_machine(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Configure liblsl, which reads its file when it is first used."""
    file = tmp_path_factory.mktemp("lsl") / "lsl_api.cfg"
    file.write_text(
        "[ports]\nIPv6 = disable\n"
        "[multicast]\nResolveScope = machine\n"
        f"[lab]\nKnownPeers = {{127.0.0.1}}\nSessionID = {_SESSION}\n"
        "[log]\nlevel = -3\n",
        encoding="utf-8",
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LSLAPICFG", str(file))
        yield


def _outlet(
    name: str, *, rate: float = _RATE, channels: int = 2, kind: str = "double64"
) -> pylsl.StreamOutlet:
    """Offer a stream; it ends when the outlet is released."""
    return pylsl.StreamOutlet(pylsl.StreamInfo(name, "EEG", channels, rate, kind, ""))


def _rhythm(phase: float, size: int = _WINDOW) -> NDArray[np.float64]:
    """Return two channels, a flat one and a rhythm with an offset.

    The rhythm has the given phase at the last sample.
    """
    seconds = (np.arange(size) - (size - 1)) / _RATE
    wave = 40.0 + np.cos(2.0 * np.pi * _CENTRE * seconds + phase)
    return np.column_stack([np.zeros(size), wave])


def _wait_for(condition: Callable[[], bool]) -> None:
    """Wait until the condition holds, for half a minute at most."""
    deadline = time.monotonic() + 30.0
    while not condition():
        assert time.monotonic() < deadline, "the condition did not come true"
        time.sleep(0.01)


def _refusal(bridge: LSLBCIBridge) -> str:
    """Return why there is no phase, or nothing if there is one."""
    try:
        bridge.get_instantaneous_phase()
    except RuntimeError as error:
        return str(error)
    return ""


def _assert_phase(bridge: LSLBCIBridge, phase: float) -> None:
    """Assert that a phase comes and is the expected one."""
    _wait_for(lambda: _refusal(bridge) == "")
    error = math.remainder(bridge.get_instantaneous_phase() - phase, 2.0 * math.pi)
    assert abs(error) < 0.2


@pytest.fixture
def capture() -> Iterator[Callable[..., tuple[LSLBCIBridge, pylsl.StreamOutlet]]]:
    """Start a bridge on the rhythm of a new stream and stop it afterwards."""
    bridges = []

    def start(
        name: str, channel: int = 1, max_sample_age_s: float = 60.0
    ) -> tuple[LSLBCIBridge, pylsl.StreamOutlet]:
        outlet = _outlet(name)
        bridge = LSLBCIBridge(name, channel, max_sample_age_s=max_sample_age_s)
        bridges.append(bridge)
        bridge.start()
        assert outlet.wait_for_consumers(30.0)
        return bridge, outlet

    yield start
    for bridge in bridges:
        bridge.stop()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"stream_name": ""}, "stream_name must be a non-empty string"),
        ({"stream_name": 7}, "stream_name must be a non-empty string"),
        ({"target_channel": -1}, "target_channel must be a non-negative integer"),
        ({"target_channel": True}, "target_channel must be a non-negative integer"),
        ({"target_channel": 1.0}, "target_channel must be a non-negative integer"),
        ({"buffer_size_s": 0.0}, "buffer_size_s must be a finite positive"),
        ({"buffer_size_s": math.inf}, "buffer_size_s must be a finite positive"),
        ({"buffer_size_s": True}, "buffer_size_s must be a finite positive"),
        ({"buffer_size_s": "2"}, "buffer_size_s must be a finite positive"),
        ({"buffer_size_s": 0.2}, "two periods of the lowest frequency"),
        ({"band_hz": (12.0, 8.0)}, "0 < low < high"),
        ({"max_sample_age_s": 0.0}, "max_sample_age_s must be a finite positive"),
    ],
)
def test_arguments_that_make_no_sense_are_refused(
    arguments: dict[str, object], message: str
) -> None:
    make: Callable[..., LSLBCIBridge] = LSLBCIBridge
    with pytest.raises(ValueError, match=message):
        make(**arguments)


def test_a_control_character_in_the_name_is_refused_without_an_echo() -> None:
    with pytest.raises(ValueError, match="control characters") as refusal:
        LSLBCIBridge("ward-7\x1b[2J")
    assert "ward-7" not in str(refusal.value)


def test_the_phase_is_that_of_the_newest_sample(
    capture: Callable[..., tuple[LSLBCIBridge, pylsl.StreamOutlet]],
) -> None:
    bridge, outlet = capture("rhythm")
    assert bridge.sampling_rate == _RATE
    assert bridge.is_running
    assert "window is not full" in _refusal(bridge)

    for phase in (0.0, 1.0, 2.5, 4.0, 5.5):
        outlet.push_chunk(_rhythm(phase))
        _wait_for(partial(_near, bridge, phase))


def _near(bridge: LSLBCIBridge, phase: float) -> bool:
    """Return whether the bridge reports the phase."""
    if _refusal(bridge):
        return False
    error = math.remainder(bridge.get_instantaneous_phase() - phase, 2.0 * math.pi)
    return abs(error) < 0.2


def test_a_flat_channel_has_no_phase(
    capture: Callable[..., tuple[LSLBCIBridge, pylsl.StreamOutlet]],
) -> None:
    bridge, outlet = capture("flat", channel=0)
    outlet.push_chunk(_rhythm(1.0))

    _wait_for(lambda: "nothing measurable" in _refusal(bridge))


def test_a_phase_that_is_too_old_is_not_reported(
    capture: Callable[..., tuple[LSLBCIBridge, pylsl.StreamOutlet]],
) -> None:
    bridge, outlet = capture("pause", max_sample_age_s=0.4)
    outlet.push_chunk(_rhythm(1.0))

    _wait_for(lambda: "too old" in _refusal(bridge))
    assert bridge.is_running


def test_the_window_starts_again_after_a_pause(
    capture: Callable[..., tuple[LSLBCIBridge, pylsl.StreamOutlet]],
) -> None:
    bridge, outlet = capture("gap", max_sample_age_s=0.4)
    outlet.push_chunk(_rhythm(1.0))
    _wait_for(lambda: "too old" in _refusal(bridge))

    outlet.push_chunk(_rhythm(4.0)[:-1])
    _wait_for(lambda: "not full" in _refusal(bridge))


@pytest.mark.parametrize(
    ("value", "timestamp"),
    [
        pytest.param(math.nan, 0.0, id="a lost electrode"),
        pytest.param(math.inf, 0.0, id="an overflow"),
        pytest.param(1.0, -5.0, id="a negative time"),
    ],
)
def test_a_sample_that_is_no_measurement_starts_the_window_again(
    capture: Callable[..., tuple[LSLBCIBridge, pylsl.StreamOutlet]],
    value: float,
    timestamp: float,
) -> None:
    bridge, outlet = capture(f"invalid {value} {timestamp}")
    outlet.push_chunk(_rhythm(1.0))
    _assert_phase(bridge, 1.0)

    outlet.push_sample([0.0, value], timestamp)
    _wait_for(lambda: "not full" in _refusal(bridge))
    outlet.push_chunk(_rhythm(4.0))
    _assert_phase(bridge, 4.0)


def test_the_end_of_the_stream_ends_the_capture_and_a_new_one_can_follow() -> None:
    bridge = LSLBCIBridge("twice", 1, max_sample_age_s=60.0)
    for phase in (1.0, 4.0):
        outlet = _outlet("twice")
        bridge.start()
        assert outlet.wait_for_consumers(30.0)
        outlet.push_chunk(_rhythm(phase))
        _assert_phase(bridge, phase)

        del outlet
        _wait_for(lambda: not bridge.is_running)
        assert "window is not full" in _refusal(bridge)
    bridge.stop()


def test_a_running_capture_goes_on_and_cannot_be_connected_again(
    capture: Callable[..., tuple[LSLBCIBridge, pylsl.StreamOutlet]],
) -> None:
    bridge, outlet = capture("running")
    outlet.push_chunk(_rhythm(1.0))
    _assert_phase(bridge, 1.0)
    threads = set(threading.enumerate())

    bridge.start()
    with pytest.raises(RuntimeError, match="stop the capture"):
        bridge.connect()

    assert set(threading.enumerate()) == threads
    _assert_phase(bridge, 1.0)


def test_stop_forgets_the_phase_and_can_be_repeated(
    capture: Callable[..., tuple[LSLBCIBridge, pylsl.StreamOutlet]],
) -> None:
    bridge, outlet = capture("stopped")
    outlet.push_chunk(_rhythm(1.0))
    _assert_phase(bridge, 1.0)

    bridge.stop()
    bridge.stop()

    assert not bridge.is_running
    assert "window is not full" in _refusal(bridge)


def test_start_uses_the_connection_that_exists() -> None:
    outlet = _outlet("prepared")
    bridge = LSLBCIBridge("prepared", 1, max_sample_age_s=60.0)
    assert bridge.connect(timeout=30.0)
    assert not bridge.is_running

    bridge.start()
    assert outlet.wait_for_consumers(30.0)
    outlet.push_chunk(_rhythm(2.0))
    _assert_phase(bridge, 2.0)
    bridge.stop()


def test_a_missing_stream_is_not_named_in_the_error() -> None:
    bridge = LSLBCIBridge("ward-7-bed-2")
    assert not bridge.connect(timeout=0.2)

    with pytest.raises(RuntimeError, match="Could not connect") as refusal:
        bridge.start()

    assert "ward-7" not in str(refusal.value)
    assert not bridge.is_running
    assert "window is not full" in _refusal(bridge)


@pytest.mark.parametrize("timeout", [0.0, -1.0, math.nan, math.inf, True, "1"])
def test_a_timeout_that_makes_no_sense_is_refused(timeout: float) -> None:
    with pytest.raises(ValueError, match="connect_timeout must be a finite positive"):
        LSLBCIBridge().connect(timeout)


def test_a_stream_without_a_regular_rate_is_refused() -> None:
    outlet = _outlet("markers", rate=pylsl.IRREGULAR_RATE)

    assert not LSLBCIBridge("markers").connect(timeout=30.0)
    del outlet


@pytest.mark.parametrize(
    ("kind", "channel", "band", "message"),
    [
        ("string", 0, (8.0, 12.0), "carries text"),
        ("double64", 2, (8.0, 12.0), "not a channel of the stream"),
        ("double64", 0, (100.0, 125.0), "half of the stream's sample rate"),
    ],
)
def test_a_stream_that_does_not_fit_is_refused(
    kind: str, channel: int, band: tuple[float, float], message: str
) -> None:
    outlet = _outlet(f"misfit {message[:9]}", kind=kind)
    bridge = LSLBCIBridge(f"misfit {message[:9]}", channel, band_hz=band)

    with pytest.raises(ValueError, match=message):
        bridge.start()
    assert not bridge.is_running
    del outlet


def test_a_stream_that_vanishes_before_it_is_read_is_no_connection() -> None:
    """A peer announces a stream whose data port nobody answers any more."""
    with (
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as peer,
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed,
    ):
        closed.bind(("127.0.0.1", 0))
        for port in range(16572, 16604):
            try:
                peer.bind(("127.0.0.1", port))
                break
            except OSError:
                continue
        peer.settimeout(30.0)
        description = pylsl.StreamInfo("ghost", "EEG", 1, _RATE, "double64", "")
        with ThreadPoolExecutor(1) as pool:
            announced = pool.submit(
                _announce, peer, description.as_xml(), closed.getsockname()[1]
            )
            connected = LSLBCIBridge("ghost").connect(timeout=5.0)

        assert announced.result()
        assert not connected


def _announce(peer: socket.socket, description: str, port: int) -> bool:
    """Answer the first query for the stream as an outlet of LSL does."""
    while True:
        try:
            query, (host, _) = peer.recvfrom(65536)
        except ConnectionResetError:
            # Windows reports a datagram that nobody received on the next read.
            continue
        header, wanted, answer_to = query.decode().split("\r\n")[:3]
        if header == "LSL:shortinfo" and "ghost" in wanted:
            break
    return_port, query_id = answer_to.split()
    for field in ("v4data_port", "v4service_port"):
        description = description.replace(f"<{field}>0<", f"<{field}>{port}<")
    description = description.replace("<uid />", "<uid>ghost</uid>")
    description = description.replace(
        "<session_id />", f"<session_id>{_SESSION}</session_id>"
    )
    answer = f"{query_id}\r\n{description}".encode()
    return peer.sendto(answer, (host, int(return_port))) == len(answer)


@pytest.mark.parametrize("installed", [False, True])
def test_the_bridge_can_be_imported_without_the_native_library(
    installed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wheel of pylsl for any platform, ARM Linux for one, has no liblsl."""
    monkeypatch.delenv("PYLSL_LIB", raising=False)
    for name in [key for key in sys.modules if key.split(".")[0] == "pylsl"]:
        monkeypatch.delitem(sys.modules, name)
    if installed:
        source = Path(pylsl.__file__).parent
        libraries = shutil.ignore_patterns("*.so*", "*.dylib", "*.dll", "__pycache__")
        shutil.copytree(source, tmp_path / "pylsl", ignore=libraries)
        monkeypatch.syspath_prepend(tmp_path)
    else:
        monkeypatch.setitem(sys.modules, "pylsl", None)
    spec = importlib.util.spec_from_file_location(
        "bridge_without_library", lsl_bci_bridge.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.HAS_LSL is False
    assert module.LSLBCIBridge().connect(timeout=0.1) is False
