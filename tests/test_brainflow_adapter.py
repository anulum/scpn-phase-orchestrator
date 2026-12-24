# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — BrainFlow adapter tests

"""The BrainFlow adapter on the synthetic board of the library."""

from __future__ import annotations

import gc
import importlib.util
import subprocess
import sys
import time
from collections.abc import Callable, Iterator

import numpy as np
import pytest
from brainflow.board_shim import BoardIds, BoardShim

from scpn_phase_orchestrator.adapters import hardware_io
from scpn_phase_orchestrator.adapters.hardware_io import BrainFlowAdapter

_SYNTHETIC = BoardIds.SYNTHETIC_BOARD.value


@pytest.fixture
def board() -> Iterator[BrainFlowAdapter]:
    """Return a started adapter and stop it afterwards."""
    BoardShim.disable_board_logger()
    adapter = BrainFlowAdapter(_SYNTHETIC)
    adapter.start()
    yield adapter
    adapter.stop()


def _wait_for_samples(adapter: BrainFlowAdapter, count: int) -> None:
    """Wait until the board has sent so many samples, half a minute at most."""
    deadline = time.monotonic() + 30.0
    while adapter.get_all_eeg(count).shape[1] < count:
        assert time.monotonic() < deadline, "the board sent too few samples"
        time.sleep(0.01)


def test_the_samples_are_those_of_the_eeg_channels(board: BrainFlowAdapter) -> None:
    assert board.sample_rate == BoardShim.get_sampling_rate(_SYNTHETIC)
    assert board.eeg_channels == BoardShim.get_eeg_channels(_SYNTHETIC)
    assert board.n_channels == len(board.eeg_channels)
    _wait_for_samples(board, 64)

    everything = board.get_all_eeg(64)
    assert everything.shape == (board.n_channels, 64)
    assert everything.dtype == np.float64
    assert np.isfinite(everything).all()
    # The synthetic board gives every channel a rhythm of its own.
    assert np.ptp(everything, axis=1).min() > 0.0
    assert board.get_channel_data(board.n_channels - 1, 64).shape == (64,)


def test_there_are_fewer_samples_than_asked_for_at_first(
    board: BrainFlowAdapter,
) -> None:
    _wait_for_samples(board, 1)

    assert 0 < board.get_channel_data(0, 4096).size < 4096


def test_a_second_start_lets_the_stream_go_on(board: BrainFlowAdapter) -> None:
    _wait_for_samples(board, 16)
    board.start()

    assert board.get_all_eeg(16).shape == (board.n_channels, 16)


def test_a_board_in_use_is_refused_and_stays_with_its_user(
    board: BrainFlowAdapter,
) -> None:
    """The end of the refused adapter does not end the stream of the other."""
    second = BrainFlowAdapter(_SYNTHETIC)
    with pytest.raises(ConnectionError, match="could not start the board"):
        second.start()

    with pytest.raises(RuntimeError, match="not running"):
        second.get_all_eeg()
    second.stop()
    del second
    gc.collect()
    _wait_for_samples(board, 16)


def test_an_adapter_that_is_dropped_releases_its_board() -> None:
    BoardShim.disable_board_logger()
    dropped = BrainFlowAdapter(_SYNTHETIC)
    dropped.start()
    del dropped
    gc.collect()

    another = BrainFlowAdapter(_SYNTHETIC)
    another.start()
    another.stop()


def test_a_board_that_cannot_stream_is_released() -> None:
    """BrainFlow opens the session before it refuses a buffer of this size."""
    BoardShim.disable_board_logger()
    adapter = BrainFlowAdapter(_SYNTHETIC, buffer_size=2**31 - 1)
    with pytest.raises(ConnectionError, match="could not start the board"):
        adapter.start()

    another = BrainFlowAdapter(_SYNTHETIC)
    another.start()
    another.stop()


def test_a_port_without_a_board_is_a_connection_error() -> None:
    BoardShim.disable_board_logger()
    adapter = BrainFlowAdapter(
        BoardIds.CYTON_BOARD.value, serial_port="/dev/there-is-no-board"
    )
    with pytest.raises(ConnectionError, match="could not start the board"):
        adapter.start()
    adapter.stop()


def test_a_stopped_board_gives_no_samples_and_can_start_again(
    board: BrainFlowAdapter,
) -> None:
    board.stop()
    board.stop()
    with pytest.raises(RuntimeError, match="not running"):
        board.get_channel_data(0)

    board.start()
    _wait_for_samples(board, 8)


def test_a_session_that_ended_elsewhere_is_reported(board: BrainFlowAdapter) -> None:
    BoardShim.release_all_sessions()

    with pytest.raises(ConnectionError, match="session of the board has ended"):
        board.get_all_eeg()
    board.stop()
    board.start()
    _wait_for_samples(board, 8)


@pytest.mark.parametrize("channel", [-1, 16, True, 0.0])
def test_a_channel_that_the_board_lacks_is_refused(
    board: BrainFlowAdapter, channel: object
) -> None:
    read: Callable[..., object] = board.get_channel_data
    with pytest.raises(ValueError, match="channel_idx"):
        read(channel)


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_a_number_of_samples_must_be_positive(
    board: BrainFlowAdapter, count: object
) -> None:
    read: Callable[..., object] = board.get_all_eeg
    with pytest.raises(ValueError, match="n_samples"):
        read(count)


def test_settings_that_make_no_sense_are_refused() -> None:
    BoardShim.disable_board_logger()
    with pytest.raises(ValueError, match="not a board with EEG channels"):
        BrainFlowAdapter(9999)
    with pytest.raises(ValueError, match="buffer_size"):
        BrainFlowAdapter(_SYNTHETIC, buffer_size=0)


def test_a_program_that_forgets_to_stop_ends_without_an_error() -> None:
    program = (
        "from brainflow.board_shim import BoardShim\n"
        "from scpn_phase_orchestrator.adapters.hardware_io import BrainFlowAdapter\n"
        "BoardShim.disable_board_logger()\n"
        f"adapter = BrainFlowAdapter({_SYNTHETIC})\n"
        "adapter.start()\n"
    )
    ended = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=120
    )

    assert (ended.returncode, ended.stdout, ended.stderr) == (0, "", "")


def test_the_adapter_says_what_is_missing_without_the_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "brainflow.board_shim", None)
    spec = importlib.util.spec_from_file_location(
        "hardware_without_brainflow", hardware_io.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    assert module.HAS_BRAINFLOW is False
    with pytest.raises(ImportError, match=r"scpn-phase-orchestrator\[brainflow\]"):
        module.BrainFlowAdapter()
