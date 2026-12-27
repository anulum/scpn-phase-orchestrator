# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Hardware I/O adapter tests

from __future__ import annotations

import builtins
import importlib
import importlib.util
import sys
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import scpn_phase_orchestrator.adapters.hardware_io as hardware_io
from scpn_phase_orchestrator.adapters.hardware_io import (
    HAS_BRAINFLOW,
    HAS_MODBUS,
    ModbusAdapter,
    SampleBuffer,
    SimulatedBoardAdapter,
)

_R = TypeVar("_R")


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments that are deliberately outside its types."""
    return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# SampleBuffer: ring buffer for streaming acquisition
# ---------------------------------------------------------------------------


class TestSampleBuffer:
    """Verify the ring buffer preserves data ordering, wraps correctly,
    and handles edge cases."""

    @pytest.mark.parametrize(
        ("capacity", "n_channels"),
        [(0, 1), (1, 0), (True, 1), (1, 1.5)],
    )
    def test_constructor_rejects_invalid_shape_config(
        self,
        capacity: object,
        n_channels: object,
    ) -> None:
        with pytest.raises(ValueError, match="capacity|n_channels"):
            _call(SampleBuffer, capacity=capacity, n_channels=n_channels)

    def test_push_rejects_object_dtype_samples(self) -> None:
        buffer = SampleBuffer(capacity=2, n_channels=1)

        with pytest.raises(ValueError, match="numeric"):
            buffer.push(np.array([["not-numeric"]], dtype=object))

    def test_push_and_get_exact(self) -> None:
        buf = SampleBuffer(capacity=10, n_channels=2)
        samples = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        buf.push(samples)
        recent = buf.get_recent(3)
        assert recent.shape == (2, 3)
        np.testing.assert_allclose(recent, samples)

    def test_ring_buffer_wraps_preserving_order(self) -> None:
        """After overflow, oldest samples must be evicted first (FIFO)."""
        buf = SampleBuffer(capacity=4, n_channels=1)
        for i in range(6):
            buf.push(np.array([[float(i)]]))
        recent = buf.get_recent(4)
        np.testing.assert_allclose(recent[0], [2.0, 3.0, 4.0, 5.0])

    def test_empty_buffer_returns_zero_width(self) -> None:
        buf = SampleBuffer(capacity=10, n_channels=2)
        recent = buf.get_recent(5)
        assert recent.shape == (2, 0)

    @pytest.mark.parametrize("n", [-1, 1.5, True])
    def test_get_recent_rejects_invalid_count(self, n: object) -> None:
        buf = SampleBuffer(capacity=10, n_channels=2)
        with pytest.raises(ValueError, match="n"):
            _call(buf.get_recent, n)

    def test_partial_fill_returns_available(self) -> None:
        buf = SampleBuffer(capacity=10, n_channels=1)
        buf.push(np.array([[1.0, 2.0]]))
        recent = buf.get_recent(5)
        assert recent.shape == (1, 2), "Should return only available samples"

    def test_multi_push_accumulates(self) -> None:
        """Multiple pushes accumulate in the buffer."""
        buf = SampleBuffer(capacity=10, n_channels=1)
        buf.push(np.array([[1.0, 2.0]]))
        buf.push(np.array([[3.0, 4.0]]))
        recent = buf.get_recent(4)
        np.testing.assert_allclose(recent[0], [1.0, 2.0, 3.0, 4.0])

    def test_capacity_respected(self) -> None:
        """Buffer should never store more than capacity samples."""
        buf = SampleBuffer(capacity=5, n_channels=1)
        for i in range(20):
            buf.push(np.array([[float(i)]]))
        recent = buf.get_recent(10)
        assert recent.shape[1] <= 5

    def test_push_rejects_non_2d(self) -> None:
        buf = SampleBuffer(capacity=8, n_channels=2)
        with pytest.raises(ValueError, match="2D"):
            buf.push(np.array([1.0, 2.0]))

    def test_push_rejects_channel_mismatch(self) -> None:
        buf = SampleBuffer(capacity=8, n_channels=2)
        with pytest.raises(ValueError, match="n_channels=2"):
            buf.push(np.array([[1.0], [2.0], [3.0]]))

    def test_push_rejects_non_finite(self) -> None:
        buf = SampleBuffer(capacity=8, n_channels=2)
        bad = np.array([[1.0, np.nan], [3.0, 4.0]])
        with pytest.raises(ValueError, match="finite"):
            buf.push(bad)

    def test_push_rejects_complex_samples(self) -> None:
        buf = SampleBuffer(capacity=8, n_channels=1)
        with pytest.raises(ValueError, match="real"):
            buf.push(np.array([[1.0 + 0.25j]]))

    @given(
        n_channels=st.integers(min_value=1, max_value=6),
        capacity=st.integers(min_value=1, max_value=20),
        n_samples=st.integers(min_value=1, max_value=40),
    )
    def test_push_fuzz_valid_numeric_shapes(
        self, n_channels: int, capacity: int, n_samples: int
    ) -> None:
        """Valid numeric 2D arrays must always be accepted."""
        buf = SampleBuffer(capacity=capacity, n_channels=n_channels)
        samples = np.arange(n_channels * n_samples, dtype=np.float64).reshape(
            n_channels, n_samples
        )
        buf.push(samples)
        recent = buf.get_recent(n_samples)
        assert recent.shape[0] == n_channels
        assert recent.shape[1] == min(n_samples, capacity)


# ---------------------------------------------------------------------------
# SimulatedBoardAdapter: synthetic EEG generation
# ---------------------------------------------------------------------------


class TestSimulatedBoard:
    """Verify that SimulatedBoardAdapter produces physically plausible
    sinusoidal signals for testing without real hardware."""

    @pytest.mark.parametrize(
        ("n_channels", "sample_rate", "frequencies"),
        [
            (0, 256, None),
            (1, 0, None),
            (True, 256, None),
            (2, 256, np.array([10.0])),
            (1, 256, np.array([np.nan])),
            (1, 256, np.array([-1.0])),
            (1, 256, np.array([True])),
            (1, 256, np.array([1.0 + 0.25j])),
        ],
    )
    def test_constructor_rejects_invalid_config(
        self,
        n_channels: object,
        sample_rate: object,
        frequencies: object,
    ) -> None:
        with pytest.raises(ValueError, match="n_channels|sample_rate|frequencies"):
            _call(
                SimulatedBoardAdapter,
                n_channels=n_channels,
                sample_rate=sample_rate,
                frequencies=frequencies,
            )

    def test_properties_match_constructor(self) -> None:
        board = SimulatedBoardAdapter(n_channels=4, sample_rate=256)
        assert board.n_channels == 4
        assert board.sample_rate == 256

    def test_channel_data_bounded(self) -> None:
        """Simulated sinusoidal data must stay within [-1, 1]."""
        board = SimulatedBoardAdapter(n_channels=4, sample_rate=256)
        board.start()
        data = board.get_channel_data(0, n_samples=512)
        assert np.all(np.abs(data) <= 1.0 + 1e-10)
        board.stop()

    @pytest.mark.parametrize(
        ("channel_idx", "n_samples"),
        [(-1, 10), (4, 10), (0, 0), (0, 1.5), (True, 10)],
    )
    def test_channel_data_rejects_invalid_request(
        self,
        channel_idx: object,
        n_samples: object,
    ) -> None:
        board = SimulatedBoardAdapter(n_channels=4, sample_rate=256)
        with pytest.raises(ValueError, match="channel_idx|n_samples"):
            _call(board.get_channel_data, channel_idx, n_samples=n_samples)

    @pytest.mark.parametrize("n_samples", [0, -1, 1.5, True])
    def test_all_eeg_rejects_invalid_sample_count(self, n_samples: object) -> None:
        board = SimulatedBoardAdapter(n_channels=4, sample_rate=256)
        with pytest.raises(ValueError, match="n_samples"):
            _call(board.get_all_eeg, n_samples=n_samples)

    def test_all_eeg_shape_and_finiteness(self) -> None:
        board = SimulatedBoardAdapter(n_channels=8, sample_rate=256)
        board.start()
        data = board.get_all_eeg(n_samples=64)
        assert data.shape == (8, 64)
        assert np.all(np.isfinite(data))
        board.stop()

    def test_peak_frequency_matches_configured(self) -> None:
        """FFT of simulated signal must peak at the configured frequency."""
        freq = 10.0
        board = SimulatedBoardAdapter(
            n_channels=1,
            sample_rate=256,
            frequencies=np.array([freq]),
        )
        board.start()
        data = board.get_channel_data(0, n_samples=256)
        fft_mag = np.abs(np.fft.rfft(data))
        peak_bin = np.argmax(fft_mag[1:]) + 1
        peak_freq = peak_bin * 256.0 / 256
        assert abs(peak_freq - freq) < 2.0, (
            f"Peak freq {peak_freq:.1f} Hz should match configured {freq:.1f} Hz"
        )

    def test_different_channels_have_different_signals(self) -> None:
        """Each channel must have a distinct signal (not all identical)."""
        board = SimulatedBoardAdapter(
            n_channels=3,
            sample_rate=256,
            frequencies=np.array([5.0, 10.0, 20.0]),
        )
        board.start()
        data = board.get_all_eeg(n_samples=256)
        # Channels with different frequencies must differ
        assert not np.allclose(data[0], data[1]), "Channels 0 and 1 must differ"
        assert not np.allclose(data[1], data[2]), "Channels 1 and 2 must differ"
        board.stop()

    def test_pipeline_wiring_to_phase_extractor(self) -> None:
        """SimulatedBoard → PhysicalExtractor: proves the adapter produces
        valid input for the phase extraction pipeline."""
        from scpn_phase_orchestrator.oscillators.physical import PhysicalExtractor

        board = SimulatedBoardAdapter(
            n_channels=1,
            sample_rate=256,
            frequencies=np.array([10.0]),
        )
        board.start()
        signal = board.get_channel_data(0, n_samples=256)
        board.stop()

        extractor = PhysicalExtractor()
        states = extractor.extract(signal, 256.0)
        assert len(states) == 1
        assert 0.0 <= states[0].theta < 2 * np.pi
        assert states[0].quality > 0.5, (
            f"Clean sinusoid should give quality>0.5, got {states[0].quality:.3f}"
        )


# ---------------------------------------------------------------------------
# Optional dependency flags
# ---------------------------------------------------------------------------


class TestHardwareFlags:
    """Verify optional dependency detection matches actual availability."""

    def test_has_brainflow_matches_importlib(self) -> None:
        expected = importlib.util.find_spec("brainflow") is not None
        assert expected == HAS_BRAINFLOW

    def test_has_modbus_matches_importlib(self) -> None:
        expected = importlib.util.find_spec("pymodbus") is not None
        assert expected == HAS_MODBUS

    def test_modbus_import_fallback_disables_public_adapter(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_import = builtins.__import__

        def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "pymodbus.client":
                raise ImportError("pymodbus client unavailable")
            return real_import(name, *args, **kwargs)

        with monkeypatch.context() as patcher:
            patcher.setattr(builtins, "__import__", guarded_import)
            reloaded = importlib.reload(hardware_io)
            assert reloaded.HAS_MODBUS is False
            with pytest.raises(ImportError, match="pymodbus not installed"):
                reloaded.ModbusAdapter("127.0.0.1")

        restored = importlib.reload(hardware_io)
        assert restored.HAS_MODBUS is HAS_MODBUS


def test_brainflow_adapter_says_what_is_missing_without_the_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without BrainFlow the module loads and the adapter names the way to it."""
    monkeypatch.setitem(sys.modules, "brainflow.board_shim", None)
    spec = importlib.util.spec_from_file_location(
        "hardware_without_brainflow", hardware_io.__file__
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    assert module.HAS_BRAINFLOW is False
    with pytest.raises(
        ImportError,
        match=r"Python 3\.12 or later: .*'scpn-phase-orchestrator\[brainflow\]'",
    ):
        module.BrainFlowAdapter()


# ---------------------------------------------------------------------------
# Adapter registry wiring
# ---------------------------------------------------------------------------


class TestHardwareRegistryWiring:
    """Verify hardware_io is intentionally public optional adapter surface."""

    def test_adapters_package_exports_hardware_io_surface(self) -> None:
        import scpn_phase_orchestrator.adapters as adapters

        assert adapters.SampleBuffer is SampleBuffer
        assert adapters.SimulatedBoardAdapter is SimulatedBoardAdapter
        assert adapters.ModbusAdapter is ModbusAdapter


# Salvaged module-specific behavioural contracts from deleted broad tests.
class TestSampleBufferBehavioural:
    def test_push_and_get(self) -> None:
        from scpn_phase_orchestrator.adapters.hardware_io import SampleBuffer

        buf = SampleBuffer(capacity=10, n_channels=2)
        data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
        buf.push(data)
        recent = buf.get_recent(3)
        assert recent.shape == (2, 3)
        np.testing.assert_array_equal(recent, data)

    def test_get_recent_empty(self) -> None:
        from scpn_phase_orchestrator.adapters.hardware_io import SampleBuffer

        buf = SampleBuffer(capacity=10, n_channels=2)
        recent = buf.get_recent(5)
        assert recent.shape == (2, 0)
        np.testing.assert_array_equal(recent, np.zeros((2, 0)))
        assert buf.write_idx == 0
        assert buf.count == 0

    def test_wrap_around(self) -> None:
        from scpn_phase_orchestrator.adapters.hardware_io import SampleBuffer

        buf = SampleBuffer(capacity=4, n_channels=1)
        for i in range(6):
            buf.push(np.array([[float(i)]]))
        recent = buf.get_recent(4)
        assert recent.shape == (1, 4)
        np.testing.assert_array_equal(recent[0], [2, 3, 4, 5])

    def test_get_more_than_available(self) -> None:
        from scpn_phase_orchestrator.adapters.hardware_io import SampleBuffer

        buf = SampleBuffer(capacity=10, n_channels=1)
        buf.push(np.array([[1.0, 2.0]]))
        recent = buf.get_recent(5)
        assert recent.shape == (1, 2)
        np.testing.assert_array_equal(recent, [[1.0, 2.0]])
        assert buf.write_idx == 2
        assert buf.count == 2


class TestSimulatedBoardAdapter:
    def test_start_stop(self) -> None:
        from scpn_phase_orchestrator.adapters.hardware_io import SimulatedBoardAdapter

        adapter = SimulatedBoardAdapter(n_channels=4, sample_rate=256)
        adapter.start()
        assert adapter._running
        adapter.stop()
        assert not adapter._running

    def test_properties(self) -> None:
        from scpn_phase_orchestrator.adapters.hardware_io import SimulatedBoardAdapter

        adapter = SimulatedBoardAdapter(n_channels=8, sample_rate=512)
        assert adapter.sample_rate == 512
        assert adapter.n_channels == 8

    def test_get_channel_data(self) -> None:
        from scpn_phase_orchestrator.adapters.hardware_io import SimulatedBoardAdapter

        adapter = SimulatedBoardAdapter(n_channels=4)
        adapter.start()
        data = adapter.get_channel_data(0, n_samples=100)
        assert data.shape == (100,)
        assert np.all(np.abs(data) <= 1.0)
        expected_t = np.arange(100, dtype=np.float64) / adapter.sample_rate
        np.testing.assert_allclose(
            data,
            np.sin(2.0 * np.pi * adapter._freqs[0] * expected_t),
            atol=1e-12,
        )
        again = adapter.get_channel_data(0, n_samples=100)
        np.testing.assert_allclose(
            again,
            np.sin(2.0 * np.pi * adapter._freqs[0] * (expected_t + 100 / 256)),
            atol=1e-12,
        )

    def test_get_all_eeg(self) -> None:
        from scpn_phase_orchestrator.adapters.hardware_io import SimulatedBoardAdapter

        adapter = SimulatedBoardAdapter(n_channels=4)
        adapter.start()
        data = adapter.get_all_eeg(n_samples=100)
        assert data.shape == (4, 100)
        expected_t = np.arange(100, dtype=np.float64) / adapter.sample_rate
        expected = np.array(
            [np.sin(2.0 * np.pi * freq * expected_t) for freq in adapter._freqs]
        )
        np.testing.assert_allclose(data, expected, atol=1e-12)
        later = adapter.get_channel_data(3, n_samples=1)
        np.testing.assert_allclose(
            later, np.sin(2.0 * np.pi * adapter._freqs[3] * 100 / 256), atol=1e-12
        )

    def test_custom_frequencies(self) -> None:
        from scpn_phase_orchestrator.adapters.hardware_io import SimulatedBoardAdapter

        freqs = np.array([10.0, 20.0])
        adapter = SimulatedBoardAdapter(n_channels=2, frequencies=freqs)
        np.testing.assert_array_equal(adapter._freqs, freqs)
