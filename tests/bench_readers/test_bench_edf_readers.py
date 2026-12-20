# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — bench EDF reader tests

"""Each bench EDF reader returns exactly what a real EDF file holds.

The files are written here by ``pyedflib.EdfWriter`` with a physical range equal
to the digital range, so a sample read back is the integer written, exactly.
These tests need the ``eeg`` extra; they run in the bench-readers CI job, and the
default lanes do not collect this directory.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pyedflib
import pytest
from scipy.signal import resample_poly

from bench.cap_multichannel_n3_vs_wake import _load_eeg_channels
from bench.chbmit_crosssubject_validation import load_edf
from bench.chbmit_multichannel_kuramoto import _load_edf
from bench.sleep_staging_sleepedf import _load_annotations, _load_channel
from bench.sleepedf_kuramoto_variants import _load_two_eeg


def _write_edf(
    path: Path,
    channels: dict[str, np.ndarray],
    rates: dict[str, int],
    annotations: tuple[tuple[float, float, str], ...] = (),
) -> None:
    """Write an EDF+ file whose physical values equal its digital samples."""
    writer = pyedflib.EdfWriter(
        str(path), len(channels), file_type=pyedflib.FILETYPE_EDFPLUS
    )
    try:
        writer.setSignalHeaders(
            [
                {
                    "label": label,
                    "dimension": "uV",
                    "sample_frequency": rates[label],
                    "physical_max": 32767.0,
                    "physical_min": -32768.0,
                    "digital_max": 32767,
                    "digital_min": -32768,
                    "transducer": "",
                    "prefilter": "",
                }
                for label in channels
            ]
        )
        writer.setStartdatetime(dt.datetime(2009, 1, 1, 12, 0, 0))
        for onset, duration, text in annotations:
            writer.writeAnnotation(onset, duration, text)
        writer.writeSamples(
            [samples.astype(np.float64) for samples in channels.values()]
        )
    finally:
        writer.close()


def _ramp(seconds: int, rate: int, offset: int) -> np.ndarray:
    """Return a distinct integer-valued channel of ``seconds × rate`` samples."""
    return (np.arange(seconds * rate) % 2000 - 1000 + offset).astype(np.float64)


def test_cap_reader_selects_monopolar_leads_in_order(tmp_path: Path) -> None:
    """CAP selection follows the monopolar list and skips non-EEG channels."""
    channels = {
        "EEG O1-A2": _ramp(4, 100, 3),
        "EMG chin": _ramp(4, 100, 9),
        "EEG F3-A2": _ramp(4, 100, 1),
        "EEG C4-A1": _ramp(4, 100, 2),
    }
    path = tmp_path / "cap.edf"
    _write_edf(path, channels, dict.fromkeys(channels, 100))
    data, labels, fs = _load_eeg_channels(path, target_fs=100.0)
    assert labels == ["EEG F3-A2", "EEG C4-A1", "EEG O1-A2"]
    assert fs == 100.0
    np.testing.assert_array_equal(
        data,
        np.stack([channels["EEG F3-A2"], channels["EEG C4-A1"], channels["EEG O1-A2"]]),
    )


def test_cap_reader_resamples_and_refuses_too_few_leads(tmp_path: Path) -> None:
    """Resampling halves a 200 Hz recording; fewer than three EEG leads is refused."""
    channels = {
        label: _ramp(2, 200, i)
        for i, label in enumerate(("EEG F3", "EEG F4", "EEG C3"))
    }
    path = tmp_path / "cap200.edf"
    _write_edf(path, channels, dict.fromkeys(channels, 200))
    data, _, fs = _load_eeg_channels(path, target_fs=100.0)
    assert (data.shape, fs) == ((3, 200), 100.0)
    sparse = tmp_path / "sparse.edf"
    _write_edf(
        sparse,
        {"EEG F3": _ramp(2, 100, 0), "EOG": _ramp(2, 100, 1)},
        {"EEG F3": 100, "EOG": 100},
    )
    with pytest.raises(ValueError, match="found only 1 EEG channels"):
        _load_eeg_channels(sparse)


def test_chbmit_crosssubject_reader_resamples_every_channel(tmp_path: Path) -> None:
    """All channels are read and brought from 256 Hz to the 64 Hz analysis rate."""
    channels = {"FP1-F7": _ramp(4, 256, 0), "F7-T7": _ramp(4, 256, 5)}
    path = tmp_path / "chb.edf"
    _write_edf(path, channels, dict.fromkeys(channels, 256))
    data = load_edf(path)
    expected = resample_poly(np.stack(list(channels.values())), 1, 4, axis=-1)
    np.testing.assert_allclose(data, expected, rtol=0.0, atol=1e-9)
    assert data.shape == (2, 256)


def test_chbmit_multichannel_reader_returns_samples_rate_and_labels(
    tmp_path: Path,
) -> None:
    """The multichannel reader returns the written samples unchanged."""
    channels = {
        "FP1-F7": _ramp(2, 256, 0),
        "F7-T7": _ramp(2, 256, 7),
        "T7-P7": _ramp(2, 256, 11),
    }
    path = tmp_path / "multi.edf"
    _write_edf(path, channels, dict.fromkeys(channels, 256))
    data, fs, labels = _load_edf(path)
    assert (fs, labels) == (256.0, list(channels))
    np.testing.assert_array_equal(data, np.stack(list(channels.values())))


def test_chbmit_multichannel_reader_refuses_mixed_rates(tmp_path: Path) -> None:
    """Channels at different sampling rates cannot share one matrix."""
    path = tmp_path / "mixed.edf"
    _write_edf(
        path, {"A": _ramp(2, 256, 0), "B": _ramp(2, 128, 0)}, {"A": 256, "B": 128}
    )
    with pytest.raises(ValueError, match="heterogeneous sampling rates"):
        _load_edf(path)


def test_sleep_staging_reader_picks_the_named_channel(tmp_path: Path) -> None:
    """The channel whose label contains the name is read; a missing name is refused."""
    channels = {"EEG Fpz-Cz": _ramp(3, 100, 4), "EOG horizontal": _ramp(3, 100, 8)}
    path = tmp_path / "psg.edf"
    _write_edf(path, channels, dict.fromkeys(channels, 100))
    np.testing.assert_array_equal(_load_channel(path, "Fpz-Cz"), channels["EEG Fpz-Cz"])
    with pytest.raises(ValueError, match="no channel matching 'Pz-Oz'"):
        _load_channel(path, "Pz-Oz")


def test_sleep_staging_reader_returns_the_annotations(tmp_path: Path) -> None:
    """Hypnogram annotations come back as onsets, durations and descriptions."""
    path = tmp_path / "hyp.edf"
    _write_edf(
        path,
        {"EEG Fpz-Cz": _ramp(2, 100, 0)},
        {"EEG Fpz-Cz": 100},
        annotations=((0.0, 30.0, "Sleep stage W"), (30.0, 60.0, "Sleep stage 1")),
    )
    onsets, durations, descriptions = _load_annotations(path)
    np.testing.assert_array_equal(onsets, [0.0, 30.0])
    np.testing.assert_array_equal(durations, [30.0, 60.0])
    assert descriptions == ["Sleep stage W", "Sleep stage 1"]


def test_sleepedf_reader_returns_both_derivations(tmp_path: Path) -> None:
    """Both Sleep-EDF EEG derivations are returned in order at their rate."""
    channels = {
        "EEG Pz-Oz": _ramp(3, 100, 2),
        "EOG horizontal": _ramp(3, 100, 6),
        "EEG Fpz-Cz": _ramp(3, 100, 1),
    }
    path = tmp_path / "sleepedf.edf"
    _write_edf(path, channels, dict.fromkeys(channels, 100))
    data, fs = _load_two_eeg(path)
    assert fs == 100.0
    np.testing.assert_array_equal(
        data, np.stack([channels["EEG Fpz-Cz"], channels["EEG Pz-Oz"]])
    )
    missing = tmp_path / "one.edf"
    _write_edf(missing, {"EEG Fpz-Cz": _ramp(1, 100, 0)}, {"EEG Fpz-Cz": 100})
    with pytest.raises(ValueError, match="no channel matching 'EEG Pz-Oz'"):
        _load_two_eeg(missing)
