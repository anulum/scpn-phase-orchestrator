# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Frequency identification via DMD

"""Dynamic Mode Decomposition frequency identification for multichannel data.

``identify_frequencies`` derives modal frequencies and growth factors from
SVD-truncated DMD of the channels and their delayed copies, then assigns each
channel to the modal frequency nearest to the one of its Hilbert phase. The
delayed copies are needed: a real sine has two states, and one sample of one
channel shows only one of them, for which the shift operator has no rotation and
therefore the frequency zero. The function returns a diagnostic result only; it
does not alter bindings, layers, or coupling matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator._array_types import require_real_values

__all__ = ["identify_frequencies", "FrequencyResult"]

FloatArray: TypeAlias = NDArray[np.float64]

# Rows of the delay matrix when the caller does not choose the number of delays.
_DELAY_ROWS = 256


@dataclass
class FrequencyResult:
    """DMD frequencies, growth factors per sample, and channel assignments.

    An oscillation takes two modes with the same frequency. ``amplitudes`` holds
    the modulus of the eigenvalues, largest first: 1 for a sustained mode, less
    for a decaying one.
    """

    frequencies: FloatArray
    amplitudes: FloatArray
    layer_assignment: list[int]


def identify_frequencies(
    data: FloatArray,
    fs: float,
    n_modes: int | None = None,
    rank_threshold: float = 0.01,
    n_delays: int | None = None,
) -> FrequencyResult:
    """Identify dominant frequencies from multichannel data via delay DMD.

    Every channel is centred and scaled to unit variance, so that offsets and
    units do not decide which modes are kept. The channels at ``n_delays``
    consecutive samples form one state. Uses SVD-based Dynamic Mode
    Decomposition: X' ≈ A X where A = X' V Σ⁻¹ Uᴴ, eigenvalues of A give
    frequencies.

    Parameters
    ----------
    data : FloatArray
        (n_channels, n_samples) multichannel time series.
    fs : float
        sampling frequency in Hz.
    n_modes : int | None
        number of DMD modes to keep; an oscillation takes two. Default: the
        modes above ``rank_threshold``, at most two for each channel.
    rank_threshold : float
        singular value threshold for rank truncation.
    n_delays : int | None
        number of consecutive samples in one state. Default: as many as give a
        state of 256 values, but at most a third of the samples. 1 is the DMD
        of the bare channels.

    Returns
    -------
    FrequencyResult
        FrequencyResult with frequencies, amplitudes, and layer assignment (which
        channel maps to which frequency cluster).

    Raises
    ------
    ValueError
        If the inputs are invalid or inconsistent.
    """
    sample_rate = _positive_real(fs, "fs")
    data = np.atleast_2d(_real_data(data))
    n_ch, n_t = data.shape
    if n_t < 3:
        raise ValueError(f"Need >= 3 time samples, got {n_t}")
    if not np.all(np.isfinite(data)):
        raise ValueError("data must contain only finite values")
    channels = _standardised(data)
    if not np.any(channels):
        raise ValueError("data must contain non-zero temporal dynamics")
    mode_count = _validated_count(n_modes, "n_modes")
    rank_cutoff = _non_negative_real(rank_threshold, "rank_threshold")
    delays = _validated_count(n_delays, "n_delays")
    if delays is None:
        delays = max(1, min((n_t - 1) // 3, -(-_DELAY_ROWS // n_ch)))
    elif delays > n_t - 1:
        raise ValueError(f"n_delays must be below the {n_t} samples")

    snapshots = n_t - delays + 1
    states = np.vstack([channels[:, lag : lag + snapshots] for lag in range(delays)])
    X = states[:, :-1]
    Xp = states[:, 1:]

    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    if S.size == 0 or not np.isfinite(S[0]) or S[0] <= 0.0:
        raise ValueError("data must contain non-zero temporal dynamics")

    if mode_count is None:
        mode_count = min(int(np.sum(rank_cutoff * S[0] < S)), 2 * n_ch)
    rank = int(np.sum(np.finfo(np.float64).eps * max(X.shape) * S[0] < S))
    mode_count = max(1, min(mode_count, rank))

    U_r = U[:, :mode_count]
    S_r = S[:mode_count]
    Vt_r = Vt[:mode_count, :]

    A_tilde = U_r.conj().T @ Xp @ Vt_r.conj().T @ np.diag(1.0 / S_r)

    evals = np.linalg.eigvals(A_tilde)

    freqs = np.abs(np.angle(evals)) * sample_rate / (2 * np.pi)
    amps = np.abs(evals)

    sort_idx = np.argsort(-amps, kind="stable")
    freqs = freqs[sort_idx]
    amps = amps[sort_idx]

    # Assign channels to nearest DMD frequency
    from scpn_phase_orchestrator.autotune.phase_extract import extract_phases

    channel_freqs = []
    for ch in range(n_ch):
        pr = extract_phases(data[ch], sample_rate)
        channel_freqs.append(pr.dominant_freq)

    layer_assignment = []
    for cf in channel_freqs:
        idx = int(np.argmin(np.abs(freqs - cf)))
        layer_assignment.append(idx)

    return FrequencyResult(
        frequencies=freqs,
        amplitudes=amps,
        layer_assignment=layer_assignment,
    )


def _real_data(data: object) -> FloatArray:
    """Return ``value`` as validated real data, else raise."""
    raw = np.asarray(data)
    if raw.dtype == np.bool_ or _contains_alias(raw, (bool, np.bool_)):
        raise ValueError("data must not contain boolean values")
    if np.iscomplexobj(raw) or _contains_alias(raw, (complex, np.complexfloating)):
        raise ValueError("data must be real-valued")
    try:
        require_real_values(data, name="data", allow_object=True)
        parsed: FloatArray = raw.astype(np.float64, copy=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("data must be real-valued") from exc
    return parsed


def _standardised(data: FloatArray) -> FloatArray:
    """Return the channels with mean 0 and variance 1; a constant one is zero."""
    peak = np.max(np.abs(data), axis=1, keepdims=True)
    unit = data / np.where(peak > 0.0, peak, 1.0)
    centred = unit - unit.mean(axis=1, keepdims=True)
    centred[np.ptp(data, axis=1) == 0.0] = 0.0
    spread = centred.std(axis=1, keepdims=True)
    standardised: FloatArray = centred / np.where(spread > 0.0, spread, 1.0)
    return standardised


def _validated_count(value: int | None, name: str) -> int | None:
    """Return a count as a validated positive integer or ``None``, else raise."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer or None")
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer or None")
    return parsed


def _positive_real(value: object, name: str) -> float:
    """Return ``value`` as a strictly positive finite real, else raise."""
    parsed = _real_scalar(value, name)
    if parsed <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return parsed


def _non_negative_real(value: object, name: str) -> float:
    """Return ``value`` as a non-negative finite real, else raise."""
    parsed = _real_scalar(value, name)
    if parsed < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return parsed


def _real_scalar(value: object, name: str) -> float:
    """Return ``value`` as a finite real scalar, else raise ``ValueError``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real value")
    parsed = float(value)
    if not isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _contains_alias(raw: NDArray[np.generic], aliases: tuple[type, ...]) -> bool:
    """Return whether the value contains a boolean or complex alias."""
    if raw.dtype != object:
        return False
    return any(isinstance(item, aliases) for item in raw.ravel())
