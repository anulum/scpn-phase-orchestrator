# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — PHA-C merge-window monitor

"""Phase-and-space merge-window lock monitor.

The PHA-C moving-frame lane tracks phase ``theta`` and axial position ``z`` for
candidate merger/coalescence events. A merge is accepted only when both the
wrapped phase dispersion and the axial spatial dispersion remain inside their
reviewed tolerances for a configured number of consecutive samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]
TWO_PI = 2.0 * np.pi
DEFAULT_PHASE_TOL_RAD = 0.01
DEFAULT_SPATIAL_TOL_M = 0.002
MERGE_WINDOW_MARGIN_REPLAY_TOLERANCE = 1.0e-12
MERGE_WINDOW_TOLERANCE_PROFILE_MULTIPLIERS = {
    "baseline_1x": 1.0,
    "buffer_3x": 3.0,
    "review_5x": 5.0,
}


@dataclass(frozen=True, slots=True)
class MergeWindowToleranceProfile:
    """Resolved phase and spatial tolerances for a PHA-C merge window."""

    name: str
    phase_tol_rad: float
    spatial_tol_m: float
    multiplier: float
    baseline_phase_tol_rad: float
    baseline_spatial_tol_m: float

    def __post_init__(self) -> None:
        """Validate and normalise the resolved named-profile evidence."""
        name = _validate_profile_name(self.name)
        phase_tol = _validate_tolerance(self.phase_tol_rad, name="phase_tol_rad")
        spatial_tol = _validate_tolerance(self.spatial_tol_m, name="spatial_tol_m")
        multiplier = _validate_positive_scalar(self.multiplier, name="multiplier")
        baseline_phase = _validate_tolerance(
            self.baseline_phase_tol_rad,
            name="baseline_phase_tol_rad",
        )
        baseline_spatial = _validate_tolerance(
            self.baseline_spatial_tol_m,
            name="baseline_spatial_tol_m",
        )
        expected_multiplier = MERGE_WINDOW_TOLERANCE_PROFILE_MULTIPLIERS[name]
        if multiplier != expected_multiplier:
            raise ValueError(
                "name and multiplier must match the reviewed tolerance profile"
            )
        expected_phase_tol = baseline_phase * multiplier
        expected_spatial_tol = baseline_spatial * multiplier
        if not np.isclose(
            phase_tol,
            expected_phase_tol,
            rtol=8.0 * np.finfo(np.float64).eps,
            atol=0.0,
        ):
            raise ValueError(
                "phase_tol_rad must equal baseline_phase_tol_rad * multiplier"
            )
        if not np.isclose(
            spatial_tol,
            expected_spatial_tol,
            rtol=8.0 * np.finfo(np.float64).eps,
            atol=0.0,
        ):
            raise ValueError(
                "spatial_tol_m must equal baseline_spatial_tol_m * multiplier"
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "phase_tol_rad", phase_tol)
        object.__setattr__(self, "spatial_tol_m", spatial_tol)
        object.__setattr__(self, "multiplier", multiplier)
        object.__setattr__(self, "baseline_phase_tol_rad", baseline_phase)
        object.__setattr__(self, "baseline_spatial_tol_m", baseline_spatial)

    def to_dict(self) -> dict[str, float | str]:
        """Return a JSON-safe tolerance-profile payload.

        Returns
        -------
        dict[str, float | str]
            Return a JSON-safe tolerance-profile payload.
        """
        return merge_window_tolerance_profile_to_dict(self)


@dataclass(frozen=True, slots=True)
class MergeReport:
    """Audit-ready merge-window state for one sampled instant.

    Attributes
    ----------
        t: Sample timestamp in the caller's runtime units.
        phase_dispersion_rad: Maximum wrapped distance to the reference phase.
        spatial_dispersion_m: Maximum axial distance to the reference point.
        phase_margin_rad: Signed distance from phase tolerance to dispersion.
        spatial_margin_m: Signed distance from spatial tolerance to dispersion.
        phase_locked: True when phase margin is non-negative.
        spatial_locked: True when spatial margin is non-negative.
        lock_achieved: True after the required consecutive joint-lock count.
        consecutive_lock_samples: Current consecutive joint-lock count.
    """

    t: float
    phase_dispersion_rad: float
    spatial_dispersion_m: float
    phase_margin_rad: float
    spatial_margin_m: float
    phase_locked: bool
    spatial_locked: bool
    lock_achieved: bool
    consecutive_lock_samples: int

    def __post_init__(self) -> None:
        """Validate and normalise directly constructed merge evidence."""
        timestamp = _validate_real_scalar(self.t, name="t")
        phase_dispersion = _validate_tolerance(
            self.phase_dispersion_rad,
            name="phase_dispersion_rad",
        )
        spatial_dispersion = _validate_tolerance(
            self.spatial_dispersion_m,
            name="spatial_dispersion_m",
        )
        phase_margin = _validate_real_scalar(
            self.phase_margin_rad,
            name="phase_margin_rad",
        )
        spatial_margin = _validate_real_scalar(
            self.spatial_margin_m,
            name="spatial_margin_m",
        )
        phase_locked = _validate_plain_bool(self.phase_locked, name="phase_locked")
        spatial_locked = _validate_plain_bool(
            self.spatial_locked,
            name="spatial_locked",
        )
        lock_achieved = _validate_plain_bool(
            self.lock_achieved,
            name="lock_achieved",
        )
        consecutive = _validate_sample_count(
            self.consecutive_lock_samples,
            name="consecutive_lock_samples",
            minimum=0,
        )
        if phase_locked is not (phase_margin >= 0.0):
            raise ValueError("phase_locked must match the sign of phase_margin_rad")
        if spatial_locked is not (spatial_margin >= 0.0):
            raise ValueError("spatial_locked must match the sign of spatial_margin_m")
        joint_lock = phase_locked and spatial_locked
        if (joint_lock and consecutive == 0) or (not joint_lock and consecutive != 0):
            raise ValueError(
                "consecutive_lock_samples must be positive exactly when jointly locked"
            )
        if lock_achieved and not joint_lock:
            raise ValueError("lock_achieved requires current phase and spatial lock")
        object.__setattr__(self, "t", timestamp)
        object.__setattr__(self, "phase_dispersion_rad", phase_dispersion)
        object.__setattr__(self, "spatial_dispersion_m", spatial_dispersion)
        object.__setattr__(self, "phase_margin_rad", phase_margin)
        object.__setattr__(self, "spatial_margin_m", spatial_margin)
        object.__setattr__(self, "phase_locked", phase_locked)
        object.__setattr__(self, "spatial_locked", spatial_locked)
        object.__setattr__(self, "lock_achieved", lock_achieved)
        object.__setattr__(self, "consecutive_lock_samples", consecutive)

    def to_dict(self) -> dict[str, float | int | bool]:
        """Return a JSON-safe representation for audit and benchmark records.

        Returns
        -------
        dict[str, float | int | bool]
            Return a JSON-safe representation for audit and benchmark records.
        """
        return merge_window_report_to_dict(self)


def _validate_real_scalar(value: object, *, name: str) -> float:
    """Return ``value`` as a finite real scalar, else raise ``ValueError``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (Real, np.floating, np.integer),
    ):
        raise ValueError(f"{name} must be a finite real scalar")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar") from exc
    if not isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    return parsed


def _validate_tolerance(value: object, *, name: str) -> float:
    """Return the tolerance as a non-negative finite float, else raise."""
    parsed = _validate_real_scalar(value, name=name)
    if parsed < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return parsed


def _validate_positive_scalar(value: object, *, name: str) -> float:
    """Return ``value`` as a strictly positive finite scalar, else raise."""
    parsed = _validate_real_scalar(value, name=name)
    if parsed <= 0.0:
        raise ValueError(f"{name} must be positive")
    return parsed


def _validate_plain_bool(value: object, *, name: str) -> bool:
    """Return a canonical Python boolean, else raise ``ValueError``."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _validate_profile_name(value: object) -> str:
    """Return the supported merge-window profile name, else raise."""
    if not isinstance(value, str):
        raise ValueError("tolerance_profile must be a named profile string")
    name = value.strip().lower()
    if name not in MERGE_WINDOW_TOLERANCE_PROFILE_MULTIPLIERS:
        valid = ", ".join(sorted(MERGE_WINDOW_TOLERANCE_PROFILE_MULTIPLIERS))
        raise ValueError(f"tolerance_profile must be one of: {valid}")
    return name


def _validate_sample_count(value: object, *, name: str, minimum: int) -> int:
    """Return the sample count as a positive integer, else raise."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    parsed = int(value)
    if parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return parsed


def _as_float_vector(values: ArrayLike, *, name: str) -> FloatArray:
    """Return ``value`` as a contiguous finite float vector, else raise."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError, OverflowError, RuntimeError) as exc:
        raise ValueError(f"{name} must be a finite real-valued vector") from exc
    if np.issubdtype(array.dtype, np.bool_) or np.issubdtype(
        array.dtype, np.complexfloating
    ):
        raise ValueError(f"{name} must be real-valued, not boolean or complex")
    if array.dtype == np.dtype("O"):
        if not all(
            isinstance(item, (Real, np.floating, np.integer))
            and not isinstance(item, (bool, np.bool_))
            for item in array.flat
        ):
            raise ValueError(f"{name} must contain only real numbers")
    elif array.dtype.kind not in {"f", "i", "u"}:
        raise ValueError(f"{name} must contain only real numbers")
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one sample")
    try:
        out = np.ascontiguousarray(array, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _phase_dispersion_rad(phases: FloatArray, reference_phase: float) -> float:
    """Return the circular phase dispersion in radians."""
    wrapped = np.remainder(phases - reference_phase + np.pi, TWO_PI) - np.pi
    return float(np.max(np.abs(wrapped)))


def _spatial_dispersion_m(positions: FloatArray, reference_point: float) -> float:
    """Return the spatial dispersion in metres."""
    return float(np.max(np.abs(positions - reference_point)))


def _require_profile_baseline(
    value: object, *, name: str, default: float, baseline: float
) -> None:
    """Refuse a tolerance that contradicts the baseline of a resolved profile.

    A value that equals the default cannot be told from one that was not given.
    """
    parsed = _validate_tolerance(value, name=name)
    if parsed not in (default, baseline):
        raise ValueError(
            f"{name} contradicts the baseline of the resolved tolerance profile"
        )


def resolve_merge_window_tolerance_profile(
    tolerance_profile: object,
    *,
    phase_baseline_rad: object = DEFAULT_PHASE_TOL_RAD,
    spatial_baseline_m: object = DEFAULT_SPATIAL_TOL_M,
) -> MergeWindowToleranceProfile:
    """Resolve a named PHA-C tolerance profile into numeric tolerances.

    Parameters
    ----------
    tolerance_profile : object
        Name of a tolerance profile, or a profile that is resolved already and
        is returned as it is.
    phase_baseline_rad : object
        Baseline phase tolerance in radians.
    spatial_baseline_m : object
        Baseline spatial tolerance in metres.

    Returns
    -------
    MergeWindowToleranceProfile
        The resolved numeric tolerance profile.

    Raises
    ------
    ValueError
        If the profile has an unknown name, a baseline is not a non-negative
        finite real, or a baseline other than the default contradicts the one
        of a resolved profile.
    """
    if isinstance(tolerance_profile, MergeWindowToleranceProfile):
        _require_profile_baseline(
            phase_baseline_rad,
            name="phase_baseline_rad",
            default=DEFAULT_PHASE_TOL_RAD,
            baseline=tolerance_profile.baseline_phase_tol_rad,
        )
        _require_profile_baseline(
            spatial_baseline_m,
            name="spatial_baseline_m",
            default=DEFAULT_SPATIAL_TOL_M,
            baseline=tolerance_profile.baseline_spatial_tol_m,
        )
        return tolerance_profile
    name = _validate_profile_name(tolerance_profile)
    phase_baseline = _validate_tolerance(
        phase_baseline_rad,
        name="phase_baseline_rad",
    )
    spatial_baseline = _validate_tolerance(
        spatial_baseline_m,
        name="spatial_baseline_m",
    )
    multiplier = MERGE_WINDOW_TOLERANCE_PROFILE_MULTIPLIERS[name]
    return MergeWindowToleranceProfile(
        name=name,
        phase_tol_rad=phase_baseline * multiplier,
        spatial_tol_m=spatial_baseline * multiplier,
        multiplier=multiplier,
        baseline_phase_tol_rad=phase_baseline,
        baseline_spatial_tol_m=spatial_baseline,
    )


def evaluate_merge_window(
    phases: ArrayLike,
    positions: ArrayLike,
    *,
    t: object = 0.0,
    reference_phase: object = 0.0,
    reference_point: object = 0.0,
    phase_tol_rad: object = DEFAULT_PHASE_TOL_RAD,
    spatial_tol_m: object = DEFAULT_SPATIAL_TOL_M,
    required_consecutive_samples: object = 3,
    prior_consecutive_lock_samples: object = 0,
    tolerance_profile: object | None = None,
) -> MergeReport:
    """Evaluate one PHA-C merge-window sample.

    Phase lock is ``max_i |wrap(theta_i - theta_ref)| <= phase_tol_rad``.
    Spatial lock is ``max_i |z_i - z_ref| <= spatial_tol_m``. The combined lock
    counter increments only when both predicates pass; otherwise it resets to
    zero. ``lock_achieved`` becomes true once the counter reaches
    ``required_consecutive_samples``.

    Parameters
    ----------
    phases : ArrayLike
        Oscillator phases in radians, shape ``(N,)``.
    positions : ArrayLike
        Absolute axial coordinates per oscillator, shape ``(N,)``.
    t : object
        Absolute time of the sample in seconds.
    reference_phase : object
        Reference phase for the lock criterion, in radians.
    reference_point : object
        Reference axial coordinate for the spatial-margin criterion.
    phase_tol_rad : object
        Phase lock tolerance in radians.
    spatial_tol_m : object
        Spatial lock tolerance in metres.
    required_consecutive_samples : object
        Consecutive in-tolerance samples required to declare lock.
    prior_consecutive_lock_samples : object
        Consecutive lock-sample count carried in from a prior window.
    tolerance_profile : object | None
        Named tolerance profile, or ``None`` for the baseline.

    Returns
    -------
    MergeReport
        The merge-window evaluation report for the sample.

    Raises
    ------
    ValueError
        If any input is invalid.
    """
    phase_vector = _as_float_vector(phases, name="phases")
    position_vector = _as_float_vector(positions, name="positions")
    if position_vector.shape != phase_vector.shape:
        raise ValueError("positions must have the same one-dimensional shape as phases")

    timestamp = _validate_real_scalar(t, name="t")
    phase_reference = _validate_real_scalar(reference_phase, name="reference_phase")
    spatial_reference = _validate_real_scalar(reference_point, name="reference_point")
    if tolerance_profile is None:
        phase_tol = _validate_tolerance(phase_tol_rad, name="phase_tol_rad")
        spatial_tol = _validate_tolerance(spatial_tol_m, name="spatial_tol_m")
    else:
        profile = resolve_merge_window_tolerance_profile(
            tolerance_profile,
            phase_baseline_rad=phase_tol_rad,
            spatial_baseline_m=spatial_tol_m,
        )
        phase_tol = profile.phase_tol_rad
        spatial_tol = profile.spatial_tol_m
    required = _validate_sample_count(
        required_consecutive_samples,
        name="required_consecutive_samples",
        minimum=1,
    )
    prior = _validate_sample_count(
        prior_consecutive_lock_samples,
        name="prior_consecutive_lock_samples",
        minimum=0,
    )

    phase_dispersion = _phase_dispersion_rad(phase_vector, phase_reference)
    spatial_dispersion = _spatial_dispersion_m(position_vector, spatial_reference)
    phase_margin = phase_tol - phase_dispersion
    spatial_margin = spatial_tol - spatial_dispersion
    phase_locked = phase_margin >= 0.0
    spatial_locked = spatial_margin >= 0.0
    consecutive = prior + 1 if phase_locked and spatial_locked else 0
    return MergeReport(
        t=timestamp,
        phase_dispersion_rad=phase_dispersion,
        spatial_dispersion_m=spatial_dispersion,
        phase_margin_rad=phase_margin,
        spatial_margin_m=spatial_margin,
        phase_locked=bool(phase_locked),
        spatial_locked=bool(spatial_locked),
        lock_achieved=bool(consecutive >= required),
        consecutive_lock_samples=consecutive,
    )


class MergeWindowMonitor:
    """Stateful consecutive-sample gate for PHA-C merge events."""

    def __init__(
        self,
        *,
        phase_tol_rad: object = DEFAULT_PHASE_TOL_RAD,
        spatial_tol_m: object = DEFAULT_SPATIAL_TOL_M,
        required_consecutive_samples: object = 3,
        tolerance_profile: object | None = None,
    ) -> None:
        """Initialise the stateful merge gate.

        Parameters
        ----------
        phase_tol_rad : object
            Baseline phase tolerance in radians.
        spatial_tol_m : object
            Baseline spatial tolerance in metres.
        required_consecutive_samples : object
            Positive joint-lock sample count required for acceptance.
        tolerance_profile : object | None
            Reviewed named tolerance profile, or ``None`` for explicit values.

        Raises
        ------
        ValueError
            If a tolerance, count, or named-profile contract is invalid.
        """
        self.tolerance_profile = None
        if tolerance_profile is None:
            self.phase_tol_rad = _validate_tolerance(
                phase_tol_rad,
                name="phase_tol_rad",
            )
            self.spatial_tol_m = _validate_tolerance(
                spatial_tol_m,
                name="spatial_tol_m",
            )
        else:
            profile = resolve_merge_window_tolerance_profile(
                tolerance_profile,
                phase_baseline_rad=phase_tol_rad,
                spatial_baseline_m=spatial_tol_m,
            )
            self.tolerance_profile = profile
            self.phase_tol_rad = profile.phase_tol_rad
            self.spatial_tol_m = profile.spatial_tol_m
        self.required_consecutive_samples = _validate_sample_count(
            required_consecutive_samples,
            name="required_consecutive_samples",
            minimum=1,
        )
        self._consecutive_lock_samples = 0

    @property
    def consecutive_lock_samples(self) -> int:
        """Current consecutive joint-lock count.

        Returns
        -------
        int
            Current consecutive joint-lock count.
        """
        return self._consecutive_lock_samples

    def reset(self) -> None:
        """Reset the consecutive joint-lock counter."""
        self._consecutive_lock_samples = 0

    def evaluate(
        self,
        phases: ArrayLike,
        positions: ArrayLike,
        *,
        t: object = 0.0,
        reference_phase: object = 0.0,
        reference_point: object = 0.0,
    ) -> MergeReport:
        """Evaluate one sample and update the consecutive joint-lock counter.

        Parameters
        ----------
        phases : ArrayLike
            Oscillator phases in radians, shape ``(N,)``.
        positions : ArrayLike
            Absolute axial coordinates per oscillator, shape ``(N,)``.
        t : object
            Absolute time of the sample in seconds.
        reference_phase : object
            Reference phase for the lock criterion, in radians.
        reference_point : object
            Reference axial coordinate for the spatial-margin criterion.

        Returns
        -------
        MergeReport
            The merge-window report with the updated lock counter.
        """
        report = evaluate_merge_window(
            phases,
            positions,
            t=t,
            reference_phase=reference_phase,
            reference_point=reference_point,
            phase_tol_rad=self.phase_tol_rad,
            spatial_tol_m=self.spatial_tol_m,
            required_consecutive_samples=self.required_consecutive_samples,
            prior_consecutive_lock_samples=self._consecutive_lock_samples,
        )
        self._consecutive_lock_samples = report.consecutive_lock_samples
        return report

    def __call__(
        self,
        phases: ArrayLike,
        positions: ArrayLike,
        *,
        t: object = 0.0,
        reference_phase: object = 0.0,
        reference_point: object = 0.0,
    ) -> MergeReport:
        """Alias for :meth:`evaluate` for monitor-pipeline call sites."""
        return self.evaluate(
            phases,
            positions,
            t=t,
            reference_phase=reference_phase,
            reference_point=reference_point,
        )


def merge_window_report_to_dict(report: MergeReport) -> dict[str, float | int | bool]:
    """Convert a :class:`MergeReport` into a JSON-safe dictionary.

    Parameters
    ----------
    report : MergeReport
        The merge-window report to serialise.

    Returns
    -------
    dict[str, float | int | bool]
        The JSON-safe merge-window report dictionary.
    """
    return {
        "t": float(report.t),
        "phase_dispersion_rad": float(report.phase_dispersion_rad),
        "spatial_dispersion_m": float(report.spatial_dispersion_m),
        "phase_margin_rad": float(report.phase_margin_rad),
        "spatial_margin_m": float(report.spatial_margin_m),
        "phase_locked": bool(report.phase_locked),
        "spatial_locked": bool(report.spatial_locked),
        "lock_achieved": bool(report.lock_achieved),
        "consecutive_lock_samples": int(report.consecutive_lock_samples),
    }


def merge_window_tolerance_profile_to_dict(
    profile: MergeWindowToleranceProfile,
) -> dict[str, float | str]:
    """Convert a resolved tolerance profile into a JSON-safe dictionary.

    Parameters
    ----------
    profile : MergeWindowToleranceProfile
        The resolved tolerance profile to serialise.

    Returns
    -------
    dict[str, float | str]
        The JSON-safe tolerance-profile dictionary.
    """
    return {
        "name": str(profile.name),
        "phase_tol_rad": float(profile.phase_tol_rad),
        "spatial_tol_m": float(profile.spatial_tol_m),
        "multiplier": float(profile.multiplier),
        "baseline_phase_tol_rad": float(profile.baseline_phase_tol_rad),
        "baseline_spatial_tol_m": float(profile.baseline_spatial_tol_m),
    }
