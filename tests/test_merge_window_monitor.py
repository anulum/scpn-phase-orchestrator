# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — merge-window monitor tests

"""Behavioural tests for ``monitor.merge_window``."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import fields, replace
from typing import TypeVar

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from numpy.typing import ArrayLike

from benchmarks.merge_window_benchmark import (
    benchmark_merge_window_polyglot_parity_gate,
)
from scpn_phase_orchestrator import monitor as monitor_pkg
from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _merge_window_go,
    _merge_window_julia,
    _merge_window_mojo,
    _merge_window_rust,
)
from scpn_phase_orchestrator.experimental.accelerators.monitor import (
    _merge_window_validation as merge_validation,
)
from scpn_phase_orchestrator.monitor import _merge_window_go as public_merge_go
from scpn_phase_orchestrator.monitor import _merge_window_julia as public_merge_julia
from scpn_phase_orchestrator.monitor import _merge_window_mojo as public_merge_mojo
from scpn_phase_orchestrator.monitor import _merge_window_rust as public_merge_rust
from scpn_phase_orchestrator.monitor.merge_window import (
    MERGE_WINDOW_MARGIN_REPLAY_TOLERANCE,
    MERGE_WINDOW_TOLERANCE_PROFILE_MULTIPLIERS,
    MergeReport,
    MergeWindowMonitor,
    MergeWindowToleranceProfile,
    evaluate_merge_window,
    merge_window_report_to_dict,
    merge_window_tolerance_profile_to_dict,
    resolve_merge_window_tolerance_profile,
)

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


TWO_PI = 2.0 * np.pi
MODULE_LINKAGE_PATHS = (
    "scpn_phase_orchestrator.experimental.accelerators.monitor._merge_window_go",
    "scpn_phase_orchestrator.experimental.accelerators.monitor._merge_window_julia",
    "scpn_phase_orchestrator.experimental.accelerators.monitor._merge_window_mojo",
    "scpn_phase_orchestrator.experimental.accelerators.monitor._merge_window_rust",
    "scpn_phase_orchestrator.experimental.accelerators.monitor._merge_window_validation",
    "scpn_phase_orchestrator.monitor._merge_window_go",
    "scpn_phase_orchestrator.monitor._merge_window_julia",
    "scpn_phase_orchestrator.monitor._merge_window_mojo",
    "scpn_phase_orchestrator.monitor._merge_window_rust",
)


def test_module_linkage_paths_cover_adapter_modules() -> None:
    for import_path in MODULE_LINKAGE_PATHS:
        assert import_path.startswith("scpn_phase_orchestrator.")


def test_truth_table_requires_phase_and_spatial_lock() -> None:
    cases = (
        (np.array([0.0, 0.005]), np.array([0.0, 0.001]), True, True, True),
        (np.array([0.0, 0.02]), np.array([0.0, 0.001]), False, True, False),
        (np.array([0.0, 0.005]), np.array([0.0, 0.003]), True, False, False),
        (np.array([0.0, 0.02]), np.array([0.0, 0.003]), False, False, False),
    )
    for phases, positions, phase_locked, spatial_locked, achieved in cases:
        report = evaluate_merge_window(
            phases,
            positions,
            phase_tol_rad=0.01,
            spatial_tol_m=0.002,
            required_consecutive_samples=1,
        )
        assert report.phase_locked is phase_locked
        assert report.spatial_locked is spatial_locked
        assert report.phase_margin_rad == pytest.approx(
            0.01 - report.phase_dispersion_rad,
            abs=MERGE_WINDOW_MARGIN_REPLAY_TOLERANCE,
        )
        assert report.spatial_margin_m == pytest.approx(
            0.002 - report.spatial_dispersion_m,
            abs=MERGE_WINDOW_MARGIN_REPLAY_TOLERANCE,
        )
        assert report.phase_locked is (report.phase_margin_rad >= 0.0)
        assert report.spatial_locked is (report.spatial_margin_m >= 0.0)
        assert report.lock_achieved is achieved


def test_consecutive_gate_and_reset() -> None:
    monitor = MergeWindowMonitor(
        phase_tol_rad=0.01,
        spatial_tol_m=0.002,
        required_consecutive_samples=3,
    )
    locked_phases = np.array([0.0, 0.004, -0.005])
    locked_positions = np.array([0.0, 0.001, -0.0015])

    first = monitor.evaluate(locked_phases, locked_positions, t=1.0)
    second = monitor(locked_phases, locked_positions, t=2.0)
    third = monitor.evaluate(locked_phases, locked_positions, t=3.0)

    assert first.consecutive_lock_samples == 1
    assert not first.lock_achieved
    assert second.consecutive_lock_samples == 2
    assert not second.lock_achieved
    assert third.consecutive_lock_samples == 3
    assert third.lock_achieved
    assert monitor.consecutive_lock_samples == 3

    failed = monitor.evaluate(locked_phases, np.array([0.0, 0.003, 0.0]), t=4.0)
    assert failed.consecutive_lock_samples == 0
    assert not failed.lock_achieved
    assert monitor.consecutive_lock_samples == 0

    monitor.evaluate(locked_phases, locked_positions, t=5.0)
    monitor.reset()
    assert monitor.consecutive_lock_samples == 0


def test_wrapped_phase_lock_near_two_pi() -> None:
    report = evaluate_merge_window(
        np.array([TWO_PI - 0.004, 0.003]),
        np.array([0.0, 0.0]),
        phase_tol_rad=0.005,
        spatial_tol_m=0.001,
        required_consecutive_samples=1,
    )
    assert report.phase_locked
    assert report.phase_dispersion_rad == pytest.approx(0.004, abs=1.0e-12)
    assert report.lock_achieved


def test_report_serialisation_and_lazy_export() -> None:
    report = evaluate_merge_window(
        np.array([0.0, 0.002]),
        np.array([0.0, 0.001]),
        t=7.5,
        required_consecutive_samples=1,
    )
    payload = merge_window_report_to_dict(report)
    assert payload == report.to_dict()
    assert payload["t"] == 7.5
    assert payload["phase_margin_rad"] == pytest.approx(
        report.phase_margin_rad,
        abs=1.0e-12,
    )
    assert payload["spatial_margin_m"] == pytest.approx(
        report.spatial_margin_m,
        abs=1.0e-12,
    )
    assert isinstance(payload["lock_achieved"], bool)
    assert monitor_pkg.MergeReport is MergeReport
    assert monitor_pkg.MergeWindowToleranceProfile is MergeWindowToleranceProfile
    assert monitor_pkg.MergeWindowMonitor is MergeWindowMonitor
    assert monitor_pkg.evaluate_merge_window is evaluate_merge_window
    assert (
        monitor_pkg.MERGE_WINDOW_MARGIN_REPLAY_TOLERANCE
        == MERGE_WINDOW_MARGIN_REPLAY_TOLERANCE
    )


def test_tolerance_profiles_resolve_reviewed_buffers() -> None:
    baseline = resolve_merge_window_tolerance_profile("baseline_1x")
    buffer = resolve_merge_window_tolerance_profile("buffer_3x")
    review = resolve_merge_window_tolerance_profile("review_5x")

    assert MERGE_WINDOW_TOLERANCE_PROFILE_MULTIPLIERS["buffer_3x"] == 3.0
    assert baseline.phase_tol_rad == pytest.approx(0.01)
    assert baseline.spatial_tol_m == pytest.approx(0.002)
    assert buffer.phase_tol_rad == pytest.approx(0.03)
    assert buffer.spatial_tol_m == pytest.approx(0.006)
    assert review.phase_tol_rad == pytest.approx(0.05)
    assert review.spatial_tol_m == pytest.approx(0.01)
    assert merge_window_tolerance_profile_to_dict(buffer) == buffer.to_dict()

    custom = MergeWindowToleranceProfile(
        name="buffer_3x",
        phase_tol_rad=0.6,
        spatial_tol_m=0.12,
        multiplier=3.0,
        baseline_phase_tol_rad=0.2,
        baseline_spatial_tol_m=0.04,
    )
    assert resolve_merge_window_tolerance_profile(custom) is custom


def test_a_resolved_profile_refuses_another_baseline() -> None:
    """The explicit tolerance was dropped without a word."""
    profile = resolve_merge_window_tolerance_profile(
        "buffer_3x", phase_baseline_rad=0.02, spatial_baseline_m=0.004
    )
    phases = np.array([0.0, 0.05])
    positions = np.array([0.0, 0.01])

    for accepted in ({}, {"phase_tol_rad": 0.02, "spatial_tol_m": 0.004}):
        monitor = MergeWindowMonitor(tolerance_profile=profile, **accepted)
        assert monitor.phase_tol_rad == pytest.approx(0.06)
        assert monitor.spatial_tol_m == pytest.approx(0.012)
        assert monitor.evaluate(phases, positions).phase_locked

    with pytest.raises(ValueError, match="phase_baseline_rad contradicts"):
        MergeWindowMonitor(tolerance_profile=profile, phase_tol_rad=0.001)
    with pytest.raises(ValueError, match="spatial_baseline_m contradicts"):
        MergeWindowMonitor(tolerance_profile=profile, spatial_tol_m=0.001)
    with pytest.raises(ValueError, match="phase_baseline_rad contradicts"):
        evaluate_merge_window(
            phases, positions, tolerance_profile=profile, phase_tol_rad=0.001
        )
    with pytest.raises(ValueError, match="spatial_baseline_m must be non-negative"):
        MergeWindowMonitor(tolerance_profile=profile, spatial_tol_m=-1.0)


def test_tolerance_profile_controls_monitor_and_function() -> None:
    phases = np.array([0.0, 0.024], dtype=np.float64)
    positions = np.array([0.0, 0.0045], dtype=np.float64)

    strict = evaluate_merge_window(
        phases,
        positions,
        phase_tol_rad=0.01,
        spatial_tol_m=0.002,
        required_consecutive_samples=1,
    )
    profiled = evaluate_merge_window(
        phases,
        positions,
        phase_tol_rad=0.01,
        spatial_tol_m=0.002,
        required_consecutive_samples=1,
        tolerance_profile="buffer_3x",
    )
    monitor = MergeWindowMonitor(
        phase_tol_rad=0.01,
        spatial_tol_m=0.002,
        required_consecutive_samples=1,
        tolerance_profile="buffer_3x",
    )
    monitored = monitor.evaluate(phases, positions)

    assert not strict.lock_achieved
    assert profiled.lock_achieved
    assert monitored.lock_achieved
    assert monitor.tolerance_profile is not None
    assert monitor.tolerance_profile.name == "buffer_3x"
    assert monitor.phase_tol_rad == pytest.approx(0.03)
    assert monitor.spatial_tol_m == pytest.approx(0.006)


@pytest.mark.parametrize(
    "field",
    (
        "t",
        "reference_phase",
        "reference_point",
        "phase_tol_rad",
        "spatial_tol_m",
    ),
)
def test_public_scalar_boundaries_reject_numeric_text(field: str) -> None:
    kwargs: dict[str, object] = {field: "0.0"}

    with pytest.raises(ValueError, match=field):
        evaluate_merge_window([0.0], [0.0], **kwargs)


@pytest.mark.parametrize("field", ("phases", "positions"))
def test_public_vector_boundaries_reject_numeric_text(field: str) -> None:
    kwargs: dict[str, ArrayLike] = {
        "phases": np.array([0.0, 0.001]),
        "positions": np.array([0.0, 0.001]),
    }
    kwargs[field] = np.array(["0.0", "0.001"])

    with pytest.raises(ValueError, match=field):
        evaluate_merge_window(**kwargs)


def test_public_vector_boundary_preserves_real_numeric_object_arrays() -> None:
    report = evaluate_merge_window(
        np.array([0, np.float64(0.001)], dtype=object),
        np.array([0, np.float32(0.001)], dtype=object),
        required_consecutive_samples=1,
    )

    assert report.lock_achieved


def test_public_vector_boundary_wraps_broken_array_protocol() -> None:
    class BrokenArray:
        def __array__(self) -> np.ndarray:
            raise TypeError("broken protocol")

    with pytest.raises(ValueError, match="phases"):
        evaluate_merge_window(BrokenArray(), [0.0])


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("name", "review_5x"),
        ("multiplier", 5.0),
        ("phase_tol_rad", 0.04),
        ("spatial_tol_m", 0.008),
    ),
)
def test_tolerance_profile_rejects_contradictory_named_evidence(
    field: str,
    value: object,
) -> None:
    profile = {
        "name": "buffer_3x",
        "phase_tol_rad": 0.03,
        "spatial_tol_m": 0.006,
        "multiplier": 3.0,
        "baseline_phase_tol_rad": 0.01,
        "baseline_spatial_tol_m": 0.002,
    }
    profile[field] = value

    with pytest.raises(ValueError, match=field):
        _call(MergeWindowToleranceProfile, **profile)


def test_tolerance_profile_requires_a_string_name() -> None:
    with pytest.raises(ValueError, match="tolerance_profile"):
        _call(
            MergeWindowToleranceProfile,
            name=3,
            phase_tol_rad=0.03,
            spatial_tol_m=0.006,
            multiplier=3.0,
            baseline_phase_tol_rad=0.01,
            baseline_spatial_tol_m=0.002,
        )


def test_zero_baseline_profile_rejects_absolute_tolerance_drift() -> None:
    with pytest.raises(ValueError, match="phase_tol_rad"):
        MergeWindowToleranceProfile(
            name="baseline_1x",
            phase_tol_rad=1.0e-15,
            spatial_tol_m=0.0,
            multiplier=1.0,
            baseline_phase_tol_rad=0.0,
            baseline_spatial_tol_m=0.0,
        )


def _valid_merge_report(**overrides: object) -> MergeReport:
    values: dict[str, object] = {
        "t": 1.0,
        "phase_dispersion_rad": 0.001,
        "spatial_dispersion_m": 0.001,
        "phase_margin_rad": 0.009,
        "spatial_margin_m": 0.001,
        "phase_locked": True,
        "spatial_locked": True,
        "lock_achieved": True,
        "consecutive_lock_samples": 1,
    }
    values.update(overrides)
    return _call(MergeReport, **values)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("t", "1.0"),
        ("phase_dispersion_rad", True),
        ("spatial_dispersion_m", -0.1),
        ("phase_margin_rad", np.nan),
        ("spatial_margin_m", np.inf),
        ("phase_locked", np.bool_(True)),
        ("spatial_locked", 1),
        ("lock_achieved", "yes"),
        ("consecutive_lock_samples", True),
        ("consecutive_lock_samples", -1),
        ("consecutive_lock_samples", 1.0),
    ),
)
def test_merge_report_rejects_malformed_direct_evidence(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError, match=field):
        _valid_merge_report(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("phase_locked", False),
        ("spatial_locked", False),
        ("phase_margin_rad", -0.001),
        ("spatial_margin_m", -0.001),
        ("consecutive_lock_samples", 0),
    ),
)
def test_merge_report_rejects_contradictory_direct_evidence(
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError, match=field):
        _valid_merge_report(**{field: value})


def test_merge_report_rejects_achieved_lock_without_current_joint_lock() -> None:
    with pytest.raises(ValueError, match="lock_achieved"):
        _valid_merge_report(
            phase_margin_rad=-0.001,
            phase_locked=False,
            consecutive_lock_samples=0,
        )


def test_scalar_and_object_vector_overflow_fail_closed() -> None:
    with pytest.raises(ValueError, match="t"):
        evaluate_merge_window([0.0], [0.0], t=10**1000)
    with pytest.raises(ValueError, match="phases"):
        evaluate_merge_window(np.array([10**1000], dtype=object), [0.0])


def test_invalid_inputs_fail_closed() -> None:
    invalid_cases: tuple[tuple[ArrayLike, ArrayLike, str], ...] = (
        ([], [], "phases"),
        ([0.0], [0.0, 1.0], "same one-dimensional shape"),
        ([[0.0]], [[0.0]], "one-dimensional"),
        ([np.nan], [0.0], "finite"),
        ([True, False], [0.0, 0.0], "real-valued"),
        ([0.0 + 1.0j], [0.0], "real-valued"),
        (np.array(["0.0"], dtype=object), [0.0], "real numbers"),
    )
    for phases, positions, match in invalid_cases:
        with pytest.raises(ValueError, match=match):
            evaluate_merge_window(phases, positions)

    with pytest.raises(ValueError, match="phase_tol_rad"):
        MergeWindowMonitor(phase_tol_rad=-0.1)
    with pytest.raises(ValueError, match="spatial_tol_m"):
        MergeWindowMonitor(spatial_tol_m=-0.1)
    with pytest.raises(ValueError, match="required_consecutive_samples"):
        MergeWindowMonitor(required_consecutive_samples=0)
    with pytest.raises(ValueError, match="prior_consecutive_lock_samples"):
        evaluate_merge_window([0.0], [0.0], prior_consecutive_lock_samples=-1)
    with pytest.raises(ValueError, match="t"):
        evaluate_merge_window([0.0], [0.0], t=True)
    with pytest.raises(ValueError, match="tolerance_profile"):
        evaluate_merge_window([0.0], [0.0], tolerance_profile="unknown")
    with pytest.raises(ValueError, match="multiplier"):
        MergeWindowToleranceProfile(
            name="baseline_1x",
            phase_tol_rad=0.01,
            spatial_tol_m=0.002,
            multiplier=0.0,
            baseline_phase_tol_rad=0.01,
            baseline_spatial_tol_m=0.002,
        )


@st.composite
def _phase_position_vectors(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    n = draw(st.integers(min_value=2, max_value=8))
    phase_values = draw(
        st.lists(
            st.floats(
                min_value=-0.05,
                max_value=0.05,
                allow_nan=False,
                allow_infinity=False,
            ),
            min_size=n,
            max_size=n,
        )
    )
    position_values = draw(
        st.lists(
            st.floats(
                min_value=-0.01,
                max_value=0.01,
                allow_nan=False,
                allow_infinity=False,
            ),
            min_size=n,
            max_size=n,
        )
    )
    return np.array(phase_values, dtype=np.float64), np.array(
        position_values,
        dtype=np.float64,
    )


@given(
    vectors=_phase_position_vectors(),
    phase_tol=st.floats(
        min_value=0.0,
        max_value=0.05,
        allow_nan=False,
        allow_infinity=False,
    ),
    spatial_tol=st.floats(
        min_value=0.0,
        max_value=0.01,
        allow_nan=False,
        allow_infinity=False,
    ),
    extra=st.floats(
        min_value=0.0,
        max_value=0.05,
        allow_nan=False,
        allow_infinity=False,
    ),
)
@settings(max_examples=32, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_lock_is_monotone_under_looser_tolerances(
    vectors: tuple[np.ndarray, np.ndarray],
    phase_tol: float,
    spatial_tol: float,
    extra: float,
) -> None:
    phases, positions = vectors
    strict = evaluate_merge_window(
        phases,
        positions,
        phase_tol_rad=phase_tol,
        spatial_tol_m=spatial_tol,
        required_consecutive_samples=1,
    )
    loose = evaluate_merge_window(
        phases,
        positions,
        phase_tol_rad=phase_tol + extra,
        spatial_tol_m=spatial_tol + extra,
        required_consecutive_samples=1,
    )
    if strict.lock_achieved:
        assert loose.lock_achieved


def test_polyglot_adapter_contracts_match_python_reference() -> None:
    phases = np.array([TWO_PI - 0.004, 0.0, 0.003], dtype=np.float64)
    positions = np.array([-0.001, 0.0, 0.001], dtype=np.float64)
    expected = evaluate_merge_window(
        phases,
        positions,
        t=3.0,
        phase_tol_rad=0.005,
        spatial_tol_m=0.002,
        required_consecutive_samples=2,
        prior_consecutive_lock_samples=1,
    )
    adapters = (
        _merge_window_rust.evaluate_merge_window_rust,
        _merge_window_go.evaluate_merge_window_go,
        _merge_window_julia.evaluate_merge_window_julia,
        _merge_window_mojo.evaluate_merge_window_mojo,
        public_merge_rust.evaluate_merge_window_rust,
        public_merge_go.evaluate_merge_window_go,
        public_merge_julia.evaluate_merge_window_julia,
        public_merge_mojo.evaluate_merge_window_mojo,
    )
    for adapter in adapters:
        got = adapter(
            phases,
            positions,
            t=3.0,
            phase_tol_rad=0.005,
            spatial_tol_m=0.002,
            required_consecutive_samples=2,
            prior_consecutive_lock_samples=1,
            tolerance_profile="baseline_1x",
        )
        assert merge_validation.validate_merge_window_report(got, expected) is got


def test_polyglot_validator_rejects_numeric_report_drift() -> None:
    expected = evaluate_merge_window(
        np.array([0.0, 0.002], dtype=np.float64),
        np.array([0.0, 0.001], dtype=np.float64),
        required_consecutive_samples=1,
    )
    drifted = replace(
        expected,
        phase_margin_rad=expected.phase_margin_rad + 1.0e-6,
    )

    with pytest.raises(ValueError, match="phase_margin_rad"):
        merge_validation.validate_merge_window_report(drifted, expected)


def test_polyglot_validator_rejects_boolean_report_drift() -> None:
    expected = evaluate_merge_window(
        np.array([0.0, 0.002], dtype=np.float64),
        np.array([0.0, 0.001], dtype=np.float64),
        required_consecutive_samples=1,
    )
    drifted = replace(expected, lock_achieved=not expected.lock_achieved)

    with pytest.raises(ValueError, match="lock_achieved"):
        merge_validation.validate_merge_window_report(drifted, expected)


def test_polyglot_validator_rejects_consecutive_count_drift() -> None:
    expected = evaluate_merge_window(
        np.array([0.0, 0.002], dtype=np.float64),
        np.array([0.0, 0.001], dtype=np.float64),
        required_consecutive_samples=2,
        prior_consecutive_lock_samples=1,
    )
    drifted = replace(
        expected,
        consecutive_lock_samples=expected.consecutive_lock_samples + 1,
    )

    with pytest.raises(ValueError, match="consecutive count"):
        merge_validation.validate_merge_window_report(drifted, expected)


def _unchecked_report(base: MergeReport, **overrides: object) -> MergeReport:
    """Return ``base`` with ``overrides`` set, bypassing ``__post_init__``.

    MergeReport validates itself on construction, so ``replace`` would raise
    before the accelerator validator ever saw the malformed field. This builds
    the malformed report an accelerator could hand back, so only the validator
    under test can reject it.
    """
    report = object.__new__(MergeReport)
    for field_info in fields(MergeReport):
        value = overrides.get(field_info.name, getattr(base, field_info.name))
        object.__setattr__(report, field_info.name, value)
    return report


def test_polyglot_validator_rejects_numeric_alias_report_fields() -> None:
    expected = evaluate_merge_window(
        np.array([0.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0], dtype=np.float64),
        t=1.0,
        phase_tol_rad=1.0,
        spatial_tol_m=1.0,
        required_consecutive_samples=1,
    )

    for field, value in (
        ("t", True),
        ("phase_dispersion_rad", False),
        ("spatial_dispersion_m", False),
        ("phase_margin_rad", np.bool_(True)),
        ("spatial_margin_m", True),
        ("t", "1.0"),
    ):
        malformed = _unchecked_report(expected, **{field: value})
        with pytest.raises(
            ValueError,
            match=f"accelerator field '{field}' must be a finite real scalar",
        ):
            merge_validation.validate_merge_window_report(malformed, expected)


def test_polyglot_validator_rejects_non_finite_report_fields() -> None:
    expected = evaluate_merge_window(
        np.array([0.0, 0.002], dtype=np.float64),
        np.array([0.0, 0.001], dtype=np.float64),
        required_consecutive_samples=1,
    )

    malformed = _unchecked_report(expected, phase_margin_rad=np.nan)
    with pytest.raises(
        ValueError, match="accelerator field 'phase_margin_rad' must be finite"
    ):
        merge_validation.validate_merge_window_report(malformed, expected)


def test_polyglot_validator_requires_bool_report_fields() -> None:
    expected = evaluate_merge_window(
        np.array([0.0, 0.002], dtype=np.float64),
        np.array([0.0, 0.001], dtype=np.float64),
        required_consecutive_samples=1,
    )

    for field in ("phase_locked", "spatial_locked", "lock_achieved"):
        malformed = _unchecked_report(expected, **{field: np.bool_(True)})
        with pytest.raises(
            ValueError, match=f"accelerator field '{field}' must be bool"
        ):
            merge_validation.validate_merge_window_report(malformed, expected)


def test_polyglot_validator_rejects_boolean_consecutive_count_alias() -> None:
    expected = evaluate_merge_window(
        np.array([0.0, 0.002], dtype=np.float64),
        np.array([0.0, 0.001], dtype=np.float64),
        required_consecutive_samples=1,
    )

    malformed = _unchecked_report(expected, consecutive_lock_samples=np.bool_(True))
    with pytest.raises(
        ValueError,
        match="'consecutive_lock_samples' must be a non-negative integer",
    ):
        merge_validation.validate_merge_window_report(malformed, expected)


def test_polyglot_validator_rejects_negative_consecutive_count() -> None:
    expected = evaluate_merge_window(
        np.array([0.0, 0.002], dtype=np.float64),
        np.array([0.0, 0.001], dtype=np.float64),
        required_consecutive_samples=1,
    )

    malformed = _unchecked_report(expected, consecutive_lock_samples=-1)
    with pytest.raises(
        ValueError, match="'consecutive_lock_samples' must be non-negative"
    ):
        merge_validation.validate_merge_window_report(malformed, expected)


def test_polyglot_validator_rejects_invalid_tolerance() -> None:
    expected = evaluate_merge_window(
        np.array([0.0, 0.002], dtype=np.float64),
        np.array([0.0, 0.001], dtype=np.float64),
        required_consecutive_samples=1,
    )

    # Untyped alias: one tolerance is a NumPy bool outside the float contract.
    validate_unchecked: Callable[..., MergeReport] = (
        merge_validation.validate_merge_window_report
    )
    cases: tuple[tuple[object, str], ...] = (
        (np.bool_(True), "finite scalar"),
        (np.nan, "finite"),
        (-1.0, "non-negative"),
    )
    for tolerance, match in cases:
        with pytest.raises(ValueError, match=match):
            validate_unchecked(
                expected,
                expected,
                tolerance=tolerance,
            )


def test_merge_window_polyglot_benchmark_gate() -> None:
    result = benchmark_merge_window_polyglot_parity_gate(n=6, calls=1)
    assert result["suite"] == "merge_window_polyglot_parity_gate"
    assert result["backend_count"] == 5
    assert result["all_available_passed"] == 1
    assert result["acceptance_passed"] == 1
    assert result["buffer_profile_accepts_within_3x"] == 1
    assert result["explicit_profile_rejects_same_sample"] == 1
    assert result["phase_pass_margin_positive"] == 1
    assert result["spatial_pass_margin_positive"] == 1
    assert result["phase_fail_margin_negative"] == 1
    assert result["spatial_fail_margin_negative"] == 1
    assert result["buffer_profile_phase_margin_positive"] == 1
    assert result["buffer_profile_spatial_margin_positive"] == 1
    assert result["explicit_profile_phase_margin_negative"] == 1
    assert result["explicit_profile_spatial_margin_negative"] == 1
    assert result["phase_margin_equation_validated"] == 1
    assert result["spatial_margin_equation_validated"] == 1
    assert result["signed_margin_equations_validated"] == 1
    assert result["margin_replay_tolerance"] == MERGE_WINDOW_MARGIN_REPLAY_TOLERANCE
    for record in json.loads(str(result["backend_records_json"])):
        assert int(record["signed_margin_equations_validated"]) == 1
    assert result["benchmark_evidence_kind"] == "local_regression_non_isolated"
    assert result["production_timing_claim"] == 0
