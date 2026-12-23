# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Infrastructure replay monitor suite

"""Deterministic infrastructure replay records for the integrated-information proxy.

These records are empirical benchmark proxies over circular phase trajectories
and are explicitly not theoretical IIT claims.
"""

from __future__ import annotations

from numbers import Integral, Real
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from scpn_phase_orchestrator.monitor.information_integration import (
    integrated_information,
)

__all__ = [
    "build_infrastructure_integrated_information_replays",
]

FloatArray: TypeAlias = NDArray[np.float64]

_TWO_PI = 2.0 * np.pi

_EXPECTED_RELATIONSHIPS = {
    "power_grid_islanding": (
        "power_grid_islanding < power_grid_resynchronisation "
        "in engineering-information proxy integration"
    ),
    "power_grid_resynchronisation": (
        "power_grid_resynchronisation > power_grid_islanding "
        "in engineering-information proxy integration"
    ),
    "traffic_spillback_fragmentation": (
        "traffic_spillback_fragmentation < traffic_platoon_recovery "
        "in engineering-information proxy integration"
    ),
    "traffic_platoon_recovery": (
        "traffic_platoon_recovery > traffic_spillback_fragmentation "
        "in engineering-information proxy integration"
    ),
}


def build_infrastructure_integrated_information_replays(
    *,
    n_samples: int = 256,
    n_bins: int = 8,
) -> tuple[dict[str, Any], ...]:
    """Build deterministic infrastructure replay records.

    Parameters
    ----------
    n_samples : int
        Number of trajectory samples per case. Must be an int >= 32.
    n_bins : int
        Histogram bins for ``integrated_information``. Must be an int >= 2.

    Returns
    -------
    tuple[dict[str, Any], ...]
        JSON-safe infrastructure replay records.

    Raises
    ------
    ValueError
        If parameters are invalid or the corpus does not satisfy ordering and schema
        validation.
    """
    _validate_replay_parameters(n_samples=n_samples, n_bins=n_bins)

    records = (
        _build_islanding_case(n_samples=n_samples, n_bins=n_bins),
        _build_resynchronisation_case(n_samples=n_samples, n_bins=n_bins),
        _build_traffic_spillback_case(n_samples=n_samples, n_bins=n_bins),
        _build_traffic_recovery_case(n_samples=n_samples, n_bins=n_bins),
    )

    _validate_replay_records(records)
    return records


def _validate_replay_parameters(*, n_samples: int, n_bins: int) -> None:
    """Validate the replay parameters: ``n_samples >= 32`` and ``n_bins >= 2``."""
    if (
        isinstance(n_samples, (bool, np.bool_))
        or not isinstance(n_samples, Integral)
        or n_samples < 32
    ):
        raise ValueError("n_samples must be an integer >= 32")
    if (
        isinstance(n_bins, (bool, np.bool_))
        or not isinstance(n_bins, Integral)
        or n_bins < 2
    ):
        raise ValueError("n_bins must be an integer >= 2")


def _validate_replay_records(records: tuple[dict[str, Any], ...]) -> None:
    """Validate the replay record corpus fields, domain, boundary, and ordering."""
    if len(records) < 2:
        raise ValueError("replay corpus must contain at least two records")

    required_fields = {
        "domain",
        "case_name",
        "description",
        "n_oscillators",
        "n_samples",
        "n_bins",
        "phi",
        "normalised_phi",
        "total_integration",
        "minimum_partition",
        "expected_relationship",
        "claim_boundary",
        "non_actuating",
    }
    for record in records:
        missing = required_fields - set(record.keys())
        if missing:
            raise ValueError(f"replay record missing fields: {sorted(missing)}")
        if record["domain"] != "infrastructure":
            raise ValueError("all replay records must use domain=infrastructure")
        if record["claim_boundary"] != "engineering_proxy_not_theoretical_iit":
            raise ValueError("invalid claim boundary value")
        if record["non_actuating"] is not True:
            raise ValueError("replay records must be non-actuating")
        case_name = record["case_name"]
        if not isinstance(case_name, str) or not case_name.strip():
            raise ValueError("case_name must be non-empty text")
        if (
            not isinstance(record["description"], str)
            or not record["description"].strip()
        ):
            raise ValueError("description must be non-empty text")
        if record["expected_relationship"] != _EXPECTED_RELATIONSHIPS.get(case_name):
            raise ValueError("expected_relationship must match the canonical case")
        record["n_oscillators"] = _validate_integer_field(
            record["n_oscillators"],
            name="n_oscillators",
            minimum=2,
        )
        record["n_samples"] = _validate_integer_field(
            record["n_samples"],
            name="n_samples",
            minimum=32,
        )
        record["n_bins"] = _validate_integer_field(
            record["n_bins"],
            name="n_bins",
            minimum=2,
        )
        _validate_record_metrics(record)
        _validate_minimum_partition(
            record["minimum_partition"],
            n_oscillators=int(record["n_oscillators"]),
        )

    case_by_name = {record["case_name"]: record for record in records}
    for key in _EXPECTED_RELATIONSHIPS:
        if key not in case_by_name:
            raise ValueError(f"missing replay case: {key}")
    if len(records) != len(_EXPECTED_RELATIONSHIPS) or len(case_by_name) != len(
        _EXPECTED_RELATIONSHIPS
    ):
        raise ValueError("replay corpus must contain exactly four unique cases")
    if len({record["n_samples"] for record in records}) != 1:
        raise ValueError("all replay records must use the same n_samples")
    if len({record["n_bins"] for record in records}) != 1:
        raise ValueError("all replay records must use the same n_bins")

    if not (
        case_by_name["power_grid_resynchronisation"]["phi"]
        > case_by_name["power_grid_islanding"]["phi"]
    ):
        raise ValueError(
            "power grid re-synchronisation integration must exceed islanding"
        )
    if not (
        case_by_name["traffic_platoon_recovery"]["phi"]
        > case_by_name["traffic_spillback_fragmentation"]["phi"]
    ):
        raise ValueError(
            "traffic platoon recovery integration must exceed spillback fragmentation"
        )


def _validate_record_metrics(record: dict[str, Any]) -> None:
    """Validate a record's phi, normalised-phi, and total-integration metrics."""
    phi = _validate_non_negative_real(record["phi"], name="phi")
    normalised_phi = _validate_unit_interval(
        record["normalised_phi"],
        name="normalised_phi",
    )
    total_integration = _validate_non_negative_real(
        record["total_integration"],
        name="total_integration",
    )
    if phi > total_integration + 1e-12:
        raise ValueError("phi must not exceed total_integration")
    expected_normalised_phi = float(
        np.clip(phi / np.log(int(record["n_bins"])), 0.0, 1.0)
    )
    if not np.isclose(
        normalised_phi,
        expected_normalised_phi,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError("normalised_phi must match phi/log(n_bins)")
    record["phi"] = phi
    record["normalised_phi"] = normalised_phi
    record["total_integration"] = total_integration


def _validate_non_negative_real(value: object, *, name: str) -> float:
    """Return ``value`` as a non-negative real float, else raise ``ValueError``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        if _has_complex_payload(value):
            raise ValueError(f"{name} must be real-valued")
        raise ValueError(f"{name} must be a finite non-negative real")
    scalar = float(value)
    if not np.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return scalar


def _contains_complex_alias(value: object) -> bool:
    """Return whether a string names a complex-number type alias."""
    try:
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (complex, np.complexfloating)) for item in raw.flat)


def _has_complex_payload(value: object) -> bool:
    """Return whether a value carries a complex-number payload."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError):
        return _contains_complex_alias(value)
    return bool(np.iscomplexobj(raw) or _contains_complex_alias(value))


def _validate_integer_field(value: object, *, name: str, minimum: int) -> int:
    """Return ``value`` as an integer at least ``minimum``, else raise."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        if _has_complex_payload(value):
            raise ValueError(f"{name} must be a real integer >= {minimum}")
        raise ValueError(f"{name} must be an integer >= {minimum}")
    scalar = int(value)
    if scalar < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return scalar


def _validate_unit_interval(value: object, *, name: str) -> float:
    """Return ``value`` as a float in [0, 1], else raise ``ValueError``."""
    scalar = _validate_non_negative_real(value, name=name)
    if scalar > 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
    return scalar


def _validate_minimum_partition(value: object, *, n_oscillators: int) -> None:
    """Validate the minimum-information partition covers each oscillator once."""
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("minimum_partition must be a pair of index lists")
    left = _validate_partition_side(value[0])
    right = _validate_partition_side(value[1])
    if not left or not right:
        raise ValueError("minimum_partition groups must be non-empty")
    if set(left).intersection(right):
        raise ValueError("minimum_partition groups must be disjoint")
    if set(left).union(right) != set(range(n_oscillators)):
        raise ValueError("minimum_partition must cover all oscillators")


def _validate_partition_side(value: object) -> tuple[int, ...]:
    """Validate one partition side's unique, in-range oscillator indices."""
    if not isinstance(value, list):
        raise ValueError("minimum_partition entries must be lists")
    indices: list[int] = []
    for item in value:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, Integral):
            if _has_complex_payload(item):
                raise ValueError(
                    "minimum_partition groups must contain real integer indices"
                )
            raise ValueError("minimum_partition groups must contain integer indices")
        index = int(item)
        if index < 0:
            raise ValueError(
                "minimum_partition groups must contain non-negative indices",
            )
        indices.append(index)
    if len(set(indices)) != len(indices):
        raise ValueError("minimum_partition groups must not contain duplicate indices")
    return tuple(indices)


def _build_record(
    *,
    case_name: str,
    description: str,
    phase_series: FloatArray,
    n_bins: int,
    expected_relationship: str,
) -> dict[str, Any]:
    """Build a JSON-safe replay record from a phase series via integrated info."""
    result = integrated_information(phase_series, n_bins=n_bins)
    left, right = result.minimum_partition

    return {
        "domain": "infrastructure",
        "case_name": case_name,
        "description": description,
        "n_oscillators": int(phase_series.shape[0]),
        "n_samples": int(phase_series.shape[1]),
        "n_bins": int(result.n_bins),
        "phi": float(result.phi),
        "normalised_phi": float(result.normalised_phi),
        "total_integration": float(result.total_integration),
        "minimum_partition": [list(left), list(right)],
        "expected_relationship": expected_relationship,
        "claim_boundary": "engineering_proxy_not_theoretical_iit",
        "non_actuating": True,
    }


def _time_axis(n_samples: int) -> NDArray[np.float64]:
    """Return a normalised time vector over ``n_samples`` spanning [0, 1)."""
    return np.arange(n_samples, dtype=np.float64)


def _power_grid_islanding_series(n_samples: int) -> FloatArray:
    """Build a power-grid islanding (loss-of-coupling) phase series."""
    t = _time_axis(n_samples) / n_samples
    group_a = np.array([0.08, 0.11, 0.14], dtype=np.float64)[:, None]
    group_b = np.array([0.31, 0.34, 0.37], dtype=np.float64)[:, None]
    phase_a = (group_a * t[None, :] + np.array([0.0, 0.2, 0.4])[:, None]) % 1.0
    phase_b = (group_b * t[None, :] + np.array([1.0, 1.2, 1.4])[:, None]) % 1.0
    series: FloatArray = (np.vstack((phase_a, phase_b)) * _TWO_PI) % _TWO_PI
    return series


def _power_grid_resynchronisation_series(n_samples: int) -> FloatArray:
    """Build a power-grid resynchronisation phase series."""
    islanding = _power_grid_islanding_series(n_samples)
    t = _time_axis(n_samples) / n_samples
    restored = (
        np.array([0.22, 0.24, 0.26, 0.28, 0.3, 0.32], dtype=np.float64)[:, None]
        * t[None, :]
    )
    restored = (
        restored + np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)[:, None]
    ) % 1.0
    switch = n_samples // 2
    return np.where(
        np.arange(n_samples)[None, :] < switch,
        islanding,
        (restored * _TWO_PI),
    )


def _traffic_spillback_fragmentation_series(n_samples: int) -> FloatArray:
    """Build a fragmented traffic-spillback phase series."""
    t = _time_axis(n_samples) / n_samples
    front_platoon = np.array([0.09, 0.13], dtype=np.float64)[:, None]
    rear_platoon = np.array([0.24, 0.28, 0.35, 0.39], dtype=np.float64)[:, None]
    phase_front = (
        front_platoon * t[None, :] + np.array([0.0, 0.15], dtype=np.float64)[:, None]
    ) % 1.0
    phase_rear = (
        rear_platoon * t[None, :]
        + np.array([0.6, 0.75, 0.9, 1.05], dtype=np.float64)[:, None]
    ) % 1.0
    return (np.vstack((phase_front, phase_rear)) * _TWO_PI) % _TWO_PI


def _traffic_platoon_recovery_series(n_samples: int) -> FloatArray:
    """Build a recovering traffic-platoon phase series."""
    spillback = _traffic_spillback_fragmentation_series(n_samples)
    t = _time_axis(n_samples) / n_samples
    recovered = (
        np.array([0.18, 0.2, 0.22, 0.24, 0.26, 0.28], dtype=np.float64)[:, None]
        * t[None, :]
    )
    recovered = (
        recovered
        + np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25], dtype=np.float64)[:, None]
    ) % 1.0
    switch = 2 * n_samples // 3
    return np.where(
        np.arange(n_samples)[None, :] < switch,
        spillback,
        (recovered * _TWO_PI) % _TWO_PI,
    )


def _build_islanding_case(*, n_samples: int, n_bins: int) -> dict[str, Any]:
    """Build the power-grid islanding replay record."""
    return _build_record(
        case_name="power_grid_islanding",
        description=(
            "Power-grid frequency replay with two islands drifting on divergent "
            "trajectories and no re-synchronisation in view."
        ),
        phase_series=_power_grid_islanding_series(n_samples),
        n_bins=n_bins,
        expected_relationship=(
            "power_grid_islanding < power_grid_resynchronisation "
            "in engineering-information proxy integration"
        ),
    )


def _build_resynchronisation_case(*, n_samples: int, n_bins: int) -> dict[str, Any]:
    """Build the power-grid resynchronisation replay record."""
    return _build_record(
        case_name="power_grid_resynchronisation",
        description=(
            "Power-grid replay where frequency islands are re-synchronised mid-run, "
            "restoring phase coherence."
        ),
        phase_series=_power_grid_resynchronisation_series(n_samples),
        n_bins=n_bins,
        expected_relationship=(
            "power_grid_resynchronisation > power_grid_islanding "
            "in engineering-information proxy integration"
        ),
    )


def _build_traffic_spillback_case(*, n_samples: int, n_bins: int) -> dict[str, Any]:
    """Build the traffic-spillback replay record."""
    return _build_record(
        case_name="traffic_spillback_fragmentation",
        description=(
            "Traffic-corridor replay with fragmented platoons: front and rear groups "
            "decohere and propagate different phases."
        ),
        phase_series=_traffic_spillback_fragmentation_series(n_samples),
        n_bins=n_bins,
        expected_relationship=(
            "traffic_spillback_fragmentation < traffic_platoon_recovery "
            "in engineering-information proxy integration"
        ),
    )


def _build_traffic_recovery_case(*, n_samples: int, n_bins: int) -> dict[str, Any]:
    """Build the traffic-platoon recovery replay record."""
    return _build_record(
        case_name="traffic_platoon_recovery",
        description=(
            "Traffic-corridor replay with platoon spillback recovery where groups "
            "re-align and recover phase coherence."
        ),
        phase_series=_traffic_platoon_recovery_series(n_samples),
        n_bins=n_bins,
        expected_relationship=(
            "traffic_platoon_recovery > traffic_spillback_fragmentation "
            "in engineering-information proxy integration"
        ),
    )
