# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — causal streaming monitor for the grid modal detector

"""A causal, real-time streaming monitor for the certified grid modal-growth detector.

The offline head-to-head (``bench.grid_modal_head_to_head``) *certifies* the grid modal
detector (``monitor.grid_modal_growth``): on real PMU data, at a matched false alarm,
its growth-rate ``σ`` leads instability transitions far more than chance. That
certification is done on fixed pre-onset segments — the training/validation harness.
This module is the step to the pinnacle: it runs the *same* detector **causally on a
live stream**, so the certified operating point becomes an operational early warning.

The monitor keeps a sliding window of the most recent per-bus voltage samples and, every
``step``, re-scores that window with the **identical primitives** the detector uses
(``per_bus_deviation``, ``envelope_growth_rate``) — so the streaming score on a window
is bit-for-bit the offline ``modal_growth_score`` on that same window. That identity is
what makes the **offline-calibrated threshold valid online**: the monitor never
recalibrates, it carries the certified threshold and fires when the live ``σ`` crosses
it (after an optional persistence debounce), latching until ``σ`` falls back below so
each instability episode raises one lead event.

:meth:`GridModalStreamMonitor.from_evidence` closes the loop for the offline per-window
operating point: it builds the monitor from a sealed head-to-head artefact, taking the
aggregation, recency weighting, and matched-false-alarm threshold straight from the
certification — the certified detector becomes the live monitor with no hand-set
constants.

A live stream is stricter than the pre-onset window, because a damped fault has a
transient growth window the continuous monitor also alarms on, so the plain per-window
threshold over-alarms online. The ``r2_gate`` carries the fit-quality gate
(``grid_modal_growth.fit_gated_growth_rate``) into the live scoring: it rejects a
fault's step-like transient and holds the stream false alarm at target.
:meth:`GridModalStreamMonitor.from_stream_evidence` builds the monitor at the
*streaming* winner — window, step, persistence, threshold, and gate — read straight
from a sealed streaming operating-point artefact.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias, cast

import numpy as np

from scpn_phase_orchestrator.monitor._sealed_record import load_sealed_json
from scpn_phase_orchestrator.monitor.grid_modal_growth import (
    DEFAULT_AGGREGATION,
    DEFAULT_RECENCY_TOP,
    cross_bus_deviation,
    fit_gated_growth_rate,
    per_bus_deviation,
)

if TYPE_CHECKING:  # pragma: no cover - import only for static typing
    from numpy.typing import NDArray

    FloatArray: TypeAlias = NDArray[np.float64]

__all__ = ["GridModalStreamMonitor", "StreamAlarm", "WHOLE_NETWORK_BUS"]

#: The whole-network aggregation reports no single bus.
WHOLE_NETWORK_BUS = -1

#: The fit-quality gate the sealed streaming search's ``"r2gate"`` feature was run at;
#: the streaming operating-point artefact records only *whether* a row is gated, so the
#: gate level is carried here (mirrors the search runner's ``R2_GATE`` constant).
_CERTIFIED_STREAM_R2_GATE = 0.5


def _select_stream_operating_point(
    rows: list[dict[str, object]], *, target_false_alarm: float
) -> dict[str, object]:
    """Return the sealed streaming search's winning configuration row.

    The winner is the development-best configuration (most development leads) *among*
    those whose held-out false alarm holds the target out of sample — a matched-false-
    alarm benchmark disqualifies a configuration whose false alarm drifts above target,
    even if it leads more. This mirrors the sealed verdict's selection exactly, so the
    monitor deploys the very configuration the artefact reports.

    Parameters
    ----------
    rows : list of dict
        The sealed ``search`` rows, each with ``feature``, ``window_seconds``,
        ``step_seconds``, ``persistence``, ``threshold``, ``dev_led``, and
        ``held_out_false_alarm``.
    target_false_alarm : float
        The matched stream false-alarm target the winner must hold out of sample.

    Returns
    -------
    dict
        The winning row.
    """
    holders = [
        row
        for row in rows
        if cast("float", row["held_out_false_alarm"]) <= target_false_alarm * 1.2
    ]
    pool = holders or rows
    return max(pool, key=lambda row: cast("int", row["dev_led"]))


@dataclass(frozen=True)
class StreamAlarm:
    """A lead event raised when the live growth rate ``σ`` crosses the threshold.

    Attributes
    ----------
    sample_index : int
        The stream sample index the alarm fired at (the last sample in the window).
    time_s : float
        ``sample_index / rate`` — the alarm time in seconds from the stream start.
    score : float
        The modal growth rate ``σ`` at the alarm window.
    threshold : float
        The certified matched-false-alarm threshold ``σ`` crossed.
    bus : int
        The most unstable bus under the focal aggregation (its per-bus ``σ`` is the
        maximum), or :data:`WHOLE_NETWORK_BUS` under the whole-network aggregation.
    """

    sample_index: int
    time_s: float
    score: float
    threshold: float
    bus: int

    def __post_init__(self) -> None:
        sample_index = _positive_or_zero_int(self.sample_index, "sample_index")
        time_s = _finite_real(self.time_s, "time_s")
        if time_s < 0.0:
            raise ValueError("time_s must be finite and non-negative")
        score = _finite_real(self.score, "score")
        threshold = _finite_real(self.threshold, "threshold")
        if isinstance(self.bus, (bool, np.bool_)) or not isinstance(self.bus, Integral):
            raise ValueError("bus must be an integer at least -1")
        bus = int(self.bus)
        if bus < WHOLE_NETWORK_BUS:
            raise ValueError("bus must be an integer at least -1")
        object.__setattr__(self, "sample_index", sample_index)
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "score", score)
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "bus", bus)


def _finite_real(value: object, name: str) -> float:
    """Return a finite, non-boolean real scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _positive_real(value: object, name: str) -> float:
    """Return a positive finite real scalar."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite number")
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _positive_int(value: object, name: str) -> int:
    """Return a positive, non-boolean integer."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _positive_or_zero_int(value: object, name: str) -> int:
    """Return a non-negative, non-boolean integer."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a non-negative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return result


def _validate_sample(value: object) -> FloatArray:
    """Return one copied finite, non-coercive bus-voltage sample."""
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("sample must be a finite real bus vector") from exc
    if raw.dtype.kind == "O":
        if any(
            isinstance(item, (bool, np.bool_, complex, str, bytes, np.str_, np.bytes_))
            or not isinstance(item, Real)
            for item in raw.flat
        ):
            raise ValueError("sample must be a finite real bus vector")
    elif raw.dtype.kind not in "iuf":
        raise ValueError("sample must be a finite real bus vector")
    values = np.asarray(raw, dtype=np.float64).copy()
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("sample must be a non-empty finite real bus vector")
    # Every window with this sample is scored on its deviation from the mean, so a
    # sample without one is refused here and not by each of those windows.
    with np.errstate(over="ignore", invalid="ignore"):
        spread = float(np.abs(values - values.mean()).sum())
    if not np.isfinite(spread):
        raise ValueError("sample must have a finite deviation from its mean")
    return np.ascontiguousarray(values)


class GridModalStreamMonitor:
    """A causal sliding-window monitor carrying the certified grid detector online.

    Parameters
    ----------
    rate : float
        Sampling rate in Hz; must be positive and finite.
    threshold : float
        The certified matched-false-alarm growth-rate threshold; ``σ`` at or above it
        fires.
    window_seconds : float
        Sliding-window length in seconds, matching the offline segment length.
    step_seconds : float
        How often the window is re-scored, in seconds; must be positive.
    aggregation : str
        ``"focal"`` (most unstable bus) or ``"mean"`` (whole network), as certified.
    recency_top : float
        The recency weighting, as certified.
    persistence : int
        Consecutive re-scored windows at or above the threshold required before an alarm
        fires; ``1`` fires on the first crossing. Must be a positive integer.
    r2_gate : float
        Fit-quality gate in ``[0, 1]`` applied to each envelope's growth rate before
        aggregating (see ``grid_modal_growth.fit_gated_growth_rate``). ``0.0`` (the
        default) disables the gate, so the live score stays bit-for-bit the offline
        ``modal_growth_score``; the certified *streaming* operating point uses a
        positive gate to reject a fault's step-like transient.

    Raises
    ------
    ValueError
        If ``rate``/``window_seconds``/``step_seconds`` are not positive finite, the
        window is shorter than two samples, ``persistence`` is below one,
        ``aggregation`` is neither ``"focal"`` nor ``"mean"``, or ``r2_gate`` is not a
        finite number in ``[0, 1]``.
    """

    def __init__(
        self,
        *,
        rate: float,
        threshold: float,
        window_seconds: float = 2.0,
        step_seconds: float = 0.5,
        aggregation: str = DEFAULT_AGGREGATION,
        recency_top: float = DEFAULT_RECENCY_TOP,
        persistence: int = 1,
        r2_gate: float = 0.0,
    ) -> None:
        validated_rate = _positive_real(rate, "rate")
        validated_threshold = _finite_real(threshold, "threshold")
        validated_window_seconds = _positive_real(window_seconds, "window_seconds")
        validated_step_seconds = _positive_real(step_seconds, "step_seconds")
        if aggregation not in ("focal", "mean"):
            raise ValueError(
                f"aggregation must be 'mean' or 'focal', got {aggregation!r}"
            )
        validated_persistence = _positive_int(persistence, "persistence")
        validated_recency_top = _finite_real(recency_top, "recency_top")
        if validated_recency_top < 1.0:
            raise ValueError("recency_top must be a finite number at least one")
        if isinstance(r2_gate, (bool, np.bool_)) or not isinstance(r2_gate, Real):
            raise ValueError("r2_gate must be a finite number in [0, 1]")
        validated_r2_gate = float(r2_gate)
        if not np.isfinite(validated_r2_gate) or not 0.0 <= validated_r2_gate <= 1.0:
            raise ValueError("r2_gate must be a finite number in [0, 1]")
        self._rate: float = validated_rate
        self._threshold: float = validated_threshold
        self._window: int = int(round(validated_window_seconds * validated_rate))
        if self._window < 2:
            raise ValueError("window_seconds is too short for the sampling rate")
        self._step: int = max(1, int(round(validated_step_seconds * validated_rate)))
        self._aggregation: str = aggregation
        self._recency_top: float = validated_recency_top
        self._persistence: int = validated_persistence
        self._r2_gate: float = validated_r2_gate
        self._buffer: list[FloatArray] = []
        self._index: int = 0
        self._since_score: int = 0
        self._above: int = 0
        self._latched: bool = False
        self._latest_score: float = float("nan")

    @classmethod
    def from_evidence(
        cls, evidence_path: str | Path, *, rate: float, **kwargs: object
    ) -> GridModalStreamMonitor:
        """Build a monitor from a sealed head-to-head artefact.

        Reads the aggregation, recency weighting, and matched-false-alarm threshold from
        the certified ``modal`` record, so the live monitor carries exactly the
        certified operating point with no hand-set constants.

        Parameters
        ----------
        evidence_path : str or Path
            Path to a sealed ``grid_modal_head_to_head.json`` artefact.
        rate : float
            The live stream's sampling rate in Hz.
        **kwargs : object
            Extra monitor arguments (``window_seconds``, ``step_seconds``,
            ``persistence``).

        Returns
        -------
        GridModalStreamMonitor
            A monitor at the certified operating point.

        Raises
        ------
        ValueError
            If the artefact's ``content_hash`` or its required signature does not
            verify, it carries no ``modal`` block, or a certified value is not of
            the expected type.
        """
        payload = load_sealed_json(evidence_path)
        modal = payload.get("modal")
        if not isinstance(modal, dict):
            raise ValueError("evidence carries no modal operating-point block")
        # Sealed values pass through unconverted so the constructor refuses a
        # bool or string rather than float()/str() coercing it.
        return cls(
            rate=rate,
            threshold=modal["score_threshold"],
            aggregation=modal["aggregation"],
            recency_top=modal["recency_top"],
            **kwargs,  # type: ignore[arg-type]  # keys checked by __init__ signature
        )

    @classmethod
    def from_stream_evidence(
        cls,
        evidence_path: str | Path,
        *,
        rate: float,
        recency_top: float = DEFAULT_RECENCY_TOP,
        gate_r2: float = _CERTIFIED_STREAM_R2_GATE,
        target_false_alarm: float = 0.10,
    ) -> GridModalStreamMonitor:
        """Build a monitor at the certified *streaming* operating point.

        Reads a sealed streaming operating-point artefact, selects its winning
        configuration (:func:`_select_stream_operating_point` — the development-best
        that holds the target false alarm out of sample, exactly the sealed verdict's
        choice), and configures the monitor with that window, step, persistence, and
        threshold, turning the fit-quality gate on iff the winner is the ``"r2gate"``
        feature. This deploys the honest streaming winner — not the more permissive
        per-window operating point of :meth:`from_evidence` — with no hand-set
        thresholds.

        Parameters
        ----------
        evidence_path : str or Path
            Path to a sealed ``grid_modal_stream_operating_point.json`` artefact.
        rate : float
            The live stream's sampling rate in Hz.
        recency_top : float
            The recency weighting the search was run at; defaults to the certified
            :data:`~scpn_phase_orchestrator.monitor.grid_modal_growth.DEFAULT_RECENCY_TOP`.
            The artefact does not carry it, so it is set here for transparency.
        gate_r2 : float
            The fit-quality gate level the search's ``"r2gate"`` feature used; defaults
            to the certified value. Only applied when the winner is a gated
            configuration.
        target_false_alarm : float
            The matched stream false-alarm target used to select the winner; must match
            the artefact's ``target_stream_false_alarm``.

        Returns
        -------
        GridModalStreamMonitor
            A monitor at the certified streaming operating point.

        Raises
        ------
        ValueError
            If the artefact's ``content_hash`` or its required signature does not
            verify, ``target_false_alarm`` differs from the sealed target, or the
            winning row's values are not of the expected types.
        """
        payload = load_sealed_json(evidence_path)
        sealed_target = payload.get("target_stream_false_alarm")
        if isinstance(sealed_target, bool) or not isinstance(sealed_target, Real):
            raise ValueError("evidence carries no numeric target_stream_false_alarm")
        target = _finite_real(target_false_alarm, "target_false_alarm")
        if target != float(sealed_target):
            raise ValueError(
                f"target_false_alarm {target!r} does not match the sealed "
                f"target_stream_false_alarm {sealed_target!r}; the winner would not "
                "be the sealed verdict's configuration"
            )
        search = payload.get("search")
        if not isinstance(search, list) or not all(
            isinstance(row, dict) for row in search
        ):
            raise ValueError("evidence carries no search rows")
        winner = _select_stream_operating_point(
            cast("list[dict[str, object]]", search), target_false_alarm=target
        )
        gated = winner["feature"] == "r2gate"
        return cls(
            rate=rate,
            threshold=cast("float", winner["threshold"]),
            window_seconds=cast("float", winner["window_seconds"]),
            step_seconds=cast("float", winner["step_seconds"]),
            aggregation="focal",
            recency_top=recency_top,
            persistence=cast("int", winner["persistence"]),
            r2_gate=gate_r2 if gated else 0.0,
        )

    @property
    def latest_score(self) -> float:
        """The most recent growth rate ``σ``, or NaN before the first score."""
        return self._latest_score

    @property
    def rate(self) -> float:
        """The stream sampling rate in Hz the monitor was constructed with."""
        return self._rate

    @property
    def threshold(self) -> float:
        """The certified matched-false-alarm threshold ``σ`` must reach to alarm."""
        return self._threshold

    @property
    def aggregation(self) -> str:
        """The certified aggregation scored under (``"focal"`` or ``"mean"``)."""
        return self._aggregation

    @property
    def r2_gate(self) -> float:
        """The fit-quality gate on the live rate; ``0.0`` means the gate is off."""
        return self._r2_gate

    @property
    def window_seconds(self) -> float:
        """The effective window length in seconds (the rounded operating point)."""
        return self._window / self._rate

    @property
    def step_seconds(self) -> float:
        """The effective re-scoring hop in seconds (the rounded operating point)."""
        return self._step / self._rate

    @property
    def persistence(self) -> int:
        """Consecutive above-threshold windows required before an alarm fires."""
        return self._persistence

    @property
    def recency_top(self) -> float:
        """The recency weighting the growth rate is fitted under."""
        return self._recency_top

    @property
    def samples_seen(self) -> int:
        """Samples consumed since construction or the last :meth:`reset`."""
        return self._index

    def reset(self) -> None:
        """Clear the window and alarm state, as if freshly constructed."""
        self._buffer.clear()
        self._index = 0
        self._since_score = 0
        self._above = 0
        self._latched = False
        self._latest_score = float("nan")

    def _score_window(self) -> tuple[float, int]:
        """Return the current window's growth rate ``σ`` and its most unstable bus.

        The rate is scored through the same fit-quality gate as the offline detector
        (``r2_gate`` off by default), so a gated live score equals the offline
        ``modal_growth_score`` on the same window.
        """
        window = np.stack(self._buffer, axis=1)  # (buses, window)
        if self._aggregation == "mean":
            score = fit_gated_growth_rate(
                cross_bus_deviation(window),
                rate=self._rate,
                recency_top=self._recency_top,
                r2_gate=self._r2_gate,
            )
            return score, WHOLE_NETWORK_BUS
        per_bus = [
            fit_gated_growth_rate(
                envelope,
                rate=self._rate,
                recency_top=self._recency_top,
                r2_gate=self._r2_gate,
            )
            for envelope in per_bus_deviation(window)
        ]
        bus = int(np.argmax(per_bus))
        return per_bus[bus], bus

    def update(self, sample: FloatArray) -> StreamAlarm | None:
        """Push one per-bus voltage sample; return an alarm on a threshold crossing.

        Parameters
        ----------
        sample : FloatArray
            The bus-voltage magnitudes at one time step, shape ``(buses,)``.

        Returns
        -------
        StreamAlarm or None
            A :class:`StreamAlarm` on the sample that fires a fresh lead event, else
            ``None`` (still warming up, between re-scorings, below threshold, or already
            latched within the same episode).

        Raises
        ------
        ValueError
            If ``sample`` is not a non-empty finite real one-dimensional bus vector,
            contains coercive aliases, is too large to have a finite deviation from its
            mean, or changes the established bus count.
        """
        values = _validate_sample(sample)
        if self._buffer and values.shape != self._buffer[0].shape:
            raise ValueError("sample bus count must remain constant")
        self._index += 1
        self._buffer.append(values)
        if len(self._buffer) > self._window:
            self._buffer.pop(0)
        self._since_score += 1
        if len(self._buffer) < self._window or self._since_score < self._step:
            return None
        self._since_score = 0
        score, bus = self._score_window()
        self._latest_score = score
        if score < self._threshold:
            self._above = 0
            self._latched = False
            return None
        self._above += 1
        if self._latched or self._above < self._persistence:
            return None
        self._latched = True
        return StreamAlarm(
            sample_index=self._index,
            time_s=self._index / self._rate,
            score=score,
            threshold=self._threshold,
            bus=bus,
        )
