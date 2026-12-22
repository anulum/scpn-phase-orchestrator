# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — reviewable auto-binding proposals

"""Review-only binding proposal builders for CSV, event-log, and graph inputs.

The module converts imported source text into ``StudioProjectState`` proposals
with provenance, confidence factors, validator output, and inferred channel
assignments. CSV samples are checked for numeric finite channels, event logs for
event structure, and graph payloads for node/edge integrity before YAML is
generated. The functions never activate bindings or mutate runtime state; they
prepare operator-review artifacts.
"""

from __future__ import annotations

import csv
import io
import tempfile
from collections.abc import Mapping, Sequence
from math import isfinite
from pathlib import Path
from typing import Any, cast

import numpy as np
import yaml
from numpy.typing import NDArray

from scpn_phase_orchestrator._json_input import decode_json
from scpn_phase_orchestrator.autotune.discovery import (
    discover_time_series_structure,
    infer_sample_rate_from_time_column,
)
from scpn_phase_orchestrator.autotune.sindy_options import (
    DEFAULT_SINDY_OPTIONS,
    SindyOptions,
)
from scpn_phase_orchestrator.binding import load_binding_spec, validate_binding_spec
from scpn_phase_orchestrator.exceptions import BindingError
from scpn_phase_orchestrator.studio.workflow import (
    BindingProposal,
    ImportedSourceSummary,
    JsonValue,
    RuntimeSnapshot,
    StudioProjectState,
)

__all__ = [
    "propose_binding_from_event_log",
    "propose_binding_from_graph",
    "propose_binding_from_time_series_csv",
]


_CHANNEL_ORDER = ("P", "I", "S")
FloatArray = NDArray[np.float64]


class _EventLogSourceSummary(ImportedSourceSummary):
    """Reduced summary of an event-log data source."""

    @property
    def event_count(self) -> int:
        """Return the number of events in the source."""
        return self.sample_count


def propose_binding_from_time_series_csv(
    csv_text: str,
    *,
    sample_rate_hz: float | None,
    project_name: str,
    sindy_options: SindyOptions | None = None,
) -> StudioProjectState:
    """Propose a review-only binding for a tabular time-series replay.

    Parameters
    ----------
    csv_text : str
        Raw CSV text.
    sample_rate_hz : float | None
        Sampling rate in Hz.
    project_name : str
        Name of the project.
    sindy_options : SindyOptions | None
        Operator options for phase-SINDy discovery — the sparsity threshold and
        the confidence policy. Defaults to the conservative shared options.

    Returns
    -------
    StudioProjectState
        A review-only binding for a tabular time-series replay.

    Raises
    ------
    ValueError
        If the inputs are invalid or inconsistent.
    """
    options = sindy_options or DEFAULT_SINDY_OPTIONS
    payload = csv_text.encode("utf-8")
    reader = csv.DictReader(io.StringIO(csv_text))
    if not reader.fieldnames:
        raise ValueError("CSV header is required")

    rows = list(reader)
    time_columns = {"time", "timestamp", "t"}
    channels = tuple(
        field
        for field in reader.fieldnames
        if field.strip().lower() not in time_columns
    )
    if not channels:
        raise ValueError("CSV must contain at least one signal channel")
    if not rows:
        raise ValueError("CSV must contain at least one sample")
    signal_table = _numeric_signal_table(rows, channels)

    inferred_channels = _inferred_channels(len(channels), prefer_event=False)
    resolved_sample_rate_hz, sample_rate_inference = _resolve_sample_rate_hz(
        sample_rate_hz,
        rows=rows,
        fieldnames=reader.fieldnames,
    )
    sample_period_s = 1.0 / resolved_sample_rate_hz
    discovery = discover_time_series_structure(
        signal_table,
        columns=channels,
        sample_period_s=sample_period_s,
        config=options.to_discovery_config(),
    )
    discovered_dynamics = discovery.discovered_dynamics(
        policy=options.confidence_policy,
    )
    family_specs = _families_for_time_series(
        channels=channels,
        inferred_channels=inferred_channels,
        signal_table=signal_table,
        sample_rate_hz=resolved_sample_rate_hz,
        sample_period_s=sample_period_s,
    )
    extractor_parameter_proposals = _extractor_parameter_proposals(family_specs)
    initial_coupling_proposal = _initial_coupling_proposal(
        discovery=discovery.to_audit_record(),
        inferred_channels=inferred_channels,
    )
    yaml_text = _binding_yaml(
        project_name=project_name,
        sample_period_s=sample_period_s,
        family_specs=family_specs,
        initial_coupling_proposal=initial_coupling_proposal,
    )
    validation_errors = _validation_errors(yaml_text)
    confidence: dict[str, float] = {
        "phase_quality": _bounded_confidence(min(1.0, len(rows) / 3.0)),
        "channel_coverage": _bounded_confidence(min(1.0, len(channels) / 2.0)),
        "validator_acceptance": 1.0 if not validation_errors else 0.0,
    }
    confidence.update(
        {
            name: _bounded_confidence(value)
            for name, value in discovery.confidence_evidence.items()
        }
    )
    source_columns: list[JsonValue] = []
    source_columns.extend(channels)
    provenance: dict[str, JsonValue] = {
        "input_family": "time_series",
        "sample_rate_hz": float(resolved_sample_rate_hz),
        "sample_rate_inference": sample_rate_inference,
        "source_columns": source_columns,
        "extractor_parameter_proposals": extractor_parameter_proposals,
        "initial_coupling_proposal": initial_coupling_proposal,
        "discovery_evidence": discovery.to_audit_record(),
        "discovered_dynamics": discovered_dynamics.to_audit_record(),
        "sindy_options": {
            "phase_sindy_threshold": options.phase_sindy_threshold,
            "confidence_policy": {
                "min_r_squared": options.confidence_policy.min_r_squared,
                "min_samples_per_parameter": (
                    options.confidence_policy.min_samples_per_parameter
                ),
            },
        },
        "validator": "load_binding_spec+validate_binding_spec",
    }
    source = ImportedSourceSummary.from_payload(
        source_kind="time_series_csv",
        payload=payload,
        channel_count=len(channels),
        sample_count=len(rows),
    )
    return _project_state(
        project_name=project_name,
        source=source,
        binding=BindingProposal(
            yaml_text=yaml_text,
            validation_errors=validation_errors,
            inferred_channels=inferred_channels,
            confidence_factors=confidence,
            provenance=provenance,
        ),
    )


def propose_binding_from_event_log(
    json_text: str,
    *,
    project_name: str,
) -> StudioProjectState:
    """Propose a review-only binding for a JSON event log.

    Parameters
    ----------
    json_text : str
        Raw JSON text.
    project_name : str
        Name of the project.

    Returns
    -------
    StudioProjectState
        A review-only binding for a JSON event log.
    """
    payload = json_text.encode("utf-8")
    events = _event_sequence(decode_json(json_text))
    source_names = sorted(
        {
            str(event.get("source"))
            for event in events
            if isinstance(event.get("source"), str) and event.get("source")
        }
    )
    times = [
        float(event["time"])
        for event in events
        if isinstance(event.get("time"), int | float)
        and not isinstance(event.get("time"), bool)
    ]
    span_s = max(times) - min(times) if len(times) >= 2 else 0.0
    yaml_text = _binding_yaml(
        project_name=project_name,
        sample_period_s=1.0,
        family_specs=(("event_log", "I", "event"),),
    )
    validation_errors = _validation_errors(yaml_text)
    event_density = _bounded_confidence(min(1.0, len(events) / 10.0))
    source_name_values: list[JsonValue] = []
    source_name_values.extend(source_names)
    provenance: dict[str, JsonValue] = {
        "input_family": "event_log",
        "event_count": len(events),
        "source_names": source_name_values,
        "time_span_s": span_s,
        "validator": "load_binding_spec+validate_binding_spec",
    }
    source = _EventLogSourceSummary.from_payload(
        source_kind="event_log_json",
        payload=payload,
        channel_count=max(1, len(source_names)),
        sample_count=len(events),
    )
    return _project_state(
        project_name=project_name,
        source=source,
        binding=BindingProposal(
            yaml_text=yaml_text,
            validation_errors=validation_errors,
            inferred_channels=("I",),
            confidence_factors={
                "event_density": event_density,
                "source_diversity": _bounded_confidence(
                    min(1.0, len(source_names) / 3.0)
                ),
                "validator_acceptance": 1.0 if not validation_errors else 0.0,
            },
            provenance=provenance,
        ),
    )


def propose_binding_from_graph(
    json_text: str,
    *,
    project_name: str,
) -> StudioProjectState:
    """Propose a review-only binding for a graph JSON payload.

    Parameters
    ----------
    json_text : str
        Raw JSON text.
    project_name : str
        Name of the project.

    Returns
    -------
    StudioProjectState
        A review-only binding for a graph JSON payload.

    Raises
    ------
    ValueError
        If the inputs are invalid or inconsistent.
    """
    payload = json_text.encode("utf-8")
    graph = _mapping(decode_json(json_text), "graph")
    nodes = _sequence(graph.get("nodes"), "graph.nodes")
    edges = _sequence(graph.get("edges", ()), "graph.edges")
    node_ids = {_node_id(node) for node in nodes}
    if not node_ids:
        raise ValueError("graph must contain at least one node")
    for edge in edges:
        edge_map = _mapping(edge, "graph.edges[]")
        edge_source = str(edge_map.get("source", ""))
        target = str(edge_map.get("target", ""))
        missing = sorted({edge_source, target} - node_ids)
        if missing:
            raise ValueError(f"unknown graph node in edge: {missing[0]}")

    yaml_text = _binding_yaml(
        project_name=project_name,
        sample_period_s=1.0,
        family_specs=(("graph_topology", "S", "graph"),),
    )
    validation_errors = _validation_errors(yaml_text)
    source = ImportedSourceSummary.from_payload(
        source_kind="graph_json",
        payload=payload,
        channel_count=1,
        sample_count=len(nodes),
    )
    return _project_state(
        project_name=project_name,
        source=source,
        binding=BindingProposal(
            yaml_text=yaml_text,
            validation_errors=validation_errors,
            inferred_channels=("S",),
            confidence_factors={
                "topology_integrity": 1.0,
                "edge_density": _bounded_confidence(
                    min(1.0, len(edges) / len(node_ids))
                ),
                "validator_acceptance": 1.0 if not validation_errors else 0.0,
            },
            provenance={
                "input_family": "graph",
                "node_count": len(node_ids),
                "edge_count": len(edges),
                "validator": "load_binding_spec+validate_binding_spec",
            },
        ),
    )


def _numeric_signal_table(
    rows: Sequence[Mapping[str, str]],
    columns: Sequence[str],
) -> FloatArray:
    """Return the numeric signal table from the source data."""
    values: list[list[float]] = []
    for row_index, row in enumerate(rows):
        row_values: list[float] = []
        for column in columns:
            try:
                value = float(row[column])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"CSV channel {column!r} has non-numeric sample at row {row_index}"
                ) from exc
            if not isfinite(value):
                raise ValueError(
                    f"CSV channel {column!r} has non-finite sample at row {row_index}"
                )
            row_values.append(value)
        values.append(row_values)
    return np.asarray(values, dtype=np.float64)


def _resolve_sample_rate_hz(
    sample_rate_hz: float | None,
    *,
    rows: Sequence[Mapping[str, str]],
    fieldnames: Sequence[str],
) -> tuple[float, str]:
    """Resolve the sample rate (Hz) from the source metadata."""
    if sample_rate_hz is None:
        return infer_sample_rate_from_time_column(rows, fieldnames)
    if sample_rate_hz <= 0.0 or not isfinite(sample_rate_hz):
        raise ValueError("sample_rate_hz must be positive")
    return float(sample_rate_hz), "explicit"


def _event_sequence(value: object) -> tuple[Mapping[str, Any], ...]:
    """Return the validated event sequence from the source."""
    events = _sequence(value, "event log")
    if not events:
        raise ValueError("event log must contain at least one event")
    event_maps = tuple(_mapping(event, "event log[]") for event in events)
    for event in event_maps:
        if "event" not in event:
            raise ValueError("event log entries must include an event field")
    return event_maps


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    """Return ``value`` as a mapping, else raise ``ValueError``."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _sequence(value: object, label: str) -> tuple[Any, ...]:
    """Return ``value`` as a non-string sequence, else raise."""
    if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
        raise ValueError(f"{label} must be a sequence")
    return tuple(value)


def _node_id(node: object) -> str:
    """Return the validated node id, else raise."""
    node_map = _mapping(node, "graph.nodes[]")
    raw_id = node_map.get("id")
    if not isinstance(raw_id, str) or not raw_id:
        raise ValueError("graph nodes must include a non-empty string id")
    return raw_id


def _inferred_channels(count: int, *, prefer_event: bool) -> tuple[str, ...]:
    """Return the channels inferred from the source data."""
    order = ("I", "P", "S") if prefer_event else _CHANNEL_ORDER
    return tuple(order[index % len(order)] for index in range(count))


def _families_for_channels(channels: Sequence[str]) -> tuple[tuple[str, str, str], ...]:
    """Return the oscillator families for the channels."""
    families = []
    for index, channel in enumerate(channels):
        extractor = {"P": "physical", "I": "event", "S": "ring"}.get(
            channel, "physical"
        )
        families.append((f"auto_{channel.lower()}_{index}", channel, extractor))
    return tuple(families)


def _families_for_time_series(
    *,
    channels: Sequence[str],
    inferred_channels: Sequence[str],
    signal_table: FloatArray,
    sample_rate_hz: float,
    sample_period_s: float,
) -> tuple[tuple[str, str, str, dict[str, JsonValue]], ...]:
    """Return the oscillator families for the time series."""
    families = []
    for index, (source_column, channel) in enumerate(
        zip(channels, inferred_channels, strict=True)
    ):
        extractor = {"P": "physical", "I": "event", "S": "ring"}.get(
            channel, "physical"
        )
        series = signal_table[:, index]
        config: dict[str, JsonValue] = {
            "source_column": str(source_column),
            "source_column_index": index,
            "sample_rate_hz": float(sample_rate_hz),
            "sample_period_s": float(sample_period_s),
            "normalisation": "zscore",
            "finite_sample_count": int(series.size),
            "mean": float(np.mean(series)),
            "std": float(np.std(series)),
            "min": float(np.min(series)),
            "max": float(np.max(series)),
            "proposal_status": "review_only",
        }
        families.append((f"auto_{channel.lower()}_{index}", channel, extractor, config))
    return tuple(families)


def _extractor_parameter_proposals(
    family_specs: Sequence[tuple[str, str, str, Mapping[str, JsonValue]]],
) -> list[JsonValue]:
    """Return the proposed phase-extractor parameters."""
    return [
        {
            "family": family_name,
            "channel": channel,
            "extractor_type": extractor_type,
            "parameters": dict(config),
            "review_required": True,
        }
        for family_name, channel, extractor_type, config in family_specs
    ]


def _initial_coupling_proposal(
    *,
    discovery: Mapping[str, JsonValue],
    inferred_channels: Sequence[str],
) -> dict[str, JsonValue]:
    """Return the initial coupling proposal from the data."""
    columns = [str(column) for column in _sequence(discovery.get("columns"), "columns")]
    size = len(columns)
    raw = np.zeros((size, size), dtype=np.float64)
    column_index = {column: index for index, column in enumerate(columns)}

    _accumulate_directed_edges(
        raw,
        column_index=column_index,
        edges=_edge_sequence(discovery, "learned_graph"),
        weight_field="abs_coefficient",
    )
    _accumulate_directed_edges(
        raw,
        column_index=column_index,
        edges=_edge_sequence(discovery, "phase_sindy", key="coupling_edges"),
        weight_field="abs_coefficient",
    )
    _accumulate_correlation_edges(
        raw,
        column_index=column_index,
        edges=_edge_sequence(discovery, "correlation_graph"),
    )

    np.fill_diagonal(raw, 0.0)
    maximum = float(np.max(raw)) if raw.size else 0.0
    matrix = raw if maximum <= 0.0 else 0.45 * raw / maximum
    matrix = np.where(np.isfinite(matrix), matrix, 0.0)
    np.fill_diagonal(matrix, 0.0)
    rounded = [[round(float(value), 12) for value in row] for row in matrix.tolist()]
    columns_json: list[JsonValue] = list(columns)
    channels_json: list[JsonValue] = list(inferred_channels)
    matrix_json: list[JsonValue] = [list(row) for row in rounded]
    coupling_edges: list[JsonValue] = []
    for target_index, row in enumerate(rounded):
        for source_index, strength in enumerate(row):
            if target_index == source_index or strength <= 0.0:
                continue
            coupling_edges.append(
                {
                    "source": columns[source_index],
                    "target": columns[target_index],
                    "source_channel": inferred_channels[source_index],
                    "target_channel": inferred_channels[target_index],
                    "strength": strength,
                }
            )

    return {
        "template": "auto_initial_k",
        "orientation": "target_by_source",
        "columns": columns_json,
        "channels": channels_json,
        "matrix": matrix_json,
        "edge_count": len(coupling_edges),
        "edges": coupling_edges,
        "scale": "max_evidence_to_0.45",
        "review_required": True,
    }


def _edge_sequence(
    discovery: Mapping[str, JsonValue],
    section: str,
    *,
    key: str = "edges",
) -> tuple[Mapping[str, JsonValue], ...]:
    """Return the validated coupling-edge sequence."""
    payload = discovery.get(section)
    if not isinstance(payload, Mapping):
        return ()
    edges = payload.get(key)
    if not isinstance(edges, Sequence) or isinstance(edges, str | bytes | bytearray):
        return ()
    return tuple(edge for edge in edges if isinstance(edge, Mapping))


def _accumulate_directed_edges(
    matrix: FloatArray,
    *,
    column_index: Mapping[str, int],
    edges: Sequence[Mapping[str, JsonValue]],
    weight_field: str,
) -> None:
    """Accumulate directed coupling edges from the data."""
    for edge in edges:
        source = edge.get("source")
        target = edge.get("target")
        weight = edge.get(weight_field)
        if not isinstance(source, str) or not isinstance(target, str):
            continue
        if source not in column_index or target not in column_index:
            continue
        if not isinstance(weight, int | float) or isinstance(weight, bool):
            continue
        value = abs(float(weight))
        if not isfinite(value):
            continue
        matrix[column_index[target], column_index[source]] += value


def _accumulate_correlation_edges(
    matrix: FloatArray,
    *,
    column_index: Mapping[str, int],
    edges: Sequence[Mapping[str, JsonValue]],
) -> None:
    """Accumulate correlation-based coupling edges."""
    for edge in edges:
        source = edge.get("source")
        target = edge.get("target")
        weight = edge.get("abs_correlation")
        if not isinstance(source, str) or not isinstance(target, str):
            continue
        if source not in column_index or target not in column_index:
            continue
        if not isinstance(weight, int | float) or isinstance(weight, bool):
            continue
        value = 0.5 * abs(float(weight))
        if not isfinite(value):
            continue
        source_index = column_index[source]
        target_index = column_index[target]
        matrix[target_index, source_index] += value
        matrix[source_index, target_index] += value


def _binding_yaml(
    *,
    project_name: str,
    sample_period_s: float,
    family_specs: Sequence[
        tuple[str, str, str] | tuple[str, str, str, Mapping[str, Any]]
    ],
    initial_coupling_proposal: Mapping[str, JsonValue] | None = None,
) -> str:
    """Render the binding proposal as a binding-spec YAML document."""
    if not project_name:
        raise ValueError("project_name must be non-empty")
    layers: list[JsonValue] = []
    oscillator_families: dict[str, JsonValue] = {}
    good_layers: list[JsonValue] = []
    for index, raw_family_spec in enumerate(family_specs):
        family_name, channel, extractor_type, config = _normalise_family_spec(
            raw_family_spec
        )
        oscillator_id = f"osc_{index}"
        good_layers.append(index)
        layers.append(
            {
                "name": f"replay_{index}",
                "index": index,
                "oscillator_ids": [oscillator_id],
                "family": family_name,
            }
        )
        oscillator_families[family_name] = {
            "channel": channel,
            "extractor_type": extractor_type,
            "config": dict(config),
        }

    document: dict[str, JsonValue] = {
        "name": project_name,
        "version": "0.1.0",
        "safety_tier": "research",
        "sample_period_s": float(f"{sample_period_s:.12g}"),
        "control_period_s": float(
            f"{max(sample_period_s, sample_period_s * 10.0):.12g}"
        ),
        "layers": layers,
        "oscillator_families": oscillator_families,
        "coupling": {
            "base_strength": 0.45,
            "decay_alpha": 0.3,
            "templates": _coupling_templates(initial_coupling_proposal),
        },
        "cross_channel_couplings": cast(
            list[JsonValue],
            _cross_channel_couplings(initial_coupling_proposal),
        ),
        "drivers": {
            "physical": {"zeta": 0.0, "psi": 0.0},
            "informational": {"zeta": 0.02},
            "symbolic": {"zeta": 0.02},
        },
        "objectives": {
            "good_layers": good_layers,
            "bad_layers": [],
            "good_weight": 1.0,
            "bad_weight": 1.0,
        },
        "boundaries": [],
        "actuators": [
            {
                "name": "coupling_global",
                "knob": "K",
                "scope": "global",
                "limits": [0.0, 3.0],
            }
        ],
        "amplitude": {
            "mu": 1.0,
            "epsilon": 0.3,
            "amp_coupling_strength": 0.2,
            "amp_coupling_decay": 0.3,
        },
        "policy": "policy.yaml",
    }
    yaml_text = yaml.safe_dump(
        document,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=False,
    )
    return (
        "# Review-only binding proposal. Inspect before copying into a domainpack.\n"
        f"{yaml_text}"
    )


def _normalise_family_spec(
    raw_family_spec: tuple[str, str, str] | tuple[str, str, str, Mapping[str, Any]],
) -> tuple[str, str, str, Mapping[str, Any]]:
    """Return the normalised oscillator-family spec."""
    if len(raw_family_spec) == 3:
        family_name, channel, extractor_type = raw_family_spec
        return family_name, channel, extractor_type, {}
    family_name, channel, extractor_type, config = raw_family_spec
    return family_name, channel, extractor_type, config


def _coupling_templates(
    initial_coupling_proposal: Mapping[str, JsonValue] | None,
) -> dict[str, JsonValue]:
    """Return the coupling templates for the proposal."""
    if not initial_coupling_proposal:
        return {}
    return {
        "auto_initial_k": {
            "orientation": initial_coupling_proposal["orientation"],
            "columns": initial_coupling_proposal["columns"],
            "channels": initial_coupling_proposal["channels"],
            "matrix": initial_coupling_proposal["matrix"],
            "scale": initial_coupling_proposal["scale"],
            "review_required": True,
        }
    }


def _cross_channel_couplings(
    initial_coupling_proposal: Mapping[str, JsonValue] | None,
) -> list[dict[str, JsonValue]]:
    """Return the proposed cross-channel couplings."""
    if not initial_coupling_proposal:
        return []
    channel_strengths: dict[tuple[str, str], float] = {}
    for edge in _sequence(initial_coupling_proposal.get("edges"), "initial K edges"):
        if not isinstance(edge, Mapping):
            continue
        source = edge.get("source_channel")
        target = edge.get("target_channel")
        strength = edge.get("strength")
        if not isinstance(source, str) or not isinstance(target, str):
            continue
        source = source.strip()
        target = target.strip()
        if not source or not target:
            continue
        if source == target:
            continue
        if not isinstance(strength, int | float) or isinstance(strength, bool):
            continue
        value = float(strength)
        if not isfinite(value) or value <= 0.0:
            continue
        key = (source, target)
        channel_strengths[key] = max(value, channel_strengths.get(key, 0.0))
    if not channel_strengths:
        return []
    couplings: list[dict[str, JsonValue]] = []
    for (source, target), strength in sorted(channel_strengths.items()):
        couplings.append(
            {
                "source": source,
                "target": target,
                "strength": float(f"{strength:.12g}"),
                "mode": "directed",
                "template": "auto_initial_k",
            }
        )
    return couplings


def _validation_errors(yaml_text: str) -> tuple[str, ...]:
    """Return the validation errors for the rendered binding YAML."""
    with tempfile.TemporaryDirectory(prefix="spo_binding_proposal_") as tmpdir:
        path = Path(tmpdir) / "binding_spec.yaml"
        path.write_text(yaml_text, encoding="utf-8")
        try:
            spec = load_binding_spec(path)
        except (BindingError, ValueError) as exc:
            return (str(exc),)
        return tuple(validate_binding_spec(spec))


def _project_state(
    *,
    project_name: str,
    source: ImportedSourceSummary,
    binding: BindingProposal,
) -> StudioProjectState:
    """Return the project state for the binding proposal."""
    return StudioProjectState(
        project_name=project_name,
        source=source,
        binding=binding,
        runtime=RuntimeSnapshot(
            R=0.0,
            Psi=0.0,
            K=0.45,
            alpha=0.3,
            zeta=0.0,
            regime="proposal_only",
            replay_status="proposal_only",
        ),
        metadata={"proposal_mode": "review_only"},
    )


def _bounded_confidence(value: float) -> float:
    """Return ``value`` as a confidence bounded to [0, 1]."""
    return max(0.0, min(1.0, float(value)))
