# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — the OpenTelemetry SDK with exporters in memory

"""The OpenTelemetry SDK as the provider of the test process.

A process can set its providers once, so all tests share this one. Each test
gives its exporter a service name of its own and reads only that scope.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader, NumberDataPoint
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


class TelemetryBackend:
    """What the SDK has collected in this process."""

    def __init__(self) -> None:
        self._reader = InMemoryMetricReader()
        self._spans = InMemorySpanExporter()
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(SimpleSpanProcessor(self._spans))
        trace.set_tracer_provider(tracer_provider)
        metrics.set_meter_provider(MeterProvider(metric_readers=[self._reader]))

    def points(self, scope: str) -> dict[str, list[tuple[float, Mapping[str, object]]]]:
        """Return value and attributes of every data point of ``scope`` by metric."""
        data = self._reader.get_metrics_data()
        return {
            metric.name: [
                (point.value, dict(point.attributes or {}))
                for point in metric.data.data_points
                if isinstance(point, NumberDataPoint)
            ]
            for resource in (data.resource_metrics if data else ())
            for collected in resource.scope_metrics
            if collected.scope.name == scope
            for metric in collected.metrics
        }

    def spans(self, scope: str) -> list[ReadableSpan]:
        """Return the finished spans of ``scope`` in the order in which they ended."""
        return [
            span
            for span in self._spans.get_finished_spans()
            if span.instrumentation_scope and span.instrumentation_scope.name == scope
        ]


@cache
def telemetry_backend() -> TelemetryBackend:
    """Return the backend of this process; the first call sets it up."""
    return TelemetryBackend()
