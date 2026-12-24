# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — OpenTelemetry adapter tests

"""The exporter with the OpenTelemetry SDK, and in a process without the API."""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import TypeVar

import numpy as np
import pytest
from opentelemetry.trace import StatusCode

from scpn_phase_orchestrator.runtime import observability
from scpn_phase_orchestrator.runtime.observability import OTelExporter
from scpn_phase_orchestrator.upde.metrics import LayerState, LockSignature, UPDEState
from tests.telemetry_backend import TelemetryBackend, telemetry_backend

_DOCS = Path(__file__).parents[1] / "docs"

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


def _make_state() -> UPDEState:
    return UPDEState(
        layers=[
            LayerState(
                R=0.9,
                psi=0.5,
                mean_amplitude=1.0,
                lock_signatures={
                    "0_1": LockSignature(
                        source_layer=0, target_layer=1, plv=0.85, mean_lag=0.01
                    )
                },
            ),
        ],
        regime_id="coherent",
        stability_proxy=0.9,
        cross_layer_alignment=np.eye(1),
    )


@pytest.fixture
def backend() -> TelemetryBackend:
    return telemetry_backend()


@pytest.fixture
def without_api(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The observability module as an interpreter without OpenTelemetry loads it."""
    source = observability.__file__
    assert source is not None
    spec = importlib.util.spec_from_file_location("observability_without_api", source)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    # An import of a name that is bound to None fails like that of an absent one.
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    spec.loader.exec_module(module)
    return module


class TestWithTheSdk:
    """What an OpenTelemetry backend receives."""

    def test_a_step_sets_both_gauges_and_counts(
        self, backend: TelemetryBackend
    ) -> None:
        exp = OTelExporter("step")
        exp.record_step(_make_state(), step_idx=0)
        exp.record_step(_make_state(), step_idx=1)

        assert exp.enabled is True
        regime = {"spo.regime": "coherent"}
        assert backend.points("step") == {
            "spo.r_global": [(0.9, regime)],
            "spo.stability_proxy": [(0.9, regime)],
            "spo.steps_total": [(2, regime)],
        }

    def test_every_regime_has_a_data_point_of_its_own(
        self, backend: TelemetryBackend
    ) -> None:
        exp = OTelExporter("regimes")
        state = _make_state()
        exp.record_step(state, step_idx=0)
        exp.record_step(replace(state, regime_id="degraded"), step_idx=1)

        assert backend.points("regimes")["spo.steps_total"] == [
            (1, {"spo.regime": "coherent"}),
            (1, {"spo.regime": "degraded"}),
        ]

    def test_a_regime_change_is_a_span_with_both_regimes(
        self, backend: TelemetryBackend
    ) -> None:
        OTelExporter("change").record_regime_change("nominal", "degraded")

        (span,) = backend.spans("change")
        assert span.name == "spo.regime_change"
        assert dict(span.attributes or {}) == {
            "spo.regime.old": "nominal",
            "spo.regime.new": "degraded",
        }

    def test_a_span_carries_its_attributes_and_its_parent(
        self, backend: TelemetryBackend
    ) -> None:
        exp = OTelExporter("nested")
        with exp.span("outer", {"key": "val"}) as span, exp.span("inner"):
            span.set_attribute("extra", 42)

        inner, outer = backend.spans("nested")
        assert [inner.name, outer.name] == ["inner", "outer"]
        assert dict(outer.attributes or {}) == {"key": "val", "extra": 42}
        assert dict(inner.attributes or {}) == {}
        assert inner.parent is not None
        assert outer.context is not None
        assert inner.parent.span_id == outer.context.span_id

    def test_an_error_inside_a_span_is_recorded_and_raised(
        self, backend: TelemetryBackend
    ) -> None:
        with (
            pytest.raises(RuntimeError, match="step failed"),
            OTelExporter("error").span("step"),
        ):
            raise RuntimeError("step failed")

        (span,) = backend.spans("error")
        assert span.status.status_code is StatusCode.ERROR
        assert [event.name for event in span.events] == ["exception"]

    @pytest.mark.parametrize(
        "page", ["guide/production.md", "reference/api/adapters.md"]
    )
    def test_the_documentation_names_the_exported_metrics(
        self, backend: TelemetryBackend, page: str
    ) -> None:
        OTelExporter("documented").record_step(_make_state(), step_idx=0)

        text = (_DOCS / page).read_text(encoding="utf-8")
        named = re.findall(r"^\| `(spo\.[a-z_.]+)` \|", text, flags=re.M)
        assert named == list(backend.points("documented"))


class TestWithoutTheApi:
    """The same calls when ``opentelemetry-api`` is not installed."""

    def test_every_call_passes_and_records_nothing(
        self, without_api: ModuleType
    ) -> None:
        exp = without_api.OTelExporter("absent")

        assert exp.enabled is False
        exp.record_step(_make_state(), step_idx=0)
        exp.record_regime_change("nominal", "degraded")
        with exp.span("test.span", {"key": "val"}) as span, span as entered:
            assert entered is span
            span.set_attribute("extra", 42)
            span.set_status(None)
            span.end()

    def test_invalid_input_is_still_refused(self, without_api: ModuleType) -> None:
        exp = without_api.OTelExporter("absent")

        with pytest.raises(ValueError, match="step_idx"):
            exp.record_step(_make_state(), step_idx=-1)
        with pytest.raises(ValueError, match="regime"):
            exp.record_regime_change("", "degraded")
        with pytest.raises(ValueError, match="span name"), exp.span("bad name"):
            pass


class TestOTelExporter:
    """Names, labels and values that the exporter refuses."""

    @pytest.mark.parametrize("name", ["", "bad\nspan", True])
    def test_span_rejects_invalid_name(self, name: object) -> None:
        exp = OTelExporter()
        with pytest.raises(ValueError, match="span name"), _call(exp.span, name):
            pass

    @pytest.mark.parametrize(
        "attributes",
        [{"": "v"}, {"bad\nkey": "v"}, {"ok": object()}, []],
    )
    def test_span_rejects_invalid_attributes(self, attributes: object) -> None:
        exp = OTelExporter()
        with (
            pytest.raises(ValueError, match="attributes"),
            _call(
                exp.span,
                "test",
                attributes=attributes,
            ),
        ):
            pass

    @pytest.mark.parametrize("step_idx", [-1, 1.5, True])
    def test_record_step_rejects_invalid_step_index(self, step_idx: object) -> None:
        exp = OTelExporter()
        with pytest.raises(ValueError, match="step_idx"):
            _call(exp.record_step, _make_state(), step_idx=step_idx)

    def test_record_step_rejects_nonfinite_stability_proxy(self) -> None:
        exp = OTelExporter()
        state = UPDEState(
            layers=[LayerState(R=0.9, psi=0.5)],
            regime_id="coherent",
            stability_proxy=float("nan"),
            cross_layer_alignment=np.eye(1),
        )
        with pytest.raises(ValueError, match="stability_proxy"):
            exp.record_step(state, step_idx=0)

    @pytest.mark.parametrize(
        ("old", "new"),
        [("", "next"), ("old", ""), ("bad\nold", "new"), ("old", True)],
    )
    def test_record_regime_change_rejects_invalid_labels(
        self,
        old: object,
        new: object,
    ) -> None:
        exp = OTelExporter()
        with pytest.raises(ValueError, match="regime"):
            _call(exp.record_regime_change, old, new)

    @pytest.mark.parametrize("service_name", ["", "1spo", "bad name", "bad/name"])
    def test_invalid_service_name_rejected(self, service_name: str) -> None:
        with pytest.raises(ValueError, match="service_name"):
            OTelExporter(service_name=service_name)

    @pytest.mark.parametrize(
        ("arguments", "scope"), [((), "spo"), (("custom-spo.v2",), "custom-spo.v2")]
    )
    def test_the_service_name_is_the_scope(
        self, backend: TelemetryBackend, arguments: tuple[str, ...], scope: str
    ) -> None:
        with OTelExporter(*arguments).span("named"):
            pass
        assert "named" in [span.name for span in backend.spans(scope)]
