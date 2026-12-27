# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — QueueWaves config tests

from __future__ import annotations

import json
import textwrap
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

import pytest

from scpn_phase_orchestrator.apps.queuewaves.config import (
    AlertSink,
    ConfigCompiler,
    CouplingConfig,
    QueueWavesConfig,
    SecurityConfig,
    ServerConfig,
    ServiceDef,
    ThresholdConfig,
    _require_finite_non_negative,
    _require_int_range,
    _require_non_empty,
    load_config,
)

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


def test_require_non_empty_accepts_non_empty() -> None:
    assert _require_non_empty("abc", "field") == "abc"


def test_require_non_empty_rejects_empty_or_none() -> None:
    with pytest.raises(ValueError, match="must be a non-empty string"):
        _require_non_empty("", "field")
    with pytest.raises(ValueError, match="must be a non-empty string"):
        _call(_require_non_empty, None, "field")


def test_require_finite_non_negative_normalises_numeric_input() -> None:
    # Untyped alias: the helper normalises numeric text outside its float hint.
    require_unchecked: Callable[..., float] = _require_finite_non_negative
    numeric_text: object = "3.25"
    assert require_unchecked(numeric_text, "field") == 3.25


@pytest.mark.parametrize(
    "value",
    [-1, float("nan"), "not_a_number"],
)
def test_require_finite_non_negative_rejects_invalid_inputs(value: float) -> None:
    with pytest.raises(ValueError, match="must be finite and non-negative"):
        _require_finite_non_negative(value, "field")


def test_require_int_range_parses_numeric_and_respects_bounds() -> None:
    # Untyped alias: the helper parses numeric text and floats outside its hint.
    require_unchecked: Callable[..., int] = _require_int_range
    numeric_text: object = "16"
    integral_float: object = 8.0
    assert require_unchecked(numeric_text, "field", 4) == 16
    assert require_unchecked(integral_float, "field", 4) == 8


def test_require_int_range_rejects_non_integral_inputs() -> None:
    # Untyped alias: the test feeds text outside the declared int contract.
    require_unchecked: Callable[..., int] = _require_int_range
    bad_text: object = "bad"
    with pytest.raises(ValueError, match="must be an integer"):
        require_unchecked(bad_text, "field", 1)
    with pytest.raises(ValueError, match="must be an integer"):
        _require_int_range(True, "field", 1)


def test_load_config_accepts_numeric_buffer_length_from_string(tmp_path: Path) -> None:
    cfg_text = textwrap.dedent("""\
        prometheus_url: "http://prom:9090"
        services:
          - name: svc-a
            promql: up
        buffer_length: "128"
    """)
    cfg_path = tmp_path / "queuewaves.yaml"
    cfg_path.write_text(cfg_text, encoding="utf-8")

    cfg = load_config(cfg_path)
    assert cfg.buffer_length == 128


def test_load_config(tmp_path: Path) -> None:
    yaml_text = textwrap.dedent("""\
        prometheus_url: "http://prom:9090"
        scrape_interval_s: 10
        buffer_length: 32
        services:
          - name: svc-a
            promql: 'rate(http[1m])'
            layer: micro
            channel: P
          - name: tput
            promql: 'rate(http[5m])'
            layer: macro
        thresholds:
          r_bad_warn: 0.45
          r_bad_critical: 0.65
        coupling:
          strength: 0.40
          decay: 0.20
        alert_sinks:
          - url: "https://example.com/hook"
            format: slack
        server:
          port: 9999
        security:
          mode: production
          api_key_env: QUEUEWAVES_API_KEY
          rate_limit_per_minute: 240
    """)
    f = tmp_path / "qw.yaml"
    f.write_text(yaml_text, encoding="utf-8")
    cfg = load_config(f)
    assert cfg.prometheus_url == "http://prom:9090"
    assert len(cfg.services) == 2
    assert cfg.services[0].name == "svc-a"
    assert cfg.thresholds.r_bad_warn == 0.45
    assert cfg.coupling.strength == 0.40
    assert len(cfg.alert_sinks) == 1
    assert cfg.server.port == 9999
    assert cfg.security.mode == "production"
    assert cfg.security.api_key_env == "QUEUEWAVES_API_KEY"
    assert cfg.security.rate_limit_per_minute == 240


def test_load_config_recursion_error_is_parse_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import yaml

    path = tmp_path / "qw.yaml"
    path.write_text(
        "prometheus_url: http://prom:9090\nservices: []\n", encoding="utf-8"
    )

    def raise_recursion(_: str) -> object:
        raise RecursionError("nested YAML")

    monkeypatch.setattr(yaml, "safe_load", raise_recursion)
    with pytest.raises(ValueError, match="QueueWaves config YAML parse error"):
        load_config(path)


def test_config_compiler_layers(minimal_config: QueueWavesConfig) -> None:
    compiler = ConfigCompiler()
    spec = compiler.compile(minimal_config)
    assert spec.name == "queuewaves"
    assert len(spec.layers) == 2  # micro + macro
    micro = [ly for ly in spec.layers if ly.name == "micro"][0]
    macro = [ly for ly in spec.layers if ly.name == "macro"][0]
    assert micro.index == 0
    assert macro.index == 2
    assert set(micro.oscillator_ids) == {"svc-a", "svc-b"}
    assert "throughput" in macro.oscillator_ids


def test_config_compiler_objectives(minimal_config: QueueWavesConfig) -> None:
    spec = ConfigCompiler().compile(minimal_config)
    assert 0 in spec.objectives.bad_layers  # micro = bad
    assert 2 in spec.objectives.good_layers  # macro = good


def test_config_compiler_boundaries(minimal_config: QueueWavesConfig) -> None:
    spec = ConfigCompiler().compile(minimal_config)
    assert len(spec.boundaries) == 2
    names = {b.name for b in spec.boundaries}
    assert "r_bad_warn" in names
    assert "r_bad_critical" in names


def test_config_compiler_oscillator_families(minimal_config: QueueWavesConfig) -> None:
    spec = ConfigCompiler().compile(minimal_config)
    assert "svc-a" in spec.oscillator_families
    assert spec.oscillator_families["svc-a"].channel == "P"
    assert spec.oscillator_families["svc-a"].extractor_type == "hilbert"


def test_config_compiler_accepts_standard_and_named_channels(tmp_path: Path) -> None:
    yaml_text = textwrap.dedent("""\
        prometheus_url: "http://prom:9090"
        services:
          - name: latency
            promql: histogram_quantile(0.99, rate(http_duration_bucket[5m]))
            layer: micro
            channel: P
          - name: release-state
            promql: deployment_state
            layer: meso
            channel: S
          - name: retry-budget
            promql: retry_budget_remaining
            layer: macro
            channel: RetryBudget
            extractor_type: event
    """)
    path = tmp_path / "qw-nchannel.yaml"
    path.write_text(yaml_text, encoding="utf-8")

    spec = ConfigCompiler().compile(load_config(path))

    assert spec.oscillator_families["latency"].channel == "P"
    assert spec.oscillator_families["latency"].extractor_type == "hilbert"
    assert spec.oscillator_families["release-state"].channel == "S"
    assert spec.oscillator_families["release-state"].extractor_type == "ring"
    assert spec.oscillator_families["retry-budget"].channel == "RetryBudget"
    assert spec.oscillator_families["retry-budget"].extractor_type == "event"


def test_load_config_defaults(tmp_path: Path) -> None:
    yaml_text = textwrap.dedent("""\
        prometheus_url: "http://prom:9090"
        services:
          - name: s1
            promql: 'up'
    """)
    f = tmp_path / "qw.yaml"
    f.write_text(yaml_text, encoding="utf-8")
    cfg = load_config(f)
    assert cfg.scrape_interval_s == 15.0
    assert cfg.buffer_length == 64
    assert cfg.thresholds.r_bad_warn == 0.50
    assert cfg.security.mode == "development"
    assert cfg.security.rate_limit_per_minute == 120


@pytest.mark.parametrize(
    "path",
    [
        "domainpacks/queuewaves/queuewaves.production.yaml",
        "examples/queuewaves.yaml",
    ],
)
def test_templates_watch_the_failed_share_of_enough_services(path: str) -> None:
    cfg = load_config(Path(path))
    watched = [svc.promql for svc in cfg.services if svc.layer == "micro"]
    assert len(watched) >= 3
    assert all("5.." in q and "or vector(0)" in q and "clamp_min" in q for q in watched)
    assert cfg.thresholds == ThresholdConfig()


def test_production_template_requires_auth_and_rate_limit() -> None:
    template = Path("domainpacks/queuewaves/queuewaves.production.yaml")

    cfg = load_config(template)

    assert cfg.security.mode == "production"
    assert cfg.security.api_key_env == "QUEUEWAVES_API_KEY"
    assert cfg.security.rate_limit_per_minute > 0
    assert cfg.server.host == "0.0.0.0"
    assert cfg.services
    assert cfg.alert_sinks


def test_load_config_normalises_numeric_scalars(tmp_path: Path) -> None:
    yaml_text = textwrap.dedent("""\
        prometheus_url: "http://prom:9090"
        scrape_interval_s: "2.5"
        buffer_length: "32"
        services:
          - name: s1
            promql: up
        thresholds:
          r_bad_warn: "0.1"
          r_bad_critical: "0.2"
          chance_sigma: "3"
        server:
          port: "9091"
        security:
          rate_limit_per_minute: "30"
    """)
    f = tmp_path / "qw.yaml"
    f.write_text(yaml_text, encoding="utf-8")

    cfg = load_config(f)

    assert cfg.scrape_interval_s == 2.5
    assert cfg.buffer_length == 32
    assert cfg.thresholds.r_bad_warn == 0.1
    assert cfg.thresholds.r_bad_critical == 0.2
    assert cfg.thresholds.chance_sigma == 3.0
    assert cfg.server.port == 9091
    assert cfg.security.rate_limit_per_minute == 30
    assert isinstance(cfg.scrape_interval_s, float)
    assert isinstance(cfg.buffer_length, int)
    assert isinstance(cfg.server.port, int)
    assert isinstance(cfg.security.rate_limit_per_minute, int)


def test_a_buffer_too_short_for_an_analysis_is_refused() -> None:
    services = [ServiceDef(name="s", promql="up", layer="micro")]
    with pytest.raises(ValueError, match="buffer_length must be >= 16"):
        QueueWavesConfig("http://prom:9090", services, buffer_length=15)


@pytest.mark.parametrize("sigma", [-0.1, float("nan"), "many"])
def test_chance_sigma_must_be_finite_and_non_negative(sigma: Any) -> None:
    with pytest.raises(ValueError, match="thresholds.chance_sigma must be finite"):
        ThresholdConfig(chance_sigma=sigma)


@pytest.mark.parametrize(
    "url",
    [
        "http://hooks.example/a\nb",
        "http://hooks.example/a\tb",
        "http://hooks.example/a b",
        " http://hooks.example",
        "http://hooks.example/\x7f",
    ],
)
def test_an_address_that_the_client_would_refuse_is_refused_at_once(url: str) -> None:
    with pytest.raises(ValueError, match="must be an http"):
        AlertSink(url=url)


def test_load_config_rejects_non_list_services(tmp_path: Path) -> None:
    cfg_text = textwrap.dedent("""\
        prometheus_url: "http://prom:9090"
        services: "not-a-list"
    """)
    path = tmp_path / "qw.yaml"
    path.write_text(cfg_text, encoding="utf-8")

    with pytest.raises(TypeError):
        load_config(path)


def test_load_config_rejects_service_entries_missing_required_fields(
    tmp_path: Path,
) -> None:
    cfg_text = textwrap.dedent("""\
        prometheus_url: "http://prom:9090"
        services:
          - promql: up
    """)
    path = tmp_path / "qw.yaml"
    path.write_text(cfg_text, encoding="utf-8")

    with pytest.raises(KeyError, match="'name'"):
        load_config(path)


def test_load_config_rejects_malformed_yaml_without_leaking_secret_path(
    tmp_path: Path,
) -> None:
    secret_path = tmp_path / "vault" / "secret" / "queuewaves.yaml"
    secret_path.parent.mkdir(parents=True)
    secret_path.write_text("- prometheus_url: http://prom:9090\n", encoding="utf-8")

    with pytest.raises(ValueError) as exc_info:
        load_config(secret_path)

    message = str(exc_info.value)
    assert message == "QueueWaves config must be a YAML mapping, got list"
    assert str(secret_path) not in message
    assert "vault" not in message
    assert "secret" not in message


def test_load_config_requires_prometheus_url_without_leaking_secret_path(
    tmp_path: Path,
) -> None:
    secret_path = tmp_path / "secrets" / "queuewaves.yaml"
    secret_path.parent.mkdir()
    secret_path.write_text(
        textwrap.dedent("""\
            services:
              - name: s1
                promql: up
        """),
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as exc_info:
        load_config(secret_path)

    message = str(exc_info.value)
    assert message == "QueueWaves config missing required key 'prometheus_url'"
    assert str(secret_path) not in message
    assert "secrets" not in message


# Untyped aliases: the factories below pass values outside the typed contract.
_threshold_config_unchecked: Callable[..., ThresholdConfig] = ThresholdConfig
_coupling_config_unchecked: Callable[..., CouplingConfig] = CouplingConfig
_queuewaves_config_unchecked: Callable[..., QueueWavesConfig] = QueueWavesConfig
_server_config_unchecked: Callable[..., ServerConfig] = ServerConfig
_security_config_unchecked: Callable[..., SecurityConfig] = SecurityConfig


@pytest.mark.parametrize(
    "factory",
    [
        lambda: _threshold_config_unchecked(r_bad_warn=object()),
        lambda: _coupling_config_unchecked(decay="not-a-number"),
        lambda: _queuewaves_config_unchecked(
            prometheus_url="http://prom:9090",
            services=[ServiceDef(name="s1", promql="up", layer="micro")],
            scrape_interval_s=None,
        ),
    ],
)
def test_numeric_config_fields_reject_non_floatable_values(
    factory: Callable[[], object],
) -> None:
    with pytest.raises(ValueError, match="must be finite and non-negative"):
        factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ServerConfig(port=True),
        lambda: SecurityConfig(rate_limit_per_minute=False),
    ],
)
def test_integer_config_fields_reject_boolean_values(
    factory: Callable[[], object],
) -> None:
    with pytest.raises(ValueError, match="must be an integer"):
        factory()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: _server_config_unchecked(port="not-a-port"),
        lambda: _security_config_unchecked(rate_limit_per_minute="bursty"),
        lambda: _queuewaves_config_unchecked(
            prometheus_url="http://prom:9090",
            services=[ServiceDef(name="s1", promql="up", layer="micro")],
            buffer_length="many",
        ),
    ],
)
def test_integer_config_fields_reject_non_integral_values(
    factory: Callable[[], object],
) -> None:
    with pytest.raises(ValueError, match="must be an integer"):
        factory()


def test_config_compiler_fails_closed_for_unresolved_service_extractor() -> None:
    service = ServiceDef(name="s1", promql="up", layer="micro")
    object.__setattr__(service, "extractor_type", None)
    cfg = QueueWavesConfig(
        prometheus_url="http://prom:9090",
        services=[service],
    )

    with pytest.raises(ValueError, match="service.extractor_type was not resolved"):
        ConfigCompiler().compile(cfg)


def test_compiled_binding_serialisation_is_deterministic() -> None:
    cfg = QueueWavesConfig(
        prometheus_url="http://prom:9090",
        services=[
            ServiceDef(name="macro-tput", promql="rate(done[5m])", layer="macro"),
            ServiceDef(name="micro-latency", promql="rate(latency[1m])", layer="micro"),
            ServiceDef(name="meso-errors", promql="rate(errors[5m])", layer="meso"),
        ],
        scrape_interval_s=5.0,
        coupling=CouplingConfig(strength=0.4, decay=0.2),
    )

    spec = ConfigCompiler().compile(cfg)
    serialised_once = json.dumps(asdict(spec), sort_keys=True)
    serialised_twice = json.dumps(asdict(ConfigCompiler().compile(cfg)), sort_keys=True)

    assert [layer.name for layer in spec.layers] == ["micro", "meso", "macro"]
    assert serialised_once == serialised_twice
    assert '"sample_period_s": 5.0' in serialised_once
    assert '"base_strength": 0.4' in serialised_once


@pytest.mark.parametrize(
    ("yaml_text", "pattern"),
    [
        (
            """\
            prometheus_url: "file:///tmp/prom"
            services:
              - name: s1
                promql: up
            """,
            "prometheus_url",
        ),
        (
            """\
            prometheus_url: "http://prom:9090"
            services: []
            """,
            "services",
        ),
        (
            """\
            prometheus_url: "http://prom:9090"
            services:
              - name: ""
                promql: up
            """,
            "service.name",
        ),
        (
            """\
            prometheus_url: "http://prom:9090"
            services:
              - name: s1
                promql: up
                layer: unknown
            """,
            "service.layer",
        ),
        (
            """\
            prometheus_url: "http://prom:9090"
            services:
              - name: s1
                promql: up
                channel: 1bad
            """,
            "service.channel",
        ),
        (
            """\
            prometheus_url: "http://prom:9090"
            services:
              - name: s1
                promql: up
                channel: ExtraChannel
            """,
            "service.extractor_type",
        ),
        (
            """\
            prometheus_url: "http://prom:9090"
            services:
              - name: s1
                promql: up
            scrape_interval_s: 0
            """,
            "scrape_interval_s",
        ),
        (
            """\
            prometheus_url: "http://prom:9090"
            services:
              - name: s1
                promql: up
            buffer_length: 3
            """,
            "buffer_length",
        ),
        (
            """\
            prometheus_url: "http://prom:9090"
            services:
              - name: s1
                promql: up
            security:
              mode: exposed
            """,
            "security.mode",
        ),
    ],
)
def test_load_config_rejects_invalid_values(
    tmp_path: Path, yaml_text: str, pattern: str
) -> None:
    path = tmp_path / "qw.yaml"
    path.write_text(textwrap.dedent(yaml_text), encoding="utf-8")

    with pytest.raises(ValueError, match=pattern):
        load_config(path)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ServiceDef(name="svc", promql="up", layer="micro", channel="1bad"),
        lambda: ServiceDef(name="svc", promql="up", layer="micro", channel="Extra"),
        lambda: ServiceDef(
            name="svc",
            promql="up",
            layer="micro",
            channel="Extra",
            extractor_type="unknown",
        ),
        lambda: ThresholdConfig(r_bad_warn=2.0, r_bad_critical=1.0),
        lambda: CouplingConfig(strength=-0.1),
        lambda: AlertSink(url="ftp://example.com/hook"),
        lambda: AlertSink(url="https://example.com/hook", format="pager"),
        lambda: ServerConfig(host="", port=8080),
        lambda: ServerConfig(host="127.0.0.1", port=70000),
        lambda: SecurityConfig(mode="production", rate_limit_per_minute=0),
    ],
)
def test_direct_config_constructors_validate(factory: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "address",
    [
        "http://127.0.0.1:90x90",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:0",
        "http://:9090",
        "http://user:secret@:9090",
        "http://[::1",
    ],
)
def test_an_address_nothing_can_reach_is_refused_when_the_file_is_read(
    tmp_path: Path, address: str
) -> None:
    """The scrape loop would meet it only after the service has started."""
    path = tmp_path / "queuewaves.yaml"
    path.write_text(
        f'prometheus_url: "{address}"\nservices:\n  - name: s1\n    promql: up\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="^prometheus_url must be") as refusal:
        load_config(path)
    assert address not in str(refusal.value)

    with pytest.raises(ValueError, match=r"^alert_sinks\[\]\.url must be"):
        AlertSink(url=address)


@pytest.mark.parametrize(
    "address",
    ["http://prom", "https://prom:443/base", "http://[::1]:9090", "http://prom:"],
)
def test_an_address_with_a_host_is_kept_as_written(address: str) -> None:
    assert AlertSink(url=address).url == address


# Salvaged module-specific behavioural contracts from deleted broad tests.
class TestQueueWavesConfigFormat:
    """Verify alert sink configuration parsing."""

    def test_slack_format_parsed(self, tmp_path: Path) -> None:
        import yaml

        from scpn_phase_orchestrator.apps.queuewaves.config import load_config

        cfg = {
            "prometheus_url": "http://localhost:9090",
            "services": [{"name": "svc", "promql": "up", "layer": "micro"}],
            "alert_sinks": [
                {"url": "https://hooks.slack.com/test", "format": "slack"},
            ],
        }
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        result = load_config(p)
        assert len(result.alert_sinks) == 1
        assert result.alert_sinks[0].format == "slack"

    def test_generic_format_default(self, tmp_path: Path) -> None:
        import yaml

        from scpn_phase_orchestrator.apps.queuewaves.config import load_config

        cfg = {
            "prometheus_url": "http://localhost:9090",
            "services": [{"name": "svc", "promql": "up", "layer": "micro"}],
            "alert_sinks": [
                {"url": "https://example.com/webhook"},
            ],
        }
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        result = load_config(p)
        assert result.alert_sinks[0].format == "generic"
