# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Policy dry-run diagnostics tests

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import CliRunner

import scpn_phase_orchestrator.supervisor.policy_diagnostics as diagnostics_module
from scpn_phase_orchestrator.runtime.cli import main
from scpn_phase_orchestrator.supervisor.policy_diagnostics import (
    dry_run_policy_rules,
)
from scpn_phase_orchestrator.supervisor.policy_rules import load_policy_rules


def _entries() -> list[dict[str, Any]]:
    return [
        {
            "step": 0,
            "regime": "DEGRADED",
            "stability": 0.4,
            "layers": [{"R": 0.8, "psi": 0.0}, {"R": 0.2, "psi": 0.0}],
        },
        {
            "step": 1,
            "regime": "CRITICAL",
            "stability": 0.2,
            "layers": [{"R": 0.7, "psi": 0.0}, {"R": 0.1, "psi": 0.0}],
        },
    ]


def _policy_data() -> dict[str, Any]:
    return {
        "rules": [
            {
                "name": "boost_degraded",
                "regime": ["DEGRADED"],
                "condition": {
                    "metric": "stability_proxy",
                    "op": "<",
                    "threshold": 0.5,
                },
                "action": {
                    "knob": "K",
                    "scope": "global",
                    "value": 0.1,
                    "ttl_s": 5.0,
                },
            },
            {
                "name": "suppress_bad",
                "regime": ["CRITICAL"],
                "condition": {
                    "metric": "R_bad",
                    "layer": 0,
                    "op": "<",
                    "threshold": 0.2,
                },
                "action": {
                    "knob": "K",
                    "scope": "layer_1",
                    "value": -0.1,
                    "ttl_s": 5.0,
                },
            },
            {
                "name": "never_fires",
                "regime": ["NOMINAL"],
                "condition": {
                    "metric": "R",
                    "layer": 0,
                    "op": ">",
                    "threshold": 0.9,
                },
                "action": {
                    "knob": "zeta",
                    "scope": "global",
                    "value": 0.1,
                    "ttl_s": 5.0,
                },
            },
        ]
    }


def _binding_data() -> dict[str, Any]:
    return {
        "name": "policy-dry-run-test",
        "version": "1.0.0",
        "safety_tier": "research",
        "sample_period_s": 0.01,
        "control_period_s": 0.01,
        "layers": [
            {"name": "good", "index": 0, "oscillator_ids": ["g0"]},
            {"name": "bad", "index": 1, "oscillator_ids": ["b0"]},
        ],
        "oscillator_families": {
            "p": {"channel": "P", "extractor_type": "hilbert"},
        },
        "coupling": {"base_strength": 0.45, "decay_alpha": 0.3},
        "drivers": {"physical": {}, "informational": {}, "symbolic": {}},
        "objectives": {"good_layers": [0], "bad_layers": [1]},
        "boundaries": [],
        "actuators": [],
    }


def test_policy_dry_run_reports_unreachable_rules(tmp_path: Path) -> None:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(_policy_data()), encoding="utf-8")
    rules = load_policy_rules(policy_path)

    report = dry_run_policy_rules(
        rules,
        _entries(),
        good_layers=[0],
        bad_layers=[1],
    )

    assert report.steps == 2
    assert report.fire_counts["boost_degraded"] == 1
    assert report.fire_counts["suppress_bad"] == 1
    assert report.unreachable_rules == ("never_fires",)
    assert report.step_reports[0].fired_rules == ("boost_degraded",)


def test_policy_dry_run_reports_overlaps_collisions_and_unknown_regime(
    tmp_path: Path,
) -> None:
    policy_data = {
        "rules": [
            {
                "name": "default_nominal",
                "regime": ["NOMINAL"],
                "condition": {
                    "metric": "stability_proxy",
                    "op": "==",
                    "threshold": 0.0,
                },
                "action": {
                    "knob": "zeta",
                    "scope": "global",
                    "value": 0.1,
                    "ttl_s": 5.0,
                },
            },
            {
                "name": "boost_low_stability",
                "regime": ["DEGRADED"],
                "condition": {
                    "metric": "stability_proxy",
                    "op": "<",
                    "threshold": 0.5,
                },
                "action": {
                    "knob": "K",
                    "scope": "global",
                    "value": 0.1,
                    "ttl_s": 5.0,
                },
            },
            {
                "name": "second_global_boost",
                "regime": ["DEGRADED"],
                "condition": {
                    "metric": "R",
                    "layer": 0,
                    "op": ">",
                    "threshold": 0.1,
                },
                "action": {
                    "knob": "K",
                    "scope": "global",
                    "value": 0.2,
                    "ttl_s": 5.0,
                },
            },
        ]
    }
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(policy_data), encoding="utf-8")
    entries = [
        {
            "step": 7,
            "regime": "unknown-regime",
            "layers": [{"R": 0.0}],
        },
        {
            "step": 8,
            "regime": "DEGRADED",
            "stability": 0.3,
            "layers": [{"R": 0.7}],
        },
    ]

    report = dry_run_policy_rules(
        load_policy_rules(policy_path),
        entries,
        good_layers=[0],
        bad_layers=[],
    )

    assert report.step_reports[0].regime == "nominal"
    assert report.step_reports[0].fired_rules == ("default_nominal",)
    assert report.overlapping_steps == (8,)
    assert report.action_collision_steps == (8,)
    assert report.action_counts["K:global"] == 2


def test_unknown_policy_justification_is_preserved_for_diagnostics() -> None:
    assert diagnostics_module._rule_name_from_justification("") == "<unknown>"
    assert diagnostics_module._rule_name_from_justification("manual override") == (
        "manual override"
    )


def test_policy_dry_run_skips_non_step_entries_and_defaults_missing_layer_fields(
    tmp_path: Path,
) -> None:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        yaml.safe_dump(
            {
                "rules": [
                    {
                        "name": "low_stability_boost",
                        "regime": ["DEGRADED"],
                        "condition": {
                            "metric": "R",
                            "layer": 0,
                            "op": ">",
                            "threshold": 0.1,
                        },
                        "action": {
                            "knob": "K",
                            "scope": "global",
                            "value": 0.1,
                            "ttl_s": 5.0,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    report = dry_run_policy_rules(
        load_policy_rules(policy_path),
        [
            {"header": True},
            {
                "step": 0,
                "regime": "DEGRADED",
                "stability": 0.2,
                "layers": [{}],
            },
            {
                "step": 2,
                "regime": "DEGRADED",
                "stability": 0.2,
                "layers": [{"R": 0.2, "psi": 0.0}],
            },
            {"regime": "DEGRADED", "stability": 0.2, "layers": [{"R": 0.9}]},
        ],
        good_layers=[],
        bad_layers=[],
    )

    assert report.steps == 2
    assert report.step_reports[0].step == 0
    assert report.step_reports[0].fired_rules == ()
    assert report.step_reports[1].step == 2
    assert report.step_reports[1].fired_rules == ("low_stability_boost",)
    assert report.fire_counts["low_stability_boost"] == 1


def test_policy_dry_run_applies_cooldown_and_max_fires_boundaries(
    tmp_path: Path,
) -> None:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        yaml.safe_dump(
            {
                "rules": [
                    {
                        "name": "single_fire_after_stability_check",
                        "regime": ["DEGRADED"],
                        "condition": {
                            "metric": "R",
                            "layer": 0,
                            "op": ">",
                            "threshold": 0.4,
                        },
                        "action": {
                            "knob": "K",
                            "scope": "global",
                            "value": 0.1,
                            "ttl_s": 1.0,
                        },
                        "cooldown_s": 1.5,
                        "max_fires": 1,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    report = dry_run_policy_rules(
        load_policy_rules(policy_path),
        [
            {"step": 0, "regime": "DEGRADED", "layers": [{"R": 0.5}]},
            {"step": 1, "regime": "DEGRADED", "layers": [{"R": 0.6}]},
            {"step": 2, "regime": "DEGRADED", "layers": [{"R": 0.7}]},
        ],
        good_layers=[],
        bad_layers=[],
    )

    assert report.steps == 3
    assert report.fire_counts["single_fire_after_stability_check"] == 1
    assert report.action_collision_steps == ()
    assert report.overlapping_steps == ()


def test_policy_dry_run_detects_action_collisions(tmp_path: Path) -> None:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        yaml.safe_dump(
            {
                "rules": [
                    {
                        "name": "duplicate_actions",
                        "regime": ["DEGRADED"],
                        "condition": {
                            "metric": "stability_proxy",
                            "op": "<",
                            "threshold": 0.5,
                        },
                        "actions": [
                            {
                                "knob": "K",
                                "scope": "global",
                                "value": 0.1,
                                "ttl_s": 5.0,
                            },
                            {
                                "knob": "K",
                                "scope": "global",
                                "value": 0.2,
                                "ttl_s": 5.0,
                            },
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    report = dry_run_policy_rules(
        load_policy_rules(policy_path),
        [
            {
                "step": 0,
                "regime": "DEGRADED",
                "stability": 0.2,
                "layers": [{"R": 0.8}],
            }
        ],
        good_layers=[],
        bad_layers=[],
    )

    assert report.steps == 1
    assert report.action_collision_steps == (0,)
    assert report.action_counts["K:global"] == 2
    assert report.step_reports[0].actions == ("K:global", "K:global")


def test_policy_dry_run_rejects_non_int_step_values(tmp_path: Path) -> None:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        yaml.safe_dump(
            {
                "rules": [
                    {
                        "name": "single_fire_after_stability_check",
                        "regime": ["DEGRADED"],
                        "condition": {
                            "metric": "R",
                            "layer": 0,
                            "op": ">",
                            "threshold": 0.4,
                        },
                        "action": {
                            "knob": "K",
                            "scope": "global",
                            "value": 0.1,
                            "ttl_s": 5.0,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid literal"):
        dry_run_policy_rules(
            load_policy_rules(policy_path),
            [
                {
                    "step": "zero",
                    "regime": "DEGRADED",
                    "layers": [{"R": 1.0}],
                }
            ],
            good_layers=[],
            bad_layers=[],
        )


def test_policy_dry_run_rejects_non_numeric_layer_values(tmp_path: Path) -> None:
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        yaml.safe_dump(
            {
                "rules": [
                    {
                        "name": "low_stability_boost",
                        "regime": ["DEGRADED"],
                        "condition": {
                            "metric": "R",
                            "layer": 0,
                            "op": ">",
                            "threshold": 0.1,
                        },
                        "action": {
                            "knob": "K",
                            "scope": "global",
                            "value": 0.1,
                            "ttl_s": 5.0,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="could not convert"):
        dry_run_policy_rules(
            load_policy_rules(policy_path),
            [
                {
                    "step": 0,
                    "regime": "DEGRADED",
                    "layers": [{"R": "not-a-number"}],
                }
            ],
            good_layers=[],
            bad_layers=[],
        )


def test_policy_dry_run_cli_outputs_json(tmp_path: Path) -> None:
    binding_path = tmp_path / "binding_spec.yaml"
    policy_path = tmp_path / "policy.yaml"
    audit_path = tmp_path / "audit.jsonl"
    binding_path.write_text(yaml.safe_dump(_binding_data()), encoding="utf-8")
    policy_path.write_text(yaml.safe_dump(_policy_data()), encoding="utf-8")
    audit_path.write_text(
        "\n".join(json.dumps(entry) for entry in _entries()) + "\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(
        main,
        ["policy-dry-run", str(binding_path), str(audit_path), "--json-out"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["steps"] == 2
    assert payload["fire_counts"]["boost_degraded"] == 1
    assert payload["unreachable_rules"] == ["never_fires"]


def test_policy_dry_run_cli_rejects_missing_policy(tmp_path: Path) -> None:
    binding_path = tmp_path / "binding_spec.yaml"
    audit_path = tmp_path / "audit.jsonl"
    binding_path.write_text(yaml.safe_dump(_binding_data()), encoding="utf-8")
    audit_path.write_text(
        "\n".join(json.dumps(entry) for entry in _entries()) + "\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(
        main, ["policy-dry-run", str(binding_path), str(audit_path)]
    )

    assert result.exit_code == 1
    assert "ERROR: policy file not found:" in result.output


def _always(tmp_path: Path, metric: str = "stability_proxy", **fields: Any) -> Path:
    """Write a policy with one rule that holds in every nominal step."""
    condition = {"metric": metric, "op": ">=", "threshold": 0.0}
    if metric in {"R", "mean_amplitude_layer", "amplitude_spread"}:
        condition["layer"] = 0
    action = {"knob": "K", "scope": "global", "value": 0.1, "ttl_s": 1.0}
    rule = {
        "name": "always",
        "regime": ["NOMINAL"],
        "condition": condition,
        "action": action,
        **fields,
    }
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump({"rules": [rule]}), encoding="utf-8")
    return path


def _steps(*numbers: int, **fields: Any) -> list[dict[str, Any]]:
    """Return nominal log entries for the numbered steps."""
    layers = [{"R": 0.5, "psi": 0.0}]
    return [
        {"step": n, "regime": "nominal", "stability": 0.5, "layers": layers, **fields}
        for n in numbers
    ]


def _fired(policy: Path, entries: list[dict[str, Any]]) -> list[int]:
    """Return the steps in which the dry run lets a rule fire."""
    report = dry_run_policy_rules(
        load_policy_rules(policy), entries, good_layers=[], bad_layers=[]
    )
    return [step.step for step in report.step_reports if step.fired_rules]


def test_the_header_sets_the_seconds_of_a_step(tmp_path: Path) -> None:
    """A cooldown ends after the time that the header gives to the steps."""
    policy = _always(tmp_path, cooldown_s=0.5)
    header = {"header": True, "dt": 0.25}
    assert _fired(policy, _steps(*range(6))) == [0, 1, 2, 3, 4, 5]
    assert _fired(policy, [header, *_steps(*range(6))]) == [0, 2, 4]
    # Steps that the log leaves out count as well.
    assert _fired(policy, [header, *_steps(0, 1, 5)]) == [0, 5]


def test_only_the_steps_that_evaluate_the_policy_count(tmp_path: Path) -> None:
    """Steps between two evaluations do not use up the allowed firings."""
    policy = _always(tmp_path, max_fires=2)
    header = {"header": True, "dt": 0.25, "control_interval": 3}
    assert _fired(policy, [header, *_steps(*range(10))]) == [0, 3]


def test_each_run_in_a_log_starts_anew(tmp_path: Path) -> None:
    """A header or a step number that falls back starts another run."""
    policy = _always(tmp_path, max_fires=1)
    header = {"header": True, "dt": 0.25}
    first, second = _steps(0, 1), _steps(0, 1)
    assert _fired(policy, [header, *first, header, *second]) == [0, 0]
    assert _fired(policy, [*first, *second]) == [0, 0]
    assert _fired(policy, [header, *first, header, *_steps(7, 8)]) == [0, 7]


@pytest.mark.parametrize("key", ["dt", "control_interval"])
@pytest.mark.parametrize("value", [0, -1, True, "1", None, float("nan")])
def test_a_header_without_a_usable_step_is_refused(
    tmp_path: Path, key: str, value: object
) -> None:
    """The dry run does not guess a time step."""
    entries = [{"header": True, "dt": 0.1, key: value}, *_steps(0)]
    with pytest.raises(ValueError, match=f"{key} must be a positive number"):
        _fired(_always(tmp_path), entries)


def test_a_rule_with_two_actions_fires_once(tmp_path: Path) -> None:
    """The number of actions does not multiply the firings."""
    policy = _always(tmp_path)
    data = yaml.safe_load(policy.read_text(encoding="utf-8"))
    action = data["rules"][0].pop("action")
    data["rules"][0]["actions"] = [action, {**action, "knob": "zeta"}]
    policy.write_text(yaml.safe_dump(data), encoding="utf-8")
    report = dry_run_policy_rules(
        load_policy_rules(policy), _steps(0, 1), good_layers=[], bad_layers=[]
    )
    assert report.fire_counts == {"always": 2}
    assert report.action_counts == {"K:global": 2, "zeta:global": 2}


@pytest.mark.parametrize(
    ("metric", "recorded"),
    [
        ("mean_amplitude", {"metrics": {"mean_amplitude": 0.5}}),
        ("mean_amplitude", {"mean_amplitude": 0.5}),
        ("mean_amplitude_layer", {"metrics": {"layer_mean_amplitude": [0.5]}}),
        ("mean_amplitude_layer", {"layers": [{"R": 0.5, "mean_amplitude": 0.5}]}),
        ("amplitude_spread", {"metrics": {"layer_amplitude_spread": [0.5]}}),
        ("boundary_violation_count", {"metrics": {"boundary_violation_count": 1}}),
        ("R", {"layers": [{"R": 0.5}]}),
    ],
)
def test_metrics_missing_in_a_log_are_named(
    tmp_path: Path, metric: str, recorded: dict[str, Any]
) -> None:
    """A metric that one step lacks is named, wherever the others keep it."""
    policy = _always(tmp_path, metric)
    data = yaml.safe_load(policy.read_text(encoding="utf-8"))
    data["rules"][0]["condition"]["threshold"] = 0.5
    policy.write_text(yaml.safe_dump(data), encoding="utf-8")
    lacking = [{"step": 1, "layers": [{}], "metrics": []}]
    for entries, fired, missing in (
        (_steps(0, **recorded), [0], ()),
        ([*_steps(0, **recorded), *lacking], [0], (metric,)),
    ):
        assert _fired(policy, entries) == fired
        report = dry_run_policy_rules(
            load_policy_rules(policy), entries, good_layers=[], bad_layers=[]
        )
        assert report.unrecorded_metrics == missing


def test_a_compound_rule_names_each_metric_the_log_lacks(tmp_path: Path) -> None:
    """Both outputs of the command name the metrics read as zero."""
    policy = _always(tmp_path)
    data = yaml.safe_load(policy.read_text(encoding="utf-8"))
    condition = data["rules"][0].pop("condition")
    data["rules"][0]["conditions"] = [
        condition | {"metric": name}
        for name in ("pac_max", "stability_proxy", "imprint_mean")
    ]
    policy.write_text(yaml.safe_dump(data), encoding="utf-8")
    spec = Path(__file__).resolve().parents[1] / "domainpacks/minimal_domain"
    log = tmp_path / "audit.jsonl"
    log.write_text(json.dumps(_steps(0)[0]) + "\n", encoding="utf-8")
    command = ["policy-dry-run", str(spec / "binding_spec.yaml"), str(log)]
    command += ["--policy", str(policy)]
    text = CliRunner().invoke(main, command)
    assert text.exit_code == 0, text.output
    assert "Not in the log: imprint_mean, pac_max\n" in text.output
    assert "pac_max as unknown" in text.output
    record = CliRunner().invoke(main, [*command, "--json-out"])
    assert json.loads(record.output)["unrecorded_metrics"] == [
        "imprint_mean",
        "pac_max",
    ]


@pytest.mark.parametrize(
    "line",
    [
        b"not json",
        b"[1]",
        b"\xff\xfe",
        b'{"header": true, "dt": 0}',
        b'{"step": "zero", "layers": []}',
        b'{"step": 0, "layers": 5}',
        b'{"step": 0, "layers": [{"R": "x"}]}',
        b'{"step": 0, "layers": [], "metrics": {"boundary_violation_count": null}}',
    ],
)
def test_a_malformed_log_is_reported_without_a_traceback(
    tmp_path: Path, line: bytes
) -> None:
    """The command ends with a message of its own."""
    spec = Path(__file__).resolve().parents[1] / "domainpacks/minimal_domain"
    log = tmp_path / "audit.jsonl"
    log.write_bytes(line + b"\n")
    command = ["policy-dry-run", str(spec / "binding_spec.yaml"), str(log)]
    result = CliRunner().invoke(main, command)
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "Error: audit log cannot be replayed: " in result.output
