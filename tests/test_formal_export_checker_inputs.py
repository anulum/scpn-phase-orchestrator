# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — What PRISM, TLC and Z3 need from an export

"""The rules of the model checkers that an exported model has to keep.

``tools/formal_export_checker_ci.py`` gives the same exports to the real
checkers and compares the states they find with the runtime.
"""

from __future__ import annotations

import hashlib
import math
import operator
import re
from collections.abc import Callable
from pathlib import Path

import pytest
from click.testing import CliRunner

from scpn_phase_orchestrator.exceptions import PolicyError
from scpn_phase_orchestrator.runtime.cli import main
from scpn_phase_orchestrator.supervisor.formal import export_petri_net_to_prism
from scpn_phase_orchestrator.supervisor.formal_export import (
    FormalSafetyProperty,
    FormalTextArtifact,
    PrismExport,
    TLAExport,
    build_formal_verification_package,
    export_petri_net_prism,
    export_petri_net_tla,
    export_policy_rules_prism,
    export_policy_rules_smt,
    export_policy_rules_tla,
    export_stl_specs_prism,
    formal_package_files,
)
from scpn_phase_orchestrator.supervisor.petri_net import (
    Arc,
    Guard,
    Marking,
    PetriNet,
    Place,
    Transition,
)
from scpn_phase_orchestrator.supervisor.policy_rules import (
    PolicyAction,
    PolicyCondition,
    PolicyRule,
    PolicySTLSpec,
)

COMPARE: dict[str, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
}


def _step(
    name: str, source: str, target: str, guard: Guard | None = None
) -> Transition:
    return Transition(name, [Arc(source)], [Arc(target)], guard)


def _net(*transitions: Transition) -> PetriNet:
    names = dict.fromkeys(
        arc.place for item in transitions for arc in (*item.inputs, *item.outputs)
    )
    return PetriNet([Place(name) for name in names], list(transitions))


def _rule(name: str, metric: str = "R", scope: str = "global") -> PolicyRule:
    return PolicyRule(
        name=name,
        regimes=["NOMINAL", "DEGRADED"],
        condition=PolicyCondition(metric, None, "<", 0.5),
        actions=[PolicyAction("K", scope, 0.1, 5.0)],
    )


def test_prism_names_are_no_reserved_words() -> None:
    """``R`` is the usual metric of a guard and an operator of PRISM."""
    net = _net(
        _step("label", "init", "module", Guard("R", ">", 0.5)),
        _step("E", "module", "x"),
    )
    export = export_petri_net_prism(net, Marking({"init": 1}), module_name="system")

    assert export.metric_names == {"R": "m_R"}
    assert export.place_names == {"init": "p_init", "module": "p_module", "x": "x"}
    assert export.transition_names == {"label": "t_label", "E": "t_E"}
    assert "module module_system\n" in export.model
    assert "[t_label] m_R > 0.5 & p_init >= 1 & p_module <= 0 ->" in export.model


def test_tla_names_are_no_reserved_words_and_no_generated_names() -> None:
    """A module defines Init, Next and one predicate per place itself."""
    net = _net(
        _step("Next", "a", "Active_a", Guard("WF_x", ">", 0.5)),
        _step("a", "Active_a", "IF"),
    )
    export = export_petri_net_tla(net, Marking({"a": 1}), module_name="CASE")

    assert export.place_names == {"Active_a": "Active_a", "IF": "p_IF", "a": "a_2"}
    assert export.transition_names == {"Next": "t_Next", "a": "a"}
    assert export.metric_names == {"WF_x": "m_WF_x"}
    assert export.module_name == "SpoModule_CASE"
    assert export.module.startswith("---- MODULE SpoModule_CASE ----\n")


def test_a_place_and_a_metric_never_share_a_name() -> None:
    """Both are identifiers of the same PRISM model."""
    net = _net(_step("go", "sync", "done", Guard("sync", ">", 0.5)))
    marking = Marking({"sync": 1})

    assert export_petri_net_prism(net, marking).metric_names == {"sync": "sync_2"}
    assert export_petri_net_tla(net, marking).metric_names == {"sync": "sync_2"}
    model = export_petri_net_to_prism(net, marking)
    assert "const double sync_2;" in model
    assert "formula enabled_go = sync_2 > 0.5 & sync >= 1;" in model


def test_policy_names_leave_the_generated_names_free() -> None:
    """A rule brings a counter, a predicate and its actions along."""
    rules = [_rule("a"), _rule("a_fires", "regime"), _rule("Next", "a_fires")]

    prism = export_policy_rules_prism(rules)
    assert prism.rule_names == {"a": "a", "a_fires": "a_fires_2", "Next": "Next"}
    assert prism.metric_names == {
        "R": "m_R",
        "a_fires": "a_fires_3",
        "regime": "regime_2",
    }
    tla = export_policy_rules_tla(rules)
    assert tla.rule_names["Next"] == "rule_Next"
    assert "regime_2" in tla.metric_names.values()
    smt = export_policy_rules_smt([_rule("a", "and"), _rule("b", "a_fire_count")])
    assert "(declare-const m_and Real)" in smt.text
    assert "(declare-const a_fire_count_2 Real)" in smt.text


def test_stl_signals_are_no_reserved_words() -> None:
    """The model has a variable ``state``, and PRISM writes ``=`` for equality."""
    export = export_stl_specs_prism(
        [PolicySTLSpec("keep", "always (R >= 0.3 and state == 0.5)")]
    )
    assert export.metric_names == {"R": "s_R", "state": "state_2"}
    assert "s_R >= 0.29999999999999999 & state_2 = 0.5;" in export.model
    assert export.constants({"R": 0.4, "state": 0.5}) == "s_R=0.4,state_2=0.5"


@pytest.mark.parametrize("raw", ["two\nlines", "bell\x07"])
def test_a_line_break_in_a_name_stays_inside_its_comment(raw: str) -> None:
    """A comment ends with its line, and the rest would be read as a model."""
    net = _net(_step("go", raw, "done", Guard(raw + "m", ">", 0.5)))
    texts = [
        export_petri_net_prism(net, Marking({raw: 1})).model,
        export_petri_net_tla(net, Marking({raw: 1})).module,
        export_policy_rules_prism([_rule("r", raw, scope=raw)]).model,
        export_policy_rules_tla([_rule("r", raw, scope=raw)]).module,
        export_policy_rules_smt([_rule("r", raw, scope=raw)]).text,
    ]
    for text in texts:
        assert repr(raw)[1:-1] in text
        assert raw not in text


def test_repeated_names_cannot_be_exported() -> None:
    """The maps of an export would silently drop all but one of them."""
    net = _net(_step("go", "a", "b"), _step("go", "b", "a"))
    marking = Marking({"a": 1})
    for export in (export_petri_net_prism, export_petri_net_tla):
        with pytest.raises(PolicyError, match="unique transitions, 'go' is not"):
            export(net, marking)
    with pytest.raises(PolicyError, match="unique transitions, 'go' is not"):
        export_petri_net_to_prism(net, marking)
    with pytest.raises(PolicyError, match="unique rules, 'r' is not"):
        export_policy_rules_smt([_rule("r"), _rule("r", "x")])


def test_a_firing_beyond_the_token_bound_is_left_out_and_shown() -> None:
    """PRISM refuses an update that could leave the range of a variable."""
    grow = PetriNet(
        [Place("a"), Place("b")],
        [Transition("grow", [Arc("a")], [Arc("a"), Arc("b", 2)])],
    )
    model = export_petri_net_prism(grow, Marking({"a": 1}), max_tokens=5).model
    assert "[grow] a >= 1 & b <= 3 -> (a'=a) & (b'=b+2);" in model
    assert 'label "token_bound_blocks" = (a >= 1 & !(b <= 3));' in model

    fixed = export_petri_net_prism(
        PetriNet([Place("a")], [Transition("stay", [Arc("a")], [Arc("a")])]),
        Marking({"a": 1}),
    ).model
    assert "[stay] a >= 1 -> (a'=a);" in fixed
    assert 'label "token_bound_blocks" = false;' in fixed


def test_the_default_bound_holds_every_token_of_a_net_that_never_grows() -> None:
    """All tokens can meet at one place."""
    net = _net(_step("x", "a", "c"), _step("y", "b", "c"))
    export = export_petri_net_prism(net, Marking({"a": 2, "b": 3}))
    assert "c : [0..5] init 0;" in export.model


@pytest.mark.parametrize("op", sorted(COMPARE))
def test_tla_levels_decide_every_guard_like_the_runtime(op: str) -> None:
    """TLC has no real numbers, so a metric enters as its rank."""
    thresholds = [-0.5, 0.0, 0.3, 0.30000000000000004, 1e300]
    net = _net(
        *(
            _step(f"t{index}", "a", "b", Guard("R", op, threshold))
            for index, threshold in enumerate(thresholds)
        )
    )
    export = export_petri_net_tla(net, Marking({"a": 1}))
    assert export.metric_levels == {"R": tuple(thresholds)}
    assert "ASSUME R \\in 0..10" in export.module
    levels = [
        int(found)
        for found in re.findall(
            rf"/\\ R {re.escape(op[:1] if op == '==' else op)} (\d+)", export.module
        )
    ]
    assert len(levels) == len(thresholds)

    values = {
        math.nextafter(value, way) for value in thresholds for way in (-1e308, 1e308)
    }
    for value in sorted({*values, *thresholds}):
        text = export.configuration({"R": value})
        match = re.search(r"^CONSTANT R = (\d+)$", text, re.MULTILINE)
        assert match is not None
        rank = int(match.group(1))
        for threshold, level in zip(thresholds, levels, strict=True):
            assert COMPARE[op](rank, level) == COMPARE[op](value, threshold)


def test_scenario_values_use_the_names_of_the_model() -> None:
    """The caller knows the metrics by their original names."""
    rules = [_rule("boost")]
    prism, tla = export_policy_rules_prism(rules), export_policy_rules_tla(rules)
    assert prism.constants({"R": 0.4}, regime="nominal") == "regime=1,m_R=0.4"
    assert tla.configuration({"R": 0.5}, regime="DEGRADED") == (
        "SPECIFICATION Spec\nINVARIANT Safety\nCHECK_DEADLOCK FALSE\n"
        "CONSTANT regime = 0\nCONSTANT R = 1\n"
    )


@pytest.mark.parametrize(
    ("metrics", "regime", "message"),
    [
        ({}, "NOMINAL", "metric 'R' needs a finite value, got None"),
        ({"R": math.nan}, "NOMINAL", "metric 'R' needs a finite value, got nan"),
        ({"R": 0.4}, None, r"regime must be one of \['DEGRADED', 'NOMINAL'\]"),
        ({"R": 0.4}, "CRITICAL", "regime must be one of"),
    ],
)
def test_an_incomplete_scenario_is_refused(
    metrics: dict[str, float], regime: str | None, message: str
) -> None:
    """A model with an unbound constant cannot be checked."""
    rules = [_rule("boost")]
    with pytest.raises(PolicyError, match=message):
        export_policy_rules_prism(rules).constants(metrics, regime=regime)
    with pytest.raises(PolicyError, match=message):
        export_policy_rules_tla(rules).configuration(metrics, regime=regime)


@pytest.mark.parametrize("value", [2.0**53, -1e300])
def test_a_value_that_prism_would_step_from_forever_is_refused(value: float) -> None:
    """``-const x=1e300`` repeats the same check without an end."""
    export = export_policy_rules_prism([_rule("boost")])
    with pytest.raises(PolicyError, match="metric 'R' is too large for PRISM"):
        export.constants({"R": value}, regime="NOMINAL")


ARTEFACTS: dict[str, PrismExport | TLAExport | FormalTextArtifact] = {
    "net": export_petri_net_prism(
        _net(_step("go", "a", "b", Guard("R", ">", 0.5))), Marking({"a": 1})
    ),
    "net_tla": export_petri_net_tla(
        _net(_step("go", "a", "b", Guard("R", ">", 0.5))), Marking({"a": 1})
    ),
    "spin": FormalTextArtifact("promela", "init { skip }\n"),
    "plain": export_petri_net_prism(_net(_step("go", "a", "b")), Marking({"a": 1})),
}
PROPERTIES = (
    FormalSafetyProperty("bounded", "net", "prism", 'P>=1 [ G !"token_bound_blocks" ]'),
    FormalSafetyProperty("typed", "net_tla", "tlc", "TypeOK"),
    FormalSafetyProperty("spins", "spin", "spin", "true"),
    FormalSafetyProperty("free", "plain", "prism", "true"),
)


def test_package_commands_bind_the_scenario_and_name_real_files() -> None:
    """TLC reads a module only from a file of the same name."""
    package = build_formal_verification_package(
        ARTEFACTS, PROPERTIES, metrics={"R": 0.6}
    )
    commands = {item.property_name: item for item in package.checker_commands}
    assert commands["bounded"].command[-2:] == ("-const", "m_R=0.6")
    assert commands["typed"].command == ("tlc", "-config", "typed.cfg", "SpoPetri.tla")
    assert "INVARIANT TypeOK\n" in commands["typed"].configuration
    assert "CONSTANT R = 2\n" in commands["typed"].configuration
    assert commands["free"].command == ("prism", "plain.prism", "-pf", "true")
    assert not any(item.unbound_constants for item in package.checker_commands)

    files = formal_package_files(ARTEFACTS, package)
    assert sorted(files) == [
        "SpoPetri.tla",
        "net.prism",
        "plain.prism",
        "spin.pml",
        "typed.cfg",
    ]
    for item in package.checker_commands:
        named = [
            part for part in item.command if re.search(r"\.(prism|tla|cfg|pml)$", part)
        ]
        assert named
        assert set(named) <= set(files)
    digest = hashlib.sha256(files["SpoPetri.tla"].encode()).hexdigest()
    assert digest == package.artifact_hashes["net_tla"]


def test_package_without_a_scenario_lists_the_open_constants() -> None:
    """The record says why its commands cannot run yet."""
    package = build_formal_verification_package(ARTEFACTS, PROPERTIES)
    commands = {item.property_name: item for item in package.checker_commands}
    assert commands["bounded"].unbound_constants == ("m_R",)
    assert "-const" not in commands["bounded"].command
    assert commands["typed"].unbound_constants == ("R",)
    assert commands["typed"].configuration == ""
    assert commands["free"].unbound_constants == ()
    assert "typed.cfg" not in formal_package_files(ARTEFACTS, package)


def test_package_files_refuse_other_artefacts_and_shared_names() -> None:
    """A file must be the artefact whose hash the package records."""
    package = build_formal_verification_package(ARTEFACTS, PROPERTIES)
    other = {**ARTEFACTS, "spin": FormalTextArtifact("promela", "init { true }\n")}
    with pytest.raises(PolicyError, match="'spin' is not the one in the package"):
        formal_package_files(other, package)
    missing = {name: item for name, item in ARTEFACTS.items() if name != "net"}
    with pytest.raises(PolicyError, match="'net' is not the one in the package"):
        formal_package_files(missing, package)

    same_module = {
        "one": ARTEFACTS["net_tla"],
        "two": export_petri_net_tla(_net(_step("go", "a", "b")), Marking({"a": 1})),
    }
    package = build_formal_verification_package(
        same_module, (FormalSafetyProperty("typed", "one", "tlc", "Safety"),)
    )
    with pytest.raises(PolicyError, match="two different files 'SpoPetri.tla'"):
        formal_package_files(same_module, package)


SPEC = """\
name: formal-inputs
version: 1.0.0
safety_tier: research
sample_period_s: 0.01
control_period_s: 0.01
layers: [{name: L1, index: 0, oscillator_ids: [o0, o1]}]
oscillator_families: {p: {channel: P, extractor_type: hilbert}}
coupling: {base_strength: 0.45, decay_alpha: 0.3}
drivers: {physical: {}, informational: {}, symbolic: {}}
objectives: {good_layers: [0], bad_layers: []}
boundaries: []
actuators: []
protocol_net:
  places: [idle, busy]
  initial: {idle: 1, busy: 0}
  place_regime: {idle: NOMINAL, busy: DEGRADED}
  transitions:
    - {name: start, inputs: [{place: idle}], outputs: [{place: busy}], guard: R > 0.5}
    - {name: stop, inputs: [{place: busy}], outputs: [{place: idle}]}
"""
POLICY = """\
rules:
  - name: boost
    regime: [DEGRADED]
    condition: {metric: R, op: "<", threshold: 0.7}
    action: {knob: K, scope: global, value: 0.1, ttl_s: 5.0}
"""


def _export(folder: Path, *options: str) -> tuple[int, str]:
    (folder / "binding_spec.yaml").write_text(SPEC, encoding="utf-8")
    (folder / "policy.yaml").write_text(POLICY, encoding="utf-8")
    result = CliRunner().invoke(
        main, ["formal-export", str(folder / "binding_spec.yaml"), *options]
    )
    return result.exit_code, result.output


def test_command_writes_the_files_of_a_scenario(tmp_path: Path) -> None:
    """The recorded commands can be started in that directory."""
    target = tmp_path / "new" / "folder"
    code, output = _export(
        tmp_path,
        "--export", "package", "--metric", "R=0.6", "--regime", "degraded",
        "--artefact-dir", str(target),
    )  # fmt: skip
    assert code == 0, output
    assert sorted(item.name for item in target.iterdir()) == [
        "policy_prism.prism",
        "policy_smt.smt2",
        "protocol_prism.prism",
        "protocol_type_ok.cfg",
        "spo_petri_protocol_tla.tla",
    ]
    assert "regime=0,m_R=0.6" in output
    assert '"unbound_constants": []' in output
    assert "protocol_reachable_terminal" not in output, "this net has no end"


@pytest.mark.parametrize("entry", ["R", "R=", "R=high", "=0.5"])
def test_command_refuses_a_malformed_metric(tmp_path: Path, entry: str) -> None:
    """The value of a metric is a number behind its name."""
    code, output = _export(tmp_path, "--export", "package", "--metric", entry)
    assert code == 1
    assert "--metric entries must use name=number syntax" in output


@pytest.mark.parametrize(
    "options", [("--metric", "R=0.5"), ("--regime", "NOMINAL"), ("--artefact-dir", "x")]
)
def test_command_binds_a_scenario_only_in_a_package(
    tmp_path: Path, options: tuple[str, str]
) -> None:
    """The other exports have no commands."""
    code, output = _export(tmp_path, "--export", "policy", *options)
    assert code == 1
    assert "--metric, --regime and --artefact-dir need --export package" in output
