# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for offline policy DSL mutation search

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TypeVar

import pytest

from scpn_phase_orchestrator.supervisor.evolutionary_policy_dsl import (
    PolicyMutationCandidate,
    PolicyRule,
    parse_policy_dsl,
    run_offline_evolutionary_policy_dsl_search,
)

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


def _sample_dsl() -> str:
    return (
        "rule throttle_guard: if R < 0.95 and K > 0.10 then set K += 0.04\n"
        "rule recovery_guard: if R >= 0.20 then set K -= 0.03\n"
        "rule safety_guard: if R < 0.40 then set K = 0.12"
    )


def test_mutation_search_is_deterministic_for_same_inputs() -> None:
    first = run_offline_evolutionary_policy_dsl_search(
        _sample_dsl(),
        generation_count=2,
        population_size=4,
        mutation_step=0.02,
    )
    second = run_offline_evolutionary_policy_dsl_search(
        _sample_dsl(),
        generation_count=2,
        population_size=4,
        mutation_step=0.02,
    )

    assert first == second
    assert first.report_hash == second.report_hash
    assert first.candidate_count == 8
    assert first.accepted_count >= 1
    assert first.rejected_count >= 0


def test_parse_and_mutate_cover_rules_conditions_and_actions() -> None:
    rules = parse_policy_dsl(_sample_dsl())
    assert len(rules) == 3

    report = run_offline_evolutionary_policy_dsl_search(
        _sample_dsl(),
        generation_count=1,
        population_size=4,
        mutation_step=0.01,
    )

    assert len(report.candidates) == 4
    components = {candidate.mutation_plan.component for candidate in report.candidates}
    assert "condition" in components
    assert "action" in components
    assert all(
        isinstance(candidate, PolicyMutationCandidate)
        for candidate in report.candidates
    )


def test_to_audit_record_is_json_safe() -> None:
    report = run_offline_evolutionary_policy_dsl_search(
        _sample_dsl(),
        generation_count=1,
        population_size=2,
        mutation_step=0.01,
    )

    encoded_report = json.dumps(report.to_audit_record(), allow_nan=False)
    recovered_report = json.loads(encoded_report)
    assert isinstance(recovered_report["report_hash"], str)

    for candidate in report.candidates:
        encoded_candidate = json.dumps(candidate.to_audit_record(), allow_nan=False)
        assert isinstance(json.loads(encoded_candidate)["candidate_id"], str)


def test_invalid_inputs_fail_closed() -> None:
    with pytest.raises(ValueError, match="policy_dsl must be a non-empty string"):
        run_offline_evolutionary_policy_dsl_search(
            "",
            generation_count=1,
            population_size=1,
        )

    with pytest.raises(ValueError, match="Malformed rule line"):
        run_offline_evolutionary_policy_dsl_search(
            "bad-rule-format",
            generation_count=1,
            population_size=1,
        )

    with pytest.raises(ValueError, match="Malformed condition"):
        run_offline_evolutionary_policy_dsl_search(
            "rule test: if R <> 0.5 then set K += 0.1",
            generation_count=1,
            population_size=1,
        )

    with pytest.raises(ValueError, match="Malformed action"):
        run_offline_evolutionary_policy_dsl_search(
            "rule test: if R < 0.5 then raise K += 0.1",
            generation_count=1,
            population_size=1,
        )

    with pytest.raises(ValueError, match="generation_count must be a positive integer"):
        run_offline_evolutionary_policy_dsl_search(
            _sample_dsl(),
            generation_count=0,
            population_size=1,
        )


def test_search_results_are_review_only_and_non_actuating() -> None:
    report = run_offline_evolutionary_policy_dsl_search(
        _sample_dsl(),
        generation_count=1,
        population_size=2,
        mutation_step=0.01,
    )

    assert report.operator_review_required is True
    assert report.execution_disabled is True
    assert report.non_actuating is True
    assert report.live_merge_permitted is False
    assert report.hot_patch_permitted is False
    assert report.actuation_permitted is False

    assert all(candidate.operator_review_required for candidate in report.candidates)
    assert all(candidate.execution_disabled for candidate in report.candidates)
    assert all(not candidate.live_merge_permitted for candidate in report.candidates)
    assert all(not candidate.hot_patch_permitted for candidate in report.candidates)
    assert all(not candidate.actuation_permitted for candidate in report.candidates)


def test_parse_skips_comment_and_blank_lines() -> None:
    """Comment-only and blank lines are ignored, not parsed as rules."""
    rules = parse_policy_dsl(
        "# leading comment\n"
        "\n"
        "rule guard: if R < 0.50 then set K += 0.04  # trailing comment\n"
        "   \n"
    )

    assert len(rules) == 1
    assert rules[0].name == "guard"


def test_parse_rejects_duplicate_rule_name() -> None:
    with pytest.raises(ValueError, match="Duplicate rule name: guard"):
        parse_policy_dsl(
            "rule guard: if R < 0.50 then set K += 0.04\n"
            "rule guard: if R < 0.60 then set K -= 0.02"
        )


def test_parse_rejects_dsl_without_any_rule() -> None:
    with pytest.raises(ValueError, match="must contain at least one rule"):
        parse_policy_dsl("# only a comment\n   ")


def test_parse_rejects_empty_condition_fragment() -> None:
    with pytest.raises(ValueError, match="Malformed condition"):
        parse_policy_dsl("rule guard: if R > 0.10 and then set K += 0.04")


def test_parse_rejects_non_finite_action_value() -> None:
    with pytest.raises(ValueError, match="action value must be a finite real number"):
        parse_policy_dsl("rule guard: if R < 0.50 then set K = 1e400")


def test_parse_rejects_non_finite_condition_threshold() -> None:
    with pytest.raises(
        ValueError, match="condition threshold must be a finite real number"
    ):
        parse_policy_dsl("rule guard: if R < 1e400 then set K += 0.04")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"generation_count": 2.5}, "generation_count must be a positive integer"),
        ({"population_size": True}, "population_size must be a positive integer"),
        ({"mutation_step": 0.0}, "mutation_step must be a finite positive number"),
        (
            {"mutation_step": float("inf")},
            "mutation_step must be a finite positive number",
        ),
    ],
)
def test_search_rejects_invalid_search_parameters(
    kwargs: dict[str, object], match: str
) -> None:
    base: dict[str, object] = {"generation_count": 1, "population_size": 2}
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        _call(
            run_offline_evolutionary_policy_dsl_search, _sample_dsl(), **base
        )  # deliberately invalid kwargs


def test_a_candidate_changes_only_the_value_its_plan_names() -> None:
    source = (
        "rule keep: if R > 0.9999999999999 then set K = 1e-05\n"
        "rule tune: if R < 0.4 then set zeta = 0.2"
    )
    rules = {rule.name: rule for rule in parse_policy_dsl(source)}
    report = run_offline_evolutionary_policy_dsl_search(
        source, generation_count=3, population_size=8, mutation_step=0.1 / 3.0
    )

    assert parse_policy_dsl(report.source_policy_dsl) == tuple(rules.values())
    for candidate in report.candidates:
        plan = candidate.mutation_plan
        for rule in parse_policy_dsl(candidate.candidate_policy_dsl):
            before, after = _values(rules[rule.name]), _values(rule)
            changed = {key for key in before if before[key] != after[key]}
            if rule.name != plan.rule_name:
                assert changed == set()
                continue
            key = (plan.component, plan.component_index)
            assert changed == {key}
            assert after[key] == plan.mutated_value


def _values(rule: PolicyRule) -> dict[tuple[str, int], float]:
    values = {("condition", i): c.threshold for i, c in enumerate(rule.conditions)}
    return {**values, ("action", 0): rule.action.value}


def test_search_blocks_candidate_pushing_threshold_outside_unit_interval() -> None:
    """A mutation driving a condition threshold past 1.0 is blocked, not actuated."""
    report = run_offline_evolutionary_policy_dsl_search(
        "rule guard: if R >= 0.90 then set K = 0.50",
        generation_count=2,
        population_size=4,
        mutation_step=0.50,
    )

    assert report.rejected_count >= 1
    blocked = {
        reason
        for candidate in report.candidates
        for reason in candidate.blocked_reasons
    }
    assert "condition_threshold_outside_0_to_1" in blocked
