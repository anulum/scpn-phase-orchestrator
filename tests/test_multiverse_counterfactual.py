# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Tests for multiverse counterfactual rollouts

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import pytest

from scpn_phase_orchestrator.actuation.mapper import ControlAction
from scpn_phase_orchestrator.supervisor.multiverse import (
    MultiverseBranchSpec,
    MultiverseCounterfactualManifest,
    simulate_multiverse_counterfactual_branches,
)

# Calls whose options deliberately hold values outside the declared types.
_simulate_any: Callable[..., MultiverseCounterfactualManifest] = (
    simulate_multiverse_counterfactual_branches
)


def _base_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    phases = np.array([0.10, 1.20, 2.40], dtype=np.float64)
    omegas = np.array([0.05, -0.02, 0.01], dtype=np.float64)
    baseline_k = np.array(
        [[0.0, 0.15, 0.15], [0.15, 0.0, 0.15], [0.15, 0.15, 0.0]],
        dtype=np.float64,
    )
    baseline_alpha = np.zeros((3, 3), dtype=np.float64)
    return phases, omegas, baseline_k, baseline_alpha


class TestMultiverseCounterfactualRollouts:
    def test_simulate_multiverse_counterfactual_branches_is_deterministic(self) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        branches = (
            (),
            (ControlAction("K", "global", 0.25, 1.0, "baseline uplift"),),
        )

        first = simulate_multiverse_counterfactual_branches(
            phases=phases,
            omegas=omegas,
            baseline_k=baseline_k,
            baseline_alpha=baseline_alpha,
            branch_action_sets=branches,
            horizon=8,
            dt=0.02,
        )
        second = simulate_multiverse_counterfactual_branches(
            phases=phases,
            omegas=omegas,
            baseline_k=baseline_k,
            baseline_alpha=baseline_alpha,
            branch_action_sets=branches,
            horizon=8,
            dt=0.02,
        )

        assert first.manifest_hash == second.manifest_hash
        assert first.branch_count == 2
        assert second.branch_count == 2
        assert json.loads(
            json.dumps(first.to_audit_record(), allow_nan=False)
        ) == json.loads(json.dumps(second.to_audit_record(), allow_nan=False))

    def test_manifest_is_json_safe_with_non_actuation_boundary(self) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        manifest = simulate_multiverse_counterfactual_branches(
            phases=phases,
            omegas=omegas,
            baseline_k=baseline_k,
            baseline_alpha=baseline_alpha,
            branch_action_sets=((ControlAction("zeta", "global", 0.10, 1.0, "bias"),),),
            horizon=4,
            dt=0.015,
        )
        record = manifest.to_audit_record()

        assert record["backend"] == "numpy_vectorized"
        assert record["branch_count"] == 1
        assert record["non_actuating"] is True
        assert record["execution_disabled"] is True
        assert (
            record["claim_boundary"]
            == "counterfactual_branch_rollout_not_live_actuation"
        )
        assert isinstance(record["manifest_hash"], str)
        assert len(record["manifest_hash"]) == 64
        assert json.loads(json.dumps(record, allow_nan=False))

        branch_records = record["branch_records"]
        assert isinstance(branch_records, list)
        branch_record = branch_records[0]
        assert isinstance(branch_record, dict)
        for key in ("final_R", "mean_R", "min_R", "max_R", "final_psi"):
            assert np.isfinite(branch_record[key])
        assert isinstance(branch_record["action_labels"], list)
        assert branch_record["action_count"] == 1
        assert branch_record["topology_edge_count"] >= 0

    def test_simulate_multiverse_counterfactual_does_not_mutate_inputs(self) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        snapshot = {
            "phases": phases.copy(),
            "omegas": omegas.copy(),
            "baseline_k": baseline_k.copy(),
            "baseline_alpha": baseline_alpha.copy(),
        }

        simulate_multiverse_counterfactual_branches(
            phases=phases,
            omegas=omegas,
            baseline_k=baseline_k,
            baseline_alpha=baseline_alpha,
            branch_specs=(
                MultiverseBranchSpec(
                    branch_id="a",
                    actions=(
                        ControlAction("alpha", "oscillator_0", 0.02, 1.0, "phase lag"),
                    ),
                ),
            ),
            horizon=5,
            dt=0.01,
        )

        assert np.array_equal(phases, snapshot["phases"])
        assert np.array_equal(omegas, snapshot["omegas"])
        assert np.array_equal(baseline_k, snapshot["baseline_k"])
        assert np.array_equal(baseline_alpha, snapshot["baseline_alpha"])

    @pytest.mark.parametrize(
        ("bad_input", "message"),
        [
            (
                {
                    "branch_action_sets": (),
                },
                "at least one branch specification is required",
            ),
            (
                {
                    "branch_action_sets": (
                        (ControlAction("K", "global", 0.25, 1.0, "bad"),),
                    ),
                    "baseline_k": np.array([[0.1, 0.2], [0.2, 0.1]], dtype=np.float64),
                },
                "baseline_k.shape",
            ),
            (
                {
                    "branch_action_sets": (
                        (ControlAction("bad", "global", 0.1, 1.0, "bad"),),
                    ),
                },
                "unsupported knob",
            ),
            (
                {
                    "branch_action_sets": (
                        (ControlAction("K", "global", 0.1, 1.0, "bad"),),
                    ),
                    "horizon": 0,
                },
                "horizon",
            ),
            (
                {
                    "branch_action_sets": (
                        (ControlAction("K", "global", 0.1, 1.0, "bad"),),
                    ),
                    "dt": 0.0,
                },
                "dt",
            ),
            (
                {
                    "branch_action_sets": (
                        (ControlAction("K", "global", 0.1, 1.0, "bad"),),
                    ),
                    "backend": "invalid",
                },
                "backend",
            ),
        ],
    )
    def test_fail_closed_on_invalid_inputs(
        self, bad_input: dict[str, object], message: str
    ) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        valid_branch_actions = (
            (ControlAction("zeta", "global", 0.0, 1.0, "default"),),
        )
        options = {
            "phases": phases,
            "omegas": omegas,
            "baseline_k": baseline_k,
            "baseline_alpha": baseline_alpha,
            "branch_action_sets": valid_branch_actions,
        }
        options.update(bad_input)
        options["branch_action_sets"] = bad_input.get(
            "branch_action_sets",
            options["branch_action_sets"],
        )

        with pytest.raises(ValueError, match=message):
            _simulate_any(**options)

    @pytest.mark.parametrize(
        ("field", "bad_value"),
        [
            ("phases", np.array([0.1, True, 1.4], dtype=object)),
            ("omegas", np.array([0.05, np.bool_(False), 0.01], dtype=object)),
            (
                "baseline_k",
                np.array(
                    [[0.0, True, 0.15], [0.15, 0.0, 0.15], [0.15, 0.15, 0.0]],
                    dtype=object,
                ),
            ),
            (
                "baseline_alpha",
                np.array(
                    [[0.0, 0.0, 0.0], [False, 0.0, 0.0], [0.0, 0.0, 0.0]],
                    dtype=object,
                ),
            ),
        ],
    )
    def test_rejects_boolean_aliases_before_float_coercion(
        self, field: str, bad_value: object
    ) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        options = {
            "phases": phases,
            "omegas": omegas,
            "baseline_k": baseline_k,
            "baseline_alpha": baseline_alpha,
            "branch_action_sets": (
                (ControlAction("K", "global", 0.1, 1.0, "review"),),
            ),
        }
        options[field] = bad_value

        with pytest.raises(ValueError, match=f"{field} must be a real ndarray"):
            _simulate_any(**options)

    @pytest.mark.parametrize(
        ("field", "bad_value"),
        [
            ("phases", np.array([0.1, 1.2 + 0.1j, 1.4], dtype=object)),
            ("omegas", np.array([0.05, -0.02, complex(0.01, 0.2)], dtype=object)),
            (
                "baseline_k",
                np.array(
                    [
                        [0.0, 0.15 + 0.01j, 0.15],
                        [0.15, 0.0, 0.15],
                        [0.15, 0.15, 0.0],
                    ],
                    dtype=object,
                ),
            ),
            (
                "baseline_alpha",
                np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [complex(0.0, 0.1), 0.0, 0.0],
                        [0.0, 0.0, 0.0],
                    ],
                    dtype=object,
                ),
            ),
        ],
    )
    def test_rejects_complex_aliases_before_float_coercion(
        self, field: str, bad_value: object
    ) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        options = {
            "phases": phases,
            "omegas": omegas,
            "baseline_k": baseline_k,
            "baseline_alpha": baseline_alpha,
            "branch_action_sets": (
                (ControlAction("K", "global", 0.1, 1.0, "review"),),
            ),
        }
        options[field] = bad_value

        with pytest.raises(ValueError, match=f"{field} must be a real ndarray"):
            _simulate_any(**options)

    def test_rejects_boolean_alias_topology_mask_before_float_coercion(self) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        topology_mask = np.array(
            [[0.0, True, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
            dtype=object,
        )

        with pytest.raises(ValueError, match="topology_mask must be a real ndarray"):
            simulate_multiverse_counterfactual_branches(
                phases=phases,
                omegas=omegas,
                baseline_k=baseline_k,
                baseline_alpha=baseline_alpha,
                branch_action_sets=((ControlAction("K", "global", 0.1, 1.0, "bad"),),),
                topology_masks=(topology_mask,),
            )

    def test_k_increase_branch_changes_final_order_parameter(self) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        manifest = simulate_multiverse_counterfactual_branches(
            phases=phases,
            omegas=omegas,
            baseline_k=baseline_k,
            baseline_alpha=baseline_alpha,
            branch_action_sets=(
                (),
                (ControlAction("K", "global", 0.30, 1.0, "increase coupling"),),
            ),
            horizon=10,
            dt=0.02,
        )
        baseline_final = manifest.branch_records[0].final_R
        boosted_final = manifest.branch_records[1].final_R

        assert not np.isclose(baseline_final, boosted_final)

    @pytest.mark.parametrize(
        ("field", "message"),
        [
            ("baseline_k", "baseline_k diagonal"),
            ("baseline_alpha", "baseline_alpha diagonal"),
        ],
    )
    def test_rejects_self_coupling_baseline_matrices(
        self, field: str, message: str
    ) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        if field == "baseline_k":
            baseline_k = baseline_k.copy()
            baseline_k[1, 1] = 0.01
        else:
            baseline_alpha = baseline_alpha.copy()
            baseline_alpha[2, 2] = 0.01

        with pytest.raises(ValueError, match=message):
            simulate_multiverse_counterfactual_branches(
                phases=phases,
                omegas=omegas,
                baseline_k=baseline_k,
                baseline_alpha=baseline_alpha,
                branch_action_sets=((ControlAction("K", "global", 0.1, 1.0, "bad"),),),
            )

    def test_rejects_self_coupling_topology_masks(self) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        topology_mask = np.ones_like(baseline_k)
        topology_mask[0, 0] = 1.0

        with pytest.raises(ValueError, match="topology_mask diagonal"):
            simulate_multiverse_counterfactual_branches(
                phases=phases,
                omegas=omegas,
                baseline_k=baseline_k,
                baseline_alpha=baseline_alpha,
                branch_action_sets=(
                    (ControlAction("K", "global", 0.1, 1.0, "bad mask"),),
                ),
                topology_masks=(topology_mask,),
            )

    def test_matrix_branch_actions_preserve_off_diagonal_kuramoto_graph(self) -> None:
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        zero_k = np.zeros_like(baseline_k)
        zero_alpha = np.zeros_like(baseline_alpha)
        off_diagonal = np.ones_like(baseline_k)
        np.fill_diagonal(off_diagonal, 0.0)

        action_manifest = simulate_multiverse_counterfactual_branches(
            phases=phases,
            omegas=omegas,
            baseline_k=zero_k,
            baseline_alpha=zero_alpha,
            branch_action_sets=(
                (
                    ControlAction("K", "global", 0.3, 1.0, "global coupling"),
                    ControlAction("alpha", "global", 0.5, 1.0, "global lag"),
                ),
            ),
            horizon=6,
            dt=0.02,
        )
        explicit_manifest = simulate_multiverse_counterfactual_branches(
            phases=phases,
            omegas=omegas,
            baseline_k=0.3 * off_diagonal,
            baseline_alpha=0.5 * off_diagonal,
            branch_action_sets=((),),
            horizon=6,
            dt=0.02,
        )

        action_record = action_manifest.branch_records[0]
        explicit_record = explicit_manifest.branch_records[0]
        assert action_record.final_R == pytest.approx(
            explicit_record.final_R, abs=1e-12
        )
        assert action_record.final_psi == pytest.approx(
            explicit_record.final_psi, abs=1e-12
        )
        assert action_record.topology_edge_count == explicit_record.topology_edge_count
        assert action_record.topology_scale == pytest.approx(
            explicit_record.topology_scale, abs=1e-12
        )

    def test_jax_backend_matches_numpy_branch_invariants(self) -> None:
        pytest.importorskip("jax")
        pytest.importorskip("jax.numpy")
        phases, omegas, baseline_k, baseline_alpha = _base_inputs()
        branches = (
            MultiverseBranchSpec("baseline", ()),
            MultiverseBranchSpec(
                "stronger_coupling",
                (
                    ControlAction("K", "global", 0.14, 1.0, "increase coupling"),
                    ControlAction("alpha", "global", 0.04, 1.0, "phase lag"),
                    ControlAction("zeta", "global", 0.015, 1.0, "forcing"),
                    ControlAction("Psi", "global", 0.2, 1.0, "forcing phase"),
                ),
            ),
        )

        numpy_manifest = simulate_multiverse_counterfactual_branches(
            phases=phases,
            omegas=omegas,
            baseline_k=baseline_k,
            baseline_alpha=baseline_alpha,
            branch_specs=branches,
            horizon=12,
            dt=0.015,
            backend="numpy",
        )
        jax_manifest = simulate_multiverse_counterfactual_branches(
            phases=phases,
            omegas=omegas,
            baseline_k=baseline_k,
            baseline_alpha=baseline_alpha,
            branch_specs=branches,
            horizon=12,
            dt=0.015,
            backend="jax",
        )

        assert numpy_manifest.backend == "numpy_vectorized"
        assert jax_manifest.backend == "jax_vectorized"
        assert jax_manifest.non_actuating is True
        assert jax_manifest.execution_disabled is True
        assert jax_manifest.branch_count == numpy_manifest.branch_count
        for numpy_record, jax_record in zip(
            numpy_manifest.branch_records,
            jax_manifest.branch_records,
            strict=True,
        ):
            assert jax_record.branch_id == numpy_record.branch_id
            assert jax_record.branch_hash == numpy_record.branch_hash
            assert jax_record.action_count == numpy_record.action_count
            assert jax_record.action_labels == numpy_record.action_labels
            assert jax_record.topology_edge_count == numpy_record.topology_edge_count
            assert jax_record.topology_scale == pytest.approx(
                numpy_record.topology_scale,
                abs=1e-12,
            )
            assert jax_record.final_R == pytest.approx(numpy_record.final_R, abs=1e-10)
            assert jax_record.mean_R == pytest.approx(numpy_record.mean_R, abs=1e-10)
            assert jax_record.min_R == pytest.approx(numpy_record.min_R, abs=1e-10)
            assert jax_record.max_R == pytest.approx(numpy_record.max_R, abs=1e-10)
            assert jax_record.final_psi == pytest.approx(
                numpy_record.final_psi,
                abs=1e-10,
            )


def _run(**overrides: object) -> MultiverseCounterfactualManifest:
    phases, omegas, baseline_k, baseline_alpha = _base_inputs()
    opts: dict[str, object] = {
        "phases": phases,
        "omegas": omegas,
        "baseline_k": baseline_k,
        "baseline_alpha": baseline_alpha,
        "branch_action_sets": ((ControlAction("zeta", "global", 0.0, 1.0, "d"),),),
    }
    opts.update(overrides)
    return _simulate_any(**opts)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"baseline_zeta": True}, "baseline_zeta must be finite"),
        ({"baseline_zeta": float("inf")}, "baseline_zeta must be finite"),
        ({"baseline_psi": float("nan")}, "baseline_psi must be finite"),
        ({"horizon": 1.5}, "horizon must be a positive integer"),
        ({"backend": 123}, "backend must be one of"),
        ({"method": "midpoint"}, "method must be 'euler' or 'rk4'"),
    ],
)
def test_multiverse_rejects_invalid_scalar_options(
    overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _run(**overrides)


def test_multiverse_rejects_non_finite_phases() -> None:
    with pytest.raises(ValueError, match="phases must contain only finite"):
        _run(phases=np.array([0.0, np.nan, 1.0]))


def test_multiverse_rejects_two_dimensional_phases() -> None:
    with pytest.raises(ValueError, match="phases and omegas must be 1-D"):
        _run(phases=np.zeros((3, 3)))


def test_multiverse_rejects_misaligned_topology_masks() -> None:
    mask = np.zeros((3, 3))
    with pytest.raises(
        ValueError, match="topology_masks must align with branch_action_sets"
    ):
        _run(topology_masks=(mask, mask))


@pytest.mark.parametrize(
    ("scope", "match"),
    [
        ("oscillator_x", "scope must be 'global'"),
        ("oscillator_99", "scope index out of range"),
        ("layer_99", "scope index out of range"),
        ("sideways", "unsupported scope"),
        ("", "action scope must be a non-empty string"),
    ],
)
def test_multiverse_rejects_invalid_action_scope(scope: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _run(branch_action_sets=((ControlAction("K", scope, 0.1, 1.0, "d"),),))


def _spec(**changes: object) -> MultiverseBranchSpec:
    base: dict[str, object] = {
        "branch_id": "branch_a",
        "actions": (ControlAction("zeta", "global", 0.0, 1.0, "d"),),
        "topology_mask": None,
    }
    base.update(changes)
    spec_any: Callable[..., MultiverseBranchSpec] = MultiverseBranchSpec
    return spec_any(**base)


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (_spec(branch_id="   "), "branch_id must be a non-empty string"),
        (_spec(actions=("not-an-action",)), "must contain ControlAction"),
        (_spec(actions=None), r"branch\[0\]\.actions must be provided"),
        (_spec(actions=5), r"branch\[0\]\.actions must be a sequence"),
        (_spec(actions="zeta"), r"branch\[0\]\.actions must be a sequence"),
        (_spec(topology_mask=np.zeros((2, 2))), "topology_mask.shape"),
        (
            _spec(topology_mask=np.array([[0.0, np.nan, 0.0]] * 3)),
            "topology_mask must contain finite",
        ),
    ],
)
def test_multiverse_rejects_corrupt_branch_specs(
    spec: MultiverseBranchSpec, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _run(branch_specs=(spec,), branch_action_sets=None)


def test_multiverse_rejects_topology_masks_misaligned_with_branch_specs() -> None:
    mask = np.zeros((3, 3))
    with pytest.raises(
        ValueError, match="topology_masks must align with provided branch_specs"
    ):
        _run(
            branch_specs=(_spec(),),
            topology_masks=(mask, mask),
            branch_action_sets=None,
        )


def test_masks_of_branch_specs_act_like_those_of_action_sets() -> None:
    mask = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    actions = (ControlAction("K", "global", 0.1, 1.0, "d"),)

    in_spec = _run(
        branch_specs=(_spec(actions=actions, topology_mask=mask),),
        branch_action_sets=None,
    )
    beside_spec = _run(
        branch_specs=(_spec(actions=actions),),
        topology_masks=(mask,),
        branch_action_sets=None,
    )
    beside_actions = _run(branch_action_sets=(actions,), topology_masks=(mask,))

    assert beside_spec == in_spec
    assert beside_spec.branch_records[0].topology_edge_count == 2
    assert (
        beside_spec.branch_records[0].final_R
        == beside_actions.branch_records[0].final_R
    )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {
                "branch_specs": (_spec(topology_mask=np.zeros((3, 3))),),
                "branch_action_sets": None,
                "topology_masks": (np.zeros((3, 3)),),
            },
            r"branch\[branch_a\] has a topology_mask of its own",
        ),
        ({"branch_specs": (_spec(),)}, "branch_specs or branch_action_sets, not both"),
    ],
    ids=["two masks for one branch", "two lists of branches"],
)
def test_multiverse_refuses_input_it_would_have_to_drop(
    overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _run(**overrides)


def test_multiverse_euler_method_runs() -> None:
    manifest = _run(method="euler")
    assert manifest.branch_count == 1


def test_multiverse_rejects_missing_action_set_with_a_value_error() -> None:
    """A missing action set is refused as invalid input, not a TypeError."""
    with pytest.raises(ValueError, match=r"branch\[1\]\.actions must be provided"):
        _run(
            branch_action_sets=(
                (ControlAction("zeta", "global", 0.0, 1.0, "d"),),
                None,
            )
        )


def test_multiverse_rejects_a_non_numeric_baseline_matrix() -> None:
    """Text entries in a coupling matrix are refused before the rollout."""
    with pytest.raises(ValueError, match="baseline_k must be a real ndarray"):
        _run(baseline_k=np.array([["a", "b", "c"]] * 3))


def test_multiverse_jax_backend_runs_the_euler_method() -> None:
    """The JAX backend integrates with the explicit Euler step when asked."""
    pytest.importorskip("jax")
    numpy_manifest = _run(method="euler", horizon=4)
    jax_manifest = _run(method="euler", horizon=4, backend="jax")
    assert jax_manifest.branch_count == numpy_manifest.branch_count == 1
    assert jax_manifest.backend != numpy_manifest.backend
    jax_branch = jax_manifest.branch_records[0]
    numpy_branch = numpy_manifest.branch_records[0]
    assert jax_branch.final_R == pytest.approx(numpy_branch.final_R, rel=1e-5)
    assert jax_branch.final_psi == pytest.approx(numpy_branch.final_psi, abs=1e-5)
