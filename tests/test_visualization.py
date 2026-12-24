# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Visualization tests

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TypeVar, get_type_hints

import numpy as np
import pytest

from scpn_phase_orchestrator.upde.engine import UPDEEngine
from scpn_phase_orchestrator.visualization.network import (
    coupling_heatmap_json,
    network_graph_json,
)
from scpn_phase_orchestrator.visualization.torus import (
    phase_wheel_json,
    torus_points_json,
)
from tests.typing_contracts import assert_precise_ndarray_hint

_R = TypeVar("_R")


def _call(fn: Callable[..., _R], *args: object, **kwargs: object) -> _R:
    """Call ``fn`` with arguments that are deliberately outside its types."""
    return fn(*args, **kwargs)


class TestNetworkGraph:
    def test_valid_json(self) -> None:
        knm = np.full((4, 4), 0.5)
        np.fill_diagonal(knm, 0.0)
        data = json.loads(network_graph_json(knm))
        assert "nodes" in data
        assert "links" in data

    def test_node_count(self) -> None:
        knm = np.eye(3) * 0
        data = json.loads(network_graph_json(knm))
        assert len(data["nodes"]) == 3

    def test_link_threshold(self) -> None:
        knm = np.array([[0, 0.5, 0.001], [0.5, 0, 0.001], [0.001, 0.001, 0]])
        data = json.loads(network_graph_json(knm, threshold=0.01))
        assert len(data["links"]) == 1

    @pytest.mark.parametrize(
        "threshold",
        [True, -0.01, float("nan"), float("inf"), "0.01"],
    )
    def test_rejects_invalid_threshold(self, threshold: object) -> None:
        knm = np.array([[0.0, 0.5], [0.5, 0.0]])
        with pytest.raises(
            ValueError,
            match="threshold must be finite and non-negative",
        ):
            _call(network_graph_json, knm, threshold=threshold)

    def test_custom_names(self) -> None:
        knm = np.full((2, 2), 0.5)
        np.fill_diagonal(knm, 0.0)
        data = json.loads(network_graph_json(knm, layer_names=["Alpha", "Beta"]))
        assert data["nodes"][0]["name"] == "Alpha"

    @pytest.mark.parametrize("layer_names", [["Alpha"], ["Alpha", "Beta", "Gamma"]])
    def test_rejects_layer_names_length_mismatch(self, layer_names: object) -> None:
        knm = np.full((2, 2), 0.5)
        np.fill_diagonal(knm, 0.0)
        with pytest.raises(ValueError, match="layer_names length"):
            _call(network_graph_json, knm, layer_names=layer_names)

    @pytest.mark.parametrize("layer_names", [["", "Beta"], ["Alpha", True]])
    def test_rejects_invalid_layer_names(self, layer_names: object) -> None:
        knm = np.full((2, 2), 0.5)
        np.fill_diagonal(knm, 0.0)
        with pytest.raises(ValueError, match="layer_names must be non-empty strings"):
            _call(network_graph_json, knm, layer_names=layer_names)

    def test_rejects_whitespace_layer_names(self) -> None:
        knm = np.full((2, 2), 0.5)
        np.fill_diagonal(knm, 0.0)
        with pytest.raises(ValueError, match="layer_names must be non-empty strings"):
            network_graph_json(knm, layer_names=["A", "   "])

    @pytest.mark.parametrize(
        ("onto_first", "onto_second", "links"),
        [
            pytest.param(
                0.0,
                0.7,
                [{"source": 0, "target": 1, "weight": 0.7, "directed": True}],
                id="only the first acts",
            ),
            pytest.param(
                0.7,
                0.0,
                [{"source": 1, "target": 0, "weight": 0.7, "directed": True}],
                id="only the second acts",
            ),
            pytest.param(
                0.2,
                -0.9,
                [
                    {"source": 1, "target": 0, "weight": 0.2, "directed": True},
                    {"source": 0, "target": 1, "weight": -0.9, "directed": True},
                ],
                id="two weights",
            ),
            pytest.param(
                0.5,
                0.5 + 1e-9,
                [{"source": 0, "target": 1, "weight": 0.5}],
                id="equal as shown",
            ),
            pytest.param(
                0.01,
                0.010000001,
                [{"source": 0, "target": 1, "weight": 0.01}],
                id="one side above the threshold",
            ),
        ],
    )
    def test_links_show_who_acts_on_whom(
        self,
        onto_first: float,
        onto_second: float,
        links: list[dict[str, int | float | bool]],
    ) -> None:
        """``K_ij`` scales the influence of ``j`` on ``i``; neither side is lost."""
        knm = np.array([[0.0, onto_first], [onto_second, 0.0]])
        assert json.loads(network_graph_json(knm))["links"] == links

    def test_link_direction_agrees_with_the_solver(self) -> None:
        """The target of a one-way link is the oscillator that the solver moves."""
        knm = np.array([[0.0, 0.0, 0.8], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        (link,) = json.loads(network_graph_json(knm))["links"]
        before = np.array([0.0, 0.0, 1.0])
        after = UPDEEngine(3, dt=0.01).step(
            before, np.zeros(3), knm, 0.0, 0.0, np.zeros((3, 3))
        )
        moved = np.flatnonzero(np.abs(after - before) > 1e-9)
        assert moved.tolist() == [link["target"]]
        assert link["source"] == 2

    def test_empty_coupling_matrix_has_no_nodes_or_links(self) -> None:
        data = json.loads(network_graph_json(np.empty((0, 0))))
        assert data["nodes"] == []
        assert data["links"] == []

    def test_zero_threshold_boundary_is_exclusive(self) -> None:
        knm = np.array([[0.0, 0.2], [0.2, 0.0]])
        data = json.loads(network_graph_json(knm, threshold=0.2))
        assert data["links"] == []

    def test_deterministic_payload_for_identical_inputs(self) -> None:
        knm = np.array([[0.0, 0.123456], [0.123456, 0.0]])
        payload_one = network_graph_json(
            knm,
            layer_names=["Left", "Right"],
            R_values=[1.0, 0.333333],
            threshold=0.0,
        )
        payload_two = network_graph_json(
            knm,
            layer_names=["Left", "Right"],
            R_values=[1.0, 0.333333],
            threshold=0.0,
        )
        assert payload_one == payload_two
        data = json.loads(payload_one)
        assert data["nodes"][0]["R"] == 1.0
        assert data["nodes"][1]["R"] == 0.3333

    def test_R_values(self) -> None:
        knm = np.full((2, 2), 0.5)
        np.fill_diagonal(knm, 0.0)
        data = json.loads(network_graph_json(knm, R_values=[0.8, 0.9]))
        assert data["nodes"][0]["R"] == 0.8

    @pytest.mark.parametrize(
        "r_values",
        [
            [0.8, float("nan")],
            [0.8, float("inf")],
            [True, False],
            [1.0 + 0.0j, 0.0],
            ["0.8", "0.9"],
        ],
    )
    def test_rejects_invalid_R_values(self, r_values: object) -> None:
        knm = np.full((2, 2), 0.5)
        np.fill_diagonal(knm, 0.0)
        with pytest.raises(ValueError, match="R_values must be finite"):
            _call(network_graph_json, knm, R_values=r_values)

    @pytest.mark.parametrize("r_values", [[0.8], [0.8, 0.9, 1.0]])
    def test_rejects_R_values_length_mismatch(self, r_values: object) -> None:
        knm = np.full((2, 2), 0.5)
        np.fill_diagonal(knm, 0.0)
        with pytest.raises(ValueError, match="R_values length"):
            _call(network_graph_json, knm, R_values=r_values)

    @pytest.mark.parametrize(
        "knm",
        [
            np.array([[0.0, float("nan")], [0.0, 0.0]]),
            np.array([[0.0, float("inf")], [0.0, 0.0]]),
            np.array([[True, False], [False, True]]),
            np.array([[1.0 + 0.0j, 0.0], [0.0, 0.0]]),
            np.array([["0.0", "1.0"], ["1.0", "0.0"]], dtype=object),
        ],
    )
    def test_rejects_invalid_coupling_matrix(self, knm: object) -> None:
        with pytest.raises(ValueError, match="knm must be finite"):
            _call(network_graph_json, knm)

    @pytest.mark.parametrize(
        "knm",
        [
            np.array([0.0, 1.0]),
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]),
        ],
    )
    def test_rejects_non_square_coupling_matrix(self, knm: object) -> None:
        with pytest.raises(ValueError, match="knm must be a square matrix"):
            _call(network_graph_json, knm)


class TestCouplingHeatmap:
    def test_valid_json(self) -> None:
        knm = np.full((3, 3), 0.5)
        np.fill_diagonal(knm, 0.0)
        data = json.loads(coupling_heatmap_json(knm))
        assert "labels" in data
        assert "matrix" in data
        assert len(data["matrix"]) == 3

    def test_min_max(self) -> None:
        knm = np.array([[0, 1], [0.5, 0]])
        data = json.loads(coupling_heatmap_json(knm))
        assert data["min"] == 0.0
        assert data["max"] == 1.0

    @pytest.mark.parametrize("layer_names", [["Alpha"], ["Alpha", "Beta", "Gamma"]])
    def test_rejects_layer_names_length_mismatch(self, layer_names: object) -> None:
        knm = np.full((2, 2), 0.5)
        np.fill_diagonal(knm, 0.0)
        with pytest.raises(ValueError, match="layer_names length"):
            _call(coupling_heatmap_json, knm, layer_names=layer_names)

    @pytest.mark.parametrize("layer_names", [["", "Beta"], ["Alpha", True]])
    def test_rejects_invalid_layer_names(self, layer_names: object) -> None:
        knm = np.full((2, 2), 0.5)
        np.fill_diagonal(knm, 0.0)
        with pytest.raises(ValueError, match="layer_names must be non-empty strings"):
            _call(coupling_heatmap_json, knm, layer_names=layer_names)

    @pytest.mark.parametrize(
        "knm",
        [
            np.array([[0.0, float("nan")], [0.0, 0.0]]),
            np.array([[0.0, float("inf")], [0.0, 0.0]]),
            np.array([[True, False], [False, True]]),
            np.array([[1.0 + 0.0j, 0.0], [0.0, 0.0]]),
            np.array([["0.0", "1.0"], ["1.0", "0.0"]], dtype=object),
        ],
    )
    def test_rejects_invalid_coupling_matrix(self, knm: object) -> None:
        with pytest.raises(ValueError, match="knm must be finite"):
            _call(coupling_heatmap_json, knm)

    @pytest.mark.parametrize(
        "knm",
        [
            np.array([0.0, 1.0]),
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]),
        ],
    )
    def test_rejects_non_square_coupling_matrix(self, knm: object) -> None:
        with pytest.raises(ValueError, match="knm must be a square matrix"):
            _call(coupling_heatmap_json, knm)

    def test_zero_size_coupling_matrix_rejects_stats(self) -> None:
        with pytest.raises(ValueError, match="knm must contain at least one layer"):
            coupling_heatmap_json(np.empty((0, 0)))


class TestTorusPoints:
    def test_valid_json(self) -> None:
        phases = np.array([0.0, 1.0, 2.0, 3.0])
        data = json.loads(torus_points_json(phases))
        assert "points" in data
        assert len(data["points"]) == 4

    def test_point_fields(self) -> None:
        phases = np.array([0.0, np.pi])
        data = json.loads(torus_points_json(phases))
        p = data["points"][0]
        assert "x" in p and "y" in p and "z" in p
        assert "phase" in p and "R" in p

    def test_custom_radii(self) -> None:
        phases = np.array([0.0])
        data = json.loads(torus_points_json(phases, major_radius=5.0, minor_radius=1.0))
        p = data["points"][0]
        assert abs(p["x"] - 6.0) < 0.01  # (5+1)·cos(0)

    @pytest.mark.parametrize(
        "major_radius",
        [True, 0.0, -2.0, float("nan"), float("inf"), "2.0"],
    )
    def test_rejects_invalid_major_radius(self, major_radius: object) -> None:
        with pytest.raises(
            ValueError, match="major_radius must be finite and positive"
        ):
            _call(torus_points_json, np.array([0.0]), major_radius=major_radius)

    @pytest.mark.parametrize(
        "minor_radius",
        [True, 0.0, -0.5, float("nan"), float("inf"), "0.5"],
    )
    def test_rejects_invalid_minor_radius(self, minor_radius: object) -> None:
        with pytest.raises(
            ValueError, match="minor_radius must be finite and positive"
        ):
            _call(torus_points_json, np.array([0.0]), minor_radius=minor_radius)

    def test_R_values(self) -> None:
        phases = np.array([0.0, 1.0])
        data = json.loads(torus_points_json(phases, R_values=[0.5, 0.9]))
        assert data["points"][0]["R"] == 0.5

    @pytest.mark.parametrize(
        "r_values",
        [
            [0.5, float("nan")],
            [0.5, float("inf")],
            [True, False],
            [1.0 + 0.0j, 0.0],
            ["0.5", "0.9"],
        ],
    )
    def test_rejects_invalid_R_values(self, r_values: object) -> None:
        with pytest.raises(ValueError, match="R_values must be finite"):
            _call(torus_points_json, np.array([0.0, 1.0]), R_values=r_values)

    @pytest.mark.parametrize("r_values", [[0.5], [0.5, 0.9, 1.0]])
    def test_rejects_R_values_length_mismatch(self, r_values: object) -> None:
        with pytest.raises(ValueError, match="R_values length"):
            _call(torus_points_json, np.array([0.0, 1.0]), R_values=r_values)

    @pytest.mark.parametrize(
        "phases",
        [
            np.array([0.0, float("nan")]),
            np.array([0.0, float("inf")]),
            np.array([True, False]),
            np.array([1.0 + 0.0j]),
            np.array(["0.0"], dtype=object),
        ],
    )
    def test_rejects_invalid_phases(self, phases: object) -> None:
        with pytest.raises(ValueError, match="phases must be finite"):
            _call(torus_points_json, phases)

    def test_rejects_multidimensional_phases(self) -> None:
        with pytest.raises(ValueError, match="phases must be 1-D"):
            torus_points_json(np.array([[0.0, 1.0]]))

    def test_rejects_whitespace_layer_names(self) -> None:
        phases = np.array([0.0, 1.0])
        with pytest.raises(ValueError, match="layer_names must be non-empty strings"):
            phase_wheel_json(phases, layer_names=[" ", "B"])


class TestPhaseWheel:
    def test_valid_json(self) -> None:
        phases = np.array([0.0, np.pi / 2, np.pi])
        data = json.loads(phase_wheel_json(phases))
        assert "oscillators" in data
        assert len(data["oscillators"]) == 3

    def test_unit_circle(self) -> None:
        phases = np.array([0.0])
        data = json.loads(phase_wheel_json(phases))
        osc = data["oscillators"][0]
        assert abs(osc["x"] - 1.0) < 1e-4
        assert abs(osc["y"] - 0.0) < 1e-4

    def test_custom_names(self) -> None:
        phases = np.array([0.0, 1.0])
        data = json.loads(phase_wheel_json(phases, layer_names=["A", "B"]))
        assert data["oscillators"][0]["name"] == "A"

    @pytest.mark.parametrize("layer_names", [["A"], ["A", "B", "C"]])
    def test_rejects_layer_names_length_mismatch(self, layer_names: object) -> None:
        phases = np.array([0.0, 1.0])
        with pytest.raises(ValueError, match="layer_names length"):
            _call(phase_wheel_json, phases, layer_names=layer_names)

    @pytest.mark.parametrize("layer_names", [["", "B"], ["A", True]])
    def test_rejects_invalid_layer_names(self, layer_names: object) -> None:
        phases = np.array([0.0, 1.0])
        with pytest.raises(ValueError, match="layer_names must be non-empty strings"):
            _call(phase_wheel_json, phases, layer_names=layer_names)

    @pytest.mark.parametrize(
        "phases",
        [
            np.array([0.0, float("nan")]),
            np.array([0.0, float("inf")]),
            np.array([True, False]),
            np.array([1.0 + 0.0j]),
            np.array(["0.0"], dtype=object),
        ],
    )
    def test_rejects_invalid_phases(self, phases: object) -> None:
        with pytest.raises(ValueError, match="phases must be finite"):
            _call(phase_wheel_json, phases)

    def test_rejects_multidimensional_phases(self) -> None:
        with pytest.raises(ValueError, match="phases must be 1-D"):
            phase_wheel_json(np.array([[0.0, 1.0]]))


class TestVisualizationPipelineWiring:
    """Pipeline: engine → phases/K_nm → visualization JSON."""

    def test_engine_state_to_visualization(self) -> None:
        """Engine phases + K_nm → network_graph_json + phase_wheel_json."""
        n = 4
        eng = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(0)
        phases = rng.uniform(0, 2 * np.pi, n)
        omegas = np.ones(n)
        knm = 0.5 * np.ones((n, n))
        np.fill_diagonal(knm, 0.0)
        for _ in range(100):
            phases = eng.step(phases, omegas, knm, 0.0, 0.0, np.zeros((n, n)))

        graph = json.loads(network_graph_json(knm))
        assert len(graph["nodes"]) == n
        assert len(graph["links"]) > 0

        wheel = json.loads(phase_wheel_json(phases))
        assert len(wheel["oscillators"]) == n


class TestVisualizationTypeHints:
    """Guard the V2 typed-array contract for public visualization helpers."""

    def test_public_array_inputs_use_parameterised_ndarray_aliases(self) -> None:
        for fn, param in [
            (network_graph_json, "knm"),
            (coupling_heatmap_json, "knm"),
            (torus_points_json, "phases"),
            (phase_wheel_json, "phases"),
        ]:
            hint = get_type_hints(fn)[param]
            assert_precise_ndarray_hint(hint)
            assert "float64" in str(hint)
