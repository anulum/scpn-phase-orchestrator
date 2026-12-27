# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Whole outputs of reports and formal exports

"""Compare the whole text of each report and export with a reviewed file.

The tests of the single modules ask for fragments, so a line that was lost, doubled
or moved passes them. A file in ``tests/fixtures/report_snapshots`` holds the complete
output for the fixed input below. An output that changed on purpose is approved by
copying the new text, whose place the failure names, and reviewing the difference.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from scpn_phase_orchestrator.actuation.hdl_compiler import KuramotoVerilogCompiler
from scpn_phase_orchestrator.assurance import (
    AUDIT_LOGGING,
    TWIN_CONFIDENCE,
    build_assurance_case_bundle,
    build_evidence_item,
    render_conformity_report,
)
from scpn_phase_orchestrator.reporting.explainability import (
    build_explainability_report,
    render_markdown,
)
from scpn_phase_orchestrator.runtime.observability import MetricsExporter
from scpn_phase_orchestrator.supervisor.formal_export import (
    export_petri_net_prism,
    export_petri_net_tla,
    export_policy_rules_prism,
    export_policy_rules_smt,
    export_policy_rules_tla,
    export_stl_specs_prism,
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
    CompoundCondition,
    PolicyAction,
    PolicyCondition,
    PolicyRule,
    PolicySTLSpec,
)
from scpn_phase_orchestrator.upde.metrics import LayerState, UPDEState

SNAPSHOTS = Path(__file__).resolve().parent / "fixtures" / "report_snapshots"

NET = PetriNet(
    [Place("warmup"), Place("nominal"), Place("cool-down"), Place("done")],
    [
        Transition(
            name="start",
            inputs=[Arc("warmup")],
            outputs=[Arc("nominal", weight=2)],
            guard=Guard("stability.proxy", ">", 0.6),
        ),
        Transition(
            name="wind down",
            inputs=[Arc("nominal", weight=2)],
            outputs=[Arc("cool-down")],
            guard=Guard("R_bad.0", "<=", 0.3),
        ),
        Transition(name="finish", inputs=[Arc("cool-down")], outputs=[Arc("done")]),
    ],
)
MARKING = Marking(tokens={"warmup": 1})
RULES = [
    PolicyRule(
        name="boost K",
        regimes=["DEGRADED", "CRITICAL"],
        condition=PolicyCondition(metric="R_good", layer=0, op="<", threshold=0.6),
        actions=[
            PolicyAction(knob="K", scope="global", value=0.05, ttl_s=10.0),
            PolicyAction(knob="zeta", scope="layer_1", value=-0.1, ttl_s=5.0),
        ],
        cooldown_s=2.0,
        max_fires=2,
    ),
    PolicyRule(
        name="damp_bad",
        regimes=["CRITICAL"],
        condition=CompoundCondition(
            conditions=[
                PolicyCondition(metric="R_bad", layer=0, op=">", threshold=0.4),
                PolicyCondition(
                    metric="stability_proxy", layer=None, op="<=", threshold=0.5
                ),
            ],
            logic="OR",
        ),
        actions=[PolicyAction(knob="K", scope="layer_0", value=-0.2, ttl_s=3.0)],
    ),
]


def _conformity_report() -> str:
    """Return the report of a case with two kinds of evidence and a pipe in a text."""
    evidence = [
        build_evidence_item(
            evidence_id="audit-chain-integrity",
            category=AUDIT_LOGGING,
            summary="Audit chain of run-a | run-b",
            record={"integrity_ok": True, "verified_records": 12},
        ),
        build_evidence_item(
            evidence_id="twin-divergence",
            category=TWIN_CONFIDENCE,
            summary="Divergence of the twin within its calibrated band",
            record={"js_divergence": 0.02, "wasserstein": 0.1},
        ),
    ]
    return render_conformity_report(
        build_assurance_case_bundle("Grid Supervisor", evidence)
    )


def _explainability_report() -> str:
    """Return the report of a run with a transition, an action and an event."""
    action = {
        "knob": "K",
        "scope": "global",
        "value": -0.1,
        "ttl_s": 3.0,
        "justification": "R_bad above its limit",
    }
    return render_markdown(
        build_explainability_report(
            [
                {
                    "step": 0,
                    "regime": "NOMINAL",
                    "stability": 0.91,
                    "layers": [{"R": 0.82, "psi": 0.0}, {"R": 0.18, "psi": 0.0}],
                    "actions": [],
                },
                {
                    "step": 1,
                    "regime": "CRITICAL",
                    "stability": 0.21,
                    "layers": [{"R": 0.34, "psi": 0.0}, {"R": 0.91, "psi": 0.0}],
                    "actions": [action],
                },
                {
                    "event": "boundary_violation",
                    "step": 1,
                    "detail": {"boundary": "r_bad_critical"},
                },
            ]
        )
    )


def _metrics() -> str:
    """Return the Prometheus text of a state with two layers."""
    state = UPDEState(
        layers=[LayerState(R=0.75, psi=0.5), LayerState(R=0.25, psi=-0.5)],
        cross_layer_alignment=np.eye(2),
        stability_proxy=0.5,
        regime_id="degraded",
        pac_max=0.125,
    )
    return MetricsExporter().export(state, 'degraded "B"', 1.5, step_idx=7)


def _verilog() -> str:
    """Return the module of three oscillators with one coupling in each direction."""
    knm = np.array([[0.0, 0.75, 0.0], [0.75, 0.0, 0.0], [0.0, -0.25, 0.0]])
    compiler = KuramotoVerilogCompiler(n_oscillators=3)
    # The module text ends without a line feed; every file of the repository has one.
    return compiler.compile(knm, np.array([1.0, 0.5, -0.25]), 0.0625) + "\n"


# The two Markdown reports end in ``.txt``, because the rules for the pages of the
# documentation do not hold for generated text.
OUTPUTS: dict[str, Callable[[], str]] = {
    "conformity_report.md.txt": _conformity_report,
    "explainability_report.md.txt": _explainability_report,
    "kuramoto_mesh_3.v": _verilog,
    "metrics.prom": _metrics,
    "petri_net.prism": lambda: export_petri_net_prism(NET, MARKING).model,
    "petri_net.tla": lambda: export_petri_net_tla(NET, MARKING).module,
    "policy_rules.prism": lambda: export_policy_rules_prism(RULES).model,
    "policy_rules.smt2": lambda: export_policy_rules_smt(RULES).text,
    "policy_rules.tla": lambda: export_policy_rules_tla(RULES).module,
    "stl_monitors.prism": lambda: (
        export_stl_specs_prism(
            [
                PolicySTLSpec(name="keep sync", spec="always (R_good >= 0.6)"),
                PolicySTLSpec(
                    name="recover", spec="eventually (R_bad <= 0.3)", severity="hard"
                ),
            ]
        ).model
    ),
}


@pytest.mark.parametrize("name", OUTPUTS)
def test_the_whole_output_equals_the_reviewed_file(name: str, tmp_path: Path) -> None:
    """Every line of the output is as it was reviewed."""
    produced, reviewed = tmp_path / name, SNAPSHOTS / name
    produced.write_text(OUTPUTS[name](), encoding="utf-8", newline="\n")
    assert produced.read_text("utf-8") == reviewed.read_text("utf-8"), (
        f"when the change is intended, approve it: cp {produced} {reviewed}"
    )


def test_every_reviewed_file_belongs_to_an_output() -> None:
    """No file is left behind by an output that is gone or was renamed."""
    files = {path.name for path in SNAPSHOTS.iterdir() if path.suffix != ".license"}
    assert files == set(OUTPUTS)
