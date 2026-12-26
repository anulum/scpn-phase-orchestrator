# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — WASM Kuramoto playground tests

"""Structural and behavioural checks for the WASM Kuramoto playground.

The playground page and its helper module live in the tracked
``spo-kernel/crates/spo-wasm/example`` directory. The HTML structure is checked
directly; the pure simulation helpers and the WASM integration are checked by
running the ``node --test`` suite through a subprocess so the JavaScript logic is
covered from the Python test run (and from CI) wherever Node.js is available.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_DIR = REPO_ROOT / "spo-kernel" / "crates" / "spo-wasm" / "example"
INDEX_HTML = EXAMPLE_DIR / "index.html"
SIMULATION_MJS = EXAMPLE_DIR / "simulation.mjs"
SIMULATION_TEST = EXAMPLE_DIR / "simulation.test.mjs"
DOCS_DEMO_HTML = REPO_ROOT / "docs" / "demo" / "index.html"
DOCS_DEMO_HELPER = REPO_ROOT / "docs" / "demo" / "simulation.mjs"
DOCS_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "docs.yml"


def test_playground_assets_exist() -> None:
    assert INDEX_HTML.is_file()
    assert SIMULATION_MJS.is_file()
    assert SIMULATION_TEST.is_file()


def test_index_html_uses_current_wasm_class_api() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    # Current API: the WasmEngine class imported from the built glue.
    assert "import init, { WasmEngine }" in html
    assert "../../../../wasm-pkg/spo_wasm.js" in html
    assert "new WasmEngine(" in html
    assert "engine.step(" in html
    # The stale free-function demo API must not return.
    assert "{ init as spo_init, step, get_phases }" not in html


def test_index_html_has_interactive_controls() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    for control_id in (
        'id="scenario"',
        'id="n"',
        'id="coupling"',
        'id="dt"',
        'id="spread"',
    ):
        assert control_id in html, control_id
    for button_id in ('id="play"', 'id="step"', 'id="reset"'):
        assert button_id in html, button_id
    assert 'id="ring"' in html
    assert 'id="chart"' in html
    assert "requestAnimationFrame" in html


def test_index_html_imports_shared_helpers() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "./simulation.mjs" in html
    for helper in (
        "orderParameter",
        "meanPhase",
        "phasePoint",
        "scenarioOptions",
        "scenarioParams",
        "validateParams",
    ):
        assert helper in html, helper


def test_index_html_exposes_named_playground_scenarios() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert "scenarioOptions()" in html
    assert "scenarioParams(" in html
    assert "Weak coupling drift" in html
    assert "Critical transition" in html
    assert "Strong synchronisation" in html
    assert "Wide frequency dispersion" in html


def test_hosted_docs_demo_uses_current_wasm_class_api() -> None:
    html = DOCS_DEMO_HTML.read_text(encoding="utf-8")
    assert "import init, { WasmEngine } from '../wasm-pkg/spo_wasm.js'" in html
    assert "new WasmEngine(" in html
    assert "engine.step(" in html
    assert "./simulation.mjs" in html
    assert "{ init as spoInit, step, get_phases }" not in html
    assert "step(JSON.stringify(omegas)" not in html


def test_hosted_docs_demo_exposes_same_named_scenarios() -> None:
    html = DOCS_DEMO_HTML.read_text(encoding="utf-8")
    assert 'id="scenario"' in html
    assert "scenarioOptions()" in html
    assert "scenarioParams(" in html
    assert "Weak coupling drift" in html
    assert "Critical transition" in html
    assert "Strong synchronisation" in html
    assert "Wide frequency dispersion" in html


def test_hosted_docs_demo_helper_mirrors_source_helper() -> None:
    assert DOCS_DEMO_HELPER.is_file()
    assert DOCS_DEMO_HELPER.read_text(encoding="utf-8") == SIMULATION_MJS.read_text(
        encoding="utf-8",
    )


def test_docs_workflow_generates_hosted_wasm_bundle() -> None:
    workflow = DOCS_WORKFLOW.read_text(encoding="utf-8")
    assert "dtolnay/rust-toolchain@e3de266d830a87de7ef0d2a8fd0427848d6e58f1" in workflow
    assert "rustup target add wasm32-unknown-unknown" in workflow
    assert "cargo install wasm-pack --version 0.15.2 --locked" in workflow
    assert (
        "wasm-pack build crates/spo-wasm --target web --out-dir ../../../docs/wasm-pkg"
    ) in workflow


def test_docs_workflow_tests_the_bundle_that_it_built() -> None:
    steps = yaml.safe_load(DOCS_WORKFLOW.read_text(encoding="utf-8"))["jobs"][
        "validate"
    ]["steps"]
    names = [step.get("name") for step in steps]
    tested = names.index("Test the bundle that was built")
    assert names.index("Build hosted WASM demo bundle") < tested
    assert steps[tested]["env"] == {"SPO_WASM_PKG": "docs/wasm-pkg"}
    assert steps[tested]["run"] == (
        f"node --test {SIMULATION_TEST.relative_to(REPO_ROOT).as_posix()}"
    )


def _simulation_suite(environment: dict[str, str]) -> subprocess.CompletedProcess[str]:
    node = shutil.which("node")
    assert node is not None  # guarded by the skipif of the callers
    # Pin the TAP reporter: the default ``node --test`` reporter is
    # version- and environment-dependent (newer runtimes emit the ``spec``
    # reporter, ``✔ name (1.2ms)``, with no ``# fail 0`` summary line), so
    # without this the suite passes while the assertions below cannot find
    # its summary marker. TAP keeps both the exit code and the summary
    # deterministic across Node versions.
    return subprocess.run(
        [node, "--test", "--test-reporter=tap", str(SIMULATION_TEST)],
        capture_output=True,
        text=True,
        cwd=EXAMPLE_DIR,
        env=environment,
        check=False,
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_a_named_bundle_that_is_missing_fails_the_suite(tmp_path: Path) -> None:
    result = _simulation_suite({**os.environ, "SPO_WASM_PKG": str(tmp_path)})
    assert result.returncode == 1, result.stdout + result.stderr
    assert "# skipped 0" in result.stdout, result.stdout
    assert "not ok 14 - phases that were read stay as they were read" in result.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not available")
def test_node_simulation_suite_passes() -> None:
    environment = {k: v for k, v in os.environ.items() if k != "SPO_WASM_PKG"}
    result = _simulation_suite(environment)
    combined = result.stdout + result.stderr
    # ``node --test`` exits non-zero iff any subtest fails — the authoritative
    # signal — and the pinned TAP output then reliably carries ``# fail 0``.
    assert result.returncode == 0, combined
    assert "# fail 0" in combined, combined
