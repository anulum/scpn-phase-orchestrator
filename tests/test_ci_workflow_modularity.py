# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — CI Workflow Modularity Tests
"""Exercise the distributed CI inventory and fail-closed GodFile guard."""

from __future__ import annotations

import ast
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tools import audit_ci_workflow_modularity as modularity
from tools import ci_workflow_inventory as inventory
from tools.ci_workflow_inventory import WorkflowPolicy

_ACTION_SHA = "0123456789abcdef0123456789abcdef01234567"


def _policy() -> WorkflowPolicy:
    """Return a one-category policy suitable for isolated mutation tests."""
    return {
        "schema_version": 1,
        "coordinator": ".github/workflows/ci.yml",
        "required_gate": "ci-gate",
        "limits": {
            "coordinator_max_lines": 80,
            "coordinator_max_bytes": 8_192,
            "reusable_max_lines": 80,
            "reusable_max_bytes": 8_192,
            "max_reusable_workflows": 4,
        },
        "categories": [
            {
                "id": "unit-quality",
                "workflow": ".github/workflows/ci-unit-quality.yml",
                "caller_needs": [],
                "jobs": ["unit"],
            }
        ],
        "job_order": ["unit"],
        "optional_jobs": [],
    }


def _write_fixture(root: Path, policy: WorkflowPolicy) -> None:
    """Write one valid coordinator/category pair below ``root``."""
    workflow_root = root / ".github" / "workflows"
    workflow_root.mkdir(parents=True, exist_ok=True)
    (workflow_root / "ci.yml").write_text(
        """name: CI
on:
  push:
permissions:
  contents: read
concurrency:
  group: ci-test
  cancel-in-progress: true
jobs:
  unit-quality:
    uses: ./.github/workflows/ci-unit-quality.yml
  ci-gate:
    needs: [unit-quality]
    runs-on: ubuntu-latest
    if: always()
    steps:
      - uses: actions/checkout@0123456789abcdef0123456789abcdef01234567
      - env:
          CATEGORY_RESULTS: ${{ toJSON(needs) }}
        run: python tools/check_ci_category_results.py
""",
        encoding="utf-8",
    )
    (workflow_root / "ci-unit-quality.yml").write_text(
        f"""name: CI / Unit Quality
on:
  workflow_call:
permissions:
  contents: read
jobs:
  unit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@{_ACTION_SHA}
""",
        encoding="utf-8",
    )
    (root / "tools").mkdir(exist_ok=True)
    (root / "tests").mkdir(exist_ok=True)
    (root / "scripts").mkdir(exist_ok=True)
    (root / "tools" / "ci_workflow_policy.json").write_text(
        json.dumps(policy), encoding="utf-8"
    )


def test_live_inventory_is_complete_unique_and_bounded() -> None:
    """Require the real coordinator and every reusable category to pass."""
    policy = inventory.load_ci_workflow_policy()
    jobs = [job for category in policy["categories"] for job in category["jobs"]]

    assert len(policy["categories"]) == 10
    assert len(jobs) == len(set(jobs)) == len(policy["job_order"]) == 46
    assert set(jobs) == set(policy["job_order"])
    assert modularity.audit_ci_workflow_modularity(policy) == []
    assert modularity.main() == 0


def test_branch_profiles_start_with_the_run_and_gate_coverage_assurance() -> None:
    """Keep the independent branch profiles off the standard lanes' critical path."""
    policy = inventory.load_ci_workflow_policy()
    categories = {category["id"]: category for category in policy["categories"]}

    profiles = categories["branch-profiles"]
    assert profiles["caller_needs"] == []
    assert profiles["jobs"] == ["branch-absent", "branch-defective"]
    assurance = categories["coverage-assurance"]
    assert assurance["caller_needs"] == [
        "python-quality",
        "branch-native",
        "integration",
        "ffi",
        "branch-profiles",
    ]
    assert assurance["jobs"] == ["coverage-guard", "branch-profile-guard"]
    assert (
        inventory.workflow_path_for_job("branch-absent").name
        == "ci-branch-profiles.yml"
    )
    assert (
        inventory.workflow_path_for_job("branch-profile-guard").name
        == "ci-coverage-assurance.yml"
    )


def test_native_branch_shards_build_once_and_feed_the_profile_binder() -> None:
    """Order the shared build and timing snapshot before shards and the binder."""
    policy = inventory.load_ci_workflow_policy()
    categories = {category["id"]: category for category in policy["categories"]}
    assert categories["python-quality"]["jobs"] == [
        "test-quality",
        "test-timing",
        "test",
        "test-timings",
        "slow-tests",
        "nn-coverage",
    ]
    assert categories["branch-native"]["jobs"] == [
        "branch-native-build",
        "branch-native-timing",
        "branch-native-shard",
        "branch-polyglot",
        "branch-coverage",
        "branch-native-timings",
    ]
    path = inventory.workflow_path_for_job("branch-coverage")
    assert path.name == "ci-branch-native.yml"
    source = path.read_text("utf-8")
    assert "needs: [branch-native-build, branch-native-timing]" in source
    assert (
        "needs: [branch-native-build, branch-native-shard, branch-polyglot]" in source
    )
    assert "verify --count 4 .ci-branch/native/shards/selection-*.json" in source
    assert "shard: [1, 2, 3, 4]" in source


def test_polyglot_owners_run_beside_the_shards_and_join_by_exact_union() -> None:
    """The Go, Julia and Mojo owner suites run in parallel; the binder joins them.

    The polyglot job depends only on the shared build, so it runs while the
    native shards run. The binder appends its branch data and refuses anything
    but the exact union of the native and polyglot arcs.
    """
    source = inventory.workflow_path_for_job("branch-polyglot").read_text("utf-8")
    polyglot = source[
        source.index("  branch-polyglot:\n") : source.index("  branch-coverage:\n")
    ]
    binder = source[
        source.index("  branch-coverage:\n") : source.index(
            "  branch-native-timings:\n"
        )
    ]
    assert "    needs: [branch-native-build]\n" in polyglot
    assert "Provision original Go, Julia and Mojo branch owners" in polyglot
    assert (
        "Append real phase-attention, basin and chimera branch observations" in polyglot
    )
    assert "measurement.load()" not in polyglot
    assert "name: branch-polyglot" in polyglot
    assert "Provision original Go, Julia and Mojo branch owners" not in binder
    assert "name: branch-polyglot" in binder
    assert "coverage', 'combine', '--append'" in binder
    assert "raw-before-polyglot" in binder
    assert (
        "the combined profile is not the exact union of the native and polyglot arcs"
        in binder
    )
    assert binder.index("Append the polyglot observations") < binder.index(
        "Bind the completed genuine native branch profile"
    )


def test_python_test_shards_select_every_module_once_per_version() -> None:
    """Split each version's pytest run into six shards proven complete before reuse."""
    source = inventory.workflow_path_for_job("test").read_text("utf-8")
    shard_job = source[source.index("  test:\n") : source.index("  test-timings:\n")]
    single_run_ignores = [
        "tests/test_kuramoto_layer.py",
        "tests/test_stuart_landau_nn.py",
        "tests/test_bold.py",
        "tests/test_reservoir.py",
        "tests/test_ude_kuramoto.py",
        "tests/test_inverse.py",
        "tests/test_oim.py",
        "tests/test_quantum_bridge_live.py",
        "tests/test_geometry_walk.py",
    ]
    assert "needs: [test-timing]" in shard_job
    assert 'python-version: ["3.11", "3.12", "3.13", "3.14"]' in shard_job
    assert "shard: [1, 2, 3, 4, 5, 6]" in shard_job
    assert 'select --shard "${{ matrix.shard }}/6"' in shard_job
    assert 'python -m pytest "${modules[@]}"' in shard_job
    assert "-p tools.pytest_timing_plugin" in shard_job
    for ignored in single_run_ignores:
        assert f"--ignore {ignored}" in shard_job
    assert "--ignore 'tests/test_nn_physics_validation*.py'" in shard_job
    assert "needs: [test-timing, test]" in source
    assert (
        'verify --count 6 .ci-test-inputs/test-shard-"$version"-*/selection.json'
        in source
    )
    coverage = inventory.workflow_path_for_job("coverage-guard").read_text("utf-8")
    assert "pattern: coverage-data-test-*" in coverage
    assert "coverage combine .coverage.test-* .coverage.ffi" in coverage


def test_ffi_lanes_build_once_shard_and_gate_each_lane() -> None:
    """Build one kernel per lane, shard the broad suite, and gate each lane."""
    policy = inventory.load_ci_workflow_policy()
    ffi = next(c for c in policy["categories"] if c["id"] == "ffi")
    assert ffi["jobs"] == ["ffi-build", "ffi-timing", "ffi-shard", "ffi-test"]
    source = inventory.workflow_path_for_job("ffi-test").read_text("utf-8")
    assert source == inventory.workflow_path_for_job("ffi-shard").read_text("utf-8")
    shard_job = source[source.index("  ffi-shard:\n") : source.index("  ffi-test:\n")]
    gate_job = source[source.index("  ffi-test:\n") :]
    assert "maturin build --release --locked" in source
    assert "needs: [ffi-build, ffi-timing]" in shard_job
    assert "shard: [1, 2, 3, 4]" in shard_job
    assert "--tests tests --tests native-tests" in shard_job
    assert 'select --shard "${{ matrix.shard }}/4"' in shard_job
    assert 'python -m pytest "${modules[@]}"' in shard_job
    assert "-p tools.pytest_timing_plugin" in shard_job
    assert "pip install --no-index --no-deps kernel-wheels/*.whl" in shard_job
    assert "pip install --no-deps -e ." in shard_job
    assert "needs: [ffi-build, ffi-timing, ffi-shard]" in gate_job
    assert "verify --count 4" in gate_job
    assert (
        "python -m coverage combine .ci-ffi-inputs/ffi-shard-linux-3.12-*" in gate_job
    )
    assert "name: coverage-data-ffi" in gate_job
    assert "maturin" not in gate_job
    coordinator = (
        Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
    ).read_text("utf-8")
    assert (
        "needs: [python-quality, branch-native, integration, ffi, branch-profiles]"
        in coordinator
    )


def test_uploads_naming_a_hidden_path_include_hidden_files() -> None:
    """Require ``include-hidden-files`` wherever an upload names a hidden path.

    upload-artifact skips hidden files and directories by default, so a path
    such as ``.ci-test-shard`` or ``.coverage.test-1`` uploads nothing unless
    the step opts in; a hidden parent directory alone (``.ci-timing/test.json``)
    is not skipped.
    """
    workflows = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    missing = []
    for workflow in sorted(workflows.glob("*.yml")):
        jobs = yaml.safe_load(workflow.read_text("utf-8")).get("jobs") or {}
        for job_id, job in jobs.items():
            for step in job.get("steps") or []:
                if "actions/upload-artifact" not in str(step.get("uses", "")):
                    continue
                settings = step.get("with") or {}
                paths = str(settings.get("path", "")).split()
                hidden = [
                    p for p in paths if p.lstrip("!").rsplit("/", 1)[-1][:1] == "."
                ]
                if hidden and settings.get("include-hidden-files") is not True:
                    missing.append(f"{workflow.name}:{job_id}:{step.get('name')}")
    assert missing == []


def test_inventory_reconstructs_real_jobs_and_resolves_owners() -> None:
    """Expose physical category ownership through one ordered compatibility view."""
    source = inventory.read_ci_workflow_source()
    policy = inventory.load_ci_workflow_policy()

    assert source.count("  lint:\n") == 1
    assert source.count("  ci-gate:\n") == 1
    assert source.index("  lint:\n") < source.index("  test:\n")
    assert inventory.workflow_path_for_job("lint").name == "ci-static-analysis.yml"
    assert inventory.workflow_path_for_job("ci-gate").name == "ci.yml"
    assert inventory.ci_workflow_paths(policy)[0].name == "ci.yml"
    with pytest.raises(KeyError):
        inventory.workflow_path_for_job("unknown-job")


def test_inventory_rejects_non_object_duplicate_and_missing_surfaces(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail closed on malformed policy, duplicate jobs, and absent gate ownership."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    policy_path = tmp_path / "tools" / "ci_workflow_policy.json"
    monkeypatch.setattr(inventory, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(inventory, "CI_WORKFLOW_POLICY", policy_path)

    policy_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        inventory.load_ci_workflow_policy()
    policy_path.write_text(json.dumps(policy), encoding="utf-8")

    category = tmp_path / ".github/workflows/ci-unit-quality.yml"
    category.write_text(
        category.read_text(encoding="utf-8") + "  unit:\n    runs-on: ubuntu-latest\n"
    )
    with pytest.raises(ValueError, match="multiple times in one workflow"):
        inventory.read_ci_workflow_source()

    _write_fixture(tmp_path, policy)
    coordinator = tmp_path / ".github/workflows/ci.yml"
    coordinator.write_text("name: CI\non:\n  push:\njobs:\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required gate"):
        inventory.read_ci_workflow_source()

    _write_fixture(tmp_path, policy)
    policy["job_order"] = ["unit", "absent"]
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(ValueError, match="missing jobs"):
        inventory.read_ci_workflow_source()


def test_modularity_audit_reports_policy_size_and_coordinator_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject unsupported schemas, excessive counts, size growth, and call drift."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    monkeypatch.setattr(modularity, "REPOSITORY_ROOT", tmp_path)
    policy["schema_version"] = 2
    policy["limits"]["max_reusable_workflows"] = 0
    policy["limits"]["coordinator_max_lines"] = 1
    policy["limits"]["coordinator_max_bytes"] = 1
    coordinator = tmp_path / ".github/workflows/ci.yml"
    coordinator.write_text(
        coordinator.read_text(encoding="utf-8")
        .replace("uses: ./.github/workflows/ci-unit-quality.yml", "uses: ./wrong.yml")
        .replace("needs: [unit-quality]", "needs: []")
        .replace("if: always()", "if: success()")
        .replace("toJSON(needs)", "needs")
        .replace("python tools/check_ci_category_results.py", "echo unchecked"),
        encoding="utf-8",
    )

    errors = modularity.audit_ci_workflow_modularity(policy)

    assert any("schema_version" in error for error in errors)
    assert any("reusable workflow count" in error for error in errors)
    assert any("lines exceed" in error for error in errors)
    assert any("bytes exceed" in error for error in errors)
    assert any("targets the wrong workflow" in error for error in errors)
    assert any("does not aggregate" in error for error in errors)
    assert any("if: always" in error for error in errors)
    assert any("fail closed" in error for error in errors)


def test_modularity_audit_reports_category_ownership_and_security_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject direct triggers, oversize categories, cross-needs, and mutable actions."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    monkeypatch.setattr(modularity, "REPOSITORY_ROOT", tmp_path)
    policy["limits"]["reusable_max_lines"] = 1
    policy["limits"]["reusable_max_bytes"] = 1
    policy["categories"][0]["jobs"] = ["expected"]
    category = tmp_path / ".github/workflows/ci-unit-quality.yml"
    category.write_text(
        category.read_text(encoding="utf-8")
        .replace("workflow_call:", "push:")
        .replace("jobs:", "permissions:\n  contents: write\njobs:")
        .replace("runs-on: ubuntu-latest", "needs: foreign\n    runs-on: ubuntu-latest")
        .replace(f"actions/checkout@{_ACTION_SHA}", "actions/checkout@main"),
        encoding="utf-8",
    )

    errors = modularity.audit_ci_workflow_modularity(policy)

    assert any("reusable category" in error for error in errors)
    assert any("read-only contents permission" in error for error in errors)
    assert any("lines exceed" in error for error in errors)
    assert any("bytes exceed" in error for error in errors)
    assert any("job order/ownership" in error for error in errors)
    assert any("cross-category needs" in error for error in errors)
    assert any("unpinned action" in error for error in errors)
    assert any("incomplete or contains undeclared" in error for error in errors)


def test_modularity_audit_rejects_duplicate_jobs_and_direct_coordinator_readers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject shared job ownership and renewed test coupling to the coordinator."""
    policy = _policy()
    duplicate: inventory.WorkflowCategory = {
        "id": "duplicate-quality",
        "workflow": ".github/workflows/ci-duplicate-quality.yml",
        "caller_needs": [],
        "jobs": ["unit"],
    }
    policy["categories"].append(duplicate)
    policy["optional_jobs"] = ["absent"]
    _write_fixture(tmp_path, policy)
    monkeypatch.setattr(modularity, "REPOSITORY_ROOT", tmp_path)
    source = tmp_path / ".github/workflows/ci-unit-quality.yml"
    (tmp_path / duplicate["workflow"]).write_text(source.read_text(encoding="utf-8"))
    coordinator = tmp_path / ".github/workflows/ci.yml"
    coordinator.write_text(
        coordinator.read_text(encoding="utf-8").replace(
            "  ci-gate:",
            "  duplicate-quality:\n"
            "    uses: ./.github/workflows/ci-duplicate-quality.yml\n"
            "  ci-gate:",
        ),
        encoding="utf-8",
    )
    coordinator_literal = ".github/workflows/" + "ci.yml"
    (tmp_path / "tests/bad_reader.py").write_text(
        f'Path("{coordinator_literal}").read_text()\n', encoding="utf-8"
    )

    errors = modularity.audit_ci_workflow_modularity(policy)

    assert any("duplicated" in error for error in errors)
    assert any("distributed CI inventory" in error for error in errors)
    assert any("optional CI job inventory" in error for error in errors)


def test_modularity_audit_rejects_unregistered_categories_and_unguarded_optional_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject policy bypass files and optional jobs without explicit semantics."""
    policy = _policy()
    policy["optional_jobs"] = ["unit"]
    _write_fixture(tmp_path, policy)
    monkeypatch.setattr(modularity, "REPOSITORY_ROOT", tmp_path)
    (tmp_path / ".github/workflows/ci-unregistered.yml").write_text(
        "name: Undeclared\non:\n  workflow_call:\njobs: {}\n", encoding="utf-8"
    )

    errors = modularity.audit_ci_workflow_modularity(policy)

    assert any("physical CI category workflows" in error for error in errors)
    assert any("optional job unit lacks" in error for error in errors)


def test_modularity_audit_fails_loudly_on_non_mapping_workflows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject syntactically valid YAML that is not a workflow mapping."""
    policy = _policy()
    _write_fixture(tmp_path, policy)
    monkeypatch.setattr(modularity, "REPOSITORY_ROOT", tmp_path)
    (tmp_path / ".github/workflows/ci-unit-quality.yml").write_text(
        "[]\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="workflow must be a mapping"):
        modularity.audit_ci_workflow_modularity(policy)


def test_category_graph_rejects_unknown_self_and_cyclic_dependencies() -> None:
    """The policy graph must be closed, acyclic, and free of self-dependencies."""
    policy = _policy()
    policy["categories"].append(
        {
            "id": "integration",
            "workflow": ".github/workflows/ci-integration.yml",
            "caller_needs": ["unit-quality", "missing"],
            "jobs": ["integration"],
        }
    )
    policy["categories"][0]["caller_needs"] = ["unit-quality", "integration"]
    errors: list[str] = []

    modularity._check_category_graph(policy, errors)

    assert any("unknown categories" in error for error in errors)
    assert any("depends on itself" in error for error in errors)
    assert any("dependency cycle" in error for error in errors)


def test_every_kernel_case_is_selected_by_a_hosted_job() -> None:
    """The wide selections leave ``native_runtime`` out, so a job must name the module.

    Two modules are run by hand: one needs a browser with WebGPU, the other takes
    timing samples under the ``performance`` mark.
    """
    root = inventory.REPOSITORY_ROOT
    selections = "\n".join(
        re.sub(
            r"--(?:ignore-glob|ignore|deselect)[=' ,]+[^\s,']+",
            "",
            str(step.get("run", "")),
        )
        for path in sorted((root / ".github" / "workflows").glob("*.yml"))
        for job in yaml.safe_load(path.read_text())["jobs"].values()
        for step in job.get("steps", [])
    )
    unnamed = [
        name
        for path in sorted((root / "tests").rglob("test_*.py"))
        if re.search(r"native_runtime|owner_param", path.read_text(encoding="utf-8"))
        and (name := path.relative_to(root).as_posix()) not in selections
    ]
    result = subprocess.run(
        [sys.executable, "-m", "pytest", *unnamed, "-m", "native_runtime"]
        + ["--collect-only", "-q", "-o", "addopts="],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    )
    unselected = {
        line.partition("::")[0]
        for line in result.stdout.splitlines()
        if line.startswith("tests/") and "::" in line
    }
    assert unselected == {
        "tests/test_upde_phase_wrapping_benchmark.py",
        "tests/test_upde_webgpu_phase_wrapping.py",
    }


def test_native_measurement_contracts_run_in_prepared_jobs() -> None:
    """Real pytest collection assigns each native contract to one prepared CI job."""
    root = inventory.REPOSITORY_ROOT
    workflow = yaml.safe_load(inventory.workflow_path_for_job("go-backend").read_text())
    files = [
        "tests/test_chimera_measurement_inputs.py",
        "tests/test_embedding_measurement_inputs.py",
        "tests/test_entropy_prod_measurement_inputs.py",
        "tests/test_opt_entropy_measurement_inputs.py",
    ]

    def collect(arguments: list[str]) -> set[str]:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                *arguments,
                "--collect-only",
                "-q",
                "-o",
                "addopts=",
            ],
            cwd=root,
            check=True,
            text=True,
            capture_output=True,
        )
        return {
            line
            for line in result.stdout.splitlines()
            if line.startswith("tests/") and "::" in line
        }

    native = collect([*files, "-m", "native_runtime"])
    standard = collect([*files, "-m", "not native_runtime"])
    assert len(native) == 18
    assert not native & standard
    assert native | standard == collect(files)
    routed: set[str] = set()
    for backend in ("go", "julia", "mojo"):
        steps = workflow["jobs"][f"{backend}-backend"]["steps"]
        contract = next(
            step
            for step in steps
            if step.get("name", "").startswith(f"Execute {backend.title()} measurement")
        )
        if backend == "julia":
            program = "\n".join(contract["run"].splitlines()[1:-1])
            tree = ast.parse(program)
            assignment = next(
                node
                for node in tree.body
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "arguments"
                    for target in node.targets
                )
            )
            args = ast.literal_eval(assignment.value)
            assert program.index("from juliacall import Main") < program.index(
                "measurement.start()"
            )
            assert 'data_file=".coverage.julia", data_suffix=False' in program
        else:
            tokens = shlex.split(contract["run"].splitlines()[0])
            args = [token for token in tokens[1:] if not token.startswith("--cov")]
        selected = collect(args)
        selected_native = selected & native
        assert len(selected_native) == 6
        assert selected - native
        assert not selected_native & routed
        routed |= selected_native
        assert any("TestPoincareSectionParity" in name for name in selected)
        assert any(
            "test_public_divergence_uses_real_backend" in name for name in selected
        )
        preceding = str(steps[: steps.index(contract)])
        assert "requirements/dev-lock.txt" in preceding
        if backend == "go":
            assert "go build -buildmode=c-shared" in preceding
        elif backend == "julia":
            assert "requirements/julia-lock.txt" in preceding
            assert "from juliacall import Main" in preceding
        else:
            assert "--target-cpu x86-64" in preceding
            # Every program is built next to its source, where the package looks.
            assert "mojo/*.mojo | xargs" in preceding
            assert '-o "${1%.mojo}_mojo"' in preceding
    assert routed == native
