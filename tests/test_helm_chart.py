# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Helm chart tests

"""Hold the Helm chart to the image it starts and to the hosted steps.

The static job renders the chart with the real ``helm``; the container job
starts the release image under the restrictions that the chart sets. Neither
would notice when the chart and its step drift apart, so that is checked here.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from scpn_phase_orchestrator.runtime.server import create_app

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "deploy/helm"
WORKFLOWS = ROOT / ".github/workflows"


def _values() -> dict[str, Any]:
    text = (CHART / "values.yaml").read_text(encoding="utf-8")
    values = yaml.safe_load(text)
    assert isinstance(values, dict)
    return values


def _step(workflow: str, job: str, name: str) -> str:
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    (step,) = [
        step
        for step in yaml.safe_load(text)["jobs"][job]["steps"]
        if step.get("name") == name
    ]
    assert not {"if", "continue-on-error"} & set(step)
    return str(step["run"])


def test_the_container_port_is_the_port_of_the_image() -> None:
    """The Service may move; the command of the image listens on one port."""
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    (exposed,) = re.findall(r"^EXPOSE (\d+)$", dockerfile, re.MULTILINE)
    (command,) = re.findall(r"^CMD (\[.*\])$", dockerfile, re.MULTILINE)
    arguments = json.loads(command)
    assert arguments[arguments.index("--port") + 1] == exposed
    template = (CHART / "templates/deployment.yaml").read_text(encoding="utf-8")
    assert re.findall(r"containerPort: (.+)", template) == [exposed]


def test_the_probes_ask_a_route_that_needs_no_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kubelet sends no key, also when the chart asks others for one."""
    testclient = pytest.importorskip("fastapi.testclient")
    monkeypatch.setenv("SPO_ENV", "production")
    monkeypatch.setenv("SPO_API_KEY", "a key of this test")
    spec = ROOT / "domainpacks/minimal_domain/binding_spec.yaml"
    with testclient.TestClient(create_app(spec)) as client:
        assert client.get(_values()["probes"]["path"]).status_code == 200
        assert client.post("/api/step").status_code == 401
        assert client.get("/api/state").status_code == 401


def test_the_hosted_image_starts_under_the_restrictions_of_the_chart() -> None:
    """Each setting of the chart has its option on the command of the job."""
    values = _values()
    assert values["podSecurityContext"] == {"runAsNonRoot": True}
    assert values["containerSecurityContext"] == {
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
    }
    memory = values["resources"]["limits"]["memory"]
    assert re.fullmatch(r"\d+Mi", memory)
    run = _step(
        "ci-security-assurance.yml",
        "container-images",
        "Start both images and ask for their health",
    )
    (release,) = re.findall(r"docker run ((?:[^\n]|\\\n)*spo-ci:release)", run)
    options = " ".join(release.replace("\\\n", " ").split())
    assert options == (
        "--detach --name release --read-only --cap-drop ALL "
        f"--security-opt no-new-privileges --memory {memory[:-2]}m "
        "--publish 127.0.0.1:8000:8000 spo-ci:release"
    )


def test_the_static_job_renders_the_chart_with_a_verified_helm() -> None:
    """Lint, the image of this release, and a Service on another port."""
    run = _step("ci-static-analysis.yml", "lint", "Helm chart")
    lines = run.splitlines()
    assert 'echo "${HELM_SHA256}  $RUNNER_TEMP/$archive" | sha256sum -c -' in lines
    assert '"$helm" lint --strict deploy/helm' in lines
    assert run.index("sha256sum -c -") < run.index("tar -xzf")
    assert "--set service.port=9000" in run
    checked = [line.split('"$RUNNER_TEMP')[0] for line in lines if "grep" in line]
    assert checked == [
        'grep -F "image: \\"ghcr.io/anulum/scpn-phase-orchestrator:${version}\\"" ',
        'grep -F "containerPort: 8000" ',
        'grep -F "port: 9000" ',
        'grep -F "name: spo-api-key" ',
    ]
