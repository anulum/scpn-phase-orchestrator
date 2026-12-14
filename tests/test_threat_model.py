# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — threat model document truth

"""Hold docs/THREAT_MODEL.md to the tree it describes.

The document names the module that answers each threat. A module that is
renamed or removed without the document following would leave a rule that
points at nothing, so every path the document names must exist, and the claims
that can be read from the source are read here.
"""

from __future__ import annotations

import ast
import re
import urllib.request
from pathlib import Path

import pytest

from scpn_phase_orchestrator._http import http_opener
from scpn_phase_orchestrator.plugins.registry.policy import (
    PluginRuntimeExecutionPolicy,
    PluginRuntimeLoadPolicy,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "scpn_phase_orchestrator"
DOCUMENT = ROOT / "docs" / "THREAT_MODEL.md"
SECTIONS = (
    "## 1. Scope",
    "## 2. Assets",
    "## 3. Trust boundaries and entry points",
    "## 4. Threats and the rules that answer them",
    "## 5. Residual risks",
    "## 6. Assumptions",
    "## 7. Review",
)
NAMED_PATH = re.compile(
    r"`([A-Za-z0-9_./-]+\.(?:py|rs|yml)|(?:docker/)?Dockerfile(?:\.[a-z]+)?)`"
)
ROOT_PREFIXES = (".github/", "tools/", "tests/", "spo-kernel/", "docker/", "Dockerfile")
UNSAFE_CALLS = frozenset(
    {
        ("yaml", "load"),
        ("yaml", "unsafe_load"),
        ("yaml", "full_load"),
        ("yaml", "load_all"),
        ("pickle", "load"),
        ("pickle", "loads"),
        ("pickle", "Unpickler"),
        ("marshal", "load"),
        ("marshal", "loads"),
    }
)
SHELL_CALLS = frozenset(
    {
        ("os", "system"),
        ("os", "popen"),
        ("asyncio", "create_subprocess_shell"),
        ("subprocess", "getoutput"),
        ("subprocess", "getstatusoutput"),
    }
)
WATCHED_MODULES = frozenset(module for module, _ in UNSAFE_CALLS | SHELL_CALLS)


def _text() -> str:
    """Return the threat model document."""
    return DOCUMENT.read_text(encoding="utf-8")


def _resolve(name: str) -> Path:
    """Return the path a name in the document refers to."""
    if name.startswith(ROOT_PREFIXES):
        return ROOT / name
    return PACKAGE / name


def test_the_document_has_its_sections_in_order() -> None:
    text = _text()
    positions = [text.index(section) for section in SECTIONS]
    assert positions == sorted(positions)


def test_every_named_module_exists() -> None:
    names = sorted(set(NAMED_PATH.findall(_text())))
    assert len(names) >= 40
    assert "Dockerfile" in names and "docker/Dockerfile.queuewaves" in names
    missing = [name for name in names if not _resolve(name).is_file()]
    assert missing == []


def test_every_threat_has_an_identifier_a_rule_and_a_place() -> None:
    rows = re.findall(r"^\| (T-\d+) \| (.+?) \| (.+?) \| (.+?) \|$", _text(), re.M)
    identifiers = [row[0] for row in rows]
    assert identifiers == [f"T-{number}" for number in range(1, len(rows) + 1)]
    assert len(rows) >= 16
    for _, threat, rule, place in rows:
        assert threat.strip() and rule.strip()
        assert NAMED_PATH.search(place), place


def _is_false(node: ast.expr | None) -> bool:
    """Return whether a keyword value is the literal ``False``."""
    return isinstance(node, ast.Constant) and node.value is False


def _dangerous_calls(source: str, label: str) -> tuple[list[str], list[str]]:
    """Return the unsafe-loader and the shell-execution calls of one module.

    The module is parsed, so a string or a comment that merely mentions a
    name is never a call, and a call cannot hide behind spacing, an alias or
    a ``from`` import.
    """
    tree = ast.parse(source, filename=label)
    module_alias: dict[str, str] = {}
    member_alias: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in WATCHED_MODULES or alias.name == "numpy":
                    module_alias[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for alias in node.names:
                member_alias[alias.asname or alias.name] = (node.module, alias.name)
    unsafe: list[str] = []
    shell: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        pair: tuple[str, str] | None = None
        if isinstance(func, ast.Name):
            if func.id in {"eval", "exec"} and func.id not in member_alias:
                unsafe.append(f"{label}:{node.lineno}:{func.id}")
            pair = member_alias.get(func.id)
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            pair = (module_alias.get(func.value.id, func.value.id), func.attr)
        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        if pair is not None:
            if pair in UNSAFE_CALLS:
                unsafe.append(f"{label}:{node.lineno}:{pair[0]}.{pair[1]}")
            if pair in SHELL_CALLS:
                shell.append(f"{label}:{node.lineno}:{pair[0]}.{pair[1]}")
            if pair == ("numpy", "load") and not _is_false(
                keywords.get("allow_pickle")
            ):
                unsafe.append(f"{label}:{node.lineno}:numpy.load may unpickle")
        if "shell" in keywords and not _is_false(keywords["shell"]):
            shell.append(f"{label}:{node.lineno}:shell keyword is not False")
    return unsafe, shell


def _package_scan() -> tuple[list[str], list[str]]:
    """Scan every module of the package."""
    unsafe: list[str] = []
    shell: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        found = _dangerous_calls(
            path.read_text(encoding="utf-8"), path.relative_to(ROOT).as_posix()
        )
        unsafe.extend(found[0])
        shell.extend(found[1])
    return unsafe, shell


def _source(relative: str) -> str:
    """Return the text of one package module."""
    return (PACKAGE / relative).read_text(encoding="utf-8")


def test_the_package_has_no_unsafe_loader_or_dynamic_evaluation() -> None:
    """T-1 claims no unsafe YAML load, eval, exec, pickle or marshal call."""
    assert _package_scan()[0] == []


def test_no_command_is_started_through_a_shell() -> None:
    """The residual-risk section claims commands are started without a shell."""
    assert _package_scan()[1] == []


@pytest.mark.parametrize(
    ("source", "kind"),
    [
        ('import yaml\nx = yaml.load(raw) or fail("bad load")\n', "unsafe"),
        ("import yaml\nx = yaml.load (raw)\n", "unsafe"),
        ("import yaml as y\nx = y.full_load(raw)\n", "unsafe"),
        ("from yaml import unsafe_load\nx = unsafe_load(raw)\n", "unsafe"),
        ("from pickle import loads as decode\nx = decode(raw)\n", "unsafe"),
        ("import pickle\nx = pickle.Unpickler(stream).load()\n", "unsafe"),
        ("import marshal\nx = marshal.loads(raw)\n", "unsafe"),
        ('x = eval(text)  # "eval"\n', "unsafe"),
        ("exec(code)\n", "unsafe"),
        ("import numpy as np\nx = np.load(path)\n", "unsafe"),
        ("import numpy as np\nx = np.load(path, allow_pickle=flag)\n", "unsafe"),
        ("import subprocess\nsubprocess.run(cmd, shell = True)\n", "shell"),
        ("import subprocess\nsubprocess.run(cmd, shell=flag)\n", "shell"),
        ("import os\nos.system(cmd)\n", "shell"),
        ("from os import popen\npopen(cmd)\n", "shell"),
        ("import asyncio\nasyncio.create_subprocess_shell(cmd)\n", "shell"),
    ],
)
def test_the_scan_catches_each_dangerous_form(source: str, kind: str) -> None:
    unsafe, shell = _dangerous_calls(source, "sample.py")
    assert (unsafe if kind == "unsafe" else shell) != []


@pytest.mark.parametrize(
    "source",
    [
        'message = "never call eval( or yaml.load( or shell=True here"\n',
        "import yaml\nx = yaml.safe_load(raw)\n",
        "import numpy as np\nx = np.load(path, allow_pickle=False)\n",
        "import subprocess\nsubprocess.run(cmd, shell=False)\n",
        "model.eval()\n",
    ],
)
def test_the_scan_accepts_safe_forms(source: str) -> None:
    assert _dangerous_calls(source, "sample.py") == ([], [])


def test_plugin_runtime_loading_and_execution_are_off_by_default() -> None:
    """T-10 claims plugin runtime loading needs an explicit policy."""
    assert PluginRuntimeLoadPolicy().loading_permitted is False
    execution = PluginRuntimeExecutionPolicy()
    assert execution.loading_permitted is False
    assert execution.execution_permitted is False


def test_services_default_to_the_loopback_address() -> None:
    """T-7 claims the servers, the stream and the mesh node bind to loopback."""
    assert '"--host", default="127.0.0.1"' in _source("runtime/cli/serve.py")
    for module in (
        "apps/queuewaves/server.py",
        "apps/queuewaves/config.py",
        "visualization/streamer.py",
        "adapters/gaian_mesh_bridge.py",
    ):
        assert 'host: str = "127.0.0.1"' in _source(module), module


def test_the_container_images_listen_on_all_interfaces_as_disclosed() -> None:
    """The residual risks say both images bind to every interface."""
    for name in ("Dockerfile", "docker/Dockerfile.queuewaves"):
        image = (ROOT / name).read_text(encoding="utf-8")
        assert '"--host", "0.0.0.0"' in image, name
        assert "SPO_ENV" not in image, name
    assert "\nUSER " in (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "\nUSER " not in (ROOT / "docker" / "Dockerfile.queuewaves").read_text(
        encoding="utf-8"
    )


def test_production_authentication_covers_what_the_document_says() -> None:
    """T-6 and the residual risks state which routes carry the key check."""
    for module in (
        "runtime/server.py",
        "apps/queuewaves/server.py",
        "runtime/server_grpc.py",
    ):
        assert "hmac.compare_digest(" in _source(module), module
    assert "def is_production_mode(" in _source("runtime/network_security.py")

    server = _source("runtime/server.py")
    routes = re.findall(r"@app\.(get|post|websocket)\((.+)\)\n", server)
    guarded = {
        (verb, args.split('"')[1]) for verb, args in routes if "_require_auth" in args
    }
    assert guarded == {("post", "/api/step"), ("post", "/api/reset")}
    assert {verb for verb, _ in routes} == {"get", "post", "websocket"}
    assert all(verb != "post" or "_require_auth" in args for verb, args in routes)

    queuewaves = _source("apps/queuewaves/server.py")
    api_routes = re.findall(
        r"@app\.(?:get|post)\(\s*\"(/api/v1/[^\"]+)\"([^)]*\)?[^)]*)\)", queuewaves
    )
    assert len(api_routes) >= 8
    assert all("_require_network_access" in rest for _, rest in api_routes)

    grpc = _source("runtime/server_grpc.py")
    calls = re.findall(r"    def ([A-Z]\w+)\(self, request: Any, context: Any\)", grpc)
    assert len(calls) >= 5
    assert grpc.count("self._authorise(context)") == len(calls)


def test_outbound_openers_carry_no_file_ftp_or_data_handler() -> None:
    """T-8 claims the openers speak HTTP and HTTPS only."""
    refused = (
        urllib.request.FileHandler,
        urllib.request.FTPHandler,
        urllib.request.DataHandler,
    )
    for https_only in (False, True):
        handlers = vars(http_opener(https_only=https_only))["handlers"]
        assert isinstance(handlers, list) and handlers
        assert not any(isinstance(handler, refused) for handler in handlers)
        plain = [
            handler
            for handler in handlers
            if type(handler) is urllib.request.HTTPHandler
        ]
        assert bool(plain) is not https_only


def test_modbus_tls_always_verifies_the_server() -> None:
    """T-9 claims certificate and host-name verification are always on."""
    modbus = _source("adapters/modbus_tls.py")
    assert "ctx.check_hostname = True" in modbus
    assert "ctx.verify_mode = ssl.CERT_REQUIRED" in modbus
    assert "check_hostname = False" not in modbus
    assert "CERT_NONE" not in modbus


def test_stored_file_readers_behave_as_the_document_says() -> None:
    """Entry points: receipts are bounded; checkpoints verify version 2 only."""
    for module in (
        "adapters/quantum_import_receipt.py",
        "adapters/quantum_program_receipt.py",
    ):
        receipt = _source(module)
        assert "RECEIPT_MAX_BYTES = " in receipt, module
        assert "_too_deep(" in receipt, module
    checkpoint = _source("nn/supervisor/checkpoint.py")
    assert "_SUPPORTED_SCHEMA_VERSIONS = (1, 2)" in checkpoint
    assert 'if metadata["schema_version"] >= 2:' in checkpoint
    assert "MAX_BYTES" not in _source("artifacts/qpu_data.py")


def test_the_security_payload_check_runs_only_on_request() -> None:
    """Entry points: the executable-payload check is not part of every load."""
    callers = [
        path.relative_to(PACKAGE).as_posix()
        for path in sorted(PACKAGE.rglob("*.py"))
        if "validate_binding_spec_security(" in path.read_text(encoding="utf-8")
    ]
    assert callers == ["binding/validator.py", "runtime/cli/binding.py"]


def test_the_document_is_linked_from_the_policy_and_the_site() -> None:
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    navigation = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    insights = (ROOT / "SECURITY-INSIGHTS.yml").read_text(encoding="utf-8")
    assert "(docs/THREAT_MODEL.md)" in security
    assert '"Threat Model": THREAT_MODEL.md' in navigation
    assert "docs/THREAT_MODEL.md" in insights
