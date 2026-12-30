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
from scpn_phase_orchestrator.apps.queuewaves.config import ServerConfig, load_config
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
        "yaml.load",
        "yaml.load_all",
        "yaml.unsafe_load",
        "yaml.unsafe_load_all",
        "yaml.full_load",
        "yaml.full_load_all",
        "pickle.load",
        "pickle.loads",
        "pickle.Unpickler",
        "_pickle.load",
        "_pickle.loads",
        "_pickle.Unpickler",
        "marshal.load",
        "marshal.loads",
        "shelve.open",
        "builtins.eval",
        "builtins.exec",
        "builtins.__import__",
        "torch.jit.load",
    }
)
SHELL_CALLS = frozenset(
    {
        "os.system",
        "os.popen",
        "asyncio.create_subprocess_shell",
        "subprocess.getoutput",
        "subprocess.getstatusoutput",
    }
)
PROCESS_CALLS = frozenset(
    {
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
    }
)
UNSAFE_BUILTINS = frozenset({"eval", "exec", "__import__"})
SHELL_POSITION = 8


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


def _is_literal(node: ast.expr | None, value: bool) -> bool:
    """Return whether a keyword value is the given boolean literal."""
    return isinstance(node, ast.Constant) and node.value is value


def _dotted(node: ast.expr) -> str | None:
    """Return ``a.b.c`` for a chain of attribute accesses on a name."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(node.id)
    return ".".join(reversed(parts))


def _aliases(tree: ast.AST) -> dict[str, str]:
    """Map each imported local name to the dotted name it stands for."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                names[local] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def _resolved(func: ast.expr, names: dict[str, str]) -> str | None:
    """Return the dotted name a call target stands for, after import aliases."""
    dotted = _dotted(func)
    if dotted is None:
        return None
    head, _, rest = dotted.partition(".")
    full = names.get(head, head)
    return f"{full}.{rest}" if rest else full


def _dangerous_calls(source: str, label: str) -> tuple[list[str], list[str]]:
    """Return the unsafe-loader and the shell-execution calls of one module.

    The module is parsed, so a string or a comment that merely mentions a name
    is never a call, and a call cannot hide behind spacing, an alias, a
    ``from`` import or a chain of attributes.
    """
    tree = ast.parse(source, filename=label)
    names = _aliases(tree)
    unsafe: list[str] = []
    shell: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = _resolved(node.func, names)
        if target is None:
            continue
        where = f"{label}:{node.lineno}"
        keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg is not None}
        unpacked = any(kw.arg is None for kw in node.keywords)
        if target in UNSAFE_BUILTINS or target in UNSAFE_CALLS:
            unsafe.append(f"{where}:{target}")
        if target in SHELL_CALLS:
            shell.append(f"{where}:{target}")
        if re.fullmatch(r"numpy(\.\w+)*\.load", target) and not _is_literal(
            keywords.get("allow_pickle"), False
        ):
            unsafe.append(f"{where}:{target} may unpickle")
        if target == "torch.load" and not _is_literal(
            keywords.get("weights_only"), True
        ):
            unsafe.append(f"{where}:torch.load may unpickle")
        if target in PROCESS_CALLS:
            if node.args and isinstance(node.args[0], ast.Constant | ast.JoinedStr):
                shell.append(f"{where}:command given as one string")
            if unpacked or any(isinstance(arg, ast.Starred) for arg in node.args):
                shell.append(f"{where}:arguments unpacked, shell cannot be read")
            if len(node.args) > SHELL_POSITION:
                shell.append(f"{where}:shell given by position")
        if "shell" in keywords and not _is_literal(keywords["shell"], False):
            shell.append(f"{where}:shell keyword is not False")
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
        ("import torch\nx = torch.load(path)\n", "unsafe"),
        ("import torch\nx = torch.jit.load(path)\n", "unsafe"),
        ("import numpy as np\nx = np.lib.npyio.load(path)\n", "unsafe"),
        ("import builtins\nx = builtins.eval(text)\n", "unsafe"),
        ("from builtins import eval\nx = eval(text)\n", "unsafe"),
        ("from builtins import exec as run\nrun(code)\n", "unsafe"),
        ("module = __import__(name)\n", "unsafe"),
        ("import _pickle\nx = _pickle.loads(raw)\n", "unsafe"),
        ("import shelve\ndb = shelve.open(path)\n", "unsafe"),
        ("import yaml\nx = list(yaml.full_load_all(raw))\n", "unsafe"),
        ("import subprocess\nsubprocess.run(cmd, shell = True)\n", "shell"),
        ("import subprocess\nsubprocess.run(cmd, shell=flag)\n", "shell"),
        ("import os\nos.system(cmd)\n", "shell"),
        ("from os import popen\npopen(cmd)\n", "shell"),
        ("import asyncio\nasyncio.create_subprocess_shell(cmd)\n", "shell"),
        ('import subprocess\nsubprocess.run("ls -l")\n', "shell"),
        ('import subprocess\nsubprocess.check_output(f"tool {name}")\n', "shell"),
        ("import os.path\nos.system(cmd)\n", "shell"),
        ("import subprocess\nsubprocess.run(cmd, **options)\n", "shell"),
        ("import subprocess\nsubprocess.run(*arguments)\n", "shell"),
        (
            "import subprocess as sp\n"
            "sp.Popen(cmd, -1, None, None, None, None, None, True, True)\n",
            "shell",
        ),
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
        "import yaml\nx = list(yaml.safe_load_all(raw))\n",
        "import torch\nx = torch.load(stream, weights_only=True)\n",
        "import importlib\nmodule = importlib.import_module(name)\n",
        'import subprocess\nsubprocess.run(["tool", *extra], timeout=5, check=True)\n',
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
        "apps/queuewaves/config.py",
        "visualization/streamer.py",
        "adapters/gaian_mesh_bridge.py",
    ):
        assert 'host: str = "127.0.0.1"' in _source(module), module
    assert ServerConfig().host == "127.0.0.1"
    queuewaves = _source("apps/queuewaves/server.py")
    assert "host=cfg.server.host if host is None else host," in queuewaves


def test_the_container_images_listen_on_all_interfaces_as_disclosed() -> None:
    """The residual risks say both images bind to every interface."""
    for name in ("Dockerfile", "docker/Dockerfile.queuewaves"):
        image = (ROOT / name).read_text(encoding="utf-8")
        assert '"--host", "0.0.0.0"' in image, name
        assert "SPO_ENV" not in image, name
    # The QueueWaves image serves a file that names no mode, so it needs a key.
    image = (ROOT / "docker/Dockerfile.queuewaves").read_text(encoding="utf-8")
    assert "COPY examples/queuewaves.yaml /app/config.yaml" in image
    example = load_config(ROOT / "examples" / "queuewaves.yaml")
    assert example.security.mode == "production"


def test_both_container_images_run_as_an_unprivileged_user() -> None:
    """The last ``USER`` of each image names a user other than root."""
    for name in ("Dockerfile", "docker/Dockerfile.queuewaves"):
        lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        users = [line.split()[1] for line in lines if line.startswith("USER ")]
        assert users, name
        user = users[-1].split(":")[0]
        assert user not in {"root", "0"}, name


def test_production_authentication_covers_what_the_document_says() -> None:
    """T-6 and the residual risks state which routes carry the key check."""
    for module in ("runtime/http_access.py", "apps/queuewaves/server.py"):
        assert "http_api_key_matches(" in _source(module), module
    for module in ("runtime/network_security.py", "runtime/server_grpc.py"):
        assert "hmac.compare_digest(" in _source(module), module
    assert "def is_production_mode(" in _source("runtime/network_security.py")

    server = _source("runtime/server.py")
    routes = re.findall(r"@app\.(get|post|websocket)\((.+)\)\n", server)
    limited = {
        (verb, args.split('"')[1])
        for verb, args in routes
        if "_require_allowance" in args
    }
    assert limited == {("post", "/api/step"), ("post", "/api/reset")}
    assert "async with access.stream(websocket) as opened:" in server
    assert "self._streams >= self._max_streams" in _source("runtime/http_access.py")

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
    """Entry points: receipts are bounded; version 1 checkpoints need consent."""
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
    assert 'if metadata["schema_version"] == 1 and not accept_unverified_v1:' in (
        checkpoint
    )
    qpu = _source("artifacts/qpu_data.py")
    assert "QPU_DATA_MAX_BYTES = " in qpu
    assert "handle.read(QPU_DATA_MAX_BYTES + 1)" in qpu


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
