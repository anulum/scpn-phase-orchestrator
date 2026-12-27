# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — tests of JSON text from outside the process

"""Every JSON reader refuses a hostile text with the error it documents.

Two kinds of text follow the JSON grammar and still make a reader raise something
other than its own error: deep nesting and an integer too large for a float. The
first half tests the shared decoder. The second half sends both kinds through
the readers' public functions and commands, and checks that no reader in ``src``
calls the standard decoder without handling them.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from hypothesis import given, settings
from hypothesis import strategies as st

from scpn_phase_orchestrator._json_input import (
    MAX_INTEGER_DIGITS,
    MAX_NESTING,
    decode_json,
)
from scpn_phase_orchestrator.adapters.neurocore_decoded import (
    DecodedCaptureError,
    read_decoded_capture,
)
from scpn_phase_orchestrator.artifacts.qpu_data import QPUDataArtifact
from scpn_phase_orchestrator.assurance.dsse import DsseEnvelope, DsseSignature
from scpn_phase_orchestrator.autotune.binding_proposal import (
    propose_binding_from_event_log,
    propose_binding_from_graph,
)
from scpn_phase_orchestrator.binding.loader import BindingLoadError, load_binding_spec
from scpn_phase_orchestrator.evaluation.detector_meta_analysis import extract_evidence
from scpn_phase_orchestrator.meta.transfer import CrossDomainMetaTransfer
from scpn_phase_orchestrator.monitor._sealed_record import load_sealed_json
from scpn_phase_orchestrator.reactor_semantics.control_intent import (
    control_intent_from_bytes,
)
from scpn_phase_orchestrator.reactor_semantics.coupled_transport import (
    coupled_transport_handoff_from_fusion_bytes,
)
from scpn_phase_orchestrator.reactor_semantics.handoff import (
    canonicalize_source_envelope,
    handoff_from_json,
)
from scpn_phase_orchestrator.reactor_semantics.mif_merge_compression import (
    mif_merge_compression_handoff_from_bytes,
    mif_merge_compression_handoff_from_mif_bytes,
)
from scpn_phase_orchestrator.reactor_semantics.regime_assessment import (
    regime_assessment_from_bytes,
)
from scpn_phase_orchestrator.reactor_semantics.serialization import contract_from_json
from scpn_phase_orchestrator.runtime.audit_pqc import read_audit_chain_tip
from scpn_phase_orchestrator.runtime.cli import main
from scpn_phase_orchestrator.runtime.distributed.sync import PhaseSyncMessage
from scpn_phase_orchestrator.runtime.replay import ReplayEngine
from scpn_phase_orchestrator.supervisor.hierarchy.sync import (
    load_hierarchy_sync_envelope,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src" / "scpn_phase_orchestrator"

LONG_INTEGER = "1" * (MAX_INTEGER_DIGITS + 1)


def _nested(levels: int, inside: str = "") -> str:
    """Return arrays and objects in turn, ``levels`` deep around ``inside``."""
    pairs = [("[", "]") if level % 2 else ('{"a":', "}") for level in range(levels)]
    if levels % 2 and not inside:
        inside = "0"
    opened = "".join(start for start, _ in pairs)
    return opened + inside + "".join(end for _, end in reversed(pairs))


HOSTILE = {
    "nested": _nested(4000, "0"),
    "just too deep": _nested(MAX_NESTING + 1, "0"),
    "long integer": f'{{"a": {LONG_INTEGER}}}',
    "long negative integer": f"[-{LONG_INTEGER}]",
    "power of ten": "1" + "0" * MAX_INTEGER_DIGITS,
    "integer past the digit limit": "1" * 5000,
}


# ── the shared decoder ───────────────────────────────────────────────


VALID = {
    "mixed": '{"a": [1, -2, 3.5, true, null, "x"], "b": {}}',
    "string": '"text"',
    "empty array": "[]",
    "number": " 7 ",
    "wide": "[" + ", ".join(["[1]"] * 500) + "]",
    "longest integer": "9" * MAX_INTEGER_DIGITS,
    "longest negative integer": f"[-{'9' * MAX_INTEGER_DIGITS}, 1]",
    "digits of a fraction": f"[0.{'3' * 400}, 1]",
    "longest integers beside a long fraction": (
        f"[{'9' * MAX_INTEGER_DIGITS}, -{'9' * MAX_INTEGER_DIGITS}, 0.{'3' * 400}]"
    ),
    "digits in a string": f'["{"7" * 400}", 1]',
    "deepest": _nested(MAX_NESTING, "0"),
    "brackets in strings": json.dumps(["[" * 300, "{" * 300, '\\"[' * 300]),
    "brackets after an escape": json.dumps("\n" + "[" * 300),
    "deepest nine times": "[" + ", ".join([_nested(99, "0")] * 9) + "]",
}


@pytest.mark.parametrize("text", list(VALID.values()), ids=list(VALID))
def test_a_valid_text_has_the_value_of_the_standard_decoder(text: str) -> None:
    """Values equal ``json.loads``; brackets inside strings are not nesting."""
    assert decode_json(text) == json.loads(text)
    for encoding in ("utf-8", "utf-8-sig", "utf-16", "utf-32"):
        assert decode_json(text.encode(encoding)) == json.loads(text)


def test_an_accepted_integer_is_a_finite_float() -> None:
    """A reader may convert any integer it receives."""
    assert MAX_INTEGER_DIGITS == 308
    for sign in ("", "-"):
        assert math.isfinite(float(decode_json(sign + "9" * 308)))


def test_the_limit_is_one_hundred_levels() -> None:
    """The documented number holds on every Python version."""
    assert MAX_NESTING == 100
    decode_json("[" * 100 + "]" * 100)
    with pytest.raises(json.JSONDecodeError, match="deeper than 100 levels"):
        decode_json("[" * 101 + "]" * 101)


def test_bytes_are_decoded_as_the_standard_decoder_does() -> None:
    """An encoded lone surrogate reaches the caller, which decides about it."""
    data = b'["\xed\xa0\x80"]'
    assert decode_json(data) == json.loads(data) == ["\ud800"]


@pytest.mark.parametrize("text", list(HOSTILE.values()), ids=list(HOSTILE))
def test_a_hostile_text_is_a_decode_error(text: str) -> None:
    """Nesting past the limit and a too long integer are ``JSONDecodeError``."""
    with pytest.raises(
        json.JSONDecodeError, match="Nesting is deeper|more than 308 digits"
    ):
        decode_json(text)
    with pytest.raises(json.JSONDecodeError):
        decode_json(text.encode())


def test_closing_brackets_in_a_string_do_not_hide_nesting() -> None:
    """A string of closing brackets at each level leaves the depth as it is."""
    level = '["]]", '
    text = level * (MAX_NESTING + 1) + "0" + "]" * (MAX_NESTING + 1)
    json.loads(text)
    with pytest.raises(json.JSONDecodeError, match="Nesting is deeper"):
        decode_json(text)


@pytest.mark.parametrize(
    "text",
    ["", "{", "[1,]", "[" * (MAX_NESTING + 1) + '"' + '\\"' * 30_000 + "\\"],
    ids=["empty", "open", "comma", "unterminated string"],
)
def test_a_malformed_text_stays_a_decode_error(text: str) -> None:
    """The refusal is one error, not an error raised while handling another."""
    with pytest.raises(json.JSONDecodeError) as caught:
        decode_json(text)
    assert not isinstance(caught.value.__context__, ValueError)


JSON_VALUES = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(),
    lambda members: st.lists(members) | st.dictionaries(st.text(), members),
    max_leaves=20,
)


def _depth(value: object) -> int:
    """Return how many arrays and objects enclose a value's deepest member."""
    if isinstance(value, dict):
        value = list(value.values())
    if not isinstance(value, list):
        return 0
    return 1 + max(map(_depth, value), default=0)


@settings(max_examples=200, deadline=None)
@given(
    value=JSON_VALUES,
    around=st.integers(MAX_NESTING - 8, MAX_NESTING + 2),
    digits=st.integers(MAX_INTEGER_DIGITS - 4, MAX_INTEGER_DIGITS + 2),
    sign=st.sampled_from(["", "-"]),
)
def test_only_depth_and_digits_decide_whether_json_is_refused(
    value: object, around: int, digits: int, sign: str
) -> None:
    """The refused texts are those whose decoded value exceeds a limit."""
    members = f"{json.dumps(value)}, {sign}{'7' * digits}"
    text = "[" * around + members + "]" * around
    if around + _depth(value) > MAX_NESTING or digits > MAX_INTEGER_DIGITS:
        with pytest.raises(json.JSONDecodeError):
            decode_json(text)
    else:
        assert decode_json(text) == json.loads(text)


@settings(max_examples=500, deadline=None)
@given(text=st.text(alphabet='[]{}",:\\ 0179.-+eEtrun', max_size=60))
def test_a_short_text_has_the_result_of_the_standard_decoder(text: str) -> None:
    """Below both limits every text gives the same value or the same error type."""
    try:
        expected = json.loads(text)
    except json.JSONDecodeError:
        with pytest.raises(json.JSONDecodeError):
            decode_json(text)
    else:
        assert decode_json(text) == expected


def _refuse(value: object) -> Any:
    """Refuse any value, as a caller's hook does."""
    raise ValueError(f"the hook refused {value!r}")


def test_a_hook_keeps_its_own_error() -> None:
    """Hooks run, and what they raise is not turned into a decode error."""
    assert decode_json('{"a": 1}', object_pairs_hook=list) == [("a", 1)]
    assert decode_json("[NaN]", parse_constant=str) == ["NaN"]
    for text, hook in (
        ('{"a": 1}', {"object_pairs_hook": _refuse}),
        ("[NaN]", {"parse_constant": _refuse}),
        (f'[{{"a": 1}}, {LONG_INTEGER}]', {"object_pairs_hook": _refuse}),
        (f"[NaN, {LONG_INTEGER}]", {"parse_constant": _refuse}),
    ):
        with pytest.raises(ValueError, match="the hook refused") as caught:
            decode_json(text, **hook)
        assert not isinstance(caught.value, json.JSONDecodeError)
    for text, hook in (
        (f'[{LONG_INTEGER}, {{"a": 1}}]', {"object_pairs_hook": _refuse}),
        (f"[{LONG_INTEGER}, NaN]", {"parse_constant": _refuse}),
    ):
        with pytest.raises(json.JSONDecodeError, match="more than 308 digits"):
            decode_json(text, **hook)


def test_a_caller_may_convert_the_integers_itself() -> None:
    """``parse_int`` replaces the limit on digits, not the limit on nesting."""
    text = f'{{"a": {LONG_INTEGER}, "b": [-7, 0.5]}}'
    for convert in (int, str):
        expected = json.loads(text, parse_int=convert)
        assert decode_json(text, parse_int=convert) == expected
    assert decode_json(text, parse_int=int)["a"] == int(LONG_INTEGER)
    with pytest.raises(ValueError, match="the hook refused"):
        decode_json("[1]", parse_int=_refuse)
    with pytest.raises(json.JSONDecodeError, match="Nesting is deeper"):
        decode_json(_nested(MAX_NESTING + 1, "0"), parse_int=int)


def test_undecodable_bytes_keep_their_error() -> None:
    """Bytes that are not text raise ``UnicodeDecodeError`` as before."""
    with pytest.raises(UnicodeDecodeError):
        decode_json(b'"\xff"')


# ── the readers ──────────────────────────────────────────────────────


def _sha256(text: str) -> str:
    """Return the digest a reader wants beside the bytes."""
    return hashlib.sha256(text.encode()).hexdigest()


def _file(directory: Path, text: str, name: str = "input.json") -> Path:
    """Write the text as a UTF-8 file."""
    path = directory / name
    path.write_bytes(text.encode())
    return path


READERS: dict[str, tuple[Callable[[str, Path], object], type[Exception]]] = {
    "decoded capture": (
        lambda text, _: read_decoded_capture(text.encode(), b"\0\0", b"\0"),
        DecodedCaptureError,
    ),
    "QPU data": (lambda text, _: QPUDataArtifact.from_json(text), ValueError),
    "DSSE statement": (
        lambda text, _: DsseEnvelope(
            payload_b64=base64.b64encode(text.encode()).decode(),
            payload_type="application/vnd.in-toto+json",
            signatures=(DsseSignature("k", "ML-DSA-65", "AA=="),),
        ).statement(),
        ValueError,
    ),
    "event log": (
        lambda text, _: propose_binding_from_event_log(text, project_name="p"),
        ValueError,
    ),
    "graph": (
        lambda text, _: propose_binding_from_graph(text, project_name="p"),
        ValueError,
    ),
    "binding": (
        lambda text, path: load_binding_spec(_file(path, text)),
        BindingLoadError,
    ),
    "detector evidence": (
        lambda text, path: extract_evidence(_file(path, text)),
        ValueError,
    ),
    "sealed record": (
        lambda text, path: load_sealed_json(_file(path, text)),
        ValueError,
    ),
    "meta package": (
        lambda text, _: CrossDomainMetaTransfer.from_json_package(text),
        ValueError,
    ),
    "phase sync": (lambda text, _: PhaseSyncMessage.from_wire(text), ValueError),
    "hierarchy sync": (lambda text, _: load_hierarchy_sync_envelope(text), ValueError),
    "audit replay": (
        lambda text, path: ReplayEngine(_file(path, text, "log.jsonl")).load(),
        ValueError,
    ),
    "audit chain tip": (
        lambda text, path: read_audit_chain_tip(_file(path, text, "log.jsonl")),
        ValueError,
    ),
    "control intent": (
        lambda text, _: control_intent_from_bytes(text.encode()),
        ValueError,
    ),
    "coupled transport": (
        lambda text, _: coupled_transport_handoff_from_fusion_bytes(
            text.encode(), expected_sha256=_sha256(text)
        ),
        ValueError,
    ),
    "handoff": (lambda text, _: handoff_from_json(text), ValueError),
    "source envelope": (lambda text, _: canonicalize_source_envelope(text), ValueError),
    "MIF handoff": (
        lambda text, _: mif_merge_compression_handoff_from_bytes(text.encode()),
        ValueError,
    ),
    "MIF source": (
        lambda text, _: mif_merge_compression_handoff_from_mif_bytes(
            text.encode(), expected_sha256=_sha256(text)
        ),
        ValueError,
    ),
    "regime assessment": (
        lambda text, _: regime_assessment_from_bytes(text.encode()),
        ValueError,
    ),
    "contract": (lambda text, _: contract_from_json(text), ValueError),
}


@pytest.mark.parametrize("text", list(HOSTILE.values()), ids=list(HOSTILE))
@pytest.mark.parametrize("reader", list(READERS))
def test_a_reader_refuses_a_hostile_text_with_its_own_error(
    reader: str, text: str, tmp_path: Path
) -> None:
    """The documented exception type arrives, and no other."""
    read, error = READERS[reader]
    with pytest.raises(error):
        read(text, tmp_path)


@pytest.mark.parametrize("text", ["{", *HOSTILE.values()], ids=["malformed", *HOSTILE])
@pytest.mark.parametrize(
    "arguments",
    [
        ["assurance-case", "--system", "s", "--evidence-file"],
        ["assurance-case", "--system", "s", "--run-result"],
        ["assurance-case", "--system", "s", "--formal-package"],
        ["assurance-case", "--system", "s", "--twin-confidence-file"],
        ["audit-detector"],
        ["evolutionary-petri-mutation"],
        ["provenance-attest"],
        ["provenance-verify"],
        ["supervisor-candidate"],
    ],
    ids=lambda arguments: " ".join(arguments[:1] + arguments[3:]),
)
def test_a_command_reports_a_hostile_file_without_a_traceback(
    arguments: list[str], text: str, tmp_path: Path
) -> None:
    """The command ends with a message for the operator, not with an exception."""
    result = CliRunner().invoke(main, [*arguments, str(_file(tmp_path, text))])
    assert result.exit_code != 0
    assert isinstance(result.exception, SystemExit)
    reasons = (
        "JSON",
        "Nesting is deeper",
        "more than 308 digits",
        "Expecting property",
    )
    assert any(reason in result.output for reason in reasons)


@pytest.mark.parametrize("tail", ["[1]", "1", '"text"', "null", "{}", '{"_hash": 1}'])
def test_an_audit_tail_without_a_chain_tip_is_refused(
    tail: str, tmp_path: Path
) -> None:
    """A last line that is not an object is refused like one without a hash."""
    with pytest.raises(ValueError, match="carries no '_hash' chain tip"):
        read_audit_chain_tip(_file(tmp_path, tail + "\n", "log.jsonl"))


# ── every call in the source ─────────────────────────────────────────

OWN_TEXT = {
    "adapters/quantum_target_receipt.py:_schema_validator": "schema in the package",
    "monitor/self_model_examples.py:_canonicalise_json_evidence": "just encoded here",
    "reactor_semantics/atlas_ingress.py:to_record": "canonical text it checked",
    "reactor_semantics/atlas_ingress.py:_atlas_validator": "schema in the package",
    "reactor_semantics/producer_registry.py:reactor_producer_registry_from_bytes": (
        "bytes equal to the package's own"
    ),
    "runtime/audit_stream.py:with_text_keys": "just encoded here",
    "runtime/cli/quickstart.py:_run_evidence_quickstart": "record in the package",
    "runtime/cli/quickstart.py:_run_auditor_quickstart": "scores in the package",
    "studio/evidence_bundles.py:artifact": "canonical bytes it checked",
    "supervisor/byzantine.py:_json_round_trip": "just encoded here",
    "supervisor/federated.py:_stable_hash": "just encoded here",
}
"""Calls of ``json.loads`` whose text the package itself wrote, with the reason."""


def _unguarded_calls(path: Path) -> list[str]:
    """Return the functions that call ``json.loads`` with no ``RecursionError`` branch.

    A call also counts as guarded in the shared decoder, which limits the depth.
    """
    found: list[str] = []

    def visit(node: ast.AST, function: str, guarded: bool) -> None:
        """Record the unguarded calls in a node inside ``function``."""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function, guarded = node.name, False
        if (
            isinstance(node, ast.Call)
            and not guarded
            and ast.unparse(node.func) in {"json.loads", "json.load"}
        ):
            found.append(function)
        for name, value in ast.iter_fields(node):
            children = value if isinstance(value, list) else [value]
            handles = (
                isinstance(node, ast.Try)
                and name == "body"
                and any(
                    "RecursionError" in ast.unparse(handler.type)
                    for handler in node.handlers
                    if handler.type is not None
                )
            )
            for child in children:
                if isinstance(child, ast.AST):
                    visit(child, function, guarded or handles)

    visit(ast.parse(path.read_text("utf-8")), "<module>", False)
    return found


def test_only_the_packages_own_text_uses_the_standard_decoder() -> None:
    """A new reader must use ``decode_json`` or handle ``RecursionError`` itself."""
    calls = {
        f"{path.relative_to(SOURCE).as_posix()}:{function}"
        for path in sorted(SOURCE.rglob("*.py"))
        if path.name != "_json_input.py"
        for function in _unguarded_calls(path)
    }
    assert calls == set(OWN_TEXT)
