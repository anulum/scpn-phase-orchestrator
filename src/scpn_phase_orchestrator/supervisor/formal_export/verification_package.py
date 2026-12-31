# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Formal verification package assembly

"""Verification package assembly: safety properties, checker commands, artifacts."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from scpn_phase_orchestrator.exceptions import PolicyError

from ._shared import PrismExport, TLAExport

_PACKAGE_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")


_SUPPORTED_CHECKERS = {"prism", "tlc", "spin", "smt"}


_SUPPORTED_TEXT_ARTIFACT_TYPES = {"promela", "smt2"}


@dataclass(frozen=True)
class FormalTextArtifact:
    """Reviewed external proof artefact text for package manifests.

    This object lets operators add already-reviewed Promela or SMT-LIB artefacts
    to the same deterministic package contract as generated PRISM/TLA exports.
    It records text only; it does not generate, write, or execute external
    checker inputs.
    """

    artifact_type: str
    text: str

    def __post_init__(self) -> None:
        if self.artifact_type not in _SUPPORTED_TEXT_ARTIFACT_TYPES:
            raise PolicyError("formal text artifact type must be 'promela' or 'smt2'")
        if not isinstance(self.text, str) or not self.text.strip():
            raise PolicyError("formal text artifact must contain non-empty text")
        for char in self.text:
            if ord(char) < 32 and char not in {"\n", "\r", "\t"}:
                raise PolicyError(
                    "formal text artifact must not contain unsafe control characters"
                )


@dataclass(frozen=True)
class FormalSafetyProperty:
    """Named model-checking property bound to one exported artefact."""

    name: str
    artifact_name: str
    checker: str
    expression: str
    description: str = ""
    required: bool = True

    def __post_init__(self) -> None:
        _require_package_identifier(self.name, "property name")
        _require_package_identifier(self.artifact_name, "property artifact_name")
        if self.checker not in _SUPPORTED_CHECKERS:
            raise PolicyError(
                "property checker must be 'prism', 'tlc', 'spin', or 'smt'"
            )
        if not isinstance(self.expression, str) or not self.expression.strip():
            raise PolicyError("property expression must be a non-empty string")
        if any(ord(char) < 32 for char in self.expression):
            raise PolicyError("property expression must not contain control characters")
        if any(ord(char) < 32 for char in self.description):
            raise PolicyError(
                "property description must not contain control characters"
            )

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe formal property record.

        Returns
        -------
        dict[str, object]
            Return a JSON-safe formal property record.
        """
        return {
            "name": self.name,
            "artifact_name": self.artifact_name,
            "checker": self.checker,
            "expression": self.expression,
            "description": self.description,
            "required": self.required,
        }


@dataclass(frozen=True)
class FormalCheckerCommand:
    """External model-checker command manifest for one property.

    ``configuration`` is the text of the TLC configuration that the command
    names. ``unbound_constants`` lists the constants of the model that still
    need a value before the command can run.
    """

    property_name: str
    checker: str
    artifact_name: str
    command: tuple[str, ...]
    execution_permitted: bool = False
    configuration: str = ""
    unbound_constants: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_package_identifier(self.property_name, "checker property_name")
        if self.checker not in _SUPPORTED_CHECKERS:
            raise PolicyError(
                "checker command checker must be 'prism', 'tlc', 'spin', or 'smt'"
            )
        _require_package_identifier(self.artifact_name, "checker artifact_name")
        if not self.command:
            raise PolicyError("checker command must not be empty")
        for part in self.command:
            if not isinstance(part, str) or not part.strip():
                raise PolicyError("checker command parts must be non-empty strings")
            if any(ord(char) < 32 for char in part):
                raise PolicyError(
                    "checker command parts must not contain control characters"
                )
        if self.execution_permitted:
            raise PolicyError("formal checker command execution must stay disabled")

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe external checker command record.

        Returns
        -------
        dict[str, object]
            Return a JSON-safe external checker command record.
        """
        return {
            "property_name": self.property_name,
            "checker": self.checker,
            "artifact_name": self.artifact_name,
            "command": list(self.command),
            "execution_permitted": self.execution_permitted,
            "configuration": self.configuration,
            "unbound_constants": list(self.unbound_constants),
        }


@dataclass(frozen=True)
class FormalVerificationPackage:
    """Deterministic bundle for external formal-verification workflows."""

    package_name: str
    artifact_hashes: dict[str, str]
    artifact_types: dict[str, str]
    properties: tuple[FormalSafetyProperty, ...]
    checker_commands: tuple[FormalCheckerCommand, ...]
    package_hash: str

    def to_audit_record(self) -> dict[str, object]:
        """Return a JSON-safe package manifest.

        Returns
        -------
        dict[str, object]
            Return a JSON-safe package manifest.
        """
        return {
            "package_name": self.package_name,
            "artifact_hashes": dict(sorted(self.artifact_hashes.items())),
            "artifact_types": dict(sorted(self.artifact_types.items())),
            "properties": [item.to_audit_record() for item in self.properties],
            "checker_commands": [
                command.to_audit_record() for command in self.checker_commands
            ],
            "package_hash": self.package_hash,
        }


def _require_package_identifier(value: object, field_name: str) -> str:
    """Return the validated verification-package identifier, else raise."""
    if not isinstance(value, str) or not _PACKAGE_NAME_RE.fullmatch(value):
        raise PolicyError(
            f"{field_name} must start with a letter and contain only letters, "
            "digits, underscore, dot, or hyphen"
        )
    return value


def _artifact_text(export: PrismExport | TLAExport | FormalTextArtifact) -> str:
    """Return the text content of a verification artifact."""
    if isinstance(export, PrismExport):
        return export.model
    if isinstance(export, FormalTextArtifact):
        return export.text
    return export.module


def _artifact_type(export: PrismExport | TLAExport | FormalTextArtifact) -> str:
    """Return the type label of a verification artifact."""
    if isinstance(export, PrismExport):
        return "prism"
    if isinstance(export, FormalTextArtifact):
        return export.artifact_type
    return "tla"


def _artifact_filename(
    artifact_name: str, export: PrismExport | TLAExport | FormalTextArtifact
) -> str:
    """Return the file name that the checker command of an artifact reads.

    TLC only accepts a file that carries the name of its module.
    """
    if isinstance(export, TLAExport):
        return f"{export.module_name or artifact_name}.tla"
    suffixes = {"prism": "prism", "promela": "pml", "smt2": "smt2"}
    return f"{artifact_name}.{suffixes[_artifact_type(export)]}"


def _checker_command(
    property_: FormalSafetyProperty,
    export: PrismExport | TLAExport | FormalTextArtifact,
    metrics: Mapping[str, float] | None,
    regime: str | None,
) -> FormalCheckerCommand:
    """Return the checker command for a verification artifact."""
    filename = _artifact_filename(property_.artifact_name, export)
    unbound: tuple[str, ...] = ()
    if metrics is None and not isinstance(export, FormalTextArtifact):
        unbound = (
            *(("regime",) if export.regime_names else ()),
            *export.metric_names.values(),
        )
    configuration = ""
    command: tuple[str, ...]
    if isinstance(export, PrismExport):
        command = ("prism", filename, "-pf", property_.expression)
        constants = "" if unbound else export.constants(metrics or {}, regime=regime)
        if constants:
            command = (*command, "-const", constants)
    elif isinstance(export, TLAExport):
        command = ("tlc", "-config", f"{property_.name}.cfg", filename)
        if not unbound:
            configuration = export.configuration(
                metrics or {}, regime=regime, invariant=property_.expression
            )
    elif property_.checker == "spin":
        command = ("spin", "-run", filename)
    else:
        command = ("z3", filename)
    return FormalCheckerCommand(
        property_name=property_.name,
        checker=property_.checker,
        artifact_name=property_.artifact_name,
        command=command,
        configuration=configuration,
        unbound_constants=unbound,
    )


def _checker_matches_artifact(
    property_: FormalSafetyProperty,
    artifact_type: str,
) -> bool:
    """Return whether a checker matches an artifact type."""
    if property_.checker == "prism":
        return artifact_type == "prism"
    if property_.checker == "tlc":
        return artifact_type == "tla"
    if property_.checker == "spin":
        return artifact_type == "promela"
    return artifact_type == "smt2"


def build_formal_verification_package(
    artifacts: Mapping[str, PrismExport | TLAExport | FormalTextArtifact],
    properties: Sequence[FormalSafetyProperty],
    *,
    package_name: str = "spo-formal-verification",
    metrics: Mapping[str, float] | None = None,
    regime: str | None = None,
) -> FormalVerificationPackage:
    """Build a deterministic manifest for external model-checker execution.

    The package records exported artefact hashes, property-library entries, and
    exact checker commands. It never writes files or invokes external tools;
    CI or operators can write the files of :func:`formal_package_files` and run
    the recorded commands there in a controlled environment. A TLC command
    checks the invariant that the expression of its property names.

    Parameters
    ----------
    artifacts : Mapping[str, PrismExport | TLAExport | FormalTextArtifact]
        Mapping of artefact name to its formal export.
    properties : Sequence[FormalSafetyProperty]
        The formal safety properties.
    package_name : str
        Name for the verification package.
    metrics : Mapping[str, float] | None
        Metric values of the scenario to check, by their original names.
        Without them each command lists the constants that still need a value.
    regime : str | None
        Active regime of the scenario, which a policy model needs.

    Returns
    -------
    FormalVerificationPackage
        The formal verification package manifest.

    Raises
    ------
    PolicyError
        If the artefacts or properties fail policy checks, or if the scenario
        lacks a value that a model needs.
    """
    _require_package_identifier(package_name, "package_name")
    if not artifacts:
        raise PolicyError("formal verification package requires artifacts")
    if not properties:
        raise PolicyError("formal verification package requires properties")

    artifact_hashes: dict[str, str] = {}
    artifact_types: dict[str, str] = {}
    for artifact_name, export in sorted(artifacts.items()):
        _require_package_identifier(artifact_name, "artifact name")
        if not isinstance(export, PrismExport | TLAExport | FormalTextArtifact):
            raise PolicyError(
                "formal artifacts must be PrismExport, TLAExport, or FormalTextArtifact"
            )
        artifact_text = _artifact_text(export)
        if not artifact_text.strip():
            raise PolicyError(f"formal artifact {artifact_name!r} is empty")
        artifact_hashes[artifact_name] = hashlib.sha256(
            artifact_text.encode("utf-8")
        ).hexdigest()
        artifact_types[artifact_name] = _artifact_type(export)

    property_names: set[str] = set()
    commands: list[FormalCheckerCommand] = []
    for property_ in properties:
        if property_.name in property_names:
            raise PolicyError(f"duplicate formal property {property_.name!r}")
        property_names.add(property_.name)
        if property_.artifact_name not in artifact_hashes:
            raise PolicyError(
                f"formal property {property_.name!r} references unknown artifact "
                f"{property_.artifact_name!r}"
            )
        if not _checker_matches_artifact(
            property_,
            artifact_types[property_.artifact_name],
        ):
            raise PolicyError(
                f"formal property {property_.name!r} checker does not match "
                f"artifact {property_.artifact_name!r}"
            )
        export = artifacts[property_.artifact_name]
        commands.append(_checker_command(property_, export, metrics, regime))

    package_seed = {
        "package_name": package_name,
        "artifact_hashes": dict(sorted(artifact_hashes.items())),
        "artifact_types": dict(sorted(artifact_types.items())),
        "properties": [item.to_audit_record() for item in properties],
        "checker_commands": [command.to_audit_record() for command in commands],
    }
    package_hash = hashlib.sha256(
        json.dumps(
            package_seed, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    ).hexdigest()
    return FormalVerificationPackage(
        package_name=package_name,
        artifact_hashes=artifact_hashes,
        artifact_types=artifact_types,
        properties=tuple(properties),
        checker_commands=tuple(commands),
        package_hash=package_hash,
    )


def formal_package_files(
    artifacts: Mapping[str, PrismExport | TLAExport | FormalTextArtifact],
    package: FormalVerificationPackage,
) -> dict[str, str]:
    """Return every file that the checker commands of a package read.

    Parameters
    ----------
    artifacts : Mapping[str, PrismExport | TLAExport | FormalTextArtifact]
        The artefacts from which the package was built.
    package : FormalVerificationPackage
        The package that records the commands.

    Returns
    -------
    dict[str, str]
        File name to text; the file of an artefact has the recorded hash.

    Raises
    ------
    PolicyError
        If an artefact differs from the one in the package, or if two files
        with different contents share a name.
    """
    files: dict[str, str] = {}
    contents = []
    for name, digest in package.artifact_hashes.items():
        export = artifacts.get(name)
        text = "" if export is None else _artifact_text(export)
        if export is None or hashlib.sha256(text.encode("utf-8")).hexdigest() != digest:
            raise PolicyError(f"formal artifact {name!r} is not the one in the package")
        contents.append((_artifact_filename(name, export), text))
    contents.extend(
        (command.command[2], command.configuration)
        for command in package.checker_commands
        if command.configuration
    )
    for filename, text in contents:
        if files.setdefault(filename, text) != text:
            raise PolicyError(f"formal package has two different files {filename!r}")
    return files
