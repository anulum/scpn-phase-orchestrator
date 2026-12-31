#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Lean proof gate

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LEAN_DIR="$ROOT_DIR/formal/lean"

cd "$LEAN_DIR"

if grep -R -n -E '\b(sorry|admit|axiom|unsafe)\b' -- SPOFormal.lean lakefile.lean SPOFormal test; then
  printf 'Lean proof gate rejected proof placeholders or unsafe declarations.\n' >&2
  exit 1
fi

if grep -R -n -E 'set_option[[:space:]]+linter\.[A-Za-z0-9_.-]+[[:space:]]+false' -- SPOFormal.lean lakefile.lean SPOFormal test; then
  printf 'Lean proof gate rejected disabled linter options in proof sources.\n' >&2
  exit 1
fi

# The build and the check of the axioms reach a module only through the entry point.
for module in SPOFormal/*.lean; do
  name="$(basename "$module" .lean)"
  if ! grep -q -x "import SPOFormal.$name" SPOFormal.lean; then
    printf 'Lean proof gate: SPOFormal.lean does not import %s.\n' "$module" >&2
    exit 1
  fi
done

lake build --wfail SPOFormal
for source in SPOFormal/*.lean SPOFormal.lean test/*.lean; do
  lake env lean -DwarningAsError=true "$source"
done
