#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — faults that the Lean proof gate has to refuse

# The gate once passed every warning, because an option of Lean did not mean what its
# name says. This script plants one fault at a time in a copy of the proofs and asks
# the gate to refuse each for its own reason. The copy without a fault has to pass.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf -- "$WORK_DIR"' EXIT

# usage: planted NAME FILE LINES REASON
planted() {
  local copy="$WORK_DIR/$1"
  mkdir -p "$copy/tools" "$copy/formal"
  cp "$ROOT_DIR/tools/check_lean_proofs.sh" "$copy/tools/"
  cp -R "$ROOT_DIR/formal/lean" "$copy/formal/"
  printf '%s\n' "$3" >> "$copy/formal/lean/$2"
  if bash "$copy/tools/check_lean_proofs.sh" > "$copy/log" 2>&1; then
    if [ -n "$4" ]; then
      printf 'The Lean proof gate passed a planted fault: %s.\n' "$1" >&2
      exit 1
    fi
  elif [ -z "$4" ] || ! grep -q -F "$4" "$copy/log"; then
    printf 'The Lean proof gate gave another answer than expected: %s.\n' "$1" >&2
    cat "$copy/log" >&2
    exit 1
  fi
  printf 'as expected: %s\n' "$1"
}

planted 'no fault' SPOFormal/Regime.lean '' ''
planted 'warning in a module' SPOFormal/Regime.lean \
  'theorem planted (unused : Nat) : 1 = 1 := rfl' 'is not explicitly referenced'
planted 'warning in a test' test/KinematicTest.lean \
  'theorem planted (unused : Nat) : 1 = 1 := rfl' 'is not explicitly referenced'
planted 'placeholder' SPOFormal/Regime.lean \
  'theorem planted : 1 = 2 := sorry' 'rejected proof placeholders'
planted 'proof by compiled code' SPOFormal/Regime.lean \
  'theorem planted : 10 < 20 := by native_decide' 'rests on'
planted 'module without an import' SPOFormal/Apart.lean \
  'theorem planted : 1 = 1 := rfl' 'does not import'
