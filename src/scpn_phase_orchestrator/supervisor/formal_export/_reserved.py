# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Words the model checkers keep for themselves

"""Names that an exported place, metric, rule or transition must not take.

The PRISM and TLA+ words are the keyword tables of the parsers in PRISM 4.12
and TLA+ tools 1.7.4; those of 1.8.0 are the same. ``R``, the usual metric of a
protocol guard, is one of them in PRISM.
"""

from __future__ import annotations

_PRISM = """
A bool C clock const ctmc double dtmc E endinit endinvariant endmodule endobservables
endrewards endsystem F false filter formula func G global I init int invariant label max
maxmax maxmin mdp min minmax minmin module nondeterministic observable observables P
Pmax Pmaxmax Pmaxmin Pmin Pminmax Pminmin pomdp popta prob probabilistic pta R rate
rewards Rmax Rmaxmax Rmaxmin Rmin Rminmax Rminmin S stochastic system true U W X
"""

# Keywords, the operators of Naturals and TLC, and what every module defines.
_TLA = """
ACTION ASSUME ASSUMPTION AXIOM BOOLEAN BY CASE CHOOSE CONSTANT CONSTANTS COROLLARY DEF
DEFINE DEFS DOMAIN ELSE ENABLED EXCEPT EXTENDS FALSE HAVE HIDE IF IN INSTANCE LAMBDA
LEMMA LET LOCAL MODULE NEW OBVIOUS OMITTED ONLY OTHER PICK PROOF PROPOSITION PROVE QED
RECURSIVE STATE STRING SUBSET SUFFICES TAKE TEMPORAL THEN THEOREM TRUE UNCHANGED UNION
USE VARIABLE VARIABLES WITH WITNESS Any Assert JavaTime Nat Permutations Print PrintT
RandomElement SortSeq TLCEval TLCGet TLCSet ToString Init Next Safety Spec TypeOK
"""

_SMT = """
BINARY DECIMAL HEXADECIMAL NUMERAL STRING Bool Int Real abs and as assert distinct div
exists false forall is_int ite let match mod not or par select store to_int to_real true
xor
"""

PRISM_WORDS = frozenset(_PRISM.split())
TLA_WORDS = frozenset(_TLA.split())
SMT_WORDS = frozenset(_SMT.split())
