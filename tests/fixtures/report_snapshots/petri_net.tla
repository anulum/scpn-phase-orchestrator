---- MODULE SpoPetri ----
EXTENDS Naturals, TLC

\* Generated from SCPN PetriNet for TLA+ model checking.
\* Place identifiers:
\*   cool-down -> cool_down
\*   done -> done
\*   nominal -> nominal
\*   warmup -> warmup
\* A metric constant is the level of the metric among its thresholds;
\* the even levels lie below, between and above them:
\*   R_bad.0 -> R_bad_0: 1 is 0.3
\*   stability.proxy -> stability_proxy: 1 is 0.6
CONSTANTS R_bad_0, stability_proxy
ASSUME R_bad_0 \in 0..2
ASSUME stability_proxy \in 0..2

VARIABLES cool_down, done, nominal, warmup

Init ==
  /\ cool_down = 0
  /\ done = 0
  /\ nominal = 0
  /\ warmup = 1

TypeOK ==
  /\ cool_down \in 0..2
  /\ done \in 0..2
  /\ nominal \in 0..2
  /\ warmup \in 0..2

start ==
  /\ stability_proxy > 1
  /\ warmup >= 1
  /\ cool_down' = cool_down
  /\ done' = done
  /\ nominal' = nominal + 2
  /\ warmup' = warmup - 1

wind_down ==
  /\ R_bad_0 <= 1
  /\ nominal >= 2
  /\ cool_down' = cool_down + 1
  /\ done' = done
  /\ nominal' = nominal - 2
  /\ warmup' = warmup

finish ==
  /\ cool_down >= 1
  /\ cool_down' = cool_down - 1
  /\ done' = done + 1
  /\ nominal' = nominal
  /\ warmup' = warmup

Next ==
  \/ start
  \/ wind_down
  \/ finish

Spec == Init /\ [][Next]_<<cool_down, done, nominal, warmup>>
Safety == TypeOK

Active_cool_down == cool_down > 0
\* Active_cool_down maps original place 'cool-down'
Active_done == done > 0
Active_nominal == nominal > 0
Active_warmup == warmup > 0
====
