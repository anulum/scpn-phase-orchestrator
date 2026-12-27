---- MODULE SpoPolicy ----
EXTENDS Naturals, TLC

\* Generated from SCPN PolicyEngine rules for TLA+ model checking.
\* Regime constants:
\*   CRITICAL -> 0
\*   DEGRADED -> 1
CONSTANTS regime, R_bad_0, R_good_0, stability_proxy
\* A metric constant is the level of the metric among its thresholds;
\* the even levels lie below, between and above them:
\*   R_bad.0 -> R_bad_0: 1 is 0.4
\*   R_good.0 -> R_good_0: 1 is 0.6
\*   stability_proxy -> stability_proxy: 1 is 0.5
ASSUME regime \in 0..1
ASSUME R_bad_0 \in 0..2
ASSUME R_good_0 \in 0..2
ASSUME stability_proxy \in 0..2

VARIABLES boost_K_fires, damp_bad_fires

Init ==
  /\ boost_K_fires = 0
  /\ damp_bad_fires = 0

TypeOK ==
  /\ boost_K_fires \in 0..2
  /\ damp_bad_fires \in 0..1

boost_K ==
  /\ (regime = 1 \/ regime = 0)
  /\ R_good_0 < 1
  /\ boost_K_fires < 2
  /\ boost_K_fires' = boost_K_fires + 1
  /\ damp_bad_fires' = damp_bad_fires

damp_bad ==
  /\ (regime = 0)
  /\ (R_bad_0 > 1 \/ stability_proxy <= 1)
  /\ damp_bad_fires < 1
  /\ damp_bad_fires' = damp_bad_fires + 1
  /\ boost_K_fires' = boost_K_fires

Next ==
  \/ boost_K
  \/ damp_bad

Spec == Init /\ [][Next]_<<boost_K_fires, damp_bad_fires>>
Safety == TypeOK

Fires_boost_K == boost_K_fires > 0
Emits_boost_K_K_global_0 == boost_K_fires > 0
\*   boost_K_K_global_0: knob='K', scope='global', value=0.050000000000000003, ttl_s=10
Emits_boost_K_zeta_layer_1_1 == boost_K_fires > 0
\*   boost_K_zeta_layer_1_1: knob='zeta', scope='layer_1', value=-0.10000000000000001, ttl_s=5
Fires_damp_bad == damp_bad_fires > 0
Emits_damp_bad_K_layer_0_0 == damp_bad_fires > 0
\*   damp_bad_K_layer_0_0: knob='K', scope='layer_0', value=-0.20000000000000001, ttl_s=3
====
