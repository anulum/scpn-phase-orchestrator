(set-logic QF_LRA)
; Generated from SCPN PolicyEngine rules for SMT feasibility checking.
; Module: spo_policy
; Regime constants:
;   CRITICAL -> 0
;   DEGRADED -> 1

(declare-const regime Real)
(declare-const R_bad_0 Real)
(declare-const R_good_0 Real)
(declare-const stability_proxy Real)
(declare-const boost_K_fire_count Real)
(declare-const damp_bad_fire_count Real)

(assert (or (= regime 0) (= regime 1)))
(assert (>= boost_K_fire_count 0))
(assert (<= boost_K_fire_count 2))
(assert (>= damp_bad_fire_count 0))
(assert (<= damp_bad_fire_count 1))

; Policy metric mapping:
;   R_bad.0 -> R_bad_0
;   R_good.0 -> R_good_0
;   stability_proxy -> stability_proxy

; Rule 'boost K' -> boost_K
(define-fun fires_boost_K () Bool (and (or (= regime 1) (= regime 0)) (< R_good_0 0.59999999999999998) (< boost_K_fire_count 2)))
(define-fun emits_boost_K_K_global_0 () Bool fires_boost_K)
;   boost_K_K_global_0: knob='K', scope='global', value=0.050000000000000003, ttl_s=10
(define-fun emits_boost_K_zeta_layer_1_1 () Bool fires_boost_K)
;   boost_K_zeta_layer_1_1: knob='zeta', scope='layer_1', value=-0.10000000000000001, ttl_s=5

; Rule 'damp_bad' -> damp_bad
(define-fun fires_damp_bad () Bool (and (= regime 0) (or (> R_bad_0 0.40000000000000002) (<= stability_proxy 0.5)) (< damp_bad_fire_count 1)))
(define-fun emits_damp_bad_K_layer_0_0 () Bool fires_damp_bad)
;   damp_bad_K_layer_0_0: knob='K', scope='layer_0', value=-0.20000000000000001, ttl_s=3

(assert (or fires_boost_K fires_damp_bad))
(check-sat)
