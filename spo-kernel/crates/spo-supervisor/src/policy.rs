// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Policy engine

use spo_types::{ControlAction, Knob, Regime, UPDEState};

use crate::boundaries::BoundaryState;
use crate::regime::RegimeManager;

const K_BUMP: f64 = 0.05;
const ZETA_BUMP: f64 = 0.1;
const K_REDUCE: f64 = -0.03;
const RESTORE_FRACTION: f64 = 0.5;

pub struct SupervisorPolicy {
    pub manager: RegimeManager,
}

impl SupervisorPolicy {
    #[must_use]
    pub fn new(manager: RegimeManager) -> Self {
        Self { manager }
    }

    /// Evaluate the regime and return the actions it asks for.
    ///
    /// A mean coherence that is not finite is `Critical`, as is any hard violation.
    pub fn decide(
        &mut self,
        upde_state: &UPDEState,
        boundary: &BoundaryState,
    ) -> Vec<ControlAction> {
        let proposed = self.manager.evaluate(upde_state, boundary);
        let regime = self.manager.transition(proposed);

        let actions = match regime {
            Regime::Nominal => vec![],
            Regime::Degraded => vec![ControlAction {
                knob: Knob::K,
                scope: "global".into(),
                value: K_BUMP,
                ttl_s: 10.0,
                justification: "degraded: boost global coupling".into(),
            }],
            Regime::Critical => {
                let mut actions = vec![ControlAction {
                    knob: Knob::Zeta,
                    scope: "global".into(),
                    value: ZETA_BUMP,
                    ttl_s: 5.0,
                    justification: "critical: increase damping".into(),
                }];
                if let Some(worst) = worst_layer(upde_state) {
                    actions.push(ControlAction {
                        knob: Knob::K,
                        scope: format!("layer_{worst}"),
                        value: K_REDUCE,
                        ttl_s: 5.0,
                        justification: format!("critical: reduce coupling on layer {worst}"),
                    });
                }
                actions
            }
            Regime::Recovery => vec![ControlAction {
                knob: Knob::K,
                scope: "global".into(),
                value: K_BUMP * RESTORE_FRACTION,
                ttl_s: 15.0,
                justification: "recovery: gradual coupling restore".into(),
            }],
        };
        actions
            .into_iter()
            .filter(|a| a.validate().is_ok())
            .collect()
    }
}

fn worst_layer(upde_state: &UPDEState) -> Option<usize> {
    upde_state
        .layers
        .iter()
        .enumerate()
        .filter(|(_, l)| l.r.is_finite())
        .min_by(|(_, a), (_, b)| a.r.partial_cmp(&b.r).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spo_types::LayerState;

    fn make_state(r: f64) -> UPDEState {
        UPDEState {
            layers: vec![LayerState { r, psi: 0.0 }; 4],
            channel_metrics: vec![],
            cross_layer_alignment: vec![],
            stability_proxy: 0.0,
            regime: Regime::Nominal,
        }
    }

    fn empty_boundary() -> BoundaryState {
        BoundaryState::default()
    }

    #[test]
    fn nominal_no_actions() {
        let mut sp = SupervisorPolicy::new(RegimeManager::default());
        let actions = sp.decide(&make_state(0.9), &empty_boundary());
        assert!(actions.is_empty());
    }

    #[test]
    fn degraded_boost_k() {
        let mut sp = SupervisorPolicy::new(RegimeManager::default());
        let actions = sp.decide(&make_state(0.5), &empty_boundary());
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].knob, Knob::K);
        assert_eq!(actions[0].value, K_BUMP);
    }

    #[test]
    fn critical_damping_and_reduce() {
        let mut sp = SupervisorPolicy::new(RegimeManager::default());
        let actions = sp.decide(&make_state(0.1), &empty_boundary());
        assert!(!actions.is_empty());
        assert_eq!(actions[0].knob, Knob::Zeta);
    }

    #[test]
    fn critical_worst_layer_action() {
        let mut sp = SupervisorPolicy::new(RegimeManager::default());
        let state = UPDEState {
            layers: vec![
                LayerState { r: 0.2, psi: 0.0 },
                LayerState { r: 0.05, psi: 0.0 },
                LayerState { r: 0.1, psi: 0.0 },
            ],
            channel_metrics: vec![],
            cross_layer_alignment: vec![],
            stability_proxy: 0.0,
            regime: Regime::Nominal,
        };
        let actions = sp.decide(&state, &empty_boundary());
        assert!(actions.len() >= 2);
        assert!(actions[1].scope.contains("layer_1"));
    }

    #[test]
    fn recovery_gradual_restore() {
        let mut sp = SupervisorPolicy::new(RegimeManager::default());
        // Force into Critical first
        sp.decide(&make_state(0.1), &empty_boundary());
        // Allow cooldown to pass
        for _ in 0..20 {
            sp.manager.transition(Regime::Critical);
        }
        sp.manager.current = Regime::Critical;
        let actions = sp.decide(&make_state(0.8), &empty_boundary());
        if !actions.is_empty() {
            assert_eq!(actions[0].knob, Knob::K);
        }
    }

    #[test]
    fn nan_layer_r_selects_finite_min() {
        let state = UPDEState {
            layers: vec![
                LayerState { r: 0.5, psi: 0.0 },
                LayerState {
                    r: f64::NAN,
                    psi: 0.0,
                },
                LayerState { r: 0.2, psi: 0.0 },
            ],
            channel_metrics: vec![],
            cross_layer_alignment: vec![],
            stability_proxy: 0.0,
            regime: Regime::Nominal,
        };
        assert_eq!(worst_layer(&state), Some(2));
    }

    #[test]
    fn all_nan_returns_none() {
        let state = UPDEState {
            layers: vec![
                LayerState {
                    r: f64::NAN,
                    psi: 0.0,
                },
                LayerState {
                    r: f64::NAN,
                    psi: 0.0,
                },
            ],
            channel_metrics: vec![],
            cross_layer_alignment: vec![],
            stability_proxy: 0.0,
            regime: Regime::Nominal,
        };
        assert_eq!(worst_layer(&state), None);
    }

    #[test]
    fn unreadable_coherence_is_critical() {
        let mut sp = SupervisorPolicy::new(RegimeManager::default());
        let actions = sp.decide(&make_state(f64::NAN), &empty_boundary());
        assert_eq!(sp.manager.current, Regime::Critical);
        assert_eq!(actions.len(), 1);
        assert_eq!(actions[0].knob, Knob::Zeta);
    }

    #[test]
    fn a_hard_violation_is_critical_for_coherence_above_one() {
        let mut sp = SupervisorPolicy::new(RegimeManager::default());
        let mut boundary = empty_boundary();
        boundary.hard_violations.push("limit".into());
        let actions = sp.decide(&make_state(1.0_f64.next_up()), &boundary);
        assert_eq!(sp.manager.current, Regime::Critical);
        assert_eq!(actions[0].knob, Knob::Zeta);
    }
}
