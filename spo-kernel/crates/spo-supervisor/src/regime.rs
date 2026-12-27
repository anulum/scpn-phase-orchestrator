// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Regime classifier

use std::collections::VecDeque;

use spo_types::{Regime, SpoError, SpoResult, UPDEState};

use crate::boundaries::BoundaryState;
use crate::events::{EventBus, EventKind, RegimeEvent};

pub const R_CRITICAL: f64 = 0.3;
pub const R_DEGRADED: f64 = 0.6;
const MAX_LOG_LEN: usize = 100;

fn regime_rank(r: Regime) -> u8 {
    match r {
        Regime::Nominal => 0,
        Regime::Degraded => 1,
        Regime::Recovery => 2,
        Regime::Critical => 3,
    }
}

/// Regime finite-state machine with hysteresis, cooldown, downward-streak
/// hold, and optional EventBus notification.
pub struct RegimeManager {
    pub current: Regime,
    hysteresis: f64,
    cooldown_steps: u64,
    hysteresis_hold_steps: u64,
    step_counter: u64,
    last_transition: u64,
    downward_streak: u64,
    held_proposal: Option<Regime>,
    pub transition_log: VecDeque<(u64, Regime, Regime)>,
    event_bus: Option<EventBus>,
}

impl RegimeManager {
    #[must_use]
    pub fn new(hysteresis: f64, cooldown_steps: u64) -> Self {
        let hysteresis = if hysteresis.is_finite() && hysteresis >= 0.0 {
            hysteresis
        } else {
            0.0
        };
        Self {
            current: Regime::Nominal,
            hysteresis,
            cooldown_steps,
            hysteresis_hold_steps: 0,
            step_counter: 0,
            last_transition: 0,
            downward_streak: 0,
            held_proposal: None,
            transition_log: VecDeque::new(),
            event_bus: None,
        }
    }

    /// Build a regime manager with strict input validation.
    ///
    /// # Errors
    /// Returns [`SpoError::InvalidConfig`] when `hysteresis` is non-finite or negative.
    pub fn try_new(hysteresis: f64, cooldown_steps: u64) -> SpoResult<Self> {
        if !hysteresis.is_finite() || hysteresis < 0.0 {
            return Err(SpoError::InvalidConfig(
                "hysteresis must be finite and >= 0".into(),
            ));
        }
        Ok(Self::new(hysteresis, cooldown_steps))
    }

    #[must_use]
    pub fn with_hold_steps(mut self, hold: u64) -> Self {
        self.hysteresis_hold_steps = hold;
        self
    }

    pub fn set_event_bus(&mut self, bus: EventBus) {
        self.event_bus = Some(bus);
    }

    #[must_use]
    pub fn event_bus(&self) -> Option<&EventBus> {
        self.event_bus.as_ref()
    }

    pub fn event_bus_mut(&mut self) -> Option<&mut EventBus> {
        self.event_bus.as_mut()
    }

    #[must_use]
    pub fn evaluate(&self, upde_state: &UPDEState, boundary: &BoundaryState) -> Regime {
        classify_regime_from_summary(
            self.current,
            upde_state.mean_r(),
            boundary.hard_violations.len(),
            self.hysteresis,
        )
    }

    /// Apply cooldown and hold to a proposal and return the regime that is in force.
    ///
    /// `Nominal` proposed in `Critical` enters `Recovery`.
    pub fn transition(&mut self, proposed: Regime) -> Regime {
        self.step_counter += 1;

        if proposed == self.current {
            self.release_hold();
            return self.current;
        }

        // The way down, except to Critical, needs the same proposal in consecutive steps
        let is_downward = regime_rank(proposed) > regime_rank(self.current);
        if is_downward && proposed != Regime::Critical && self.hysteresis_hold_steps > 0 {
            if self.held_proposal != Some(proposed) {
                self.release_hold();
            }
            self.held_proposal = Some(proposed);
            self.downward_streak += 1;
            if self.downward_streak < self.hysteresis_hold_steps {
                return self.current;
            }
        } else {
            self.release_hold();
        }

        let in_cooldown = self.last_transition > 0
            && self.step_counter.saturating_sub(self.last_transition) < self.cooldown_steps;
        if in_cooldown && proposed != Regime::Critical {
            return self.current;
        }

        self.commit_transition(proposed)
    }

    /// Bypass cooldown and hold — used by event-driven triggers.
    ///
    /// `Nominal` forced in `Critical` enters `Recovery`; a second call leaves it.
    pub fn force_transition(&mut self, regime: Regime) -> Regime {
        self.step_counter += 1;
        if regime == self.current {
            self.release_hold();
            return self.current;
        }
        self.commit_transition(regime)
    }

    /// Forget the downward proposal that was being held.
    fn release_hold(&mut self) {
        self.held_proposal = None;
        self.downward_streak = 0;
    }

    /// Enter a regime and record it; `Critical` is left through `Recovery`.
    ///
    /// `evaluate` never proposes `Nominal` in `Critical`. A Petri net or an operator
    /// can, and the interlocks must not end at once for them either.
    fn commit_transition(&mut self, asked: Regime) -> Regime {
        let prev = self.current;
        let new = if prev == Regime::Critical && asked == Regime::Nominal {
            Regime::Recovery
        } else {
            asked
        };
        self.last_transition = self.step_counter;
        self.current = new;
        self.release_hold();
        if self.transition_log.len() == MAX_LOG_LEN {
            self.transition_log.pop_front();
        }
        self.transition_log
            .push_back((self.step_counter, prev, new));

        if let Some(bus) = &mut self.event_bus {
            bus.post(RegimeEvent::new(
                EventKind::RegimeTransition,
                self.step_counter,
                format!("{prev:?}->{new:?}"),
            ));
        }
        new
    }

    #[must_use]
    pub fn step_counter(&self) -> u64 {
        self.step_counter
    }
}

#[must_use]
#[cfg_attr(kani, kani::requires(mean_r.is_finite()))]
#[cfg_attr(kani, kani::requires(hysteresis.is_finite()))]
#[cfg_attr(kani, kani::requires(hysteresis >= 0.0))]
#[cfg_attr(
    kani,
    kani::ensures(|result| !(current == Regime::Nominal
        && hard_violation_count == 0
        && mean_r >= R_CRITICAL
        && *result == Regime::Critical))
)]
#[cfg_attr(
    kani,
    kani::ensures(|result| !(current == Regime::Critical && *result == Regime::Nominal))
)]
pub fn classify_regime_from_summary(
    current: Regime,
    mean_r: f64,
    hard_violation_count: usize,
    hysteresis: f64,
) -> Regime {
    if !mean_r.is_finite() || !hysteresis.is_finite() || hysteresis < 0.0 {
        return Regime::Critical;
    }
    if hard_violation_count > 0 {
        return Regime::Critical;
    }

    if mean_r < R_CRITICAL {
        return Regime::Critical;
    }

    let is_recovering = matches!(current, Regime::Critical | Regime::Recovery);

    if mean_r < R_DEGRADED {
        if is_recovering {
            return Regime::Recovery;
        }
        return Regime::Degraded;
    }

    if current == Regime::Degraded && mean_r < R_DEGRADED + hysteresis {
        return Regime::Degraded;
    }
    if is_recovering && mean_r < R_DEGRADED + hysteresis {
        return Regime::Recovery;
    }

    if current == Regime::Critical {
        return Regime::Recovery;
    }

    Regime::Nominal
}

impl Default for RegimeManager {
    fn default() -> Self {
        Self::new(0.05, 10)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spo_types::LayerState;

    fn make_state(r: f64) -> UPDEState {
        UPDEState {
            layers: vec![LayerState { r, psi: 0.0 }],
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
    fn high_r_nominal() {
        let rm = RegimeManager::default();
        let regime = rm.evaluate(&make_state(0.9), &empty_boundary());
        assert_eq!(regime, Regime::Nominal);
    }

    #[test]
    fn low_r_degraded() {
        let rm = RegimeManager::default();
        let regime = rm.evaluate(&make_state(0.5), &empty_boundary());
        assert_eq!(regime, Regime::Degraded);
    }

    #[test]
    fn very_low_r_critical() {
        let rm = RegimeManager::default();
        let regime = rm.evaluate(&make_state(0.1), &empty_boundary());
        assert_eq!(regime, Regime::Critical);
    }

    #[test]
    fn non_finite_summary_inputs_fail_closed_to_critical() {
        assert_eq!(
            classify_regime_from_summary(Regime::Nominal, f64::NAN, 0, 0.05),
            Regime::Critical
        );
        assert_eq!(
            classify_regime_from_summary(Regime::Nominal, 0.8, 0, f64::NAN),
            Regime::Critical
        );
    }

    #[test]
    fn hard_violation_critical() {
        let rm = RegimeManager::default();
        let mut bs = empty_boundary();
        bs.hard_violations.push("test violation".into());
        let regime = rm.evaluate(&make_state(0.9), &bs);
        assert_eq!(regime, Regime::Critical);
    }

    #[test]
    fn try_new_rejects_invalid_hysteresis() {
        assert!(RegimeManager::try_new(f64::NAN, 1).is_err());
        assert!(RegimeManager::try_new(-0.1, 1).is_err());
        assert!(RegimeManager::try_new(0.05, 1).is_ok());
    }

    #[test]
    fn recovery_from_critical_in_degraded_band() {
        let rm = RegimeManager {
            current: Regime::Critical,
            ..Default::default()
        };
        let regime = rm.evaluate(&make_state(0.5), &empty_boundary());
        assert_eq!(regime, Regime::Recovery);
    }

    #[test]
    fn critical_goes_through_recovery() {
        // Python parity: Critical never jumps directly to Nominal.
        let mut rm = RegimeManager {
            current: Regime::Critical,
            ..Default::default()
        };
        // R=0.8 above all thresholds — still returns Recovery (must step through)
        let regime = rm.evaluate(&make_state(0.8), &empty_boundary());
        assert_eq!(regime, Regime::Recovery);
        // Once in Recovery with R above hysteresis band → Nominal
        rm.current = Regime::Recovery;
        let regime = rm.evaluate(&make_state(0.8), &empty_boundary());
        assert_eq!(regime, Regime::Nominal);
    }

    #[test]
    fn transition_cooldown() {
        let mut rm = RegimeManager::new(0.05, 5);
        rm.transition(Regime::Degraded);
        let result = rm.transition(Regime::Nominal);
        assert_eq!(result, Regime::Degraded);
    }

    #[test]
    fn critical_bypasses_cooldown() {
        let mut rm = RegimeManager::new(0.05, 100);
        rm.transition(Regime::Degraded);
        let result = rm.transition(Regime::Critical);
        assert_eq!(result, Regime::Critical);
    }

    #[test]
    fn same_regime_no_transition() {
        let mut rm = RegimeManager {
            current: Regime::Nominal,
            ..Default::default()
        };
        let result = rm.transition(Regime::Nominal);
        assert_eq!(result, Regime::Nominal);
    }

    #[test]
    fn empty_layers_critical() {
        let rm = RegimeManager::default();
        let state = UPDEState {
            layers: vec![],
            channel_metrics: vec![],
            cross_layer_alignment: vec![],
            stability_proxy: 0.0,
            regime: Regime::Nominal,
        };
        let regime = rm.evaluate(&state, &empty_boundary());
        assert_eq!(regime, Regime::Critical);
    }

    #[test]
    fn nominal_summary_above_critical_cannot_be_critical() {
        let regime = classify_regime_from_summary(Regime::Nominal, R_CRITICAL, 0, 0.05);
        assert_ne!(regime, Regime::Critical);
    }

    #[test]
    fn critical_summary_above_degraded_recovers_before_nominal() {
        let regime = classify_regime_from_summary(Regime::Critical, R_DEGRADED + 0.1, 0, 0.05);
        assert_eq!(regime, Regime::Recovery);
    }

    #[test]
    fn hysteresis_prevents_premature_upgrade() {
        let mut rm = RegimeManager::new(0.05, 10);
        rm.current = Regime::Degraded;
        let regime = rm.evaluate(&make_state(0.62), &empty_boundary());
        assert_eq!(regime, Regime::Degraded);
        let regime = rm.evaluate(&make_state(0.66), &empty_boundary());
        assert_eq!(regime, Regime::Nominal);
    }

    #[test]
    fn hysteresis_recovery_path() {
        let mut rm = RegimeManager::new(0.05, 10);
        rm.current = Regime::Critical;
        let regime = rm.evaluate(&make_state(0.5), &empty_boundary());
        assert_eq!(regime, Regime::Recovery);
        rm.current = Regime::Recovery;
        let regime = rm.evaluate(&make_state(0.62), &empty_boundary());
        assert_eq!(regime, Regime::Recovery);
        let regime = rm.evaluate(&make_state(0.66), &empty_boundary());
        assert_eq!(regime, Regime::Nominal);
    }

    #[test]
    fn downward_streak_blocks_premature_degradation() {
        let mut rm = RegimeManager::new(0.05, 0).with_hold_steps(3);
        // First two downward proposals blocked by streak
        assert_eq!(rm.transition(Regime::Degraded), Regime::Nominal);
        assert_eq!(rm.transition(Regime::Degraded), Regime::Nominal);
        // Third consecutive → accepted
        assert_eq!(rm.transition(Regime::Degraded), Regime::Degraded);
    }

    #[test]
    fn downward_streak_resets_on_same_regime() {
        let mut rm = RegimeManager::new(0.05, 0).with_hold_steps(3);
        rm.transition(Regime::Degraded); // streak=1, blocked
        rm.transition(Regime::Nominal); // same as current → streak reset
        rm.transition(Regime::Degraded); // streak=1 again, blocked
        assert_eq!(rm.current, Regime::Nominal);
    }

    const ALL_REGIMES: [Regime; 4] = [
        Regime::Nominal,
        Regime::Degraded,
        Regime::Critical,
        Regime::Recovery,
    ];

    #[test]
    fn critical_to_nominal_is_the_only_redirected_transition() {
        for enter in [RegimeManager::transition, RegimeManager::force_transition] {
            for from in ALL_REGIMES {
                for asked in ALL_REGIMES {
                    let mut rm = RegimeManager::new(0.05, 0);
                    rm.current = from;
                    let entered = if (from, asked) == (Regime::Critical, Regime::Nominal) {
                        Regime::Recovery
                    } else {
                        asked
                    };
                    assert_eq!(enter(&mut rm, asked), entered, "{from:?} -> {asked:?}");
                    assert_eq!(rm.current, entered);
                }
            }
        }
    }

    #[test]
    fn leaving_critical_records_the_regime_that_was_entered() {
        let mut rm = RegimeManager::new(0.05, 0);
        rm.set_event_bus(EventBus::default());
        rm.transition(Regime::Critical);
        rm.transition(Regime::Nominal);
        rm.force_transition(Regime::Nominal);
        assert_eq!(
            rm.transition_log,
            [
                (1, Regime::Nominal, Regime::Critical),
                (2, Regime::Critical, Regime::Recovery),
                (3, Regime::Recovery, Regime::Nominal),
            ]
        );
        let details: Vec<&str> = rm
            .event_bus()
            .expect("bus set")
            .history()
            .iter()
            .map(|event| event.detail.as_str())
            .collect();
        assert_eq!(
            details,
            [
                "Nominal->Critical",
                "Critical->Recovery",
                "Recovery->Nominal"
            ]
        );
    }

    #[test]
    fn hold_counts_only_the_same_proposal() {
        let mut rm = RegimeManager::new(0.05, 0).with_hold_steps(2);
        for proposed in [Regime::Degraded, Regime::Recovery, Regime::Degraded] {
            assert_eq!(rm.transition(proposed), Regime::Nominal);
        }
        assert_eq!(rm.transition(Regime::Degraded), Regime::Degraded);
    }

    #[test]
    fn forcing_the_current_regime_releases_the_hold() {
        let mut rm = RegimeManager::new(0.05, 0).with_hold_steps(2);
        assert_eq!(rm.transition(Regime::Degraded), Regime::Nominal);
        assert_eq!(rm.force_transition(Regime::Nominal), Regime::Nominal);
        assert_eq!(rm.transition(Regime::Degraded), Regime::Nominal);
        assert_eq!(rm.transition(Regime::Degraded), Regime::Degraded);
    }

    #[test]
    fn critical_bypasses_streak() {
        let mut rm = RegimeManager::new(0.05, 0).with_hold_steps(100);
        assert_eq!(rm.transition(Regime::Critical), Regime::Critical);
    }

    #[test]
    fn transition_log_bounded() {
        let mut rm = RegimeManager::new(0.05, 0);
        for i in 0..150 {
            let regime = if i % 2 == 0 {
                Regime::Degraded
            } else {
                Regime::Nominal
            };
            rm.transition(regime);
        }
        assert!(rm.transition_log.len() <= MAX_LOG_LEN);
    }

    #[test]
    fn event_bus_receives_transitions() {
        let mut rm = RegimeManager::new(0.05, 0);
        rm.set_event_bus(EventBus::new(50));
        rm.transition(Regime::Degraded);
        rm.transition(Regime::Critical);

        let bus = rm.event_bus().expect("bus set");
        assert_eq!(bus.count(), 2);
        let first = &bus.history()[0];
        assert_eq!(first.kind, EventKind::RegimeTransition);
        assert!(first.detail.contains("Nominal"));
        assert!(first.detail.contains("Degraded"));
    }

    #[test]
    fn force_transition_with_event_bus() {
        let mut rm = RegimeManager::new(0.05, 0);
        rm.set_event_bus(EventBus::new(10));
        rm.force_transition(Regime::Critical);
        let bus = rm.event_bus().expect("bus set");
        assert_eq!(bus.count(), 1);
    }
}
