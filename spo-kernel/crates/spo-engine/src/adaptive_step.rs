// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Step-size control of the adaptive integrator

//! Substep control that makes one adaptive outer step last exactly `dt`.
//!
//! The dense, sparse and Stuart-Landau steppers evaluate the Dormand-Prince
//! stages; this control chooses the length of every trial and decides whether
//! its result is taken.

use spo_types::{SpoError, SpoResult};

/// Most trials that one outer step may take.
const MAX_TRIALS: u32 = 100_000;

/// What the caller does with the trial that it has just evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Drop the trial and evaluate a shorter one from the same state.
    Retry,
    /// Take the trial and evaluate the next one from the new state.
    Continue,
    /// Take the trial: the outer step is complete.
    Finished,
}

/// Substep control of one outer step.
#[derive(Debug)]
pub(crate) struct IntervalControl {
    interval: f64,
    remaining: f64,
    size: f64,
    step: f64,
    trials: u32,
}

impl IntervalControl {
    /// Start an outer step of length `interval` with a first trial of `proposal`.
    pub(crate) fn new(interval: f64, proposal: f64) -> Self {
        Self {
            interval,
            remaining: interval,
            size: proposal,
            step: 0.0,
            trials: 0,
        }
    }

    /// Return the length of the next trial, which never passes the outer step.
    ///
    /// # Errors
    /// Returns `IntegrationDiverged` when the outer step has used all trials.
    pub(crate) fn next_trial(&mut self) -> SpoResult<f64> {
        if self.trials == MAX_TRIALS {
            return Err(tolerance_error());
        }
        self.trials += 1;
        self.step = self.size.min(self.remaining);
        Ok(self.step)
    }

    /// Judge the trial by its largest error in units of the tolerance.
    ///
    /// # Errors
    /// Returns `IntegrationDiverged` when the error is not finite or when the
    /// tolerance would need a trial too short to advance the time.
    pub(crate) fn judge(&mut self, error: f64) -> SpoResult<Verdict> {
        if !error.is_finite() {
            return Err(SpoError::IntegrationDiverged(
                "adaptive step produced NaN/Inf".into(),
            ));
        }
        if error > 1.0 {
            self.size = self.step * (0.9 * error.powf(-0.25)).max(0.2);
            if self.remaining - self.size >= self.remaining {
                return Err(tolerance_error());
            }
            return Ok(Verdict::Retry);
        }
        self.remaining -= self.step;
        let factor = if error > 0.0 {
            (0.9 * error.powf(-0.2)).min(5.0)
        } else {
            5.0
        };
        let mut grown = self.step * factor;
        if self.step < self.size {
            // The end of the interval cut this substep: keep the longer proposal.
            grown = grown.max(self.size);
        }
        self.size = grown.min(self.interval);
        Ok(if self.remaining <= 0.0 {
            Verdict::Finished
        } else {
            Verdict::Continue
        })
    }

    /// Return the proposal for the next trial, never longer than the outer step.
    pub(crate) fn proposal(&self) -> f64 {
        self.size
    }
}

/// Return the larger of `worst` and `ratio`, or NaN when either is NaN.
pub(crate) fn worst_ratio(worst: f64, ratio: f64) -> f64 {
    if worst.is_nan() || ratio.is_nan() {
        f64::NAN
    } else {
        worst.max(ratio)
    }
}

fn tolerance_error() -> SpoError {
    SpoError::IntegrationDiverged("adaptive step cannot meet the tolerance".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_trials_cover_exactly_the_interval() {
        let mut control = IntervalControl::new(1.0, 0.3);
        let mut covered = 0.0;
        let mut verdict = Verdict::Continue;
        while verdict != Verdict::Finished {
            let step = control.next_trial().unwrap();
            assert!(covered + step <= 1.0);
            // An error just inside the tolerance keeps the substeps short.
            verdict = control.judge(0.9).unwrap();
            covered += step;
        }
        assert!((covered - 1.0).abs() < 1e-12);
        assert!(control.proposal() <= 1.0);
    }

    #[test]
    fn a_rejected_trial_is_repeated_shorter() {
        let mut control = IntervalControl::new(1.0, 1.0);
        let first = control.next_trial().unwrap();
        assert_eq!(control.judge(16.0).unwrap(), Verdict::Retry);
        let second = control.next_trial().unwrap();
        assert!((second - first * 0.45).abs() < 1e-15);
    }

    #[test]
    fn a_cut_substep_does_not_shorten_the_proposal() {
        let mut control = IntervalControl::new(1.0, 0.6);
        control.next_trial().unwrap();
        // The error keeps the proposal at 0.6 * 0.9; the rest is cut to 0.4.
        assert_eq!(control.judge(1.0).unwrap(), Verdict::Continue);
        assert!((control.next_trial().unwrap() - 0.4).abs() < 1e-15);
        assert_eq!(control.judge(1.0).unwrap(), Verdict::Finished);
        assert!((control.proposal() - 0.54).abs() < 1e-15);
    }

    #[test]
    fn a_tolerance_out_of_reach_is_refused() {
        let mut control = IntervalControl::new(1.0, 1.0);
        let refused = (0..MAX_TRIALS).find_map(|_| {
            control.next_trial().unwrap();
            control.judge(f64::MAX).err()
        });
        assert!(refused.unwrap().to_string().contains("cannot meet"));
    }

    #[test]
    fn an_error_that_is_not_finite_is_refused() {
        for error in [f64::NAN, f64::INFINITY] {
            let mut control = IntervalControl::new(1.0, 1.0);
            control.next_trial().unwrap();
            let refused = control.judge(error).unwrap_err();
            assert!(refused.to_string().contains("NaN/Inf"));
        }
    }

    #[test]
    fn the_number_of_trials_is_limited() {
        let mut control = IntervalControl::new(1.0, 1.0e-9);
        for _ in 0..MAX_TRIALS {
            control.next_trial().unwrap();
            // 0.9 to the fifth power: the proposal stays as it is.
            control.judge(0.59049).unwrap();
        }
        let refused = control.next_trial().unwrap_err();
        assert!(refused.to_string().contains("cannot meet"));
    }

    #[test]
    fn a_ratio_that_is_not_a_number_is_not_lost() {
        assert!(worst_ratio(f64::NAN, 1.0).is_nan());
        assert!(worst_ratio(1.0, f64::NAN).is_nan());
        assert!((worst_ratio(1.0, 2.0) - 2.0).abs() < f64::EPSILON);
    }
}
