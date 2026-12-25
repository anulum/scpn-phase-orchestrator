// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Phase on the half-open circle

//! One phase in `[0, 2π)` and the shortest step between two phases, shared by the engines.

use std::f64::consts::{PI, TAU};

/// Return `phase` in `[0, 2π)` with a positive zero.
///
/// The remainder of a negative rounding error rounds up to `2π`; that value is
/// the same point as zero and is returned as zero. A phase that is not finite
/// stays not finite for the check of the caller.
pub(crate) fn wrap_phase(phase: f64) -> f64 {
    let wrapped = phase.rem_euclid(TAU);
    if wrapped >= TAU || wrapped == 0.0 {
        0.0
    } else {
        wrapped
    }
}

/// Return `step` less whole turns, in `[-π, π]`.
///
/// The remainder is exact and keeps the sign of `step`, so half a turn stays on its
/// side and a step within half a turn is returned unchanged, however large others are.
pub(crate) fn shortest_step(step: f64) -> f64 {
    let rest = step % TAU;
    if rest > PI {
        rest - TAU
    } else if rest < -PI {
        rest + TAU
    } else {
        rest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_within_half_a_turn_is_unchanged() {
        for step in [0.0, -0.0, 1e-17, 1.5, -3.0, PI, -PI] {
            assert_eq!(shortest_step(step).to_bits(), step.to_bits(), "{step}");
        }
    }

    #[test]
    fn a_longer_step_loses_its_whole_turns() {
        assert_eq!(shortest_step(4.0), 4.0 - TAU);
        assert_eq!(shortest_step(-4.0), TAU - 4.0);
        for turns in [1.0, 7.0, 1e6] {
            assert!((shortest_step(turns * TAU + 0.5) - 0.5).abs() < 1e-8);
        }
        assert!((shortest_step(1e9).sin() - 1e9_f64.sin()).abs() < 1e-6);
    }

    #[test]
    fn a_step_of_any_finite_size_gives_a_short_one() {
        for step in [1e9, -1e17, 1e300, -f64::MAX] {
            let short = shortest_step(step);
            assert!((-PI..=PI).contains(&short), "{step} gives {short}");
        }
        assert!(shortest_step(f64::INFINITY).is_nan() && shortest_step(f64::NAN).is_nan());
    }

    #[test]
    fn a_rounding_error_below_zero_is_zero() {
        assert_eq!((-1e-17_f64).rem_euclid(TAU), TAU);
        for phase in [-1e-17, -0.0, 0.0, TAU, -TAU, 3.0 * TAU, -5e-324] {
            assert_eq!(wrap_phase(phase).to_bits(), 0.0_f64.to_bits(), "{phase}");
        }
    }

    #[test]
    fn other_phases_keep_their_remainder() {
        for phase in [1e-17, 1.5, 6.0, -1.0, 40.0, -1e6, 1e300] {
            assert_eq!(wrap_phase(phase), phase.rem_euclid(TAU));
            assert!((0.0..TAU).contains(&wrap_phase(phase)));
        }
        assert!(wrap_phase(f64::NAN).is_nan() && wrap_phase(f64::INFINITY).is_nan());
    }
}
