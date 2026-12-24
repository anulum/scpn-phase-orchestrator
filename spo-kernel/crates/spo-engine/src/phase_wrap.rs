// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Phase on the half-open circle

//! One phase in `[0, 2π)`, shared by the engines.

use std::f64::consts::TAU;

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

#[cfg(test)]
mod tests {
    use super::*;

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
