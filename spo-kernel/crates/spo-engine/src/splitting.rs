// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Strang splitting integrator (Sequential Fixed)

use crate::phase_wrap::wrap_phase;
use spo_types::{IntegrationConfig, SpoError, SpoResult};

/// Strang-split Kuramoto stepper with RK4 coupling substep.
pub struct SplittingStepper {
    n: usize,
    dt: f64,
    k1: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
    k4: Vec<f64>,
    tmp_p: Vec<f64>,
    sin_theta: Vec<f64>,
    cos_theta: Vec<f64>,
}

impl std::fmt::Debug for SplittingStepper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SplittingStepper")
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl SplittingStepper {
    /// Create a Strang-splitting Kuramoto stepper for `n` oscillators.
    ///
    /// # Errors
    /// Returns `InvalidDimension` when `n` is zero and propagates integration
    /// configuration validation failures.
    pub fn new(n: usize, config: IntegrationConfig) -> SpoResult<Self> {
        if n == 0 {
            return Err(SpoError::InvalidDimension("n must be > 0".into()));
        }
        config.validate()?;
        Ok(Self {
            n,
            dt: config.dt,
            k1: vec![0.0; n],
            k2: vec![0.0; n],
            k3: vec![0.0; n],
            k4: vec![0.0; n],
            tmp_p: vec![0.0; n],
            sin_theta: vec![0.0; n],
            cos_theta: vec![0.0; n],
        })
    }

    /// Advance one Strang-split Kuramoto timestep in place.
    ///
    /// # Errors
    /// Returns `InvalidDimension` for an input of another length and
    /// `IntegrationDiverged` for a non-finite one.
    pub fn step(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        knm: &[f64],
        alpha: &[f64],
        zeta: f64,
        psi: f64,
    ) -> SpoResult<()> {
        let n = self.n;
        let dt = self.dt;
        self.check_inputs(phases, omegas, knm, alpha, zeta, psi)?;
        let half_dt = 0.5 * dt;
        let alpha_zero = alpha.iter().all(|&a| a == 0.0);

        for i in 0..n {
            phases[i] = wrap_phase(phases[i] + half_dt * omegas[i]);
        }
        self.rk4_coupling(phases, knm, alpha, zeta, psi, dt, alpha_zero);
        for i in 0..n {
            phases[i] = wrap_phase(phases[i] + half_dt * omegas[i]);
        }
        Ok(())
    }

    /// Refuse inputs of another length than `n` asks for, and non-finite ones.
    fn check_inputs(
        &self,
        phases: &[f64],
        omegas: &[f64],
        knm: &[f64],
        alpha: &[f64],
        zeta: f64,
        psi: f64,
    ) -> SpoResult<()> {
        let n = self.n;
        if phases.len() != n || omegas.len() != n {
            return Err(SpoError::InvalidDimension(format!(
                "expected phases and omegas length {n}, got {}/{}",
                phases.len(),
                omegas.len()
            )));
        }
        if knm.len() != n * n || alpha.len() != n * n {
            return Err(SpoError::InvalidDimension(format!(
                "expected knm/alpha length {} got {}/{}",
                n * n,
                knm.len(),
                alpha.len()
            )));
        }
        if phases.iter().any(|v| !v.is_finite())
            || omegas.iter().any(|v| !v.is_finite())
            || knm.iter().any(|v| !v.is_finite())
            || alpha.iter().any(|v| !v.is_finite())
            || !zeta.is_finite()
            || !psi.is_finite()
        {
            return Err(SpoError::IntegrationDiverged(
                "splitting step inputs contain NaN/Inf".into(),
            ));
        }
        Ok(())
    }

    /// Advance the Strang-split Kuramoto system for `n_steps` timesteps.
    ///
    /// # Errors
    /// Returns `InvalidDimension` for an input of another length and
    /// `IntegrationDiverged` for a non-finite one, before the first timestep.
    pub fn run(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        knm: &[f64],
        alpha: &[f64],
        zeta: f64,
        psi: f64,
        n_steps: usize,
    ) -> SpoResult<()> {
        self.check_inputs(phases, omegas, knm, alpha, zeta, psi)?;
        let alpha_zero = alpha.iter().all(|&a| a == 0.0);
        for _ in 0..n_steps {
            self.step_with_alpha(phases, omegas, knm, alpha, zeta, psi, alpha_zero)?;
        }
        Ok(())
    }

    fn step_with_alpha(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        knm: &[f64],
        alpha: &[f64],
        zeta: f64,
        psi: f64,
        alpha_zero: bool,
    ) -> SpoResult<()> {
        let n = self.n;
        let dt = self.dt;
        let half_dt = 0.5 * dt;
        for i in 0..n {
            phases[i] = wrap_phase(phases[i] + half_dt * omegas[i]);
        }
        self.rk4_coupling(phases, knm, alpha, zeta, psi, dt, alpha_zero);
        for i in 0..n {
            phases[i] = wrap_phase(phases[i] + half_dt * omegas[i]);
        }
        Ok(())
    }

    /// Return the current Kuramoto order parameter `(R, psi)` from cached phases.
    pub fn order_parameter(&self) -> (f64, f64) {
        crate::order_params::compute_order_parameter_from_sincos(&self.sin_theta, &self.cos_theta)
    }

    fn rk4_coupling(
        &mut self,
        p: &mut [f64],
        knm: &[f64],
        alpha: &[f64],
        zeta: f64,
        psi: f64,
        dt: f64,
        alpha_zero: bool,
    ) {
        let n = self.n;
        compute_coupling_deriv(
            n,
            p,
            knm,
            alpha,
            zeta,
            psi,
            alpha_zero,
            &mut self.sin_theta,
            &mut self.cos_theta,
            &mut self.k1,
        );
        for i in 0..n {
            self.tmp_p[i] = wrap_phase(p[i] + 0.5 * dt * self.k1[i]);
        }
        compute_coupling_deriv(
            n,
            &self.tmp_p,
            knm,
            alpha,
            zeta,
            psi,
            alpha_zero,
            &mut self.sin_theta,
            &mut self.cos_theta,
            &mut self.k2,
        );
        for i in 0..n {
            self.tmp_p[i] = wrap_phase(p[i] + 0.5 * dt * self.k2[i]);
        }
        compute_coupling_deriv(
            n,
            &self.tmp_p,
            knm,
            alpha,
            zeta,
            psi,
            alpha_zero,
            &mut self.sin_theta,
            &mut self.cos_theta,
            &mut self.k3,
        );
        for i in 0..n {
            self.tmp_p[i] = wrap_phase(p[i] + dt * self.k3[i]);
        }
        compute_coupling_deriv(
            n,
            &self.tmp_p,
            knm,
            alpha,
            zeta,
            psi,
            alpha_zero,
            &mut self.sin_theta,
            &mut self.cos_theta,
            &mut self.k4,
        );
        let dt6 = dt / 6.0;
        for i in 0..n {
            p[i] = wrap_phase(
                p[i] + dt6 * (self.k1[i] + 2.0 * self.k2[i] + 2.0 * self.k3[i] + self.k4[i]),
            );
        }
    }
}

fn compute_coupling_deriv(
    n: usize,
    theta: &[f64],
    knm: &[f64],
    alpha: &[f64],
    zeta: f64,
    psi: f64,
    alpha_zero: bool,
    sin_theta: &mut [f64],
    cos_theta: &mut [f64],
    out: &mut [f64],
) {
    for i in 0..n {
        let (s, c) = theta[i].sin_cos();
        sin_theta[i] = s;
        cos_theta[i] = c;
    }
    let (zs_psi, zc_psi) = if zeta != 0.0 {
        let (s, c) = psi.sin_cos();
        (zeta * s, zeta * c)
    } else {
        (0.0, 0.0)
    };
    for i in 0..n {
        let offset = i * n;
        let ci = cos_theta[i];
        let si = sin_theta[i];
        let mut acc = 0.0;
        if alpha_zero {
            for j in 0..n {
                acc += knm[offset + j] * (sin_theta[j] * ci - cos_theta[j] * si);
            }
        } else {
            for j in 0..n {
                acc += knm[offset + j] * (theta[j] - theta[i] - alpha[offset + j]).sin();
            }
        }
        out[i] = acc;
        if zeta != 0.0 {
            out[i] += zs_psi * ci - zc_psi * si;
        }
    }
}

/// Run Strang-split Kuramoto dynamics from an initial phase snapshot.
///
/// # Errors
/// Returns the refusal of the stepper for an empty snapshot, the timestep, a length or a
/// non-finite input.
pub fn splitting_run(
    phases: &[f64],
    omegas: &[f64],
    knm: &[f64],
    alpha: &[f64],
    zeta: f64,
    psi: f64,
    dt: f64,
    n_steps: usize,
) -> SpoResult<Vec<f64>> {
    let n = phases.len();
    let mut s = SplittingStepper::new(
        n,
        IntegrationConfig {
            dt,
            ..Default::default()
        },
    )?;
    let mut p = phases.to_vec();
    s.run(&mut p, omegas, knm, alpha, zeta, psi, n_steps)?;
    Ok(p)
}

#[cfg(test)]
mod splitting_run_tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn splitting_run_zero_steps_returns_initial_phases() {
        let phases = vec![0.1, 0.9];
        let omegas = vec![0.0, 0.0];
        let knm = vec![0.0; 4];
        let alpha = vec![0.0; 4];

        let result = splitting_run(&phases, &omegas, &knm, &alpha, 0.0, 0.0, 0.01, 0).unwrap();

        assert_eq!(result, phases);
    }

    #[test]
    fn splitting_run_advances_uncoupled_natural_frequency() {
        let phases = vec![0.2, TAU - 0.05];
        let omegas = vec![1.0, 1.0];
        let knm = vec![0.0; 4];
        let alpha = vec![0.0; 4];

        let result = splitting_run(&phases, &omegas, &knm, &alpha, 0.0, 0.0, 0.1, 1).unwrap();

        assert!((result[0] - 0.3).abs() < 1e-12);
        assert!((result[1] - 0.05).abs() < 1e-12);
    }

    #[test]
    fn splitting_run_pairwise_coupling_changes_phases() {
        let phases = vec![0.0, 1.0];
        let omegas = vec![0.0, 0.0];
        let knm = vec![0.0, 0.5, 0.5, 0.0];
        let alpha = vec![0.0; 4];

        let result = splitting_run(&phases, &omegas, &knm, &alpha, 0.0, 0.0, 0.1, 1).unwrap();

        assert!(result
            .iter()
            .zip(phases)
            .any(|(new, old)| (new - old).abs() > 1e-12));
    }

    #[test]
    fn splitting_run_refuses_wrong_inputs_even_without_a_timestep() {
        let (two, four) = (vec![0.5; 2], vec![0.5; 4]);
        for n_steps in [0, 1] {
            for (phases, omegas, knm, alpha, zeta) in [
                (&vec![], &vec![], &vec![], &vec![], 0.0),
                (&two, &four, &four, &four, 0.0),
                (&two, &two, &two, &four, 0.0),
                (&two, &two, &four, &two, 0.0),
                (&two, &two, &four, &four, f64::NAN),
            ] {
                let result = splitting_run(phases, omegas, knm, alpha, zeta, 0.0, 0.1, n_steps);
                assert!(result.is_err());
            }
        }
    }
}
