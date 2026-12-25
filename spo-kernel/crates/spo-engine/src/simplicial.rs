// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Simplicial coupling

use crate::phase_wrap::wrap_phase;
use rayon::prelude::*;
use spo_types::{IntegrationConfig, SpoError, SpoResult};

/// Kuramoto stepper with pairwise and all-to-all triadic coupling terms.
pub struct SimplicialStepper {
    n: usize,
    dt: f64,
    deriv_buf: Vec<f64>,
    sin_theta: Vec<f64>,
    cos_theta: Vec<f64>,
}

impl std::fmt::Debug for SimplicialStepper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SimplicialStepper")
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl SimplicialStepper {
    /// Create a simplicial Kuramoto stepper for `n` oscillators.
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
            deriv_buf: vec![0.0; n],
            sin_theta: vec![0.0; n],
            cos_theta: vec![0.0; n],
        })
    }

    /// Advance one pairwise-plus-simplicial Kuramoto timestep in place.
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
        sigma2: f64,
    ) -> SpoResult<()> {
        self.check_inputs(phases, omegas, knm, alpha, zeta, psi, sigma2)?;
        let alpha_zero = alpha.iter().all(|&a| a == 0.0);
        self.compute_derivative(phases, omegas, knm, alpha, zeta, psi, sigma2, alpha_zero);
        for i in 0..self.n {
            phases[i] = wrap_phase(phases[i] + self.dt * self.deriv_buf[i]);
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
        sigma2: f64,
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
            || !sigma2.is_finite()
        {
            return Err(SpoError::IntegrationDiverged(
                "simplicial step inputs contain NaN/Inf".into(),
            ));
        }
        Ok(())
    }

    /// Advance the simplicial Kuramoto system for `n_steps` in-place timesteps.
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
        sigma2: f64,
        n_steps: usize,
    ) -> SpoResult<()> {
        self.check_inputs(phases, omegas, knm, alpha, zeta, psi, sigma2)?;
        let alpha_zero = alpha.iter().all(|&a| a == 0.0);
        for _ in 0..n_steps {
            self.compute_derivative(phases, omegas, knm, alpha, zeta, psi, sigma2, alpha_zero);
            for i in 0..self.n {
                phases[i] = wrap_phase(phases[i] + self.dt * self.deriv_buf[i]);
            }
        }
        Ok(())
    }

    /// Return the current Kuramoto order parameter `(R, psi)` from cached phases.
    pub fn order_parameter(&self) -> (f64, f64) {
        crate::order_params::compute_order_parameter_from_sincos(&self.sin_theta, &self.cos_theta)
    }

    fn compute_derivative(
        &mut self,
        theta: &[f64],
        omegas: &[f64],
        knm: &[f64],
        alpha: &[f64],
        zeta: f64,
        psi: f64,
        sigma2: f64,
        alpha_zero: bool,
    ) {
        let n = self.n;
        for i in 0..n {
            let (s, c) = theta[i].sin_cos();
            self.sin_theta[i] = s;
            self.cos_theta[i] = c;
        }
        let (zs_psi, zc_psi) = if zeta != 0.0 {
            let (s, c) = psi.sin_cos();
            (zeta * s, zeta * c)
        } else {
            (0.0, 0.0)
        };
        let st = &*self.sin_theta;
        let ct = &*self.cos_theta;
        let (gs, gc) = if sigma2 != 0.0 && n >= 3 {
            (st.iter().sum::<f64>(), ct.iter().sum::<f64>())
        } else {
            (0.0, 0.0)
        };
        let inv_n2 = if n > 0 {
            sigma2 / (n as f64 * n as f64)
        } else {
            0.0
        };

        self.deriv_buf
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, val)| {
                let offset = i * n;
                let k_row = &knm[offset..offset + n];
                let ci = ct[i];
                let si = st[i];
                let mut pw = 0.0;
                if alpha_zero {
                    let (k_chunks, k_tail) = k_row.as_chunks::<8>();
                    let (s_chunks, s_tail) = st.as_chunks::<8>();
                    let (c_chunks, c_tail) = ct.as_chunks::<8>();
                    let mut acc = 0.0;
                    for ((kc, sc), cc) in k_chunks.iter().zip(s_chunks.iter()).zip(c_chunks.iter())
                    {
                        acc += kc[0] * (sc[0] * ci - cc[0] * si)
                            + kc[1] * (sc[1] * ci - cc[1] * si)
                            + kc[2] * (sc[2] * ci - cc[2] * si)
                            + kc[3] * (sc[3] * ci - cc[3] * si)
                            + kc[4] * (sc[4] * ci - cc[4] * si)
                            + kc[5] * (sc[5] * ci - cc[5] * si)
                            + kc[6] * (sc[6] * ci - cc[6] * si)
                            + kc[7] * (sc[7] * ci - cc[7] * si);
                    }
                    pw = acc;
                    for ((&kj, &sj), &cj) in k_tail.iter().zip(s_tail).zip(c_tail) {
                        pw += kj * (sj * ci - cj * si);
                    }
                } else {
                    for j in 0..n {
                        pw += k_row[j] * (theta[j] - theta[i] - alpha[offset + j]).sin();
                    }
                }
                *val = omegas[i] + pw;
                if sigma2 != 0.0 && n >= 3 {
                    *val += 2.0 * (gs * ci - gc * si) * (gc * ci + gs * si) * inv_n2;
                }
                if zeta != 0.0 {
                    *val += zs_psi * ci - zc_psi * si;
                }
            });
    }
}

/// Run pairwise-plus-simplicial Kuramoto dynamics from initial phases.
///
/// # Errors
/// Returns the refusal of the stepper for an empty snapshot, the timestep, a length or a
/// non-finite input.
pub fn simplicial_run(
    phases: &[f64],
    omegas: &[f64],
    knm: &[f64],
    alpha: &[f64],
    zeta: f64,
    psi: f64,
    sigma2: f64,
    dt: f64,
    n_steps: usize,
) -> SpoResult<Vec<f64>> {
    let n = phases.len();
    let mut s = SimplicialStepper::new(
        n,
        IntegrationConfig {
            dt,
            ..Default::default()
        },
    )?;
    let mut p = phases.to_vec();
    s.run(&mut p, omegas, knm, alpha, zeta, psi, sigma2, n_steps)?;
    Ok(p)
}

#[cfg(test)]
mod simplicial_run_tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn simplicial_run_zero_steps_returns_initial_phases() {
        let phases = vec![0.1, 0.9, 1.7];
        let omegas = vec![0.0; 3];
        let knm = vec![0.0; 9];
        let alpha = vec![0.0; 9];

        let result =
            simplicial_run(&phases, &omegas, &knm, &alpha, 0.0, 0.0, 0.0, 0.01, 0).unwrap();

        assert_eq!(result, phases);
    }

    #[test]
    fn simplicial_run_advances_uncoupled_natural_frequency() {
        let phases = vec![0.2, TAU - 0.05];
        let omegas = vec![1.0, 1.0];
        let knm = vec![0.0; 4];
        let alpha = vec![0.0; 4];

        let result = simplicial_run(&phases, &omegas, &knm, &alpha, 0.0, 0.0, 0.0, 0.1, 1).unwrap();

        assert!((result[0] - 0.3).abs() < 1e-12);
        assert!((result[1] - 0.05).abs() < 1e-12);
    }

    #[test]
    fn simplicial_run_triadic_term_changes_phases() {
        let phases = vec![0.0, 0.5, 1.0];
        let omegas = vec![0.0; 3];
        let knm = vec![0.0; 9];
        let alpha = vec![0.0; 9];

        let result = simplicial_run(&phases, &omegas, &knm, &alpha, 0.0, 0.0, 0.5, 0.1, 1).unwrap();

        assert!(result
            .iter()
            .zip(phases)
            .any(|(new, old)| (new - old).abs() > 1e-12));
    }

    #[test]
    fn simplicial_run_refuses_wrong_inputs_even_without_a_timestep() {
        let (two, four) = (vec![0.5; 2], vec![0.5; 4]);
        for n_steps in [0, 1] {
            for (phases, omegas, knm, alpha, sigma2) in [
                (&vec![], &vec![], &vec![], &vec![], 0.0),
                (&two, &four, &four, &four, 0.0),
                (&two, &two, &two, &four, 0.0),
                (&two, &two, &four, &two, 0.0),
                (&two, &two, &four, &four, f64::NAN),
            ] {
                let result =
                    simplicial_run(phases, omegas, knm, alpha, 0.0, 0.0, sigma2, 0.1, n_steps);
                assert!(result.is_err());
            }
        }
    }
}
