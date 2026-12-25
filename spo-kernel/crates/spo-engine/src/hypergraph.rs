// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Hypergraph coupling

use crate::phase_wrap::wrap_phase;
use rayon::prelude::*;
use spo_types::{IntegrationConfig, SpoError, SpoResult};

/// Weighted k-body oscillator interaction.
pub struct Hyperedge {
    pub nodes: Vec<usize>,
    pub strength: f64,
}

/// Kuramoto stepper with optional pairwise coupling and k-body hyperedges.
pub struct HypergraphStepper {
    n: usize,
    dt: f64,
    deriv_buf: Vec<f64>,
    sin_theta: Vec<f64>,
    cos_theta: Vec<f64>,
}

impl std::fmt::Debug for HypergraphStepper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HypergraphStepper")
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl HypergraphStepper {
    /// Create a hypergraph Kuramoto stepper for `n` oscillators.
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

    /// Advance one hypergraph Kuramoto timestep in place.
    ///
    /// # Errors
    /// Rejects mismatched dimensions, invalid node indices and non-finite inputs.
    pub fn step(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        edges: &[Hyperedge],
        knm: &[f64],
        alpha: &[f64],
        zeta: f64,
        psi: f64,
    ) -> SpoResult<()> {
        self.validate_inputs(phases, omegas, edges, knm, alpha, zeta, psi)?;
        self.compute_derivative(phases, omegas, edges, knm, alpha, zeta, psi);
        for i in 0..self.n {
            phases[i] = wrap_phase(phases[i] + self.dt * self.deriv_buf[i]);
        }
        Ok(())
    }

    /// Advance the hypergraph Kuramoto system for `n_steps` in-place timesteps.
    ///
    /// # Errors
    /// Rejects mismatched dimensions, invalid node indices and non-finite inputs.
    pub fn run(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        edges: &[Hyperedge],
        knm: &[f64],
        alpha: &[f64],
        zeta: f64,
        psi: f64,
        n_steps: usize,
    ) -> SpoResult<()> {
        self.validate_inputs(phases, omegas, edges, knm, alpha, zeta, psi)?;
        for _ in 0..n_steps {
            self.compute_derivative(phases, omegas, edges, knm, alpha, zeta, psi);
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

    fn validate_inputs(
        &self,
        phases: &[f64],
        omegas: &[f64],
        edges: &[Hyperedge],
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
        if (!knm.is_empty() && knm.len() != n * n) || (!alpha.is_empty() && alpha.len() != n * n) {
            return Err(SpoError::InvalidDimension(format!(
                "expected knm/alpha length {} got {}/{}",
                n * n,
                knm.len(),
                alpha.len()
            )));
        }
        if edges
            .iter()
            .any(|edge| edge.nodes.is_empty() || edge.nodes.iter().any(|&idx| idx >= n))
        {
            return Err(SpoError::InvalidDimension(
                "hyperedge contains empty or out-of-range nodes".into(),
            ));
        }
        if phases.iter().any(|v| !v.is_finite())
            || omegas.iter().any(|v| !v.is_finite())
            || knm.iter().any(|v| !v.is_finite())
            || alpha.iter().any(|v| !v.is_finite())
            || edges.iter().any(|edge| !edge.strength.is_finite())
            || !zeta.is_finite()
            || !psi.is_finite()
        {
            return Err(SpoError::IntegrationDiverged(
                "hypergraph step inputs contain NaN/Inf".into(),
            ));
        }
        Ok(())
    }

    fn compute_derivative(
        &mut self,
        theta: &[f64],
        omegas: &[f64],
        edges: &[Hyperedge],
        knm: &[f64],
        alpha: &[f64],
        zeta: f64,
        psi: f64,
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
        let has_pairwise = knm.len() == n * n;
        let alpha_zero = alpha.iter().all(|&a| a == 0.0);

        self.deriv_buf
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, val)| {
                let mut pw = 0.0;
                if has_pairwise {
                    let offset = i * n;
                    let k_row = &knm[offset..offset + n];
                    let ci = ct[i];
                    let si = st[i];
                    if alpha_zero {
                        let (k_chunks, k_tail) = k_row.as_chunks::<8>();
                        let (s_chunks, s_tail) = st.as_chunks::<8>();
                        let (c_chunks, c_tail) = ct.as_chunks::<8>();
                        let mut acc = 0.0;
                        for ((kc, sc), cc) in
                            k_chunks.iter().zip(s_chunks.iter()).zip(c_chunks.iter())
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
                }
                *val = omegas[i] + pw;
                if zeta != 0.0 {
                    *val += zs_psi * ct[i] - zc_psi * st[i];
                }
            });

        // Hyperedges are processed sequentially but updated onto the parallel deriv_buf
        for edge in edges {
            let k = edge.nodes.len();
            let phase_sum: f64 = edge.nodes.iter().map(|&idx| theta[idx]).sum();
            for &m in &edge.nodes {
                self.deriv_buf[m] += edge.strength * (phase_sum - (k as f64) * theta[m]).sin();
            }
        }
    }
}

/// Run hypergraph Kuramoto dynamics from an initial phase snapshot.
///
/// # Errors
/// Returns the refusal of the stepper for `n`, the timestep, a length, a node index or a
/// non-finite input.
pub fn hypergraph_run(
    phases: &[f64],
    omegas: &[f64],
    n: usize,
    edges: &[Hyperedge],
    knm: &[f64],
    alpha: &[f64],
    zeta: f64,
    psi: f64,
    dt: f64,
    n_steps: usize,
) -> SpoResult<Vec<f64>> {
    let mut s = HypergraphStepper::new(
        n,
        IntegrationConfig {
            dt,
            ..Default::default()
        },
    )?;
    let mut p = phases.to_vec();
    s.run(&mut p, omegas, edges, knm, alpha, zeta, psi, n_steps)?;
    Ok(p)
}

/// Compute the scalar Kuramoto order parameter `R` for a phase vector.
pub fn order_parameter(phases: &[f64]) -> f64 {
    crate::order_params::compute_order_parameter(phases).0
}

#[cfg(test)]
mod hypergraph_run_tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn hypergraph_run_zero_steps_returns_initial_phases() {
        let phases = vec![0.1, 0.9, 1.7];
        let omegas = vec![0.0; 3];
        let knm = vec![0.0; 9];
        let alpha = vec![0.0; 9];

        let result =
            hypergraph_run(&phases, &omegas, 3, &[], &knm, &alpha, 0.0, 0.0, 0.01, 0).unwrap();

        assert_eq!(result, phases);
    }

    #[test]
    fn hypergraph_run_advances_uncoupled_natural_frequency() {
        let phases = vec![0.2, TAU - 0.05];
        let omegas = vec![1.0, 1.0];
        let knm = vec![0.0; 4];
        let alpha = vec![0.0; 4];

        let result =
            hypergraph_run(&phases, &omegas, 2, &[], &knm, &alpha, 0.0, 0.0, 0.1, 1).unwrap();

        assert!((result[0] - 0.3).abs() < 1e-12);
        assert!((result[1] - 0.05).abs() < 1e-12);
    }

    #[test]
    fn hypergraph_run_triadic_edge_changes_participating_phases() {
        let phases = vec![0.0, 0.5, 1.0];
        let omegas = vec![0.0; 3];
        let knm = vec![0.0; 9];
        let alpha = vec![0.0; 9];
        let edges = vec![Hyperedge {
            nodes: vec![0, 1, 2],
            strength: 0.5,
        }];

        let result =
            hypergraph_run(&phases, &omegas, 3, &edges, &knm, &alpha, 0.0, 0.0, 0.1, 1).unwrap();

        assert!(result
            .iter()
            .zip(phases)
            .any(|(new, old)| (new - old).abs() > 1e-12));
    }

    #[test]
    fn hypergraph_run_returns_the_refusal_of_the_stepper() {
        let (two, four) = (vec![0.5; 2], vec![0.5; 4]);
        let outside = vec![Hyperedge {
            nodes: vec![0, 2],
            strength: 0.5,
        }];
        for (omegas, n, edges, dt) in [
            (&two, 0, vec![], 0.1),
            (&four, 2, vec![], 0.1),
            (&two, 2, outside, 0.1),
            (&two, 2, vec![], f64::NAN),
        ] {
            let result = hypergraph_run(&two, omegas, n, &edges, &four, &four, 0.0, 0.0, dt, 1);
            assert!(result.is_err());
        }
    }
}
