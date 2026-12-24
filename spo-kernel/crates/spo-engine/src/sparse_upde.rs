// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Sparse UPDE solver

use crate::adaptive_step::{worst_ratio, IntervalControl, Verdict};
use crate::dp_tableau as dp;
use crate::plasticity::PlasticityModel;
use spo_types::{IntegrationConfig, Method, SpoError, SpoResult};

/// Sparse Kuramoto UPDE stepper over CSR coupling rows.
pub struct SparseUPDEStepper {
    n: usize,
    dt: f64,
    n_substeps: u32,
    method: Method,
    atol: f64,
    rtol: f64,
    last_dt: f64,
    deriv_buf: Vec<f64>,
    k1: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
    k4: Vec<f64>,
    k5: Vec<f64>,
    k6: Vec<f64>,
    k7: Vec<f64>,
    y5: Vec<f64>,
    tmp_phases: Vec<f64>,
    pub sin_theta: Vec<f64>,
    pub cos_theta: Vec<f64>,
    pub plasticity: Option<PlasticityModel>,
    pub modulator: f64,
}

impl std::fmt::Debug for SparseUPDEStepper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SparseUPDEStepper")
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl SparseUPDEStepper {
    /// Create a sparse Kuramoto UPDE stepper for `n` oscillators.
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
            n_substeps: config.n_substeps,
            method: config.method,
            atol: config.atol,
            rtol: config.rtol,
            last_dt: config.dt,
            deriv_buf: vec![0.0; n],
            k1: vec![0.0; n],
            k2: vec![0.0; n],
            k3: vec![0.0; n],
            k4: vec![0.0; n],
            k5: vec![0.0; n],
            k6: vec![0.0; n],
            k7: vec![0.0; n],
            y5: vec![0.0; n],
            tmp_phases: vec![0.0; n],
            sin_theta: vec![0.0; n],
            cos_theta: vec![0.0; n],
            plasticity: None,
            modulator: 1.0,
        })
    }

    /// Advance one sparse UPDE timestep in place.
    ///
    /// Finite phase remainders lie in `[0, TAU)`; a rounded upper endpoint
    /// and either sign of zero publish as positive zero.
    ///
    /// # Errors
    /// Returns `InvalidDimension` for inconsistent phase/CSR shapes, invalid
    /// row pointers or out-of-range column indices. Returns `IntegrationDiverged`
    /// for non-finite phase, frequency, coupling, lag or drive inputs or outputs.
    /// A divergent step preserves caller phases and the adaptive-step proposal.
    pub fn step(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        row_ptr: &[usize],
        col_indices: &[usize],
        knm_values: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha_values: &[f64],
    ) -> SpoResult<()> {
        let n = self.n;
        if phases.len() != n || omegas.len() != n {
            return Err(SpoError::InvalidDimension(format!(
                "expected {n}, got phases={} omegas={}",
                phases.len(),
                omegas.len()
            )));
        }
        if row_ptr.len() != n + 1 {
            return Err(SpoError::InvalidDimension(format!(
                "expected row_ptr length {} got {}",
                n + 1,
                row_ptr.len()
            )));
        }
        if col_indices.len() != knm_values.len() || col_indices.len() != alpha_values.len() {
            return Err(SpoError::InvalidDimension(format!(
                "sparse edge arrays must match: col_indices={} knm_values={} alpha_values={}",
                col_indices.len(),
                knm_values.len(),
                alpha_values.len()
            )));
        }
        if row_ptr.first().copied().unwrap_or_default() != 0
            || row_ptr.last().copied().unwrap_or_default() != col_indices.len()
        {
            return Err(SpoError::InvalidDimension(
                "row_ptr must start at 0 and end at col_indices length".into(),
            ));
        }
        if row_ptr.windows(2).any(|w| w[1] < w[0]) {
            return Err(SpoError::InvalidDimension(
                "row_ptr must be monotonic non-decreasing".into(),
            ));
        }
        if col_indices.iter().any(|&idx| idx >= n) {
            return Err(SpoError::InvalidDimension(
                "col_indices contains out-of-range index".into(),
            ));
        }
        if phases.iter().chain(omegas).any(|v| !v.is_finite())
            || knm_values.iter().any(|v| !v.is_finite())
            || alpha_values.iter().any(|v| !v.is_finite())
            || !zeta.is_finite()
            || !psi.is_finite()
        {
            return Err(SpoError::IntegrationDiverged(
                "sparse step inputs contain NaN/Inf".into(),
            ));
        }
        let alpha_zero = alpha_values.iter().all(|&a| a == 0.0);
        let previous_phases = phases.to_vec();
        let previous_dt = self.last_dt;
        let previous_sin = self.sin_theta.clone();
        let previous_cos = self.cos_theta.clone();
        let mut outcome = Ok(());
        match self.method {
            Method::RK45 => {
                outcome = self.rk45_step(
                    phases,
                    omegas,
                    row_ptr,
                    col_indices,
                    knm_values,
                    zeta,
                    psi,
                    alpha_values,
                    alpha_zero,
                );
            }
            _ => {
                let sub_dt = self.dt / f64::from(self.n_substeps);
                for _ in 0..self.n_substeps {
                    match self.method {
                        Method::Euler => {
                            self.euler_step(
                                phases,
                                omegas,
                                row_ptr,
                                col_indices,
                                knm_values,
                                zeta,
                                psi,
                                alpha_values,
                                sub_dt,
                                alpha_zero,
                            );
                        }
                        Method::RK4 => {
                            self.rk4_step(
                                phases,
                                omegas,
                                row_ptr,
                                col_indices,
                                knm_values,
                                zeta,
                                psi,
                                alpha_values,
                                sub_dt,
                                alpha_zero,
                            );
                        }
                        Method::RK45 => unreachable!(),
                    }
                }
            }
        }
        wrap_phases(phases);
        if outcome.is_ok() && phases.iter().any(|phase| !phase.is_finite()) {
            outcome = Err(SpoError::IntegrationDiverged(
                "output phases contain NaN/Inf".into(),
            ));
        }
        if outcome.is_err() {
            phases.copy_from_slice(&previous_phases);
            self.last_dt = previous_dt;
            self.sin_theta.copy_from_slice(&previous_sin);
            self.cos_theta.copy_from_slice(&previous_cos);
            return outcome;
        }
        if let Some(ref plast) = self.plasticity {
            plast.update_sparse(
                &self.sin_theta,
                &self.cos_theta,
                row_ptr,
                col_indices,
                knm_values,
                self.modulator,
                self.dt,
            );
        }
        Ok(())
    }

    /// Advance the sparse UPDE system for `n_steps` in-place timesteps.
    ///
    /// # Errors
    /// Propagates any error returned by [`Self::step`].
    pub fn run(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        row_ptr: &[usize],
        col_indices: &[usize],
        knm_values: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha_values: &[f64],
        n_steps: u64,
    ) -> SpoResult<()> {
        for _ in 0..n_steps {
            self.step(
                phases,
                omegas,
                row_ptr,
                col_indices,
                knm_values,
                zeta,
                psi,
                alpha_values,
            )?;
        }
        Ok(())
    }

    /// Return the configured oscillator count.
    pub fn n(&self) -> usize {
        self.n
    }
    /// Return the RK45 next-step proposal or configured fixed timestep.
    pub fn last_dt(&self) -> f64 {
        self.last_dt
    }

    /// Return the Kuramoto order parameter `(R, psi)` from cached stage phases.
    ///
    /// Euler caches the input of its final substep, RK4 its final k4 stage,
    /// and RK45 its final y5 stage before wrapping. Compute from the returned
    /// phase vector when the diagnostic must describe that wrapped output.
    pub fn order_parameter(&self) -> (f64, f64) {
        crate::order_params::compute_order_parameter_from_sincos(&self.sin_theta, &self.cos_theta)
    }

    fn euler_step(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        row_ptr: &[usize],
        col_indices: &[usize],
        knm_values: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha_values: &[f64],
        dt: f64,
        alpha_zero: bool,
    ) {
        compute_derivative(
            self.n,
            phases,
            &mut self.sin_theta,
            &mut self.cos_theta,
            omegas,
            row_ptr,
            col_indices,
            knm_values,
            zeta,
            psi,
            alpha_values,
            alpha_zero,
            &mut self.deriv_buf,
        );
        for i in 0..self.n {
            phases[i] += dt * self.deriv_buf[i];
        }
    }

    fn rk4_step(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        row_ptr: &[usize],
        col_indices: &[usize],
        knm_values: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha_values: &[f64],
        dt: f64,
        alpha_zero: bool,
    ) {
        #[allow(unused_variables)]
        let n = self.n;
        compute_derivative(
            n,
            phases,
            &mut self.sin_theta,
            &mut self.cos_theta,
            omegas,
            row_ptr,
            col_indices,
            knm_values,
            zeta,
            psi,
            alpha_values,
            alpha_zero,
            &mut self.k1,
        );
        for i in 0..n {
            self.tmp_phases[i] = phases[i] + 0.5 * dt * self.k1[i];
        }
        compute_derivative(
            n,
            &self.tmp_phases,
            &mut self.sin_theta,
            &mut self.cos_theta,
            omegas,
            row_ptr,
            col_indices,
            knm_values,
            zeta,
            psi,
            alpha_values,
            alpha_zero,
            &mut self.k2,
        );
        for i in 0..n {
            self.tmp_phases[i] = phases[i] + 0.5 * dt * self.k2[i];
        }
        compute_derivative(
            n,
            &self.tmp_phases,
            &mut self.sin_theta,
            &mut self.cos_theta,
            omegas,
            row_ptr,
            col_indices,
            knm_values,
            zeta,
            psi,
            alpha_values,
            alpha_zero,
            &mut self.k3,
        );
        for i in 0..n {
            self.tmp_phases[i] = phases[i] + dt * self.k3[i];
        }
        compute_derivative(
            n,
            &self.tmp_phases,
            &mut self.sin_theta,
            &mut self.cos_theta,
            omegas,
            row_ptr,
            col_indices,
            knm_values,
            zeta,
            psi,
            alpha_values,
            alpha_zero,
            &mut self.k4,
        );
        let dt6 = dt / 6.0;
        for i in 0..n {
            phases[i] += dt6 * (self.k1[i] + 2.0 * self.k2[i] + 2.0 * self.k3[i] + self.k4[i]);
        }
    }

    fn rk45_step(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        row_ptr: &[usize],
        col_indices: &[usize],
        knm_values: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha_values: &[f64],
        alpha_zero: bool,
    ) -> SpoResult<()> {
        #[allow(unused_variables)]
        let n = self.n;
        let mut control = IntervalControl::new(self.dt, self.last_dt);
        loop {
            let dt = control.next_trial()?;
            compute_derivative(
                n,
                phases,
                &mut self.sin_theta,
                &mut self.cos_theta,
                omegas,
                row_ptr,
                col_indices,
                knm_values,
                zeta,
                psi,
                alpha_values,
                alpha_zero,
                &mut self.k1,
            );
            for i in 0..n {
                self.tmp_phases[i] = phases[i] + dt * dp::A21 * self.k1[i];
            }
            compute_derivative(
                n,
                &self.tmp_phases,
                &mut self.sin_theta,
                &mut self.cos_theta,
                omegas,
                row_ptr,
                col_indices,
                knm_values,
                zeta,
                psi,
                alpha_values,
                alpha_zero,
                &mut self.k2,
            );
            for i in 0..n {
                self.tmp_phases[i] = phases[i] + dt * (dp::A31 * self.k1[i] + dp::A32 * self.k2[i]);
            }
            compute_derivative(
                n,
                &self.tmp_phases,
                &mut self.sin_theta,
                &mut self.cos_theta,
                omegas,
                row_ptr,
                col_indices,
                knm_values,
                zeta,
                psi,
                alpha_values,
                alpha_zero,
                &mut self.k3,
            );
            for i in 0..n {
                self.tmp_phases[i] = phases[i]
                    + dt * (dp::A41 * self.k1[i] + dp::A42 * self.k2[i] + dp::A43 * self.k3[i]);
            }
            compute_derivative(
                n,
                &self.tmp_phases,
                &mut self.sin_theta,
                &mut self.cos_theta,
                omegas,
                row_ptr,
                col_indices,
                knm_values,
                zeta,
                psi,
                alpha_values,
                alpha_zero,
                &mut self.k4,
            );
            for i in 0..n {
                self.tmp_phases[i] = phases[i]
                    + dt * (dp::A51 * self.k1[i]
                        + dp::A52 * self.k2[i]
                        + dp::A53 * self.k3[i]
                        + dp::A54 * self.k4[i]);
            }
            compute_derivative(
                n,
                &self.tmp_phases,
                &mut self.sin_theta,
                &mut self.cos_theta,
                omegas,
                row_ptr,
                col_indices,
                knm_values,
                zeta,
                psi,
                alpha_values,
                alpha_zero,
                &mut self.k5,
            );
            for i in 0..n {
                self.tmp_phases[i] = phases[i]
                    + dt * (dp::A61 * self.k1[i]
                        + dp::A62 * self.k2[i]
                        + dp::A63 * self.k3[i]
                        + dp::A64 * self.k4[i]
                        + dp::A65 * self.k5[i]);
            }
            compute_derivative(
                n,
                &self.tmp_phases,
                &mut self.sin_theta,
                &mut self.cos_theta,
                omegas,
                row_ptr,
                col_indices,
                knm_values,
                zeta,
                psi,
                alpha_values,
                alpha_zero,
                &mut self.k6,
            );
            for i in 0..n {
                self.y5[i] = phases[i]
                    + dt * (dp::B5[0] * self.k1[i]
                        + dp::B5[2] * self.k3[i]
                        + dp::B5[3] * self.k4[i]
                        + dp::B5[4] * self.k5[i]
                        + dp::B5[5] * self.k6[i]);
            }
            compute_derivative(
                n,
                &self.y5,
                &mut self.sin_theta,
                &mut self.cos_theta,
                omegas,
                row_ptr,
                col_indices,
                knm_values,
                zeta,
                psi,
                alpha_values,
                alpha_zero,
                &mut self.k7,
            );
            let mut err_norm: f64 = 0.0;
            for i in 0..n {
                let y4 = phases[i]
                    + dt * (dp::B4[0] * self.k1[i]
                        + dp::B4[2] * self.k3[i]
                        + dp::B4[3] * self.k4[i]
                        + dp::B4[4] * self.k5[i]
                        + dp::B4[5] * self.k6[i]
                        + dp::B4[6] * self.k7[i]);
                let err_i = (self.y5[i] - y4).abs();
                let scale = self.atol + self.rtol * phases[i].abs().max(self.y5[i].abs());
                err_norm = worst_ratio(err_norm, err_i / scale);
            }
            match control.judge(err_norm)? {
                Verdict::Retry => {}
                Verdict::Continue => phases.copy_from_slice(&self.y5[..n]),
                Verdict::Finished => {
                    phases.copy_from_slice(&self.y5[..n]);
                    self.last_dt = control.proposal();
                    return Ok(());
                }
            }
        }
    }
}

fn compute_derivative(
    n: usize,
    theta: &[f64],
    sin_theta: &mut [f64],
    cos_theta: &mut [f64],
    omegas: &[f64],
    row_ptr: &[usize],
    col_indices: &[usize],
    knm_values: &mut [f64],
    zeta: f64,
    psi: f64,
    alpha_values: &[f64],
    alpha_zero: bool,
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
    if alpha_zero {
        for i in 0..n {
            let mut coupling_sum = 0.0;
            let start = row_ptr[i];
            let end = row_ptr[i + 1];
            let ci = cos_theta[i];
            let si = sin_theta[i];
            for idx in start..end {
                let j = col_indices[idx];
                coupling_sum += knm_values[idx] * (sin_theta[j] * ci - cos_theta[j] * si);
            }
            out[i] = omegas[i] + coupling_sum;
            if zeta != 0.0 {
                out[i] += zs_psi * ci - zc_psi * si;
            }
        }
    } else {
        for i in 0..n {
            let mut coupling_sum = 0.0;
            let start = row_ptr[i];
            let end = row_ptr[i + 1];
            let ci = cos_theta[i];
            let si = sin_theta[i];
            for idx in start..end {
                let j = col_indices[idx];
                coupling_sum += knm_values[idx] * (theta[j] - theta[i] - alpha_values[idx]).sin();
            }
            out[i] = omegas[i] + coupling_sum;
            if zeta != 0.0 {
                out[i] += zs_psi * ci - zc_psi * si;
            }
        }
    }
}

fn wrap_phases(phases: &mut [f64]) {
    for p in phases.iter_mut() {
        *p = p.rem_euclid(std::f64::consts::TAU);
        if *p >= std::f64::consts::TAU || *p == 0.0 {
            *p = 0.0;
        }
    }
}

#[cfg(test)]
mod sparse_upde_stepper_tests {
    use super::*;

    #[test]
    fn finite_input_divergence_preserves_state_and_recovers() {
        for method in [Method::Euler, Method::RK4, Method::RK45] {
            let mut stepper = SparseUPDEStepper::new(
                1,
                IntegrationConfig {
                    method,
                    ..Default::default()
                },
            )
            .expect("valid sparse divergence-recovery configuration");
            let mut phases = [0.0];
            let mut knm = [];
            let previous_order = stepper.order_parameter();
            let error = stepper.step(
                &mut phases,
                &[1e308],
                &[0, 0],
                &[],
                &mut knm,
                1e308,
                std::f64::consts::FRAC_PI_2,
                &[],
            );
            assert!(matches!(error, Err(SpoError::IntegrationDiverged(_))));
            assert_eq!(phases, [0.0]);
            assert_eq!(stepper.last_dt(), 0.01);
            assert_eq!(stepper.order_parameter(), previous_order);
            stepper
                .step(&mut phases, &[1.0], &[0, 0], &[], &mut knm, 0.0, 0.0, &[])
                .expect("same sparse stepper recovers on valid finite dynamics");
            assert!((phases[0] - 0.01).abs() <= 2e-17);
        }
    }

    #[test]
    fn public_steps_and_runs_publish_canonical_torus_phases() {
        let tau = std::f64::consts::TAU;
        let interior = f64::from_bits(tau.to_bits() - 1);
        let initial = [0.0, -tau, -2.0 * tau, -0.0, tau, interior, 0.25];
        let omegas = [-1e-15, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
        let row_ptr = vec![0; initial.len() + 1];
        for method in [Method::Euler, Method::RK4, Method::RK45] {
            for batch in [false, true] {
                let mut stepper = SparseUPDEStepper::new(
                    initial.len(),
                    IntegrationConfig {
                        method,
                        ..Default::default()
                    },
                )
                .expect("valid canonical torus integration fixture");
                let mut phases = initial.to_vec();
                let mut knm = Vec::new();
                if batch {
                    stepper
                        .run(
                            &mut phases,
                            &omegas,
                            &row_ptr,
                            &[],
                            &mut knm,
                            0.0,
                            0.0,
                            &[],
                            1,
                        )
                        .expect("valid canonical torus integration fixture");
                } else {
                    stepper
                        .step(&mut phases, &omegas, &row_ptr, &[], &mut knm, 0.0, 0.0, &[])
                        .expect("valid canonical torus integration fixture");
                }
                for phase in &phases[..5] {
                    assert_eq!(phase.to_bits(), 0.0f64.to_bits());
                }
                assert_eq!(phases[5].to_bits(), interior.to_bits());
                assert!((phases[6] - 0.27).abs() < 2e-16);
                assert!(phases.iter().all(|&p| (0.0..tau).contains(&p)));
            }
        }
    }

    #[test]
    fn sparse_upde_stepper_rejects_zero_oscillators() {
        assert!(matches!(
            SparseUPDEStepper::new(0, IntegrationConfig::default()),
            Err(SpoError::InvalidDimension(_))
        ));
    }

    #[test]
    fn sparse_upde_stepper_reports_geometry_and_timestep() {
        let stepper = SparseUPDEStepper::new(
            2,
            IntegrationConfig {
                dt: 0.1,
                method: Method::Euler,
                ..Default::default()
            },
        )
        .expect("stepper init failed");

        assert_eq!(stepper.n(), 2);
        assert_eq!(stepper.last_dt(), 0.1);
    }

    #[test]
    fn adaptive_steps_cover_the_configured_time_or_refuse() {
        let config = IntegrationConfig {
            method: Method::RK45,
            ..Default::default()
        };
        let dt = config.dt;
        let mut stepper = SparseUPDEStepper::new(2, config).unwrap();
        let (omegas, rows, columns, lags) = ([1.0, 2.0], [0, 1, 2], [1, 0], [0.0; 2]);
        let mut phases = vec![0.1, 1.0];
        let mut steep = vec![1e300; 2];
        let refused = stepper.step(
            &mut phases,
            &omegas,
            &rows,
            &columns,
            &mut steep,
            0.0,
            0.0,
            &lags,
        );
        assert!(refused.unwrap_err().to_string().contains("cannot meet"));
        assert_eq!(phases, [0.1, 1.0]);

        let mut none = vec![0.0; 2];
        stepper
            .run(
                &mut phases,
                &omegas,
                &rows,
                &columns,
                &mut none,
                0.0,
                0.0,
                &lags,
                100,
            )
            .unwrap();
        assert!((phases[0] - 0.1 - 100.0 * dt).abs() < 1e-12);
        assert!((phases[1] - 1.0 - 200.0 * dt).abs() < 1e-12);
        assert!((stepper.last_dt() - dt).abs() < 1e-15);
    }

    #[test]
    fn sparse_upde_stepper_advances_uncoupled_natural_frequency() {
        let mut stepper = SparseUPDEStepper::new(
            2,
            IntegrationConfig {
                dt: 0.1,
                method: Method::Euler,
                ..Default::default()
            },
        )
        .expect("stepper init failed");
        let mut phases = vec![0.2, std::f64::consts::TAU - 0.05];
        let omegas = vec![1.0, 1.0];
        let row_ptr = vec![0, 0, 0];
        let col_indices = Vec::new();
        let mut knm_values = Vec::new();
        let alpha_values = Vec::new();

        stepper
            .step(
                &mut phases,
                &omegas,
                &row_ptr,
                &col_indices,
                &mut knm_values,
                0.0,
                0.0,
                &alpha_values,
            )
            .expect("step failed");

        assert!((phases[0] - 0.3).abs() < 1e-12);
        assert!((phases[1] - 0.05).abs() < 1e-12);
    }
}
