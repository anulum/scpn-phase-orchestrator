// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — UPDE solver

use spo_types::{IntegrationConfig, Method, SpoError, SpoResult};

use crate::adaptive_step::{worst_ratio, IntervalControl, Verdict};
use crate::dp_tableau as dp;
use crate::plasticity::PlasticityModel;
use rayon::prelude::*;

/// Kuramoto UPDE integrator with pre-allocated scratch arrays.
pub struct UPDEStepper {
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
    sin_theta: Vec<f64>,
    cos_theta: Vec<f64>,
    pub plasticity: Option<PlasticityModel>,
    pub modulator: f64,
}

impl std::fmt::Debug for UPDEStepper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UPDEStepper")
            .field("n", &self.n)
            .field("dt", &self.dt)
            .field("n_substeps", &self.n_substeps)
            .field("method", &self.method)
            .field("last_dt", &self.last_dt)
            .finish_non_exhaustive()
    }
}

impl UPDEStepper {
    /// Create a dense Kuramoto UPDE stepper for `n` oscillators.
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

    /// Advance one dense UPDE timestep in place.
    ///
    /// Finite phase remainders lie in `[0, TAU)`; a rounded upper endpoint
    /// and either sign of zero publish as positive zero.
    ///
    /// # Errors
    /// Returns dimension errors for mismatched state/coupling inputs and
    /// divergence errors for non-finite phase or drive values or computed phases
    /// and for an adaptive step that cannot meet its tolerance.
    /// A divergent step preserves caller phases and the adaptive-step proposal.
    pub fn step(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        knm: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha: &[f64],
    ) -> SpoResult<()> {
        let n = self.n;

        // Dimension validation
        if phases.len() != n || omegas.len() != n {
            return Err(SpoError::InvalidDimension(format!(
                "expected {n}, got phases={} omegas={}",
                phases.len(),
                omegas.len()
            )));
        }
        if knm.len() != n * n || alpha.len() != n * n {
            return Err(SpoError::InvalidDimension(format!(
                "expected {}={n}*{n}, got knm={} alpha={}",
                n * n,
                knm.len(),
                alpha.len()
            )));
        }

        // Input validation: reject NaN/Inf
        for th in phases.iter() {
            if !th.is_finite() {
                return Err(SpoError::IntegrationDiverged(
                    "input phases contain NaN/Inf".into(),
                ));
            }
        }
        if omegas.iter().any(|w| !w.is_finite())
            || knm.iter().any(|k| !k.is_finite())
            || alpha.iter().any(|a| !a.is_finite())
            || !self.modulator.is_finite()
        {
            return Err(SpoError::IntegrationDiverged(
                "omegas/knm/alpha/modulator contain NaN/Inf".into(),
            ));
        }
        if !zeta.is_finite() {
            return Err(SpoError::IntegrationDiverged("zeta is NaN/Inf".into()));
        }
        if !psi.is_finite() {
            return Err(SpoError::IntegrationDiverged("psi is NaN/Inf".into()));
        }

        let alpha_zero = alpha.iter().all(|&a| a == 0.0);
        let previous_phases = phases.to_vec();
        let previous_dt = self.last_dt;
        let previous_sin = self.sin_theta.clone();
        let previous_cos = self.cos_theta.clone();

        let mut outcome = Ok(());
        match self.method {
            Method::RK45 => {
                outcome = self.rk45_step(phases, omegas, knm, zeta, psi, alpha, alpha_zero);
            }
            _ => {
                let sub_dt = self.dt / f64::from(self.n_substeps);
                for _ in 0..self.n_substeps {
                    match self.method {
                        Method::Euler => {
                            self.euler_step(
                                phases, omegas, knm, zeta, psi, alpha, sub_dt, alpha_zero,
                            );
                        }
                        Method::RK4 => {
                            self.rk4_step(
                                phases, omegas, knm, zeta, psi, alpha, sub_dt, alpha_zero,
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
            plast.update(
                &self.sin_theta,
                &self.cos_theta,
                knm,
                self.modulator,
                self.dt,
            );
        }
        Ok(())
    }

    /// Advance the dense UPDE system for `n_steps` in-place timesteps.
    ///
    /// # Errors
    /// Propagates any error returned by [`Self::step`].
    pub fn run(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        knm: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha: &[f64],
        n_steps: u64,
    ) -> SpoResult<()> {
        for _ in 0..n_steps {
            self.step(phases, omegas, knm, zeta, psi, alpha)?;
        }
        Ok(())
    }

    /// Advance the dense UPDE system with one omega vector per outer step.
    ///
    /// The schedule is flattened row-major as
    /// `omega_schedule[step * n + oscillator]`.
    ///
    /// # Errors
    /// Returns dimension errors for malformed schedule length and propagates
    /// any error returned by [`Self::step`].
    pub fn run_omega_schedule(
        &mut self,
        phases: &mut [f64],
        omega_schedule: &[f64],
        knm: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha: &[f64],
        n_steps: u64,
    ) -> SpoResult<()> {
        let rows = usize::try_from(n_steps)
            .map_err(|_| SpoError::InvalidDimension("n_steps is too large".into()))?;
        let expected = rows
            .checked_mul(self.n)
            .ok_or_else(|| SpoError::InvalidDimension("omega schedule is too large".into()))?;
        if omega_schedule.len() != expected {
            return Err(SpoError::InvalidDimension(format!(
                "expected omega_schedule length {expected}, got {}",
                omega_schedule.len()
            )));
        }
        for step in 0..rows {
            let start = step * self.n;
            let end = start + self.n;
            self.step(phases, &omega_schedule[start..end], knm, zeta, psi, alpha)?;
        }
        Ok(())
    }

    /// Advance with one omega vector and one scalar velocity vector per step.
    ///
    /// The Doppler correction is graph-weighted by the active absolute
    /// coupling row and added to the natural frequencies before each UPDE
    /// step. Both schedules are flattened row-major as
    /// `schedule[step * n + oscillator]`.
    ///
    /// # Errors
    /// Returns dimension errors for malformed schedule lengths, rejects
    /// non-finite Doppler controls, and propagates any error from
    /// [`Self::step`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_doppler_schedule(
        &mut self,
        phases: &mut [f64],
        omega_schedule: &[f64],
        knm: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha: &[f64],
        velocity_schedule: &[f64],
        doppler_strength: f64,
        doppler_epsilon: f64,
        n_steps: u64,
    ) -> SpoResult<()> {
        if !doppler_strength.is_finite() || !doppler_epsilon.is_finite() || doppler_epsilon <= 0.0 {
            return Err(SpoError::IntegrationDiverged(
                "invalid Doppler strength or epsilon".into(),
            ));
        }
        let rows = usize::try_from(n_steps)
            .map_err(|_| SpoError::InvalidDimension("n_steps is too large".into()))?;
        let expected = rows
            .checked_mul(self.n)
            .ok_or_else(|| SpoError::InvalidDimension("Doppler schedule is too large".into()))?;
        if omega_schedule.len() != expected || velocity_schedule.len() != expected {
            return Err(SpoError::InvalidDimension(format!(
                "expected Doppler schedule length {expected}, got omega={} velocity={}",
                omega_schedule.len(),
                velocity_schedule.len()
            )));
        }
        let mut doppler = vec![0.0; self.n];
        let mut effective = vec![0.0; self.n];
        for step in 0..rows {
            let start = step * self.n;
            let end = start + self.n;
            compute_doppler_term(
                &mut doppler,
                &velocity_schedule[start..end],
                knm,
                doppler_strength,
                doppler_epsilon,
                self.n,
            )?;
            for i in 0..self.n {
                effective[i] = omega_schedule[start + i] + doppler[i];
            }
            self.step(phases, &effective, knm, zeta, psi, alpha)?;
        }
        Ok(())
    }

    /// Advance with one omega vector, one scalar velocity vector, and one
    /// chamber-frame axial position vector per step.
    ///
    /// Coupling is recomputed from the current axial distances before each
    /// phase step, Doppler correction is evaluated against that modulated
    /// coupling graph, and positions are then advanced ballistically by
    /// `velocity * dt`.
    ///
    /// # Errors
    /// Returns dimension errors for malformed schedules, rejects non-finite or
    /// non-positive controls, and propagates any error from [`Self::step`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_moving_frame_schedule(
        &mut self,
        phases: &mut [f64],
        positions: &mut [f64],
        omega_schedule: &[f64],
        knm: &[f64],
        zeta: f64,
        psi: f64,
        alpha: &[f64],
        velocity_schedule: &[f64],
        spatial_k_base: f64,
        spatial_decay_form: u8,
        spatial_decay_exponent: f64,
        spatial_decay_length_scale: f64,
        spatial_epsilon: f64,
        doppler_strength: f64,
        doppler_epsilon: f64,
        n_steps: u64,
    ) -> SpoResult<()> {
        if positions.len() != self.n || phases.len() != self.n {
            return Err(SpoError::InvalidDimension(
                "moving-frame phases/positions shape mismatch".into(),
            ));
        }
        if knm.len() != self.n * self.n || alpha.len() != self.n * self.n {
            return Err(SpoError::InvalidDimension(
                "moving-frame knm/alpha shape mismatch".into(),
            ));
        }
        if !spatial_k_base.is_finite()
            || spatial_k_base < 0.0
            || !spatial_decay_exponent.is_finite()
            || spatial_decay_exponent <= 0.0
            || !spatial_decay_length_scale.is_finite()
            || spatial_decay_length_scale <= 0.0
            || !spatial_epsilon.is_finite()
            || spatial_epsilon <= 0.0
            || !doppler_strength.is_finite()
            || !doppler_epsilon.is_finite()
            || doppler_epsilon <= 0.0
        {
            return Err(SpoError::IntegrationDiverged(
                "invalid moving-frame controls".into(),
            ));
        }
        let rows = usize::try_from(n_steps)
            .map_err(|_| SpoError::InvalidDimension("n_steps is too large".into()))?;
        let expected = rows.checked_mul(self.n).ok_or_else(|| {
            SpoError::InvalidDimension("moving-frame schedule is too large".into())
        })?;
        if omega_schedule.len() != expected || velocity_schedule.len() != expected {
            return Err(SpoError::InvalidDimension(format!(
                "expected moving-frame schedule length {expected}, got omega={} velocity={}",
                omega_schedule.len(),
                velocity_schedule.len()
            )));
        }
        if positions.iter().any(|z| !z.is_finite()) || knm.iter().any(|k| !k.is_finite()) {
            return Err(SpoError::IntegrationDiverged(
                "moving-frame positions/knm contain NaN/Inf".into(),
            ));
        }

        let mut modulated = vec![0.0; self.n * self.n];
        let mut doppler = vec![0.0; self.n];
        let mut effective = vec![0.0; self.n];
        for step in 0..rows {
            let start = step * self.n;
            let end = start + self.n;
            modulate_axial_coupling(
                &mut modulated,
                knm,
                positions,
                spatial_k_base,
                spatial_decay_form,
                spatial_decay_exponent,
                spatial_decay_length_scale,
                spatial_epsilon,
                self.n,
            )?;
            compute_doppler_term(
                &mut doppler,
                &velocity_schedule[start..end],
                &modulated,
                doppler_strength,
                doppler_epsilon,
                self.n,
            )?;
            for i in 0..self.n {
                effective[i] = omega_schedule[start + i] + doppler[i];
            }
            self.step(phases, &effective, &mut modulated, zeta, psi, alpha)?;
            for i in 0..self.n {
                positions[i] += velocity_schedule[start + i] * self.dt;
            }
        }
        Ok(())
    }

    /// Return the configured oscillator count.
    pub fn n(&self) -> usize {
        self.n
    }
    /// Return the proposal for the next adaptive substep, or `dt` otherwise.
    pub fn last_dt(&self) -> f64 {
        self.last_dt
    }

    /// Return the current Kuramoto order parameter `(R, psi)` from cached phases.
    pub fn order_parameter(&self) -> (f64, f64) {
        crate::order_params::compute_order_parameter_from_sincos(&self.sin_theta, &self.cos_theta)
    }

    fn euler_step(
        &mut self,
        phases: &mut [f64],
        omegas: &[f64],
        knm: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha: &[f64],
        dt: f64,
        alpha_zero: bool,
    ) {
        compute_derivative(
            self.n,
            phases,
            &mut self.sin_theta,
            &mut self.cos_theta,
            omegas,
            knm,
            zeta,
            psi,
            alpha,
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
        knm: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha: &[f64],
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
            knm,
            zeta,
            psi,
            alpha,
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
            knm,
            zeta,
            psi,
            alpha,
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
            knm,
            zeta,
            psi,
            alpha,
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
            knm,
            zeta,
            psi,
            alpha,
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
        knm: &mut [f64],
        zeta: f64,
        psi: f64,
        alpha: &[f64],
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
                knm,
                zeta,
                psi,
                alpha,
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
                knm,
                zeta,
                psi,
                alpha,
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
                knm,
                zeta,
                psi,
                alpha,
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
                knm,
                zeta,
                psi,
                alpha,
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
                knm,
                zeta,
                psi,
                alpha,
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
                knm,
                zeta,
                psi,
                alpha,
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
                knm,
                zeta,
                psi,
                alpha,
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

fn compute_doppler_term(
    out: &mut [f64],
    velocities: &[f64],
    knm: &[f64],
    strength: f64,
    epsilon: f64,
    n: usize,
) -> SpoResult<()> {
    if velocities.len() != n || out.len() != n || knm.len() != n * n {
        return Err(SpoError::InvalidDimension(
            "malformed Doppler inputs".into(),
        ));
    }
    if velocities.iter().any(|v| !v.is_finite()) || knm.iter().any(|k| !k.is_finite()) {
        return Err(SpoError::IntegrationDiverged(
            "Doppler velocities/knm contain NaN/Inf".into(),
        ));
    }
    for i in 0..n {
        let mut row_mass = 0.0;
        let mut acc = 0.0;
        let denom = velocities[i].abs() + epsilon;
        let offset = i * n;
        for j in 0..n {
            if i == j {
                continue;
            }
            let weight = knm[offset + j].abs();
            if weight == 0.0 {
                continue;
            }
            row_mass += weight;
            acc += weight * (velocities[i] - velocities[j]) / denom;
        }
        out[i] = if row_mass > 0.0 {
            strength * acc / row_mass
        } else {
            0.0
        };
    }
    Ok(())
}

fn spatial_weight(
    distance: f64,
    k_base: f64,
    decay_form: u8,
    decay_exponent: f64,
    decay_length_scale: f64,
    epsilon: f64,
) -> f64 {
    match decay_form {
        1 => k_base * (-distance / decay_length_scale).exp(),
        2 => k_base / (1.0 + distance / decay_length_scale).powf(decay_exponent),
        3 => k_base / (distance * distance + epsilon).sqrt(),
        _ => k_base / (1.0 + distance),
    }
}

#[allow(clippy::too_many_arguments)]
fn modulate_axial_coupling(
    out: &mut [f64],
    knm: &[f64],
    positions: &[f64],
    k_base: f64,
    decay_form: u8,
    decay_exponent: f64,
    decay_length_scale: f64,
    epsilon: f64,
    n: usize,
) -> SpoResult<()> {
    if out.len() != n * n || knm.len() != n * n || positions.len() != n {
        return Err(SpoError::InvalidDimension(
            "malformed spatial modulation inputs".into(),
        ));
    }
    if positions.iter().any(|z| !z.is_finite()) || knm.iter().any(|k| !k.is_finite()) {
        return Err(SpoError::IntegrationDiverged(
            "spatial modulation inputs contain NaN/Inf".into(),
        ));
    }
    for i in 0..n {
        let offset = i * n;
        for j in 0..n {
            if i == j {
                out[offset + j] = 0.0;
                continue;
            }
            let distance = (positions[i] - positions[j]).abs();
            out[offset + j] = knm[offset + j]
                * spatial_weight(
                    distance,
                    k_base,
                    decay_form,
                    decay_exponent,
                    decay_length_scale,
                    epsilon,
                );
        }
    }
    Ok(())
}

#[cfg(test)]
mod upde_stepper_tests {
    use super::*;

    #[test]
    fn finite_input_divergence_preserves_state_and_recovers() {
        for method in [Method::Euler, Method::RK4, Method::RK45] {
            let mut stepper = UPDEStepper::new(
                1,
                IntegrationConfig {
                    method,
                    ..Default::default()
                },
            )
            .expect("valid divergence-recovery configuration");
            let mut phases = [0.0];
            let mut knm = [0.0];
            let previous_order = stepper.order_parameter();
            let error = stepper.step(
                &mut phases,
                &[1e308],
                &mut knm,
                1e308,
                std::f64::consts::FRAC_PI_2,
                &[0.0],
            );
            assert!(matches!(error, Err(SpoError::IntegrationDiverged(_))));
            assert_eq!(phases, [0.0]);
            assert_eq!(knm, [0.0]);
            assert_eq!(stepper.last_dt(), 0.01);
            assert_eq!(stepper.order_parameter(), previous_order);
            stepper
                .step(&mut phases, &[1.0], &mut knm, 0.0, 0.0, &[0.0])
                .expect("same stepper recovers on valid finite dynamics");
            assert!((phases[0] - 0.01).abs() <= 2e-17);
        }
    }

    #[test]
    fn public_steps_and_runs_publish_canonical_torus_phases() {
        let tau = std::f64::consts::TAU;
        let interior = f64::from_bits(tau.to_bits() - 1);
        let initial = [0.0, -tau, -2.0 * tau, -0.0, tau, interior, 0.25];
        let omegas = [-1e-15, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
        for method in [Method::Euler, Method::RK4, Method::RK45] {
            for batch in [false, true] {
                let mut stepper = UPDEStepper::new(
                    initial.len(),
                    IntegrationConfig {
                        method,
                        ..Default::default()
                    },
                )
                .expect("valid UPDE integration fixture");
                let mut phases = initial.to_vec();
                let mut knm = vec![0.0; initial.len() * initial.len()];
                let alpha = knm.clone();
                if batch {
                    stepper
                        .run(&mut phases, &omegas, &mut knm, 0.0, 0.0, &alpha, 1)
                        .expect("valid UPDE integration fixture");
                } else {
                    stepper
                        .step(&mut phases, &omegas, &mut knm, 0.0, 0.0, &alpha)
                        .expect("valid UPDE integration fixture");
                }
                for phase in &phases[..5] {
                    assert_eq!(phase.to_bits(), 0.0f64.to_bits());
                }
                assert_eq!(phases[5].to_bits(), interior.to_bits());
                assert!((phases[6] - 0.27).abs() < 2e-16);
                assert!(phases.iter().all(|&p| (0.0..tau).contains(&p)));
                assert!(knm.iter().all(|&k| k == 0.0));
            }
        }
    }

    #[test]
    fn upde_stepper_rejects_zero_oscillators() {
        assert!(matches!(
            UPDEStepper::new(0, IntegrationConfig::default()),
            Err(SpoError::InvalidDimension(_))
        ));
    }

    #[test]
    fn upde_stepper_reports_geometry_and_timestep() {
        let stepper = UPDEStepper::new(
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
    fn upde_stepper_rejects_mismatched_dense_inputs() {
        let mut stepper =
            UPDEStepper::new(2, IntegrationConfig::default()).expect("stepper init failed");
        let mut phases = vec![0.0, 0.1];
        let omegas = vec![0.0];
        let mut knm = vec![0.0; 4];
        let alpha = vec![0.0; 4];

        assert!(matches!(
            stepper.step(&mut phases, &omegas, &mut knm, 0.0, 0.0, &alpha),
            Err(SpoError::InvalidDimension(_))
        ));
    }

    #[test]
    fn upde_stepper_runs_omega_schedule() {
        let mut stepper = UPDEStepper::new(
            2,
            IntegrationConfig {
                dt: 0.1,
                method: Method::Euler,
                ..Default::default()
            },
        )
        .expect("stepper init failed");
        let mut phases = vec![0.0, 0.0];
        let schedule = vec![1.0, 2.0, 3.0, 4.0];
        let mut knm = vec![0.0; 4];
        let alpha = vec![0.0; 4];

        stepper
            .run_omega_schedule(&mut phases, &schedule, &mut knm, 0.0, 0.0, &alpha, 2)
            .expect("schedule run failed");

        assert!((phases[0] - 0.4).abs() < 1e-12);
        assert!((phases[1] - 0.6).abs() < 1e-12);
    }

    #[test]
    fn upde_stepper_runs_doppler_schedule() {
        let mut stepper = UPDEStepper::new(
            2,
            IntegrationConfig {
                dt: 0.1,
                method: Method::Euler,
                ..Default::default()
            },
        )
        .expect("stepper init failed");
        let mut phases = vec![0.0, 0.0];
        let schedule = vec![-2.0, 2.0];
        let velocities = vec![300.0, -300.0];
        let mut knm = vec![0.0, 1.0, 1.0, 0.0];
        let alpha = vec![0.0; 4];

        stepper
            .run_doppler_schedule(
                &mut phases,
                &schedule,
                &mut knm,
                0.0,
                0.0,
                &alpha,
                &velocities,
                1.0,
                1.0e-9,
                1,
            )
            .expect("Doppler schedule run failed");

        let wrapped_zero_0 = phases[0]
            .abs()
            .min((std::f64::consts::TAU - phases[0]).abs());
        let wrapped_zero_1 = phases[1]
            .abs()
            .min((std::f64::consts::TAU - phases[1]).abs());
        assert!(wrapped_zero_0 < 1e-12);
        assert!(wrapped_zero_1 < 1e-12);
    }
}

fn compute_derivative(
    n: usize,
    theta: &[f64],
    sin_theta: &mut [f64],
    cos_theta: &mut [f64],
    omegas: &[f64],
    knm: &mut [f64],
    zeta: f64,
    psi: f64,
    alpha: &[f64],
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
    let st = &*sin_theta;
    let ct = &*cos_theta;

    if n >= 256 {
        let block_size = 64;
        out.par_chunks_mut(block_size)
            .enumerate()
            .for_each(|(block_idx, chunk)| {
                let start_i = block_idx * block_size;
                if alpha_zero {
                    for (local_i, val) in chunk.iter_mut().enumerate() {
                        let i = start_i + local_i;
                        let offset = i * n;
                        let k_row = &knm[offset..offset + n];
                        let mut s_acc0 = 0.0;
                        let mut s_acc1 = 0.0;
                        let mut s_acc2 = 0.0;
                        let mut s_acc3 = 0.0;
                        let mut s_acc4 = 0.0;
                        let mut s_acc5 = 0.0;
                        let mut s_acc6 = 0.0;
                        let mut s_acc7 = 0.0;
                        let mut c_acc0 = 0.0;
                        let mut c_acc1 = 0.0;
                        let mut c_acc2 = 0.0;
                        let mut c_acc3 = 0.0;
                        let mut c_acc4 = 0.0;
                        let mut c_acc5 = 0.0;
                        let mut c_acc6 = 0.0;
                        let mut c_acc7 = 0.0;
                        let (k_chunks, k_tail) = k_row.as_chunks::<8>();
                        let (s_chunks, s_tail) = st.as_chunks::<8>();
                        let (c_chunks, c_tail) = ct.as_chunks::<8>();
                        for ((kc, sc), cc) in
                            k_chunks.iter().zip(s_chunks.iter()).zip(c_chunks.iter())
                        {
                            s_acc0 += kc[0] * sc[0];
                            s_acc1 += kc[1] * sc[1];
                            s_acc2 += kc[2] * sc[2];
                            s_acc3 += kc[3] * sc[3];
                            s_acc4 += kc[4] * sc[4];
                            s_acc5 += kc[5] * sc[5];
                            s_acc6 += kc[6] * sc[6];
                            s_acc7 += kc[7] * sc[7];
                            c_acc0 += kc[0] * cc[0];
                            c_acc1 += kc[1] * cc[1];
                            c_acc2 += kc[2] * cc[2];
                            c_acc3 += kc[3] * cc[3];
                            c_acc4 += kc[4] * cc[4];
                            c_acc5 += kc[5] * cc[5];
                            c_acc6 += kc[6] * cc[6];
                            c_acc7 += kc[7] * cc[7];
                        }
                        let mut fs =
                            s_acc0 + s_acc1 + s_acc2 + s_acc3 + s_acc4 + s_acc5 + s_acc6 + s_acc7;
                        let mut fc =
                            c_acc0 + c_acc1 + c_acc2 + c_acc3 + c_acc4 + c_acc5 + c_acc6 + c_acc7;
                        for ((&kj, &sj), &cj) in k_tail.iter().zip(s_tail).zip(c_tail) {
                            fs += kj * sj;
                            fc += kj * cj;
                        }
                        let coupling_sum = fs * ct[i] - fc * st[i];
                        *val = omegas[i] + coupling_sum;
                        if zeta != 0.0 {
                            *val += zs_psi * ct[i] - zc_psi * st[i];
                        }
                    }
                } else {
                    for (local_i, val) in chunk.iter_mut().enumerate() {
                        let i = start_i + local_i;
                        let mut coupling_sum = 0.0;
                        let offset = i * n;
                        for j in 0..n {
                            coupling_sum +=
                                knm[offset + j] * (theta[j] - theta[i] - alpha[offset + j]).sin();
                        }
                        *val = omegas[i] + coupling_sum;
                        if zeta != 0.0 {
                            *val += zs_psi * ct[i] - zc_psi * st[i];
                        }
                    }
                }
            });
    } else {
        if alpha_zero {
            for i in 0..n {
                let mut fs = 0.0;
                let mut fc = 0.0;
                let offset = i * n;
                for j in 0..n {
                    fs += knm[offset + j] * st[j];
                    fc += knm[offset + j] * ct[j];
                }
                let coupling_sum = fs * ct[i] - fc * st[i];
                out[i] = omegas[i] + coupling_sum;
                if zeta != 0.0 {
                    out[i] += zs_psi * ct[i] - zc_psi * st[i];
                }
            }
        } else {
            for i in 0..n {
                let mut coupling_sum = 0.0;
                let offset = i * n;
                for j in 0..n {
                    coupling_sum +=
                        knm[offset + j] * (theta[j] - theta[i] - alpha[offset + j]).sin();
                }
                out[i] = omegas[i] + coupling_sum;
                if zeta != 0.0 {
                    out[i] += zs_psi * ct[i] - zc_psi * st[i];
                }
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
mod tests {
    use super::*;
    use spo_types::IntegrationConfig;
    fn make_stepper(n: usize) -> UPDEStepper {
        UPDEStepper::new(n, IntegrationConfig::default()).expect("valid UPDE integration fixture")
    }
    fn zero_alpha(n: usize) -> Vec<f64> {
        vec![0.0; n * n]
    }
    #[test]
    fn zero_n_rejected() {
        assert!(UPDEStepper::new(0, IntegrationConfig::default()).is_err());
    }
    #[test]
    fn single_euler_step() {
        let n = 4;
        let mut s = make_stepper(n);
        let mut phases = vec![0.0; n];
        let omegas = vec![1.0; n];
        let mut knm = vec![0.0; n * n];
        let alpha = zero_alpha(n);
        s.step(&mut phases, &omegas, &mut knm, 0.0, 0.0, &alpha)
            .expect("valid UPDE integration fixture");
        for &p in &phases {
            assert!((p - 0.01).abs() < 1e-12);
        }
    }
    #[test]
    fn synchronisation_tendency() {
        let n = 8;
        let mut s = make_stepper(n);
        let mut phases: Vec<f64> = (0..n).map(|i| 0.1 + 0.02 * i as f64).collect();
        let omegas = vec![1.0; n];
        let mut knm = vec![5.0; n * n];
        for i in 0..n {
            knm[i * n + i] = 0.0;
        }
        let alpha = zero_alpha(n);
        let r_before = crate::order_params::compute_order_parameter(&phases).0;
        s.run(&mut phases, &omegas, &mut knm, 0.0, 0.0, &alpha, 1000)
            .expect("valid UPDE integration fixture");
        let r_after = crate::order_params::compute_order_parameter(&phases).0;
        assert!(r_after > r_before);
    }
}
