// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — Inertial coupling

use crate::phase_wrap::wrap_phase;
use rayon::prelude::*;
use spo_types::{IntegrationConfig, SpoError, SpoResult};

/// Final phases, final frequencies, phase trace and frequency trace of a run.
///
/// A trace holds `n` values for each timestep, one timestep after the other.
pub type InertialRun = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);

/// RK4 stepper for second-order inertial Kuramoto swing dynamics.
pub struct InertialStepper {
    n: usize,
    dt: f64,
    k1t: Vec<f64>,
    k1o: Vec<f64>,
    k2t: Vec<f64>,
    k2o: Vec<f64>,
    k3t: Vec<f64>,
    k3o: Vec<f64>,
    k4t: Vec<f64>,
    k4o: Vec<f64>,
    tmp_th: Vec<f64>,
    tmp_od: Vec<f64>,
    sin_theta: Vec<f64>,
    cos_theta: Vec<f64>,
}

impl std::fmt::Debug for InertialStepper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InertialStepper")
            .field("n", &self.n)
            .finish_non_exhaustive()
    }
}

impl InertialStepper {
    /// Create an inertial Kuramoto stepper for `n` oscillators.
    ///
    /// # Errors
    /// Returns `InvalidDimension` when `n` is zero and propagates integration
    /// configuration validation failures.
    pub fn new(n: usize, config: IntegrationConfig) -> SpoResult<Self> {
        if n == 0 {
            return Err(SpoError::InvalidDimension("n must be > 0".into()));
        }
        config.validate()?;
        let dim = n;
        Ok(Self {
            n,
            dt: config.dt,
            k1t: vec![0.0; dim],
            k1o: vec![0.0; dim],
            k2t: vec![0.0; dim],
            k2o: vec![0.0; dim],
            k3t: vec![0.0; dim],
            k3o: vec![0.0; dim],
            k4t: vec![0.0; dim],
            k4o: vec![0.0; dim],
            tmp_th: vec![0.0; dim],
            tmp_od: vec![0.0; dim],
            sin_theta: vec![0.0; dim],
            cos_theta: vec![0.0; dim],
        })
    }

    /// Advance one inertial Kuramoto RK4 timestep in place.
    ///
    /// # Errors
    /// Currently returns `Ok(())` after construction-time validation; the result
    /// type is retained for API parity with other Rust steppers.
    pub fn step(
        &mut self,
        theta: &mut [f64],
        omega_dot: &mut [f64],
        power: &[f64],
        knm: &[f64],
        inertia: &[f64],
        damping: &[f64],
    ) -> SpoResult<()> {
        let n = self.n;
        let dt = self.dt;
        if theta.len() != n
            || omega_dot.len() != n
            || power.len() != n
            || inertia.len() != n
            || damping.len() != n
        {
            return Err(SpoError::InvalidDimension(format!(
                "expected theta/omega_dot/power/inertia/damping length {n}, got {}/{}/{}/{}/{}",
                theta.len(),
                omega_dot.len(),
                power.len(),
                inertia.len(),
                damping.len()
            )));
        }
        if knm.len() != n * n {
            return Err(SpoError::InvalidDimension(format!(
                "expected knm length {} got {}",
                n * n,
                knm.len()
            )));
        }
        if theta.iter().any(|v| !v.is_finite())
            || omega_dot.iter().any(|v| !v.is_finite())
            || power.iter().any(|v| !v.is_finite())
            || knm.iter().any(|v| !v.is_finite())
            || inertia.iter().any(|v| !v.is_finite())
            || damping.iter().any(|v| !v.is_finite())
        {
            return Err(SpoError::IntegrationDiverged(
                "inertial inputs contain NaN/Inf".into(),
            ));
        }

        compute_derivative(
            n,
            theta,
            omega_dot,
            power,
            knm,
            inertia,
            damping,
            &mut self.sin_theta,
            &mut self.cos_theta,
            &mut self.k1t,
            &mut self.k1o,
        );

        for i in 0..n {
            self.tmp_th[i] = theta[i] + 0.5 * dt * self.k1t[i];
            self.tmp_od[i] = omega_dot[i] + 0.5 * dt * self.k1o[i];
        }
        compute_derivative(
            n,
            &self.tmp_th,
            &self.tmp_od,
            power,
            knm,
            inertia,
            damping,
            &mut self.sin_theta,
            &mut self.cos_theta,
            &mut self.k2t,
            &mut self.k2o,
        );

        for i in 0..n {
            self.tmp_th[i] = theta[i] + 0.5 * dt * self.k2t[i];
            self.tmp_od[i] = omega_dot[i] + 0.5 * dt * self.k2o[i];
        }
        compute_derivative(
            n,
            &self.tmp_th,
            &self.tmp_od,
            power,
            knm,
            inertia,
            damping,
            &mut self.sin_theta,
            &mut self.cos_theta,
            &mut self.k3t,
            &mut self.k3o,
        );

        for i in 0..n {
            self.tmp_th[i] = theta[i] + dt * self.k3t[i];
            self.tmp_od[i] = omega_dot[i] + dt * self.k3o[i];
        }
        compute_derivative(
            n,
            &self.tmp_th,
            &self.tmp_od,
            power,
            knm,
            inertia,
            damping,
            &mut self.sin_theta,
            &mut self.cos_theta,
            &mut self.k4t,
            &mut self.k4o,
        );

        let dt6 = dt / 6.0;
        for i in 0..n {
            let raw = theta[i]
                + dt6 * (self.k1t[i] + 2.0 * self.k2t[i] + 2.0 * self.k3t[i] + self.k4t[i]);
            theta[i] = wrap_phase(raw);
            omega_dot[i] +=
                dt6 * (self.k1o[i] + 2.0 * self.k2o[i] + 2.0 * self.k3o[i] + self.k4o[i]);
        }
        Ok(())
    }
}

fn compute_derivative(
    n: usize,
    theta: &[f64],
    omega_dot: &[f64],
    power: &[f64],
    knm: &[f64],
    inertia: &[f64],
    damping: &[f64],
    sin_theta: &mut [f64],
    cos_theta: &mut [f64],
    out_t: &mut [f64],
    out_o: &mut [f64],
) {
    for i in 0..n {
        let (s, c) = theta[i].sin_cos();
        sin_theta[i] = s;
        cos_theta[i] = c;
    }
    let st = &*sin_theta;
    let ct = &*cos_theta;

    out_t.copy_from_slice(omega_dot);

    out_o.par_iter_mut().enumerate().for_each(|(i, val)| {
        let offset = i * n;
        let k_row = &knm[offset..offset + n];
        let ci = ct[i];
        let si = st[i];
        let mut acc = 0.0;
        let (k_chunks, k_tail) = k_row.as_chunks::<8>();
        let (s_chunks, s_tail) = st.as_chunks::<8>();
        let (c_chunks, c_tail) = ct.as_chunks::<8>();
        for ((kc, sc), cc) in k_chunks.iter().zip(s_chunks.iter()).zip(c_chunks.iter()) {
            acc += kc[0] * (sc[0] * ci - cc[0] * si)
                + kc[1] * (sc[1] * ci - cc[1] * si)
                + kc[2] * (sc[2] * ci - cc[2] * si)
                + kc[3] * (sc[3] * ci - cc[3] * si)
                + kc[4] * (sc[4] * ci - cc[4] * si)
                + kc[5] * (sc[5] * ci - cc[5] * si)
                + kc[6] * (sc[6] * ci - cc[6] * si)
                + kc[7] * (sc[7] * ci - cc[7] * si);
        }
        let mut coupling = acc;
        for ((&kj, &sj), &cj) in k_tail.iter().zip(s_tail).zip(c_tail) {
            coupling += kj * (sj * ci - cj * si);
        }
        *val = (power[i] + coupling - damping[i] * omega_dot[i]) / inertia[i];
    });
}

/// Advance one inertial Kuramoto RK4 step and return phase/frequency state.
///
/// # Errors
/// Returns the refusal of the stepper for `n`, the timestep, a length or a non-finite input.
pub fn inertial_step(
    theta: &[f64],
    omega_dot: &[f64],
    power: &[f64],
    knm: &[f64],
    inertia: &[f64],
    damping: &[f64],
    n: usize,
    dt: f64,
) -> SpoResult<(Vec<f64>, Vec<f64>)> {
    let mut s = InertialStepper::new(
        n,
        IntegrationConfig {
            dt,
            ..Default::default()
        },
    )?;
    let mut th = theta.to_vec();
    let mut od = omega_dot.to_vec();
    s.step(&mut th, &mut od, power, knm, inertia, damping)?;
    Ok((th, od))
}

/// Run inertial Kuramoto dynamics and return final state plus flattened traces.
///
/// # Errors
/// Returns the refusal of the stepper for `n`, the timestep, a length or a non-finite input.
pub fn inertial_run(
    theta_init: &[f64],
    omega_init: &[f64],
    power: &[f64],
    knm: &[f64],
    inertia: &[f64],
    damping: &[f64],
    n: usize,
    dt: f64,
    n_steps: usize,
) -> SpoResult<InertialRun> {
    let mut s = InertialStepper::new(
        n,
        IntegrationConfig {
            dt,
            ..Default::default()
        },
    )?;
    let mut th = theta_init.to_vec();
    let mut od = omega_init.to_vec();
    let mut th_traj = Vec::with_capacity(n_steps * n);
    let mut od_traj = Vec::with_capacity(n_steps * n);
    for _ in 0..n_steps {
        s.step(&mut th, &mut od, power, knm, inertia, damping)?;
        th_traj.extend_from_slice(&th);
        od_traj.extend_from_slice(&od);
    }
    Ok((th, od, th_traj, od_traj))
}

#[cfg(test)]
mod inertial_run_tests {
    use super::*;

    #[test]
    fn inertial_step_zero_power_and_velocity_keeps_state() {
        let theta = vec![0.2, 1.1];
        let omega_dot = vec![0.0, 0.0];
        let power = vec![0.0, 0.0];
        let knm = vec![0.0; 4];
        let inertia = vec![1.0, 1.0];
        let damping = vec![0.1, 0.1];

        let (new_theta, new_omega) =
            inertial_step(&theta, &omega_dot, &power, &knm, &inertia, &damping, 2, 0.1).unwrap();

        assert_eq!(new_theta, theta);
        assert_eq!(new_omega, omega_dot);
    }

    #[test]
    fn inertial_step_positive_power_accelerates_frequency() {
        let theta = vec![0.0];
        let omega_dot = vec![0.0];
        let power = vec![1.0];
        let knm = vec![0.0];
        let inertia = vec![2.0];
        let damping = vec![0.0];

        let (new_theta, new_omega) =
            inertial_step(&theta, &omega_dot, &power, &knm, &inertia, &damping, 1, 0.1).unwrap();

        assert!((new_theta[0] - 0.0025).abs() < 1e-12);
        assert!((new_omega[0] - 0.05).abs() < 1e-12);
    }

    #[test]
    fn inertial_run_zero_steps_returns_initial_state_and_empty_traces() {
        let theta = vec![0.2, 1.1];
        let omega_dot = vec![0.3, -0.2];
        let power = vec![0.0, 0.0];
        let knm = vec![0.0; 4];
        let inertia = vec![1.0, 1.0];
        let damping = vec![0.1, 0.1];

        let (new_theta, new_omega, theta_trace, omega_trace) = inertial_run(
            &theta, &omega_dot, &power, &knm, &inertia, &damping, 2, 0.1, 0,
        )
        .unwrap();

        assert_eq!(new_theta, theta);
        assert_eq!(new_omega, omega_dot);
        assert!(theta_trace.is_empty());
        assert!(omega_trace.is_empty());
    }

    #[test]
    fn inertial_calls_return_the_refusal_of_the_stepper() {
        let (one, two) = (vec![1.0], vec![1.0; 2]);
        for (power, knm, n, dt) in [
            (&one, &two, 1, 0.1),
            (&two, &one, 1, 0.1),
            (&one, &one, 0, 0.1),
            (&one, &one, 1, f64::NAN),
        ] {
            assert!(inertial_step(&one, &one, power, knm, &one, &one, n, dt).is_err());
            assert!(inertial_run(&one, &one, power, knm, &one, &one, n, dt, 1).is_err());
        }
    }
}
