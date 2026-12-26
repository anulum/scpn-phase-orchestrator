// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — WASM bindings (Optimized)

//! Mean-field Kuramoto oscillators for the browser.
//!
//! The crate stands alone: it shares no code with `spo-engine` and serves the
//! playground and small pages.
#![forbid(unsafe_code)]

use js_sys::Float64Array;
use wasm_bindgen::prelude::*;

/// A ring of oscillators that JavaScript advances step by step.
#[wasm_bindgen]
pub struct WasmEngine {
    n: usize,
    phases: Vec<f64>,
    sin_theta: Vec<f64>,
    cos_theta: Vec<f64>,
}

#[wasm_bindgen]
impl WasmEngine {
    /// Create `n` oscillators at phase zero.
    ///
    /// # Errors
    ///
    /// Throws when `n` is zero, for which no order parameter exists.
    #[wasm_bindgen(constructor)]
    pub fn new(n: usize) -> Result<WasmEngine, JsError> {
        if n == 0 {
            return Err(JsError::new("n must be at least 1"));
        }
        Ok(Self {
            n,
            phases: vec![0.0; n],
            sin_theta: vec![0.0; n],
            cos_theta: vec![0.0; n],
        })
    }

    /// Replace the phases, in radians.
    ///
    /// # Errors
    ///
    /// Throws when `new_phases` does not hold one value for each oscillator.
    /// The engine then keeps its phases.
    pub fn set_phases(&mut self, new_phases: Float64Array) -> Result<(), JsError> {
        self.phases = self.one_for_each("phases", &new_phases)?;
        Ok(())
    }

    /// Return a copy of the phases, in radians, that JavaScript owns.
    ///
    /// Later steps, growing memory and `free` do not change it.
    #[must_use]
    pub fn get_phases(&self) -> Float64Array {
        Float64Array::from(self.phases.as_slice())
    }

    /// Advance one Euler step of `dt` and return the order parameter R of the
    /// phases before that step.
    ///
    /// # Errors
    ///
    /// Throws when `omegas` does not hold one value for each oscillator. The
    /// engine then keeps its phases.
    pub fn step(&mut self, omegas: Float64Array, coupling: f64, dt: f64) -> Result<f64, JsError> {
        let omegas = self.one_for_each("omegas", &omegas)?;
        Ok(self.advance(&omegas, coupling, dt))
    }

    /// Advance `n_steps` steps and return the order parameter R of the phases
    /// before the last one, or 0 without a step.
    ///
    /// # Errors
    ///
    /// Throws when `omegas` does not hold one value for each oscillator. The
    /// engine then keeps its phases.
    pub fn run(
        &mut self,
        omegas: Float64Array,
        coupling: f64,
        dt: f64,
        n_steps: usize,
    ) -> Result<f64, JsError> {
        let omegas = self.one_for_each("omegas", &omegas)?;
        let mut r = 0.0;
        for _ in 0..n_steps {
            r = self.advance(&omegas, coupling, dt);
        }
        Ok(r)
    }
}

impl WasmEngine {
    /// Copy `values` into Rust, provided there is one for each oscillator.
    fn one_for_each(&self, name: &str, values: &Float64Array) -> Result<Vec<f64>, JsError> {
        let values = values.to_vec();
        if values.len() == self.n {
            return Ok(values);
        }
        Err(JsError::new(&format!(
            "{name} must hold {} values, one for each oscillator, and holds {}",
            self.n,
            values.len()
        )))
    }

    /// Advance one step; `omegas` holds one value for each oscillator.
    fn advance(&mut self, omegas: &[f64], coupling: f64, dt: f64) -> f64 {
        let n = self.n;
        let mut sum_s = 0.0;
        let mut sum_c = 0.0;

        for i in 0..n {
            let (s, c) = self.phases[i].sin_cos();
            self.sin_theta[i] = s;
            self.cos_theta[i] = c;
            sum_s += s;
            sum_c += c;
        }

        let inv_n = 1.0 / n as f64;
        let r = (sum_s * sum_s + sum_c * sum_c).sqrt() * inv_n;
        let (s_psi, c_psi) = if r > 1e-15 {
            let psi = sum_s.atan2(sum_c);
            psi.sin_cos()
        } else {
            (0.0, 0.0)
        };

        let ks = coupling * r;

        for (i, omega) in omegas.iter().copied().enumerate() {
            // sin(psi - theta) = s_psi * cos_theta - c_psi * sin_theta
            let coupling_term = ks * (s_psi * self.cos_theta[i] - c_psi * self.sin_theta[i]);
            self.phases[i] += (omega + coupling_term) * dt;
        }

        r
    }
}
