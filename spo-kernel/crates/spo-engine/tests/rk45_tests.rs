// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — RK45 integration tests

use spo_engine::upde::UPDEStepper;
use spo_types::{IntegrationConfig, Method};
use std::f64::consts::TAU;

fn rk45_config(dt: f64) -> IntegrationConfig {
    IntegrationConfig {
        dt,
        method: Method::RK45,
        n_substeps: 1,
        atol: 1e-6,
        rtol: 1e-3,
    }
}

fn zero_alpha(n: usize) -> Vec<f64> {
    vec![0.0; n * n]
}

#[test]
fn rk45_phases_stay_bounded() {
    let n = 8;
    let mut s = UPDEStepper::new(n, rk45_config(0.01)).unwrap();
    let mut phases: Vec<f64> = (0..n).map(|i| i as f64 * TAU / n as f64).collect();
    let omegas = vec![2.0; n];
    let mut knm = vec![0.1; n * n];
    let alpha = zero_alpha(n);

    for _ in 0..500 {
        s.step(&mut phases, &omegas, &mut knm, 0.0, 0.0, &alpha)
            .unwrap();
    }
    for &p in &phases {
        assert!((0.0..TAU).contains(&p), "phase {p} out of [0, 2pi)");
    }
}

#[test]
fn rk45_step_covers_the_configured_time() {
    let n = 4;
    let mut s = UPDEStepper::new(n, rk45_config(0.01)).unwrap();
    let mut phases = vec![1.0; n];
    let omegas = vec![1.0; n];
    let mut knm = vec![0.0; n * n];
    let alpha = zero_alpha(n);

    for _ in 0..100 {
        s.step(&mut phases, &omegas, &mut knm, 0.0, 0.0, &alpha)
            .unwrap();
    }
    for &p in &phases {
        assert!((p - 2.0).abs() < 1e-12, "phase {p}, expected 2.0");
    }
    assert!((s.last_dt() - 0.01).abs() < 1e-15);
}

/// Strong coupling, for which one step of 0.25 needs many substeps.
fn coupled_system(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let phases = (0..n).map(|i| 0.7 * i as f64).collect();
    let omegas = (0..n).map(|i| 0.8 + 0.1 * i as f64).collect();
    let mut knm = vec![40.0 / n as f64; n * n];
    for i in 0..n {
        knm[i * n + i] = 0.0;
    }
    (phases, omegas, knm, vec![0.1; n * n])
}

#[test]
fn rk45_long_step_meets_the_tolerance() {
    let n = 8;
    let (start, omegas, mut knm, alpha) = coupled_system(n);
    let strict = IntegrationConfig {
        atol: 1e-9,
        rtol: 1e-9,
        ..rk45_config(0.25)
    };
    let fine = IntegrationConfig {
        method: Method::RK4,
        ..rk45_config(0.0005)
    };

    let mut adaptive = start.clone();
    let mut s = UPDEStepper::new(n, strict).unwrap();
    s.run(&mut adaptive, &omegas, &mut knm, 0.3, 0.2, &alpha, 2)
        .unwrap();
    let mut reference = start;
    let mut r = UPDEStepper::new(n, fine).unwrap();
    r.run(&mut reference, &omegas, &mut knm, 0.3, 0.2, &alpha, 1000)
        .unwrap();

    for (a, b) in adaptive.iter().zip(&reference) {
        assert!((a - b).sin().abs() < 1e-8, "{a} differs from {b}");
    }
    assert!(s.last_dt() < 0.25, "the proposal follows the tolerance");
}

#[test]
fn rk45_refuses_a_tolerance_out_of_reach_and_recovers() {
    let n = 2;
    let mut s = UPDEStepper::new(n, rk45_config(0.01)).unwrap();
    let mut phases = vec![0.1, 1.0];
    let omegas = vec![1.0; n];
    let mut steep = vec![0.0, 1e300, 1e300, 0.0];
    let alpha = zero_alpha(n);

    let refused = s.step(&mut phases, &omegas, &mut steep, 0.0, 0.0, &alpha);
    assert!(refused.unwrap_err().to_string().contains("cannot meet"));
    assert_eq!(phases, [0.1, 1.0]);
    assert!((s.last_dt() - 0.01).abs() < 1e-15);

    let mut none = vec![0.0; n * n];
    s.step(&mut phases, &omegas, &mut none, 0.0, 0.0, &alpha)
        .unwrap();
    assert!((phases[0] - 0.11).abs() < 1e-12);
}

#[test]
fn rk45_synchronisation_tendency() {
    let n = 8;
    let mut s = UPDEStepper::new(n, rk45_config(0.01)).unwrap();
    let mut phases: Vec<f64> = (0..n).map(|i| 0.1 + 0.02 * i as f64).collect();
    let omegas = vec![1.0; n];
    let mut knm = vec![5.0; n * n];
    for i in 0..n {
        knm[i * n + i] = 0.0;
    }
    let alpha = zero_alpha(n);

    let r_before = spo_engine::order_params::compute_order_parameter(&phases).0;
    s.run(&mut phases, &omegas, &mut knm, 0.0, 0.0, &alpha, 500)
        .unwrap();
    let r_after = spo_engine::order_params::compute_order_parameter(&phases).0;

    assert!(
        r_after > r_before,
        "R should increase: {r_before:.4} -> {r_after:.4}"
    );
}

#[test]
fn rk45_last_dt_exposed() {
    let n = 4;
    let s = UPDEStepper::new(n, rk45_config(0.01)).unwrap();
    assert!((s.last_dt() - 0.01).abs() < 1e-15);
}
