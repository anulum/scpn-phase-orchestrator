# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — UPDE batched integrator (Mojo port)

"""Batched Kuramoto / Sakaguchi UPDE integrator as a Mojo executable.

Three methods — Euler, RK4, Dormand-Prince RK45 with adaptive step
control — matching the Rust reference (`spo-engine/src/upde.rs`)
bit-for-bit modulo text-stream rounding.

Stdin layout (single whitespace-separated line):

    RUN n zeta psi dt n_steps method_id n_substeps atol rtol
        phases[0..n] omegas[0..n]
        knm_flat[0..n*n] alpha_flat[0..n*n]

``method_id`` encodes 0 = Euler, 1 = RK4, 2 = RK45. Prints the ``n``
final phases (wrapped to ``[0, 2π)``) one per line.

Build with::

    mojo build mojo/upde_engine.mojo -o mojo/upde_engine_mojo -Xlinker -lm
"""

from std.math import sin, cos, abs
from std.collections import List
from std.ffi import external_call


# Dormand-Prince tableau (shared with spo-engine/src/dp_tableau.rs).
comptime A21: Float64 = 1.0 / 5.0
comptime A31: Float64 = 3.0 / 40.0
comptime A32: Float64 = 9.0 / 40.0
comptime A41: Float64 = 44.0 / 45.0
comptime A42: Float64 = -56.0 / 15.0
comptime A43: Float64 = 32.0 / 9.0
comptime A51: Float64 = 19372.0 / 6561.0
comptime A52: Float64 = -25360.0 / 2187.0
comptime A53: Float64 = 64448.0 / 6561.0
comptime A54: Float64 = -212.0 / 729.0
comptime A61: Float64 = 9017.0 / 3168.0
comptime A62: Float64 = -355.0 / 33.0
comptime A63: Float64 = 46732.0 / 5247.0
comptime A64: Float64 = 49.0 / 176.0
comptime A65: Float64 = -5103.0 / 18656.0
comptime B5_0: Float64 = 35.0 / 384.0
comptime B5_2: Float64 = 500.0 / 1113.0
comptime B5_3: Float64 = 125.0 / 192.0
comptime B5_4: Float64 = -2187.0 / 6784.0
comptime B5_5: Float64 = 11.0 / 84.0
comptime B4_0: Float64 = 5179.0 / 57600.0
comptime B4_2: Float64 = 7571.0 / 16695.0
comptime B4_3: Float64 = 393.0 / 640.0
comptime B4_4: Float64 = -92097.0 / 339200.0
comptime B4_5: Float64 = 187.0 / 2100.0
comptime B4_6: Float64 = 1.0 / 40.0


def compute_derivative(
    theta: List[Float64],
    omegas: List[Float64],
    knm: List[Float64],
    alpha: List[Float64],
    zeta: Float64,
    psi: Float64,
    n: Int,
    mut out: List[Float64],
) -> None:
    for i in range(n):
        var s: Float64 = 0.0
        var offset = i * n
        for j in range(n):
            s += knm[offset + j] * sin(
                theta[j] - theta[i] - alpha[offset + j]
            )
        var driving: Float64 = 0.0
        if zeta != 0.0:
            driving = zeta * sin(psi - theta[i])
        out[i] = omegas[i] + s + driving


def euler_substep(
    mut phases: List[Float64],
    omegas: List[Float64],
    knm: List[Float64],
    alpha: List[Float64],
    zeta: Float64,
    psi: Float64,
    dt: Float64,
    n: Int,
    mut buf: List[Float64],
) -> None:
    compute_derivative(phases, omegas, knm, alpha, zeta, psi, n, buf)
    for i in range(n):
        phases[i] = phases[i] + dt * buf[i]


def rk4_substep(
    mut phases: List[Float64],
    omegas: List[Float64],
    knm: List[Float64],
    alpha: List[Float64],
    zeta: Float64,
    psi: Float64,
    dt: Float64,
    n: Int,
    mut k1: List[Float64],
    mut k2: List[Float64],
    mut k3: List[Float64],
    mut k4: List[Float64],
    mut tmp: List[Float64],
) -> None:
    compute_derivative(phases, omegas, knm, alpha, zeta, psi, n, k1)
    for i in range(n):
        tmp[i] = phases[i] + 0.5 * dt * k1[i]
    compute_derivative(tmp, omegas, knm, alpha, zeta, psi, n, k2)
    for i in range(n):
        tmp[i] = phases[i] + 0.5 * dt * k2[i]
    compute_derivative(tmp, omegas, knm, alpha, zeta, psi, n, k3)
    for i in range(n):
        tmp[i] = phases[i] + dt * k3[i]
    compute_derivative(tmp, omegas, knm, alpha, zeta, psi, n, k4)
    var dt6 = dt / 6.0
    for i in range(n):
        phases[i] = phases[i] + dt6 * (
            k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]
        )


def pow_f64(x: Float64, p: Float64) -> Float64:
    # Written for Mojo 0.26, whose `pow` took only integer exponents for a scalar.
    # We only need x^(−0.2) and x^(−0.25) with positive x, so use
    # exp(p · log(x)). Local `ln`/`exp` via math intrinsics.
    from std.math import exp, log as log_fn
    if x <= 0.0:
        return 0.0
    return exp(p * log_fn(x))


# Most trials of one outer step, as in spo-engine/src/adaptive_step.rs.
comptime MAX_TRIALS: Int = 100000


def rk45_step(
    mut phases: List[Float64],
    omegas: List[Float64],
    knm: List[Float64],
    alpha: List[Float64],
    zeta: Float64,
    psi: Float64,
    atol: Float64,
    rtol: Float64,
    dt_config: Float64,
    last_dt: Float64,
    n: Int,
    mut k1: List[Float64],
    mut k2: List[Float64],
    mut k3: List[Float64],
    mut k4: List[Float64],
    mut k5: List[Float64],
    mut k6: List[Float64],
    mut k7: List[Float64],
    mut y5: List[Float64],
    mut tmp: List[Float64],
) -> Float64:
    """Advance phases by exactly dt_config with error-controlled substeps.

    Returns the proposal for the next substep, never longer than dt_config. When
    a trial is not finite or the tolerance cannot be met, phases are filled with
    NaN, which the caller's output check refuses, and last_dt is returned.
    """
    var size = last_dt
    var remaining = dt_config
    for _ in range(MAX_TRIALS):
        var dt = size
        if remaining < dt:
            dt = remaining
        compute_derivative(phases, omegas, knm, alpha, zeta, psi, n, k1)
        for i in range(n):
            tmp[i] = phases[i] + dt * A21 * k1[i]
        compute_derivative(tmp, omegas, knm, alpha, zeta, psi, n, k2)
        for i in range(n):
            tmp[i] = phases[i] + dt * (A31 * k1[i] + A32 * k2[i])
        compute_derivative(tmp, omegas, knm, alpha, zeta, psi, n, k3)
        for i in range(n):
            tmp[i] = phases[i] + dt * (
                A41 * k1[i] + A42 * k2[i] + A43 * k3[i]
            )
        compute_derivative(tmp, omegas, knm, alpha, zeta, psi, n, k4)
        for i in range(n):
            tmp[i] = phases[i] + dt * (
                A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]
            )
        compute_derivative(tmp, omegas, knm, alpha, zeta, psi, n, k5)
        for i in range(n):
            tmp[i] = phases[i] + dt * (
                A61 * k1[i] + A62 * k2[i] + A63 * k3[i]
                + A64 * k4[i] + A65 * k5[i]
            )
        compute_derivative(tmp, omegas, knm, alpha, zeta, psi, n, k6)
        for i in range(n):
            y5[i] = phases[i] + dt * (
                B5_0 * k1[i] + B5_2 * k3[i] + B5_3 * k4[i]
                + B5_4 * k5[i] + B5_5 * k6[i]
            )
        compute_derivative(y5, omegas, knm, alpha, zeta, psi, n, k7)
        var err_norm: Float64 = 0.0
        var finite = True
        for i in range(n):
            var y4_i = phases[i] + dt * (
                B4_0 * k1[i] + B4_2 * k3[i] + B4_3 * k4[i]
                + B4_4 * k5[i] + B4_5 * k6[i] + B4_6 * k7[i]
            )
            var err_i = abs(y5[i] - y4_i)
            var ap = abs(phases[i])
            var ay = abs(y5[i])
            var mx = ap
            if ay > mx:
                mx = ay
            var scale = atol + rtol * mx
            var ratio = err_i / scale
            # A ratio minus itself is zero only for a finite ratio.
            if ratio - ratio != 0.0:
                finite = False
            if ratio > err_norm:
                err_norm = ratio
        if not finite:
            break
        if err_norm > 1.0:
            var shrink = 0.9 * pow_f64(err_norm, -0.25)
            if shrink < 0.2:
                shrink = 0.2
            size = dt * shrink
            if remaining - size == remaining:
                break
            continue
        for i in range(n):
            phases[i] = y5[i]
        remaining -= dt
        var factor: Float64 = 5.0
        if err_norm > 0.0:
            var cand = 0.9 * pow_f64(err_norm, -0.2)
            if cand < 5.0:
                factor = cand
        var grown = dt * factor
        # The end of the interval may have cut this substep: keep the longer proposal.
        if dt < size and grown < size:
            grown = size
        size = grown
        if size > dt_config:
            size = dt_config
        if remaining <= 0.0:
            return size
    for i in range(n):
        phases[i] = 0.0 / 0.0
    return last_dt


def fmod_positive(x: Float64, m: Float64) -> Float64:
    """Project remainders onto [0, m), canonicalising endpoints to positive zero."""
    var r = external_call["fmod", Float64](x, m)
    if r < 0.0:
        r += m
    if r >= m or r == 0.0:
        return 0.0
    return r


def upde_run(
    mut phases: List[Float64],
    omegas: List[Float64],
    knm: List[Float64],
    alpha: List[Float64],
    n: Int,
    zeta: Float64,
    psi: Float64,
    dt: Float64,
    n_steps: Int,
    method: Int,
    n_substeps: Int,
    atol: Float64,
    rtol: Float64,
) -> None:
    var two_pi = 6.283185307179586
    var k1 = List[Float64](capacity=n)
    var k2 = List[Float64](capacity=n)
    var k3 = List[Float64](capacity=n)
    var k4 = List[Float64](capacity=n)
    var k5 = List[Float64](capacity=n)
    var k6 = List[Float64](capacity=n)
    var k7 = List[Float64](capacity=n)
    var y5 = List[Float64](capacity=n)
    var tmp = List[Float64](capacity=n)
    for _ in range(n):
        k1.append(0.0); k2.append(0.0); k3.append(0.0); k4.append(0.0)
        k5.append(0.0); k6.append(0.0); k7.append(0.0)
        y5.append(0.0); tmp.append(0.0)

    var last_dt = dt
    var sub_dt = dt / Float64(n_substeps)

    for _ in range(n_steps):
        if method == 2:
            last_dt = rk45_step(
                phases, omegas, knm, alpha, zeta, psi,
                atol, rtol, dt, last_dt, n,
                k1, k2, k3, k4, k5, k6, k7, y5, tmp,
            )
        elif method == 1:
            for _ in range(n_substeps):
                rk4_substep(
                    phases, omegas, knm, alpha, zeta, psi, sub_dt, n,
                    k1, k2, k3, k4, tmp,
                )
        else:
            for _ in range(n_substeps):
                euler_substep(
                    phases, omegas, knm, alpha, zeta, psi, sub_dt, n, k1,
                )
        for i in range(n):
            phases[i] = fmod_positive(phases[i], two_pi)


def upde_run_omega_schedule(
    mut phases: List[Float64],
    omega_schedule: List[Float64],
    knm: List[Float64],
    alpha: List[Float64],
    n: Int,
    zeta: Float64,
    psi: Float64,
    dt: Float64,
    n_steps: Int,
    method: Int,
    n_substeps: Int,
    atol: Float64,
    rtol: Float64,
) -> None:
    var two_pi = 6.283185307179586
    var k1 = List[Float64](capacity=n)
    var k2 = List[Float64](capacity=n)
    var k3 = List[Float64](capacity=n)
    var k4 = List[Float64](capacity=n)
    var k5 = List[Float64](capacity=n)
    var k6 = List[Float64](capacity=n)
    var k7 = List[Float64](capacity=n)
    var y5 = List[Float64](capacity=n)
    var tmp = List[Float64](capacity=n)
    var omegas = List[Float64](capacity=n)
    for _ in range(n):
        k1.append(0.0); k2.append(0.0); k3.append(0.0); k4.append(0.0)
        k5.append(0.0); k6.append(0.0); k7.append(0.0)
        y5.append(0.0); tmp.append(0.0); omegas.append(0.0)

    var last_dt = dt
    var sub_dt = dt / Float64(n_substeps)

    for step in range(n_steps):
        var offset = step * n
        for i in range(n):
            omegas[i] = omega_schedule[offset + i]
        if method == 2:
            last_dt = rk45_step(
                phases, omegas, knm, alpha, zeta, psi,
                atol, rtol, dt, last_dt, n,
                k1, k2, k3, k4, k5, k6, k7, y5, tmp,
            )
        elif method == 1:
            for _ in range(n_substeps):
                rk4_substep(
                    phases, omegas, knm, alpha, zeta, psi, sub_dt, n,
                    k1, k2, k3, k4, tmp,
                )
        else:
            for _ in range(n_substeps):
                euler_substep(
                    phases, omegas, knm, alpha, zeta, psi, sub_dt, n, k1,
                )
        for i in range(n):
            phases[i] = fmod_positive(phases[i], two_pi)


def compute_doppler_term(
    velocities: List[Float64],
    knm: List[Float64],
    strength: Float64,
    epsilon: Float64,
    n: Int,
    mut out: List[Float64],
) -> None:
    for i in range(n):
        var row_mass: Float64 = 0.0
        var acc: Float64 = 0.0
        var denom = abs(velocities[i]) + epsilon
        var offset = i * n
        for j in range(n):
            if i == j:
                continue
            var weight = abs(knm[offset + j])
            if weight == 0.0:
                continue
            row_mass += weight
            acc += weight * (velocities[i] - velocities[j]) / denom
        if row_mass > 0.0:
            out[i] = strength * acc / row_mass
        else:
            out[i] = 0.0


def upde_run_doppler_schedule(
    mut phases: List[Float64],
    omega_schedule: List[Float64],
    knm: List[Float64],
    alpha: List[Float64],
    velocity_schedule: List[Float64],
    n: Int,
    strength: Float64,
    epsilon: Float64,
    zeta: Float64,
    psi: Float64,
    dt: Float64,
    n_steps: Int,
    method: Int,
    n_substeps: Int,
    atol: Float64,
    rtol: Float64,
) -> None:
    var two_pi = 6.283185307179586
    var k1 = List[Float64](capacity=n)
    var k2 = List[Float64](capacity=n)
    var k3 = List[Float64](capacity=n)
    var k4 = List[Float64](capacity=n)
    var k5 = List[Float64](capacity=n)
    var k6 = List[Float64](capacity=n)
    var k7 = List[Float64](capacity=n)
    var y5 = List[Float64](capacity=n)
    var tmp = List[Float64](capacity=n)
    var omegas = List[Float64](capacity=n)
    var velocities = List[Float64](capacity=n)
    var doppler = List[Float64](capacity=n)
    var effective = List[Float64](capacity=n)
    for _ in range(n):
        k1.append(0.0); k2.append(0.0); k3.append(0.0); k4.append(0.0)
        k5.append(0.0); k6.append(0.0); k7.append(0.0)
        y5.append(0.0); tmp.append(0.0); omegas.append(0.0)
        velocities.append(0.0); doppler.append(0.0); effective.append(0.0)

    var last_dt = dt
    var sub_dt = dt / Float64(n_substeps)

    for step in range(n_steps):
        var offset = step * n
        for i in range(n):
            omegas[i] = omega_schedule[offset + i]
            velocities[i] = velocity_schedule[offset + i]
        compute_doppler_term(velocities, knm, strength, epsilon, n, doppler)
        for i in range(n):
            effective[i] = omegas[i] + doppler[i]
        if method == 2:
            last_dt = rk45_step(
                phases, effective, knm, alpha, zeta, psi,
                atol, rtol, dt, last_dt, n,
                k1, k2, k3, k4, k5, k6, k7, y5, tmp,
            )
        elif method == 1:
            for _ in range(n_substeps):
                rk4_substep(
                    phases, effective, knm, alpha, zeta, psi, sub_dt, n,
                    k1, k2, k3, k4, tmp,
                )
        else:
            for _ in range(n_substeps):
                euler_substep(
                    phases, effective, knm, alpha, zeta, psi, sub_dt, n, k1,
                )
        for i in range(n):
            phases[i] = fmod_positive(phases[i], two_pi)

def spatial_weight(
    distance: Float64,
    k_base: Float64,
    decay_form: Int,
    decay_exponent: Float64,
    decay_length_scale: Float64,
    epsilon: Float64,
) -> Float64:
    from std.math import exp, sqrt
    if decay_form == 1:
        return k_base * exp(-distance / decay_length_scale)
    if decay_form == 2:
        return k_base / pow_f64(1.0 + distance / decay_length_scale, decay_exponent)
    if decay_form == 3:
        return k_base / sqrt(distance * distance + epsilon)
    return k_base / (1.0 + distance)


def modulate_axial_coupling(
    knm: List[Float64],
    positions: List[Float64],
    n: Int,
    k_base: Float64,
    decay_form: Int,
    decay_exponent: Float64,
    decay_length_scale: Float64,
    epsilon: Float64,
    mut out: List[Float64],
) -> None:
    for i in range(n):
        var offset = i * n
        for j in range(n):
            if i == j:
                out[offset + j] = 0.0
                continue
            var distance = abs(positions[i] - positions[j])
            out[offset + j] = knm[offset + j] * spatial_weight(
                distance,
                k_base,
                decay_form,
                decay_exponent,
                decay_length_scale,
                epsilon,
            )


def upde_run_moving_frame_schedule(
    mut phases: List[Float64],
    mut positions: List[Float64],
    omega_schedule: List[Float64],
    knm: List[Float64],
    alpha: List[Float64],
    velocity_schedule: List[Float64],
    n: Int,
    k_base: Float64,
    decay_form: Int,
    decay_exponent: Float64,
    decay_length_scale: Float64,
    spatial_epsilon: Float64,
    strength: Float64,
    doppler_epsilon: Float64,
    zeta: Float64,
    psi: Float64,
    dt: Float64,
    n_steps: Int,
    method: Int,
    n_substeps: Int,
    atol: Float64,
    rtol: Float64,
) -> None:
    var two_pi = 6.283185307179586
    var k1 = List[Float64](capacity=n)
    var k2 = List[Float64](capacity=n)
    var k3 = List[Float64](capacity=n)
    var k4 = List[Float64](capacity=n)
    var k5 = List[Float64](capacity=n)
    var k6 = List[Float64](capacity=n)
    var k7 = List[Float64](capacity=n)
    var y5 = List[Float64](capacity=n)
    var tmp = List[Float64](capacity=n)
    var omegas = List[Float64](capacity=n)
    var velocities = List[Float64](capacity=n)
    var doppler = List[Float64](capacity=n)
    var effective = List[Float64](capacity=n)
    var modulated = List[Float64](capacity=n * n)
    for _ in range(n):
        k1.append(0.0); k2.append(0.0); k3.append(0.0); k4.append(0.0)
        k5.append(0.0); k6.append(0.0); k7.append(0.0)
        y5.append(0.0); tmp.append(0.0); omegas.append(0.0)
        velocities.append(0.0); doppler.append(0.0); effective.append(0.0)
    for _ in range(n * n):
        modulated.append(0.0)

    var last_dt = dt
    var sub_dt = dt / Float64(n_substeps)

    for step in range(n_steps):
        var offset = step * n
        for i in range(n):
            omegas[i] = omega_schedule[offset + i]
            velocities[i] = velocity_schedule[offset + i]
        modulate_axial_coupling(
            knm,
            positions,
            n,
            k_base,
            decay_form,
            decay_exponent,
            decay_length_scale,
            spatial_epsilon,
            modulated,
        )
        compute_doppler_term(velocities, modulated, strength, doppler_epsilon, n, doppler)
        for i in range(n):
            effective[i] = omegas[i] + doppler[i]
        if method == 2:
            last_dt = rk45_step(
                phases, effective, modulated, alpha, zeta, psi,
                atol, rtol, dt, last_dt, n,
                k1, k2, k3, k4, k5, k6, k7, y5, tmp,
            )
        elif method == 1:
            for _ in range(n_substeps):
                rk4_substep(
                    phases, effective, modulated, alpha, zeta, psi, sub_dt, n,
                    k1, k2, k3, k4, tmp,
                )
        else:
            for _ in range(n_substeps):
                euler_substep(
                    phases, effective, modulated, alpha, zeta, psi, sub_dt, n, k1,
                )
        for i in range(n):
            phases[i] = fmod_positive(phases[i], two_pi)
            positions[i] = positions[i] + velocities[i] * dt


def main() raises:
    var line = input()
    var tokens = List[String]()
    for tok in line.split():
        tokens.append(String(tok))

    var idx = 0
    var op = tokens[idx]; idx += 1
    if op != "RUN" and op != "RUN_SCHEDULE" and op != "RUN_DOPPLER" and op != "RUN_MOVING_FRAME":
        print(-1)
        return

    var n = Int(atol(tokens[idx])); idx += 1
    var k_base: Float64 = 1.0
    var decay_form: Int = 0
    var decay_exponent: Float64 = 1.0
    var decay_length_scale: Float64 = 1.0
    var spatial_epsilon: Float64 = 0.000000000001
    var strength: Float64 = 0.0
    var epsilon: Float64 = 1.0
    if op == "RUN_MOVING_FRAME":
        k_base = atof(tokens[idx]); idx += 1
        decay_form = Int(atol(tokens[idx])); idx += 1
        decay_exponent = atof(tokens[idx]); idx += 1
        decay_length_scale = atof(tokens[idx]); idx += 1
        spatial_epsilon = atof(tokens[idx]); idx += 1
        strength = atof(tokens[idx]); idx += 1
        epsilon = atof(tokens[idx]); idx += 1
    elif op == "RUN_DOPPLER":
        strength = atof(tokens[idx]); idx += 1
        epsilon = atof(tokens[idx]); idx += 1
    var zeta = atof(tokens[idx]); idx += 1
    var psi = atof(tokens[idx]); idx += 1
    var dt = atof(tokens[idx]); idx += 1
    var n_steps = Int(atol(tokens[idx])); idx += 1
    var method = Int(atol(tokens[idx])); idx += 1
    var n_substeps = Int(atol(tokens[idx])); idx += 1
    var atol_ = atof(tokens[idx]); idx += 1
    var rtol_ = atof(tokens[idx]); idx += 1

    var phases = List[Float64](capacity=n)
    for _ in range(n):
        phases.append(atof(tokens[idx])); idx += 1
    var positions = List[Float64](capacity=n)
    if op == "RUN_MOVING_FRAME":
        for _ in range(n):
            positions.append(atof(tokens[idx])); idx += 1
    var omegas = List[Float64](capacity=n)
    var omega_schedule = List[Float64](capacity=n * n_steps)
    if op == "RUN":
        for _ in range(n):
            omegas.append(atof(tokens[idx])); idx += 1
    else:
        for _ in range(n * n_steps):
            omega_schedule.append(atof(tokens[idx])); idx += 1
    var knm = List[Float64](capacity=n * n)
    for _ in range(n * n):
        knm.append(atof(tokens[idx])); idx += 1
    var alpha_arr = List[Float64](capacity=n * n)
    for _ in range(n * n):
        alpha_arr.append(atof(tokens[idx])); idx += 1
    var velocity_schedule = List[Float64](capacity=n * n_steps)
    if op == "RUN_DOPPLER" or op == "RUN_MOVING_FRAME":
        for _ in range(n * n_steps):
            velocity_schedule.append(atof(tokens[idx])); idx += 1

    if op == "RUN":
        upde_run(
            phases, omegas, knm, alpha_arr,
            n, zeta, psi, dt, n_steps, method, n_substeps, atol_, rtol_,
        )
    elif op == "RUN_DOPPLER":
        upde_run_doppler_schedule(
            phases, omega_schedule, knm, alpha_arr, velocity_schedule,
            n, strength, epsilon, zeta, psi, dt, n_steps, method,
            n_substeps, atol_, rtol_,
        )
    elif op == "RUN_MOVING_FRAME":
        upde_run_moving_frame_schedule(
            phases,
            positions,
            omega_schedule,
            knm,
            alpha_arr,
            velocity_schedule,
            n,
            k_base,
            decay_form,
            decay_exponent,
            decay_length_scale,
            spatial_epsilon,
            strength,
            epsilon,
            zeta,
            psi,
            dt,
            n_steps,
            method,
            n_substeps,
            atol_,
            rtol_,
        )
    else:
        upde_run_omega_schedule(
            phases, omega_schedule, knm, alpha_arr,
            n, zeta, psi, dt, n_steps, method, n_substeps, atol_, rtol_,
        )
    for i in range(n):
        print(phases[i])
    if op == "RUN_MOVING_FRAME":
        for i in range(n):
            print(positions[i])
