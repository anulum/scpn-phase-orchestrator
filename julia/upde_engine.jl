# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — UPDE batched integrator (Julia port)

"""
upde_engine.jl

Batched Kuramoto / Sakaguchi UPDE integrator — three methods
(Euler, RK4, Dormand-Prince RK45 with adaptive step control).
Matches the Rust reference (`spo-engine/src/upde.rs`) line-for-line.
"""

module UPDEEngineJL

using LinearAlgebra

export upde_run, upde_run_omega_schedule, upde_run_doppler_schedule,
       upde_run_moving_frame_schedule

const TWO_PI = 2.0 * pi

"""
    wrap_phase(phase::Float64) -> Float64

Project a finite remainder onto `[0, TWO_PI)`, mapping a rounded upper
endpoint and either sign of zero to positive zero.
"""
function wrap_phase(phase::Float64)::Float64
    wrapped = mod(phase, TWO_PI)
    return wrapped >= TWO_PI || wrapped == 0.0 ? 0.0 : wrapped
end

# Dormand-Prince (1980) coefficients (shared with `spo-engine/dp_tableau.rs`).
const A21 = 1.0 / 5.0
const A31 = 3.0 / 40.0
const A32 = 9.0 / 40.0
const A41 = 44.0 / 45.0
const A42 = -56.0 / 15.0
const A43 = 32.0 / 9.0
const A51 = 19372.0 / 6561.0
const A52 = -25360.0 / 2187.0
const A53 = 64448.0 / 6561.0
const A54 = -212.0 / 729.0
const A61 = 9017.0 / 3168.0
const A62 = -355.0 / 33.0
const A63 = 46732.0 / 5247.0
const A64 = 49.0 / 176.0
const A65 = -5103.0 / 18656.0
const B5_0 = 35.0 / 384.0
const B5_2 = 500.0 / 1113.0
const B5_3 = 125.0 / 192.0
const B5_4 = -2187.0 / 6784.0
const B5_5 = 11.0 / 84.0
const B4_0 = 5179.0 / 57600.0
const B4_2 = 7571.0 / 16695.0
const B4_3 = 393.0 / 640.0
const B4_4 = -92097.0 / 339200.0
const B4_5 = 187.0 / 2100.0
const B4_6 = 1.0 / 40.0


function compute_derivative!(
    out::AbstractVector{Float64},
    theta::AbstractVector{Float64},
    omegas::AbstractVector{Float64},
    knm::AbstractMatrix{Float64},
    alpha::AbstractMatrix{Float64},
    zeta::Float64,
    psi::Float64,
    n::Int,
)
    @inbounds for i in 1:n
        s = 0.0
        for j in 1:n
            s += knm[i, j] * sin(theta[j] - theta[i] - alpha[i, j])
        end
        driving = zeta != 0.0 ? zeta * sin(psi - theta[i]) : 0.0
        out[i] = omegas[i] + s + driving
    end
    return out
end


function euler_substep!(
    phases::AbstractVector{Float64},
    omegas::AbstractVector{Float64},
    knm::AbstractMatrix{Float64},
    alpha::AbstractMatrix{Float64},
    zeta::Float64,
    psi::Float64,
    dt::Float64,
    buf::AbstractVector{Float64},
    n::Int,
)
    compute_derivative!(buf, phases, omegas, knm, alpha, zeta, psi, n)
    @inbounds for i in 1:n
        phases[i] += dt * buf[i]
    end
end


function rk4_substep!(
    phases::AbstractVector{Float64},
    omegas::AbstractVector{Float64},
    knm::AbstractMatrix{Float64},
    alpha::AbstractMatrix{Float64},
    zeta::Float64,
    psi::Float64,
    dt::Float64,
    k1::AbstractVector{Float64},
    k2::AbstractVector{Float64},
    k3::AbstractVector{Float64},
    k4::AbstractVector{Float64},
    tmp::AbstractVector{Float64},
    n::Int,
)
    compute_derivative!(k1, phases, omegas, knm, alpha, zeta, psi, n)
    @inbounds for i in 1:n
        tmp[i] = phases[i] + 0.5 * dt * k1[i]
    end
    compute_derivative!(k2, tmp, omegas, knm, alpha, zeta, psi, n)
    @inbounds for i in 1:n
        tmp[i] = phases[i] + 0.5 * dt * k2[i]
    end
    compute_derivative!(k3, tmp, omegas, knm, alpha, zeta, psi, n)
    @inbounds for i in 1:n
        tmp[i] = phases[i] + dt * k3[i]
    end
    compute_derivative!(k4, tmp, omegas, knm, alpha, zeta, psi, n)
    dt6 = dt / 6.0
    @inbounds for i in 1:n
        phases[i] += dt6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
    end
end


# Most trials of one outer step, as in spo-engine/src/adaptive_step.rs.
const MAX_TRIALS = 100_000

"""
    rk45_step!(phases, ..., dt_config, last_dt, ...) -> Float64

Advance ``phases`` by exactly ``dt_config`` with error-controlled substeps and
return the proposal for the next substep, never longer than ``dt_config``. When
a trial is not finite or the tolerance cannot be met, fill ``phases`` with NaN,
which the caller's output check refuses, and return ``last_dt``.
"""
function rk45_step!(
    phases::AbstractVector{Float64},
    omegas::AbstractVector{Float64},
    knm::AbstractMatrix{Float64},
    alpha::AbstractMatrix{Float64},
    zeta::Float64,
    psi::Float64,
    atol::Float64,
    rtol::Float64,
    dt_config::Float64,
    last_dt::Float64,
    k1::AbstractVector{Float64},
    k2::AbstractVector{Float64},
    k3::AbstractVector{Float64},
    k4::AbstractVector{Float64},
    k5::AbstractVector{Float64},
    k6::AbstractVector{Float64},
    k7::AbstractVector{Float64},
    y5::AbstractVector{Float64},
    tmp::AbstractVector{Float64},
    n::Int,
)
    size = last_dt
    remaining = dt_config
    for _ in 1:MAX_TRIALS
        dt = min(size, remaining)
        compute_derivative!(k1, phases, omegas, knm, alpha, zeta, psi, n)
        @inbounds for i in 1:n
            tmp[i] = phases[i] + dt * A21 * k1[i]
        end
        compute_derivative!(k2, tmp, omegas, knm, alpha, zeta, psi, n)
        @inbounds for i in 1:n
            tmp[i] = phases[i] + dt * (A31 * k1[i] + A32 * k2[i])
        end
        compute_derivative!(k3, tmp, omegas, knm, alpha, zeta, psi, n)
        @inbounds for i in 1:n
            tmp[i] = phases[i] + dt * (A41 * k1[i] + A42 * k2[i] + A43 * k3[i])
        end
        compute_derivative!(k4, tmp, omegas, knm, alpha, zeta, psi, n)
        @inbounds for i in 1:n
            tmp[i] = phases[i] + dt * (
                A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]
            )
        end
        compute_derivative!(k5, tmp, omegas, knm, alpha, zeta, psi, n)
        @inbounds for i in 1:n
            tmp[i] = phases[i] + dt * (
                A61 * k1[i] + A62 * k2[i] + A63 * k3[i]
                + A64 * k4[i] + A65 * k5[i]
            )
        end
        compute_derivative!(k6, tmp, omegas, knm, alpha, zeta, psi, n)
        @inbounds for i in 1:n
            y5[i] = phases[i] + dt * (
                B5_0 * k1[i] + B5_2 * k3[i] + B5_3 * k4[i]
                + B5_4 * k5[i] + B5_5 * k6[i]
            )
        end
        compute_derivative!(k7, y5, omegas, knm, alpha, zeta, psi, n)
        err_norm = 0.0
        @inbounds for i in 1:n
            y4_i = phases[i] + dt * (
                B4_0 * k1[i] + B4_2 * k3[i] + B4_3 * k4[i]
                + B4_4 * k5[i] + B4_5 * k6[i] + B4_6 * k7[i]
            )
            err_i = abs(y5[i] - y4_i)
            scale = atol + rtol * max(abs(phases[i]), abs(y5[i]))
            # `max` returns NaN when either value is NaN.
            err_norm = max(err_norm, err_i / scale)
        end
        isfinite(err_norm) || break
        if err_norm > 1.0
            size = dt * max(0.9 * err_norm^(-0.25), 0.2)
            remaining - size == remaining && break
            continue
        end
        @inbounds for i in 1:n
            phases[i] = y5[i]
        end
        remaining -= dt
        grown = dt * (err_norm > 0.0 ? min(0.9 * err_norm^(-0.2), 5.0) : 5.0)
        # The end of the interval may have cut this substep: keep the longer proposal.
        size = min(dt < size ? max(size, grown) : grown, dt_config)
        remaining <= 0.0 && return size
    end
    fill!(phases, NaN)
    return last_dt
end


"""
    upde_run(phases_init, omegas, knm_flat, alpha_flat, n,
             zeta, psi, dt, n_steps, method, n_substeps, atol, rtol)
        -> Vector{Float64}

Integrate the Kuramoto UPDE for ``n_steps`` steps and return the
final phases wrapped to ``[0, 2π)``. ``method`` is
``"euler" | "rk4" | "rk45"``.
"""
function upde_run(
    phases_init::AbstractVector{Float64},
    omegas::AbstractVector{Float64},
    knm_flat::AbstractVector{Float64},
    alpha_flat::AbstractVector{Float64},
    n::Integer,
    zeta::Float64,
    psi::Float64,
    dt::Float64,
    n_steps::Integer,
    method::AbstractString,
    n_substeps::Integer,
    atol::Float64,
    rtol::Float64,
)
    length(phases_init) == n || error("phases shape mismatch")
    length(omegas) == n || error("omegas shape mismatch")
    length(knm_flat) == n * n || error("knm shape mismatch")
    length(alpha_flat) == n * n || error("alpha shape mismatch")
    n_substeps >= 1 || error("n_substeps must be ≥ 1")

    knm = permutedims(reshape(collect(knm_flat), n, n))
    alpha = permutedims(reshape(collect(alpha_flat), n, n))
    phases = collect(phases_init)

    k1 = zeros(Float64, n)
    k2 = zeros(Float64, n)
    k3 = zeros(Float64, n)
    k4 = zeros(Float64, n)
    k5 = zeros(Float64, n)
    k6 = zeros(Float64, n)
    k7 = zeros(Float64, n)
    y5 = zeros(Float64, n)
    tmp = zeros(Float64, n)

    last_dt = dt
    sub_dt = dt / Float64(n_substeps)

    for _ in 1:n_steps
        if method == "rk45"
            last_dt = rk45_step!(
                phases, omegas, knm, alpha, zeta, psi,
                atol, rtol, dt, last_dt,
                k1, k2, k3, k4, k5, k6, k7, y5, tmp, n,
            )
        elseif method == "rk4"
            for _ in 1:n_substeps
                rk4_substep!(
                    phases, omegas, knm, alpha, zeta, psi, sub_dt,
                    k1, k2, k3, k4, tmp, n,
                )
            end
        elseif method == "euler"
            for _ in 1:n_substeps
                euler_substep!(
                    phases, omegas, knm, alpha, zeta, psi, sub_dt,
                    k1, n,
                )
            end
        else
            error("unknown method: $method")
        end
        @inbounds for i in 1:n
            phases[i] = wrap_phase(phases[i])
        end
    end

    return phases
end


"""
    upde_run_omega_schedule(phases_init, omega_schedule, knm_flat,
                            alpha_flat, n, zeta, psi, dt, n_steps,
                            method, n_substeps, atol, rtol)
        -> Vector{Float64}

Integrate the Kuramoto UPDE with one natural-frequency vector per
outer step. The schedule matrix has shape ``(n_steps, n)`` and row
``s`` is used for outer step ``s``.
"""
function upde_run_omega_schedule(
    phases_init::AbstractVector{Float64},
    omega_schedule::AbstractMatrix{Float64},
    knm_flat::AbstractVector{Float64},
    alpha_flat::AbstractVector{Float64},
    n::Integer,
    zeta::Float64,
    psi::Float64,
    dt::Float64,
    n_steps::Integer,
    method::AbstractString,
    n_substeps::Integer,
    atol::Float64,
    rtol::Float64,
)
    length(phases_init) == n || error("phases shape mismatch")
    size(omega_schedule, 1) == n_steps || error("omega_schedule step mismatch")
    size(omega_schedule, 2) == n || error("omega_schedule oscillator mismatch")
    length(knm_flat) == n * n || error("knm shape mismatch")
    length(alpha_flat) == n * n || error("alpha shape mismatch")
    n_substeps >= 1 || error("n_substeps must be ≥ 1")

    knm = permutedims(reshape(collect(knm_flat), n, n))
    alpha = permutedims(reshape(collect(alpha_flat), n, n))
    phases = collect(phases_init)

    k1 = zeros(Float64, n)
    k2 = zeros(Float64, n)
    k3 = zeros(Float64, n)
    k4 = zeros(Float64, n)
    k5 = zeros(Float64, n)
    k6 = zeros(Float64, n)
    k7 = zeros(Float64, n)
    y5 = zeros(Float64, n)
    tmp = zeros(Float64, n)

    last_dt = dt
    sub_dt = dt / Float64(n_substeps)

    for step in 1:n_steps
        omegas = vec(omega_schedule[step, :])
        if method == "rk45"
            last_dt = rk45_step!(
                phases, omegas, knm, alpha, zeta, psi,
                atol, rtol, dt, last_dt,
                k1, k2, k3, k4, k5, k6, k7, y5, tmp, n,
            )
        elseif method == "rk4"
            for _ in 1:n_substeps
                rk4_substep!(
                    phases, omegas, knm, alpha, zeta, psi, sub_dt,
                    k1, k2, k3, k4, tmp, n,
                )
            end
        elseif method == "euler"
            for _ in 1:n_substeps
                euler_substep!(
                    phases, omegas, knm, alpha, zeta, psi, sub_dt,
                    k1, n,
                )
            end
        else
            error("unknown method: $method")
        end
        @inbounds for i in 1:n
            phases[i] = wrap_phase(phases[i])
        end
    end

    return phases
end


function doppler_term!(
    out::AbstractVector{Float64},
    velocities::AbstractVector{Float64},
    knm::AbstractMatrix{Float64},
    strength::Float64,
    epsilon::Float64,
    n::Int,
)
    @inbounds for i in 1:n
        row_mass = 0.0
        acc = 0.0
        denom = abs(velocities[i]) + epsilon
        for j in 1:n
            if i == j
                continue
            end
            weight = abs(knm[i, j])
            if weight == 0.0
                continue
            end
            row_mass += weight
            acc += weight * (velocities[i] - velocities[j]) / denom
        end
        out[i] = row_mass > 0.0 ? strength * acc / row_mass : 0.0
    end
    return out
end


"""
    upde_run_doppler_schedule(phases_init, omega_schedule, knm_flat,
                              alpha_flat, velocity_schedule, n,
                              doppler_strength, doppler_epsilon, zeta,
                              psi, dt, n_steps, method, n_substeps,
                              atol, rtol)
        -> Vector{Float64}

Integrate the Kuramoto UPDE with one natural-frequency vector and one scalar
velocity vector per outer step. The Doppler correction is graph-weighted by the
active absolute coupling row and added to the frequency schedule before each
outer step.
"""
function upde_run_doppler_schedule(
    phases_init::AbstractVector{Float64},
    omega_schedule::AbstractMatrix{Float64},
    knm_flat::AbstractVector{Float64},
    alpha_flat::AbstractVector{Float64},
    velocity_schedule::AbstractMatrix{Float64},
    n::Integer,
    doppler_strength::Float64,
    doppler_epsilon::Float64,
    zeta::Float64,
    psi::Float64,
    dt::Float64,
    n_steps::Integer,
    method::AbstractString,
    n_substeps::Integer,
    atol::Float64,
    rtol::Float64,
)
    length(phases_init) == n || error("phases shape mismatch")
    size(omega_schedule, 1) == n_steps || error("omega_schedule step mismatch")
    size(omega_schedule, 2) == n || error("omega_schedule oscillator mismatch")
    size(velocity_schedule, 1) == n_steps || error("velocity_schedule step mismatch")
    size(velocity_schedule, 2) == n || error("velocity_schedule oscillator mismatch")
    length(knm_flat) == n * n || error("knm shape mismatch")
    length(alpha_flat) == n * n || error("alpha shape mismatch")
    n_substeps >= 1 || error("n_substeps must be >= 1")
    doppler_epsilon > 0.0 || error("doppler_epsilon must be positive")

    knm = permutedims(reshape(collect(knm_flat), n, n))
    alpha = permutedims(reshape(collect(alpha_flat), n, n))
    phases = collect(phases_init)

    k1 = zeros(Float64, n)
    k2 = zeros(Float64, n)
    k3 = zeros(Float64, n)
    k4 = zeros(Float64, n)
    k5 = zeros(Float64, n)
    k6 = zeros(Float64, n)
    k7 = zeros(Float64, n)
    y5 = zeros(Float64, n)
    tmp = zeros(Float64, n)
    doppler = zeros(Float64, n)
    effective = zeros(Float64, n)

    last_dt = dt
    sub_dt = dt / Float64(n_substeps)

    for step in 1:n_steps
        omegas = vec(omega_schedule[step, :])
        velocities = vec(velocity_schedule[step, :])
        doppler_term!(doppler, velocities, knm, doppler_strength, doppler_epsilon, n)
        @inbounds for i in 1:n
            effective[i] = omegas[i] + doppler[i]
        end
        if method == "rk45"
            last_dt = rk45_step!(
                phases, effective, knm, alpha, zeta, psi,
                atol, rtol, dt, last_dt,
                k1, k2, k3, k4, k5, k6, k7, y5, tmp, n,
            )
        elseif method == "rk4"
            for _ in 1:n_substeps
                rk4_substep!(
                    phases, effective, knm, alpha, zeta, psi, sub_dt,
                    k1, k2, k3, k4, tmp, n,
                )
            end
        elseif method == "euler"
            for _ in 1:n_substeps
                euler_substep!(
                    phases, effective, knm, alpha, zeta, psi, sub_dt,
                    k1, n,
                )
            end
        else
            error("unknown method: $method")
        end
        @inbounds for i in 1:n
            phases[i] = wrap_phase(phases[i])
        end
    end

    return phases
end

function spatial_weight(
    distance::Float64,
    k_base::Float64,
    decay_form::Integer,
    decay_exponent::Float64,
    decay_length_scale::Float64,
    epsilon::Float64,
)
    if decay_form == 1
        return k_base * exp(-distance / decay_length_scale)
    elseif decay_form == 2
        return k_base / (1.0 + distance / decay_length_scale)^decay_exponent
    elseif decay_form == 3
        return k_base / sqrt(distance * distance + epsilon)
    end
    return k_base / (1.0 + distance)
end


function modulate_axial_coupling!(
    out::AbstractMatrix{Float64},
    knm::AbstractMatrix{Float64},
    positions::AbstractVector{Float64},
    k_base::Float64,
    decay_form::Integer,
    decay_exponent::Float64,
    decay_length_scale::Float64,
    epsilon::Float64,
    n::Int,
)
    @inbounds for i in 1:n
        for j in 1:n
            if i == j
                out[i, j] = 0.0
                continue
            end
            distance = abs(positions[i] - positions[j])
            out[i, j] = knm[i, j] * spatial_weight(
                distance,
                k_base,
                decay_form,
                decay_exponent,
                decay_length_scale,
                epsilon,
            )
        end
    end
    return out
end


"""
    upde_run_moving_frame_schedule(phases_init, positions_init, omega_schedule,
                                   knm_flat, alpha_flat, velocity_schedule, n,
                                   spatial_k_base, spatial_decay_form,
                                   spatial_decay_exponent,
                                   spatial_decay_length_scale, spatial_epsilon,
                                   doppler_strength, doppler_epsilon, zeta,
                                   psi, dt, n_steps, method, n_substeps,
                                   atol, rtol)
        -> Vector{Float64}

Integrate phase and axial chamber-frame positions jointly. The returned vector
is `vcat(final_phases, final_positions)`.
"""
function upde_run_moving_frame_schedule(
    phases_init::AbstractVector{Float64},
    positions_init::AbstractVector{Float64},
    omega_schedule::AbstractMatrix{Float64},
    knm_flat::AbstractVector{Float64},
    alpha_flat::AbstractVector{Float64},
    velocity_schedule::AbstractMatrix{Float64},
    n::Integer,
    spatial_k_base::Float64,
    spatial_decay_form::Integer,
    spatial_decay_exponent::Float64,
    spatial_decay_length_scale::Float64,
    spatial_epsilon::Float64,
    doppler_strength::Float64,
    doppler_epsilon::Float64,
    zeta::Float64,
    psi::Float64,
    dt::Float64,
    n_steps::Integer,
    method::AbstractString,
    n_substeps::Integer,
    atol::Float64,
    rtol::Float64,
)
    length(phases_init) == n || error("phases shape mismatch")
    length(positions_init) == n || error("positions shape mismatch")
    size(omega_schedule, 1) == n_steps || error("omega_schedule step mismatch")
    size(omega_schedule, 2) == n || error("omega_schedule oscillator mismatch")
    size(velocity_schedule, 1) == n_steps || error("velocity_schedule step mismatch")
    size(velocity_schedule, 2) == n || error("velocity_schedule oscillator mismatch")
    length(knm_flat) == n * n || error("knm shape mismatch")
    length(alpha_flat) == n * n || error("alpha shape mismatch")
    n_substeps >= 1 || error("n_substeps must be >= 1")
    spatial_k_base >= 0.0 || error("spatial_k_base must be non-negative")
    spatial_decay_exponent > 0.0 || error("spatial_decay_exponent must be positive")
    spatial_decay_length_scale > 0.0 || error("spatial_decay_length_scale must be positive")
    spatial_epsilon > 0.0 || error("spatial_epsilon must be positive")
    doppler_epsilon > 0.0 || error("doppler_epsilon must be positive")

    knm = permutedims(reshape(collect(knm_flat), n, n))
    alpha = permutedims(reshape(collect(alpha_flat), n, n))
    phases = collect(phases_init)
    positions = collect(positions_init)

    k1 = zeros(Float64, n)
    k2 = zeros(Float64, n)
    k3 = zeros(Float64, n)
    k4 = zeros(Float64, n)
    k5 = zeros(Float64, n)
    k6 = zeros(Float64, n)
    k7 = zeros(Float64, n)
    y5 = zeros(Float64, n)
    tmp = zeros(Float64, n)
    doppler = zeros(Float64, n)
    effective = zeros(Float64, n)
    modulated = zeros(Float64, n, n)

    last_dt = dt
    sub_dt = dt / Float64(n_substeps)

    for step in 1:n_steps
        omegas = vec(omega_schedule[step, :])
        velocities = vec(velocity_schedule[step, :])
        modulate_axial_coupling!(
            modulated,
            knm,
            positions,
            spatial_k_base,
            spatial_decay_form,
            spatial_decay_exponent,
            spatial_decay_length_scale,
            spatial_epsilon,
            n,
        )
        doppler_term!(doppler, velocities, modulated, doppler_strength, doppler_epsilon, n)
        @inbounds for i in 1:n
            effective[i] = omegas[i] + doppler[i]
        end
        if method == "rk45"
            last_dt = rk45_step!(
                phases, effective, modulated, alpha, zeta, psi,
                atol, rtol, dt, last_dt,
                k1, k2, k3, k4, k5, k6, k7, y5, tmp, n,
            )
        elseif method == "rk4"
            for _ in 1:n_substeps
                rk4_substep!(
                    phases, effective, modulated, alpha, zeta, psi, sub_dt,
                    k1, k2, k3, k4, tmp, n,
                )
            end
        elseif method == "euler"
            for _ in 1:n_substeps
                euler_substep!(
                    phases, effective, modulated, alpha, zeta, psi, sub_dt,
                    k1, n,
                )
            end
        else
            error("unknown method: $method")
        end
        @inbounds for i in 1:n
            phases[i] = wrap_phase(phases[i])
            positions[i] += velocities[i] * dt
        end
    end

    return vcat(phases, positions)
end

end  # module
