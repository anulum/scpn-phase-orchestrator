# UPDE Numerics

## Equation

```text
dtheta_i/dt = omega_i
            + sum_j K_ij sin(theta_j - theta_i - alpha_ij)
            + zeta sin(Psi - theta_i)
```

## Integration Methods

### Euler (default)

```text
theta(t+dt) = theta(t) + dt * f(theta(t))
```

First-order. Sufficient when `dt` satisfies the stability condition.

### RK4

```text
k1 = f(theta)
k2 = f(theta + dt/2 * k1)
k3 = f(theta + dt/2 * k2)
k4 = f(theta + dt * k3)
theta(t+dt) = theta(t) + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
```

Fourth-order. Use for stiff systems or when accuracy matters more than speed. 4x the derivative evaluations per step.

### RK45 (Dormand-Prince)

Embedded pair: 5th-order solution with 4th-order error estimate, 6 stages per attempt.

```text
k_i = f(theta + dt * sum_j A[i,j] * k_j)   for i = 0..5
y5  = theta + dt * sum_i B5[i] * k_i        (5th-order, accepted)
y4  = theta + dt * sum_i B4[i] * k_i        (4th-order, error reference)
err = max_i |y5_i - y4_i| / (atol + rtol * max(|theta_i|, |y5_i|))
```

Adaptive step-size control:

- **Accept** (`err <= 1`): grow dt by `min(5, 0.9 * err^{-0.2})`, capped at `10 * dt_base`.
- **Reject** (`err > 1`): shrink dt by `max(0.2, 0.9 * err^{-0.25})`, retry up to 3 times.
- After 3 rejections the current result is accepted to avoid stalling.

Parameters: `atol=1e-6`, `rtol=1e-3` (defaults). The accepted dt is stored in `engine.last_dt` for diagnostics.

Use when oscillator frequencies vary by > 10x or coupling transients create short-lived stiff intervals. ~6x cost per accepted step vs Euler, but permits larger dt when dynamics are smooth.

Coefficients: Dormand & Prince (1980), *J. Comput. Appl. Math.* 6(1), 19–26.

## Stuart-Landau Extension (v0.4)

Coupled phase-amplitude system (Acebrón et al. 2005, Rev. Mod. Phys. 77, 137):

```text
dtheta_i/dt = omega_i + sum_j K_ij sin(theta_j - theta_i - alpha_ij) + zeta sin(Psi - theta_i)
dr_i/dt     = (mu_i - r_i^2) * r_i + epsilon * sum_j K^r_ij * r_j * cos(theta_j - theta_i)
```

State vector `(2N,)`: `state[:N]` = phases, `state[N:]` = amplitudes. Post-step: phases wrapped to `[0, 2π)`, amplitudes clamped `max(0, r_i)`.

Order parameter: `Z = mean(r_i * exp(i*theta_i))`, `R = |Z|`. When amplitudes are uniform this reduces to standard Kuramoto.

Key invariants:

- `r_i >= 0` always (non-negativity enforced by clamp)
- Uncoupled with `mu > 0`: `r -> sqrt(mu)` (supercritical limit cycle)
- Uncoupled with `mu < 0`: `r -> 0` (subcritical decay)
- `epsilon=0, K^r=0`: phase equation reduces to standard Kuramoto

Scratch arrays: `_phase_diff (N,N)`, `_sin_diff (N,N)`, `_cos_diff (N,N)`, `_scratch_dtheta (N,)`, `_scratch_dr (N,)`, `_scratch_deriv (2N,)`.

## Stability Condition

CFL-like bound:

```text
dt < pi / (max(omega) + N * max(K) + zeta)
```

Where `N` is the number of oscillators. The coupling term contributes up to `N * max(K)` to the effective frequency. The π threshold ensures phase change per step stays below half-cycle; exceeding it causes phase jumps that break the wrapping invariant.

The binding spec `sample_period_s` sets `dt`. Validate at initialisation.

## Phase Wrapping

After every step: `theta = theta % (2*pi)`. This is the ONLY place wrapping occurs. Intermediate computations (derivative, scratch arrays) operate on unwrapped differences.

## Scratch Array Pre-Allocation

`UPDEEngine.__init__` allocates:

| Array | Shape | Purpose |
|-------|-------|---------|
| `_phase_diff` | `(N, N)` | `theta_j - theta_i - alpha_ij` |
| `_sin_diff` | `(N, N)` | `sin(phase_diff)` |
| `_scratch_dtheta` | `(N,)` | derivative accumulator |

All operations use `out=` parameter to avoid allocation during stepping. For RK4, `k1`-`k3` are copied since the scratch arrays are reused.

## Numerical Considerations

- `sin(theta_j - theta_i)` handles wrap-around implicitly: `sin(5.9 - 0.1) = sin(5.8) ≈ sin(-0.48)`.
- Double precision (float64) throughout. No single-precision paths.
- Order parameter `R = |mean(exp(i*theta))|` computed via complex arithmetic, not via trigonometric identities.

## References

- **[kuramoto1975]** Y. Kuramoto (1975). Self-entrainment of a population of coupled non-linear oscillators. *Lecture Notes in Physics* 39, 420–422. — UPDE equation origin.
- **[hairer1993]** E. Hairer, S. P. Nørsett & G. Wanner (1993). *Solving Ordinary Differential Equations I*. 2nd ed., Springer. — Euler and RK4 integrator theory.
- **[dormand1980]** J. R. Dormand & P. J. Prince (1980). A family of embedded Runge-Kutta formulae. *J. Comput. Appl. Math.* 6(1), 19–26. — RK45 Butcher tableau.
- **[courant1928]** R. Courant, K. Friedrichs & H. Lewy (1928). Über die partiellen Differenzengleichungen der mathematischen Physik. *Math. Annalen* 100, 32–74. — CFL stability condition.
