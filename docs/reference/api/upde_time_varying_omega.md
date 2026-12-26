# UPDE — Time-varying natural frequencies

`UPDEEngine` supports natural-frequency schedules for systems where each
oscillator's intrinsic angular frequency is a function of outer-step time:

```text
dtheta_i/dt = omega_i(t) + sum_j K_ij sin(theta_j - theta_i - alpha_ij)
              + zeta sin(Psi - theta_i)
```

This is the PHA-C.5 surface required by moving-frame and Doppler workflows. It
keeps the ordinary fixed-omega API intact while adding two production-safe forms:

| Form | API | Use case |
| --- | --- | --- |
| Fixed constructor omega | `UPDEEngine(..., omega=array)` | Reuse the same frequency vector across many `step()` or `run()` calls without passing it every time. |
| Callable omega | `UPDEEngine(..., omega=lambda t: omega0 + slope*t)` | Chirps, drifting clocks, moving-agent frequency shifts, thermal detuning, Doppler preparation, or measured frequency schedules. |

Existing calls such as `engine.step(phases, omegas, knm, zeta, psi, alpha)` and
`engine.run(phases, omegas, knm, zeta, psi, alpha, n_steps)` remain valid.
Configured omega is used only when the call does not provide an explicit
frequency vector.

## Example

```python
import numpy as np
from scpn_phase_orchestrator.upde import UPDEEngine

n = 4
dt = 1.0e-6
omega0 = np.array([1.0, 1.1, 0.9, 1.2])
slope = np.array([-0.01, 0.0, 0.02, -0.015])
knm = np.zeros((n, n))
alpha = np.zeros((n, n))
phases = np.zeros(n)

engine = UPDEEngine(
    n,
    dt=dt,
    method="euler",
    omega=lambda t: omega0 + slope * t,
)

final_phases = engine.run(phases, knm=knm, alpha=alpha, n_steps=100)
current_omega = engine.omega_current
current_time = engine.time
```

For zero coupling and no drive, a linear schedule has the analytic reference

```text
theta_i(T) = theta_i(0) + omega_i(0) T + 0.5 slope_i T^2.
```

The module-specific regression tests use a 1 microsecond step to keep the Euler
schedule error within the 1 ppm acceptance envelope.

## Backend contract

Callable frequencies are resolved into a finite real-valued schedule matrix with
shape `(n_steps, n_oscillators)`. The stateless schedule runner then dispatches
that matrix through the same backend chain as fixed-omega UPDE:

| Backend | Schedule surface |
| --- | --- |
| Rust | `PyUPDEStepper.run_omega_schedule()` |
| Go | `UPDERunOmegaSchedule` in `go/upde_engine.go` |
| Julia | `UPDEEngineJL.upde_run_omega_schedule()` |
| Mojo | `RUN_SCHEDULE` operation in `mojo/upde_engine.mojo` |
| Python | `upde_run_omega_schedule_python()` |

Each backend receives the same row-major schedule. Validation rejects boolean,
complex, non-finite, empty, wrong-rank, and wrong-width schedules before any
integration result is accepted.

After each positive outer step, all five producers project phases to float64
`[0, 2*pi)`, mapping a rounded upper remainder and signed zero to positive zero
while retaining interior values. Nonfinite computed phases still refuse.
Julia native domain errors are translated to `ValueError` at its Python bridge;
other Julia runtime errors propagate. The WebGPU Euler bridge has no frequency-
schedule implementation. See the [phase and recovery contract](upde.md#core-kuramoto-engine)
and [current runtime/parity data](../data/upde_phase_wrapping_benchmark_2026-10-01.json).

The dense Rust schedule binding snapshots frequencies, phases and lag at entry,
then releases their NumPy borrow guards before acquiring writable coupling.
Shared or partially overlapping input views therefore retain those initial
values throughout a batched call. Enabled native plasticity still writes each
coupling update back to the caller. See
[shared NumPy storage](upde.md#shared-numpy-storage) for native borrow refusals
and the separate moving-frame/CSR scope.

An explicit public `engine.ACTIVE_BACKEND = "python"` override reaches the
NumPy schedule runner even when accelerators are available. Default
fastest-first selection remains unchanged.

Callable-frequency `UPDEEngine.run()` uses this schedule dispatcher too.
When Rust is selected, its coupling must be writable even with plasticity
disabled; readonly coupling raises `ValueError` without advancing phase/time/
frequency state. Other CPU paths accept readonly coupling. Use a writable
copy for backend-independent admission; see
[shared storage](upde.md#shared-numpy-storage).

## Benchmark gate

Run the local parity gate:

```bash
PYTHONPATH=src python benchmarks/upde_time_varying_omega_benchmark.py --parity-gate
```

The committed result is local regression evidence only. It records backend
availability and parity, but does not make production timing claims unless the
run is repeated under the repository benchmark-isolation requirements.

## When to apply time-varying omega

- Real systems drift. This API is the contract-safe path for adding that drift without
  changing every engine call-site.
- It is most useful when clocks or sensors have predictable schedules (thermal drift,
  rotational speedup, moving-frame corrections).
- Validation remains strict before dispatch to any backend, so you get predictable
  behavior under missing toolchains and mixed-precision runners.

## Business context

Time-varying frequency support is the reliability bridge between textbook
simulation and real hardware timing realities.

In production settings, intrinsic frequencies drift due to thermal, mechanical,
and environmental effects. The callable schedule path lets teams keep a single
engine contract while modeling these drifts explicitly.

That design also helps with auditability: the same run record captures both the
nominal model and the frequency evolution used to drive it.

### When to enable this path

- If your telemetry or schedule is predictable enough to encode as an explicit
  function.
- If you need consistent backend behavior across Python and acceleration runtimes.
- If you require schedule-aware replay evidence for review or safety-case packages.

## Public API

::: scpn_phase_orchestrator.upde.engine.upde_run_omega_schedule
    options:
      skip_local_inventory: true
