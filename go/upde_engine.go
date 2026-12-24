// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — UPDE batched integrator (Go port)

// Package main builds “libupde_engine.so“ — a C-shared library
// exporting the batched Kuramoto / Sakaguchi UPDE integrator. Three
// integrators match the Rust reference exactly: Euler, RK4, and
// Dormand-Prince RK45 with adaptive step-size control.
//
// Build with::
//
//	go build -buildmode=c-shared -o libupde_engine.so upde_engine.go
package main

import "C"

import (
	"math"
	"unsafe"
)

const twoPiUPDE = 2.0 * math.Pi

// wrapPhaseUPDE projects finite remainders onto [0, twoPiUPDE) with positive
// zero for rounded upper endpoints and either sign of zero.
func wrapPhaseUPDE(phase float64) float64 {
	wrapped := math.Mod(phase, twoPiUPDE)
	if wrapped < 0.0 {
		wrapped += twoPiUPDE
	}
	if wrapped >= twoPiUPDE || wrapped == 0.0 {
		return 0.0
	}
	return wrapped
}

// Dormand-Prince tableau (matches spo-engine/src/dp_tableau.rs).
const (
	dpA21  = 1.0 / 5.0
	dpA31  = 3.0 / 40.0
	dpA32  = 9.0 / 40.0
	dpA41  = 44.0 / 45.0
	dpA42  = -56.0 / 15.0
	dpA43  = 32.0 / 9.0
	dpA51  = 19372.0 / 6561.0
	dpA52  = -25360.0 / 2187.0
	dpA53  = 64448.0 / 6561.0
	dpA54  = -212.0 / 729.0
	dpA61  = 9017.0 / 3168.0
	dpA62  = -355.0 / 33.0
	dpA63  = 46732.0 / 5247.0
	dpA64  = 49.0 / 176.0
	dpA65  = -5103.0 / 18656.0
	dpB5_0 = 35.0 / 384.0
	dpB5_2 = 500.0 / 1113.0
	dpB5_3 = 125.0 / 192.0
	dpB5_4 = -2187.0 / 6784.0
	dpB5_5 = 11.0 / 84.0
	dpB4_0 = 5179.0 / 57600.0
	dpB4_2 = 7571.0 / 16695.0
	dpB4_3 = 393.0 / 640.0
	dpB4_4 = -92097.0 / 339200.0
	dpB4_5 = 187.0 / 2100.0
	dpB4_6 = 1.0 / 40.0
)

func computeDerivative(
	out, theta, omegas, knm, alpha []float64,
	zeta, psi float64,
	n int,
) {
	for i := 0; i < n; i++ {
		s := 0.0
		offset := i * n
		for j := 0; j < n; j++ {
			s += knm[offset+j] * math.Sin(theta[j]-theta[i]-alpha[offset+j])
		}
		driving := 0.0
		if zeta != 0.0 {
			driving = zeta * math.Sin(psi-theta[i])
		}
		out[i] = omegas[i] + s + driving
	}
}

func eulerSubstep(
	phases, omegas, knm, alpha, buf []float64,
	zeta, psi, dt float64, n int,
) {
	computeDerivative(buf, phases, omegas, knm, alpha, zeta, psi, n)
	for i := 0; i < n; i++ {
		phases[i] += dt * buf[i]
	}
}

func rk4Substep(
	phases, omegas, knm, alpha []float64,
	k1, k2, k3, k4, tmp []float64,
	zeta, psi, dt float64, n int,
) {
	computeDerivative(k1, phases, omegas, knm, alpha, zeta, psi, n)
	for i := 0; i < n; i++ {
		tmp[i] = phases[i] + 0.5*dt*k1[i]
	}
	computeDerivative(k2, tmp, omegas, knm, alpha, zeta, psi, n)
	for i := 0; i < n; i++ {
		tmp[i] = phases[i] + 0.5*dt*k2[i]
	}
	computeDerivative(k3, tmp, omegas, knm, alpha, zeta, psi, n)
	for i := 0; i < n; i++ {
		tmp[i] = phases[i] + dt*k3[i]
	}
	computeDerivative(k4, tmp, omegas, knm, alpha, zeta, psi, n)
	dt6 := dt / 6.0
	for i := 0; i < n; i++ {
		phases[i] += dt6 * (k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i])
	}
}

// Most trials of one outer step, as in spo-engine/src/adaptive_step.rs.
const maxTrialsUPDE = 100000

// rk45Step advances phases by exactly dtConfig with error-controlled substeps
// and returns the proposal for the next substep, never longer than dtConfig.
// When a trial is not finite or the tolerance cannot be met, it fills phases
// with NaN, which the caller's output check refuses, and returns lastDt.
func rk45Step(
	phases, omegas, knm, alpha []float64,
	k1, k2, k3, k4, k5, k6, k7, y5, tmp []float64,
	zeta, psi, atol, rtol, dtConfig, lastDt float64,
	n int,
) float64 {
	size := lastDt
	remaining := dtConfig
	for trial := 0; trial < maxTrialsUPDE; trial++ {
		dt := math.Min(size, remaining)
		computeDerivative(k1, phases, omegas, knm, alpha, zeta, psi, n)
		for i := 0; i < n; i++ {
			tmp[i] = phases[i] + dt*dpA21*k1[i]
		}
		computeDerivative(k2, tmp, omegas, knm, alpha, zeta, psi, n)
		for i := 0; i < n; i++ {
			tmp[i] = phases[i] + dt*(dpA31*k1[i]+dpA32*k2[i])
		}
		computeDerivative(k3, tmp, omegas, knm, alpha, zeta, psi, n)
		for i := 0; i < n; i++ {
			tmp[i] = phases[i] + dt*(dpA41*k1[i]+dpA42*k2[i]+dpA43*k3[i])
		}
		computeDerivative(k4, tmp, omegas, knm, alpha, zeta, psi, n)
		for i := 0; i < n; i++ {
			tmp[i] = phases[i] + dt*(dpA51*k1[i]+dpA52*k2[i]+dpA53*k3[i]+dpA54*k4[i])
		}
		computeDerivative(k5, tmp, omegas, knm, alpha, zeta, psi, n)
		for i := 0; i < n; i++ {
			tmp[i] = phases[i] + dt*(dpA61*k1[i]+dpA62*k2[i]+dpA63*k3[i]+dpA64*k4[i]+dpA65*k5[i])
		}
		computeDerivative(k6, tmp, omegas, knm, alpha, zeta, psi, n)
		for i := 0; i < n; i++ {
			y5[i] = phases[i] + dt*(dpB5_0*k1[i]+dpB5_2*k3[i]+dpB5_3*k4[i]+dpB5_4*k5[i]+dpB5_5*k6[i])
		}
		computeDerivative(k7, y5, omegas, knm, alpha, zeta, psi, n)
		errNorm := 0.0
		for i := 0; i < n; i++ {
			y4 := phases[i] + dt*(dpB4_0*k1[i]+dpB4_2*k3[i]+dpB4_3*k4[i]+
				dpB4_4*k5[i]+dpB4_5*k6[i]+dpB4_6*k7[i])
			errI := math.Abs(y5[i] - y4)
			scale := atol + rtol*math.Max(math.Abs(phases[i]), math.Abs(y5[i]))
			// math.Max returns NaN when either value is NaN.
			errNorm = math.Max(errNorm, errI/scale)
		}
		if math.IsNaN(errNorm) || math.IsInf(errNorm, 0) {
			break
		}
		if errNorm > 1.0 {
			size = dt * math.Max(0.9*math.Pow(errNorm, -0.25), 0.2)
			if remaining-size == remaining {
				break
			}
			continue
		}
		copy(phases[:n], y5[:n])
		remaining -= dt
		grown := dt * 5.0
		if errNorm > 0.0 {
			grown = dt * math.Min(0.9*math.Pow(errNorm, -0.2), 5.0)
		}
		if dt < size {
			// The end of the interval cut this substep: keep the longer proposal.
			grown = math.Max(size, grown)
		}
		size = math.Min(grown, dtConfig)
		if remaining <= 0.0 {
			return size
		}
	}
	for i := 0; i < n; i++ {
		phases[i] = math.NaN()
	}
	return lastDt
}

func upderRun(
	phases []float64,
	omegas, knm, alpha []float64,
	zeta, psi, dt float64,
	nSteps, method int,
	nSubsteps int,
	atol, rtol float64,
	n int,
) {
	k1 := make([]float64, n)
	k2 := make([]float64, n)
	k3 := make([]float64, n)
	k4 := make([]float64, n)
	k5 := make([]float64, n)
	k6 := make([]float64, n)
	k7 := make([]float64, n)
	y5 := make([]float64, n)
	tmp := make([]float64, n)
	lastDt := dt
	subDt := dt / float64(nSubsteps)

	for step := 0; step < nSteps; step++ {
		switch method {
		case 2: // rk45
			lastDt = rk45Step(
				phases, omegas, knm, alpha,
				k1, k2, k3, k4, k5, k6, k7, y5, tmp,
				zeta, psi, atol, rtol, dt, lastDt, n,
			)
		case 1: // rk4
			for s := 0; s < nSubsteps; s++ {
				rk4Substep(
					phases, omegas, knm, alpha,
					k1, k2, k3, k4, tmp,
					zeta, psi, subDt, n,
				)
			}
		default: // euler
			for s := 0; s < nSubsteps; s++ {
				eulerSubstep(
					phases, omegas, knm, alpha, k1,
					zeta, psi, subDt, n,
				)
			}
		}
		for i := 0; i < n; i++ {
			phases[i] = wrapPhaseUPDE(phases[i])
		}
	}
}

func upderRunOmegaSchedule(
	phases []float64,
	omegaSchedule, knm, alpha []float64,
	zeta, psi, dt float64,
	nSteps, method int,
	nSubsteps int,
	atol, rtol float64,
	n int,
) {
	k1 := make([]float64, n)
	k2 := make([]float64, n)
	k3 := make([]float64, n)
	k4 := make([]float64, n)
	k5 := make([]float64, n)
	k6 := make([]float64, n)
	k7 := make([]float64, n)
	y5 := make([]float64, n)
	tmp := make([]float64, n)
	lastDt := dt
	subDt := dt / float64(nSubsteps)

	for step := 0; step < nSteps; step++ {
		omegas := omegaSchedule[step*n : (step+1)*n]
		switch method {
		case 2: // rk45
			lastDt = rk45Step(
				phases, omegas, knm, alpha,
				k1, k2, k3, k4, k5, k6, k7, y5, tmp,
				zeta, psi, atol, rtol, dt, lastDt, n,
			)
		case 1: // rk4
			for s := 0; s < nSubsteps; s++ {
				rk4Substep(
					phases, omegas, knm, alpha,
					k1, k2, k3, k4, tmp,
					zeta, psi, subDt, n,
				)
			}
		default: // euler
			for s := 0; s < nSubsteps; s++ {
				eulerSubstep(
					phases, omegas, knm, alpha, k1,
					zeta, psi, subDt, n,
				)
			}
		}
		for i := 0; i < n; i++ {
			phases[i] = wrapPhaseUPDE(phases[i])
		}
	}
}

func computeDopplerTerm(
	out, velocities, knm []float64,
	strength, epsilon float64,
	n int,
) {
	for i := 0; i < n; i++ {
		rowMass := 0.0
		acc := 0.0
		denom := math.Abs(velocities[i]) + epsilon
		offset := i * n
		for j := 0; j < n; j++ {
			if i == j {
				continue
			}
			weight := math.Abs(knm[offset+j])
			if weight == 0.0 {
				continue
			}
			rowMass += weight
			acc += weight * (velocities[i] - velocities[j]) / denom
		}
		if rowMass > 0.0 {
			out[i] = strength * acc / rowMass
		} else {
			out[i] = 0.0
		}
	}
}

func upderRunDopplerSchedule(
	phases []float64,
	omegaSchedule, knm, alpha, velocitySchedule []float64,
	strength, epsilon, zeta, psi, dt float64,
	nSteps, method int,
	nSubsteps int,
	atol, rtol float64,
	n int,
) {
	doppler := make([]float64, n)
	effective := make([]float64, n)
	lastDt := dt
	subDt := dt / float64(nSubsteps)
	k1 := make([]float64, n)
	k2 := make([]float64, n)
	k3 := make([]float64, n)
	k4 := make([]float64, n)
	k5 := make([]float64, n)
	k6 := make([]float64, n)
	k7 := make([]float64, n)
	y5 := make([]float64, n)
	tmp := make([]float64, n)

	for step := 0; step < nSteps; step++ {
		start := step * n
		omegas := omegaSchedule[start : start+n]
		velocities := velocitySchedule[start : start+n]
		computeDopplerTerm(doppler, velocities, knm, strength, epsilon, n)
		for i := 0; i < n; i++ {
			effective[i] = omegas[i] + doppler[i]
		}
		switch method {
		case 2: // rk45
			lastDt = rk45Step(
				phases, effective, knm, alpha,
				k1, k2, k3, k4, k5, k6, k7, y5, tmp,
				zeta, psi, atol, rtol, dt, lastDt, n,
			)
		case 1: // rk4
			for s := 0; s < nSubsteps; s++ {
				rk4Substep(
					phases, effective, knm, alpha,
					k1, k2, k3, k4, tmp,
					zeta, psi, subDt, n,
				)
			}
		default: // euler
			for s := 0; s < nSubsteps; s++ {
				eulerSubstep(
					phases, effective, knm, alpha, k1,
					zeta, psi, subDt, n,
				)
			}
		}
		for i := 0; i < n; i++ {
			phases[i] = wrapPhaseUPDE(phases[i])
		}
	}
}

func spatialWeight(
	distance, kBase float64,
	decayForm int,
	decayExponent, decayLengthScale, epsilon float64,
) float64 {
	switch decayForm {
	case 1:
		return kBase * math.Exp(-distance/decayLengthScale)
	case 2:
		return kBase / math.Pow(1.0+distance/decayLengthScale, decayExponent)
	case 3:
		return kBase / math.Sqrt(distance*distance+epsilon)
	default:
		return kBase / (1.0 + distance)
	}
}

func modulateAxialCoupling(
	out, knm, positions []float64,
	kBase float64,
	decayForm int,
	decayExponent, decayLengthScale, epsilon float64,
	n int,
) {
	for i := 0; i < n; i++ {
		offset := i * n
		for j := 0; j < n; j++ {
			if i == j {
				out[offset+j] = 0.0
				continue
			}
			distance := math.Abs(positions[i] - positions[j])
			out[offset+j] = knm[offset+j] * spatialWeight(
				distance,
				kBase,
				decayForm,
				decayExponent,
				decayLengthScale,
				epsilon,
			)
		}
	}
}

func upderRunMovingFrameSchedule(
	phases, positions []float64,
	omegaSchedule, knm, alpha, velocitySchedule []float64,
	kBase float64,
	decayForm int,
	decayExponent, decayLengthScale, spatialEpsilon float64,
	strength, dopplerEpsilon, zeta, psi, dt float64,
	nSteps, method int,
	nSubsteps int,
	atol, rtol float64,
	n int,
) {
	doppler := make([]float64, n)
	effective := make([]float64, n)
	modulated := make([]float64, n*n)
	lastDt := dt
	subDt := dt / float64(nSubsteps)
	k1 := make([]float64, n)
	k2 := make([]float64, n)
	k3 := make([]float64, n)
	k4 := make([]float64, n)
	k5 := make([]float64, n)
	k6 := make([]float64, n)
	k7 := make([]float64, n)
	y5 := make([]float64, n)
	tmp := make([]float64, n)

	for step := 0; step < nSteps; step++ {
		start := step * n
		omegas := omegaSchedule[start : start+n]
		velocities := velocitySchedule[start : start+n]
		modulateAxialCoupling(
			modulated, knm, positions,
			kBase, decayForm, decayExponent, decayLengthScale, spatialEpsilon,
			n,
		)
		computeDopplerTerm(doppler, velocities, modulated, strength, dopplerEpsilon, n)
		for i := 0; i < n; i++ {
			effective[i] = omegas[i] + doppler[i]
		}
		switch method {
		case 2: // rk45
			lastDt = rk45Step(
				phases, effective, modulated, alpha,
				k1, k2, k3, k4, k5, k6, k7, y5, tmp,
				zeta, psi, atol, rtol, dt, lastDt, n,
			)
		case 1: // rk4
			for s := 0; s < nSubsteps; s++ {
				rk4Substep(
					phases, effective, modulated, alpha,
					k1, k2, k3, k4, tmp,
					zeta, psi, subDt, n,
				)
			}
		default: // euler
			for s := 0; s < nSubsteps; s++ {
				eulerSubstep(
					phases, effective, modulated, alpha, k1,
					zeta, psi, subDt, n,
				)
			}
		}
		for i := 0; i < n; i++ {
			phases[i] = wrapPhaseUPDE(phases[i])
			positions[i] += velocities[i] * dt
		}
	}
}

// UPDERun integrates n_steps of the Kuramoto UPDE starting from the
// phases slice (modified in place — caller copies in first).
// “method“ is 0 = Euler, 1 = RK4, 2 = RK45.
// Returns 0 on success.
//
//export UPDERun
func UPDERun(
	phasesPtr *C.double,
	omegasPtr *C.double,
	knmPtr *C.double,
	alphaPtr *C.double,
	n C.int,
	zeta C.double,
	psi C.double,
	dt C.double,
	nSteps C.int,
	method C.int,
	nSubsteps C.int,
	atol C.double,
	rtol C.double,
) C.int {
	nn := int(n)
	phases := unsafe.Slice((*float64)(unsafe.Pointer(phasesPtr)), nn)
	omegas := unsafe.Slice((*float64)(unsafe.Pointer(omegasPtr)), nn)
	knm := unsafe.Slice((*float64)(unsafe.Pointer(knmPtr)), nn*nn)
	alpha := unsafe.Slice((*float64)(unsafe.Pointer(alphaPtr)), nn*nn)
	upderRun(
		phases, omegas, knm, alpha,
		float64(zeta), float64(psi), float64(dt),
		int(nSteps), int(method),
		int(nSubsteps),
		float64(atol), float64(rtol),
		nn,
	)
	return 0
}

// UPDERunOmegaSchedule integrates with a row-major frequency schedule:
// omegaSchedule[step*n + oscillator].
//
//export UPDERunOmegaSchedule
func UPDERunOmegaSchedule(
	phasesPtr *C.double,
	omegaSchedulePtr *C.double,
	knmPtr *C.double,
	alphaPtr *C.double,
	n C.int,
	zeta C.double,
	psi C.double,
	dt C.double,
	nSteps C.int,
	method C.int,
	nSubsteps C.int,
	atol C.double,
	rtol C.double,
) C.int {
	nn := int(n)
	ss := int(nSteps)
	phases := unsafe.Slice((*float64)(unsafe.Pointer(phasesPtr)), nn)
	omegaSchedule := unsafe.Slice(
		(*float64)(unsafe.Pointer(omegaSchedulePtr)), nn*ss,
	)
	knm := unsafe.Slice((*float64)(unsafe.Pointer(knmPtr)), nn*nn)
	alpha := unsafe.Slice((*float64)(unsafe.Pointer(alphaPtr)), nn*nn)
	upderRunOmegaSchedule(
		phases, omegaSchedule, knm, alpha,
		float64(zeta), float64(psi), float64(dt),
		ss, int(method),
		int(nSubsteps),
		float64(atol), float64(rtol),
		nn,
	)
	return 0
}

// UPDERunDopplerSchedule integrates with row-major frequency and scalar
// velocity schedules. Both schedules use schedule[step*n + oscillator].
//
//export UPDERunDopplerSchedule
func UPDERunDopplerSchedule(
	phasesPtr *C.double,
	omegaSchedulePtr *C.double,
	knmPtr *C.double,
	alphaPtr *C.double,
	velocitySchedulePtr *C.double,
	n C.int,
	strength C.double,
	epsilon C.double,
	zeta C.double,
	psi C.double,
	dt C.double,
	nSteps C.int,
	method C.int,
	nSubsteps C.int,
	atol C.double,
	rtol C.double,
) C.int {
	nn := int(n)
	ss := int(nSteps)
	phases := unsafe.Slice((*float64)(unsafe.Pointer(phasesPtr)), nn)
	omegaSchedule := unsafe.Slice(
		(*float64)(unsafe.Pointer(omegaSchedulePtr)), nn*ss,
	)
	knm := unsafe.Slice((*float64)(unsafe.Pointer(knmPtr)), nn*nn)
	alpha := unsafe.Slice((*float64)(unsafe.Pointer(alphaPtr)), nn*nn)
	velocitySchedule := unsafe.Slice(
		(*float64)(unsafe.Pointer(velocitySchedulePtr)), nn*ss,
	)
	upderRunDopplerSchedule(
		phases, omegaSchedule, knm, alpha, velocitySchedule,
		float64(strength), float64(epsilon),
		float64(zeta), float64(psi), float64(dt),
		ss, int(method),
		int(nSubsteps),
		float64(atol), float64(rtol),
		nn,
	)
	return 0
}

// UPDERunMovingFrameSchedule integrates row-major frequency and scalar
// velocity schedules while also carrying one absolute axial position per
// oscillator. The phases and positions slices are both modified in place.
//
//export UPDERunMovingFrameSchedule
func UPDERunMovingFrameSchedule(
	phasesPtr *C.double,
	positionsPtr *C.double,
	omegaSchedulePtr *C.double,
	knmPtr *C.double,
	alphaPtr *C.double,
	velocitySchedulePtr *C.double,
	n C.int,
	kBase C.double,
	decayForm C.int,
	decayExponent C.double,
	decayLengthScale C.double,
	spatialEpsilon C.double,
	strength C.double,
	dopplerEpsilon C.double,
	zeta C.double,
	psi C.double,
	dt C.double,
	nSteps C.int,
	method C.int,
	nSubsteps C.int,
	atol C.double,
	rtol C.double,
) C.int {
	nn := int(n)
	ss := int(nSteps)
	phases := unsafe.Slice((*float64)(unsafe.Pointer(phasesPtr)), nn)
	positions := unsafe.Slice((*float64)(unsafe.Pointer(positionsPtr)), nn)
	omegaSchedule := unsafe.Slice(
		(*float64)(unsafe.Pointer(omegaSchedulePtr)), nn*ss,
	)
	knm := unsafe.Slice((*float64)(unsafe.Pointer(knmPtr)), nn*nn)
	alpha := unsafe.Slice((*float64)(unsafe.Pointer(alphaPtr)), nn*nn)
	velocitySchedule := unsafe.Slice(
		(*float64)(unsafe.Pointer(velocitySchedulePtr)), nn*ss,
	)
	upderRunMovingFrameSchedule(
		phases, positions, omegaSchedule, knm, alpha, velocitySchedule,
		float64(kBase), int(decayForm),
		float64(decayExponent), float64(decayLengthScale), float64(spatialEpsilon),
		float64(strength), float64(dopplerEpsilon),
		float64(zeta), float64(psi), float64(dt),
		ss, int(method),
		int(nSubsteps),
		float64(atol), float64(rtol),
		nn,
	)
	return 0
}

func main() {}
