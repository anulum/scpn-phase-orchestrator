// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Phase Orchestrator — WASM playground simulation helper tests
// Language: ECMAScript 2022 modules.

// Run with: node --test spo-kernel/crates/spo-wasm/example/
// SPO_WASM_PKG names the folder of the compiled module; with it no test is skipped.

import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import {
  buildOmegas,
  coherenceLabel,
  meanPhase,
  orderParameter,
  PARAM_LIMITS,
  phasePoint,
  scenarioOptions,
  scenarioParams,
  SCENARIO_PRESETS,
  spreadPhases,
  TWO_PI,
  validateParams,
  wrapPhase,
} from "./simulation.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const NAMED_WASM_DIR = process.env.SPO_WASM_PKG;
const WASM_DIR = NAMED_WASM_DIR ? resolve(NAMED_WASM_DIR) : resolve(HERE, "../../../../wasm-pkg");

const VALID = { n: 32, coupling: 2.0, dt: 0.05, freqSpread: 0.4 };

test("validateParams accepts valid parameters", () => {
  assert.deepEqual(validateParams(VALID), VALID);
});

test("validateParams rejects out-of-range n", () => {
  assert.throws(() => validateParams({ ...VALID, n: 1 }), RangeError);
  assert.throws(() => validateParams({ ...VALID, n: PARAM_LIMITS.nMax + 1 }), RangeError);
  assert.throws(() => validateParams({ ...VALID, n: 4.5 }), RangeError);
});

test("validateParams rejects out-of-range continuous parameters", () => {
  assert.throws(() => validateParams({ ...VALID, coupling: -1 }), RangeError);
  assert.throws(() => validateParams({ ...VALID, dt: 0 }), RangeError);
  assert.throws(() => validateParams({ ...VALID, dt: Number.POSITIVE_INFINITY }), RangeError);
  assert.throws(() => validateParams({ ...VALID, freqSpread: -0.1 }), RangeError);
});

test("scenario presets are deterministic validated playground states", () => {
  assert.ok(Object.hasOwn(SCENARIO_PRESETS, "weak_coupling"));
  assert.ok(Object.hasOwn(SCENARIO_PRESETS, "critical_transition"));
  assert.ok(Object.hasOwn(SCENARIO_PRESETS, "strong_synchronisation"));
  assert.ok(Object.hasOwn(SCENARIO_PRESETS, "wide_dispersion"));

  const first = scenarioOptions();
  const second = scenarioOptions();
  assert.deepEqual(first, second);
  assert.deepEqual(first.map((option) => option.id), [
    "weak_coupling",
    "critical_transition",
    "strong_synchronisation",
    "wide_dispersion",
  ]);

  for (const option of first) {
    assert.equal(typeof option.label, "string");
    assert.equal(typeof option.description, "string");
    const params = scenarioParams(option.id);
    assert.deepEqual(validateParams(params), params);
  }
});

test("scenarioParams returns a defensive validated copy", () => {
  const params = scenarioParams("critical_transition");
  assert.deepEqual(params, {
    n: 64,
    coupling: 1.45,
    dt: 0.04,
    freqSpread: 1.2,
  });

  params.n = 2;
  assert.equal(scenarioParams("critical_transition").n, 64);
  assert.throws(() => scenarioParams("missing"), RangeError);
});

test("buildOmegas is mean-centred and the right length", () => {
  const omegas = buildOmegas(64, 0.6, 1.0);
  assert.equal(omegas.length, 64);
  const mean = omegas.reduce((a, b) => a + b, 0) / omegas.length;
  assert.ok(Math.abs(mean - 1.0) < 1e-12);
  // Symmetric spread: first and last are mirror images about the base.
  assert.ok(Math.abs((omegas[0] - 1.0) + (omegas[63] - 1.0)) < 1e-12);
});

test("buildOmegas handles the singleton case", () => {
  const omegas = buildOmegas(1, 0.6, 2.0);
  assert.deepEqual(Array.from(omegas), [2.0]);
});

test("spreadPhases distributes evenly over the ring", () => {
  const phases = spreadPhases(4);
  assert.equal(phases.length, 4);
  assert.ok(Math.abs(phases[1] - TWO_PI / 4) < 1e-12);
});

test("orderParameter is 1 for identical phases and ~0 for an even spread", () => {
  assert.ok(Math.abs(orderParameter(new Float64Array(16).fill(0.7)) - 1.0) < 1e-12);
  assert.ok(orderParameter(spreadPhases(64)) < 1e-10);
  assert.equal(orderParameter(new Float64Array(0)), 0);
});

test("meanPhase recovers a known mean direction", () => {
  assert.ok(Math.abs(meanPhase(new Float64Array([0.3, 0.3, 0.3])) - 0.3) < 1e-12);
});

test("wrapPhase maps any angle into [0, 2*pi)", () => {
  assert.ok(Math.abs(wrapPhase(-0.1) - (TWO_PI - 0.1)) < 1e-12);
  assert.ok(Math.abs(wrapPhase(TWO_PI + 0.2) - 0.2) < 1e-12);
});

test("phasePoint lands on the circle", () => {
  const p = phasePoint(1.1, 50, 100, 100);
  assert.ok(Math.abs(Math.hypot(p.x - 100, p.y - 100) - 50) < 1e-9);
});

test("coherenceLabel partitions the order parameter", () => {
  assert.equal(coherenceLabel(0.1), "incoherent");
  assert.equal(coherenceLabel(0.5), "partial");
  assert.equal(coherenceLabel(0.95), "synchronised");
});

/**
 * Load the compiled engine, or skip the test when it was not built.
 * @param {import("node:test").TestContext} t
 * @returns {Promise<{WasmEngine: Function, memory: WebAssembly.Memory} | null>}
 */
async function compiledEngine(t) {
  const glue = resolve(WASM_DIR, "spo_wasm.js");
  const binary = resolve(WASM_DIR, "spo_wasm_bg.wasm");
  if (!NAMED_WASM_DIR && (!existsSync(glue) || !existsSync(binary))) {
    t.skip("wasm-pkg not built; run `wasm-pack build --target web` first");
    return null;
  }
  const { default: init, WasmEngine } = await import(glue);
  const { memory } = await init({ module_or_path: await readFile(binary) });
  return { WasmEngine, memory };
}

test("phases that were read stay as they were read", async (t) => {
  const compiled = await compiledEngine(t);
  if (compiled === null) return;
  const { WasmEngine, memory } = compiled;

  const n = 24;
  const start = spreadPhases(n);
  const engine = new WasmEngine(n);
  engine.set_phases(start);
  const read = engine.get_phases();
  assert.notEqual(read.buffer, memory.buffer);

  engine.step(buildOmegas(n, 0.3, 1.0), 2.0, 0.05);
  assert.deepEqual(read, start);
  assert.notDeepEqual(engine.get_phases(), start);

  memory.grow(1);
  assert.deepEqual(read, start);
  engine.free();
  assert.deepEqual(read, start);
});

test("the engine refuses an array of another length and keeps its phases", async (t) => {
  const compiled = await compiledEngine(t);
  if (compiled === null) return;
  const { WasmEngine } = compiled;

  assert.throws(() => new WasmEngine(0), { name: "Error", message: "n must be at least 1" });
  const engine = new WasmEngine(3);
  const start = Float64Array.of(0.1, 0.2, 0.3);
  engine.set_phases(start);
  for (const length of [0, 2, 4]) {
    const wrong = new Float64Array(length).fill(1);
    const refusal = (name) => ({
      name: "Error",
      message: `${name} must hold 3 values, one for each oscillator, and holds ${length}`,
    });
    assert.throws(() => engine.set_phases(wrong), refusal("phases"));
    assert.throws(() => engine.step(wrong, 1, 0.1), refusal("omegas"));
    assert.throws(() => engine.run(wrong, 1, 0.1, 2), refusal("omegas"));
    assert.deepEqual(engine.get_phases(), start);
  }
  engine.step(new Float64Array(3).fill(1), 0, 0.5);
  assert.deepEqual(engine.get_phases(), start.map((phase) => phase + 0.5));
});

test("run advances as the same number of steps does", async (t) => {
  const compiled = await compiledEngine(t);
  if (compiled === null) return;
  const { WasmEngine } = compiled;

  const n = 24;
  const omegas = buildOmegas(n, 0.3, 1.0);
  const [stepped, ran] = [new WasmEngine(n), new WasmEngine(n)];
  stepped.set_phases(spreadPhases(n));
  ran.set_phases(spreadPhases(n));
  assert.equal(ran.run(omegas, 2.0, 0.05, 0), 0);
  let r = 0;
  for (let step = 0; step < 50; step += 1) {
    r = stepped.step(omegas, 2.0, 0.05);
  }
  assert.equal(ran.run(omegas, 2.0, 0.05, 50), r);
  assert.deepEqual(ran.get_phases(), stepped.get_phases());
});

test("WASM engine synchronises as coupling grows", async (t) => {
  const compiled = await compiledEngine(t);
  if (compiled === null) return;
  const { WasmEngine } = compiled;

  const n = 24;
  const omegas = buildOmegas(n, 0.3, 1.0);
  const run = (coupling) => {
    const engine = new WasmEngine(n);
    engine.set_phases(spreadPhases(n));
    let r = 0;
    for (let step = 0; step < 400; step += 1) {
      r = engine.step(omegas, coupling, 0.05);
    }
    // `step` reports R of the current phases before advancing, so the pure
    // helper on a snapshot of those phases must equal the next step's return.
    const snapshot = engine.get_phases();
    const nextR = engine.step(omegas, coupling, 0.05);
    assert.ok(Math.abs(orderParameter(snapshot) - nextR) < 1e-9);
    return r;
  };

  const weak = run(0.0);
  const strong = run(5.0);
  assert.ok(strong > weak);
  assert.ok(strong > 0.9, `expected strong coupling to synchronise, got R=${strong}`);
});
