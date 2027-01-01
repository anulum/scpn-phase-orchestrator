/* tslint:disable */
/* eslint-disable */

/**
 * A ring of oscillators that JavaScript advances step by step.
 */
export class WasmEngine {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Return a copy of the phases, in radians, that JavaScript owns.
     *
     * Later steps, growing memory and `free` do not change it.
     */
    get_phases(): Float64Array;
    /**
     * Create `n` oscillators at phase zero.
     *
     * # Errors
     *
     * Throws when `n` is zero, for which no order parameter exists.
     */
    constructor(n: number);
    /**
     * Advance `n_steps` steps and return the order parameter R of the phases
     * before the last one, or 0 without a step.
     *
     * # Errors
     *
     * Throws when `omegas` does not hold one value for each oscillator. The
     * engine then keeps its phases.
     */
    run(omegas: Float64Array, coupling: number, dt: number, n_steps: number): number;
    /**
     * Replace the phases, in radians.
     *
     * # Errors
     *
     * Throws when `new_phases` does not hold one value for each oscillator.
     * The engine then keeps its phases.
     */
    set_phases(new_phases: Float64Array): void;
    /**
     * Advance one Euler step of `dt` and return the order parameter R of the
     * phases before that step.
     *
     * # Errors
     *
     * Throws when `omegas` does not hold one value for each oscillator. The
     * engine then keeps its phases.
     */
    step(omegas: Float64Array, coupling: number, dt: number): number;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmengine_free: (a: number, b: number) => void;
    readonly wasmengine_get_phases: (a: number) => any;
    readonly wasmengine_new: (a: number) => [number, number, number];
    readonly wasmengine_run: (a: number, b: any, c: number, d: number, e: number) => [number, number, number];
    readonly wasmengine_set_phases: (a: number, b: any) => [number, number];
    readonly wasmengine_step: (a: number, b: any, c: number, d: number) => [number, number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
