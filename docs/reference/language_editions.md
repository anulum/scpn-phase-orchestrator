<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SCPN Phase Orchestrator — declared language editions -->

# Language editions

Every language with source files in this repository has its edition or version declared in one place. A build or a
reader does not have to guess it from the code. `tests/test_language_editions.py` reads each declaration, and fails
when a tracked file has a type that is neither listed here nor on the test's list of non-source types, or starts
with an interpreter line without being listed. The folder `tests/fixtures/report_snapshots` holds expected outputs of
the report and formal exporters, which a test compares byte for byte; they are no sources and are not listed.

| Language | Files | Declared in | Declaration |
|----------|-------|-------------|-------------|
| Python | `*.py`, `*.pyi` | `pyproject.toml` | `requires-python = ">=3.11.5,<3.14"` |
| Rust | `*.rs` | `spo-kernel/Cargo.toml` | `edition = "2021"`, `rust-version = "1.89.0"`; every crate, also the test fixture crate outside the workspace, inherits them or states its own |
| Julia | `*.jl` | `src/scpn_phase_orchestrator/juliapkg.json` | `"julia": "^1.10.3"` |
| Go | `*.go` | `go/go.mod` | `go 1.25.9`; built with `toolchain go1.27.5` |
| Mojo | `*.mojo` | `requirements/mojo-lock.txt` | `mojo==1.3.0`, `mojo-compiler==1.3.0` |
| TypeScript | `*.ts`, `*.tsx` | `studio-web/tsconfig.json`, `studio-web/package.json` | `"target": "ES2022"`, `"module": "ESNext"`; built with Node `"node": ">=22.24.0 <23"` |
| JavaScript modules | `*.mjs` | each file | header line `Language: ECMAScript 2022 modules` |
| C | `*.c` | `tests/test_kernel_embedded_profile.py` | compiled with `-std=c11` |
| Lean | `*.lean` | `formal/lean/lean-toolchain` | `leanprover/lean4:v4.37.1` |
| Verilog | `*.v` | `spo-kernel/crates/spo-fpga/src/kuramoto_core.v` | header line `Language: Verilog-2001 (IEEE 1364-2001)` |
| Protocol Buffers | `*.proto` | each file | `syntax = "proto3";` |
| OpenQASM | `*.qasm` | each file | `OPENQASM 3.0;` |
| Shell | `*.sh`, `.githooks/*` | each file | a `bash` interpreter line |

## What a declaration means here

- **Julia.** The Julia sources use the standard library only. The requirement equals the one of the pinned
  `juliacall` bridge, so it adds no stricter limit. The Julia lane is measured with the Julia release that
  `juliapkg` resolves; 1.10 is admitted and not separately measured.
- **Verilog.** The FPGA core was checked against the declared standard with Icarus Verilog 12.0 (`-g2001`, no
  message) and Verilator 5.020 (`--language 1364-2001`: no error, four width warnings). It is not accepted as IEEE
  1364-1995. No CI job compiles it.
- **JavaScript modules.** The three files belong to the WASM playground, not to the Studio frontend. The helper
  runs in the browser as a module script; its test runs under whatever Node the runner provides. The test file uses
  `Object.hasOwn`, which ES2022 introduced; a search for built-ins of later editions found none.
- **C.** One helper, compiled only by the test that embeds the kernel.
- **Python.** The supported interpreter range is stated once; the lint target follows its lower bound.
