# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Optional dependency import guard tests

"""Exercise optional import boundaries and real package signal configuration."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.kernel_absent import run_without_packages


class TestJaxEngineImportGuard:
    """Check actual JAX availability and engine construction."""

    def test_has_jax_is_bool(self) -> None:
        """Expose availability as a boolean for the original installed runtime."""
        from scpn_phase_orchestrator.upde.jax_engine import HAS_JAX

        assert isinstance(HAS_JAX, bool)

    def test_has_jax_matches_importlib(self) -> None:
        """HAS_JAX must agree with whether jax is actually importable."""
        from scpn_phase_orchestrator.upde.jax_engine import HAS_JAX

        try:
            importlib.import_module("jax")
        except (ImportError, RuntimeError):
            assert not HAS_JAX
        else:
            assert HAS_JAX

    def test_jax_engine_usable_when_available(self) -> None:
        """If JAX is installed, JaxUPDEEngine must produce valid output."""
        from scpn_phase_orchestrator.upde.jax_engine import HAS_JAX

        if not HAS_JAX:
            import pytest

            pytest.skip("JAX not installed")

        from scpn_phase_orchestrator.upde.jax_engine import JaxUPDEEngine

        eng = JaxUPDEEngine(4, dt=0.01)
        phases = np.array([0.0, 0.5, 1.0, 1.5])
        omegas = np.ones(4)
        knm = np.ones((4, 4)) * 0.3
        np.fill_diagonal(knm, 0.0)
        alpha = np.zeros((4, 4))
        result = eng.step(phases, omegas, knm, 0.0, 0.0, alpha)
        assert result.shape == (4,)
        assert np.all(np.isfinite(result))
        assert not np.allclose(result, phases), "Phases must advance under coupling"

    def test_numpy_engine_fallback_always_works(self) -> None:
        """UPDEEngine (NumPy) must always work, regardless of JAX."""
        from scpn_phase_orchestrator.upde.engine import UPDEEngine

        eng = UPDEEngine(4, dt=0.01)
        knm = np.ones((4, 4)) * 0.3
        np.fill_diagonal(knm, 0.0)
        result = eng.step(
            np.array([0.0, 0.5, 1.0, 1.5]),
            np.ones(4),
            knm,
            0.0,
            0.0,
            np.zeros((4, 4)),
        )
        assert np.all(np.isfinite(result))


class TestNNModuleImportGuard:
    """Check the lazy neural namespace against actual installed dependencies."""

    def test_nn_module_imports(self) -> None:
        """Import the public neural namespace before resolving optional exports."""
        import scpn_phase_orchestrator.nn as nn_mod

        assert hasattr(nn_mod, "__all__")

    def test_nn_export_names_the_jax_extra_when_jax_is_absent(
        self, tmp_path: Path
    ) -> None:
        """Without JAX a lazy nn export is refused with the install hint."""
        observed = run_without_packages(
            tmp_path,
            frozenset({"jax", "jaxlib"}),
            """
import importlib.util
import json

import scpn_phase_orchestrator.nn as nn

assert importlib.util.find_spec("jax") is None
try:
    nn.bold_signal
except AttributeError as exc:
    print(json.dumps({"refusal": str(exc)}))
""",
        )

        assert observed == {
            "refusal": "nn.bold_signal requires JAX: "
            "pip install scpn-phase-orchestrator[nn]"
        }

    def test_nn_all_exports_exist(self) -> None:
        """Resolve declared exports or report an unavailable optional owner."""
        import scpn_phase_orchestrator.nn as nn_mod
        from scpn_phase_orchestrator.upde.jax_engine import HAS_JAX

        for name in nn_mod.__all__:
            if HAS_JAX:
                assert hasattr(nn_mod, name), (
                    f"nn.__all__ lists {name!r} but it's not accessible"
                )
            else:
                # Without JAX, accessing any nn symbol must raise
                # AttributeError (not ModuleNotFoundError / crash)
                try:
                    getattr(nn_mod, name)
                except AttributeError:
                    pass  # expected
                else:
                    pass  # some symbols (spectral, chimera) are numpy-only


def test_a_jax_that_does_not_start_is_not_available(tmp_path: Path) -> None:
    """The installed JAX refuses the processor, as jaxlib does without AVX2."""
    own = tmp_path / "own"
    (own / "jax").mkdir(parents=True)
    reason = "This version of jaxlib was built using AVX2 instructions"
    (own / "jax" / "__init__.py").write_text(f"raise RuntimeError({reason!r})\n")
    observed = run_without_packages(
        tmp_path,
        frozenset({"jax", "jaxlib"}),
        f"""
import json
import sys

from click.testing import CliRunner

sys.path.insert(0, {str(own)!r})

import scpn_phase_orchestrator.nn as nn
from scpn_phase_orchestrator.runtime.cli import main
from scpn_phase_orchestrator.upde import jax_engine

refusals = []
for engine in (jax_engine.JaxUPDEEngine, jax_engine.JaxStuartLandauEngine):
    try:
        engine(4, dt=0.01)
    except ImportError as exc:
        refusals.append(str(exc))
try:
    nn.bold_signal
except AttributeError as exc:
    refusals.append(str(exc))
options = ["config-json", "metrics-jsonl", "summary-json", "git-sha", "seed"]
arguments = [f"--{{option}}=0" for option in options]
arguments.append("--dependency-lock=requirements.txt:sha256:0")
result = CliRunner().invoke(main, ["supervisor-baseline-experiment", *arguments])
print(
    json.dumps(
        {{
            "available": jax_engine.HAS_JAX,
            "refusals": refusals,
            "command": [result.exit_code, result.stderr],
        }}
    )
)
""",
    )
    assert observed == {
        "available": False,
        "refusals": [
            f"JAX is installed but does not start: {reason}",
            f"JAX is installed but does not start: {reason}",
            f"nn.bold_signal requires JAX, which does not start: {reason}",
        ],
        "command": [1, f"Error: the NN/JAX stack does not start: {reason}\n"],
    }


class TestJuliaSignalHandlingGuard:
    """Check real package signal configuration and the public solver fallback."""

    _MARKER = "SPO_HS_RESULT="

    def _handle_signals_after_import(
        self, preset: dict[str, str], options: tuple[str, ...] = ()
    ) -> str:
        env = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                "PYTHON_JULIACALL_HANDLE_SIGNALS",
                "PYTHON_JULIACALL_THREADS",
                "JULIA_NUM_THREADS",
            }
        }
        env.update(preset)
        script = (
            "import os, scpn_phase_orchestrator;"
            f"print({self._MARKER!r} + "
            "os.environ.get('PYTHON_JULIACALL_HANDLE_SIGNALS', '<unset>'))"
        )
        completed = subprocess.run(
            [sys.executable, *options, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        for line in completed.stdout.splitlines():
            if line.startswith(self._MARKER):
                return line[len(self._MARKER) :]
        raise AssertionError(
            f"marker not found in subprocess stdout: {completed.stdout!r}"
        )

    def test_default_preserves_python_signal_handling(self) -> None:
        """An explicit single-thread mode avoids Base and retains Python signals."""
        assert self._handle_signals_after_import({}) == "no"

    @pytest.mark.parametrize(
        "preset,expected",
        [
            ({"JULIA_NUM_THREADS": "2"}, "yes"),
            ({"PYTHON_JULIACALL_THREADS": "auto"}, "yes"),
            ({"PYTHON_JULIACALL_THREADS": "1", "JULIA_NUM_THREADS": "2"}, "no"),
            ({"PYTHON_JULIACALL_HANDLE_SIGNALS": "yes"}, "yes"),
        ],
    )
    def test_explicit_thread_and_signal_modes(
        self, preset: dict[str, str], expected: str
    ) -> None:
        """Actual package imports honour Julia thread precedence and overrides."""
        assert self._handle_signals_after_import(preset) == expected

    @pytest.mark.parametrize("threads,expected", [("1", "no"), ("2", "yes")])
    def test_python_thread_option_has_precedence(
        self, threads: str, expected: str
    ) -> None:
        """The real interpreter option precedes conflicting environment defaults."""
        assert (
            self._handle_signals_after_import(
                {"PYTHON_JULIACALL_THREADS": "auto", "JULIA_NUM_THREADS": "4"},
                ("-X", "juliacall-threads=" + threads),
            )
            == expected
        )

    def test_operator_override_is_preserved(self) -> None:
        """An operator-provided value must not be overwritten by the package."""
        assert (
            self._handle_signals_after_import({"PYTHON_JULIACALL_HANDLE_SIGNALS": "no"})
            == "no"
        )

    def test_package_import_yields_python_backend_floor(self) -> None:
        """Advance real phases through the public dispatcher and Python floor."""
        from scpn_phase_orchestrator.upde._run import AVAILABLE_BACKENDS, upde_run

        assert "python" in AVAILABLE_BACKENDS

        phases = np.array([0.0, 0.5, 1.0, 1.5])
        omegas = np.ones(4)
        knm = np.ones((4, 4)) * 0.3
        np.fill_diagonal(knm, 0.0)
        alpha = np.zeros((4, 4))
        result = upde_run(phases, omegas, knm, alpha, 0.0, 0.0, 0.01, 5)

        assert result.shape == (4,)
        assert np.all(np.isfinite(result))
        assert not np.allclose(result, phases)


# Pipeline wiring: optional import tests verify jax_engine and nn module availability
# detection. TestJaxEngineImportGuard and TestNNModuleImportGuard prove import
# fallback paths. TestJuliaSignalHandlingGuard proves the package root keeps the
# Julia backend probe importable on multithreaded hosts and that the Python
# backend floor remains usable.
