# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Universal coupling prior tests

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
import pytest

from scpn_phase_orchestrator.coupling.prior import CouplingPrior, UniversalPrior

_R_CALL = TypeVar("_R_CALL")


def _call(fn: Callable[..., _R_CALL], *args: object, **kwargs: object) -> _R_CALL:
    """Call ``fn`` with arguments mypy cannot check: invalid or dynamic kwargs."""
    return fn(*args, **kwargs)


class TestUniversalPrior:
    def test_default_values(self) -> None:
        prior = UniversalPrior()
        d = prior.default()
        assert abs(d.K_base - 0.47) < 1e-10
        assert abs(d.decay_alpha - 0.25) < 1e-10

    def test_sample_positive(self) -> None:
        prior = UniversalPrior()
        rng = np.random.default_rng(42)
        for _ in range(20):
            s = prior.sample(rng)
            assert s.K_base > 0
            assert s.decay_alpha > 0

    def test_sample_distribution(self) -> None:
        prior = UniversalPrior()
        rng = np.random.default_rng(42)
        samples = [prior.sample(rng) for _ in range(1000)]
        K_vals = [s.K_base for s in samples]
        assert abs(np.mean(K_vals) - 0.47) < 0.02
        assert abs(np.std(K_vals) - 0.09) < 0.02

    def test_sample_seed_reproducible(self) -> None:
        prior = UniversalPrior()
        first = prior.sample(seed=1234)
        second = prior.sample(seed=1234)
        assert first == second

    @pytest.mark.parametrize("seed", [True, False, 1.5, "7", -1, 2**64])
    def test_sample_rejects_invalid_seed(self, seed: object) -> None:
        prior = UniversalPrior()
        sample_unchecked: Callable[..., object] = prior.sample
        with pytest.raises((TypeError, ValueError), match="seed"):
            sample_unchecked(seed=seed)

    def test_estimate_Kc(self) -> None:
        prior = UniversalPrior()
        omegas = np.array([1.0, 1.5, 2.0, 2.5])
        result = prior.estimate_Kc(omegas, 4)
        assert isinstance(result, CouplingPrior)
        assert result.K_c_estimate > 0
        assert result.K_base == 0.47

    def test_estimate_Kc_uses_the_distance_decay_prior(self) -> None:
        """K_c is the real critical coupling of the prior's distance-decay chain."""
        from scpn_phase_orchestrator.coupling.spectral import critical_coupling

        omegas = np.array([0.0, 0.5, 1.0])
        prior = UniversalPrior()
        default = prior.default()
        distance = np.abs(np.arange(3)[:, np.newaxis] - np.arange(3)[np.newaxis, :])
        decaying = default.K_base * np.exp(-default.decay_alpha * distance)
        np.fill_diagonal(decaying, 0.0)
        uniform = np.full((3, 3), default.K_base)
        np.fill_diagonal(uniform, 0.0)

        result = prior.estimate_Kc(omegas, 3)

        assert result.K_c_estimate == critical_coupling(omegas, decaying)
        assert result.K_c_estimate != critical_coupling(omegas, uniform)

    def test_estimate_Kc_identical_omegas(self) -> None:
        prior = UniversalPrior()
        omegas = np.ones(4)
        result = prior.estimate_Kc(omegas, 4)
        assert result.K_c_estimate == 0.0

    def test_estimate_Kc_rejects_empty_omegas(self) -> None:
        prior = UniversalPrior()
        with pytest.raises(ValueError, match="omegas"):
            prior.estimate_Kc(np.array([]), 3)

    def test_estimate_Kc_rejects_layer_mismatch(self) -> None:
        prior = UniversalPrior()
        with pytest.raises(ValueError, match="n_layers"):
            prior.estimate_Kc(np.array([0.1, 0.2, 0.3]), 4)

    def test_estimate_Kc_rejects_invalid_layer_count(self) -> None:
        prior = UniversalPrior()
        with pytest.raises((TypeError, ValueError), match="n_layers"):
            prior.estimate_Kc(np.array([0.1, 0.2]), True)

    def test_estimate_Kc_rejects_non_positive_layer_count(self) -> None:
        prior = UniversalPrior()
        with pytest.raises(ValueError, match="n_layers"):
            prior.estimate_Kc(np.array([0.1, 0.2]), 0)

    @pytest.mark.parametrize(
        "omegas",
        [
            np.array([0.1, np.nan]),
            np.array([0.1, np.inf]),
            np.array([], dtype=np.bool_),
            np.array([True, False]),
            np.array([0.1, np.bool_(True)], dtype=object),
            np.array(["not-float"], dtype=object),
            np.array([[0.1, 0.2]]),
            np.array([1.0 + 0.1j, 2.0 + 0.2j]),
        ],
    )
    def test_estimate_Kc_rejects_invalid_frequency_vector(self, omegas: object) -> None:
        prior = UniversalPrior()
        estimate_unchecked: Callable[..., object] = prior.estimate_Kc
        with pytest.raises(ValueError, match="omegas"):
            estimate_unchecked(omegas, 2)

    def test_log_probability_peak_at_mean(self) -> None:
        prior = UniversalPrior()
        lp_peak = prior.log_probability(0.47, 0.25)
        lp_off = prior.log_probability(0.8, 0.5)
        assert lp_peak > lp_off

    @pytest.mark.parametrize(
        ("K_base", "decay_alpha"),
        [
            (np.nan, 0.25),
            (0.47, np.nan),
            (np.inf, 0.25),
            (0.47, np.inf),
        ],
    )
    def test_log_probability_rejects_non_finite_inputs(
        self, K_base: float, decay_alpha: float
    ) -> None:
        prior = UniversalPrior()
        with pytest.raises(ValueError, match="finite"):
            prior.log_probability(K_base, decay_alpha)

    @pytest.mark.parametrize("value", ["0.47", None, object()])
    def test_log_probability_rejects_invalid_types(self, value: object) -> None:
        prior = UniversalPrior()
        with pytest.raises((TypeError, ValueError), match="finite real value|finite"):
            _call(prior.log_probability, value, 0.25)

    @pytest.mark.parametrize("value", ["0.25", None, object()])
    def test_log_probability_rejects_invalid_decay_alpha_types(
        self, value: object
    ) -> None:
        prior = UniversalPrior()
        with pytest.raises((TypeError, ValueError), match="finite real value|finite"):
            _call(prior.log_probability, 0.47, value)

    def test_log_probability_symmetric(self) -> None:
        prior = UniversalPrior()
        lp1 = prior.log_probability(0.47 + 0.1, 0.25)
        lp2 = prior.log_probability(0.47 - 0.1, 0.25)
        assert abs(lp1 - lp2) < 1e-10

    @pytest.mark.parametrize("scale", [1e-300, 1e-200])
    def test_log_probability_refuses_a_configuration_beyond_float64(
        self, scale: float
    ) -> None:
        """A prior so narrow that the log-probability overflows is refused, not -inf."""
        prior = UniversalPrior(K_base_std=scale)

        with pytest.raises(ValueError, match="prior log-probability must be a finite"):
            prior.log_probability(1e10, 0.25)

    def test_custom_prior(self) -> None:
        prior = UniversalPrior(K_base_mean=1.0, K_base_std=0.2)
        d = prior.default()
        assert d.K_base == 1.0

    def test_sample_no_rng(self) -> None:
        prior = UniversalPrior()
        s = prior.sample()
        assert s.K_base > 0


class TestCouplingPriorPipelineWiring:
    """Pipeline: prior sample → CouplingBuilder → engine."""

    def test_prior_sample_drives_engine(self) -> None:
        """UniversalPrior.sample() → CouplingBuilder.build() → engine."""
        import numpy as np

        from scpn_phase_orchestrator.coupling import CouplingBuilder
        from scpn_phase_orchestrator.upde.engine import UPDEEngine
        from scpn_phase_orchestrator.upde.order_params import (
            compute_order_parameter,
        )

        prior = UniversalPrior()
        sample = prior.sample()
        n = 6
        cs = CouplingBuilder().build(n, sample.K_base, sample.decay_alpha)
        eng = UPDEEngine(n, dt=0.01)
        rng = np.random.default_rng(0)
        phases = rng.uniform(0, 2 * np.pi, n)
        omegas = np.ones(n)
        for _ in range(100):
            phases = eng.step(phases, omegas, cs.knm, 0.0, 0.0, cs.alpha)
        r, _ = compute_order_parameter(phases)
        assert 0.0 <= r <= 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"K_base_std": 0.0},
        {"K_base_std": -0.1},
        {"decay_alpha_std": 0.0},
        {"decay_alpha_std": -0.1},
        {"K_base_mean": np.nan},
        {"decay_alpha_mean": np.inf},
        {"K_base_std": True},
    ],
)
def test_universal_prior_rejects_invalid_hyperparameters(
    kwargs: dict[str, object],
) -> None:
    prior_unchecked: Callable[..., UniversalPrior] = UniversalPrior
    with pytest.raises((TypeError, ValueError), match="prior"):
        prior_unchecked(**kwargs)


def _site_without_rust_kernel(root: Path) -> Path:
    """Link every installed top-level entry except the Rust kernel into ``root``."""
    root.mkdir()
    paths = sysconfig.get_paths()
    for directory in dict.fromkeys((paths["purelib"], paths["platlib"])):
        for entry in Path(directory).iterdir():
            link = root / entry.name
            if not entry.name.startswith("spo_kernel") and not link.exists():
                link.symlink_to(entry)
    return root


def _run_without_rust_kernel(tmp_path: Path, body: str) -> dict[str, object]:
    """Run ``body`` in a ``-S`` interpreter without ``spo_kernel``; return its JSON.

    The child's path holds the checkout's ``src`` and links to every installed
    package except the Rust kernel, so the kernel is genuinely absent. With ``-S``
    no ``.pth`` file runs, so the child starts coverage itself when the parent
    measures child processes. ``body`` must print one JSON object last.
    """
    program = (
        "import os\n"
        'measured = ("COVERAGE_PROCESS_START", "COVERAGE_PROCESS_CONFIG")\n'
        "if any(os.environ.get(name) for name in measured):\n"
        "    import coverage\n"
        "    coverage.process_startup()\n"
    ) + body
    site = _site_without_rust_kernel(tmp_path / "site")
    source = Path(__file__).resolve().parents[1] / "src"
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(source), str(site))),
    }
    result = subprocess.run(
        [sys.executable, "-S", "-c", program],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    observed: dict[str, object] = json.loads(result.stdout.strip().splitlines()[-1])
    return observed


def test_prior_module_import_falls_back_when_rust_kernel_missing(
    tmp_path: Path,
) -> None:
    """An interpreter without the Rust kernel imports the pure-Python prior.

    It runs in its own interpreter: reloading the module in this process would
    replace its classes and break ``isinstance`` for every test that imported them
    before, in whatever order the tests run.
    """
    observed = _run_without_rust_kernel(
        tmp_path,
        """
import json
from importlib.util import find_spec
absent = find_spec("spo_kernel") is None
import scpn_phase_orchestrator.coupling.prior as prior
print(json.dumps({"spo_kernel_absent": absent, "has_rust": prior._HAS_RUST}))
""",
    )
    assert observed == {"spo_kernel_absent": True, "has_rust": False}


_LOG_PROBABILITY_POINTS = ((0.47, 0.25), (0.6, 0.1), (0.2, 0.4), (1.5, 0.9))


def test_log_probability_without_rust_kernel_matches_this_interpreter(
    tmp_path: Path,
) -> None:
    """The pure-Python log-probability equals this interpreter's and refuses alike.

    The child has no Rust kernel; this interpreter uses whichever backend it has,
    so where the kernel is installed the two backends are compared directly.
    """
    observed = _run_without_rust_kernel(
        tmp_path,
        f"""
import json
from scpn_phase_orchestrator.coupling.prior import UniversalPrior
prior = UniversalPrior()
values = [prior.log_probability(k, a) for k, a in {_LOG_PROBABILITY_POINTS!r}]
try:
    UniversalPrior(K_base_std=1e-300).log_probability(1e10, 0.25)
    refusal = None
except ValueError as error:
    refusal = str(error)
print(json.dumps({{"values": values, "refusal": refusal}}))
""",
    )
    prior = UniversalPrior()
    expected = [prior.log_probability(k, a) for k, a in _LOG_PROBABILITY_POINTS]
    assert observed["values"] == pytest.approx(expected, rel=1e-12, abs=1e-15)
    assert observed["values"] != [0.0] * len(expected)
    with pytest.raises(ValueError) as refused:
        UniversalPrior(K_base_std=1e-300).log_probability(1e10, 0.25)
    assert observed["refusal"] == str(refused.value)
