# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Couplings and measures against wrong native files

"""Broken native files behind the couplings, the phase measures and the reduction.

Every module gets a Go library, a Mojo program, a Julia module and a Rust kernel of its
own that return what the test asks for. The right answer passes. A failure, a number
that is not finite, a wrong count and an answer that breaks the contract of the result
are refused.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from scpn_phase_orchestrator.upde.reduction import AVAILABLE_BACKENDS
from tests.defective_functions import (
    Function,
    Public,
    check_go,
    check_julia,
    check_mojo,
    check_public,
    write_functions,
    write_kernel_functions,
)
from tests.defective_native import (
    checkout_with_own_native_files,
    unix_files,
    write_program,
)

PHASES: list[object] = [0.1, 0.2]
FLAT: list[object] = [0.0, 0.5, 0.5, 0.0]
SQUARE: list[object] = [[0.0, 0.5], [0.5, 0.0]]
LINE: list[object] = [0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0]  # 0 – 1 – 2
THREE: list[object] = [LINE[:3], LINE[3:6], LINE[6:]]
HISTORY: list[object] = [0.1, 0.2, 0.3, 0.4]
ONES: list[object] = [1.0, 1.0, 1.0, 1.0]
PAIR: list[object] = [[0.1, 0.2], [0.3, 0.4]]
STATE = ".3 .4 .5 0.9272952180016122"  # z, |z| and its angle
FLOW = 0.5 * math.sin(0.1)  # along the only edge of SQUARE for PHASES
RUST = {"backend": "rust"}

WRONG_STATE = {
    "3 .4 .5 .9": "unit disk",
    ".3 .4 7 .9": "[0, 1]",
    ".3 .4 .6 .9272952180016122": "R must match",
    ".3 .4 .5 0": "psi must match",
    ".3 .4 inf .9": "finite",
}
WRONG_MATRIX = {"1 .5 .5 0": "diagonal", "0 inf .5 0": "finite"}
WRONG_LINE = {
    "1 .5 0 .5 0 .5 0 .5 0": "diagonal",
    "0 .5 0 .4 0 .5 0 .5 0": "symmetric",
    "0 .5 .5 .5 0 .5 .5 .5 0": "preserve zero",
    "0 inf 0 inf 0 .5 0 .5 0": "finite",
}
WRONG_SPECTRUM = {
    "-.1 1 1 -1": "non-negative",
    "1 0 1 -1": "sorted ascending",
    "0 1 0 0": "non-zero",
    "0 1 inf 1": "finite",
}
WRONG_ORDER = {"1.25 0": "[0, 1]", ".5 inf": "finite"}
WRONG_SHARE = {"1.1": "[0, 1]", "-.1": "[0, 1]", "inf": "finite"}
WRONG_PAIRS = {
    "1 1.5 1.5 1": "[0, 1]",
    ".5 .5 .5 1": "diagonals must be one",
    "1 .5 .4 1": "symmetric",
    "1 inf inf 1": "finite",
}
WRONG_RATE = {"-1": "non-negative", "-inf": "non-negative"}

FUNCTIONS = [
    Function(
        "coupling._spatial_modulator",
        "spatial_modulate",
        [FLAT, [0.0, 1.0], 2, 1, 1.0, 0, 1.0, 1.0, 1e-12],
        "SpatialModulate",
        "ppiididddo",
        [4],
        "SpatialModulatorJL",
        "spatial modulator output length",
        "0 .5 .5 0",
        WRONG_MATRIX,
    ),
    Function(
        "coupling._hodge",
        "hodge_decomposition",
        [LINE, [0.1, 0.2, 0.4], 3, [0, 1, 1, 2, 0, 2], 3, [0, 1, 2], 1],
        "HodgeDecomposition",
        "ppililiooo",
        [9, 9, 9],
        "HodgeJL",
        "Mojo HODGE returned",
        " ".join(["0 .1 .2 -.1 0 .1 -.2 -.1 0"] * 3),
        {
            " ".join(["1"] * 27): "antisymmetric",
            " ".join(["0 inf 0"] * 9): "finite",
        },
    ),
    Function(
        "coupling._spectral",
        "spectral_eig",
        [FLAT, 2],
        "SpectralEig",
        "pioo",
        [2, 2],
        "SpectralJL",
        "Mojo EIG returned",
        "0 1 1 -1",
        WRONG_SPECTRUM,
    ),
    Function(
        "coupling._attnres",
        "attnres_modulate",
        [LINE, [0.1, 0.2, 0.4], *[[1.0, 0.0, 0.0, 1.0]] * 4, 3, 1, -1, 1.0, 0.5],
        "AttnResModulateV2",
        "ppppppiiiiddo",
        [9],
        "AttnRes",
        "Mojo returned",
        "0 .5 0 .5 0 .5 0 .5 0",
        WRONG_LINE,
    ),
    Function(
        "monitor._chimera",
        "local_order_parameter",
        [PHASES, FLAT, 2],
        "LocalOrderParameterV2",
        "pzpzioz",
        [2],
        "ChimeraJL",
        "Mojo CHI returned",
        ".5 .25",
        {".5 1.2": "[0, 1]", "inf .5": "finite"},
    ),
    Function(
        "upde._order_params",
        "order_parameter",
        [PHASES],
        "OrderParameter",
        "pioo",
        [0, 0],
        "OrderParams",
        "Mojo order_params R returned",
        ".5 .25",
        WRONG_ORDER,
    ),
    Function(
        "upde._order_params",
        "plv",
        [PHASES, PHASES],
        "PLV",
        "ppio",
        [0],
        "OrderParams",
        "Mojo order_params PLV returned",
        ".5",
        WRONG_SHARE,
    ),
    Function(
        "upde._order_params",
        "layer_coherence",
        [PHASES, [0]],
        "LayerCoherence",
        "pilio",
        [0],
        "OrderParams",
        "Mojo order_params LC returned",
        ".5",
        WRONG_SHARE,
    ),
    Function(
        "upde._pac",
        "modulation_index",
        [HISTORY, ONES, 4],
        "ModulationIndex",
        "ppiio",
        [0],
        "PAC",
        "Mojo PAC MI returned",
        ".5",
        WRONG_SHARE,
    ),
    Function(
        "upde._pac",
        "pac_matrix",
        [HISTORY, ONES, 2, 2, 4],
        "PACMatrix",
        "ppiiio",
        [4],
        "PAC",
        "Mojo PAC matrix returned",
        ".1 .2 .3 .4",
        {".1 .2 .3 1.4": "[0, 1]", ".1 inf .3 .4": "finite"},
    ),
    Function(
        "upde._market",
        "market_order_parameter",
        [HISTORY, 2, 2],
        "MarketOrderParameter",
        "piio",
        [2],
        "MarketJL",
        "Mojo market ORDER returned",
        ".5 .25",
        {".5 1.2": "[0, 1]", "inf .5": "finite"},
    ),
    Function(
        "upde._market",
        "market_plv",
        [HISTORY, 2, 2, 2],
        "MarketPLV",
        "piiio",
        [4],
        "MarketJL",
        "Mojo market PLV returned",
        "1 .5 .5 1",
        WRONG_PAIRS,
    ),
    Function(
        "upde._reduction",
        "oa_run",
        [0.2, 0.1, 0.5, 0.1, 1.0, 0.01, 8],
        "OARun",
        "ddddddioooo",
        [0, 0, 0, 0],
        "ReductionJL",
        "Mojo OARUN returned",
        STATE,
        WRONG_STATE,
    ),
]
PUBLIC = [
    Public(
        "coupling.spatial_modulator:SpatialCouplingModulator.modulate",
        [SQUARE, [[0.0], [1.0]]],
        [4],
        "0 .5 .5 0",
        WRONG_MATRIX,
        geometry=[1.0],
    ),
    Public(
        "coupling.hodge:hodge_decomposition",
        [SQUARE, PHASES],
        [4, 4, 4],
        f"0 {FLOW} {-FLOW} 0" + " 0" * 8,
        {
            "0 1 -1 0" + " 0" * 8: "disagrees with the reference",
            "0 1 1 0" + " 0" * 8: "antisymmetric",
            "0 inf -1 0" + " 0" * 8: "finite",
        },
        RUST,
    ),
    Public(
        "coupling.spectral:spectral_eig",
        [SQUARE],
        [2, 2],
        "0 1 1 -1",
        WRONG_SPECTRUM | {"ERR:failed": "Mojo spectral LAPACK error: ERR:failed"},
        as_given=False,
        falls_back=True,
    ),
    Public(
        "coupling.spectral:fiedler_value",
        [SQUARE],
        [0],
        ".5",
        WRONG_RATE | {"inf": "finite"},
    ),
    Public(
        "coupling.spectral:fiedler_vector",
        [SQUARE],
        [2],
        "1 -1",
        {"0 0": "non-zero", "inf 1": "finite"},
    ),
    Public(
        "coupling.spectral:spectral_gap",
        [THREE],
        [0],
        ".5",
        WRONG_RATE | {"inf": "finite"},
    ),
    Public(
        "coupling.spectral:critical_coupling",
        [PHASES, SQUARE],
        [0],
        "inf",
        WRONG_RATE,
    ),
    Public(
        "coupling.spectral:sync_convergence_rate",
        [SQUARE, PHASES],
        [0],
        ".5",
        WRONG_RATE | {"inf": "finite"},
    ),
    Public(
        "coupling.attention_residuals:attnres_modulate",
        [THREE, [0.1, 0.2, 0.4]],
        [9],
        "0 .5 0 .5 0 .5 0 .5 0",
        WRONG_LINE,
        RUST,
    ),
    Public(
        "monitor.chimera:local_order_parameter",
        [PHASES, SQUARE],
        [2],
        ".5 .25",
        {".5 1.2": "[0, 1]", "inf .5": "finite"},
        RUST,
        as_given=False,
        share=True,
    ),
    Public(
        "upde.order_params:compute_order_parameter",
        [PHASES],
        [0, 0],
        ".5 .25",
        WRONG_ORDER,
        RUST,
        share=True,
    ),
    Public(
        "upde.order_params:compute_plv",
        [PHASES, PHASES],
        [0],
        ".5",
        WRONG_SHARE,
        RUST,
        share=True,
    ),
    Public(
        "upde.order_params:compute_layer_coherence",
        [PHASES, [0]],
        [0],
        ".5",
        WRONG_SHARE,
        RUST,
        share=True,
    ),
    Public(
        "upde.pac:modulation_index",
        [HISTORY, ONES],
        [0],
        ".5",
        WRONG_SHARE,
        share=True,
    ),
    Public(
        "upde.pac:pac_matrix",
        [PAIR, SQUARE],
        [4],
        ".1 .2 .3 .4",
        {".1 .2 .3 1.4": "[0, 1]", ".1 inf .3 .4": "finite"},
        share=True,
    ),
    Public(
        "upde.market:market_order_parameter",
        [PAIR],
        [2],
        ".5 .25",
        {".5 1.2": "[0, 1]", "inf .5": "finite"},
        RUST,
        share=True,
    ),
    Public(
        "upde.market:market_plv",
        [PAIR, 2],
        [4],
        "1 .5 .5 1",
        WRONG_PAIRS,
        RUST,
        share=True,
    ),
    Public(
        "upde.reduction:OttAntonsenReduction.run",
        [0.2, 8],
        [0, 0, 0, 0],
        STATE,
        WRONG_STATE,
        geometry=[0.5, 0.1, 1.0],
    ),
    Public(
        "upde.reduction:OttAntonsenReduction.steady_state_R",
        [],
        [0],
        ".5",
        WRONG_SHARE,
        geometry=[0.5, 0.1, 1.0],
        share=True,
    ),
]
KERNEL = """
def spatial_modulate_rust(*state): return answer(4)
def hodge_decomposition_rust(*state): return answer(4, 4, 4)
def fiedler_value_rust(*state): return answer(0)
def fiedler_vector_rust(*state): return answer(2)
def spectral_gap_rust(*state): return answer(0)
def critical_coupling_rust(*state): return answer(0)
def sync_convergence_rate_rust(*state): return answer(0)
def attnres_modulate_rust(*state): return answer(9)
def local_order(*state): return answer(2)
def order_parameter(*state): return answer(0, 0)
def plv(*state): return answer(0)
def compute_layer_coherence_rust(*state): return answer(0)
def pac_modulation_index(*state): return answer(0)
def pac_matrix_compute(*state): return answer(4)
def market_order_parameter_rust(*state): return answer(2)
def market_plv_rust(*state): return answer(4)
def oa_run_rust(*state): return answer(0, 0, 0, 0)
def steady_state_r_oa_rust(*state): return answer(0)


def detect_chimera_rust(*state):
    return [], [], 0.0, local_order(*state)


def fit_lorentzian_rust(omegas):
    return 0.5, 0.1
"""


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a checkout with one broken file per owner and module."""
    made = checkout_with_own_native_files(tmp_path_factory.mktemp("measures"))
    write_functions(made, FUNCTIONS)
    return made


@pytest.fixture(scope="module")
def kernel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a checkout with a broken kernel and the program for the spectrum."""
    made = checkout_with_own_native_files(tmp_path_factory.mktemp("kernel"))
    write_program(made / "mojo" / "spectral_mojo")
    write_kernel_functions(made, KERNEL)
    return made


@unix_files
def test_go_adapters(root: Path) -> None:
    check_go(root, FUNCTIONS)


@unix_files
def test_mojo_adapters(root: Path) -> None:
    check_mojo(root, FUNCTIONS)


@pytest.mark.skipif("julia" not in AVAILABLE_BACKENDS, reason="Julia is not available")
def test_julia_adapters(root: Path) -> None:
    check_julia(root, FUNCTIONS)


@unix_files
def test_public_functions(kernel: Path) -> None:
    """The kernel serves all but the spectrum, which it leaves to the Mojo program."""
    check_public(kernel, PUBLIC)
