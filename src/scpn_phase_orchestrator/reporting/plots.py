# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Phase Orchestrator — Diagnostic plotting

"""Optional matplotlib diagnostics for audit logs.

`CoherencePlot` renders coherence, regime, action, amplitude, and PAC views
from already-recorded audit data. Matplotlib is imported lazily and a
non-interactive backend is selected for production/headless use; malformed or
missing plot inputs raise `ValueError` rather than emitting partial figures.
"""

from __future__ import annotations

import importlib.util
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

# Probe availability without actually importing matplotlib — keeps the
# module import free of backend initialisation cost.
_HAS_MPL = importlib.util.find_spec("matplotlib") is not None

# Cached module handles, populated on first plot call.
_plt: Any = None
_Rectangle: Any = None
__spo_runtime_handles__: tuple[str, ...] = ("_plt", "_Rectangle")


def _require_matplotlib() -> tuple[Any, Any]:
    """Lazily import matplotlib, selecting a non-interactive backend.

    Returns the cached ``(pyplot, Rectangle)`` pair. Raises ImportError if
    matplotlib is not installed. The first call triggers backend init; all
    subsequent calls are O(1).
    """
    global _plt, _Rectangle
    if _plt is not None:
        return _plt, _Rectangle
    if not _HAS_MPL:
        raise ImportError(
            "matplotlib required: pip install scpn-phase-orchestrator[plot]"
        )
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg"):
        matplotlib.use("Agg")
    _plt = plt
    _Rectangle = Rectangle
    return _plt, _Rectangle


__all__ = ["CoherencePlot"]

FloatArray: TypeAlias = NDArray[np.float64]

_REGIME_COLORS = {
    "NOMINAL": "#2ecc71",
    "DEGRADED": "#f39c12",
    "CRITICAL": "#e74c3c",
    "RECOVERY": "#3498db",
}


class CoherencePlot:
    """Audit log visualisation from JSONL step records."""

    def __init__(self, log_data: list[dict[str, Any]]) -> None:
        self._data = log_data
        self._steps = [
            d for d in log_data if isinstance(d, dict) and "step" in d and "layers" in d
        ]

    def _require_steps(self) -> list[dict[str, Any]]:
        """Return the per-step records from the audit log, else raise."""
        if not self._steps:
            raise ValueError("No step records in log data")
        return self._steps

    @staticmethod
    def _layers(step: dict[str, Any]) -> list[dict[str, Any]]:
        """Return the per-layer records from a step entry."""
        layers = step.get("layers", [])
        if not isinstance(layers, list):
            return []
        return [layer for layer in layers if isinstance(layer, dict)]

    @staticmethod
    def _numeric_value(value: object) -> float:
        """Return a named numeric field from a mapping, else raise."""
        if isinstance(value, Real) and not isinstance(value, bool):
            parsed = float(value)
            if isfinite(parsed):
                return parsed
        return 0.0

    @classmethod
    def _step_value(cls, value: object) -> int:
        """Return a named numeric field from a step entry, else raise."""
        return int(cls._numeric_value(value))

    @staticmethod
    def _dimension_value(value: object) -> int | None:
        """Return a named dimension field from a mapping, else raise."""
        if isinstance(value, Real) and not isinstance(value, bool):
            parsed = float(value)
            if isfinite(parsed) and parsed.is_integer() and parsed > 0.0:
                return int(parsed)
        return None

    @staticmethod
    def _actions(step: dict[str, Any]) -> list[dict[str, Any]]:
        """Return the action records from a step entry."""
        actions = step.get("actions", [])
        if not isinstance(actions, list):
            return []
        return [
            action
            for action in actions
            if isinstance(action, dict) and str(action.get("knob", "")).strip()
        ]

    def _extract_r_series(self) -> tuple[list[int], int, list[list[float]]]:
        """Return the global order-parameter series across steps."""
        steps = self._require_steps()
        x = [self._step_value(s.get("step", 0)) for s in steps]
        n_layers = max(len(self._layers(s)) for s in steps)
        series = []
        for i in range(n_layers):
            series.append(
                [
                    self._numeric_value(self._layers(s)[i].get("R", 0.0))
                    if i < len(self._layers(s))
                    else 0.0
                    for s in steps
                ]
            )
        return x, n_layers, series

    def _extract_regime_epochs(self) -> list[tuple[str, int, int]]:
        """Return the regime epochs (label and span) across steps."""
        steps = self._require_steps()
        epochs: list[tuple[str, int, int]] = []
        prev = str(steps[0].get("regime", "NOMINAL"))
        start = self._step_value(steps[0].get("step", 0))
        for s in steps[1:]:
            regime = str(s.get("regime", "NOMINAL"))
            if regime != prev:
                step_no = self._step_value(s.get("step", 0))
                epochs.append((prev, start, step_no))
                prev = regime
                start = step_no
        epochs.append((prev, start, self._step_value(steps[-1].get("step", 0)) + 1))
        return epochs

    def _extract_actions(self) -> tuple[list[int], list[float], dict[str, list[int]]]:
        """Return the proposed actions across steps for plotting."""
        steps = self._require_steps()
        x = [self._step_value(s.get("step", 0)) for s in steps]
        r_global = []
        for s in steps:
            rs = [self._numeric_value(layer.get("R", 0.0)) for layer in self._layers(s)]
            r_global.append(float(np.mean(rs)) if rs else 0.0)
        knob_steps: dict[str, list[int]] = {}
        for s in steps:
            for a in self._actions(s):
                knob_steps.setdefault(str(a["knob"]), []).append(
                    self._step_value(s.get("step", 0))
                )
        return x, r_global, knob_steps

    def _extract_amplitude(self) -> tuple[list[int], list[float], list[float]]:
        """Return the amplitude series across steps."""
        steps = self._require_steps()
        x = [self._step_value(s.get("step", 0)) for s in steps]
        amps = [self._numeric_value(s.get("mean_amplitude", 0.0)) for s in steps]
        sub_frac = [
            self._numeric_value(s.get("subcritical_fraction", 0.0)) for s in steps
        ]
        return x, amps, sub_frac

    def _extract_pac_matrix(self) -> tuple[int, FloatArray]:
        """Return the phase-amplitude-coupling matrix from the records."""
        pac_record = None
        for d in reversed(self._data):
            if isinstance(d, dict) and "pac_matrix" in d:
                pac_record = d
                break
        if pac_record is None:
            raise ValueError("No pac_matrix record in log data")
        flat = pac_record["pac_matrix"]
        if not isinstance(flat, list):
            raise ValueError("pac_matrix must be a flat list")
        raw_n = pac_record.get("n")
        if raw_n is None:
            n = int(np.sqrt(len(flat)))
        else:
            parsed_n = self._dimension_value(raw_n)
            if parsed_n is None:
                raise ValueError("pac_matrix n must be a positive integer")
            n = parsed_n
        if len(flat) != n * n:
            raise ValueError(
                f"pac_matrix length {len(flat)} does not match n*n dimensions {n * n}"
            )
        values = [self._numeric_value(value) for value in flat]
        return n, np.array(values).reshape(n, n)

    def plot_r_timeline(self, output_path: str | Path) -> Path:
        """Line chart of per-layer R over simulation steps.

        Parameters
        ----------
        output_path : str | Path
            Destination path for the artefact.

        Returns
        -------
        Path
            Line chart of per-layer R over simulation steps.
        """
        x, n_layers, series = self._extract_r_series()
        plt, _ = _require_matplotlib()

        fig, ax = plt.subplots(figsize=(10, 4))
        for i in range(n_layers):
            ax.plot(x, series[i], linewidth=0.8, label=f"L{i}")
        ax.set_xlabel("Step")
        ax.set_ylabel("R (order parameter)")
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=6, ncol=min(n_layers, 8), loc="upper right")
        fig.tight_layout()

        out = Path(output_path)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out

    def plot_regime_timeline(self, output_path: str | Path) -> Path:
        """Coloured horizontal bands per regime epoch.

        Parameters
        ----------
        output_path : str | Path
            Destination path for the artefact.

        Returns
        -------
        Path
            Coloured horizontal bands per regime epoch.
        """
        epochs = self._extract_regime_epochs()
        plt, Rectangle = _require_matplotlib()
        steps = self._steps

        fig, ax = plt.subplots(figsize=(10, 1.5))
        for regime, start, end in epochs:
            color = _REGIME_COLORS.get(regime, "#95a5a6")
            ax.add_patch(Rectangle((start, 0), end - start, 1, color=color, alpha=0.7))

        ax.set_xlim(steps[0]["step"], steps[-1]["step"] + 1)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel("Step")

        # Legend
        for label, color in _REGIME_COLORS.items():
            ax.plot([], [], "s", color=color, label=label)
        ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.35))
        fig.tight_layout()

        out = Path(output_path)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return out

    def plot_action_audit(self, output_path: str | Path) -> Path:
        """Vertical markers at steps where control actions fired.

        Parameters
        ----------
        output_path : str | Path
            Destination path for the artefact.

        Returns
        -------
        Path
            Vertical markers at steps where control actions fired.
        """
        x_all, r_global, knob_steps = self._extract_actions()
        plt, _ = _require_matplotlib()

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(x_all, r_global, color="#2c3e50", linewidth=0.8, label="R_global")

        palette = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#f39c12"]
        knob_colors: dict[str, str] = {}
        for idx, knob in enumerate(knob_steps):
            knob_colors[knob] = palette[idx % len(palette)]
            for step_x in knob_steps[knob]:
                ax.axvline(step_x, color=knob_colors[knob], alpha=0.4, linewidth=0.6)

        ax.set_xlabel("Step")
        ax.set_ylabel("R_global")
        ax.set_ylim(-0.05, 1.05)

        for knob, color in knob_colors.items():
            ax.plot([], [], color=color, linewidth=2, label=f"action: {knob}")
        ax.legend(fontsize=7, loc="upper right")
        fig.tight_layout()

        out = Path(output_path)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out

    def plot_amplitude_timeline(self, output_path: str | Path) -> Path:
        """Mean amplitude per step with subcritical threshold line.

        Reads 'mean_amplitude' from step records. Falls back to zero
        if the field is absent (phase-only simulation).

        Parameters
        ----------
        output_path : str | Path
            Destination path for the artefact.

        Returns
        -------
        Path
            Mean amplitude per step with subcritical threshold line.
        """
        x, amps, sub_frac = self._extract_amplitude()
        plt, _ = _require_matplotlib()

        fig, ax1 = plt.subplots(figsize=(10, 4))
        ax1.plot(x, amps, color="#2980b9", linewidth=1.0, label="mean amplitude")
        ax1.set_xlabel("Step")
        ax1.set_ylabel("Mean amplitude", color="#2980b9")
        ax1.tick_params(axis="y", labelcolor="#2980b9")

        ax2 = ax1.twinx()
        ax2.plot(
            x,
            sub_frac,
            color="#e74c3c",
            linewidth=0.8,
            linestyle="--",
            label="subcritical fraction",
        )
        ax2.set_ylabel("Subcritical fraction", color="#e74c3c")
        ax2.tick_params(axis="y", labelcolor="#e74c3c")
        ax2.set_ylim(-0.05, 1.05)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper right")
        fig.tight_layout()

        out = Path(output_path)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out

    def plot_pac_heatmap(self, output_path: str | Path) -> Path:
        """N x N PAC modulation index heatmap.

        Reads the last 'pac_matrix' event/record from log data.
        The matrix should be stored as a flat list with shape (N, N).

        Parameters
        ----------
        output_path : str | Path
            Destination path for the artefact.

        Returns
        -------
        Path
            N x N PAC modulation index heatmap.
        """
        n, mat = self._extract_pac_matrix()
        plt, _ = _require_matplotlib()

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(mat, cmap="viridis", aspect="equal", vmin=0.0)
        ax.set_xlabel("Amplitude oscillator")
        ax.set_ylabel("Phase oscillator")
        fig.colorbar(im, ax=ax, label="Modulation index")
        fig.tight_layout()

        out = Path(output_path)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out
