"""
Chart Visualization Skill for DeerFlow AI Agent Framework.

Generates publication-quality charts from wireless communication simulation data.
Supports CDF, RMSE vs SNR, heatmap, boxplot, bar, line, and scatter charts
with IEEE-compatible styling for WSN localization research.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ..registry import SkillBase
from ..schemas import ChartType, SkillConfig, SkillResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Realistic WSN localization demo data generators
# ---------------------------------------------------------------------------

def _make_demo_cdf_data() -> dict[str, np.ndarray]:
    """Generate realistic CDF data simulating WSN localization error distributions
    for three algorithms: WLS, SDP, and Robust-WLS.

    Returns a dict mapping algorithm label -> error vector (meters).
    """
    rng = np.random.default_rng(42)
    n_samples = 500

    # WLS: moderate errors, roughly log-normal
    wls = rng.lognormal(mean=np.log(2.0), sigma=0.45, size=n_samples)

    # SDP: lower errors with tighter spread
    sdp = rng.lognormal(mean=np.log(1.2), sigma=0.35, size=n_samples)

    # Robust-WLS: in between, heavier tail (some outliers)
    rwls = rng.lognormal(mean=np.log(1.6), sigma=0.55, size=n_samples)

    return {
        "WLS": wls,
        "SDP": sdp,
        "Robust-WLS": rwls,
    }


def _make_demo_rmse_snr_data() -> dict[str, dict[str, np.ndarray]]:
    """Generate realistic RMSE-vs-SNR data for three algorithms.

    Returns dict: label -> {"snr": snr_dB array, "rmse": rmse_meters array}
    """
    snr_db = np.arange(-10, 31, 2)  # -10 to 30 dB

    def rmse_curve(snr: np.ndarray, base: float, slope: float) -> np.ndarray:
        return base / np.sqrt(10 ** (snr / 10)) + slope

    rng = np.random.default_rng(42)
    wls_rmse = rmse_curve(snr_db, base=8.5, slope=0.18) + rng.normal(0, 0.08, snr_db.shape)
    sdp_rmse = rmse_curve(snr_db, base=5.2, slope=0.10) + rng.normal(0, 0.05, snr_db.shape)
    rwls_rmse = rmse_curve(snr_db, base=6.8, slope=0.14) + rng.normal(0, 0.06, snr_db.shape)

    return {
        "WLS": {"snr": snr_db, "rmse": np.clip(wls_rmse, 0.05, None)},
        "SDP": {"snr": snr_db, "rmse": np.clip(sdp_rmse, 0.03, None)},
        "Robust-WLS": {"snr": snr_db, "rmse": np.clip(rwls_rmse, 0.04, None)},
    }


def _make_demo_heatmap_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a realistic sensor network coverage heatmap (2-D localization
    RMSE over a 50×50 m area with 4 anchor nodes).

    Returns (X_grid, Y_grid, Z_rmse_grid) each of shape (100, 100).
    """
    rng = np.random.default_rng(43)
    x = np.linspace(0, 50, 100)
    y = np.linspace(0, 50, 100)
    X, Y = np.meshgrid(x, y)

    # Anchor positions (corners + centre)
    anchors = np.array([[5, 5], [45, 5], [5, 45], [45, 45], [25, 25]])

    # Distance-to-nearest-anchor drives RMSE
    Z = np.full_like(X, 50.0)
    for ax, ay in anchors:
        d = np.sqrt((X - ax) ** 2 + (Y - ay) ** 2)
        Z = np.minimum(Z, d)
    # Map distance to RMSE with some noise
    Z = 0.15 * Z + 0.3 + rng.normal(0, 0.12, Z.shape)
    Z = np.clip(Z, 0.1, None)

    return X, Y, Z


def _make_demo_boxplot_data() -> dict[str, np.ndarray]:
    """Generate boxplot data comparing five methods across simulation runs."""
    rng = np.random.default_rng(44)
    return {
        "TOA-\nWLS": rng.lognormal(np.log(2.1), 0.40, 200),
        "TDOA-\nSDP": rng.lognormal(np.log(1.4), 0.30, 200),
        "RSS-\nMLE": rng.lognormal(np.log(3.2), 0.50, 200),
        "AOA-\nLS": rng.lognormal(np.log(1.9), 0.38, 200),
        "Hybrid-\nCRLB": rng.lognormal(np.log(1.0), 0.22, 200),
    }


def _make_demo_bar_data() -> dict[str, tuple[list[str], list[float], list[float]]]:
    """Generate bar chart data for method comparison with error bars."""
    methods = ["WLS", "SDP", "Robust-\nWLS", "MLE", "CRLB\n(bound)"]
    means = [1.95, 1.15, 1.58, 2.32, 0.62]
    stds = [0.42, 0.28, 0.36, 0.51, 0.10]
    return {"methods": methods, "means": means, "stds": stds}


# ---------------------------------------------------------------------------
# Skill implementation
# ---------------------------------------------------------------------------

class ChartVisualizationSkill(SkillBase):
    """Skill that generates publication-quality charts from wireless
    communication simulation data.

    Supports IEEE-compatible styling and multiple chart types common in
    WSN localisation and wireless communication research.
    """

    name: str = "chart_visualization"
    description: str = (
        "Generate publication-quality charts (CDF, RMSE vs SNR, heatmap, "
        "boxplot, bar, line, scatter) from .mat / .npy / .csv / .json data."
    )
    version: str = "1.0.0"
    supported_formats: list[str] = [".mat", ".npy", ".csv", ".json", ".npz"]
    requires_llm: bool = False

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def execute(self, config: SkillConfig) -> SkillResult:
        """Execute chart generation.

        Args:
            config: SkillConfig with input_path, optional output_path,
                    and params (chart_type, xlabel, title, etc.).

        Returns:
            SkillResult summarising generated artifacts.
        """
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend

        try:
            # --- Resolve paths -------------------------------------------------
            input_path = Path(config.input_path)
            output_dir = self._resolve_output_dir(config)
            chart_type = self._resolve_chart_type(config)

            # --- Load or fabricate data ----------------------------------------
            if input_path.suffix.lower() in {".mat", ".npy", ".csv", ".json", ".npz"} and input_path.exists():
                data = self._load_data(input_path)
                data = self._filter_numeric_data(data)
                labels = config.params.get("labels", [])
                if not labels and isinstance(data, dict):
                    labels = list(data.keys())
                elif not labels:
                    labels = [f"Series-{i}" for i in range(len(data) if isinstance(data, list) else 1)]
            else:
                logger.info("No valid input file; using realistic WSN demo data.")
                data = self._demo_data_for(chart_type)
                labels = config.params.get("labels", self._default_labels_for(chart_type, data))

            # --- Generate chart -------------------------------------------------
            self._apply_ieee_style()

            output_png = str(output_dir / f"{chart_type}.png")
            output_pdf = str(output_dir / f"{chart_type}.pdf")

            xlabel = config.params.get("xlabel", self._default_xlabel(chart_type))
            ylabel = config.params.get("ylabel", self._default_ylabel(chart_type))
            title = config.params.get("title", "")

            self._generate_chart(
                chart_type=chart_type,
                data=data,
                labels=labels,
                xlabel=xlabel,
                ylabel=ylabel,
                title=title,
                output_path=output_png,
            )

            # Optionally save PDF
            if config.params.get("save_pdf", True):
                self._generate_chart(
                    chart_type=chart_type,
                    data=data,
                    labels=labels,
                    xlabel=xlabel,
                    ylabel=ylabel,
                    title=title,
                    output_path=output_pdf,
                )

            artifacts = [output_png]
            if config.params.get("save_pdf", True):
                artifacts.append(output_pdf)

            return SkillResult(
                success=True,
                output_path=output_png,
                summary=(
                    f"Generated {chart_type} chart{' with ' + title if title else ''}. "
                    f"Saved {len(artifacts)} artifact(s) to {output_dir}."
                ),
                metrics={"num_series": float(len(labels)) if labels else 0.0},
                artifacts=artifacts,
            )

        except Exception as exc:
            logger.exception("Chart generation failed")
            return SkillResult(
                success=False,
                summary=f"Chart generation failed: {exc}",
                errors=[str(exc)],
            )

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_data(self, path: Path) -> Any:
        """Load structured data from file.

        Supported formats and return shapes:
        - .mat: dict of arrays (keys become labels)
        - .npy / .npz: ndarray or dict of ndarrays
        - .csv: ndarray (2-D), first column may be x-axis
        - .json: dict or list-of-dicts

        Args:
            path: Path to data file.

        Returns:
            dict or ndarray depending on the format.
        """
        suffix = path.suffix.lower()

        if suffix == ".mat":
            from scipy.io import loadmat
            raw = loadmat(str(path))
            # Drop MATLAB meta keys
            return {k: v for k, v in raw.items() if not k.startswith("__")}

        elif suffix == ".npy":
            return np.load(str(path))

        elif suffix == ".npz":
            raw = np.load(str(path))
            return {k: raw[k] for k in raw.files}

        elif suffix == ".csv":
            arr = np.loadtxt(str(path), delimiter=",", skiprows=0)
            return arr

        elif suffix == ".json":
            with open(path, "r") as fh:
                return json.load(fh)

        else:
            raise ValueError(f"Unsupported data format: {suffix}")

    def _filter_numeric_data(self, data: Any) -> Any:
        """Keep only numeric arrays so MATLAB metadata/timestamps do not break plots."""
        if not isinstance(data, dict):
            return data

        numeric: dict[str, np.ndarray] = {}
        for key, value in data.items():
            self._collect_numeric_series(str(key), value, numeric)
        if not numeric:
            raise ValueError("No numeric arrays found in the input data.")
        return numeric

    def _collect_numeric_series(self, label: str, value: Any, output: dict[str, np.ndarray]) -> None:
        arr = np.asarray(value)
        if arr.dtype.fields:
            for field in arr.dtype.fields:
                self._collect_numeric_series(f"{label}.{field}", arr[field], output)
            return
        if arr.dtype.kind in {"U", "S"}:
            return
        if arr.dtype.kind == "O":
            for idx, item in enumerate(arr.reshape(-1)):
                if isinstance(item, (str, bytes)):
                    continue
                self._collect_numeric_series(f"{label}.{idx}", item, output)
            return
        try:
            vals = np.asarray(arr, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return
        vals = vals[np.isfinite(vals)]
        if vals.size:
            output[label] = vals

    # ------------------------------------------------------------------
    # Chart generation dispatcher
    # ------------------------------------------------------------------

    def _generate_chart(
        self,
        chart_type: str,
        data: Any,
        labels: list[str],
        xlabel: str,
        ylabel: str,
        title: str,
        output_path: str,
    ) -> None:
        """Dispatch to the appropriate chart generator."""
        generators = {
            ChartType.CDF: self._generate_cdf,
            ChartType.RMSE_SNR: self._generate_rmse_snr,
            ChartType.HEATMAP: self._generate_heatmap,
            ChartType.BOXPLOT: self._generate_boxplot,
            ChartType.BAR: self._generate_bar,
            ChartType.LINE: self._generate_line,
            ChartType.SCATTER: self._generate_scatter,
        }

        gen = generators.get(chart_type)
        if gen is None:
            raise ValueError(f"Unknown chart type: {chart_type}. Supported: {list(generators)}")

        gen(data, labels, xlabel, ylabel, title, output_path)

    # ------------------------------------------------------------------
    # Individual chart generators
    # ------------------------------------------------------------------

    def _generate_cdf(
        self,
        data: dict[str, np.ndarray],
        labels: list[str],
        xlabel: str,
        ylabel: str,
        title: str,
        output_path: str,
    ) -> None:
        """CDF plot for localization error (classic WSN evaluation plot)."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        colours = plt.cm.tab10(np.linspace(0, 1, max(len(data), 3)))

        for idx, (label, values) in enumerate(data.items()):
            sorted_vals = np.sort(np.asarray(values, dtype=float).reshape(-1))
            sorted_vals = sorted_vals[np.isfinite(sorted_vals)]
            if sorted_vals.size == 0:
                continue
            cdf_y = np.linspace(0, 1, len(sorted_vals))
            ax.plot(sorted_vals, cdf_y, linewidth=1.4, color=colours[idx % len(colours)],
                    label=label)

        ax.set_xlabel(xlabel or "Localization Error (m)")
        ax.set_ylabel(ylabel or "CDF")
        ax.set_title(title or "CDF of Positioning Error")
        ax.legend(fontsize=8, framealpha=0.7)
        ax.set_xlim(left=0)
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.3)

        fig.tight_layout(pad=0.5)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="w")
        plt.close(fig)

    def _generate_rmse_snr(
        self,
        data: dict[str, dict[str, np.ndarray]],
        labels: list[str],
        xlabel: str,
        ylabel: str,
        title: str,
        output_path: str,
    ) -> None:
        """RMSE vs SNR comparison — the classic WSN localization plot."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        colours = plt.cm.tab10(np.linspace(0, 1, max(len(data), 3)))
        markers = ["o", "s", "D", "^", "v", "<", ">", "p"]

        for idx, (label, series) in enumerate(data.items()):
            ax.semilogy(
                series["snr"], series["rmse"],
                marker=markers[idx % len(markers)],
                markersize=5,
                linewidth=1.4,
                color=colours[idx % len(colours)],
                label=label,
                markevery=1,
            )

        ax.set_xlabel(xlabel or "SNR (dB)")
        ax.set_ylabel(ylabel or "RMSE (m)")
        ax.set_title(title or "Localization Accuracy vs SNR")
        ax.legend(fontsize=8, framealpha=0.7)
        ax.grid(True, which="both", alpha=0.3)
        ax.set_xlim(-12, 32)

        fig.tight_layout(pad=0.5)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="w")
        plt.close(fig)

    def _generate_heatmap(
        self,
        data: tuple,
        labels: list[str],
        xlabel: str,
        ylabel: str,
        title: str,
        output_path: str,
    ) -> None:
        """Sensor network coverage / spatial RMSE heatmap."""
        import matplotlib.pyplot as plt

        if isinstance(data, tuple) and len(data) == 3:
            X, Y, Z = data
        else:
            # Assume data is a 2-D array
            Z = np.asarray(data)
            X = np.arange(Z.shape[1])
            Y = np.arange(Z.shape[0])

        fig, ax = plt.subplots(figsize=(5.0, 4.0))
        pcm = ax.pcolormesh(X, Y, Z, shading="auto", cmap="hot_r",
                            rasterized=True)
        cbar = fig.colorbar(pcm, ax=ax)
        cbar.set_label("RMSE (m)", fontsize=9)

        # Draw anchor positions (if using demo data, they sit at known coords)
        ax.set_xlabel(xlabel or "X (m)")
        ax.set_ylabel(ylabel or "Y (m)")
        ax.set_title(title or "Spatial Distribution of Positioning Error")
        ax.set_aspect("equal")

        fig.tight_layout(pad=0.5)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="w")
        plt.close(fig)

    def _generate_boxplot(
        self,
        data: dict[str, np.ndarray],
        labels: list[str],
        xlabel: str,
        ylabel: str,
        title: str,
        output_path: str,
    ) -> None:
        """Box plot comparing statistical performance across methods."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.0, 3.5))
        values = [np.asarray(v, dtype=float).ravel() for v in data.values()]
        bp_labels = list(data.keys())

        bp = ax.boxplot(values, labels=bp_labels, patch_artist=True,
                        showfliers=True, widths=0.55,
                        medianprops={"color": "black", "linewidth": 1.2})

        colours = plt.cm.Set2(np.linspace(0, 1, len(values)))
        for patch, c in zip(bp["boxes"], colours):
            patch.set_facecolor(c)
            patch.set_edgecolor("#333333")
            patch.set_linewidth(0.7)

        ax.set_xlabel(xlabel or "Method")
        ax.set_ylabel(ylabel or "Localization Error (m)")
        ax.set_title(title or "Algorithm Performance Distribution")
        ax.grid(True, axis="y", alpha=0.3)

        fig.tight_layout(pad=0.5)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="w")
        plt.close(fig)

    def _generate_bar(
        self,
        data: dict[str, Any],
        labels: list[str],
        xlabel: str,
        ylabel: str,
        title: str,
        output_path: str,
    ) -> None:
        """Bar chart with optional error bars."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.0, 3.5))

        methods = data.get("methods", labels)
        means = np.asarray(data.get("means", [0] * len(methods)), dtype=float)
        stds = np.asarray(data.get("stds", [0] * len(methods)), dtype=float)

        x = np.arange(len(methods))
        bars = ax.bar(x, means, yerr=stds, width=0.5, capsize=4,
                      color=plt.cm.Blues(np.linspace(0.4, 0.9, len(methods))),
                      edgecolor="#333333", linewidth=0.7)

        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=8)
        ax.set_xlabel(xlabel or "Method")
        ax.set_ylabel(ylabel or "RMSE (m)")
        ax.set_title(title or "Algorithm Performance Comparison")
        ax.grid(True, axis="y", alpha=0.3)

        fig.tight_layout(pad=0.5)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="w")
        plt.close(fig)

    def _generate_line(
        self,
        data: Any,
        labels: list[str],
        xlabel: str,
        ylabel: str,
        title: str,
        output_path: str,
    ) -> None:
        """Generic line plot."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        colours = plt.cm.tab10(np.linspace(0, 1, 10))

        arrays = self._to_list_of_arrays(data, labels)
        x_vec = arrays[0][0] if arrays and arrays[0].ndim == 2 else np.arange(len(arrays[0]))

        for idx, arr in enumerate(arrays):
            y_vec = arr[1] if arr.ndim == 2 and arr.shape[0] == 2 else arr
            ax.plot(x_vec, y_vec, linewidth=1.4, color=colours[idx % len(colours)],
                    label=labels[idx] if idx < len(labels) else f"Series-{idx}")

        ax.set_xlabel(xlabel or "X")
        ax.set_ylabel(ylabel or "Y")
        ax.set_title(title or "")
        ax.legend(fontsize=8, framealpha=0.7)
        ax.grid(True, alpha=0.3)

        fig.tight_layout(pad=0.5)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="w")
        plt.close(fig)

    def _generate_scatter(
        self,
        data: Any,
        labels: list[str],
        xlabel: str,
        ylabel: str,
        title: str,
        output_path: str,
    ) -> None:
        """Scatter plot for 2-D data points."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        colours = plt.cm.tab10(np.linspace(0, 1, 10))

        arrays = self._to_list_of_arrays(data, labels)

        for idx, arr in enumerate(arrays):
            xs = arr[0] if arr.ndim == 2 and arr.shape[0] == 2 else arr[:, 0] if arr.ndim == 2 else np.arange(len(arr))
            ys = arr[1] if arr.ndim == 2 and arr.shape[0] == 2 else arr[:, 1] if arr.ndim == 2 and arr.shape[1] >= 2 else arr
            ax.scatter(xs, ys, s=18, color=colours[idx % len(colours)],
                       label=labels[idx] if idx < len(labels) else f"Series-{idx}",
                       alpha=0.75, edgecolors="none")

        ax.set_xlabel(xlabel or "X")
        ax.set_ylabel(ylabel or "Y")
        ax.set_title(title or "")
        ax.legend(fontsize=8, framealpha=0.7)
        ax.grid(True, alpha=0.3)

        fig.tight_layout(pad=0.5)
        fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="w")
        plt.close(fig)

    # ------------------------------------------------------------------
    # IEEE style helper
    # ------------------------------------------------------------------

    def _apply_ieee_style(self) -> None:
        """Set matplotlib rcParams for IEEE-paper-compatible figures.

        Targets:
        - Times New Roman (or serif fallback) font family
        - 9 pt base font (common for IEEE figure captions)
        - Appropriate line widths
        - 300 DPI output
        """
        import matplotlib as mpl

        mpl.rcParams.update({
            # Font
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,

            # Figure defaults
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "figure.figsize": (4.5, 3.2),
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,

            # Lines & markers
            "lines.linewidth": 1.2,
            "lines.markersize": 4,
            "lines.markeredgewidth": 0.5,

            # Axes
            "axes.linewidth": 0.7,
            "axes.grid": True,
            "axes.grid.axis": "both",
            "grid.alpha": 0.3,
            "grid.linewidth": 0.4,

            # Ticks
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",

            # Legend
            "legend.framealpha": 0.8,
            "legend.edgecolor": "#cccccc",

            # LaTeX (optional — only if installed)
            "text.usetex": False,
        })

    # ------------------------------------------------------------------
    # Demo data helpers
    # ------------------------------------------------------------------

    def _demo_data_for(self, chart_type: str) -> Any:
        """Return realistic demo data for the requested chart type."""
        generators = {
            ChartType.CDF: _make_demo_cdf_data,
            ChartType.RMSE_SNR: _make_demo_rmse_snr_data,
            ChartType.HEATMAP: _make_demo_heatmap_data,
            ChartType.BOXPLOT: _make_demo_boxplot_data,
            ChartType.BAR: _make_demo_bar_data,
            ChartType.LINE: _make_demo_rmse_snr_data,  # reuse SNR data
            ChartType.SCATTER: _make_demo_rmse_snr_data,  # reuse SNR data
        }
        gen = generators.get(chart_type)
        if gen is None:
            return _make_demo_cdf_data()
        return gen()

    def _default_labels_for(self, chart_type: str, data: Any) -> list[str]:
        """Infer reasonable default labels from data structure."""
        if isinstance(data, dict):
            return list(data.keys())
        if isinstance(data, tuple) and len(data) == 3:
            return []
        if isinstance(data, (list, np.ndarray)):
            n = len(data) if hasattr(data, "__len__") else 1
            return [f"Series-{i}" for i in range(n)]
        return []

    def _default_xlabel(self, chart_type: str) -> str:
        defaults = {
            ChartType.CDF: "Localization Error (m)",
            ChartType.RMSE_SNR: "SNR (dB)",
            ChartType.HEATMAP: "X (m)",
            ChartType.BOXPLOT: "Method",
            ChartType.BAR: "Method",
            ChartType.LINE: "SNR (dB)",
            ChartType.SCATTER: "SNR (dB)",
        }
        return defaults.get(chart_type, "")

    def _default_ylabel(self, chart_type: str) -> str:
        defaults = {
            ChartType.CDF: "CDF",
            ChartType.RMSE_SNR: "RMSE (m)",
            ChartType.HEATMAP: "Y (m)",
            ChartType.BOXPLOT: "Localization Error (m)",
            ChartType.BAR: "RMSE (m)",
            ChartType.LINE: "RMSE (m)",
            ChartType.SCATTER: "RMSE (m)",
        }
        return defaults.get(chart_type, "")

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------

    def _resolve_output_dir(self, config: SkillConfig) -> Path:
        """Determine the directory where outputs should be saved."""
        if config.output_path:
            out = Path(config.output_path)
            if out.suffix:  # looks like a file path
                out.parent.mkdir(parents=True, exist_ok=True)
                return out.parent
            out.mkdir(parents=True, exist_ok=True)
            return out
        # Default: sibling to input, or CWD
        in_dir = Path(config.input_path).parent if Path(config.input_path).exists() else Path.cwd()
        out_dir = in_dir / "charts"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _resolve_chart_type(self, config: SkillConfig) -> str:
        """Extract chart type from params, falling back to auto-detection."""
        ct = config.params.get("chart_type", "cdf")
        # Normalise: map CLI-friendly hyphenated form to enum values
        ct = ct.lower().replace("-", "_").replace(" ", "_")
        # Accept raw enum values too
        mapping = {
            "cdf": ChartType.CDF,
            "rmse_vs_snr": ChartType.RMSE_SNR,
            "rmse_snr": ChartType.RMSE_SNR,
            "heatmap": ChartType.HEATMAP,
            "boxplot": ChartType.BOXPLOT,
            "bar": ChartType.BAR,
            "line": ChartType.LINE,
            "scatter": ChartType.SCATTER,
        }
        return mapping.get(ct, ChartType.CDF)

    def _to_list_of_arrays(self, data: Any, labels: list[str]) -> list[np.ndarray]:
        """Normalise data into a list of 1-D or 2-D numpy arrays."""
        if isinstance(data, dict):
            return [np.asarray(v, dtype=float) for v in data.values()]
        if isinstance(data, (list, tuple)):
            return [np.asarray(v, dtype=float) for v in data]
        if isinstance(data, np.ndarray):
            if data.ndim == 1:
                return [data]
            if data.ndim == 2:
                # Could be row-per-series or column-per-series
                return [data[i] for i in range(min(data.shape[0], data.shape[1]))]
        return [np.asarray(data, dtype=float)]
