#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


InitialData = Literal["fejer", "gaussian"]


@dataclass(frozen=True)
class Regime:
    figure: str
    key: str
    alpha: float
    beta: float
    nu: float
    tau: float
    lam: float
    initial: InitialData
    sigma: float = 0.05


REGIMES = [
    Regime("Figure_1a", "subcritical", 1.50, 0.80, 0.080, 0.15, 1.00, "fejer"),
    Regime("Figure_1b", "diffusion_wave", 2.00, 1.40, 0.060, 0.10, 1.00, "fejer"),
    Regime("Figure_1c", "supercritical", 2.00, 2.20, 0.035, 0.08, 0.80, "gaussian"),
    Regime("Figure_1d", "strong_supercritical", 2.50, 2.60, 0.020, 0.06, 0.70, "gaussian"),
]

SLICE_TIMES = (0.05, 0.25, 0.75, 1.25)
LINE_SPECS = {
    0.05: {"color": "#1f77b4", "linestyle": "-", "marker": None},
    0.25: {"color": "#d95f02", "linestyle": "--", "marker": None},
    0.75: {"color": "#2ca02c", "linestyle": "-.", "marker": None},
    1.25: {"color": "#d62728", "linestyle": ":", "marker": None},
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.labelsize": 18,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "legend.fontsize": 10,
            "lines.linewidth": 2.2,
            "axes.linewidth": 1.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def sine_matrix(n_nodes: int, n_modes: int) -> np.ndarray:
    nodes = np.arange(1, n_nodes + 1, dtype=float)[:, None]
    modes = np.arange(1, n_modes + 1, dtype=float)[None, :]
    return np.sqrt(2.0) * np.sin(np.pi * nodes * modes / (n_nodes + 1.0))


def fejer_delta_coeffs(n_modes: int, x0: float = 0.5) -> np.ndarray:
    modes = np.arange(1, n_modes + 1, dtype=float)
    return np.sqrt(2.0) * np.sin(np.pi * modes * x0) * (1.0 - modes / (n_modes + 1.0))


def gaussian_profile_coeffs(
    n_modes: int, sigma: float = 0.05, n_quad: int = 2048
) -> tuple[np.ndarray, float]:
    from scipy.special import roots_legendre

    z_values, weights = roots_legendre(n_quad)
    x_values = (z_values + 1.0) / 2.0
    weights = weights / 2.0
    unnormalized = np.sin(np.pi * x_values) * np.exp(-((x_values - 0.5) / sigma) ** 2)
    normalization = 1.0 / float(np.dot(weights, unnormalized))
    values = normalization * unnormalized
    modes = np.arange(1, n_modes + 1, dtype=float)[None, :]
    basis = np.sqrt(2.0) * np.sin(np.pi * x_values[:, None] * modes)
    return (weights * values) @ basis, normalization


def solve_regime(
    regime: Regime,
    n_modes: int,
    n_steps: int,
    n_nodes: int,
    final_time: float,
    picard_tol: float = 5e-13,
    picard_max: int = 40,
) -> dict:
    from scipy.special import gamma

    time_step = final_time / n_steps
    modes = np.arange(1, n_modes + 1, dtype=float)
    mu = regime.nu * (np.pi * modes) ** regime.alpha + regime.tau

    normalization = math.nan
    if regime.initial == "fejer":
        u0 = fejer_delta_coeffs(n_modes)
    else:
        u0, normalization = gaussian_profile_coeffs(n_modes, regime.sigma)

    basis_nodes = sine_matrix(n_nodes, n_modes)
    projection = basis_nodes.T / (n_nodes + 1.0)

    def project_nonlinearity(coefficients: np.ndarray) -> np.ndarray:
        values = basis_nodes @ coefficients
        return projection @ np.sin(values)

    coefficients = np.empty((n_steps + 1, n_modes), dtype=float)
    rhs_history = np.empty((n_steps + 1, n_modes), dtype=float)
    coefficients[0] = u0
    rhs_history[0] = regime.lam * project_nonlinearity(u0) - mu * u0

    factor = time_step**regime.beta / gamma(regime.beta + 2.0)
    k_values = np.arange(1, n_steps + 1, dtype=float)
    interior_weights = (
        (k_values + 1.0) ** (regime.beta + 1.0)
        + (k_values - 1.0) ** (regime.beta + 1.0)
        - 2.0 * k_values ** (regime.beta + 1.0)
    )
    inverse_diagonal = 1.0 / (1.0 + factor * mu)

    max_picard_iterations = 0
    max_fixed_point_residual = 0.0
    for step in range(1, n_steps + 1):
        first_weight = (step - 1.0) ** (regime.beta + 1.0) - (
            step - 1.0 - regime.beta
        ) * step**regime.beta
        history = first_weight * rhs_history[0]
        if step > 1:
            history = history + interior_weights[: step - 1][::-1] @ rhs_history[1:step]
        explicit_rhs = u0 + factor * history

        current = coefficients[step - 1].copy()
        for iteration in range(1, picard_max + 1):
            updated = inverse_diagonal * (
                explicit_rhs + factor * regime.lam * project_nonlinearity(current)
            )
            error = float(np.linalg.norm(updated - current))
            scale = 1.0 + float(np.linalg.norm(updated))
            current = updated
            if error <= picard_tol * scale:
                break
        else:
            raise RuntimeError(f"Picard iteration failed for {regime.key} at step {step}")

        fixed_point = inverse_diagonal * (
            explicit_rhs + factor * regime.lam * project_nonlinearity(current)
        )
        residual = float(np.linalg.norm(fixed_point - current))
        max_fixed_point_residual = max(max_fixed_point_residual, residual)
        max_picard_iterations = max(max_picard_iterations, iteration)
        coefficients[step] = current
        rhs_history[step] = regime.lam * project_nonlinearity(current) - mu * current

    return {
        "U": coefficients,
        "h": time_step,
        "mu": mu,
        "u0": u0,
        "normalization": normalization,
        "max_picard_iterations": max_picard_iterations,
        "max_fixed_point_residual": max_fixed_point_residual,
        "n_modes": n_modes,
        "n_steps": n_steps,
        "n_nodes": n_nodes,
        "final_time": final_time,
    }


def evaluate_coefficients(coefficients: np.ndarray, x_values: np.ndarray) -> np.ndarray:
    coefficient_rows = np.atleast_2d(coefficients)
    n_modes = coefficient_rows.shape[-1]
    modes = np.arange(1, n_modes + 1, dtype=float)
    basis = np.sqrt(2.0) * np.sin(np.pi * x_values[:, None] * modes[None, :])
    return coefficient_rows @ basis.T


def cache_path(cache_dir: Path, regime: Regime, n_modes: int) -> Path:
    return cache_dir / f"solution_{regime.key}_N{n_modes}.npz"


def load_cached_solution(path: Path, regime: Regime) -> dict:
    with np.load(path) as data:
        alpha = float(data["alpha"])
        beta = float(data["beta"])
        if not (math.isclose(alpha, regime.alpha) and math.isclose(beta, regime.beta)):
            raise ValueError(f"Cached file {path} does not match {regime.key}")
        return {
            "U": np.array(data["U"], dtype=float),
            "h": float(data["h"]),
            "mu": np.array(data["mu"], dtype=float),
            "u0": np.array(data["u0"], dtype=float),
            "normalization": float(data.get("normalization", np.array(math.nan))),
            "max_picard_iterations": int(data.get("max_picard_iterations", np.array(0))),
            "max_fixed_point_residual": float(
                data.get("max_fixed_point_residual", np.array(math.nan))
            ),
            "n_modes": int(data["n_modes"]),
            "n_steps": int(data["n_steps"]),
            "n_nodes": int(data["n_nodes"]),
            "final_time": float(data["final_time"]),
        }


def save_cached_solution(path: Path, regime: Regime, solution: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        U=solution["U"],
        h=solution["h"],
        mu=solution["mu"],
        u0=solution["u0"],
        alpha=regime.alpha,
        beta=regime.beta,
        nu=regime.nu,
        tau=regime.tau,
        lam=regime.lam,
        n_modes=solution["n_modes"],
        n_steps=solution["n_steps"],
        n_nodes=solution["n_nodes"],
        final_time=solution["final_time"],
        normalization=solution["normalization"],
        max_picard_iterations=solution["max_picard_iterations"],
        max_fixed_point_residual=solution["max_fixed_point_residual"],
    )


def get_solution(args: argparse.Namespace, cache_dir: Path, regime: Regime) -> dict:
    path = cache_path(cache_dir, regime, args.n_modes)
    if path.exists() and not args.force_recompute:
        print(f"Loading cached {regime.key}: {path}")
        return load_cached_solution(path, regime)

    print(
        f"Computing {regime.key}: N={args.n_modes}, "
        f"M={args.n_steps}, J={args.n_nodes}"
    )
    solution = solve_regime(
        regime,
        n_modes=args.n_modes,
        n_steps=args.n_steps,
        n_nodes=args.n_nodes,
        final_time=args.final_time,
    )
    save_cached_solution(path, regime, solution)
    return solution


def plot_panel(
    regime: Regime,
    solution: dict,
    output_path: Path,
    n_plot_points: int,
    slice_rows: list[dict],
) -> None:
    x_values = np.linspace(0.0, 1.0, n_plot_points)
    fig, ax = plt.subplots(figsize=(6.32, 4.51))

    y_min = math.inf
    y_max = -math.inf
    for time in SLICE_TIMES:
        time_index = int(round(time / solution["h"]))
        values = evaluate_coefficients(solution["U"][time_index], x_values)[0]
        spec = LINE_SPECS[time]
        ax.plot(
            x_values,
            values,
            color=spec["color"],
            linestyle=spec["linestyle"],
            marker=spec["marker"],
            label=rf"$t={time:.2f}$",
        )
        y_min = min(y_min, float(values.min()))
        y_max = max(y_max, float(values.max()))
        for x_value, value in zip(x_values, values):
            slice_rows.append(
                {
                    "figure": regime.figure,
                    "regime": regime.key,
                    "time": time,
                    "x": float(x_value),
                    "u": float(value),
                }
            )

    padding = 0.05 * max(y_max - y_min, 1.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(y_min - padding, y_max + padding)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$u(x,t)$")
    ax.grid(True, linestyle="-", linewidth=0.75, alpha=0.35)
    ax.tick_params(direction="in", top=True, right=True, width=1.6, length=4.5)
    fig.tight_layout(pad=0.35)
    fig.savefig(output_path, format="pdf")
    plt.close(fig)


def write_legend(output_path: Path) -> None:
    handles = [
        Line2D(
            [0],
            [0],
            color=LINE_SPECS[time]["color"],
            linestyle=LINE_SPECS[time]["linestyle"],
            linewidth=2.2,
            label=rf"$t={time:.2f}$",
        )
        for time in SLICE_TIMES
    ]
    fig, ax = plt.subplots(figsize=(5.05, 0.28))
    ax.axis("off")
    ax.legend(
        handles=handles,
        loc="center",
        ncol=4,
        frameon=False,
        fontsize=10,
        handlelength=3.1,
        columnspacing=1.65,
        handletextpad=0.45,
        borderaxespad=0.0,
    )
    fig.savefig(output_path, format="pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def write_slices_csv(output_path: Path, rows: list[dict]) -> None:
    with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["figure", "regime", "time", "x", "u"])
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(output_path: Path, args: argparse.Namespace) -> None:
    manifest = {
        "description": "Two-dimensional Figure 1 panels only; no 3D surfaces.",
        "source_relation": "Adapted from the recalculated Figure 2 code: panels 2b, 2d, 2h, and 2k.",
        "domain": [0.0, 1.0],
        "slice_times": list(SLICE_TIMES),
        "line_styles": {f"{time:.2f}": spec for time, spec in LINE_SPECS.items()},
        "numerics": {
            "n_modes": args.n_modes,
            "n_steps": args.n_steps,
            "n_nodes": args.n_nodes,
            "final_time": args.final_time,
            "nonlinearity": "sin(u)",
            "higher_initial_traces": 0,
            "scheme": "implicit piecewise-linear product integration",
        },
        "regimes": [asdict(regime) for regime in REGIMES],
        "outputs": [
            "Figure_1_legend.pdf",
            "Figure_1a.pdf",
            "Figure_1b.pdf",
            "Figure_1c.pdf",
            "Figure_1d.pdf",
            "figure1_slices.csv",
        ],
    }
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate Figure 1 PDF panels.")
    parser.add_argument("--output", type=Path, default=script_dir / "output")
    parser.add_argument("--cache-dir", type=Path, default=script_dir / "input_solutions")
    parser.add_argument("--force-recompute", action="store_true")
    parser.add_argument("--n-modes", type=int, default=24)
    parser.add_argument("--n-steps", type=int, default=2400)
    parser.add_argument("--n-nodes", type=int, default=768)
    parser.add_argument("--final-time", type=float, default=1.5)
    parser.add_argument("--n-plot-points", type=int, default=1201)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_matplotlib()

    output_dir = args.output.resolve()
    cache_dir = args.cache_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    slice_rows: list[dict] = []
    write_legend(output_dir / "Figure_1_legend.pdf")
    for regime in REGIMES:
        solution = get_solution(args, cache_dir, regime)
        plot_panel(
            regime,
            solution,
            output_dir / f"{regime.figure}.pdf",
            args.n_plot_points,
            slice_rows,
        )

    write_slices_csv(output_dir / "figure1_slices.csv", slice_rows)
    write_manifest(output_dir / "figure1_manifest.json", args)
    print(f"Done: {output_dir}")


if __name__ == "__main__":
    main()
