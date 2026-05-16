#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Time Step Experiment Framework for PDE solvers.

Solver Adapter Pattern:
- Each PDE registers a solver adapter with the registry
- A single CLI runner executes experiments for any registered solver
- All configuration via command line parameters (no hand-editing of scripts)
"""

import numpy as np
import time
import os
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Callable, Optional, List, Dict, Any, Tuple

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

    def tabulate(rows, headers=None, tablefmt="grid"):
        if headers:
            all_rows = [headers] + rows
        else:
            all_rows = rows
        
        col_widths = [max(len(str(cell)) for cell in col) for col in zip(*all_rows)]
        lines = []
        
        def make_sep(char="-"):
            return "+" + "+".join(char * (w + 2) for w in col_widths) + "+"
        
        def format_row(row):
            return "|" + "|".join(f" {str(cell):<{w}} " for cell, w in zip(row, col_widths)) + "|"
        
        if tablefmt == "grid":
            lines.append(make_sep("-"))
        lines.append(format_row(all_rows[0]))
        if headers and tablefmt == "grid":
            lines.append(make_sep("="))
        
        for row in all_rows[1:]:
            lines.append(format_row(row))
            if tablefmt == "grid":
                lines.append(make_sep("-"))
        
        return "\n".join(lines)


@dataclass
class ExperimentConfig:
    name: str
    a: float
    b: float
    c: float
    d: float
    h_list: List[float]
    dt_ratios: List[float]
    tf: float
    stability_criterion: Callable[[float], float]
    exact_solution: Optional[Callable[[np.ndarray, np.ndarray, float], np.ndarray]] = None


@dataclass
class ExperimentResult:
    h: float
    dt: float
    Nt: int
    error: float
    stable: bool
    cpu_time: float
    method: str
    dt_stability_limit: float


@dataclass
class ConvergenceResult:
    config: ExperimentConfig
    results: List[ExperimentResult] = field(default_factory=list)

    def add_result(self, result: ExperimentResult):
        self.results.append(result)


@dataclass
class SolverAdapter:
    """
    Adapter that encapsulates all PDE-specific logic.
    
    Each PDE implements and registers one or more solver adapters.
    """
    name: str
    domain: Tuple[float, float, float, float]
    solver: Callable
    stability_criterion: Callable[[float], float]
    exact_solution: Optional[Callable] = None
    description: str = ""

    def get_domain(self):
        return self.domain

    def solve(self, a, b, c, d, h, dt, tf, **kwargs):
        return self.solver(a, b, c, d, h, dt, tf, **kwargs)


class TimeStepExperiment:
    def __init__(
        self,
        config: ExperimentConfig,
        solver: Callable,
        solver_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self.config = config
        self.solver = solver
        self.solver_kwargs = solver_kwargs or {}
        self.convergence_result = ConvergenceResult(config=config)

    def _compute_reference_solution(self, h: float, dt: float) -> Optional[np.ndarray]:
        if self.config.exact_solution is not None:
            Nx = int((self.config.b - self.config.a) / h)
            Ny = int((self.config.d - self.config.c) / h)
            x, y = h * np.mgrid[0 : Nx + 1, 0 : Ny + 1]
            return self.config.exact_solution(x, y, self.config.tf)
        return None

    def _check_stability(self, h: float, dt: float) -> tuple[bool, float]:
        dt_limit = self.config.stability_criterion(h)
        return dt <= dt_limit, dt_limit

    def _compute_error(self, u_num: np.ndarray, h: float) -> float:
        u_ref = self._compute_reference_solution(h, 0.0)
        if u_ref is None:
            return float("nan")

        if u_ref.shape != u_num.shape:
            if u_ref.shape[0] == u_num.shape[0] + 2 and u_ref.shape[1] == u_num.shape[1] + 2:
                u_ref_inner = u_ref[1:-1, 1:-1]
            else:
                return float("nan")
        else:
            u_ref_inner = u_ref

        return float(np.sqrt(np.sum((u_num - u_ref_inner) ** 2) * h * h))

    def run_single(self, h: float, dt: float, method: str = "default") -> ExperimentResult:
        stable, dt_limit = self._check_stability(h, dt)

        start_time = time.time()
        try:
            u_final, t_points, u_history = self.solver(
                self.config.a, self.config.b, self.config.c, self.config.d,
                h, dt, self.config.tf, **self.solver_kwargs
            )
            cpu_time = time.time() - start_time

            Nt = int(self.config.tf / dt)

            if isinstance(u_final, np.ndarray) and u_final.ndim == 1:
                Nx = int((self.config.b - self.config.a) / h)
                Ny = int((self.config.d - self.config.c) / h)
                u_final_2d = np.reshape(u_final, (Ny - 1, Nx - 1), order='F')
            else:
                u_final_2d = u_final

            error = self._compute_error(u_final_2d, h)

        except Exception as e:
            cpu_time = time.time() - start_time
            Nt = int(self.config.tf / dt)
            error = float("inf")
            stable = False
            print(f"  Warning: Experiment failed for h={h}, dt={dt}: {e}")

        return ExperimentResult(
            h=h, dt=dt, Nt=Nt, error=error, stable=stable,
            cpu_time=cpu_time, method=method, dt_stability_limit=dt_limit,
        )

    def run_convergence_study(self, method: str = "default") -> ConvergenceResult:
        print(f"\n{'='*60}")
        print(f"Running convergence study: {self.config.name}")
        print(f"{'='*60}")

        for h in self.config.h_list:
            dt_base = self.config.stability_criterion(h)
            print(f"\n  Spatial step h = {h:.6f}")
            print(f"  Stability limit dt_max = {dt_base:.6f}")

            for ratio in self.config.dt_ratios:
                dt = ratio * dt_base
                print(f"    Running dt = {dt:.6f} (ratio={ratio:.3f})... ", end="", flush=True)

                result = self.run_single(h, dt, method)
                status = "✓" if result.stable else "✗"
                err_str = f"{result.error:.6e}" if np.isfinite(result.error) else "N/A"
                print(f"done {status} | error={err_str} | time={result.cpu_time:.4f}s")

                self.convergence_result.add_result(result)

        return self.convergence_result


def plot_convergence(
    convergence_result: ConvergenceResult, save_path: Optional[str] = None, show: bool = False,
) -> None:
    results = convergence_result.results
    config = convergence_result.config

    if len(results) == 0:
        print("No results to plot.")
        return

    h_values = sorted(set(r.h for r in results))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for h in h_values:
        subset = [r for r in results if r.h == h and np.isfinite(r.error)]
        if len(subset) < 2:
            continue
        subset.sort(key=lambda r: r.dt)

        dts = [r.dt for r in subset]
        errors = [r.error for r in subset]
        stable = [r.stable for r in subset]

        stable_idx = [i for i, s in enumerate(stable) if s]
        unstable_idx = [i for i, s in enumerate(stable) if not s]

        if stable_idx:
            axes[0].loglog(
                [dts[i] for i in stable_idx], [errors[i] for i in stable_idx],
                "o-", label=f"h={h:.4f} (stable)",
                linewidth=2, markersize=8,
            )
        if unstable_idx:
            axes[0].loglog(
                [dts[i] for i in unstable_idx], [errors[i] for i in unstable_idx],
                "x--", label=f"h={h:.4f} (unstable)",
                linewidth=2, markersize=8, alpha=0.7,
            )

    axes[0].set_xlabel("Time step dt")
    axes[0].set_ylabel("L2 Error")
    axes[0].set_title(f"Error vs Time Step - {config.name}")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)

    for h in h_values:
        subset = [r for r in results if r.h == h and np.isfinite(r.error) and r.stable]
        if len(subset) < 2:
            continue
        subset.sort(key=lambda r: r.dt)

        dts = [r.dt for r in subset]
        errors = [r.error for r in subset]

        if len(errors) >= 2:
            rates = []
            for i in range(1, len(errors)):
                if errors[i] > 0 and errors[i-1] > 0 and dts[i] > 0 and dts[i-1] > 0:
                    rate = np.log(errors[i-1] / errors[i]) / np.log(dts[i-1] / dts[i])
                    rates.append(rate)
            if rates:
                avg_rate = np.mean(rates)
                axes[1].plot(
                    dts[1:], rates, "o-",
                    label=f"h={h:.4f} (avg={avg_rate:.2f})",
                    linewidth=2, markersize=8,
                )

    axes[1].axhline(y=1.0, color="r", linestyle="--", alpha=0.5, label="O(dt)")
    axes[1].axhline(y=2.0, color="g", linestyle="--", alpha=0.5, label="O(dt²)")
    axes[1].set_xlabel("Time step dt")
    axes[1].set_ylabel("Convergence Rate")
    axes[1].set_title(f"Time Convergence Rate - {config.name}")
    axes[1].set_xscale("log")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)

    for h in h_values:
        subset = [r for r in results if r.h == h and np.isfinite(r.error) and r.stable]
        if len(subset) < 2:
            continue
        subset.sort(key=lambda r: r.cpu_time)

        times = [r.cpu_time for r in subset]
        errors = [r.error for r in subset]

        axes[2].loglog(
            times, errors, "o-", label=f"h={h:.4f}",
            linewidth=2, markersize=8,
        )

    axes[2].set_xlabel("CPU Time (seconds)")
    axes[2].set_ylabel("L2 Error")
    axes[2].set_title(f"Error vs CPU Time - {config.name}")
    axes[2].grid(True, which="both", alpha=0.3)
    axes[2].legend(fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"\nPlot saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()


def print_results_table(convergence_result: ConvergenceResult, tablefmt: str = "grid") -> None:
    results = convergence_result.results
    config = convergence_result.config

    if len(results) == 0:
        print("No results to display.")
        return

    headers = ["h", "dt", "Nt", "dt_max", "Stable", "L2 Error", "CPU Time (s)", "dt/dt_max"]
    rows = []
    for r in sorted(results, key=lambda x: (x.h, x.dt)):
        ratio = r.dt / r.dt_stability_limit if r.dt_stability_limit > 0 else float("inf")
        rows.append([
            f"{r.h:.6f}", f"{r.dt:.6f}", f"{r.Nt}",
            f"{r.dt_stability_limit:.6f}",
            "✓" if r.stable else "✗",
            f"{r.error:.6e}" if np.isfinite(r.error) else "N/A",
            f"{r.cpu_time:.4f}", f"{ratio:.3f}",
        ])

    print(f"\n{'='*80}")
    print(f"Experiment Results: {config.name}")
    print(f"Domain: [{config.a}, {config.b}] x [{config.c}, {config.d}]")
    print(f"Final time: tf = {config.tf}")
    print(f"{'='*80}")
    print(tabulate(rows, headers=headers, tablefmt=tablefmt))
    print()


def save_results_csv(convergence_result: ConvergenceResult, output_path: str) -> None:
    """Save experiment results to CSV file."""
    results = convergence_result.results
    config = convergence_result.config

    if len(results) == 0:
        return

    headers = [
        "h", "dt", "Nt", "dt_max", "stable", "l2_error", "cpu_time", "dt_dt_max_ratio"
    ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", newline="") as f:
        f.write(",".join(headers) + "\n")
        for r in sorted(results, key=lambda x: (x.h, x.dt)):
            ratio = r.dt / r.dt_stability_limit if r.dt_stability_limit > 0 else float("inf")
            row = [
                f"{r.h:.6f}",
                f"{r.dt:.6f}",
                f"{r.Nt}",
                f"{r.dt_stability_limit:.6f}",
                "1" if r.stable else "0",
                f"{r.error:.10e}" if np.isfinite(r.error) else "",
                f"{r.cpu_time:.6f}",
                f"{ratio:.6f}",
            ]
            f.write(",".join(row) + "\n")

    print(f"CSV results saved to: {output_path}")


def save_results_markdown(convergence_result: ConvergenceResult, output_path: str) -> None:
    """Save experiment results to Markdown table."""
    results = convergence_result.results
    config = convergence_result.config

    if len(results) == 0:
        return

    headers = [
        "h", "dt", "Nt", "dt_max", "Stable", "L2 Error", "CPU Time (s)", "dt/dt_max"
    ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines = []
    lines.append(f"# Experiment Results: {config.name}")
    lines.append("")
    lines.append(f"- **Domain**: [{config.a}, {config.b}] x [{config.c}, {config.d}]")
    lines.append(f"- **Final time**: tf = {config.tf}")
    lines.append(f"- **Spatial steps**: {config.h_list}")
    lines.append(f"- **Time step ratios**: {config.dt_ratios}")
    lines.append("")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")

    for r in sorted(results, key=lambda x: (x.h, x.dt)):
        ratio = r.dt / r.dt_stability_limit if r.dt_stability_limit > 0 else float("inf")
        err_str = f"{r.error:.6e}" if np.isfinite(r.error) else "N/A"
        row = [
            f"{r.h:.6f}",
            f"{r.dt:.6f}",
            f"{r.Nt}",
            f"{r.dt_stability_limit:.6f}",
            "✓" if r.stable else "✗",
            err_str,
            f"{r.cpu_time:.4f}",
            f"{ratio:.3f}",
        ]
        lines.append("| " + " | ".join(row) + " |")

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Markdown results saved to: {output_path}")


def save_run_params(
    adapter: SolverAdapter,
    h_list: List[float],
    dt_ratios: List[float],
    tf: float,
    output_path: str,
) -> None:
    """Save run parameters as JSON snapshot."""
    import json
    from datetime import datetime

    params = {
        "timestamp": datetime.now().isoformat(),
        "solver": {
            "name": adapter.name,
            "description": adapter.description,
            "domain": list(adapter.domain),
        },
        "experiment": {
            "h_list": h_list,
            "dt_ratios": dt_ratios,
            "tf": tf,
        },
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(params, f, indent=2)

    print(f"Run parameters saved to: {output_path}")


def run_experiment(
    adapter: SolverAdapter,
    h_list: List[float],
    dt_ratios: List[float],
    tf: float,
    output_dir: str = ".",
    method: str = "default",
    show_plots: bool = False,
    save_results: bool = True,
) -> ConvergenceResult:
    """
    High-level function to run a complete time step experiment using a SolverAdapter.
    
    Parameters
    ----------
    adapter : SolverAdapter
        The solver adapter for the PDE
    h_list : List[float]
        List of spatial step sizes
    dt_ratios : List[float]
        List of dt/dt_stable ratios
    tf : float
        Final integration time
    output_dir : str
        Directory to save output plots
    method : str
        Method name for display
    show_plots : bool
        Whether to display plots
    save_results : bool
        Whether to save CSV, Markdown, and parameter files
    
    Returns
    -------
    ConvergenceResult
        All experiment results
    """
    a, b, c, d = adapter.get_domain()

    config = ExperimentConfig(
        name=adapter.name,
        a=a, b=b, c=c, d=d,
        h_list=h_list,
        dt_ratios=dt_ratios,
        tf=tf,
        stability_criterion=adapter.stability_criterion,
        exact_solution=adapter.exact_solution,
    )

    experiment = TimeStepExperiment(
        config=config,
        solver=adapter.solve,
    )

    convergence_result = experiment.run_convergence_study(method=method)
    print_results_table(convergence_result)

    os.makedirs(output_dir, exist_ok=True)
    base_name = adapter.name.replace(" ", "_")

    plot_path = os.path.join(output_dir, f"{base_name}_convergence.png")
    plot_convergence(convergence_result, save_path=plot_path, show=show_plots)

    if save_results:
        csv_path = os.path.join(output_dir, f"{base_name}_results.csv")
        md_path = os.path.join(output_dir, f"{base_name}_results.md")
        params_path = os.path.join(output_dir, f"{base_name}_params.json")

        save_results_csv(convergence_result, csv_path)
        save_results_markdown(convergence_result, md_path)
        save_run_params(adapter, h_list, dt_ratios, tf, params_path)

    return convergence_result


def build_arg_parser(adapters: Dict[str, SolverAdapter]) -> argparse.ArgumentParser:
    """Build the command line argument parser."""
    solver_list = "\n".join([f"  {name:20s} - {a.description}" for name, a in adapters.items()])
    parser = argparse.ArgumentParser(
        description="Unified Time Step Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available solvers (--solver):
{solver_list}

Examples:
  # Run heat equation with Forward Euler
  python run_time_step_experiments.py --solver heat_fe --h-list 0.2 0.1 --dt-ratios 1.0 0.5 --tf 0.15

  # Run all solvers
  python run_time_step_experiments.py --solver all --h-list 0.2 0.1 --dt-ratios 1.0 0.5 --tf 0.15
        """,
    )
    parser.add_argument(
        "--solver",
        type=str,
        default="all",
        help="Solver name (use 'list' to see all, 'all' for all)",
    )
    parser.add_argument(
        "--h-list",
        type=float,
        nargs="+",
        default=[0.2, 0.1],
        help="List of spatial step sizes",
    )
    parser.add_argument(
        "--dt-ratios",
        type=float,
        nargs="+",
        default=[2.0, 1.0, 0.5, 0.25],
        help="List of dt/dt_stable ratios",
    )
    parser.add_argument(
        "--tf",
        type=float,
        default=0.15,
        help="Final integration time",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for plots and results",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display plots interactively",
    )
    return parser


def run_cli(adapters: Dict[str, SolverAdapter], argv: Optional[List[str]] = None) -> Dict[str, ConvergenceResult]:
    """
    Run experiments from command line arguments.
    
    Parameters
    ----------
    adapters : Dict[str, SolverAdapter]
        Dictionary of solver_name -> SolverAdapter
    argv : Optional[List[str]]
        Command line arguments (uses sys.argv if None)
    
    Returns
    -------
    Dict[str, ConvergenceResult]
        Dictionary of solver_name -> ConvergenceResult
    """
    parser = build_arg_parser(adapters)
    args = parser.parse_args(argv)

    if args.solver == "list":
        print("Available solvers:")
        for name, adapter in adapters.items():
            print(f"  {name:20s} - {adapter.description}")
        return {}

    if args.solver == "all":
        solver_names = sorted(adapters.keys())
    else:
        solver_names = [args.solver]

    results = {}
    for name in solver_names:
        adapter = adapters.get(name)
        if adapter is None:
            print(f"Error: Solver '{name}' not found. Use 'list' to see available solvers.")
            continue

        print(f"\n{'#'*80}")
        print(f"Running: {name}")
        print(f"{'#'*80}")
        print(f"  Description: {adapter.description}")
        print(f"  Domain: [{adapter.domain[0]}, {adapter.domain[1]}] x [{adapter.domain[2]}, {adapter.domain[3]}]")
        print(f"  h_list: {args.h_list}")
        print(f"  dt_ratios: {args.dt_ratios}")
        print(f"  tf: {args.tf}")
        print(f"  output_dir: {args.output_dir}")
        print(f"{'#'*80}")

        try:
            result = run_experiment(
                adapter=adapter,
                h_list=args.h_list,
                dt_ratios=args.dt_ratios,
                tf=args.tf,
                output_dir=args.output_dir,
                method=name,
                show_plots=args.show_plots,
            )
            results[name] = result
        except Exception as e:
            print(f"Error running solver '{name}': {e}")
            import traceback
            traceback.print_exc()

    return results
