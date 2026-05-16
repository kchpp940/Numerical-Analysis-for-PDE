# -*- coding: utf-8 -*-
"""
Problem 5 - Fisher Equation.

Demonstration: runs time step convergence experiments for
Forward Euler and Newton-Raphson methods using the unified framework.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from assignment2.solvers.fisher_solvers import FISHER_FE_ADAPTER, FISHER_NEWTON_ADAPTER
from utils.time_step_experiments import run_experiment


def main():
    output_dir = "assignment2/Problem5/results"

    print("=" * 80)
    print("Problem 5 - Fisher Equation: Time Step Convergence Study")
    print("=" * 80)

    h_list = [0.2]
    dt_ratios = [1.5, 1.0, 0.75, 0.5]
    tf = 5.0

    print("\n--- Part 1: Forward Euler ---")
    run_experiment(
        adapter=FISHER_FE_ADAPTER,
        h_list=h_list,
        dt_ratios=dt_ratios,
        tf=tf,
        output_dir=output_dir,
        method="Forward Euler",
    )

    print("\n--- Part 2: Newton-Raphson (implicit) ---")
    run_experiment(
        adapter=FISHER_NEWTON_ADAPTER,
        h_list=h_list,
        dt_ratios=[5.0, 2.0, 1.0, 0.5],
        tf=tf,
        output_dir=output_dir,
        method="Newton-Raphson",
    )

    print("\n" + "=" * 80)
    print(f"Results saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
