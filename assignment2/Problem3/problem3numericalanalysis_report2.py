# -*- coding: utf-8 -*-
"""
Problem 3 - Heat Equation.

Demonstration: runs time step convergence experiments for
Forward Euler and Backward Euler methods using the unified framework.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from assignment2.solvers.heat_solvers import HEAT_FE_ADAPTER, HEAT_BE_ADAPTER
from utils.time_step_experiments import run_experiment


def main():
    output_dir = "assignment2/Problem3/results"

    print("=" * 80)
    print("Problem 3 - Heat Equation: Time Step Convergence Study")
    print("=" * 80)

    h_list = [0.2, 0.1]
    dt_ratios = [2.0, 1.0, 0.5, 0.25]
    tf = 0.15

    print("\n--- Part 1: Forward Euler (explicit) ---")
    run_experiment(
        adapter=HEAT_FE_ADAPTER,
        h_list=h_list,
        dt_ratios=dt_ratios,
        tf=tf,
        output_dir=output_dir,
        method="Forward Euler",
    )

    print("\n--- Part 2: Backward Euler (implicit) ---")
    run_experiment(
        adapter=HEAT_BE_ADAPTER,
        h_list=h_list,
        dt_ratios=[5.0, 2.0, 1.0, 0.5],
        tf=tf,
        output_dir=output_dir,
        method="Backward Euler",
    )

    print("\n" + "=" * 80)
    print(f"Results saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
