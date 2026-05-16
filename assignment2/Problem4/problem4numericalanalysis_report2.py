# -*- coding: utf-8 -*-
"""
Problem 4 - Wave Equation.

Demonstration: runs time step convergence experiment using
explicit central difference method with the unified framework.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from assignment2.solvers.wave_solvers import WAVE_EXPLICIT_ADAPTER
from utils.time_step_experiments import run_experiment


def main():
    output_dir = "assignment2/Problem4/results"

    print("=" * 80)
    print("Problem 4 - Wave Equation: Time Step Convergence Study")
    print("=" * 80)

    h_list = [0.2, 0.1]
    dt_ratios = [1.5, 1.0, 0.75, 0.5]
    tf = 2.0

    print("\n--- Explicit Central Difference ---")
    run_experiment(
        adapter=WAVE_EXPLICIT_ADAPTER,
        h_list=h_list,
        dt_ratios=dt_ratios,
        tf=tf,
        output_dir=output_dir,
        method="Explicit Central Difference",
    )

    print("\n" + "=" * 80)
    print(f"Results saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
