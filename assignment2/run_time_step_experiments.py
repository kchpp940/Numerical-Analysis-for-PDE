#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified CLI entry point for all time step experiments.

All solver adapters are explicitly imported (no implicit registration).
Configuration fully via command line arguments.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from assignment2.solvers import (
    HEAT_FE_ADAPTER, HEAT_BE_ADAPTER,
    WAVE_EXPLICIT_ADAPTER,
    FISHER_FE_ADAPTER, FISHER_NEWTON_ADAPTER,
)
from utils.time_step_experiments import run_cli


ALL_ADAPTERS = {
    "heat_fe": HEAT_FE_ADAPTER,
    "heat_be": HEAT_BE_ADAPTER,
    "wave_explicit": WAVE_EXPLICIT_ADAPTER,
    "fisher_fe": FISHER_FE_ADAPTER,
    "fisher_newton": FISHER_NEWTON_ADAPTER,
}


if __name__ == "__main__":
    run_cli(ALL_ADAPTERS)
