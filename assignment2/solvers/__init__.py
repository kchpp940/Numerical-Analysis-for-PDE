"""
Solver Adapters for Assignment 2 PDEs.

Exports all solver adapters as module-level constants.
"""

from .heat_solvers import HEAT_FE_ADAPTER, HEAT_BE_ADAPTER
from .wave_solvers import WAVE_EXPLICIT_ADAPTER
from .fisher_solvers import FISHER_FE_ADAPTER, FISHER_NEWTON_ADAPTER


ALL_ADAPTERS = [
    HEAT_FE_ADAPTER,
    HEAT_BE_ADAPTER,
    WAVE_EXPLICIT_ADAPTER,
    FISHER_FE_ADAPTER,
    FISHER_NEWTON_ADAPTER,
]


def get_all_adapters():
    return {a.name: a for a in ALL_ADAPTERS}


def get_adapter(name):
    return get_all_adapters().get(name)
