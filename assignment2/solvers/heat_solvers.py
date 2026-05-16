#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Heat Equation Solver Adapters.

Provides:
  - heat_fe: Forward Euler (explicit)
  - heat_be: Backward Euler (implicit)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as la
from utils import SparseMatrices as spm
from utils.time_step_experiments import SolverAdapter


ALPHA = 5.0
DOMAIN = (0.0, 4.0, 0.0, 4.0)


def heat_fe_solver(a, b, c, d, h, dt, tf, **kwargs):
    hx = hy = h
    Nx = int((b - a) / hx)
    Ny = int((d - c) / hy)
    x, y = h * np.mgrid[0:Nx+1, 0:Ny+1]
    L = spm.Laplace2dmatrix(a, b, c, d, hx, hy)

    u0 = np.exp(-ALPHA * (x - 2)**2 - ALPHA * (y - 2)**2)
    u = np.reshape(u0[1:Nx, 1:Ny], (Nx - 1) * (Ny - 1), order='F')

    Nt = int(tf / dt)
    t_points = np.linspace(0, Nt * dt, Nt + 1)
    u_history = []

    u_prev = u.copy()
    for _ in range(1, Nt + 2):
        u = u_prev + dt * (-L * u_prev)
        u_prev = u

    u_final_2d = np.reshape(u, (Ny - 1, Nx - 1), order='F')
    return u_final_2d, t_points, u_history


def heat_be_solver(a, b, c, d, h, dt, tf, **kwargs):
    hx = hy = h
    Nx = int((b - a) / hx)
    Ny = int((d - c) / hy)
    x, y = h * np.mgrid[0:Nx+1, 0:Ny+1]
    L = spm.Laplace2dmatrix(a, b, c, d, hx, hy)
    I = sp.eye((Nx - 1) * (Ny - 1))
    A = I + L * dt

    u0 = np.exp(-ALPHA * (x - 2)**2 - ALPHA * (y - 2)**2)
    u = np.reshape(u0[1:Nx, 1:Ny], (Nx - 1) * (Ny - 1), order='F')

    Nt = int(tf / dt)
    t_points = np.linspace(0, Nt * dt, Nt + 1)
    u_history = []

    u_prev = u.copy()
    for _ in range(1, Nt + 2):
        u = la.spsolve(A, u_prev)
        u_prev = u

    u_final_2d = np.reshape(u, (Ny - 1, Nx - 1), order='F')
    return u_final_2d, t_points, u_history


def heat_stability_fe(h):
    return h**2 / 4


def heat_stability_be(h):
    return 1.0


HEAT_FE_ADAPTER = SolverAdapter(
    name="heat_fe",
    domain=DOMAIN,
    solver=heat_fe_solver,
    stability_criterion=heat_stability_fe,
    description="Heat equation, Forward Euler (explicit), stability: dt <= h²/4",
)

HEAT_BE_ADAPTER = SolverAdapter(
    name="heat_be",
    domain=DOMAIN,
    solver=heat_be_solver,
    stability_criterion=heat_stability_be,
    description="Heat equation, Backward Euler (implicit), unconditionally stable",
)
