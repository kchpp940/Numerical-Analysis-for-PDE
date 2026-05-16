#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fisher Equation Solver Adapters.

Provides:
  - fisher_fe: Forward Euler
  - fisher_newton: Newton-Raphson (implicit)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as la
from utils import SparseMatrices as spm
from utils.time_step_experiments import SolverAdapter


ALPHA = 1.0
DOMAIN = (0.0, 16.0, 0.0, 8.0)
NR_TOL = 1e-3


def _k_function(x, y, alpha=ALPHA):
    condition = (
        (x >= 1 and x <= 2 and y >= 1 and y <= 2)
        or (x >= 1 and x <= 3 and y >= 3 and y <= 5)
        or (x >= 4 and x <= 7 and y >= 4 and y <= 7)
        or (x >= 9 and x <= 12 and y >= 4 and y <= 6)
        or (x >= 13 and x <= 15 and y >= 1 and y <= 3)
    )
    return alpha if condition else 0.0


def _build_k_vec(Nx, Ny, hx, hy):
    k_vec = []
    for j in range(1, Ny):
        for i in range(1, Nx):
            k_val = _k_function(i * hx, j * hy, ALPHA)
            k_vec.append(k_val)
    return np.array(k_vec)


def fisher_fe_solver(a, b, c, d, h, dt, tf, **kwargs):
    hx = hy = h
    Nx = int((b - a) / hx)
    Ny = int((d - c) / hy)
    x, y = h * np.mgrid[0:Nx+1, 0:Ny+1]
    L = spm.Laplace2dmatrix(a, b, c, d, hx, hy)

    k_vec = _build_k_vec(Nx, Ny, hx, hy)

    u0 = np.exp(-2 * (x - 1.5)**2 - 2 * (y - 1.5)**2)
    u = np.array(np.reshape(u0[1:Nx, 1:Ny], (Nx - 1) * (Ny - 1), order='F'))

    Nt = int(tf / dt)
    t_points = np.linspace(0, Nt * dt, Nt + 1)
    u_history = []

    u_prev = u.copy()
    ones = np.ones((Nx - 1) * (Ny - 1))

    for _ in t_points[1:]:
        u = u_prev + dt * (-L * u_prev + k_vec * u_prev * (ones - u_prev))
        u_prev = u

    u_final_2d = np.reshape(u, (Ny - 1, Nx - 1), order='F')
    return u_final_2d, t_points, u_history


def fisher_newton_solver(a, b, c, d, h, dt, tf, tol=NR_TOL, **kwargs):
    """
    Fisher equation solver using Newton-Raphson (implicit).

    Solves: u^(n+1) - u^n - dt * (L u^(n+1) + k u^(n+1) (1 - u^(n+1))) = 0
    """
    hx = hy = h
    Nx = int((b - a) / hx)
    Ny = int((d - c) / hy)
    x, y = h * np.mgrid[0:Nx+1, 0:Ny+1]
    L = spm.Laplace2dmatrix(a, b, c, d, hx, hy)

    k_vec = _build_k_vec(Nx, Ny, hx, hy)
    k_diag = sp.diags([k_vec], [0], shape=[(Ny-1)*(Nx-1), (Ny-1)*(Nx-1)])
    I = sp.eye((Nx - 1) * (Ny - 1))

    u0 = np.exp(-2 * (x - 1.5)**2 - 2 * (y - 1.5)**2)
    u = np.array(np.reshape(u0[1:Nx, 1:Ny], (Nx - 1) * (Ny - 1), order='F'))

    Nt = int(tf / dt)
    t_points = np.linspace(0, Nt * dt, Nt + 1)
    u_history = []

    u_prev = u.copy()
    ones = np.ones_like(u_prev)

    for _ in t_points[1:]:
        ui = u_prev.copy()
        while True:
            f = -L * ui + k_vec * ui * (ones - ui)
            u_diag = sp.diags([ui], [0], shape=[(Ny-1)*(Nx-1), (Ny-1)*(Nx-1)])
            J = I - dt * (-L + k_diag - 2 * u_diag)
            residual = ui - u_prev - dt * f
            if np.linalg.norm(residual) < tol:
                break
            delta = la.spsolve(J, residual)
            ui = ui - delta
        u_prev = ui

    u_final_2d = np.reshape(u_prev, (Ny - 1, Nx - 1), order='F')
    return u_final_2d, t_points, u_history


def fisher_stability_fe(h):
    return 0.99 * h**2 / 4


def fisher_stability_newton(h):
    return 1.0


FISHER_FE_ADAPTER = SolverAdapter(
    name="fisher_fe",
    domain=DOMAIN,
    solver=fisher_fe_solver,
    stability_criterion=fisher_stability_fe,
    description="Fisher equation, Forward Euler, stability: dt <= 0.99 * h²/4",
)

FISHER_NEWTON_ADAPTER = SolverAdapter(
    name="fisher_newton",
    domain=DOMAIN,
    solver=fisher_newton_solver,
    stability_criterion=fisher_stability_newton,
    description="Fisher equation, Newton-Raphson (implicit), unconditionally stable",
)
