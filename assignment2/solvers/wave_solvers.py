#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Wave Equation Solver Adapters.

Provides:
  - wave_explicit: Explicit central difference in time
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np
from utils import SparseMatrices as spm
from utils.time_step_experiments import SolverAdapter


CWAVE = 2.0
V = 4.0
ALPHA = -50.0
DOMAIN = (0.0, 4.0, 0.0, 12.0)


def wave_explicit_solver(a, b, c, d, h, dt, tf, **kwargs):
    hx = hy = h
    Nx = int((b - a) / hx)
    Ny = int((d - c) / hy)
    x, y = h * np.mgrid[0:Nx+1, 0:Ny+1]
    L = spm.Laplace2dmatrix(a, b, c, d, hx, hy)

    u0 = np.zeros((Ny - 1) * (Nx - 1))

    f0 = np.sin(2 * np.pi * 0 * V) * np.exp(ALPHA * (x - 2)**2 + ALPHA * (y - 2)**2)
    f0 = np.reshape(f0[1:Nx, 1:Ny], (Nx - 1) * (Ny - 1), order='F')
    u1 = 0.5 * ((CWAVE * dt)**2) * f0

    Nt = int(tf / dt)
    t_points = np.linspace(0, Nt * dt, Nt + 1)
    u_history = []

    u_prev = u0.copy()
    u_curr = u1.copy()

    for t in t_points[1:]:
        f = np.sin(2 * np.pi * t * V) * np.exp(ALPHA * (x - 2)**2 + ALPHA * (y - 2)**2)
        f_vec = np.reshape(f[1:Nx, 1:Ny], (Nx - 1) * (Ny - 1), order='F')
        u_next = 2 * u_curr - u_prev + (CWAVE * dt)**2 * (-L * u_curr + f_vec)
        u_prev = u_curr
        u_curr = u_next

    u_final_2d = np.reshape(u_curr, (Ny - 1, Nx - 1), order='F')
    return u_final_2d, t_points, u_history


def wave_stability(h):
    return h / (CWAVE * np.sqrt(2)) * 0.99


WAVE_EXPLICIT_ADAPTER = SolverAdapter(
    name="wave_explicit",
    domain=DOMAIN,
    solver=wave_explicit_solver,
    stability_criterion=wave_stability,
    description="Wave equation, explicit central difference, CFL: dt <= h/(c*sqrt(2)) * 0.99",
)
