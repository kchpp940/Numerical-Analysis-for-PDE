#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Validation utilities for ensuring dimension consistency.

Each validation function takes an optional `script_name` parameter
for clear error messages.

@author: Cristopher Morales Ubal
"""
import numpy as np


def _error(script_name, message):
    prefix = f"[{script_name}] " if script_name else ""
    raise ValueError(f"{prefix}{message}")


def create_1d_grid(a, b, h):
    N = int((b - a) / h)
    x = np.linspace(a, b, N + 1)
    return x, N


def create_2d_grid(a, b, c, d, hx, hy):
    Nx = int((b - a) / hx)
    Ny = int((d - c) / hy)
    X, Y = np.mgrid[0:Nx + 1, 0:Ny + 1]
    return a + hx * X, c + hy * Y, Nx, Ny


def check_1d_vectors(x, u, script_name=None, label="array"):
    if x.shape != u.shape:
        _error(script_name, f"1D {label} size mismatch: x size {x.size} != {label} size {u.size}")
    return True


def check_2d_arrays(x, y, u, script_name=None):
    if x.shape != y.shape:
        _error(script_name, f"2D grid shape mismatch: x shape {x.shape} != y shape {y.shape}")
    if x.shape != u.shape:
        _error(script_name, f"2D array shape mismatch: grid shape {x.shape} != u shape {u.shape}")
    return True


def validate_1d_solution(x, u, script_name=None):
    check_1d_vectors(x, u, script_name, label="solution")
    return True


def validate_2d_solution(x, y, u, script_name=None):
    if x.shape != y.shape:
        _error(script_name, f"Grid x shape {x.shape} != y shape {y.shape}")
    return True


def validate_2d_internal(x, y, u, Nx, Ny, script_name=None):
    expected_grid = (Nx + 1, Ny + 1)
    expected_sol = (Ny - 1, Nx - 1)
    if x.shape != expected_grid:
        _error(script_name, f"Grid x shape {x.shape} != expected {expected_grid} (Nx={Nx}, Ny={Ny})")
    if y.shape != expected_grid:
        _error(script_name, f"Grid y shape {y.shape} != expected {expected_grid} (Nx={Nx}, Ny={Ny})")
    if u.shape != expected_sol:
        _error(script_name, f"Solution shape {u.shape} != expected {expected_sol} (internal points only)")
    return True


def flatten_2d_internal(f_full, Nx, Ny, order='F'):
    return np.reshape(f_full[1:Nx, 1:Ny], (Nx - 1) * (Ny - 1), order=order)


def unflatten_2d_internal(u_flat, Nx, Ny, order='F'):
    return np.reshape(u_flat, (Ny - 1, Nx - 1), order=order)


def compute_1d_error(u_num, u_exact, script_name=None):
    if u_num.shape != u_exact.shape:
        _error(script_name, f"1D error: numerical shape {u_num.shape} != exact shape {u_exact.shape}")
    return np.linalg.norm(u_exact - u_num)


def compute_2d_error(u_num, u_exact, script_name=None):
    if u_num.shape != u_exact.shape:
        _error(script_name, f"2D error: numerical shape {u_num.shape} != exact shape {u_exact.shape}")
    return np.linalg.norm(u_exact - u_num)


def compute_1d_max_error(u_num, u_exact, script_name=None):
    if u_num.shape != u_exact.shape:
        _error(script_name, f"1D max error: numerical shape {u_num.shape} != exact shape {u_exact.shape}")
    return np.max(np.abs(u_exact - u_num))


def compute_2d_max_error(u_num, u_exact, script_name=None):
    if u_num.shape != u_exact.shape:
        _error(script_name, f"2D max error: numerical shape {u_num.shape} != exact shape {u_exact.shape}")
    return np.max(np.abs(u_exact - u_num))


def before_plot_1d(x, u, script_name=None):
    if x.ndim != 1 or u.ndim != 1:
        _error(script_name, f"Plot: x and u must be 1D arrays (got ndim: x={x.ndim}, u={u.ndim})")
    check_1d_vectors(x, u, script_name, label="plot data")
    return True


def before_imshow_2d(x, y, u, script_name=None):
    if x.ndim != 2 or y.ndim != 2 or u.ndim != 2:
        _error(script_name, f"Imshow: x, y, u must be 2D arrays (got ndim: x={x.ndim}, y={y.ndim}, u={u.ndim})")
    check_2d_arrays(x, y, u, script_name)
    return True
