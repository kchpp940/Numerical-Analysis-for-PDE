#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Sep 28 11:48:49 2024

@author: cristopher Morales Ubal
"""
import numpy as np
import scipy.sparse as sp
from utils.meshGrid import compute_n_intervals, compute_n_points

def sparsematrix(a, b, hx):
    """
    Generate 1D first-order finite difference matrix (gradient operator).
    
    Parameters:
        a, b: domain boundaries
        hx: step size
    
    Returns:
        D: sparse matrix of shape (N_intervals, N_intervals - 1)
           where N_intervals = compute_n_intervals(b - a, hx)
    """
    N = compute_n_intervals(b - a, hx)
    updiag = np.ones(N - 1)
    downdiag = -1 * np.ones(N - 1)
    dim = (N, N - 1)
    D = 1 / hx * (sp.diags([updiag, downdiag], [0, -1], shape=dim))
    return D

def Laplace2dmatrix(a, b, c, d, hx, hy):
    """
    Generate 2D Laplacian matrix using finite differences.
    
    The matrix is constructed for interior grid points only,
    using the Kronecker product formulation.
    
    Parameters:
        a, b: x-direction domain boundaries
        c, d: y-direction domain boundaries
        hx: x-direction step size
        hy: y-direction step size
    
    Returns:
        L: sparse matrix of shape (N_interior, N_interior)
           where N_interior = (Nx - 1) * (Ny - 1)
           and Nx = compute_n_intervals(b - a, hx), Ny = compute_n_intervals(d - c, hy)
           are the number of intervals in each direction.
    """
    Dx = sparsematrix(a, b, hx)
    Dy = sparsematrix(c, d, hy)
    Lxx = Dx.transpose().dot(Dx)
    Lyy = Dy.transpose().dot(Dy)
    
    Nx = compute_n_intervals(b - a, hx)
    Ny = compute_n_intervals(d - c, hy)
    Ix = sp.eye(Nx - 1)
    Iy = sp.eye(Ny - 1)
    
    L = sp.kron(Iy, Lxx) + sp.kron(Lyy, Ix)
    return L

def Laplacematrix(a, b, h):
    """
    Generate 1D Laplacian matrix using finite differences.
    
    Parameters:
        a, b: domain boundaries
        h: step size
    
    Returns:
        Laplacematrix: matrix of shape (N_interior, N_interior)
                       where N_interior = N_points - 2
                       and N_points = compute_n_points(a, b, h) is the total
                       number of grid points including boundaries.
    """
    N_points = compute_n_points(a, b, h)
    N_interior = N_points - 2
    diagonal = 2.0 * np.ones(N_interior)
    upanddown = -1.0 * np.ones(N_interior - 1)
    A = np.diag(diagonal, 0) + np.diag(upanddown, -1) + np.diag(upanddown, 1)
    Laplacematrix = (1 / h**2) * A
    return Laplacematrix
