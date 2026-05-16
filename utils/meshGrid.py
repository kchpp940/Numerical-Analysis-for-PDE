#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 17 18:03:49 2024

@author: Cristopher Morales Ubal
"""
import numpy as np

def compute_n_intervals(length, h, tol=1e-10):
    """
    Safely compute the number of intervals for a given domain length and step size.
    
    This function handles floating-point precision issues by checking if the
    division result is close to an integer, and raises an error if the interval
    cannot be evenly divided by the step size.
    
    Parameters:
        length: length of the domain (b - a or d - c)
        h: step size
        tol: tolerance for floating-point comparison
    
    Returns:
        N: integer number of intervals
    
    Raises:
        ValueError: if length / h is not close to an integer within tolerance
    """
    ratio = length / h
    N = int(round(ratio))
    
    if abs(ratio - N) > tol:
        raise ValueError(
            f"Domain length ({length}) is not evenly divisible by step size ({h}). "
            f"Got {length}/{h} = {ratio}, which is not close to an integer."
        )
    
    return N

def compute_n_points(a, b, h, tol=1e-10):
    """
    Safely compute the number of grid points (including boundaries).
    
    Parameters:
        a, b: domain boundaries
        h: step size
        tol: tolerance for floating-point comparison
    
    Returns:
        N: integer number of grid points (N_intervals + 1)
    """
    N_intervals = compute_n_intervals(b - a, h, tol)
    return N_intervals + 1

def meshgrid(a, b, c, d, hx, hy):
    """
    Generate 2D grid coordinates for the domain [a, b] x [c, d].
    
    Parameters:
        a, b: x-direction domain boundaries
        c, d: y-direction domain boundaries
        hx: x-direction step size
        hy: y-direction step size
    
    Returns:
        X, Y: 2D arrays of shape (Nx+1, Ny+1) containing grid coordinates
        where Nx = compute_n_intervals(b-a, hx), Ny = compute_n_intervals(d-c, hy)
        are the number of intervals.
    """
    Nx = compute_n_intervals(b - a, hx)
    Ny = compute_n_intervals(d - c, hy)
    x = np.linspace(a, b, Nx + 1)
    y = np.linspace(c, d, Ny + 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    return X, Y

def gridpoints(a, b, h):
    """
    Generate 1D grid points for the interval [a, b].
    
    Parameters:
        a, b: domain boundaries
        h: step size
    
    Returns:
        gridpoints: 1D array of grid points including boundaries
        N: total number of grid points (including boundaries)
    """
    N = compute_n_points(a, b, h)
    gridpoints = np.linspace(a, b, N)
    return gridpoints, N
