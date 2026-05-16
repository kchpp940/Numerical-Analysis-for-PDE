# -*- coding: utf-8 -*-
"""
Created on Thu Feb  6 09:59:51 2020

@author: Cristopher Morales Ubal
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as la
from utils import SparseMatrices as spm
import warnings

a=0
b=16
c=0
d=8
alpha=1
ti=0
tf=40
tol=1/1000
MAX_ITER=50
DIVERGENCE_THRESHOLD=1e10
REL_TOL=1e-6


def check_numerical_health(u):
    if np.any(np.isnan(u)):
        return False, "NaN detected in solution"
    if np.any(np.isinf(u)):
        return False, "Inf detected in solution"
    if np.max(np.abs(u)) > DIVERGENCE_THRESHOLD:
        return False, f"Solution diverged, max |u|={np.max(np.abs(u)):.2e}"
    return True, None


def check_convergence(ui2, ui1, tol, rel_tol):
    abs_residual = np.linalg.norm(ui2 - ui1)
    norm_ui1 = np.linalg.norm(ui1)
    if norm_ui1 > 0:
        rel_residual = abs_residual / norm_ui1
    else:
        rel_residual = abs_residual
    return abs_residual < tol or rel_residual < rel_tol, abs_residual, rel_residual


def newton_raphson_solve(L, k1, u0, dt, Nx, Ny, tol, max_iter, rel_tol, current_time):
    ui1 = u0.copy()
    n = (Nx - 1) * (Ny - 1)
    ones_vec = np.ones(n)
    abs_res = None
    rel_res = None
    
    for iter_count in range(max_iter):
        healthy, reason = check_numerical_health(ui1)
        if not healthy:
            return None, False, f"{reason} at Newton iteration {iter_count}", current_time
        
        fui2 = -L * ui1 + (k1 * ui1 * (ones_vec - ui1))
        diag = sp.diags([ui1 * k1], [0], shape=[n, n])
        diag2 = sp.diags([k1], [0], shape=[n, n])
        A = sp.eye(n) - (diag2 - L - 2 * diag) * dt
        
        healthy, reason = check_numerical_health(A.diagonal())
        if not healthy:
            return None, False, f"{reason} at Jacobian diagonal, iteration {iter_count}", current_time
        
        try:
            vi = la.spsolve(A, ui1 - u0 - dt * fui2)
        except la.LinAlgError as e:
            return None, False, f"Linear solve failed at iteration {iter_count}: {e}", current_time
        
        healthy, reason = check_numerical_health(vi)
        if not healthy:
            return None, False, f"{reason} at update vector, iteration {iter_count}", current_time
        
        ui2 = ui1 - vi
        
        converged, abs_res, rel_res = check_convergence(ui2, ui1, tol, rel_tol)
        if converged:
            return ui2, True, None, None
        
        ui1 = ui2
    
    return None, False, (
        f"Newton-Raphson did not converge after {max_iter} iterations. "
        f"abs_res={abs_res:.2e}, rel_res={rel_res:.2e}"
    ), current_time

# definition function k

def k(x,y,alpha):
    if((x>=1 and x<=2 and y>=1 and y<=2) or (x>=1 and x<=3 and y>=3 and y<=5) or (x>=4 and x<=7 and y>=4 and y<=7) or (x>=9 and x<=12 and y>=4 and y<=6) or (x>=13 and x<=15 and y>=1 and y<=3)):
        return alpha
    else:
        return 0

# defining grid steps
hs=[0.1,0.08,0.04]

# defining time steps

#ts=[0,1,2,3,5,10,20,40]
t1=0
import time
error=[]
i=0
positions=[]
for h in hs:
    dt=0.15#0.99*h**2/4 #linear criterion
    Nt=int((tf-ti)/dt)
    hx=h
    hy=h

    # meshgrid

    Nx=int((b-a)/hx)
    Ny=int((d-c)/hy)
    x,y=h*np.mgrid[0:Nx+1,0:Ny+1]
    
    L=spm.Laplace2dmatrix(a,b,c,d,hx,hy)  
    
    k1=[]
    for j in range(1,Ny):
        for i in range(1,Nx):
            k10=k(i*hx,j*hy,alpha)
            k1.append(k10)
    k1 = np.array(k1)
    u0=np.exp(-2*(x-1.5)**2-2*(y-1.5)**2)
    u0=np.array(np.reshape(u0[1:Nx,1:Ny],newshape=(Nx-1)*(Ny-1),order='F'))
    ts=np.linspace(ti,Nt*dt,Nt+1)
    fig=plt.figure()
    u1sol=np.reshape(u0,newshape=(Ny-1,Nx-1))
    plt.imshow(u1sol,extent = [np.min(x) , np.max(x), np.min(y) , np.max(y)],origin='lower',interpolation='none')
    plt.title('Fisher equation FE solution t=0.000' )
    plt.xlabel('$x$')
    plt.ylabel('$y$')
    plt.colorbar() #orientation="horizontal"
    plt.show()
    t1=time.time()
    solver_successful = True
    failure_reason = None
    failure_time = None
    for t in ts[1:]:
        if not solver_successful:
            break
        
        ui2, solver_successful, failure_reason, failure_time = newton_raphson_solve(
            L, k1, u0, dt, Nx, Ny, tol, MAX_ITER, REL_TOL, t
        )
        
        if not solver_successful:
            break
        
        error.append(np.linalg.norm(ui2 - u0))
        u0 = ui2
        
        if (np.abs(t-1)<dt/2 or np.abs(t-2)<dt/2 or np.abs(t-3)<dt/2 or 
            np.abs(t-5)<dt/2 or np.abs(t-10)<dt/2 or np.abs(t-20)<dt/2 or np.abs(t-40)<dt):
            u1sol = np.reshape(ui2, newshape=(Ny-1, Nx-1))
            plt.imshow(u1sol, extent=[np.min(x), np.max(x), np.min(y), np.max(y)], 
                      origin='lower', interpolation='none')
            plt.title(f'Fisher equation FE solution t={t:.3f} s')
            plt.xlabel('$x$')
            plt.ylabel('$y$')
            plt.colorbar()
            plt.show()
    
    if not solver_successful:
        warnings.warn(f"Simulation stopped early at t={failure_time:.3f}s: {failure_reason}")
        print(f"Simulation stopped early at t={failure_time:.3f}s due to numerical issues.")
    t2 = time.time()
    print(t2 - t1)