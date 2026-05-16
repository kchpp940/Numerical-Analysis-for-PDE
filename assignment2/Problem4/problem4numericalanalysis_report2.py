# -*- coding: utf-8 -*-
"""
Created on Tue Feb  4 11:43:13 2020

@author: Cristopher Morales Ubal
"""
SCRIPT = "problem4numericalanalysis_report2"
import numpy as np
import matplotlib.pyplot as plt
from utils import SparseMatrices as spm
from utils.validation import create_2d_grid, flatten_2d_internal, unflatten_2d_internal, validate_2d_internal

a=0
b=4
c=0
d=12
ti=0
tf=8
h=0.02
v=4
alpha=-50

cwave=2

hx=h
hy=h
dt=np.sqrt(1/2)*0.99*h/cwave
Nt=int((tf-ti)/dt)
print(Nt)
# meshgrid

x, y, Nx, Ny = create_2d_grid(a, b, c, d, hx, hy)

L=spm.Laplace2dmatrix(a,b,c,d,hx,hy)



u0=np.zeros((Ny-1)*(Nx-1))

u1_full=0.5*((cwave*dt)**2)*np.sin(2*np.pi*ti*v)*np.exp(alpha*(x-2)**2+alpha*(y-2)**2)
u1 = flatten_2d_internal(u1_full, Nx, Ny, order='F')

ts=np.linspace(ti,Nt*dt,Nt+1)

fig=plt.figure()
for t in ts[1:]:
    f=np.sin(2*np.pi*t*v)*np.exp(alpha*(x-2)**2+alpha*(y-2)**2)
    f1 = flatten_2d_internal(f, Nx, Ny, order='F')
    u2=2*u1-u0+(cwave*dt)**2*(-L*u1+f1)   
    if (np.abs(t-1)<dt/2 or np.abs(t-2)<dt/2 or np.abs(t-3)<dt/2 or np.abs(t-4)<dt/2 or np.abs(t-5)<dt/2 or np.abs(t-6)<dt/2 or np.abs(t-7)<dt/2 or np.abs(t-8)<dt):
        u2sol = unflatten_2d_internal(u2, Nx, Ny, order='F')
        validate_2d_internal(x, y, u2sol, Nx, Ny, SCRIPT)
        plt.imshow(u2sol,extent = [a , b, c , d],origin='lower',interpolation='none')
        plt.title('wave equation solution t= %1.0f s' %t)
        plt.xlabel('$x$')
        plt.ylabel('$y$')
        plt.colorbar(orientation="vertical")
        plt.show()
    u0=u1
    u1=u2


