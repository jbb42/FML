#!/usr/bin/env python3
"""mu(a) test: P(k) and halo abundance of the mu run (mu = 1 + A a^n, A = 0.5, n = 2) over the GR run with the same ICs (exactout_e22),
against the linear-theory ratio (D_mu / D_GR)^2."""
import glob

import h5py
import numpy as np
from scipy.integrate import solve_ivp

D = "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests"
OM, A, N = 0.3153, 0.5, 2.0
K_EDGES = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.6, 1.0, 2.0])
Z = {0: 1.0, 1: 0.5, 2: 0.0}


def growth(a_out, mu):
    """D(a) for flat LCDM without radiation (as GADGET), growing mode D = a deep in matter domination (mu = 1 there)."""
    def rhs(lna, y):
        a = np.exp(lna)
        E2 = OM / a**3 + 1 - OM
        dlnE = -1.5 * OM / a**3 / E2
        return [y[1], -(2 + dlnE) * y[1] + 1.5 * OM / a**3 / E2 * mu(a) * y[0]]
    a0 = 1e-3
    sol = solve_ivp(rhs, [np.log(a0), 0], [a0, a0], t_eval=np.log(a_out), rtol=1e-10, atol=1e-14)
    return sol.y[0]


def pk(run, i):
    lines = open(f"{D}/{run}/powerspecs/powerspec_{i:03d}.txt").readlines()
    n = int(float(lines[1]))
    r = np.array([l.split() for l in lines[5:5 + n]], dtype=float)
    keep = r[:, 3] > 0
    return r[keep, 0], (2 * np.pi**2 * r[:, 1] / r[:, 0]**3)[keep], r[keep, 3]


def binned(k, P, m):
    return np.array([np.sum((m * P)[(k >= lo) & (k < hi)]) / np.sum(m[(k >= lo) & (k < hi)])
                     for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])])


def m200(run, i):
    return 1e10 * np.concatenate([h5py.File(f)["Group/Group_M_Mean200"][:] for f in glob.glob(f"{D}/{run}/groups_{i:03d}/*.hdf5")])


a = np.array([1 / (1 + z) for z in Z.values()])
lin = (growth(a, lambda x: 1 + A * x**N) / growth(a, lambda x: 1.0))**2
print("k bins (h/Mpc):", "  ".join(f"{lo:g}-{hi:g}" for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])))
for i, z in Z.items():
    ratio = binned(*pk("mu_e22", i)) / binned(*pk("exactout_e22", i))
    print(f"z = {z}: linear (D_mu/D_GR)^2 = {lin[i]:.4f};  P_mu / P_GR =", " ".join(f"{r:.4f}" for r in ratio))
    if glob.glob(f"{D}/mu_e22/groups_{i:03d}/*.hdf5"):
        mg, gr = m200("mu_e22", i), m200("exactout_e22", i)
        print("        N(>M200m) mu / GR for M > 1e13, 3e13, 1e14, 3e14:",
              " ".join(f"{(mg > m).sum() / max((gr > m).sum(), 1):.3f} ({(gr > m).sum()})" for m in [1e13, 3e13, 1e14, 3e14]))
