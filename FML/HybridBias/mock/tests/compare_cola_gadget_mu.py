#!/usr/bin/env python3
"""The mu(a) = 1 + 0.5 a^2 boost P_mu / P_GR from COLA (the emulator's settings, cola_mu_compare.py; mean of normal and
reversed phases) against GADGET-4 (mu_e22 / exactout_e22), both 256^3 in 256 Mpc/h, Planck, sigma8 = 0.8111,
GR initial conditions. Each code's boost is from the same initial conditions, so cosmic variance largely cancels
within each; the codes have different phases.

    python3 compare_cola_gadget_mu.py
"""
import numpy as np

GADGET = "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests"
COLA = "/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/results/tests/gadget_mu_compare"
K_EDGES = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.5])
Z = {0: 1.0, 1: 0.5, 2: 0.0}


def gadget(run, i):
    lines = open(f"{GADGET}/{run}/powerspecs/powerspec_{i:03d}.txt").readlines()
    n = int(float(lines[1]))
    r = np.array([l.split() for l in lines[5:5 + n]], dtype=float)
    keep = r[:, 3] > 0
    return r[keep, 0], (2 * np.pi**2 * r[:, 1] / r[:, 0]**3)[keep], r[keep, 3]


def cola(run, z):
    k, P = np.loadtxt(f"{COLA}/{run}/snapshot_TestSim_z{z:.3f}/pofk_z{z:.3f}.txt", usecols=(0, 1), unpack=True)
    return k, P, k**2  # linear k bins: modes ~ k^2


def binned(k, P, w):
    return np.array([np.sum((w * P)[(k >= lo) & (k < hi)]) / np.sum(w[(k >= lo) & (k < hi)]) for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])])


print("k bins (h/Mpc):        " + " ".join(f"{lo:g}-{hi:g}".rjust(9) for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:])))
for i, z in Z.items():
    g = binned(*gadget("mu_e22", i)) / binned(*gadget("exactout_e22", i))
    c = sum(binned(*cola(f"mu_{p}", z)) for p in ("normal", "reversed")) / sum(binned(*cola(f"GR_{p}", z)) for p in ("normal", "reversed"))
    print(f"z = {z}: GADGET boost   " + " ".join(f"{x:9.4f}" for x in g))
    print(f"        COLA boost     " + " ".join(f"{x:9.4f}" for x in c))
    print(f"        COLA/GADGET-1 %" + " ".join(f"{100 * (x / y - 1):9.2f}" for x, y in zip(c, g)))
