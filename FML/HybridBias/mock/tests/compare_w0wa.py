#!/usr/bin/env python3
"""w0wa test of the patched GADGET-4: mock-1 cosmology (Omega_m 0.31, h 0.72, sigma8 0.81 today) with w0 = -0.9,
wa = -0.2 (w0wa_e22) and with w0 = -1, wa = 0 (lcdm_mock1_e21), same initial phases.

    python3 compare_w0wa.py

Checks against an independent linear growth calculation (flat, no radiation, smooth dark energy, as the patch):
  1. NGenIC's Dplus = D(1) / D(a_start), which scales the z = 0 spectrum back to the start, for both runs.
  2. Low-k P(k) of w0wa over LCDM at each output vs [D_w(a) / D_w(1)]^2 / [D_L(a) / D_L(1)]^2 (sigma8 is the same
     today, so the ratio is 1 at z = 0; above 1 earlier: this w0wa has more dark energy at z ~ 1, so slower growth
     since then, and the same sigma8 today means a higher amplitude in the past).
  3. Low-k growth within each run from the z = 19 output (linear) to the later outputs.
  4. Halo counts at z = 0.
"""
import glob
import re

import h5py
import numpy as np
from scipy.integrate import solve_ivp

D = "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests"
T = "/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests"
OM, A_START = 0.31, 0.02
RUNS = {"w0wa": ("w0wa_e22", -0.9, -0.2), "LCDM": ("lcdm_mock1_e21", -1.0, 0.0)}
A_OUT = [0.05, 0.4, 0.5, 2 / 3, 0.8, 1.0]
K_LOW = (0.02, 0.06)


def growth(a_out, w0, wa):
    """D(a), growing mode, from D'' + (3/a + E'/E) D' = 1.5 Omega_m(a) / a^2 D (as GADGET's ODE, solved separately)."""
    def E2(a):
        return OM / a**3 + (1 - OM) * a**(-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))

    def rhs(a, y):
        h = 1e-6 * a
        dlnE = (np.log(E2(a + h)) - np.log(E2(a - h))) / (4 * h)  # E'/E
        return [y[1], -(3 / a + dlnE) * y[1] + 1.5 * OM / a**3 / E2(a) / a**2 * y[0]]
    a0 = 1e-4
    sol = solve_ivp(rhs, [a0, 1], [a0, 1.0], t_eval=np.sort(np.atleast_1d(a_out)), rtol=1e-11, atol=1e-16)
    return sol.y[0]


def pk_low(run, i):
    """Mode-weighted P over K_LOW (unfolded block)."""
    lines = open(f"{D}/{run}/powerspecs/powerspec_{i:03d}.txt").readlines()
    n = int(float(lines[1]))
    r = np.array([l.split() for l in lines[5:5 + n]], dtype=float)
    k, P, m = r[:, 0], 2 * np.pi**2 * r[:, 1] / r[:, 0]**3, r[:, 3]
    sel = (k >= K_LOW[0]) & (k < K_LOW[1]) & (m > 0)
    return np.sum(m[sel] * P[sel]) / np.sum(m[sel])


a_all = np.array([A_START] + A_OUT)
Dg = {name: dict(zip(a_all, growth(a_all, w0, wa))) for name, (_, w0, wa) in RUNS.items()}

print("1. NGenIC Dplus = D(1)/D(a_start):")
for name, (run, _, _) in RUNS.items():
    logged = float(re.search(r"NGENIC: Dplus=([\d.eE+-]+)", open(f"{T}/{run}/run.log").read()).group(1))
    expect = Dg[name][1.0] / Dg[name][A_START]
    print(f"   {name:5s} GADGET {logged:.5f}   independent {expect:.5f}   difference {100 * (logged / expect - 1):+.4f} %")

print(f"\n2. P_w0wa / P_LCDM at k = {K_LOW[0]}-{K_LOW[1]} h/Mpc (same phases) vs linear theory:")
for i, a in enumerate(A_OUT):
    meas = pk_low("w0wa_e22", i) / pk_low("lcdm_mock1_e21", i)
    lin = (Dg["w0wa"][a] / Dg["w0wa"][1.0])**2 / (Dg["LCDM"][a] / Dg["LCDM"][1.0])**2
    print(f"   z = {1 / a - 1:5.2f}: measured {meas:.5f}   linear {lin:.5f}   difference {100 * (meas / lin - 1):+.3f} %")

print("\n3. Growth from z = 19 within each run, P(a) / P(a = 0.05) at low k, measured / linear - 1 in %:")
for name, (run, _, _) in RUNS.items():
    ref = pk_low(run, 0)
    diffs = [100 * (pk_low(run, i) / ref / (Dg[name][a] / Dg[name][0.05])**2 - 1) for i, a in enumerate(A_OUT) if i > 0]
    print(f"   {name:5s}", "  ".join(f"z={1 / a - 1:.2f}: {d:+.3f}" for a, d in zip(A_OUT[1:], diffs)))

print("\n4. FoF halos at z = 0, N(> M200m):")
for name, (run, _, _) in RUNS.items():
    files = glob.glob(f"{D}/{run}/groups_005/*.hdf5")
    if files:
        M = 1e10 * np.concatenate([h5py.File(f)["Group/Group_M_Mean200"][:] for f in files])
        print(f"   {name:5s}", "  ".join(f">{m:.0e}: {(M > m).sum()}" for m in [1e13, 3e13, 1e14, 3e14]))
