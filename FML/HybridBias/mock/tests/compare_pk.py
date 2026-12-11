#!/usr/bin/env python3
"""Compare the matter P(k) of the 256^3 GADGET-4 test runs (all with the same initial conditions, so cosmic variance
cancels and differences are purely numerical) with the strict-time-step run as reference.

    python3 compare_pk.py

GADGET-4 powerspec_NNN.txt holds three blocks (unfolded, folded 16x, folded 256x), each: 5 header lines (time,
number of bins, box size, PM grid, ...) then rows k, Delta^2, P, mode count, shot noise. We use the unfolded block.
"""
import os

import numpy as np

OUT = "/mn/stornext/d8/data/jonasbbe/gadget_mock"
RUNS = {"baseline e21": "L256_N256", "strict e21": "tests/strict_e21", "fmm e21": "tests/fmm_e21",
        "baseline e22": "tests/base_e22", "128 tasks e22": "tests/ht128_e22", "exact outputs e22": "tests/exactout_e22", "sync on outputs e22": "tests/syncout_e22",
        "force acc 0.002 e22": "tests/forceacc_e22", "512^3 in 256 (8x mass res.)": "tests/res512_L256_e22"}
REFERENCE = "strict e21"
REDSHIFTS = {0: 1.0, 1: 0.5, 2: 0.0}
K_EDGES = np.array([0.02, 0.1, 0.3, 0.6, 1.0, 2.0])


def growth(a, om=0.3153):
    """Linear growth factor D(a) of flat LCDM without radiation (as in GADGET), normalised to D = a early on."""
    x = np.linspace(1e-6, a, 20001)
    integrand = 1 / (x * np.sqrt(om / x**3 + 1 - om))**3
    return 2.5 * om * np.sqrt(om / a**3 + 1 - om) * np.trapz(integrand, x)


def read_unfolded(path, a_target):
    """k (h/Mpc), P(k) (Mpc/h)^3 and mode counts of the unfolded block, rescaled with linear growth from the snapshot's
    actual scale factor (outputs fall on the nearest synchronisation point) to a_target."""
    with open(path) as f:
        lines = f.readlines()
    a = float(lines[0])
    nbins = int(float(lines[1]))
    rows = np.array([line.split() for line in lines[5:5 + nbins]], dtype=float)
    k, D2, modes = rows[:, 0], rows[:, 1], rows[:, 3]
    keep = modes > 0
    rescale = (growth(a_target) / growth(a))**2
    return k[keep], rescale * (2 * np.pi**2 * D2 / k**3)[keep], modes[keep]


def binned(k, P, modes):
    """Mode-weighted P in the K_EDGES bins."""
    out = []
    for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:]):
        m = (k >= lo) & (k < hi)
        out.append(np.sum(modes[m] * P[m]) / np.sum(modes[m]))
    return np.array(out)


def main():
    spectra = {}
    for name, folder in RUNS.items():
        for i in REDSHIFTS:
            path = os.path.join(OUT, folder, "powerspecs", f"powerspec_{i:03d}.txt")
            if os.path.exists(path):
                spectra[name, i] = binned(*read_unfolded(path, 1 / (1 + REDSHIFTS[i])))
    bins = "  ".join(f"{lo:g}-{hi:g}".rjust(8) for lo, hi in zip(K_EDGES[:-1], K_EDGES[1:]))
    for i, z in REDSHIFTS.items():
        if (REFERENCE, i) not in spectra:
            continue
        print(f"\nz = {z} (all rescaled to this z with linear growth): P / P_strict - 1 in %, k bins in h/Mpc\n{'':16s}{bins}")
        for name in RUNS:
            if name != REFERENCE and (name, i) in spectra:
                diff = 100 * (spectra[name, i] / spectra[REFERENCE, i] - 1)
                print(f"{name:16s}" + "  ".join(f"{d:8.3f}" for d in diff))


if __name__ == "__main__":
    main()
