#!/usr/bin/env python3
"""Same low-res simulations (run_lowres_wide.py, version 9d), same training and test sets, other emulator inputs for the
mu model: does the emulator do better in the coordinates of a rectangular (n, A) prior than in the design's unit-cube
coordinates (n, mu0_equiv scaled between its n-dependent limits)? The design (where the points are) is unchanged; only
the coordinates the Gaussian processes see differ:
    u    the unit-cube coordinates (as emulator_lowres_wide.py)
    nA   the 7 cosmological unit-cube coordinates, (n - 1) / 3 and A + 0.5

    OMP_NUM_THREADS=1 python3 scripts/emulator_lowres_features.py   -> results/lowres_wide/emulator_features_summary.txt
"""
import os
from multiprocessing import Pool

import numpy as np

import emulator_lowres_wide as elw
import emulator_n_test as em
import run_production as rp
from run_lowres_wide import BASE

NS = [128, 256, 512]


def features(s, X):
    """Replace the two mu coordinates by (n - 1) / 3 and A + 0.5 (matching the rows by their unit-cube coordinates)."""
    rows = rp.read_design_wide(os.path.join(BASE, "9d", s, "design.txt"))
    lookup = {tuple(np.round(u, 8)): p for _, m, p, u in rows if m == "mu0"}
    out = X.copy()
    for i, u in enumerate(X):
        p = lookup[tuple(np.round(u, 8))]
        out[i, -2], out[i, -1] = (p["n"] - 1.0) / 3.0, p["A"] + 0.5
    return out


def fit(args):
    feat, N, p = args
    Xtr, Ytr, _, _ = elw.dataset("9d", "train", N)
    Xte, _, _, _ = elw.dataset("9d", "test")
    if feat == "nA":
        Xtr, Xte = features("train", Xtr), features("test", Xte)
    return feat, N, p, em.emulate(Xtr, Ytr[:, p], Xte, tol=2e-4)[0]


if __name__ == "__main__":
    Xte, Yte, K, _ = elw.dataset("9d", "test")
    with Pool(40) as pool:
        res = pool.map(fit, [(f, N, p) for f in ("u", "nA") for N in NS for p in range(15)])
    pred = {}
    for f, N, p, pr in res:
        pred.setdefault((f, N), np.zeros_like(Yte))[:, p] = pr
    lines = ["Low-res 9d, same simulations, emulator inputs u (design coordinates) or nA ((n, A) for the mu model);",
             "largest |D_emu - D_sim| in the k range, main four spectra, % of sqrt(P_ii P_jj); median / 95%", "",
             "inputs   N    " + "  ".join(f"k {lo:g}-{hi:g}: med / 95%" for lo, hi in elw.RANGES)]
    for f in ("u", "nA"):
        for N in NS:
            e = 100 * np.abs(pred[(f, N)] - Yte)[:, elw.MAIN]
            cells = []
            for lo, hi in elw.RANGES:
                sel = (K > lo) & (K <= hi)
                m = e[:, :, sel].max(axis=(1, 2))
                cells.append(f"{np.median(m):6.3f} / {np.percentile(m, 95):6.3f}")
            lines.append(f"{f:6s} {N:4d}    " + "     ".join(cells))
    text = "\n".join(lines)
    print(text)
    open(os.path.join(BASE, "emulator_features_summary.txt"), "w").write(text + "\n")
