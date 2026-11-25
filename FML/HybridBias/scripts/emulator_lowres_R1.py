#!/usr/bin/env python3
"""Low-res emulator test of the proposed production prior (run_lowres_R1.py, version R1: rectangular in all 9
parameters, mu by n and A), as emulator_lowres_wide.py (PCA + GPs on the unit-cube coordinates, which here are linear
in every physical parameter, including n and A). Errors on all 100 test cosmologies and on two subsets: those inside the
DESI 3 sigma growth limits (-1.08 <= mu0_equiv <= 0.71) and those with n >= 1.2.

    OMP_NUM_THREADS=1 python3 scripts/emulator_lowres_R1.py   -> results/lowres_wide/emulator_R1_summary.txt, emulator_R1.npz
"""
import os
from multiprocessing import Pool

import numpy as np

import emulator_lowres_wide as elw
import emulator_n_test as em
import run_production as rp
from run_lowres_wide import BASE

V = os.environ.get("R1_VERSION", "R1")  # R1z: the 4-redshift runs, at redshift R1_Z
Z = float(os.environ.get("R1_Z", "0"))
NS = [64, 128, 256, 512, 1024]
TAG = V if V == "R1" else f"{V}_z{Z:g}"


def _load(v, s, c, m):
    f = os.path.join(BASE, v, s, f"c{c:03d}", m, f"snapshot_TestSim_z{Z:.3f}", f"hybridbias_cv_z{Z:.3f}.txt")
    if not os.path.exists(f):
        return None, None
    d = np.loadtxt(f)
    return d[:, 0], d[:, 2:17].T


elw.load = _load


def fit(args):
    N, p = args
    Xtr, Ytr, _, _ = elw.dataset(V, "train", N)
    Xte, _, _, _ = elw.dataset(V, "test")
    return N, p, em.emulate(Xtr, Ytr[:, p], Xte, tol=2e-4)[0]


if __name__ == "__main__":
    Xte, Yte, K, _ = elw.dataset(V, "test")
    rows = {c: p for c, m, p, _ in rp.read_design_wide(os.path.join(BASE, V, "test", "design.txt")) if m == "mu0"}
    done = [c for c in sorted(rows) if elw.load(V, "test", c, "GR")[0] is not None and
            elw.load(V, "test", c, "mu0")[0] is not None]
    mu0 = np.array([rows[c]["mu0_equiv"] for c in done])
    n = np.array([rows[c]["n"] for c in done])
    subsets = {"all": np.ones(len(done), bool), "inside DESI 3 sigma": (mu0 >= -1.08) & (mu0 <= 0.71),
               "n >= 1.2": n >= 1.2}
    avail = []
    for N in NS:
        X, _, _, asked = elw.dataset(V, "train", N)
        if len(X) >= 0.9 * asked:
            avail.append(N)
    with Pool(40) as pool:
        res = pool.map(fit, [(N, p) for N in avail for p in range(15)])
    pred = {N: np.zeros_like(Yte) for N in avail}
    for N, p, pr in res:
        pred[N][:, p] = pr
    np.savez(os.path.join(BASE, f"emulator_{TAG}.npz"), K=K, truth=Yte, X=Xte, **{f"pred_{N}": pred[N] for N in avail})
    lines = [f"Proposed production prior (R1: rectangular, mu by n and A), low res, {TAG}, z = {Z:g}; largest |D_emu - D_sim| in the "
             "k range, main four spectra, % of sqrt(P_ii P_jj); median / 95%", f"test cosmologies finished: {len(done)}", ""]
    for name, sel in subsets.items():
        lines.append(f"{name} ({sel.sum()} test cosmologies):   N   " +
                     "  ".join(f"k {lo:g}-{hi:g}: med / 95%" for lo, hi in elw.RANGES))
        for N in avail:
            e = 100 * np.abs(pred[N] - Yte)[sel][:, elw.MAIN]
            cells = []
            for lo, hi in elw.RANGES:
                m = e[:, :, (K > lo) & (K <= hi)].max(axis=(1, 2))
                cells.append(f"{np.median(m):6.3f} / {np.percentile(m, 95):6.3f}")
            lines.append(f"{'':40s}{N:4d}    " + "     ".join(cells))
        lines.append("")
    lines.append("For comparison (current prior, 9d, same simulations): emulator_lowres_wide.py (u inputs) and "
                 "emulator_features_summary.txt ((n, A) inputs)")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(BASE, f"emulator_{TAG}_summary.txt"), "w").write(text + "\n")
