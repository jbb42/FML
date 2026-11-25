#!/usr/bin/env python3
"""One or three mu models per cosmology at the same cost (run_lowres_m3.py): the emulator (as emulator_lowres_wide.py:
PCA + Gaussian processes on the unit-cube coordinates, all 15 spectra, z = 0, k = 0.02-1) trained on
    m1: 9d, the first 128 / 256 cosmologies with one mu model each (256 / 512 runs);
    m3: 9d_m3, the first 64 / 128 cosmologies with three mu models each (256 / 512 runs);
tested on the same 100 test cosmologies (9d test set).

    OMP_NUM_THREADS=1 python3 scripts/emulator_lowres_m3.py   -> results/lowres_wide/emulator_m3_summary.txt, emulator_m3.npz
"""
import os
from multiprocessing import Pool

import numpy as np

import emulator_lowres_wide as elw
import emulator_n_test as em
import run_production as rp
from run_lowres_wide import BASE

SETS = [("m1", 256, "9d", 128), ("m3", 256, "9d_m3", 64), ("m1", 512, "9d", 256), ("m3", 512, "9d_m3", 128)]


def dataset_m(v, ncosmo):
    """All (GR, mu) pairs of the first ncosmo cosmologies of version v: X [n, 9], D [n, 15, nk]."""
    rows = rp.read_design_wide(os.path.join(BASE, v, "train", "design.txt"))
    X, Y = [], []
    for c in sorted({r[0] for r in rows})[:ncosmo]:
        k, g = elw.load(v, "train", c, "GR")
        if g is None:
            continue
        sel = (k > elw.KMIN) & (k <= elw.KMAX)
        diag = [np.abs(g[elw.PAIRS.index((i, i))]) for i in range(5)]
        norm = np.array([np.sqrt(diag[i] * diag[j]) for i, j in elw.PAIRS])
        for cc, m, _, u in rows:
            if cc != c or m == "GR":
                continue
            _, p = elw.load(v, "train", c, m)
            if p is not None:
                X.append(u)
                Y.append(((p - g) / norm)[:, sel])
    return np.array(X), np.array(Y)


def fit(args):
    name, cost, v, n, p = args
    Xtr, Ytr = dataset_m(v, n)
    Xte, _, _, _ = elw.dataset("9d", "test")
    return name, cost, p, em.emulate(Xtr, Ytr[:, p], Xte, tol=2e-4)[0], len(Xtr)


def main():
    Xte, Yte, K, _ = elw.dataset("9d", "test")
    with Pool(40) as pool:
        res = pool.map(fit, [(*s, p) for s in SETS for p in range(15)])
    pred, npts = {}, {}
    for name, cost, p, pr, n in res:
        pred.setdefault((name, cost), np.zeros_like(Yte))[:, p] = pr
        npts[(name, cost)] = n
    np.savez(os.path.join(BASE, "emulator_m3.npz"), K=K, truth=Yte, X=Xte,
             **{f"pred_{a}_{b}": v for (a, b), v in pred.items()})
    lines = ["One or three mu models per cosmology at the same cost (low res, 9D, z = 0, 100 test cosmologies);",
             "error = largest |D_emu - D_sim| in the k range in % of sqrt(P_ii P_jj); median / 95th percentile", ""]
    for specs, label in ((elw.MAIN, "main four"), (list(range(15)), "all 15")):
        lines.append(f"{label}:  design            cost  points   " +
                     "  ".join(f"k {lo:g}-{hi:g}: med / 95%" for lo, hi in elw.RANGES))
        for name, cost, v, n in SETS:
            e = 100 * np.abs(pred[(name, cost)] - Yte)[:, specs]
            cells = []
            for lo, hi in elw.RANGES:
                sel = (K > lo) & (K <= hi)
                m = e[:, :, sel].max(axis=(1, 2))
                cells.append(f"{np.median(m):6.3f} / {np.percentile(m, 95):6.3f}")
            what = f"{n} cosmo x {'1 mu' if name == 'm1' else '3 mu'}"
            lines.append(f"      {what:18s} {cost:5d}  {npts[(name, cost)]:5d}    " + "     ".join(cells))
        lines.append("")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(BASE, "emulator_m3_summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
