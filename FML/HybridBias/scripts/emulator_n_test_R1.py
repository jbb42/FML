#!/usr/bin/env python3
"""Halofit N-test (as emulator_n_test_wide.py, 9 dimensions) with the rectangular mu prior R1: n in [1, 4] and
A in [-0.5, 0.5] uniform (the unit-cube coordinates of n and A), instead of n uniform and mu0_equiv uniform between
its n-dependent limits (DESI 3 sigma and |A| <= 0.5). The same unit-cube points as variant 9d (same seeds), so only the
mapping of the two mu coordinates differs.

Compared:
  9d     current mapping, on its own test set (from emulator_n_test_wide.py)
  9d_R1  R1 mapping, on its own test set
  common: the R1 test points inside the current prior (DESI 3 sigma), predicted by both emulators (the 9d emulator at
          the same physical points, its unit-cube coordinates from the inverse of the current mapping)

    OMP_NUM_THREADS=1 python3 scripts/emulator_n_test_R1.py   -> results/emulator_n_test_wide/9d_R1/, summary_R1.txt
"""
import os
from multiprocessing import Pool

import numpy as np

import design_lhs as dl
import emulator_n_test as nt
import emulator_n_test_wide as ent

V = "9d_R1"
FOLDER = os.path.join(ent.OUT, V)
_current = dl.parameters


def parameters_R1(u_row, fixed=()):
    p = _current(u_row, fixed)
    p["n"] = 1.0 + 3.0 * u_row[-2]
    p["A"] = -0.5 + 1.0 * u_row[-1]
    p["mu0_equiv"] = dl.mu0_equiv(p["A"], p["n"])
    return p


def inverse_current(p):
    """Physical (n, mu0_equiv) -> unit-cube coordinates of the current mapping (None if outside the current prior)."""
    n, m = p["n"], p["mu0_equiv"]
    lo, hi = max(dl.MU[1][1], dl.mu0_equiv(-dl.A_MAX, n)), min(dl.MU[1][2], dl.mu0_equiv(dl.A_MAX, n))
    if not lo <= m <= hi:
        return None
    return (n - dl.MU[0][1]) / (dl.MU[0][2] - dl.MU[0][1]), (m - lo) / (hi - lo)


def job(args):
    name, N, which, Xte, Dte, Dlin_te = args
    folder = FOLDER if which == "R1" else os.path.join(ent.OUT, "9d")
    tr = np.load(os.path.join(folder, f"{name}.npz"))
    X, D, Dlin = tr["X"][:N], tr["D"][:N], tr["Dlin"][:N]
    pred, _ = nt.emulate(X, D - Dlin, Xte)  # the residual version (the better one)
    return name, N, which, 100 * np.abs(pred + Dlin_te - Dte).reshape(len(Dte), len(ent.ZS), len(ent.K)).max(2)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    dl.parameters = parameters_R1  # inherited by the worker processes (fork)
    ent.VARIANTS[V] = ()
    ent.make_sets(V)
    dl.parameters = _current
    te_R1 = np.load(os.path.join(FOLDER, "test.npz"))
    te_9d = np.load(os.path.join(ent.OUT, "9d", "test.npz"))
    # the R1 test points inside the current prior, with their current unit-cube coordinates
    keys = sorted(parameters_R1(te_R1["X"][0]))
    inside, X9 = [], []
    for i, (u, par) in enumerate(zip(te_R1["X"], te_R1["params"])):
        p = dict(zip(keys, par))
        uc = inverse_current(p)
        if uc is not None:
            inside.append(i)
            X9.append(np.concatenate([u[:-2], uc]))
    inside, X9 = np.array(inside), np.array(X9)
    jobs = []
    for N in ent.NS:
        jobs.append(("train_512", N, "R1", te_R1["X"], te_R1["D"], te_R1["Dlin"]))
        jobs.append(("train_512", N, "9d", te_9d["X"], te_9d["D"], te_9d["Dlin"]))
        jobs.append(("train_512", N, "R1_common", te_R1["X"][inside], te_R1["D"][inside], te_R1["Dlin"][inside]))
        jobs.append(("train_512", N, "9d_common", X9, te_R1["D"][inside], te_R1["Dlin"][inside]))
    with Pool(len(jobs)) as pool:
        res = pool.map(job, [(n, N, w.replace("_common", ""), a, b, c) for n, N, w, a, b, c in jobs])
    lines = ["Rectangular mu prior R1 (n in [1, 4], A in [-0.5, 0.5]) against the current mapping (n, mu0_equiv between "
             "its n-dependent limits); halofit stand-in, 9D, residual version; max over k of |D_emu - D| in % of P",
             f"common: the {len(inside)} of 300 R1 test points inside the current prior, both emulators", ""]
    for (name, N, which, *_), (_, _, _, err) in zip(jobs, res):
        lines.append(f"{which:10s} N={N:4d}  z=0: median {np.median(err[:, 0]):.3f}  95% {np.percentile(err[:, 0], 95):.3f}"
                     f"  max {err[:, 0].max():.3f}   z=1: median {np.median(err[:, 1]):.3f}  95% "
                     f"{np.percentile(err[:, 1], 95):.3f}  max {err[:, 1].max():.3f}")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(ent.OUT, "summary_R1.txt"), "w").write(text + "\n")
