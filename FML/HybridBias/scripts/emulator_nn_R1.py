#!/usr/bin/env python3
"""The physics-inspired NN emulator of emulator_nn_supplement.py ("NN-resid": per-(spectrum, k) least-squares baseline
on the linear-growth features [G^2 - 1, G^4 - 1], G = D_mu / D_GR at the snapshot redshift, plus a 5-fold ensemble of
CosmoPower-style residual MLPs on the remainder), unchanged, on the proposed production prior (run_lowres_R1.py, 9D:
Omega_cold, Omega_b, h, n_s, sigma8, w0, wa, n, A). Compared, on the same training and test sets:
    GP        PCA + GPs on the unit-cube coordinates (emulator_lowres_R1.py; its saved predictions)
    GP-resid  the same growth baseline, PCA + GPs on the remainder (separates the baseline from the network)
    NN-resid  emulator_nn_supplement.fit_joint_residual
Sets: R1 at z = 0 (N = 64 ... 1024) and R1z at z = 1.5, 1, 0.5 (N = 64 ... 256).

    OMP_NUM_THREADS=1 python3 scripts/emulator_nn_R1.py   -> results/lowres_wide/emulator_nn_R1_summary.txt, emulator_nn_R1.npz
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

import emulator_lowres_wide as elw  # noqa: E402
import emulator_n_test as em  # noqa: E402
import emulator_nn_supplement as nns  # noqa: E402
import run_production as rp  # noqa: E402
from run_lowres_wide import BASE  # noqa: E402

SETS = [("R1", 0.0, [64, 128, 256, 512, 1024])] + [("R1z", z, [64, 128, 256]) for z in (1.5, 1.0, 0.5)]


def dataset(v, s, z, nmax=None):
    """As emulator_lowres_wide.dataset at redshift z, also returning the growth features of each kept cosmology."""
    rows = rp.read_design_wide(os.path.join(BASE, v, s, "design.txt"))
    cs = sorted({r[0] for r in rows})[:nmax]
    X, Y, G, K = [], [], [], None
    for c in cs:
        f = [os.path.join(BASE, v, s, f"c{c:03d}", m, f"snapshot_TestSim_z{z:.3f}", f"hybridbias_cv_z{z:.3f}.txt")
             for m in ("GR", "mu0")]
        if not all(os.path.exists(x) for x in f):
            continue
        g, p = (np.loadtxt(x) for x in f)
        k, g, p = g[:, 0], g[:, 2:17].T, p[:, 2:17].T
        sel = (k > elw.KMIN) & (k <= elw.KMAX)
        diag = [np.abs(g[elw.PAIRS.index((i, i))]) for i in range(5)]
        norm = np.array([np.sqrt(diag[i] * diag[j]) for i, j in elw.PAIRS])
        par, u = next((pp, uu) for cc, m, pp, uu in rows if cc == c and m == "mu0")
        om = par["Omega_cdm"] + par["Omega_b"]
        ratio = (em.growth(om, par["w0"], par["wa"], par["A"], par["n"], [z])[0]
                 / em.growth(om, par["w0"], par["wa"], 0.0, 1.0, [z])[0])
        X.append(u)
        Y.append(((p - g) / norm)[:, sel])
        G.append([ratio ** 2 - 1, ratio ** 4 - 1])
        K = k[sel]
    return np.array(X), np.array(Y), np.array(G), K


def nn_job(args):
    v, z, N = args
    X, Y, G, _ = dataset(v, "train", z, N)
    Xte, _, Gte, _ = dataset(v, "test", z)
    return ("NN", v, z, N), nns.fit_joint_residual(X, Y, G, Xte, Gte)


def gp_job(args):
    v, z, N, p = args
    X, Y, G, _ = dataset(v, "train", z, N)
    Xte, _, Gte, _ = dataset(v, "test", z)
    coef, *_ = np.linalg.lstsq(G, Y[:, p], rcond=None)
    pred = em.emulate(X, Y[:, p] - G @ coef, Xte, tol=2e-4)[0]
    return ("GPres", v, z, N, p), pred + Gte @ coef


def old_gp(v, z):
    tag = v if v == "R1" else f"{v}_z{z:g}"
    return np.load(os.path.join(BASE, f"emulator_{tag}.npz"))


if __name__ == "__main__":
    tests = {(v, z): dataset(v, "test", z) for v, z, _ in SETS}
    jobs_nn = [(v, z, N) for v, z, Ns in SETS for N in Ns]
    jobs_gp = [(v, z, N, p) for v, z, Ns in SETS for N in Ns for p in range(15)]
    with Pool(38) as pool:
        res_nn = pool.map_async(nn_job, jobs_nn)  # the long ones first
        res_gp = pool.map(gp_job, jobs_gp)
        res_nn = res_nn.get()
    pred = {}
    for key, pr in res_nn:
        pred[key] = pr
    for (name, v, z, N, p), pr in res_gp:
        pred.setdefault((name, v, z, N), np.zeros_like(tests[(v, z)][1]))[:, p] = pr
    lines = ["Physics-inspired NN (emulator_nn_supplement.py NN-resid) on the proposed production prior (R1, 9D, low res);",
             "largest |D_emu - D_sim| in the k range, main four spectra, % of sqrt(P_ii P_jj); median / 95% over the test "
             "cosmologies", ""]
    save = {}
    for v, z, Ns in SETS:
        Xte, Yte, _, K = tests[(v, z)]
        gp = old_gp(v, z)
        assert np.allclose(gp["truth"], Yte), "test sets differ"
        lines.append(f"{v} z = {z:g} ({len(Yte)} test cosmologies)    N     " +
                     "   ".join(f"k {lo:g}-{hi:g}: GP / GP-resid / NN-resid" for lo, hi in elw.RANGES))
        for N in Ns:
            methods = {"GP": gp[f"pred_{N}"], "GPres": pred[("GPres", v, z, N)], "NN": pred[("NN", v, z, N)]}
            cells = []
            for lo, hi in elw.RANGES:
                sel = (K > lo) & (K <= hi)
                parts = []
                for name, pr in methods.items():
                    m = 100 * np.abs(pr - Yte)[:, elw.MAIN][:, :, sel].max(axis=(1, 2))
                    parts.append(f"{np.median(m):.3f}/{np.percentile(m, 95):.2f}")
                cells.append("  ".join(parts))
            lines.append(f"{'':34s}{N:5d}   " + "   |   ".join(cells))
            save[f"{v}_z{z:g}_GPres_{N}"] = methods["GPres"]
            save[f"{v}_z{z:g}_NN_{N}"] = methods["NN"]
        lines.append("")
    np.savez(os.path.join(BASE, "emulator_nn_R1.npz"), **save)
    text = "\n".join(lines)
    print(text)
    open(os.path.join(BASE, "emulator_nn_R1_summary.txt"), "w").write(text + "\n")
