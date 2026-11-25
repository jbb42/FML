#!/usr/bin/env python3
"""How many cosmologies N does the production run need with the wide prior (design_lhs.py), one mu model per
cosmology, and (a) all 7 cosmological parameters varied (9 dimensions with n, mu0), (b) Omega_b and n_s fixed at
Planck (7 dimensions) or (c) also h fixed (6 dimensions: Omega_cold, sigma8, w0, wa, n, mu0)? The same cheap stand-in for D as emulator_n_test.py (halofit of the linear CLASS spectrum,
growth of the flat w0wa background with mu = 1 + A a^n; D = P_mu / P_GR - 1 of the matter spectrum at z = 0 and 1,
k = 0.01-1 h/Mpc; no bias operators, no noise), so it shows how the emulator error falls with N, not the final error.
The linear spectrum: CLASS (Omega_cdm, Omega_b, h, n_s) at z = 0, normalised so that the GR spectrum at z = 0 has the
design's sigma8.

Training sets: a Latin hypercube of 64 points extended to 128, 256, 512 with design_lhs.extend (so the nested sets
are exactly what extending the production design would give), and a fresh hypercube of 256 to check that extending
costs nothing. Test set: 300 points of another hypercube. Emulator: as emulator_n_test.py (PCA + one GP per component,
in the unit-cube coordinates), on D itself and on D minus its linear part.

    python3 scripts/emulator_n_test_wide.py       (rastaban, 40 cores) -> results/emulator_n_test_wide/
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

import design_lhs as dl
import emulator_n_test as nt
import runs
from scan_planck import PLANCK

OUT = os.path.join(runs.ROOT, "results", "emulator_n_test_wide")
VARIANTS = {"9d": (), "7d": ("Omega_b", "n_s"), "6d": ("Omega_b", "n_s", "h"),
            "8d_h": ("h",), "8d_Ob": ("Omega_b",), "8d_ns": ("n_s",), "7d_hOb": ("h", "Omega_b"), "7d_hns": ("h", "n_s")}
NS = [64, 128, 256, 512]
ZS, K, KH = nt.ZS, nt.K, nt.KH


def linear_spectrum(p, tag):
    """CLASS linear CDM + baryon P(k) at z = 0 (LCDM background, Planck A_s) on the grid KH."""
    f = os.path.join(OUT, "input", f"plin_{tag}.txt")
    runs.write_input_power({**runs.PROJECT, **PLANCK, "cosmology_OmegaCDM": p["Omega_cdm"],
                            "cosmology_Omegab": p["Omega_b"], "cosmology_h": p["h"], "cosmology_ns": p["n_s"],
                            "cosmology_w0": -1.0, "cosmology_wa": 0.0}, f)
    k, P = np.loadtxt(f, unpack=True)
    for g in (f, f.removesuffix(".txt") + "_class.ini"):  # only the interpolated spectrum is kept
        os.remove(g)
    return np.exp(np.interp(np.log(KH), np.log(k), np.log(P)))


def sigma8(P):
    x = 8.0 * KH
    W = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
    return np.sqrt(np.trapz(KH**3 * P * W**2 / (2 * np.pi**2), np.log(KH)))


def truth(args):
    """(unit-cube point, fixed, tag) -> (D, D_linear) [len(ZS) * len(K)] and the parameters."""
    u, fixed, tag = args
    p = dl.parameters(u, fixed)
    om = p["Omega_cdm"] + p["Omega_b"]
    P0 = linear_spectrum(p, tag)
    Dl0 = nt.growth(om, -1.0, 0.0, 0.0, 1.0, [0.0])[0]
    Dg0 = nt.growth(om, p["w0"], p["wa"], 0.0, 1.0, [0.0])[0]
    P0 = P0 * (p["sigma8"] / sigma8(P0 * (Dg0 / Dl0) ** 2)) ** 2  # sigma8 of the GR spectrum at z = 0
    Dg = nt.growth(om, p["w0"], p["wa"], 0.0, 1.0, ZS)
    Dm = nt.growth(om, p["w0"], p["wa"], p["A"], p["n"], ZS)
    E2, de, w = nt.background(om, p["w0"], p["wa"])
    D, Dlin = [], []
    for i, z in enumerate(ZS):
        a = 1 / (1 + z)
        Pg = P0 * (Dg[i] / Dl0) ** 2
        om_z, ode_z = om / a**3 / E2(a), de(a) / E2(a)
        hg = nt.halofit(KH, Pg, om_z, ode_z, w(a))
        hm = nt.halofit(KH, Pg * (Dm[i] / Dg[i]) ** 2, om_z, ode_z, w(a))
        D.append(np.interp(np.log(K), np.log(KH), hm / hg - 1))
        Dlin.append(np.full(len(K), (Dm[i] / Dg[i]) ** 2 - 1))
    return np.concatenate(D), np.concatenate(Dlin), [p[q] for q in sorted(p)]


def designs(variant):
    dim = len(dl.dimensions(VARIANTS[variant]))
    u = {64: dl.lhs(64, dim, 64)}
    for N in NS[1:]:
        u[N] = dl.extend(u[N // 2], 2, N)
    sets = {f"train_{N}": u[N] for N in NS}
    sets["fresh_256"] = dl.lhs(256, dim, 2560)
    sets["test"] = dl.lhs(300, dim, 999)
    return sets


def make_sets(variant):
    folder = os.path.join(OUT, variant)
    os.makedirs(folder, exist_ok=True)
    sets = designs(variant)
    # the training sets are nested: compute the truth once for the largest and fresh/test separately
    for name, u in (("train_512", sets["train_512"]), ("fresh_256", sets["fresh_256"]), ("test", sets["test"])):
        path = os.path.join(folder, f"{name}.npz")
        if os.path.exists(path):
            continue
        with Pool(40) as pool:
            out = pool.map(truth, [(x, VARIANTS[variant], f"{variant}_{name}_{i}") for i, x in enumerate(u)])
        np.savez(path, X=u, D=np.array([o[0] for o in out]), Dlin=np.array([o[1] for o in out]),
                 params=np.array([o[2] for o in out]))
        print(variant, "truth", name, len(u), flush=True)


def job(args):
    variant, name, N, version = args
    folder = os.path.join(OUT, variant)
    tr, te = np.load(os.path.join(folder, f"{name}.npz")), np.load(os.path.join(folder, "test.npz"))
    X, D, Dlin = tr["X"][:N], tr["D"][:N], tr["Dlin"][:N]  # the first N of the nested set
    Ytr = D - (Dlin if version == "residual" else 0)
    pred, nc = nt.emulate(X, Ytr, te["X"])
    if version == "residual":
        pred = pred + te["Dlin"]
    return variant, name, N, version, pred, nc


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.makedirs(os.path.join(OUT, "input"), exist_ok=True)
    chosen = [a for a in sys.argv[1:] if a in VARIANTS] or list(VARIANTS)  # e.g. emulator_n_test_wide.py 6d
    for v in chosen:
        make_sets(v)
    jobs = [(v, "train_512", N, ver) for v in chosen for N in NS for ver in ("direct", "residual")]
    jobs += [(v, "fresh_256", 256, ver) for v in chosen for ver in ("direct", "residual")]
    with Pool(len(jobs)) as pool:
        res = pool.map(job, jobs)
    lines = ["Emulator error on the 300 test points, max over k of |D_emu - D| in % of P (z = 0 and z = 1)",
             "train = the hypercube of 64 extended by doubling; fresh = a new hypercube of 256", ""]
    store = {}
    for variant, name, N, version, pred, nc in res:
        te = np.load(os.path.join(OUT, variant, "test.npz"))
        err = 100 * np.abs(pred - te["D"]).reshape(len(pred), len(ZS), len(K))
        store[f"{variant}_{name}_{N}_{version}"] = pred
        z0, z1 = err[:, 0].max(1), err[:, 1].max(1)
        lines.append(f"{variant} {'train' if name.startswith('train') else 'fresh'} N={N:4d} {version:9s} PCs={nc:2d}  "
                     f"z=0: median {np.median(z0):.3f}  95% {np.percentile(z0, 95):.3f}  max {z0.max():.3f}   "
                     f"z=1: median {np.median(z1):.3f}  95% {np.percentile(z1, 95):.3f}  max {z1.max():.3f}")
    np.savez(os.path.join(OUT, f"predictions_{'_'.join(chosen)}.npz"), K=K, ZS=ZS, **store)
    text = "\n".join(lines)
    print(text, flush=True)
    open(os.path.join(OUT, f"summary_{'_'.join(chosen)}.txt"), "w").write(text + "\n")
