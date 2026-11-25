#!/usr/bin/env python3
"""How many cosmologies N does the production run need? An emulator test on a cheap stand-in for the simulations.

Stand-in for D = (P_mu - P_GR) / P_GR of the matter spectrum: halofit (Takahashi et al. 2012) of the linear CLASS
spectrum (Omega_cdm; h, A_s, n_s, Omega_b at Planck) with the growth of the flat w0wa background, GR and mu = 1 + A a^n
(GR initial conditions, as in the simulations), at z = 0 and 1, k = 0.01-1 h/Mpc. It has the right parameter
dependence (growth, Omega_m, w0wa, nonlinear transfer) but no bias operators and no noise, so it shows how the
emulator error falls with N, not the final error.

Training sets: the production design itself (run_production.make_design, nested Latin hypercube, 3 mu per cosmology)
for several N; test set: 300 other points from the same prior. Emulator: PCA of D(k, z) + one Gaussian process per
component (squared exponential, one length per parameter, fitted by maximum likelihood) in (Omega_cdm, w0, wa, n,
mu0_equiv) scaled to [0, 1]. Two versions: D itself, and D minus its linear part (G^2 - 1, G = D_mu / D_GR from the
growth equation, which costs nothing to compute at prediction time).

    python3 scripts/emulator_n_test.py          (rastaban, ~1 h on 40 cores) -> results/emulator_n_test/, figures/emulator_n_test.pdf
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq, minimize

import run_production as rp
import runs
from scan_planck import PLANCK

OUT = os.path.join(runs.ROOT, "results", "emulator_n_test")
NS = [25, 50, 100, 150, 200, 300]
ZS = [0.0, 1.0]
K = np.geomspace(0.01, 1.0, 40)
OB = PLANCK["cosmology_Omegab"]


# ---------------------------------------------------------------- linear spectrum (CLASS, LCDM, z = 0) on an Omega_cdm grid
def linear_table():
    path = os.path.join(OUT, "plin_table.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["oc"], d["k"], d["lnP"]
    ocs = np.linspace(*rp.RANGE["cosmology_OmegaCDM"], 9)
    lnP = []
    for oc in ocs:
        f = os.path.join(OUT, "input", f"plin_oc{oc:.5f}.txt")
        runs.write_input_power({**runs.PROJECT, **PLANCK, "cosmology_OmegaCDM": oc, "cosmology_w0": -1.0,
                                "cosmology_wa": 0.0}, f)
        k, P = np.loadtxt(f, unpack=True)
        lnP.append(np.interp(np.log(KH), np.log(k), np.log(P)))
    np.savez(path, oc=ocs, k=KH, lnP=np.array(lnP))
    return ocs, KH, np.array(lnP)


KH = np.geomspace(1e-4, 50, 1500)  # Fine grid for halofit's integrals


# ---------------------------------------------------------------- growth in flat w0wa with mu(a)
def background(om, w0, wa):
    ode = 1 - om
    de = lambda a: ode * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))
    E2 = lambda a: om / a ** 3 + de(a)
    w = lambda a: w0 + wa * (1 - a)
    return E2, de, w


def growth(om, w0, wa, A, n, zs):
    """The growth factor D(z) for mu = 1 + A a^n (A = 0: GR), D = a at a = 1e-3 (GR initial conditions)."""
    E2, de, w = background(om, w0, wa)

    def rhs(lna, y):
        a = np.exp(lna)
        e2 = E2(a)
        dlnE = 0.5 * (-3 * om / a ** 3 - 3 * (1 + w(a)) * de(a)) / e2
        return [y[1], -(2 + dlnE) * y[1] + 1.5 * om / a ** 3 / e2 * (1 + A * a ** n) * y[0]]

    a0 = 1e-3
    sol = solve_ivp(rhs, [np.log(a0), 0.0], [a0, a0], dense_output=True, rtol=1e-9, atol=1e-13)
    return sol.sol(np.log(1 / (1 + np.asarray(zs, float))))[0]


# ---------------------------------------------------------------- halofit (Takahashi et al. 2012)
def halofit(k, P, om_z, ode_z, w_z):
    D2 = k ** 3 * P / (2 * np.pi ** 2)
    lnk = np.log(k)

    def sig2(R, p=0):
        g = np.exp(-(k * R) ** 2)
        return np.trapz(D2 * g * (k * R) ** (2 * p), lnk)

    R = np.exp(-brentq(lambda x: np.log(sig2(np.exp(-x))), np.log(1e-3), np.log(50)))
    s0, s1, s2 = sig2(R), sig2(R, 1), sig2(R, 2)
    neff = -3 + 2 * s1 / s0
    C = (3 + neff) ** 2 + 4 * (s1 - s2) / s0  # Takahashi eq. A6 with the Gaussian window
    n, de = neff, ode_z * (1 + w_z)
    an = 10 ** (1.5222 + 2.8553 * n + 2.3706 * n ** 2 + 0.9903 * n ** 3 + 0.2250 * n ** 4 - 0.6038 * C + 0.1749 * de)
    bn = 10 ** (-0.5642 + 0.5864 * n + 0.5716 * n ** 2 - 1.5474 * C + 0.2279 * de)
    cn = 10 ** (0.3698 + 2.0404 * n + 0.8161 * n ** 2 + 0.5869 * C)
    gn = 0.1971 - 0.0843 * n + 0.8460 * C
    al = abs(6.0835 + 1.3373 * n - 0.1959 * n ** 2 - 5.5274 * C)
    be = 2.0379 - 0.7354 * n + 0.3157 * n ** 2 + 1.2490 * n ** 3 + 0.3980 * n ** 4 - 0.1682 * C
    nu = 10 ** (5.2105 + 3.6902 * n)
    f1, f2, f3 = om_z ** -0.0307, om_z ** -0.0585, om_z ** 0.0743
    y = k * R
    DQ = D2 * (1 + D2) ** be / (1 + al * D2) * np.exp(-(y / 4 + y ** 2 / 8))
    DH = an * y ** (3 * f1) / (1 + bn * y ** f2 + (cn * f3 * y) ** (3 - gn)) / (1 + nu / y ** 2)
    return (DQ + DH) * 2 * np.pi ** 2 / k ** 3


# ---------------------------------------------------------------- the stand-in for D
TABLE = None


def truth(row):
    """row = (c, model, oc, w0, wa, A, n, mu0_equiv) -> (D [len(ZS) * len(K)], D_linear [same])"""
    global TABLE
    if TABLE is None:
        TABLE = linear_table()
    ocs, kh, lnP = TABLE
    _, _, oc, w0, wa, A, n, _ = row
    om = oc + OB
    P0 = np.exp(CubicSpline(ocs, lnP, axis=0)(oc))  # LCDM, z = 0
    Dl0 = growth(om, -1.0, 0.0, 0.0, 1.0, [0.0])[0]
    Dg = growth(om, w0, wa, 0.0, 1.0, ZS)
    Dm = growth(om, w0, wa, A, n, ZS)
    E2, de, w = background(om, w0, wa)
    D, Dlin = [], []
    for i, z in enumerate(ZS):
        a = 1 / (1 + z)
        Pg = P0 * (Dg[i] / Dl0) ** 2
        om_z, ode_z = om / a ** 3 / E2(a), de(a) / E2(a)
        hg = halofit(kh, Pg, om_z, ode_z, w(a))
        hm = halofit(kh, Pg * (Dm[i] / Dg[i]) ** 2, om_z, ode_z, w(a))
        D.append(np.interp(np.log(K), np.log(kh), hm / hg - 1))
        Dlin.append(np.full(len(K), (Dm[i] / Dg[i]) ** 2 - 1))
    return np.concatenate(D), np.concatenate(Dlin)


# ---------------------------------------------------------------- emulator
LO = np.array([rp.RANGE["cosmology_OmegaCDM"][0], rp.RANGE["cosmology_w0"][0], rp.RANGE["cosmology_wa"][0],
               rp.N_RANGE[0], rp.MU0_RANGE[0]])
HI = np.array([rp.RANGE["cosmology_OmegaCDM"][1], rp.RANGE["cosmology_w0"][1], rp.RANGE["cosmology_wa"][1],
               rp.N_RANGE[1], rp.MU0_RANGE[1]])


def features(rows):
    return (np.array([[r[2], r[3], r[4], r[6], r[7]] for r in rows]) - LO) / (HI - LO)


def kernel(X1, X2, ell):
    d = (X1[:, None, :] - X2[None, :, :]) / ell
    return np.exp(-0.5 * np.sum(d ** 2, -1))


def fit_gp(X, y):
    """Squared-exponential GP with zero mean on standardised y; returns a predictor."""
    ys = y.std() or 1.0
    t = y / ys

    def nll(p):
        ell, noise = np.exp(p[:-1]), np.exp(p[-1])
        Kx = kernel(X, X, ell) + (noise + 1e-10) * np.eye(len(X))
        try:
            c = cho_factor(Kx, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        alpha = cho_solve(c, t)
        return 0.5 * t @ alpha + np.sum(np.log(np.diag(c[0])))

    best = None
    for start in (0.5, 1.5):
        p0 = np.r_[np.full(X.shape[1], np.log(start)), np.log(1e-6)]
        r = minimize(nll, p0, method="L-BFGS-B", bounds=[(np.log(0.03), np.log(30))] * X.shape[1]
                     + [(np.log(1e-10), np.log(1e-1))])
        if best is None or r.fun < best.fun:
            best = r
    ell, noise = np.exp(best.x[:-1]), np.exp(best.x[-1])
    c = cho_factor(kernel(X, X, ell) + (noise + 1e-10) * np.eye(len(X)), lower=True)
    alpha = cho_solve(c, t)
    return lambda Xs: ys * kernel(Xs, X, ell) @ alpha


def emulate(Xtr, Ytr, Xte, tol=1e-5):
    """PCA (components until the reconstruction error of the training set is < tol everywhere) + one GP each."""
    mean = Ytr.mean(0)
    U, S, Vt = np.linalg.svd(Ytr - mean, full_matrices=False)
    for nc in range(1, len(S) + 1):
        rec = (U[:, :nc] * S[:nc]) @ Vt[:nc]
        if np.max(np.abs(rec - (Ytr - mean))) < tol:
            break
    coeff = U[:, :nc] * S[:nc]
    pred = np.column_stack([fit_gp(Xtr, coeff[:, i])(Xte) for i in range(nc)])
    return mean + pred @ Vt[:nc], nc


def job(args):
    N, version = args
    tr, te = np.load(os.path.join(OUT, f"train_{N}.npz")), np.load(os.path.join(OUT, "test.npz"))
    Ytr = tr["D"] - (tr["Dlin"] if version == "residual" else 0)
    Yte_pred, nc = emulate(tr["X"], Ytr, te["X"])
    if version == "residual":
        Yte_pred = Yte_pred + te["Dlin"]
    return N, version, Yte_pred, nc


def design(N, seed):
    rows = rp.make_design(N, np.random.default_rng(seed))
    return [r for r in rows if r[1] != "GR"]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    linear_table()
    sets = {f"train_{N}": (N, 1000 + N) for N in NS}
    sets["test"] = (100, 999)
    todo = {k: v for k, v in sets.items() if not os.path.exists(os.path.join(OUT, f"{k}.npz"))}
    with Pool(min(40, len(todo) or 1)) as pool:
        designs = dict(zip(todo, pool.starmap(design, todo.values())))
    with Pool(40) as pool:
        for name, rows in designs.items():
            out = pool.map(truth, rows)
            np.savez(os.path.join(OUT, f"{name}.npz"), X=features(rows), rows=np.array([r[2:] for r in rows]),
                     D=np.array([o[0] for o in out]), Dlin=np.array([o[1] for o in out]))
            print("truth", name, len(rows), flush=True)
    with Pool(len(NS) * 2) as pool:
        res = pool.map(job, [(N, v) for N in NS for v in ("direct", "residual")])
    te = np.load(os.path.join(OUT, "test.npz"))
    np.savez(os.path.join(OUT, "predictions.npz"), K=K, ZS=ZS, NS=NS, truth=te["D"],
             **{f"{v}_{N}": p for N, v, p, _ in res}, **{f"nc_{v}_{N}": nc for N, v, _, nc in res})
    for N, v, p, nc in res:
        err = np.abs(p - te["D"]).reshape(len(p), len(ZS), len(K))
        print(f"N={N:4d} {v:9s} PCs={nc:2d}  z=0 max|err| (% of P): median {100 * np.median(err[:, 0].max(1)):.3f}"
              f"  95% {100 * np.percentile(err[:, 0].max(1), 95):.3f}  max {100 * err[:, 0].max():.3f}", flush=True)
