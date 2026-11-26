#!/usr/bin/env python3
"""How many training cosmologies N does the emulator need? Tests on a cheap stand-in for the simulations (2026-11-18 to 24).

Stand-in for D = P_mu / P_GR - 1 of the matter spectrum: halofit (Takahashi et al. 2012) of the linear CLASS spectrum,
with the growth of the flat w0wa background in GR and with mu = 1 + A a^n (GR initial conditions, as in the
simulations), at z = 0 and 1, k = 0.01-1 h/Mpc. It has the right parameter dependence (growth, Omega_m, w0wa,
nonlinear transfer) but no bias operators and no noise, so it shows how the emulator error falls with N, not the final
error. Emulator (core/emulator.py emulate): PCA of D(k, z) + one Gaussian process per component, in unit-cube
coordinates; "direct" emulates D, "residual" D minus its linear part G^2 - 1 (G = D_mu / D_GR from the growth equation,
which costs nothing at prediction time). Errors: per test point the largest |D_emu - D| over k, in % of P_GR.

    python3 studies/emulator_halofit.py COMMAND
  v0           (2026-11-18; was scripts/emulator_n_test.py) The first production design, v0: Omega_cdm (then Planck
               +- 5 sigma), w0, wa in a Latin hypercube, 3 mu models per cosmology in (n, mu0_equiv) (core/design.py
               make_design_v0); h, A_s, n_s, Omega_b at Planck. N = 25-300 cosmologies; test: 100 others (300 mu models).
               -> results/emulator_n_test/: train_N.npz, test.npz, plin_table.npz, predictions.npz; the table (run.log)
  wide [VARIANT ...]  (2026-11-23; was scripts/emulator_n_test_wide.py) Prior v1 (core/design.py), one mu model per
               cosmology, all 9 parameters varied or some fixed at Planck (VARIANTS; default all). Training: a Latin
               hypercube of 64 extended by doubling to 512 (design.extend: exactly what extending the production design
               gives; the first N points are the set of N); a fresh hypercube of 256, to see what extending costs; test:
               300 points of another hypercube. The linear spectrum is normalised to the point's sigma8 (GR, z = 0).
               -> results/emulator_n_test_wide/<variant>/{train_512,fresh_256,test}.npz, predictions_<variants>.npz,
                  summary_<variants>.txt
  R1           (2026-11-24; was scripts/emulator_n_test_R1.py) 9d with the rectangular mu prior R1, n in [1, 4] and
               A in [-0.5, 0.5] (as prior v2) instead of mu0_equiv between its n-dependent limits; the same unit-cube
               points as 9d. Residual version; R1 and 9d on their own test sets, and both on the R1 test points inside
               the v1 prior ("common"; the 9d emulator at their v1 unit-cube coordinates).
               -> results/emulator_n_test_wide/9d_R1/, summary_R1.txt
  plot         (was scripts/plot_emulator_n_test.py and plot_emulator_n_test_wide.py)
               -> figures/emulator_n_test.pdf: error against N (median, 95%), z = 0 and 1, direct and residual; error
                  against k at N = 150
               -> figures/emulator_n_test_wide.pdf: 95% and median against N for every variant (residual); the
                  extended hypercube against a fresh one at N = 256

Findings (95% over the test points of the largest error at k = 0.01-1, z = 0, % of P_GR):
  v0: N = 25, 50, 100, 150, 200, 300: direct 0.72, 0.39, 0.20, 0.12, 0.080, 0.065; residual 0.71, 0.30, 0.13, 0.11,
      0.085, 0.060 (and its largest errors are 1.5x smaller): the error falls about as 1 / N.
  wide, residual, N = 64, 128, 256, 512: 9d 0.97, 0.51, 0.35, 0.21 (z = 1: about half); 8d 0.87-0.98, 0.41-0.45,
      0.22-0.27, 0.15-0.16; 7d 0.63-0.76, 0.31-0.41, 0.23-0.25, 0.18-0.19; 6d 0.65, 0.36, 0.20, 0.13. Fixing parameters
      at Planck gains at most a factor 1.6; the residual version is 1.5-2x better than the direct one in 9d.
      Extending the hypercube costs nothing: at N = 256 the extended design and a fresh one agree (9d 0.35 / 0.34).
  R1: on its own test set worse at small N (N = 64: 1.25 against 0.95 for 9d; 256: 0.45 / 0.35) from the strong mu
      models it adds (large |A| at small n), equal at N = 512 (0.19 / 0.21); on the 291 common points as good or
      better (N = 512: 0.15 against 0.21).
"""
import os
import sys
from functools import lru_cache
from glob import glob
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")  # One thread per process (numpy and CLASS): the pools fill the cores
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
import design  # noqa: E402
import emulator  # noqa: E402
import plots  # noqa: E402
import runs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (after plots, which selects the Agg backend)

ZS, K = [0.0, 1.0], np.geomspace(0.01, 1.0, 40)  # The redshifts and k (h/Mpc) of D
KH = np.geomspace(1e-4, 50, 1500)  # The fine grid of the linear spectra, for halofit's integrals
VERSIONS = ("direct", "residual")
PROCESSES = 8  # Per pool (shared machine; the old scripts used 40)
# v0: Omega_cdm was Planck +- 5 sigma then (run_production.py of 2026-11-18); RANGE_V0 has been widened to BACCO since
OUT_V0 = os.path.join(runs.ROOT, "results", "emulator_n_test")
NS_V0 = [25, 50, 100, 150, 200, 300]
OC = (runs.PLANCK["cosmology_OmegaCDM"] - 5 * 0.0073, runs.PLANCK["cosmology_OmegaCDM"] + 5 * 0.0073)
R0 = design.RANGE_V0
LO, HI = np.array([OC, R0["w0"], R0["wa"], R0["n"], R0["mu0_equiv"]]).T  # Unit-cube coordinates of v0's inputs
# wide: prior v1 with these parameters fixed at Planck
OUT_WIDE = os.path.join(runs.ROOT, "results", "emulator_n_test_wide")
NS_WIDE = [64, 128, 256, 512]
VARIANTS = {"9d": (), "7d": ("Omega_b", "n_s"), "6d": ("Omega_b", "n_s", "h"), "8d_h": ("h",), "8d_Ob": ("Omega_b",),
            "8d_ns": ("n_s",), "7d_hOb": ("h", "Omega_b"), "7d_hns": ("h", "n_s")}


# ---------------------------------------------------------------------------------------------- the stand-in for D
def halofit(k, P, om_z, ode_z, w_z):
    """Takahashi et al. (2012) nonlinear P(k) from the linear P on the grid k, at Omega_m(z), Omega_DE(z), w(z)."""
    D2 = k ** 3 * P / (2 * np.pi ** 2)
    lnk = np.log(k)

    def sig2(R, p=0):
        return np.trapz(D2 * np.exp(-(k * R) ** 2) * (k * R) ** (2 * p), lnk)

    R = np.exp(-brentq(lambda x: np.log(sig2(np.exp(-x))), np.log(1e-3), np.log(50)))
    s0, s1, s2 = sig2(R), sig2(R, 1), sig2(R, 2)
    n = -3 + 2 * s1 / s0  # n_eff
    C = (3 + n) ** 2 + 4 * (s1 - s2) / s0  # Takahashi eq. A6 with the Gaussian window
    de = ode_z * (1 + w_z)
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


def stand_in(P0, om, w0, wa, A, n):
    """D = P_mu / P_GR - 1 (halofit) and its linear part G^2 - 1, each [len(ZS) * len(K)], from the linear LCDM
    spectrum P0 at z = 0 on KH, scaled to z with the GR growth of the w0wa background."""
    Dl0 = design.growth([0.0], om=om)[0][0]  # LCDM
    Dg, Dm = (design.growth(ZS, A_, n_, om, w0, wa)[0] for A_, n_ in ((0.0, 1.0), (A, n)))
    D, Dlin = [], []
    for i, z in enumerate(ZS):
        a = 1 / (1 + z)
        de = (1 - om) * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))  # Omega_DE(a) E(a)^2
        E2 = om / a ** 3 + de
        Pg, G2 = P0 * (Dg[i] / Dl0) ** 2, (Dm[i] / Dg[i]) ** 2
        hg, hm = (halofit(KH, P, om / a ** 3 / E2, de / E2, w0 + wa * (1 - a)) for P in (Pg, Pg * G2))
        D.append(np.interp(np.log(K), np.log(KH), hm / hg - 1))
        Dlin.append(np.full(len(K), G2 - 1))
    return np.concatenate(D), np.concatenate(Dlin)


@lru_cache(maxsize=1)
def linear_table():
    """v0: ln P of CLASS (LCDM, Planck, z = 0) on KH at 9 values of Omega_cdm in OC (cached in plin_table.npz)."""
    path = os.path.join(OUT_V0, "plin_table.npz")
    if not os.path.exists(path):
        lnP = []
        for oc in np.linspace(*OC, 9):
            f = os.path.join(OUT_V0, "input", f"plin_oc{oc:.5f}.txt")
            runs.write_input_power({**runs.PROJECT, **runs.PLANCK, "cosmology_OmegaCDM": oc}, f)
            k, P = np.loadtxt(f, unpack=True)
            lnP.append(np.interp(np.log(KH), np.log(k), np.log(P)))
        np.savez(path, oc=np.linspace(*OC, 9), k=KH, lnP=np.array(lnP))
    d = np.load(path)
    return d["oc"], d["lnP"]


def truth_v0(row):
    """(Omega_cdm, w0, wa, A, n, mu0_equiv) -> D, D_linear (the linear spectrum interpolated in the table)."""
    oc, w0, wa, A, n, _ = row
    ocs, lnP = linear_table()
    return stand_in(np.exp(CubicSpline(ocs, lnP, axis=0)(oc)), oc + runs.PLANCK["cosmology_Omegab"], w0, wa, A, n)


def design_v0(N, seed):
    """The mu rows (Omega_cdm, w0, wa, A, n, mu0_equiv) of design v0 with 3 mu models per cosmology, Omega_cdm mapped
    from RANGE_V0 to OC. (The points of the saved sets came from the scipy before 2026-11-19, whose 'random-cd'
    hypercubes differ, so they are not reproduced exactly.)"""
    lo, hi = R0["Omega_cdm"]
    rows = np.array([r[2:] for r in design.make_design_v0(N, np.random.default_rng(seed), M=3) if r[1] != "GR"])
    rows[:, 0] = np.round(OC[0] + (rows[:, 0] - lo) / (hi - lo) * (OC[1] - OC[0]), 6)
    return rows


# Prior v1 (2026-11-23), the wide prior before the production one (also used by studies/emulator_lowres.py): as
# core/design.py, but w0 [-1.4, -0.6] and wa [-1.45, 0.87] (Planck +-5 sigma; wa scaled up to -0.13 - w0), and instead
# of A the equivalent DESI mu0 within its 3 sigma limits [-1.08, 0.71], further limited at each n so that |A| <= 0.5
PRIOR_V1 = design.PRIOR[:5] + [("w0", -1.4, -0.6), ("wa", -1.45, 0.87), ("n", 1.0, 4.0), ("mu0_equiv", -1.08, 0.71)]


def dimensions_v1(fixed=()):
    return [name for name, _, _ in PRIOR_V1 if name not in fixed]


def parameters_v1(u, fixed=()):
    """One point of the unit cube -> the parameters of prior v1 (as design.parameters)."""
    x, p = dict(zip(dimensions_v1(fixed), u)), {}
    for name, lo, hi in PRIOR_V1:
        if name == "wa":
            hi = min(hi, design.W0WA_MAX - p["w0"])
        elif name == "mu0_equiv":
            lo, hi = max(lo, design.mu0_equiv(-design.A_MAX, p["n"])), min(hi, design.mu0_equiv(design.A_MAX, p["n"]))
        p[name] = design.PLANCK_VALUES[name] if name in fixed else lo + x[name] * (hi - lo)
    p["A"] = design.A_from_mu0(p["mu0_equiv"], p["n"])
    p["Omega_cdm"] = p.pop("Omega_cold") - p["Omega_b"]
    return p


def parameters(u, variant):
    """A unit-cube point -> parameters: prior v1 with VARIANTS[variant] fixed at Planck; "9d_R1": prior v1 with
    n = 1 + 3 u and A = -0.5 + u in the last two coordinates (the rectangle R1)."""
    if variant != "9d_R1":
        return parameters_v1(u, VARIANTS[variant])
    p = parameters_v1(u)
    p.update(n=1.0 + 3.0 * u[-2], A=-0.5 + u[-1])
    return {**p, "mu0_equiv": design.mu0_equiv(p["A"], p["n"])}


def linear_spectrum(p, tag):
    """wide: CLASS linear CDM + baryon P(k) at z = 0 (LCDM, Planck A_s) on KH (the CLASS files are deleted)."""
    f = os.path.join(OUT_WIDE, "input", f"plin_{tag}.txt")
    runs.write_input_power({**runs.PROJECT, **runs.PLANCK, "cosmology_OmegaCDM": p["Omega_cdm"],
                            "cosmology_Omegab": p["Omega_b"], "cosmology_h": p["h"], "cosmology_ns": p["n_s"]}, f)
    k, P = np.loadtxt(f, unpack=True)
    for g in (f, f.removesuffix(".txt") + "_class.ini"):
        os.remove(g)
    return np.exp(np.interp(np.log(KH), np.log(k), np.log(P)))


def sigma8(P):
    """sigma8 of a linear spectrum on KH."""
    x = 8.0 * KH
    W = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
    return np.sqrt(np.trapz(KH**3 * P * W**2 / (2 * np.pi**2), np.log(KH)))


def truth_wide(args):
    """(unit-cube point, variant, tag) -> D, D_linear and the parameters (sorted by name). The linear spectrum is
    normalised so that the GR spectrum at z = 0 has the point's sigma8."""
    u, variant, tag = args
    p = parameters(u, variant)
    om = p["Omega_cdm"] + p["Omega_b"]
    P0 = linear_spectrum(p, tag)
    G0 = design.growth([0.0], om=om, w0=p["w0"], wa=p["wa"])[0][0] / design.growth([0.0], om=om)[0][0]
    P0 = P0 * (p["sigma8"] / sigma8(P0 * G0 ** 2)) ** 2
    return (*stand_in(P0, om, p["w0"], p["wa"], p["A"], p["n"]), [p[q] for q in sorted(p)])


def make_sets(variant):
    """wide: the truth of the training, fresh and test sets of a variant (each unless saved already)."""
    dim = len(dimensions_v1(VARIANTS.get(variant, ())))

    def extended():  # 64 points doubled to 512
        u = design.lhs(64, dim, 64)
        while len(u) < 512:
            u = design.extend(u, 2, 2 * len(u))
        return u

    for name, points in (("train_512", extended), ("fresh_256", lambda: design.lhs(256, dim, 2560)),
                         ("test", lambda: design.lhs(300, dim, 999))):
        path = os.path.join(OUT_WIDE, variant, f"{name}.npz")
        if not os.path.exists(path):
            u = points()
            with Pool(PROCESSES) as pool:
                D, Dlin, params = map(np.array, zip(*pool.map(truth_wide, [(x, variant, f"{variant}_{name}_{i}")
                                                                          for i, x in enumerate(u)])))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez(path, X=u, D=D, Dlin=Dlin, params=params)
            print(variant, "truth", name, len(u), flush=True)


# ---------------------------------------------------------------------------------------------- emulators and errors
def fit(args):
    """(training set file, N (its first N points; None: all), version, test inputs, test D_linear) -> the emulator's
    prediction of D at the test points, number of principal components."""
    train, N, version, Xte, Dlin_te = args
    tr, residual = np.load(train), version == "residual"
    pred, nc = emulator.emulate(tr["X"][:N], tr["D"][:N] - (tr["Dlin"][:N] if residual else 0), Xte)
    return pred + (Dlin_te if residual else 0), nc


def errors(pred, D):
    """|D_emu - D| in % of P_GR [test point, z, k]."""
    return 100 * np.abs(pred - D).reshape(len(D), len(ZS), len(K))


def stats(e):
    """Median, 95% and max over the test points of e [test point, z], at each z."""
    return "   ".join(f"z={z:g}: median {np.median(e[:, i]):.3f}  95% {np.percentile(e[:, i], 95):.3f}  "
                      f"max {e[:, i].max():.3f}" for i, z in enumerate(ZS))


def report(path, lines):
    text = "\n".join(lines)
    print(text, flush=True)
    open(path, "w").write(text + "\n")


# ---------------------------------------------------------------------------------------------- commands
def v0():
    linear_table()  # Before the pool, so the workers inherit it
    sets = {**{f"train_{N}": (N, 1000 + N) for N in NS_V0}, "test": (100, 999)}
    todo = {name: s for name, s in sets.items() if not os.path.exists(os.path.join(OUT_V0, f"{name}.npz"))}
    with Pool(PROCESSES) as pool:
        for name, rows in zip(todo, pool.starmap(design_v0, todo.values())):
            D, Dlin = map(np.array, zip(*pool.map(truth_v0, rows)))
            np.savez(os.path.join(OUT_V0, f"{name}.npz"), X=(rows[:, [0, 1, 2, 4, 5]] - LO) / (HI - LO), rows=rows,
                     D=D, Dlin=Dlin)
            print("truth", name, len(rows), flush=True)
        te = np.load(os.path.join(OUT_V0, "test.npz"))
        jobs = [(N, v) for N in NS_V0 for v in VERSIONS]
        res = pool.map(fit, [(os.path.join(OUT_V0, f"train_{N}.npz"), None, v, te["X"], te["Dlin"]) for N, v in jobs])
    np.savez(os.path.join(OUT_V0, "predictions.npz"), K=K, ZS=ZS, NS=NS_V0, truth=te["D"],
             **{f"{v}_{N}": p for (N, v), (p, _) in zip(jobs, res)},
             **{f"nc_{v}_{N}": nc for (N, v), (_, nc) in zip(jobs, res)})
    for (N, v), (p, nc) in zip(jobs, res):
        e = errors(p, te["D"]).max(2)[:, 0]
        print(f"N={N:4d} {v:9s} PCs={nc:2d}  z=0 max|err| (% of P): median {np.median(e):.3f}  "
              f"95% {np.percentile(e, 95):.3f}  max {e.max():.3f}", flush=True)


def wide(chosen):
    chosen = [a for a in chosen if a in VARIANTS] or list(VARIANTS)  # e.g. wide 6d
    for v in chosen:
        make_sets(v)
    test = {v: np.load(os.path.join(OUT_WIDE, v, "test.npz")) for v in chosen}
    jobs = [(v, "train_512", N, ver) for v in chosen for N in NS_WIDE for ver in VERSIONS]
    jobs += [(v, "fresh_256", 256, ver) for v in chosen for ver in VERSIONS]
    with Pool(PROCESSES) as pool:
        res = pool.map(fit, [(os.path.join(OUT_WIDE, v, f"{name}.npz"), N, ver, test[v]["X"], test[v]["Dlin"])
                             for v, name, N, ver in jobs])
    np.savez(os.path.join(OUT_WIDE, f"predictions_{'_'.join(chosen)}.npz"), K=K, ZS=ZS,
             **{f"{v}_{name}_{N}_{ver}": pred for (v, name, N, ver), (pred, _) in zip(jobs, res)})
    report(os.path.join(OUT_WIDE, f"summary_{'_'.join(chosen)}.txt"),
           ["Emulator error on the 300 test points, max over k of |D_emu - D| in % of P (z = 0 and z = 1)",
            "train = the hypercube of 64 extended by doubling; fresh = a new hypercube of 256", ""]
           + [f"{v} {name[:5]} N={N:4d} {ver:9s} PCs={nc:2d}  " + stats(errors(pred, test[v]["D"]).max(2))
              for (v, name, N, ver), (pred, nc) in zip(jobs, res)])


def inverse_v1(n, m):
    """The unit-cube coordinates of (n, mu0_equiv) in prior v1 (None outside it)."""
    (_, n_lo, n_hi), (_, m_lo, m_hi) = PRIOR_V1[-2:]
    lo, hi = max(m_lo, design.mu0_equiv(-design.A_MAX, n)), min(m_hi, design.mu0_equiv(design.A_MAX, n))
    return ((n - n_lo) / (n_hi - n_lo), (m - lo) / (hi - lo)) if lo <= m <= hi else None


def R1():
    make_sets("9d_R1")
    R, T = (np.load(os.path.join(OUT_WIDE, v, "test.npz")) for v in ("9d_R1", "9d"))
    names = sorted(parameters(R["X"][0], "9d_R1"))
    inside, X9 = [], []  # The R1 test points inside the v1 prior, and their v1 unit-cube coordinates
    for i, (u, values) in enumerate(zip(R["X"], R["params"])):
        p = dict(zip(names, values))
        uc = inverse_v1(p["n"], p["mu0_equiv"])
        if uc is not None:
            inside.append(i)
            X9.append(np.concatenate([u[:-2], uc]))
    tests = {"R1": (R["X"], R["D"], R["Dlin"]), "9d": (T["X"], T["D"], T["Dlin"]),
             "R1_common": (R["X"][inside], R["D"][inside], R["Dlin"][inside]),
             "9d_common": (np.array(X9), R["D"][inside], R["Dlin"][inside])}
    jobs = [(N, w) for N in NS_WIDE for w in tests]
    with Pool(PROCESSES) as pool:
        res = pool.map(fit, [(os.path.join(OUT_WIDE, "9d_R1" if w.startswith("R1") else "9d", "train_512.npz"), N,
                              "residual", tests[w][0], tests[w][2]) for N, w in jobs])
    report(os.path.join(OUT_WIDE, "summary_R1.txt"),
           ["Rectangular mu prior R1 (n in [1, 4], A in [-0.5, 0.5]) against the current mapping (n, mu0_equiv between "
            "its n-dependent limits); halofit stand-in, 9D, residual version; max over k of |D_emu - D| in % of P",
            f"common: the {len(inside)} of 300 R1 test points inside the current prior, both emulators", ""]
           + [f"{w:10s} N={N:4d}  " + stats(errors(pred, tests[w][1]).max(2)) for (N, w), (pred, _) in zip(jobs, res)])


def save(pdf, fig):
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def against_N(ax, NS, iz, xlabel):
    """An error-against-N panel: log axes with ticks at NS, a line at N = 150, z in the title."""
    ax.axvline(150, color=plots.MUTED, lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(NS)
    ax.set_xticklabels([str(n) for n in NS])
    ax.set_xlabel(xlabel)
    ax.set_title(f"z = {ZS[iz]:g}", loc="left", fontsize=11)
    plots.style(ax)


def plot():
    # ---- v0
    R = np.load(os.path.join(OUT_V0, "predictions.npz"))
    colour = {"direct": plots.BLUE, "residual": plots.ORANGE}
    label = {"direct": "emulate D", "residual": "emulate D - (G² - 1) (nonlinear part only)"}
    with plots.pdf("emulator_n_test.pdf") as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        for iz, ax in enumerate(axes):
            for v in VERSIONS:
                e = np.array([errors(R[f"{v}_{N}"], R["truth"])[:, iz].max(1) for N in NS_V0])
                ax.plot(NS_V0, np.median(e, 1), "-o", color=colour[v], lw=2, ms=6, label=f"{label[v]}: median")
                ax.plot(NS_V0, np.percentile(e, 95, 1), "--o", color=colour[v], lw=1.5, ms=5, mfc="white",
                        label=f"{label[v]}: 95% of test points")
            against_N(ax, NS_V0, iz, "N cosmologies (3N μ models)")
        axes[0].set_ylabel(r"largest emulator error at $k = 0.01$-$1\,h$/Mpc  [% of $P_{GR}$]")
        axes[0].legend(fontsize=8, frameon=False)
        fig.suptitle("How fast the emulator error falls with N (stand-in: halofit with μ growth, matter only, no noise)",
                     x=0.01, ha="left", fontsize=11)
        save(pdf, fig)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        for iz, ax in enumerate(axes):
            for v in VERSIONS:
                e = errors(R[f"{v}_150"], R["truth"])[:, iz]
                ax.plot(K, np.median(e, 0), color=colour[v], lw=2, label=f"{label[v]}: median")
                ax.plot(K, np.percentile(e, 95, 0), color=colour[v], lw=1.5, ls="--", label=f"{label[v]}: 95%")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(r"$k$  [$h$/Mpc]")
            ax.set_title(f"N = 150, z = {ZS[iz]:g}", loc="left", fontsize=11)
            plots.style(ax)
        axes[0].set_ylabel(r"emulator error  [% of $P_{GR}$]")
        axes[0].legend(fontsize=8, frameon=False)
        save(pdf, fig)
    print("Saved figures/emulator_n_test.pdf")

    # ---- wide: colour = number of varied parameters, marker = which are fixed
    look = {"9d": ("9D: all varied", plots.INK, "o"), "8d_h": ("8D: h fixed", plots.BLUE, "o"),
            "8d_Ob": ("8D: Ω_b fixed", plots.BLUE, "s"), "8d_ns": ("8D: n_s fixed", plots.BLUE, "^"),
            "7d": ("7D: Ω_b, n_s fixed", plots.ORANGE, "o"), "7d_hOb": ("7D: h, Ω_b fixed", plots.ORANGE, "s"),
            "7d_hns": ("7D: h, n_s fixed", plots.ORANGE, "^"), "6d": ("6D: h, Ω_b, n_s fixed", "#1f8a4c", "o")}
    pred = {}
    for f in glob(os.path.join(OUT_WIDE, "predictions_*.npz")):
        pred.update(np.load(f))
    truth = {v: np.load(os.path.join(OUT_WIDE, v, "test.npz"))["D"] for v in look}
    err = lambda v, key: errors(pred[f"{v}_{key}_residual"], truth[v]).max(2)  # [test point, z]
    with plots.pdf("emulator_n_test_wide.pdf") as pdf:
        for stat, name in ((lambda e: np.percentile(e, 95), "95th percentile"), (np.median, "median")):
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
            for iz, ax in enumerate(axes):
                for v, (lab, col, mk) in look.items():
                    ax.plot(NS_WIDE, [stat(err(v, f"train_512_{N}")[:, iz]) for N in NS_WIDE], "-" + mk, color=col,
                            lw=2 if v in ("9d", "6d") else 1.3, ms=6,
                            mfc=col if v in ("9d", "6d", "8d_h", "7d") else "white", label=lab)
                ax.text(150, ax.get_ylim()[1], " 150", color=plots.MUTED, fontsize=8, va="top")
                against_N(ax, NS_WIDE, iz, "N cosmologies (one μ model each)")
                ax.minorticks_off()
            axes[0].set_ylabel(f"{name}, largest error at k 0.01-1  [% of $P_{{GR}}$]")
            axes[0].legend(fontsize=8, frameon=False, ncol=2)
            fig.suptitle(f"Emulator error against N, wide prior, {name} over 300 test points "
                         "(halofit stand-in with μ growth, matter only, no noise; nonlinear part emulated)",
                         x=0.01, ha="left", fontsize=10.5)
            save(pdf, fig)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
        y = np.arange(len(look))[::-1]
        for iz, ax in enumerate(axes):
            for yy, v in zip(y, look):
                a, b = (np.percentile(err(v, key)[:, iz], 95) for key in ("train_512_256", "fresh_256_256"))
                ax.plot([a, b], [yy, yy], color=plots.GRID, lw=2, zorder=1)
                ax.scatter(a, yy, s=50, color=plots.INK, zorder=2,
                           label="extended (64 doubled twice)" if yy == y[0] else None)
                ax.scatter(b, yy, s=50, facecolor="white", edgecolor=plots.INK, lw=1.5, zorder=2,
                           label="fresh hypercube of 256" if yy == y[0] else None)
            ax.set_yticks(y)
            ax.set_yticklabels([lab for lab, _, _ in look.values()])
            ax.set_xlabel(r"95th percentile of the largest error, $k = 0.01$-$1$  [% of $P_{GR}$]")
            ax.set_title(f"N = 256, z = {ZS[iz]:g}", loc="left", fontsize=11)
            ax.set_xlim(left=0)
            plots.style(ax)
        axes[0].legend(fontsize=8, frameon=True, loc="center right")
        fig.suptitle("Extending the hypercube: the extended design (64 doubled twice) and a fresh design of 256 give "
                     "about the same error", x=0.01, ha="left", fontsize=10.5)
        save(pdf, fig)
    print("Saved figures/emulator_n_test_wide.pdf")


if __name__ == "__main__":
    command, *args = sys.argv[1:] or ["help"]
    {"v0": v0, "wide": lambda: wide(args), "R1": R1, "plot": plot}.get(command, lambda: print(__doc__))()
