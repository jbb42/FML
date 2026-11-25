"""The parameters of the runs: linear growth with mu(a), the priors, the Latin-hypercube designs and their files.

1. Linear growth in a flat w0wa background with mu(a) = 1 + A a^n (or any mu(a)), from GR initial conditions as in the
   simulations; and the "equivalent mu0" of a model: the DESI 2024 mu0 (arXiv:2411.12026, mu(a) = 1 + mu0
   Omega_DE(a) / Omega_DE,0) with the same growth over the redshifts the RSD data measure.
2. The priors, as maps from the unit cube to the parameters:
     v2 (production, 2026-11-24): every parameter uniform in its range
        Omega_cold [0.23, 0.40], Omega_b [0.04, 0.06], h [0.6, 0.8], n_s [0.92, 1.01], sigma8 [0.73, 0.90]: BACCO
        (Zennaro et al. 2023, arXiv:2101.12187, Eq. 8); w0 [-1.3, -0.4], wa [-1.9, 0.25]: the DESI DR2 + CMB + SNe
        3 sigma region trimmed to the EuclidEmulator2 / Mira-Titan boxes (wa <= 0.25 keeps w0 + wa <= -0.15, where
        CLASS works); n [1, 4], A [-0.5, 0.5]
     v1 (2026-11-23): w0 [-1.4, -0.6] and wa [-1.45, 0.87] (Planck +-5 sigma, wa scaled up to -0.13 - w0), and instead
        of A the equivalent mu0 in the DESI 3 sigma limits [-1.08, 0.71], further limited at each n so |A| <= 0.5
     v0 (2026-11-17): 3 cosmological parameters (Omega_cdm, w0, wa) and nested mu models (make_design_v0)
   sigma8 is of the linear CDM + baryon P(k) at z = 0 in GR; A_s is solved for it. M_nu = 0.
3. Latin hypercubes that can be extended later: extend(u, factor) turns one of N points into one of factor * N points
   that contains the old ones, so finished runs stay part of the design (only the unit-cube coordinates are needed,
   which is why design files keep them).
4. Design files: results/<set>/design.txt (a row per run: cosmology, model, parameters | unit-cube coordinates), the
   CLASS inputs in results/<set>/input/, and the runs (jobs for runs.work) in results/<set>/c<i>/<model>/.
"""
import os
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.stats import qmc

import runs

SEED = 1001  # Initial conditions: the same for all runs of a design (fixed amplitude), so the noise cancels in D


# ---------------------------------------------------------------------------------------------- 1. linear growth
OM, SIGMA8 = 0.3153, 0.811  # Planck 2018 (TT,TE,EE+lowE+lensing)
# eBOSS DR16 consensus (Alam et al. 2021, Table 3) f sigma_8: z, value, error (diagonal; correlations neglected)
FS8 = np.array([[0.067, 0.423, 0.055], [0.15, 0.53, 0.16], [0.38, 0.497, 0.045], [0.51, 0.459, 0.038],
                [0.70, 0.473, 0.041], [0.85, 0.315, 0.095], [1.48, 0.462, 0.045]])
ZFIT = np.linspace(0.3, 1.5, 13)  # The RSD redshifts over which the equivalent mu0 matches the growth


def growth(zs, A=0.0, n=1.0, om=OM, w0=-1.0, wa=0.0, mu=None):
    """The growth factor D(z) and growth rate f(z) for mu(a) = 1 + A a^n (or the function mu), in a flat background
    with w(a) = w0 + wa (1 - a), starting in matter domination with D = a at a = 1e-3 (GR initial conditions)."""
    mu = mu or (lambda a: 1 + A * a ** n)
    de = lambda a: (1 - om) * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))  # Omega_DE(a) E(a)^2

    def rhs(lna, y):
        a = np.exp(lna)
        E2 = om / a ** 3 + de(a)
        dlnE = 0.5 * (-3 * om / a ** 3 - 3 * (1 + w0 + wa * (1 - a)) * de(a)) / E2
        return [y[1], -(2 + dlnE) * y[1] + 1.5 * om / a ** 3 / E2 * mu(a) * y[0]]  # y = D, dD / dln a

    sol = solve_ivp(rhs, [np.log(1e-3), 0.0], [1e-3, 1e-3], dense_output=True, rtol=1e-9, atol=1e-13)
    D, dD = sol.sol(np.log(1 / (1 + np.asarray(zs, float))))
    return D, dD / D


def mu_de(mu0):
    """The DESI parametrisation mu(a) = 1 + mu0 Omega_DE(a) / Omega_DE,0 (Planck LCDM background)."""
    return lambda a: 1 + mu0 * (1 - OM) / (OM / a ** 3 + 1 - OM) / (1 - OM)


def powerlaw(A, n):
    return lambda a: 1 + A * a ** n


def summary(mu):
    """(mean f sigma_8 / f sigma_8^GR - 1 over the RSD range ZFIT, D_mu / D_GR - 1 at z = 0, chi^2 of the eBOSS
    f sigma_8 data) for mu(a) in the Planck LCDM background, with sigma_8 normalised at early times (GR initial
    conditions, sigma_8^GR = 0.811 today)."""
    zs = np.concatenate([ZFIT, FS8[:, 0], [0.0]])
    (D, f), (D_gr, f_gr) = growth(zs, mu=mu), growth(zs)
    fs8, fs8_gr = f * SIGMA8 * D / D_gr[-1], f_gr * SIGMA8 * D_gr / D_gr[-1]
    data = fs8[len(ZFIT):len(ZFIT) + len(FS8)]
    return (np.mean(fs8[:len(ZFIT)] / fs8_gr[:len(ZFIT)]) - 1, D[-1] / D_gr[-1] - 1,
            np.sum(((data - FS8[:, 1]) / FS8[:, 2]) ** 2))


@lru_cache(maxsize=1)
def _mu0_table():
    mu0 = np.linspace(-1.5, 1.5, 61)
    return mu0, np.array([summary(mu_de(m))[0] for m in mu0])


def mu0_equiv(A, n):
    """The DESI mu0 with the same growth (mean f sigma_8 over ZFIT) as mu = 1 + A a^n (interpolated in a table)."""
    mu0, growth_change = _mu0_table()
    return float(np.interp(summary(powerlaw(A, n))[0], growth_change, mu0))


def A_from_mu0(mu0, n, A_max=0.5):
    """The A in [-A_max, A_max] whose power law at this n has the equivalent mu0."""
    if mu0 == 0:
        return 0.0
    lo, hi = (-A_max, 0.0) if mu0 < 0 else (0.0, A_max)
    return brentq(lambda A: mu0_equiv(A, n) - mu0, lo, hi, xtol=1e-6)


# ---------------------------------------------------------------------------------------------- 2. priors
PRIORS = {
    "v2": [("Omega_cold", 0.23, 0.40), ("Omega_b", 0.04, 0.06), ("h", 0.6, 0.8), ("n_s", 0.92, 1.01),
           ("sigma8", 0.73, 0.90), ("w0", -1.3, -0.4), ("wa", -1.9, 0.25), ("n", 1.0, 4.0), ("A", -0.5, 0.5)],
    "v1": [("Omega_cold", 0.23, 0.40), ("Omega_b", 0.04, 0.06), ("h", 0.6, 0.8), ("n_s", 0.92, 1.01),
           ("sigma8", 0.73, 0.90), ("w0", -1.4, -0.6), ("wa", -1.45, 0.87), ("n", 1.0, 4.0), ("mu0_equiv", -1.08, 0.71)],
}
W0WA_MAX, A_MAX = -0.13, 0.5  # v1: CLASS fails as w0 + wa -> 0; |A| <= 0.5 (theories have mu - 1 <= 1/3)
PLANCK_VALUES = {"Omega_cold": runs.PLANCK["cosmology_OmegaCDM"] + runs.PLANCK["cosmology_Omegab"],
                 "Omega_b": runs.PLANCK["cosmology_Omegab"], "h": runs.PLANCK["cosmology_h"],
                 "n_s": runs.PLANCK["cosmology_ns"], "sigma8": 0.8111, "w0": -1.0, "wa": 0.0}
# The columns of a design file (GR rows have A = n = mu0_equiv = 0)
COLUMNS = ["Omega_cdm", "Omega_b", "h", "n_s", "sigma8", "A_s", "w0", "wa", "A", "n", "mu0_equiv"]


def dimensions(prior="v2", fixed=()):
    """The names of the hypercube's dimensions, in order (parameters in fixed stay at Planck and are left out)."""
    return [name for name, _, _ in PRIORS[prior] if name not in fixed]


def parameters(u_row, prior="v2", fixed=()):
    """One point of the unit cube -> {Omega_cdm, Omega_b, h, n_s, sigma8, w0, wa, A, n, mu0_equiv}."""
    x = dict(zip(dimensions(prior, fixed), u_row))
    p = {}
    for name, lo, hi in PRIORS[prior]:
        if name in fixed:
            p[name] = PLANCK_VALUES[name]
        elif name == "wa" and prior == "v1":
            p[name] = lo + x[name] * (min(hi, W0WA_MAX - p["w0"]) - lo)
        elif name == "mu0_equiv":  # v1: within the DESI limits and |A| <= A_MAX at this n
            lo, hi = max(lo, mu0_equiv(-A_MAX, p["n"])), min(hi, mu0_equiv(A_MAX, p["n"]))
            p[name] = lo + x[name] * (hi - lo)
            p["A"] = A_from_mu0(p[name], p["n"])
        else:
            p[name] = lo + x[name] * (hi - lo)
    assert p["w0"] + p["wa"] <= W0WA_MAX
    p["Omega_cdm"] = p.pop("Omega_cold") - p["Omega_b"]
    if "mu0_equiv" not in p:  # v2: for reference (DESI 3 sigma: -1.08 to 0.71)
        p["mu0_equiv"] = mu0_equiv(p["A"], p["n"])
    return p


# v0, the first production design (2026-11-17): Omega_cdm, w0, wa in a Latin hypercube; per cosmology M mu models
# from a second hypercube in (n, mu0_equiv); h, A_s, n_s, Omega_b at Planck. Rows (cosmology, model, Omega_cdm, w0, wa,
# A, n, mu0_equiv), GR rows with A = n = mu0_equiv = 0. Used by the first low-res and halofit tests and the fixing tests.
# Omega_cdm: the wide range (BACCO) since 2026-11-23; the designs of 2026-11-18 (results/lowres_emu, emulator_n_test,
# fixing_test) used Planck +-5 sigma, [0.2295, 0.3025], and scipy's 'random-cd' has changed since (studies remap it)
RANGE_V0 = {"Omega_cdm": (round(0.23 - runs.PLANCK["cosmology_Omegab"], 6), round(0.40 - runs.PLANCK["cosmology_Omegab"], 6)),
            "w0": (-1.4, -0.6), "wa": (-1.45, 0.87), "n": (1.0, 4.0), "mu0_equiv": (-1.08, 0.71)}


def make_design_v0(N, rng, M=1):
    scale = lambda u, lo, hi: lo + u * (hi - lo)
    hypercube = lambda n, dim: qmc.LatinHypercube(dim, optimization="random-cd", seed=int(rng.integers(2**31))).random(n)
    rows = []
    for c, (u_oc, u_w0, u_wa) in enumerate(hypercube(N, 3)):
        w0 = scale(u_w0, *RANGE_V0["w0"])
        wa = scale(u_wa, RANGE_V0["wa"][0], min(RANGE_V0["wa"][1], W0WA_MAX - w0))
        rows.append((c, "GR", round(scale(u_oc, *RANGE_V0["Omega_cdm"]), 6), round(w0, 6), round(wa, 6), 0.0, 0.0, 0.0))
    for i, (u_n, u_mu0) in enumerate(hypercube(M * N, 2)[rng.permutation(M * N)]):
        n = scale(u_n, *RANGE_V0["n"])
        lo, hi = max(RANGE_V0["mu0_equiv"][0], mu0_equiv(-A_MAX, n)), min(RANGE_V0["mu0_equiv"][1], mu0_equiv(A_MAX, n))
        mu0 = scale(u_mu0, lo, hi)
        rows.append((i // M, f"mu{i % M}", *rows[i // M][2:5], round(A_from_mu0(mu0, n), 6), round(n, 6), round(mu0, 6)))
    return sorted(rows, key=lambda r: (r[0], r[1] != "GR", r[1]))


# ---------------------------------------------------------------------------------------------- 3. Latin hypercubes
def lhs(n_points, dim, seed):
    """An optimised Latin hypercube (scipy, 'random-cd': swaps that lower the centred L2 discrepancy) in [0, 1]^dim."""
    return qmc.LatinHypercube(dim, optimization="random-cd", seed=seed).random(n_points)


def is_latin_hypercube(u):
    n = len(u)
    return all(len(np.unique(np.floor(u[:, j] * n).astype(int))) == n for j in range(u.shape[1]))


def extend(u, factor, seed, nswaps=20000):
    """A Latin hypercube of factor * len(u) points whose first len(u) points are u (unchanged). Each of the N strata of
    a dimension is split into `factor` thinner ones; the old point occupies one of them, the new points fill the others
    (a random assignment per dimension, then improved by swaps that lower the centred L2 discrepancy of the whole set,
    as scipy's 'random-cd')."""
    if not is_latin_hypercube(u):
        raise ValueError("extend: u is not a Latin hypercube")
    rng = np.random.default_rng(seed)
    N, dim = u.shape
    M = factor * N
    strata = np.column_stack([rng.permutation(np.setdiff1d(np.arange(M), np.floor(u[:, j] * M).astype(int)))
                              for j in range(dim)])  # (M - N, dim): the empty thin strata, one per new point and dimension
    new = (strata + rng.random(strata.shape)) / M
    best = qmc.discrepancy(np.vstack([u, new]), method="CD")
    for _ in range(nswaps):  # swap two new points' coordinates in one dimension if that lowers the discrepancy
        j = rng.integers(dim)
        a, b = rng.choice(M - N, 2, replace=False)
        new[[a, b], j] = new[[b, a], j]
        d = qmc.discrepancy(np.vstack([u, new]), method="CD")
        if d < best:
            best = d
        else:
            new[[a, b], j] = new[[b, a], j]
    out = np.vstack([u, new])
    assert is_latin_hypercube(out)
    return out


def hypercube(n_first, n_total, dim, seed):
    """A Latin hypercube of n_first points extended by doubling to n_total (as a production design would be)."""
    u = lhs(n_first, dim, seed)
    while len(u) < n_total:
        u = extend(u, 2, seed + len(u))
    return u


# ---------------------------------------------------------------------------------------------- 4. design files and jobs
def run_cosmology(p):
    """The cosmology_* parameters of a run for the design parameters p."""
    return {**runs.PLANCK, "cosmology_OmegaCDM": round(p["Omega_cdm"], 6), "cosmology_Omegab": round(p["Omega_b"], 6),
            "cosmology_h": round(p["h"], 6), "cosmology_ns": round(p["n_s"], 6),
            "cosmology_As": p.get("A_s", runs.PLANCK["cosmology_As"]), "cosmology_w0": round(p["w0"], 6),
            "cosmology_wa": round(p["wa"], 6)}


def input_file(folder, c):
    return os.path.join(folder, "input", f"pofk_c{c:03d}.txt")


def _solve_A_s(args):
    """(folder, c, p, settings) -> p with A_s such that the linear CDM + baryon P(k) at z = 0 (CLASS, at the k range of
    these settings) has the design's sigma8; writes the CLASS input of cosmology c."""
    folder, c, p, settings = args
    p["A_s"] = runs.write_input_power_sigma8({**runs.PROJECT, **settings, **run_cosmology(p)}, p["sigma8"],
                                             input_file(folder, c))
    return p


def write_design(folder, points, header, settings={}, first=0):
    """Compute A_s and the CLASS input of each point [(parameters, unit-cube coordinates or a name)] and write the rows
    (GR + mu0 for each) to folder/design.txt: a new file with the header, or (first > 0) appended to it."""
    with Pool(min(40, len(points))) as pool:
        ps = pool.map(_solve_A_s, [(folder, first + i, dict(p), settings) for i, (p, _) in enumerate(points)])
    lines = [] if first else [f"# {line}\n" for line in header.splitlines()] + \
        ["# cosmology model " + " ".join(COLUMNS) + " | unit-cube coordinates (or name)\n"]
    for c, (p, (_, tail)) in enumerate(zip(ps, points), start=first):
        tail = tail if isinstance(tail, str) else " ".join(f"{x:.10f}" for x in tail)
        for model, values in (("GR", {**p, "A": 0.0, "n": 0.0, "mu0_equiv": 0.0}), ("mu0", p)):
            lines.append(f"{c:4d} {model:4s} " + " ".join(f"{values[q]:.6g}" for q in COLUMNS) + f" | {tail}\n")
    path = os.path.join(folder, "design.txt")
    if first:
        open(path, "a").writelines([f"# {header}\n"] + lines)
    else:
        os.makedirs(folder, exist_ok=True)
        open(path + ".tmp", "w").writelines(lines)
        os.rename(path + ".tmp", path)  # design.txt appears last, so it means everything is ready
    print(f"Wrote {len(points)} cosmologies to {path}", flush=True)


def read_design(folder):
    """[(cosmology, model, parameters, unit-cube coordinates (array) or name)] of folder/design.txt."""
    rows = []
    for line in open(os.path.join(folder, "design.txt")):
        if not line.startswith("#"):
            left, right = line.split("|")
            c, model, *values = left.split()
            try:
                tail = np.array(right.split(), float)
            except ValueError:
                tail = right.strip()
            rows.append((int(c), model, dict(zip(COLUMNS, map(float, values))), tail))
    return rows


def jobs(folder, redshifts=(0.0,), settings={}, ntasks=64, cosmologies=None, seed=SEED):
    """The runs of a design for runs.work: [(name, ntasks, parameters)] for every row (or the cosmologies in the list),
    each GR or mu(a) = 1 + A a^n from the same initial conditions (seed, fixed amplitude, normal phase)."""
    out = []
    for c, model, p, _ in read_design(folder):
        if cosmologies is None or c in cosmologies:
            gravity = runs.gravity_parameters("GR" if model == "GR" else (p["A"], p["n"]))
            out.append((os.path.relpath(os.path.join(folder, f"c{c:03d}", model), os.path.join(runs.ROOT, "results")),
                        ntasks, {**settings, **run_cosmology(p), **gravity, "ic_type_of_input": "powerspectrum",
                                 "ic_input_filename": input_file(folder, c), "ic_random_seed": seed,
                                 "ic_fix_amplitude": True, "ic_reverse_phases": False,
                                 "output_redshifts": list(redshifts),
                                 "timestep_nsteps": runs.steps_per_interval(30, redshifts)}))
    return out
