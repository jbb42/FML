"""The design of the production runs: a Latin hypercube in the unit cube that can be extended later, and its mapping to
the cosmological and mu parameters (one mu model per cosmology, so mu is part of the same hypercube).

Extending: extend(u, factor) turns a Latin hypercube of N points into one of factor * N points that contains the old
points unchanged. Each of the N strata of a dimension is split into `factor` thinner ones; the old point occupies one
of them, the new points fill the others (a random assignment per dimension, then improved by swaps that lower the
centred L2 discrepancy of the whole set, as scipy's 'random-cd'). So the runs already done stay part of the design;
only the unit-cube coordinates u of the original design are needed, which is why the design file stores them.

Prior (wider of the BACCO emulator range, Zennaro et al. 2023, arXiv:2101.12187, Eq. 8, and Planck 2018 +-5 sigma):
  Omega_cold = Omega_cdm + Omega_b in [0.23, 0.40], Omega_b [0.04, 0.06], h [0.6, 0.8], n_s [0.92, 1.01],
  sigma8 (linear CDM + baryons, z = 0) [0.73, 0.90]: BACCO;  w0 [-1.4, -0.6], wa [-1.45, 0.87]: Planck +-5 sigma
  (wa: -5 / +3 sigma), with w0 + wa <= -0.13 (CLASS fails as w0 + wa -> 0: wa is scaled between its lower limit and
  min(upper limit, -0.13 - w0), so the hypercube holds in u);  M_nu = 0.
  mu = 1 + A a^n: n in [1, 4]; mu0_equiv (the DESI mu0 with the same growth, mu_prior.py) within the 3 sigma DESI
  limits [-1.08, 0.71], further limited at each n so that |A| <= 0.5.
Parameters in FIXED_AT_PLANCK are left out of the hypercube (fewer dimensions) and kept at Planck 2018.
"""
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.stats import qmc

import mu_prior
from scan_planck import PLANCK

COSMOLOGY = [("Omega_cold", 0.23, 0.40), ("Omega_b", 0.04, 0.06), ("h", 0.6, 0.8), ("n_s", 0.92, 1.01),
             ("sigma8", 0.73, 0.90), ("w0", -1.4, -0.6), ("wa", -1.45, 0.87)]
MU = [("n", 1.0, 4.0), ("mu0_equiv", -1.08, 0.71)]
W0WA_MAX, A_MAX = -0.13, 0.5
PLANCK_VALUES = {"Omega_cold": PLANCK["cosmology_OmegaCDM"] + PLANCK["cosmology_Omegab"],
                 "Omega_b": PLANCK["cosmology_Omegab"], "h": PLANCK["cosmology_h"], "n_s": PLANCK["cosmology_ns"],
                 "sigma8": 0.8111, "w0": -1.0, "wa": 0.0}


def dimensions(fixed=()):
    """The names of the hypercube's dimensions, in order."""
    return [p for p, _, _ in COSMOLOGY if p not in fixed] + [p for p, _, _ in MU]


def lhs(n_points, dim, seed):
    """An optimised Latin hypercube (scipy, 'random-cd') in [0, 1]^dim."""
    return qmc.LatinHypercube(dim, optimization="random-cd", seed=seed).random(n_points)


def is_latin_hypercube(u):
    n = len(u)
    return all(len(np.unique(np.floor(u[:, j] * n).astype(int))) == n for j in range(u.shape[1]))


def extend(u, factor, seed, nswaps=20000):
    """A Latin hypercube of factor * len(u) points whose first len(u) points are u (unchanged)."""
    if not is_latin_hypercube(u):
        raise ValueError("extend: u is not a Latin hypercube")
    rng = np.random.default_rng(seed)
    N, dim = u.shape
    M = factor * N
    strata = []
    for j in range(dim):
        empty = np.setdiff1d(np.arange(M), np.floor(u[:, j] * M).astype(int))
        strata.append(rng.permutation(empty))
    strata = np.column_stack(strata)  # (M - N, dim): the empty thin strata, one per new point and dimension
    jitter = rng.random(strata.shape)
    new = (strata + jitter) / M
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


# ---------------------------------------------------------------------------------------------------- mu mapping
@lru_cache(maxsize=1)
def _mu0_table():
    mu0 = np.linspace(-1.5, 1.5, 61)
    return mu0, np.array([mu_prior.summary(mu_prior.mu_de(m))[0] for m in mu0])


def mu0_equiv(A, n):
    """The DESI mu0 with the same growth at z = 0 as mu = 1 + A a^n (interpolated in a table)."""
    mu0, growth = _mu0_table()
    return float(np.interp(mu_prior.summary(mu_prior.powerlaw(A, n))[0], growth, mu0))


def A_from_mu0(mu0, n):
    if mu0 == 0:
        return 0.0
    lo, hi = (-A_MAX, 0.0) if mu0 < 0 else (0.0, A_MAX)
    return brentq(lambda A: mu0_equiv(A, n) - mu0, lo, hi, xtol=1e-6)


def parameters(u_row, fixed=()):
    """One point of the unit cube -> dict of Omega_cdm, Omega_b, h, n_s, sigma8, w0, wa, A, n, mu0_equiv."""
    x = dict(zip(dimensions(fixed), u_row))
    p = {}
    for name, lo, hi in COSMOLOGY:
        if name in fixed:
            p[name] = PLANCK_VALUES[name]
        elif name == "wa":
            p[name] = lo + x[name] * (min(hi, W0WA_MAX - p["w0"]) - lo)
        else:
            p[name] = lo + x[name] * (hi - lo)
    p["Omega_cdm"] = p.pop("Omega_cold") - p["Omega_b"]
    n = MU[0][1] + x["n"] * (MU[0][2] - MU[0][1])
    lo, hi = max(MU[1][1], mu0_equiv(-A_MAX, n)), min(MU[1][2], mu0_equiv(A_MAX, n))
    p["mu0_equiv"] = lo + x["mu0_equiv"] * (hi - lo)
    p["n"] = n
    p["A"] = A_from_mu0(p["mu0_equiv"], n)
    return p


# ---- proposed production prior (2026-11-24, under test: run_lowres_R1.py); not yet used by run_production.py.
# A rectangle in every parameter: w0, wa trimmed to the DESI DR2 + CMB + SNe 3 sigma region and the EuclidEmulator2 /
# Mira-Titan boxes (wa <= 0.25 keeps w0 + wa <= -0.15 without a cut); mu = 1 + A a^n with n and A uniform (R1).
COSMOLOGY_V2 = [("Omega_cold", 0.23, 0.40), ("Omega_b", 0.04, 0.06), ("h", 0.6, 0.8), ("n_s", 0.92, 1.01),
                ("sigma8", 0.73, 0.90), ("w0", -1.3, -0.4), ("wa", -1.9, 0.25)]
MU_V2 = [("n", 1.0, 4.0), ("A", -0.5, 0.5)]


def dimensions_v2(fixed=()):
    return [p for p, _, _ in COSMOLOGY_V2 if p not in fixed] + [p for p, _, _ in MU_V2]


def parameters_v2(u_row, fixed=()):
    """One point of the unit cube -> parameters of the proposed prior (every parameter linear in its coordinate)."""
    x = dict(zip(dimensions_v2(fixed), u_row))
    p = {name: PLANCK_VALUES[name] if name in fixed else lo + x[name] * (hi - lo) for name, lo, hi in COSMOLOGY_V2}
    assert p["w0"] + p["wa"] <= W0WA_MAX
    p["Omega_cdm"] = p.pop("Omega_cold") - p["Omega_b"]
    for name, lo, hi in MU_V2:
        p[name] = lo + x[name] * (hi - lo)
    p["mu0_equiv"] = mu0_equiv(p["A"], p["n"])  # for reference (DESI 3 sigma: -1.08 to 0.71)
    return p
