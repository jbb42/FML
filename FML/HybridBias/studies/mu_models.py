#!/usr/bin/env python3
"""The mu(a) gravity models mu(a) = 1 + A a^n: which (A, n) are realistic, how the simulations of them converge, how
well theory reproduces them (and how to join theory and simulation), and the pre-production tests on euclid25.

    python3 studies/mu_models.py COMMAND [ARGS]     (the run commands also take --dry-run and --plot-only, core/runs.py)

1. Which (A, n) does the growth of structure allow? (2026-11-17, figure 2026-11-18)
   prior                       was scripts/mu_prior.py: tables on screen, figures/mu_boost/mu_prior.pdf
   The equivalent mu0 of a model (core/design.py): DESI 2024 (arXiv:2411.12026) uses mu = 1 + mu0 Omega_DE / Omega_DE,0;
   the mu0 with the same mean f sigma_8 / f sigma_8^GR over z = 0.3-1.5 (the RSD redshifts) as 1 + A a^n. Bounds on mu0
   (68%): 0.05 +- 0.22 (DESI FS+BAO + CMB + DES Y3 + DESY5 SN, LCDM background), -0.24 +0.32 -0.28 (w0waCDM). Direct
   check: chi^2 of f sigma_8 against eBOSS DR16 (sigma_8 fixed by Planck at early times: GR initial conditions).
   Found: the allowed A grows fast with n (3 sigma: A in [-0.35, 0.20] at n = 1, [-1.00, 0.70] at n = 2, [-1.00, 1.75]
   at n = 3, all of [-1, 2] from n = 4); of the simulated models A = 1 at n <= 1, A = 0.3 at n = 1 (mu0_equiv 0.89) and
   A = -0.5 at n = 0.5 are excluded. Hence the prior |A| <= 0.5, n in [1, 4] (the box in the figure, core/design.py).
   (core/design.py integrates the growth with rtol 1e-9, was 1e-8: the changes move by < 1e-7, chi^2 by < 3e-3.)
2. How does A a^n compare with DESI's Omega_DE form? (2026-11-18)
   forms                       was scripts/plot_mu_forms.py: figures/mu_boost/mu_forms.pdf ((mu - 1) normalised today
                               and its local index n_eff = dln(mu - 1)/dln a, for LCDM and the DESI w0wa best fit)
   Found: A a^n with A = mu0 has the growth of the Omega_DE form for n = 1.94 (mu0 = +-0.2 and +-0.5).
3. Do the boosts P_mu / P_GR converge, and how do they depend on cosmology? (runs 2026-11-16/17 on euclid22)
   convergence [fiducial] [steps] [box] [cosmologies] [ns]
                               was scripts/run_mu_convergence.py (+ test D below for ns); default all but ns. Runs
                               results/mu_convergence/<gr|mu_A0.3_n3>_<cosmology>_L<box>_f2048_n1024_s<steps>_<phase>/
                               (CLASS inputs in input/pofk_<cosmology>.txt), then figures/mu_boost/all_boost_mu.pdf
   GR and A in {0.1, 0.3, 1.0} x n in {3, 1} (A1.0_n1 left out of the figures: too large a boost), 1024^3 particles on a
   2048^3 force mesh in 1024 Mpc/h, single precision (~320 GB). fiducial: Planck 2018, 30 steps, both phases, all 7
   models, z = 1 and 0 (14 runs); steps: 40 steps for GR, A0.3_n3, A1.0_n3, A1.0_n1; box: L = 512 Mpc/h (2x finer)
   for GR and A0.3_n3; cosmologies: Planck +-5 sigma (wa: -5, +3 sigma) in Omega_cdm, h, A_s, w0, wa for GR and
   A0.3_n3 at z = 0 (20 runs); ns: n_s +-5 sigma likewise (4 runs). Figures: 1 how A and n change the boost; 2 phases
   and control variate; 3 30 vs 40 steps; 4 L = 512 vs 1024; 5 the boost against each cosmological parameter.
4. How well do the Zel'dovich and one-loop (CLEFT, EdS kernels) predictions reproduce the simulations? (2026-11-17)
   oneloop KERNELS NPARALLEL MODEL [MODEL ...]
                               was results/mu_convergence/theory/run_theory.py: e.g. oneloop EdS 1 GR A0.3_n3, runs
                               results/mu_convergence/theory/<model>_<kernels>/ (KERNELS EdS or model),
                               NPARALLEL at a time
   theory                      was scripts/plot_mu_theory.py: figures/mu_boost/theory_vs_sim.pdf (all 15 spectra per
                               model: spectra, simulation - theory, the change mu - GR) and theory_vs_sim_summary.pdf
                               (up to which k each theory reproduces five key spectra within 2% and the change within
                               0.005)
   The one-loop prediction without time stepping (hybridbias_zeldovich_field_only) needs a SimulationCode build with the
   last argument of write_hybrid_bias_predictions in the field-only branch of src/SimulationStep.h set to true (used for
   these runs, then reverted: production uses the Zel'dovich prediction only); set NBODY to that build.
   Differences are normalised, D_ij = Delta P_ij / sqrt(P_ii P_jj) with the GR simulation diagonals, so spectra that
   cross zero (e.g. delta s^2) give no spikes, unlike ratios.
   Found (z = 0): the spectra within 2% only to k ~ 0.02-0.15 h/Mpc (one-loop furthest, 0.15 in P_dd; P_1,nabla2 not
   even at 0.01); the change mu - GR within 0.005 to k ~ 0.14-0.29 for A0.1_n3, 0.06-0.17 for A0.3_n3, and less for the
   stronger models (both predictions from before the MPI fix below).
5. Can theory replace the simulation on the largest scales? (2026-11-17)
   stitch [K10 K90]            was scripts/stitch.py: the tables on screen, figures/mu_boost/stitch.pdf, or with K10 K90
                               (the blend goes from w = 0.1 at K10 to 0.9 at K90) figures/mu_boost/stitch_K10_K90.pdf
   P_ab = [1 - w(k)] P_ab^theory + w(k) P_ab^sim, w = 1/2 [1 + tanh(ln(k / kt) / width)], kt = 0.012, width = 0.3: the
   same w for all 15 spectra keeps the 5x5 matrix P_ab(k) positive semi-definite if both are (a convex combination), so
   every tracer spectrum sum_ab b_a b_b P_ab stays >= 0; additive, so spectra that cross zero are no problem. Tests: the
   smallest eigenvalue of the matrix, the smoothness across the transition, the sensitivity of the stitched D to kt and
   the theory. Found: the stitch keeps the smallest eigenvalue of the simulation (-3e-3 of the largest diagonal; the
   one-loop alone reaches -2e-2) and adds no jumps in the slope except in P_34 (3.7 -> 4.8); the stitched D changes by
   <= 1e-3 (A0.3_n3) with kt from 0.012 to 0.03 or one-loop instead of Zel'dovich, by 3e-2 (7e-2 at kt = 0.05) for
   A1.0_n1.
6. Pre-production tests on euclid25 (2026-11-17), all with R = 1 Mpc/h and the cut at 1.0:
   e25 [A] [B] [C] [D]         was results/tests_e25/run_all.py (default all). Runs results/tests_e25/<A|B|C>/<name>/r/
                               (inputs in input/), D in results/mu_convergence (= convergence ns); progress.txt
   e25_analysis [A] [B] [C] [D]  was results/tests_e25/analyze.py (default all): tables on screen
   A: is the control variate unbiased for mu models and w0wa? 32 seeds x both phases of Zel'dovich fields without time
      stepping (256^3 in 256 Mpc/h) against the prediction, for A0.3_n3 (Planck) and A1.0_n1 with w0 = -0.6, wa = -1.5.
      Found: yes; the bias it would add to the auto spectra is <= 0.5% at k > 0.1 (large percentages only where a cross
      spectrum crosses zero); the mean departs from the prediction above k ~ 0.6 (to 10 sigma at 0.6-1, 50-180 sigma
      above 1), where beta(k) is small.
   B: do the corners of the hypercube (incl. negative A) run? 512^3 on 1024^3 in 1024 Mpc/h, 30 steps, default particle
      buffer (runs.run now reruns an overfilled buffer with allocation factor 1.5 and says so). Found: all five ran,
      in 183-204 s with <= 0.96 GB per task.
   C: the cost of the Zel'dovich prediction for hybridbias_nmesh 256, 384, 512 at full size (no time stepping).
      Found: 7.2 / 7.6 / 8.4 min (whole run 524 / 548 / 597 s), so 512 costs little more (production uses it).
   D: n_s +-5 sigma for GR and A0.3_n3 with the settings of the convergence runs. Found: the boost changes by <= 0.2%
      (k < 1 h/Mpc; <= 0.1% in P_11 and P_dd), the GR spectra by 1-7%.
   The old driver ran two streams side by side, one thread per MPI task, under a memory watchdog (watchdog.sh: kill
   nbody below 15 GB free); the same: OMP_NUM_THREADS=1 I_MPI_PIN=off python3 studies/mu_models.py e25 D C  and, in a
   second shell, the same with  e25 A B.

The runs were made with runs.PROJECT of before 2026-11-18 (BEFORE_1118 below, given explicitly so that a rerun or an
added run matches) and with ../SimulationCode/nbody_float (theory: ../build_euclid22_float/nbody), before the fix of the
LPT predictions under MPI (2026-11-23, results/zpar_check/pipeline/REPORT.txt): with 64 tasks their Zel'dovich and
one-loop predictions, and so the control-variate spectra, have P_11 off by up to ~2.6% of sqrt(P_ii P_jj) at
k ~ 0.07-0.14 h/Mpc (the raw spectra and Zel'dovich fields are unaffected; test A used 16 tasks: ~1e-4). New runs use
the fixed binary (runs.NBODY).
"""
import glob
import os
import re
import sys
import warnings
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
import design  # noqa: E402
import runs  # noqa: E402
from plots import BLUE, GRID, INK, MUTED, ORANGE, pdf, save_pages  # noqa: E402  (sets the Agg backend)
from spectra import NAMES, PAIRS  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT, RESULTS = runs.ROOT, os.path.join(runs.ROOT, "results")
P = runs.PLANCK
MODELS = ["GR", "A0.1_n3", "A0.3_n3", "A1.0_n3", "A0.1_n1", "A0.3_n1", "A1.0_n1"]  # A0.3_n3: mu = 1 + 0.3 a^3


# ---------------------------------------------------------------------------------------------- 1, 2. linear growth
def save(fig, name, **options):
    path = os.path.join(ROOT, "figures", "mu_boost", name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, **options)
    print("Saved", path)


def prior():
    mu0s = np.linspace(-1.5, 2.0, 71)  # mu0 -> growth change, to invert (monotonic; A up to 2 needs mu0 up to 2)
    g_mu0 = [design.summary(design.mu_de(m))[0] for m in mu0s]
    to_mu0 = lambda g: np.interp(g, g_mu0, mu0s)  # noqa: E731
    As, ns = np.linspace(-1.0, 2.0, 61), np.linspace(0.25, 6.0, 47)
    # Per (n, A): the mean change of f sigma_8 over z = 0.3-1.5, of D at z = 0, and the RSD chi^2
    G, D0, C = np.array([[design.summary(design.powerlaw(A, n)) for A in As] for n in ns]).transpose(2, 0, 1)
    M0 = to_mu0(G)
    print(f"chi^2 of the RSD data (7 points): GR {design.summary(lambda a: 1.0)[2]:.2f}, best (A, n) {C.min():.2f}")
    bounds = {"LCDM 2 sigma": (0.05 - 0.44, 0.05 + 0.44), "w0waCDM 2 sigma": (-0.24 - 0.56, -0.24 + 0.64),
              "union 2 sigma": (-0.80, 0.49), "union 3 sigma": (-1.08, 0.71)}
    for label, (lo, hi) in bounds.items():
        print(f"\nAllowed by mu0_equiv in [{lo:+.2f}, {hi:+.2f}] ({label}): A range for each n")
        for n in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0]:
            i = np.argmin(np.abs(ns - n))
            ok = (M0[i] >= lo) & (M0[i] <= hi)
            allowed = f"A in [{As[ok].min():+.2f}, {As[ok].max():+.2f}]" if ok.any() else "none"
            print(f"   n = {ns[i]:4.2f}: {allowed}")
    print("\nCheck: mu0_equiv of the simulated models, with the z = 0 growth and the RSD Delta chi^2 (vs best)")
    for A, n in [(0.1, 3), (0.3, 3), (1.0, 3), (0.1, 1), (0.3, 1), (1.0, 1), (-0.5, 0.5), (-0.5, 4), (1, 0.5), (1, 4)]:
        g, d, c = design.summary(design.powerlaw(A, n))
        print(f"   A = {A:+.1f}, n = {n:3.1f}: mu0_equiv {to_mu0(g):+.2f}, D/D_GR - 1 = {100 * d:+5.1f}%, "
              f"fs8 change {100 * g:+5.1f}%, Delta chi^2 {c - C.min():5.1f}")

    # One panel: shaded = excluded (equivalent mu0 outside 3 sigma); lines = growth change today; box = prior
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    excluded = (M0 < -1.08) | (M0 > 0.71)
    ax.contourf(As, ns, excluded.astype(float), levels=[0.5, 1.5], colors=[GRID])
    ax.contour(As, ns, M0, levels=[-1.08, 0.71], colors=INK, linewidths=1.6)
    ax.contour(As, ns, M0, levels=[-0.39, 0.49], colors=INK, linewidths=1.0, linestyles="--")
    cs = ax.contour(As, ns, 100 * D0, levels=[-10, -5, -2, -1, 1, 2, 5, 10], colors=BLUE, linewidths=0.8,
                    negative_linestyles="solid")
    ax.clabel(cs, fmt=lambda v: f"{v:+g}%", fontsize=8)
    ax.add_patch(matplotlib.patches.Rectangle((-0.5, 1), 1.0, 3, fill=False, ec=ORANGE, lw=2))
    ax.text(0.52, 4.05, "proposed prior", color=ORANGE, fontsize=10, va="bottom")
    sims = [(0.3, 3), (-0.35, 1), (0.2, 1), (0.6, 2), (-0.5, 2), (-0.5, 4), (1, 4),  # cosmology test
            (0.1, 3), (1.0, 3), (0.1, 1), (0.3, 1), (1.0, 1), (-0.5, 0.5), (1, 0.5)]   # earlier runs
    for A, n in sims:
        out = excluded[np.argmin(np.abs(ns - n)), np.argmin(np.abs(As - A))]
        ax.plot(A, n, "x" if out else "*", color=INK, ms=9 if not out else 7)
    ax.set_xlim(-1, 2)
    ax.set_xlabel("A  (strength today: mu(z = 0) = 1 + A)")
    ax.set_ylabel("n  (how late it switches on; large n = only at late times)")
    ax.set_title("Which mu = 1 + A a^n are allowed by the growth of structure (DESI 2024 + CMB + SN)?\n"
                 "grey: excluded (> 3 sigma); solid / dashed lines: 3 / 2 sigma edges; blue: growth today vs GR; "
                 "stars: allowed runs, x: excluded runs", fontsize=9, loc="left")
    save(fig, "mu_prior.pdf", bbox_inches="tight")


def omega_de_ratio(a, w0=-1.0, wa=0.0):
    """Omega_DE(a) / Omega_DE(a = 1) for a flat w0wa background."""
    rho_de = (1 - design.OM) * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))
    return rho_de / (design.OM * a ** -3 + rho_de) / (1 - design.OM)


def forms():
    a = np.logspace(-1.5, 0, 400)
    z = 1 / a - 1
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for n, c in zip([1, 2, 3, 4], ["#86b6ef", "#4a90e2", BLUE, "#0d3e80"]):
        ax[0].plot(z, a ** n, color=c, lw=1.5, label=f"$a^{n}$ (ours, n = {n})")
        ax[1].plot(z, np.full_like(z, n), color=c, lw=1.5)
    for (w0, wa), ls, lab in [((-1.0, 0.0), "-", r"$\Omega_{DE}(a)/\Omega_{DE,0}$, $\Lambda$CDM"),
                              ((-0.75, -0.86), "--", r"$\Omega_{DE}(a)/\Omega_{DE,0}$, DESI $w_0w_a$")]:
        f = omega_de_ratio(a, w0, wa)
        ax[0].plot(z, f, color=ORANGE, lw=2, ls=ls, label=lab)
        ax[1].plot(z, np.gradient(np.log(f), np.log(a)), color=ORANGE, lw=2, ls=ls)
    for x in ax:
        x.set_xscale("log")
        x.set_xlim(0.01, 30)
        x.set_xlabel("z")
        x.grid(True, color=GRID, lw=0.6)
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-4, 1.5)
    ax[0].set_ylabel(r"$(\mu - 1) / (\mu - 1)_{z=0}$")
    ax[0].legend(fontsize=8.5, frameon=False)
    ax[0].set_title("time dependence of the modification", fontsize=10, loc="left")
    ax[1].set_ylim(0, 4.5)
    ax[1].set_ylabel(r"local index $n_{\rm eff} = d\ln(\mu-1)/d\ln a$")
    ax[1].set_title("how fast it switches on (constant for $A a^n$)", fontsize=10, loc="left")
    fig.tight_layout()
    save(fig, "mu_forms.pdf")
    # Which n gives A a^n (A = mu0) the same growth (fs8 over z = 0.3-1.5) as the Omega_DE form (LCDM background)?
    for mu0 in [-0.5, -0.2, 0.2, 0.5]:
        target = design.summary(design.mu_de(mu0))[0]
        n_eq = brentq(lambda n: design.summary(design.powerlaw(mu0, n))[0] - target, 0.3, 6)
        print(f"mu0 = {mu0:+.1f}: A a^n with A = mu0 has the same growth for n = {n_eq:.2f}")


# ---------------------------------------------------------------------------------------------- 3, 4, 6. the runs
# runs.PROJECT before 2026-11-18, when these runs were made
BEFORE_1118 = dict(force_nmesh=1024, pofk_nmesh=1024, hybridbias_nmesh=1024, hybridbias_kcut_over_nyquist=0.0,
                   ic_use_gravity_model_GR=False, hybridbias_smoothing_scale=0.0, hybridbias_zeldovich_field=False,
                   hybridbias_zeldovich=False)
# The convergence runs: 1024^3 particles on a 2048^3 force mesh, bias spectra on 512^3 with R = 1 Mpc/h and the cut at
# 1.0, the Zel'dovich field, GR initial conditions, fixed amplitude, seed 1001
CONVERGENCE = {**BEFORE_1118, "force_nmesh": 2048, "particle_Npart_1D": 1024, "hybridbias_nmesh": 512,
               "hybridbias_smoothing_scale": 1.0, "hybridbias_kcut_over_nyquist": 1.0,
               "hybridbias_zeldovich_field": True, "ic_use_gravity_model_GR": True, "ic_fix_amplitude": True,
               "ic_random_seed": 1001}
TESTS = {**BEFORE_1118, "hybridbias_smoothing_scale": 1.0, "hybridbias_kcut_over_nyquist": 1.0,
         "ic_use_gravity_model_GR": True, "ic_fix_amplitude": True}  # The euclid25 tests
# Planck 2018 -5 and +5 sigma in one parameter at a time (steps as scripts/scan_planck.py; wa only +3 sigma, as CLASS
# needs w0 + wa < 0): {parameter: (Planck value, [the two values])}. ns: test D (not in the figures)
COSMOLOGIES = {
    "OmegaCDM": (P["cosmology_OmegaCDM"], [round(P["cosmology_OmegaCDM"] + P["cosmology_Omegab"] + s * 0.0073
                                                 - P["cosmology_Omegab"], 6) for s in (-5, 5)]),
    "h": (P["cosmology_h"], [round(P["cosmology_h"] + s * 0.0054, 6) for s in (-5, 5)]),
    "As": (P["cosmology_As"], [float(f"{np.exp(3.044 + s * 0.014) * 1e-10:.6g}") for s in (-5, 5)]),
    "w0": (-1.0, [round(-1.0 + s * 0.080, 6) for s in (-5, 5)]),
    "wa": (0.0, [round(s * 0.29, 6) for s in (-5, 3)]),
    "ns": (P["cosmology_ns"], [round(P["cosmology_ns"] + s * 0.0042, 6) for s in (-5, 5)]),
}


def run_name(m, cosmo="fiducial", box=1024, nsteps=30, phase="normal"):
    """A convergence run of model m ("GR", "A0.3_n3", ...), relative to results/."""
    return f"mu_convergence/{'gr' if m == 'GR' else 'mu_' + m}_{cosmo}_L{box}_f2048_n1024_s{nsteps}_{phase}"


def gravity(m):
    return runs.gravity_parameters("GR" if m == "GR" else tuple(float(x[1:]) for x in m.split("_")))


def input_power(path, cosmology):
    """The cosmology with its CLASS input P(k) (for 1024^3 particles in 1024 Mpc/h) in path, computed once."""
    if not runs.PLOT_ONLY:
        runs.write_input_power({"simulation_boxsize": 1024.0, "particle_Npart_1D": 1024, **cosmology}, path)
    return {**cosmology, "ic_type_of_input": "powerspectrum", "ic_input_filename": path}


def convergence_jobs(campaigns):
    """The jobs [(name, ntasks, parameters)] of these campaigns of the convergence test (see 3. above)."""
    inputs, jobs = os.path.join(RESULTS, "mu_convergence", "input"), []
    fiducial = input_power(os.path.join(inputs, "pofk_fiducial.txt"), P)

    def case(cosmo, cosmology, models, box=1024, nsteps=30, phases=("normal",), redshifts=(1.0, 0.0), zeldovich=False):
        jobs.extend((run_name(m, cosmo, box, nsteps, phase), 64, {
            **CONVERGENCE, **cosmology, **gravity(m), "simulation_boxsize": box,
            "ic_reverse_phases": phase == "reversed", "output_redshifts": list(redshifts),
            "timestep_nsteps": runs.steps_per_interval(nsteps, redshifts),
            "hybridbias_zeldovich": zeldovich and phase == "normal"}) for m in models for phase in phases)

    if "fiducial" in campaigns:
        case("fiducial", fiducial, MODELS, phases=("normal", "reversed"), zeldovich=True)
    if "steps" in campaigns:
        case("fiducial", fiducial, ["GR", "A0.3_n3", "A1.0_n3", "A1.0_n1"], nsteps=40)
    if "box" in campaigns:
        case("fiducial", fiducial, ["GR", "A0.3_n3"], box=512)
    for param, (_, values) in COSMOLOGIES.items():
        if ("ns" if param == "ns" else "cosmologies") in campaigns:
            for v in values:
                case(f"{param}{v}", input_power(os.path.join(inputs, f"pofk_{param}{v}.txt"),
                                                {**P, f"cosmology_{param}": v}), ["GR", "A0.3_n3"], redshifts=(0.0,),
                     zeldovich=True)
    return jobs


def e25_jobs(test):
    """The jobs of test A, B, C or D on euclid25 (see 6. above)."""
    inputs = os.path.join(RESULTS, "tests_e25", "input")
    if test == "A":
        jobs, corner = [], {**P, "cosmology_w0": -0.6, "cosmology_wa": -1.5}
        for tag, cosmology, model in [
                ("A0.3_n3_planck", input_power(f"{inputs}/pofk_planck.txt", P), (0.3, 3.0)),
                ("A1.0_n1_w0wa", input_power(f"{inputs}/pofk_w0wa_corner.txt", corner), (1.0, 1.0))]:
            base = {**TESTS, **cosmology, **runs.gravity_parameters(model), "simulation_boxsize": 256.0,
                    "particle_Npart_1D": 256, "force_nmesh": 256, "pofk_nmesh": 256, "hybridbias_nmesh": 256,
                    "hybridbias_zeldovich_field": True, "hybridbias_zeldovich_field_only": True}
            jobs.append((f"tests_e25/A/{tag}_pred/r", 16, {**base, "hybridbias_zeldovich": True, "ic_random_seed": 1}))
            jobs += [(f"tests_e25/A/{tag}_s{seed}_{'rev' if rev else 'nor'}/r", 16,
                      {**base, "ic_random_seed": seed, "ic_reverse_phases": rev})
                     for seed in range(1, 33) for rev in (False, True)]
        return jobs
    if test == "B":  # lo, hi: Omega_cdm, h, A_s, n_s at -5 / +5 sigma
        lo, hi = ({f"cosmology_{p}": COSMOLOGIES[p][1][i] for p in ("OmegaCDM", "h", "As", "ns")} for i in (0, 1))
        w = lambda w0, wa: {"cosmology_w0": w0, "cosmology_wa": wa}  # noqa: E731
        corners = [("Am0.5_n0.5_w0-1.4_wa0.5_low", {**lo, **w(-1.4, 0.5)}, (-0.5, 0.5)),
                   ("Am0.5_n4_w0-0.5_wa-2", w(-0.5, -2.0), (-0.5, 4.0)),
                   ("A1_n0.5_w0-0.5_wa-2_high", {**hi, **w(-0.5, -2.0)}, (1.0, 0.5)),
                   ("A1_n0.5_w0-1.4_wa0.5", w(-1.4, 0.5), (1.0, 0.5)),
                   ("A1_n4_w0-0.5_wa-2_high", {**hi, **w(-0.5, -2.0)}, (1.0, 4.0))]
        return [(f"tests_e25/B/{tag}/r", 64, {
            **TESTS, **P, **cosmology, **runs.gravity_parameters(model), "particle_Npart_1D": 512, "force_nmesh": 1024,
            "pofk_nmesh": 512, "hybridbias_nmesh": 512, "output_redshifts": [0.0], "timestep_nsteps": [30],
            "ic_random_seed": 1001}) for tag, cosmology, model in corners]
    if test == "C":
        planck = input_power(f"{inputs}/pofk_planck.txt", P)
        return [(f"tests_e25/C/nmesh{n}/r", 64, {
            **TESTS, **planck, "pofk_nmesh": n, "hybridbias_nmesh": n, "hybridbias_zeldovich_field": True,
            "hybridbias_zeldovich_field_only": True, "hybridbias_zeldovich": True, "output_redshifts": [0.0]})
            for n in (256, 384, 512)]
    return convergence_jobs(["ns"])  # D


def finished(job):
    """Whether a job (name, ntasks, parameters) has written its last table at all its output redshifts: the control
    variate, the spectra (without the Zel'dovich prediction), or in the field-only mode (no time stepping) the one-loop
    prediction, the Zel'dovich prediction or the field. (runs.run and runs.work look for hybridbias(_cv) only.)"""
    name, _, p = job
    if p.get("hybridbias_zeldovich_field_only"):
        table = ("_oneloop" if p.get("hybridbias_oneloop") else "_zeldovich" if p["hybridbias_zeldovich"]
                 else "_zeldovichfield")
    else:
        table = "_cv" if p["hybridbias_zeldovich"] and p["hybridbias_zeldovich_field"] else ""
    return runs.is_finished(os.path.join(RESULTS, name), p.get("output_redshifts", [0.0]), "hybridbias" + table)


def launch(jobs, progress, workers=1):
    """Run the jobs that have not finished with runs.work (several nodes can share them; `workers` at a time on a node;
    a line per job in progress, where runs.work calls a run without the control variate FAILED even when it finished);
    with --dry-run only write their parameter files, with --plot-only nothing."""
    todo = [job for job in jobs if not finished(job)]
    runs.counts["already finished"] += len(jobs) - len(todo)
    if runs.DRY_RUN:
        for name, ntasks, parameters in todo:
            runs.run(name, ntasks, **parameters)
    elif todo and not runs.PLOT_ONLY:
        runs.work(todo, progress, workers)


def convergence(*campaigns):
    launch(convergence_jobs(campaigns or ["fiducial", "steps", "box", "cosmologies"]),
           os.path.join(RESULTS, "mu_convergence", "progress.txt"))
    runs.summary()
    convergence_figures()


def oneloop(kernels, nparallel, *models):
    n, fiducial = int(nparallel), input_power(os.path.join(RESULTS, "mu_convergence", "input", "pofk_fiducial.txt"), P)
    launch([(f"mu_convergence/theory/{m}_{kernels}", 64 // n, {
        **CONVERGENCE, **fiducial, **gravity(m), "simulation_boxsize": 1024.0, "output_redshifts": [0.0],
        "hybridbias_zeldovich_field_only": True, "hybridbias_oneloop": True, "hybridbias_oneloop_kernels": kernels})
        for m in models], os.path.join(RESULTS, "mu_convergence", "theory", "progress.txt"), n)
    runs.summary()


def e25(*tests):
    for test in tests or "ABCD":
        launch(e25_jobs(test), os.path.join(RESULTS, "tests_e25", "progress.txt"), 4 if test == "A" else 1)
    runs.summary()


# ---------------------------------------------------------------------------------------------- reading the spectra
@lru_cache(maxsize=None)
def read(folder, kind="", z=0.0):
    """k and [15, nk] of snapshot_*_z<z>/hybridbias<kind>_z<z>.txt in a run folder (kind "": the spectra, "_cv": with
    the control variate, "_zeldovichfield", "_zeldovich": its prediction, "_oneloop"), or (None, None)."""
    files = glob.glob(os.path.join(folder, f"snapshot_*_z{z:.3f}", f"hybridbias{kind}_z{z:.3f}.txt"))
    if not files:
        return None, None
    data = np.loadtxt(files[0])
    return data[:, 0], data[:, 2:17].T


def beta(k):
    """The weight of the Zel'dovich control variate (SimulationCode's default k0 = 0.618, dk = 0.167 h/Mpc)."""
    return 0.5 * (1 - np.tanh((k - 0.618) / 0.167))


def made_cv(folder, z=0.0, prediction=None):
    """P - beta(k) (P_zeldovichfield - P_zeldovich) from the tables of a run, with the prediction of the run in the
    folder `prediction` (default the same; interpolated to the run's k), as hybridbias_cv; or (None, None)."""
    (k, raw), field = read(folder, "", z), read(folder, "_zeldovichfield", z)[1]
    kp, zp = read(prediction or folder, "_zeldovich", z)
    if field is None or zp is None:
        return None, None
    return k, raw - beta(k) * (field - np.array([np.interp(k, kp, p) for p in zp]))


def ratio(a, b):
    """a / b, NaN where the signs differ."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.where(np.sign(a) == np.sign(b), a / b, np.nan)


def norm(P):
    """[15, nk]: sqrt(|P_ii P_jj|) for each pair, from the diagonal spectra of P."""
    d = [np.abs(P[PAIRS.index((i, i))]) for i in range(5)]
    return np.array([np.sqrt(d[i] * d[j]) for i, j in PAIRS])


def pretty(m):
    return "GR" if m == "GR" else "mu = 1 + " + m.replace("_n", " a^").replace("A", "")


# ---------------------------------------------------------------------------------------------- 3. convergence figures
def convergence_spectra(m, cosmo="fiducial", box=1024, nsteps=30, phase="normal", z=0.0, cv=True):
    """k and [15, nk] of a convergence run. cv: with the control variate; runs without the Zel'dovich prediction get it
    from their field and the prediction of the L = 1024, 30-step, normal run of the model and cosmology (or, without a
    field, the spectra stay raw)."""
    folder = os.path.join(RESULTS, run_name(m, cosmo, box, nsteps, phase))
    if cv:
        k, P_cv = read(folder, "_cv", z)
        if k is None:
            k, P_cv = made_cv(folder, z, os.path.join(RESULTS, run_name(m, cosmo)))
        if k is not None:
            return k, P_cv
    return read(folder, "", z)


def spectrum(m, phases=("normal",), **run):
    """k and the mean over phases of the spectra of a convergence run (run: cosmo, box, nsteps, z, cv)."""
    loaded = [s for s in (convergence_spectra(m, phase=phase, **run) for phase in phases) if s[0] is not None]
    return (loaded[-1][0], np.mean([P for _, P in loaded], axis=0)) if loaded else (None, None)


def boost(m, phases=("normal",), **run):
    """k and the boost P_mu / P_GR of the means over phases."""
    (k, P_mu), (_, P_gr) = spectrum(m, phases, **run), spectrum("GR", phases, **run)
    return (k, ratio(P_mu, P_gr)) if k is not None and P_gr is not None else (None, None)


def convergence_figures():
    """figures/mu_boost/all_boost_mu.pdf: all 15 spectra per page, the sections 1-5 of 3. above."""
    curve = lambda k, P, label, **style: {"k": k, "P": P, "label": label, **style}  # noqa: E731
    K, PAIR = {"kmin": 0.01, "kmax": 1.0}, ("normal", "reversed")
    B = {"ratio": True, "ylabel": r"$P_{\mu} / P_{\rm GR}$", **K}
    colours = {"A0.1": "C0", "A0.3": "C1", "A1.0": "C3"}
    look = lambda m: {"color": colours[m[:4]], "ls": "-" if m.endswith("3") else "--"}  # noqa: E731

    def paired(models, z, info=""):  # Boosts of the fiducial runs, both phases, with the control variate
        return [curve(k, b, m.replace("_", ", ") + info, **look(m)) for m in models
                for k, b in [boost(m, PAIR, z=z)] if k is not None]

    figures = []
    for z in (0.0, 1.0):  # 1. How A and n change the boost
        figures += [{"title": f"1. Gravity models mu(a) = 1 + A a^n: boost mu / GR at z = {z} (solid: n=3, dashed: "
                              "n=1)", **B,
                     "curves": paired(["A0.1_n3", "A0.3_n3", "A1.0_n3", "A0.1_n1", "A0.3_n1"], z, " (paired+CV)")},
                    {"title": f"1b. Varying amplitude A at fixed n = 3: boost mu / GR at z = {z} (paired+CV)", **B,
                     "curves": paired(["A0.1_n3", "A0.3_n3", "A1.0_n3"], z)},
                    {"title": f"1c. Varying exponent n (n=3 solid vs n=1 dashed) at A = 0.1, 0.3: boost mu / GR at z = "
                              f"{z}", **B, "curves": paired(["A0.1_n3", "A0.1_n1", "A0.3_n3", "A0.3_n1"], z)}]
    for z in (0.0, 1.0):  # 2. Phases and control variate
        k, ref = boost("A0.3_n3", PAIR, z=z)
        normal, rev, pair = (boost("A0.3_n3", ph, z=z, cv=False)[1] for ph in (("normal",), ("reversed",), PAIR))
        normal_cv = boost("A0.3_n3", z=z)[1]
        figures += [{"title": f"2a. Phases & Control Variate (A0.3_n3, z = {z}): boost mu / GR", **B, "curves": [
                        curve(k, normal, "normal (raw)", color="C0", ls=":"),
                        curve(k, rev, "reversed (raw)", color="C1", ls=":"),
                        curve(k, pair, "paired normal+reversed (raw)", color="C2", ls="--"),
                        curve(k, normal_cv, "normal (with CV)", color="C0", ls="-"),
                        curve(k, ref, "paired normal+reversed (with CV)", color="k", ls="-")]},
                    {"title": f"2b. Phases & Control Variate (A0.3_n3, z = {z}): boost relative to paired+CV (grey "
                              "band: +-0.5%)", "ratio": True, "ylabel": r"$B / B_{\rm paired+CV}$",
                     "ylim": (0.985, 1.015), "band": 0.005, **K, "curves": [
                        curve(k, ratio(normal, ref), "normal (raw) / paired+CV", color="C0", ls=":"),
                        curve(k, ratio(rev, ref), "reversed (raw) / paired+CV", color="C1", ls=":"),
                        curve(k, ratio(pair, ref), "paired (raw) / paired+CV", color="C2", ls="--"),
                        curve(k, ratio(normal_cv, ref), "normal (with CV) / paired+CV", color="C3", ls="-")]}]
    for z in (0.0, 1.0):  # 3. 30 against 40 time steps (normal phase)
        boosts, boost_ratios, spectrum_ratios = [], [], []
        for m, col in [("A0.3_n3", "C1"), ("A1.0_n3", "C3")]:
            (k, B30), B40 = boost(m, z=z), boost(m, nsteps=40, z=z)[1]
            boosts += [curve(k, B40, f"{m}, 40 steps", color=col, ls="-"),
                       curve(k, B30, f"{m}, 30 steps", color=col, ls="--")]
            boost_ratios.append(curve(k, ratio(B30, B40), f"{m}: B(30 steps) / B(40 steps)", color=col, ls="-"))
        for m, col in [("GR", "k"), ("A0.3_n3", "C1"), ("A1.0_n3", "C3")]:
            (k, P30), P40 = spectrum(m, z=z, cv=False), spectrum(m, nsteps=40, z=z, cv=False)[1]
            spectrum_ratios.append(curve(k, ratio(P30, P40), f"{m}: P(30 steps) / P(40 steps)", color=col, ls="-"))
        figures += [{"title": f"3a. Time steps (30 dashed vs 40 solid, z = {z}): boost mu / GR", **B, "curves": boosts},
                    {"title": f"3b. Time-step convergence of the BOOST at z = {z}: B(30 steps) / B(40 steps) (grey "
                              "band: +-0.5%)", "ratio": True, "ylabel": r"$B(30) / B(40)$", "ylim": (0.98, 1.02),
                     "band": 0.005, **K, "curves": boost_ratios},
                    {"title": f"3c. Time-step convergence of the SPECTRA at z = {z}: P(30 steps) / P(40 steps) (grey "
                              "band: +-1%)", "ratio": True, "ylabel": r"$P(30) / P(40)$", "ylim": (0.96, 1.04),
                     "band": 0.01, **K, "curves": spectrum_ratios}]
    for z in (0.0, 1.0):  # 4. Box size and resolution: L = 512 against 1024 Mpc/h (normal phase)
        (k1024, B1024_cv), B1024_raw = boost("A0.3_n3", z=z), boost("A0.3_n3", z=z, cv=False)[1]
        (k512, B512_cv), B512_raw = boost("A0.3_n3", box=512, z=z), boost("A0.3_n3", box=512, z=z, cv=False)[1]
        on1024 = lambda B512: np.array([np.interp(k1024, k512, b, left=np.nan, right=np.nan)  # noqa: E731
                                        for b in B512])
        figures += [{"title": f"4a. Box size / resolution (L = 512 vs L = 1024 Mpc/h, A0.3_n3, z = {z}): boost mu / GR",
                     **B, "curves": [
                        curve(k1024, B1024_cv, "L = 1024 Mpc/h (normal, with CV)", color="k", ls="-"),
                        curve(k512, B512_cv, "L = 512 Mpc/h (2x finer res, normal, with CV)", color="C3", ls="-"),
                        curve(k512, B512_raw, "L = 512 Mpc/h (2x finer res, normal, raw)", color="C0", ls=":")]},
                    {"title": f"4b. Box size / resolution convergence of BOOST at z = {z}: B(L=512) / B(L=1024) (grey "
                              "band: +-1%)", "ratio": True, "ylabel": r"$B(L=512) / B(L=1024)$", "ylim": (0.95, 1.05),
                     "band": 0.01, **K, "curves": [
                        curve(k1024, ratio(on1024(B512_cv), B1024_cv), "B(L=512 CV) / B(L=1024 CV)", color="C3",
                              ls="-"),
                        curve(k1024, ratio(on1024(B512_raw), B1024_raw), "B(L=512 raw) / B(L=1024 raw)", color="C0",
                              ls=":")]}]
    # 5. Cosmological parameters at z = 0 (A0.3_n3, normal phase)
    (k_fid, B_fid), B_fid_raw, P_fid_gr = boost("A0.3_n3"), boost("A0.3_n3", cv=False)[1], spectrum("GR")[1]
    plus, minus = [], []
    for idx, (param, (fid, values)) in enumerate(list(COSMOLOGIES.items())[:5]):
        c_bratio, c_pratio = [], []
        c_boost = [curve(k_fid, B_fid, f"Planck fiducial ({param}={fid})", color="k", ls="-")]
        for v, s, col, summary in zip(values, ("-5σ", "+3σ" if param == "wa" else "+5σ"), ("C0", "C3"), (minus, plus)):
            (k, B_cv), B_raw = boost("A0.3_n3", cosmo=f"{param}{v}"), boost("A0.3_n3", cosmo=f"{param}{v}", cv=False)[1]
            c_boost.append(curve(k, B_cv, f"{param} = {v} ({s}, CV)", color=col, ls="-"))
            c_bratio += [curve(k, ratio(B_cv, B_fid), f"{param} = {v} ({s}, CV)", color=col, ls="-"),
                         curve(k, ratio(B_raw, B_fid_raw), f"{param} = {v} ({s}, raw)", color=col, ls=":")]
            c_pratio.append(curve(k, ratio(spectrum("GR", cosmo=f"{param}{v}")[1], P_fid_gr), f"{param} = {v} ({s})",
                                  color=col, ls="-"))
            summary.append(curve(k, ratio(B_cv, B_fid), f"{param} {s} ({v})", color=f"C{idx}", ls="-"))
        figures += [{"title": f"5.{idx + 1}a Varying {param} (A0.3_n3, z = 0): boost mu / GR (with CV)", **B,
                     "curves": c_boost},
                    {"title": f"5.{idx + 1}b Varying {param} (A0.3_n3, z = 0): boost relative to Planck fiducial (grey "
                              "band: +-0.5%)", "ratio": True, "ylabel": r"$B(\theta) / B_{\rm fid}$",
                     "ylim": (0.97, 1.03), "band": 0.005, **K, "curves": c_bratio},
                    {"title": f"5.{idx + 1}c Varying {param} (GR, z = 0): spectra relative to Planck fiducial (grey "
                              "band: +-5%)", "ratio": True, "ylabel": r"$P_{\rm GR}(\theta) / P_{\rm GR, fid}$",
                     "ylim": (0.5, 1.5), "band": 0.05, **K, "curves": c_pratio}]
    for title, curves in [("5.6a Summary (+5σ / +3σ)", plus), ("5.6b Summary (-5σ)", minus)]:
        figures.append({"title": f"{title}: cosmological parameters' effect on boost B(theta) / B_fid at z = 0 (band: "
                                 "+-0.5%)", "ratio": True, "ylabel": r"$B(\theta) / B_{\rm fid}$", "ylim": (0.97, 1.03),
                        "band": 0.005, **K, "curves": curves})
    save_pages(figures, "mu_boost/all_boost_mu.pdf")


# ---------------------------------------------------------------------------------------------- 4. theory figures
KEY = [(0, 0), (1, 1), (2, 2), (3, 3), (0, 4)]  # The five spectra of the summary page
KMIN, KMAX = 0.01, 1.0
TOL_SPECTRUM, TOL_BOOST = 0.02, 0.005  # In units of sqrt(P_ii P_jj)
LOOK = {"sim": dict(color=INK, label="simulation (normal + CV)"),
        "oneloop": dict(color=BLUE, label="one-loop (CLEFT, EdS kernels)"),
        "zel": dict(color=ORANGE, ls="--", label="Zel'dovich")}


def load(m, source, z=0.0):
    """k and [15, nk] of the fiducial normal-phase convergence run of model m: source "sim" (with the control variate),
    "zel" (its Zel'dovich prediction) or "oneloop" (results/mu_convergence/theory/<m>_EdS)."""
    if source == "oneloop":
        return read(os.path.join(RESULTS, "mu_convergence", "theory", f"{m}_EdS"), "_oneloop", z)
    return read(os.path.join(RESULTS, run_name(m)), {"sim": "_cv", "zel": "_zeldovich"}[source], z)


def agreement_k(k, x, tol):
    """The largest k such that |x| <= tol in every bin from KMIN up to it (NaN: not even at KMIN)."""
    sel = k >= KMIN
    ok = np.abs(np.nan_to_num(x[sel], nan=np.inf)) <= tol
    if not ok[0]:
        return np.nan
    bad = np.where(~ok)[0]
    return k[sel][bad[0] - 1] if bad.size else k[sel][-1]


def reach(m, source, p, kind, z):
    """Up to which k the theory reproduces the simulation in spectrum p: kind "spectrum" (within TOL_SPECTRUM) or
    "boost" (the change mu - GR within TOL_BOOST); None without the theory."""
    (k, sim), sim_gr, i = load(m, "sim", z), load("GR", "sim", z)[1], PAIRS.index(p)
    th, th_gr = load(m, source, z)[1], load("GR", source, z)[1]
    if th is None or (kind == "boost" and (m == "GR" or th_gr is None)):
        return None
    if kind == "spectrum":
        return agreement_k(k, (th[i] - sim[i]) / norm(sim_gr)[i], TOL_SPECTRUM)
    return agreement_k(k, ((th[i] - th_gr[i]) - (sim[i] - sim_gr[i])) / norm(sim_gr)[i], TOL_BOOST)


def theory_summary(out, z):
    """Two tables, models x key spectra: the k up to which each theory reproduces the spectrum and the boost."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 8.5))
    fig.suptitle(f"Up to which k (h/Mpc) does the theory reproduce the simulation? z = {z}", fontsize=13, x=0.06,
                 ha="left", color=INK)
    titles = {"spectrum": f"Spectrum: |P_theory - P_sim| / sqrt(P_ii P_jj) <= {TOL_SPECTRUM} for all k up to ...",
              "boost": f"Change mu - GR: |D_theory - D_sim| <= {TOL_BOOST}, D = (P_mu - P_GR) / sqrt(P_ii P_jj), "
                       "for all k up to ..."}
    fmt = lambda v: "-" if v is None else ("< 0.01" if np.isnan(v) else f"{v:.2f}")  # noqa: E731
    for ax, kind in zip(axes, ("spectrum", "boost")):
        ax.axis("off")
        ax.set_title(titles[kind], loc="left", fontsize=10.5, color=INK)
        text, colour = [], []
        for m in MODELS[kind == "boost":]:  # No GR row for the change mu - GR
            text.append([m if m == "GR" else "A = {}, n = {}".format(*(x[1:] for x in m.split("_")))])
            colour.append(["white"])
            for p in KEY:
                zel, one = (reach(m, source, p, kind, z) for source in ("zel", "oneloop"))
                text[-1].append(f"{fmt(zel)}  |  {fmt(one)}")
                best = max([v for v in (zel, one) if v is not None and not np.isnan(v)], default=KMIN)
                shade = np.clip(np.log10(best / KMIN) / np.log10(KMAX / KMIN), 0, 1)  # Sequential blue by reach
                colour[-1].append(matplotlib.colors.to_hex((1 - 0.35 * shade, 1 - 0.2 * shade, 1)))
        cells = ax.table(cellText=text, cellColours=colour, colWidths=[0.16] + [0.168] * len(KEY), loc="upper left",
                         colLabels=["model"] + [rf"$P_{{{NAMES[i]}\,{NAMES[j]}}}$" for i, j in KEY],
                         cellLoc="center", bbox=[0.0, 0.0, 1.0, 0.88])
        cells.auto_set_font_size(False)
        cells.set_fontsize(9.5)
        for cell in cells.get_celld().values():
            cell.set_edgecolor("white")
    fig.text(0.06, 0.02, "Each cell: Zel'dovich  |  one-loop. '< 0.01': off already at k = 0.01; '-': not available. "
             "Darker: the better of the two reaches further.", fontsize=9, color=MUTED)
    out.savefig(fig)
    plt.close(fig)


def theory_pages(z):
    """Per model a page with the spectra, one with simulation - theory and (mu models) one with the change mu - GR."""
    figures, sim_gr = [], load("GR", "sim", z)[1]
    th_gr = {s: load("GR", s, z)[1] for s in ("oneloop", "zel")}
    nrm = norm(sim_gr)
    for m in MODELS:
        k, sim = load(m, "sim", z)
        curves = [{"k": k, "P": sim, "label": LOOK["sim"]["label"], "color": INK}]
        differences, changes = [], [{"k": k, "P": (sim - sim_gr) / nrm, "label": "simulation", "color": INK}]
        for s in ("oneloop", "zel"):
            th = load(m, s, z)[1]
            if th is None:
                continue
            look = {"color": LOOK[s]["color"], "ls": LOOK[s].get("ls", "-")}
            curves.append({"k": k, "P": th, "label": LOOK[s]["label"], **look})
            differences.append({"k": k, "P": (sim - th) / nrm, "label": "simulation - " + LOOK[s]["label"], **look})
            if th_gr[s] is not None:
                changes.append({"k": k, "P": (th - th_gr[s]) / nrm, "label": LOOK[s]["label"], **look})
        K = {"kmin": KMIN, "kmax": KMAX}
        figures += [{"title": f"{pretty(m)}, z = {z}: simulation (normal phase + control variate) and theory", **K,
                     "curves": curves},
                    {"title": f"{pretty(m)}, z = {z}: (simulation - theory) / sqrt(P_ii P_jj), GR simulation diagonals "
                              "(grey band: +-0.02; y range per panel)", "ratio": True, "line": 0.0, "band": 0.02,
                     "ylabel": r"$(P_{\rm sim} - P_{\rm theory}) / \sqrt{P_{ii} P_{jj}}$", **K, "curves": differences}]
        if m != "GR":
            figures.append({"title": f"{pretty(m)}, z = {z}: change mu - GR, D = (P_mu - P_GR) / sqrt(P_ii P_jj), "
                                     "simulation and theory (y range per panel)", "ratio": True, "line": 0.0,
                            "ylabel": r"$(P_\mu - P_{\rm GR}) / \sqrt{P_{ii} P_{jj}}$", **K, "curves": changes})
    save_pages(figures, "mu_boost/theory_vs_sim.pdf")


def theory():
    with plt.rc_context({"font.size": 10, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"}):
        with pdf("mu_boost/theory_vs_sim_summary.pdf") as out:
            theory_summary(out, 0.0)
        print("Saved", os.path.join(ROOT, "figures", "mu_boost", "theory_vs_sim_summary.pdf"))
        theory_pages(0.0)


# ---------------------------------------------------------------------------------------------- 5. stitching
# Just above the fundamental mode 0.006: the CV spectra are already Zel'dovich + (N-body - Zel'dovich field), nearly
# free of cosmic variance, so theory only extends them
KT, WIDTH = 0.012, 0.3
NABLA = [p for p, (i, j) in enumerate(PAIRS) if 4 in (i, j)]


def blend(k, P_sim, P_theory, kt, width):
    """[1 - w(k)] P_theory + w(k) P_sim (arrays [..., nk] on the same k), w = 1/2 [1 + tanh(ln(k / kt) / width)]."""
    w = 0.5 * (1.0 + np.tanh(np.log(np.asarray(k) / kt) / width))
    return (1.0 - w) * P_theory + w * P_sim


def min_eigenvalue(P):
    """The smallest eigenvalue of the 5x5 matrix of [15, nk], relative to its largest diagonal element, per k."""
    M = np.zeros((P.shape[1], 5, 5))
    for p, (i, j) in enumerate(PAIRS):
        M[:, i, j] = M[:, j, i] = P[p]
    return np.linalg.eigvalsh(M)[:, 0] / np.max(np.abs(np.diagonal(M, axis1=1, axis2=2)), axis=1)


def slope_jump(k, P, sel):
    """The largest |change of d ln|P| / d ln k| between neighbouring bins in sel (a measure of kinks and noise)."""
    s = np.diff(np.log(np.abs(P[:, sel]) + 1e-300), axis=1) / np.diff(np.log(k[sel]))
    return np.max(np.abs(np.diff(s, axis=1)), axis=1)


def D_stitched(m, source, kt, width):
    """The stitched change D = (P_mu - P_GR) / sqrt(P_ii P_jj) (GR simulation diagonals), or None without theory."""
    (k, sg), s = load("GR", "sim"), load(m, "sim")[1]
    th, thg = load(m, source)[1], load("GR", source)[1]
    if th is None or thg is None:
        return None
    return blend(k, (s - sg) / norm(sg), (th - thg) / norm(sg), kt, width)


def stitch(k10=None, k90=None):
    kt, width, out = KT, WIDTH, "stitch.pdf"
    if k90:
        kt, width = np.sqrt(float(k10) * float(k90)), np.log(float(k90) / float(k10)) / 2.2
        out = f"stitch_{k10}_{k90}.pdf"
    k, s = load("GR", "sim")
    window, low, sel = (k > 0.015) & (k < 0.15), (k > 0.006) & (k < 0.03), (k > 0.006) & (k < 0.3)
    print(f"Stitch: kt = {kt}, width = {width} in ln k (10-90% between k = "
          f"{kt * np.exp(-1.1 * width):.3f} and {kt * np.exp(1.1 * width):.3f} h/Mpc)\n")
    print("1. Smallest eigenvalue of the 5x5 matrix / largest diagonal, minimum over k in (0.006, 0.3) "
          "(< 0: some biases give a negative tracer spectrum)")
    print(f"  {'model':10s} {'sim':>10s} {'zel':>10s} {'oneloop':>10s} {'stitch zel':>11s} {'stitch 1L':>10s}")
    for m in MODELS:
        sim, zel, one = (load(m, source)[1] for source in ("sim", "zel", "oneloop"))
        row = [np.nan if x is None else np.min(min_eigenvalue(x)[sel]) for x in (sim, zel, one)]
        row += [np.nan if th is None else np.min(min_eigenvalue(blend(k, sim, th, kt, width))[sel])
                for th in (zel, one)]
        print(f"  {m:10s}" + "".join(f"{v:+11.1e}" for v in row))

    print("\n2. Smoothness in the transition region (0.015 < k < 0.15): largest jump in d ln|P| / d ln k between "
          "neighbouring bins, GR\n   (sim alone | stitched with Zel'dovich | theory alone); the stitch must not add "
          "jumps")
    th = load("GR", "zel")[1]
    jumps = [slope_jump(k, x, window) for x in (s, blend(k, s, th, kt, width), th)]
    for p, (i, j) in enumerate(PAIRS):
        print(f"   P_{i}{j}: {jumps[0][p]:6.2f} | {jumps[1][p]:6.2f} | {jumps[2][p]:6.2f}")

    print("\n3a. (stitched - simulation) / sqrt(P_ii P_jj) x 1e3, mean over 0.006 < k < 0.03 (what the theory "
          "replaces), GR")
    for source in ("zel", "oneloop"):
        r = 1e3 * np.mean(((blend(k, s, load("GR", source)[1], kt, width) - s) / norm(s))[:, low], axis=1)
        print(f"   {source:8s}" + " ".join(f"{v:+6.2f}" for v in r))

    print("\n3b. Sensitivity of the stitched change mu - GR, D = (P_mu - P_GR) / sqrt(P_ii P_jj), to kt and the theory:"
          "\n    max |D - D_ref| x 1e3 over 0.006 < k < 0.3, ref = Zel'dovich at kt = %g; nabla^2 spectra left out"
          % kt)
    keep = [p for p in range(15) if p not in NABLA]
    for m in MODELS[1:]:
        ref = D_stitched(m, "zel", kt, width)
        row = [np.nan if d is None else 1e3 * np.max(np.abs(d - ref)[keep][:, sel]) for d in
               (D_stitched(m, source, kt_, width) for source, kt_ in [("zel", 0.03), ("zel", 0.05), ("oneloop", kt),
                                                                     ("oneloop", 0.05)])]
        print(f"   {m:8s} zel kt0.03 {row[0]:6.2f} | zel kt0.05 {row[1]:6.2f} | 1L kt{kt:g} {row[2]:6.2f} | "
              f"1L kt0.05 {row[3]:6.2f}")

    # Per mu model: the change D (simulation and stitched) and the error of the stitched D, D_stitched - D_sim
    figures, span = [], f"10-90% from k = {kt * np.exp(-1.1 * width):.3f} to {kt * np.exp(1.1 * width):.3f}"
    for m in MODELS[1:]:
        D_sim = (load(m, "sim")[1] - s) / norm(s)
        changes, errors = [{"k": k, "P": D_sim, "label": "simulation (normal + CV)", "color": INK}], []
        for source, colour in (("zel", ORANGE), ("oneloop", BLUE)):
            d = D_stitched(m, source, kt, width)
            if d is not None:
                changes.append({"k": k, "P": d, "label": f"stitched with {source}, {span}", "color": colour})
                errors.append({"k": k, "P": d - D_sim, "label": f"stitched with {source} - simulation",
                               "color": colour})
        figures += [{"title": f"{pretty(m)}, z = 0: change mu - GR, D = (P_mu - P_GR) / sqrt(P_ii P_jj) (y range per "
                              "panel)", "ratio": True, "line": 0.0,
                     "ylabel": r"$(P_\mu - P_{\rm GR}) / \sqrt{P_{ii} P_{jj}}$", "kmin": 0.005, "kmax": 1.0,
                     "curves": changes},
                    {"title": f"{pretty(m)}, z = 0: error of the stitched D, D_stitched - D_sim (grey band +-0.001; y "
                              "range per panel)", "ratio": True, "line": 0.0, "band": 0.001,
                     "ylabel": r"$D_{\rm stitched} - D_{\rm sim}$", "kmin": 0.005, "kmax": 0.2, "curves": errors}]
    save_pages(figures, f"mu_boost/{out}")


# ---------------------------------------------------------------------------------------------- 6. the euclid25 tests
E25 = os.path.join(RESULTS, "tests_e25")
SHORT = ["1", "d", "d2", "s2", "n"]
SHOW = [(0, 0), (1, 1), (2, 2), (3, 3), (0, 2), (1, 3), (0, 4), (4, 4)]


def table(title, k, f, bins, fmt="{:+8.2f}"):
    print(title)
    print("  k (h/Mpc)  " + "".join(f"{SHORT[i] + SHORT[j]:>8s}" for i, j in SHOW))
    for lo, hi in bins:
        m = (k > lo) & (k <= hi)
        print(f"  {lo:.2f}-{hi:.2f}  " + "".join(fmt.format(f(PAIRS.index(p), m)) for p in SHOW))


def log_info(folder):
    """From a run's log: the elapsed time of a step (a function), the errors, the peak memory per task, mu(a)."""
    log = open(os.path.join(folder, "log.txt")).read()
    elapsed = r"Total elapsed time for \[\s*{}\]:\s+([\d.]+)"
    t = lambda w: float((re.findall(elapsed.format(re.escape(w)), log) or [0])[-1])  # noqa: E731
    errs = sorted(set(l.strip()[:110] for l in log.splitlines() if "ERROR" in l or "Abort" in l))  # noqa: E741
    peak = (re.findall(r"Peak RSS:\s+([\d.]+) MB \(max", log) or ["?"])[-1]
    return t, errs, peak, re.findall(r"mu\(a = [^\n]*", log)[:2]


def analyze_A():
    bins = [(0.02, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 1.6)]
    for tag in ["A0.3_n3_planck", "A1.0_n1_w0wa"]:
        k, pred = read(os.path.join(E25, "A", f"{tag}_pred", "r"), "_zeldovich")
        fields = sorted(glob.glob(os.path.join(E25, "A", f"{tag}_s*", "r")))
        F = np.array([read(r, "_zeldovichfield")[1] for r in fields])
        mean, err = F.mean(0), F.std(0, ddof=1) / np.sqrt(len(F))
        print(f"\n=== {tag}: {len(F)} Zel'dovich fields against the prediction")
        table(" bias the control variate would add, beta (mean - prediction) / prediction (%)", k,
              lambda p, m: 100 * np.mean(beta(k)[m] * (mean[p][m] - pred[p][m]) / pred[p][m]), bins)
        table(" (mean - prediction) in units of the error of the mean (sigma)", k,
              lambda p, m: np.mean((mean[p][m] - pred[p][m]) / err[p][m]), bins)


def analyze_B():
    for folder in sorted(glob.glob(os.path.join(E25, "B", "*", "r"))):
        done = bool(glob.glob(os.path.join(folder, "snapshot_*_z0.000", "hybridbias_z0.000.txt")))
        t, errs, peak, mu = log_info(folder)
        print(f"{folder.split(os.sep)[-2]:28s} finished: {done} | {t('The whole simulation'):.0f} s | peak/task {peak} "
              f"MB | {'; '.join(m.strip() for m in mu)}" + (f" | ERRORS: {errs[:2]}" if errs else ""))


def analyze_C():
    for nm in (256, 384, 512):
        folder = os.path.join(E25, "C", f"nmesh{nm}", "r")
        snap = glob.glob(os.path.join(folder, "snapshot_*_z0.000"))
        files = {os.path.basename(f): os.path.getmtime(f) for f in glob.glob(os.path.join(snap[0], "*"))} if snap \
            else {}
        t, errs, peak, _ = log_info(folder)
        zf, zp = files.get("hybridbias_zeldovichfield_z0.000.txt"), files.get("hybridbias_zeldovich_z0.000.txt")
        print(f"hybridbias_nmesh {nm} (k_Ny {np.pi * nm / 1024:.2f} h/Mpc): prediction "
              f"{(zp - zf) / 60 if zp and zf else float('nan'):.1f} min after the field | whole run "
              f"{t('The whole simulation'):.0f} s | peak/task {peak} MB" + (f" | ERRORS {errs[:2]}" if errs else ""))


def analyze_D():
    bins = [(0.01, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0)]
    cv = lambda m, c: made_cv(os.path.join(RESULTS, run_name(m, c)))  # noqa: E731
    (k, gf), mf = cv("GR", "fiducial"), cv("A0.3_n3", "fiducial")[1]
    for c in sorted(os.path.basename(f).split("_")[1] for f in glob.glob(os.path.join(RESULTS, run_name("GR", "ns*")))):
        g, m = cv("GR", c)[1], cv("A0.3_n3", c)[1]
        table(f"\n{c}: boost / fiducial boost - 1 (%), A0.3_n3, z = 0, with control variate", k,
              lambda p, mm: 100 * np.mean((m[p][mm] / g[p][mm]) / (mf[p][mm] / gf[p][mm]) - 1), bins)
        table(f"{c}: GR spectra / fiducial - 1 (%)", k, lambda p, mm: 100 * np.mean(g[p][mm] / gf[p][mm] - 1), bins)


def e25_analysis(*parts):
    for part in parts or "ABCD":
        {"A": analyze_A, "B": analyze_B, "C": analyze_C, "D": analyze_D}[part]()


COMMANDS = {"prior": prior, "forms": forms, "convergence": convergence, "oneloop": oneloop, "theory": theory,
            "stitch": stitch, "e25": e25, "e25_analysis": e25_analysis}
if __name__ == "__main__":
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if not args or args[0] not in COMMANDS:
        sys.exit(__doc__)
    COMMANDS[args[0]](*args[1:])
