#!/usr/bin/env python3
"""Which cosmological parameters can be fixed at Planck in the mu(a) emulator? How much does the cosmology change the
mu - GR change of the spectra, D_ij = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR)?

QUESTIONS (all full scale, as production: 1024^3 particles, 1024 Mpc/h, 30 steps; GR and mu from the same initial
conditions, seed 1001, fixed amplitude; no control variate, not needed for a difference at the same seed)
  1. mu_cosmology (2026-11-17/18): how much does each parameter change D, for 7 realistic mu(a) = 1 + A a^n?
     Planck 2018 and one parameter at a time at -5 / +5 sigma (Omega_cdm, h, A_s, n_s, w0, wa (+3 sigma), Omega_b),
     7 joint extremes, seeds 1002, 1003 of the fiducial for the noise; z = 1, 0. 24 cosmologies x (GR + 7 models) in
     results/mu_cosmology/<cosmology>/<model>/ (run with NBODY=<FML>/SimulationCode/nbody_float).
  2. fixing_test (2026-11-18): the error of fixing h and A_s at Planck, directly (no emulator): 3 cosmologies of the
     v0 prior (Omega_cdm, w0, wa), GR + 3 mu models each, run with h, A_s at Planck and shifted (random within +-3
     sigma); z = 1, 0. 24 runs in results/fixing_test/c<i>/<planck|shifted>/<model>/.
  3. fixing_test_wide (2026-11-23/24): can h, n_s, Omega_b (and sigma8) stay at Planck over the wide (BACCO) prior?
     The same direct test with the largest shifts the prior allows; cosmologies of the v0 prior, GR + 1 mu each;
     z = 1.5, 1, 0; results/fixing_test_wide/c<i>/<version>/<GR|mu0>/, the designs in results/fixing_test_wide/:
       part 1  design.txt: 6 cosmologies, planck (h, n_s, Omega_b, A_s at Planck) vs shifted (h, n_s, Omega_b, sigma8
               at a random corner of the BACCO box, A_s solved for sigma8)
       part 2  design_s8only.txt: s8only (h, n_s, Omega_b at Planck, sigma8 at the corner value), and cosmologies 6, 7
               at the corners of (h, n_s, Omega_b) that 0-5 miss (shifted, s8only)
       part 3  design_single.txt: only_h, only_ns, only_Ob (one parameter at its corner, sigma8 at the corner value)
       part 4  design_noise.txt: the noise of one run, s8only of cosmologies 0, 1, 5 with seeds 1002, 1003
       part 5  design_interior_<X>.txt: X at random values inside its range, 6 new cosmologies each (s8only, only_X):
               Ob (c120-125, chosen by `decide` on 2026-11-23), ns (c110-115) and h (c100-105) run on 2026-11-24.
     The measure (as for question 1): mean |D_moved - D_Planck| over a k range in % of max_k |D_Planck| (0.01 < k < 1),
     the worst of the main spectra (11, dd, d2d2, s2s2), against the noise of one run (one seed against another /
     sqrt(2)).

COMMANDS: python3 studies/fixing.py COMMAND [ARGS]  (replaces; writes)
  mu-run [--dry-run]       results/mu_cosmology/{run_all,run_helper,run_extra}.py (with --inputs): the input P(k) in
                           results/mu_cosmology/input/ and the runs; start it on every node (they share the queue)
  mu-table [z]             results/mu_cosmology/analyze.py [z]: prints the change of D per model, cosmology and k bin
  mu-plot                  scripts/plot_mu_cosmology.py: figures/mu_boost/cosmology.pdf (page 1 verdict at z = 0 on
                           the scale of a 1-sigma shift; pages 2-4 z = 0: per gravity model, all 15 spectra, k
                           dependence; pages 5-7 the same at z = 1)
  test-design              scripts/run_fixing_test.py --design-only: results/fixing_test/design.txt
  test-run [--dry-run]     scripts/run_fixing_test.py: the input P(k) (results/fixing_test/input/) and the runs
  wide-design PART [X]     scripts/run_fixing_test_wide.py --design-only | --design-s8only | --design-single |
                           --design-noise | --design-interior X, for PART 1 | 2 | 3 | 4 | 5 (X: h, ns or Ob): the design
                           file of that part and its input P(k) (CLASS, A_s solved for sigma8)
  wide-run [--dry-run]     scripts/run_fixing_test_wide.py: the runs of every part whose design exists
  wide-summary [PART ...]  scripts/analyze_fixing_test_wide.py [planck|s8only|single|noise|interior] (default all):
                           results/fixing_test_wide/summary_<PART>.txt, also printed
  wide-plot                scripts/plot_fixing_test_wide.py: figures/fixing_test_wide.pdf (2 pages: every
                           comparison against the noise; D(k) of the worst cosmology for h)
  wide-plot-cosmology      scripts/plot_fixing_wide_cosmology.py: figures/mu_boost/cosmology_wide.pdf (pages 1-2
                           verdict at z = 0, 1; 3-5 z = 0: per cosmology, all 15 spectra, k dependence; 6-8 z = 1)
  decide                   scripts/overnight.py (its decision): from part 3, per parameter worst effect / noise < 1:
                           fixable, > 3: vary, else an interior test (part 5) for the 2 closest to fixable; writes
                           results/overnight/decision.txt and the interior designs
  report [intermediate]    scripts/overnight.py (its report): results/overnight/STATUS.txt and REPORT.txt (status,
                           decision, wide-summary, and the low-res emulator, N-test, smoke and SymBoltz summaries the
                           other studies wrote)
The node drivers were scheduling only: scripts/night_node.sh (2026-11-23) = on every node `wide-run` until `decide` had
run, `wide-run` again, then production.py production_smoke_wide 1 and the low-res emulator test; scripts/day_node.sh
(2026-11-24) = the 3-mu low-res test, `wide-design 5 ns`, `wide-run`, `wide-design 5 h`, `wide-run`.

FINDINGS
  1. mu_cosmology (verdict at z = 0, per 1-sigma Planck shift against the noise of one run, 0.44 / 1.03 / 1.23 % of D
     at k 0.01-0.3 / 0.3-0.6 / 0.6-1): Omega_b, n_s, A_s, h could be fixed (h worst: 0.08 / 0.36 / 0.83 %); Omega_cdm
     (0.7 / 1.3 / 2.1 %), w0 and wa must vary; the joint +-5 sigma extremes move D by up to 17 % at small scales.
  2. fixing_test: h and A_s shifted by up to 3 sigma move D by up to 3.8 % of its size at k 0.6-1 (z = 0), ~3x the
     noise of one run (no analysis script was kept; superseded by question 3).
  3. Part 1: fixing h, n_s, Omega_b and sigma8 fails, sigma8 dominating (up to 21 % of D at k 0.6-1, z = 0). Part 2:
     with sigma8 varied, fixing h, n_s, Omega_b still moves D by up to 8 %, 2-4x the noise. Part 4: the noise of one
     run with the wide prior is 0.42 / 0.93 / 2.0 % (z = 0), twice that of question 1 at small scales. Part 3 (corners,
     against that noise): h up to 3.8x, n_s 2.2x, Omega_b 2.8x; the single effects add up (sum = all three within the
     noise). Part 5 (typical values): h still 3.1x, n_s 1.3x, Omega_b 1.4x. Verdict (2026-11-24): vary all 9 parameters
     (production.py FIXED_AT_PLANCK = ()).
NOTES
  - results/fixing_test/design.txt was made with the first make_design of 2026-11-18 (see test_design): test-design does
    not reproduce it (all other design files are reproduced row for row).
  - Part 5 seeds the design with 20261125 + len(X), so ns and Ob got the same cosmologies and sigma8: c110-c115/s8only
    are symlinks to c120-c125/s8only (made by hand on 2026-11-24), and their parameter files name the c12x inputs.
"""
import glob
import itertools
import os
import subprocess
import sys
import time
from functools import lru_cache

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
import design  # noqa: E402
import emulator  # noqa: E402
import plots  # noqa: E402  (the matplotlib backend and colours)
import runs  # noqa: E402
import spectra  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

RESULTS = os.path.join(runs.ROOT, "results")
MU, TEST, WIDE, OVERNIGHT = (os.path.join(RESULTS, f) for f in ("mu_cosmology", "fixing_test", "fixing_test_wide",
                                                                 "overnight"))
PAIRS, MAIN = emulator.PAIRS, emulator.MAIN  # The 15 spectra; the main four, 11, dd, d2d2, s2s2
P = runs.PLANCK
RANGES = [("large scales", 0.01, 0.3), ("intermediate scales", 0.3, 0.6), ("small scales", 0.6, 1.0)]


def change(k, D, D_ref, lo, hi, pairs=MAIN):
    """The measure: mean |D - D_ref| over lo < k < hi in % of max |D_ref| over 0.01 < k < 1, the worst of the
    spectra."""
    sel, kk = (k > lo) & (k < hi), (k > 0.01) & (k < 1.0)
    return max(100 * np.abs(D[p] - D_ref[p])[sel].mean() / np.abs(D_ref[p][kk]).max() for p in pairs)


def measure(k, D, D_ref):
    """change() in each k range of RANGES."""
    return [change(k, D, D_ref, lo, hi) for _, lo, hi in RANGES]


def slash(values, fmt="{:.2f}"):
    return "/".join(fmt.format(v) for v in values)


def load_D(gr_folder, mu_folder, z):
    """k and D [15, nk] of a GR and a mu run at z, or None if one has not finished."""
    (k, P_gr), (_, P_mu) = spectra.load_run(gr_folder, z), spectra.load_run(mu_folder, z)
    return None if P_gr is None or P_mu is None else (k, emulator.change(P_gr, P_mu))


# ---------------------------------------------------------------------------------------------- runs
def job(name, cosmology, model, input_file, redshifts, seed=design.SEED, **settings):
    """A run for runs.work: GR or mu = 1 + A a^n (model (A, n)) in the cosmology (cosmology_* parameters, the rest
    Planck), seed with fixed amplitude, no control variate (hybridbias_zeldovich*), the rest runs.PROJECT."""
    return (name, 64, {**P, **cosmology, **runs.gravity_parameters(model), "ic_type_of_input": "powerspectrum",
                       "ic_input_filename": input_file, "ic_random_seed": seed, "ic_fix_amplitude": True,
                       "ic_reverse_phases": False, "output_redshifts": redshifts,
                       "timestep_nsteps": runs.steps_per_interval(30, redshifts), "hybridbias_zeldovich": False,
                       "hybridbias_zeldovich_field": False, **settings})


def work(jobs, progress):
    """runs.work on the jobs that have not finished (--dry-run: only their parameter files). These runs have no control
    variate, so a finished output is marked by hybridbias_z<z>.txt."""
    jobs = [j for j in jobs if not runs.is_finished(os.path.join(RESULTS, j[0]), j[2]["output_redshifts"])]
    print(len(jobs), "runs to do", flush=True)
    if runs.DRY_RUN:
        for name, ntasks, parameters in jobs:
            runs.run(name, ntasks, **parameters)
    else:
        runs.work(jobs, progress, table="hybridbias")


def table(path):
    """The rows of a design file (lists of strings); none if it does not exist."""
    return [line.split() for line in open(path) if not line.startswith("#")] if os.path.exists(path) else []


def row_text(c, r):
    """The first columns of a design row (cosmology model Omega_cdm w0 wa A n mu0_equiv), as written by all parts."""
    return f"{c:4d} {r[1]:4s} {r[2]:9.6f} {r[3]:9.6f} {r[4]:9.6f} {r[5]:9.6f} {r[6]:8.6f} {r[7]:9.6f}"


def cosmology(r, **changed):
    """The cosmology_* parameters of a design row (Omega_cdm, w0, wa; the rest Planck), with these changed."""
    return {**P, "cosmology_OmegaCDM": float(r[2]), "cosmology_w0": float(r[3]), "cosmology_wa": float(r[4]), **changed}


def gravity(r):
    return "GR" if r[1] == "GR" else (float(r[5]), float(r[6]))


def write(path, header, lines):
    with open(path, "w") as f:
        f.write(header + "\n".join(lines) + "\n")
    print(open(path).read())


# ---------------------------------------------------------------------------------------------- 1. mu_cosmology
MU_Z = [1.0, 0.0]
MU_MODELS = ["GR", (0.3, 3.0), (-0.35, 1.0), (-0.5, 4.0), (0.2, 1.0), (1.0, 4.0), (0.6, 2.0), (-0.5, 2.0)]
# Realistic models only (equivalent DESI mu0 within ~3 sigma); A = -0.5 and 1 at n = 0.5 (growth -36 % / +125 %) were
# dropped on 2026-11-17, their runs stay in the folders. A0.2_n1 and A0.6_n2 have the same growth change (+7.2 %)
MU_SEEDS = ("fiducial_s1002", "fiducial_s1003")
SIGMA = {"cosmology_OmegaCDM": 0.0073, "cosmology_h": 0.0054, "cosmology_ns": 0.0042}  # Planck 2018
LO = {**{k: round(P[k] - 5 * s, 6) for k, s in SIGMA.items()}, "cosmology_As": 1.957e-09}  # -5 sigma
HI = {**{k: round(P[k] + 5 * s, 6) for k, s in SIGMA.items()}, "cosmology_As": 2.25109e-09}  # +5 sigma
W0, WA = {"lo": -1.4, "hi": -0.6}, {"lo": -1.45, "hi": 0.87}  # -5 / +5 sigma; wa: +3 sigma
MU_COSMOLOGIES = {"fiducial": {}}  # In priority order: one at a time, then joint extremes (w0 + wa < 0 in all)
for _key in ("cosmology_OmegaCDM", "cosmology_h", "cosmology_As", "cosmology_ns"):
    MU_COSMOLOGIES.update({f"{_key[10:]}_lo": {_key: LO[_key]}, f"{_key[10:]}_hi": {_key: HI[_key]}})
for _tag in ("lo", "hi"):
    MU_COSMOLOGIES.update({f"w0_{_tag}": {"cosmology_w0": W0[_tag]}, f"wa_{_tag}": {"cosmology_wa": WA[_tag]}})
MU_COSMOLOGIES.update({
    "all_hi": {**HI, "cosmology_w0": W0["hi"], "cosmology_wa": WA["lo"]},
    "all_lo": {**LO, "cosmology_w0": W0["lo"], "cosmology_wa": WA["hi"]},
    "mix_a": {"cosmology_OmegaCDM": HI["cosmology_OmegaCDM"], "cosmology_h": LO["cosmology_h"],
              "cosmology_As": LO["cosmology_As"], "cosmology_ns": HI["cosmology_ns"], "cosmology_w0": W0["hi"],
              "cosmology_wa": WA["lo"]},
    "mix_b": {"cosmology_OmegaCDM": LO["cosmology_OmegaCDM"], "cosmology_h": HI["cosmology_h"],
              "cosmology_As": HI["cosmology_As"], "cosmology_ns": LO["cosmology_ns"], "cosmology_w0": W0["lo"],
              "cosmology_wa": WA["hi"]},
    "w0lo_walo": {"cosmology_w0": W0["lo"], "cosmology_wa": WA["lo"]},  # (hi, hi) would have w0 + wa > 0
    "w0hi_walo": {"cosmology_w0": W0["hi"], "cosmology_wa": WA["lo"]},
    "w0lo_wahi": {"cosmology_w0": W0["lo"], "cosmology_wa": WA["hi"]},
    # Added 2026-11-17 (run_extra.py): Omega_b at -5 / +5 sigma (omega_b = 0.02237 +- 0.00015; Omega_cdm fixed), and
    # two more seeds of the fiducial cosmology (the noise)
    "Ob_lo": {"cosmology_Omegab": round(P["cosmology_Omegab"] - 5 * 0.00015 / P["cosmology_h"] ** 2, 6)},
    "Ob_hi": {"cosmology_Omegab": round(P["cosmology_Omegab"] + 5 * 0.00015 / P["cosmology_h"] ** 2, 6)},
    "fiducial_s1002": {}, "fiducial_s1003": {}})


def mu_name(model):
    return "GR" if model == "GR" else f"A{model[0]:g}_n{model[1]:g}"


def mu_input(label):
    return os.path.join(MU, "input", f"pofk_{'fiducial' if label.startswith('fiducial') else label}.txt")


def mu_run():
    jobs = []
    for label, changed in MU_COSMOLOGIES.items():
        assert {**P, **changed}["cosmology_w0"] + {**P, **changed}["cosmology_wa"] < 0, label
        runs.write_input_power({**runs.PROJECT, **P, **changed}, mu_input(label))  # Once per cosmology
        jobs += [job(f"mu_cosmology/{label}/{mu_name(m)}", changed, m, mu_input(label), MU_Z,
                     int(label[-4:]) if label.startswith("fiducial_s") else design.SEED, particle_allocation_factor=1.5)
                 for m in MU_MODELS]
    work(jobs, os.path.join(MU, "progress.txt"))


@lru_cache(maxsize=None)
def mu_D(label, model, z):
    return load_D(os.path.join(MU, label, "GR"), os.path.join(MU, label, mu_name(model)), z)


def mu_table(z="0"):
    """Per model and cosmology: |D_cosmology - D_fiducial| in % of max|D_fiducial|, worst of the shown spectra, in k
    bins; the noise from the seeds."""
    z, names = float(z), ["1", "d", "d2", "s2", "n"]
    show = [PAIRS.index(p) for p in [(0, 0), (1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)]]  # nabla^2 left out
    bins = [(0.01, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0)]
    binned = lambda k, Dc, Dref: np.array([[change(k, Dc, Dref, lo, hi, [p]) for lo, hi in bins] for p in show])
    print(f"z = {z}. Entries: |D_cosmology - D_fiducial| as % of max|D_fiducial|, worst of the spectra "
          f"{', '.join(names[PAIRS[p][0]] + names[PAIRS[p][1]] for p in show)}, in k bins {bins}")
    summary = {}
    for model in MU_MODELS[1:]:
        if mu_D("fiducial", model, z) is None:
            continue
        k, Df = mu_D("fiducial", model, z)
        print(f"\n=== {mu_name(model)}")
        noise = [binned(k, mu_D(s, model, z)[1], Df) for s in MU_SEEDS if mu_D(s, model, z) is not None]
        if noise:
            print(f"  {'noise (seeds)':14s}" + "".join(f"{v:8.2f}" for v in
                                                     np.max(np.mean(noise, axis=0), axis=0) / np.sqrt(2)))
        for label in list(MU_COSMOLOGIES)[1:-2]:
            if mu_D(label, model, z) is not None:
                c = binned(k, mu_D(label, model, z)[1], Df)
                summary.setdefault(label, []).append(np.max(c, axis=0))
                which = [names[PAIRS[show[a]][0]] + names[PAIRS[show[a]][1]] for a in np.argmax(c, axis=0)]
                print(f"  {label:14s}" + "".join(f"{v:8.2f}" for v in np.max(c, axis=0)) +
                      "   (" + ",".join(which) + ")")
    print("\nWorst over all models (%):")
    for label, rows in summary.items():
        print(f"  {label:14s}" + "".join(f"{v:8.2f}" for v in np.max(rows, axis=0)) + f"   ({len(rows)} models)")


# ---------------------------------------------------------------------------------------------- 2. fixing_test
def test_design():
    """3 cosmologies (GR + 3 mu) with h and A_s shifted by a random +-3 sigma (Planck 2018: 0.0054, ln A_s 0.014), the
    same for all models of a cosmology. NB: the design.txt in results was made with the first make_design (2026-11-18,
    git 5c387f41: an unoptimised Latin hypercube, Omega_cdm within Planck +-5 sigma), which make_design_v0 does not
    reproduce: running this again there would not match its finished runs."""
    rng = np.random.default_rng(20261119)
    rows = design.make_design_v0(3, rng, M=3)
    shifts = {c: (rng.uniform(-3, 3), rng.uniform(-3, 3)) for c in range(3)}
    os.makedirs(TEST, exist_ok=True)
    write(os.path.join(TEST, "design.txt"), "# cosmology model Omega_cdm w0 wa A n mu0_equiv h_shifted As_shifted "
          f"(planck: h 0.6736, As {P['cosmology_As']}); shifts in sigma: {shifts}\n",
          [row_text(r[0], r) + f" {P['cosmology_h'] + shifts[r[0]][0] * 0.0054:8.6f} "
           f"{P['cosmology_As'] * np.exp(shifts[r[0]][1] * 0.014):.6g}" for r in rows])


def test_run():
    jobs = [job(f"fixing_test/c{int(r[0]):03d}/{version}/{r[1]}", cosmology(r, **shifted), gravity(r),
                os.path.join(TEST, "input", f"pofk_c{int(r[0]):03d}_{version}.txt"), MU_Z)
            for r in table(os.path.join(TEST, "design.txt"))
            for version, shifted in (("planck", {}),
                                     ("shifted", {"cosmology_h": float(r[8]), "cosmology_As": float(r[9])}))]
    for _, _, parameters in jobs:
        runs.write_input_power({**runs.PROJECT, **parameters}, parameters["ic_input_filename"])
    work(jobs, os.path.join(TEST, "progress.txt"))


# ---------------------------------------------------------------------------------------------- 3. fixing_test_wide
WIDE_Z = [1.5, 1.0, 0.0]
DESIGN, DESIGN_S8, DESIGN_SINGLE, DESIGN_NOISE = (os.path.join(WIDE, f"design{s}.txt")
                                                  for s in ("", "_s8only", "_single", "_noise"))
# The BACCO ranges (Zennaro et al. 2023, arXiv:2101.12187, Eq. 8; was run_production.BACCO_FIXED, the same as prior
# v2 in core/design.py); sigma8 of the linear CDM + baryon P(k) at z = 0
BACCO = {"cosmology_h": (0.6, 0.8), "cosmology_ns": (0.92, 1.01), "cosmology_Omegab": (0.04, 0.06),
         "sigma8": (0.73, 0.90)}
SHIFTED = ("cosmology_h", "cosmology_ns", "cosmology_Omegab")
SINGLE = {"only_h": "cosmology_h", "only_ns": "cosmology_ns", "only_Ob": "cosmology_Omegab"}  # part 3
NOISE_COSMOLOGIES, NOISE_SEEDS = (0, 1, 5), (1002, 1003)  # part 4
INTERIOR = {"h": "cosmology_h", "ns": "cosmology_ns", "Ob": "cosmology_Omegab"}  # part 5: c100 + 10 i ...
NOISE_OLD = {0.0: (0.44, 1.03, 1.23), 1.0: (0.24, 0.33, 0.39)}  # mu_cosmology (Planck), mean measure, worst model


def interior_file(param):
    return os.path.join(WIDE, f"design_interior_{param}.txt")


def wide_input(c, version):
    return os.path.join(WIDE, "input", f"pofk_c{c:03d}_{version}.txt")


def solve_As(c, version, r, sigma8, **changed):
    """A_s for which cosmology c (design row r, these parameters changed from Planck) has this sigma8; writes its
    input P(k) for this version."""
    return runs.write_input_power_sigma8({**runs.PROJECT, **cosmology(r, **changed)}, sigma8, wide_input(c, version))


def wide_design(part, param=None):
    if part == "1":  # planck vs shifted: h, n_s, Omega_b, sigma8 at a different random corner per cosmology
        rng = np.random.default_rng(20261123)
        rows = design.make_design_v0(6, rng)
        corners = list(itertools.product((0, 1), repeat=4))
        picked = [corners[i] for i in rng.choice(len(corners), 6, replace=False)]
        lines = []
        for r in rows:  # GR comes first in each cosmology: its mu row reuses the GR row's values
            c = r[0]
            if r[1] == "GR":
                moved = {p: BACCO[p][picked[c][i]] for i, p in enumerate(SHIFTED)}
                runs.write_input_power({**runs.PROJECT, **cosmology(r)}, wide_input(c, "planck"))
                As = solve_As(c, "shifted", r, BACCO["sigma8"][picked[c][3]], **moved)
                s8 = [runs.sigma8_of_file(wide_input(c, v)) for v in ("planck", "shifted")]
            lines.append(row_text(c, r) + " " + " ".join(f"{v:.4f}" for v in moved.values()) +
                         f" {As:.6g} {s8[0]:.4f} {s8[1]:.4f}")
        commit = subprocess.run(["git", "-C", os.path.dirname(runs.CLASS), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip() or "unknown"
        write(DESIGN, f"# 6 cosmologies (GR + 1 mu) of the production prior (design.RANGE_V0), each run with h, n_s, "
              f"Omega_b, A_s at Planck (h {P['cosmology_h']}, n_s {P['cosmology_ns']}, Omega_b {P['cosmology_Omegab']}"
              f", A_s {P['cosmology_As']}) and shifted to a corner of the BACCO box {BACCO}; redshifts {WIDE_Z}; seed "
              f"{design.SEED}, fixed amplitude; CLASS {os.path.dirname(runs.CLASS)} commit {commit}\n# cosmology model "
              "Omega_cdm w0 wa A n mu0_equiv | shifted: h n_s Omega_b A_s | sigma8 planck, shifted\n", lines)
    elif part == "2":  # s8only: as planck but sigma8 at the corner value; 2 more cosmologies at the missed corners
        lines = []
        for line in open(DESIGN):
            r = line.split()
            if not line.startswith("#"):
                As8 = solve_As(int(r[0]), "s8only", r, float(r[13])) if r[1] == "GR" else As8
                lines.append(f"{line.rstrip()} {As8:.6g}")
        extra = [((0.6, 0.92, 0.06), 0.90), ((0.8, 1.01, 0.06), 0.73)]
        for r in design.make_design_v0(2, np.random.default_rng(20261124)):
            c, (corner, s8) = r[0] + 6, extra[r[0]]
            if r[1] == "GR":
                As = solve_As(c, "shifted", r, s8, **dict(zip(SHIFTED, corner)))
                As8 = solve_As(c, "s8only", r, s8)
                runs.write_input_power({**runs.PROJECT, **cosmology(r)}, wide_input(c, "planck"))
            lines.append(row_text(c, r) + " " + " ".join(f"{v:.4f}" for v in corner) +
                         f" {As:.6g} {runs.sigma8_of_file(wide_input(c, 'planck')):.4f} {s8:.4f} {As8:.6g}")
        write(DESIGN_S8, "# Part 2 of the wide fixing test: as design.txt plus A_s of version s8only (h, n_s, Omega_b "
                         "at "
              "Planck, sigma8 = the shifted sigma8); cosmologies 6, 7 added at the corners of (h, n_s, Omega_b) that "
              "0-5 miss (no planck version run for them)\n# cosmology model Omega_cdm w0 wa A n mu0_equiv | shifted: h "
              "n_s Omega_b A_s | sigma8 planck, shifted | A_s s8only\n", lines)
    elif part == "3":  # only_X: one parameter at its corner value, the others at Planck, sigma8 at the corner value
        lines = []
        for line in open(DESIGN_S8):
            r = line.split()
            if not line.startswith("#"):
                if r[1] == "GR":
                    As = [solve_As(int(r[0]), v, r, float(r[13]), **{p: float(r[8 + i])})
                          for i, (v, p) in enumerate(SINGLE.items())]
                lines.append(f"{line.rstrip()} " + " ".join(f"{a:.6g}" for a in As))
        write(DESIGN_SINGLE, "# Part 3 of the wide fixing test: as design_s8only.txt plus A_s of the versions " +
              " ".join(SINGLE) + " (one parameter at its corner value, the others at Planck, sigma8 = the shifted "
              "sigma8)\n", lines)
    elif part == "4":  # the noise runs: s8only of NOISE_COSMOLOGIES with the seeds NOISE_SEEDS
        write(DESIGN_NOISE, f"# Part 4: noise runs: version s8only of cosmologies {NOISE_COSMOLOGIES} with seeds "
              f"{NOISE_SEEDS}\n", [" ".join(map(str, NOISE_COSMOLOGIES))])
    elif part == "5":  # param at a random value inside its range (the typical error), sigma8 random; s8only, only_X
        key, lines = INTERIOR[param], []
        rng = np.random.default_rng(20261125 + len(param))  # NB: ns and Ob get the same seed, so the same cosmologies
        for r in design.make_design_v0(6, rng):
            c = 100 + 10 * list(INTERIOR).index(param) + r[0]
            if r[1] == "GR":
                value, s8 = rng.uniform(*BACCO[key]), rng.uniform(*BACCO["sigma8"])
                As = [solve_As(c, "s8only", r, s8), solve_As(c, f"only_{param}", r, s8, **{key: round(value, 6)})]
            lines.append(row_text(c, r) + f" {value:.6f} {s8:.4f} {As[0]:.6g} {As[1]:.6g}")
        write(interior_file(param), f"# Part 5: {param} at a random value inside {BACCO[key]}, sigma8 random; versions "
              f"s8only and only_{param}\n# cosmology model Omega_cdm w0 wa A n mu0_equiv {param} sigma8 A_s(s8only) "
              f"A_s(only_{param})\n", lines)


def wide_jobs():
    """The runs of every part whose design file exists, in the order of the parts."""
    out = []

    def add(r, version, seed=design.SEED, **changed):  # Version "<base>_s<seed>": the input of <base>, another seed
        out.append(job(f"fixing_test_wide/c{int(r[0]):03d}/{version}/{r[1]}", cosmology(r, **changed), gravity(r),
                       wide_input(int(r[0]), version.split("_s1")[0]), WIDE_Z, seed))

    shifted = lambda r: dict(zip((*SHIFTED, "cosmology_As"), map(float, r[8:12])))
    for r in table(DESIGN):  # part 1
        add(r, "planck")
        add(r, "shifted", **shifted(r))
    for r in table(DESIGN_S8):  # part 2
        if int(r[0]) >= 6:
            add(r, "shifted", **shifted(r))
        add(r, "s8only", cosmology_As=float(r[14]))
    for r in table(DESIGN_SINGLE):  # part 3
        for i, (version, p) in enumerate(SINGLE.items()):
            add(r, version, **{p: float(r[8 + i]), "cosmology_As": float(r[15 + i])})
    noise = [int(c) for row in table(DESIGN_NOISE) for c in row]  # part 4
    for seed in NOISE_SEEDS if noise else ():
        for r in table(DESIGN_S8):
            if int(r[0]) in noise:
                add(r, f"s8only_s{seed}", seed, cosmology_As=float(r[14]))
    for param, key in INTERIOR.items():  # part 5
        for r in table(interior_file(param)):
            add(r, "s8only", cosmology_As=float(r[10]))
            add(r, f"only_{param}", **{key: round(float(r[8]), 6), "cosmology_As": float(r[11])})
    return out


def wide_run():
    work(wide_jobs(), os.path.join(WIDE, "progress.txt"))


@lru_cache(maxsize=None)
def D(c, version, z):
    """k and D of cosmology c of the wide test, version, at z, or None if not finished."""
    return load_D(*(os.path.join(WIDE, f"c{c:03d}", version, m) for m in ("GR", "mu0")), z)


def gr_rows(path):
    return [r for r in table(path) if r[1] == "GR"]


@lru_cache(maxsize=None)
def measured_noise():
    """Part 4: per z and k range the noise of one run, the mean over the seeds of measure(D_seed, D_1001) (version
    s8only) / sqrt(2), the largest over the noise cosmologies; None if not finished."""
    out = {}
    for z in (1.0, 0.0):
        per_c = []
        for c in NOISE_COSMOLOGIES:
            ref, seeds = D(c, "s8only", z), [D(c, f"s8only_s{s}", z) for s in NOISE_SEEDS]
            if ref is None or any(d is None for d in seeds):
                return None
            per_c.append(np.mean([measure(ref[0], d[1], ref[1]) for d in seeds], 0) / np.sqrt(2))
        out[z] = tuple(np.max(per_c, 0))
    return out


def noise():
    return measured_noise() or NOISE_OLD


def ratio_text(values, z):
    return slash([x / n for x, n in zip(values, noise()[z])], "{:.1f}")


def summary(part):
    """The text of summary_<part>.txt (part planck, s8only, single, noise or interior)."""
    if part in ("planck", "s8only"):  # parts 1 and 2: shifted against planck or s8only
        what = "h, n_s, Omega_b, sigma8" if part == "planck" else \
            "h, n_s, Omega_b (sigma8 at the corner value in both)"
        out = [f"Change of D from fixing {what} at Planck instead of a corner of the BACCO box",
               "abs: max |D_shifted - D_fixed| in % of sqrt(P_ii P_jj);  rel: the same in % of max_k |D_fixed|",
               "mean: mean over the k range of |D_shifted - D_fixed| in % of max_k |D_fixed| (as plot_mu_cosmology.py)",
               "main = worst of 11, dd, d2d2, s2s2;  all = worst of the 15 spectra (rel only for main)", "",
               "c  z      shifted (h ns Ob s8)          " + "".join(f"  k {a:.2f}-{b:.1f}: abs main / all, rel, mean"
                                                                      for _, a, b in RANGES)]
        worst = [[0.0] * 4 for _ in RANGES]
        for r in gr_rows(DESIGN if part == "planck" else DESIGN_S8):
            c = int(r[0])
            line = f"{c}  {{:<5}} {float(r[8]):.2f} {float(r[9]):.3f} {float(r[10]):.3f} {float(r[13]):.2f} " \
                   f"(Planck s8 {float(r[12]):.2f})"
            for z in WIDE_Z:
                if D(c, part, z) is None or D(c, "shifted", z) is None:
                    out.append(line.format(z) + "  (not finished)")
                    continue
                (k, Dp), (_, Ds) = D(c, part, z), D(c, "shifted", z)
                out.append(line.format(z))
                for ir, (_, a, b) in enumerate(RANGES):
                    diff = np.abs(Ds - Dp)[:, (k >= a) & (k < b)]
                    scale = {p: np.abs(Dp[p][(k > 0.01) & (k < 1.0)]).max() for p in MAIN}
                    values = (100 * diff[MAIN].max(), 100 * diff.max(),
                              max(100 * diff[p].max() / scale[p] for p in MAIN), change(k, Ds, Dp, a, b))
                    worst[ir] = [max(w, v) for w, v in zip(worst[ir], values)]
                    out[-1] += "   {:5.2f} / {:6.2f}, {:4.1f}%, mean {:4.2f}%".format(*values)
        out += ["", "Worst over all cosmologies and redshifts:"]
        out += [f"  k {a:.1f}-{b:.1f} h/Mpc: abs main {w[0]:.2f}%, abs all {w[1]:.2f}% of sqrt(P_ii P_jj); rel main "
                f"{w[2]:.1f}% of max|D|; mean main {w[3]:.2f}%" for (_, a, b), w in zip(RANGES, worst)]
        out.append("Noise of one run (plot_mu_cosmology.py, mean measure, worst model): z = 0: 0.44, 1.03, 1.23%; "
                   "z = 1: 0.24, 0.33, 0.39%")
    elif part == "single":  # part 3: one at a time (only_X vs s8only), all three (shifted vs s8only), interaction
        out = ["Effect on D of moving one parameter from Planck to its BACCO corner value (sigma8 kept at the corner "
               "value)", "mean over the k range of |D_X - D_s8only|, worst main spectrum, in % of max|D| (as "
               "plot_mu_cosmology.py)", "k ranges 0.01-0.3 / 0.3-0.6 / 0.6-1;  'sum': the three single changes of D "
               "added, against 'all three'",
               f"noise of one run ({'measured, part 4' if measured_noise() else 'plot_mu_cosmology.py'}): "
               f"z = 0: {tuple(round(x, 2) for x in noise()[0.0])}, z = 1: {tuple(round(x, 2) for x in noise()[1.0])}",
               ""]
        worst = {}
        for r in gr_rows(DESIGN_SINGLE):
            c = int(r[0])
            corner = {"only_h": f"h={float(r[8]):.2f}", "only_ns": f"ns={float(r[9]):.3f}",
                      "only_Ob": f"Ob={float(r[10]):.3f}"}
            for z in (1.0, 0.0):
                found = [D(c, v, z) for v in ("s8only", *SINGLE, "shifted")]
                if any(d is None for d in found):
                    out.append(f"c{c} z={z}: not finished")
                    continue
                (k, Dref), singles, Dall = found[0], [d[1] for d in found[1:4]], found[4][1]
                out.append(f"c{c} z={z}:")
                for v, Dv in zip(SINGLE, singles):
                    m = measure(k, Dv, Dref)
                    worst[(v, z)] = [max(a, b) for a, b in zip(worst.get((v, z), [0, 0, 0]), m)]
                    out[-1] += f"  {corner[v]:9s} " + slash(m)
                Dsum = Dref + sum(Dv - Dref for Dv in singles)
                out[-1] += f"   all three {slash(measure(k, Dall, Dref))}  (sum - all: {slash(measure(k, Dsum, Dall))})"
        out += ["", "Worst over the cosmologies (z: k 0.01-0.3 / 0.3-0.6 / 0.6-1), against the noise of one run:"]
        out += [f"  {v:8s} z={z}: {slash(worst[(v, z)])}   noise {slash(noise()[z])}   ratio "
                f"{ratio_text(worst[(v, z)], z)}" for v in SINGLE for z in (1.0, 0.0) if (v, z) in worst]
    elif part == "noise":  # part 4
        out = [f"Noise of one run, measured (part 4, s8only of cosmologies {NOISE_COSMOLOGIES}, seeds {NOISE_SEEDS}; "
               "mean measure, k ranges 0.01-0.3 / 0.3-0.6 / 0.6-1):"]
        if measured_noise() is None:
            out[0] += f"\n  not finished; using plot_mu_cosmology.py: {NOISE_OLD}"
        out += [f"  z = {z}: {slash(v)}   (plot_mu_cosmology.py, Planck: {slash(NOISE_OLD[z])})"
                for z, v in (measured_noise() or {}).items()]
    else:  # part 5: only_X vs s8only at random values of X
        out = ["Part 5: one parameter at a random value inside its BACCO range (sigma8 random, kept in both versions);",
               "mean measure (as single), k ranges 0.01-0.3 / 0.3-0.6 / 0.6-1; ratio to the noise of one run", ""]
        for param in [p for p in INTERIOR if os.path.exists(interior_file(p))]:
            worst = {}
            for r in gr_rows(interior_file(param)):
                c = int(r[0])
                for z in (1.0, 0.0):
                    if D(c, "s8only", z) is None or D(c, f"only_{param}", z) is None:
                        out.append(f"  {param} c{c} z={z}: not finished")
                        continue
                    m = measure(D(c, "s8only", z)[0], D(c, f"only_{param}", z)[1], D(c, "s8only", z)[1])
                    worst[z] = [max(a, b) for a, b in zip(worst.get(z, [0, 0, 0]), m)]
                    out.append(f"  {param}={float(r[8]):.4f} sigma8={float(r[9]):.3f} c{c} z={z}: {slash(m)}   ratio "
                               f"{ratio_text(m, z)}")
            out += [f"  {param} worst z={z}: {slash(w)}   ratio {ratio_text(w, z)}" for z, w in worst.items()] + [""]
        if len(out) == 3:
            out.append("(no interior tests were needed)")
    return "\n".join(out)


def wide_summary(*parts):
    """Print and write results/fixing_test_wide/summary_<part>.txt; returns what was printed."""
    printed = ""
    for part in parts or ("planck", "s8only", "single", "noise", "interior"):
        text = summary(part)
        with open(os.path.join(WIDE, f"summary_{part}.txt"), "w") as f:
            f.write(text + "\n")
        print(text + "\n")
        printed += text + "\n\n"
    return printed


def decide():
    """overnight.py's decision: per parameter the worst single effect at the corners (part 3) / the noise of one run,
    over z and k range: < 1 fixable at Planck, > 3 must vary, else borderline: an interior test (part 5) for at most
    2 borderline parameters, the closest to fixable. (On 2026-11-23 the noise of part 4 had not finished: NOISE_OLD.)"""
    ratio = dict.fromkeys(INTERIOR, 0.0)
    for r in gr_rows(DESIGN_SINGLE):
        for z in (1.0, 0.0):
            for p in INTERIOR:
                ref, moved = D(int(r[0]), "s8only", z), D(int(r[0]), f"only_{p}", z)
                if ref is not None and moved is not None:
                    ratio[p] = max(ratio[p], *(x / n for x, n in zip(measure(ref[0], moved[1], ref[1]), noise()[z])))
    border = sorted([p for p in INTERIOR if 1 <= ratio[p] <= 3], key=ratio.get)
    text = ("worst effect / noise at the corners: " + ", ".join(f"{p} {ratio[p]:.2f}" for p in INTERIOR) +
            f"; fixable: {[p for p in INTERIOR if ratio[p] < 1]}; must vary: {[p for p in INTERIOR if ratio[p] > 3]}; "
            f"borderline: {border} -> interior test for {border[:2]}" +
            (f" (no time for {border[2:]})" if border[2:] else ""))
    print("DECISION", text)
    os.makedirs(OVERNIGHT, exist_ok=True)
    with open(os.path.join(OVERNIGHT, "decision.txt"), "w") as f:
        f.write(text + "\n")
    for p in border[:2]:
        wide_design("5", p)


def report(*flags):
    """overnight.py's report: results/overnight/STATUS.txt and REPORT.txt, from what has finished. The low-res and
    N-test sections are the summaries the emulator study wrote (results/lowres_wide, results/emulator_n_test_wide)."""
    sh = lambda command: (lambda r: r.stdout + r.stderr)(subprocess.run(command, shell=True, capture_output=True,
                                                                         text=True))
    low, smoke, decision = (os.path.join(RESULTS, "lowres_wide"), os.path.join(RESULTS, "production_smoke_wide"),
                            os.path.join(OVERNIGHT, "decision.txt"))
    jobs, du = wide_jobs(), sh(f"du -sh {WIDE} {low} {smoke} 2>/dev/null | cut -f1 | tr '\\n' ' '")
    low_runs = len(glob.glob(low + "/*/*/c*/*/snapshot_TestSim_z0.000/hybridbias_cv_z0.000.txt"))
    low_failed = sh(f"grep -c FAILED {low}/progress.txt 2>/dev/null").strip() or "0"
    smoke_runs = len(glob.glob(smoke + "/c000/*/snapshot_TestSim_z0.000/hybridbias_cv_z0.000.txt"))
    ntests = sorted(glob.glob(RESULTS + "/emulator_n_test_wide/summary_*.txt"))
    done = sum(runs.is_finished(os.path.join(RESULTS, name), WIDE_Z) for name, _, _ in jobs)
    claimed = sum(os.path.exists(os.path.join(RESULTS, name, ".claim")) for name, _, _ in jobs) - done
    status = (f"{time.strftime('%F %T')}\n"
              f"fixing test (parts 1-5): {done} / {len(jobs)} runs finished, {claimed} claimed but not finished\n"
              f"production smoke test: {smoke_runs} / 2 runs finished\n"
              f"low-res emulator test: {low_runs} / 3672 runs finished, {low_failed} failed\n"
              f"N-test variants: {[os.path.basename(p) for p in ntests]}\n"
              f"disk (fixing, low-res, smoke): {du}\n"
              f"decision: {open(decision).read() if os.path.exists(decision) else 'pending'}\n")
    read = lambda path, default: open(path).read() if os.path.exists(path) else default
    ntests = "\n".join(f"--- {os.path.basename(p)}\n" + "".join(line for line in open(p) if "residual" in line)
                       for p in ntests)
    smoke_files = sh(f"tail -5 {smoke}/progress.txt 2>/dev/null; "
                     f"ls {smoke}/c000/*/snapshot_TestSim_z0.000/ 2>/dev/null")
    line = "=" * 100
    text = (f"OVERNIGHT REPORT ({'intermediate' if 'intermediate' in flags else 'final'}, {time.strftime('%F %T')})\n"
            f"{line}\n\nSTATUS\n{status}\nAUTOMATIC DECISION (fixing test part 3 -> part 5)\n"
            f"{read(decision, '(no decision: part 3 not finished)')}\n{line}\nFIXING TEST (fixing.py wide-summary)\n"
            f"{wide_summary()}\n{line}\nLOW-RES EMULATOR TEST, WIDE PRIOR (emulator_lowres_wide.py)\n"
            f"{read(low + '/emulator_summary.txt', '(not analysed)')}\n{line}\nHALOFIT N-TEST, ALL VARIANTS "
            f"(emulator_n_test_wide.py; residual version)\n{ntests}\n{line}\nPRODUCTION SMOKE TEST "
            f"(results/production_smoke_wide)\n{smoke_files}\n"
            f"{line}\nSYMBOLTZ VS CLASS (side test, not in the pipeline)\n"
            f"{read('/mn/stornext/u3/jonasbbe/pc/Dokumenter/symboltz_test/RESULT.txt', '(not run)')}\n")
    for name, content in (("STATUS.txt", status), ("REPORT.txt", text)):
        with open(os.path.join(OVERNIGHT, name), "w") as f:
            f.write(content)
    print(status)


# ---------------------------------------------------------------------------------------------- figures
INK, MUTED, GRID, NOISE_FILL = plots.INK, plots.MUTED, plots.GRID, "#e3e2dc"
FIX, VARY, SCALE_COLOURS = plots.BLUE, plots.ORANGE, [plots.BLUE, plots.ORANGE, "#1baf7a"]
N_BINS, N_COLOURS = [1.75, 2.5, 3.25, 4.0], ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # By n (light: early MG)
OPS = [r"1", r"\delta", r"\delta^2", r"s^2", r"\nabla^2\delta"]
MAIN_NAMES = [r"$\delta_m\delta_m$", r"$\delta_L\delta_L$", r"$\delta_L^2\delta_L^2$", r"$s^2 s^2$"]
FACE = {"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "font.size": 10}


def n_colour(n):
    return N_COLOURS[min(i for i, b in enumerate(N_BINS) if n <= b)]


def pct(v):
    return f"{v:.2f}%" if v < 1 else f"{v:.1f}%"


def worst_spectrum(effect):
    """(the largest effect([p]) of the 15 spectra, its spectrum p)."""
    e = [effect([p]) for p in range(15)]
    return max(e), int(np.argmax(e))


def dot_axis(ax, xlim):
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def noise_band(ax, nz, y, fontsize=8):
    ax.axvspan(0.01, nz, color=NOISE_FILL, lw=0, zorder=0)
    ax.text(np.sqrt(0.01 * nz), y, "within the noise\nof one run", ha="center", va="center", fontsize=fontsize,
            color=MUTED, style="italic")


def verdict_page(pdf, rows, noise_max, ypos, left, width, xlabel, title, note, edge=None):
    """Per parameter (row) the change of D in each k range against the noise of one run, and FIX (within the noise at
    every scale) or VARY. rows: [(label, change per k range or None if not run, fix, verdict text, (largest change of
    the 15 spectra at small scales, its spectrum))]; edge: the y of a line above the worst cases."""
    fig = plt.figure(figsize=(17, 8.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, width], left=left, right=0.99, top=0.8, bottom=0.1, wspace=0.08)
    for ir, ((scale, lo, hi), nz) in enumerate(zip(RANGES, noise_max)):
        ax = fig.add_subplot(gs[0, ir])
        noise_band(ax, nz, -0.85, 8.5)
        for y, (_, main, fix, _, _) in zip(ypos, rows):
            if main is None:
                ax.text(0.012, y, "not run yet", va="center", fontsize=9, color=MUTED, style="italic")
                continue
            ax.plot([0.01, main[ir]], [y, y], color=FIX if fix else VARY, lw=2.5, alpha=0.35, solid_capstyle="butt",
                    zorder=1)
            ax.plot(main[ir], y, "o", ms=10, color=FIX if fix else VARY, mec="white", mew=1.5, zorder=2)
            ax.text(main[ir] * 1.35, y, pct(main[ir]), va="center", fontsize=9, color=INK)
        if edge:
            ax.axhline(edge, color=GRID, lw=1)
            ax.text(0.012, edge + 0.25, "worst case: at the edge of the prior", fontsize=8.5, color=MUTED, va="center")
        dot_axis(ax, (0.01, 30))
        ax.set_ylim(ypos[-1] + 0.5, -1.5)
        ax.set_yticks(ypos)
        ax.set_yticklabels([r[0] for r in rows] if ir == 0 else [], fontsize=12, color=INK)
        ax.set_title(f"{scale}, {lo:g} < k < {hi:g}", fontsize=11.5, color=INK, loc="left")
        ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    vax = fig.add_subplot(gs[0, 3])
    vax.axis("off")
    vax.set_ylim(ypos[-1] + 0.5, -1.5)
    vax.set_xlim(0, 1)
    vax.text(0.02, -0.85, "verdict", fontsize=11.5, color=INK, va="center")
    for y, (_, main, fix, text, (worst, p)) in zip(ypos, rows):
        if main is None:
            vax.text(0.02, y, "pending", fontsize=13, fontweight="bold", va="center", color=MUTED)
            continue
        vax.text(0.02, y - 0.12, "FIX" if fix else "VARY", fontsize=13, fontweight="bold", va="center",
                 color=FIX if fix else VARY)
        vax.text(0.22, y - 0.12, text, fontsize=9.5, va="center", color=INK)
        vax.text(0.22, y + 0.22, rf"worst of all 15: ${OPS[PAIRS[p][0]]}\times {OPS[PAIRS[p][1]]}$ {worst:.1f}% "
                 "(k > 0.6)", fontsize=8.5, va="center", color=MUTED)
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, color=INK, y=0.975)
    fig.text(0.01, 0.885, note, fontsize=9.5, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def dots_page(pdf, entries, noise_max, n_labels, left, joint_note, title, note, dotted=None):
    """One dot per gravity model or test cosmology (colour: n of its mu model; shape: sign of A) in each k range, the
    worst of the main spectra. entries: [(label, joint, [(A, n, change per k range)] or None if not run)]; the joint
    entries (several parameters moved together) come last, smaller, below a line."""
    n_single = sum(not joint for _, joint, _ in entries)
    ypos = [i if i < n_single else i + 1.0 for i in range(len(entries))]
    fig, axes = plt.subplots(1, len(RANGES), figsize=(18, 9.5), sharey=True)
    fig.subplots_adjust(left=left, right=0.99, top=0.82, bottom=0.08, wspace=0.08)
    for ir, (ax, (scale, lo, hi), nz) in enumerate(zip(axes, RANGES, noise_max)):
        noise_band(ax, nz, -1.0)
        for y, (_, joint, items) in zip(ypos, entries):
            if not items:
                ax.text(0.012, y, "not run yet", va="center", fontsize=9, color=MUTED, style="italic")
                continue
            E = [e[ir] for _, _, e in items]
            ax.plot([min(E), max(E)], [y, y], color=MUTED, lw=1.2, zorder=1)
            for (A, n, _), e in zip(items, E):
                ax.plot(e, y, "o" if A > 0 else "s", ms=7 if joint else 9, color=n_colour(n), mec="white",
                        mew=1.0 if joint else 1.3, alpha=0.8 if joint else 1, zorder=2)
            ax.text(min(max(E) * 1.35, 25), y, pct(max(E)), va="center", fontsize=8.5 if joint else 9,
                    color=MUTED if joint else INK)
        ax.axhline(n_single + 0.15, color=GRID, lw=1)
        ax.text(0.012, n_single + 0.45, joint_note, fontsize=8.5, color=MUTED, va="center")
        if dotted:
            ax.axhline(dotted, color=GRID, lw=0.8, ls=":")
        dot_axis(ax, (0.01, 40))
        ax.set_ylim(ypos[-1] + 0.6, -1.7)
        ax.set_title(f"{scale}, {lo:g} < k < {hi:g}", fontsize=11.5, color=INK, loc="left")
        ax.set_xlabel("change of D, % of its size", color=MUTED, fontsize=9)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([e[0] for e in entries], fontsize=10.5, color=INK)
    handles = [Line2D([], [], ls="", marker="o", ms=8, color=col, label=lab) for lab, col in zip(n_labels, N_COLOURS)]
    handles += [Line2D([], [], ls="", marker=m, ms=8, color=MUTED, label=lab) for m, lab in (("o", "A > 0"),
                                                                                         ("s", "A < 0"))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left, 0.895), ncol=6, frameon=False, fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, color=INK, y=0.975)
    fig.text(0.01, 0.925, note, fontsize=9.5, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def spectra_page(pdf, labels, values, noise, left, label_size, title, note):
    """All 15 spectra in the 15-spectra layout: per row the change of D at the three scales (worst model or cosmology);
    grey: the noise of one run for that spectrum (small scales). values[row][p]: per k range, or None (not run)."""
    fig, axes = plt.subplots(5, 5, figsize=(19, 14))
    fig.subplots_adjust(left=left, right=0.99, top=0.89, bottom=0.04, wspace=0.12, hspace=0.42)
    for ax in axes.flat:
        ax.axis("off")
    for p, (i, j) in enumerate(PAIRS):
        ax = axes[i, j]
        ax.axis("on")
        ax.axvspan(0.01, noise[p], color=NOISE_FILL, lw=0, zorder=0)
        for r, row in enumerate(values):
            if row[p] is not None:
                ax.plot([0.01, max(row[p])], [r, r], color=GRID, lw=1, zorder=1)
                for col, v in zip(SCALE_COLOURS, row[p]):
                    ax.plot(v, r, "o", ms=6, color=col, mec="white", mew=0.8, zorder=2)
        dot_axis(ax, (0.01, 40))
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if j == i else [], fontsize=label_size, color=INK)
        ax.set_title(rf"${OPS[i]} \times {OPS[j]}$", fontsize=11, color=INK, pad=3)
    handles = [Line2D([], [], ls="", marker="o", ms=8, color=c, label=f"{t}, {lo:g} < k < {hi:g}")
               for c, (t, lo, hi) in zip(SCALE_COLOURS, RANGES)]
    handles.append(Patch(color=NOISE_FILL, label="within the noise of one run (small scales)"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.06), frameon=False, fontsize=11)
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, color=INK, y=0.975)
    fig.text(0.01, 0.935, note, fontsize=10, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def k_page(pdf, rows, noise, n_labels, title, note, height, left, label_size, top=0.92, bottom=0.08, note_y=0.95):
    """k dependence: one line per model or cosmology (colour: n; dashed: A < 0), the signed change of D of the main
    spectra in % of max|D|; grey: +- the noise of one run; each row shares its y axis. rows: [(label, [[(k, change, A,
    n)] per main spectrum])]; noise: [(k, band)] per main spectrum."""
    fig, axes = plt.subplots(len(rows), len(MAIN), figsize=(16, height), sharex=True, sharey="row", squeeze=False)
    fig.subplots_adjust(left=left, right=0.99, top=top, bottom=bottom, hspace=0.3, wspace=0.08)
    for r, (label, curves) in enumerate(rows):
        for c, (lines, (k, nz)) in enumerate(zip(curves, noise)):
            ax = axes[r, c]
            for kk, y, A, n in lines:
                ax.plot(kk, y, color=n_colour(n), lw=1.4, ls="-" if A > 0 else "--")
            ax.fill_between(k, -nz, nz, color=NOISE_FILL, lw=0, zorder=0)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_xscale("log")
            ax.set_xlim(0.01, 1.0)
            ax.grid(True, color=GRID, lw=0.5)
            ax.tick_params(labelsize=8.5, colors=MUTED, length=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                ax.set_title(MAIN_NAMES[c], fontsize=13, color=INK)
            if c == 0:
                ax.set_ylabel(label, fontsize=label_size, color=INK, rotation=0, ha="right", va="center")
            if r == len(rows) - 1:
                ax.set_xlabel(r"$k$ [$h$/Mpc]", color=INK)
    handles = [Line2D([], [], color=col, lw=2, label=lab) for lab, col in zip(n_labels, N_COLOURS)]
    handles += [Line2D([], [], color=MUTED, lw=1.5, ls=ls, label=lab) for ls, lab in (("-", "A > 0"), ("--", "A < 0"))]
    handles.append(Patch(color=NOISE_FILL, label="+- noise of one run"))
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=10.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, color=INK, y=0.985)
    fig.text(0.01, note_y, note, fontsize=10, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def smooth_noise(k, seed_D, scale):
    """The noise band of the k pages: the scatter of the seeds (ddof 1) in % of max|D|, largest over models or
    cosmologies, smoothed over 5 k bins."""
    band = np.max([100 * np.std(s, axis=0, ddof=1) / sc for s, sc in zip(seed_D, scale)], axis=0)
    return k, np.convolve(band, np.ones(5) / 5, mode="same")


def mu_plot():
    """figures/mu_boost/cosmology.pdf, on the scale of a 1-sigma shift (linear in the +-5 sigma runs; wa high: +3)."""
    models = sorted(MU_MODELS[1:], key=lambda m: (m[1], m[0]))  # By n, then A
    params = [(r"$\Omega_b$", "Ob"), (r"$n_s$", "ns"), (r"$A_s$", "As"), (r"$h$", "h"), (r"$\Omega_{cdm}$", "OmegaCDM"),
              (r"$w_a$", "wa"), (r"$w_0$", "w0")]
    joint = [(r"$w_0$-, $w_a$-", "w0lo_walo"), (r"$w_0$+, $w_a$-", "w0hi_walo"), (r"$w_0$-, $w_a$+", "w0lo_wahi"),
             ("all +", "all_hi"), ("all -", "all_lo"), ("mixed a", "mix_a"), ("mixed b", "mix_b")]
    s_hi = lambda key: 3 if key == "wa" else 5

    def effect(z, label, m, lo, hi, pairs=MAIN):  # D(label) against the fiducial cosmology
        (k, Df), (_, Dc) = mu_D("fiducial", m, z), mu_D(label, m, z)
        return change(k, Dc, Df, lo, hi, pairs)

    def per_sigma(z, key, m, lo, hi, pairs=MAIN):  # The worse side, per sigma
        return max(effect(z, f"{key}_lo", m, lo, hi, pairs) / 5, effect(z, f"{key}_hi", m, lo, hi, pairs) / s_hi(key))

    def noise(z, m, lo, hi, pairs=MAIN):
        return np.mean([effect(z, s, m, lo, hi, pairs) for s in MU_SEEDS]) / np.sqrt(2)

    n_labels = [f"n = {n:g}" for n in (1, 2, 3, 4)]
    with plt.rc_context(FACE), plots.pdf("mu_boost/cosmology.pdf") as pdf:
        noise_max = [max(noise(0.0, m, lo, hi) for m in models) for _, lo, hi in RANGES]
        rows = []
        for name, key in params:
            main = [max(per_sigma(0.0, key, m, lo, hi) for m in models) for _, lo, hi in RANGES]
            fix = all(e <= nz for e, nz in zip(main, noise_max))
            rows.append((name, main, fix, "within the noise at all scales" if fix else "above the noise",
                         worst_spectrum(lambda p: max(per_sigma(0.0, key, m, 0.6, 1.0, p) for m in models))))
        verdict_page(pdf, rows, noise_max, range(len(rows)), 0.08, 0.9,
                     "change of D for a 1-sigma shift, % of its size",
                     "Which cosmological parameters can be fixed in the mu(a) emulator?  z = 0",
                     "Dot: how much the mu - GR change D moves if the parameter is off by 1 sigma (Planck 2018), worst "
                     "of the 7 gravity models and of the main spectra (11, dd, d2d2, s2s2); linear in the +-5 sigma "
                     "runs "
                     "(wa high: +3 sigma).\nGrey: the noise of one run (largest over the models). FIX: within the "
                     "noise "
                     "at every scale, so fixing it costs less than the noise every production run has anyway. VARY: "
                     "otherwise.")
        for z in (0.0, 1.0):
            entries = [(name, False, [(m[0], m[1], [per_sigma(z, key, m, lo, hi) for _, lo, hi in RANGES])
                                      for m in models]) for name, key in params]
            entries += [(name, True, [(m[0], m[1], [effect(z, label, m, lo, hi) for _, lo, hi in RANGES])
                                      for m in models]) for name, label in joint]
            dots_page(pdf, entries, [max(noise(z, m, lo, hi) for m in models) for _, lo, hi in RANGES], n_labels, 0.12,
                      "joint extremes, as run (several parameters at +-5 sigma; not rescaled)",
                      f"Per gravity model: how much a 1-sigma shift changes the mu - GR change D  (z = {z:g})",
                      "One dot per gravity model (colour: n, light = early-acting; shape: sign of A), worst of the "
                      "main "
                      "spectra (11, dd, d2d2, s2s2) and of the two signs; the number is the largest. Same scale as the "
                      "summary.")
            spectra_page(pdf, [name for name, _ in params],
                         [[[max(per_sigma(z, key, m, lo, hi, [p]) for m in models) for _, lo, hi in RANGES]
                           for p in range(15)] for _, key in params],
                         [max(noise(z, m, 0.6, 1.0, [p]) for m in models) for p in range(15)], 0.06, 9,
                         f"All 15 spectra: how much a 1-sigma shift changes the mu - GR change D  (z = {z:g})",
                         "x: change of D in % of its size (log scale), worst gravity model and sign. Same scale as the "
                         "summary.")
            k = mu_D("fiducial", models[0], z)[0]
            scale = lambda m, q: np.abs(mu_D("fiducial", m, z)[1][q][(k > 0.01) & (k < 1.0)]).max()
            k_page(pdf, [(name, [[(k, 100 * (mu_D(f"{key}_hi", m, z)[1][q] - mu_D(f"{key}_lo", m, z)[1][q]) /
                                   (5 + s_hi(key)) / scale(m, q), m[0], m[1]) for m in models] for q in MAIN])
                         for name, key in params],
                   [smooth_noise(k, [[mu_D(s, m, z)[1][q] for s in ("fiducial", *MU_SEEDS)] for m in models],
                                 [scale(m, q) for m in models]) for q in MAIN], n_labels,
                   f"Where in k: signed change of D for a +1-sigma shift, in % of its size  (z = {z:g})",
                   "One line per gravity model; each row shares its y axis, so the spectra compare directly. Same "
                   "scale "
                   "as the summary (there: the absolute value averaged over each k range, worst model).",
                   18, 0.08, 13, top=0.93, bottom=0.07, note_y=0.955)
    print("Saved", os.path.join(runs.ROOT, "figures", "mu_boost", "cosmology.pdf"))


def wide_plot_cosmology():
    """figures/mu_boost/cosmology_wide.pdf: as mu-plot for the wide test (parts 3 and 5; parts 1 and 2 as run). Every
    cosmology has its own mu model, and the shifts are not rescaled to 1 sigma."""
    mu_rows = lambda path: {int(r[0]): (float(r[5]), float(r[6])) for r in table(path) if r[1] == "mu0"}
    single = mu_rows(DESIGN_SINGLE)
    params = [(r"$h$ at a random value", mu_rows(interior_file("h")), "only_h"),
              (r"$n_s$ at a random value", mu_rows(interior_file("ns")), "only_ns"),
              (r"$\Omega_b$ at a random value", mu_rows(interior_file("Ob")), "only_Ob"),
              (r"$h$ at a corner", single, "only_h"), (r"$n_s$ at a corner", single, "only_ns"),
              (r"$\Omega_b$ at a corner", single, "only_Ob")]
    joint = [(r"$h, n_s, \Omega_b$ at a corner", mu_rows(DESIGN_S8), "shifted", "s8only"),
             (r"$h, n_s, \Omega_b, \sigma_8$ at a corner", mu_rows(DESIGN), "shifted", "planck")]
    available = lambda cs, moved, ref, z: [c for c in sorted(cs) if D(c, moved, z) and D(c, ref, z)]

    def effect(z, c, moved, ref, lo, hi, pairs=MAIN):
        (k, Dr), (_, Dm) = D(c, ref, z), D(c, moved, z)
        return change(k, Dm, Dr, lo, hi, pairs)

    def noise(z, lo, hi, pairs=MAIN):  # As measured_noise
        return max(np.mean([effect(z, c, f"s8only_s{s}", "s8only", lo, hi, pairs) for s in NOISE_SEEDS]) / np.sqrt(2)
                   for c in NOISE_COSMOLOGIES)

    n_labels = [f"n = {a:g}-{b:g}" for a, b in zip([1.0] + N_BINS, N_BINS)]
    with plt.rc_context(FACE), plots.pdf("mu_boost/cosmology_wide.pdf") as pdf:
        for z in (0.0, 1.0):
            noise_max, rows = [noise(z, lo, hi) for _, lo, hi in RANGES], []
            for name, cs, moved in params:
                cs = available(cs, moved, "s8only", z)
                if not cs:
                    rows.append((name, None, None, None, None))
                    continue
                main = [max(effect(z, c, moved, "s8only", lo, hi) for c in cs) for _, lo, hi in RANGES]
                fix = all(e <= nz for e, nz in zip(main, noise_max))
                text = "within the noise at all scales" if fix else \
                    f"up to {max(e / nz for e, nz in zip(main, noise_max)):.1f}x the noise"
                rows.append((name, main, fix, text + f"  ({len(cs)} cosmologies)", worst_spectrum(
                    lambda p: max(effect(z, c, moved, "s8only", 0.6, 1.0, p) for c in cs))))
            verdict_page(pdf, rows, noise_max, [0, 1, 2, 3.6, 4.6, 5.6], 0.11, 0.95, "change of D, % of its size",
                         f"Which cosmological parameters can be fixed at Planck with the wide prior?  z = {z:g}",
                         "Dot: how much the mu - GR change D moves if the parameter is at Planck instead of its true "
                         "value, worst of the test cosmologies (each with its own mu model and sigma8) and of the main "
                         "spectra (11, dd, d2d2, s2s2).\nRandom value: uniform in the BACCO range (h 0.60-0.80, n_s "
                         "0.92-1.01, Omega_b 0.04-0.06), the typical case; corner: its edge. Grey: the noise of one "
                         "run "
                         "(seeds 1002, 1003 against 1001). FIX: within the noise at every scale. VARY: otherwise.", 2.8)
        for z in (0.0, 1.0):
            avail = [available(cs, moved, "s8only", z) for _, cs, moved in params]
            entries = [(name, is_joint, [(*cs[c], [effect(z, c, moved, ref, lo, hi) for _, lo, hi in RANGES])
                                         for c in available(cs, moved, ref, z)])
                       for (name, cs, moved, ref), is_joint in [((*p, "s8only"), False) for p in params] +
                       [(j, True) for j in joint]]
            dots_page(pdf, entries, [noise(z, lo, hi) for _, lo, hi in RANGES], n_labels, 0.14,
                      "several parameters moved together, as run",
                      f"Per cosmology: how much fixing a parameter at Planck changes the mu - GR change D  (z = {z:g})",
                      "One dot per test cosmology (colour: n of its mu model, light = early-acting; shape: sign of A), "
                      "worst of the main spectra (11, dd, d2d2, s2s2); the number is the largest. Same scale as the "
                      "verdict.", dotted=2.5)
            values = [[[max(effect(z, c, moved, "s8only", lo, hi, [p]) for c in cs) for _, lo, hi in RANGES]
                       if cs else None for p in range(15)] for (_, _, moved), cs in zip(params, avail)]
            spectra_page(pdf, [name for name, _, _ in params], values, [noise(z, 0.6, 1.0, [p]) for p in range(15)],
                         0.08, 8.5, f"All 15 spectra: how much fixing a parameter at Planck changes the mu - GR "
                                    f"change D  "
                         f"(z = {z:g})", "x: change of D in % of its size (log scale), worst cosmology. Same scale as "
                         "the verdict.")
            k = D(NOISE_COSMOLOGIES[0], "s8only", z)[0]
            scale = lambda c, q: np.abs(D(c, "s8only", z)[1][q][(k > 0.01) & (k < 1.0)]).max()
            rows = [(name, [[(k, 100 * (D(c, moved, z)[1][q] - D(c, "s8only", z)[1][q]) / scale(c, q), *cs[c])
                             for c in a] for q in MAIN]) for (name, cs, moved), a in zip(params, avail) if a]
            k_page(pdf, rows, [smooth_noise(k, [[D(c, v, z)[1][q] for v in ("s8only", "s8only_s1002", "s8only_s1003")]
                                                for c in NOISE_COSMOLOGIES], [scale(c, q) for c in NOISE_COSMOLOGIES])
                               for q in MAIN], n_labels,
                   f"Where in k: signed change of D from fixing the parameter at Planck, in % of its size  (z = {z:g})",
                   "One line per test cosmology: D(moved) - D(Planck); each row shares its y axis, so the spectra "
                   "compare directly. Same scale as the verdict (there: the absolute value averaged over each k range, "
                   "worst cosmology).", 3 * len(rows) + 1, 0.13, 11.5)
    print("Saved", os.path.join(runs.ROOT, "figures", "mu_boost", "cosmology_wide.pdf"))


def wide_plot():
    """figures/fixing_test_wide.pdf. Page 1: per fixing choice the change of D (measure()) / the noise of one run,
    one dot per cosmology, z = 0 and 1, three k ranges. Page 2: D(k) of the worst cosmology of part 3 for h at z = 0,
    the main four spectra: the reference (h, n_s, Omega_b at Planck) and each parameter moved to its corner, the noise
    as a band."""
    cosmologies = lambda path: [int(r[0]) for r in gr_rows(path)]
    single = cosmologies(DESIGN_SINGLE)
    rows = [  # label, colour, [(cosmology, moved version, reference version)]
        ("h, n_s, Ω_b, σ8:\nPlanck → corner", "#a3a29c", [(c, "shifted", "planck") for c in cosmologies(DESIGN)]),
        ("h, n_s, Ω_b: Planck → corner\n(σ8 same in both)", INK,
         [(c, "shifted", "s8only") for c in cosmologies(DESIGN_S8)]),
        ("h: 0.674 → 0.60 or 0.80", plots.BLUE, [(c, "only_h", "s8only") for c in single]),
        ("n_s: 0.965 → 0.92 or 1.01", plots.BLUE, [(c, "only_ns", "s8only") for c in single]),
        ("Ω_b: 0.049 → 0.04 or 0.06", plots.BLUE, [(c, "only_Ob", "s8only") for c in single]),
        ("Ω_b: 0.049 → random\nin 0.04-0.06 (typical case)", plots.ORANGE,
         [(c, "only_Ob", "s8only") for c in cosmologies(interior_file("Ob"))])]

    def ratios(pairs):  # {z: [n, 3]} change / noise (unfinished runs skipped)
        return {z: np.array([[x / n for x, n in zip(measure(D(c, b, z)[0], D(c, a, z)[1], D(c, b, z)[1]), noise()[z])]
                             for c, a, b in pairs if D(c, a, z) and D(c, b, z)]) for z in (0.0, 1.0)}

    with plots.pdf("fixing_test_wide.pdf") as pdf:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharey=True, sharex=True)
        y, R, rng = np.arange(len(rows))[::-1], [ratios(p) for _, _, p in rows], np.random.default_rng(1)
        for iz, z in enumerate((0.0, 1.0)):
            for ik, (_, lo, hi) in enumerate(RANGES):
                ax = axes[iz, ik]
                ax.axvspan(1e-2, 1, color="#f1f0ec", zorder=0)
                ax.axvline(1, color=MUTED, lw=1)
                ax.axvline(3, color=MUTED, lw=1, ls="--")
                for yy, (_, col, _), r in zip(y, rows, R):
                    if len(r[z]):
                        v = np.clip(r[z][:, ik], 0.02, None)
                        ax.scatter(v, yy + rng.uniform(-0.15, 0.15, len(v)), s=30, color=col, edgecolor="white", lw=0.6,
                                   zorder=3)
                        ax.plot([v.max()], [yy], marker="|", ms=16, mew=2, color=col, zorder=4)
                ax.set_xscale("log")
                ax.set_xlim(0.05, 60)
                ax.set_title(f"z = {z:g},  k = {lo:g}-{hi:g} h/Mpc", loc="left", fontsize=10.5)
                plots.style(ax)
                if iz == 1:
                    ax.set_xlabel("|D(moved) - D(Planck)| / noise of one run")
                    ax.text(0.06, y[-1] - 0.45, "below the noise", color=MUTED, fontsize=8, va="center")
                    ax.text(3.3, y[-1] - 0.45, "3× noise", color=MUTED, fontsize=8, va="center")
        axes[0, 0].set_yticks(y)
        for ax in axes[:, 0]:
            ax.set_yticklabels([label for label, _, _ in rows], fontsize=9)
        axes[0, 0].set_ylim(y[-1] - 0.7, y[0] + 0.5)
        fig.suptitle("Which parameters can be fixed at Planck? Change of D (mean |ΔD| over the k range, worst of the "
                     "main four spectra, % of max|D|)\nagainst the noise of one run (measured from seeds 1002, 1003). "
                     "One "
                     "dot per cosmology, bar = worst. Same Ω_cdm, w0, wa, μ model in both runs.",
                     x=0.01, ha="left", fontsize=10.5)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        cw = max(single, key=lambda c: ratios([(c, "only_h", "s8only")])[0.0].max())  # The worst for h
        r = next(r for r in gr_rows(DESIGN_SINGLE) if int(r[0]) == cw)
        k, Dref = D(cw, "s8only", 0.0)
        sel = (k > 0.01) & (k < 1.0)
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
        for ax, p, name in zip(axes, MAIN, ["1", "δ", "δ²", "s²"]):
            scale = np.abs(Dref[p][sel]).max()
            band = np.concatenate([[noise()[0.0][ir] / 100 * scale] * int(((k >= lo) & (k < hi) & sel).sum())
                                   for ir, (_, lo, hi) in enumerate(RANGES)])
            ax.fill_between(k[sel], 100 * (Dref[p][sel] - band), 100 * (Dref[p][sel] + band), color=GRID,
                            label="noise of one run")
            ax.plot(k[sel], 100 * Dref[p][sel], color=INK, lw=2, label="h, n_s, Ω_b at Planck")
            for v, label, col, ls in [("only_h", f"h = {float(r[8]):.2f}", plots.BLUE, "-"),
                                      ("only_ns", f"n_s = {float(r[9]):.3f}", plots.ORANGE, "-"),
                                      ("only_Ob", f"Ω_b = {float(r[10]):.3f}", "#1f8a4c", "-"),
                                      ("shifted", "all three", MUTED, "--")]:
                ax.plot(k[sel], 100 * D(cw, v, 0.0)[1][p][sel], color=col, lw=1.4, ls=ls, label=label)
            ax.set_xscale("log")
            ax.set_xlabel(r"$k$  [$h$/Mpc]")
            ax.set_title(f"D for P_{name}{name}", loc="left", fontsize=11)
            plots.style(ax)
        axes[0].set_ylabel(r"$D$  [% of $\sqrt{P_{ii}P_{jj}}$]")
        axes[0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"Cosmology c{cw} (the worst for h), z = 0, σ8 = {float(r[13]):.2f} in all runs: one parameter "
                     "moved from Planck to its corner", x=0.01, ha="left", fontsize=10.5)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("Saved figures/fixing_test_wide.pdf")


COMMANDS = {"mu-run": mu_run, "mu-table": mu_table, "mu-plot": mu_plot, "test-design": test_design,
            "test-run": test_run, "wide-design": wide_design, "wide-run": wide_run, "wide-summary": wide_summary,
            "wide-plot": wide_plot, "wide-plot-cosmology": wide_plot_cosmology, "decide": decide, "report": report}

if __name__ == "__main__":
    command, *args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    COMMANDS[command](*args)
