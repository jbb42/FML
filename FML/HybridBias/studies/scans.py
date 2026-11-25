#!/usr/bin/env python3
"""The parameter scans and resolution tests of September - October 2026: noise and resolution of the 15 spectra, f(R)/GR
boosts, cosmology and the smoothing of the bias operators. Their runs were made with COLASolver (before the switch to
SimulationCode in November 2026) and, except where noted, have finished, so they are skipped and the commands only
redraw the figures. A run that has not finished would be made with today's settings (core/runs.py PROJECT), except
those a command sets itself.

    python3 studies/scans.py COMMAND [ARGUMENTS] [--dry-run] [--plot-only]
        --dry-run     only write the parameter files of the unfinished runs and print their commands, no figures
        --plot-only   run nothing, only make the figures from the finished runs

COMMAND (old script in scripts/; dates of the runs): the question; runs in results/... -> figures in figures/...
(<name>.pdf: the 15 spectra on each page; <folder>/P_ij.pdf: one file per spectrum, a page per figure with every curve)

Noise and resolution (GR, the cosmology of parameterfile.lua)
  ensemble         (run_ensemble_100.py; 2026-09-24) How large is the scatter between realisations? 100 seeds at 512^3,
                   10 steps: ensemble_100seeds/ -> ensemble/all_spectra.pdf, ensemble/P_ij.pdf
  convergence      (run_convergence.py; 2026-09-28/29) How do the force mesh, particle number and time steps converge
                   towards 2048^3? 10 seeds each: convergence_runs_v2_fixedseeds/ -> convergence/all_spectra.pdf,
                   convergence/P_ij.pdf
  resolution_scan  (run_resolution_scan.py; 2026-09) Force mesh x box size x particle number, each 256, 512 or 1024:
                   resolution_scan/ -> resolution_scan/all_spectra.pdf, resolution_scan/P_ij.pdf. Its runs are no longer
                   in results/: this command would run all 27 again.
f(R)/GR boosts (GR and f(R) from the same GR initial conditions, fixed amplitude, phase-reversed pairs; k = 0.1-1 h/Mpc)
  gr_vs_fofr       (run_gr_vs_fofr.py; 2026-10-02) How does the F5 boost depend on the resolution? gr_vs_fofr/ ->
                   fofr_boost/all_boost_gr_vs_fofr.pdf, fofr_boost/gr_vs_fofr/P_ij.pdf
  weekend [ensemble] [steps]   (run_weekend.py; 2026-10-02 to 04) The F4, F5 and F6 boosts at z = 2, 1, 0.5, 0: their
                   scatter over 10 seeds, box size and time steps: weekend/ -> fofr_boost/all_boost_weekend.pdf,
                   fofr_boost/weekend/P_ij.pdf
Cosmology
  cosmology        (scan_cosmology.py; never run) Omega_m and A_s changed by -50, -10, +10 and +50%: scans/cosmology/ ->
                   scans/cosmology.pdf, scans/cosmology/P_ij.pdf
  planck           (scan_planck.py; 2026-10-13/14) Omega_m, H_0, A_s, w0, wa changed by -5, -1, +1 and +5 sigma around
                   Planck 2018, GR and F5, smoothing R = 1 Mpc/h: scans/planck_R1/ -> scans/planck_R1.pdf
  planck_mesh      (scan_planck_mesh.py; 2026-10-08) Is the 512^3 grid of the spectra enough? The Planck fiducial with
                   pofk_nmesh = 1024: scans/planck_mesh/ -> scans/planck_mesh.pdf
  fixes [SCAN]     (plot_fixes.py; 2026-10-08; no runs) Fixes of the noisy low-k and nabla^2 delta_L spectra needing no
                   new runs, on the fiducial runs of scans/SCAN/ (default planck) -> scans/SCAN_fixes.pdf,
                   scans/SCAN_fixes/P_ij.pdf
Smoothing of the operators (the Gaussian smoothing R of the linear field the bias weights are built from)
  smoothing        (commented out in scan_smoothing.py; 2026-10-09) What does R = 0.5 - 3 Mpc/h change? scans/smoothing/
                   -> scans/smoothing.pdf
  smoothing_convergence   (scan_smoothing.py; 2026-10-12/13) Do the spectra converge with resolution at R = 1 Mpc/h?
                   scans/smoothing_convergence/ -> scans/smoothing_convergence.pdf, scans/smoothing_convergence/P_ij.pdf
  smoothing_checks (scan_smoothing_checks.py; 2026-10-12/13) The same at R = 0 and 2 Mpc/h; is the difference between
                   1024^3 and 1280^3 particles larger than the scatter between 4 seeds? scans/smoothing_R0_convergence/,
                   smoothing_R2_convergence/, smoothing_convergence/ -> scans/smoothing_R0_convergence.pdf,
                   smoothing_R2_convergence.pdf, smoothing_seeds.pdf
                   After these, R = 1 Mpc/h was used in the planck scan (from 2026-10-13); it is the project default
                   since 2026-11-18 (README, "Smoothing of the operators").
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))  # the shared code
from plots import save_pages, save_single  # noqa: E402
from runs import (PLANCK, ROOT, Run, Scan, around_fiducial, fiducial, gravity_parameters, run, scan,  # noqa: E402
                  steps_per_interval, summary)
from spectra import PAIRS, boosts, load_run, mean_curve, scan_figures  # noqa: E402

R = "hybridbias_smoothing_scale"  # pofk_bias_smoothing_scale_hmpc in COLASolver (and in the run folder names)
KRANGE = {"kmin": 0.01, "kmax": 1.0}  # Of the smoothing figures
# On the smoothing pages relative to the best resolution: the same +-5% y range in every panel, with a grey +-1% band,
# so the size of a deviation can be read off directly
SAME_RANGE = {"ylim": (0.95, 1.05), "band": 0.01}


def save(figures, pages, single=None):
    """figures/<pages> (the 15 spectra on each page) and, if given, figures/<single>/P_ij.pdf (a file per spectrum)."""
    save_pages(figures, pages)
    if single:
        save_single(figures, single)


def save_scan(scan_, name, single=True, relative={}, **options):
    """The figures of a scan (spectra, relative to the fiducial, f(R)/GR boosts; spectra.scan_figures), with these
    options on every page and `relative` on the relative pages, as figures/scans/<name>.pdf and, with single, as
    figures/scans/<name>/P_ij.pdf."""
    figures = [{**f, **options, **(relative if f["kind"] == "relative" else {})} for f in scan_figures(scan_)]
    save(figures, f"scans/{name}.pdf", f"scans/{name}" if single else None)


# ---------------------------------------------------------------------------------------------- noise and resolution
def ensemble():
    """100 realisations of parameterfile.lua with seeds 12300 + i, at 512^3 particles, force mesh 512 and 10 steps:
    their mean and standard deviation."""
    folders = [run(f"ensemble_100seeds/output_seed_{i}", ic_random_seed=12300 + i, particle_Npart_1D=512,
                   force_nmesh=512, timestep_nsteps=[10]) for i in range(1, 101)]
    summary()
    curve = mean_curve(folders)
    save([{"title": "z = 0.0", "curves": [{**curve, "label": "ensemble_100seeds" + curve["info"]}]}],
         "ensemble/all_spectra.pdf", "ensemble")


def convergence():
    """Convergence in a 1024 Mpc/h box: force mesh f x particles n in {512, 1024} x time steps s in {10, 20, 40}, and
    f = n = 1280 with 40 steps, 10 seeds each (1231 - 1240; the same seed for every setup's v1, ...). The spectra (mean
    and standard deviation over the seeds) with the 2048^3 reference run, then each divided by the best setup. Also
    shown: a 2048^3 run with 40 steps (f2048_n2048_s40_v1). Both 2048^3 runs were run by hand, from this folder:
    mpirun -np <N> ../SimulationCode/nbody params/parameterfile_2048.lua (writes to results/reference_2048/)."""
    campaign = "convergence_runs_v2_fixedseeds"
    setups = [(f, n, s) for f in [512, 1024] for n in [512, 1024] for s in [10, 20, 40]] + [(1280, 1280, 40)]
    folders = {(f, n, s): [run(f"{campaign}/f{f}_n{n}_s{s}_v{v}", ntasks=128 if n > 1024 else 64, force_nmesh=f,
                               particle_Npart_1D=n, timestep_nsteps=[s], ic_random_seed=1230 + v) for v in range(1, 11)]
               for f, n, s in setups}
    summary()
    folders[(2048, 2048, 40)] = [f"{ROOT}/results/{campaign}/f2048_n2048_s40_v1"]  # Not passed to run(): by hand
    curves = {setup: curve for setup, group in folders.items() if (curve := mean_curve(group))}
    best = max(curves)  # Highest f, then n, then s
    k, P = load_run(f"{ROOT}/results/reference_2048")
    reference = {"label": "f = n = 2048 (reference)", "k": k, "P": P, "color": "black", "ls": "-"}
    figures = [{"title": "", "curves": curves, "names": ["f", "n", "s"], "extra": [reference]},
               {"title": f"relative to f = {best[0]}, n = {best[1]}, s = {best[2]}", "names": ["f", "n", "s"],
                "ratio": True, "curves": {setup: {**curve, "P": curve["P"] / curves[best]["P"], "error": None}
                                          for setup, curve in curves.items()}}]
    save(figures, "convergence/all_spectra.pdf", "convergence")


def resolution_scan():
    """Force mesh f x box size L x particles n, each in {256, 512, 1024}, 10 steps, one seed: 27 runs."""
    curves = {(f, box, n): mean_curve([run(f"resolution_scan/f{f}_L{box}_n{n}", force_nmesh=f, simulation_boxsize=box,
                                           particle_Npart_1D=n, timestep_nsteps=[10])])
              for f in [256, 512, 1024] for box in [256, 512, 1024] for n in [256, 512, 1024]}
    summary()
    save([{"title": "z = 0.0", "curves": {setup: curve for setup, curve in curves.items() if curve},
           "names": ["f", "L", "n"]}], "resolution_scan/all_spectra.pdf", "resolution_scan")


# ---------------------------------------------------------------------------------------------- f(R)/GR boosts
def fixed_pair(runs_, name, values, model, seed, **parameters):
    """A run from GR initial conditions with fixed amplitude, with normal and reversed phases, in
    results/<name>_fixed_<phase>_seed<seed>/; recorded in runs_ with the values (L, f, n, s), for boosts()."""
    for phase in ["normal", "reversed"]:
        folder = run(f"{name}_fixed_{phase}_seed{seed}", **parameters, ic_use_gravity_model_GR=True,
                     ic_fix_amplitude=True, ic_reverse_phases=phase == "reversed", ic_random_seed=seed)
        runs_.append(Run(folder, values, model, seed, phase == "reversed"))


def save_boosts(runs_, models, redshifts, name):
    """figures/fofr_boost/all_boost_<name>.pdf and fofr_boost/<name>/P_ij.pdf: the f(R)/GR boosts for k = 0.1-1 h/Mpc,
    a figure per redshift (lowest first) with a curve per model, box size L, force mesh f, particles n and steps s."""
    save([{"title": f"f(R) / GR at z = {z}", "names": ["model", "L", "f", "n", "s"], "ratio": True, "kmin": 0.1,
           "kmax": 1.0, "curves": {(model, *values): curve for model in models
                                   for values, curve in boosts(runs_, model, z).items()}} for z in sorted(redshifts)],
         f"fofr_boost/all_boost_{name}.pdf", f"fofr_boost/{name}")


def gr_vs_fofr():
    """GR and f(R) (F5: the fofr0 = 1e-5 of parameterfile.lua) at four resolutions (force mesh f, particles n), 30
    steps, seed 1234 as a phase-reversed pair, in results/gr_vs_fofr/{gr,fofr}_f<f>_n<n>_s30_fixed_<phase>_seed1234/."""
    runs_ = []
    for f, n in [(512, 512), (1024, 512), (1024, 1024), (1280, 1280)]:
        for model in ["GR", "F5"]:
            fixed_pair(runs_, f"gr_vs_fofr/{'gr' if model == 'GR' else 'fofr'}_f{f}_n{n}_s30", (1024, f, n, 30), model,
                       1234, ntasks=128 if n > 1024 else 64, gravity_model="GR" if model == "GR" else "f(R)",
                       force_nmesh=f, particle_Npart_1D=n, timestep_nsteps=[30])
    summary()
    save_boosts(runs_, ["F5"], [0.0], "gr_vs_fofr")


def weekend(*parts):
    """GR and f(R) (F4, F5, F6) with f = n = 1024, outputs at z = 2, 1, 0.5, 0, one simulation at a time, in this order
    (parts: ensemble and/or steps, default both):
        ensemble: 10 seeds (1001 - 1010) with 30 steps in 1024 Mpc/h, each also in 2048 Mpc/h (odd seeds) or
                  512 Mpc/h (even seeds)
        steps:    20, 30 and 40 steps in 1024 Mpc/h, first seed only
    in results/weekend/{gr,fofrF4,...}_L<L>_f1024_n1024_s<s>_fixed_<phase>_seed<seed>/. The boost pages vary the model,
    box size L or steps s."""
    models, redshifts, seeds, runs_ = ["GR", "F4", "F5", "F6"], [2.0, 1.0, 0.5, 0.0], range(1001, 1011), []

    def every_model(box, nsteps, seed):
        for model in models:
            fixed_pair(runs_, f"weekend/{'gr' if model == 'GR' else 'fofr' + model}_L{box}_f1024_n1024_s{nsteps}",
                       (box, 1024, 1024, nsteps), model, seed, simulation_boxsize=box, force_nmesh=1024,
                       particle_Npart_1D=1024, **gravity_parameters(model), output_redshifts=redshifts,
                       timestep_nsteps=steps_per_interval(nsteps, redshifts))

    parts = parts or ["ensemble", "steps"]
    if "ensemble" in parts:
        for i, seed in enumerate(seeds):
            every_model(1024, 30, seed)
            every_model(2048 if i % 2 == 0 else 512, 30, seed)
    if "steps" in parts:
        for nsteps in [20, 30, 40]:
            every_model(1024, nsteps, seeds[0])
    summary()
    save_boosts(runs_, models[1:], redshifts, "weekend")


# ---------------------------------------------------------------------------------------------- cosmology
def cosmology():
    """The fiducial cosmology of parameterfile.lua, and Omega_m and A_s each changed on its own by -50%, -10%, +10% and
    +50%, with two seeds and both phases: 1 + 4 + 4 = 9 cosmologies, 36 runs. Omega_m is changed through Omega_cdm at
    fixed Omega_b. Add parameters the same way, e.g. "cosmology_ns": around_fiducial("cosmology_ns", fractions)."""
    fractions = [-0.5, -0.1, 0.1, 0.5]
    Omega_b = fiducial("cosmology_Omegab")
    Omega_m = fiducial("cosmology_OmegaCDM") + Omega_b
    save_scan(scan("cosmology", seeds=[1001, 1002], one_at_a_time={
        "cosmology_OmegaCDM": [round(Omega_m * (1 + fraction) - Omega_b, 6) for fraction in fractions],
        "cosmology_As": around_fiducial("cosmology_As", fractions),
    }), "cosmology")


def planck():
    """The Planck 2018 cosmology (runs.PLANCK), and Omega_m, H_0, A_s, w0 and wa each changed on its own by -5, -1, +1
    and +5 sigma while the others keep their Planck values (wa: +3 instead of +5 sigma, see below), with smoothing
    R = 1 Mpc/h. Every cosmology is run in GR and f(R) (F5), from the same initial conditions, with one seed and both
    phases, output at z = 0: 21 cosmologies x 2 gravity models x 2 phases = 84 runs, about 18 hours (GR runs take about
    12 min, f(R) about 14). Pages for k = 0.1-1 h/Mpc, no P_ij files.

    Planck 2018 VI (arXiv:1807.06209), Table 2, TT,TE,EE+lowE+lensing: Omega_m = 0.3153 +- 0.0073, H_0 = 67.36 +- 0.54,
    ln(10^10 A_s) = 3.044 +- 0.014, Omega_b h^2 = 0.02237, n_s = 0.9649. w0 and wa are centred on LCDM (-1, 0), with the
    Planck+BAO+SNe uncertainties 0.080 and 0.29 (Sec. 7.4) as steps; w0waCDM at (-1, 0) is identical to LCDM.
    - Neutrinos are massless as in parameterfile.lua, so Omega_m = Omega_cdm + Omega_b; Omega_m is changed through
      Omega_cdm at fixed Omega_b, and H_0 at fixed Omega_m and Omega_b.
    - wa = +5 sigma would give w0 + wa > 0, where the dark energy dominates at early times (CLASS cannot compute it), so
      the largest positive step is +3 sigma (w0 + wa = -0.13).
    - f(R) on a w0wa background (the w0, wa runs): SimulationCode takes the background curvature R(a) of the f(R) mass
      and screening threshold from that expansion history. COLASolver used the LCDM one, Omega_m a^-3 + 4 (1 - Omega_m),
      so the F5 boosts of the w0, wa runs made with COLASolver differ from new ones (the Compton wavelength today by a
      few % at 1 sigma in w0, more at 5 sigma); the GR runs and the LCDM points (w0 = -1, wa = 0) are unaffected.
    - More f(R) models: gravity=["F4", "F5", "F6"] (about 10 more hours each); more seeds: seeds=[1001, 1002] (doubles
      the time). More redshifts: add "output_redshifts": [2.0, 1.0, 0.5, 0.0] and "timestep_nsteps":
      steps_per_interval(30, [2.0, 1.0, 0.5, 0.0]) to fixed. Finished runs are skipped, so seeds and models can be
      added later.
    The first version of this scan, without smoothing (2026-10-06/07), is in results/scans/planck/ (used by fixes); its
    figures are figures/scans/planck.pdf and scans/planck/P_ij.pdf."""
    sigmas = [-5, -1, 1, 5]
    h, Omega_b, Omega_m, ln_As = PLANCK["cosmology_h"], PLANCK["cosmology_Omegab"], 0.3153, 3.044
    planck_R1 = scan("planck_R1", fixed={**PLANCK, R: 1.0}, gravity=["F5"], seeds=[1001], one_at_a_time={
        "cosmology_OmegaCDM": [round(Omega_m + n * 0.0073 - Omega_b, 6) for n in sigmas],
        "cosmology_h": [round(h + n * 0.0054, 6) for n in sigmas],
        "cosmology_As": [float(f"{np.exp(ln_As + n * 0.014) * 1e-10:.6g}") for n in sigmas],
        "cosmology_w0": [round(-1.0 + n * 0.080, 6) for n in sigmas],
        "cosmology_wa": [round(n * 0.29, 6) for n in [-5, -1, 1, 3]],
    })
    save_scan(planck_R1, "planck_R1", single=False, kmin=0.1, kmax=1.0)


def planck_mesh():
    """Test of pofk_nmesh = 1024 (instead of 512): the Planck fiducial GR run with the normal phase, otherwise identical
    to results/scans/planck/fiducial_GR_seed1001_normal, which is the 512 reference. Compare the two with
        python3 core/plots.py scans/planck_mesh_vs_512.pdf results/scans/planck/fiducial_GR_seed1001_normal \\
            results/scans/planck_mesh/pofk_nmesh1024_seed1001_normal --ratio"""
    mesh = scan("planck_mesh", vary={"pofk_nmesh": [1024]}, seeds=[1001], phases=["normal"],
                fixed={**PLANCK, "gravity_model": "GR", "ic_use_gravity_model_GR": True})
    save_scan(mesh, "planck_mesh", single=False)


def with_laplacian_rule(k, P):
    """The spectra with <X, nabla^2 delta_L> replaced by -k^2 <X, 1>, and <nabla^2, nabla^2> by k^4 <1, 1>."""
    P = P.copy()
    for p, (i, j) in enumerate(PAIRS):
        if j == 4:
            P[p] = k**4 * P[0] if i == 4 else -k**2 * P[PAIRS.index((0, i))]
    return P


def savgol(y, window=11, order=3):
    """Savitzky-Golay filter: each point replaced by a least-squares polynomial of this order through the window of
    points around it (at the ends, the first or last window)."""
    smooth = np.empty_like(y)
    for i in range(len(y)):
        start = min(max(i - window // 2, 0), len(y) - window)
        x = np.arange(start, start + window) - i
        smooth[i] = np.polyfit(x, y[start:start + window], order)[-1]  # The polynomial at x = 0
    return smooth


def normalised_difference(fr, gr):
    """(P_f(R) - P_GR) / sqrt(P_ii P_jj), with the GR auto spectra."""
    auto = [gr[PAIRS.index((i, i))] for i in range(5)]
    return np.array([(fr[p] - gr[p]) / np.sqrt(auto[i] * auto[j]) for p, (i, j) in enumerate(PAIRS)])


def fixes(name="planck"):
    """The fixes for the noisy low-k and nabla^2 spectra that need no new simulations, applied to the fiducial
    cosmology of a scan (default planck) and compared with the spectra as measured, all averaged over the two phases:
    1. GR spectra: the nabla^2 delta_L spectra as measured vs <X, nabla^2 delta_L> = -k^2 <X, 1> (and k^4 <1, 1> for
       the auto spectrum), as in Kokron et al. 2021 (arXiv:2101.11014), since the measured field is dominated by grid
       scales.
    2. f(R)/GR boosts as measured vs with the -k^2 rule and smoothed with a Savitzky-Golay filter (order 3, 11 points),
       as Kokron et al. 2021 do for their N-body/LPT ratios.
    3. (P_f(R) - P_GR) / sqrt(P_ii P_jj) (GR), measured and smoothed: unlike the ratio, this stays finite where a cross
       spectrum crosses zero, and shows how much each change matters relative to the auto spectra."""
    curves = {model: mean_curve([os.path.join(ROOT, "results", "scans", name, f"fiducial_{model}_seed1001_{phase}")
                                 for phase in ("normal", "reversed")]) for model in ("GR", "F5")}  # Phase means
    k, gr, fr = curves["GR"]["k"], curves["GR"]["P"], curves["F5"]["P"]
    gr_fixed, fr_fixed = with_laplacian_rule(k, gr), with_laplacian_rule(k, fr)

    def measured_and_fixed(measured, fixed, fixed_label=r"$-k^2$ rule + Savitzky-Golay"):
        return [{"label": "measured", "color": "C0", "k": k, "P": measured},
                {"label": fixed_label, "color": "C3", "k": k, "P": fixed}]

    save([{"title": f"{name} fiducial, GR, z = 0: measured vs "
                    + r"$\langle X, \nabla^2\delta_L\rangle = -k^2\langle X, 1\rangle$",
           "curves": measured_and_fixed(gr, gr_fixed, r"$-k^2$ rule for $\nabla^2\delta_L$")},
          {"title": f"{name} fiducial, z = 0: F5 / GR", "ratio": True,
           "curves": measured_and_fixed(fr / gr, np.array([savgol(b) for b in fr_fixed / gr_fixed]))},
          {"title": f"{name} fiducial, z = 0: " + r"$(P^{F5}_{ij} - P^{GR}_{ij}) / \sqrt{P^{GR}_{ii} P^{GR}_{jj}}$",
           "ratio": True, "line": 0.0, "ylabel": "normalised difference",
           "curves": measured_and_fixed(normalised_difference(fr, gr),
                                        np.array([savgol(d) for d in normalised_difference(fr_fixed, gr_fixed)]))}],
         f"scans/{name}_fixes.pdf", f"scans/{name}_fixes")


# ---------------------------------------------------------------------------------------------- smoothing
def smoothing():
    """The Planck fiducial without smoothing and with R = 0.5, 0.75, 1, 2 and 3 Mpc/h, in GR and f(R) (F5), one seed
    and both phases: 6 x 2 x 2 = 24 runs, about 3.5 hours. The smoothing does not change the simulation, so the matter
    spectrum P_00 is the same in all of them; the ratio pages are relative to R = 0. (results/scans/smoothing/ also has
    R = 4 runs, not in this list.) R = 0 is given explicitly: it was the default then, PROJECT has R = 1 since
    2026-11-18, which would make R = 1 the fiducial and mislabel the R = 0 runs."""
    save_scan(scan("smoothing", fixed={**PLANCK, R: 0.0}, gravity=["F5"], seeds=[1001],
                   one_at_a_time={R: [0.5, 0.75, 1.0, 2.0, 3.0]}), "smoothing", single=False, **KRANGE)


def smoothing_convergence():
    """Convergence at one smoothing scale: 512^3, 1024^3 and 1280^3 particles x force mesh 512, 1024 and 1280 at
    R = 1 Mpc/h, in GR and F5 (for the boosts), seed 1001 and both phases: 9 x 2 x 2 = 36 runs. The ratio pages are
    relative to 1280/1280. Without smoothing the quadratic fields depend on the particle grid; with it they should not
    (at 512^3 the grid, 2 Mpc/h, still cuts off before R = 1 Mpc/h does). If a 1280^3 run runs out of memory, use more
    tasks."""
    convergence_ = scan("smoothing_convergence", fixed={**PLANCK, R: 1.0}, gravity=["F5"], seeds=[1001], ntasks=64,
                        vary={"particle_Npart_1D": [1280, 1024, 512], "force_nmesh": [1280, 1024, 512]})  # Largest 1st
    convergence_.reference = (1280, 1280)  # Compare with the highest resolution (vary has no fiducial)
    save_scan(convergence_, "smoothing_convergence", relative=SAME_RANGE, **KRANGE)


def smoothing_checks():
    """Follow-up of smoothing_convergence, about 10 hours, run in the order A, C, B. All relative to 1280^3 / 1280.
    A. Particle count without smoothing and with more: R = 0 and R = 2 Mpc/h at 1280^3, 1024^3 and 512^3 particles
       (force mesh 1280), GR, one seed and both phases: 2 x 3 x 2 = 12 runs, about 2 hours. With R = 1 this shows how
       the smoothing removes the dependence on the particle grid, and whether the large-scale nabla^2 delta_L spectra
       (P_04, P_14, P_44 at k < 0.03), which differ between 1024^3 and 1280^3 at R = 1, converge with more smoothing.
       -> scans/smoothing_R0_convergence.pdf, smoothing_R2_convergence.pdf
    B. Seeds 1002-1004 at R = 1 for 1280^3 and 1024^3 particles with force mesh 1280, GR and F5, both phases:
       3 x 2 x 2 x 2 = 24 runs, about 6 hours. Seed 1001 is reused from smoothing_convergence. Shows whether the
       nabla^2 delta_L difference between 1024^3 and 1280^3 is larger than the scatter between seeds (different particle
       counts are different realizations), and gives the boosts error bars.
    C. The same seeds for the production setup, 1024^3 particles and force mesh 1024: 3 x 2 x 2 = 12 runs, about 1.6
       hours. Gives error bars on how well 1024/1024 agrees with 1280/1280, for the spectra and the boosts.
       B and C -> scans/smoothing_seeds.pdf: the mean over the 4 seeds with their scatter, boosts with their standard
       error."""
    # A. R is fixed in each scan, so it is not in the folder names, and each R needs its own scan name
    for r in [0.0, 2.0]:
        particles = scan(f"smoothing_R{r:g}_convergence", seeds=[1001],
                         fixed={**PLANCK, "gravity_model": "GR", "ic_use_gravity_model_GR": True, R: r},
                         vary={"particle_Npart_1D": [1280, 1024, 512], "force_nmesh": [1280]})  # Largest first (memory)
        particles.reference = (1280, 1280)
        save_scan(particles, f"smoothing_R{r:g}_convergence", single=False, relative=SAME_RANGE, **KRANGE)
    # C and B. In the folders of smoothing_convergence, so seed 1001 is reused. The two are one scan in the figures, as
    # vary can only give all combinations
    seeds = {"fixed": {**PLANCK, R: 1.0}, "gravity": ["F5"], "seeds": [1001, 1002, 1003, 1004]}
    production = scan("smoothing_convergence", **seeds, vary={"particle_Npart_1D": [1024], "force_nmesh": [1024]})
    more_seeds = scan("smoothing_convergence", **seeds, vary={"particle_Npart_1D": [1280, 1024], "force_nmesh": [1280]})
    combined = Scan("smoothing_convergence, 4 seeds", more_seeds.parameters, (1280, 1280), more_seeds.models,
                    more_seeds.runs + production.runs)
    save_scan(combined, "smoothing_seeds", single=False, relative=SAME_RANGE, **KRANGE)


COMMANDS = {f.__name__: f for f in [ensemble, convergence, resolution_scan, gr_vs_fofr, weekend, cosmology, planck,
                                    planck_mesh, fixes, smoothing, smoothing_convergence, smoothing_checks]}

if __name__ == "__main__":
    command, *arguments = [arg for arg in sys.argv[1:] if not arg.startswith("--")] or [None]
    if command not in COMMANDS:
        sys.exit(__doc__)
    COMMANDS[command](*arguments)
