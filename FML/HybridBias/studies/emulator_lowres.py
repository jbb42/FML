#!/usr/bin/env python3
"""How many cosmologies N does the emulator need, and how should the design look? Emulator tests on real, but cheap,
low-resolution simulations, 2026-11-18 to 25.

Runs: as production (binary, seed 1001 with fixed amplitude, the same GR initial conditions for GR and mu, Zel'dovich
control variate) at low resolution (runs.LOWRES): 256^3 particles in 512 Mpc/h, force mesh 512^3, bias spectra on 256^3
(the same 2 Mpc/h bias cell as production, so R = 1 Mpc/h and kcut 1 mean the same), 30 steps. Target D_ij = (P_mu -
P_GR) / sqrt(P_ii^GR P_jj^GR) of all 15 spectra at k = 0.02-1 h/Mpc. Error: per test point the largest |D_emu - D_sim|
in % of sqrt(P_ii P_jj) over the main four spectra (11, dd, d2d2, s2s2; or all 15) and the k range (0.02-0.3, 0.3-0.6,
0.6-1 h/Mpc); median / 95th percentile over the test set. Emulators (core/emulator.py): "GP" per spectrum PCA + one
Gaussian process per component on the unit-cube coordinates; neural networks ("NN") on all 15 spectra at once.

Questions, run sets (results/...) and findings
 1. 2026-11-18/19, lowres_emu/: does the GP error fall with N as the halofit stand-in (studies/emulator_halofit.py)
    predicted? Design v0 (Omega_cdm, w0, wa; 3 mu models per cosmology in (n, mu0_equiv); old design-file format),
    independent training designs N25 ... N300 and a test set of 50 cosmologies (150 mu models).
    Yes: main four 95% at k 0.6-1: 1.63 / 0.96 / 0.73 / 0.59 / 0.48% for N = 25 / 50 / 100 / 200 / 300 (medians
    0.49 -> 0.09%), |D| itself ~13%. The stand-in's D_mm is off by ~50% of max|D| (median), so it only gives trends.
 2. 2026-11-19, NN baseline (lowres_emu/nn_summary.txt): a plain SiLU MLP on 48 PCA coefficients of all 15 spectra
    beats the GP at small N (N = 100, k 0.6-1: 0.53% vs 0.73% 95%); all ~675 training cosmologies pooled: 0.33%.
 3. 2026-11-20, NN supplement (by Antigravity; nn_supplement_summary.txt): "NN-resid" (a least-squares baseline per
    (spectrum, k) in the linear-growth features [G^2 - 1, G^4 - 1], plus a 5-fold ensemble of CosmoPower-style
    residual MLPs, now emulator.nn_ensemble) is best: 95% at k 0.6-1 0.30 / 0.20 / 0.17% at N = 100 / 300 / 675,
    2-3x below the GP; "NN-weighted" (the same network without the baseline) is worse than the baseline MLP; a GP +
    NN-resid blend lies between. A network predicts 1000 points in ~30 ms (GP ~0.4 s). The worst test points sit near
    the edges of the prior and at large |mu0| (correlations +0.3 to +0.6).
 4. 2026-11-23/24, lowres_wide/{9d,7d,6d}: the wide prior (design.py v1: 7 cosmological parameters + (n, mu0_equiv),
    sigma8 as amplitude, one mu model per cosmology), training design of 64 extended by doubling to 512 (its first N
    are the smaller sets, as production would be extended), test set of 100. Is fixing Omega_b, n_s (7d) or also h
    (6d) worth it? 9d 95% at k 0.6-1: 3.92 / 2.15 / 1.65 / 1.18% for N = 64 / 128 / 256 / 512 (medians 1.33 / 0.52 /
    0.42 / 0.34%); far harder than the 5D prior of 1. At N = 256 fixing gains little (7d 1.82%, 6d 1.35%): vary all 9.
 5. 2026-11-24, lowres_wide/9d_m3: one or three mu models per cosmology at the same cost (runs)? 3 mu per cosmology
    loses at 256 runs (95% k 0.6-1: 2.73% vs 2.15%) and wins a little at 512 (1.42% vs 1.65%): one mu model.
 6. 2026-11-24, same 9d runs, emulator inputs (n, A) instead of the design's (n, mu0_equiv within its n-dependent
    limits): errors 20-45% lower (N = 512: 95% k 0.6-1 0.94% vs 1.18%, median 0.26% vs 0.34%) -> prior v2
    rectangular in (n, A).
 7. 2026-11-24/25, lowres_wide/R1 (prior v2, the production candidate; 64 doubled to 1024, test 100): 95% at k 0.6-1
    3.51 / 2.32 / 1.50 / 1.12 / 0.98% for N = 64 ... 1024 (k 0.02-0.3: 2.47 / 1.54 / 0.93 / 0.64 / 0.49%); inside the
    DESI 3 sigma growth limits 0.75% at N = 1024. R1z (R1's test set and first 256 training points with outputs at
    z = 1.5, 1, 0.5, 0): the errors fall with z (N = 256, 95% k 0.6-1: 0.27 / 0.43 / 0.62 / 1.60% at z = 1.5 / 1 / 0.5
    / 0). (The R1z summaries' N = 512 and 1024 rows repeat N = 256: R1z has only 256 training cosmologies.)
 8. 2026-11-25, NN-resid on R1 / R1z next to the GP and a GP on the same growth baseline ("GP-resid"):
    lowres_wide/emulator_nn_R1_summary.txt (was running when this file was written).
 Extreme corners of the R1 prior at production resolution (results/extremes_R1, all finished): production.py corners.

Commands (python3 studies/emulator_lowres.py ...; SET = emu, wide, m3, R1 or R1z)
  design SET              designs + CLASS inputs, on rastaban before the runs (old run_lowres_*.py --design-only;
                          design R1 also extends a shorter R1 training design: old run_lowres_R1.py --extension, whose
                          second half is design R1z)
  run SET [NMAX] [HH:MM]  the runs, the same command on every compute node (old run_lowres_*.py [HH:MM] and
                          run_lowres_R1.py lowres NMAX / lowres_z NMAX): 8 runs x 16 MPI tasks at once per node,
                          runs.work (claims, waits for other users); no job starts after HH:MM (default emu 08:40,
                          wide 07:45) or once the stop file exists (wide: lowres_wide/STOP, R1/R1z: STOP_R1); NMAX: only
                          training cosmologies c < NMAX (by blocks 128, 256, 512, 1024); emu: --sets=test,N25 and --time
                          (one GR run alone, for timing). --dry-run: only the parameter files. Progress: lowres_emu/
                          progress.txt, lowres_wide/progress.txt (wide), progress_m3.txt, progress_R1.txt (R1, R1z)
  status SET [NMAX]       finished / claimed runs
  gp emu                  1. emulator_lowres.py -> lowres_emu/emulator.npz, emulator_summary.txt, figures/emulator_lowres.pdf
  gp wide [9d 7d 6d]      4. emulator_lowres_wide.py -> lowres_wide/emulator_<v>.npz, emulator_summary.txt
  gp m3                   5. emulator_lowres_m3.py -> lowres_wide/emulator_m3.npz, emulator_m3_summary.txt
  gp features             6. emulator_lowres_features.py -> lowres_wide/emulator_features_summary.txt
  gp R1 [NMAX]            7. emulator_lowres_R1.py -> lowres_wide/emulator_R1.npz, emulator_R1_summary.txt (NMAX 512 and
                          a copy to emulator_R1_summary_512.txt: the evening version night_R1.sh kept)
  gp R1z Z                7. R1_VERSION=R1z R1_Z=Z emulator_lowres_R1.py -> lowres_wide/emulator_R1z_z<Z>.npz, _summary.txt
  plot wide               4. plot_lowres_wide.py -> figures/emulator_lowres_wide.pdf (from the emulator_<v>.npz above)
  nn emu                  2. emulator_nn_lowres.py -> lowres_emu/nn_summary.txt, figures/emulator_nn_lowres.pdf
  nn supplement [--replot] 3. emulator_nn_supplement.py -> lowres_emu/emulator_nn_supplement.npz,
                          nn_supplement_summary.txt, figures/emulator_nn_supplement.pdf (--replot: the saved networks)
  nn R1                   8. emulator_nn_R1.py -> lowres_wide/emulator_nn_R1.npz, emulator_nn_R1_summary.txt
Processes per pool: environment variable PROCESSES (default 8; the old scripts used 40). The GP analyses of N = 512
and 1024 and the NNs of R1 take hours. Predictions are reproducible to the bit with one BLAS thread per process (set
here before numpy is imported); NN-resid differs from the old scripts' by up to ~3e-4 in D, because core's growth
features differ from the old ones by ~1e-15.

Scheduling (the old shell drivers; tmux, one per node):
  r1_node.sh  (euclid22-26, 2026-11-24): run R1 256; production.py corners; run R1 512; touch overnight/r1_done_<node>
  n2_node.sh  (after r1_node.sh and lowres_wide/R1z_ready): run R1z 256; run R1 1024; touch overnight/n2_done_<node>
  night_R1.sh (rastaban): design R1 (extension) and design R1z, touch R1z_ready; disk guard every 5 min (touch
              lowres_wide/STOP_R1 once du -s lowres_wide > 18 GB); gp R1 512 + copy to emulator_R1_summary_512.txt
              when the r1 nodes are done; then gp R1z 1.5 / 1 / 0.5 / 0 and gp R1; overnight/REPORT_R1.txt
  lowres_emu/analyse_overnight.sh: gp emu every hour until all runs have finished (log lowres_emu/analysis.log)
  lowres_emu/cleanup_overnight.sh: deleted the regenerable tables of finished runs (now run emu keeps only log.txt and
              parameterfile.lua besides the snapshot folder) and killed the runs once lowres_emu exceeded 8 GB (now: a
              guard loop that touches a stop file, as night_R1.sh)
"""
import os
import re
import sys
import time
from multiprocessing import Pool

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per process in the pools (runs.work sets the simulations' own)

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
import design  # noqa: E402
import emulator  # noqa: E402
import emulator_halofit as hf  # noqa: E402  (prior v1, the halofit stand-in)
import plots  # noqa: E402
import runs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (after plots, which selects the Agg backend)
from emulator import MAIN, PAIRS, RANGES  # noqa: E402
from plots import BLUE, GRID, INK, MUTED, ORANGE, PURPLE  # noqa: E402
from spectra import NAMES  # noqa: E402

EMU, WIDE = (os.path.join(runs.ROOT, "results", name) for name in ("lowres_emu", "lowres_wide"))
ALL = list(range(15))
PROCESSES = int(os.environ.get("PROCESSES", 8))
EMU_SETS = [("test", 50, 7001), ("N25", 25, 7025), ("N50", 50, 7050), ("N100", 100, 7100), ("N200", 200, 7200),
            ("N300", 300, 7300)]  # design v0: set, cosmologies (x GR + 3 mu), design seed
# v0's Omega_cdm range on 2026-11-18: Planck +- 5 sigma (design.RANGE_V0 has been widened to BACCO since)
OC_V0 = (runs.PLANCK["cosmology_OmegaCDM"] - 5 * 0.0073, runs.PLANCK["cosmology_OmegaCDM"] + 5 * 0.0073)
VERSIONS = {"9d": ("v1", (), 9000, 512), "7d": ("v1", ("Omega_b", "n_s"), 7000, 512),
            "6d": ("v1", ("Omega_b", "n_s", "h"), 6000, 512), "R1": ("v2", (), 9500, 1024)}  # prior, fixed, seed, N
ZS = [1.5, 1.0, 0.5, 0.0]  # The redshifts of R1z
KEEP = ("hybridbias", "pofk_", "log.txt", "parameterfile.lua")  # Files of a finished R1 run kept (the rest regenerable)
RUNSETS = {  # progress file, stop file (disk guard), files kept after a run, default deadline
    "emu": ("lowres_emu/progress.txt", None, ("log.txt", "parameterfile.lua"), "08:40"),
    "wide": ("lowres_wide/progress.txt", "lowres_wide/STOP", None, "07:45"),
    "m3": ("lowres_wide/progress_m3.txt", None, None, None),
    "R1": ("lowres_wide/progress_R1.txt", "lowres_wide/STOP_R1", KEEP, None),
    "R1z": ("lowres_wide/progress_R1.txt", "lowres_wide/STOP_R1", KEEP, None)}
M3_SETS = [("m1", 256, "9d", 128), ("m3", 256, "9d_m3", 64), ("m1", 512, "9d", 256), ("m3", 512, "9d_m3", 128)]


# ---------------------------------------------------------------------------------------------- designs and runs
def read_v0(folder):
    """The rows of a design v0 file (lowres_emu/<set>/design.txt: cosmology, model, Omega_cdm, w0, wa, A, n,
    mu0_equiv; Planck otherwise) as design.read_design gives them; as unit-cube coordinates the inputs (Omega_cdm, w0,
    wa, n, mu0_equiv) scaled to their ranges (OC_V0, design.RANGE_V0)."""
    names = ["Omega_cdm", "w0", "wa", "n", "mu0_equiv"]
    lo, hi = np.array([OC_V0] + [design.RANGE_V0[q] for q in names[1:]]).T
    rows = []
    for line in open(os.path.join(folder, "design.txt")):
        if not line.startswith("#"):
            c, model, *values = line.split()
            p = {**design.PLANCK_VALUES, **dict(zip(["Omega_cdm", "w0", "wa", "A", "n", "mu0_equiv"], map(float, values)))}
            rows.append((int(c), model, p, (np.array([p[q] for q in names]) - lo) / (hi - lo)))
    return rows


def jobs_v0(folder):
    """The runs of a design v0 set for runs.work, as design.jobs (z = 0, 16 MPI tasks)."""
    return [(os.path.relpath(os.path.join(folder, f"c{c:03d}", m), os.path.join(runs.ROOT, "results")), 16,
             {**runs.LOWRES, **design.run_cosmology(p), **runs.gravity_parameters("GR" if m == "GR" else (p["A"], p["n"])),
              "ic_type_of_input": "powerspectrum", "ic_input_filename": design.input_file(folder, c),
              "ic_random_seed": design.SEED, "ic_fix_amplitude": True, "ic_reverse_phases": False,
              "output_redshifts": [0.0], "timestep_nsteps": [30]}) for c, m, p, _ in read_v0(folder)]


def job_list(name, nmax=1024, sets=None):
    """The runs of a run set [(name, ntasks, parameters)] in order of usefulness for a partial night: the test sets and
    training cosmologies c < 128 of every version, then c < 256, 512, 1024 (blocks below nmax)."""
    if name == "emu":
        return [job for s, _, _ in EMU_SETS if not sets or s in sets for job in jobs_v0(os.path.join(EMU, s))]
    versions, zs, jobs = {"wide": ["9d", "7d", "6d"], "m3": ["9d_m3"]}.get(name, [name]), ZS if name == "R1z" else [0.0], []
    for lo, hi in ((0, 128), (128, 256), (256, 512), (512, 1024)):
        for v in versions if lo < nmax else []:
            if lo == 0 and os.path.exists(os.path.join(WIDE, v, "test", "design.txt")):
                jobs += design.jobs(os.path.join(WIDE, v, "test"), zs, runs.LOWRES, 16)
            jobs += design.jobs(os.path.join(WIDE, v, "train"), zs, runs.LOWRES, 16, range(lo, hi))
    return jobs


def run_set(name, *args):
    """run SET [NMAX] [HH:MM] [--sets=...] [--time]: see the docstring."""
    progress, stop, keep, hhmm = RUNSETS[name]
    hhmm = next((a for a in args if ":" in a), hhmm)
    sets = next((a.split("=")[1].split(",") for a in sys.argv if a.startswith("--sets=")), None)
    jobs = job_list(name, next((int(a) for a in args if a.isdigit()), 1024), sets)
    if "--time" in sys.argv:  # The first job (a GR run) alone, for timing
        start, folder = time.time(), runs.run(f"{jobs[0][0].split('/')[0]}/timing/GR", jobs[0][1], **jobs[0][2])
        print(f"timing: {time.time() - start:.0f} s, finished: {runs.is_finished(folder, [0.0], 'hybridbias_cv')}")
        return
    path = lambda f: f and os.path.join(runs.ROOT, "results", f)
    runs.work(jobs, path(progress), 8, hhmm and runs.deadline(hhmm), path(stop), keep)


def write_v0():
    """The v0 designs of lowres_emu (GR + 3 mu per cosmology, old file format) and their CLASS inputs. Omega_cdm is
    mapped from design.RANGE_V0 to OC_V0 (as studies/emulator_halofit.py); the scipy of 2026-11-18 made other
    'random-cd' hypercubes, so the existing sets are not reproduced exactly."""
    todo, (lo, hi) = [], design.RANGE_V0["Omega_cdm"]
    for s, N, seed in EMU_SETS:
        folder = os.path.join(EMU, s)
        if not os.path.exists(os.path.join(folder, "design.txt")):
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "design.txt"), "w") as f:
                f.write(f"# lowres emulator test, set {s}: {N} cosmologies x (GR + 3 mu), design seed {seed}\n"
                        "# cosmology model Omega_cdm w0 wa A n mu0_equiv\n")
                for c, m, oc, *r in design.make_design_v0(N, np.random.default_rng(seed), 3):
                    oc = round(OC_V0[0] + (oc - lo) / (hi - lo) * (OC_V0[1] - OC_V0[0]), 6)
                    f.write(f"{c:4d} {m:4s} {oc:9.6f} {r[0]:9.6f} {r[1]:9.6f} {r[2]:9.6f} {r[3]:8.6f} {r[4]:9.6f}\n")
            print("Wrote", folder, flush=True)
        todo += [({**runs.PROJECT, **runs.LOWRES, **design.run_cosmology(p)}, design.input_file(folder, c))
                 for c, m, p, _ in read_v0(folder) if m == "GR"]
    with Pool(PROCESSES) as pool:
        pool.starmap(runs.write_input_power, todo)


def write_version(v):
    """The training design (64 points extended by doubling) and test set (100 points) of a version of the wide prior,
    with A_s for sigma8 and the CLASS inputs at low resolution; a shorter training design is extended (its points
    stay)."""
    prior, fixed, seed, ntrain = VERSIONS[v]
    dimensions, parameters = (hf.dimensions_v1, hf.parameters_v1) if prior == "v1" else (design.dimensions, design.parameters)
    dims = dimensions(fixed)
    for s, u in (("train", design.hypercube(64, ntrain, len(dims), seed)), ("test", design.lhs(100, len(dims), seed + 1))):
        folder = os.path.join(WIDE, v, s)
        first = len(design.read_design(folder)) // 2 if os.path.exists(os.path.join(folder, "design.txt")) else 0
        if first < len(u):
            with Pool(PROCESSES) as pool:
                ps = pool.starmap(parameters, [(x, fixed) for x in u[first:]])
            header = (f"Extended {time.strftime('%F')}: {first} -> {len(u)} cosmologies" if first else
                      f"lowres_wide {v} {s}: {len(u)} cosmologies (GR + mu0), prior {prior}, varied {dims}, fixed at "
                      f"Planck {list(fixed)}; seed {seed}; train = 64 extended by doubling")
            design.write_design(folder, list(zip(ps, u[first:])), header, runs.LOWRES, first)


def write_m3(seed=9300, M=3):
    """9d_m3: 128 cosmologies (a Latin hypercube of 64 in the 7 cosmological parameters, doubled) x 3 mu models (one
    of 192 in (n, mu0_equiv), doubled; cosmology c gets the points 3c, 3c + 1, 3c + 2), prior v1. The first 64
    cosmologies cost 256 runs, all 512: as 128 and 256 cosmologies of 9d."""
    folder = os.path.join(WIDE, "9d_m3", "train")
    uc, um = design.hypercube(64, 128, 7, seed), design.hypercube(64 * M, 128 * M, 2, seed + 1)
    u = [np.concatenate([uc[i // M], um[i]]) for i in range(128 * M)]
    with Pool(PROCESSES) as pool:
        ps = pool.starmap(hf.parameters_v1, [(x,) for x in u])
        A_s = [p["A_s"] for p in pool.map(design._solve_A_s, [(folder, c, ps[M * c], runs.LOWRES) for c in range(128)])]
    lines = [f"# lowres_wide 9d_m3 train: 128 cosmologies x (GR + {M} mu), all 9 parameters varied; seed {seed}; "
             "cosmology LHS 64 doubled, mu LHS 192 doubled, cosmology c has mu points 3c..3c+2\n",
             "# cosmology model " + " ".join(design.COLUMNS) + " | unit-cube coordinates\n"]
    for i, (p, x) in enumerate(zip(ps, u)):
        c, p, tail = i // M, {**p, "A_s": A_s[i // M]}, " ".join(f"{v:.10f}" for v in x)
        models = ([("GR", {**p, "A": 0.0, "n": 0.0, "mu0_equiv": 0.0})] if i % M == 0 else []) + [(f"mu{i % M}", p)]
        lines += [f"{c:4d} {m:4s} " + " ".join(f"{q[k]:.6g}" for k in design.COLUMNS) + f" | {tail}\n" for m, q in models]
    open(os.path.join(folder, "design.tmp"), "w").writelines(lines)
    os.rename(os.path.join(folder, "design.tmp"), os.path.join(folder, "design.txt"))


def write_R1z():
    """R1z: the R1 test set and its first 256 training cosmologies (their design rows and CLASS inputs) at ZS."""
    for s, n in (("test", 100), ("train", 256)):
        folder = os.path.join(WIDE, "R1z", s)
        os.makedirs(folder, exist_ok=True)
        if not os.path.lexists(os.path.join(folder, "input")):
            os.symlink(os.path.join("..", "..", "R1", s, "input"), os.path.join(folder, "input"))
        lines = [l for l in open(os.path.join(WIDE, "R1", s, "design.txt")) if l.startswith("#") or int(l.split()[0]) < n]
        lines[0] = lines[0].rstrip("\n") + f" | R1z: the first {n}, redshifts {ZS}\n"
        open(os.path.join(folder, "design.txt"), "w").writelines(lines)


def write_designs(name):
    {"emu": write_v0, "m3": write_m3, "R1z": write_R1z}.get(name, lambda: [write_version(v) for v in (
        ["9d", "7d", "6d"] if name == "wide" else [name])])()


# ---------------------------------------------------------------------------------------------- data and GPs
def data(folder, z=0.0, nmax=None, complete=False):
    """The first nmax cosmologies of a design set (folder/design.txt; v0 in lowres_emu) at redshift z: inputs X
    [n, dim] (unit-cube coordinates), D [n, 15, nk] at KMIN < k <= KMAX, k, the parameters of each point, and the
    number of cosmologies asked for. A point per mu model that has finished with the GR run of its cosmology (complete:
    only cosmologies with all mu models finished). As emulator.dataset, also for several mu models per cosmology."""
    rows = read_v0(folder) if os.path.dirname(folder) == EMU else design.read_design(folder)
    cosmologies = sorted({r[0] for r in rows})[:nmax]
    X, Y, P, K = [], [], [], None
    for c in cosmologies:
        k, P_gr = emulator.load(os.path.join(folder, f"c{c:03d}", "GR"), z)
        mus = [({**p, "model": m}, u, emulator.load(os.path.join(folder, f"c{c:03d}", m), z)[1]) for cc, m, p, u in rows
               if cc == c and m != "GR"]
        if P_gr is None or (complete and any(P_mu is None for _, _, P_mu in mus)):
            continue
        K = k[(k > emulator.KMIN) & (k <= emulator.KMAX)]
        for p, u, P_mu in (mu for mu in mus if mu[2] is not None):
            X.append(u)
            Y.append(emulator.change(P_gr, P_mu)[:, (k > emulator.KMIN) & (k <= emulator.KMAX)])
            P.append({**p, "run": os.path.join(folder, f"c{c:03d}")})
    return np.array(X), np.array(Y), K, P, len(cosmologies)


def gp(train, Xte):
    """{key: (X, Y)} -> {key: GP prediction at Xte} (emulator.gp_spectra)."""
    return emulator.gp_spectra({key: (X, Y, Xte) for key, (X, Y) in train.items()}, PROCESSES) if train else {}


def n_pcs(Y, tol=2e-4):
    """The number of principal components emulator.emulate keeps for the training targets Y [n, nk]."""
    U, S, Vt = np.linalg.svd(Y - Y.mean(0), full_matrices=False)
    return next((nc for nc in range(1, len(S) + 1)
                 if np.max(np.abs((U[:, :nc] * S[:nc]) @ Vt[:nc] - (Y - Y.mean(0)))) < tol), len(S))


def stat(e, fmt="{:.3f} ({:.2f})"):
    return fmt.format(np.median(e), np.percentile(e, 95))


def size(Y):
    """The median over the test points of max |D| (main four, k < 1) in %."""
    return f"{100 * np.median(np.abs(Y[:, MAIN]).max(axis=(1, 2))):.2f}"


def write(path, lines):
    print("\n".join(lines), flush=True)
    open(path, "w").write("\n".join(lines) + "\n")


def gp_test(v, z=0.0, Ns=(64, 128, 256, 512), inputs="u"):
    """GP predictions for the test set of lowres_wide/<v> from the first N training cosmologies, for each N in Ns of
    which >= 90% have finished (none if fewer than 20 test cosmologies have). inputs "nA": the mu model by (n - 1) / 3
    and A + 0.5 instead of the design's two coordinates. Returns the test data, {N: points}, {N: prediction}."""
    test = data(os.path.join(WIDE, v, "test"), z)
    train = {N: data(os.path.join(WIDE, v, "train"), z, N) for N in (Ns if len(test[0]) >= 20 else [])}
    train = {N: d for N, d in train.items() if len(d[0]) >= 0.9 * d[4]}
    X = (lambda d: np.column_stack([d[0][:, :-2], [(p["n"] - 1) / 3 for p in d[3]], [p["A"] + 0.5 for p in d[3]]])) \
        if inputs == "nA" else (lambda d: d[0])
    return test, {N: len(d[0]) for N, d in train.items()}, gp({N: (X(d), d[1]) for N, d in train.items()}, X(test))


def gp_emu():
    """1. GP error against N, design v0 (3 mu per cosmology), and the halofit stand-in against the simulations."""
    Xte, Yte, K, Pte, _ = data(os.path.join(EMU, "test"), complete=True)
    train = {s: data(os.path.join(EMU, s), complete=True)[:2] for s, _, _ in EMU_SETS[1:]}
    train = {s: d for s, d in train.items() if len(d[0]) // 3 >= 10}
    avail = [(s, len(X) // 3) for s, (X, _) in train.items()]
    pred = gp(train, Xte)
    np.savez(os.path.join(EMU, "emulator.npz"), K=K, truth=Yte, X=Xte, **{f"pred_{s}": pred[s] for s in pred},
             Ns=[n for _, n in avail], sets=[s for s, _ in avail])
    lines = [f"Low-res emulator test: {len(Yte) // 3} test cosmologies ({len(Yte)} mu models), training sets {avail}",
             "Error = |D_emu - D_sim| in % of sqrt(P_ii P_jj) (GR); per test model the largest over k in the range; "
             "median / 95th percentile over test models", ""]
    for name, specs in (("main four (P_ii, i = delta_m, delta_L, delta_L^2, s^2)", MAIN), ("all 15", ALL)):
        lines += [name, "   N   " + "  ".join(f"k {lo:g}-{hi:g}: med / 95%  " for lo, hi in RANGES)]
        lines += [f"  {n:3d}   " + emulator.cells(pred[s], Yte, K, specs, "{:6.3f} / {:6.3f}      ", "  ")
                  for s, n in avail] + [""]
    lines.append(f"Size of the signal, max |D| at k < 1 (main four): median {size(Yte)}%")
    lines.append("PCs per spectrum: " + ", ".join(f"{s}: {[n_pcs(train[s][1][:, p]) for p in ALL]}" for s, _ in avail))

    Ns = [n for _, n in avail]
    with plots.pdf("emulator_lowres.pdf") as pdf:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
        for ax, (lo, hi) in zip(axes, RANGES):
            for name, specs, colour, marker in (("main four", MAIN, INK, "o"), ("all 15", ALL, ORANGE, "s")):
                against_N(ax, Ns, [emulator.worst(pred[s], Yte, K, lo, hi, specs) for s, _ in avail], colour, marker,
                          name)
            N_axis(ax, Ns, lo, hi, "N cosmologies (3N μ models)")
        axes[0].set_ylabel(r"largest emulator error  [% of $\sqrt{P_{ii}P_{jj}}$]")
        axes[0].legend(fontsize=8, frameon=False)
        finish(pdf, fig, "Emulator error against N, real low-resolution simulations (256³ in 512 Mpc/h), z = 0")
        colours = ["#9ec5f4", "#5f9ee8", "#2a78d6", "#1a539c", "#0b2f5e"][-len(avail):]
        triangle(pdf, K, Yte, [(f"N = {n}", pred[s], col) for (s, n), col in zip(avail, colours)],
                 "Median emulator error against k, all 15 spectra [% of sqrt(P_ii P_jj)]; dotted: the size of D")
        dev = halofit_page(pdf, Pte, Yte, K)
    lines.append("Halofit stand-in vs low-res simulations (matter, test models): largest deviation in % of max|D|: "
                 f"median {100 * np.median(dev):.1f}, 95% {100 * np.percentile(dev, 95):.1f}")
    write(os.path.join(EMU, "emulator_summary.txt"), lines)


def halofit_page(pdf, P, Y, K):
    """The halofit stand-in (studies/emulator_halofit.py) against the simulations: D_mm of 12 test models, and per
    test model the largest deviation over k (on the stand-in's k, 0.01-1 h/Mpc) in units of max |D| (returned)."""
    stand_in = [hf.truth_v0([p[q] for q in ("Omega_cdm", "w0", "wa", "A", "n", "mu0_equiv")])[0][:len(hf.K)] for p in P]
    sim = [np.interp(hf.K, k, emulator.load(os.path.join(p["run"], p["model"]))[1][0] / P_gr[0] - 1)  # all k
           for p, (k, P_gr) in ((p, emulator.load(os.path.join(p["run"], "GR"))) for p in P)]
    fig, axes = plt.subplots(3, 4, figsize=(14, 8.5))
    for ax, i in zip(axes.flat, range(0, len(P), max(1, len(P) // 12))):
        ax.plot(K, 100 * Y[i, 0], color=INK, lw=1.6, label="simulation (low res)")
        ax.plot(hf.K, 100 * stand_in[i], color=ORANGE, lw=1.6, label="halofit stand-in")
        ax.set_xscale("log")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_title(f"{os.path.basename(P[i]['run'])} {P[i]['model']}: A={P[i]['A']:+.2f}, n={P[i]['n']:.2f}",
                     fontsize=8, loc="left")
    dev = [np.max(np.abs(s - h) / max(np.max(np.abs(s)), 1e-6)) for s, h in zip(sim, stand_in)]
    axes[0, 0].legend(fontsize=7, frameon=False)
    axes[0, 0].set_ylabel(r"$D_{mm}$ [%]")
    finish(pdf, fig, r"Halofit stand-in (used for the N estimate in emulator_halofit.py) against the low-res "
           f"simulations, matter, z = 0; median largest deviation {100 * np.median(dev):.0f}% of max|D|", fontsize=10)
    return dev


def gp_wide(*versions):
    """4. GP error against N for the versions of the wide prior."""
    lines = ["Low-res emulator test with the wide prior (run_lowres_wide.py): error = |D_emu - D_sim| in % of "
             "sqrt(P_ii P_jj) (GR), per test model the largest over k in the range; median / 95th percentile over the "
             "test models. Earlier low-res test (old 5D prior, 3 mu per cosmology): results/lowres_emu/"
             "emulator_summary.txt", ""]
    for v in versions or ("9d", "7d", "6d"):
        (Xte, Yte, K, _, _), n, pred = gp_test(v)
        if len(Xte) < 20 or not pred:
            lines.append(f"{v}: test set not finished ({len(Xte)} cosmologies)" if len(Xte) < 20 else
                         f"{v}: no training set finished")
            continue
        np.savez(os.path.join(WIDE, f"emulator_{v}.npz"), K=K, truth=Yte, X=Xte, **{f"pred_{N}": pred[N] for N in pred})
        lines.append(f"{v} (varied: {', '.join(hf.dimensions_v1(VERSIONS[v][1]))}): {len(Xte)} test "
                     f"cosmologies; training sets (first N, finished) {list(n.items())}")
        for name, specs in (("main four", MAIN), ("all 15", ALL)):
            lines += [f"  {name}:   N   " + emulator.HEADER]
            lines += [f"             {N:4d} ({n[N]:3d})  " + emulator.cells(pred[N], Yte, K, specs) for N in pred]
        lines += [f"  size of D, max |D| at k < 1 (main four): median {size(Yte)}%", ""]
    write(os.path.join(WIDE, "emulator_summary.txt"), lines)


def gp_m3():
    """5. One (9d) or three (9d_m3) mu models per cosmology at the same cost, tested on the 9d test set."""
    Xte, Yte, K, _, _ = data(os.path.join(WIDE, "9d", "test"))
    train = {(a, cost): data(os.path.join(WIDE, v, "train"), nmax=n)[:2] for a, cost, v, n in M3_SETS}
    pred = gp(train, Xte)
    np.savez(os.path.join(WIDE, "emulator_m3.npz"), K=K, truth=Yte, X=Xte,
             **{f"pred_{a}_{cost}": p for (a, cost), p in pred.items()})
    lines = ["One or three mu models per cosmology at the same cost (low res, 9D, z = 0, 100 test cosmologies);",
             "error = largest |D_emu - D_sim| in the k range in % of sqrt(P_ii P_jj); median / 95th percentile", ""]
    for specs, label in ((MAIN, "main four"), (ALL, "all 15")):
        lines.append(f"{label}:  design            cost  points   " + emulator.HEADER)
        lines += [f"      {f'{n} cosmo x {a[1]} mu':18s} {cost:5d}  {len(train[(a, cost)][0]):5d}    "
                  + emulator.cells(pred[(a, cost)], Yte, K, specs) for a, cost, v, n in M3_SETS] + [""]
    write(os.path.join(WIDE, "emulator_m3_summary.txt"), lines)


def gp_features():
    """6. 9d with the design's unit-cube coordinates (u) or (n, A) for the mu model (nA) as GP inputs."""
    lines = ["Low-res 9d, same simulations, emulator inputs u (design coordinates) or nA ((n, A) for the mu model);",
             "largest |D_emu - D_sim| in the k range, main four spectra, % of sqrt(P_ii P_jj); median / 95%", "",
             "inputs   N    " + emulator.HEADER]
    for inputs in ("u", "nA"):
        (_, Yte, K, _, _), _, pred = gp_test("9d", 0.0, (128, 256, 512), inputs)
        lines += [f"{inputs:6s} {N:4d}    " + emulator.cells(pred[N], Yte, K) for N in pred]
    write(os.path.join(WIDE, "emulator_features_summary.txt"), lines)


def gp_R1(v="R1", z=0.0, nmax=1024):
    """7. Prior v2 (R1, or R1z at redshift z): GP error against N on all test cosmologies and two subsets."""
    tag = v if v == "R1" else f"{v}_z{z:g}"
    (Xte, Yte, K, P, _), _, pred = gp_test(v, z, [N for N in (64, 128, 256, 512, 1024) if N <= nmax])
    np.savez(os.path.join(WIDE, f"emulator_{tag}.npz"), K=K, truth=Yte, X=Xte, **{f"pred_{N}": pred[N] for N in pred})
    mu0, n = np.array([p["mu0_equiv"] for p in P]), np.array([p["n"] for p in P])
    lines = [f"Proposed production prior (R1: rectangular, mu by n and A), low res, {tag}, z = {z:g}; largest |D_emu - "
             "D_sim| in the k range, main four spectra, % of sqrt(P_ii P_jj); median / 95%",
             f"test cosmologies finished: {len(Xte)}", ""]
    for name, sel in (("all", np.ones(len(P), bool)), ("inside DESI 3 sigma", (mu0 >= -1.08) & (mu0 <= 0.71)),
                      ("n >= 1.2", n >= 1.2)):
        lines.append(f"{name} ({sel.sum()} test cosmologies):   N   " + emulator.HEADER)
        lines += [f"{'':40s}{N:4d}    " + emulator.cells(pred[N][sel], Yte[sel], K) for N in pred] + [""]
    lines.append("For comparison (current prior, 9d, same simulations): emulator_lowres_wide.py (u inputs) and "
                 "emulator_features_summary.txt ((n, A) inputs)")
    write(os.path.join(WIDE, f"emulator_{tag}_summary.txt"), lines)


# ---------------------------------------------------------------------------------------------- neural networks
N_PCA, ENSEMBLE = 48, 4  # The NN baseline: PCA components, networks per training set
CONFIGS = [dict(width=64, depth=3, wd=0.0), dict(width=128, depth=3, wd=1e-6), dict(width=128, depth=4, wd=1e-5)]


def train_mlp(X, Y, Xval, Yval, cfg, seed, epochs=8000):
    """One network of the NN baseline: a SiLU MLP (inputs in [-1, 1]) whose outputs are the coefficients of the leading
    N_PCA principal components of Y [n, P] (orthonormal, so their MSE is that of Y itself), trained with Adam (learning
    rate halved after 200 epochs without progress), stopped after 800 epochs without a lower validation error. Returns
    a predictor and the best validation MSE."""
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    mean = Y.mean(0)
    _, _, Vt = np.linalg.svd(Y - mean, full_matrices=False)
    V = torch.tensor(Vt[:N_PCA], dtype=torch.float64)
    scale = float(np.std((Y - mean) @ Vt[:N_PCA].T)) or 1.0
    widths = [X.shape[1]] + [cfg["width"]] * cfg["depth"]
    net = torch.nn.Sequential(*[layer for a, b in zip(widths, widths[1:]) for layer in (torch.nn.Linear(a, b),
                                                                                      torch.nn.SiLU())],
                              torch.nn.Linear(widths[-1], V.shape[0])).double()
    mean_t, tX, tY, vX, vY = (torch.tensor(a) for a in (mean, X, Y, Xval, Yval))
    forward = lambda x: mean_t + scale * net(x) @ V
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=200, min_lr=1e-5)
    best, best_state, since = np.inf, None, 0
    for _ in range(epochs):
        opt.zero_grad()
        torch.mean((forward(tX) - tY) ** 2).backward()
        opt.step()
        with torch.no_grad():
            v = float(torch.mean((forward(vX) - vY) ** 2))
        sched.step(v)
        if v < best:
            best, best_state, since = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
        elif (since := since + 1) > 800:
            break
    net.load_state_dict(best_state)

    def predict(x):
        with torch.no_grad():
            return forward(torch.tensor(x)).numpy()
    return predict, best


def nn_fit(name, X, Y, Xte):
    """The NN baseline for one training set (3 mu models per cosmology): the configuration with the lowest validation
    error on a first split (15% of the cosmologies held out), then the mean prediction of ENSEMBLE networks with other
    splits and seeds."""
    Xs, Xte_s, Yf, n = 2 * X - 1, 2 * Xte - 1, Y.reshape(len(Y), -1), len(X) // 3
    rng = np.random.default_rng(len(X))

    def split(seed):
        va = np.isin(np.arange(len(X)) // 3, np.random.default_rng(seed).choice(n, max(2, int(0.15 * n)), replace=False))
        return ~va, va

    tr, va = split(0)
    cfg = min(CONFIGS, key=lambda c: train_mlp(Xs[tr], Yf[tr], Xs[va], Yf[va], c, 0)[1])
    preds = [train_mlp(Xs[tr], Yf[tr], Xs[va], Yf[va], cfg, int(rng.integers(1e9)))[0](Xte_s)
             for tr, va in (split(e + 1) for e in range(ENSEMBLE))]
    return name, np.mean(preds, 0).reshape((len(Xte),) + Y.shape[1:]), cfg


def emu_sets(growth=False):
    """The lowres_emu test set and the training sets with >= 10 complete cosmologies, plus ALL (them pooled):
    (X, Y, K, parameters) and {set: (cosmologies, X, Y[, growth features G at z = 0])}."""
    G = lambda P: np.array([emulator.growth_features(p, 0.0) for p in P])
    test = data(os.path.join(EMU, "test"), complete=True)
    sets = {s: data(os.path.join(EMU, s), complete=True) for s, _, _ in EMU_SETS[1:]}
    sets = {s: (len(d[0]) // 3, d[0], d[1]) + ((G(d[3]),) if growth else ()) for s, d in sets.items() if len(d[0]) >= 30}
    sets["ALL"] = (sum(d[0] for d in sets.values()),) + tuple(np.concatenate(a) for a in list(zip(*sets.values()))[1:])
    return test[:4] + ((G(test[3]),) if growth else ()), sets


def nn_emu():
    """2. The NN baseline against N, next to the GP (lowres_emu/emulator.npz)."""
    (Xte, Yte, K, _), sets = emu_sets()
    with Pool(min(PROCESSES, len(sets))) as pool:
        res = pool.starmap(nn_fit, [(s, X, Y, Xte) for s, (_, X, Y) in sets.items()])
    pred, cfgs = {s: p for s, p, _ in res}, {s: c for s, _, c in res}
    gp_path = os.path.join(EMU, "emulator.npz")
    gpp = dict(np.load(gp_path)) if os.path.exists(gp_path) else {}
    lines = [f"NN vs GP, low-res simulations, {len(Yte) // 3} test cosmologies ({len(Yte)} mu models). Error = |D_emu - "
             "D_sim| in % of sqrt(P_ii P_jj), the largest over k in the range per test model; median (95th percentile)",
             ""]
    for label, specs in (("main four", MAIN), ("all 15", ALL)):
        lines += [label, "   N     " + "".join(f"k {lo:g}-{hi:g}: NN            GP              " for lo, hi in RANGES)]
        lines += [f"  {n:4d}   " + "  ".join(
            f"{stat(emulator.worst(pred[s], Yte, K, lo, hi, specs))}   "
            f"{stat(emulator.worst(gpp[f'pred_{s}'], Yte, K, lo, hi, specs)) if f'pred_{s}' in gpp else '':16s}"
            for lo, hi in RANGES) for s, (n, _, _) in sets.items()] + [""]
    lines.append("NN hyperparameters chosen: " + ", ".join(f"{s}: {c}" for s, c in cfgs.items()))
    write(os.path.join(EMU, "nn_summary.txt"), lines)

    Ns = [n for n, _, _ in sets.values()]
    with plots.pdf("emulator_nn_lowres.pdf") as pdf:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
        for ax, (lo, hi) in zip(axes, RANGES):
            ax.plot(Ns, [np.median(emulator.worst(pred[s], Yte, K, lo, hi)) for s in sets], "-o", color=ORANGE, lw=2,
                    label="neural network")
            gs = [(n, np.median(emulator.worst(gpp[f"pred_{s}"], Yte, K, lo, hi))) for s, (n, _, _) in sets.items()
                  if f"pred_{s}" in gpp]
            ax.plot(*zip(*gs), "-o", color=INK, lw=2, label="Gaussian process")
            ax.axvline(150, color=MUTED, lw=1, ls=":")
            N_axis(ax, Ns, lo, hi, "N cosmologies (3N μ models)")
        axes[0].set_ylabel(r"median largest error, main four  [% of $\sqrt{P_{ii}P_{jj}}$]")
        axes[0].legend(frameon=False, fontsize=9)
        finish(pdf, fig, "Neural network against Gaussian process, real low-res simulations, z = 0 (dotted: "
               "production N = 150)")


def nn_job(kind, X, Y, G, Xte, Gte):
    """NN-weighted ("w": seed 42, weight decay 1e-4) or NN-resid ("r", with the growth baseline), 3 mu per cosmology."""
    return emulator.nn_ensemble(X, Y, Xte, seed=42, wd=1e-4, M=3) if kind == "w" else \
        emulator.nn_ensemble(X, Y, Xte, G, Gte, M=3)


def ms(f, repeats):
    start = time.perf_counter()
    for _ in range(repeats):
        f()
    return (time.perf_counter() - start) / repeats * 1e3


def nn_baseline(path):
    """{(group, N): [(median, 95%) per k range]} of the NN in nn_summary.txt (empty if it does not exist)."""
    out, group = {}, None
    for line in open(path) if os.path.exists(path) else []:
        group = {"main four": "main", "all 15": "all"}.get(line.strip(), group)
        if group and re.match(r"^\d+\s+", line.strip()):
            v = [float(x) for x in re.findall(r"\d+\.\d+|\d+", line)]
            step = 4 if len(v) >= 13 else 2  # with or without the GP columns
            out[(group, int(v[0]))] = [(v[1 + i * step], v[2 + i * step]) for i in range(3)]
    return out


def nn_supplement(replot=False):
    """3. NN-weighted and NN-resid (emulator.nn_ensemble) against the GP and the NN baseline, a GP + NN-resid blend,
    inference times, and where the largest errors are."""
    (Xte, Yte, K, Pte, Gte), sets = emu_sets(growth=True)
    path, summary = os.path.join(EMU, "emulator_nn_supplement.npz"), os.path.join(EMU, "nn_supplement_summary.txt")
    x1000 = np.repeat(Xte, 7, axis=0)[:1000]
    if replot and os.path.exists(path):
        saved = np.load(path)
        pred_w, pred_r = ({s: saved[f"{kind}_{s}"] for s in sets} for kind in ("w", "r"))
        timing = re.search(r"NN 1pt=([\d.]+) ms, 1000pts=([\d.]+) ms", open(summary).read() if os.path.exists(summary)
                           else "NN 1pt=1.096 ms, 1000pts=32.27 ms")
        nn_ms = [float(t) for t in timing.groups()]
    else:
        with Pool(PROCESSES) as pool:
            res = pool.starmap(nn_job, [(kind, X, Y, G, Xte, Gte) for _, X, Y, G in sets.values() for kind in "wr"])
        pred_w, pred_r = dict(zip(sets, res[::2])), dict(zip(sets, res[1::2]))
        _, X, Y, _ = sets["N100"]  # The time of one network (trained on N100, the test set for early stopping)
        predict = emulator.train_pca_mlp(2 * X - 1, Y.reshape(len(Y), -1), 2 * Xte - 1, Yte.reshape(len(Yte), -1),
                                         96, 3, 48, 42, 1e-4)
        nn_ms = [ms(lambda: predict(2 * x - 1), repeats) for x, repeats in ((Xte[:1], 100), (x1000, 20))]
    gpp = dict(np.load(os.path.join(EMU, "emulator.npz"))) if os.path.exists(os.path.join(EMU, "emulator.npz")) else {}
    pred_gp = {s: gpp[f"pred_{s}"] for s in sets if f"pred_{s}" in gpp}
    pred_blend = {s: 0.5 * (pred_gp[s] + pred_r[s]) for s in pred_gp}
    np.savez(path, K=K, Xte=Xte, truth=Yte, Ns=[d[0] for d in sets.values()], sets=list(sets),
             **{f"w_{s}": pred_w[s] for s in sets}, **{f"r_{s}": pred_r[s] for s in sets},
             **{f"blend_{s}": pred_blend[s] for s in pred_blend})
    g = emulator.fit_gp(sets["N100"][1], sets["N100"][2][:, 0, 10])  # One PC of one spectrum, 15 times
    gp_ms = [ms(lambda: [g(x) for _ in range(15)], repeats) for x, repeats in ((Xte[:1], 50), (x1000, 20))]

    baseline = nn_baseline(os.path.join(EMU, "nn_summary.txt"))
    methods = [("GP", pred_gp), ("NN-weighted", pred_w), ("NN-resid", pred_r), ("GP+NN-res", pred_blend)]
    lines = [f"Supplementary NN vs GP benchmark ({len(Yte) // 3} test cosmologies = {len(Yte)} mu models, z = 0)",
             "Error = max_k |D_emu - D_sim| in % of sqrt(P_ii P_jj) (GR); median (95th percentile)",
             f"Inference (15 spectra, single fold/model): NN 1pt={nn_ms[0]:.3f} ms, 1000pts={nn_ms[1]:.2f} ms | "
             f"GP (1 PC/spec demo) 1pt={gp_ms[0]:.2f} ms, 1000pts={gp_ms[1]:.2f} ms", ""]
    for group, key, specs in (("main four", "main", MAIN), ("all 15", "all", ALL)):
        lines += [group, "   N  " + "".join(f"| k {lo:g}-{hi:g} (GP / NN-base / NN-wt / NN-res / Blend)  "
                                            for lo, hi in RANGES)]
        for s, (n, *_) in sets.items():
            cell = lambda m, lo, hi: stat(emulator.worst(m[s], Yte, K, lo, hi, specs), "{:.3f}({:.2f})") if s in m \
                else "   --   "
            base = lambda r: "{:.3f}({:.2f})".format(*baseline[(key, n)][r]) if (key, n) in baseline else "   --   "
            lines.append(f"{n:4d}  " + " | ".join(" / ".join([cell(pred_gp, lo, hi), base(r)] + [
                cell(m, lo, hi) for _, m in methods[1:]]) for r, (lo, hi) in enumerate(RANGES)))
        lines.append("")
    edge = np.minimum(Xte, 1.0 - Xte).min(axis=1)  # Distance to the edge of the prior
    n_te, mu0_te = np.array([p["n"] for p in Pte]), np.array([p["mu0_equiv"] for p in Pte])
    for s in ("N100", "N300"):
        lines.append(f"Diagnostics at {s} (main four, max over k=0.02-1):")
        for name, m in methods:
            if s in m:
                e = emulator.worst(m[s], Yte, K, 0.02, 1.0)
                lines.append(f"  {name:11s}: med={np.median(e):.3f}%, 95%={np.percentile(e, 95):.3f}%, max={e.max():.3f}% | "
                             f"corr(|err|, edge_dist)={np.corrcoef(e, edge)[0, 1]:+.2f}, "
                             f"corr(|err|, |mu0|)={np.corrcoef(e, np.abs(mu0_te))[0, 1]:+.2f}")
                lines.append("    worst 4: " + ", ".join(f"(n={n_te[i]:.2f}, mu0={mu0_te[i]:+.2f}, d_edge={edge[i]:.2f}):"
                                                         f"{e[i]:.2f}%" for i in np.argsort(e)[::-1][:4]))
    write(summary, lines)

    styles = [("GP", pred_gp, INK, "o"), ("NN-weighted (CosmoPower+LBFGS)", pred_w, BLUE, "s"),
              ("NN-resid (growth+CosmoPower)", pred_r, ORANGE, "^"), ("GP + NN-resid blend", pred_blend, PURPLE, "v")]
    with plots.pdf("emulator_nn_supplement.pdf") as pdf:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), sharex=True, sharey="row")
        for row, (group, key, specs) in enumerate((("main four (P_ii)", "main", MAIN), ("all 15 spectra", "all", ALL))):
            for col, (lo, hi) in enumerate(RANGES):
                ax = axes[row, col]
                for label, m, colour, marker in styles:
                    against_N(ax, [sets[s][0] for s in m], [emulator.worst(m[s], Yte, K, lo, hi, specs) for s in m],
                              colour, marker, label)
                c = [(n, baseline[(key, n)][col][0]) for n, *_ in sets.values() if (key, n) in baseline]
                if c:
                    ax.plot(*zip(*c), ":x", color=MUTED, lw=1.6, ms=6, label="NN-baseline (Claude): median")
                N_axis(ax, [d[0] for d in sets.values()], lo, hi,
                       f"N cosmologies (3N μ models; ALL = {sets['ALL'][0]})" if row else None, title=not row)
                if col == 0:
                    ax.set_ylabel(f"{group}\nmax |error| [% of sqrt(P_ii P_jj)]")
        axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
        finish(pdf, fig, "Supplementary NN architectures vs GP on real low-res sims (solid: median, dashed: 95th pct, "
               "dotted x: NN baseline)")
        for name, f in (("Median", np.median), ("95th percentile", lambda a, axis: np.percentile(a, 95, axis=axis))):
            triangle(pdf, K, Yte, [(label, m["N300"], colour) for label, m, colour, _ in styles[:3] if "N300" in m],
                     f"N = 300: {name} error vs k across all 15 spectra [% of sqrt(P_ii P_jj)]", f)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
        for ax, (name, m) in zip(axes, [("GP (N=300)", pred_gp), ("NN-resid (N=300)", pred_r)]):
            if "N300" in m:
                e = emulator.worst(m["N300"], Yte, K, 0.02, 1.0)
                sc = ax.scatter(mu0_te, n_te, c=np.clip(e, 0.05, 3.0), cmap="magma_r", s=28, edgecolors="k", lw=0.3)
                fig.colorbar(sc, ax=ax, label="max error, main four [%]")
                ax.set(xlabel=r"$\mu_{0,\rm equiv}$", ylabel="n")
                ax.set_title(f"{name}: med={np.median(e):.2f}%, 95%={np.percentile(e, 95):.2f}%", loc="left", fontsize=10)
                ax.grid(True, color=GRID, lw=0.6)
        finish(pdf, fig, "Where errors concentrate in (mu0_equiv, n) at N = 300 (50 test cosmologies x 3 mu models)")


def nn_R1():
    """8. NN-resid (emulator.nn_ensemble with the growth features at the snapshot's z) on prior v2, against the GP
    (its saved predictions, gp R1 / gp R1z) and GP-resid (the same growth baseline, fitted per spectrum, + GPs)."""
    sets = [("R1", 0.0, [64, 128, 256, 512, 1024])] + [("R1z", z, [64, 128, 256]) for z in (1.5, 1.0, 0.5)]
    G = lambda d, z: np.array([emulator.growth_features(p, z) for p in d[3]])
    tests = {(v, z): data(os.path.join(WIDE, v, "test"), z) for v, z, _ in sets}
    train = {(v, z, N): data(os.path.join(WIDE, v, "train"), z, N) for v, z, Ns in sets for N in Ns}
    G_tr, G_te = {key: G(d, key[1]) for key, d in train.items()}, {key: G(d, key[1]) for key, d in tests.items()}
    with Pool(PROCESSES) as pool:
        nn = dict(zip(train, pool.starmap(emulator.nn_ensemble, [(d[0], d[1], tests[key[:2]][0], G_tr[key],
                                                                 G_te[key[:2]]) for key, d in train.items()])))
    base = {}  # The growth baseline per spectrum at the training and the test points
    for key, d in train.items():
        coef = [np.linalg.lstsq(G_tr[key], d[1][:, p], rcond=None)[0] for p in ALL]
        base[key] = [np.stack([g @ c for c in coef], 1) for g in (G_tr[key], G_te[key[:2]])]
    gpres = emulator.gp_spectra({key: (d[0], d[1] - base[key][0], tests[key[:2]][0]) for key, d in train.items()},
                                PROCESSES)
    lines = ["Physics-inspired NN (emulator_nn_supplement.py NN-resid) on the proposed production prior (R1, 9D, low "
             "res);", "largest |D_emu - D_sim| in the k range, main four spectra, % of sqrt(P_ii P_jj); median / 95% "
             "over the test cosmologies", ""]
    save = {}
    for v, z, Ns in sets:
        _, Yte, K, _, _ = tests[(v, z)]
        gpp = np.load(os.path.join(WIDE, f"emulator_{v if v == 'R1' else f'{v}_z{z:g}'}.npz"))
        assert np.allclose(gpp["truth"], Yte), "test sets differ"
        lines.append(f"{v} z = {z:g} ({len(Yte)} test cosmologies)    N     " +
                     "   ".join(f"k {lo:g}-{hi:g}: GP / GP-resid / NN-resid" for lo, hi in RANGES))
        for N in Ns:
            save[f"{v}_z{z:g}_GPres_{N}"] = gpres[(v, z, N)] + base[(v, z, N)][1]
            save[f"{v}_z{z:g}_NN_{N}"] = nn[(v, z, N)]
            methods = [gpp[f"pred_{N}"], save[f"{v}_z{z:g}_GPres_{N}"], nn[(v, z, N)]]
            lines.append(f"{'':34s}{N:5d}   " + "   |   ".join("  ".join(
                stat(emulator.worst(m, Yte, K, lo, hi), "{:.3f}/{:.2f}") for m in methods) for lo, hi in RANGES))
        lines.append("")
    np.savez(os.path.join(WIDE, "emulator_nn_R1.npz"), **save)
    write(os.path.join(WIDE, "emulator_nn_R1_summary.txt"), lines)


# ---------------------------------------------------------------------------------------------- figures
def against_N(ax, Ns, e, colour, marker, label):
    """Median (solid) and 95th percentile (dashed) over the test points of the errors e [len(Ns), ntest] against N."""
    ax.plot(Ns, np.median(e, 1), "-" + marker, color=colour, lw=2, ms=5, label=f"{label}: median")
    ax.plot(Ns, np.percentile(e, 95, 1), "--" + marker, color=colour, lw=1.3, ms=4, mfc="white", label=f"{label}: 95%")


def N_axis(ax, ticks, lo, hi, xlabel, title=True):
    ax.set(xscale="log", yscale="log", xticks=ticks, xticklabels=[str(n) for n in ticks], xlabel=xlabel)
    ax.minorticks_off()
    if title:
        ax.set_title(f"k = {lo:g}-{hi:g} h/Mpc", loc="left", fontsize=11)
    ax.grid(True, color=GRID, lw=0.6)


def finish(pdf, fig, title, fontsize=11, rect=(0, 0, 1, 1)):
    fig.suptitle(title, x=0.01, ha="left", fontsize=fontsize)
    fig.tight_layout(rect=rect)
    pdf.savefig(fig)
    plt.close(fig)


def triangle(pdf, K, Y, curves, title, f=np.median):
    """A page with the 15 spectra (a 5 x 5 triangle): f over the test points of the error against k of each curve
    (label, prediction, colour), and of |D| itself (dotted)."""
    fig, axes = plt.subplots(5, 5, figsize=(15, 13), sharex=True)
    for ax in axes.flat:
        ax.axis("off")
    for p, (i, j) in enumerate(PAIRS):
        ax = axes[j, i]
        ax.axis("on")
        for label, pred, colour in curves:
            ax.plot(K, 100 * f(np.abs(pred[:, p] - Y[:, p]), axis=0), color=colour, lw=1.5, label=label)
        ax.plot(K, 100 * f(np.abs(Y[:, p]), axis=0), color=MUTED, lw=1, ls=":", label="|D| itself")
        ax.set(xscale="log", yscale="log")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_title(rf"$D_{{{NAMES[i]}\,{NAMES[j]}}}$", fontsize=9)
    axes[0, 0].legend(fontsize=7, frameon=False)
    finish(pdf, fig, title)


def plot_wide():
    """4. figures/emulator_lowres_wide.pdf. Page 1: error against N, 9d / 7d / 6d and the v0 test (lowres_emu);
    2: 9d, error against k of the main four at N = 128, 256, 512; 3: 9d, all 15 spectra (median); 4: 9d, N = 512, the
    error of each test cosmology against its position in the prior (are the worst ones at the edges?)."""
    R = {v: np.load(os.path.join(WIDE, f"emulator_{v}.npz")) for v in ("9d", "7d", "6d")}
    old = np.load(os.path.join(EMU, "emulator.npz"))
    Ns = lambda d: sorted(int(k[5:]) for k in d.files if k.startswith("pred_") and k[5:].isdigit())
    versions = {"9d": ("9D: all varied", INK), "7d": ("7D: Ω_b, n_s fixed", ORANGE), "6d": ("6D: h, Ω_b, n_s fixed", "#1f8a4c")}
    seq = {128: "#9ec5f4", 256: BLUE, 512: "#0b2f5e"}
    with plots.pdf("emulator_lowres_wide.pdf") as pdf:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
        for ax, (lo, hi) in zip(axes, RANGES):
            for v, (label, colour) in versions.items():
                d = R[v]
                against_N(ax, Ns(d), [emulator.worst(d[f"pred_{N}"], d["truth"], d["K"], lo, hi) for N in Ns(d)],
                          colour, "o", label)
            against_N(ax, [int(s[1:]) for s in old["sets"]], [emulator.worst(old[f"pred_{s}"], old["truth"], old["K"],
                                                                             lo, hi) for s in old["sets"]],
                      "#a3a29c", "s", "old 5D prior (3 μ each)")
            ax.axvline(150, color=MUTED, lw=1, ls=":")
            N_axis(ax, [25, 50, 64, 128, 256, 512], lo, hi, "N cosmologies")
            plots.style(ax)
        axes[0].set_ylabel(r"largest error, main four spectra  [% of $\sqrt{P_{ii}P_{jj}}$]")
        fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, ncol=4, loc="lower center")
        finish(pdf, fig, "Low-res emulator test, wide prior (256³ in 512 Mpc/h, z = 0, 100 test cosmologies): the error "
               "falls slowly with N, and fixing h, Ω_b, n_s gains little. Dotted: N = 150", 10.5, (0, 0.13, 1, 1))

        d = R["9d"]
        K, T = d["K"], d["truth"]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), sharey=True)
        for ax, p, i in zip(axes, MAIN, range(4)):
            for N in (128, 256, 512):
                e = 100 * np.abs(d[f"pred_{N}"][:, p] - T[:, p])
                ax.plot(K, np.median(e, 0), color=seq[N], lw=2, label=f"N = {N}: median")
                ax.plot(K, np.percentile(e, 95, 0), color=seq[N], lw=1.3, ls="--", label=f"N = {N}: 95%")
            ax.plot(K, 100 * np.median(np.abs(T[:, p]), 0), color=MUTED, lw=1, ls=":", label="|D| itself (median)")
            ax.set(xscale="log", yscale="log", xlabel=r"$k$  [$h$/Mpc]")
            ax.set_title(rf"$P_{{{NAMES[i]}{NAMES[i]}}}$", loc="left", fontsize=11)
            plots.style(ax)
        axes[0].set_ylabel(r"emulator error  [% of $\sqrt{P_{ii}P_{jj}}$]")
        axes[0].legend(fontsize=7.5, frameon=False)
        finish(pdf, fig, "9D: emulator error against k for the main spectra (100 test cosmologies)", 10.5)
        triangle(pdf, K, T, [(f"N = {N}", d[f"pred_{N}"], seq[N]) for N in (128, 256, 512)],
                 "9D: median emulator error against k, all 15 spectra [%]")

        X, e = d["X"], emulator.worst(d["pred_512"], T, K, 0.02, 1.0)
        bad = e > np.percentile(e, 90)
        fig, axes = plt.subplots(2, 5, figsize=(16, 6.4), sharey=True)
        for a, (ax, label) in enumerate(zip(axes.flat, hf.dimensions_v1() + [None])):
            if label is None:
                ax.axis("off")
                continue
            ax.scatter(X[~bad, a], e[~bad], s=18, color="#a3a29c", label="test cosmology")
            ax.scatter(X[bad, a], e[bad], s=24, color=ORANGE, label="worst 10%")
            ax.set(xlim=(-0.03, 1.03), yscale="log", xlabel=f"{label}  (position in prior, 0-1)")
            plots.style(ax)
        for ax in axes[:, 0]:
            ax.set_ylabel("largest error, k 0.02-1 [%]")
        axes[0, 0].legend(fontsize=8, frameon=False)
        finish(pdf, fig, "9D, N = 512: error of each test cosmology (main four, k = 0.02-1) against its position in "
               "the prior", 10.5)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    command, name, rest = args[0], args[1], args[2:]
    if command in ("design", "run", "status"):
        {"design": write_designs, "run": run_set,
         "status": lambda s, nmax="1024": runs.status(job_list(s, int(nmax)))}[command](name, *rest)
    else:
        {("gp", "emu"): gp_emu, ("gp", "wide"): gp_wide, ("gp", "m3"): gp_m3, ("gp", "features"): gp_features,
         ("gp", "R1"): lambda nmax="1024": gp_R1("R1", 0.0, int(nmax)), ("gp", "R1z"): lambda z: gp_R1("R1z", float(z)),
         ("plot", "wide"): plot_wide, ("nn", "emu"): nn_emu, ("nn", "R1"): nn_R1,
         ("nn", "supplement"): lambda: nn_supplement("--replot" in sys.argv)}[(command, name)](*rest)
