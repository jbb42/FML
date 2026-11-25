#!/usr/bin/env python3
"""Production runs: hybrid bias spectra for GR and mu(a) = 1 + A a^n in many cosmologies, for an emulator of
D_ij = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR).

    python3 scripts/run_production.py NAME N         e.g.  python3 scripts/run_production.py production 150

Start the same command on every node you want to use (results/NAME/ is shared):
  1. The first node writes the design and the CLASS input spectra (results/NAME/design.txt, input/); the others wait.
  2. Every node then takes the next job nobody has claimed (cosmology 0: GR, mu0; cosmology 1: ...).
     A node waits while another user is active on it. Finished jobs are skipped, so the same command resumes.
     A failed job keeps its .claim file: delete it to rerun the job. Progress: results/NAME/progress.txt.
Add --design-only to only write the design and the inputs.

More cosmologies later (on one machine, while nothing writes the design):
    python3 scripts/run_production.py NAME --extend 2      (N -> 2N; the first N points and their runs stay)
then start the run command again on the nodes.

Design (design_lhs.py, the production prior "v2" of 2026-11-24):
  - One optimised Latin hypercube (scipy 'random-cd') of N points in 9 parameters, each uniform in its range:
      Omega_cold [0.23, 0.40], Omega_b [0.04, 0.06], h [0.6, 0.8], n_s [0.92, 1.01], sigma8 [0.73, 0.90]  (BACCO)
      w0 [-1.3, -0.4], wa [-1.9, 0.25]  (DESI DR2 + CMB + SNe 3 sigma, EuclidEmulator2 / Mira-Titan; w0 + wa <= -0.15)
      mu = 1 + A a^n: n [1, 4], A [-0.5, 0.5]
    (parameters in FIXED_AT_PLANCK are left out), one mu model per cosmology, M_nu = 0. design.txt keeps each point's
    unit-cube coordinates, so the hypercube can be extended (design_lhs.extend).
  - A_s of each cosmology is set so that its linear CDM + baryon P(k) at z = 0 (CLASS) has the design's sigma8.
  - Every cosmology has a GR run with the same initial conditions as its mu run, so the noise cancels in D.
Settings: scripts/runs.py PROJECT (1024^3 particles, 2048^3 force mesh, 1024 Mpc/h, 30 steps, single precision,
R = 1 Mpc/h, kcut 1, bias grid 512^3, Zel'dovich control variate), seed 1001, fixed amplitude, 10 outputs z = 1.5-0.
The binary: NBODY below (with the fix of the LPT predictions under MPI).
"""
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.stats import qmc

HERE = os.path.dirname(os.path.abspath(__file__))
# The single-precision build with the fix of the LPT predictions under MPI (one q-grid for all tasks, branch
# fix-zeldovich-qgrid; results/zpar_check/pipeline/REPORT.txt). The older build_euclid22_float_v2 has P_11 of the
# Zel'dovich prediction (and so the control variate) wrong by percents with 64 tasks: do not use it
os.environ.setdefault("NBODY", os.path.join(os.path.dirname(os.path.dirname(HERE)), "build_zpar2_float", "nbody"))
import design_lhs as dl  # noqa: E402
import mu_prior  # noqa: E402
import runs  # noqa: E402
from scan_planck import PLANCK  # noqa: E402

# runs.NBODY is read when runs is first imported; a script that imports design_lhs (-> scan_planck -> runs) before
# this module would otherwise keep the default (old) binary
runs.NBODY = os.environ["NBODY"]

# ---------------------------------------------------------------------------------------------------- settings
REDSHIFTS = [round(z, 3) for z in np.linspace(1.5, 0.0, 10)]  # As BACCO (0 - 1.5); ~5 min per output and run
SEED = 1001  # Initial conditions: the same for all runs
M = 1  # mu models per cosmology (one: more cosmologies for the same cost)
DESIGN_SEED = 20261118
# Parameters kept at Planck instead of varied (design_lhs.py); to be decided with the wide fixing test and N-test
FIXED_AT_PLANCK = ()

# Prior: for each parameter the wider of the BACCO emulator range (Zennaro et al. 2023, arXiv:2101.12187, Sec. 4.1,
# Eq. 8) and +-5 sigma of Planck 2018 (wa: -5 / +3 sigma). Omega_cdm: BACCO's Omega_cold in [0.23, 0.40] minus
# Planck's Omega_b (Planck: [0.229, 0.303]); w0, wa: Planck (BACCO: [-1.15, -0.85], [-0.3, 0.3]). mu within the
# 3 sigma DESI 2024 limits (scripts/mu_prior.py)
RANGE = {"cosmology_OmegaCDM": (round(0.23 - PLANCK["cosmology_Omegab"], 6), round(0.40 - PLANCK["cosmology_Omegab"], 6)),
         "cosmology_w0": (-1.4, -0.6),
         "cosmology_wa": (-1.45, 0.87)}
# The BACCO ranges of the parameters fixed at Planck (all wider than +-5 sigma of Planck); sigma8 of the linear
# CDM + baryon P(k) at z = 0. Used by run_fixing_test_wide.py to test whether they can stay fixed
BACCO_FIXED = {"cosmology_h": (0.6, 0.8), "cosmology_ns": (0.92, 1.01), "cosmology_Omegab": (0.04, 0.06),
               "sigma8": (0.73, 0.90)}
W0WA_MAX = -0.13
N_RANGE = (1.0, 4.0)
MU0_RANGE = (-1.08, 0.71)
A_MAX = 0.5


# ---------------------------------------------------------------------------------------------------- design
def make_design(N, rng):
    """Rows (cosmology, model, Omega_cdm, w0, wa, A, n, mu0_equiv), GR rows with A = n = mu0_equiv = 0."""
    # mu0_equiv of a power law: the DESI mu0 with the same growth at z = 0 (interpolated in a table)
    mu0_table = np.linspace(-1.5, 1.5, 61)
    growth_table = [mu_prior.summary(mu_prior.mu_de(m))[0] for m in mu0_table]

    def mu0_equiv(A, n):
        return float(np.interp(mu_prior.summary(mu_prior.powerlaw(A, n))[0], growth_table, mu0_table))

    def A_from_mu0(mu0, n):
        if mu0 == 0:
            return 0.0
        lo, hi = (-A_MAX, 0.0) if mu0 < 0 else (0.0, A_MAX)
        return brentq(lambda A: mu0_equiv(A, n) - mu0, lo, hi, xtol=1e-6)

    def latin_hypercube(n_points, dim):
        return qmc.LatinHypercube(dim, optimization="random-cd", seed=int(rng.integers(2**31))).random(n_points)

    def scale(u, lo, hi):
        return lo + u * (hi - lo)

    rows = []
    for c, (u_oc, u_w0, u_wa) in enumerate(latin_hypercube(N, 3)):
        oc = scale(u_oc, *RANGE["cosmology_OmegaCDM"])
        w0 = scale(u_w0, *RANGE["cosmology_w0"])
        wa = scale(u_wa, RANGE["cosmology_wa"][0], min(RANGE["cosmology_wa"][1], W0WA_MAX - w0))
        rows.append((c, "GR", round(oc, 6), round(w0, 6), round(wa, 6), 0.0, 0.0, 0.0))

    mu_points = latin_hypercube(M * N, 2)[rng.permutation(M * N)]
    for i, (u_n, u_mu0) in enumerate(mu_points):
        c = i // M
        n = scale(u_n, *N_RANGE)
        # mu0_equiv within the DESI limits and within |A| <= A_MAX at this n
        mu0 = scale(u_mu0, max(MU0_RANGE[0], mu0_equiv(-A_MAX, n)), min(MU0_RANGE[1], mu0_equiv(A_MAX, n)))
        _, _, oc, w0, wa = rows[c][:5]
        rows.append((c, f"mu{i % M}", oc, w0, wa, round(A_from_mu0(mu0, n), 6), round(n, 6), round(mu0, 6)))
    return sorted(rows, key=lambda r: (r[0], r[1] != "GR", r[1]))


def read_design(path):
    rows = []
    for line in open(path):
        if not line.startswith("#"):
            c, model, *values = line.split()
            rows.append((int(c), model, *map(float, values)))
    return rows


def class_version():
    folder = os.path.dirname(runs.CLASS)
    commit = subprocess.run(["git", "-C", folder, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return f"CLASS {folder} commit {commit.stdout.strip() or 'unknown'}"


def cosmology(row):
    return {**PLANCK, "cosmology_OmegaCDM": row[2], "cosmology_w0": row[3], "cosmology_wa": row[4]}


def input_file(base, c):
    return os.path.join(base, "input", f"pofk_c{c:03d}.txt")


def write_input(args):
    base, row = args
    runs.write_input_power({**runs.PROJECT, **cosmology(row)}, input_file(base, row[0]))


def setup(base, N, design_seed=DESIGN_SEED):
    """Write the design and all CLASS inputs, once. design.txt appears last (renamed into place), so a design.txt
    means everything is ready. Other nodes wait for it."""
    design = os.path.join(base, "design.txt")
    os.makedirs(base, exist_ok=True)
    try:
        os.close(os.open(os.path.join(base, ".setup"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:  # Another node writes the design
        while not os.path.exists(design):
            print(time.strftime("%T"), "waiting for", design, "(if its writer crashed: delete .setup)", flush=True)
            time.sleep(30)
        return
    rows = make_design(N, np.random.default_rng(design_seed))
    with Pool(16) as pool:
        pool.map(write_input, [(base, r) for r in rows if r[1] == "GR"])
    with open(design + ".tmp", "w") as f:
        f.write(f"# {N} cosmologies x (GR + {M} mu); initial conditions seed {SEED}, fixed amplitude; redshifts "
                f"{REDSHIFTS}; design seed {design_seed}; scipy {scipy.__version__} random-cd; {class_version()}\n"
                "# cosmology model Omega_cdm w0 wa A n mu0_equiv   (h, A_s, n_s, Omega_b: Planck 2018, scan_planck.py)\n")
        for r in rows:
            f.write(f"{r[0]:4d} {r[1]:4s} {r[2]:9.6f} {r[3]:9.6f} {r[4]:9.6f} {r[5]:9.6f} {r[6]:8.6f} {r[7]:9.6f}\n")
    os.rename(design + ".tmp", design)
    print("Wrote", design, flush=True)


# ---------------------------------------------------------------------------------------------------- runs
def finished(folder):
    return all(os.path.exists(os.path.join(folder, f"snapshot_TestSim_z{z:.3f}", f"hybridbias_cv_z{z:.3f}.txt"))
               for z in REDSHIFTS)


def claim(folder):
    """True for the one node that creates <folder>/.claim."""
    os.makedirs(folder, exist_ok=True)
    try:
        os.close(os.open(os.path.join(folder, ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def other_users():
    """Users other than us and system accounts with a process using > 10% CPU or > 2 GB on this node."""
    lines = subprocess.run(["ps", "-eo", "user:32,pcpu,rss"], capture_output=True, text=True).stdout.splitlines()[1:]
    system = ("root", "dbus", "polkitd", "chrony", "rpc", "nslcd", "munge", "slurm", "nobody", "postfix", "libstor")
    return sorted({user for user, cpu, rss in map(str.split, lines)
                   if user != os.environ.get("USER") and not user.startswith(system)
                   and (float(cpu) > 10 or int(rss) > 2_000_000)})


def run_job(name, base, row):
    c, model, _, _, _, A, n, _ = row
    gravity = {"gravity_model": "GR"} if model == "GR" else {
        "gravity_model": "mu", "gravity_model_mu_parametrization": "powerlaw", "gravity_model_mu_powerlaw_params": [A, n]}
    params = {**cosmology(row), **gravity, "ic_type_of_input": "powerspectrum", "ic_input_filename": input_file(base, c),
              "ic_random_seed": SEED, "ic_fix_amplitude": True, "ic_reverse_phases": False,
              "output_redshifts": REDSHIFTS, "timestep_nsteps": runs.steps_per_interval(30, REDSHIFTS)}
    job = f"{name}/c{c:03d}/{model}"
    folder = runs.run(job, ntasks=64, **params)
    if not finished(folder) and "exceeds allocated particle capacity" in open(os.path.join(folder, "log.txt")).read():
        print(time.strftime("%T"), job, "overfilled a particle buffer: rerun with particle_allocation_factor 1.5")
        folder = runs.run(job, ntasks=64, **params, particle_allocation_factor=1.5)
    return finished(folder)


# ---------------------------------------------------------------------------------------------------- the wide design
# (design_lhs.py: one Latin hypercube in the cosmological parameters and the mu model, extendable). The functions above
# (make_design, read_design, setup, run_job) are the earlier 3-parameter design, kept for the low-res tests that use it.
COLUMNS = ["Omega_cdm", "Omega_b", "h", "n_s", "sigma8", "A_s", "w0", "wa", "A", "n", "mu0_equiv"]


def sigma8_of_file(path):
    """sigma8 of a linear P(k) file (k in h/Mpc, P in (Mpc/h)^3)."""
    k, P = np.loadtxt(path, unpack=True)
    x = 8.0 * k
    W = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
    return float(np.sqrt(np.trapz(k**3 * P * W**2 / (2.0 * np.pi**2), np.log(k))))


def cosmology_wide(p):
    return {**PLANCK, "cosmology_OmegaCDM": round(p["Omega_cdm"], 6), "cosmology_Omegab": round(p["Omega_b"], 6),
            "cosmology_h": round(p["h"], 6), "cosmology_ns": round(p["n_s"], 6), "cosmology_As": p["A_s"],
            "cosmology_w0": round(p["w0"], 6), "cosmology_wa": round(p["wa"], 6)}


def point(args):
    """(base, c, u) -> the parameters of cosmology c, with A_s such that the linear CDM + baryon P(k) at z = 0 has the
    design's sigma8; writes its CLASS input spectrum."""
    base, c, u = args
    p = dl.parameters_v2(u, FIXED_AT_PLANCK)
    trial = input_file(base, c).removesuffix(".txt") + "_trial.txt"
    runs.write_input_power({**runs.PROJECT, **cosmology_wide({**p, "A_s": PLANCK["cosmology_As"]})}, trial)
    p["A_s"] = float(f"{PLANCK['cosmology_As'] * (p['sigma8'] / sigma8_of_file(trial)) ** 2:.6g}")
    for f in (trial, trial.removesuffix(".txt") + "_class.ini"):
        os.remove(f)
    runs.write_input_power({**runs.PROJECT, **cosmology_wide(p)}, input_file(base, c))
    return p


def write_design_rows(base, u, first):
    """Compute the parameters (and CLASS inputs) of the points u[first:] and return their design lines."""
    with Pool(16) as pool:
        ps = pool.map(point, [(base, c, u[c]) for c in range(first, len(u))])
    lines = []
    for c, p in zip(range(first, len(u)), ps):
        coords = " ".join(f"{x:.10f}" for x in u[c])
        for model in ("GR", "mu0"):
            values = {**p, "A": 0.0, "n": 0.0, "mu0_equiv": 0.0} if model == "GR" else p
            lines.append(f"{c:4d} {model:4s} " + " ".join(f"{values[q]:.6g}" for q in COLUMNS) + f" | {coords}\n")
    return lines


def design_header(N, seed):
    return (f"# Production design (design_lhs.py, prior v2): a Latin hypercube in {dl.dimensions_v2(FIXED_AT_PLANCK)} (fixed at "
            f"Planck: {list(FIXED_AT_PLANCK) or 'none'}), seed {seed}; GR + one mu model per cosmology; initial "
            f"conditions seed {SEED}, fixed amplitude; redshifts {REDSHIFTS}; scipy {scipy.__version__}; "
            f"{class_version()}\n# Extend with: run_production.py NAME --extend FACTOR (keeps these points; the "
            "unit-cube coordinates after | are what it needs)\n"
            "# cosmology model " + " ".join(COLUMNS) + " | unit-cube coordinates\n")


def setup_wide(base, N, seed):
    """Write the design and all CLASS inputs, once (design.txt last, so it means everything is ready)."""
    design = os.path.join(base, "design.txt")
    os.makedirs(base, exist_ok=True)
    try:
        os.close(os.open(os.path.join(base, ".setup"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:  # Another node writes the design
        while not os.path.exists(design):
            print(time.strftime("%T"), "waiting for", design, "(if its writer crashed: delete .setup)", flush=True)
            time.sleep(30)
        return
    u = dl.lhs(N, len(dl.dimensions_v2(FIXED_AT_PLANCK)), seed)
    with open(design + ".tmp", "w") as f:
        f.write(design_header(N, seed))
        f.writelines(write_design_rows(base, u, 0))
    os.rename(design + ".tmp", design)
    print("Wrote", design, flush=True)


def read_design_wide(path):
    """[(cosmology, model, parameters, u)] of a design.txt written by setup_wide."""
    rows = []
    for line in open(path):
        if line.startswith("#"):
            continue
        left, right = line.split("|")
        c, model, *values = left.split()
        rows.append((int(c), model, dict(zip(COLUMNS, map(float, values))), np.array(right.split(), float)))
    return rows


def extend_design(base, factor, seed):
    """Extend the hypercube of base/design.txt by factor (the old points stay, design_lhs.extend) and append the new
    cosmologies; run the jobs as before afterwards (finished ones are skipped)."""
    design = os.path.join(base, "design.txt")
    rows = read_design_wide(design)
    u_old = np.array([u for c, model, _, u in rows if model == "GR"])
    u = dl.extend(u_old, factor, seed)
    lines = write_design_rows(base, u, len(u_old))
    with open(design, "a") as f:
        f.write(f"# Extended {time.strftime('%F')}: x{factor} ({len(u_old)} -> {len(u)} cosmologies), seed {seed}\n")
        f.writelines(lines)
    print(f"Extended {design}: {len(u_old)} -> {len(u)} cosmologies", flush=True)


def run_job_wide(name, base, c, model, p):
    gravity = {"gravity_model": "GR"} if model == "GR" else {
        "gravity_model": "mu", "gravity_model_mu_parametrization": "powerlaw",
        "gravity_model_mu_powerlaw_params": [p["A"], p["n"]]}
    params = {**cosmology_wide(p), **gravity, "ic_type_of_input": "powerspectrum",
              "ic_input_filename": input_file(base, c), "ic_random_seed": SEED, "ic_fix_amplitude": True,
              "ic_reverse_phases": False, "output_redshifts": REDSHIFTS,
              "timestep_nsteps": runs.steps_per_interval(30, REDSHIFTS)}
    job = f"{name}/c{c:03d}/{model}"
    folder = runs.run(job, ntasks=64, **params)
    if not finished(folder) and "exceeds allocated particle capacity" in open(os.path.join(folder, "log.txt")).read():
        print(time.strftime("%T"), job, "overfilled a particle buffer: rerun with particle_allocation_factor 1.5")
        folder = runs.run(job, ntasks=64, **params, particle_allocation_factor=1.5)
    return finished(folder)


def main(name, N, design_seed=DESIGN_SEED):
    base = os.path.join(runs.ROOT, "results", name)
    setup_wide(base, N, design_seed)
    if "--design-only" in sys.argv:
        return
    for c, model, p, _ in read_design_wide(os.path.join(base, "design.txt")):
        folder = os.path.join(base, f"c{c:03d}", model)
        if finished(folder):
            continue
        while other_users():
            print(time.strftime("%T"), "other users active:", other_users(), "- waiting 10 min", flush=True)
            time.sleep(600)
        if not claim(folder):
            continue
        start = time.time()
        ok = run_job_wide(name, base, c, model, p)
        with open(os.path.join(base, "progress.txt"), "a") as f:
            f.write(f"{time.strftime('%F %T')} c{c:03d}/{model} {time.time() - start:.0f} s "
                    f"{'ok' if ok else 'FAILED'} {os.uname().nodename}\n")


if __name__ == "__main__":
    if "--extend" in sys.argv:
        factor = int(sys.argv[sys.argv.index("--extend") + 1])
        extend_design(os.path.join(runs.ROOT, "results", sys.argv[1]), factor, seed=DESIGN_SEED + len(open(os.path.join(runs.ROOT, "results", sys.argv[1], "design.txt")).readlines()))
    else:
        main(sys.argv[1], int(sys.argv[2]))
