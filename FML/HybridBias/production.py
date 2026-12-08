#!/usr/bin/env python3
"""The production runs: hybrid bias spectra for GR and mu(a) = 1 + A a^n in many cosmologies, for an emulator of
D_ij = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR).

    python3 production.py NAME N                 e.g.  python3 production.py production 128
    python3 production.py NAME N --design-only   only the design and the CLASS inputs
    python3 production.py NAME --extend 2        more cosmologies later: N -> 2N (the first N points and their runs stay;
                                                 on one machine while nothing writes the design), then run again
    python3 production.py NAME --status          how many runs have finished; claimed runs that have not
    touch results/NAME/STOP                      every node stops taking new jobs (running ones finish)
    python3 production.py corners                the extreme corners of the prior (one run per node at a time)

Start the run command on every node you want to use (results/NAME/ is shared):
  1. The first node writes the design and the CLASS input spectra (results/NAME/design.txt, input/); the others wait.
  2. Every node then takes the next job nobody has claimed (cosmology 0: GR, mu0; cosmology 1: ...). A node waits
     while another user is active on it. Finished jobs are skipped, so the same command resumes. A failed job keeps
     its .claim file: delete it to rerun the job. Progress: results/NAME/progress.txt.

Design: an optimised Latin hypercube (scipy 'random-cd') of N points in the 9 parameters of the production prior
(core/design.py, prior v2: BACCO cosmology, w0 [-1.3, -0.4], wa [-1.9, 0.25], n [1, 4], A [-0.5, 0.5]; parameters
in FIXED_AT_PLANCK are left out), one mu model per cosmology, M_nu = 0. A_s of each cosmology is set so that its linear
CDM + baryon P(k) at z = 0 (CLASS) has the design's sigma8. Every cosmology has a GR run with the same initial
conditions as its mu run, so the noise cancels in D.
Settings: core/runs.py PROJECT (1024^3 particles, 2048^3 force mesh, 1024 Mpc/h, 30 steps, single precision,
R = 1 Mpc/h, kcut 1, bias grid 512^3, Zel'dovich control variate), seed 1001, fixed amplitude, REDSHIFTS.
The binary: core/runs.py NBODY (with the fix of the LPT predictions under MPI).

The extreme corners (2026-11-24/25, results/extremes_R1): does every run finish (particle buffers, CLASS, time
stepping) where clustering and mu are strongest or weakest? All parameters at their limits, Planck where not given.
"""
import os
import sys
import time

import numpy as np
import scipy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "core"))  # the shared code
import design  # noqa: E402
import runs  # noqa: E402

REDSHIFTS = [round(float(1 / a - 1), 3) for a in np.linspace(0.4, 1.0, 10)]  # Linear in a (z = 1.5 - 0, studies/redshifts.py); ~5 min per output and run
DESIGN_SEED = 20261118
# Parameters kept at Planck instead of varied (studies/fixing.py): Omega_b as omega_b = Omega_b h^2 = 0.02237 (so
# Omega_b follows h), n_s = 0.9649. The hypercube then has 9 - len(FIXED_AT_PLANCK) dimensions
FIXED_AT_PLANCK = ("Omega_b", "n_s")
_PLANCK = {"Omega_b": 0.0493, "h": 0.6736, "n_s": 0.9649, "w0": -1.0, "wa": 0.0}
CORNERS = [  # name, cosmology, (A, n)
    ("most clustering", {**_PLANCK, "Omega_cold": 0.40, "sigma8": 0.90, "h": 0.6, "n_s": 1.01}, (0.5, 1.0)),
    ("least clustering", {**_PLANCK, "Omega_cold": 0.23, "sigma8": 0.73, "h": 0.8, "n_s": 0.92}, (-0.5, 1.0)),
    ("phantom w0wa", {**_PLANCK, "Omega_cold": 0.40, "sigma8": 0.90, "w0": -1.3, "wa": -1.9}, (0.5, 1.0)),
    ("early dark energy edge", {**_PLANCK, "Omega_cold": 0.40, "sigma8": 0.90, "w0": -0.4, "wa": 0.25}, (0.5, 1.0)),
]


def header(N, seed):
    return (f"Production design (core/design.py, prior v2): a Latin hypercube of {N} points in "
            f"{design.dimensions(FIXED_AT_PLANCK)} (fixed at Planck: {list(FIXED_AT_PLANCK) or 'none'}), seed "
            f"{seed}; GR + one mu model per cosmology; initial conditions seed {design.SEED}, fixed amplitude; redshifts "
            f"{REDSHIFTS}; scipy {scipy.__version__}; CLASS {runs.CLASS}; binary {runs.NBODY}\n"
            "Extend with: production.py NAME --extend FACTOR (keeps these points; the unit-cube coordinates after | are "
            "what it needs)")


def setup(folder, N):
    """Write the design and all CLASS inputs, once: the first node does it (.setup), the others wait for design.txt."""
    os.makedirs(folder, exist_ok=True)
    try:
        os.close(os.open(os.path.join(folder, ".setup"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        while not os.path.exists(os.path.join(folder, "design.txt")):
            print(time.strftime("%T"), "waiting for the design (if its writer crashed: delete .setup)", flush=True)
            time.sleep(30)
        return
    u = design.lhs(N, len(design.dimensions(FIXED_AT_PLANCK)), DESIGN_SEED)
    design.write_design(folder, [(design.parameters(x, FIXED_AT_PLANCK), x) for x in u], header(N, DESIGN_SEED))


def extend(folder, factor):
    u_old = np.array([u for c, model, _, u in design.read_design(folder) if model == "GR"])
    seed = DESIGN_SEED + len(open(os.path.join(folder, "design.txt")).readlines())
    u = design.extend(u_old, factor, seed)
    design.write_design(folder, [(design.parameters(x, FIXED_AT_PLANCK), x) for x in u[len(u_old):]],
                        f"Extended {time.strftime('%F')}: x{factor} ({len(u_old)} -> {len(u)} cosmologies), seed {seed}",
                        first=len(u_old))


def corners(folder):
    if not os.path.exists(os.path.join(folder, "design.txt")):
        points = [({**cosmo, "Omega_cdm": cosmo["Omega_cold"] - cosmo["Omega_b"], "A": A, "n": n,
                    "mu0_equiv": design.mu0_equiv(A, n)}, name) for name, cosmo, (A, n) in CORNERS]
        design.write_design(folder, points, "extreme corners of the proposed prior at production resolution")
    runs.work(design.jobs(folder, REDSHIFTS), os.path.join(folder, "progress.txt"))


if __name__ == "__main__":
    name = sys.argv[1]
    folder = os.path.join(runs.ROOT, "results", name)
    if name == "corners":
        corners(os.path.join(runs.ROOT, "results", "extremes_R1"))
    elif "--extend" in sys.argv:
        extend(folder, int(sys.argv[sys.argv.index("--extend") + 1]))
    elif "--status" in sys.argv:
        runs.status(design.jobs(folder, REDSHIFTS))
    else:
        setup(folder, int(sys.argv[2]))
        if "--design-only" not in sys.argv:
            # GR runs first (2026-11-30): they stay valid whatever the mu runs' initial conditions turn out to be.
            # touch results/NAME/STOP: every node stops taking new jobs (running ones finish); delete it, then rerun
            jobs = sorted(design.jobs(folder, REDSHIFTS), key=lambda job: not job[0].endswith("/GR"))
            runs.work(jobs, os.path.join(folder, "progress.txt"), stop_file=os.path.join(folder, "STOP"))
