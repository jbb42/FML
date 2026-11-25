#!/usr/bin/env python3
"""The low-resolution emulator test (as run_lowres_emulator.py: 256^3 particles in 512 Mpc/h, force mesh 512^3, bias
grid 256^3, 30 steps, z = 0, Zel'dovich control variate, seed 1001, fixed amplitude) for the production design with the
wide prior (design_lhs.py: one Latin hypercube in the cosmology and the mu model, one mu model per cosmology, sigma8 as
the amplitude), in three versions:
    9d: all 7 cosmological parameters varied;  7d: Omega_b, n_s at Planck;  6d: also h at Planck.
Per version a training design of 64 points extended by doubling to 512 (design_lhs.extend, exactly as production would
be extended: its first 64, 128, 256 points are the smaller training sets) and a test set of 100 points.
emulator_lowres_wide.py trains the emulator on the first N = 64, 128, 256, 512 and checks it on the test set.

Jobs in order of usefulness for a partial night: the test sets and the first 128 training points of every version,
then up to 256, then up to 512. Several runs share a node (JOBS_PER_NODE x TASKS); nodes claim jobs with .claim files;
no job starts after the deadline or while another user is active on the node.

    python3 scripts/run_lowres_wide.py --design-only      (rastaban: designs + CLASS inputs)
    python3 scripts/run_lowres_wide.py [HH:MM]            (on each compute node; deadline default 07:45)
Results in results/lowres_wide/<version>/<set>/c<i>/<model>/; progress in results/lowres_wide/progress.txt.
"""
import datetime
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np

import design_lhs as dl
import run_production as rp
import runs
from scan_planck import PLANCK

NAME = "lowres_wide"
BASE = os.path.join(runs.ROOT, "results", NAME)
LOWRES = dict(simulation_boxsize=512.0, particle_Npart_1D=256, force_nmesh=512, pofk_nmesh=256, hybridbias_nmesh=256)
VERSIONS = {"9d": (), "7d": ("Omega_b", "n_s"), "6d": ("Omega_b", "n_s", "h")}
NTRAIN, NTEST = 512, 100
JOBS_PER_NODE, TASKS = 8, 16
REDSHIFTS = [0.0]


def input_file(v, s, c):
    return os.path.join(BASE, v, s, "input", f"pofk_c{c:03d}.txt")


def lowres_point(args):
    """(version, set, c, u) -> parameters with A_s for the design's sigma8 (CLASS at the low-res k range)."""
    v, s, c, u = args
    p = dl.parameters(u, VERSIONS[v])
    trial = input_file(v, s, c).removesuffix(".txt") + "_trial.txt"
    runs.write_input_power({**runs.PROJECT, **LOWRES, **rp.cosmology_wide({**p, "A_s": PLANCK["cosmology_As"]})}, trial)
    p["A_s"] = float(f"{PLANCK['cosmology_As'] * (p['sigma8'] / rp.sigma8_of_file(trial)) ** 2:.6g}")
    for f in (trial, trial.removesuffix(".txt") + "_class.ini"):
        os.remove(f)
    runs.write_input_power({**runs.PROJECT, **LOWRES, **rp.cosmology_wide(p)}, input_file(v, s, c))
    return p


def write_designs():
    os.environ["OMP_NUM_THREADS"] = "1"
    for v, fixed in VERSIONS.items():
        dim = len(dl.dimensions(fixed))
        seed = {"9d": 9000, "7d": 7000, "6d": 6000}[v]
        u = dl.lhs(64, dim, seed)
        while len(u) < NTRAIN:
            u = dl.extend(u, 2, seed + len(u))
        for s, us in (("train", u), ("test", dl.lhs(NTEST, dim, seed + 1))):
            path = os.path.join(BASE, v, s, "design.txt")
            if os.path.exists(path):
                continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with Pool(40) as pool:
                ps = pool.map(lowres_point, [(v, s, c, us[c]) for c in range(len(us))])
            with open(path + ".tmp", "w") as f:
                f.write(f"# lowres_wide {v} {s}: {len(us)} cosmologies (GR + mu0), varied {dl.dimensions(fixed)}, "
                        f"fixed at Planck {list(fixed)}; seed {seed}; train = 64 extended by doubling\n"
                        "# cosmology model " + " ".join(rp.COLUMNS) + " | unit-cube coordinates\n")
                for c, p in enumerate(ps):
                    coords = " ".join(f"{x:.10f}" for x in us[c])
                    for model in ("GR", "mu0"):
                        vals = {**p, "A": 0.0, "n": 0.0, "mu0_equiv": 0.0} if model == "GR" else p
                        f.write(f"{c:4d} {model:4s} " + " ".join(f"{vals[q]:.6g}" for q in rp.COLUMNS) +
                                f" | {coords}\n")
            os.rename(path + ".tmp", path)
            print("Wrote", path, flush=True)


def jobs():
    """(version, set, c, model, parameters) in order: test + train c < 128 of all versions, then c < 256, then 512."""
    designs = {(v, s): rp.read_design_wide(os.path.join(BASE, v, s, "design.txt"))
               for v in VERSIONS for s in ("test", "train")}
    out = []
    for lo, hi in ((0, 128), (128, 256), (256, NTRAIN)):
        for v in VERSIONS:
            if lo == 0:
                out += [(v, "test", c, m, p) for c, m, p, _ in designs[(v, "test")]]
            out += [(v, "train", c, m, p) for c, m, p, _ in designs[(v, "train")] if lo <= c < hi]
    return out


def finished(folder):
    return all(os.path.exists(os.path.join(folder, f"snapshot_TestSim_z{z:.3f}", f"hybridbias_cv_z{z:.3f}.txt"))
               for z in REDSHIFTS)


def run_job(v, s, c, model, p):
    gravity = {"gravity_model": "GR"} if model == "GR" else {
        "gravity_model": "mu", "gravity_model_mu_parametrization": "powerlaw",
        "gravity_model_mu_powerlaw_params": [p["A"], p["n"]]}
    params = {**LOWRES, **rp.cosmology_wide(p), **gravity, "ic_type_of_input": "powerspectrum",
              "ic_input_filename": input_file(v, s, c), "ic_random_seed": rp.SEED, "ic_fix_amplitude": True,
              "ic_reverse_phases": False, "output_redshifts": REDSHIFTS, "timestep_nsteps": [30]}
    job = f"{NAME}/{v}/{s}/c{c:03d}/{model}"
    folder = runs.run(job, ntasks=TASKS, **params)
    if not finished(folder) and "exceeds allocated particle capacity" in open(os.path.join(folder, "log.txt")).read():
        folder = runs.run(job, ntasks=TASKS, **params, particle_allocation_factor=1.5)
    return folder


def worker(stop):
    for v, s, c, model, p in jobs():
        if time.time() > stop or os.path.exists(os.path.join(BASE, "STOP")):  # STOP: the disk guard of overnight.py
            return
        while rp.other_users():
            if time.time() > stop:
                return
            time.sleep(60)
        folder = os.path.join(BASE, v, s, f"c{c:03d}", model)
        if finished(folder) or not rp.claim(folder):
            continue
        start = time.time()
        ok = finished(run_job(v, s, c, model, p))
        with open(os.path.join(BASE, "progress.txt"), "a") as f:
            f.write(f"{time.strftime('%F %T')} {v}/{s}/c{c:03d}/{model} {time.time() - start:.0f} s "
                    f"{'ok' if ok else 'FAILED'} {os.uname().nodename}\n")


def deadline(hhmm):
    now = datetime.datetime.now()
    d = now.replace(hour=int(hhmm[:2]), minute=int(hhmm[3:]), second=0, microsecond=0)
    return d if d > now else d + datetime.timedelta(days=1)


if __name__ == "__main__":
    if "--design-only" in sys.argv:
        write_designs()
        sys.exit()
    os.environ["I_MPI_PIN"] = "off"  # several runs share the node
    os.environ["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 128) // (JOBS_PER_NODE * TASKS)))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    stop = deadline(args[0] if args else "07:45").timestamp()
    print(time.strftime("%F %T"), os.uname().nodename, f"{JOBS_PER_NODE} workers x {TASKS} tasks; no new jobs after",
          time.ctime(stop), flush=True)
    with ThreadPoolExecutor(JOBS_PER_NODE) as pool:
        futures = [pool.submit(worker, stop) for _ in range(JOBS_PER_NODE)]
    for f in futures:
        f.result()  # raise a worker's exception here instead of losing it
