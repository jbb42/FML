#!/usr/bin/env python3
"""How many cosmologies N does production need? An emulator test on real, but cheap, low-resolution simulations.

Same pipeline as production (run_production.py: binary, seed 1001, fixed amplitude, prior, nested Latin hypercube with
GR + 3 mu per cosmology, Zel'dovich control variate, z = 0), at low resolution: 256^3 particles in 512 Mpc/h, force
mesh 512^3, bias spectra on 256^3 (the same 2 Mpc/h bias cell as production, so R = 1 Mpc/h and kcut 1 mean the same),
30 steps. Independent designs (own random seeds) for the training sets N = 25, 50, 100, 200, 300 and a test set of
TEST_N cosmologies; the emulator (scripts/emulator_lowres.py) is trained on each and checked on the test set.

Several jobs run at once on a node (JOBS_PER_NODE, Intel MPI pinning off, threads shared out). Jobs in order: test set,
then N = 25, 50, ... (so a partial night still gives the small N); within a set by cosmology, GR first. Nodes claim jobs
with .claim files. No job starts after the deadline, and a node stops taking jobs when another user is active there.

    python3 scripts/run_lowres_emulator.py --design-only        (rastaban: designs + CLASS inputs)
    python3 scripts/run_lowres_emulator.py [HH:MM]              (on each compute node; one driver starts JOBS_PER_NODE workers)
    python3 scripts/run_lowres_emulator.py --time                (one GR run, for timing)
Results in results/lowres_emu/<set>/c<i>/<model>/; progress in results/lowres_emu/progress.txt.
"""
import datetime
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import run_production as rp
import runs
from run_production import other_users
from scan_planck import PLANCK

NAME = "lowres_emu"
BASE = os.path.join(runs.ROOT, "results", NAME)
LOWRES = dict(simulation_boxsize=512.0, particle_Npart_1D=256, force_nmesh=512, pofk_nmesh=256, hybridbias_nmesh=256)
SETS = [("test", 50, 7001), ("N25", 25, 7025), ("N50", 50, 7050), ("N100", 100, 7100), ("N200", 200, 7200),
        ("N300", 300, 7300)]
JOBS_PER_NODE, TASKS = 8, 16
rp.REDSHIFTS = [0.0]


def deadline(hhmm):
    now = datetime.datetime.now()
    d = now.replace(hour=int(hhmm[:2]), minute=int(hhmm[3:]), second=0, microsecond=0)
    return d if d > now else d + datetime.timedelta(days=1)


def input_file(s, c):
    return os.path.join(BASE, s, "input", f"pofk_c{c:03d}.txt")


def write_inputs(args):
    s, row = args
    cosmo = {**PLANCK, "cosmology_OmegaCDM": row[2], "cosmology_w0": row[3], "cosmology_wa": row[4]}
    runs.write_input_power({**runs.PROJECT, **LOWRES, **cosmo}, input_file(s, row[0]))


def run_job(s, row):
    c, model, oc, w0, wa, A, n, _ = row
    cosmo = {**PLANCK, "cosmology_OmegaCDM": oc, "cosmology_w0": w0, "cosmology_wa": wa}
    gravity = {"gravity_model": "GR"} if model == "GR" else {
        "gravity_model": "mu", "gravity_model_mu_parametrization": "powerlaw", "gravity_model_mu_powerlaw_params": [A, n]}
    params = {**LOWRES, **cosmo, **gravity, "ic_type_of_input": "powerspectrum", "ic_input_filename": input_file(s, c),
              "ic_random_seed": rp.SEED, "ic_fix_amplitude": True, "ic_reverse_phases": False,
              "output_redshifts": [0.0], "timestep_nsteps": [30]}
    job = f"{NAME}/{s}/c{c:03d}/{model}"
    folder = runs.run(job, ntasks=TASKS, **params)
    if not rp.finished(folder) and "exceeds allocated particle capacity" in open(os.path.join(folder, "log.txt")).read():
        folder = runs.run(job, ntasks=TASKS, **params, particle_allocation_factor=1.5)
    return folder


def jobs(only=None):
    return [(s, row) for s, _, _ in SETS if only is None or s in only
            for row in rp.read_design(os.path.join(BASE, s, "design.txt"))]


def worker(stop, only=None):
    for s, row in jobs(only):
        if time.time() > stop:
            return
        while other_users():
            if time.time() > stop:
                return
            print(time.strftime("%F %T"), "other users active:", other_users(), "- waiting 30s", flush=True)
            time.sleep(30)
        folder = os.path.join(BASE, s, f"c{row[0]:03d}", row[1])
        if rp.finished(folder) or not rp.claim(folder):
            continue
        start = time.time()
        ok = rp.finished(run_job(s, row))
        with open(os.path.join(BASE, "progress.txt"), "a") as f:
            f.write(f"{time.strftime('%F %T')} {s}/c{row[0]:03d}/{row[1]} {time.time() - start:.0f} s "
                    f"{'ok' if ok else 'FAILED'} {os.uname().nodename}\n")


if __name__ == "__main__":
    # Several runs share a node: no pinning (it would put them on the same cores), threads shared out
    os.environ["I_MPI_PIN"] = "off"
    os.environ["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 128) // (JOBS_PER_NODE * TASKS)))
    if "--design-only" in sys.argv:
        from multiprocessing import Pool
        todo = []
        for s, N, seed in SETS:
            path = os.path.join(BASE, s, "design.txt")
            if not os.path.exists(path):
                rows = rp.make_design(N, np.random.default_rng(seed))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w") as f:
                    f.write(f"# lowres emulator test, set {s}: {N} cosmologies x (GR + {rp.M} mu), design seed {seed}\n"
                            "# cosmology model Omega_cdm w0 wa A n mu0_equiv\n")
                    for r in rows:
                        f.write(f"{r[0]:4d} {r[1]:4s} {r[2]:9.6f} {r[3]:9.6f} {r[4]:9.6f} {r[5]:9.6f} {r[6]:8.6f} "
                                f"{r[7]:9.6f}\n")
                print("Wrote", path, flush=True)
            todo += [(s, r) for r in rp.read_design(path) if r[1] == "GR"]
        with Pool(20) as pool:
            pool.map(write_inputs, todo)
        sys.exit()
    if "--time" in sys.argv:
        s, row = jobs()[0]
        t = time.time()
        folder = runs.run(f"{NAME}/timing/GR", ntasks=TASKS, **{**LOWRES, **PLANCK, "ic_type_of_input": "powerspectrum",
                          "ic_input_filename": input_file(s, row[0]), "ic_random_seed": rp.SEED,
                          "ic_fix_amplitude": True, "ic_reverse_phases": False, "output_redshifts": [0.0],
                          "timestep_nsteps": [30], "cosmology_OmegaCDM": row[2], "cosmology_w0": row[3],
                          "cosmology_wa": row[4], "gravity_model": "GR"})
        print(f"timing: {time.time() - t:.0f} s, finished: {rp.finished(folder)}")
        sys.exit()
    only = next((set(a.split("=", 1)[1].split(",")) for a in sys.argv[1:] if a.startswith("--sets=")), None)
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    stop = deadline(args[0] if args else "08:40").timestamp()
    print(time.strftime("%F %T"), os.uname().nodename, f"{JOBS_PER_NODE} workers x {TASKS} tasks x "
          f"{os.environ['OMP_NUM_THREADS']} threads; sets={sorted(only) if only else 'all'}; no new jobs after",
          time.ctime(stop), flush=True)
    with ThreadPoolExecutor(JOBS_PER_NODE) as pool:
        for i in range(JOBS_PER_NODE):
            pool.submit(worker, stop, only)
            time.sleep(2)
