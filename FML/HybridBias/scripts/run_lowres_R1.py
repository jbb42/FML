#!/usr/bin/env python3
"""Tests of the proposed production prior (design_lhs.parameters_v2: rectangular in all 9 parameters; w0 [-1.3, -0.4],
wa [-1.9, 0.25], n [1, 4], A [-0.5, 0.5]), 2026-11-24:

1. low-res emulator test, as run_lowres_wide.py (256^3 in 512 Mpc/h, z = 0, control variate): version R1, training
   design of 64 extended by doubling to 512, test set of 100; analysed by emulator_lowres_R1.py.
2. production-resolution stress test at the extreme corners (results/extremes_R1, as run_production.py): does every
   run finish (particle buffers, CLASS, time stepping) where clustering and mu are strongest or weakest?

    python3 scripts/run_lowres_R1.py --design-only          (rastaban)
    python3 scripts/run_lowres_R1.py lowres 256             (compute node: low-res jobs, test set + training c < 256)
    python3 scripts/run_lowres_R1.py extremes               (compute node: one extreme run at a time)
    python3 scripts/run_lowres_R1.py lowres 512
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np

import design_lhs as dl
import run_lowres_wide as rlw
import run_production as rp
import runs

V = "R1"
NTRAIN, NTEST = 1024, 100  # 512 first (afternoon), extended to 1024 overnight (write_extension)
VZ, ZS = "R1z", [1.5, 1.0, 0.5, 0.0]  # the test set and the first 256 training points at 4 redshifts
KEEP = ("hybridbias", "pofk_", "log.txt", "parameterfile.lua")  # files kept per low-res run (the rest is regenerable)
STOP = os.path.join(rlw.BASE, "STOP_R1")  # written by night_R1.py (disk guard)
EXTREMES = os.path.join(runs.ROOT, "results", "extremes_R1")
# The extreme corners (all at their limits; Planck where not given): cosmology, mu
_BASE = {"Omega_b": 0.0493, "h": 0.6736, "n_s": 0.9649, "w0": -1.0, "wa": 0.0}
CORNERS = [
    ("most clustering", {**_BASE, "Omega_cold": 0.40, "sigma8": 0.90, "h": 0.6, "n_s": 1.01}, (0.5, 1.0)),
    ("least clustering", {**_BASE, "Omega_cold": 0.23, "sigma8": 0.73, "h": 0.8, "n_s": 0.92}, (-0.5, 1.0)),
    ("phantom w0wa", {**_BASE, "Omega_cold": 0.40, "sigma8": 0.90, "w0": -1.3, "wa": -1.9}, (0.5, 1.0)),
    ("early dark energy edge", {**_BASE, "Omega_cold": 0.40, "sigma8": 0.90, "w0": -0.4, "wa": 0.25}, (0.5, 1.0)),
]
dl.parameters = dl.parameters_v2  # in this process (and its forks) the design uses the proposed prior
rlw.VERSIONS[V] = ()


def write_design():
    os.environ["OMP_NUM_THREADS"] = "1"
    seed = 9500
    u = dl.lhs(64, 9, seed)
    while len(u) < NTRAIN:
        u = dl.extend(u, 2, seed + len(u))
    for s, us in (("train", u), ("test", dl.lhs(NTEST, 9, seed + 1))):
        path = os.path.join(rlw.BASE, V, s, "design.txt")
        if os.path.exists(path):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with Pool(40) as pool:
            ps = pool.map(rlw.lowres_point, [(V, s, c, us[c]) for c in range(len(us))])
        with open(path + ".tmp", "w") as f:
            f.write(f"# lowres_wide {V} {s}: {len(us)} cosmologies (GR + mu0), proposed prior design_lhs.parameters_v2 "
                    f"(dimensions {dl.dimensions_v2()}); seed {seed}; train = 64 extended by doubling\n"
                    "# cosmology model " + " ".join(rp.COLUMNS) + " | unit-cube coordinates\n")
            for c, p in enumerate(ps):
                coords = " ".join(f"{x:.10f}" for x in us[c])
                for model in ("GR", "mu0"):
                    vals = {**p, "A": 0.0, "n": 0.0, "mu0_equiv": 0.0} if model == "GR" else p
                    f.write(f"{c:4d} {model:4s} " + " ".join(f"{vals[q]:.6g}" for q in rp.COLUMNS) + f" | {coords}\n")
        os.rename(path + ".tmp", path)
        print("Wrote", path, flush=True)
    # the extremes: A_s for sigma8 and the CLASS input, as run_production.point
    os.makedirs(EXTREMES, exist_ok=True)
    with open(os.path.join(EXTREMES, "design.txt"), "w") as f:
        f.write("# extreme corners of the proposed prior at production resolution\n# cosmology model " +
                " ".join(rp.COLUMNS) + " | name\n")
        for c, (name, cosmo, (A, n)) in enumerate(CORNERS):
            p = {**cosmo, "Omega_cdm": cosmo["Omega_cold"] - cosmo["Omega_b"]}
            trial = rp.input_file(EXTREMES, c).removesuffix(".txt") + "_trial.txt"
            runs.write_input_power({**runs.PROJECT, **rp.cosmology_wide({**p, "A_s": rp.PLANCK["cosmology_As"]})}, trial)
            p["A_s"] = float(f"{rp.PLANCK['cosmology_As'] * (p['sigma8'] / rp.sigma8_of_file(trial)) ** 2:.6g}")
            runs.write_input_power({**runs.PROJECT, **rp.cosmology_wide(p)}, rp.input_file(EXTREMES, c))
            for model, (a, nn) in (("GR", (0.0, 0.0)), ("mu0", (A, n))):
                vals = {**p, "A": a, "n": nn, "mu0_equiv": dl.mu0_equiv(a, nn) if a else 0.0}
                f.write(f"{c:4d} {model:4s} " + " ".join(f"{vals[q]:.6g}" for q in rp.COLUMNS) + f" | {name}\n")
    print(open(os.path.join(EXTREMES, "design.txt")).read())


def write_extension():
    """Extend the training design of R1 from 512 to 1024 (the first 512 rows unchanged) and set up R1z."""
    os.environ["OMP_NUM_THREADS"] = "1"
    path = os.path.join(rlw.BASE, V, "train", "design.txt")
    rows = rp.read_design_wide(path)
    u = np.array([r[3] for r in rows if r[1] == "GR"])
    if len(u) == 512:
        u2 = dl.extend(u, 2, 9500 + 512)
        assert np.allclose(u2[:512], u) and dl.is_latin_hypercube(u2)
        with Pool(40) as pool:
            ps = pool.map(rlw.lowres_point, [(V, "train", c, u2[c]) for c in range(512, 1024)])
        lines = open(path).read().splitlines()
        lines[0] = lines[0].replace("512 cosmologies", "1024 cosmologies").replace("doubling", "doubling to 1024")
        for c, p in zip(range(512, 1024), ps):
            coords = " ".join(f"{x:.10f}" for x in u2[c])
            for model in ("GR", "mu0"):
                vals = {**p, "A": 0.0, "n": 0.0, "mu0_equiv": 0.0} if model == "GR" else p
                lines.append(f"{c:4d} {model:4s} " + " ".join(f"{vals[q]:.6g}" for q in rp.COLUMNS) + f" | {coords}")
        open(path + ".tmp", "w").write("\n".join(lines) + "\n")
        os.rename(path + ".tmp", path)
        print("Extended", path, "to 1024", flush=True)
    for s, nmax in (("test", NTEST), ("train", 256)):  # R1z: same cosmologies and inputs, 4 redshifts
        folder = os.path.join(rlw.BASE, VZ, s)
        os.makedirs(folder, exist_ok=True)
        if not os.path.exists(os.path.join(folder, "input")):
            os.symlink(os.path.join("..", "..", V, s, "input"), os.path.join(folder, "input"))
        src = open(os.path.join(rlw.BASE, V, s, "design.txt")).read().splitlines()
        keep = [l for l in src if l.startswith("#") or int(l.split()[0]) < nmax]
        keep[0] = keep[0] + f" | R1z: the first {nmax}, redshifts {ZS}"
        open(os.path.join(folder, "design.txt"), "w").write("\n".join(keep) + "\n")
    print("Wrote the R1z designs", flush=True)


def lowres_jobs(nmax, v=V):
    designs = {s: rp.read_design_wide(os.path.join(rlw.BASE, v, s, "design.txt")) for s in ("test", "train")}
    out = [(v, "test", c, m, p) for c, m, p, _ in designs["test"]]
    for lo, hi in ((0, 128), (128, 256), (256, 512), (512, 1024)):
        if lo < nmax:
            out += [(v, "train", c, m, p) for c, m, p, _ in designs["train"] if lo <= c < hi]
    return out


def run_job_z(v, s, c, model, p):
    """As run_lowres_wide.run_job, at the redshifts ZS."""
    gravity = {"gravity_model": "GR"} if model == "GR" else {
        "gravity_model": "mu", "gravity_model_mu_parametrization": "powerlaw",
        "gravity_model_mu_powerlaw_params": [p["A"], p["n"]]}
    params = {**rlw.LOWRES, **rp.cosmology_wide(p), **gravity, "ic_type_of_input": "powerspectrum",
              "ic_input_filename": rlw.input_file(v, s, c), "ic_random_seed": rp.SEED, "ic_fix_amplitude": True,
              "ic_reverse_phases": False, "output_redshifts": ZS, "timestep_nsteps": runs.steps_per_interval(30, ZS)}
    job = f"{rlw.NAME}/{v}/{s}/c{c:03d}/{model}"
    folder = runs.run(job, ntasks=rlw.TASKS, **params)
    if not rlw.finished(folder) and "exceeds allocated particle capacity" in open(os.path.join(folder, "log.txt")).read():
        folder = runs.run(job, ntasks=rlw.TASKS, **params, particle_allocation_factor=1.5)
    return folder


def slim(folder):
    """Remove the regenerable tables of a finished low-res run (gravity model and cosmology tables, ~60%)."""
    for f in os.listdir(folder):
        if os.path.isfile(os.path.join(folder, f)) and not f.startswith(KEEP) and not f.startswith("."):
            os.remove(os.path.join(folder, f))


def lowres_worker(nmax, v=V):
    for v, s, c, model, p in lowres_jobs(nmax, v):
        if os.path.exists(STOP):
            return
        while rp.other_users():
            time.sleep(60)
        folder = os.path.join(rlw.BASE, v, s, f"c{c:03d}", model)
        if rlw.finished(folder) or not rp.claim(folder):
            continue
        start = time.time()
        ok = rlw.finished(run_job_z(v, s, c, model, p) if v == VZ else rlw.run_job(v, s, c, model, p))
        if ok:
            slim(folder)
        with open(os.path.join(rlw.BASE, "progress_R1.txt"), "a") as f:
            f.write(f"{time.strftime('%F %T')} {v}/{s}/c{c:03d}/{model} {time.time() - start:.0f} s "
                    f"{'ok' if ok else 'FAILED'} {os.uname().nodename}\n")


def extremes():
    rows = []
    for line in open(os.path.join(EXTREMES, "design.txt")):
        if line.startswith("#"):
            continue
        r = line.split("|")[0].split()
        rows.append((int(r[0]), r[1], dict(zip(rp.COLUMNS, map(float, r[2:])))))
    for c, model, p in rows:
        folder = os.path.join(EXTREMES, f"c{c:03d}", model)
        if rp.finished(folder) or not rp.claim(folder):
            continue
        while rp.other_users():
            time.sleep(60)
        start = time.time()
        ok = rp.run_job_wide("extremes_R1", EXTREMES, c, model, p)
        with open(os.path.join(EXTREMES, "progress.txt"), "a") as f:
            f.write(f"{time.strftime('%F %T')} c{c:03d}/{model} {time.time() - start:.0f} s "
                    f"{'ok' if ok else 'FAILED'} {os.uname().nodename}\n")


if __name__ == "__main__":
    if "--design-only" in sys.argv:
        write_design()
    elif "--extension" in sys.argv:
        write_extension()
    elif sys.argv[1] in ("lowres", "lowres_z"):
        v = VZ if sys.argv[1] == "lowres_z" else V
        if v == VZ:
            rlw.REDSHIFTS[:] = ZS  # rlw.finished checks these
        nmax = int(sys.argv[2])
        os.environ["I_MPI_PIN"] = "off"
        os.environ["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 128) // (rlw.JOBS_PER_NODE * rlw.TASKS)))
        with ThreadPoolExecutor(rlw.JOBS_PER_NODE) as pool:
            futures = [pool.submit(lowres_worker, nmax, v) for _ in range(rlw.JOBS_PER_NODE)]
        for f in futures:
            f.result()
    elif sys.argv[1] == "extremes":
        extremes()
