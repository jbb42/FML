#!/usr/bin/env python3
"""Can h, n_s, Omega_b and A_s stay fixed at Planck over the wide prior (BACCO ranges, run_production.BACCO_FIXED)?
The same direct test as run_fixing_test.py (no emulator), but with the shifts as large as that prior allows: 6 random
cosmologies from the production design (run_production.make_design with another seed: Omega_cdm, w0, wa and one mu
model each), every one run twice:
  planck:  h, n_s, Omega_b, A_s at Planck 2018 (what production would do)
  shifted: h, n_s, Omega_b and sigma8 at a corner of the BACCO box (a different random corner per cosmology, so the
           worst case of each parameter is reached; A_s from sigma8 of the linear CDM + baryon P(k) at z = 0)
Omega_cdm, w0, wa and the mu model stay the same. The difference of D = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR) between
the two versions is the error of fixing the four parameters at that point, with all interactions. Same seed
everywhere; no control-variate prediction (not needed for a difference at the same seed: the simulation spectra are the
same with and without it). 24 runs in results/fixing_test_wide/c<i>/<planck|shifted>/<model>/, analysed by
analyze_fixing_test_wide.py.

    python3 scripts/run_fixing_test_wide.py --design-only     (on a machine with scipy, once: also runs CLASS)
    python3 scripts/run_fixing_test_wide.py                   (on the compute nodes; several at once share the queue)
"""
import itertools
import os
import sys
import time

import numpy as np

import run_production as rp
import runs
from scan_planck import PLANCK

NAME = "fixing_test_wide"
BASE = os.path.join(runs.ROOT, "results", NAME)
DESIGN = os.path.join(BASE, "design.txt")
DESIGN_S8 = os.path.join(BASE, "design_s8only.txt")
DESIGN_SINGLE = os.path.join(BASE, "design_single.txt")
DESIGN_NOISE = os.path.join(BASE, "design_noise.txt")
NOISE_COSMOLOGIES, NOISE_SEEDS = (0, 1, 5), (1002, 1003)
INTERIOR_FIRST = 100  # cosmology numbers of the interior tests (design_interior_<X>.txt)
SINGLE = {"only_h": "cosmology_h", "only_ns": "cosmology_ns", "only_Ob": "cosmology_Omegab"}
NCOSMO = 6
REDSHIFTS = [1.5, 1.0, 0.0]
SHIFTED = ("cosmology_h", "cosmology_ns", "cosmology_Omegab")


def sigma8(pofk_file):
    """sigma8 of a linear P(k) file (k in h/Mpc, P in (Mpc/h)^3): top-hat of radius 8 Mpc/h."""
    k, P = np.loadtxt(pofk_file, unpack=True)
    x = 8.0 * k
    W = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
    lnk = np.log(k)
    return np.sqrt(np.trapz(k**3 * P * W**2 / (2.0 * np.pi**2), lnk))


def cosmology(oc, w0, wa, fixed):
    return {**PLANCK, "cosmology_OmegaCDM": oc, "cosmology_w0": w0, "cosmology_wa": wa, **fixed}


def input_file(c, version):
    return os.path.join(BASE, "input", f"pofk_c{c:03d}_{version}.txt")


def write_design():
    rng = np.random.default_rng(20261123)
    rows = rp.make_design(NCOSMO, rng)
    corners = list(itertools.product((0, 1), repeat=4))
    picked = [corners[i] for i in rng.choice(len(corners), NCOSMO, replace=False)]
    os.makedirs(os.path.join(BASE, "input"), exist_ok=True)
    lines = []
    for r in rows:
        c = r[0]  # rows come GR first in each cosmology, so the mu row reuses the GR row's shifted values
        corner = picked[c]
        fixed = {p: rp.BACCO_FIXED[p][corner[i]] for i, p in enumerate(SHIFTED)}
        s8_target = rp.BACCO_FIXED["sigma8"][corner[3]]
        if r[1] == "GR":  # CLASS: sigma8 at Planck A_s, then A_s rescaled to the target sigma8
            planck = cosmology(r[2], r[3], r[4], {})
            runs.write_input_power({**runs.PROJECT, **planck}, input_file(c, "planck"))
            trial = cosmology(r[2], r[3], r[4], fixed)
            trial_file = input_file(c, "shifted_trial")
            runs.write_input_power({**runs.PROJECT, **trial}, trial_file)
            As = float(f"{PLANCK['cosmology_As'] * (s8_target / sigma8(trial_file))**2:.6g}")
            shifted = {**fixed, "cosmology_As": As}
            runs.write_input_power({**runs.PROJECT, **cosmology(r[2], r[3], r[4], shifted)}, input_file(c, "shifted"))
            s8 = (sigma8(input_file(c, "planck")), sigma8(input_file(c, "shifted")))
        lines.append(f"{r[0]:4d} {r[1]:4s} {r[2]:9.6f} {r[3]:9.6f} {r[4]:9.6f} {r[5]:9.6f} {r[6]:8.6f} {r[7]:9.6f} "
                     f"{shifted['cosmology_h']:.4f} {shifted['cosmology_ns']:.4f} {shifted['cosmology_Omegab']:.4f} "
                     f"{shifted['cosmology_As']:.6g} {s8[0]:.4f} {s8[1]:.4f}")
    with open(DESIGN, "w") as f:
        f.write(f"# {NCOSMO} cosmologies (GR + {rp.M} mu) of the production prior (run_production.RANGE), each run with "
                f"h, n_s, Omega_b, A_s at Planck (h {PLANCK['cosmology_h']}, n_s {PLANCK['cosmology_ns']}, Omega_b "
                f"{PLANCK['cosmology_Omegab']}, A_s {PLANCK['cosmology_As']}) and shifted to a corner of the BACCO "
                f"box {rp.BACCO_FIXED}; redshifts {REDSHIFTS}; seed {rp.SEED}, fixed amplitude; {rp.class_version()}\n"
                "# cosmology model Omega_cdm w0 wa A n mu0_equiv | shifted: h n_s Omega_b A_s | sigma8 planck, "
                "shifted\n")
        f.write("\n".join(lines) + "\n")
    print(open(DESIGN).read())


def shifted_As(oc, w0, wa, fixed, s8_target, version, c):
    """A_s such that the cosmology (h, n_s, Omega_b from fixed, else Planck) has sigma8 = s8_target; writes its input."""
    trial_file = input_file(c, version + "_trial")
    runs.write_input_power({**runs.PROJECT, **cosmology(oc, w0, wa, fixed)}, trial_file)
    As = float(f"{PLANCK['cosmology_As'] * (s8_target / sigma8(trial_file))**2:.6g}")
    for f in (trial_file, trial_file.removesuffix(".txt") + "_class.ini"):
        os.remove(f)
    runs.write_input_power({**runs.PROJECT, **cosmology(oc, w0, wa, {**fixed, "cosmology_As": As})},
                           input_file(c, version))
    return As


def write_design_s8only():
    """Part 2: h, n_s, Omega_b at Planck but sigma8 at the corner value (version s8only), for the 6 cosmologies, and
    2 more cosmologies at the corners of (h, n_s, Omega_b) the first 6 miss (versions shifted and s8only). shifted
    vs s8only = the error of fixing h, n_s, Omega_b when sigma8 is varied."""
    lines = []
    for line in open(DESIGN):
        if line.startswith("#"):
            continue
        c, model, oc, w0, wa, A, n, mu0, h, ns, Ob, As, s8p, s8s = line.split()
        if model == "GR":
            As8 = shifted_As(float(oc), float(w0), float(wa), {}, float(s8s), "s8only", int(c))
        lines.append(f"{line.rstrip()} {As8:.6g}")
    rows = rp.make_design(2, np.random.default_rng(20261124))
    extra = [((0.6, 0.92, 0.06), 0.90), ((0.8, 1.01, 0.06), 0.73)]
    for r in rows:
        c = r[0] + NCOSMO
        (h, ns, Ob), s8t = extra[r[0]]
        fixed = dict(zip(SHIFTED, (h, ns, Ob)))
        if r[1] == "GR":
            As = shifted_As(r[2], r[3], r[4], fixed, s8t, "shifted", c)
            As8 = shifted_As(r[2], r[3], r[4], {}, s8t, "s8only", c)
            runs.write_input_power({**runs.PROJECT, **cosmology(r[2], r[3], r[4], {})}, input_file(c, "planck"))
            s8p = sigma8(input_file(c, "planck"))
        lines.append(f"{c:4d} {r[1]:4s} {r[2]:9.6f} {r[3]:9.6f} {r[4]:9.6f} {r[5]:9.6f} {r[6]:8.6f} {r[7]:9.6f} "
                     f"{h:.4f} {ns:.4f} {Ob:.4f} {As:.6g} {s8p:.4f} {s8t:.4f} {As8:.6g}")
    with open(DESIGN_S8, "w") as f:
        f.write("# Part 2 of the wide fixing test: as design.txt plus A_s of version s8only (h, n_s, Omega_b at Planck, "
                "sigma8 = the shifted sigma8); cosmologies 6, 7 added at the corners of (h, n_s, Omega_b) that 0-5 "
                "miss (no planck version run for them)\n"
                "# cosmology model Omega_cdm w0 wa A n mu0_equiv | shifted: h n_s Omega_b A_s | sigma8 planck, "
                "shifted | A_s s8only\n")
        f.write("\n".join(lines) + "\n")
    print(open(DESIGN_S8).read())


def write_design_single():
    """Part 3: one parameter at a time. For the 8 cosmologies of part 2, versions only_h, only_ns, only_Ob: that one
    parameter at its corner value, the other two at Planck, sigma8 at the corner value (A_s rescaled). only_X vs
    s8only = the effect of X alone; the sum of the three vs shifted vs s8only shows how much they interact."""
    lines = []
    for line in open(DESIGN_S8):
        if line.startswith("#"):
            continue
        c, model, oc, w0, wa, A, n, mu0, h, ns, Ob, As, s8p, s8s, As8 = line.split()
        corner = {"cosmology_h": float(h), "cosmology_ns": float(ns), "cosmology_Omegab": float(Ob)}
        if model == "GR":
            As_single = {v: shifted_As(float(oc), float(w0), float(wa), {p: corner[p]}, float(s8s), v, int(c))
                         for v, p in SINGLE.items()}
        lines.append(f"{line.rstrip()} " + " ".join(f"{As_single[v]:.6g}" for v in SINGLE))
    with open(DESIGN_SINGLE, "w") as f:
        f.write("# Part 3 of the wide fixing test: as design_s8only.txt plus A_s of the versions " + " ".join(SINGLE) +
                " (one parameter at its corner value, the others at Planck, sigma8 = the shifted sigma8)\n")
        f.write("\n".join(lines) + "\n")
    print(open(DESIGN_SINGLE).read())


def write_design_noise():
    """Part 4: the noise of one run in this test, for its decision: version s8only of cosmologies NOISE_COSMOLOGIES with
    the seeds NOISE_SEEDS (noise = mean |D_seed - D_1001| / sqrt(2), as plot_mu_cosmology.py)."""
    with open(DESIGN_NOISE, "w") as f:
        f.write(f"# Part 4: noise runs: version s8only of cosmologies {NOISE_COSMOLOGIES} with seeds {NOISE_SEEDS}\n")
        f.write(" ".join(map(str, NOISE_COSMOLOGIES)) + "\n")


def write_design_interior(param, n_cosmo=6, seed=20261125):
    """Part 5 (decided overnight for a borderline parameter X): n_cosmo new cosmologies of the production prior with X
    at a random value inside its BACCO range (not a corner) and sigma8 random in its range; versions s8only (X at
    Planck) and only_X. Shows the typical, not the worst-case, error of fixing X."""
    key = {"h": "cosmology_h", "ns": "cosmology_ns", "Ob": "cosmology_Omegab"}[param]
    rng = np.random.default_rng(seed + len(param))
    rows = rp.make_design(n_cosmo, rng)
    lo, hi = rp.BACCO_FIXED[key]
    s8lo, s8hi = rp.BACCO_FIXED["sigma8"]
    first = INTERIOR_FIRST + 10 * ["h", "ns", "Ob"].index(param)
    lines = []
    for r in rows:
        c = first + r[0]
        if r[1] == "GR":
            value, s8t = rng.uniform(lo, hi), rng.uniform(s8lo, s8hi)
            As_ref = shifted_As(r[2], r[3], r[4], {}, s8t, "s8only", c)
            As_x = shifted_As(r[2], r[3], r[4], {key: round(value, 6)}, s8t, f"only_{param}", c)
        lines.append(f"{c:4d} {r[1]:4s} {r[2]:9.6f} {r[3]:9.6f} {r[4]:9.6f} {r[5]:9.6f} {r[6]:8.6f} {r[7]:9.6f} "
                     f"{value:.6f} {s8t:.4f} {As_ref:.6g} {As_x:.6g}")
    path = os.path.join(BASE, f"design_interior_{param}.txt")
    with open(path, "w") as f:
        f.write(f"# Part 5: {param} at a random value inside {rp.BACCO_FIXED[key]}, sigma8 random; versions s8only and "
                f"only_{param}\n# cosmology model Omega_cdm w0 wa A n mu0_equiv {param} sigma8 A_s(s8only) "
                f"A_s(only_{param})\n")
        f.write("\n".join(lines) + "\n")
    print(open(path).read())


def jobs():
    out = []
    for line in open(DESIGN):
        if line.startswith("#"):
            continue
        c, model, oc, w0, wa, A, n, _, h, ns, Ob, As, _, _ = line.split()
        shifted = {"cosmology_h": float(h), "cosmology_ns": float(ns), "cosmology_Omegab": float(Ob),
                   "cosmology_As": float(As)}
        for version, fixed in (("planck", {}), ("shifted", shifted)):
            out.append((int(c), model, version, cosmology(float(oc), float(w0), float(wa), fixed), float(A), float(n)))
    if os.path.exists(DESIGN_S8):  # part 2
        for line in open(DESIGN_S8):
            if line.startswith("#"):
                continue
            c, model, oc, w0, wa, A, n, _, h, ns, Ob, As, _, _, As8 = line.split()
            shifted = {"cosmology_h": float(h), "cosmology_ns": float(ns), "cosmology_Omegab": float(Ob),
                       "cosmology_As": float(As)}
            versions = [("s8only", {"cosmology_As": float(As8)})]
            if int(c) >= NCOSMO:
                versions.insert(0, ("shifted", shifted))
            for version, fixed in versions:
                out.append((int(c), model, version, cosmology(float(oc), float(w0), float(wa), fixed), float(A),
                            float(n)))
    if os.path.exists(DESIGN_SINGLE):  # part 3
        for line in open(DESIGN_SINGLE):
            if line.startswith("#"):
                continue
            c, model, oc, w0, wa, A, n, _, h, ns, Ob, As, _, _, As8, *As_single = line.split()
            corner = {"cosmology_h": float(h), "cosmology_ns": float(ns), "cosmology_Omegab": float(Ob)}
            for (version, p), a in zip(SINGLE.items(), As_single):
                fixed = {p: corner[p], "cosmology_As": float(a)}
                out.append((int(c), model, version, cosmology(float(oc), float(w0), float(wa), fixed), float(A),
                            float(n)))
    if os.path.exists(DESIGN_NOISE):  # part 4
        cs = [int(x) for x in open(DESIGN_NOISE).read().split("\n")[1].split()]
        s8 = [j for j in out if j[2] == "s8only" and j[0] in cs]
        for seed in NOISE_SEEDS:
            out += [(c, model, f"s8only_s{seed}", cosmo, A, n) for c, model, _, cosmo, A, n in s8]
    for param, key in (("h", "cosmology_h"), ("ns", "cosmology_ns"), ("Ob", "cosmology_Omegab")):  # part 5
        path = os.path.join(BASE, f"design_interior_{param}.txt")
        if not os.path.exists(path):
            continue
        for line in open(path):
            if line.startswith("#"):
                continue
            c, model, oc, w0, wa, A, n, _, value, _, As_ref, As_x = line.split()
            for version, fixed in (("s8only", {"cosmology_As": float(As_ref)}),
                                   (f"only_{param}", {key: round(float(value), 6), "cosmology_As": float(As_x)})):
                out.append((int(c), model, version, cosmology(float(oc), float(w0), float(wa), fixed), float(A),
                            float(n)))
    return out


def finished(folder):
    return all(os.path.exists(os.path.join(folder, f"snapshot_TestSim_z{z:.3f}", f"hybridbias_z{z:.3f}.txt"))
               for z in REDSHIFTS)


def run_job(job):
    c, model, version, cosmo, A, n = job
    gravity = {"gravity_model": "GR"} if model == "GR" else {
        "gravity_model": "mu", "gravity_model_mu_parametrization": "powerlaw", "gravity_model_mu_powerlaw_params": [A, n]}
    # version "<base>_s<seed>": the input of <base> with another seed (the noise runs)
    base_version, seed = (version.rsplit("_s", 1)[0], int(version.rsplit("_s", 1)[1])) if "_s1" in version \
        else (version, rp.SEED)
    params = {**cosmo, **gravity, "ic_type_of_input": "powerspectrum", "ic_input_filename": input_file(c, base_version),
              "ic_random_seed": seed, "ic_fix_amplitude": True, "ic_reverse_phases": False,
              "output_redshifts": REDSHIFTS, "timestep_nsteps": runs.steps_per_interval(30, REDSHIFTS),
              "hybridbias_zeldovich": False, "hybridbias_zeldovich_field": False}
    job_name = f"{NAME}/c{c:03d}/{version}/{model}"
    folder = runs.run(job_name, ntasks=64, **params)
    if not finished(folder) and "exceeds allocated particle capacity" in open(os.path.join(folder, "log.txt")).read():
        print(time.strftime("%T"), job_name, "overfilled a particle buffer: rerun with particle_allocation_factor 1.5")
        folder = runs.run(job_name, ntasks=64, **params, particle_allocation_factor=1.5)
    return finished(folder)


if __name__ == "__main__":
    if "--design-only" in sys.argv:
        write_design()
        sys.exit()
    if "--design-noise" in sys.argv:
        write_design_noise()
        sys.exit()
    if "--design-interior" in sys.argv:
        write_design_interior(sys.argv[sys.argv.index("--design-interior") + 1])
        sys.exit()
    if "--design-single" in sys.argv:
        write_design_single()
        sys.exit()
    if "--design-s8only" in sys.argv:
        write_design_s8only()
        sys.exit()
    for job in jobs():
        folder = os.path.join(BASE, f"c{job[0]:03d}", job[2], job[1])
        if finished(folder):
            continue
        while rp.other_users():
            print(time.strftime("%T"), "other users active:", rp.other_users(), "- waiting 10 min", flush=True)
            time.sleep(600)
        if not rp.claim(folder):
            continue
        start = time.time()
        ok = run_job(job)
        with open(os.path.join(BASE, "progress.txt"), "a") as f:
            f.write(f"{time.strftime('%F %T')} c{job[0]:03d}/{job[2]}/{job[1]} {time.time() - start:.0f} s "
                    f"{'ok' if ok else 'FAILED'} {os.uname().nodename}\n")
