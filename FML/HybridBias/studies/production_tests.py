#!/usr/bin/env python3
"""Last tests before production (night 2026-11-25/26), at production resolution and on the production redshifts
(production.py REDSHIFTS, linear in a). Runs in results/production_tests/<test>/; one analysis writes summary.txt there.

1. pilot: the first cosmology of the production design (GR + mu) with the halo finder on (FoF, linking length 0.2, at
   least 20 particles; catalogue and mass function at every output). What do halos cost in time and disk, and does
   the new redshift grid run end to end?
2. noise: two production cosmologies with seeds 1001 (normal and reversed phase), 1002 and 1003. The noise of one run
   in D with the control variate (the earlier estimate, studies/fixing.py, had none), and how much a phase-paired
   average would reduce it.
3. resolution: the first 8 test cosmologies of the low-res R1 set (studies/emulator_lowres.py) at production
   resolution: D at production resolution minus D at low resolution (R1z test: z = 1.5, 0.5, 0), against the low-res
   emulator errors. Do the low-res conclusions carry over, and could low-res runs add training data?
4. test set (results/production_test): cosmologies drawn at random (uniform, not a hypercube) over the production
   prior, on the production settings: the independent test set of the production emulator. The first TEST_N here;
   more later by raising TEST_N (the same random sequence, so the first points stay).

    python3 studies/production_tests.py design      (rastaban: designs and CLASS inputs)
    python3 studies/production_tests.py run [HH:MM] (each compute node; no new run after HH:MM, default 07:00)
    python3 studies/production_tests.py status
    python3 studies/production_tests.py analyse     (-> results/production_tests/summary.txt)
"""
import os
import re
import sys

import numpy as np

HB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(HB, "core"))
sys.path.insert(0, HB)
import design  # noqa: E402
import emulator  # noqa: E402
import runs  # noqa: E402
from production import DESIGN_SEED, REDSHIFTS  # noqa: E402

BASE = os.path.join(runs.ROOT, "results", "production_tests")
FOF = {"fof": True, "fof_nmin_per_halo": 20, "fof_linking_length": 0.2}
VARIANTS = [("s1001", 1001, False), ("s1001r", 1001, True), ("s1002", 1002, False), ("s1003", 1003, False)]
LOWRES_TEST = os.path.join(runs.ROOT, "results", "lowres_wide", "R1", "test")
TEST_SET, TEST_N, TEST_SEED = os.path.join(runs.ROOT, "results", "production_test"), 16, 20261126


def write_designs():
    u = design.lhs(128, 9, DESIGN_SEED)  # the production design of production.py (its first points)
    for test, us in (("pilot", u[:1]), ("noise", u[:2])):
        if not os.path.exists(os.path.join(BASE, test, "design.txt")):
            design.write_design(os.path.join(BASE, test), [(design.parameters(x), x) for x in us],
                                f"{test}: the first {len(us)} points of the production design (seed {DESIGN_SEED})")
    if not os.path.exists(os.path.join(BASE, "resolution", "design.txt")):
        rows = [(p, x) for c, m, p, x in design.read_design(LOWRES_TEST) if m == "mu0" and c < 8]
        design.write_design(os.path.join(BASE, "resolution"), rows, "resolution: R1 low-res test cosmologies 0-7")
    u = np.random.default_rng(TEST_SEED).random((TEST_N, 9))
    done = len({c for c, *_ in design.read_design(TEST_SET)}) if os.path.exists(os.path.join(TEST_SET, "design.txt")) else 0
    if done < TEST_N:
        design.write_design(TEST_SET, [(design.parameters(x), x) for x in u[done:]],
                            f"production test set: uniform random points of the production prior, seed {TEST_SEED}",
                            first=done)


def jobs():
    out = [(n, t, {**p, **FOF}) for n, t, p in design.jobs(os.path.join(BASE, "pilot"), REDSHIFTS)]
    for variant, seed, reverse in VARIANTS:
        out += [(n.replace("/c", f"/{variant}/c"), t, {**p, "ic_reverse_phases": reverse})
                for n, t, p in design.jobs(os.path.join(BASE, "noise"), REDSHIFTS, seed=seed)]
    return out + design.jobs(os.path.join(BASE, "resolution"), REDSHIFTS) + design.jobs(TEST_SET, REDSHIFTS)


def D(folder, c, z):
    (k, g), (_, m) = (emulator.load(os.path.join(folder, f"c{c:03d}", model), z) for model in ("GR", "mu0"))
    sel = (k > emulator.KMIN) & (k <= emulator.KMAX)
    return k[sel], emulator.change(g, m)[:, sel]


def worst(dD, K):
    """The largest |dD| in % over the main four spectra in each k range."""
    return [100 * np.abs(dD[emulator.MAIN][:, (K > lo) & (K <= hi)]).max() for lo, hi in emulator.RANGES]


def analyse():
    out = ["Production tests (studies/production_tests.py); errors: largest |dD| over the main four spectra in each k "
           "range " + ", ".join(f"{lo:g}-{hi:g}" for lo, hi in emulator.RANGES) + ", % of sqrt(P_ii P_jj)", ""]
    # 1. pilot: time per part (task 0) and disk
    out.append("1. pilot (FoF on): time of each part in min, halo files")
    for model in ("GR", "mu0"):
        f = os.path.join(BASE, "pilot", "c000", model)
        if not os.path.exists(os.path.join(f, "log.txt")):
            out.append(f"   {model}: not run")
            continue
        log = open(os.path.join(f, "log.txt")).read()
        t = dict((name.strip(), float(s) / 60) for name, s in re.findall(r"Total elapsed time for \[(.*?)\]:\s*([\d.]+)", log))
        halos = [os.path.join(d, x) for d, _, xs in os.walk(f) for x in xs if x.startswith(("halos", "massfunc"))]
        size = sum(os.path.getsize(h) for h in halos) / 1e6
        out.append(f"   {model}: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(t.items(), key=lambda x: -x[1])[:6])
                   + f"; halo files {len(halos)}, {size:.0f} MB")
    # 2. noise of one run (with the control variate) and of a phase pair
    out += ["", "2. noise of D (control variate): one run = std over seeds 1001-1003; pair = (normal + reversed) / 2 "
            "against the other seeds"]
    for z in (0.0, 1.5):
        for c in (0, 1):
            try:
                Ds = {v: D(os.path.join(BASE, "noise", v), c, z) for v, _, _ in VARIANTS}
            except TypeError:
                out.append(f"   z = {z:g}, c{c}: not finished")
                continue
            K = Ds["s1001"][0]
            seeds = np.array([Ds[v][1] for v in ("s1001", "s1002", "s1003")])
            one = worst(seeds.std(0, ddof=1), K)
            # half the normal - reversed difference: the part of the noise that a phase pair cancels
            out.append(f"   z = {z:g}, c{c}: one run {' / '.join(f'{x:.3f}' for x in one)}   phase-paired difference "
                       f"normal - reversed / 2: {' / '.join(f'{x:.3f}' for x in worst(0.5 * (Ds['s1001'][1] - Ds['s1001r'][1]), K))}")
    # 3. resolution: production - low res
    out += ["", "3. D(production) - D(low res), R1 test cosmologies 0-7: median / max over the cosmologies"]
    lowres = os.path.join(runs.ROOT, "results", "lowres_wide", "R1z", "test")
    for z in (1.5, 0.5, 0.0):
        diffs = []
        for c in range(8):
            try:
                (Kp, Dp), (Kl, Dl) = D(os.path.join(BASE, "resolution"), c, z), D(lowres, c, z)
            except TypeError:
                continue
            Dl = np.array([np.interp(Kp, Kl, d) for d in Dl])
            diffs.append(worst(Dp - Dl, Kp))
        if diffs:
            d = np.array(diffs)
            out.append(f"   z = {z:g} ({len(d)} cosmologies): " + "   ".join(
                f"{np.median(d[:, i]):.3f} / {d[:, i].max():.3f}" for i in range(3)))
    text = "\n".join(out)
    print(text)
    open(os.path.join(BASE, "summary.txt"), "w").write(text + "\n")


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "design":
        write_designs()
    elif command == "run":
        args = [a for a in sys.argv[2:] if not a.startswith("--")]
        runs.work(jobs(), os.path.join(BASE, "progress.txt"), until=runs.deadline(args[0] if args else "07:00"))
    elif command == "status":
        runs.status(jobs())
    elif command == "analyse":
        analyse()
