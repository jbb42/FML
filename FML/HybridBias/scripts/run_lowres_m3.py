#!/usr/bin/env python3
"""Low-res test 2026-11-24: one or three mu models per cosmology at the same cost?

As run_lowres_wide.py version 9d (all 9 parameters varied, low resolution, z = 0), but GR + 3 mu models per cosmology:
128 cosmologies (a Latin hypercube of 64 in the 7 cosmological parameters extended by doubling) x 3 points in (n,
mu0_equiv) (a Latin hypercube of 192 extended to 384; cosmology c gets the mu points 3c, 3c+1, 3c+2). The first 64
cosmologies cost 256 runs, all 128 cost 512 runs: the same as 128 and 256 cosmologies with one mu model each (9d).
emulator_lowres_m3.py compares the two on the 100 test cosmologies of 9d.

    python3 scripts/run_lowres_m3.py --design-only   (rastaban)
    python3 scripts/run_lowres_m3.py                  (on each compute node)
Results in results/lowres_wide/9d_m3/train/c<i>/<GR|mu0|mu1|mu2>/; progress in results/lowres_wide/progress_m3.txt.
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

V, S, M = "9d_m3", "train", 3
NCOSMO = 128
DESIGN = os.path.join(rlw.BASE, V, S, "design.txt")
rlw.VERSIONS[V] = ()  # in this process only: lowres_point() looks up the fixed parameters of the version


def write_design():
    os.environ["OMP_NUM_THREADS"] = "1"
    seed = 9300
    uc = dl.extend(dl.lhs(64, 7, seed), 2, seed + 64)              # cosmology: 7 dimensions
    um = dl.extend(dl.lhs(M * 64, 2, seed + 1), 2, seed + 1 + M * 64)  # mu: (n, mu0_equiv)
    os.makedirs(os.path.dirname(DESIGN), exist_ok=True)
    # A_s per cosmology (sigma8 does not depend on mu); the mu coordinates of the first point are irrelevant here
    with Pool(40) as pool:
        ps = pool.map(rlw.lowres_point, [(V, S, c, np.concatenate([uc[c], um[M * c]])) for c in range(NCOSMO)])
    with open(DESIGN + ".tmp", "w") as f:
        f.write(f"# lowres_wide {V} {S}: {NCOSMO} cosmologies x (GR + {M} mu), all 9 parameters varied; seed {seed}; "
                "cosmology LHS 64 doubled, mu LHS 192 doubled, cosmology c has mu points 3c..3c+2\n"
                "# cosmology model " + " ".join(rp.COLUMNS) + " | unit-cube coordinates\n")
        for c in range(NCOSMO):
            for m in range(M):
                u = np.concatenate([uc[c], um[M * c + m]])
                p = {**dl.parameters(u), "A_s": ps[c]["A_s"]}
                assert abs(p["sigma8"] - ps[c]["sigma8"]) < 1e-12
                coords = " ".join(f"{x:.10f}" for x in u)
                if m == 0:
                    g = {**p, "A": 0.0, "n": 0.0, "mu0_equiv": 0.0}
                    f.write(f"{c:4d} GR   " + " ".join(f"{g[q]:.6g}" for q in rp.COLUMNS) + f" | {coords}\n")
                f.write(f"{c:4d} mu{m}  " + " ".join(f"{p[q]:.6g}" for q in rp.COLUMNS) + f" | {coords}\n")
    os.rename(DESIGN + ".tmp", DESIGN)
    print("Wrote", DESIGN)


def jobs():
    rows = rp.read_design_wide(DESIGN)
    return [(V, S, c, m, p) for lo, hi in ((0, 64), (64, NCOSMO)) for c, m, p, _ in rows if lo <= c < hi]


def worker():
    for v, s, c, model, p in jobs():
        while rp.other_users():
            time.sleep(60)
        folder = os.path.join(rlw.BASE, v, s, f"c{c:03d}", model)
        if rlw.finished(folder) or not rp.claim(folder):
            continue
        start = time.time()
        ok = rlw.finished(rlw.run_job(v, s, c, model, p))
        with open(os.path.join(rlw.BASE, "progress_m3.txt"), "a") as f:
            f.write(f"{time.strftime('%F %T')} {v}/{s}/c{c:03d}/{model} {time.time() - start:.0f} s "
                    f"{'ok' if ok else 'FAILED'} {os.uname().nodename}\n")


if __name__ == "__main__":
    if "--design-only" in sys.argv:
        write_design()
        sys.exit()
    os.environ["I_MPI_PIN"] = "off"
    os.environ["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 128) // (rlw.JOBS_PER_NODE * rlw.TASKS)))
    with ThreadPoolExecutor(rlw.JOBS_PER_NODE) as pool:
        futures = [pool.submit(worker) for _ in range(rlw.JOBS_PER_NODE)]
    for f in futures:
        f.result()
