#!/usr/bin/env python3
"""The wide fixing test (run_fixing_test_wide.py): how much D = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR) changes when
h, n_s, Omega_b and sigma8 go from Planck to a corner of the BACCO box, at the same Omega_cdm, w0, wa and mu model.

Printed per cosmology and redshift, for the main spectra (11, dd, d2d2, s2s2) and the worst of all 15, in three k
ranges: the largest |D_shifted - D_planck| in % of sqrt(P_ii P_jj) (absolute), and in % of max_k |D_fixed| of that
spectrum (relative to the size of the effect the emulator has to predict). The same comparison is written to
results/fixing_test_wide/summary_<planck|s8only>.txt.

    python3 scripts/analyze_fixing_test_wide.py
"""
import os

import numpy as np

import sys

from run_fixing_test_wide import (BASE, DESIGN, DESIGN_S8, DESIGN_SINGLE, NOISE_COSMOLOGIES, NOISE_SEEDS,
                                  REDSHIFTS, SINGLE)

PAIRS = [(i, j) for i in range(5) for j in range(i, 5)]
DIAG = [PAIRS.index((i, i)) for i in range(5)]
MAIN = [PAIRS.index((i, i)) for i in range(4)]  # 11, dd, d2d2, s2s2
KRANGES = [(0.01, 0.3), (0.3, 0.6), (0.6, 1.0)]


def D(c, version, z):
    """k and D[pair, k] of cosmology c (planck or shifted) at z."""
    t = f"z{z:.3f}"
    load = lambda m: np.loadtxt(os.path.join(BASE, f"c{c:03d}", version, m, f"snapshot_TestSim_{t}",
                                             f"hybridbias_{t}.txt"))
    gr, mu = load("GR"), load("mu0")
    P_gr, P_mu = gr[:, 2:17].T, mu[:, 2:17].T
    norm = np.sqrt(np.abs(np.array([P_gr[DIAG[i]] * P_gr[DIAG[j]] for i, j in PAIRS])))
    return gr[:, 0], (P_mu - P_gr) / norm


def main(ref):
    """ref = planck: fixing h, n_s, Omega_b, sigma8 (A_s); ref = s8only: fixing h, n_s, Omega_b (sigma8 varied)."""
    design = DESIGN if ref == "planck" else DESIGN_S8
    rows = [l.split() for l in open(design) if not l.startswith("#") and l.split()[1] == "GR"]
    what = "h, n_s, Omega_b, sigma8" if ref == "planck" else "h, n_s, Omega_b (sigma8 at the corner value in both)"
    out = [f"Change of D from fixing {what} at Planck instead of a corner of the BACCO box",
           "abs: max |D_shifted - D_fixed| in % of sqrt(P_ii P_jj);  rel: the same in % of max_k |D_fixed|",
           "mean: mean over the k range of |D_shifted - D_fixed| in % of max_k |D_fixed| (as plot_mu_cosmology.py)",
           "main = worst of 11, dd, d2d2, s2s2;  all = worst of the 15 spectra (rel only for main)", ""]
    head = "c  z      shifted (h ns Ob s8)          " + "".join(f"  k {a:.2f}-{b:.1f}: abs main / all, rel, mean"
                                                            for a, b in KRANGES)
    out.append(head)
    worst = {r: [0.0, 0.0, 0.0, 0.0] for r in range(len(KRANGES))}
    for r in rows:
        c = int(r[0])
        shift = f"{float(r[8]):.2f} {float(r[9]):.3f} {float(r[10]):.3f} {float(r[13]):.2f} (Planck s8 {float(r[12]):.2f})"
        for z in REDSHIFTS:
            try:
                k, Dp = D(c, ref, z)
                _, Ds = D(c, "shifted", z)
            except OSError:
                out.append(f"{c}  {z:<5} {shift}  (not finished)")
                continue
            line = f"{c}  {z:<5} {shift}"
            for ir, (a, b) in enumerate(KRANGES):
                sel = (k >= a) & (k < b)
                diff = np.abs(Ds - Dp)[:, sel]
                abs_main, abs_all = 100 * diff[MAIN].max(), 100 * diff.max()
                kk = (k > 0.01) & (k < 1.0)  # the scale: max|D| over the emulator's k range
                rel_main = max(100 * diff[p].max() / np.abs(Dp[p][kk]).max() for p in MAIN)
                # as plot_mu_cosmology.py (comparable with the noise there): mean over the range, in % of max|D|
                mean_main = max(100 * diff[p].mean() / np.abs(Dp[p][kk]).max() for p in MAIN)
                worst[ir] = [max(worst[ir][0], abs_main), max(worst[ir][1], abs_all), max(worst[ir][2], rel_main),
                             max(worst[ir][3], mean_main)]
                line += f"   {abs_main:5.2f} / {abs_all:6.2f}, {rel_main:4.1f}%, mean {mean_main:4.2f}%"
            out.append(line)
    out += ["", "Worst over all cosmologies and redshifts:"]
    for ir, (a, b) in enumerate(KRANGES):
        out.append(f"  k {a:.1f}-{b:.1f} h/Mpc: abs main {worst[ir][0]:.2f}%, abs all {worst[ir][1]:.2f}% of "
                   f"sqrt(P_ii P_jj); rel main {worst[ir][2]:.1f}% of max|D|; "
                   f"mean main {worst[ir][3]:.2f}%")
    out.append("Noise of one run (plot_mu_cosmology.py, mean measure, worst model): z = 0: 0.44, 1.03, 1.23%; "
               "z = 1: 0.24, 0.33, 0.39%")
    text = "\n".join(out)
    print(text)
    with open(os.path.join(BASE, f"summary_{ref}.txt"), "w") as f:
        f.write(text + "\n")

NOISE_OLD = {0.0: (0.44, 1.03, 1.23), 1.0: (0.24, 0.33, 0.39)}  # plot_mu_cosmology.py, mean measure, worst model


def measured_noise():
    """The noise of one run in this test (part 4): per z and k range, mean over the seeds of the mean measure of
    D_seed against D_1001 (version s8only), / sqrt(2), the largest over the noise cosmologies; None if not finished."""
    out = {}
    for z in (1.0, 0.0):
        per_c = []
        for c in NOISE_COSMOLOGIES:
            try:
                k, D0 = D(c, "s8only", z)
                per_c.append(np.mean([mean_measure(k, D(c, f"s8only_s{s}", z)[1], D0) for s in NOISE_SEEDS], 0)
                             / np.sqrt(2))
            except OSError:
                return None
        out[z] = tuple(np.max(per_c, 0))
    return out


def noise():
    return measured_noise() or NOISE_OLD


def mean_measure(k, Da, Db):
    """Per k range: the worst main spectrum's mean |Da - Db| over the range in % of max|Db| (0.01 < k < 1)."""
    kk = (k > 0.01) & (k < 1.0)
    out = []
    for a, b in KRANGES:
        sel = (k >= a) & (k < b)
        out.append(max(100 * np.abs(Da[p] - Db[p])[sel].mean() / np.abs(Db[p][kk]).max() for p in MAIN))
    return out


def single():
    """Part 3: the effect of h, n_s, Omega_b one at a time (only_X vs s8only, sigma8 at the corner value in both),
    all three together (shifted vs s8only), and the sum of the single effects on D (the interaction check)."""
    rows = [l.split() for l in open(DESIGN_SINGLE) if not l.startswith("#") and l.split()[1] == "GR"]
    out = ["Effect on D of moving one parameter from Planck to its BACCO corner value (sigma8 kept at the corner value)",
           "mean over the k range of |D_X - D_s8only|, worst main spectrum, in % of max|D| (as plot_mu_cosmology.py)",
           "k ranges 0.01-0.3 / 0.3-0.6 / 0.6-1;  'sum': the three single changes of D added, against 'all three'",
           f"noise of one run ({'measured, part 4' if measured_noise() else 'plot_mu_cosmology.py'}): "
           f"z = 0: {tuple(round(x, 2) for x in noise()[0.0])}, z = 1: {tuple(round(x, 2) for x in noise()[1.0])}", ""]
    worst = {}
    for r in rows:
        c = int(r[0])
        corner = {"only_h": f"h={float(r[8]):.2f}", "only_ns": f"ns={float(r[9]):.3f}", "only_Ob": f"Ob={float(r[10]):.3f}"}
        for z in (1.0, 0.0):
            try:
                k, Dref = D(c, "s8only", z)
                singles = {v: D(c, v, z)[1] for v in SINGLE}
                _, Dall = D(c, "shifted", z)
            except OSError:
                out.append(f"c{c} z={z}: not finished")
                continue
            line = f"c{c} z={z}:"
            for v in SINGLE:
                m = mean_measure(k, singles[v], Dref)
                worst[(v, z)] = [max(a, b) for a, b in zip(worst.get((v, z), [0, 0, 0]), m)]
                line += f"  {corner[v]:9s} " + "/".join(f"{x:.2f}" for x in m)
            m_all = mean_measure(k, Dall, Dref)
            m_sum = mean_measure(k, Dref + sum(singles[v] - Dref for v in SINGLE), Dref)
            m_int = mean_measure(k, Dref + sum(singles[v] - Dref for v in SINGLE), Dall)
            line += ("   all three " + "/".join(f"{x:.2f}" for x in m_all) + "  (sum - all: " +
                     "/".join(f"{x:.2f}" for x in m_int) + ")")
            out.append(line)
    out += ["", "Worst over the cosmologies (z: k 0.01-0.3 / 0.3-0.6 / 0.6-1), against the noise of one run:"]
    for v in SINGLE:
        for z in (1.0, 0.0):
            if (v, z) in worst:
                w = worst[(v, z)]
                out.append(f"  {v:8s} z={z}: " + "/".join(f"{x:.2f}" for x in w) + "   noise " +
                           "/".join(f"{x:.2f}" for x in noise()[z]) + "   ratio " +
                           "/".join(f"{x / n:.1f}" for x, n in zip(w, noise()[z])))
    text = "\n".join(out)
    print(text)
    with open(os.path.join(BASE, "summary_single.txt"), "w") as f:
        f.write(text + "\n")



def interior():
    """Part 5: the effect of one parameter at random values inside its range (only_X vs s8only), per cosmology."""
    out = ["Part 5: one parameter at a random value inside its BACCO range (sigma8 random, kept in both versions);",
           "mean measure (as single), k ranges 0.01-0.3 / 0.3-0.6 / 0.6-1; ratio to the noise of one run", ""]
    found = False
    for param in ("h", "ns", "Ob"):
        path = os.path.join(BASE, f"design_interior_{param}.txt")
        if not os.path.exists(path):
            continue
        found = True
        rows = [l.split() for l in open(path) if not l.startswith("#") and l.split()[1] == "GR"]
        worst = {}
        for r in rows:
            c = int(r[0])
            for z in (1.0, 0.0):
                try:
                    k, Dref = D(c, "s8only", z)
                    _, Dx = D(c, f"only_{param}", z)
                except OSError:
                    out.append(f"  {param} c{c} z={z}: not finished")
                    continue
                m = mean_measure(k, Dx, Dref)
                worst[z] = [max(a, b) for a, b in zip(worst.get(z, [0, 0, 0]), m)]
                out.append(f"  {param}={float(r[8]):.4f} sigma8={float(r[9]):.3f} c{c} z={z}: " +
                           "/".join(f"{x:.2f}" for x in m) + "   ratio " +
                           "/".join(f"{x / n:.1f}" for x, n in zip(m, noise()[z])))
        for z, w in worst.items():
            out.append(f"  {param} worst z={z}: " + "/".join(f"{x:.2f}" for x in w) + "   ratio " +
                       "/".join(f"{x / n:.1f}" for x, n in zip(w, noise()[z])))
        out.append("")
    if not found:
        out.append("(no interior tests were needed)")
    text = "\n".join(out)
    print(text)
    with open(os.path.join(BASE, "summary_interior.txt"), "w") as f:
        f.write(text + "\n")


def noise_report():
    m = measured_noise()
    text = ("Noise of one run, measured (part 4, s8only of cosmologies %s, seeds %s; mean measure, k ranges 0.01-0.3 / "
            "0.3-0.6 / 0.6-1):\n" % (NOISE_COSMOLOGIES, NOISE_SEEDS))
    if m is None:
        text += "  not finished; using plot_mu_cosmology.py: %s" % NOISE_OLD
    else:
        text += "\n".join(f"  z = {z}: " + "/".join(f"{x:.2f}" for x in v) + "   (plot_mu_cosmology.py, Planck: " +
                          "/".join(f"{x:.2f}" for x in NOISE_OLD[z]) + ")" for z, v in m.items())
    print(text)
    with open(os.path.join(BASE, "summary_noise.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    funcs = {"single": single, "interior": interior, "noise": noise_report}
    for ref in sys.argv[1:] or ["planck", "s8only", "single", "noise", "interior"]:
        funcs[ref]() if ref in funcs else main(ref)
        print()
