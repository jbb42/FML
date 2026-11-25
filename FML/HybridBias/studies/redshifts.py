#!/usr/bin/env python3
"""Output redshifts of the production runs: what 10 outputs cost and change (2026-11-20), and which 10 redshifts
interpolate best (2026-11-25).

    python3 studies/redshifts.py COMMAND
  run VARIANT  (2026-11-20; was scripts/test_ten_redshifts.py) One run at production settings with 10 outputs at
               z = 1.5, 1.333, ..., 0 (Hans's suggestion, as BACCO; production.py REDSHIFTS), the 30 steps split over
               them: the cosmology, mu model and initial conditions of results/production_regress c000, whose
               2-output runs (z = 1, 0) are the reference. VARIANT = GR, mu2 or GR_nocv (without the Zel'dovich
               control variate); one run per node. -> results/ten_redshifts/<VARIANT>/ (GR_v2, mu2_v2: the same runs
               with the fixed binary, made by results/zpar_check/pipeline)
  analyse      (was scripts/plot_ten_redshifts.py) Cost of 10 outputs with and without the control variate; 10 against
               2 outputs at z = 1 and 0 (only the step placement differs); the control variate's effect on
               D = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR) at each redshift; raw spectra with and without it.
               -> results/ten_redshifts/summary.txt; figures/ten_redshifts.pdf (D, and the control variate's effect on
                  it, at the 10 redshifts, 15 spectra)
  zgrid        (2026-11-25, new) Which 10 output redshifts interpolate the matter boost B = P_mu / P_GR - 1 best?
               From the P(k) written at every time step of the 100 low-res test cosmologies (results/lowres_wide/R1/
               test; z <= 1.6): B at the nodes of each grid, a cubic spline in a between them, compared (1) with the
               spline through all of R1's steps on a fine grid in z (the interpolation error alone; also linear
               interpolation in a), and (2) with the outputs of the same cosmologies run with other time steps
               (R1z/test: independent points; their floor is the spline through R1's steps against them). Prints a
               table.

Findings:
  Cost (64 tasks, one node): each output with the control variate costs ~490 s (its prediction), so 10 outputs take
    100 min instead of 30; without the control variate 44 s per output.
  10 against 2 outputs (same 30 steps, placed differently): D changes by <= 0.02% at k < 0.3 and <= 0.2% at k 0.6-1
    (main four spectra; z = 1 and 0), P_GR itself by up to 0.6%: the step placement cancels in D.
  The control variate changes D by <= 0.4% of sqrt(P_ii P_jj) (main four) at every redshift; it does not change the raw
    spectra (identical without it).
  zgrid: 95% of the largest error over k <= 1 and z in [0, 1.5], in % of P, against the independent R1z outputs:
    nodes linear in z (production now) 0.40, linear in a 0.12, linear in ln(1 + z) 0.20 (floor 0.08); with 8 nodes
    linear in z 0.61, linear in a 0.19. Against the R1 spline (no floor) the same ranking (0.39, 0.067, 0.21; 8 nodes
    0.58, 0.15); linear instead of cubic interpolation in a is up to 2.3x worse. Nodes equally spaced in a are best: 8
    of them beat 10 equally spaced in z.
"""
import glob
import os
import re
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline, interp1d

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
import emulator  # noqa: E402
import plots  # noqa: E402
import runs  # noqa: E402
from spectra import NAMES, PAIRS, load_run  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402  (after plots, which selects the Agg backend)

REDSHIFTS = [round(z, 3) for z in np.linspace(1.5, 0.0, 10)]  # As production.py
TEN = os.path.join(runs.ROOT, "results", "ten_redshifts")
REFERENCE = os.path.join(runs.ROOT, "results", "production_regress")
RANGES = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.0)]
LOWRES = os.path.join(runs.ROOT, "results", "lowres_wide")
GRIDS = {"linear z (now)": np.linspace(0, 1.5, 10), "linear a": 1 / np.linspace(0.4, 1, 10) - 1,
         "linear ln(1+z)": np.expm1(np.linspace(0, np.log(2.5), 10)), "linear z, 8 nodes": np.linspace(0, 1.5, 8),
         "linear a, 8 nodes": 1 / np.linspace(0.4, 1, 8) - 1}


def run(variant):
    model = variant.split("_")[0]
    fields = next(line.split() for line in open(os.path.join(REFERENCE, "design.txt"))  # The old v0 design format
                  if not line.startswith("#") and line.split()[1] == model)
    c, (oc, w0, wa, A, n) = int(fields[0]), map(float, fields[2:7])
    params = {**runs.PLANCK, "cosmology_OmegaCDM": oc, "cosmology_w0": w0, "cosmology_wa": wa,
              **runs.gravity_parameters("GR" if model == "GR" else (A, n)), "ic_type_of_input": "powerspectrum",
              "ic_input_filename": os.path.join(REFERENCE, "input", f"pofk_c{c:03d}.txt"),
              "ic_random_seed": 1001, "ic_fix_amplitude": True, "ic_reverse_phases": False,
              "output_redshifts": REDSHIFTS, "timestep_nsteps": runs.steps_per_interval(30, REDSHIFTS)}
    if "nocv" in variant:
        params.update(hybridbias_zeldovich_field=False, hybridbias_zeldovich=False)
    print(time.strftime("%F %T"), os.uname().nodename, variant, "redshifts", REDSHIFTS, "steps",
          params["timestep_nsteps"], flush=True)
    runs.run(f"ten_redshifts/{variant}", ntasks=64, **params)


# ---------------------------------------------------------------------------------------------- analyse
def timings(folder):
    """The 'Total elapsed time for [...]' lines of a run's log: {what: seconds}."""
    return {m.group(1).strip(): float(m.group(2)) for m in re.finditer(
        r"Total elapsed time for \[\s*(.+?)\]:\s+([\d.]+) sec", open(os.path.join(folder, "log.txt")).read())}


def worst(x, k, spectra, lo, hi):
    """The largest |x| in % over these spectra and lo < k <= hi."""
    return 100 * np.abs(x[spectra][:, (k > lo) & (k <= hi)]).max()


def row(label, x, k, spectra, fmt="{:11.3f}"):
    return label + "".join(fmt.format(worst(x, k, spectra, lo, hi)) for lo, hi in RANGES)


def analyse():
    out = ["Cost (64 tasks on one euclid node; seconds)",
           f"  {'run':40s} {'total':>7s} {'bias spectra':>13s} {'per output':>11s} {'rest':>7s}"]
    ref = os.path.join(REFERENCE, "c000")
    for label, folder in (("2 outputs, GR (production_regress)", os.path.join(ref, "GR")),
                          ("2 outputs, mu (production_regress)", os.path.join(ref, "mu2")),
                          ("10 outputs, GR", os.path.join(TEN, "GR")), ("10 outputs, mu", os.path.join(TEN, "mu2")),
                          ("10 outputs, GR, no control variate", os.path.join(TEN, "GR_nocv"))):
        t = timings(folder) if os.path.exists(os.path.join(folder, "log.txt")) else {}
        if "The whole simulation" in t:
            total, hb = t["The whole simulation"], t.get("Hybrid bias spectra", 0.0)
            out.append(f"  {label:40s} {total:7.0f} {hb:13.0f} {hb / (2 if label[0] == '2' else 10):11.0f} "
                       f"{total - hb:7.0f}")
    out.append("")
    have = all(os.path.exists(os.path.join(TEN, m, f"snapshot_TestSim_z{REDSHIFTS[-1]:.3f}")) for m in ("GR", "mu2"))
    if have:
        out += ["10 against 2 outputs (same cosmology, mu model, initial conditions; only the step placement differs). "
                "Largest difference in % over the k range:",
                "   z   what" + "".join(f"    k {lo:g}-{hi:g}" for lo, hi in RANGES)]
        for z in (1.0, 0.0):
            (k, g10), (_, m10), (_, g2), (_, m2) = (emulator.load(os.path.join(f, m), z) for f in (TEN, ref)
                                                    for m in ("GR", "mu2"))
            dD = emulator.change(g10, m10) - emulator.change(g2, m2)
            out += [row(f"  {z:3.1f}  P_GR, main four  ", emulator.change(g2, g10), k, emulator.MAIN),
                    row(f"  {z:3.1f}  D, main four     ", dD, k, emulator.MAIN),
                    row(f"  {z:3.1f}  D, all 15        ", dD, k, range(15))]
        out += ["", "Control variate: D(raw) - D(with control variate), largest in % of sqrt(P_ii P_jj) over the k "
                "range; max|D| for scale",
                "    z    spectra   " + "".join(f"    k {lo:g}-{hi:g}" for lo, hi in RANGES) + "     max|D| k<1"]
        cv_effect, Dz = {}, {}
        for z in REDSHIFTS:
            (k, gc), (_, mc) = (emulator.load(os.path.join(TEN, m), z) for m in ("GR", "mu2"))
            Dz[z] = emulator.change(gc, mc)
            cv_effect[z] = emulator.change(load_run(os.path.join(TEN, "GR"), z)[1],
                                           load_run(os.path.join(TEN, "mu2"), z)[1]) - Dz[z]
            for label, spectra in (("main four", emulator.MAIN), ("all 15   ", range(15))):
                out.append(row(f"  {z:5.3f}  {label} ", cv_effect[z], k, spectra)
                           + f"{worst(Dz[z], k, spectra, 0, 1):14.2f}")
        out.append("")
        if os.path.exists(os.path.join(TEN, "GR_nocv", f"snapshot_TestSim_z{REDSHIFTS[-1]:.3f}")):
            diff = max(np.max(np.abs(load_run(os.path.join(TEN, "GR_nocv"), z)[1]
                                     / load_run(os.path.join(TEN, "GR"), z)[1] - 1)) for z in REDSHIFTS)
            out.append(f"Raw spectra, GR with and without the control variate: largest relative difference {diff:.1e}")
    text = "\n".join(out) + "\n"
    open(os.path.join(TEN, "summary.txt"), "w").write(text)
    print(text)
    if not have:
        return

    colour = {z: plt.get_cmap("viridis")(0.9 * i / (len(REDSHIFTS) - 1)) for i, z in enumerate(REDSHIFTS)}
    with plots.pdf("ten_redshifts.pdf") as pdf:
        for title, data, ylabel in (("D at the 10 redshifts (with control variate)", Dz, r"$D_{ij}$  [%]"),
                                    ("Effect of the control variate: D(raw) - D(with control variate)", cv_effect,
                                     r"$\Delta D_{ij}$  [% of $\sqrt{P_{ii}P_{jj}}$]")):
            fig, axes = plt.subplots(3, 5, figsize=(17, 9.5), sharex=True)
            for p, ax in enumerate(axes.flat):
                for z in REDSHIFTS:
                    ax.plot(k[k <= 1], 100 * data[z][p][k <= 1], color=colour[z], lw=1.2, label=f"z = {z:g}")
                ax.set_xscale("log")
                ax.axhline(0, color=plots.MUTED, lw=0.6)
                ax.grid(True, color=plots.GRID, lw=0.5)
                i, j = PAIRS[p]
                ax.set_title(rf"${NAMES[i]} \times {NAMES[j]}$", fontsize=10, loc="left")
            for ax in axes[-1]:
                ax.set_xlabel(r"$k$  [$h$/Mpc]")
            for ax in axes[:, 0]:
                ax.set_ylabel(ylabel)
            axes[0, 0].legend(frameon=False, fontsize=7, ncol=2)
            fig.suptitle(f"{title}; production settings, c000 of production_regress, mu2", x=0.01, ha="left")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print("Saved figures/ten_redshifts.pdf")


# ---------------------------------------------------------------------------------------------- zgrid
def boost(cosmology):
    """The output redshifts z <= 1.6 of a low-res cosmology, decreasing (a increasing), and the matter boost
    B = P_mu / P_GR - 1 there at k <= 1 [z, k], from the P(k) of every time step of its GR and mu0 runs."""
    zs = sorted((float(f.split("_z")[-1][:-4]) for f in glob.glob(os.path.join(cosmology, "GR", "pofk_TestSim_cb_z*"))
                 if float(f.split("_z")[-1][:-4]) <= 1.6), reverse=True)
    P = [np.array([np.loadtxt(os.path.join(cosmology, m, f"pofk_TestSim_cb_z{z:.3f}.txt")) for z in zs])
         for m in ("GR", "mu0")]
    sel = P[0][0, :, 0] <= 1.0
    return np.array(zs), P[1][:, sel, 1] / P[0][:, sel, 1] - 1


def zgrid():
    afine = 1 / (1 + np.linspace(0, 1.5, 301))
    err = {(g, check): [] for g in GRIDS for check in ("cubic", "linear", "R1z")}
    floor = []
    for c in sorted(glob.glob(os.path.join(LOWRES, "R1", "test", "c*"))):
        c2 = c.replace(f"{os.sep}R1{os.sep}", f"{os.sep}R1z{os.sep}")
        if not all(os.path.isdir(os.path.join(x, m)) for x in (c, c2) for m in ("GR", "mu0")):
            continue
        (z, B), (z2, B2) = boost(c), boost(c2)
        truth = CubicSpline(1 / (1 + z), B, axis=0)  # Through all of R1's steps
        a2, B2 = 1 / (1 + z2[z2 <= 1.5]), B2[z2 <= 1.5]
        floor.append(100 * np.abs(truth(a2) - B2).max())
        for g, nodes in GRIDS.items():
            an = np.sort(1 / (1 + nodes))
            cubic, linear = CubicSpline(an, truth(an), axis=0), interp1d(an, truth(an), axis=0)
            err[g, "cubic"].append(100 * np.abs(cubic(afine) - truth(afine)).max())
            err[g, "linear"].append(100 * np.abs(linear(afine) - truth(afine)).max())
            err[g, "R1z"].append(100 * np.abs(cubic(a2) - B2).max())
    q = lambda e, f="{:7.3f}": "".join(f.format(x) for x in (np.median(e), np.percentile(e, 95), np.max(e)))
    print(f"{len(floor)} test cosmologies (lowres_wide R1/test, R1z/test); matter boost B = P_mu / P_GR - 1 at the grid's "
          "nodes, interpolated in a = 1 / (1 + z);\nlargest |B_interpolated - B| over k <= 1 and z in [0, 1.5] in % of "
          "P: median, 95%, max over the cosmologies\n")
    print(f"{'nodes':22s} {'against R1z (independent steps)':>31s}   {'against the R1 spline, cubic':>29s}   "
          f"{'linear in a':>21s}")
    print(f"{'R1 spline (floor)':22s} {q(floor):>31s}")
    for g in GRIDS:
        print(f"{g:22s} {q(err[g, 'R1z']):>31s}   {q(err[g, 'cubic']):>29s}   {q(err[g, 'linear']):>21s}")
    print("\nnodes (z):", *(f"\n  {g:20s} {np.round(np.sort(nodes), 3)}" for g, nodes in GRIDS.items()))


if __name__ == "__main__":
    command, *args = sys.argv[1:] or ["help"]
    {"run": lambda: run(args[0]), "analyse": analyse, "zgrid": zgrid}.get(command, lambda: print(__doc__))()
