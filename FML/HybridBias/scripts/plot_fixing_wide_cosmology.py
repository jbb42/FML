#!/usr/bin/env python3
"""As plot_mu_cosmology.py (same style and measure), for the wide fixing test (run_fixing_test_wide.py): can h, n_s,
Omega_b be fixed at Planck with the wide prior?

Each comparison is two runs of the same cosmology (Omega_cdm, w0, wa, sigma8, mu model, seed): one with the parameter at
Planck, one with it moved, to a corner of the BACCO box (part 3: the worst case) or to a random value inside its range
(part 5: the typical case). D_ij = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR). The change: mean |D_moved - D_Planck| over the
k range in % of max_k |D_Planck| (0.01 < k < 1), the worst of the main spectra (11, dd, d2d2, s2s2). The noise of one
run: the same for seeds 1002 and 1003 against 1001 (cosmologies 0, 1, 5), divided by sqrt(2).
Unlike plot_mu_cosmology.py, every cosmology has its own mu model, and the shifts are not rescaled to 1 sigma.

Writes figures/mu_boost/cosmology_wide.pdf:
  page 1, 2   verdict, z = 0 and z = 1 (worst cosmology, against the noise)
  page 3-5    z = 0: per cosmology; all 15 spectra in the 15-spectra layout; k dependence of the main spectra
  page 6-8    the same for z = 1
    python3 scripts/plot_fixing_wide_cosmology.py
"""
import functools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import analyze_fixing_test_wide as an  # noqa: E402
from run_fixing_test_wide import BASE, DESIGN, DESIGN_S8, DESIGN_SINGLE, NOISE_COSMOLOGIES, NOISE_SEEDS  # noqa: E402
from runs import ROOT  # noqa: E402

PAIRS = an.PAIRS
MAIN = an.MAIN
NAMES = {MAIN[0]: r"$\delta_m\delta_m$", MAIN[1]: r"$\delta_L\delta_L$", MAIN[2]: r"$\delta_L^2\delta_L^2$",
         MAIN[3]: r"$s^2 s^2$"}
OPS = [r"1", r"\delta", r"\delta^2", r"s^2", r"\nabla^2\delta"]
RANGES = [("large scales", 0.01, 0.3), ("intermediate scales", 0.3, 0.6), ("small scales", 0.6, 1.0)]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
NOISE_FILL = "#e3e2dc"
FIX_COLOUR, VARY_COLOUR = "#2a78d6", "#eb6834"
N_BINS = [(1.0, 1.75), (1.75, 2.5), (2.5, 3.25), (3.25, 4.0)]
N_COLOURS = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # sequential blue by n (light: early MG), as plot_mu_cosmology
SCALE_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]


def design_rows(path):
    """{c: (A, n, columns)} from the mu0 rows of a design file of the fixing test."""
    if not os.path.exists(path):
        return {}
    out = {}
    for line in open(path):
        if line.startswith("#"):
            continue
        r = line.split()
        if r[1] == "mu0":
            out[int(r[0])] = (float(r[5]), float(r[6]), r)
    return out


SINGLE = design_rows(DESIGN_SINGLE)


def interior(param):
    return design_rows(os.path.join(BASE, f"design_interior_{param}.txt"))


# label, verdict row?, [(c, moved version, reference version)], {c: (A, n)}, how the value is shown per cosmology
PARAMS = [
    (r"$h$ at a random value", "h", interior("h"), "only_h"),
    (r"$n_s$ at a random value", "ns", interior("ns"), "only_ns"),
    (r"$\Omega_b$ at a random value", "Ob", interior("Ob"), "only_Ob"),
    (r"$h$ at a corner", "h", SINGLE, "only_h"),
    (r"$n_s$ at a corner", "ns", SINGLE, "only_ns"),
    (r"$\Omega_b$ at a corner", "Ob", SINGLE, "only_Ob"),
]
JOINT = [
    (r"$h, n_s, \Omega_b$ at a corner", design_rows(DESIGN_S8), "shifted", "s8only"),
    (r"$h, n_s, \Omega_b, \sigma_8$ at a corner", design_rows(DESIGN), "shifted", "planck"),
]
RANDOM_RANGE = {"h": "0.60-0.80", "ns": "0.92-1.01", "Ob": "0.04-0.06"}


@functools.lru_cache(maxsize=None)
def D(c, version, z):
    return an.D(c, version, z)


def available(rows, moved, ref, z):
    out = []
    for c in sorted(rows):
        try:
            D(c, moved, z), D(c, ref, z)
        except OSError:
            continue
        out.append(c)
    return out


def change(z, c, moved, ref, lo, hi, pairs=MAIN):
    """Mean |D_moved - D_ref| over the k range in % of max|D_ref| (0.01 < k < 1), the worst of the given spectra."""
    k, Dr = D(c, ref, z)
    _, Dm = D(c, moved, z)
    sel, kk = (k >= lo) & (k < hi), (k > 0.01) & (k < 1.0)
    return max(100 * np.abs(Dm[p] - Dr[p])[sel].mean() / np.abs(Dr[p][kk]).max() for p in pairs)


def noise(z, lo, hi, pairs=MAIN):
    """Noise of one run: per noise cosmology the mean over the seeds of the change against seed 1001, / sqrt(2); the
    largest over the cosmologies (as analyze_fixing_test_wide.measured_noise)."""
    return max(np.mean([change(z, c, f"s8only_s{s}", "s8only", lo, hi, pairs) for s in NOISE_SEEDS]) / np.sqrt(2)
               for c in NOISE_COSMOLOGIES)


def pct(v):
    return f"{v:.2f}%" if v < 1 else f"{v:.1f}%"


def n_colour(n):
    return N_COLOURS[min(i for i, (a, b) in enumerate(N_BINS) if n <= b)]


def _style(ax, xlim=(0.03, 100)):
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def noise_area(ax, nz, y_text, xmin=0.01):
    ax.axvspan(xmin, nz, color=NOISE_FILL, lw=0, zorder=0)
    ax.text(np.sqrt(xmin * nz), y_text, "within the noise\nof one run", ha="center", va="center", fontsize=8,
            color=MUTED, style="italic")


# ---------------------------------------------------------------------------------------------- verdict
def verdict_page(pdf, z):
    noise_max = [noise(z, lo, hi) for _, lo, hi in RANGES]
    rows = []
    for name, key, design, moved in PARAMS:
        cs = available(design, moved, "s8only", z)
        if not cs:
            rows.append((name, key, None, None, None, 0))
            continue
        main = [max(change(z, c, moved, "s8only", lo, hi) for c in cs) for _, lo, hi in RANGES]
        fix = all(e <= nz for e, nz in zip(main, noise_max))
        worst, worst_p = 0.0, 0
        for p in range(15):
            e = max(change(z, c, moved, "s8only", 0.6, 1.0, [p]) for c in cs)
            if e > worst:
                worst, worst_p = e, p
        rows.append((name, key, main, fix, (worst, worst_p), len(cs)))

    fig = plt.figure(figsize=(17, 8.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.95], left=0.11, right=0.99, top=0.8, bottom=0.1, wspace=0.08)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ypos = [0, 1, 2, 3.6, 4.6, 5.6]
    for ax, (title, lo, hi), nz in zip(axes, RANGES, noise_max):
        ax.axvspan(0.01, nz, color=NOISE_FILL, lw=0, zorder=0)
        ax.text(np.sqrt(0.01 * nz), -0.85, "within the noise\nof one run", ha="center", va="center", fontsize=8.5,
                color=MUTED, style="italic")
        for y, (name, key, main, fix, _, _) in zip(ypos, rows):
            if main is None:
                ax.text(0.012, y, "not run yet", va="center", fontsize=9, color=MUTED, style="italic")
                continue
            e = main[RANGES.index((title, lo, hi))]
            col = FIX_COLOUR if fix else VARY_COLOUR
            ax.plot([0.01, e], [y, y], color=col, lw=2.5, alpha=0.35, solid_capstyle="butt", zorder=1)
            ax.plot(e, y, "o", ms=10, color=col, mec="white", mew=1.5, zorder=2)
            ax.text(e * 1.35, y, pct(e), va="center", fontsize=9, color=INK)
        ax.axhline(2.8, color=GRID, lw=1)
        ax.text(0.012, 3.05, "worst case: at the edge of the prior", fontsize=8.5, color=MUTED, va="center")
        _style(ax, (0.01, 30))
        ax.set_ylim(ypos[-1] + 0.5, -1.5)
        ax.set_yticks(ypos)
        ax.set_yticklabels([r[0] for r in rows] if ax is axes[0] else [], fontsize=12, color=INK)
        ax.set_title(f"{title}, {lo:g} < k < {hi:g}", fontsize=11.5, color=INK, loc="left")
        ax.set_xlabel("change of D, % of its size", color=MUTED, fontsize=9)
    vax = fig.add_subplot(gs[0, 3])
    vax.axis("off")
    vax.set_ylim(ypos[-1] + 0.5, -1.5)
    vax.set_xlim(0, 1)
    vax.text(0.02, -0.85, "verdict", fontsize=11.5, color=INK, va="center")
    for y, (name, key, main, fix, worst, n) in zip(ypos, rows):
        if main is None:
            vax.text(0.02, y, "pending", fontsize=13, fontweight="bold", va="center", color=MUTED)
            continue
        ratio = max(e / nz for e, nz in zip(main, noise_max))
        i, j = PAIRS[worst[1]]
        vax.text(0.02, y - 0.12, "FIX" if fix else "VARY", fontsize=13, fontweight="bold", va="center",
                 color=FIX_COLOUR if fix else VARY_COLOUR)
        vax.text(0.22, y - 0.12, ("within the noise at all scales" if fix else f"up to {ratio:.1f}x the noise") +
                 f"  ({n} cosmologies)", fontsize=9.5, va="center", color=INK)
        vax.text(0.22, y + 0.22, rf"worst of all 15: ${OPS[i]}\times {OPS[j]}$ {worst[0]:.1f}% (k > 0.6)", fontsize=8.5,
                 va="center", color=MUTED)
    fig.suptitle(f"Which cosmological parameters can be fixed at Planck with the wide prior?  z = {z:g}", x=0.01,
                 ha="left", fontsize=15, color=INK, y=0.975)
    fig.text(0.01, 0.885, "Dot: how much the mu - GR change D moves if the parameter is at Planck instead of its true "
             "value, worst of the test cosmologies (each with its own mu model and sigma8) and of the main spectra (11, "
             "dd, d2d2, s2s2).\nRandom value: uniform in the BACCO range (h " + RANDOM_RANGE["h"] + ", n_s " +
             RANDOM_RANGE["ns"] + ", Omega_b " + RANDOM_RANGE["Ob"] + "), the typical case; corner: its edge. Grey: the "
             "noise of one run (seeds 1002, 1003 against 1001). FIX: within the noise at every scale. VARY: otherwise.",
             fontsize=9.5, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- detail pages
def cosmology_page(pdf, z):
    """One dot per cosmology (colour: n of its mu model, shape: sign of A), the single parameters, then the joint
    shifts as run."""
    ypos = list(range(len(PARAMS))) + [len(PARAMS) + 1.0 + i for i in range(len(JOINT))]
    entries = [(name, design, moved, "s8only") for name, _, design, moved in PARAMS] + list(JOINT)
    fig, axes = plt.subplots(1, len(RANGES), figsize=(18, 9.5), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.99, top=0.82, bottom=0.08, wspace=0.08)
    for ax, (title, lo, hi) in zip(axes, RANGES):
        noise_area(ax, noise(z, lo, hi), -1.0)
        for y, (name, design, moved, ref) in zip(ypos, entries):
            cs = available(design, moved, ref, z)
            if not cs:
                ax.text(0.012, y, "not run yet", va="center", fontsize=9, color=MUTED, style="italic")
                continue
            E = np.array([change(z, c, moved, ref, lo, hi) for c in cs])
            joint = y > len(PARAMS)
            ax.plot([E.min(), E.max()], [y, y], color=MUTED, lw=1.2, zorder=1)
            for c, e in zip(cs, E):
                A, n, _ = design[c]
                ax.plot(e, y, "o" if A > 0 else "s", ms=7 if joint else 9, color=n_colour(n), mec="white",
                        mew=1.0 if joint else 1.3, alpha=0.8 if joint else 1, zorder=2)
            ax.text(min(E.max() * 1.35, 25), y, pct(E.max()), va="center", fontsize=8.5 if joint else 9,
                    color=MUTED if joint else INK)
        ax.axhline(len(PARAMS) + 0.15, color=GRID, lw=1)
        ax.text(0.012, len(PARAMS) + 0.45, "several parameters moved together, as run", fontsize=8.5, color=MUTED,
                va="center")
        ax.axhline(2.5, color=GRID, lw=0.8, ls=":")
        _style(ax, (0.01, 40))
        ax.set_ylim(ypos[-1] + 0.6, -1.7)
        ax.set_title(f"{title}, {lo:g} < k < {hi:g}", fontsize=11.5, color=INK, loc="left")
        ax.set_xlabel("change of D, % of its size", color=MUTED, fontsize=9)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([e[0] for e in entries], fontsize=10.5, color=INK)
    handles = [matplotlib.lines.Line2D([], [], ls="", marker="o", ms=8, color=col, label=f"n = {a:g}-{b:g}")
               for (a, b), col in zip(N_BINS, N_COLOURS)]
    handles += [matplotlib.lines.Line2D([], [], ls="", marker="o", ms=8, color=MUTED, label="A > 0"),
                matplotlib.lines.Line2D([], [], ls="", marker="s", ms=8, color=MUTED, label="A < 0")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.14, 0.895), ncol=6, frameon=False, fontsize=10)
    fig.suptitle(f"Per cosmology: how much fixing a parameter at Planck changes the mu - GR change D  (z = {z:g})",
                 x=0.01, ha="left", fontsize=15, color=INK, y=0.975)
    fig.text(0.01, 0.925, "One dot per test cosmology (colour: n of its mu model, light = early-acting; shape: sign of "
             "A), worst of the main spectra (11, dd, d2d2, s2s2); the number is the largest. Same scale as the verdict.",
             fontsize=9.5, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def spectra_page(pdf, z):
    """All 15 spectra in the 15-spectra layout: the change of D (worst cosmology) at the three scales; grey: the noise
    of one run for that spectrum (small scales)."""
    fig, axes = plt.subplots(5, 5, figsize=(19, 14))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.89, bottom=0.04, wspace=0.12, hspace=0.42)
    for ax in axes.flat:
        ax.axis("off")
    for p, (i, j) in enumerate(PAIRS):
        ax = axes[i, j]
        ax.axis("on")
        ax.axvspan(0.01, noise(z, 0.6, 1.0, [p]), color=NOISE_FILL, lw=0, zorder=0)
        for r, (name, _, design, moved) in enumerate(PARAMS):
            cs = available(design, moved, "s8only", z)
            if not cs:
                continue
            vals = [max(change(z, c, moved, "s8only", lo, hi, [p]) for c in cs) for _, lo, hi in RANGES]
            ax.plot([0.01, max(vals)], [r, r], color=GRID, lw=1, zorder=1)
            for col, v in zip(SCALE_COLOURS, vals):
                ax.plot(v, r, "o", ms=6, color=col, mec="white", mew=0.8, zorder=2)
        _style(ax, (0.01, 40))
        ax.set_ylim(len(PARAMS) - 0.5, -0.5)
        ax.set_yticks(range(len(PARAMS)))
        ax.set_yticklabels([n for n, _, _, _ in PARAMS] if j == i else [], fontsize=8.5, color=INK)
        ax.set_title(rf"${OPS[i]} \times {OPS[j]}$", fontsize=11, color=INK, pad=3)
    handles = [matplotlib.lines.Line2D([], [], ls="", marker="o", ms=8, color=c, label=f"{t}, {lo:g} < k < {hi:g}")
               for c, (t, lo, hi) in zip(SCALE_COLOURS, RANGES)]
    handles.append(matplotlib.patches.Patch(color=NOISE_FILL, label="within the noise of one run (small scales)"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.06), frameon=False, fontsize=11)
    fig.suptitle(f"All 15 spectra: how much fixing a parameter at Planck changes the mu - GR change D  (z = {z:g})",
                 x=0.01, ha="left", fontsize=15, color=INK, y=0.975)
    fig.text(0.01, 0.935, "x: change of D in % of its size (log scale), worst cosmology. Same scale as the verdict.",
             fontsize=10, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def k_page(pdf, z):
    """k dependence: signed change D_moved - D_Planck per cosmology in % of max|D_Planck|; grey: +- the noise of one
    run (scatter of three seeds, largest over the noise cosmologies)."""
    rows = [(name, design, moved) for name, _, design, moved in PARAMS
            if available(design, moved, "s8only", z)]
    fig, axes = plt.subplots(len(rows), len(MAIN), figsize=(16, 3 * len(rows) + 1), sharex=True, sharey="row",
                             squeeze=False)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.92, bottom=0.08, hspace=0.3, wspace=0.08)
    for c_, q in enumerate(MAIN):
        nzs = []
        for c in NOISE_COSMOLOGIES:
            k, Dr = D(c, "s8only", z)
            scale = np.abs(Dr[q][(k > 0.01) & (k < 1.0)]).max()
            seeds = np.array([Dr[q]] + [D(c, f"s8only_s{s}", z)[1][q] for s in NOISE_SEEDS])
            nzs.append(100 * np.std(seeds, axis=0, ddof=1) / scale)
        nz = np.convolve(np.max(nzs, axis=0), np.ones(5) / 5, mode="same")
        for r, (name, design, moved) in enumerate(rows):
            ax = axes[r, c_]
            for c in available(design, moved, "s8only", z):
                A, n, _ = design[c]
                k, Dr = D(c, "s8only", z)
                scale = np.abs(Dr[q][(k > 0.01) & (k < 1.0)]).max()
                ax.plot(k, 100 * (D(c, moved, z)[1][q] - Dr[q]) / scale, color=n_colour(n), lw=1.4,
                        ls="-" if A > 0 else "--")
            ax.fill_between(k, -nz, nz, color=NOISE_FILL, lw=0, zorder=0)
            ax.axhline(0, color=MUTED, lw=0.6)
            ax.set_xscale("log")
            ax.set_xlim(0.01, 1.0)
            ax.grid(True, color=GRID, lw=0.5)
            ax.tick_params(labelsize=8.5, colors=MUTED, length=0)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if r == 0:
                ax.set_title(NAMES[q], fontsize=13, color=INK)
            if c_ == 0:
                ax.set_ylabel(name, fontsize=11.5, color=INK, rotation=0, ha="right", va="center")
            if r == len(rows) - 1:
                ax.set_xlabel(r"$k$ [$h$/Mpc]", color=INK)
    handles = [matplotlib.lines.Line2D([], [], color=col, lw=2, label=f"n = {a:g}-{b:g}")
               for (a, b), col in zip(N_BINS, N_COLOURS)]
    handles += [matplotlib.lines.Line2D([], [], color=MUTED, lw=1.5, ls="-", label="A > 0"),
                matplotlib.lines.Line2D([], [], color=MUTED, lw=1.5, ls="--", label="A < 0"),
                matplotlib.patches.Patch(color=NOISE_FILL, label="+- noise of one run")]
    fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=10.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Where in k: signed change of D from fixing the parameter at Planck, in % of its size  (z = {z:g})",
                 x=0.01, ha="left", fontsize=15, color=INK, y=0.985)
    fig.text(0.01, 0.95, "One line per test cosmology: D(moved) - D(Planck); each row shares its y axis, so the spectra "
             "compare directly. Same scale as the verdict (there: the absolute value averaged over each k range, worst "
             "cosmology).", fontsize=10, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "font.size": 10})
    path = os.path.join(ROOT, "figures", "mu_boost", "cosmology_wide.pdf")
    with PdfPages(path) as pdf:
        for z in (0.0, 1.0):
            verdict_page(pdf, z)
        for z in (0.0, 1.0):
            cosmology_page(pdf, z)
            spectra_page(pdf, z)
            k_page(pdf, z)
    print("Saved", path)
