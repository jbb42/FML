"""Figures of the 15 spectra, in two layouts:
    save_pages(figures, "scans/planck.pdf")   all 15 spectra on one page (a panel each), at most 6 lines per page:
                                              figures with more curves are split into pages where one parameter varies
    save_single(figures, "scans/planck")      one file per spectrum, figures/scans/planck/P_ij.pdf, a page per figure
                                              with every curve in it
(figures from spectra.py, written under figures/).

From the command line, a line per group of runs (a run folder, or a quoted glob pattern matching several, averaged):
    python3 core/plots.py OUTPUT GROUP [GROUP ...] [--ratio] [--z Z ...] [--single]
    e.g. plots.py ensemble/all_spectra.pdf 'results/ensemble_100seeds/*'
         plots.py scans/mesh.pdf results/scans/planck/fiducial_GR_seed1001_normal 'results/scans/planck_mesh/*' --ratio
         plots.py ensemble 'results/ensemble_100seeds/*' --single
    --ratio divides every group by the first, --z gives the redshifts (default 0), --single writes one file per
    spectrum into the folder OUTPUT instead of one PDF.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from spectra import NAMES, PAIRS, ROOT, group_figures, label, pages_varying_one_parameter  # noqa: E402

plt.rcParams["figure.max_open_warning"] = 0  # The pages of a PDF are all kept open until it is saved
OPTIONS = ("ratio", "kmin", "kmax", "line", "ylabel", "ylim", "band")  # Of a figure, passed on to the plot functions
ONE_PAGE = 10  # Figures with at most this many curves (one per colour) are drawn on a single page
LINESTYLES = ["-", "--", ":", "-."]
STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 12, "axes.labelsize": 14}  # of save_single
# The colours of the analysis figures (studies/): ink, muted text, grid lines, and the accents
INK, MUTED, GRID, BLUE, ORANGE, PURPLE = "#0b0b0b", "#52514e", "#e6e5e0", "#2a78d6", "#eb6834", "#9467bd"


def style(ax, muted=False):
    """The analysis figures' axes: a light grid, no top and right frame (muted: grey ticks and frame)."""
    ax.grid(True, color=GRID, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if muted:
        ax.tick_params(colors=MUTED, labelsize=8)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)


def pdf(filename):
    """A multi-page PDF figures/<filename> (folders created): with pdf("x.pdf") as out: out.savefig(fig)."""
    path = os.path.join(ROOT, "figures", filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return PdfPages(path)


def draw(ax, curve, p, style, ratio, kmin, kmax, alpha):
    """Spectrum p of a curve: |P| (or with ratio the value itself) between kmin and kmax, with its error as a band."""
    k = curve["k"]
    shown = (k >= kmin) & (k <= kmax)
    P = curve["P"][p] if ratio else np.abs(curve["P"][p])
    ax.plot(k[shown], P[shown], lw=1, label=curve["label"], **style)
    if curve.get("error") is not None:
        error = curve["error"][p]
        ax.fill_between(k[shown], (P - error)[shown], (P + error)[shown], color=style["color"], alpha=alpha, lw=0)


def finish_axis(ax, ratio, line, ylim, band):
    """Log k axis; |P| on a log axis, or for ratios a linear one with a horizontal line at line (1 for ratios, 0 for
    differences), y range ylim, else the 2-98th percentile of the lines (always including the horizontal line), so a
    single spike, e.g. where a spectrum crosses zero, does not flatten the panel; band: a grey band line +- band."""
    ax.set_xscale("log")
    if not ratio:
        ax.set_yscale("log")
        return
    y = np.concatenate([l.get_ydata() for l in ax.get_lines()] or [[]])
    ax.axhline(line, color="k", lw=0.8)
    if band:
        ax.axhspan(line - band, line + band, color="0.88", lw=0, zorder=0)
    if ylim:
        ax.set_ylim(*ylim)
    elif np.isfinite(y).any():
        low, high = np.percentile(y[np.isfinite(y)], [2, 98])
        low, high = min(low, line), max(high, line)
        ax.set_ylim(low - 0.05 * (high - low), high + 0.05 * (high - low))


def plot_page(curves, title="", ratio=False, kmin=0.0, kmax=np.inf, line=1.0, ylabel="ratio", ylim=None, band=None):
    """A page with one panel per spectrum, the upper triangle of a 5 x 5 grid, and one line per curve."""
    fig, axes = plt.subplots(5, 5, figsize=(16, 10), sharex=True)
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.07, top=0.93, wspace=0.3, hspace=0.35)
    for ax in axes.flat:
        ax.axis("off")  # Panels below the diagonal stay empty
    for p, (i, j) in enumerate(PAIRS):
        ax = axes[i, j]
        for n, curve in enumerate(curves):
            draw(ax, curve, p, {"color": f"C{n % 10}", **{key: curve[key] for key in ("color", "ls") if key in curve}},
                 ratio, kmin, kmax, alpha=0.2)
        ax.axis("on")
        ax.set_title(rf"${NAMES[i]} \times {NAMES[j]}$", fontsize=10, pad=3)
        ax.tick_params(labelbottom=(i == j), labelsize=8)  # x labels only on the bottom panel of each column
        finish_axis(ax, ratio, line, ylim, band)
    # Legend in the empty lower-left triangle
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.05, 0.07), fontsize=10)
    fig.suptitle(title, y=0.99)
    fig.supxlabel(r"$k\ [h/\mathrm{Mpc}]$", y=0.01)
    fig.supylabel(ylabel if ratio else r"$|P_{ij}(k)|\ [(\mathrm{Mpc}/h)^3]$", x=0.01)
    return fig


def plot_single(curves, p, title="", ratio=False, kmin=0.0, kmax=np.inf, line=1.0, ylabel="ratio", ylim=None,
                band=None):
    """Spectrum number p (of spectra.PAIRS) of every curve in one figure (line styles change after every 10 colours)."""
    i, j = PAIRS[p]
    fig, ax = plt.subplots(figsize=(10, 7))
    for n, curve in enumerate(curves):
        draw(ax, curve, p, {"color": f"C{n % 10}", "ls": LINESTYLES[n // 10 % 4],
                            **{key: curve[key] for key in ("color", "ls") if key in curve}}, ratio, kmin, kmax, 0.05)
    finish_axis(ax, ratio, line, ylim, band)
    ax.set_title(rf"$P_{{{i}{j}}}$: ${NAMES[i]} \times {NAMES[j]}$" + (f"\n{title}" if title else ""))
    ax.set_xlabel(r"Wavenumber $k\ [h/\mathrm{Mpc}]$")
    ax.set_ylabel(ylabel if ratio else rf"$|P_{{{i}{j}}}(k)|\ [(\mathrm{{Mpc}}/h)^3]$")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    fig.tight_layout()
    return fig


def save(figures, filename, verbose=True):
    """Save matplotlib figures as the pages of one PDF, figures/<filename> (nothing if there are none)."""
    if not figures:
        return
    path = os.path.join(ROOT, "figures", filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with PdfPages(path) as pdf:
        for fig in figures:
            pdf.savefig(fig)
            plt.close(fig)
    if verbose:
        print(f"Saved {path} ({len(figures)} pages)")


def save_pages(figures, filename):
    """figures/<filename>: the figures (from spectra.py), each on one page if it has at most ONE_PAGE curves, else
    split into pages of at most 6 lines, where only one parameter varies."""
    pages = []
    for figure in figures:
        curves = figure["curves"]
        if isinstance(curves, dict) and len(curves) <= ONE_PAGE:  # Labelled by all their parameter values
            split = [("", [{**curve, "label": label(values, figure["names"]) + curve.get("info", "")}
                           for values, curve in sorted(curves.items())])]
            if len(figure["names"]) == 2:  # Colour by the first parameter, line style by the second
                first, second = (sorted({values[n] for values in curves}) for n in (0, 1))
                for curve, values in zip(split[0][1], sorted(curves)):
                    curve.update(color=f"C{first.index(values[0]) % 10}", ls=LINESTYLES[second.index(values[1]) % 4])
        elif isinstance(curves, dict):
            split = pages_varying_one_parameter(curves, figure["names"])
        else:
            split = [("", curves[start:start + 6]) for start in range(0, len(curves), 6)]
        for subtitle, page in split:
            title = ": ".join(text for text in (figure["title"], subtitle) if text)
            pages.append(plot_page(page + figure.get("extra", []), title,
                                   **{key: figure[key] for key in OPTIONS if key in figure}))
    save(pages, filename)


def save_single(figures, folder):
    """figures/<folder>/P_ij.pdf for each spectrum, with a page per figure (from spectra.py) holding all its curves."""
    pages = []
    for figure in figures:
        curves = figure["curves"]
        if isinstance(curves, dict):  # Label by the values that differ from the fiducial
            curves = [{**curve, "label": label(values, figure["names"], figure.get("fiducial")) + curve.get("info", "")}
                      for values, curve in curves.items()]
        if curves:
            pages.append((figure["title"], curves + figure.get("extra", []),
                          {key: figure[key] for key in OPTIONS if key in figure}))
    with plt.rc_context(STYLE):
        for p, (i, j) in enumerate(PAIRS):
            save([plot_single(curves, p, title, **options) for title, curves, options in pages],
                 f"{folder}/P_{i}{j}.pdf", verbose=False)
    if pages:
        print(f"Saved figures/{folder}/P_ij.pdf (15 files, {len(pages)} pages each)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--ratio", action="store_true")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--z", type=float, nargs="+", default=[0.0])
    args = parser.parse_args()
    (save_single if args.single else save_pages)(group_figures(args.groups, args.z, args.ratio), args.output)
