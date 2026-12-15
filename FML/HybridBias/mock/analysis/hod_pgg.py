#!/usr/bin/env python3
"""Galaxies from the halos with an HOD, and their real-space power spectra P_gg, P_gm and P_mm.

    python3 hod_pgg.py RUN_FOLDER [--ngrid 512] [--nbar 5e-4] [--sigma 0.25] [--m1-over-mmin 10] [--alpha 1.0]
                                  [--outputs 0,1,...] [--no-matter]

Reads the compact catalogues of halo_catalogue.py (RUN_FOLDER/halos/) and the snapshots (for the matter field).
Writes, per output, RUN_FOLDER/galaxies/galaxies_zZ.ZZZ.hdf5 and RUN_FOLDER/galaxies/pk_zZ.ZZZ.txt, and the figure
RUN_FOLDER/galaxies/pk_galaxies.png.

HOD (Zheng et al. 2007), halo mass M = M200m in Msun/h:
    <N_cen>(M) = 1/2 [1 + erf((log10 M - log10 M_min) / sigma)]
    <N_sat>(M) = <N_cen>(M) ((M - M_0) / M_1)^alpha  for M > M_0,  with M_0 = M_min and M_1 = (m1-over-mmin) M_min
Centrals (Bernoulli) at the halo's potential minimum with the halo's velocity; satellites (Poisson) on an NFW profile
inside R200m with the concentration of Duffy et al. 2008 (200m, full sample), velocity = halo velocity + an isotropic
Gaussian with sigma_1D = sqrt(G M200m / (2 R200m)) (approximate; only for redshift space later). M_min is solved at
each redshift for the number density nbar, so every redshift has the same shot noise.

Power spectra: CIC on an ngrid^3 mesh with interlacing (two meshes shifted by half a cell), CIC window divided out,
bins of width k_f = 2 pi / L from k_f/2, each bin's k the mean over its modes. P_gg is given with and without the
Poisson shot noise 1 / nbar; P_mm without subtraction (the particle shot noise L^3 / N_part is far below P_mm here).
"""
import argparse
import glob
import os
import sys

import h5py
import matplotlib
import numpy as np
from scipy.special import erf, lambertw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gadget_io  # noqa: E402

G_NEWTON = 4.30091e-9  # Mpc (km/s)^2 / Msun
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


# ------------------------------------------------------------------------------------------------------ the HOD
def mean_occupation(m, log_mmin, args):
    """<N_cen>, <N_sat> of halos of mass m."""
    n_cen = 0.5 * (1 + erf((np.log10(m) - log_mmin) / args.sigma))
    m0, m1 = 10**log_mmin, args.m1_over_mmin * 10**log_mmin
    n_sat = n_cen * (np.clip(m - m0, 0, None) / m1)**args.alpha
    return n_cen, n_sat


def solve_mmin(m, volume, args):
    """log10 M_min for which the expected number density of galaxies is args.nbar (bisection)."""
    lo, hi = 10.0, 16.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        n_cen, n_sat = mean_occupation(m, mid, args)
        if (n_cen + n_sat).sum() / volume > args.nbar:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def nfw_radii(c, rng):
    """Random radii in units of R200m from NFW profiles with concentrations c, truncated at R200m. Inverse of the
    enclosed mass m(x) = ln(1 + c x) - c x / (1 + c x): with p = u m(c), 1 + c x = -1 / W0(-exp(-p - 1))."""
    p = rng.random(len(c)) * (np.log(1 + c) - c / (1 + c))
    return (-1 / np.real(lambertw(-np.exp(-p - 1), 0)) - 1) / c


def populate(cat, args, rng):
    """Galaxies of one catalogue: dict of arrays, and the HOD's log10 M_min."""
    with h5py.File(cat) as h:
        box, a, z = h.attrs["box"], h.attrs["a"], h.attrs["redshift"]
        m, r = h["halos/m200m"][:], h["halos/r200m"][:]
        pos, vel = h["halos/pos"][:].astype(np.float64), h["halos/vel"][:].astype(np.float64)
    good = m > 0
    index = np.where(good)[0]
    m, r, pos, vel = m[good], r[good], pos[good], vel[good]
    log_mmin = solve_mmin(m, box**3, args)
    n_cen, n_sat = mean_occupation(m, log_mmin, args)

    is_cen = rng.random(len(m)) < n_cen
    n_sat_draw = rng.poisson(n_sat)
    host = np.repeat(np.arange(len(m)), n_sat_draw)

    c = 10.14 * (m[host] / 2e12)**(-0.081) * (1 + z)**(-1.01)
    radius = nfw_radii(c, rng) * r[host]
    direction = rng.normal(size=(len(host), 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    sat_pos = (pos[host] + radius[:, None] * direction) % box
    sigma_1d = np.sqrt(G_NEWTON * m[host] / (2 * a * r[host]))  # r200m comoving Mpc/h -> physical a r / h; M / h
    sat_vel = vel[host] + sigma_1d[:, None] * rng.normal(size=(len(host), 3))

    galaxies = {"pos": np.vstack([pos[is_cen], sat_pos]).astype(np.float32),
                "vel": np.vstack([vel[is_cen], sat_vel]).astype(np.float32),
                "central": np.concatenate([np.ones(is_cen.sum(), bool), np.zeros(len(host), bool)]),
                "halo": np.concatenate([index[is_cen], index[host]]),
                "halo_m200m": np.concatenate([m[is_cen], m[host]]).astype(np.float32)}
    return galaxies, log_mmin, box, z


# ---------------------------------------------------------------------------------------------- power spectra
def cic_mesh(chunks, ngrid, box, shift):
    """Number of objects per cell (CIC) on an ngrid^3 mesh; positions shifted by shift cells (0 or 0.5)."""
    mesh = np.zeros(ngrid**3)
    cell = box / ngrid
    for pos in chunks:
        x = pos / cell + shift
        i0 = np.floor(x).astype(np.int64)
        f = x - i0
        for dx in (0, 1):
            wx = f[:, 0] if dx else 1 - f[:, 0]
            ix = (i0[:, 0] + dx) % ngrid
            for dy in (0, 1):
                wy = f[:, 1] if dy else 1 - f[:, 1]
                iy = (i0[:, 1] + dy) % ngrid
                for dz in (0, 1):
                    wz = f[:, 2] if dz else 1 - f[:, 2]
                    iz = (i0[:, 2] + dz) % ngrid
                    mesh += np.bincount((ix * ngrid + iy) * ngrid + iz, weights=wx * wy * wz, minlength=ngrid**3)
    return mesh.reshape(ngrid, ngrid, ngrid)


def density_modes(chunks_factory, ngrid, box):
    """Fourier modes of the density contrast (interlaced CIC, window divided out), numpy rfftn convention."""
    k1 = 2 * np.pi * np.fft.fftfreq(ngrid, d=box / ngrid)
    kz = 2 * np.pi * np.fft.rfftfreq(ngrid, d=box / ngrid)
    modes = []
    for shift in (0.0, 0.5):
        mesh = cic_mesh(chunks_factory(), ngrid, box, shift)
        mesh = mesh / mesh.mean() - 1
        modes.append(np.fft.rfftn(mesh))
        del mesh
    cell = box / ngrid
    phase = np.exp(0.5j * cell * (k1[:, None, None] + k1[None, :, None] + kz[None, None, :]))
    delta = 0.5 * (modes[0] + modes[1] * phase)
    del modes, phase
    window = (np.sinc(k1 * cell / (2 * np.pi))[:, None, None] * np.sinc(k1 * cell / (2 * np.pi))[None, :, None]
              * np.sinc(kz * cell / (2 * np.pi))[None, None, :])**2  # np.sinc(x) = sin(pi x) / (pi x)
    return delta / window


def bin_power(delta_a, delta_b, ngrid, box):
    """P_ab(k) in bins of width k_f: mean k, P, number of modes (the half-space of rfftn counted twice except kz = 0
    and the Nyquist plane)."""
    k1 = 2 * np.pi * np.fft.fftfreq(ngrid, d=box / ngrid)
    kz = 2 * np.pi * np.fft.rfftfreq(ngrid, d=box / ngrid)
    kmag = np.sqrt(k1[:, None, None]**2 + k1[None, :, None]**2 + kz[None, None, :]**2)
    weight = np.full(len(kz), 2.0)
    weight[0] = weight[-1] = 1.0
    weight = np.broadcast_to(weight[None, None, :], kmag.shape)
    power = (delta_a * np.conj(delta_b)).real * box**3 / ngrid**6
    kf = 2 * np.pi / box
    which = np.floor(kmag / kf + 0.5).astype(np.int64).ravel()  # bin j holds (j - 1/2) kf <= k < (j + 1/2) kf
    nbins = ngrid // 2
    w = weight.ravel()
    count = np.bincount(which, weights=w, minlength=nbins + 1)[1:nbins + 1]
    k_mean = np.bincount(which, weights=w * kmag.ravel(), minlength=nbins + 1)[1:nbins + 1] / count
    p_mean = np.bincount(which, weights=w * power.ravel(), minlength=nbins + 1)[1:nbins + 1] / count
    return k_mean, p_mean, count


# --------------------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run")
    parser.add_argument("--ngrid", type=int, default=512)
    parser.add_argument("--nbar", type=float, default=5e-4, help="galaxy number density (h/Mpc)^3")
    parser.add_argument("--sigma", type=float, default=0.25, help="sigma_logM")
    parser.add_argument("--m1-over-mmin", type=float, default=10.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--outputs", default=None, help="comma-separated snapshot numbers (default: all with halos)")
    parser.add_argument("--no-matter", action="store_true", help="skip P_gm and P_mm (no snapshot reading)")
    args = parser.parse_args()

    out = os.path.join(args.run, "galaxies")
    os.makedirs(out, exist_ok=True)
    cats = sorted(((h5py.File(f).attrs["redshift"], f) for f in glob.glob(os.path.join(args.run, "halos", "halos_z*.hdf5"))), reverse=True)
    if args.outputs is not None:
        wanted = {int(s) for s in args.outputs.split(",")}
        cats = [(z, f) for z, f in cats if h5py.File(f).attrs["snapshot"] in wanted]

    results = []
    for number, (z, cat) in enumerate(cats):
        snapshot = int(h5py.File(cat).attrs["snapshot"])
        rng = np.random.default_rng(1000 + snapshot)
        galaxies, log_mmin, box, _ = populate(cat, args, rng)
        n_gal = len(galaxies["pos"])
        nbar = n_gal / box**3
        f_sat = 1 - galaxies["central"].mean()
        with h5py.File(os.path.join(out, f"galaxies_z{z:.3f}.hdf5"), "w") as f:
            for name, value in galaxies.items():
                f.create_dataset(name, data=value)
            f.attrs.update(box=box, redshift=z, nbar=nbar, log10_mmin=log_mmin, sigma_logm=args.sigma,
                           log10_m0=log_mmin, log10_m1=log_mmin + np.log10(args.m1_over_mmin), alpha=args.alpha,
                           mass_definition="M200m (Msun/h)", hod="Zheng et al. 2007", satellite_profile="NFW, Duffy+08 c200m")

        delta_g = density_modes(lambda: [galaxies["pos"]], args.ngrid, box)
        k, p_gg, n_modes = bin_power(delta_g, delta_g, args.ngrid, box)
        columns = [k, n_modes, p_gg, p_gg - 1 / nbar]
        names = ["k (h/Mpc)", "modes", "P_gg", "P_gg - 1/nbar"]
        if not args.no_matter:
            delta_m = density_modes(lambda: gadget_io.particle_positions(args.run, snapshot), args.ngrid, box)
            _, p_gm, _ = bin_power(delta_g, delta_m, args.ngrid, box)
            _, p_mm, _ = bin_power(delta_m, delta_m, args.ngrid, box)
            del delta_m
            columns += [p_gm, p_mm]
            names += ["P_gm", "P_mm"]
        del delta_g
        header = (f"Real-space power spectra (Mpc/h)^3 at z = {z:.3f}, {box:g} Mpc/h box, {args.ngrid}^3 CIC mesh with "
                  f"interlacing\nGalaxies: {n_gal}, nbar = {nbar:.4e} (h/Mpc)^3 (shot noise {1 / nbar:.1f}), satellite "
                  f"fraction {f_sat:.3f}; HOD log10 Mmin = {log_mmin:.3f}, sigma = {args.sigma}, M1/Mmin = "
                  f"{args.m1_over_mmin}, alpha = {args.alpha}\n" + "  ".join(names))
        np.savetxt(os.path.join(out, f"pk_z{z:.3f}.txt"), np.column_stack(columns), header=header, fmt="%.6e")
        low = (k > 0.01) & (k < 0.05)
        summary = f"z = {z:.3f}: {n_gal} galaxies, nbar {nbar:.3e}, f_sat {f_sat:.3f}, log10 Mmin {log_mmin:.3f}"
        if not args.no_matter:
            b_gm = np.sum(n_modes[low] * p_gm[low]) / np.sum(n_modes[low] * p_mm[low])
            summary += f", bias P_gm/P_mm at k < 0.05: {b_gm:.3f}"
        print(summary, flush=True)
        results.append((z, dict(zip(names, columns)), nbar))

    plot(results, os.path.join(out, "pk_galaxies.png"))


def plot(results, path):
    with_matter = "P_mm" in results[0][1]
    fig, axes = plt.subplots(1, 2 if with_matter else 1, figsize=(13 if with_matter else 7, 5.5), constrained_layout=True,
                             squeeze=False)
    left = axes[0][0]
    for color, (z, p, nbar) in zip(COLORS, results):
        sel = p["k (h/Mpc)"] < 1.0
        left.loglog(p["k (h/Mpc)"][sel], p["P_gg - 1/nbar"][sel], color=color, lw=1.5, label=f"z = {z:.2f}")
        left.axhline(1 / nbar, color=color, lw=0.8, ls=":")
        if with_matter:
            right = axes[0][1]
            right.semilogx(p["k (h/Mpc)"][sel], p["P_gm"][sel] / p["P_mm"][sel], color=color, lw=1.5, label=f"P_gm / P_mm, z = {z:.2f}")
            right.semilogx(p["k (h/Mpc)"][sel], np.sqrt(np.clip(p["P_gg - 1/nbar"][sel], 0, None) / p["P_mm"][sel]), color=color,
                           lw=1, ls="--")
    left.axvline(0.6, color="#888", lw=1, ls="--")
    left.set_xlabel("k  (h/Mpc)")
    left.set_ylabel("P_gg - 1/nbar  ((Mpc/h)^3)")
    left.set_title("Galaxy power spectrum (dotted: shot noise 1/nbar)")
    left.legend()
    if with_matter:
        right.axvline(0.6, color="#888", lw=1, ls="--")
        right.set_xlabel("k  (h/Mpc)")
        right.set_ylabel("bias")
        right.set_title("P_gm / P_mm (solid) and sqrt((P_gg - 1/nbar) / P_mm) (dashed)")
        right.legend(fontsize=8)
    for ax in axes[0]:
        ax.grid(alpha=0.25)
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
