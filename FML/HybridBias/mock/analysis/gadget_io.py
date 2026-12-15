"""Reading GADGET-4 output (HDF5 snapshots and FoF/SUBFIND catalogues) and the run's cosmology.

A run folder holds snapdir_NNN/snapshot_NNN.*.hdf5, groups_NNN/fof_subhalo_tab_NNN.*.hdf5, powerspecs/ and
parameters-usedvalues. Units: lengths Mpc/h (comoving), masses 1e10 Msun/h in the files (converted to Msun/h here).
"""
import glob
import os

import h5py
import numpy as np
from scipy.integrate import solve_ivp


def snapshot_numbers(run):
    """The output numbers that have a snapshot."""
    return sorted(int(d.rsplit("_", 1)[1]) for d in glob.glob(os.path.join(run, "snapdir_*")))


def header(run, i):
    """Header of snapshot i (BoxSize, Time, Redshift, MassTable, NumPart_Total, ...)."""
    files = sorted(glob.glob(os.path.join(run, f"snapdir_{i:03d}", f"snapshot_{i:03d}.*.hdf5")))
    return dict(h5py.File(files[0])["Header"].attrs)


def parameters(run):
    """The run's parameters (parameters-usedvalues) as a dict of strings."""
    out = {}
    for line in open(os.path.join(run, "parameters-usedvalues")):
        words = line.split()
        if len(words) >= 2:
            out[words[0]] = words[1]
    return out


def particle_mass(run, i):
    """Mass of one particle (Msun/h)."""
    return header(run, i)["MassTable"][1] * 1e10


def particle_positions(run, i, chunk=20_000_000):
    """Yield the particle positions of snapshot i (Mpc/h, float32 arrays of shape [n, 3]) in chunks, file by file."""
    for f in sorted(glob.glob(os.path.join(run, f"snapdir_{i:03d}", f"snapshot_{i:03d}.*.hdf5"))):
        with h5py.File(f) as h:
            coordinates = h["PartType1/Coordinates"]
            for start in range(0, coordinates.shape[0], chunk):
                yield coordinates[start:start + chunk].astype(np.float32)


def read_catalogue(run, i, group_fields, subhalo_fields):
    """FoF groups and SUBFIND subhalos of output i: two dicts of arrays (all files joined).
    Masses converted to Msun/h; GroupVel converted to the peculiar velocity in km/s (GADGET stores a^2 dx/dt for the
    groups; SubhaloVel is already peculiar)."""
    files = sorted(glob.glob(os.path.join(run, f"groups_{i:03d}", f"fof_subhalo_tab_{i:03d}.*.hdf5")))
    a = h5py.File(files[0])["Header"].attrs["Time"]
    groups = {name: [] for name in group_fields}
    subhalos = {name: [] for name in subhalo_fields}
    for f in files:
        with h5py.File(f) as h:
            for name in group_fields:
                if "Group" in h and name in h["Group"]:
                    groups[name].append(h["Group"][name][:])
            for name in subhalo_fields:
                if "Subhalo" in h and name in h["Subhalo"]:
                    subhalos[name].append(h["Subhalo"][name][:])
    groups = {name: np.concatenate(value) for name, value in groups.items()}
    subhalos = {name: np.concatenate(value) for name, value in subhalos.items()}
    for table in (groups, subhalos):
        for name in table:
            if "Mass" in name or name.startswith("Group_M_"):
                table[name] = table[name] * 1e10
    if "GroupVel" in groups:
        groups["GroupVel"] = groups["GroupVel"] / a
    return groups, subhalos


def growth_factor(a_out, om, w0=-1.0, wa=0.0):
    """Linear growth D(a) of a flat universe with matter and w0wa dark energy, no radiation (as GADGET-4 with the w0wa
    patch); D = a early on. From D'' + (3/a + E'/E) D' = 1.5 Omega_m(a) / a^2 D."""
    def E2(a):
        return om / a**3 + (1 - om) * a**(-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))

    def rhs(a, y):
        h = 1e-6 * a
        dlnE = (np.log(E2(a + h)) - np.log(E2(a - h))) / (4 * h)
        return [y[1], -(3 / a + dlnE) * y[1] + 1.5 * om / a**3 / E2(a) / a**2 * y[0]]

    a_out = np.atleast_1d(a_out)
    order = np.argsort(a_out)
    sol = solve_ivp(rhs, [1e-4, max(1.0, a_out.max())], [1e-4, 1.0], t_eval=a_out[order], rtol=1e-10, atol=1e-16)
    D = np.empty_like(a_out, dtype=float)
    D[order] = sol.y[0]
    return D
