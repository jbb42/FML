#!/usr/bin/env python3
"""Compact halo catalogues: one HDF5 file per output with the FoF halos and SUBFIND subhalos.

    python3 halo_catalogue.py RUN_FOLDER            writes RUN_FOLDER/halos/halos_zZ.ZZZ.hdf5

Each file has the groups /halos and /subhalos (one entry per halo or subhalo, all FoF groups with >= 20 particles) and
attributes with the box, redshift, scale factor, particle mass and cosmology. Units: positions Mpc/h (comoving),
masses Msun/h, radii Mpc/h (comoving), velocities km/s (peculiar), Vmax km/s.

halos:     pos (potential minimum), vel (mean of the particles), mass_fof, npart, m200m, r200m (200 x mean density),
           m200c, r200c (200 x critical), mvir, rvir (Bryan & Norman overdensity), nsubs, first_sub (index into
           subhalos, -1 if none)
subhalos:  pos (potential minimum), vel, mass, npart, vmax, rvmax, rhalf (half-mass radius), halo (index into halos),
           rank (0 = the central subhalo of its halo), id_mostbound
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gadget_io  # noqa: E402

HALO_FIELDS = {"pos": "GroupPos", "vel": "GroupVel", "mass_fof": "GroupMass", "npart": "GroupLen",
               "m200m": "Group_M_Mean200", "r200m": "Group_R_Mean200", "m200c": "Group_M_Crit200",
               "r200c": "Group_R_Crit200", "mvir": "Group_M_TopHat200", "rvir": "Group_R_TopHat200",
               "nsubs": "GroupNsubs", "first_sub": "GroupFirstSub"}
SUBHALO_FIELDS = {"pos": "SubhaloPos", "vel": "SubhaloVel", "mass": "SubhaloMass", "npart": "SubhaloLen",
                  "vmax": "SubhaloVmax", "rvmax": "SubhaloVmaxRad", "rhalf": "SubhaloHalfmassRad",
                  "halo": "SubhaloGroupNr", "rank": "SubhaloRankInGr", "id_mostbound": "SubhaloIDMostbound"}
COSMOLOGY = ["Omega0", "OmegaLambda", "OmegaBaryon", "HubbleParam", "Sigma8", "DarkEnergyW0", "DarkEnergyWa", "Seed"]


def write(run, i, out_folder):
    groups, subhalos = gadget_io.read_catalogue(run, i, HALO_FIELDS.values(), SUBHALO_FIELDS.values())
    head = gadget_io.header(run, i)
    z = abs(head["Redshift"])
    path = os.path.join(out_folder, f"halos_z{z:.3f}.hdf5")
    with h5py.File(path, "w") as f:
        for group, fields, table in (("halos", HALO_FIELDS, groups), ("subhalos", SUBHALO_FIELDS, subhalos)):
            g = f.create_group(group)
            for name, gadget_name in fields.items():
                g.create_dataset(name, data=table[gadget_name])
        f.attrs.update(box=head["BoxSize"], redshift=z, a=head["Time"], particle_mass=gadget_io.particle_mass(run, i),
                       snapshot=i, run=os.path.abspath(run))
        parameters = gadget_io.parameters(run)
        for name in COSMOLOGY:
            if name in parameters:
                f.attrs[name] = float(parameters[name])
    print(f"z = {z:.3f}: {len(groups['GroupLen'])} halos, {len(subhalos['SubhaloLen'])} subhalos -> {path}")


def main():
    run = sys.argv[1]
    out_folder = os.path.join(run, "halos")
    os.makedirs(out_folder, exist_ok=True)
    for i in gadget_io.snapshot_numbers(run):
        if os.path.isdir(os.path.join(run, f"groups_{i:03d}")):
            write(run, i, out_folder)


if __name__ == "__main__":
    main()
