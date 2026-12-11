#!/usr/bin/env python3
"""COLA (FML/SimulationCode, the emulator's settings) at the GADGET-4 mu test's setup: 256^3 particles in 256 Mpc/h
(the production spacing), force mesh 512^3, 30 steps from z = 20, Planck with sigma8 = 0.8111, GR and
mu(a) = 1 + 0.5 a^2 from the same GR initial conditions; seed 1001, fixed amplitude, normal and reversed phases.

    python3 mock/tests/cola_mu_compare.py [--dry-run]        (from FML/HybridBias)

Runs in results/tests/gadget_mu_compare/<GR|mu>_<normal|reversed>/.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from core import runs  # noqa: E402

FOLDER = "tests/gadget_mu_compare"
REDSHIFTS = [1.0, 0.5, 0.0]
SETTINGS = dict(simulation_boxsize=256.0, particle_Npart_1D=256, force_nmesh=512, pofk_nmesh=256, hybridbias_nmesh=256,
                hybridbias_zeldovich=False, hybridbias_zeldovich_field=False, output_redshifts=REDSHIFTS,
                timestep_nsteps=runs.steps_per_interval(30, REDSHIFTS), ic_random_seed=1001, ic_fix_amplitude=True)

input_file = os.path.join(runs.ROOT, "results", FOLDER, "input_power.txt")
cosmology = {**runs.PLANCK, "ic_input_redshift": 0.0, **{k: SETTINGS[k] for k in ("particle_Npart_1D", "simulation_boxsize")}}
if not os.path.exists(input_file):
    A_s = runs.write_input_power_sigma8(cosmology, 0.8111, input_file)
else:
    A_s = float(open(input_file.removesuffix(".txt") + "_class.ini").read().split("A_s = ")[1].split()[0])
print("A_s for sigma8 = 0.8111:", A_s)

for model, gravity in [("GR", "GR"), ("mu", (0.5, 2.0))]:
    for phase in ("normal", "reversed"):
        runs.run(f"{FOLDER}/{model}_{phase}", 16, **SETTINGS, **runs.gravity_parameters(gravity),
                 **{**runs.PLANCK, "cosmology_As": A_s}, ic_type_of_input="powerspectrum", ic_input_filename=input_file,
                 ic_reverse_phases=phase == "reversed")
runs.summary()
