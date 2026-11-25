#!/usr/bin/env python3
"""Cost and effect of 10 output redshifts in 0 <= z <= 1.5 (Hans's suggestion, as in BACCO) and of the Zel'dovich
control variate, at production settings (run_production.py). Same cosmology, mu model and initial conditions as
results/production_regress (c000: GR and mu2, outputs z = 1 and 0), so the 2-output runs there are the reference.

    python3 scripts/test_ten_redshifts.py VARIANT      (one run per node; VARIANT = GR, mu2 or GR_nocv)
Results in results/ten_redshifts/<VARIANT>/; analysis: scripts/plot_ten_redshifts.py.
"""
import os
import sys
import time

import numpy as np

import run_production as rp
import runs

REDSHIFTS = [round(z, 3) for z in np.linspace(1.5, 0.0, 10)]
REFERENCE = os.path.join(runs.ROOT, "results", "production_regress")
NO_CV = {"hybridbias_zeldovich_field": False, "hybridbias_zeldovich": False}

if __name__ == "__main__":
    variant = sys.argv[1]
    model = variant.split("_")[0]
    row = next(r for r in rp.read_design(os.path.join(REFERENCE, "design.txt")) if r[1] == model)
    _, _, _, _, _, A, n, _ = row
    gravity = {"gravity_model": "GR"} if model == "GR" else {
        "gravity_model": "mu", "gravity_model_mu_parametrization": "powerlaw", "gravity_model_mu_powerlaw_params": [A, n]}
    params = {**rp.cosmology(row), **gravity, "ic_type_of_input": "powerspectrum",
              "ic_input_filename": rp.input_file(REFERENCE, row[0]), "ic_random_seed": rp.SEED,
              "ic_fix_amplitude": True, "ic_reverse_phases": False, "output_redshifts": REDSHIFTS,
              "timestep_nsteps": runs.steps_per_interval(30, REDSHIFTS), **(NO_CV if "nocv" in variant else {})}
    print(time.strftime("%F %T"), os.uname().nodename, variant, "redshifts", REDSHIFTS, "steps",
          params["timestep_nsteps"], flush=True)
    runs.run(f"ten_redshifts/{variant}", ntasks=64, **params)
