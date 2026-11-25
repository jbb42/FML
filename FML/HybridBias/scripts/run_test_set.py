#!/usr/bin/env python3
"""A held-out test set of full-resolution simulations for the emulator: exactly the production setup
(run_production.py), but its own design (another seed), so none of its points is in the training set; z = 0 only.

    python3 scripts/run_test_set.py N        e.g. 20 (on every node to use, as run_production.py)
Results in results/test_set/.
"""
import sys

import run_production as rp

if __name__ == "__main__":
    rp.REDSHIFTS = [0.0]
    rp.main("test_set", int(sys.argv[1]), design_seed=31415)
