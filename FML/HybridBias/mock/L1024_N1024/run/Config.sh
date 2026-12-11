# GADGET-4 compile-time options, production run (simulation): 1024^3 in 1024 Mpc/h, outputs at exact times, no halo finding
PERIODIC
SELFGRAVITY
RANDOMIZE_DOMAINCENTER
NTYPES=2
NSOFTCLASSES=1
LEAN
# TreePM: PM mesh twice the particle grid; the PM force gets its own (longer) step (no TREEPM_NOTIMESPLIT)
PMGRID=2048
# Integer positions (uniform precision in the box) and double precision where it matters
POSITIONS_IN_32BIT
DOUBLEPRECISION=2
# Halo finding at every output: FoF (b = 0.2, >= 20 particles) + SUBFIND (subhaloes, SO masses)
# FOF   (not allowed with OUTPUT_NON_SYNCHRONIZED_ALLOWED: halo finding in postprocessing)
# FOF_GROUP_MIN_LEN=20
# SUBFIND
# The matter P(k) at every output
POWERSPEC_ON_OUTPUT
# Outputs exactly at the requested times (particles drifted there), not at the nearest synchronisation point
OUTPUT_NON_SYNCHRONIZED_ALLOWED
# Initial conditions: 2LPT on a grid of 1024^3 particles
NGENIC=1024
NGENIC_2LPT
CREATE_GRID
IDS_32BIT
