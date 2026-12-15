# Mock data: GADGET-4 simulation → halos → galaxies → P_gg → MCMC with the hybrid-bias emulator

Step 1 (this folder): an N-body simulation of a known cosmology with halo catalogues, set up and tested with GADGET-4.
Simulation output is on `/mn/stornext/d8/data/jonasbbe/gadget_mock/<run>` (not in git).

## GADGET-4

- `gadget4/`: git submodule, upstream GADGET-4 (https://gitlab.mpcdf.mpg.de/vrs/gadget4.git) at commit `c64a4a2`.
  Get it with `git submodule update --init FML/HybridBias/mock/gadget4`.
- `gadget4_w0wa.patch`: w0wa (CPL) dark energy in the background, smooth (no perturbations); new required parameters
  `DarkEnergyW0`, `DarkEnergyWa` (-1, 0 is LCDM). Apply with `git am ../gadget4_w0wa.patch` inside `gadget4/`.
  It changes `E_of_a` and `E_of_a_diff` in `src/time_integration/driftfac.h`, which gives the drift/kick factors,
  the linear growth (and so NGenIC's sigma8 normalisation) and Omega_m(a) for w0wa; `subfind_so.cc` and
  `second_order_ics.cc` take Omega_m(a) from there instead of LCDM formulas.
- The builds here were made from `~/local/src/gadget4`, branch `w0wa` (= c64a4a2 + this patch), with a
  `Makefile.systype` containing `SYSTYPE="Generic-gcc"` (system gcc/MPI/FFTW/GSL/HDF5, `-O3 -march=native`):
  `make -j32 DIR=<folder with Config.sh>` in the source folder, on the node type that runs it (EPYC builds for
  euclid22-32, separate builds for euclid21). The tests before the w0wa patch used plain c64a4a2.

## Production run 1: `L1024_N1024/` (set up, not yet run)

1024^3 particles in 1024 Mpc/h (particle mass 8.6e10 Msun/h), PM mesh 2048^3, 2LPT ICs at z = 49 (seed 271828),
softening 0.025 Mpc/h. Cosmology (mock 1): Omega_cold 0.31, omega_b 0.02237 (Omega_b 0.0498), n_s 0.9649, h 0.67,
sigma8 0.81 (linear CDM+b, z = 0), w0 -0.9, wa -0.2, massless neutrinos (A_s = 2.153e-9); well inside the emulator
prior and BACCO's. Snapshots, matter P(k) and FoF + SUBFIND catalogues at exactly z = 1.5, 1, 0.5, 0.25, 0.

- `run/Config.sh`: simulation (`OUTPUT_NON_SYNCHRONIZED_ALLOWED`: outputs at the exact times; no halo finding,
  which GADGET does not allow with it). `post/Config.sh`: FoF + SUBFIND, run on each snapshot (RestartFlag 3).
- `run_production.sh`: 128 tasks on one EPYC node, `MaxMemSize` 3500 MB; simulation, halo finding, then deletes the
  restart files. Stops itself if the output exceeds 450 GB or the node has < 15 GB RAM free.
  Start: `ssh euclid22 'setsid nohup <path>/run_production.sh > <path>/production.log 2>&1 < /dev/null &'`.
- Expected: ~2-2.5 days, ~420 GB RAM, ~330 GB disk at the peak and ~160 GB at the end.

## Tests (`tests/`, 256^3 in 256 Mpc/h = the production mass resolution unless noted; 2026-12-10/11)

`run_test.sh DIR NTASKS EXE` runs one test and records wall time, memory and node RAM (`status.txt`, `ram_MB.txt`).
Matter P(k) differences are mode-weighted over k bins; same initial conditions, so cosmic variance cancels.

| Test | Result |
|---|---|
| Time steps (`strict_e21`: ErrTolIntAccuracy, MaxSizeTimestep 0.025 → 0.01) | baseline within 0.02 % to k = 1 at z = 0 |
| Force accuracy (`forceacc_e22`: ErrTolForceAcc 0.005 → 0.002) | +0.05 % at k = 0.3-0.6, +0.09 % at 0.6-1; 15 % slower: keep 0.005 |
| FMM instead of the tree (`fmm_e21`) | 3.3x slower, no more accurate: not used |
| 128 vs 64 tasks (hyperthreads, `ht128_e22`) | within 0.04 % to k = 1; ~10 % faster |
| Outputs at exact times (`exactout_e22`) vs nearest sync point (z = 0.989, 0.511) | exact; same run time; halo finding afterwards 20-26 s per snapshot. Shifting TimeBegin (`syncout_e22`) instead: rejected |
| Mass resolution (`res512_L256_e22`: 512^3 in 256 Mpc/h) | P_mm converged to 0.26/0.41/0.49 % at k = 0.3-0.6 (z = 0/0.5/1); halo counts low by 11/5/3/0 % above 1.7e12/5e12/1e13/3.5e13 Msun/h: use halos with >~ 100 particles (M >~ 1e13) |
| Memory at 1/8 scale (`n512_*`: 512^3 in 512 Mpc/h) | SUBFIND at z = 0 fits with 440 MB x 128 and 875 MB x 64 tasks; 52 GB used → ~420 GB at 1024^3; 5:37 h on euclid22 (128 tasks), 12:42 h on euclid21 (64): EPYC 2.3x faster |
| 1024^3 memory (`ram1024_e22`, first steps only) | 318 GB at 64 tasks x 7000 MB |
| mu(a) = 1 + 0.5 a^2 (`mu_e22`, G → G mu(a) in the tree and PM forces; throwaway patch, not kept) | P_mu/P_GR at k < 0.1 matches linear (D_mu/D_GR)^2 to 0.1-0.4 %; boost +22 % at k = 0.3-0.6, +31 % at 0.6-1 (z = 0) |
| COLA vs GADGET mu boost (`cola_mu_compare.py`, `compare_cola_gadget_mu.py`; COLA with the emulator's settings) | agree within ~1 % to k = 0.6, the realisation scatter of the boost in this box; COLA low by 2.5-4 % at k > 0.8 (z = 0) |
| w0wa (`w0wa_e22` vs `lcdm_mock1_e21`, `compare_w0wa.py`; mock cosmology at h = 0.72) | GADGET's growth factor = independent ODE to 1e-6; P_w0wa/P_LCDM at low k = linear theory to <= 0.03 % from z = 19 to 0; with w0 = -1, wa = 0 the patched code reproduces the unpatched one step by step (`w0wa_check_e22`) |

`compare_pk.py` makes the P(k) comparisons of the first tests; `../plot_halos.py` plots slices, the most massive halo
and the mass function of a run.

## Analysis (`analysis/`)

Run on the output folder of a run (all tested on `tests/exactout_e22`); `after_production.sh` runs them on euclid22
when production run 1 has finished (log `L1024_N1024/analysis.log`, figures in `L1024_N1024/figures/`, text results
copied to `L1024_N1024/results/`).

- `halo_catalogue.py RUN`: compact catalogues `RUN/halos/halos_zZ.ZZZ.hdf5` (halos: pos, vel, M200m/R200m, M200c,
  Mvir, FoF mass, particle count, subhalo links; subhalos: pos, vel, mass, Vmax, ...). Velocities are peculiar, km/s
  (GADGET's `GroupVel` is a^2 dx/dt and is divided by a here; `SubhaloVel` is already peculiar).
- `quicklook.py RUN FIGURES`: matter P(k) against linear theory, halo mass functions, n(>M200m) table, slices.
- `hod_pgg.py RUN`: galaxies from a Zheng et al. 2007 HOD on M200m (M_min solved for nbar = 5e-4 (h/Mpc)^3 at every
  redshift; sigma_logM 0.25, M_1 = 10 M_min, alpha = 1; satellites on NFW profiles with Duffy+08 c200m) in
  `RUN/galaxies/galaxies_zZ.ZZZ.hdf5`, and real-space P_gg (with and without 1/nbar), P_gm, P_mm in `pk_zZ.ZZZ.txt`
  (CIC + interlacing on 512^3, bins of width k_f). The estimator reproduces GADGET's own P_mm mode by mode.
