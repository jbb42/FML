# Hybrid bias spectra

Basis spectra of the hybrid Lagrangian bias expansion from COLA simulations, for an emulator of how modified gravity
changes them. `FML/SimulationCode` evaluates the matter field and the weights {delta_L, delta_L^2 - <delta_L^2>,
s^2 - <s^2>, nabla^2 delta_L} at the particles' Lagrangian positions, advects them with the particles and writes all 15
auto and cross power spectra P_ij(k). The production runs pair GR with mu(a) = 1 + A a^n from the same initial
conditions, over a Latin hypercube of cosmologies, and the emulator target is the change
D_ij = (P_mu - P_GR) / sqrt(P_ii^GR P_jj^GR). (Until November 2026 the project was `LagrangianBias/` and ran its own
`LagrangianBias.h` in COLASolver; see "Runs made with COLASolver" at the end.)

## What is where

| | |
|---|---|
| `README.md` | This file: what everything is, how to run it, and the measured results behind the settings |
| `parameterfile.lua` | SimulationCode's parameter file, with this project's old values and the reasons for each change as comments. Every run starts from it, with `PROJECT` from `core/runs.py` on top |
| `production.py` | The production runs (design, runs on several nodes, extension, status, the extreme-corner check) |
| `core/` | The shared code: `runs.py` (simulations, CLASS input, scans, a job queue for several nodes), `design.py` (linear growth, priors, Latin hypercubes, design files), `emulator.py` (Gaussian-process and neural-network emulators, their errors), `spectra.py` (loading and combining spectra), `plots.py` (the 15-spectra figures, the figure style) |
| `studies/` | The tests behind each choice, one file per topic, each with its questions, commands and findings in its docstring (table below) |
| `params/` | Parameter files run by hand (`parameterfile_2048.lua`: the 2048^3 reference; `*_colasolver.lua`: the old COLASolver files), `mu_tables/` (tabulated mu(a) for `gravity_model_mu_parametrization = "table"`), `hostlist.txt` (nodes for multi-node MPI) |
| `notebooks/` | Control-variate exercises (2D 2LPT demonstration; solutions in `cv_solutions.py`) |
| `results/<campaign>/` | Every run: parameter file, log, `snapshot_*` spectra; summaries of the analyses. Not in git (the README.md files there are) |
| `figures/`, `logs/`, `output/` | Generated figures, old logs, the default output folder of `parameterfile.lua`. Not in git |

Every command runs from this folder. Every script that runs simulations skips finished runs, so it can be restarted
or extended, takes `--dry-run` (write the parameter files and print the commands only) and, for scans, `--plot-only`
(only the figures, from the finished runs); `results/<campaign>/current_log.txt` points to the log of the running
simulation (`tail -F`).

## The production runs

```
python3 production.py production 128            # on each node; the first writes the design and the CLASS inputs
python3 production.py production --status       # finished runs; claimed but unfinished ones (failed or orphaned)
python3 production.py production --extend 2     # later: 128 -> 256 cosmologies (the first 128 and their runs stay)
python3 production.py corners                   # the extreme corners of the prior (results/extremes_R1)
```

- Design: an optimised Latin hypercube in 9 parameters, each uniform: Omega_cold [0.23, 0.40], Omega_b [0.04, 0.06],
  h [0.6, 0.8], n_s [0.92, 1.01], sigma8 [0.73, 0.90] (BACCO), w0 [-1.3, -0.4], wa [-1.9, 0.25] (DESI DR2 + CMB + SNe
  3 sigma, trimmed to the EuclidEmulator2 / Mira-Titan boxes), and mu = 1 + A a^n with n [1, 4], A [-0.5, 0.5]; one mu
  model per cosmology; M_nu = 0; A_s solved (CLASS) for sigma8 of the linear CDM + baryon P(k) at z = 0 in GR.
- Each run: 1024^3 particles on a 2048^3 force grid in 1024 Mpc/h, 30 COLA steps, single precision, 64 MPI tasks, the
  same initial conditions for GR and mu (seed 1001, fixed amplitude), bias spectra on 512^3 with R = 1 Mpc/h smoothing
  and the cut at the Nyquist frequency, the Zel'dovich control variate, 10 outputs z = 1.5-0. About 52 min and 320 GB
  per run, 6.8 MB of output; 256 cosmologies x 2 runs take ~4.6 days on 4 nodes.
- A node waits while another user is active on it; a failed run keeps its `.claim` (delete it to rerun); progress in
  `results/production/progress.txt`. The binary is `NBODY` in `core/runs.py` (the build with the fix of the LPT
  predictions under MPI).
- Why these choices: the studies below (prior and N: `studies/emulator_lowres.py`, `studies/emulator_halofit.py`;
  which parameters to vary: `studies/fixing.py`; redshifts: `studies/redshifts.py`; resolution, steps, smoothing,
  control variate: the measured results below).

## Running anything else

One run, any parameters of `parameterfile.lua` changed (lists as Python lists, `True`/`False`):

```
python3 core/runs.py tests/quick simulation_boxsize=256.0 particle_Npart_1D=128 force_nmesh=128 pofk_nmesh=128 "timestep_nsteps=[10]" ntasks=8
```

(3 s on 8 cores.) Figures of any runs, a line per group of run folders (a glob pattern is averaged):

```
python3 core/plots.py ensemble/all_spectra.pdf 'results/ensemble_100seeds/*'            # 15 spectra per page
python3 core/plots.py ensemble 'results/ensemble_100seeds/*' --single                   # one file per spectrum
python3 core/plots.py scans/mesh.pdf results/scans/planck/fiducial_GR_seed1001_normal 'results/scans/planck_mesh/*' --ratio
```

A scan is a few lines of Python (see `studies/scans.py` for many examples):

```python
planck = scan("planck", fixed={**PLANCK, "hybridbias_smoothing_scale": 1.0}, gravity=["F5"], seeds=[1001],
              one_at_a_time={"cosmology_h": [0.6466, 0.6682, 0.679, 0.7006]})
figures = scan_figures(planck)
save_pages(figures, "scans/planck.pdf")      # figures/scans/planck.pdf: 15 spectra per page
save_single(figures, "scans/planck")         # figures/scans/planck/P_ij.pdf: one file per spectrum
```

- `one_at_a_time={parameter: [values]}` changes one parameter at a time (plus one fiducial run); `vary={...}` runs every
  combination; `fixed={...}` applies to all runs; `gravity=["F5"]` also runs every point in f(R) (or mu models) and
  adds the boosts; `seeds`, `phases=["normal"]`, `ntasks`.
- Runs go to `results/scans/<name>/<values>[_<gravity>]_seed<seed>_<phase>/` (`<values>`: the parameters that differ
  from the fiducial, or `fiducial`). Folder names hold only the varied parameters, so use a new scan name when
  changing `fixed`.
- Changing `cosmology_*` parameters computes a new linear P(k) with CLASS (`write_input_power` in `core/runs.py`; the
  executable `CLASS` there, or the environment variable). Each Lua parameter sets one CLASS parameter (`LUA_TO_CLASS`);
  `cosmology_model = "w0waCDM"` uses the CLASS fluid (PPF, so w may cross -1); massless neutrinos give `N_ur =
  Neffective`. CLASS computes P(k) at `ic_input_redshift` (0) and FML scales it back to `ic_initial_redshift` with its
  own growth factor, so the runs reproduce the CLASS P(k) at z = 0. `write_input_power_sigma8` sets A_s for a sigma8.

What applies where:
- Every run is a copy of `parameterfile.lua` with `PROJECT` (core/runs.py) and the run's own parameters replaced (by
  name, also on indented lines). An edit to the base file applies to every new run that doesn't set the parameter
  itself; a misspelt name stops the run with an error.
- Finished runs are skipped and folder names hold only the varied parameters: after changing the base file or
  `PROJECT`, use a new campaign name, or a campaign ends up with mixed settings.
- Changing the cosmology only in the base file does not recompute the input P(k): set `cosmology_*` in the run or scan.
- A run that overfills a particle buffer ("exceeds allocated particle capacity") is rerun once with
  `particle_allocation_factor = 1.5`.

## Code

The spectra are computed by `FML/SimulationCode` (upstream `FMLDevelop`), with the `hybridbias_*` parameters
(`../ComputePowerSpectra/HybridBiasSpectra.h`). The weights are built at each output from the initial field at the
particles' lattice positions, scaled per mode with D(k, a_out) / D(k, a_ini), and deposited at the Eulerian positions.
`snapshot_*/hybridbias_z<z>.txt` has the columns k, number of modes, the 15 P_ij (in the order of `PAIRS` in
`core/spectra.py`: 0 = matter, 1 = delta_L, 2 = delta_L^2, 3 = s^2, 4 = nabla^2 delta_L) and the linear P_cb(k); the
Poisson shot noise of each is in the header. Optional, in the same folder:

| Parameter | File | What it is |
|---|---|---|
| `hybridbias_zeldovich` | `hybridbias_zeldovich_z<z>.txt` | Zel'dovich prediction of the 15 spectra |
| `hybridbias_oneloop` | `hybridbias_oneloop_z<z>.txt` | One-loop LPT (CLEFT, no counterterms); `hybridbias_oneloop_kernels = "model"` for MG kernels |
| `hybridbias_zeldovich_field` | `hybridbias_zeldovichfield_z<z>.txt` | The Zel'dovich field of the same initial conditions |
| both of the first and third | `hybridbias_cv_z<z>.txt` | Control variate P - beta(k) (P_zeldovichfield - P_zeldovich) (Kokron et al. 2022), with beta(k) as an extra column |

The predictions and the control variate need `hybridbias_kcut_over_nyquist > 0` (a spherical cut of the linear field).
`hybridbias_zeldovich_field_only = true` adds the Zel'dovich field to an existing run without time stepping. Build the
solver with CMake (see "What fits in 500 GB" for the single-precision build); `nbody --parameters` lists every
parameter.

## The studies

Each file answers a set of questions; its docstring lists them with dates, every command (and the old script it
replaces), what it writes, and the findings. Run `python3 studies/<file>.py <command>`.

| File | Questions | Main findings |
|---|---|---|
| `scans.py` | Sep-Oct 2026, COLASolver: noise and convergence of the 15 spectra (force grid, particles, steps, box), f(R)/GR boosts, the Planck scan, smoothing of the operators | Resolution and smoothing settings (measured results below) |
| `mu_models.py` | Nov 2026: which mu(a) = 1 + A a^n are allowed (equivalent DESI mu0), convergence of the mu runs, theory (Zel'dovich, one-loop) vs simulation, stitching theory below the box, pre-production tests on euclid25 | Prior n in [1, 4], \|A\| <= 0.5; 30 steps; R = 1 Mpc/h; control variate unbiased |
| `fixing.py` | 2026-11-17 to 25: how much does the cosmology change D, and which parameters can stay at Planck (mu_cosmology test, fixing tests, random-value tests) | Vary all 9: h must vary (up to 0.7% of the matter boost), n_s and Omega_b are small but fixing them would set an error floor |
| `emulator_halofit.py` | 2026-11-18 to 24: how the emulator error falls with N, on a halofit stand-in for D (prior v0, v1 with 9/7/6 dimensions, the rectangular (n, A) prior) | Extending a Latin hypercube is as good as a fresh one; fixing parameters gains little; halofit underestimates the nonlinear mu effect at k > 0.2 |
| `emulator_lowres.py` | 2026-11-18 to 25: the same on real low-resolution simulations (256^3 in 512 Mpc/h): GP and neural networks, priors v0/v1/R1, 1 or 3 mu per cosmology, 4 redshifts | R1 (the production prior) beats v1 from N = 256; the physics-inspired network (growth baseline + residual MLP) at N = 256 matches the GP at N = 1024 |
| `redshifts.py` | Ten outputs per run (cost, effect on the spectra); which 10 redshifts interpolate best | ~5 min per output; 10 nodes linear in a interpolate the boost 3-4x better than linear in z (95%: 0.12 vs 0.40% of P) |

## Measured results behind the settings

### Force grid and particle number at the production spacing

Scaled-down runs with the spacings of the production runs (256 Mpc/h with 128^3 or 256^3 particles is 512^3 or 1024^3
in 1024 Mpc/h; force grid 256^3 = 1024^3 there), one seed, 30 steps, SimulationCode defaults (lattice offset and
discrete gradient on finer grids), against 1024^3 particles on a 3072^3 force grid (P_ij ratio - 1, %):

| Setup (as 1024 Mpc/h) | k (h/Mpc) | P_11 | P_delta delta | P_delta2 delta2 | P_s2 s2 | P_1 s2 | P_1 nabla2 | P_nabla2 nabla2 |
|---|---|---|---|---|---|---|---|---|
| 512^3 on 1024^3 | 0.03-0.1 | 0.0 | 0.0 | -1.8 | -2.7 | -1.9 | +9.5 | -13 |
| | 0.2-0.4 | -0.7 | -0.7 | -2.6 | -5.6 | +3.8 | -14 | -30 |
| | 0.4-0.8 | -3.2 | -2.6 | -2.6 | -5.5 | +3.0 | -19 | -34 |
| 1024^3 on 1024^3 (old setup) | 0.03-0.1 | -0.1 | +0.4 | +0.2 | +0.1 | +7.1 | +85 | +166 |
| | 0.2-0.4 | -1.1 | -0.3 | +0.2 | +1.2 | +2.6 | -15 | -29 |
| | 0.4-0.8 | -3.8 | -2.5 | -1.1 | +1.9 | +1.3 | -21 | -30 |
| 1024^3 on 2048^3 | 0.03-0.1 | 0.0 | 0.0 | 0.0 | 0.0 | +0.1 | +3.7 | +4.8 |
| | 0.2-0.4 | 0.0 | -0.1 | -0.3 | -0.3 | +0.1 | -3.2 | -5.9 |
| | 0.4-0.8 | -0.2 | -0.3 | -0.6 | -0.4 | +0.6 | -4.9 | -6.0 |

1024^3 on 2048^3 is within 1% in all but the nabla^2 delta_L spectra (5%); the time stepping took 2.5 times as long as
on 1024^3 (the 3072^3 reference 7 times). 512^3 on 1024^3 (a third of the time) and 1024^3 on 1024^3 are about equally
good for the matter and delta_L spectra (to 1% below k = 0.4 h/Mpc); the first is worse in delta^2 and s^2 (2-6%) and
has 8 times the Poisson shot noise (V/N = 8 (Mpc/h)^3) and half the lattice Nyquist frequency, the second has large
errors in the nabla^2 delta_L spectra at low k. (A coarser test, 128^3 in 512 Mpc/h on 128^3, gave +7% in P_delta delta
at low k as the SimulationCode README finds; at the production spacing it is 0.4%.) Memory: see "What fits in 500 GB"
below.

### Convergence against a finer reference (particle number and force grid)

Convergence: the same scaled-down setup (256 Mpc/h, 30 steps, seed 1001, R = 1 Mpc/h Gaussian smoothing so that all
particle numbers have the same operators) against 384^3 particles on a 768^3 grid (1536^3 on 3072^3 in 1024 Mpc/h);
P_ij ratio - 1 in %, for k = 0.3-0.6 / 0.6-1.0 h/Mpc:

| Setup (as 1024 Mpc/h) | P_11 | P_delta delta | P_s2 s2 | P_1 nabla2 |
|---|---|---|---|---|
| 512^3 on 1024^3 | -1.8 / -6.0 | -0.9 / -4.1 | +1.9 / +4.0 | -4.4 / -9.8 |
| 1024^3 on 1024^3 (old setup) | -2.3 / -6.7 | -0.5 / -3.8 | +2.1 / -0.3 | -5.6 / -10 |
| 768^3 on 1536^3 | -0.5 / -2.3 | -0.2 / -1.5 | +0.3 / -0.2 | -2.1 / -4.3 |
| 1024^3 on 1536^3 | -0.7 / -2.6 | 0.0 / -1.3 | +0.5 / -0.3 | -2.5 / -4.8 |
| 1024^3 on 2048^3 | -0.1 / -0.7 | +0.2 / -0.2 | 0.0 / -0.1 | -0.7 / -1.7 |

Below k = 0.3 h/Mpc all are within 1% except the nabla^2 delta_L spectra at k < 0.1 (up to +55% for 1024^3 on 1024^3).
The force grid matters more than the particle number (768^3 and 1024^3 on 1536^3 are about the same).

Scale-dependent mu(a,k) (`gravity_model_mu_parametrization = "BZ"` or a table): for BZ {4/3, 5 Mpc/h, 4} (mu = 1.07 at
k = 0.1 and 1.32 at k = 1 h/Mpc today, 1.0 at z > 1) with 30 steps, standard and scale-dependent COLA
(`simulation_use_scaledependent_cola = true`) agree to 1e-4 in all 15 spectra at z = 0, and scale-dependent COLA takes
twice as long and more memory (table below); models whose scale dependence starts earlier, or fewer steps, may need
scale-dependent COLA (check once).

### What fits in 500 GB (measured on euclid22)

1024^3 particles in 1024 Mpc/h, 64 MPI tasks on euclid22 (502 GB, AMD EPYC 7543, 128 threads), 2 time steps (the
memory peak is in the first step and at the output), under a watchdog; node memory in use at the peak (490 GB were free
before), none of them used swap. Time per step from the 2 steps (rough), the 30-step estimate without the output:

| Model, force grid | Precision | Memory | Per step | 30 steps |
|---|---|---|---|---|
| GR / mu(a), 1536^3 | double | 308 GB | 28 s | ~15 min |
| mu(a) (mu0), 2048^3 | double | **456 GB** | 55 s | ~27 min |
| mu(a), 2048^3, with the Zel'dovich field and prediction | double | 453 GB | | +15 min per output (see below) |
| f(R) F5, 1536^3 | double | 329 GB | 58 s | ~29 min |
| nDGP H0 rc = 1, 1536^3 | double | 315 GB | 60 s | ~30 min |
| mu(a,k) BZ, 1536^3, standard COLA | double | 333 GB | 29 s | ~15 min |
| mu(a,k) BZ, 1536^3, scale-dependent COLA | double | 388 GB | 62 s | ~31 min |
| mu(a), 2048^3 | float | 320 GB | 37 s | ~18 min |
| nDGP, 2048^3 | float | 353 GB | 103 s | ~51 min |
| mu(a,k), 2048^3, standard COLA | float | 354 GB | 39 s | ~20 min |
| f(R) F5, 2048^3 | float | 353 GB | 93 s | ~46 min |

(For comparison: the COLASolver runs with 1280^3 particles on 1280^3 peaked at ~540 GB and swapped.)

- Every model fits with 1024^3 particles on a 2048^3 force grid in single precision, and GR / mu(a) also in double
  precision. Single precision changes the 15 spectra by < 6e-5 (k < 0.1 h/Mpc) and ~1e-6 above (same seed, 2048^3) and
  is faster. The production binary is the single-precision build `../build_zpar2_float/nbody` (CMake, FFTW in float from
  /mn/stornext/u3/hansw/local, without FFTW threads; the default `NBODY` of core/runs.py; another build with
  `NBODY=<path> python3 ...`). Rebuild it with
  `cmake -S ../SimulationCode -B <dir> -DCMAKE_BUILD_TYPE=Release -DFML_FFTW_PRECISION=float -DFML_USE_FFTW_THREADS=OFF
  -DFML_BUILD_TESTS=OFF -DFFTW_ROOT=/mn/stornext/u3/hansw/local -DCMAKE_PREFIX_PATH="/mn/stornext/u3/hansw/local;$HOME/local"
  -DCMAKE_CXX_COMPILER=mpicxx && cmake --build <dir> -j16`.
- Both binaries were built on rastaban (Intel Broadwell, -march=native) and run on euclid22; building them on euclid22
  (-march=native for its AMD CPU) may be faster.
- The control variate: the Zel'dovich field takes ~80 s per output and no extra memory, but the analytic Zel'dovich
  prediction ~14 min per output. The prediction is the same for every seed of a cosmology, so turn on
  `hybridbias_zeldovich_field` in every run and `hybridbias_zeldovich` in one run per cosmology, and form
  P_cv = P - beta(k) (P_zeldovichfield - P_zeldovich) afterwards.
- Many MPI tasks on a small grid fail (e.g. 64 tasks on 128^3: fewer slices per task than the assignment kernel needs).

### Production validation (euclid22)

1024^3 particles in 1024 Mpc/h, 30 steps over the outputs z = 2, 1, 0.5, 0, 64 tasks, single precision, bias spectra on
512^3 with the cut at 1.0, Zel'dovich field and prediction at every output, seed 1230 as the 2048^3 reference run
(`results/reference_2048`, COLASolver, 2048^3 particles on 2048^3); P_11 / reference - 1 at z = 0, for k = 0.3-0.6 /
0.6-1.0 / 1.0-1.5 h/Mpc:

| Force grid | P_11 | Run time (of which the 4 Zel'dovich predictions) | Memory |
|---|---|---|---|
| 1024^3 (the old setup) | -2.4 / -6.3 / -13.5% | 40 min (36 min) | ~300 GB |
| 2048^3 | -0.06 / -0.24 / -0.63% | 51 min (36 min) | ~300 GB |

(The other spectra differ from the reference also by definition: without smoothing the operators depend on the
particle lattice, 2048^3 there, and the reference had no cut.) The Zel'dovich prediction takes ~8 min per output with
hybridbias_nmesh 512, the field ~1 min, the spectra ~1 min. Native builds on euclid22 (`../build_euclid22.sh`, AMD
-march=native) run exactly as fast as the builds from rastaban (memory and FFT bound). Other tests on euclid22: the
corners mu0 = 1 with (w0, wa) = (-0.5, -2), mu0 = -0.5 with (-1.3, 0.5), and nDGP H0 rc = 0.5 run without problems
(512^3 on 1024^3: 100-280 s for 30 steps); time stepping: COLA with Quinn steps linear in a (the default) is the best
per step (growth-factor spacing is worse with COLA; BullFrog without COLA needs as many steps); nDGP: the boost
converges with resolution as for mu0 (512^3: <= 0.9%), and the approximate screening overestimates it by ~1% in P_11
against the exact multigrid solution (~7% of the MG effect for H0 rc = 1), at about half the cost.

### Smoothing of the operators (SimulationCode, November 2026)

Convergence with the particle number at fixed smoothing R (Gaussian, `hybridbias_smoothing_scale`; cut 1.0): 1024^3
against 1536^3 particles (force grids 2x; 1/64-scale box, same seed, 30 steps), in % for k = 0.3-0.6 / 0.6-1.0 h/Mpc:

| R (Mpc/h) | P_11 | P_delta2 delta2 | P_s2 s2 | P_1 nabla2 | P_nabla2 nabla2 |
|---|---|---|---|---|---|
| 0 | -0.1 / -0.7 | -1.0 / -1.4 | -1.7 / -2.4 | -5.1 / -10 | -15 / -21 (-11 at k < 0.3) |
| 0.5 | -0.1 / -0.7 | +0.1 / -0.3 | +0.2 / +0.6 | -2.3 / -4.6 | -1.7 / -1.2 |
| 1 | -0.1 / -0.7 | +0.2 / 0.0 | 0.0 / -0.1 | -0.7 / -1.7 | -0.2 / -0.3 |
| 2 | -0.1 / -0.7 | +0.4 / +0.4 | -0.2 / -0.7 | -0.1 / -0.8 | 0.0 / -0.4 |

Without smoothing the operators depend on the modes the particle lattice holds, so the nabla^2 delta_L spectra don't
converge even on large scales; with R = 1 Mpc/h all 15 converge to <= 0.3% below k = 0.6 and <= 1.7% to k = 1, and the
rest is the matter spectrum itself (resolution of the dynamics). With 512^3 particles the gain is larger still
(P_nabla2 nabla2 -57% -> +0.4% at k = 0.6-1). The smoothing is part of the operator definition (the bias parameters
refer to the smoothed field), so the theory must use the same R.

### Control variates: is the mean of the Zel'dovich field the prediction?

64 Zel'dovich fields (32 seeds, both phases, fixed amplitudes; 1/64-scale box, hybridbias_nmesh 256) against the
prediction, as the bias the control variate would put into the result, beta(k) (mean - prediction) / prediction:
with the cut at 1.0 and no smoothing P_nabla2 nabla2 is biased (+1.9% at k = 0.3-0.6, 8.6 sigma; +0.9% at 0.6-1) and
P_delta2 delta2 slightly (+0.3% at 0.6-1); with the cut at 0.5, or with R = 1 Mpc/h (cut 1.0 or 0.5), all 15 spectra
agree within ~2 sigma (<= 0.07% above k = 0.3). Gaussian initial conditions behave as fixed amplitudes. So use R = 1
Mpc/h, or the cut at 0.5, with control variates.

### Theory predictions per model

The Zel'dovich and one-loop (CLEFT, no counterterms) predictions are available for every model: with
`hybridbias_oneloop_kernels = "model"` the one-loop uses the model's own LPT kernels (the log names them: GR, mu(k,a),
nDGP with screening, f(R) with screening). Time for one output (512 Mpc/h, 256^3, bias grid 256, 32 tasks on rastaban):
GR ~7 min, nDGP ~10 min, mu ~23 min (the general mu(k,a) kernels are solved numerically); the EdS kernels with the
model's linear P(k) are much faster. The predicted MG/GR boost of P_11 agrees with the simulation to ~1 percentage point at
k = 0.05 h/Mpc (mu0 = 0.3: 7.4 vs 7.9%; nDGP H0 rc = 1: 13.2 vs 14.0%) and falls well below it at k > 0.2.

### Cheap runs for many cosmologies (Latin hypercube)

Scaled tests (256 Mpc/h with 256^3 particles on 512^3 = 1024^3 on 2048^3 in 1024 Mpc/h; same seed; mu0 = 0.3 against
GR; R = 1 Mpc/h), against 60 time steps at full resolution; error in % for k = 0.3-0.6 / 0.6-1.0 h/Mpc in P_11 (the
delta and delta^2 spectra are similar, s^2 and nabla^2 delta_L smaller):

| Run | Absolute P_ij | Boost P_mu / P_GR (the boost itself is +15 / +20%) |
|---|---|---|
| 30 steps | -0.4 / -0.6 | -0.4 / -1.0 |
| 20 steps | -1.5 / -2.6 | -0.9 / -2.1 |
| 15 steps | -2.6 / -5.1 | -1.3 / -3.1 |
| 10 steps | -5.2 / -11 | -2.2 / -5.3 |
| 512^3 on 1024^3, 30 steps | -2.1 / -5.9 | -0.3 / -0.9 (delta^2: -1.0 / -2.2) |
| 512^3 on 1024^3, 15 steps | -3.0 / -7.3 | -0.8 / -1.9 |

- Fewer time steps do not cancel in the boost: keep 30 (or test growth-factor spacing / BullFrog, see
  ../SimulationCode/README.md).
- The resolution largely cancels in the boost (5-10 times smaller error than in the spectra), so a boost can be
  computed from 512^3 on 1024^3 runs (an eighth of the work and ~60 GB) for k < 1 h/Mpc. Tested for mu0 only;
  screened models (nDGP, f(R)) depend more on resolution, check once.
- MG and GR runs from the same initial conditions share most of their sample variance, so the boost scatters much
  less than the spectra, but the Zel'dovich control variate still helps it on large scales. 8 seeds of 128^3 on 256^3
  in 256 Mpc/h (mu0 = 0.3 vs GR; scatter of one run, std in %, without -> with the control variate, default beta):

  | k (h/Mpc) | Boost P_11 | Boost P_delta delta | Boost P_s2 s2 | Absolute GR P_delta delta |
  |---|---|---|---|---|
  | 0.02-0.1 | 0.17 -> 0.08 | 0.19 -> 0.06 | 0.27 -> 0.11 | 5.3 -> 0.7 |
  | 0.1-0.3 | 0.31 -> 0.24 | 0.40 -> 0.30 | 0.35 -> 0.22 | 5.5 -> 2.4 |
  | > 0.3 | unchanged | unchanged | unchanged | 4.0 -> 3.3, then unchanged |

  (a 4-9 times smaller variance of the boost at k < 0.1, 1.3-2.6 times at 0.1-0.3; the means agree to < 0.1%. In a
  1024 Mpc/h box every scatter is ~8 times smaller.) The Zel'dovich field costs little; the analytic prediction is
  needed once per cosmology and model.
- With many MPI tasks on few particles, clustering can overfill a task's particle buffer ("Receive count exceeds
  allocated particle capacity"): use particle_allocation_factor = 1.5 for such runs.
- The analytic Zel'dovich prediction (needed per cosmology for the control variate) took 52 s / 76 s with
  hybridbias_nmesh 128 / 256 in the scaled box and ~14 min with 1024 at full size, so its cost grows with the number
  of k bins; use the smallest hybridbias_nmesh that reaches the k you need.

mu-Sigma (Planck, DESI: mu = 1 + mu0 Omega_DE(a)/Omega_DE0, Sigma likewise): only mu changes the dynamics, so the
simulation is `gravity_model = "mu"` with `gravity_model_mu_parametrization = "DE"` and `gravity_model_mu_mu0`, with GR's
memory (1024^3 on 2048^3 fits). Sigma (the lensing potential Phi + Psi) changes no particle or P_ij; it enters only
lensing observables built from the spectra, e.g. P_g kappa ~ Sigma(a) P_1a in the Limber integral.

Other changes that move numbers:
- f(R) on a w0waCDM background: the background curvature R(a) now comes from that background (COLASolver used LCDM's),
  so the F5 boosts at the w0, wa points of the Planck scan (`studies/scans.py`) change. GR runs and LCDM backgrounds are unaffected.
- `hybridbias_kcut_over_nyquist > 0` (needed for the predictions and the control variate) changes the spectra, mainly
  the nabla^2 delta_L ones, compared with the old runs, which had no cut.
- `gravity_model = "Geff"` is now `"mu"` (`gravity_model_mu_parametrization = "DE"`, `"BZ"` or `"table"`).


## Runs made with COLASolver (before November 2026)

`parameterfile.lua` is SimulationCode's own parameter file, with the old COLASolver values of this project and the
reasons for the changes as comments (the old file is `params/parameterfile_colasolver.lua`). The project's settings for
every run (box, particles, force grid, steps, the bias spectra) are in `PROJECT` at the top of `core/runs.py`, with
the values of the old runs, so new runs reproduce them; a run's own parameters override `PROJECT`. The lattice offset
and gradient kernel are the SimulationCode defaults, which make no difference when `force_nmesh = particle_Npart_1D`.
The scripts read the old runs (15 `pofk_ij.txt` files) as before and count them as finished, so finished scans are not
rerun. Same seed, 128^3 particles, 10 steps, the two codes side by side:

| Runs | Matter P(k) | The 15 spectra |
|---|---|---|
| `force_nmesh = particle_Npart_1D` (most runs) | 2e-4 | 1e-3 (nabla^2 delta_L; the rest ~1e-4) |
| `force_nmesh = 2 particle_Npart_1D` | 2e-3 | 1.5e-2 (nabla^2 delta_L) |

(differences relative to sqrt(P_ii P_jj), k < 0.5 h/Mpc). With a force grid finer than the particle grid the old setup
(particles on the grid nodes, continuous gradient) is itself inaccurate (about +10% at k = 0.2 h/Mpc for 2x, see
`../SimulationCode/README.md`), and SimulationCode's fix of the Nyquist mode of the gradient changes it; such runs can't
be reproduced exactly. Rerun them under a new scan name rather than mixing old and new runs (add
`ic_lattice_offset = "none"`, `force_gradient_kernel = "continuous"` to a run to get as close as possible to the old ones).

