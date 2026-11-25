"""Run FML/SimulationCode with parameterfile.lua, changing any of its parameters.

From the command line, one run in results/<folder>/ (lists as Python lists, true/false as True/False):
    python3 core/runs.py tests/mesh1024 pofk_nmesh=1024 cosmology_h=0.7 [ntasks=64] [--dry-run]

From a script:
    run("tests/mesh1024", pofk_nmesh=1024)     # one run, returns its folder
    planck = scan("planck", fixed={...}, one_at_a_time={...}, gravity=["F5"], seeds=[1001])
    work(jobs, "results/x/progress.txt")      # a list of runs shared by every node that runs the same command

Finished runs are skipped, so a script can be restarted or extended. Options for every script:
    --dry-run     only write the parameter files and print the commands, no figures
    --plot-only   run nothing, only make the figures from the runs that have finished
Changing cosmology_* parameters also computes the input P(k) with CLASS (write_input_power below).
Runs made with COLASolver before the switch (15 pofk_ij.txt files) count as finished and are read as before.
"""
import ast
import datetime
import glob
import itertools
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # The HybridBias folder
# The solver: the single-precision build with the fix of the LPT predictions under MPI (one q-grid for all tasks,
# results/zpar_check/pipeline/REPORT.txt; older builds have P_11 of the Zel'dovich prediction, and so the control
# variate, wrong by percents with 64 tasks). Another build with the environment variable NBODY
NBODY = os.environ.get("NBODY", os.path.join(os.path.dirname(ROOT), "build_zpar2_float", "nbody"))
BASE_PARAMETER_FILE = os.path.join(ROOT, "parameterfile.lua")  # SimulationCode's own, with notes on the changes
# The settings of this project for every run, on top of BASE_PARAMETER_FILE (whose values are the SimulationCode
# defaults); a run's own parameters override these
PROJECT = {
    "simulation_boxsize": 1024.0,
    "particle_Npart_1D": 1024,
    "force_nmesh": 2048,  # Twice the particle grid (was 1024 before 2026-11-18); see the README
    "timestep_nsteps": [30],
    "output_particles": False,
    "pofk_nmesh": 512,  # (was 1024)
    "ic_input_filename": "../SimulationCode/input/example_power_spectrum_cb_z0.000.txt",  # Relative to ROOT
    "ic_use_gravity_model_GR": True,  # The same GR initial conditions for GR and mu runs (was the default, false)
    "hybridbias": True,
    "hybridbias_nmesh": 512,  # k_Ny = 1.57 h/Mpc; the prediction costs little more than at 256 (was 1024)
    "hybridbias_density_assignment_method": "PCS",
    "hybridbias_smoothing_scale": 1.0,  # R = 1 Mpc/h: converged spectra, unbiased control variate (was 0)
    "hybridbias_kcut_over_nyquist": 1.0,  # Needed by the predictions and the control variate (was 0.0, as COLASolver)
    "hybridbias_zeldovich_field": True,  # The control variate: the Zel'dovich field of the same initial conditions
    "hybridbias_zeldovich": True,  # and its prediction; together they give hybridbias_cv_z*.txt (both were false)
}
# Production settings since 2026-11-18. Runs made before then are finished and skipped, so the old defaults above only
# matter for re-running an old script from scratch: give it the old values explicitly.
# The low-resolution setup of the emulator tests (studies/emulator.py): 8x fewer particles, 1/8 of the volume
LOWRES = dict(simulation_boxsize=512.0, particle_Npart_1D=256, force_nmesh=512, pofk_nmesh=256, hybridbias_nmesh=256)

# Planck 2018 VI (arXiv:1807.06209), Table 2, TT,TE,EE+lowE+lensing: Omega_m = 0.3153, H_0 = 67.36,
# ln(10^10 A_s) = 3.044, Omega_b h^2 = 0.02237, n_s = 0.9649; w0waCDM at (-1, 0) is LCDM. Massless neutrinos as in
# parameterfile.lua, so Omega_m = Omega_cdm + Omega_b. sigma8 (linear CDM + baryons, z = 0) of this cosmology: 0.8111
_h, _Om, _Ob = 0.6736, 0.3153, round(0.02237 / 0.6736**2, 6)
PLANCK = {"cosmology_model": "w0waCDM", "cosmology_w0": -1.0, "cosmology_wa": 0.0, "cosmology_h": _h,
          "cosmology_Omegab": _Ob, "cosmology_OmegaCDM": round(_Om - _Ob, 6),
          "cosmology_As": float(f"{np.exp(3.044) * 1e-10:.6g}"), "cosmology_ns": 0.9649}

DRY_RUN, PLOT_ONLY = "--dry-run" in sys.argv, "--plot-only" in sys.argv
counts = {"run": 0, "already finished": 0, "failed": 0}


def base_parameter(name):
    """The value of a parameter for this project (PROJECT, else parameterfile.lua), as a string without quotes and
    trailing -- comment."""
    if name in PROJECT:
        return lua(PROJECT[name]).strip('"')
    value = re.search(rf"^\s*{name}\s*=\s*(.*?)\s*(?:--.*)?$", open(BASE_PARAMETER_FILE).read(), re.M).group(1)
    return value.strip('"')


def fiducial(name):
    """The value of a parameter in parameterfile.lua: a number, or a string such as "GR"."""
    try:
        return float(base_parameter(name))
    except ValueError:
        return base_parameter(name)


def around_fiducial(name, fractions):
    """The fiducial value changed by these fractions: [-0.5, 0.1] gives fiducial x 0.5 and x 1.1."""
    return [float(f"{fiducial(name) * (1 + fraction):.6g}") for fraction in fractions]


def lua(value):
    """A Python value as Lua: True -> true, "GR" -> "GR" (with quotes), [10, 20] -> {10, 20}."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, (list, tuple)):
        return "{" + ", ".join(lua(v) for v in value) + "}"
    return str(value)


# ---------------------------------------------------------------------------------------------- the input P(k): CLASS
# The CLASS executable (https://github.com/lesgourg/class_public), or set the environment variable CLASS
CLASS = os.environ.get("CLASS", "/mn/stornext/u3/jonasbbe/pc/Dokumenter/simsilun_backreaction/class_public/class")

# The parameters of parameterfile.lua and the CLASS parameter each one sets
LUA_TO_CLASS = {
    "cosmology_h": "h",
    "cosmology_Omegab": "Omega_b",
    "cosmology_OmegaCDM": "Omega_cdm",
    "cosmology_OmegaK": "Omega_k",
    "cosmology_TCMB_kelvin": "T_cmb",
    "cosmology_As": "A_s",
    "cosmology_ns": "n_s",
    "cosmology_kpivot_mpc": "k_pivot",
    "ic_input_redshift": "z_pk",
}
# The same for cosmology_model = "w0waCDM", where a fluid with w(a) = w0 + wa (1 - a) replaces the cosmological
# constant (CLASS treats its perturbations with the PPF approximation, so w may cross -1)
LUA_TO_CLASS_W0WA = {**LUA_TO_CLASS, "cosmology_w0": "w0_fld", "cosmology_wa": "wa_fld"}


def neutrinos(Neffective, OmegaMNu):
    """CLASS neutrino parameters for SimulationCode's neutrinos: 3 species with temperature
    T_CMB (N_eff / 3)^(1/4) (4/11)^(1/3), sharing the mass that gives OmegaMNu."""
    if OmegaMNu == 0:
        return {"N_ur": Neffective}
    return {"N_ur": 0, "N_ncdm": 1, "deg_ncdm": 3, "Omega_ncdm": OmegaMNu,
            "T_ncdm": (Neffective / 3) ** 0.25 * (4 / 11) ** (1 / 3)}


def write_input_power(parameters, path):
    """Write the linear CDM+baryon P(k) at ic_input_redshift for the cosmology in parameters (the rest from
    parameterfile.lua) to path, as columns k (h/Mpc) and P(k) (Mpc/h)^3. The CLASS input is kept next to it, in
    <path>_class.ini, and nothing is done if that is unchanged."""
    def value(name):
        return parameters.get(name, base_parameter(name))

    # FML needs P(k) up to the corner of the IC grid (ic_nmesh = particle_Npart_1D), sqrt(3) times its Nyquist frequency
    kmax = 3**0.5 * np.pi * float(value("particle_Npart_1D")) / float(value("simulation_boxsize"))

    model = value("cosmology_model")
    mapping = {"LCDM": LUA_TO_CLASS, "w0waCDM": LUA_TO_CLASS_W0WA}.get(model)
    unknown = [p for p in parameters if p.startswith("cosmology_") and p not in (mapping or {})
               and p not in ("cosmology_model", "cosmology_Neffective", "cosmology_OmegaMNu")]
    if mapping is None or unknown:
        raise SystemExit(f"The input P(k) is set up for cosmology_model = LCDM or w0waCDM, not {model}, "
                         f"and for the parameters in LUA_TO_CLASS, not {unknown}")

    class_parameters = {class_name: value(lua_name) for lua_name, class_name in mapping.items()}
    if model == "w0waCDM":
        class_parameters["Omega_Lambda"] = 0  # The fluid then fills the rest of the energy budget
    class_parameters.update(neutrinos(float(value("cosmology_Neffective")), float(value("cosmology_OmegaMNu"))))
    # CLASS takes the helium fraction from its BBN table, which ends at omega_b = 0.0329: beyond it (wide priors)
    # fix it at the value at the end of the table (it hardly affects the matter P(k))
    omega_b = float(value("cosmology_Omegab")) * float(value("cosmology_h"))**2
    if omega_b > 0.0328:
        class_parameters["YHe"] = 0.2489
    ini = "output = mPk\n" + f"P_k_max_h/Mpc = {max(100.0, 1.1 * kmax)}\nk_per_decade_for_pk = 32\n"
    ini += "".join(f"{name} = {v}\n" for name, v in class_parameters.items())
    ini_file = path.removesuffix(".txt") + "_class.ini"
    if os.path.exists(path) and os.path.exists(ini_file) and open(ini_file).read() == ini:
        return  # Already computed with exactly this CLASS input
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:  # CLASS only accepts short output paths
        with open(os.path.join(tmp, "input.ini"), "w") as f:
            f.write(ini + f"root = {tmp}/\n")
        result = subprocess.run([CLASS, os.path.join(tmp, "input.ini")], capture_output=True, text=True)
        if result.returncode != 0:
            raise SystemExit(f"CLASS failed for {path}:\n{ini}{result.stdout[-2000:]}{result.stderr[-2000:]}")
        massive_neutrinos = float(value("cosmology_OmegaMNu")) > 0
        k, P = np.loadtxt(os.path.join(tmp, "00_pk_cb.dat" if massive_neutrinos else "00_pk.dat"), unpack=True)  # CDM + baryons
    np.savetxt(path, np.column_stack([k, P]), header="k (h/Mpc)   P(k) (Mpc/h)^3, linear CDM+baryon from CLASS")
    with open(ini_file, "w") as f:  # The CLASS input, as a record and to know when to recompute
        f.write(ini)
    print(f"Computed the input P(k) with CLASS: {path}")


def sigma8_of_file(path):
    """sigma8 of a linear P(k) file (k in h/Mpc, P in (Mpc/h)^3): the rms in spheres of 8 Mpc/h."""
    k, P = np.loadtxt(path, unpack=True)
    x = 8.0 * k
    W = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
    return float(np.sqrt(np.trapz(k**3 * P * W**2 / (2.0 * np.pi**2), np.log(k))))


def write_input_power_sigma8(parameters, sigma8, path):
    """As write_input_power, with A_s set so that the spectrum at z = 0 has this sigma8 (linear P scales with A_s: one
    trial spectrum at Planck's A_s, then the final one). Returns A_s (6 digits)."""
    trial = path.removesuffix(".txt") + "_trial.txt"
    write_input_power({**parameters, "cosmology_As": PLANCK["cosmology_As"]}, trial)
    A_s = float(f"{PLANCK['cosmology_As'] * (sigma8 / sigma8_of_file(trial)) ** 2:.6g}")
    for f in (trial, trial.removesuffix(".txt") + "_class.ini"):
        os.remove(f)
    write_input_power({**parameters, "cosmology_As": A_s}, path)
    return A_s


# ---------------------------------------------------------------------------------------------- one run
def is_finished(folder, redshifts=(0.0,), table="hybridbias"):
    """Every output written: snapshot_*_z<z>/<table>_z<z>.txt for each redshift (table "hybridbias_cv" for the spectra
    with the control variate, written last), or pofk_44.txt for runs made with COLASolver (one file per spectrum)."""
    return all(any(os.path.exists(os.path.join(snapshot, f)) for snapshot in glob.glob(f"{folder}/snapshot_*_z{z:.3f}")
                   for f in (f"{table}_z{z:.3f}.txt", "pofk_44.txt")) for z in redshifts)


def run(name, ntasks=64, **parameters):
    """Run parameterfile.lua with PROJECT and these parameters changed in results/<name>/, unless it has finished.
    A run that overfills a particle buffer is run again once with particle_allocation_factor 1.5. Returns the folder."""
    folder = os.path.join(ROOT, "results", name)
    if PLOT_ONLY:
        return folder
    if is_finished(folder, parameters.get("output_redshifts", [0.0])):
        counts["already finished"] += 1
        return folder
    base = open(BASE_PARAMETER_FILE).read()
    for key in {**PROJECT, **parameters}:  # SimulationCode only warns about unknown parameters and runs without them
        if not re.search(rf"^\s*{key}\s*=", base, flags=re.M):
            raise SystemExit(f"{key} is not in {BASE_PARAMETER_FILE} (a misspelt or old parameter name?)")
    os.makedirs(folder, exist_ok=True)
    if any(p.startswith("cosmology_") for p in parameters) and "ic_input_filename" not in parameters:
        input_file = os.path.join(folder, "input_power.txt")
        write_input_power(parameters, input_file)
        parameters.update(ic_type_of_input="powerspectrum", ic_input_filename=input_file)

    # COLASolver made the bias spectra on the grid of the matter spectrum; SimulationCode has its own hybridbias_nmesh
    if "pofk_nmesh" in parameters:
        parameters.setdefault("hybridbias_nmesh", parameters["pofk_nmesh"])
    parameters = {**PROJECT, **parameters}  # The run's own parameters win

    text = base
    for key, value in {**parameters, "output_folder": folder}.items():
        # The comment at the end of the line (the SimulationCode default) is dropped with the old value
        text = re.sub(rf"^(\s*){key}\s*=.*$", rf"\g<1>{key} = {lua(value)}", text, flags=re.M)
    parameter_file = os.path.join(folder, "parameterfile.lua")
    open(parameter_file, "w").write(text)

    command = ["mpirun", "-np", str(ntasks), NBODY, parameter_file]
    counts["run"] += 1
    if DRY_RUN:
        print("DRY_RUN:", " ".join(command))
        return folder
    print(f"{time.strftime('%F %T')} Running {name} with {ntasks} tasks", flush=True)
    current_log = os.path.join(os.path.dirname(folder), "current_log.txt")  # Follow with tail -F
    try:  # Several nodes may run in the same parent folder at once
        if os.path.lexists(current_log):
            os.remove(current_log)
        os.symlink(os.path.join(folder, "log.txt"), current_log)
    except OSError:
        pass
    # Each MPI task gets its share of the hardware threads, and Intel MPI pins it to its own cores
    env = {"OMP_NUM_THREADS": str(max(1, os.cpu_count() // ntasks)), "I_MPI_PIN_DOMAIN": "omp", **os.environ}
    start = time.time()
    with open(os.path.join(folder, "log.txt"), "w") as log:  # Input paths in the parameter file are relative to ROOT
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
    if is_finished(folder, parameters.get("output_redshifts", [0.0])):
        print(f"{time.strftime('%F %T')} Finished {name} in {(time.time() - start) / 60:.0f} min", flush=True)
    elif "exceeds allocated particle capacity" in open(os.path.join(folder, "log.txt")).read() \
            and parameters.get("particle_allocation_factor", 0) < 1.5:
        print(f"{time.strftime('%F %T')} {name} overfilled a particle buffer: again with allocation factor 1.5")
        return run(name, ntasks, **{**parameters, "particle_allocation_factor": 1.5})
    else:
        print(f"{time.strftime('%F %T')} ERROR: {name} failed, see {folder}/log.txt", flush=True)
        counts["failed"] += 1
    return folder


def summary():
    """Print how many runs were done, skipped and failed; with --dry-run, stop the script here (no figures)."""
    if not PLOT_ONLY:
        print(", ".join(f"{n} {what}" for what, n in counts.items()))
    if DRY_RUN:
        sys.exit()


def gravity_parameters(model):
    """The parameters of a gravity model: "GR"; "F5" for f(R) with fofr0 = 1e-5 (F4: 1e-4, ...); "mu_<name>" for
    gravity_model = "mu" with table params/mu_tables/<name>.txt; or (A, n) for mu(a) = 1 + A a^n."""
    if model == "GR":
        return {"gravity_model": "GR"}
    if isinstance(model, tuple):
        return {"gravity_model": "mu", "gravity_model_mu_parametrization": "powerlaw",
                "gravity_model_mu_powerlaw_params": list(model)}
    if model.startswith("mu_"):
        return {"gravity_model": "mu", "gravity_model_mu_parametrization": "table",
                "gravity_model_mu_filename": f"params/mu_tables/{model[3:]}.txt"}
    return {"gravity_model": "f(R)", "gravity_model_fofr_fofr0": 10.0 ** -int(model[1:])}


def steps_per_interval(nsteps, redshifts):
    """nsteps time steps split over the intervals between outputs at these redshifts, in proportion to the change in
    a, so the steps are as long as in a run with only the last output. Rounded down, then the intervals with the
    largest remainders get one more step each, until they add up to nsteps."""
    a = [1 / (1 + float(base_parameter("ic_initial_redshift")))] + [1 / (1 + z) for z in redshifts]
    exact = [nsteps * (a[i + 1] - a[i]) / (1 - a[0]) for i in range(len(redshifts))]
    steps = [int(x) for x in exact]
    for i in sorted(range(len(exact)), key=lambda i: steps[i] - exact[i])[:nsteps - sum(steps)]:
        steps[i] += 1
    return steps


# ---------------------------------------------------------------------------------------------- many runs on many nodes
def claim(folder):
    """True for the one process, on any node, that creates <folder>/.claim: this is how nodes share a list of jobs.
    A failed or interrupted job keeps its .claim (delete it to run the job again)."""
    os.makedirs(folder, exist_ok=True)
    try:
        os.close(os.open(os.path.join(folder, ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def other_users():
    """Users other than us and system accounts with a process using > 10% CPU or > 2 GB on this node."""
    lines = subprocess.run(["ps", "-eo", "user:32,pcpu,rss"], capture_output=True, text=True).stdout.splitlines()[1:]
    system = ("root", "dbus", "polkitd", "chrony", "rpc", "nslcd", "munge", "slurm", "nobody", "postfix", "libstor")
    return sorted({user for user, cpu, rss in map(str.split, lines)
                   if user != os.environ.get("USER") and not user.startswith(system)
                   and (float(cpu) > 10 or int(rss) > 2_000_000)})


def deadline(hhmm):
    """The next time it is HH:MM, as a Unix time (for work(..., deadline=...))."""
    now = datetime.datetime.now()
    d = now.replace(hour=int(hhmm[:2]), minute=int(hhmm[3:]), second=0, microsecond=0)
    return (d if d > now else d + datetime.timedelta(days=1)).timestamp()


def work(jobs, progress, workers=1, until=None, stop_file=None, keep=None, table="hybridbias_cv"):
    """Run the jobs [(name, ntasks, parameters)] in order, skipping those that have finished (all output_redshifts
    with the control variate) or that another node has claimed, so every node can run the same command. Waits while
    another user is active on the node. Stops taking jobs after the Unix time `until` or once stop_file exists (a disk
    guard). workers > 1 runs that many jobs at once on the node (small runs). keep: after a run has finished, delete
    its files that do not start with one of these prefixes (e.g. the regenerable tables of the low-res runs).
    Each job is logged to progress: time, name, seconds, ok/FAILED, node. table: the file that marks a finished
    output ("hybridbias" for runs without the control variate)."""
    if workers > 1:  # several runs share the node: no pinning, the threads split between them
        os.environ["I_MPI_PIN"] = "off"
        os.environ["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 128) // (workers * jobs[0][1])))
    queue = iter(jobs)  # shared by the workers (next() on a list iterator is thread safe)

    def worker():
        for name, ntasks, parameters in queue:
            folder, redshifts = os.path.join(ROOT, "results", name), parameters.get("output_redshifts", [0.0])
            stopped = lambda: (until and time.time() > until) or (stop_file and os.path.exists(stop_file))
            while not stopped() and other_users():
                time.sleep(60)
            if stopped():
                return
            if is_finished(folder, redshifts, table) or not claim(folder):
                continue
            start = time.time()
            run(name, ntasks, **parameters)
            ok = is_finished(folder, redshifts, table)
            if ok and keep:
                for f in os.listdir(folder):
                    if os.path.isfile(os.path.join(folder, f)) and not f.startswith((*keep, ".")):
                        os.remove(os.path.join(folder, f))
            with open(progress, "a") as f:
                f.write(f"{time.strftime('%F %T')} {name} {time.time() - start:.0f} s {'ok' if ok else 'FAILED'} "
                        f"{os.uname().nodename}\n")

    with ThreadPoolExecutor(workers) as pool:
        for future in [pool.submit(worker) for _ in range(workers)]:
            future.result()  # raise a worker's exception here instead of losing it


def status(jobs, table="hybridbias_cv"):
    """Print how many of the jobs [(name, ntasks, parameters)] have finished, and list those claimed but not finished
    (running now, failed, or orphaned by a node that crashed: delete their .claim to run them again)."""
    done, claimed = 0, []
    for name, _, parameters in jobs:
        folder = os.path.join(ROOT, "results", name)
        if is_finished(folder, parameters.get("output_redshifts", [0.0]), table):
            done += 1
        elif os.path.exists(os.path.join(folder, ".claim")):
            log = os.path.join(folder, "log.txt")
            age = (time.time() - os.path.getmtime(log)) / 60 if os.path.exists(log) else float("nan")
            claimed.append(f"  {name}: claimed, log last written {age:.0f} min ago")
    print(f"{done} of {len(jobs)} finished, {len(claimed)} claimed but not finished"
          + (" (a log not written for > 30 min means failed or orphaned):" if claimed else ""), *claimed, sep="\n")


# ---------------------------------------------------------------------------------------------- scans
@dataclass
class Run:
    folder: str
    values: tuple  # Of the parameters that are varied
    model: str     # Gravity model, "GR", "F5", ..., or None
    seed: int
    reverse: bool  # Reversed phases


@dataclass
class Scan:
    name: str
    parameters: list  # Names of the varied parameters, without "cosmology_"
    reference: tuple  # Their fiducial values, or None
    models: list
    runs: list


# Parameters renamed in SimulationCode keep their COLASolver name in the run folders, so finished runs are still found
FOLDER_NAMES = {"hybridbias_smoothing_scale": "pofk_bias_smoothing_scale_hmpc"}


def short(name):
    """The name of a parameter in run folders and figure labels."""
    return FOLDER_NAMES.get(name, name).removeprefix("cosmology_")


def scan(name, vary=None, one_at_a_time=None, fixed={}, gravity=None, seeds=None, phases=("normal", "reversed"),
         ntasks=64):
    """Runs in results/scans/<name>/<values>[_<gravity>]_seed<seed>_<phase>/, where <values> are the parameters that
    differ from the fiducial (or "fiducial"). Give either
        vary:          {parameter: [values]}, to run every combination, or
        one_at_a_time: {parameter: [values]}, to change one parameter at a time, the others fiducial (from fixed, or
                       else parameterfile.lua), plus one fiducial run.
    fixed:   {parameter: value} for all runs
    gravity: f(R) models, e.g. ["F5"]: every point is then run in GR and these, from the same initial conditions
    seeds:   default the one in parameterfile.lua
    Returns the Scan, for scan_figures() in spectra.py."""
    parameters = list(vary or one_at_a_time)
    if vary:
        reference, points = None, list(itertools.product(*vary.values()))
    else:
        reference = tuple(fixed.get(p, fiducial(p)) for p in parameters)
        points = [reference] + [reference[:i] + (value,) + reference[i + 1:]
                                for i, values in enumerate(one_at_a_time.values()) for value in values if value != reference[i]]
    models = ["GR"] + gravity if gravity else [None]
    runs = []
    for values in points:
        changed = {p: v for p, v, ref in zip(parameters, values, reference or [None] * len(values)) if v != ref}
        settings = {**fixed, **dict(zip(parameters, values))}
        if any(p.startswith("cosmology_") for p in settings):  # The input P(k), computed once per cosmology
            cosmology = "_".join(f"{short(p)}{v}" for p, v in changed.items() if p.startswith("cosmology_"))
            input_file = os.path.join(ROOT, "results", "scans", name, "input", f"pofk_{cosmology or 'fiducial'}.txt")
            if not PLOT_ONLY:
                write_input_power(settings, input_file)
            settings.update(ic_type_of_input="powerspectrum", ic_input_filename=input_file)
        label = "_".join(f"{short(p)}{v}" for p, v in changed.items()) or "fiducial"
        for model in models[::-1]:  # f(R) before GR, as it needs the most memory
            model_settings = {**gravity_parameters(model), "ic_use_gravity_model_GR": True} if model else {}
            for seed in seeds or [int(base_parameter("ic_random_seed"))]:
                for phase in phases:
                    folder = run(f"scans/{name}/{label}{'_' + model if model else ''}_seed{seed}_{phase}", ntasks,
                                 **settings, **model_settings, ic_random_seed=seed, ic_reverse_phases=phase == "reversed")
                    runs.append(Run(folder, values, model, seed, phase == "reversed"))
    summary()
    return Scan(name, [short(p) for p in parameters], reference, models, runs)


if __name__ == "__main__":
    def parse(value):
        """1024 -> 1024, [1.0, 0.0] -> list, True/true -> True, f(R) -> "f(R)"."""
        if value.lower() in ("true", "false"):
            return value.lower() == "true"
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value

    name, *assignments = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    parameters = {key: parse(value) for key, value in (assignment.split("=", 1) for assignment in assignments)}
    run(name, **parameters)
    summary()
