#!/usr/bin/env python3
"""Overnight test pipeline 2026-11-23/24 (rastaban): decides follow-up tests from the results and writes the report.

The compute nodes run scripts/night_node.sh (one per node, in tmux): the wide fixing test (parts 2-5), then a
production smoke test, then the low-resolution emulator test with the wide prior. This script:
  1. runs the extra N-test variants (halofit stand-in) on rastaban once the low-res designs are written;
  2. when part 3 of the fixing test (h, n_s, Omega_b one at a time, at the corners of the BACCO box) is finished,
     decides per parameter from the worst effect / noise of one run:
         < 1          fixable at Planck (even at the corners)
         1 - 3        borderline: part 5 = 6 more cosmologies with the parameter at random values inside its range
                      (the typical instead of the worst-case error; at most 2 parameters, the closest to fixable)
         > 3          must be varied
     and then writes fixing_final (the nodes stop waiting for more fixing jobs);
  3. analyses the low-res emulator test at 05:00 (partial) and at the end;
  4. writes results/overnight/REPORT.txt (all results, the decision and the recommendation) and STATUS.txt (every 10 min).

    python3 scripts/overnight.py        (in tmux on rastaban)
"""
import datetime
import glob
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import runs  # noqa: E402

R = os.path.join(runs.ROOT, "results")
OUT = os.path.join(R, "overnight")
FIX = os.path.join(R, "fixing_test_wide")
LOW = os.path.join(R, "lowres_wide")
NTEST = os.path.join(R, "emulator_n_test_wide")
END = datetime.datetime(2026, 11, 24, 7, 40)  # nodes take no new low-res job after 07:45
PARAMS = ("h", "ns", "Ob")
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def log(msg):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "log.txt"), "a") as f:
        f.write(line + "\n")


def sh(cmd, out_file=None, env=ENV):
    """Run a command in scripts/, its output appended to out_file (or returned)."""
    r = subprocess.run(cmd, cwd=HERE, shell=True, capture_output=True, text=True, env=env)
    if out_file:
        with open(out_file, "a") as f:
            f.write(r.stdout + r.stderr)
    return r.stdout + r.stderr


def count(pattern):
    return len(glob.glob(pattern))


def status():
    import run_fixing_test_wide as fx
    js = fx.jobs()
    done = sum(fx.finished(os.path.join(FIX, f"c{j[0]:03d}", j[2], j[1])) for j in js)
    failed = sh(f"grep -c FAILED {FIX}/progress.txt 2>/dev/null").strip() or "0"
    low_done = count(f"{LOW}/*/*/c*/*/snapshot_TestSim_z0.000/hybridbias_cv_z0.000.txt")
    low_fail = sh(f"grep -c FAILED {LOW}/progress.txt 2>/dev/null").strip() or "0"
    smoke = count(f"{R}/production_smoke_wide/c000/*/snapshot_TestSim_z0.000/hybridbias_cv_z0.000.txt")
    du = sh(f"du -sh {FIX} {LOW} {R}/production_smoke_wide 2>/dev/null | awk '{{print $1}}' | tr '\\n' ' '")
    text = (f"{time.strftime('%F %T')}\n"
            f"fixing test (parts 1-5): {done} / {len(js)} runs finished, {failed} failed\n"
            f"production smoke test: {smoke} / 2 runs finished\n"
            f"low-res emulator test: {low_done} / 3672 runs finished, {low_fail} failed\n"
            f"N-test variants: {sorted(os.path.basename(p) for p in glob.glob(NTEST + '/summary_*.txt'))}\n"
            f"disk (fixing, low-res, smoke): {du}\n"
            f"decision: {open(os.path.join(OUT, 'decision.txt')).read() if os.path.exists(os.path.join(OUT, 'decision.txt')) else 'pending'}\n")
    with open(os.path.join(OUT, "STATUS.txt"), "w") as f:
        f.write(text)
    # disk guard: the low-res test should need ~1.1 GB
    size = sh(f"du -s {LOW} 2>/dev/null | awk '{{print $1}}'").strip()
    if size and int(size) > 8_000_000:
        log(f"DISK GUARD: {LOW} is {size} kB > 8 GB: stopping the nodes' low-res jobs (STOP file)")
        open(os.path.join(LOW, "STOP"), "w").close()


def part3_finished():
    import run_fixing_test_wide as fx
    js = [j for j in fx.jobs() if j[2].startswith("only_") and j[0] < fx.INTERIOR_FIRST]
    return js and all(fx.finished(os.path.join(FIX, f"c{j[0]:03d}", j[2], j[1])) for j in js)


def ratios():
    """Worst single effect / noise of one run, per parameter (max over z and k range)."""
    import analyze_fixing_test_wide as an
    import run_fixing_test_wide as fx
    noise = an.noise()
    rows = [l.split() for l in open(fx.DESIGN_SINGLE) if not l.startswith("#") and l.split()[1] == "GR"]
    out = {p: 0.0 for p in PARAMS}
    for r in rows:
        c = int(r[0])
        for z in (1.0, 0.0):
            try:
                k, Dref = an.D(c, "s8only", z)
            except OSError:
                continue
            for p in PARAMS:
                try:
                    m = an.mean_measure(k, an.D(c, f"only_{p}", z)[1], Dref)
                except OSError:
                    continue
                out[p] = max(out[p], max(x / n for x, n in zip(m, noise[z])))
    return out


def decide():
    rt = ratios()
    fixable = [p for p in PARAMS if rt[p] < 1]
    vary = [p for p in PARAMS if rt[p] > 3]
    border = sorted([p for p in PARAMS if 1 <= rt[p] <= 3], key=lambda p: rt[p])
    run_interior, skipped = border[:2], border[2:]
    text = ("worst effect / noise at the corners: " + ", ".join(f"{p} {rt[p]:.2f}" for p in PARAMS) +
            f"; fixable: {fixable}; must vary: {vary}; borderline: {border} -> interior test for {run_interior}" +
            (f" (no time for {skipped})" if skipped else ""))
    log("DECISION " + text)
    with open(os.path.join(OUT, "decision.txt"), "w") as f:
        f.write(text + "\n")
    for p in run_interior:
        log(f"writing the interior test for {p}")
        sh(f"python3 run_fixing_test_wide.py --design-interior {p}", os.path.join(OUT, "interior_design.log"))
    open(os.path.join(FIX, "fixing_final"), "w").close()
    log("fixing_final written: the nodes run the remaining fixing jobs, then the smoke test and the low-res test")
    return rt, fixable, vary, border, run_interior


def report(final):
    an = sh("python3 analyze_fixing_test_wide.py")
    low = open(os.path.join(LOW, "emulator_summary.txt")).read() if os.path.exists(
        os.path.join(LOW, "emulator_summary.txt")) else "(not analysed)"
    nts = "\n".join(f"--- {os.path.basename(p)}\n" + "".join(l for l in open(p) if "residual" in l)
                    for p in sorted(glob.glob(NTEST + "/summary_*.txt")))
    smoke = sh(f"tail -5 {R}/production_smoke_wide/progress.txt 2>/dev/null; ls {R}/production_smoke_wide/c000/*/"
               "snapshot_TestSim_z0.000/ 2>/dev/null")
    sb = "/mn/stornext/u3/jonasbbe/pc/Dokumenter/symboltz_test/RESULT.txt"
    symboltz = open(sb).read() if os.path.exists(sb) else "(not run)"
    decision = open(os.path.join(OUT, "decision.txt")).read() if os.path.exists(
        os.path.join(OUT, "decision.txt")) else "(no decision: part 3 not finished)"
    text = (f"OVERNIGHT REPORT ({'final' if final else 'intermediate'}, {time.strftime('%F %T')})\n"
            f"{'=' * 100}\n\nSTATUS\n{open(os.path.join(OUT, 'STATUS.txt')).read()}\n"
            f"AUTOMATIC DECISION (fixing test part 3 -> part 5)\n{decision}\n"
            f"{'=' * 100}\nFIXING TEST (analyze_fixing_test_wide.py)\n{an}\n"
            f"{'=' * 100}\nLOW-RES EMULATOR TEST, WIDE PRIOR (emulator_lowres_wide.py)\n{low}\n"
            f"{'=' * 100}\nHALOFIT N-TEST, ALL VARIANTS (emulator_n_test_wide.py; residual version)\n{nts}\n"
            f"{'=' * 100}\nPRODUCTION SMOKE TEST (results/production_smoke_wide)\n{smoke}\n"
            f"{'=' * 100}\nSYMBOLTZ VS CLASS (side test, not in the pipeline)\n{symboltz}\n")
    with open(os.path.join(OUT, "REPORT.txt"), "w") as f:
        f.write(text)
    log(f"wrote REPORT.txt ({'final' if final else 'intermediate'})")


def main():
    os.makedirs(OUT, exist_ok=True)
    log("overnight.py started")
    decided = os.path.exists(os.path.join(FIX, "fixing_final"))
    # restart-safe: the extra N-tests are started once (their log exists afterwards)
    ntests_started = os.path.exists(os.path.join(NTEST, "run_extra.log"))
    low_partial = False
    last_status = 0
    while True:
        now = datetime.datetime.now()
        if time.time() - last_status > 600:
            status()
            last_status = time.time()
        if not ntests_started and os.path.exists(os.path.join(LOW, "design_done")):
            ntests_started = True
            log("starting the extra N-test variants on rastaban")
            subprocess.Popen("OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python3 emulator_n_test_wide.py "
                             "8d_h 8d_Ob 8d_ns 7d_hOb 7d_hns > ../results/emulator_n_test_wide/run_extra.log 2>&1",
                             cwd=HERE, shell=True)
        if not decided and (part3_finished() or now > datetime.datetime(2026, 11, 24, 2, 0)):
            decided = True
            try:
                decide()
            except Exception as e:  # never block the nodes
                log(f"decision failed ({e!r}): fixing_final written without interior tests")
                open(os.path.join(FIX, "fixing_final"), "w").close()
            report(final=False)
        if not low_partial and now > datetime.datetime(2026, 11, 24, 5, 0):
            low_partial = True
            log("intermediate low-res emulator analysis")
            sh("python3 emulator_lowres_wide.py", os.path.join(OUT, "lowres_analysis.log"))
            report(final=False)
        nodes_done = count(os.path.join(OUT, "node_done_*")) >= 4
        if nodes_done or now > END:
            log("nodes finished" if nodes_done else "07:40: final analysis with what is finished")
            status()
            sh("python3 emulator_lowres_wide.py", os.path.join(OUT, "lowres_analysis.log"))
            report(final=True)
            status()
            log("overnight.py done")
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
