#!/bin/bash
# Production run 1 (mock 1: Omega_cold 0.31, h 0.67, sigma8 0.81, w0 -0.9, wa -0.2), 1024^3 particles in 1024 Mpc/h, GADGET-4 TreePM, on one EPYC node (euclid22-32).
#   GADGET-4 with w0wa: upstream c64a4a2 (submodule mock/gadget4) + mock/gadget4_w0wa.patch, built from ~/local/src/gadget4 branch w0wa
#   1. Simulation (run/Gadget4, param_run.txt): snapshots at exactly z = 1.5, 1, 0.5, 0.25, 0 and the matter P(k) there
#   2. Halo finding (post/Gadget4, param_post.txt, RestartFlag 3): FoF + SUBFIND on each snapshot
#   3. Restart files deleted (the snapshots, P(k) and halo catalogues are kept)
# Start (from any machine):  ssh euclid22 'setsid nohup <this script> > <this folder>/production.log 2>&1 < /dev/null &'
# Logs in this folder: status.txt (steps and times), run.log / time.log (simulation), post_N.log (halo finding),
# ram_MB.txt (node RAM in use: before the start and the peak).
# Guards (checked every 2 min): stops everything if the output folder exceeds DISK_CAP_GB, or if the node has less
# than RAM_MIN_FREE_MB available (other users on the node; better to stop than to make the node swap).
NTASKS=128
DISK_CAP_GB=450          # expected peak ~330 GB: 5 snapshots x 30 GB + groups + restart files (85 GB, plus the backup)
RAM_MIN_FREE_MB=15000
HERE=/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/L1024_N1024
OUT=/mn/stornext/d8/data/jonasbbe/gadget_mock/L1024_N1024

cd "$HERE" || exit 1
log() { echo "$(date +%F\ %T) $*" >> status.txt; }
stop_gadget() { pkill -u "$(id -un)" -f "[L]1024_N1024/(run|post)/Gadget4"; sleep 20; pkill -9 -u "$(id -un)" -f "[L]1024_N1024/(run|post)/Gadget4"; }

log "start $(hostname -s) ntasks=$NTASKS"
mkdir -p "$OUT"
base=$(free -m | awk '/Mem/{print $3}')
(
  peak=0
  while true; do
    used=$(free -m | awk '/Mem/{print $3}')
    avail=$(free -m | awk '/Mem/{print $7}')
    if [ "$used" -gt "$peak" ]; then peak=$used; echo "baseline $base peak $peak" > ram_MB.txt; fi
    if [ "$avail" -lt "$RAM_MIN_FREE_MB" ]; then log "GUARD: only $avail MB RAM available, stopping"; touch STOPPED; stop_gadget; exit; fi
    gb=$(du -s --block-size=1G "$OUT" | cut -f1)
    if [ "$gb" -gt "$DISK_CAP_GB" ]; then log "GUARD: output $gb GB > $DISK_CAP_GB GB, stopping"; touch STOPPED; stop_gadget; exit; fi
    sleep 120
  done
) &
guard=$!

# 1. Simulation
/usr/bin/time -v mpirun -np $NTASKS "$HERE/run/Gadget4" param_run.txt > run.log 2> time.log
status=$?
log "simulation exit $status"
if [ $status -ne 0 ] || [ -e STOPPED ] || ! grep -q "endrun called" run.log; then log "simulation did not finish, no halo finding"; kill $guard; exit 1; fi

# 2. Halo finding on each snapshot
for s in 0 1 2 3 4; do
  /usr/bin/time -v mpirun -np $NTASKS "$HERE/post/Gadget4" param_post.txt 3 $s > post_$s.log 2>&1
  log "halo finding snapshot $s exit $?"
  [ -e STOPPED ] && { kill $guard; exit 1; }
done

# 3. Clean up
rm -rf "$OUT/restartfiles"
log "done; output $(du -sh "$OUT" | cut -f1)"
kill $guard
