#!/bin/bash
# Usage: run_test.sh DIR NTASKS EXECUTABLE [GADGET RestartFlag and snapshot number, e.g. 3 2]
# Runs GADGET-4 in DIR with NTASKS MPI tasks on this node; records the wall time and memory (time.log) and the node's
# used RAM before the run and at its peak (sampled every 5 s; ram_MB.txt)
dir=$1; ntasks=$2; exe=$3; shift 3; extra="$*"
cd "$dir" || exit 1
base=$(free -m | awk '/Mem/{print $3}')
( peak=0; while true; do u=$(free -m | awk '/Mem/{print $3}'); if [ "$u" -gt "$peak" ]; then peak=$u; echo "baseline $base peak $peak" > ram_MB.txt; fi; sleep 5; done ) &
sampler=$!
echo "$(date +%F\ %T) start $(hostname -s) ntasks=$ntasks" > status.txt
/usr/bin/time -v mpirun -np "$ntasks" "$exe" param.txt $extra > run.log 2> time.log
echo "$(date +%F\ %T) exit $?" >> status.txt
kill $sampler
