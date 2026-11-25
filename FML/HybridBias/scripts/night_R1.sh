#!/bin/bash
# rastaban, tmux "nightR1" (2026-11-24/25): designs for the overnight R1 tests, disk guard, analyses, report.
S=/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/scripts; R=$S/../results; L=$R/lowres_wide; O=$R/overnight
cd $S; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
log() { echo "$(date '+%F %T') $*" >> $O/night_R1.log; }
log start; python3 run_lowres_R1.py --extension >> $O/night_R1.log 2>&1 && touch $L/R1z_ready; log "designs done"
guard() { s=$(du -s $L | awk '{print $1}'); [ "$s" -gt 18000000 ] && { touch $L/STOP_R1; log "DISK GUARD $s kB: STOP_R1"; }; }
until [ $(ls $O/r1_done_* 2>/dev/null | wc -l) -ge 4 ]; do guard; sleep 300; done
log "R1 512 + extremes done"; python3 emulator_lowres_R1.py > $O/R1_512.txt 2>&1; cp $L/emulator_R1_summary.txt $L/emulator_R1_summary_512.txt
until [ $(ls $O/n2_done_* 2>/dev/null | wc -l) -ge 4 ] || [ $(date +%H%M) -ge 0700 -a $(date +%H%M) -lt 1200 ]; do guard; sleep 300; done
log "overnight runs done"
for z in 1.5 1 0.5 0; do R1_VERSION=R1z R1_Z=$z python3 emulator_lowres_R1.py > /dev/null 2>&1; done
python3 emulator_lowres_R1.py > /dev/null 2>&1
{ echo "REPORT R1 tests $(date '+%F %T')"; echo; echo "== extremes (production resolution)"; cat $R/extremes_R1/progress.txt; grep -l "particle_allocation_factor\|overfilled" $R/extremes_R1/c*/*/log.txt 2>/dev/null
  echo; echo "== low-res progress: $(grep -c ' ok ' $L/progress_R1.txt) ok, $(grep -c FAILED $L/progress_R1.txt) failed"; grep FAILED $L/progress_R1.txt | head
  echo; echo "== R1, N up to 512 (evening)"; cat $L/emulator_R1_summary_512.txt; echo; echo "== R1, N up to 1024"; cat $L/emulator_R1_summary.txt
  for z in 1.5 1 0.5 0; do echo; echo "== R1z z=$z"; cat $L/emulator_R1z_z${z}_summary.txt; done; echo; du -sh $L; } > $O/REPORT_R1.txt 2>&1
log "REPORT_R1.txt written"
