#!/bin/bash
# 2026-11-24, one per compute node (tmux "r1"): tests of the proposed prior (run_lowres_R1.py): low-res up to 256
# training points, the production-resolution extremes, then low-res up to 512.
S=/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/scripts
R=$S/../results
H=$(hostname -s)
L=$R/overnight/r1_$H.log
log() { echo "$(date '+%F %T') $*" >> $L; }
cd $S
log "low-res R1 up to 256"; python3 run_lowres_R1.py lowres 256 >> $L 2>&1
log "extremes";             python3 run_lowres_R1.py extremes >> $L 2>&1
log "low-res R1 up to 512"; python3 run_lowres_R1.py lowres 512 >> $L 2>&1
log "done"; touch $R/overnight/r1_done_$H
