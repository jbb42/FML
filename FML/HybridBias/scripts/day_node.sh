#!/bin/bash
# 2026-11-24, one per compute node (tmux "day"): the 3-mu low-res test, then the random-value fixing test for n_s,
# then for h (its design is released by the first node that gets there).
S=/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/scripts
R=$S/../results
H=$(hostname -s)
L=$R/overnight/day_$H.log
log() { echo "$(date '+%F %T') $*" >> $L; }
cd $S
log "3-mu low-res test"
python3 run_lowres_m3.py >> $L 2>&1
log "interior test n_s"
python3 run_fixing_test_wide.py >> $L 2>&1
mv -n $R/fixing_test_wide/design_interior_h.txt.pending $R/fixing_test_wide/design_interior_h.txt 2>/dev/null
log "interior test h"
python3 run_fixing_test_wide.py >> $L 2>&1
log "done"
touch $R/overnight/day_done_$H
