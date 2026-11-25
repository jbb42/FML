#!/bin/bash
# Overnight 2026-11-23/24, one per compute node (tmux): the wide fixing test (parts 2-5), the production smoke test,
# then the low-resolution emulator test with the wide prior. The decisions are made by scripts/overnight.py (rastaban).
S=/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/scripts
R=$S/../results
H=$(hostname -s)
L=$R/overnight/node_$H.log
mkdir -p $R/overnight
log() { echo "$(date '+%F %T') $*" >> $L; }
cd $S
# part 2 is run by the earlier driver session (fixpart2); wait for it
while tmux has-session -t =fixpart2 2>/dev/null; do sleep 30; done
log "fixing test (parts 3-5)"
until [ -e $R/fixing_test_wide/fixing_final ]; do
    python3 run_fixing_test_wide.py >> $L 2>&1
    [ $(date +%H%M) -ge 0300 ] && [ $(date +%H%M) -lt 1200 ] && break   # never wait for the decision past 03:00
    sleep 60
done
python3 run_fixing_test_wide.py >> $L 2>&1   # the jobs the decision added
log "production smoke test"
python3 run_production.py production_smoke_wide 1 >> $L 2>&1
log "low-res emulator test"
until [ -e $R/lowres_wide/design_done ]; do sleep 60; done
python3 run_lowres_wide.py 07:45 >> $L 2>&1
log "done"
touch $R/overnight/node_done_$H
