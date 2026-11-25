#!/bin/bash
# compute node, tmux "n2": after r1_node.sh, the 4-redshift R1z runs, then R1 extended to 1024.
S=/mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/scripts; R=$S/../results; H=$(hostname -s); L=$R/overnight/n2_$H.log
cd $S
until [ -e $R/overnight/r1_done_$H ] && [ -e $R/lowres_wide/R1z_ready ]; do sleep 60; done
echo "$(date) R1z" >> $L; python3 run_lowres_R1.py lowres_z 256 >> $L 2>&1
echo "$(date) R1 1024" >> $L; python3 run_lowres_R1.py lowres 1024 >> $L 2>&1
echo "$(date) done" >> $L; touch $R/overnight/n2_done_$H
