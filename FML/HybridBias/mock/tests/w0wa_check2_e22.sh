#!/bin/bash
# euclid22, after w0wa_queue_e22.sh: patched code, w0 = -1, wa = 0, Planck setup, stopped after 150 s (compare the first
# synchronisation points with exactout_e22, unpatched)
while pgrep -u jonasbbe -f "[w]0wa_queue_e22.sh" > /dev/null; do sleep 20; done
cd /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/w0wa_check_e22 && timeout 150 mpirun -np 64 /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/w0wa_e22/Gadget4 param.txt > run.log 2>&1
sleep 5; pkill -u jonasbbe -f "[w]0wa_e22/Gadget4 param.txt"
rm -rf "/mn/stornext/d8/data/jonasbbe/gadget_mock/tests/w0wa_check_e22"
echo done > /mn/stornext/u3/jonasbbe/pc/Dokumenter/FML/FML/HybridBias/mock/tests/w0wa_check_e22/all_done.txt
